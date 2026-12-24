"""Public demo of the multi-tenant RAG service: POST /ask for the project page, plus a small Gradio UI."""
import json
import os
import sys
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Literal, Optional

import gradio as gr
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "cloud"))  # running from the GitHub repository
import rag_cloud as rc

TENANTS = {"Wikipedia (public)": "wiki", "Tenant A (fictional)": "tenant_a", "Tenant B (fictional)": "tenant_b"}
PER_MINUTE = 30


def load_service() -> rc.RAGCloudService:
    docs = [rc.Document(*row) for row in json.loads((HERE / "index/docs.json").read_text(encoding="utf-8"))]
    vectors = np.load(HERE / "index/vectors.npy")
    store = rc.make_store(os.environ.get("RAG_STORE", "qdrant"))
    store.create(vectors.shape[1])
    store.upsert(docs, vectors)
    return rc.RAGCloudService(rc.make_embedder(os.environ.get("RAG_EMBED", "bge")), store)


service = load_service()
lock = threading.Lock()  # Qdrant local mode is not built for concurrent use


def answer(question: str, tenant: str, session: str) -> dict:
    with lock:
        r = service.handle(rc.RAGRequest(question, tenant, session, 3))
    return {"answer": r.answer, "cached": r.cached, "blocked": r.blocked, "pii_redacted": r.pii_redacted,
            "latency_ms": r.latency_ms, "found": bool(r.passages),
            "passages": [{"id": p["doc_id"], "category": p["category"], "score": round(p["score"], 3),
                          "text": p["text"][:600]} for p in r.passages]}


class RateLimiter:
    """Best-effort limit per client address, kept in memory."""

    def __init__(self, limit: int, clients: int = 5000) -> None:
        self.limit, self.clients = limit, clients
        self.seen: OrderedDict[str, deque] = OrderedDict()
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            times = self.seen.setdefault(key, deque())
            self.seen.move_to_end(key)
            while times and now - times[0] > 60:
                times.popleft()
            while len(self.seen) > self.clients:
                self.seen.popitem(last=False)
            if len(times) >= self.limit:
                return False
            times.append(now)
            return True


limiter = RateLimiter(PER_MINUTE)


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    tenant: Literal["wiki", "tenant_a", "tenant_b"] = "wiki"
    session: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9-]{16,64}$")


app = FastAPI(title="Multi-Tenant RAG Service", docs_url=None, redoc_url=None)
app.add_middleware(CORSMiddleware, allow_origins=["https://su394611-del.github.io"],
                   allow_methods=["POST", "GET"], allow_headers=["Content-Type"])


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "passages": service.store.count()}


@app.post("/ask")
def ask(body: Ask, request: Request) -> dict:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[-1].strip()
    if not limiter.allow(forwarded or (request.client.host if request.client else "unknown")):
        raise HTTPException(429, "Too many questions. Please wait a minute.")
    if not body.question.strip():
        raise HTTPException(422, "Type a question first.")
    return answer(body.question.strip(), body.tenant, body.session or uuid.uuid4().hex)


def ui(question: str, tenant: str, request: gr.Request):
    question = (question or "").strip()[:500]
    if not question:
        raise gr.Error("Type a question first.")
    r = answer(question, TENANTS[tenant], request.session_hash or uuid.uuid4().hex)
    return r["answer"], [[p["id"], p["score"], p["text"]] for p in r["passages"]], "Yes" if r["cached"] else "No"


demo = gr.Interface(
    ui,
    [gr.Textbox(label="Question", max_length=500), gr.Radio(list(TENANTS), value="Wikipedia (public)", label="Tenant")],
    [gr.Textbox(label="Best matching sentence"),
     gr.Dataframe(headers=["Source", "Score", "Passage"], label="Source passages", wrap=True),
     gr.Textbox(label="From cache")],
    examples=[["Who invented the voltaic pile?", "Wikipedia (public)"],
              ["What are the API rate limits?", "Tenant A (fictional)"],
              ["What are the API rate limits?", "Tenant B (fictional)"]],
    cache_examples=False,
    title="Multi-Tenant RAG Service",
    description="Retrieval only: answers are quoted from the source passages. Do not enter personal information.",
    flagging_mode="never",
    api_name=False,
)
app = gr.mount_gradio_app(app, demo, path="/")
