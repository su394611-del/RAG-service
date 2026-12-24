"""Choose the minimum similarity score (BGEEmbedder.min_score) from data.

Answerable: rag-mini-wikipedia questions whose reference answer is in the top 3 passages (yes/no
answers are left out, because "yes" or "no" matches almost any text), plus hand-written tenant questions.
Unanswerable: questions asked of a tenant whose documents cannot answer them, and everyday questions
that the Wikipedia corpus does not cover.

Rule, fixed before looking at results: on the tuning half, take the highest cut-off that still answers
at least 99% of the answerable Wikipedia questions and every answerable tenant question. Then report on the other half.
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

import rag_cloud as rc

TENANT_A = ["What are the API rate limits?", "How many requests per minute can I make on Pro?", "How much does the Pro plan cost?",
            "Is there a discount for paying yearly?", "What happens if I go over my quota?", "How fast does support reply on Starter?",
            "Does Pro include chat support?", "What is the rate limit on the Starter plan?", "price of pro", "support response time"]
TENANT_B = ["What export formats are supported?", "How is data encrypted?", "Are you SOC 2 certified?", "Can I export to Parquet?",
            "How many rows can I export at once?", "Can exports be scheduled daily?", "Where are scheduled exports delivered?",
            "Which TLS version do you use?", "Can I send exports to S3?", "encryption at rest"]
GENERAL = ["How do I reset my home router?", "What is the best recipe for banana bread?", "How do I tie a Windsor knot?",
           "Which laptop should I buy for gaming?", "How do I renew my passport online?", "Why is my sourdough not rising?",
           "How do I center a div in CSS?", "What are the visiting hours of my local hospital?", "How do I change a bicycle tyre?",
           "What is the wifi password?", "How do I unsubscribe from a mailing list?", "When is my dentist appointment?",
           "What does a Kubernetes ingress controller do?", "How much does a haircut cost?", "How do I remove red wine stains?",
           "What are the API rate limits?", "How much does the Pro plan cost?", "Can exports be scheduled daily?"]


def main() -> None:
    docs, qa, info = rc.load_documents("hf")
    emb = rc.make_embedder("bge")
    vec = emb.encode_docs([d.text for d in docs])
    tenants = np.array([d.tenant_id for d in docs])
    texts = [rc._norm(d.text) for d in docs]

    def search(question, tenant):
        idx = np.where(tenants == tenant)[0]
        s = vec[idx] @ emb.encode_query(question)
        top = np.argsort(-s)[:3]
        return [(float(s[i]), int(idx[i])) for i in top]

    seen, pairs = set(), []
    for p in qa:
        a = rc._norm(p.answer)
        if p.question.lower() in seen or a in ("yes", "no", "") or len(a) < 2:
            continue
        seen.add(p.question.lower())
        pairs.append((p.question, a))
    random.Random(7).shuffle(pairs)
    rows = []
    for q, a in pairs:
        hits = search(q, rc.PUBLIC_TENANT)
        ok = [s for s, i in hits if f" {a} " in f" {texts[i]} "]
        rows.append({"q": q, "top": hits[0][0], "best_correct": max(ok) if ok else None,
                     "a": search(q, "tenant_a")[0][0], "b": search(q, "tenant_b")[0][0]})
    half = len(rows) // 2
    own = [search(q, "tenant_a")[0][0] for q in TENANT_A] + [search(q, "tenant_b")[0][0] for q in TENANT_B]
    cross = [(q, "tenant_b", search(q, "tenant_b")[0][0]) for q in TENANT_A] + [(q, "tenant_a", search(q, "tenant_a")[0][0]) for q in TENANT_B]
    general = [(q, "wiki", search(q, "wiki")[0][0]) for q in GENERAL]

    def score(part, t):
        good = [r["best_correct"] for r in part if r["best_correct"] is not None]
        off = [r[k] for r in part for k in ("a", "b")]
        return {"cutoff": round(t, 2), "correct_kept": round(float(np.mean([s >= t for s in good])), 4), "n_correct": len(good),
                "tenant_kept": f"{sum(s >= t for s in own)}/{len(own)}",
                "wiki_question_to_tenant_answered": round(float(np.mean([s >= t for s in off])), 4), "n_off": len(off),
                "other_tenant_question_answered": f"{sum(s >= t for *_, s in cross)}/{len(cross)}",
                "uncovered_question_answered": f"{sum(s >= t for *_, s in general)}/{len(general)}"}

    grid = [round(0.40 + 0.01 * i, 2) for i in range(41)]
    tune = [score(rows[:half], t) for t in grid]
    allowed = [r["cutoff"] for r in tune if r["correct_kept"] >= 0.99 and r["tenant_kept"] == f"{len(own)}/{len(own)}"]
    chosen = max(allowed)
    out = {"questions": len(rows), "embedder": emb.name, "chosen": chosen, "tuning_half": tune,
           "test_half": [score(rows[half:], t) for t in grid],
           "own": [[q, round(s, 3)] for q, s in zip(TENANT_A + TENANT_B, own)],
           "cross": [[q, t, round(s, 3)] for q, t, s in cross], "general": [[q, t, round(s, 3)] for q, t, s in general],
           "lost_at_chosen": [r["q"] for r in rows if r["best_correct"] is not None and r["best_correct"] < chosen]}
    Path(sys.argv[1] if len(sys.argv) > 1 else "cutoff.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("chosen", chosen)


if __name__ == "__main__":
    main()
