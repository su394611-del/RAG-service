"""Embed the corpus once and save it, so the app starts without re-embedding."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent / "cloud"))  # running from the GitHub repository
import rag_cloud as rc

OUT = Path(__file__).parent / "index"
KIND = os.environ.get("RAG_EMBED", "bge")


def main() -> None:
    # Fail the build rather than publish the small offline fallback.
    docs, _, info = rc.load_documents("offline" if KIND == "hashing" else "hf")
    vectors = rc.make_embedder(KIND).encode_docs([d.text for d in docs])
    OUT.mkdir(exist_ok=True)
    np.save(OUT / "vectors.npy", vectors)
    rows = [[d.id, d.tenant_id, d.text, d.category, d.source] for d in docs]
    (OUT / "docs.json").write_text(json.dumps(rows), encoding="utf-8")
    print("Indexed", len(docs), "passages:", info["data_source"])


if __name__ == "__main__":
    main()
