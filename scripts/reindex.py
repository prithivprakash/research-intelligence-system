"""Normalise stored chunk text (NFKC: PDF ligatures such as "ﬁ" become "fi") and
re-embed the chunks that changed. Needed once for data ingested before normalisation.

    python scripts/reindex.py            # stop the API server first
    python scripts/reindex.py --all      # re-embed every chunk (e.g. after a model fix)
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from common import build_service  # noqa: E402

from app.ingestion.loaders import normalize  # noqa: E402

BATCH = 256


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalise and re-embed stored chunks")
    parser.add_argument("--all", action="store_true", help="re-embed every chunk")
    args = parser.parse_args()

    service = build_service()
    chunks = service.store.chunk_texts()
    todo = [(i, normalize(t)) for i, t in chunks if args.all or normalize(t) != t]
    print(f"{len(todo)} of {len(chunks)} chunks to re-embed", flush=True)
    started = time.perf_counter()
    ids, texts, vectors = [], [], []
    for start in range(0, len(todo), BATCH):
        batch = todo[start : start + BATCH]
        vectors.append(service.embedder.embed([t for _, t in batch]))
        ids += [i for i, _ in batch]
        texts += [t for _, t in batch]
        print(f"  embedded {min(start + BATCH, len(todo))}/{len(todo)}", flush=True)
    if todo:
        import numpy as np

        service.store.update_chunks(ids, texts, np.concatenate(vectors))
    print(f"Done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
