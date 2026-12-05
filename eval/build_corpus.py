"""Ingest the evaluation corpus: the core papers the questions are about, plus
background papers from the arXiv API so retrieval has to work over 200+ documents.

    python eval/build_corpus.py               # core papers + 200 background papers
    python eval/build_corpus.py --background 0

Already-ingested papers are skipped (by content hash and by URL), so it can be re-run
after an interruption. arXiv asks clients to wait 3 seconds between requests.
"""

import argparse
import time
import xml.etree.ElementTree as ET

import httpx

from common import build_service
from app.ingestion.errors import IngestionError
from app.ingestion.web import load_url

# arXiv IDs of the papers that eval/questions.jsonl asks about.
CORE_PAPERS = [
    "1706.03762",  # Attention Is All You Need
    "1810.04805",  # BERT
    "1512.03385",  # ResNet
    "2005.11401",  # Retrieval-Augmented Generation
    "2005.14165",  # GPT-3
    "1301.3781",  # word2vec
    "1412.6980",  # Adam
    "2106.09685",  # LoRA
    "2201.11903",  # Chain-of-thought prompting
    "1707.06347",  # PPO
    "2203.02155",  # InstructGPT
    "1503.02531",  # Knowledge distillation
    "2010.11929",  # Vision Transformer
    "1409.0473",  # Bahdanau attention
    "2302.13971",  # LLaMA
    "1502.03167",  # Batch normalization
    "2210.03629",  # ReAct
    "1908.10084",  # Sentence-BERT
    "2004.04906",  # Dense Passage Retrieval
    "1702.08734",  # FAISS
]

BACKGROUND_QUERY = "cat:cs.CL OR cat:cs.LG OR cat:cs.IR"
ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"


def pdf_url(arxiv_id: str) -> str:
    return f"https://arxiv.org/pdf/{arxiv_id}"


def background_ids(count: int, exclude: set[str]) -> list[str]:
    """Recent papers in the query's categories, newest first."""
    ids: list[str] = []
    start = 0
    with httpx.Client(timeout=60) as client:
        while len(ids) < count:
            response = client.get(
                ARXIV_API,
                params={
                    "search_query": BACKGROUND_QUERY,
                    "start": start,
                    "max_results": 100,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                },
            )
            response.raise_for_status()
            entries = ET.fromstring(response.text).findall(f"{ATOM}entry")
            if not entries:
                break
            for entry in entries:
                # <id>http://arxiv.org/abs/2412.01234v1</id>
                arxiv_id = entry.findtext(f"{ATOM}id", "").rsplit("/abs/", 1)[-1].split("v")[0]
                if arxiv_id and arxiv_id not in exclude and arxiv_id not in ids:
                    ids.append(arxiv_id)
            start += len(entries)
            time.sleep(3)
    return ids[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--background", type=int, default=200, help="number of extra papers")
    args = parser.parse_args()

    service = build_service()
    known = {d.source for d in service.store.list_documents()}
    ids = CORE_PAPERS + background_ids(args.background, set(CORE_PAPERS))
    added = skipped = failed = 0
    for number, arxiv_id in enumerate(ids, start=1):
        url = pdf_url(arxiv_id)
        if url in known:
            skipped += 1
            continue
        try:
            document, created = service.ingest(url, url, load_url(url, 30 * 1024 * 1024))
        except IngestionError as exc:
            failed += 1
            print(f"[{number}/{len(ids)}] FAILED {arxiv_id}: {exc}", flush=True)
        else:
            added += created
            skipped += not created
            print(f"[{number}/{len(ids)}] {arxiv_id}: {document.chunk_count} chunks", flush=True)
        time.sleep(3)
    total = len(service.store.list_documents())
    print(f"Done: {added} added, {skipped} already present, {failed} failed; {total} documents indexed")


if __name__ == "__main__":
    main()
