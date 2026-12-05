"""Pool candidate passages for judging a frozen question's evidence.

    python -m scripts.pool_candidates data/samples --golden eval/golden_set.json \
        --labels eval/labels/main --ids auth-01 auth-02

For each id, reads <labels>/<id>.json ({"id", "key_terms", "candidates"}) and
writes back the union of three searches, so labels don't favour one retriever:
the embedding search's top 20, BM25's top 20, and every passage containing a
key term (capped at 30 per term). Judgments already made on a passage
(relevant, piece, quote) are kept, and so is every earlier candidate the
searches no longer find (for example, one added by scripts/add_candidates.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rank_bm25 import BM25Okapi

from scripts.try_retrieval import load_path
from src.evaluation import load_golden_set, norm
from src.retrieval import DocumentIndex, bm25_tokens

TOP = 20
TERM_CAP = 30
JUDGED = ("relevant", "piece", "quote")


def merge_candidates(old: list[dict], found: list[dict]) -> list[dict]:
    """`found` in order with earlier judgments carried over, then every old
    candidate not re-found, so a re-run never drops a judged passage."""
    by_id = {c["chunk_id"]: c for c in old}
    out = [c | {k: by_id[c["chunk_id"]][k] for k in JUDGED if k in by_id.get(c["chunk_id"], {})}
           for c in found]
    seen = {c["chunk_id"] for c in found}
    return out + [c for c in old if c["chunk_id"] not in seen]


def write_label(path: Path, label: dict) -> None:
    """CRLF JSON, indent 1, as every label file is stored."""
    text = json.dumps(label, indent=1, ensure_ascii=False)
    path.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode("utf-8") + b"\r\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+")
    p.add_argument("--golden", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--ids", nargs="+", required=True)
    args = p.parse_args()

    chunks = [c for path in args.paths for c in load_path(path)[0]]
    by_id = {c.chunk_id: c for c in chunks}
    normed = [norm(c.text) for c in chunks]
    index = DocumentIndex(chunks)
    bm25 = BM25Okapi([bm25_tokens(c.text) for c in chunks])
    golden = {g.id: g for g in load_golden_set(Path(args.golden))}

    for qid in args.ids:
        path = Path(args.labels) / f"{qid}.json"
        label = json.loads(path.read_text(encoding="utf-8"))
        question = golden[qid].question
        found: dict[str, dict] = {}

        def add(chunk_id, method, value):
            found.setdefault(chunk_id, {"bge": None, "bm25": None, "key_term": None})
            if found[chunk_id][method] is None:
                found[chunk_id][method] = value

        for rank, hit in enumerate(index.search(question, k=TOP, fetch_k=2 * TOP, mmr_lambda=1.0), 1):
            add(hit.chunk.chunk_id, "bge", rank)
        scores = bm25.get_scores(bm25_tokens(question))
        for rank, i in enumerate(sorted(range(len(chunks)), key=lambda i: -scores[i])[:TOP], 1):
            add(chunks[i].chunk_id, "bm25", rank)
        for term in label["key_terms"]:
            matches = [c.chunk_id for c, t in zip(chunks, normed) if norm(term) in t]
            if len(matches) > TERM_CAP:
                print(f"  warning: {qid}: key term {term!r} matches {len(matches)} passages; kept {TERM_CAP}")
            for chunk_id in matches[:TERM_CAP]:
                add(chunk_id, "key_term", term)

        fresh = [{"chunk_id": chunk_id, "source": by_id[chunk_id].source_file,
                  "locator": by_id[chunk_id].citation(), "text": by_id[chunk_id].text, "found_by": how}
                 for chunk_id, how in found.items()]
        label["candidates"] = merge_candidates(label.get("candidates", []), fresh)
        write_label(path, label)
        print(f"{qid}: {len(found)} candidates")


if __name__ == "__main__":
    main()
