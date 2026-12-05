"""Compare retrieval setups on a golden set, with no answering model.

    python -m scripts.compare_retrieval data/samples
    python -m scripts.compare_retrieval data/samples --setups R0,R1,R2
    python -m scripts.compare_retrieval data/samples data/conflict --golden eval/conflict_set.json

Setups (see SETUPS): R0 today's dense search (bge-small), R1 BM25, R2 hybrid
(reciprocal rank fusion of R0 and R1), R3 dense with bge-base, R4 the bge
cross-encoder reranking R2's top 50, R5 Jev reranking the same top 50 (needs
TYPESAFE_API_KEY; responses are cached in cache/jev/).

Per setup: hit@8 and full context recall with 95% Wilson intervals, context
recall, nDCG@8, MRR, recall@50 (first stages only), seconds per question, and
exact McNemar tests against R0 on hit@8 and on full recall.

Writes eval/retrieval/<timestamp>_<golden set>.json (every question's top 8
chunk ids, for labelling new passages) and a matching .md table.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from scripts.try_retrieval import load_path
from src import jev, rerankers
from src.evaluation import load_golden_set, mcnemar, score_retrieval, wilson
from src.retrieval import RERANK_POOL, TOP_K, DocumentIndex

OUT_DIR = Path("eval") / "retrieval"
BASE_EMBEDDER = "BAAI/bge-base-en-v1.5"

SETUPS: dict[str, dict] = {
    "R0": {"retriever": "dense", "rerank": None, "embed_model": None},
    "R1": {"retriever": "bm25", "rerank": None, "embed_model": None},
    "R2": {"retriever": "hybrid", "rerank": None, "embed_model": None},
    "R3": {"retriever": "dense", "rerank": None, "embed_model": BASE_EMBEDDER},
    "R4": {"retriever": "hybrid", "rerank": "bge", "embed_model": None},
    "R5": {"retriever": "hybrid", "rerank": "jev", "embed_model": None},
}


def _full(row: dict) -> bool:
    return row["retrieval"].get("context_recall") == 1.0


def _mean(vals: list) -> float | None:
    vals = [v for v in vals if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def summarise_setup(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    hits = [bool(r["retrieval"].get("hit")) for r in ans]
    full = [_full(r) for r in ans]
    return {
        "n": len(ans),
        "hit_at_8": _mean(hits),
        "hit_ci95": wilson(sum(hits), len(hits)),
        "context_recall": _mean([r["retrieval"].get("context_recall") for r in ans]),
        "full_recall": _mean(full),
        "full_recall_ci95": wilson(sum(full), len(full)),
        "ndcg": _mean([r["retrieval"].get("ndcg") for r in ans]),
        "mrr": _mean([r["retrieval"].get("mrr") for r in ans]),
        "recall50": _mean([r["recall50"] for r in ans]),
        "seconds_per_question": _mean([r["seconds"] for r in rows]),
    }


def paired_vs(base: list[dict], other: list[dict], key: str) -> dict:
    """Exact McNemar on the answerable questions both setups share; key is "hit" or "full_recall"."""
    def outcome(r):
        return bool(r["retrieval"].get("hit")) if key == "hit" else _full(r)

    a = {r["id"]: outcome(r) for r in base if r["answerable"]}
    b = {r["id"]: outcome(r) for r in other if r["answerable"]}
    shared = sorted(a.keys() & b.keys())
    return mcnemar([a[i] for i in shared], [b[i] for i in shared])


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _rate(v, ci) -> str:
    return "-" if v is None else f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def retrieval_table(results: dict[str, list[dict]]) -> str:
    lines = [
        "| setup | n | hit@8 | context recall | full recall | nDCG@8 | MRR | recall@50 | s/question "
        "| p vs R0 (hit@8) | p vs R0 (full recall) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for setup, rows in results.items():
        s = summarise_setup(rows)
        p_hit = p_full = None
        if setup != "R0" and "R0" in results:
            p_hit = paired_vs(results["R0"], rows, "hit")["p"]
            p_full = paired_vs(results["R0"], rows, "full_recall")["p"]
        cells = [setup, s["n"], _rate(s["hit_at_8"], s["hit_ci95"]), _fmt(s["context_recall"]),
                 _rate(s["full_recall"], s["full_recall_ci95"]), _fmt(s["ndcg"]), _fmt(s["mrr"]),
                 _fmt(s["recall50"]), _fmt(s["seconds_per_question"]), _fmt(p_hit), _fmt(p_full)]
        lines.append("| " + " | ".join(_fmt(c) for c in cells) + " |")
    return "\n".join(lines)


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="corpus documents or folders")
    p.add_argument("--golden", default="eval/golden_set.json")
    p.add_argument("--setups", default=",".join(SETUPS), help="comma-separated, e.g. R0,R1,R2")
    args = p.parse_args()

    setups = [s.strip() for s in args.setups.split(",") if s.strip()]
    unknown = [s for s in setups if s not in SETUPS]
    if unknown:
        p.error(f"unknown setup(s) {unknown}; options: {', '.join(SETUPS)}")

    golden = load_golden_set(Path(args.golden))
    chunks = [c for path in args.paths for c in load_path(path)[0]]
    indices: dict[str | None, DocumentIndex] = {}
    print(f"corpus : {len(chunks)} chunks; golden: {len(golden)} questions from {args.golden}")

    results: dict[str, list[dict]] = {}
    for setup in setups:
        cfg = SETUPS[setup]
        if cfg["embed_model"] not in indices:
            indices[cfg["embed_model"]] = DocumentIndex(chunks, embed_model=cfg["embed_model"])
        index = indices[cfg["embed_model"]]
        rows = []
        for item in golden:
            t0 = time.perf_counter()
            hits = index.search(item.question, k=TOP_K, retriever=cfg["retriever"], rerank=cfg["rerank"])
            seconds = time.perf_counter() - t0
            recall50 = None
            if item.answerable and not cfg["rerank"]:
                top50 = [index.chunks[c].text for c, _ in index.ranking(item.question, cfg["retriever"], RERANK_POOL)]
                recall50 = score_retrieval(item, top50)["context_recall"]
            rows.append({
                "id": item.id,
                "answerable": item.answerable,
                "top8": [h.chunk.chunk_id for h in hits],
                "retrieval": score_retrieval(item, [h.text for h in hits]),
                "recall50": recall50,
                "seconds": round(seconds, 4),
            })
        results[setup] = rows
        s = summarise_setup(rows)
        print(f"  {setup}: hit@8={_fmt(s['hit_at_8'])} recall={_fmt(s['context_recall'])} "
              f"full={_fmt(s['full_recall'])} nDCG={_fmt(s['ndcg'])} recall@50={_fmt(s['recall50'])} "
              f"s/q={_fmt(s['seconds_per_question'])}")

    table = retrieval_table(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M")
    base = OUT_DIR / f"{stamp}_{Path(args.golden).stem}"
    base.with_suffix(".json").write_text(json.dumps({
        "corpus": args.paths,
        "golden_set": args.golden,
        "setups": {s: SETUPS[s] for s in setups},
        "summary": {s: summarise_setup(rows) for s, rows in results.items()},
        "bge_reranker": rerankers.stats,
        "jev": jev.stats,
        "rows": results,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    base.with_suffix(".md").write_text(table + "\n", encoding="utf-8")

    print()
    print(table)
    print(f"\nbge reranker: {rerankers.stats}   jev: {jev.stats}")
    print(f"written: {base}.json / .md")


if __name__ == "__main__":
    main()
