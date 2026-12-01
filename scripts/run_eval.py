"""Run the golden set end to end and write a results file.

    python -m scripts.run_eval data/samples
    python -m scripts.run_eval data/samples --provider anthropic
    python -m scripts.run_eval data/samples --provider anthropic --cite-mode prompt
    python -m scripts.run_eval data/samples --no-cache
    python -m scripts.run_eval data/samples data/conflict --golden eval/conflict_set.json

The index is built once and reused for every question, hence only comparison is of
generators.

"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from scripts.try_retrieval import load_path
from src.evaluation import (
    aggregate,
    by_category,
    is_relevant,
    load_golden_set,
    score_generation,
    score_retrieval,
)
from src.providers import get_provider
from src.retrieval import FETCH_K, MMR_LAMBDA, TOP_K, DocumentIndex, model_name

RUNS_DIR = Path("eval") / "runs"


def main() -> None:
    load_dotenv()

    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="corpus: documents or folders of documents")
    p.add_argument("--golden", default="eval/golden_set.json")
    p.add_argument("--provider", default=None, choices=["ollama", "anthropic"])
    p.add_argument("--model", default=None)
    p.add_argument("--cite-mode", default=None, choices=["native", "prompt"])
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--fetch-k", type=int, default=FETCH_K)
    p.add_argument("--lambda", dest="lam", type=float, default=MMR_LAMBDA)
    p.add_argument("--no-cache", action="store_true", help="force live calls")
    p.add_argument("--limit", type=int, default=None, help="first N questions only")
    args = p.parse_args()

    golden = load_golden_set(Path(args.golden))
    if args.limit:
        golden = golden[: args.limit]

    chunks, skipped = [], []
    for path in args.paths:
        c, s = load_path(path)
        chunks += c
        skipped += s
    index = DocumentIndex(chunks, use_cache=not args.no_cache)
    provider = get_provider(
        args.provider, model=args.model, cite_mode=args.cite_mode,
        use_cache=not args.no_cache,
    )

    print(f"corpus   : {len(chunks)} chunks from {len({c.source_file for c in chunks})} file(s)")
    if skipped:
        print(f"skipped  : {len(skipped)} unreadable file(s)")
    print(f"golden   : {len(golden)} questions from {args.golden}")
    print(f"provider : {provider.name} / {provider.model} (cite_mode={provider.cite_mode})")
    print(f"retrieval: k={args.k} fetch_k={args.fetch_k} lambda={args.lam}")
    print(f"embedder : {model_name()}")
    print()

    rows = []
    t_start = time.time()
    for i, item in enumerate(golden, start=1):
        hits = index.search(item.question, k=args.k, fetch_k=args.fetch_k, mmr_lambda=args.lam)
        answer = provider.answer(item.question, hits)

        hit_texts = [h.text for h in hits]
        retrieval = score_retrieval(item, hit_texts)
        generation = score_generation(item, answer, hit_texts)

        rows.append({
            "id": item.id,
            "category": item.category,
            "question": item.question,
            "answerable": item.answerable,
            "answer": answer.text,
            "citations": [c.citation() for c in answer.citations],
            "retrieval": retrieval,
            "generation": generation,
            "usage": answer.usage.to_dict(),
            # The retrieved set is recorded so a disagreement between two models
            # can be investigated later instead of re-run from scratch.
            "retrieved": [
                {
                    "rank": r,
                    "source": h.chunk.source_file,
                    "locator": h.chunk.citation(),
                    "chunk_type": h.chunk.chunk_type,
                    "score": round(h.score, 4),
                    "relevant": is_relevant(h.text, item),
                    "text": h.text,
                }
                for r, h in enumerate(hits, start=1)
            ],
        })

        mark = "ok " if (retrieval.get("hit", True)
        and generation["abstention_correct"]
        and generation.get("answer_correct", True)) else "..."
        print(f"  {mark} {i:>2}/{len(golden)} {item.id:12} {item.question[:52]}")

    elapsed = time.time() - t_start
    summary = aggregate(rows)
    summary["wall_clock_s"] = round(elapsed, 1)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M")
    slug = f"{provider.name}_{provider.model}".replace(":", "-").replace("/", "-")
    out = RUNS_DIR / f"{stamp}_{slug}.json"
    out.write_text(json.dumps({
        "run": {
            "timestamp": stamp,
            "provider": provider.name,
            "model": provider.model,
            "cite_mode": provider.cite_mode,
            "embedder": model_name(),
            "k": args.k, "fetch_k": args.fetch_k, "lambda": args.lam,
            "cache_bypassed": args.no_cache,
            "corpus": args.paths,
            "golden_set": args.golden,
        },
        "summary": summary,
        "by_category": by_category(rows),
        "results": rows,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    h = summary["headline"]
    print(f"correct and cited: {h['correct_and_cited']} {h['ci95']} (n={h['n']})")
    print(json.dumps(summary, indent=2))
    print(f"\nwritten: {out}")

    misses = [r for r in rows if r["answerable"] and not r["retrieval"].get("hit")]
    wrong = [r for r in rows if not r["generation"]["abstention_correct"]]
    if misses:
        print(f"\nretrieval missed ({len(misses)}):")
        for r in misses:
            print(f"  {r['id']:12} {r['question'][:60]}")
    if wrong:
        print(f"\nabstention wrong ({len(wrong)}):")
        for r in wrong:
            want = "should have abstained" if not r["answerable"] else "abstained but shouldn't"
            print(f"  {r['id']:12} {want}: {r['question'][:50]}")


if __name__ == "__main__":
    main()
