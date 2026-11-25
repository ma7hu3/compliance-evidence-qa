"""Sweep retrieval parameters over the golden set and print a comparison table.

    python -m scripts.sweep data/samples
    python -m scripts.sweep data/samples --k 3,5,8 --fetch-k 10,20,30 --lambda 0.3,0.6,1.0
    python -m scripts.sweep data/samples --with-generation --k 3,5

Retrieval metrics are computed from the retrieved chunks alone.

Writes eval/sweeps/<timestamp>_<retrieval|gen>.json and a matching .md table.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from scripts.try_retrieval import load_path
from src.evaluation import aggregate, load_golden_set, score_generation, score_retrieval
from src.retrieval import DocumentIndex, model_name

SWEEPS_DIR = Path("eval") / "sweeps"


def _floats(s: str) -> list[float]:
    return [float(x) for x in s.split(",") if x.strip()]


def _ints(s: str) -> list[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def _fmt(v, nd=3):
    if v is None:
        return "-"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def markdown_table(rows: list[dict], with_generation: bool) -> str:
    head = ["k", "fetch_k", "lambda", "hit@k", "MRR", "P@k"]
    if with_generation:
        head += ["answer_ok", "answer_ok|hit", "cite_prec", "refusals", "false_abst", "ungrounded", "usd", "s/q"]

    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join(["---"] * len(head)) + "|"]

    for r in rows:
        s = r["summary"]
        cells = [
            str(r["k"]), str(r["fetch_k"]), f"{r['lambda']:.2f}",
            _fmt(s["retrieval"]["hit_at_k"]),
            _fmt(s["retrieval"]["mrr"]),
            _fmt(s["retrieval"]["precision_at_k"]),
        ]
        if with_generation:
            cells += [
                _fmt(s["generation_end_to_end"]["answer_correct"]),
                _fmt(s["generation_given_retrieval_hit"]["answer_correct"]),
                _fmt(s["generation_end_to_end"]["citation_precision"]),
                _fmt(s["abstention"]["correct_refusals"]),
                str(s["abstention"]["false_abstentions"]),
                str(s["generation_end_to_end"]["ungrounded_answers"]),
                f"{s['cost']['total_usd']:.4f}",
                _fmt(r["seconds_per_question"], 1),
            ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    load_dotenv()

    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--golden", default="eval/golden_set.json")
    p.add_argument("--k", type=_ints, default=[3, 5, 8])
    p.add_argument("--fetch-k", dest="fetch_k", type=_ints, default=[10, 20, 30])
    p.add_argument("--lambda", dest="lam", type=_floats, default=[0.3, 0.6, 1.0])
    p.add_argument("--with-generation", action="store_true",
                   help="also call the model — costs one call per question per combination")
    p.add_argument("--provider", default=None, choices=["ollama", "anthropic"])
    p.add_argument("--model", default=None)
    p.add_argument("--cite-mode", default=None, choices=["native", "prompt"])
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    golden = load_golden_set(Path(args.golden))
    chunks, skipped = load_path(args.path)
    index = DocumentIndex(chunks, use_cache=not args.no_cache)

    provider = None
    if args.with_generation:
        from src.providers import get_provider
        provider = get_provider(args.provider, model=args.model,
                                cite_mode=args.cite_mode, use_cache=not args.no_cache)

    # fetch_k < k is meaningless: you cannot re-rank fewer candidates than you
    # intend to return.
    grid = [(k, fk, lam)
            for k, fk, lam in itertools.product(args.k, args.fetch_k, args.lam)
            if fk >= k]

    print(f"corpus   : {len(chunks)} chunks from {len({c.source_file for c in chunks})} file(s)")
    if skipped:
        print(f"skipped  : {len(skipped)} unreadable file(s)")
    print(f"golden   : {len(golden)} questions")
    print(f"embedder : {model_name()}")
    print(f"grid     : {len(grid)} combinations"
          f"{' (with generation)' if args.with_generation else ' (retrieval only, no model calls)'}")
    if args.with_generation:
        print(f"provider : {provider.name} / {provider.model}")
        print(f"calls    : {len(grid) * len(golden)} model calls before caching")
    print()

    results = []
    for k, fetch_k, lam in grid:
        t0 = time.time()
        rows = []
        for item in golden:
            hits = index.search(item.question, k=k, fetch_k=fetch_k, mmr_lambda=lam)
            row = {
                "id": item.id,
                "answerable": item.answerable,
                "category": item.category,
                "retrieval": score_retrieval(item, [h.text for h in hits]),
            }
            if provider is not None:
                ans = provider.answer(item.question, hits)
                row["generation"] = score_generation(item, ans, [h.text for h in hits])
                row["usage"] = ans.usage.to_dict()
            else:
                # aggregate() expects both; zeros keep the shape without
                # implying a measurement was taken.
                row["generation"] = {"abstained": False, "abstention_correct": True, "n_citations": 0}
                row["usage"] = {"cost_usd": 0.0, "input_tokens": 0, "output_tokens": 0, "latency_s": 0.0}
            rows.append(row)

        elapsed = time.time() - t0
        summary = aggregate(rows)
        results.append({
            "k": k, "fetch_k": fetch_k, "lambda": lam,
            "summary": summary,
            "questions": [
                {"id": r["id"], "hit": r["retrieval"].get("hit"),
                    "rank": r["retrieval"].get("rank")}
                for r in rows if r["answerable"]
            ],
            "seconds_per_question": round(elapsed / len(golden), 3),
        })
        r = summary["retrieval"]
        print(f"  k={k:<2} fetch_k={fetch_k:<3} lambda={lam:.2f}  "
              f"hit@k={_fmt(r['hit_at_k'])}  MRR={_fmt(r['mrr'])}  P@k={_fmt(r['precision_at_k'])}")

    # Rank by MRR then hit rate: a setting that finds the evidence and ranks it
    # first beats one that merely includes it somewhere in k.
    best = max(results, key=lambda r: (r["summary"]["retrieval"]["mrr"] or 0,
                                       r["summary"]["retrieval"]["hit_at_k"] or 0))
    table = markdown_table(results, args.with_generation)

    SWEEPS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().astimezone().strftime("%Y-%m-%dT%H-%M")
    tag = "gen" if args.with_generation else "retrieval"
    (SWEEPS_DIR / f"{stamp}_{tag}.json").write_text(
        json.dumps({"grid": grid, "results": results,
                    "golden_set": args.golden, "n_golden": len(golden),
                    "corpus": args.path,
                    "embedder": model_name(),
                    "with_generation": args.with_generation}, indent=2),
        encoding="utf-8")
    (SWEEPS_DIR / f"{stamp}_{tag}.md").write_text(table + "\n", encoding="utf-8")

    print()
    print(table)
    print()
    print(f"best by MRR: k={best['k']} fetch_k={best['fetch_k']} lambda={best['lambda']:.2f}"
          f"  (MRR={_fmt(best['summary']['retrieval']['mrr'])},"
          f" hit@k={_fmt(best['summary']['retrieval']['hit_at_k'])})")
    print(f"written: {SWEEPS_DIR}/{stamp}_{tag}.md")
    # Name the questions the winning setting did not rank first 
    # to write harder versions.
    imperfect = [q for q in best["questions"] if q["rank"] != 1]
    if imperfect:
        print("\nbest setting, evidence not ranked first:")
        for q in imperfect:
            print(f"  {q['id']:12} rank={q['rank']}")

if __name__ == "__main__":
    main()
