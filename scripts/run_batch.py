"""Answer a questionnaire in batch and export the results.

    python -m scripts.run_batch data/samples questions.xlsx
    python -m scripts.run_batch data/samples questions.csv --workers 16 --out answers.xlsx
    python -m scripts.run_batch data/samples questions.csv --provider anthropic --no-cache
    python -m scripts.run_batch data/samples questions.csv --provider anthropic --rerank jev

--rerank reranks the top 50 hybrid (embedding + BM25) passages. jev is TypeSafe's
paid model and needs TYPESAFE_API_KEY; bge is a local cross-encoder.

"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from scripts.try_retrieval import load_path
from src.batch import (
    DEFAULT_WORKERS,
    answer_batch,
    fill_workbook,
    load_questions,
    write_results,
)
from src.providers import get_provider
from src.retrieval import (
    FETCH_K,
    MMR_LAMBDA,
    RERANKERS,
    TOP_K,
    DocumentIndex,
    get_model,
    model_name,
)

DEFAULT_OUT = Path("eval") / "batch"


def main() -> None:
    load_dotenv()

    p = argparse.ArgumentParser()
    p.add_argument("corpus", help="a document or a folder of documents")
    p.add_argument("questions", help="CSV or XLSX with a question column")
    p.add_argument("--out", default=None, help="output .csv or .xlsx")
    p.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    p.add_argument("--provider", default=None, choices=["ollama", "anthropic"])
    p.add_argument("--model", default=None)
    p.add_argument("--cite-mode", default=None, choices=["native", "prompt"])
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--fetch-k", dest="fetch_k", type=int, default=FETCH_K)
    p.add_argument("--lambda", dest="lam", type=float, default=MMR_LAMBDA)
    p.add_argument("--rerank", default=None, choices=RERANKERS,
                   help="rerank the top 50 hybrid passages (jev needs TYPESAFE_API_KEY)")
    p.add_argument("--no-cache", action="store_true", help="force live calls")
    p.add_argument("--limit", type=int, default=None, help="first N questions only")
    args = p.parse_args()

    questions = load_questions(args.questions)
    if args.limit:
        questions = questions[: args.limit]

    t_index = time.time()
    chunks, skipped = load_path(args.corpus)
    get_model()
    index = DocumentIndex(chunks, use_cache=True)
    index_s = time.time() - t_index

    provider = get_provider(
        args.provider, model=args.model, cite_mode=args.cite_mode,
        use_cache=not args.no_cache,
    )

    print(f"corpus    : {len(chunks)} chunks from {len({c.source_file for c in chunks})} file(s)")
    if skipped:
        print(f"skipped   : {len(skipped)} unreadable file(s)")
    print(f"questions : {len(questions)} from {Path(args.questions).name}")
    print(f"provider  : {provider.name} / {provider.model} (cite_mode={provider.cite_mode})")
    print(f"workers   : {args.workers}")
    print(f"retrieval : k={args.k} fetch_k={args.fetch_k} lambda={args.lam}"
          f"{f' + hybrid top 50 reranked by {args.rerank}' if args.rerank else ''}")
    print(f"embedder  : {model_name()}")
    print(f"index built in {index_s:.1f}s")
    print()

    def progress(done: int, total: int) -> None:
        bar = "#" * int(30 * done / total)
        sys.stdout.write(f"\r  answering  [{bar:<30}] {done}/{total}")
        sys.stdout.flush()

    result = answer_batch(
        index, questions, provider,
        workers=args.workers, k=args.k, fetch_k=args.fetch_k, mmr_lambda=args.lam,
        on_progress=progress,
        retriever="hybrid" if args.rerank else None, rerank=args.rerank,
    )
    print()
    print()

    stats = result.stats
    stats["index_build_s"] = round(index_s, 2)
    stats["end_to_end_s"] = round(index_s + stats["wall_clock_s"], 2)
    stats["corpus"] = args.corpus
    stats["questions_file"] = args.questions
    stats["cache_bypassed"] = args.no_cache

    out = Path(args.out) if args.out else (
        DEFAULT_OUT / f"{time.strftime('%Y-%m-%dT%H-%M')}_{provider.name}_answers.xlsx"
    )
    write_results(result, out)
    filled = None
    if Path(args.questions).suffix.lower() in (".xlsx", ".xlsm"):
        filled = fill_workbook(
            args.questions, result,
            out.with_name(f"{Path(args.questions).stem}_answered.xlsx"),
        )
    print(json.dumps(stats, indent=2))

    concurrency = (
        stats["serial_call_time_s"] / stats["generation_s"]
        if stats["generation_s"] else 0.0
    )
    print()
    print(f"throughput : {stats['questions_per_second']:.2f} q/s "
          f"({stats['n_questions']} questions in {stats['generation_s']:.1f}s)")
    print(f"concurrency: {concurrency:.1f} of {stats['workers']} workers in flight")
    if stats["workers"] > 1 and concurrency > stats["workers"] * 0.9:
        print("             pool is saturated -- the server is the bottleneck, "
              "not the worker count")
    if stats["cache_hits"]:
        print(f"WARNING: {stats['cache_hits']} of {stats['n_questions']} answers came "
              f"from cache -- re-run with --no-cache before quoting throughput.")
    if stats.get("select_all_questions"):
        print(f"select-all: {stats['select_all_questions']} question(s), "
              f"{stats['select_all_unparsed']} could not be split per option")
    print(f"written: {out}")
    if filled:
        print(f"filled  : {filled}")


if __name__ == "__main__":
    main()
