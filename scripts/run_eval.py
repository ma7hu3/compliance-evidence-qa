"""Run the golden set end to end and write a results file.

    python -m scripts.run_eval data/samples
    python -m scripts.run_eval data/samples --provider anthropic
    python -m scripts.run_eval data/samples --provider anthropic --cite-mode prompt
    python -m scripts.run_eval data/samples --no-cache
    python -m scripts.run_eval data/samples data/conflict --golden eval/conflict_set.json

Retrieval setups (the default is dense embedding search):

    python -m scripts.run_eval data/samples --provider anthropic --retriever bm25
    python -m scripts.run_eval data/samples --provider anthropic --retriever hybrid --rerank bge
    python -m scripts.run_eval data/samples --provider anthropic --retriever hybrid --rerank jev
    EMBED_MODEL=BAAI/bge-base-en-v1.5 python -m scripts.run_eval data/samples --provider anthropic

No retrieval: every passage in the prompt, with numbered citations and the
passages cached between questions. --estimate counts the first request's
tokens and prints the full run's estimated cost without answering:

    python -m scripts.run_eval data/samples --provider anthropic --whole-corpus --estimate
    python -m scripts.run_eval data/samples --provider anthropic --whole-corpus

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
from src.retrieval import (
    DEFAULT_RERANK,
    DEFAULT_RETRIEVER,
    FETCH_K,
    MMR_LAMBDA,
    RERANK_POOL,
    RERANKERS,
    RETRIEVERS,
    TOP_K,
    DocumentIndex,
    Retrieved,
    model_name,
)
from src.usage import cost_usd

RUNS_DIR = Path("eval") / "runs"
EST_OUTPUT_TOKENS = 200  # per answer, for --estimate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+", help="corpus: documents or folders of documents")
    p.add_argument("--golden", default="eval/golden_set.json")
    p.add_argument("--provider", default=None, choices=["ollama", "anthropic"])
    p.add_argument("--model", default=None)
    p.add_argument("--cite-mode", default=None, choices=["native", "prompt"])
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--fetch-k", type=int, default=FETCH_K)
    p.add_argument("--lambda", dest="lam", type=float, default=MMR_LAMBDA)
    p.add_argument("--retriever", default=None, choices=RETRIEVERS)
    p.add_argument("--rerank", default=None, choices=RERANKERS)
    p.add_argument("--whole-corpus", action="store_true",
                   help="no retrieval: every passage in the prompt (anthropic, numbered citations)")
    p.add_argument("--estimate", action="store_true",
                   help="with --whole-corpus: print the estimated cost and exit")
    p.add_argument("--no-cache", action="store_true", help="force live calls")
    p.add_argument("--limit", type=int, default=None, help="first N questions only")
    args = p.parse_args(argv)

    if args.whole_corpus:
        if args.provider != "anthropic":
            p.error("--whole-corpus needs --provider anthropic")
        if args.retriever or args.rerank:
            p.error("--whole-corpus does no retrieval; drop --retriever and --rerank")
        if args.cite_mode == "native":
            p.error("--whole-corpus uses numbered citations (--cite-mode prompt)")
        args.cite_mode = "prompt"
    elif args.estimate:
        p.error("--estimate needs --whole-corpus")
    args.retriever = args.retriever or DEFAULT_RETRIEVER
    args.rerank = args.rerank or DEFAULT_RERANK
    return args


def _setup_slug(args) -> str:
    if args.whole_corpus:
        return "whole-corpus"
    slug = args.retriever + (f"-{args.rerank}" if args.rerank else "")
    if "bge-small" not in model_name():
        slug += "-" + Path(model_name()).name.removesuffix("-en-v1.5")
    return slug


def _passage(r: int, h: Retrieved, item) -> dict:
    return {
        "rank": r,
        "chunk_id": h.chunk.chunk_id,
        "source": h.chunk.source_file,
        "locator": h.chunk.citation(),
        "chunk_type": h.chunk.chunk_type,
        "score": round(h.score, 4),
        "relevant": is_relevant(h.text, item),
        "text": h.text,
    }


def main() -> None:
    load_dotenv()
    args = parse_args()

    golden = load_golden_set(Path(args.golden))
    if args.limit:
        golden = golden[: args.limit]

    chunks, skipped = [], []
    for path in args.paths:
        c, s = load_path(path)
        chunks += c
        skipped += s
    provider = get_provider(
        args.provider, model=args.model, cite_mode=args.cite_mode,
        use_cache=not args.no_cache, cache_sources=args.whole_corpus,
    )
    if args.whole_corpus:
        index = None
        everything = [Retrieved(chunk=c, text=c.text, score=0.0) for c in chunks]
    else:
        index = DocumentIndex(chunks, use_cache=not args.no_cache)

    print(f"corpus   : {len(chunks)} chunks from {len({c.source_file for c in chunks})} file(s)")
    if skipped:
        print(f"skipped  : {len(skipped)} unreadable file(s)")
    print(f"golden   : {len(golden)} questions from {args.golden}")
    print(f"provider : {provider.name} / {provider.model} (cite_mode={provider.cite_mode})")
    if args.whole_corpus:
        print("retrieval: none (whole corpus in the prompt, cached)")
    else:
        print(f"retrieval: {args.retriever}{' + ' + args.rerank if args.rerank else ''}"
              f" k={args.k} fetch_k={args.fetch_k} lambda={args.lam}")
        print(f"embedder : {model_name()}")
    print()

    if args.estimate:
        total = provider.count_tokens(golden[0].question, everything)
        # The cached prefix is nearly the whole request; counting all of it as
        # cached slightly overstates the cost, which is the safe side for a stop check.
        est = (cost_usd(provider.model, 0, EST_OUTPUT_TOKENS, cache_write_tokens=total)
               + (len(golden) - 1) * cost_usd(provider.model, 0, EST_OUTPUT_TOKENS, cache_read_tokens=total))
        print(f"first request: {total} input tokens")
        print(f"estimated cost for {len(golden)} questions: ${est:.2f}")
        return

    rows = []
    t_start = time.time()
    for i, item in enumerate(golden, start=1):
        if args.whole_corpus:
            hits = everything
        else:
            hits = index.search(item.question, k=args.k, fetch_k=args.fetch_k, mmr_lambda=args.lam,
                                retriever=args.retriever, rerank=args.rerank)
        answer = provider.answer(item.question, hits)

        hit_texts = [h.text for h in hits]
        generation = score_generation(item, answer, hit_texts)
        if args.whole_corpus:
            retrieval = {}
            # Only the cited passages are kept: all 1,666 for every question would be ~200 MB.
            cited = {id(c.chunk) for c in answer.citations}
            kept = [(r, h) for r, h in enumerate(hits, start=1) if id(h.chunk) in cited]
        else:
            retrieval = score_retrieval(item, hit_texts)
            kept = list(enumerate(hits, start=1))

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
            "retrieved": [_passage(r, h, item) for r, h in kept],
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
    slug = f"{provider.name}_{provider.model}_{_setup_slug(args)}".replace(":", "-").replace("/", "-")
    out = RUNS_DIR / f"{stamp}_{slug}.json"
    out.write_text(json.dumps({
        "run": {
            "timestamp": stamp,
            "provider": provider.name,
            "model": provider.model,
            "cite_mode": provider.cite_mode,
            "embedder": None if args.whole_corpus else model_name(),
            "retriever": None if args.whole_corpus else args.retriever,
            "rerank": None if args.whole_corpus else args.rerank,
            "rerank_pool": RERANK_POOL if args.rerank and not args.whole_corpus else None,
            "whole_corpus": args.whole_corpus,
            "k": None if args.whole_corpus else args.k,
            "fetch_k": args.fetch_k, "lambda": args.lam,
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

    misses = [r for r in rows if r["answerable"] and r["retrieval"] and not r["retrieval"].get("hit")]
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
