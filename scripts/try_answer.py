"""Ask a question end to end: ingest, retrieve, answer, cite.

Develop against --provider ollama, which is free. Switch to --provider anthropic
when you want the hosted model.

Usage:
    python -m scripts.try_answer data/samples "What must be done when a password is compromised?"
    python -m scripts.try_answer data/samples "..." --provider anthropic
    python -m scripts.try_answer data/samples "..." --provider anthropic --cite-mode prompt
    python -m scripts.try_answer data/samples "Who won the 2014 World Cup?"   # should abstain
"""

from __future__ import annotations

import argparse
import time

from dotenv import load_dotenv

from scripts.try_retrieval import load_path
from src.providers import get_provider
from src.retrieval import FETCH_K, MMR_LAMBDA, TOP_K, DocumentIndex
from src.usage import summarise


def main() -> None:
    # Before any provider is built, so ANTHROPIC_API_KEY and the optional model
    # overrides in .env are visible to it. 
    load_dotenv()

    p = argparse.ArgumentParser()
    p.add_argument("path", help="a document, or a folder of documents")
    p.add_argument("question")
    p.add_argument("--provider", default="ollama", choices=["ollama", "anthropic"])
    p.add_argument("--model", default=None, help="override the provider's default model")
    p.add_argument("--cite-mode", default=None, choices=["native", "prompt"])
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--fetch-k", type=int, default=FETCH_K)
    p.add_argument("--lambda", dest="lam", type=float, default=MMR_LAMBDA)
    p.add_argument("--no-cache", action="store_true", help="re-embed and re-ask for real")
    args = p.parse_args()

    try:
        chunks, skipped = load_path(args.path)
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"error: {e}")
    if not chunks:
        raise SystemExit("error: no chunks parsed")

    index = DocumentIndex(chunks, use_cache=not args.no_cache)
    hits = index.search(args.question, k=args.k, fetch_k=args.fetch_k, mmr_lambda=args.lam)

    provider = get_provider(
        args.provider, model=args.model, cite_mode=args.cite_mode,
        use_cache=not args.no_cache,
    )

    t0 = time.time()
    ans = provider.answer(args.question, hits)
    wall = time.time() - t0

    print()
    print(f"question : {args.question}")
    print(f"corpus   : {len(chunks)} chunks from {len({c.source_file for c in chunks})} file(s)")
    if skipped:
        print(f"skipped  : {len(skipped)} unreadable file(s)")
    print(f"provider : {ans.usage.provider} / {ans.usage.model} (cite_mode={ans.cite_mode})")
    print(f"retrieved: {len(hits)} chunks -> model cited {len(ans.citations)}")
    print()
    print("ANSWER")
    print(f"  {ans.text}")
    print()

    if ans.abstained:
        print("  -> abstained (no answer claimed)")
    elif not ans.citations:
        print("  -> WARNING: answered but cited nothing. Treat as ungrounded.")
    else:
        print("CITATIONS")
        for c in ans.citations:
            print(f"  - {c.citation()}")
            if c.quoted_text:
                q = c.quoted_text.replace("\n", " ")[:160]
                print(f'      "{q}"')
    print()

    u = ans.usage
    cache = {"api": "live call", "cache": "cache hit", "skipped": "no sources"}.get(
        u.source, u.source
    )
    print(
        f"cost     : {u.input_tokens} in / {u.output_tokens} out "
        f"= ${u.cost_usd:.5f}  ({cache}, {wall:.2f}s wall)"
    )
    print(f"session  : {summarise()}")


if __name__ == "__main__":
    main()