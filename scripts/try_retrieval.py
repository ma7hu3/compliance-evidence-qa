"""Ask a question against a document, or a folder of documents, and read what
retrieval returns.

This script has no automatic notion of correctness (scripts/run_eval.py scores
against the golden set), so run a few questions per corpus and actually read
the output:

  - Is the passage that answers the question in the list at all?
  - Is it near the top, or buried at position 5?
  - Are the hits diverse, or five near-copies of the same passage?
  - Do the scores separate hits from misses, or is everything ~0.7?

Nothing here calls a hosted API -- embedding is local, so tuning is free.

Usage:
    python -m scripts.try_retrieval data/samples/sans_Database_Credentials_Standard_April2025.docx "Can programs share database passwords?"
    python -m scripts.try_retrieval data/samples "who approves access?" --k 8
    python -m scripts.try_retrieval data/samples/NIST.SP.800-63B-4.pdf "How long can a recovery code stay valid?" --no-mmr
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from dotenv import load_dotenv

from src.chunks import Chunk
from src.ingestion import LOADERS, load_document
from src.retrieval import FETCH_K, MMR_LAMBDA, TOP_K, DocumentIndex


def load_path(target: str) -> tuple[list[Chunk], list[str]]:
    """Load one document, or every supported document under a directory.

    Returns the chunks plus a list of files that could not be read. One corrupt
    PDF should not kill a whole folder run, so failures are collected and
    reported rather than raised.
    """
    path = Path(target)
    if path.is_file():
        return load_document(path), []

    if not path.is_dir():
        raise FileNotFoundError(f"No such file or directory: {path}")

    files = sorted(f for f in path.rglob("*") if f.suffix.lower() in LOADERS)
    if not files:
        raise ValueError(
            f"No supported documents under {path} "
            f"(looked for {', '.join(sorted(LOADERS))})"
        )

    chunks: list[Chunk] = []
    skipped: list[str] = []
    for f in files:
        try:
            chunks.extend(load_document(f))
        except Exception as e:
            skipped.append(f"{f.name}: {e}")
    return chunks, skipped


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="a document, or a folder of documents")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--fetch-k", type=int, default=FETCH_K)
    parser.add_argument("--lambda", dest="lam", type=float, default=MMR_LAMBDA)
    parser.add_argument("--no-mmr", action="store_true", help="lambda=1.0, i.e. plain top-k")
    parser.add_argument("--no-cache", action="store_true", help="force a real embedding pass")
    parser.add_argument(
        "--granularity",
        choices=["chunk", "window", "neighbours"],
        default="chunk",
        help="how much text each hit returns",
    )
    parser.add_argument("--chars", type=int, default=260, help="preview length per hit")
    args = parser.parse_args()

    t0 = time.time()
    try:
        chunks, skipped = load_path(args.path)
    except (FileNotFoundError, ValueError) as e:
        # A mistyped path is the most common way to run this, so say so in one
        # line instead of a traceback. Anything unexpected still raises.
        raise SystemExit(f"error: {e}")
    t_ingest = time.time() - t0

    if not chunks:
        print("no chunks parsed -- nothing to search")
        return

    t0 = time.time()
    index = DocumentIndex(chunks, use_cache=not args.no_cache)
    t_embed = time.time() - t0

    lam = 1.0 if args.no_mmr else args.lam

    t0 = time.time()
    hits = index.search(
        args.question,
        k=args.k,
        fetch_k=args.fetch_k,
        mmr_lambda=lam,
        granularity=args.granularity,
    )
    t_query = time.time() - t0

    n_files = len({c.source_file for c in chunks})

    print()
    print(f"source   : {args.path}")
    print(f"chunks   : {len(chunks)} from {n_files} file(s) ({index.n_windows} embedding windows)")
    print(f"question : {args.question}")
    print(f"settings : k={args.k} fetch_k={args.fetch_k} lambda={lam} granularity={args.granularity}")
    print(
        f"timing   : parse {t_ingest:.2f}s | embed {t_embed:.2f}s"
        f"{' (cold)' if args.no_cache else ' (cached if unchanged)'}"
        f" | query {t_query*1000:.0f}ms"
    )
    if skipped:
        print(f"skipped  : {len(skipped)} file(s) could not be read")
        for s in skipped:
            print(f"           {s}")
    print()

    if not hits:
        print("  no results")
        return

    for rank, hit in enumerate(hits, start=1):
        body = hit.text[: args.chars].replace("\n", " / ")
        print(
            f"  {rank}. [{hit.score:.3f}] ({hit.chunk.chunk_type}) "
            f"{hit.chunk.source_file} - {hit.citation()}"
            f"  [{len(hit.text)} chars returned]"
        )
        print(f"     {body}...")
        print()


if __name__ == "__main__":
    main()
