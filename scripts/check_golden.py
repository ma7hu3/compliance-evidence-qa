"""Check a golden set against the corpus before anything is scored with it.

    python -m scripts.check_golden data/samples --golden eval/golden_set.json
    python -m scripts.check_golden data/samples data/conflict --golden eval/conflict_set.json

Each quote must match exactly one passage, every required answer term must be
found in the item's evidence passages and must not appear in the question, ids
are unique, and gold_files names exactly the files the evidence comes from.
Exits 1 when any problem is found.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from scripts.try_retrieval import load_path
from src.chunks import Chunk
from src.evaluation import GoldenItem, has_term, load_golden_set, norm, norm_answer


def problems(items: list[GoldenItem], chunks: list[Chunk]) -> list[str]:
    texts = [norm(c.text) for c in chunks]
    out, seen = [], set()
    for item in items:
        if item.id in seen:
            out.append(f"{item.id}: duplicate id")
            continue
        seen.add(item.id)
        if not item.answerable:
            continue
        if not item.evidence:
            out.append(f"{item.id}: answerable but has no evidence")
            continue
        passages = []
        for q in item.gold_snippets:
            hits = [c for c, t in zip(chunks, texts) if norm(q) in t]
            if len(hits) != 1:
                out.append(f"{item.id}: quote {q[:50]!r} matches {len(hits)} passages")
            passages += hits
        evidence_text = norm_answer(" ".join(c.text for c in passages))
        question = norm_answer(item.question)
        for term in item.must_include:
            alts = term if isinstance(term, list) else [term]
            if not has_term(term, evidence_text):
                out.append(f"{item.id}: required term {term!r} not in any evidence passage")
            if any(norm_answer(a) in question for a in alts):
                out.append(f"{item.id}: required term {term!r} appears in the question")
        files = {c.source_file for c in passages}
        if passages and set(item.gold_files) != files:
            out.append(f"{item.id}: gold_files {sorted(item.gold_files)} != evidence files {sorted(files)}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="corpus documents or folders")
    p.add_argument("--golden", default="eval/golden_set.json")
    args = p.parse_args()
    chunks = [c for path in args.paths for c in load_path(path)[0]]
    found = problems(load_golden_set(Path(args.golden)), chunks)
    for line in found:
        print(line)
    print(f"{len(found)} problems")
    sys.exit(1 if found else 0)


if __name__ == "__main__":
    main()
