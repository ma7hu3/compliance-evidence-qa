"""Hand check of the golden set: a seeded random 25 of the 100 questions added
after the original 20, written to a sheet a person can mark without opening
any document.

    python -m scripts.audit_sheet make    # writes eval/audit/review_sheet.csv
    python -m scripts.audit_sheet score   # reads the marked sheet back

Each row shows the question, the expected answer, and every evidence passage
in full with its quote wrapped in >>> <<<. The reviewer marks wording_ok,
answer_ok and evidence_ok with y or n, and explains any n in notes.
"""

from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

from scripts.try_retrieval import load_path
from src.evaluation import load_golden_set, norm

SEED = 20261126
N_ORIGINAL = 20  # the first 20 items predate this check and are not sampled
SHEET = Path("eval") / "audit" / "review_sheet.csv"
MARKS = ["wording_ok", "answer_ok", "evidence_ok"]


def pick(ids: list[str], n: int = 25) -> list[str]:
    return random.Random(SEED).sample(ids, n)


def mark_quote(passage: str, quote: str) -> str:
    """The passage with whitespace collapsed and the quote wrapped in >>> <<<."""
    text = re.sub(r"\s+", " ", passage).strip()
    at = text.lower().find(norm(quote))
    if at < 0:
        return text
    end = at + len(norm(quote))
    return f"{text[:at]}>>>{text[at:end]}<<<{text[end:]}"


def make(golden_path: Path, corpus: list[str]) -> None:
    items = load_golden_set(golden_path)
    chosen = set(pick([g.id for g in items[N_ORIGINAL:]]))
    chunks = [c for p in corpus for c in load_path(p)[0]]
    SHEET.parent.mkdir(parents=True, exist_ok=True)
    with SHEET.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "question", "expected_answer", "evidence", *MARKS, "notes"])
        for g in items:
            if g.id not in chosen:
                continue
            blocks = []
            for piece in g.evidence:
                for q in piece["quotes"]:
                    c = next(c for c in chunks if norm(q) in norm(c.text))
                    blocks.append(f"{piece['piece']} ({c.source_file}, {c.citation()}):\n{mark_quote(c.text, q)}")
            evidence = "\n\n".join(blocks) or "(none: the question should be refused)"
            w.writerow([g.id, g.question, g.expected_answer or "(refuse)", evidence, "", "", "", ""])
    print(f"wrote {len(chosen)} rows to {SHEET}")


def score() -> None:
    with SHEET.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    marked = [r for r in rows if all(r[m].strip() for m in MARKS)]
    agreed = [r for r in marked if all(r[m].strip().lower() == "y" for m in MARKS)]
    print(f"reviewed: {len(marked)} of {len(rows)}")
    if marked:
        print(f"agreed on all three: {len(agreed)} ({len(agreed) / len(marked):.0%})")
    for r in marked:
        if r not in agreed:
            bad = [m for m in MARKS if r[m].strip().lower() != "y"]
            print(f"  {r['id']}: {', '.join(bad)} -- {r['notes']}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["make", "score"])
    p.add_argument("--golden", default="eval/golden_set.json")
    p.add_argument("--corpus", nargs="+", default=["data/samples"])
    args = p.parse_args()
    make(Path(args.golden), args.corpus) if args.action == "make" else score()


if __name__ == "__main__":
    main()
