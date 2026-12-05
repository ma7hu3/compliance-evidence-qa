"""Re-score run files against the current golden set and compare them.

    python -m scripts.compare_runs eval/runs/A.json eval/runs/B.json ...

Answers, citations and retrieved passages are read from each file and scored
again, so a change to the golden set or the scoring applies to old runs without
calling a model. A row whose question was reworded since the run is left out.
A whole-corpus run has no retrieval, so its retrieval columns are empty.
Prints a comparison table with 95% intervals, then an exact McNemar test of
every run against the first one on the headline metric. Run files are not changed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from src.evaluation import (
    GoldenItem,
    aggregate,
    is_relevant,
    load_golden_set,
    mcnemar,
    score_generation,
    score_retrieval,
)


def _cited_passage(label: str, retrieved: list[dict], item: GoldenItem) -> SimpleNamespace:
    """The retrieved passage a citation label points at. Labels name a page or
    section, so several passages can share one: prefer a relevant one."""
    matches = [p for p in retrieved if f"{p['source']} - {p['locator']}" == label]
    best = next((p for p in matches if is_relevant(p["text"], item)), matches[0] if matches else None)
    if best is None:  # cites something that was never retrieved: invalid
        return SimpleNamespace(chunk=SimpleNamespace(text="", source_file=""))
    return SimpleNamespace(chunk=SimpleNamespace(text=best["text"], source_file=best["source"]))


def setup_label(meta: dict) -> str:
    """The retrieval setup a run used. Files from before setups were recorded are dense."""
    if meta.get("whole_corpus"):
        return "whole corpus"
    label = (meta.get("retriever") or "dense") + (f"+{meta['rerank']}" if meta.get("rerank") else "")
    embedder = meta.get("embedder") or ""
    if embedder and "bge-small" not in embedder:
        label += f" ({Path(embedder).name.removesuffix('-en-v1.5')})"
    return label


def rescore(run: dict, golden: list[GoldenItem]) -> tuple[list[dict], int]:
    """Score a run file's stored answers again. Returns (rows, number skipped)."""
    whole_corpus = bool(run["run"].get("whole_corpus"))
    by_id = {g.id: g for g in golden}
    rows, skipped = [], 0
    for r in run["results"]:
        item = by_id.get(r["id"])
        if item is None or item.question != r["question"]:
            skipped += 1
            continue
        texts = [p["text"] for p in r["retrieved"]]
        answer = SimpleNamespace(
            text=r["answer"],
            abstained=r["generation"]["abstained"],
            citations=[_cited_passage(c, r["retrieved"], item) for c in r["citations"]],
        )
        rows.append({
            "id": r["id"],
            "category": item.category,
            "answerable": item.answerable,
            "retrieval": {} if whole_corpus else score_retrieval(item, texts),
            "generation": score_generation(item, answer, texts),
            "usage": r["usage"],
        })
    return rows, skipped


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)


def _rate(v, ci) -> str:
    return "-" if v is None else f"{v:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def comparison_table(runs: list[tuple[str, dict, list[dict]]]) -> str:
    """One Markdown row per run. Columns follow the README's metric table."""
    lines = [
        "| run | citations | k | n | correct and cited | answer correct | parts found "
        "| hit@k | context recall | nDCG | correct refusals | cost (USD) | avg latency (s) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, meta, rows in runs:
        s = aggregate(rows)
        h, ret, gen, ab = s["headline"], s["retrieval"], s["generation_end_to_end"], s["abstention"]
        latency = sum(r["usage"]["latency_s"] for r in rows) / len(rows) if rows else None
        cells = [
            label, meta.get("cite_mode"), meta.get("k"), len(rows),
            _rate(h["correct_and_cited"], h["ci95"]),
            _fmt(gen["answer_correct"]), _fmt(gen["parts_found"]),
            _rate(ret["hit_at_k"], ret["hit_at_k_ci95"]),
            _fmt(ret["context_recall"]), _fmt(ret["ndcg"]),
            _fmt(ab["correct_refusals"]),
            f"{s['cost']['total_usd']:.4f}" if rows else None,
            None if latency is None else f"{latency:.2f}",
        ]
        lines.append("| " + " | ".join(_fmt(c) for c in cells) + " |")
    return "\n".join(lines)


def conflict_table(runs: list[tuple[str, dict, list[dict]]]) -> str:
    """Conflict-test rows: stale = only the superseded rule; flagged = both rules."""
    lines = ["| run | n | stale | flagged |", "|---|---|---|---|"]
    for label, _, rows in runs:
        c = aggregate(rows)["conflict"] or {"n": 0, "stale": 0, "flagged": 0}
        lines.append(f"| {label} | {c['n']} | {c['stale']} | {c['flagged']} |")
    return "\n".join(lines)


def paired_table(runs: list[tuple[str, dict, list[dict]]]) -> str:
    """Each run against the first, on the questions both answered."""
    first_label, _, first_rows = runs[0]
    first = {r["id"]: r["generation"].get("correct_and_cited") for r in first_rows}
    lines = [
        f"| run | right only in {first_label} | right only in this run | p (exact McNemar) |",
        "|---|---|---|---|",
    ]
    for label, _, rows in runs[1:]:
        other = {r["id"]: r["generation"].get("correct_and_cited") for r in rows}
        shared = sorted(first.keys() & other.keys())
        t = mcnemar([bool(first[i]) for i in shared], [bool(other[i]) for i in shared])
        lines.append(f"| {label} | {t['a_only']} | {t['b_only']} | {t['p']} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="run files; the first is the reference for paired tests")
    p.add_argument("--golden", default="eval/golden_set.json")
    args = p.parse_args()

    golden = load_golden_set(Path(args.golden))
    runs = []
    for path in args.runs:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        meta = data["run"]
        rows, skipped = rescore(data, golden)
        label = f"{meta.get('model', '-')} {setup_label(meta)} ({meta.get('timestamp', Path(path).stem)})"
        if skipped:
            print(f"{label}: skipped {skipped} row(s) whose question changed since the run")
        runs.append((label, meta, rows))

    print()
    print(comparison_table(runs))
    if len(runs) > 1:
        print()
        print(paired_table(runs))
    if any(aggregate(rows)["conflict"] for _, _, rows in runs):
        print()
        print(conflict_table(runs))


if __name__ == "__main__":
    main()
