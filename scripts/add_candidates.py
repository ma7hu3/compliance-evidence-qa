"""Add passages that new retrieval setups surface to the label files, unjudged.

    python -m scripts.add_candidates data/samples --labels eval/labels/main \
        --retrieval eval/retrieval/<stamp>_golden_set.json
    python -m scripts.add_candidates data/samples --labels eval/labels/main \
        --runs eval/runs/A.json eval/runs/B.json
    python -m scripts.add_candidates data/samples --labels eval/labels/main --list

The evidence labels were pooled from the embedding model's and BM25's top 20
and a key-term search. A setup that ranks other passages would be scored as
missing evidence nobody looked at. This adds every passage in a setup's top 8
(every setup but R0, whose top 20 was pooled already) and every passage an
answer cited, as a candidate with "found_by": {"stage_c": [reasons]} and no
judgment. --list prints the candidates still waiting for one.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.pool_candidates import write_label
from scripts.try_retrieval import load_path
from src.chunks import Chunk


def new_candidates(label: dict, wanted: dict[str, list[str]], by_id: dict[str, Chunk]) -> int:
    """Append each wanted chunk that is not a candidate yet. Returns how many were added."""
    have = {c["chunk_id"] for c in label.setdefault("candidates", [])}
    added = 0
    for chunk_id, reasons in wanted.items():
        if chunk_id in have:
            continue
        c = by_id[chunk_id]
        label["candidates"].append({"chunk_id": chunk_id, "source": c.source_file, "locator": c.citation(),
                                    "text": c.text, "found_by": {"stage_c": sorted(set(reasons))}})
        have.add(chunk_id)
        added += 1
    return added


def _wanted(retrieval: Path | None, runs: list[Path]) -> dict[str, dict[str, list[str]]]:
    """question id -> chunk id -> reasons."""
    out: dict[str, dict[str, list[str]]] = {}
    if retrieval:
        data = json.loads(retrieval.read_text(encoding="utf-8"))
        for setup, rows in data["rows"].items():
            if setup == "R0":
                continue
            for r in rows:
                for chunk_id in r["top8"]:
                    out.setdefault(r["id"], {}).setdefault(chunk_id, []).append(setup)
    for path in runs:
        for r in json.loads(path.read_text(encoding="utf-8"))["results"]:
            for label in r["citations"]:
                for p in r["retrieved"]:
                    if f"{p['source']} - {p['locator']}" != label:
                        continue
                    if "chunk_id" not in p:
                        raise SystemExit(f"{path.name} stores no chunk ids; re-run it with the current run_eval")
                    out.setdefault(r["id"], {}).setdefault(p["chunk_id"], []).append("cited")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paths", nargs="+", help="corpus documents or folders")
    p.add_argument("--labels", required=True)
    p.add_argument("--retrieval", type=Path, default=None)
    p.add_argument("--runs", type=Path, nargs="*", default=[])
    p.add_argument("--list", action="store_true", help="print candidates with no judgment")
    args = p.parse_args()

    labels = Path(args.labels)
    if not args.list:
        by_id = {c.chunk_id: c for path in args.paths for c in load_path(path)[0]}
        total = 0
        for qid, wanted in sorted(_wanted(args.retrieval, args.runs).items()):
            path = labels / f"{qid}.json"
            label = (json.loads(path.read_text(encoding="utf-8")) if path.exists()
                     else {"id": qid, "key_terms": [], "candidates": []})
            n = new_candidates(label, wanted, by_id)
            if n:
                write_label(path, label)
                print(f"{qid}: +{n}")
            total += n
        print(f"added {total} candidate(s)")

    waiting = 0
    for path in sorted(labels.glob("*.json")):
        label = json.loads(path.read_text(encoding="utf-8"))
        for c in label.get("candidates", []):
            if "relevant" not in c:
                waiting += 1
                if args.list:
                    print(f"{label['id']:12} {c['chunk_id']:40} {c['source']} {c['locator']}")
    print(f"{waiting} candidate(s) without a judgment")


if __name__ == "__main__":
    main()
