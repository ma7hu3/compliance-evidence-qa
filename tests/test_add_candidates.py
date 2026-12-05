"""Adding Stage C passages to label files without losing judgments."""

from __future__ import annotations

from scripts.add_candidates import new_candidates
from scripts.pool_candidates import merge_candidates
from src.chunks import Chunk


def _chunk(cid: str) -> Chunk:
    return Chunk(cid, f"text of {cid}", "f.pdf", "pdf", "prose", 0, {"page": 3})


def test_new_candidate_added_once():
    label = {"id": "a", "candidates": [{"chunk_id": "c1", "relevant": False}]}
    by_id = {"c2": _chunk("c2")}
    assert new_candidates(label, {"c1": ["R1"], "c2": ["R5"]}, by_id) == 1
    added = label["candidates"][1]
    assert added["found_by"] == {"stage_c": ["R5"]}
    assert (added["source"], added["locator"], added["text"]) == ("f.pdf", "p. 3", "text of c2")
    assert "relevant" not in added
    assert new_candidates(label, {"c2": ["R5"]}, by_id) == 0


def test_merge_keeps_judged_candidates_not_refound():
    old = [{"chunk_id": "x", "relevant": True, "piece": "p", "quote": "q"},
           {"chunk_id": "y", "relevant": False}]
    out = merge_candidates(old, [{"chunk_id": "y", "found_by": {}}])
    assert [c["chunk_id"] for c in out] == ["y", "x"]
    assert out[0]["relevant"] is False and out[0]["found_by"] == {}
