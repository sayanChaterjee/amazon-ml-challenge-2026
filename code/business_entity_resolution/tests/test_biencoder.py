"""Unit tests for the parts of src/run_biencoder.py that need no GPU."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_biencoder import hits, make_batches, recall_table, text  # noqa: E402


def test_batches_are_local_complete_and_deterministic():
    d = pl.DataFrame({"bucket": ["mh"] * 10 + ["ts"] * 9 + [None] * 3})
    b = make_batches(d, 4, 0)
    assert all(len(x) == 4 for x in b) and len(b) == 5  # 2 mh + 2 ts + 1 mixed; 2 rows dropped
    flat = np.concatenate(b)
    assert len(set(flat.tolist())) == len(flat)
    names = d["bucket"].fill_null("").to_numpy()
    assert sum(len(set(names[x])) == 1 for x in b) >= 4
    assert all((x == y).all() for x, y in zip(b, make_batches(d, 4, 0)))


def test_text_handles_missing_and_spaces():
    d = pl.DataFrame({"business_name": ["स्काई  फूड्स", "A"], "business_address": ["Ward 11,  Jaipur", None]})
    assert d.select(text()).to_series().to_list() == ["query: स्काई फूड्स | Ward 11, Jaipur", "query: A | "]


def test_hits_orients_pairs_by_direction():
    v, i = np.array([[0.9, 0.5]]), np.array([[1, 0]])
    r = hits(np.array(["c1"], dtype=object), np.array(["sA", "sB"], dtype=object), v, i, "bi_rev", False)
    assert r.select("s1", "cand", "rank").rows() == [("sB", "c1", 1), ("sA", "c1", 2)]
    assert np.allclose(r["best"], 0.9)
    f = hits(np.array(["sA"]), np.array(["c1", "c2"]), v, i, "bi_fwd", True)
    assert f.select("s1", "cand").rows() == [("sA", "c2"), ("sA", "c1")]


def test_recall_table_counts_unique_pairs():
    truth = pl.DataFrame({"s1": ["a", "a", "b"], "cand": ["x", "y", "z"], "group": ["Latin", "non-Latin", "non-Latin"]})
    t = recall_table(truth, {"l": pl.DataFrame({"s1": ["a", "a", "b"], "cand": ["y", "y", "q"]})}, 2).row(0, named=True)
    assert t["pairs_per_s1"] == 1.0 and abs(t["all"] - 1 / 3) < 1e-9 and t["non-Latin"] == 0.5 and t["Latin"] == 0.0
