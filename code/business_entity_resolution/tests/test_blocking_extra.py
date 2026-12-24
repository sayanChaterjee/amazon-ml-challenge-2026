"""Unit tests for the extra v4 searches (src/blocking_extra.py) on hand-made records."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from blocking_extra import (EXTRA_FEATURES, cross_state, empty_address, extra_matrix, bi_hits, learn_confusable, legal_same,  # noqa: E402
                            merge, neighbours, widen)
from candidates import METHODS, add_best  # noqa: E402


def recs(rows):
    cols = ["core_name", "legal", "addr_norm", "city", "state"]
    return pl.DataFrame(rows, schema={c: pl.String for c in cols}, orient="row")


def test_learn_confusable_needs_count_and_share_and_ignores_missing():
    p = [("ts", "ts")] * 80 + [("ts", "ap")] * 20 + [("mh", "mh")] * 999 + [("mh", "gj")] * 1 + [("ts", None)] * 50 + [("ka", "tn")] * 3
    c = learn_confusable(pl.DataFrame(p, schema=["s1_state", "c_state"], orient="row"), min_n=5, min_share=0.01)
    assert c.select("a", "b", "n").rows() == [("ts", "ap", 20)]
    assert abs(c["share"][0] - 0.2) < 1e-9
    assert neighbours(c) == {"ts": {"ap"}, "ap": {"ts"}}


S1 = recs([("mod traders", "llp", "58-3-26, marripalem", "vizag", "ts"), ("mod traders", "llp", "12 park road", "pune", "mh"),
           ("skyland brothers", "", "204 sri heights", "hyd", "ts"), ("mod traders", "llp", "58-3-26, marripalem", "vizag", "ap")])
POOL = recs([("m0d traders", "llp", "58-3-26, marripalem", "vizag", "ap"), ("mod traders", "llp", "12 park road", "pune", "mh"),
             ("skyland btders", "", "204 sri heights", "hyd", "ap"), ("skyland brothers", "", "204 sri heights", "hyd", "ts")])
NB = {"ts": {"ap"}, "ap": {"ts"}}


def test_cross_state_returns_only_cross_pairs_of_wanted_s1():
    r = cross_state(S1, POOL, np.array([True, True, True, False]), NB, k=5, m=5, max_df=1.0)
    pairs = set(r.select("qi", "pi").iter_rows())
    assert (0, 0) in pairs and (2, 2) in pairs
    assert all(S1["state"][q] != POOL["state"][p] for q, p in pairs)  # same-state pairs are v3's job
    assert {q for q, _ in pairs} <= {0, 2}  # mh has no confusable state; row 3 is not wanted
    # the pool record's own state competes: S1 row 3 (same state) is record 0's best, so best >= the cross score
    x = r.filter((pl.col("method") == "xs_rev") & (pl.col("qi") == 0) & (pl.col("pi") == 0)).row(0, named=True)
    assert x["best"] >= x["score"] - 1e-6


def test_cross_state_without_confusable_states_is_empty():
    assert cross_state(S1, POOL, np.ones(4, bool), {}, 5, 5).height == 0


def test_empty_address_searches_country_and_breaks_ties_by_legal_form():
    s1 = recs([("sweet bistro", "llc", "1 a st", "x", "oh"), ("sweet bistro", "inc", "2 b st", "y", "tx"), ("vanton motors", "inc", "3 c", "z", "ut")])
    pool = recs([("sweet bistro", "inc", "", None, None), ("sweet bistro", "llc", "9 road", "x", "oh"), ("vanton mtors", None, None, None, None)])
    r = empty_address(s1, pool, np.ones(3, bool), m=2, max_df=1.0)
    assert set(r["pi"].to_list()) == {0, 2}  # the record with an address is not searched
    assert r.filter(pl.col("pi") == 0).sort("rank")["qi"].to_list() == [1, 0]  # same name: inc first
    assert r.filter((pl.col("pi") == 2) & (pl.col("rank") == 1))["qi"].to_list() == [2]
    only = empty_address(s1, pool, np.array([True, False, False]), m=2, max_df=1.0)
    assert r.filter(pl.col("pi") == 0)["aux"].to_list() == [2.0, 2.0]  # two S1 could own it
    assert only.filter(pl.col("pi") == 0).select("qi", "rank").rows() == [(0, 2)]  # unwanted S1 still competes


def test_legal_same_states():
    assert legal_same(pl.Series(["llc", "llc", "", None]), pl.Series(["llc", "inc", "llc", "llc"])).to_list() == [1, 0, -1, -1]


def test_merge_keeps_v3_rows_and_features_align():
    cols = {"scope": pl.String, "s1": pl.String, "cand": pl.String, "best_reverse": pl.Float32}
    for m in METHODS:
        cols |= {f"rank_{m}": pl.Int64, f"score_{m}": pl.Float32}
    v3 = add_best(pl.DataFrame([{"scope": "state", "s1": "a", "cand": "x", "rank_name": 1, "score_name": 0.5}], schema=cols))
    extra = pl.DataFrame({"s1": ["a", "a", "a"], "cand": ["x", "y", "z"], "method": ["empty_rev", "xs_rev", "empty_rev"],
                          "score": [0.9, 0.8, 0.1], "rank": [1, 2, 99], "best": [0.9, 1.0, 1.0], "aux": [3.0, None, None]})
    w = merge(v3, widen(extra)).sort("cand")
    assert w["cand"].to_list() == ["x", "y"]  # z is past the rank limit
    assert w["best_name"].to_list() == [0.5, 0.5] and w["scope"].null_count() == 0
    assert np.allclose(w["order"].to_list(), [0.9, 0.8])
    f = w.with_columns(q_state=pl.lit("ts"), p_state=pl.Series(["ts", "ap"]))
    X = extra_matrix(f, NB, pl.DataFrame({"s1": ["a"], "s1_legal": ["llc"], "f_s1_name_n": [7]}),
                     pl.DataFrame({"cand": ["y", "x"], "p_legal": ["inc", "llc"], "f_addr_empty": [0, 1]}))
    col = lambda n: X[:, EXTRA_FEATURES.index(n)].tolist()
    assert col("f_state_conf") == [0, 1] and col("f_legal_same") == [1, 0] and col("f_addr_empty") == [1, 0] and col("f_s1_name_n") == [7, 7]


def test_bi_hits_lead_is_against_the_best_other_s1():
    h = pl.DataFrame({"s1": ["a", "b", "c"], "cand": ["x"] * 3, "method": ["bi_rev"] * 3, "score": [0.9, 0.7, 0.6], "rank": [1, 2, 3], "best": [0.9] * 3})
    r = bi_hits(h)
    assert r["s1"].to_list() == ["a", "b"] and np.allclose(r["aux"], [0.2, -0.2])
    w = widen(r)
    assert np.allclose(w.sort("s1")["gap_bi_rev"], [0.0, 0.2]) and w["score_empty_rev"].null_count() == 2
