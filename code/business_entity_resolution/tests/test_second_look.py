import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_second_look import FEATURES, best_owner, features, gap  # noqa: E402


def test_gap_is_lead_over_the_other_s1():
    d = pl.DataFrame({"s1": ["a", "b", "c", "a", "a", "b"], "cand": ["x", "x", "x", "y", "z", "z"], "v": [0.9, 0.6, 0.1, 0.5, 0.4, 0.4]})
    got = d.with_columns(g=gap("v"))["g"].to_list()
    assert [None if v is None else round(v, 6) for v in got] == [0.3, -0.3, -0.8, None, 0.0, 0.0]


def test_best_owner_breaks_ties_by_s1():
    d = pl.DataFrame({"s1": ["b", "a", "a"], "cand": ["x", "x", "y"], "v": [0.5, 0.5, 0.2]})
    assert best_owner(d, "v").sort("cand").rows() == [("a", "x", 0.5), ("a", "y", 0.2)]


def test_features_count_names_per_country():
    s1 = pl.DataFrame({"s1": ["a", "b", "c"], "country": ["US", "US", "India"], "legal": ["llc", "", "llc"],
                       "k_raw": ["acme llc", "acme", "acme llc"], "k_full": ["acme llc", "acme", "acme llc"], "k_core": ["acme"] * 3})
    e = pl.DataFrame({"cand": ["x"], "country": ["US"], "legal": ["llc"], "k_raw": ["acme llc"], "k_full": ["acme llc"], "k_core": ["acme"]})
    pairs = pl.DataFrame({"s1": ["b", "a"], "cand": ["x", "x"], "p": [0.2, 0.8], "p_ce": [0.1, 0.9], "blend": [0.1, 0.9]})
    f = features(pairs, s1, e, pl.DataFrame({"s1": ["a"], "n_acc": [3]}))
    assert f.columns == ["s1", "cand", *FEATURES]
    a, b = f.rows(named=True)
    assert (a["s1"], a["n_k_core"], a["n_k_raw"], a["legal_same"], a["self_k_raw"], a["n_acc"], a["n_cand"]) == ("a", 2, 1, 1, True, 3, 2)
    assert (b["n_acc"], b["legal_same"], b["self_k_raw"], b["self_k_core"]) == (0, -1, False, True)
