"""Blocking v4 = the v3 searches (blocking.py, unchanged) + two targeted searches for pairs v3 cannot reach.

1. Confusable states (xs_fwd, xs_rev). v3 searches within a state, so a pair whose records carry different states
   (Telangana vs Andhra Pradesh) is lost. learn_confusable() finds state pairs that disagree in true TRAIN pairs
   (validation S1 excluded); only those states search each other, on core_name + address. The S1's own state
   competes for the ranks, but only cross-state pairs are returned (v3 already has the others).
2. Empty addresses (empty_rev). v3 compares a bare name with name + address texts, which favours S1 with short
   addresses. Here every S2/S3 record with an empty address searches all S1 of its country on core_name alone;
   equal names are ordered by legal-form agreement. How common the name is goes to the pruner (f_s1_name_n).

Each search fits TF-IDF only on the records it uses, so both are cheap next to the v3 searches.
"""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer

from blocking import NGRAMS, _topn, texts

EXTRA = ("xs_fwd", "xs_rev", "empty_rev", "bi_rev")
LIMITS = {"xs_fwd": 20, "xs_rev": 5, "empty_rev": 5, "bi_rev": 2}  # ranks that enter the pruner's starting list
CONF_MIN_N, CONF_MIN_SHARE = 100, 0.01
EMPTY_POOL_K = 30  # S1 fetched per empty-address record before the legal-form tie-break
CLOSE = 0.9  # an S1 "could own" an empty-address record if its cosine is >= CLOSE x the record's best
SCHEMA = {"qi": pl.Int64, "pi": pl.Int64, "method": pl.String, "score": pl.Float32, "rank": pl.Int64, "best": pl.Float32, "aux": pl.Float32}
EXTRA_FEATURES = [*[f"score_{m}" for m in EXTRA], *[f"rank_{m}" for m in EXTRA], "gap_xs_rev", "gap_empty_rev", "gap_bi_rev",
                  "aux_empty_rev", "aux_bi_rev",
                  "f_state_conf", "f_addr_empty", "f_s1_name_n", "f_legal_same"]


def learn_confusable(state_pairs: pl.DataFrame, min_n: int = CONF_MIN_N, min_share: float = CONF_MIN_SHARE) -> pl.DataFrame:
    """state_pairs: one row per true TRAIN pair (s1_state, c_state). Returns directed rows (a, b, n, share): the
    candidate says b in `share` of the pairs whose S1 says a. A state pair passing in one direction is used in both."""
    x = state_pairs.drop_nulls().group_by(a="s1_state", b="c_state").agg(n=pl.len())
    x = x.with_columns(share=pl.col("n") / pl.col("n").sum().over("a"))
    return x.filter((pl.col("a") != pl.col("b")) & (pl.col("n") >= min_n) & (pl.col("share") >= min_share)).sort("a", "b")


def neighbours(conf: pl.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a, b in conf.select("a", "b").iter_rows():
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def _fit(texts_: list[str], max_df: float) -> TfidfVectorizer:
    return TfidfVectorizer(analyzer="char_wb", ngram_range=NGRAMS, min_df=1, max_df=max_df, sublinear_tf=True,
                           dtype=np.float32).fit(texts_)


def _frame(method: str, qi, pi, score, rank, best) -> pl.DataFrame:
    return pl.DataFrame({"qi": qi, "pi": pi, "method": [method] * len(qi), "score": score, "rank": rank, "best": best,
                         "aux": np.full(len(qi), np.nan, np.float32)}, schema=SCHEMA)


def cross_state(s1: pl.DataFrame, pool: pl.DataFrame, wanted: np.ndarray, nb: dict[str, set[str]], k: int, m: int,
                max_df: float = 0.02) -> pl.DataFrame:
    """Forward and reverse search between confusable states. s1 / pool: core_name, city, addr_norm, state (filled).
    All S1 of the states compete in the reverse search; only pairs of `wanted` S1 are returned."""
    out = [pl.DataFrame(schema=SCHEMA)]
    if not nb:
        return out[0]
    states = sorted(nb)
    si = np.flatnonzero(s1["state"].is_in(states).fill_null(False).to_numpy())
    pi = np.flatnonzero(pool["state"].is_in(states).fill_null(False).to_numpy())
    if not len(si) or not len(pi):
        return out[0]
    st, pt = texts(s1[si])["name_addr"].to_list(), texts(pool[pi])["name_addr"].to_list()
    v = _fit(st + pt, max_df)
    S, P = v.transform(st), v.transform(pt)
    ss, ps, want = s1["state"].to_numpy()[si], pool["state"].to_numpy()[pi], wanted[si]
    for a in states:
        group = [a, *sorted(nb[a])]
        q, p = np.flatnonzero((ss == a) & want), np.flatnonzero(np.isin(ps, group))
        r, c, sc, rk = _topn(S[q], P[p], k)
        cross = ps[p[c]] != a
        out.append(_frame("xs_fwd", si[q[r]][cross], pi[p[c]][cross], sc[cross], rk[cross], np.full(cross.sum(), np.nan)))
        q, p = np.flatnonzero(ps == a), np.flatnonzero(np.isin(ss, group))
        r, c, sc, rk = _topn(P[q], S[p], m)
        best = np.zeros(len(q), np.float32)
        best[r[rk == 1]] = sc[rk == 1]
        keep = (ss[p[c]] != a) & want[p[c]]
        out.append(_frame("xs_rev", si[p[c]][keep], pi[q[r]][keep], sc[keep], rk[keep], best[r][keep]))
    return pl.concat(out)


def empty_address(s1: pl.DataFrame, pool: pl.DataFrame, wanted: np.ndarray, m: int, max_df: float = 0.05) -> pl.DataFrame:
    """Every pool record with an empty address -> its top-m S1 of the whole country on core_name; ties in the
    cosine are ordered by legal-form agreement (same, then unknown, then different), then by S1 row."""
    pi = np.flatnonzero((pool["addr_norm"].fill_null("") == "").to_numpy())
    if not len(pi) or not s1.height:
        return pl.DataFrame(schema=SCHEMA)
    st, pt = s1["core_name"].to_list(), pool["core_name"][pi].to_list()
    v = _fit(st, max_df)
    r, c, sc, _ = _topn(v.transform(pt), v.transform(st), max(EMPTY_POOL_K, m))
    x = pl.DataFrame({"qi": c, "pi": pi[r], "score": sc}, schema={"qi": pl.Int64, "pi": pl.Int64, "score": pl.Float32})
    agree = legal_same(pl.Series("a", s1["legal"].to_numpy()[c], dtype=pl.String), pl.Series("b", pool["legal"].to_numpy()[pi[r]], dtype=pl.String))
    x = (x.with_columns(_t=agree.replace_strict({1: 0, -1: 1, 0: 2}, return_dtype=pl.Int8), _s=pl.col("score").round(4))
         .sort("pi", "_s", "_t", "qi", descending=[False, True, False, False])
         .with_columns(rank=pl.int_range(1, pl.len() + 1, dtype=pl.Int64).over("pi"), best=pl.col("score").max().over("pi"),
                       aux=(pl.col("score") >= CLOSE * pl.col("score").max().over("pi")).sum().over("pi").cast(pl.Float32)))
    x = x.filter((pl.col("rank") <= m) & pl.Series(wanted[x["qi"].to_numpy()]))
    return x.with_columns(method=pl.lit("empty_rev")).select(list(SCHEMA))


def legal_same(a: pl.Series, b: pl.Series) -> pl.Series:
    """1 same legal form, 0 different, -1 missing on either side."""
    return pl.DataFrame({"a": a.fill_null(""), "b": b.fill_null("")}).select(
        pl.when((pl.col("a") == "") | (pl.col("b") == "")).then(-1).otherwise((pl.col("a") == pl.col("b")).cast(pl.Int32)).cast(pl.Int8).alias("x"))["x"]


def widen(extra: pl.DataFrame) -> pl.DataFrame:
    """Long extra hits (s1, cand, method, score, rank, best, aux) -> one row per pair, only ranks within LIMITS.
    aux: empty_rev = how many S1 could own the record (CLOSE); bi_rev = the score's lead over the record's best other S1."""
    out = None
    for m in EXTRA:
        d = extra.filter((pl.col("method") == m) & (pl.col("rank") <= LIMITS[m])).select(
            "s1", "cand", pl.col("score").alias(f"score_{m}"), pl.col("rank").alias(f"rank_{m}"),
            (pl.col("best") - pl.col("score")).alias(f"gap_{m}"), pl.col("aux").alias(f"aux_{m}"))
        out = d if out is None else out.join(d, on=["s1", "cand"], how="full", coalesce=True)
    return out.drop("gap_xs_fwd", "aux_xs_fwd", "aux_xs_rev")


def bi_hits(h: pl.DataFrame) -> pl.DataFrame:
    """Saved bi-encoder hits (top-k S1 per record: s1, cand, method, score, rank, best) + aux = lead over the best other S1."""
    second = h.filter(pl.col("rank") == 2).select("cand", _s2="score")
    return (h.filter(pl.col("rank") <= LIMITS["bi_rev"]).join(second, on="cand", how="left")
            .with_columns(aux=pl.when(pl.col("rank") == 1).then(pl.col("score") - pl.col("_s2")).otherwise(pl.col("score") - pl.col("best")), method=pl.lit("bi_rev"))
            .select("s1", "cand", *[pl.col(c).cast(SCHEMA[c]) for c in ("method", "score", "rank", "best", "aux")]))


def merge(wide: pl.DataFrame, extra_wide: pl.DataFrame) -> pl.DataFrame:
    """v3 blocking table (after add_best) + extra pairs. New pairs have no v3 scores; best_<method> stays the S1's
    v3 best, and the list order also uses the extra cosines."""
    best = [c for c in wide.columns if c.startswith("best_") and c != "best_reverse"]
    s1best = wide.group_by("s1").agg(pl.col(best).first())
    x = wide.drop(best).join(extra_wide, on=["s1", "cand"], how="full", coalesce=True).join(s1best, on="s1", how="left")
    return x.with_columns(pl.col("scope").fill_null("state"),
                          pl.max_horizontal("order", *[f"score_{m}" for m in EXTRA]).fill_null(0.0).alias("order"))


def extra_matrix(x: pl.DataFrame, nb: dict[str, set[str]], s1_extra: pl.DataFrame, pool_extra: pl.DataFrame) -> np.ndarray:
    """EXTRA_FEATURES for rows that already went through candidates.features (q_state / p_state present).
    s1_extra: s1, s1_legal, f_s1_name_n (S1 of the country with this core_name); pool_extra: cand, p_legal, f_addr_empty."""
    pairs = pl.DataFrame([(a, b, 1) for a in nb for b in nb[a]], schema={"q_state": pl.String, "p_state": pl.String, "f_state_conf": pl.Int8}, orient="row")
    y = (x.select("s1", "cand", "q_state", "p_state", *[c for c in EXTRA_FEATURES if c in x.columns])
         .join(pairs, on=["q_state", "p_state"], how="left", maintain_order="left")
         .join(s1_extra, on="s1", how="left", maintain_order="left").join(pool_extra, on="cand", how="left", maintain_order="left"))
    y = y.with_columns(pl.col("f_state_conf").fill_null(0), legal_same(y["s1_legal"], y["p_legal"]).alias("f_legal_same"))
    return y.select(pl.col(EXTRA_FEATURES).cast(pl.Float32)).to_numpy()
