"""Blocking v4: saved v3 search pieces + the two extra searches (blocking_extra.py) -> retrained pruner -> recall.

Same validation S1, tune / report halves, starting list (u50) and pruner train S1 as blocking v3; the v3 list is
scored next to it on the same pairs. tau / cap are chosen on the tune half at each list-size target.

Usage: python src/run_blocking_v4.py --input /kaggle/input --out-dir /kaggle/working
--input is searched for normalised/*.parquet, g25_split.parquet, train_ground_truth.parquet, piece_train_*.parquet
and (optional) the v3 val_candidates.parquet. Outputs: extra_<country>.parquet (search hits), confusable_states.csv,
val_candidates_v4.parquet, pruner_v4.pkl, curve_v4.csv, operating_points_v4.csv, groups_v4.csv, config_v4.json, report_v4.md.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    sys.path.insert(0, "/tmp/src")
from blocking import fill_states, state_maps  # noqa: E402
from blocking_extra import (EXTRA, EXTRA_FEATURES, LIMITS, cross_state, empty_address, extra_matrix, learn_confusable,  # noqa: E402
                            merge, neighbours, widen)
from candidates import SEED, add_list_features, feature_cols, features, list_stats, matrix, prune, rule, training_rows  # noqa: E402
from run_blocking_eval import FEATURE_CHUNK, NON_LATIN, PRUNER_TRAIN_MAX, UNIONS, find, log, md, to_wide  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

COLS = ["entity_id", "country", "business_name", "core_name", "legal", "city", "addr_norm", "state", "dept"]
TARGETS = (5.0, 6.6, 7.0, 8.0, 10.0)
KEY = ["s1", "cand"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--m", type=int, default=5)
    a = ap.parse_args()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    norm = lambda sp, k: pl.scan_parquet(find(a.input, f"{sp}_source{k}.parquet", "normalised"))
    split = pl.read_parquet(find(a.input, "g25_split.parquet"))
    gt = (pl.scan_parquet(find(a.input, "train_ground_truth.parquet"))
          .select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
          .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")).collect())
    val_ids = split.filter(pl.col("role") == "val").select(s1="source1_entity_id")
    fit_ids = split.filter(pl.col("role") != "val").select(s1="source1_entity_id")
    countries = norm("train", 1).select(pl.col("country").unique()).collect()["country"].sort().to_list()

    wides, s1_attr, pool_attr, s1x, poolx, s1s, sizes, confs, raw = [], [], [], [], [], [], {}, [], []
    nb_all: dict[str, set[str]] = {}
    for country in countries:
        cc = pl.col("country") == country
        maps = state_maps(pl.concat([norm(sp, k).filter(cc).select("city", "dept", "state").collect() for sp in ("train", "test") for k in (1, 2, 3)]))
        s1 = fill_states(norm("train", 1).filter(cc).select(COLS).collect(), maps)
        pool = fill_states(pl.concat([norm("train", k).filter(cc).select(COLS).collect() for k in (2, 3)]), maps)
        sizes[country] = pool.height
        # labels: true pairs of non-validation S1 only
        lab = (gt.join(fit_ids, on="s1", how="semi").join(s1.select(s1="entity_id", s1_state="state"), on="s1")
               .join(pool.select(cand="entity_id", c_state="state"), on="cand"))
        conf = learn_confusable(lab.select("s1_state", "c_state"))
        confs.append(conf.with_columns(country=pl.lit(country)))
        nb = neighbours(conf)
        for st, other in nb.items():
            nb_all.setdefault(st, set()).update(other)
        log(f"{country}: {s1.height:,} S1, {pool.height:,} pool; confusable {conf.rows()}")
        long = pl.read_parquet(find(a.input, f"piece_train_{country}_0of1.parquet"))
        queried = pl.concat([val_ids, long.select("s1").unique()]).unique().join(s1.select(s1="entity_id"), on="s1", how="semi")
        wanted = s1["entity_id"].is_in(queried["s1"].implode()).to_numpy()
        t0 = time.time()
        xs = cross_state(s1, pool, wanted, nb, a.k, a.m)
        t1 = time.time()
        em = empty_address(s1, pool, wanted, a.m)
        log(f"{country}: cross-state {t1 - t0:.0f}s, {xs.height:,} rows; empty-address {time.time() - t1:.0f}s, {em.height:,} rows")
        ex = pl.concat([xs, em])
        ex = ex.with_columns(s1=pl.Series(s1["entity_id"].to_numpy()[ex["qi"].to_numpy()], dtype=pl.String),
                             cand=pl.Series(pool["entity_id"].to_numpy()[ex["pi"].to_numpy()], dtype=pl.String)).drop("qi", "pi")
        ex.write_parquet(out / f"extra_{country}.parquet")
        w = to_wide(long.filter(pl.col("scope") == "state"))
        del long
        w = merge(w.filter(rule(**UNIONS["u50"])), widen(ex))
        wides.append(w)
        keep_p, keep_s = w.select(entity_id="cand").unique(), queried.rename({"s1": "entity_id"})
        nn = s1.group_by("core_name").agg(f_s1_name_n=pl.len())
        at = ["entity_id", "core_name", "addr_norm", "city", "state"]
        s1_attr.append(s1.join(keep_s, on="entity_id", how="semi").select(at))
        pool_attr.append(pool.join(keep_p, on="entity_id", how="semi").select(at))
        s1x.append(s1.join(keep_s, on="entity_id", how="semi").join(nn, on="core_name", how="left").select(s1="entity_id", s1_legal="legal", f_s1_name_n="f_s1_name_n"))
        poolx.append(pool.join(keep_p, on="entity_id", how="semi").select(
            cand="entity_id", p_legal="legal", f_addr_empty=(pl.col("addr_norm").fill_null("") == "").cast(pl.Int8)))
        s1s.append(s1.select(s1="entity_id", country="country").join(val_ids, on="s1", how="semi"))
        # facts about the true validation matches, for the group table
        raw.append(gt.join(s1s[-1], on="s1").join(s1.select(s1="entity_id", s1_state="state"), on="s1").join(
            pool.select(cand="entity_id", m_name="business_name", m_addr="addr_norm", m_state="state"), on="cand", how="left"))
        log(f"{country}: starting list {w.height:,} pairs ({w.filter(pl.col('rank_name').is_null() & pl.col('rank_name_city').is_null() & pl.col('rank_name_addr').is_null() & pl.col('rank_reverse').is_null() & pl.col('rank_rare').is_null()).height:,} new)")
        del s1, pool, w, xs, em, ex
    pl.concat(confs).write_csv(out / "confusable_states.csv")
    s1_attr, pool_attr, s1x, poolx, s1s, truth = (pl.concat(x) for x in (s1_attr, pool_attr, s1x, poolx, s1s, raw))
    wide = pl.concat(wides, how="diagonal_relaxed")
    del wides
    wide = add_list_features(wide.join(gt.with_columns(is_match=pl.lit(True)), on=KEY, how="left").with_columns(pl.col("is_match").fill_null(False)))
    wide = wide.sort(KEY)

    X = lambda d: (lambda f: np.hstack([matrix(f), extra_matrix(f, nb_all, s1x, poolx)]))(features(d, s1_attr, pool_attr))
    va = wide.join(val_ids, on="s1", how="semi", maintain_order="left")
    tr = training_rows(wide.join(val_ids, on="s1", how="anti", maintain_order="left"), PRUNER_TRAIN_MAX)
    assert tr.join(val_ids, on="s1", how="semi").height == 0, "pruner train S1 overlap validation S1"
    del wide
    log(f"pruner: {tr.height:,} train rows ({tr['is_match'].mean():.3f} positive, {tr['s1'].n_unique():,} S1), {va.height:,} val rows")
    y = tr["is_match"].to_numpy()
    Xt = X(tr)
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50,
                                           l2_regularization=1.0, random_state=SEED).fit(Xt, y)
    del Xt, tr
    pv = np.concatenate([model.predict_proba(X(va[lo:lo + FEATURE_CHUNK]))[:, 1] for lo in range(0, va.height, FEATURE_CHUNK)])
    with open(out / "pruner_v4.pkl", "wb") as f:
        pickle.dump({"model": model, "features": feature_cols() + EXTRA_FEATURES, "union": UNIONS["u50"], "limits": LIMITS,
                     "neighbours": {k: sorted(v) for k, v in nb_all.items()}}, f)
    va.with_columns(p_v4=pl.Series(pv)).write_parquet(out / "val_candidates_v4.parquet")
    log("pruner trained, validation scored")

    base = va.select("scope", *KEY)
    half = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2
    tune, rep = s1s.filter(half == 0), s1s.filter(half == 1)
    on = lambda ids: truth.select(KEY).join(ids, on="s1", how="semi")
    rows = []
    for tau in (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.2):
        for cap in (None, 7, 10, 12, 15, 20):
            r = list_stats(prune(base, pv, tau, cap).select(KEY), on(tune), tune, sizes).filter(pl.col("country") == "ALL").row(0, named=True)
            rows.append({"tau": tau, "cap": cap, **r})
    curve = pl.DataFrame(rows, schema_overrides={"cap": pl.Int64})
    curve.write_csv(out / "curve_v4.csv")
    lists = {"v4 starting list (no pruner)": (None, None, base.select(KEY))}
    for tg in TARGETS:
        c = curve.filter(pl.col("avg") <= tg).sort("recall", "avg", descending=[True, False])
        if c.height:
            b = c.row(0, named=True)
            lists[f"v4 <= {tg}"] = (b["tau"], b["cap"], prune(base, pv, b["tau"], b["cap"]).select(KEY))
    old = sorted(a.input.rglob("val_candidates.parquet"))
    if old:
        o = pl.scan_parquet(old[0]).filter((pl.col("scope") == "state") & pl.col("p_u50").is_not_null()).select("scope", *KEY, "p_u50").collect()
        lists["v3 default (paired)"] = (0.01, 10, prune(o.drop("p_u50"), o["p_u50"].to_numpy(), 0.01, 10).select(KEY))
        del o
    ops = pl.concat([list_stats(d, on(rep), rep, sizes).with_columns(list=pl.lit(n), tau=pl.lit(t, pl.Float64), cap=pl.lit(c, pl.Int64))
                     for n, (t, c, d) in lists.items()]).select("list", "tau", "cap", "country", "recall", "avg", "median", "p95", "empty_share")
    ops.write_csv(out / "operating_points_v4.csv")

    conf_pairs = pl.DataFrame([(x, z) for x in nb_all for z in nb_all[x]], schema={"s1_state": pl.String, "m_state": pl.String}, orient="row")
    g = truth.join(rep.select("s1"), on="s1", how="semi").join(conf_pairs.with_columns(conf=pl.lit(True)), on=["s1_state", "m_state"], how="left")
    empty = pl.col("m_addr").fill_null("") == ""
    script = pl.col("m_name").str.contains(NON_LATIN)
    groups = {"empty address": empty, "confusable states": pl.col("conf").fill_null(False),
              "other state mismatch": pl.col("conf").is_null() & pl.col("m_state").is_not_null() & (pl.col("m_state") != pl.col("s1_state")),
              "Indian script, address present": script & ~empty, "Latin, address present": ~script & ~empty}
    rows = []
    for n, (_, _, d) in lists.items():
        h = g.join(d.with_columns(hit=pl.lit(1)), on=KEY, how="left").with_columns(pl.col("hit").fill_null(0))
        rows += [{"list": n, "group": gn, **r} for gn, e in groups.items()
                 for r in h.filter(e).group_by("country").agg(true_pairs=pl.len(), recall=pl.col("hit").mean()).sort("country").iter_rows(named=True)]
    grp = pl.DataFrame(rows)
    grp.write_csv(out / "groups_v4.csv")
    (out / "config_v4.json").write_text(json.dumps({"k": a.k, "m": a.m, "limits": LIMITS, "extra": EXTRA, "neighbours": {k: sorted(v) for k, v in nb_all.items()},
                                                    "operating_points": {n: {"tau": t, "cap": c} for n, (t, c, _) in lists.items()}}, indent=1))
    (out / "report_v4.md").write_text("\n".join([
        "# Blocking v4 (report half of validation)\n", md(ops) + "\n", "## True-pair recall by group\n",
        md(grp.pivot(on="list", index=["group", "country", "true_pairs"], values="recall")) + "\n",
        "## Confusable states (non-validation train pairs)\n", md(pl.concat(confs)) + "\n"]))
    with pl.Config(tbl_rows=60, tbl_cols=12, fmt_str_lengths=40, tbl_width_chars=180):
        print(ops, grp.pivot(on="list", index=["group", "country", "true_pairs"], values="recall"), sep="\n")
    log("done")


if __name__ == "__main__":
    main()
