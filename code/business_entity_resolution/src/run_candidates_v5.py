"""Candidates v5 for the matcher: v3 searches + phase 1 searches + bi-encoder hits -> retrained pruner -> lists.

Covers every validation S1 and every train-role S1 (300k). The pruner is trained on the same 100k train S1 as before
(their lists are in-sample; the matcher must not train on them). The starting lists (~47M rows) are built and scored
in S1 chunks, so memory stays bounded. tau / cap are chosen on the tune half of validation, reported on the other half.

Usage: python src/run_candidates_v5.py --input /kaggle/input --out-dir /kaggle/working
Inputs: normalised/*.parquet, g25_split.parquet, train_ground_truth.parquet, piece_train_<country>_<i>of<n>.parquet,
bi_train_<country>.parquet (countries without one have no bi-encoder hits).
Outputs: {train,val}_candidates.parquet (blocking columns, extra columns, p_u50 = the new pruner's probability, is_match),
pruner_v5.pkl, curve_v5.csv, operating_points_v5.csv, groups_v5.csv, report_v5.md, config_v5.json.
"""
import argparse
import json
import pickle
import re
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
from blocking_extra import (EXTRA_FEATURES, LIMITS, bi_hits, cross_state, empty_address, extra_matrix, learn_confusable,  # noqa: E402
                            merge, neighbours, widen)
from candidates import SEED, add_list_features, feature_cols, features, list_stats, matrix, prune, rule  # noqa: E402
from run_blocking_eval import FEATURE_CHUNK, NON_LATIN, PRUNER_TRAIN_MAX, UNIONS, find, log, md, to_wide  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

COLS = ["entity_id", "country", "business_name", "core_name", "legal", "city", "addr_norm", "state", "dept"]
AT = ["entity_id", "core_name", "addr_norm", "city", "state"]
KEY = ["s1", "cand"]
TARGETS = (5.0, 6.6, 7.0, 8.0)
KEEP_P = 0.002  # rows below this pruner probability are dropped right after scoring


def piece_files(root: Path, country: str) -> list[Path]:
    fs = sorted(root.rglob(f"piece_train_{country}_*of*.parquet"))
    ids = [re.search(r"_(\d+)of(\d+)\.parquet$", f.name).groups() for f in fs]
    if len({n for _, n in ids}) != 1 or sorted(int(i) for i, _ in ids) != list(range(int(ids[0][1]))):
        raise RuntimeError(f"pieces for {country} incomplete or mixed: {fs}")
    return fs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tmp", default="/tmp/start", type=Path)
    ap.add_argument("--chunks", type=int, default=6, help="S1 chunks per country")
    ap.add_argument("--pruner-s1", type=int, default=100_000)
    ap.add_argument("--default-target", type=float, default=7.0)
    a = ap.parse_args()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    a.tmp.mkdir(parents=True, exist_ok=True)
    norm = lambda sp, k: pl.scan_parquet(find(a.input, f"{sp}_source{k}.parquet", "normalised"))
    split = pl.read_parquet(find(a.input, "g25_split.parquet"))
    gt = (pl.scan_parquet(find(a.input, "train_ground_truth.parquet"))
          .select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
          .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")).collect())
    present = norm("train", 1).select(s1="entity_id", country="country").collect()
    ids = lambda r: split.filter((pl.col("role") == r) & pl.col("source1_entity_id").is_in(present["s1"].implode())).select(s1="source1_entity_id")
    val_ids, trn_ids = ids("val"), ids("train")
    pruner_ids = trn_ids.sample(min(a.pruner_s1, trn_ids.height), seed=SEED)  # the same sample as blocking v3 / model v4
    fit_ids = split.filter(pl.col("role") != "val").select(s1="source1_entity_id")
    queried = pl.concat([val_ids, trn_ids])
    assert pruner_ids.join(val_ids, on="s1", how="semi").height == 0

    s1_attr, pool_attr, s1x, poolx, truth, sizes, starts, nb_all = [], [], [], [], [], {}, [], {}
    for country in present["country"].unique().sort().to_list():
        cc = pl.col("country") == country
        maps = state_maps(pl.concat([norm(sp, k).filter(cc).select("city", "dept", "state").collect() for sp in ("train", "test") for k in (1, 2, 3)]))
        s1 = fill_states(norm("train", 1).filter(cc).select(COLS).collect(), maps)
        pool = fill_states(pl.concat([norm("train", k).filter(cc).select(COLS).collect() for k in (2, 3)]), maps)
        sizes[country] = pool.height
        lab = (gt.join(fit_ids, on="s1", how="semi").join(s1.select(s1="entity_id", s1_state="state"), on="s1")
               .join(pool.select(cand="entity_id", c_state="state"), on="cand"))
        nb = neighbours(learn_confusable(lab.select("s1_state", "c_state")))
        del lab
        for st, other in nb.items():
            nb_all.setdefault(st, set()).update(other)
        wanted = s1["entity_id"].is_in(queried["s1"].implode()).to_numpy()
        log(f"{country}: {s1.height:,} S1 ({wanted.sum():,} queried), {pool.height:,} pool; confusable {nb}")
        t0 = time.time()
        xs = cross_state(s1, pool, wanted, nb, 50, 5)
        t1 = time.time()
        ex = pl.concat([xs, empty_address(s1, pool, wanted, 5)])
        log(f"{country}: cross-state {t1 - t0:.0f}s, empty-address {time.time() - t1:.0f}s, {ex.height:,} rows")
        ex = ex.with_columns(s1=pl.Series(s1["entity_id"].to_numpy()[ex["qi"].to_numpy()], dtype=pl.String),
                             cand=pl.Series(pool["entity_id"].to_numpy()[ex["pi"].to_numpy()], dtype=pl.String)).drop("qi", "pi")
        bf = sorted(a.input.rglob(f"bi_train_{country}.parquet"))
        if bf:
            bi = bi_hits(pl.read_parquet(bf[0])).join(queried, on="s1", how="semi")
            ex = pl.concat([ex, bi.select(ex.columns)])
            log(f"{country}: {bi.height:,} bi-encoder hits")
        exw = widen(ex)
        files, chunk_of = piece_files(a.input, country), lambda c: pl.col("s1").hash(seed=SEED) % a.chunks == c
        for c in range(a.chunks):
            long = pl.concat([pl.scan_parquet(f) for f in files]).filter((pl.col("scope") == "state") & chunk_of(c)).collect()
            w = merge(to_wide(long).filter(rule(**UNIONS["u50"])), exw.filter(chunk_of(c)))
            del long
            w = w.join(gt.with_columns(is_match=pl.lit(True)), on=KEY, how="left").with_columns(pl.col("is_match").fill_null(False))
            starts.append(a.tmp / f"start_{country}_{c}.parquet")
            add_list_features(w).sort(KEY).write_parquet(starts[-1])
            log(f"{country} chunk {c}: {w.height:,} starting pairs, {w['s1'].n_unique():,} S1")
            del w
        used = pl.concat([pl.scan_parquet(f).select(entity_id="cand") for f in starts if country in f.name]).unique().collect(engine="streaming")
        nn = s1.group_by("core_name").agg(f_s1_name_n=pl.len())
        sq = s1.filter(pl.Series(wanted))
        s1_attr.append(sq.select(AT))
        s1x.append(sq.join(nn, on="core_name", how="left").select(s1="entity_id", s1_legal="legal", f_s1_name_n="f_s1_name_n"))
        pu = pool.join(used, on="entity_id", how="semi")
        pool_attr.append(pu.select(AT))
        poolx.append(pu.select(cand="entity_id", p_legal="legal", f_addr_empty=(pl.col("addr_norm").fill_null("") == "").cast(pl.Int8)))
        truth.append(gt.join(sq.select(s1="entity_id", country="country"), on="s1").join(val_ids, on="s1", how="semi").join(
            pool.select(cand="entity_id", m_name="business_name", m_addr="addr_norm"), on="cand", how="left"))
        del s1, pool, pu, sq, ex, exw, xs, used
    s1_attr, pool_attr, s1x, poolx, truth = (pl.concat(x) for x in (s1_attr, pool_attr, s1x, poolx, truth))
    X = lambda d: (lambda f: np.hstack([matrix(f), extra_matrix(f, nb_all, s1x, poolx)]))(features(d, s1_attr, pool_attr))

    # ---- pruner: all positives + a seeded sample of negatives of its 100k S1
    tr = pl.concat([pl.scan_parquet(f).join(pruner_ids.lazy(), on="s1", how="semi").collect() for f in starts], how="diagonal_relaxed")
    n_pos = int(tr["is_match"].sum())
    if tr.height > PRUNER_TRAIN_MAX:
        tr = pl.concat([tr.filter("is_match"), tr.filter(~pl.col("is_match")).sort(KEY).sample(PRUNER_TRAIN_MAX - n_pos, seed=SEED)])
    y = tr["is_match"].to_numpy()
    Xt = X(tr)
    log(f"pruner: {len(y):,} rows ({y.mean():.3f} positive, {tr['s1'].n_unique():,} S1), {Xt.shape[1]} features")
    del tr
    model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=50,
                                           l2_regularization=1.0, random_state=SEED).fit(Xt, y)
    del Xt
    with open(out / "pruner_v5.pkl", "wb") as f:
        pickle.dump({"model": model, "features": feature_cols() + EXTRA_FEATURES, "union": UNIONS["u50"], "limits": LIMITS,
                     "neighbours": {k: sorted(v) for k, v in nb_all.items()}}, f)
    kept, start_val = [], []
    for f in starts:
        d = pl.read_parquet(f)
        start_val.append(d.join(val_ids, on="s1", how="semi").select(KEY))
        p = np.concatenate([model.predict_proba(X(d[lo:lo + FEATURE_CHUNK]))[:, 1] for lo in range(0, d.height, FEATURE_CHUNK)])
        kept.append(d.with_columns(p_u50=pl.Series(p)).filter(pl.col("p_u50") >= KEEP_P))
        log(f"scored {f.name}: {d.height:,} -> {kept[-1].height:,}")
        del d
    x = pl.concat(kept, how="diagonal_relaxed").sort(KEY)
    del kept
    x = x.with_columns(f_x_state_conf=pl.Series(extra_state(x, s1_attr, pool_attr, nb_all)))

    # ---- operating point
    va = x.join(val_ids, on="s1", how="semi", maintain_order="left")
    s1s = present.join(val_ids, on="s1", how="semi")
    half = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2
    tune, rep = s1s.filter(half == 0), s1s.filter(half == 1)
    on = lambda i: truth.select(KEY).join(i, on="s1", how="semi")
    base, pv = va.select("scope", *KEY), va["p_u50"].to_numpy()
    rows = []
    for tau in (0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1):
        for cap in (10, 12, 15, 20):
            rows.append({"tau": tau, "cap": cap, **list_stats(prune(base, pv, tau, cap).select(KEY), on(tune), tune, sizes).filter(pl.col("country") == "ALL").row(0, named=True)})
    curve = pl.DataFrame(rows)
    curve.write_csv(out / "curve_v5.csv")
    lists, ops = {"starting list": (None, None, pl.concat(start_val))}, {}
    for tg in TARGETS:
        c = curve.filter(pl.col("avg") <= tg).sort("recall", "avg", descending=[True, False])
        if c.height:
            b = c.row(0, named=True)
            ops[tg] = (b["tau"], b["cap"])
            lists[f"<= {tg}"] = (b["tau"], b["cap"], prune(base, pv, b["tau"], b["cap"]).select(KEY))
    tab = pl.concat([list_stats(d, on(rep), rep, sizes).with_columns(list=pl.lit(n), tau=pl.lit(t, pl.Float64), cap=pl.lit(c, pl.Int64))
                     for n, (t, c, d) in lists.items()]).select("list", "tau", "cap", "country", "recall", "avg", "median", "p95", "empty_share")
    tab.write_csv(out / "operating_points_v5.csv")
    empty, script = pl.col("m_addr").fill_null("") == "", pl.col("m_name").str.contains(NON_LATIN)
    groups = {"empty address": empty, "non-Latin, address present": script & ~empty, "Latin, address present": ~script & ~empty}
    g = truth.join(rep.select("s1"), on="s1", how="semi")
    rows = [{"list": n, "group": gn, **r} for n, (_, _, d) in lists.items() for gn, e in groups.items()
            for r in g.join(d.with_columns(hit=pl.lit(1)), on=KEY, how="left").with_columns(pl.col("hit").fill_null(0)).filter(e)
            .group_by("country").agg(true_pairs=pl.len(), recall=pl.col("hit").mean()).sort("country").iter_rows(named=True)]
    grp = pl.DataFrame(rows).pivot(on="list", index=["group", "country", "true_pairs"], values="recall")
    grp.write_csv(out / "groups_v5.csv")

    tau, cap = ops.get(a.default_target) or list(ops.values())[-1]
    final = prune(x, x["p_u50"].to_numpy(), tau, cap).drop("p_keep").sort(KEY)
    for name, i in (("train", trn_ids), ("val", val_ids)):
        d = final.join(i, on="s1", how="semi", maintain_order="left")
        d.write_parquet(out / f"{name}_candidates.parquet")
        log(f"{name}_candidates: {d.height:,} pairs, {d['s1'].n_unique():,} S1, {d['is_match'].mean():.3f} positive")
    (out / "config_v5.json").write_text(json.dumps({"tau": tau, "cap": cap, "limits": LIMITS, "ops": {str(k): v for k, v in ops.items()}, "union": UNIONS["u50"],
                                                    "neighbours": {k: sorted(v) for k, v in nb_all.items()}}, indent=1))
    (out / "report_v5.md").write_text("\n".join([f"# Candidates v5 (report half; matcher lists use tau {tau}, cap {cap})\n", md(tab), "\n## Recall by group\n", md(grp), ""]))
    log("done\n" + md(tab) + "\n\n" + md(grp))


def extra_state(x: pl.DataFrame, s1_attr: pl.DataFrame, pool_attr: pl.DataFrame, nb: dict[str, set[str]]) -> np.ndarray:
    """1 if the two records carry different states that are known to be confused, else 0."""
    pairs = pl.DataFrame([(a, b, 1) for a in nb for b in nb[a]], schema={"qs": pl.String, "ps": pl.String, "v": pl.Int8}, orient="row")
    return (x.select(KEY).join(s1_attr.select(s1="entity_id", qs="state"), on="s1", how="left", maintain_order="left")
            .join(pool_attr.select(cand="entity_id", ps="state"), on="cand", how="left", maintain_order="left")
            .join(pairs, on=["qs", "ps"], how="left", maintain_order="left")["v"].fill_null(0).to_numpy())


if __name__ == "__main__":
    main()
