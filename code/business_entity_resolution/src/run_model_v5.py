"""Matcher v5: the v4 two-stage LightGBM on candidates v5, with the evidence of the new searches as features.

New features (e_*, from the candidate table, NaN when a search did not find the pair): bi-encoder score, rank, gap and
lead over the record's best other S1; empty-address search score, rank, gap and how many S1 could own the record;
cross-state score and rank; known state confusion. No country, script or language flag.
Everything else is v4: features-v2 (set C) + set features + targeted features + cross-S1 features, stage 1 = 5-fold
out-of-fold by S1 without the pruner's 100k S1, selection tuned on the tune half (even ids), reported on the odd half.
Also: recall and false accepts per group, and a transfer check (both stages trained on one country, scored on the other
with the source country's threshold).

Usage: python src/run_model_v5.py --input /kaggle/input --config /kaggle/input --out-dir /kaggle/working
Outputs: val_scores.parquet (s1, cand, is_match, p), val_scores_<country>.parquet (trained on that country only), model/, report.md, importance.csv.
"""
import argparse
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl

try:
    SRC = Path(__file__).resolve().parent
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    SRC = Path("/tmp/src")
sys.path.insert(0, str(SRC))
from model import feature_sets  # noqa: E402
from pipeline import counts, find, normalised_files, raw_file, records, stage2_frame  # noqa: E402
from run_model_v4 import REPORT, SEED, X_FEATURES, avg, best_sel, cross_features, fit_seeds, log, md, note, score  # noqa: E402
from selection import select, summary  # noqa: E402
from two_stage import PARAMS, fit, fold_of, predict, stage1_oof, stage1_predict  # noqa: E402

KEY = ["s1", "cand"]
NON_LATIN = r"[\p{L}&&[^\p{Latin}]]"
E_COLS = ["score_bi_rev", "rank_bi_rev", "gap_bi_rev", "aux_bi_rev", "score_empty_rev", "rank_empty_rev", "gap_empty_rev",
          "aux_empty_rev", "score_xs_fwd", "score_xs_rev", "rank_xs_rev", "gap_xs_rev", "f_x_state_conf"]
E_FEATURES = [f"e_{c.removeprefix('f_x_')}" for c in E_COLS]


def e_features(cand: pl.DataFrame) -> pl.DataFrame:
    return cand.select(*KEY, *[pl.col(c).cast(pl.Float32).fill_null(float("nan")).alias(e) for c, e in zip(E_COLS, E_FEATURES)])


def group_table(matched: pl.DataFrame, cand: pl.DataFrame, truth: pl.DataFrame, facts: pl.DataFrame, owner: pl.DataFrame) -> pl.DataFrame:
    """Per record group: true pairs, share in the candidate list, share accepted; false accepts by what the record really is."""
    t = (truth.join(facts, on="cand", how="left").join(cand.select(*KEY, inlist=pl.lit(1)), on=KEY, how="left")
         .join(matched.select(*KEY, acc=pl.lit(1)), on=KEY, how="left").with_columns(pl.col("inlist", "acc").fill_null(0)))
    r = t.group_by("group").agg(true_pairs=pl.len(), in_list=pl.col("inlist").mean(), accepted=pl.col("acc").mean())
    f = (matched.join(truth, on=KEY, how="anti").join(facts, on="cand", how="left").join(owner, on="cand", how="left").group_by("group")
         .agg(false_accepts=pl.len(), of_record_without_match=pl.col("owner").is_null().sum()))
    return r.join(f, on="group", how="left").with_columns(pl.col("false_accepts", "of_record_without_match").fill_null(0)).sort("group")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pruner-s1", type=int, default=100_000)
    ap.add_argument("--features-dir", default="/tmp/features", type=Path)
    a = ap.parse_args()
    out = a.out_dir
    (out / "model").mkdir(parents=True, exist_ok=True)
    cfg = json.loads((find(a.config, "best_config.json") if a.config.is_dir() else a.config).read_text())
    params = {k: v for k, v in cfg["lgb_params"].items() if k not in PARAMS or PARAMS[k] != v}

    # ---------------- features-v2 on the new lists (unchanged code)
    if not (a.features_dir / "features_val.parquet").exists():
        subprocess.run([sys.executable, str(SRC / "run_features.py"), "--input", str(a.input), "--out-dir", str(a.features_dir),
                        "--splits", "train", "val"], check=True, env={**os.environ, "PYTHONPATH": str(SRC)})
    rd = lambda name, cols=None: pl.read_parquet(raw_file(a.input, name), columns=cols)
    s1c = rd("train_source1.parquet", ["entity_id", "country"]).rename({"entity_id": "s1"})
    split = rd("g25_split.parquet")
    split = split.filter(pl.col("source1_entity_id").is_in(s1c["s1"].implode()))
    ids = lambda r: split.filter(pl.col("role") == r).select(s1="source1_entity_id")
    pruner_s1 = ids("train").sample(min(a.pruner_s1, ids("train").height), seed=SEED)  # as in run_candidates_v5.py
    val_s1 = ids("val").join(s1c, on="s1", how="left")
    owner = (rd("train_ground_truth.parquet").select(owner="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
             .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")))
    truth = owner.select(s1="owner", cand="cand").join(val_s1.select("s1"), on="s1", how="semi")

    def load(name: str) -> pl.DataFrame:
        c = rd(f"{name}_candidates.parquet")
        f = pl.read_parquet(a.features_dir / f"features_{name}.parquet")
        n = f.height
        f = f.join(e_features(c), on=KEY).join(c.select(*KEY, "is_match"), on=KEY).sort(KEY)
        assert f.height == n == c.height, "features and candidates differ"
        return f

    fall, fva = load("train"), load("val")
    c_feats = feature_sets(fall.columns)["C"] + E_FEATURES
    ftr, fpr = fall.join(pruner_s1, on="s1", how="anti", maintain_order="left"), fall.join(pruner_s1, on="s1", how="semi", maintain_order="left")
    del fall
    assert not ftr.join(val_s1, on="s1", how="semi").height, "validation S1 in the training rows"
    y = ftr["is_match"].cast(pl.Int8).to_numpy()
    log(f"train {ftr.height:,} pairs / {ftr['s1'].n_unique():,} S1; pruner S1 pairs {fpr.height:,}; val {fva.height:,}; {len(c_feats)} stage-1 features")

    # ---------------- stage 1, cross-S1 features, stage-2 frames
    oof, models1 = stage1_oof(ftr.select("s1", *c_feats), y, c_feats, log=log)
    for i, b in enumerate(models1):
        b.save_model(str(out / "model" / f"stage1_fold{i}.txt"), num_iteration=b.best_iteration)
    g1 = np.mean([b.feature_importance("gain") / b.feature_importance("gain").sum() for b in models1], axis=0)
    imp1 = pl.DataFrame({"feature": c_feats, "stage1_gain_share": g1}).sort("stage1_gain_share", descending=True)
    imp1.write_csv(out / "importance_stage1.csv")
    note(f"Stage 1, new features by gain\n\n{md(imp1.filter(pl.col('feature').str.starts_with('e_')))}\n")
    p1_va, p1_pr = stage1_predict(models1, fva, c_feats), stage1_predict(models1, fpr, c_feats)
    norm = normalised_files(a.input)
    cnt = counts(norm)
    s1_rec, c_rec = records(norm, "train", pl.concat([ftr["s1"], fva["s1"]]).unique(), pl.concat([ftr["cand"], fva["cand"]]).unique())

    def frames(tr: pl.DataFrame, p_tr, p_pr, va: pl.DataFrame, p_va) -> tuple[pl.DataFrame, pl.DataFrame]:
        xf = cross_features(pl.concat([d.select(KEY) for d in (tr, fpr, va)]), np.concatenate([p_tr, p_pr, p_va]))
        return (stage2_frame(tr, p_tr, s1_rec, c_rec, cnt, c_feats).hstack(xf.slice(0, tr.height)),
                stage2_frame(va, p_va, s1_rec, c_rec, cnt, c_feats).hstack(xf.slice(tr.height + fpr.height, va.height)))

    X, V = frames(ftr, oof, p1_pr, fva, p1_va)
    fs = list(dict.fromkeys(cfg["features"] + X_FEATURES + E_FEATURES))
    log(f"stage-2 frames {X.shape} {V.shape}, {len(fs)} features")
    m, mv = X.select(fs).to_numpy(), V.select(fs).to_numpy()
    es = fold_of(ftr["s1"], 10, salt=7) == 0
    models2 = fit_seeds(m, y, es, fs, params, range(a.seeds))
    for i, b in enumerate(models2):
        b.save_model(str(out / "model" / f"stage2_lgb_seed{i}.txt"), num_iteration=b.best_iteration)
    g = np.mean([b.feature_importance("gain") / b.feature_importance("gain").sum() for b in models2], axis=0)
    imp = pl.DataFrame({"feature": fs, "gain_share": g}).sort("gain_share", descending=True)
    imp.write_csv(out / "importance.csv")
    pv = avg(models2, mv)

    # ---------------- selection, report half
    half = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2
    s1_tune, s1_rep = val_s1.filter(half == 0), val_s1.filter(half == 1)
    va_pairs = fva.select(KEY)
    tmask = va_pairs["s1"].is_in(s1_tune["s1"].implode()).to_numpy()
    sel, f_tune = best_sel(pv[tmask], va_pairs.filter(pl.Series(tmask)), truth, s1_tune)
    sm = summary(score(pv, va_pairs, truth, s1_rep.select("s1", "country"), sel), by="country")
    note(f"## Matcher v5, {a.seeds} seeds (report half): selection {sel}, tune half {f_tune:.4f}\n\n{md(sm)}\n")
    fva.select(*KEY, "is_match").with_columns(p=pl.Series(pv)).write_parquet(out / "val_scores.parquet")
    note(f"Top features by gain\n\n{md(imp.head(15))}\n\nNew features\n\n{md(imp.filter(pl.col('feature').str.starts_with('e_')))}\n")

    pool = pl.concat([pl.scan_parquet(norm[("train", k)]).select("entity_id", "business_name", "addr_norm")
                      .join(pl.concat([truth.select(entity_id="cand"), fva.select(entity_id="cand")]).unique().lazy(), on="entity_id", how="semi").collect() for k in (2, 3)])
    facts = pool.select(cand="entity_id", group=pl.when(pl.col("addr_norm").fill_null("") == "").then(pl.lit("empty address"))
                        .when(pl.col("business_name").str.contains(NON_LATIN)).then(pl.lit("non-Latin name")).otherwise(pl.lit("other")))
    on_rep = lambda d: d.join(s1_rep.select("s1"), on="s1", how="semi")
    matched = on_rep(select(va_pairs.with_columns(p=pl.Series(pv)), **sel))
    note(f"## Groups (report half)\n\n{md(group_table(matched, on_rep(va_pairs), on_rep(truth), facts, owner))}\n")
    (out / "model" / "model_config.json").write_text(json.dumps({"stage1_features": c_feats, "features": fs, "selection": sel, "seeds": a.seeds, "lgb_params": cfg["lgb_params"]}, indent=1))
    (out / "report.md").write_text("# Matcher v5\n\n" + "\n".join(REPORT))
    del models1, models2
    gc.collect()

    # ---------------- transfer check: both stages see only one country
    ctr = ftr.select("s1").join(s1c, on="s1", how="left", maintain_order="left")["country"].to_numpy()
    cva = va_pairs.join(s1c, on="s1", how="left", maintain_order="left")["country"].to_numpy()
    rows = []
    for src in sorted(set(ctr)):
        on = ctr == src
        ft = ftr.filter(pl.Series(on))
        o1, ms = stage1_oof(ft.select("s1", *c_feats), y[on], c_feats, log=log)
        Xs, Vs = frames(ft, o1, stage1_predict(ms, fpr, c_feats), fva, stage1_predict(ms, fva, c_feats))
        b = fit(Xs.select(fs).to_numpy(), y[on], es[on], fs, seed=SEED + 200, params=params)
        p = predict(b, Vs.select(fs).to_numpy())
        va_pairs.with_columns(p=pl.Series(p)).write_parquet(out / f"val_scores_{src}.parquet")
        k = tmask & (cva == src)
        ssel, _ = best_sel(p[k], va_pairs.filter(pl.Series(k)), truth, s1_tune.filter(pl.col("country") == src))
        for tgt in sorted(set(cva)):
            s = s1_rep.filter(pl.col("country") == tgt).select("s1")
            f1 = lambda pp, ss: score(pp, va_pairs, truth, s, ss)["f05"].mean()
            rows.append({"trained on": src, "scored on": tgt, "tau": ssel["tau"], "f05": f1(p, ssel), "f05 of the full model": f1(pv, sel)})
        log(f"transfer from {src} done")
        del Xs, Vs, ms, b
        gc.collect()
    note(f"## Transfer check (report half)\n\n{md(pl.DataFrame(rows))}\n")
    (out / "report.md").write_text("# Matcher v5\n\n" + "\n".join(REPORT))
    log("done")


if __name__ == "__main__":
    main()
