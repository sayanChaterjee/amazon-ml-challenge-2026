"""Last step: decide the empty-address records again (CPU, a few minutes).

A record without an address can only be placed by its name, so its score means something else than the score of a full
record. A small LightGBM re-scores the candidate pairs of these records from the matcher and cross-encoder scores, how
well the name fits, and how many S1 share the name. All other pairs keep the blend decision. Trained on the tune half of
the validation S1 (5 folds by S1, threshold on out-of-fold scores), reported on the report half. Compared with the
simpler alternative: only a separate threshold for these records.

  python src/run_second_look.py --input /kaggle/input --out-dir /kaggle/working
Outputs: final_matches.parquet (s1, cand; validation), second_look.md, model/fold<i>.txt, model/config.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

try:
    SRC = Path(__file__).resolve().parent
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    SRC = Path("/tmp/src")
sys.path.insert(0, str(SRC))
from cross_encoder_score import BAND, blend, find, log  # noqa: E402
from selection import f05_table, select, summary  # noqa: E402

W, TAU, MARGIN, SEED = 0.65, 0.65, 0.7, 42
K = ["s1", "cand"]
KEYS = ["k_raw", "k_full", "k_core"]
FEATURES = ["blend", "p", "p_ce", "legal_same", "sim_s1", "gap_blend", "gap_sim_s1", "n_acc", "n_cand", *[f"self_{k}" for k in KEYS], *[f"n_{k}" for k in KEYS]]
PARAMS = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.8,
          "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": SEED, "num_threads": 4}
TAUS = [round(v, 3) for v in np.arange(0.3, 0.91, 0.05)]


def gap(c: str) -> pl.Expr:
    """Lead over the record's best other S1 (negative for all but the best; null when there is no other S1)."""
    top = pl.col(c).max().over("cand")
    first = pl.col(c).rank("ordinal", descending=True).over("cand") == 1
    second = pl.col(c).top_k(2).min().over("cand")
    return pl.when(pl.len().over("cand") == 1).then(None).when(first).then(pl.col(c) - second).otherwise(pl.col(c) - top)


def features(pairs: pl.DataFrame, s1: pl.DataFrame, empty: pl.DataFrame, n_acc: pl.DataFrame) -> pl.DataFrame:
    """pairs: s1, cand, p, p_ce, blend of empty-address records; s1: ALL S1 (s1, country, legal, k_*); empty: cand, country,
    legal, k_*; n_acc: s1, n_acc (accepted records with an address)."""
    from rapidfuzz import fuzz, process
    ren = lambda d, t: d.rename({c: f"{t}_{c}" for c in ("country", "legal", *KEYS)})
    x = pairs.join(ren(s1, "a"), on="s1", how="left").join(ren(empty, "c"), on="cand", how="left").join(n_acc, on="s1", how="left")
    for k in KEYS:
        x = x.join(s1.group_by(c_country="country", **{f"c_{k}": pl.col(k)}).len(f"n_{k}"), on=["c_country", f"c_{k}"], how="left")
    x = x.with_columns(sim_s1=pl.Series(process.cpdist(x["a_k_raw"].to_list(), x["c_k_raw"].to_list(), scorer=fuzz.ratio, workers=-1).astype(np.float32)))
    return x.with_columns(
        pl.col("n_acc", *[f"n_{k}" for k in KEYS]).fill_null(0), n_cand=pl.len().over("cand"), gap_blend=gap("blend"), gap_sim_s1=gap("sim_s1"),
        legal_same=pl.when((pl.col("a_legal") == "") | (pl.col("c_legal") == "")).then(-1).otherwise((pl.col("a_legal") == pl.col("c_legal")).cast(pl.Int32)),
        **{f"self_{k}": pl.col(f"a_{k}") == pl.col(f"c_{k}") for k in KEYS}).select(*K, *FEATURES).sort(K)


def best_owner(x: pl.DataFrame, p: str) -> pl.DataFrame:
    """Each record keeps the S1 with the highest score (ties: smaller s1 id)."""
    return x.select(*K, p=p).sort(["cand", "p", "s1"], descending=[False, True, False]).unique("cand", keep="first", maintain_order=True)


def main() -> None:
    import lightgbm as lgb
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    (a.out_dir / "model").mkdir(parents=True, exist_ok=True)
    one = lambda job, name: next(p for p in sorted(a.input.rglob(name)) if job in p.parts)
    norm = {k: next(p for p in sorted(a.input.rglob(f"train_source{k}.parquet")) if p.parent.name == "normalised") for k in (1, 2, 3)}
    read = lambda k: pl.scan_parquet(norm[k]).with_columns(pl.col("addr_norm", "full_name", "core_name", "legal").fill_null("")).select(
        "entity_id", "country", "legal", "addr_norm", k_raw=pl.col("business_name").str.to_lowercase().str.strip_chars(), k_full="full_name", k_core="core_name")
    s1 = read(1).drop("addr_norm").collect().rename({"entity_id": "s1"})
    empty = pl.concat([read(k).filter(pl.col("addr_norm") == "").drop("addr_norm").collect() for k in (2, 3)]).rename({"entity_id": "cand"})
    val = pl.read_parquet(find(a.input, "g25_split.parquet")).filter(pl.col("role") == "val").select(s1="source1_entity_id").join(s1.select("s1", "country"), on="s1")
    odd = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2 == 1
    tune, rep = val.filter(~odd), val.filter(odd)
    truth = (pl.read_parquet(find(a.input, "train_ground_truth.parquet")).select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
             .join(val, on="s1", how="semi").explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")))

    x = pl.read_parquet(one("model-v5", "val_scores.parquet")).select(*K, "p").join(pl.read_parquet(one("ce-train-v5", "ce_val_candidates.parquet")), on=K, how="left")
    pm = x["p"].cast(pl.Float64).to_numpy()
    x = x.with_columns(blend=pl.Series(blend(pm, np.where((pm > BAND[0]) & (pm < BAND[1]), x["p_ce"].cast(pl.Float64).to_numpy(), np.nan), W)))
    now = select(x.select(*K, p="blend"), tau=TAU, margin=MARGIN).select(K)
    kept = now.join(empty.select("cand"), on="cand", how="anti")  # decisions on records with an address do not change
    pairs = x.join(empty.select("cand"), on="cand", how="semi")
    f = features(pairs, s1, empty, kept.group_by("s1").len("n_acc"))
    y = f.join(truth.with_columns(y=1), on=K, how="left", maintain_order="left")["y"].fill_null(0).to_numpy()
    is_t = f.join(tune.select("s1", t=pl.lit(True)), on="s1", how="left", maintain_order="left")["t"].fill_null(False).to_numpy()
    log(f"{f.height:,} candidate pairs of {f['cand'].n_unique():,} empty-address records, {y.mean():.2f} true")

    X, fold = f.select(FEATURES).cast(pl.Float32).to_numpy(), (f["s1"].hash(seed=SEED) % 5).to_numpy()
    p, imp = np.zeros(len(y)), np.zeros(len(FEATURES))
    for i in range(5):
        tr, oo = is_t & (fold != i), is_t & (fold == i)
        b = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr], feature_name=FEATURES), 300)
        b.save_model(str(a.out_dir / "model" / f"fold{i}.txt"))
        p[oo] = b.predict(X[oo])
        p[~is_t] += b.predict(X[~is_t]) / 5
        imp += b.feature_importance("gain") / 5
    f = f.with_columns(p_new=pl.Series(p))

    res, tabs, finals = [], {}, {}
    ids = empty.select("cand")

    def add(name: str, m: pl.DataFrame, tau: float) -> None:
        finals[name], tabs[name] = m, f05_table(m, truth, rep).sort("s1")
        g = {r["group"]: r["macro_f05"] for r in summary(tabs[name], by="country").iter_rows(named=True)}
        e = m.join(ids, on="cand", how="semi").join(rep, on="s1", how="semi")
        res.append({"variant": name, "tau": tau, "tune": f05_table(m, truth, tune)["f05"].mean(), **g, "precision": tabs[name]["precision"].mean(),
                    "recall": tabs[name]["recall"].mean(), "empty accepted": e.height, "right": e.join(truth, on=K, how="semi").height})
    add("blend", now, TAU)
    for name, col in (("own threshold", "blend"), ("second look", "p_new")):
        o = best_owner(f, col)
        out = lambda t: pl.concat([kept, o.filter(pl.col("p") >= t).select(K)])
        _, tau = max((f05_table(out(t), truth, tune)["f05"].mean(), t) for t in TAUS)
        add(name, out(tau), tau)
    ci = lambda u, v: (lambda d: f"{u} - {v}: {d.mean():+.5f} +- {1.96 * d.std() / len(d) ** 0.5:.5f}")(tabs[u]["f05"].to_numpy() - tabs[v]["f05"].to_numpy())
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=240, float_precision=4):
        text = "\n\n".join(["# Second look at empty-address records (report half)", str(pl.DataFrame(res)), ci("own threshold", "blend"), ci("second look", "blend"),
                            ci("second look", "own threshold"), str(pl.DataFrame({"feature": FEATURES, "gain": imp / imp.sum()}).sort("gain", descending=True))])
    (a.out_dir / "second_look.md").write_text(text + "\n")
    finals["second look"].sort(K).write_parquet(a.out_dir / "final_matches.parquet")
    (a.out_dir / "model" / "config.json").write_text(json.dumps({"features": FEATURES, "tau": res[-1]["tau"], "blend": {"w": W, "tau": TAU, "margin": MARGIN}, "params": PARAMS}, indent=1))
    log("\n" + text)


if __name__ == "__main__":
    main()
