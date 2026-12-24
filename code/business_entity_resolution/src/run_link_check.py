"""Phase 5 check (CPU): can links between S2 and S3 records place records that the pipeline misses?

Current result: matcher v5 + mDeBERTa blend on validation S1. A record with an address belongs to the validation S1 that
accepted it; records of S1 outside validation have no prediction here, so their true owner stands in (as competitors only).
1. Empty-address records: universe = in-list pairs + (validation S1 that owns an addressed record with the same name).
   A small LightGBM decides them again, once without and once with link features. Trained on the tune half (5 folds by S1,
   threshold on out-of-fold scores), reported on the report half. All other pairs keep the current decision.
2. Records with an address: how many missed ones share name and address with an accepted record, and how often that is right.

  python src/run_link_check.py --input /kaggle/input --out-dir /kaggle/working
"""
import argparse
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

W, TAU, MARGIN, SEED, MAX_OWNERS = 0.65, 0.65, 0.7, 42, 20
K = ["s1", "cand"]
LEVELS = {"raw": pl.col("business_name").str.to_lowercase().str.strip_chars(), "full": pl.col("full_name"), "core": pl.col("core_name")}
KEYS = [f"k_{k}" for k in LEVELS]


def link_table(empty: pl.DataFrame, recs: pl.DataFrame, k: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """recs: addressed records (country, k_*, owner or null). Returns per record name key: owners, unowned; and the (cand, owner, n) links."""
    key = ["country", f"k_{k}"]
    e = empty.select("cand", *key).filter(pl.col(f"k_{k}") != "")
    g = recs.join(e.select(key).unique(), on=key, how="semi").group_by(*key, "owner").len("n")
    per = g.group_by(key).agg(pl.col("owner").drop_nulls().len().alias(f"own_{k}"),
                              pl.col("n").filter(pl.col("owner").is_null()).sum().alias(f"unowned_{k}"), pl.col("n").sum().alias(f"recs_{k}"))
    info = e.join(per, on=key, how="left").select("cand", pl.col(f"own_{k}", f"unowned_{k}", f"recs_{k}").fill_null(0))
    links = (e.join(per.filter(pl.col(f"own_{k}") <= MAX_OWNERS), on=key).join(g.filter(pl.col("owner").is_not_null()), on=key)
             .select("cand", s1="owner", **{f"mine_{k}": pl.col("n")}))
    return info, links


def decide(x: pl.DataFrame, feats: list[str], base: pl.DataFrame, truth: pl.DataFrame, tune: pl.DataFrame, rep: pl.DataFrame):
    import lightgbm as lgb
    is_t = x["tune"].to_numpy()
    X, y = x.select(feats).cast(pl.Float32).to_numpy(), x["y"].to_numpy().astype(int)
    fold = (x["s1"].hash(seed=SEED) % 5).to_numpy()
    p, imp = np.zeros(len(y)), np.zeros(len(feats))
    params = {"objective": "binary", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 50, "feature_fraction": 0.8,
              "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0, "verbose": -1, "seed": SEED, "num_threads": 4}
    for f in range(5):
        tr, oo = is_t & (fold != f), is_t & (fold == f)
        b = lgb.train(params, lgb.Dataset(X[tr], y[tr]), 300)
        p[oo] = b.predict(X[oo])
        p[~is_t] += b.predict(X[~is_t]) / 5
        imp += b.feature_importance("gain")
    s = x.select(K).with_columns(p=pl.Series(p)).sort(["cand", "p", "s1"], descending=[False, True, False]).unique("cand", keep="first", maintain_order=True)
    out = lambda t: pl.concat([base, s.filter(pl.col("p") >= t).select(K)])
    f_t, tau = max((f05_table(out(t), truth, tune)["f05"].mean(), t) for t in [round(v, 3) for v in np.arange(0.3, 0.91, 0.05)])
    tab = f05_table(out(tau), truth, rep).sort("s1")
    kept = s.filter(pl.col("p") >= tau).join(rep, on="s1", how="semi")
    good = kept.join(truth, on=K, how="semi").height
    top = sorted(zip(feats, (imp / imp.sum()).round(3)), key=lambda z: -z[1])[:8]
    return tab, {"tau": tau, "tune": f_t, "report": tab["f05"].mean(), "empty accepted": kept.height, "of them right": good}, top


def main() -> None:
    from rapidfuzz import fuzz, process
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    one = lambda job, name: next(p for p in sorted(a.input.rglob(name)) if job in p.parts)
    norm = {k: next(p for p in sorted(a.input.rglob(f"train_source{k}.parquet")) if p.parent.name == "normalised") for k in (1, 2, 3)}
    cols = ["entity_id", "country", "business_name", "full_name", "core_name", "legal", "addr_norm", "state", "numbers"]
    read = lambda k: pl.scan_parquet(norm[k]).select(cols).with_columns(pl.col("addr_norm", "full_name", "core_name", "legal").fill_null("")).with_columns(
        **{f"k_{n}": e for n, e in LEVELS.items()})
    s1 = read(1).collect().rename({"entity_id": "s1"})
    split = pl.read_parquet(find(a.input, "g25_split.parquet"))
    val = split.filter(pl.col("role") == "val").select(s1="source1_entity_id").join(s1.select("s1", "country"), on="s1")
    odd = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2 == 1
    tune, rep = val.filter(~odd), val.filter(odd)
    gt = (pl.read_parquet(find(a.input, "train_ground_truth.parquet")).select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
          .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")))
    truth = gt.join(val, on="s1", how="semi")

    x = pl.read_parquet(one("model-v5", "val_scores.parquet")).select(*K, "p").join(
        pl.read_parquet(one("ce-train-v5", "ce_val_candidates.parquet")), on=K, how="left")
    pm = x["p"].cast(pl.Float64).to_numpy()
    pc = np.where((pm > BAND[0]) & (pm < BAND[1]), x["p_ce"].cast(pl.Float64).to_numpy(), np.nan)
    x = x.with_columns(blend=pl.Series(blend(pm, pc, W)))
    now = select(x.select(*K, p="blend"), tau=TAU, margin=MARGIN).select(K)
    base_f = f05_table(now, truth, rep).sort("s1")
    log(f"current result, report half: {base_f['f05'].mean():.4f}")

    # owners of all S2/S3 records: predictions for validation S1, the true owner for S1 outside validation
    owner = pl.concat([now.select("cand", owner="s1"), gt.join(val, on="s1", how="anti").join(now, on="cand", how="anti").select("cand", owner="s1")])
    pool = pl.concat([read(k).collect() for k in (2, 3)]).rename({"entity_id": "cand"}).join(owner, on="cand", how="left")
    empty, addressed = pool.filter(pl.col("addr_norm") == ""), pool.filter(pl.col("addr_norm") != "")
    log(f"{empty.height:,} empty-address records, {addressed.height:,} with an address")

    # ---------------- 1. empty addresses
    uni = x.join(empty.select("cand"), on="cand", how="semi").select(*K, "p", "p_ce", "blend")
    infos, recs = empty.select("cand"), addressed.select("country", *KEYS, "owner")
    for k in LEVELS:
        info, links = link_table(empty, recs, k)
        infos = infos.join(info, on="cand", how="left")
        uni = uni.join(links.join(val, on="s1", how="semi"), on=K, how="full", coalesce=True)
        n_s1 = s1.group_by("country", f"k_{k}").len(f"s1_{k}")
        infos = infos.join(empty.select("cand", "country", f"k_{k}").join(n_s1, on=["country", f"k_{k}"], how="left").select("cand", pl.col(f"s1_{k}").fill_null(0)), on="cand", how="left")
    in_list = uni["blend"].is_not_null()
    uni = uni.with_columns(inlist=in_list, **{f"mine_{k}": pl.col(f"mine_{k}").fill_null(0) for k in LEVELS}).join(infos, on="cand", how="left")
    log(f"universe: {uni.height:,} pairs, {int((~in_list).sum()):,} of them found only through links")
    names = lambda d, i, t: d.select(i, "legal", *KEYS).rename({"legal": f"{t}_legal", **{c: f"{t}_{c}" for c in KEYS}})
    uni = uni.join(names(s1, "s1", "a"), on="s1", how="left").join(names(empty, "cand", "c"), on="cand", how="left")
    uni = uni.with_columns(**{f"self_{k}": pl.col(f"a_k_{k}") == pl.col(f"c_k_{k}") for k in LEVELS},
                           legal=pl.when((pl.col("a_legal") == "") | (pl.col("c_legal") == "")).then(-1).otherwise((pl.col("a_legal") == pl.col("c_legal")).cast(pl.Int32)))
    sim = lambda u, v: pl.Series(process.cpdist(u.to_list(), v.to_list(), scorer=fuzz.ratio, workers=-1).astype(np.float32))
    uni = uni.with_columns(sim_s1=sim(uni["a_k_raw"], uni["c_k_raw"]))
    acc = now.join(addressed.select("cand", r_raw="k_raw"), on="cand").select("s1", "r_raw")
    r = uni.select(*K, "c_k_raw").join(acc, on="s1")
    r = r.with_columns(q=sim(r["r_raw"], r["c_k_raw"])).group_by(K).agg(sim_rec=pl.col("q").max(), sim_rec_mean=pl.col("q").mean())
    uni = uni.join(r, on=K, how="left").join(acc.group_by("s1").len("n_acc"), on="s1", how="left").with_columns(pl.col("n_acc").fill_null(0))
    gap = lambda c: (pl.col(c) - pl.when(pl.col(c) == pl.col(c).max().over("cand")).then(pl.col(c).top_k(2).min().over("cand")).otherwise(pl.col(c).max().over("cand")))
    uni = uni.with_columns(pl.col("blend", "p").fill_null(0.0)).with_columns(gap_blend=gap("blend"), gap_sim_s1=gap("sim_s1"), gap_sim_rec=gap("sim_rec"), n_cand=pl.len().over("cand"),
                                                                         **{f"share_{k}": pl.col(f"mine_{k}") / pl.col(f"recs_{k}").clip(1) for k in LEVELS})
    uni = uni.join(truth.with_columns(y=pl.lit(True)), on=K, how="left").with_columns(pl.col("y").fill_null(False)).join(tune.select("s1", tune=pl.lit(True)), on="s1", how="left").with_columns(pl.col("tune").fill_null(False)).sort(K)

    no_link = ["blend", "p", "p_ce", "inlist", "legal", "sim_s1", "gap_blend", "gap_sim_s1", "n_acc", "n_cand", *[f"self_{k}" for k in LEVELS], *[f"s1_{k}" for k in LEVELS]]
    link = ["sim_rec", "sim_rec_mean", "gap_sim_rec", *[f"{c}_{k}" for c in ("mine", "share", "own", "unowned", "recs") for k in LEVELS]]
    missed = truth.join(now, on=K, how="anti").join(rep, on="s1", how="semi").join(empty.select("cand"), on="cand", how="semi")
    lost = missed.join(uni.select(*K, "inlist", *[f"mine_{k}" for k in LEVELS], *[f"own_{k}" for k in LEVELS]), on=K, how="left")
    lines = ["# Phase 5 check\n", f"Current result (report half): {base_f['f05'].mean():.4f}\n", f"Missed empty-address pairs, report half: {missed.height:,}; "
             + "; ".join(f"same {k} name as an accepted record of the right S1: {lost.filter(pl.col(f'mine_{k}') > 0).height:,} (only that S1: {lost.filter((pl.col(f'mine_{k}') > 0) & (pl.col(f'own_{k}') == 1)).height:,})" for k in LEVELS)]
    not_now = uni.join(now, on=K, how="anti")
    tab = []
    for k in LEVELS:
        for lo, hi in ((1, 1), (2, 3), (4, MAX_OWNERS)):
            for self_ in (True, False):
                q = not_now.filter((pl.col(f"mine_{k}") > 0) & pl.col(f"own_{k}").is_between(lo, hi) & (pl.col(f"self_{k}") == self_))
                tab.append({"link": k, "owners": f"{lo}-{hi}", "S1 has the same name": self_, "pairs not accepted now": q.height, "true": int(q["y"].sum()), "share true": q["y"].mean()})
    res, tabs = [], {}
    base = now.join(empty.select("cand"), on="cand", how="anti")
    ne = now.join(empty.select("cand"), on="cand", how="semi").join(rep, on="s1", how="semi")
    res.append({"variant": "current", "tau": TAU, "tune": f05_table(now, truth, tune)["f05"].mean(), "report": base_f["f05"].mean(), "empty accepted": ne.height, "of them right": ne.join(truth, on=K, how="semi").height})
    tops = []
    for name, fs in (("re-judged, no links", no_link), ("re-judged, with links", no_link + link)):
        t, r_, top = decide(uni, fs, base, truth, tune, rep)
        res.append({"variant": name, **r_})
        tabs[name] = t
        tops.append(f"{name}: {top}")
        log(str(r_))
    ci = lambda u, v: (lambda d: f"{d.mean():+.4f} +- {1.96 * d.std() / len(d) ** 0.5:.4f}")(u["f05"].to_numpy() - v["f05"].to_numpy())
    A, B = tabs["re-judged, no links"], tabs["re-judged, with links"]
    cfg = pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, fmt_str_lengths=60, float_precision=4)
    with cfg:
        lines += ["\n## Links among pairs that are not accepted now (both halves)\n", str(pl.DataFrame(tab)), "\n## Result\n", str(pl.DataFrame(res)),
                  f"\nno links - current: {ci(A, base_f)}\nwith links - current: {ci(B, base_f)}\nwith links - no links: {ci(B, A)}\n", *tops,
                  "\nWith links\n", str(summary(B, by="country"))]

    # ---------------- 2. records with an address
    adr = addressed.with_columns(num=pl.col("numbers").cast(pl.List(pl.String)).list.join(" "))
    mine = now.join(adr.select("cand", "country", *KEYS, "addr_norm", "state", "num"), on="cand")
    free = adr.join(now, on="cand", how="anti")
    tab = []
    miss_a = truth.join(now, on=K, how="anti").join(adr.select("cand"), on="cand", how="semi")
    for name, on in {"raw name + address": ["k_raw", "addr_norm"], "core name + address": ["k_core", "addr_norm"], "address only": ["addr_norm"],
                     "raw name + numbers": ["k_raw", "num"], "core name + numbers + state": ["k_core", "num", "state"]}.items():
        q = mine.filter((pl.col("num") != "") & (pl.col("addr_norm") != "")).select("s1", "country", *on).unique().join(free.select("cand", "country", *on), on=["country", *on]).select(K).unique()
        t = q.join(truth, on=K, how="semi").height
        tab.append({"link": name, "pairs not accepted now": q.height, "true": t, "share true": t / max(1, q.height)})
    with cfg:
        lines += [f"\n## Records with an address (both halves): {miss_a.height:,} missed true pairs\n", str(pl.DataFrame(tab))]
    (a.out_dir / "link_check.md").write_text("\n".join(lines))
    log("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
