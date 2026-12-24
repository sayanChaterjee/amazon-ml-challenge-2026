"""Blend a matcher's validation scores with the cross-encoder scores and report the result (CPU, about a minute).

p = (1 - w) * p_model + w * p_ce on borderline pairs (cross_encoder_score.BAND), p_model elsewhere. w and tau are
tuned on the tune half (even S1 ids); every reported number is from the report half (odd ids).

  python src/run_blend_v5.py --scores val_scores.parquet --ce ce_val_candidates.parquet --data data_parquet/train
      --split g25_split.parquet [--out blend.md]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from cross_encoder_score import BAND, WS, blend
from selection import f05_table, select, summary

TAUS = [round(x, 3) for x in np.arange(0.30, 0.91, 0.025)]


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("scores", "ce", "data", "split"):
        ap.add_argument(f"--{k}", required=True, type=Path)
    ap.add_argument("--margin", type=float, default=0.7)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    s1c = pl.read_parquet(a.data / "train_source1.parquet", columns=["entity_id", "country"]).rename({"entity_id": "s1"})
    val = (pl.read_parquet(a.split).filter(pl.col("role") == "val").select(s1="source1_entity_id")
           .join(s1c, on="s1", how="left"))
    gt = (pl.scan_parquet(a.data / "train_ground_truth.parquet").select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
          .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")).collect())
    truth = gt.join(val, on="s1", how="semi")
    half = pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2
    tune, rep = val.filter(half == 0), val.filter(half == 1)

    d = pl.read_parquet(a.scores).select("s1", "cand", "p").join(pl.read_parquet(a.ce), on=["s1", "cand"], how="left")
    pm = d["p"].cast(pl.Float64).to_numpy()
    band = (pm > BAND[0]) & (pm < BAND[1])
    pc = np.where(band, d["p_ce"].cast(pl.Float64).fill_null(np.nan).to_numpy(), np.nan)
    lines = [f"{len(d):,} pairs, {band.sum():,} borderline, {int((band & np.isnan(pc)).sum()):,} of them without a cross-encoder score"]
    rows, kept = [], {}
    for w in WS:
        sv = d.select("s1", "cand").with_columns(p=pl.Series(blend(pm, pc, w)))
        f, tau = max((f05_table(select(sv, tau=t, margin=a.margin), truth, tune)["f05"].mean(), t) for t in TAUS)
        kept[w] = select(sv, tau=tau, margin=a.margin)
        g = {r["group"]: r for r in summary(f05_table(kept[w], truth, rep), by="country").iter_rows(named=True)}
        rows.append({"w": w, "tau": tau, "tune": f, **{k: v["macro_f05"] for k, v in g.items()},
                     "precision": g["overall"]["precision"], "recall": g["overall"]["recall"]})
    res = pl.DataFrame(rows)
    best = res.sort("tune", descending=True).row(0, named=True)
    fa = kept[best["w"]].join(rep, on="s1", how="semi").join(truth, on=["s1", "cand"], how="anti")
    none = fa.join(gt, on="cand", how="anti").height
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=220, float_precision=4):
        lines.append(str(res))
    lines.append(f"chosen on the tune half: w {best['w']}, tau {best['tau']} -> report half {best['overall']:.4f}; "
                 f"{fa.height:,} false accepts, {none:,} of them records without any true match")
    print("\n".join(lines))
    if a.out:
        a.out.write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
