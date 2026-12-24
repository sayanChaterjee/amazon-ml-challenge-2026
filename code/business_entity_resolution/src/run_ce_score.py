"""Score whole candidate tables with a fine-tuned cross-encoder on every available GPU (no labels used).

Pairs are sorted by text length and split over the GPUs. Output per table: ce_<name>.parquet (s1, cand, p_ce).
Usage: python src/run_ce_score.py --input /kaggle/input --out-dir /kaggle/working --tables val_candidates [--side train]
"""
import argparse
import copy
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    sys.path.insert(0, "/tmp/src")
from cross_encoder_score import MAX_LEN, find, log, texts  # noqa: E402


def score_all_gpus(model, tok, a: list[str], b: list[str], batch: int = 512) -> np.ndarray:
    import torch
    n_gpu = torch.cuda.device_count()
    order = np.argsort([-(len(x) + len(y)) for x, y in zip(a, b)])
    chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
    models = [(model if g == 0 else copy.deepcopy(model).to(f"cuda:{g}")).eval() for g in range(n_gpu)]
    toks = [copy.deepcopy(tok) for _ in range(n_gpu)]
    out, errors, t0 = np.full(len(a), np.nan, np.float32), [], time.time()

    def work(g: int) -> None:
        try:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for n, c in enumerate(chunks[g::n_gpu]):
                    enc = toks[g]([a[i] for i in c], [b[i] for i in c], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to(f"cuda:{g}")
                    out[c] = torch.sigmoid(models[g](**enc).logits.float().squeeze(-1)).cpu().numpy()
                    if g == 0 and n % 200 == 0:
                        log(f"  {n * n_gpu * batch:,} / {len(a):,} pairs, {(n + 1) * n_gpu * batch / (time.time() - t0):.0f} pairs/s")
        except Exception as e:
            errors.append(e)

    th = [threading.Thread(target=work, args=(g,)) for g in range(n_gpu)]
    [t.start() for t in th]
    [t.join() for t in th]
    if errors:
        raise errors[0]
    assert np.isfinite(out).all(), "unscored pairs"
    return out


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--tables", nargs="+", default=["val_candidates"])
    ap.add_argument("--side", default="train", help="records of the pairs: train or test files")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    mdir = next(p for p in sorted(a.input.rglob("config.json")) if p.parent.name == "ce_model").parent
    tok, model = AutoTokenizer.from_pretrained(mdir), AutoModelForSequenceClassification.from_pretrained(mdir).to("cuda")
    log(f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}; {mdir}")
    for name in a.tables:
        d = pl.read_parquet(find(a.input, f"{name}.parquet"), columns=["s1", "cand"])
        txt = texts(a.input, a.side, pl.concat([d["s1"], d["cand"]]).unique())
        p = score_all_gpus(model, tok, [txt[x] for x in d["s1"].to_list()], [txt[x] for x in d["cand"].to_list()])
        d.with_columns(p_ce=pl.Series(p)).write_parquet(a.out_dir / f"ce_{name}.parquet")
        log(f"{name}: {d.height:,} pairs scored; quantiles {np.quantile(p, [.05, .25, .5, .75, .95]).round(4).tolist()}")


if __name__ == "__main__":
    main()
