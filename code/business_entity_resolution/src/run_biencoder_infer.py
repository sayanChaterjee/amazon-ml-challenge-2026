"""Bi-encoder reverse search with the saved fine-tuned model, for the train and the test side (phase 3; Kaggle GPU).

Every S2/S3 record with a non-Latin name searches ALL S1 of its country and side; the top --k are kept for every S1
(no filter on queried S1), so any later step can use them. No training and no labels here. Each side is saved as
soon as it is done: bi_<side>_<country>.parquet (s1, cand, method, score, rank, best).

Usage: python src/run_biencoder_infer.py --input /kaggle/input --out-dir /kaggle/working --sides train test
"""
import argparse
import json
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
from run_biencoder import MIN_RECORDS, NON_LATIN, encode, find, hits, log, text  # noqa: E402


def topk_all_gpus(Q: np.ndarray, P: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k cosine of every Q row against P; the Q rows are split over all GPUs."""
    import torch
    torch.cuda.empty_cache()
    k, n_gpu = min(k, len(P)), torch.cuda.device_count()
    v, i, errors = np.zeros((len(Q), k), np.float32), np.zeros((len(Q), k), np.int64), []

    def work(g: int) -> None:
        try:
            Pt = torch.from_numpy(P).to(f"cuda:{g}").float()
            for s in range(g * chunk, len(Q), chunk * n_gpu):
                x = torch.topk(torch.from_numpy(Q[s:s + chunk]).to(f"cuda:{g}").float() @ Pt.T, k, dim=1)
                v[s:s + chunk], i[s:s + chunk] = x.values.cpu().numpy(), x.indices.cpu().numpy()
        except Exception as e:
            errors.append(e)

    th = [threading.Thread(target=work, args=(g,)) for g in range(n_gpu)]
    [t.start() for t in th]
    [t.join() for t in th]
    if errors:
        raise errors[0]
    return v, i


def main() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--sides", nargs="+", default=["train", "test"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--max-len", type=int, default=80)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    mdir = find(a.input, "model.safetensors", "model").parent
    tok, model = AutoTokenizer.from_pretrained(mdir), AutoModel.from_pretrained(mdir).to("cuda").eval()
    log(f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}; model {mdir}")
    info = {}
    for side in a.sides:
        raw = lambda k: pl.scan_parquet(find(a.input, f"{side}_source{k}.parquet", "normalised")).select("entity_id", "country", "business_name", "business_address")
        pool = pl.concat([raw(k).filter(pl.col("business_name").str.contains(NON_LATIN)).collect() for k in (2, 3)])
        for c in pool.group_by("country").len().filter(pl.col("len") >= MIN_RECORDS)["country"].sort().to_list():
            t0 = time.time()
            cp = pool.filter(pl.col("country") == c).select("entity_id", t=text())
            cs = raw(1).filter(pl.col("country") == c).collect().select("entity_id", t=text())
            S, P = encode(model, tok, cs["t"].to_list(), a.max_len), encode(model, tok, cp["t"].to_list(), a.max_len)
            t1 = time.time()
            v, i = topk_all_gpus(P, S, a.k)
            assert np.isfinite(v).all() and (v[:, 0] > 0).all(), "bad scores"
            h = hits(cp["entity_id"].to_numpy(), cs["entity_id"].to_numpy(), v, i, "bi_rev", False)
            h.write_parquet(a.out_dir / f"bi_{side}_{c}.parquet")
            info[f"{side}_{c}"] = {"s1": cs.height, "records": cp.height, "encode_s": t1 - t0, "search_s": time.time() - t1,
                                   "top1_score_p5_p50_p95": np.quantile(v[:, 0], [.05, .5, .95]).tolist()}
            log(f"{side} {c}: {info[f'{side}_{c}']}")
            (a.out_dir / "bi_infer.json").write_text(json.dumps(info, indent=1))
    log("done")


if __name__ == "__main__":
    main()
