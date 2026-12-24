"""Fine-tune mDeBERTa-v3-base (MIT) as the pair cross-encoder on all GPUs, then score all validation candidates.

Training pairs: a random sample of candidates v5 of train-split S1 (never validation S1, never the pruner's S1).
The step count is cut after WARM steps if the epoch would not fit into --train-min; the learning rate then decays
over the shorter run. Outputs: ce_model/, ce_val_candidates.parquet (s1, cand, p_ce), ce_train.json.

  python src/run_ce_train_v5.py --input /kaggle/input --out-dir /kaggle/working [--n 1360000]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl

try:
    SRC = Path(__file__).resolve().parent
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    SRC = Path("/tmp/src")
sys.path.insert(0, str(SRC))
from cross_encoder_score import BAND, MAX_LEN, find, log, texts  # noqa: E402

MODEL, SEED, LR, BATCH, WARM = "microsoft/mdeberta-v3-base", 42, 2e-5, 64, 300
WORK = Path("/tmp/ce_train")


def lr_scale(step: int, total: int) -> float:
    w = max(1, total // 10)
    return (step + 1) / w if step < w else max(0.0, (total - step) / max(1, total - w))


def batches(n_chars: np.ndarray, size: int, pool: int = 50) -> list[np.ndarray]:
    """Shuffled full batches of similar text length; the same on every rank."""
    rng = np.random.default_rng(SEED)
    order, out = rng.permutation(len(n_chars)), []
    for i in range(0, len(order), size * pool):
        p = order[i:i + size * pool]
        p = p[np.argsort(n_chars[p], kind="stable")]
        out += [p[j:j + size] for j in range(0, len(p) - size + 1, size)]
    return [out[i] for i in rng.permutation(len(out))]


def wrap(model, device_ids=None):
    """DDP without the word embeddings: their gradient (250k x 768) is mostly zero, so sync_rows sends only the used rows."""
    import torch
    emb = model.get_input_embeddings().weight
    name = next(k for k, v in model.named_parameters() if v is emb)
    ddp = torch.nn.parallel.DistributedDataParallel
    ddp._set_params_and_buffers_to_ignore_for_model(model, [name])
    return ddp(model, device_ids=device_ids), emb


def sync_rows(emb, ids) -> None:
    """Average the embedding gradient over the ranks, on the rows of the token ids that any rank used."""
    import torch
    import torch.distributed as dist
    used = torch.zeros(emb.shape[0], dtype=torch.uint8, device=emb.device)
    used[ids.flatten()] = 1
    dist.all_reduce(used, op=dist.ReduceOp.MAX)
    rows = used.nonzero().squeeze(1)
    g = emb.grad[rows]
    dist.all_reduce(g)
    emb.grad[rows] = g / dist.get_world_size()


def worker(out: Path, train_min: float) -> None:
    import torch
    import torch.distributed as dist
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    r, n = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(r)
    torch.manual_seed(SEED)
    if r:
        dist.barrier()  # rank 0 downloads first
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=1).float().cuda()
    if not r:
        dist.barrier()
    net, emb = wrap(model, [r])
    enc = lambda a, b: tok(a, b, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")

    d = pl.read_parquet(WORK / "train.parquet")
    a, b, y = d["a"].to_list(), d["b"].to_list(), d["is_match"].cast(pl.Float32).to_numpy()
    todo = batches((d["a"].str.len_chars() + d["b"].str.len_chars()).to_numpy(), BATCH)
    total = len(todo)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scaler, lossf = torch.amp.GradScaler("cuda"), torch.nn.BCEWithLogitsLoss()
    net.train()
    t0, seen = time.time(), []
    s = 0
    while s < total:
        c = todo[s][r::n]
        for g in opt.param_groups:
            g["lr"] = LR * lr_scale(s, total)
        with torch.autocast("cuda", dtype=torch.float16):
            x = enc([a[i] for i in c], [b[i] for i in c])
            logit = net(**x).logits
        loss = lossf(logit.float().squeeze(-1), torch.tensor(y[c], device="cuda"))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        sync_rows(emb, x["input_ids"])
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        s += 1
        if s % 20 == 0:
            seen.append(loss.item())
            if not np.isfinite(seen[-1]):
                raise FloatingPointError(f"loss {seen[-1]} at step {s}")
        if s == WARM:
            lo = torch.stack([v.detach().double().sum() for v in model.parameters()])
            hi = lo.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            assert torch.equal(lo, hi), "the GPUs hold different weights"
            fit = torch.tensor([int(train_min * 60 / ((time.time() - t0) / WARM))], device="cuda")
            dist.broadcast(fit, 0)
            total = min(total, int(fit))
            if not r:
                log(f"{total:,} of {len(todo):,} steps fit into {train_min} min ({s * BATCH / (time.time() - t0):.0f} pairs/s)")
        if not r and s % 1000 == 0:
            log(f"  step {s:,}/{total:,} loss {np.mean(seen[-50:]):.4f} ({s * BATCH / (time.time() - t0):.0f} pairs/s)")
        if not r and s % 5000 == 0:
            model.save_pretrained(out / "ce_model"); tok.save_pretrained(out / "ce_model")
    if not r:
        model.save_pretrained(out / "ce_model"); tok.save_pretrained(out / "ce_model")
        info = {"model": MODEL, "licence": "mit", "max_len": MAX_LEN, "lr": LR, "batch": BATCH, "train_pairs": s * BATCH,
                "minutes": (time.time() - t0) / 60, "last_loss": float(np.mean(seen[-50:])), "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        (out / "ce_train.json").write_text(json.dumps(info, indent=1))
        log(f"trained: {info}")

    v = pl.read_parquet(WORK / "val.parquet")
    va, vb = v["a"].to_list(), v["b"].to_list()
    order = np.argsort(-(v["a"].str.len_chars() + v["b"].str.len_chars()).to_numpy().astype(np.int64), kind="stable")[r::n]
    p = np.empty(len(order), np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(order), 256):
            c = order[i:i + 256]
            p[i:i + 256] = torch.sigmoid(model(**enc([va[j] for j in c], [vb[j] for j in c])).logits.float().squeeze(-1)).cpu().numpy()
    np.savez(WORK / f"val_{r}.npz", i=order, p=p)
    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--n", type=int, default=1_360_000)
    ap.add_argument("--n-val", type=int)
    ap.add_argument("--train-min", type=float, default=110.0)
    ap.add_argument("--worker", action="store_true")
    a = ap.parse_args()
    if a.worker:
        worker(a.out_dir, a.train_min)
        return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    rd = lambda name, cols=None: pl.read_parquet(find(a.input, name), columns=cols)
    s1c = rd("train_source1.parquet", ["entity_id", "country"]).rename({"entity_id": "s1"})
    split = rd("g25_split.parquet")
    split = split.filter(pl.col("source1_entity_id").is_in(s1c["s1"].implode()))
    ids = lambda role: split.filter(pl.col("role") == role).select(s1="source1_entity_id")
    tr_s1 = ids("train").join(ids("train").sample(min(100_000, ids("train").height), seed=SEED), on="s1", how="anti")  # not the pruner's S1
    tc = rd("train_candidates.parquet", ["s1", "cand", "is_match"]).join(tr_s1, on="s1", how="semi").sort("s1", "cand")
    tr = tc.sample(min(a.n, tc.height), seed=SEED, shuffle=True)
    assert tr.height and not tr.join(ids("val"), on="s1", how="semi").height, "validation S1 in the training pairs"
    va = rd("val_candidates.parquet", ["s1", "cand"]).sort("s1", "cand")
    va = va.sample(min(a.n_val, va.height), seed=SEED) if a.n_val else va
    txt = texts(a.input, "train", pl.concat([x for d in (tr, va) for x in (d["s1"], d["cand"])]).unique())
    for name, d in (("train", tr), ("val", va)):
        d.with_columns(a=pl.Series([txt[x] for x in d["s1"].to_list()]), b=pl.Series([txt[x] for x in d["cand"].to_list()])).write_parquet(WORK / f"{name}.parquet")
    log(f"{tr.height:,} training pairs of {tc.height:,} ({tr['is_match'].mean():.2f} positive), {va.height:,} validation candidates")
    del txt, tc
    import torch
    n_gpu = torch.cuda.device_count()
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={n_gpu}", str(SRC / "run_ce_train_v5.py"),
           "--worker", "--out-dir", str(a.out_dir), "--train-min", str(a.train_min)]
    proc = subprocess.Popen(cmd, env={**os.environ, "OMP_NUM_THREADS": "2", "TOKENIZERS_PARALLELISM": "true"}, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    assert proc.wait() == 0, "training failed"
    p = np.full(va.height, np.nan, np.float32)
    for g in range(n_gpu):
        z = np.load(WORK / f"val_{g}.npz")
        p[z["i"]] = z["p"]
    assert np.isfinite(p).all(), "unscored pairs"
    va = va.with_columns(p_ce=pl.Series(p))
    va.write_parquet(a.out_dir / "ce_val_candidates.parquet")
    from sklearn.metrics import roc_auc_score
    b = rd("val_scores.parquet").filter(pl.col("p").is_between(*BAND, closed="none")).join(va, on=["s1", "cand"])
    b = b.filter(pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2 == 1)
    log(f"AUC on borderline pairs, report half ({b.height:,}): {roc_auc_score(b['is_match'], b['p_ce']):.4f} (DistilBERT 1.43M pairs: 0.9384)")


if __name__ == "__main__":
    main()
