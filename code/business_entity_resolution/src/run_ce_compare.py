"""Compare cross-encoder base models on the same training pairs (GPU; one worker process per GPU).

Models: distilbert-base-multilingual-cased (Apache-2.0), microsoft/mdeberta-v3-base (MIT).
Training pairs: candidates v5 of train-split S1 (never validation S1, never the pruner's S1). "mix" = 60% pairs with a
pruner probability inside HARD, 40% from the rest; "natural" = a plain random sample.
Arms: every model on all countries, and on one country only (how well does it carry over to an unseen country?).
Every arm scores the same pairs: matcher v5's borderline validation pairs. Output: ce_arms.parquet (s1, cand, is_match,
p, country, group, one column per arm), arms.json (speed, loss, AUC), ce_compare.md. Blending: run_blend_v5.py.

  python src/run_ce_compare.py --input /kaggle/input --out-dir /kaggle/working [--n 100000]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

try:
    SRC = Path(__file__).resolve().parent
except NameError:  # Kaggle notebook: modules are written to /tmp/src
    SRC = Path("/tmp/src")
sys.path.insert(0, str(SRC))
from cross_encoder_score import BAND, MAX_LEN, find, log, texts  # noqa: E402

SEED = 42
HARD = (0.02, 0.98)
WORK = Path("/tmp/ce_compare")
MODELS = {"distil": ("distilbert-base-multilingual-cased", 3e-5, 64), "mdeberta": ("microsoft/mdeberta-v3-base", 2e-5, 32)}
# (arm, model, training set) per GPU, in running order
PLAN = [[("mdeberta_all", "mdeberta", "all"), ("mdeberta_India", "mdeberta", "India")],
        [("mdeberta_US", "mdeberta", "US"), ("distil_all", "distil", "all"), ("distil_India", "distil", "India"),
         ("distil_US", "distil", "US"), ("distil_natural", "distil", "natural")]]
NON_LATIN = r"[\p{L}&&[^\p{Latin}]]"


def mix(d: pl.DataFrame, n: int, seed: int = SEED) -> pl.DataFrame:
    hard = pl.col("p_u50").is_between(*HARD, closed="none")
    h, r = d.filter(hard), d.filter(~hard)
    nh = min(int(0.6 * n), h.height)
    return pl.concat([h.sample(nh, seed=seed), r.sample(min(n - nh, r.height), seed=seed)]).sample(fraction=1.0, shuffle=True, seed=seed)


def length_batches(a: list[str], b: list[str], batch: int, rng: np.random.Generator, pool: int = 50) -> list[np.ndarray]:
    """Shuffled batches of similar text length (sorted inside pools of `pool` batches): less padding, same randomness."""
    order, n = rng.permutation(len(a)), np.array([len(x) + len(y) for x, y in zip(a, b)])
    out = []
    for i in range(0, len(order), batch * pool):
        p = order[i:i + batch * pool]
        p = p[np.argsort(n[p], kind="stable")]
        out += [p[j:j + batch] for j in range(0, len(p), batch)]
    return [out[i] for i in rng.permutation(len(out))]


def load_model(name: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    return tok, AutoModelForSequenceClassification.from_pretrained(name, num_labels=1).float().to("cuda")


def train(model, tok, a, b, y, lr: float, batch: int, amp: bool) -> dict:
    """One epoch, AdamW, 10% warmup, linear decay. Raises FloatingPointError when the loss is not finite."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    batches = length_batches(a, b, batch, np.random.default_rng(SEED))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sch = get_linear_schedule_with_warmup(opt, max(1, len(batches) // 10), len(batches))
    scaler, lossf = torch.amp.GradScaler("cuda", enabled=amp), torch.nn.BCEWithLogitsLoss()
    model.train()
    t0, losses = time.time(), []
    for s, c in enumerate(batches):
        enc = tok([a[i] for i in c], [b[i] for i in c], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logit = model(**enc).logits
        loss = lossf(logit.float().squeeze(-1), torch.tensor(y[c], device="cuda"))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:
            sch.step()
        if s % 50 == 0:
            losses.append(loss.item())
            if not np.isfinite(losses[-1]):
                raise FloatingPointError(f"loss {losses[-1]} at step {s}")
        if s % 500 == 0:
            log(f"    step {s}/{len(batches)} loss {np.mean(losses[-10:]):.4f} ({(s + 1) * batch / (time.time() - t0):.0f} pairs/s)")
    torch.cuda.synchronize()
    return {"train_pairs": len(a), "train_pairs_per_s": len(a) / (time.time() - t0), "last_loss": float(np.mean(losses[-10:])), "fp16": amp}


def predict(model, tok, a, b, amp: bool, batch: int = 256) -> np.ndarray:
    import torch
    model.eval()
    order, out = np.argsort([-(len(x) + len(y)) for x, y in zip(a, b)]), np.full(len(a), np.nan, np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for i in range(0, len(order), batch):
            c = order[i:i + batch]
            enc = tok([a[j] for j in c], [b[j] for j in c], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt").to("cuda")
            out[c] = torch.sigmoid(model(**enc).logits.float().squeeze(-1)).cpu().numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError("scores are not finite")
    return out


def worker(g: int, deadline: float) -> None:
    import torch
    val = pl.read_parquet(WORK / "val.parquet")
    va, vb = val["a"].to_list(), val["b"].to_list()
    took = {}
    for arm, mname, tset in PLAN[g]:
        if took.get(mname, 0) > deadline - time.time():
            log(f"[gpu {g}] {arm}: skipped, no time left")
            continue
        name, lr, batch = MODELS[mname]
        d = pl.read_parquet(WORK / f"train_{tset}.parquet")
        a, b, y = d["a"].to_list(), d["b"].to_list(), d["is_match"].cast(pl.Float32).to_numpy()
        log(f"[gpu {g}] {arm}: {name}, {len(a):,} pairs ({y.mean():.2f} positive)")
        t0 = time.time()
        for amp in (True, False):  # some DeBERTa builds overflow in half precision: then full precision
            torch.manual_seed(SEED)
            tok, model = load_model(name)
            try:
                info = train(model, tok, a, b, y, lr, batch, amp)
                t1 = time.time()
                p = predict(model, tok, va, vb, amp)
                break
            except FloatingPointError as e:
                log(f"[gpu {g}] {arm}: {e}; fp16 {amp}")
                del model
                torch.cuda.empty_cache()
        else:
            raise SystemExit(f"{arm}: not finite in full precision either")
        info |= {"model": name, "trained_on": tset, "score_pairs_per_s": len(va) / (time.time() - t1), "minutes": (time.time() - t0) / 60,
                 "unk_share": float(np.mean([tok.unk_token_id in x for x in tok(va[:2000])["input_ids"]])),
                 "peak_gb": torch.cuda.max_memory_allocated() / 2**30}
        np.save(WORK / f"p_{arm}.npy", p)
        (WORK / f"{arm}.json").write_text(json.dumps(info))
        log(f"[gpu {g}] {arm} done: {info}")
        took[mname] = time.time() - t0
        del model
        torch.cuda.empty_cache()


def prepare(inp: Path, n: int, n_val: int | None) -> pl.DataFrame:
    rd = lambda name, cols=None: pl.read_parquet(find(inp, name), columns=cols)
    s1c = rd("train_source1.parquet", ["entity_id", "country"]).rename({"entity_id": "s1"})
    split = rd("g25_split.parquet")
    split = split.filter(pl.col("source1_entity_id").is_in(s1c["s1"].implode()))
    ids = lambda r: split.filter(pl.col("role") == r).select(s1="source1_entity_id")
    tr_s1 = ids("train").join(ids("train").sample(min(100_000, ids("train").height), seed=SEED), on="s1", how="anti")  # not the pruner's S1
    tc = rd("train_candidates.parquet", ["s1", "cand", "is_match", "p_u50"]).join(tr_s1, on="s1", how="semi").join(s1c, on="s1", how="left").sort("s1", "cand")
    assert tc.height and not tc.join(ids("val"), on="s1", how="semi").height, "validation S1 in the training pairs"
    vs = rd("val_scores.parquet").join(s1c, on="s1", how="left")
    border = pl.col("p").is_between(*BAND, closed="none")
    vc = vs.join(rd("val_candidates.parquet", ["s1", "cand", "p_u50"]), on=["s1", "cand"])
    for lo, hi in ((0.02, 0.98), (0.01, 0.995), (0.0, 0.999)):
        m = pl.col("p_u50").is_between(lo, hi, closed="none")
        log(f"pruner band {lo}-{hi}: {vc.select(m.mean()).item():.3f} of all pairs, {vc.filter(border).select(m.mean()).item():.3f} of the matcher's borderline pairs")
    val = vs.filter(border).sort("s1", "cand")
    if n_val:
        val = val.sample(min(n_val, val.height), seed=SEED).sort("s1", "cand")
    sets = {"all": mix(tc, n), "India": mix(tc.filter(pl.col("country") == "India"), n), "US": mix(tc.filter(pl.col("country") == "US"), n),
            "natural": tc.sample(min(n, tc.height), seed=SEED, shuffle=True)}
    txt = texts(inp, "train", pl.concat([x for d in (*sets.values(), val) for x in (d["s1"], d["cand"])]).unique())
    put = lambda d: d.with_columns(a=pl.Series([txt[x] for x in d["s1"].to_list()]), b=pl.Series([txt[x] for x in d["cand"].to_list()]))
    for k, d in sets.items():
        put(d).write_parquet(WORK / f"train_{k}.parquet")
        log(f"train_{k}: {d.height:,} pairs, {d['is_match'].mean():.2f} positive, India {(d['country'] == 'India').mean():.2f}")
    val = put(val)
    parts = pl.col("b").str.split(" | ")
    val = val.with_columns(group=pl.when(parts.list.get(-2).str.strip_chars() == "").then(pl.lit("empty address"))
                           .when(parts.list.get(0).str.contains(NON_LATIN)).then(pl.lit("non-Latin name")).otherwise(pl.lit("other")))
    val.write_parquet(WORK / "val.parquet")
    return val


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path)
    ap.add_argument("--out-dir", type=Path)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--n-val", type=int)
    ap.add_argument("--max-min", type=float, default=100.0, help="no new arm starts if it would end after this many minutes")
    ap.add_argument("--worker", type=int)
    ap.add_argument("--deadline", type=float)
    a = ap.parse_args()
    if a.worker is not None:
        worker(a.worker, a.deadline)
        return
    t0 = time.time()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    val = prepare(a.input, a.n, a.n_val)
    log(f"{val.height:,} borderline validation pairs, {val['is_match'].mean():.2f} positive")
    procs = [subprocess.Popen([sys.executable, str(SRC / "run_ce_compare.py"), "--worker", str(g), "--deadline", str(t0 + 60 * a.max_min)],
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "TOKENIZERS_PARALLELISM": "true"},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for g in range(2)]
    import threading

    def echo(p):
        for line in p.stdout:
            print(line, end="", flush=True)
    th = [threading.Thread(target=echo, args=(p,)) for p in procs]
    [t.start() for t in th]
    [t.join() for t in th]
    codes = [p.wait() for p in procs]

    # save whatever finished, then fail loudly if a worker failed
    from sklearn.metrics import roc_auc_score
    odd = (val["s1"].str.extract(r"(\d+)$").cast(pl.Int64) % 2 == 1).to_numpy()
    y = val["is_match"].cast(pl.Int8).to_numpy()
    masks = {"overall": odd, **{k: odd & (val["country"] == k).to_numpy() for k in ("India", "US")},
             **{k: odd & (val["group"] == k).to_numpy() for k in ("empty address", "non-Latin name", "other")}}
    auc = lambda p: {k: round(float(roc_auc_score(y[m], p[m])), 4) if 0 < y[m].sum() < m.sum() else None for k, m in masks.items()}
    out, info, rows = val.drop("a", "b"), {}, [{"arm": "matcher v5", **auc(val["p"].to_numpy())}]
    for arm, *_ in [x for g in PLAN for x in g]:
        if (WORK / f"p_{arm}.npy").exists():
            p = np.load(WORK / f"p_{arm}.npy")
            out = out.with_columns(pl.Series(arm, p))
            info[arm] = json.loads((WORK / f"{arm}.json").read_text())
            rows.append({"arm": arm, **auc(p)})
    out.write_parquet(a.out_dir / "ce_arms.parquet")
    (a.out_dir / "arms.json").write_text(json.dumps(info, indent=1))
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, fmt_str_lengths=60):
        rep = (f"# Cross-encoder comparison: {a.n:,} training pairs per arm\n\nAUC on borderline validation pairs, report half\n\n{pl.DataFrame(rows)}\n\n"
               + str(pl.DataFrame([{"arm": k, **{c: v[c] for c in ("minutes", "train_pairs_per_s", "score_pairs_per_s", "last_loss", "fp16", "unk_share", "peak_gb")}} for k, v in info.items()])))
    (a.out_dir / "ce_compare.md").write_text(rep)
    log("\n" + rep)
    assert codes == [0, 0], f"worker exit codes {codes}"


if __name__ == "__main__":
    main()
