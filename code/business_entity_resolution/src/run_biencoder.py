"""Bi-encoder retrieval for S2/S3 records whose name is not in Latin script (phase 2; Kaggle GPU).

Character n-grams miss many of these records, because the transliteration differs from the S1 spelling. A
multilingual text encoder is fine-tuned on true pairs and compares the raw texts "name | address".
- Leakage: trained only on pairs of S1 with split role "unused" (never validation, never the S1 used by the
  pruner or the matcher), so its scores are out-of-sample for every later step.
- Training: symmetric in-batch softmax. Batches are drawn within a state, so the negatives are local; two
  records of the same S1 in a batch are not negatives of each other.
- Retrieval: exact cosine on the GPU. Reverse: each non-Latin record -> its top S1 among ALL S1 of the country.
  Forward: each queried S1 (validation + pruner train S1) -> its top non-Latin records.
Searches are per country, for every country with enough non-Latin records (no country is named in the code).

Usage: python src/run_biencoder.py --input /kaggle/input --out-dir /kaggle/working --budget-min 50
Outputs: model/, bi_hits_<country>.parquet (s1, cand, method, score, rank, best), bi_report.md, bi_config.json.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

SEED = 42
MODEL = "intfloat/multilingual-e5-base"  # MIT
NON_LATIN = r"[\p{L}&&[^\p{Latin}]]"
MIN_RECORDS = 1000  # non-Latin records a country needs for the search
SCALE = 50.0  # 1 / temperature of the softmax
KEY = ["s1", "cand"]
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def find(root: Path, name: str, parent: str | None = None) -> Path:
    hits = sorted(p for p in root.rglob(name) if parent is None or p.parent.name == parent)
    if not hits:
        raise FileNotFoundError(f"{name} (parent {parent}) not found under {root}")
    return hits[0]


def text(name: str = "business_name", addr: str = "business_address") -> pl.Expr:
    """Model input, the same for both sides ("query: " is e5's prefix for symmetric tasks)."""
    c = lambda x: pl.col(x).fill_null("").str.replace_all(r"\s+", " ").str.strip_chars()
    return pl.concat_str([pl.lit("query: "), c(name), pl.lit(" | "), c(addr)])


def make_batches(pairs: pl.DataFrame, size: int, seed: int) -> list[np.ndarray]:
    """Row indices per batch: shuffled within `bucket` and cut into full batches; the leftovers of all buckets are
    pooled into mixed batches. The batch order is shuffled. An incomplete last batch is dropped."""
    rng = np.random.default_rng(seed)
    b = pairs["bucket"].fill_null("").to_numpy()
    full, rest = [], []
    for v in np.unique(b):
        i = rng.permutation(np.flatnonzero(b == v))
        n = len(i) // size * size
        full += list(i[:n].reshape(-1, size))
        rest.append(i[n:])
    r = rng.permutation(np.concatenate(rest)) if rest else np.empty(0, int)
    full += list(r[:len(r) // size * size].reshape(-1, size))
    return [full[j] for j in rng.permutation(len(full))]


def recall_table(truth: pl.DataFrame, lists: dict[str, pl.DataFrame], n_s1: int) -> pl.DataFrame:
    """truth: s1, cand, group. Recall per group and pairs per S1 (over n_s1) for every candidate list."""
    rows = []
    for n, d in lists.items():
        d = d.select(KEY).unique()
        h = truth.join(d.with_columns(hit=pl.lit(1.0)), on=KEY, how="left").with_columns(pl.col("hit").fill_null(0.0))
        g = dict(h.group_by("group").agg(pl.col("hit").mean()).iter_rows())
        rows.append({"list": n, "pairs_per_s1": d.height / max(n_s1, 1), "all": h["hit"].mean(), **{k: g[k] for k in sorted(g)}})
    return pl.DataFrame(rows)


def md(df: pl.DataFrame) -> str:
    f = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    rows = [" | ".join(df.columns), " | ".join("---" for _ in df.columns)] + [" | ".join(f(v) for v in r) for r in df.iter_rows()]
    return "\n".join(f"| {r} |" for r in rows)


# ---------------------------------------------------------------- model (GPU)

def pool_mean(h, mask):
    import torch
    m = mask.unsqueeze(-1).to(h.dtype)
    return torch.nn.functional.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=1)


def fine_tune(model, tok, pairs: pl.DataFrame, batch: int, lr: float, max_len: int, max_min: float) -> dict:
    """One epoch, or as many batches as fit in max_min (measured on the first steps)."""
    import torch
    from transformers import get_linear_schedule_with_warmup
    torch.manual_seed(SEED)
    a, b, s = pairs["a"].to_list(), pairs["b"].to_list(), pairs["s1"].rank("dense").to_numpy()
    batches = make_batches(pairs, batch, SEED)
    net = torch.nn.DataParallel(model) if torch.cuda.device_count() > 1 else model
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    total, sch, t0, losses = len(batches), None, time.time(), []
    model.train()
    for n, idx in enumerate(batches):
        if n == 20:  # rate known: fix the number of steps, then the schedule
            t0 = time.time()
        if n == 60:
            torch.cuda.synchronize()
            per = (time.time() - t0) / 40
            total = min(len(batches), int(max_min * 60 / per))
            for g in opt.param_groups:
                g["lr"] = lr  # the scheduler takes its base rate from here
            sch = get_linear_schedule_with_warmup(opt, int(0.05 * total), max(total - n, 1))
            log(f"  {batch / per:.0f} pairs/s; {total:,} of {len(batches):,} batches in {total * per / 60:.1f} min")
        if n >= total:
            break
        if sch is None:
            for g in opt.param_groups:
                g["lr"] = lr * (n + 1) / 300
        enc = tok([a[i] for i in idx] + [b[i] for i in idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            h = net(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], return_dict=False)[0]
        e = pool_mean(h.float(), enc["attention_mask"])
        sim = e[:len(idx)] @ e[len(idx):].T * SCALE
        ids = torch.tensor(s[idx].astype(np.int64), device="cuda")
        same = (ids[:, None] == ids[None, :]) & ~torch.eye(len(idx), dtype=torch.bool, device="cuda")
        sim = sim.masked_fill(same, -1e4)
        y = torch.arange(len(idx), device="cuda")
        loss = (torch.nn.functional.cross_entropy(sim, y) + torch.nn.functional.cross_entropy(sim.T, y)) / 2
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update()
        if sch is not None:
            sch.step()
        losses.append(loss.detach())
        if n % 200 == 0:
            log(f"  step {n}/{total} loss {loss.item():.4f}")
    return {"steps": total, "pairs": total * batch, "last_loss": float(torch.stack(losses[-100:]).mean())}


def encode(model, tok, texts: list[str], max_len: int, batch: int = 512) -> np.ndarray:
    """Normalised float16 embeddings; texts sorted by length, split over all GPUs."""
    import copy
    import torch
    n_gpu = torch.cuda.device_count()
    order = np.argsort([-len(t) for t in texts])
    chunks = [order[i:i + batch] for i in range(0, len(order), batch)]
    out = np.zeros((len(texts), model.config.hidden_size), np.float16)
    errors = []

    models = [(model if g == 0 else copy.deepcopy(model).to(f"cuda:{g}")).eval() for g in range(n_gpu)]
    toks = [copy.deepcopy(tok) for _ in range(n_gpu)]  # a fast tokenizer cannot be shared between threads

    def work(g: int) -> None:
        try:
            m, tk = models[g], toks[g]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for c in chunks[g::n_gpu]:
                    enc = tk([texts[i] for i in c], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(f"cuda:{g}")
                    out[c] = pool_mean(m(**enc).last_hidden_state.float(), enc["attention_mask"]).half().cpu().numpy()
        except Exception as e:  # a dead thread must not leave zero vectors behind
            errors.append(e)

    th = [threading.Thread(target=work, args=(g,)) for g in range(n_gpu)]
    [t.start() for t in th]
    [t.join() for t in th]
    if errors:
        raise errors[0]
    return out


def topk(Q: np.ndarray, P: np.ndarray, k: int, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k cosine of every Q row against P (scores, P rows), on one GPU."""
    import torch
    torch.cuda.empty_cache()
    Pt = torch.from_numpy(P).to("cuda").float()
    k = min(k, len(P))
    v, i = [], []
    for s in range(0, len(Q), chunk):
        x = torch.topk(torch.from_numpy(Q[s:s + chunk]).to("cuda").float() @ Pt.T, k, dim=1)
        v.append(x.values.cpu().numpy()); i.append(x.indices.cpu().numpy())
    return np.concatenate(v), np.concatenate(i)


def hits(q_ids: np.ndarray, p_ids: np.ndarray, v: np.ndarray, i: np.ndarray, method: str, q_is_s1: bool) -> pl.DataFrame:
    n, k = v.shape
    q, p = pl.Series(q_ids, dtype=pl.String).gather(np.repeat(np.arange(n), k)), pl.Series(p_ids, dtype=pl.String).gather(i.reshape(-1))
    return pl.DataFrame({"s1": q if q_is_s1 else p, "cand": p if q_is_s1 else q, "method": [method] * (n * k), "score": v.reshape(-1).astype(np.float32),
                         "rank": np.tile(np.arange(1, k + 1), n), "best": np.repeat(v[:, 0], k).astype(np.float32)})


def main() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--budget-min", type=float, default=50, help="wall clock for the whole run; training gets what encoding leaves")
    ap.add_argument("--max-train-min", type=float, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-len", type=int, default=80)
    ap.add_argument("--k-rev", type=int, default=10)
    ap.add_argument("--k-fwd", type=int, default=20)
    a = ap.parse_args()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log(f"{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}")

    raw = lambda k: pl.scan_parquet(find(a.input, f"train_source{k}.parquet", "normalised"))
    cols = ["entity_id", "country", "business_name", "business_address", "state"]
    pool = pl.concat([raw(k).select(cols).filter(pl.col("business_name").str.contains(NON_LATIN)).collect() for k in (2, 3)])
    countries = pool.group_by("country").len().filter(pl.col("len") >= MIN_RECORDS)["country"].sort().to_list()
    pool = pool.filter(pl.col("country").is_in(countries)).with_columns(b=text())
    s1 = raw(1).select(cols).filter(pl.col("country").is_in(countries)).collect().with_columns(a=text())
    split = pl.read_parquet(find(a.input, "g25_split.parquet")).select(s1="source1_entity_id", role="role")
    gt = (pl.scan_parquet(find(a.input, "train_ground_truth.parquet")).select(s1="source1_entity_id", cand=pl.col("matched_entity_ids").str.split(","))
          .explode("cand", empty_as_null=True).filter(pl.col("cand").is_not_null() & (pl.col("cand") != "")).collect())
    pairs = (gt.join(split.filter(pl.col("role") == "unused"), on="s1", how="semi").join(pool.select(cand="entity_id", b="b"), on="cand")
             .join(s1.select(s1="entity_id", a="a", bucket="state"), on="s1").sort("s1", "cand"))
    assert pairs.join(split.filter(pl.col("role") != "unused"), on="s1", how="semi").height == 0
    log(f"countries {countries}; {s1.height:,} S1, {pool.height:,} non-Latin records, {pairs.height:,} training pairs")

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).to("cuda")
    smp = pairs.sample(min(20_000, pairs.height), seed=SEED)
    lens = np.array([len(x) for x in tok(smp["a"].to_list()[:4000] + smp["b"].to_list()[:4000])["input_ids"]])
    t = time.time(); encode(model, tok, smp["b"].to_list(), a.max_len); rate = smp.height / (time.time() - t)
    need = (s1.height + pool.height) / rate / 60
    left = a.budget_min - (time.time() - T0) / 60 - need * 1.15 - 8  # 8 min for the search, evaluation and saving
    train_min = min(a.max_train_min, left)
    log(f"tokens median {np.median(lens):.0f}, p95 {np.quantile(lens, .95):.0f}, truncated {np.mean(lens > a.max_len):.1%}; "
        f"encoding {rate:.0f}/s -> {need:.1f} min for all; training gets {train_min:.1f} min")
    if train_min < 4:
        raise RuntimeError("the budget leaves no time to train; raise --budget-min")

    tr = fine_tune(model, tok, pairs, a.batch, a.lr, a.max_len, train_min)
    log(f"trained: {tr}")
    model.save_pretrained(out / "model"); tok.save_pretrained(out / "model")

    val = split.filter(pl.col("role") == "val").select("s1")
    pf = list(a.input.rglob("piece_train_*_0of1.parquet"))
    queried = pl.concat([val, *[pl.scan_parquet(f).select("s1").unique().collect() for f in pf]]).unique()
    found = []
    for c in countries:
        cs, cp = s1.filter(pl.col("country") == c), pool.filter(pl.col("country") == c)
        t = time.time()
        S, P = encode(model, tok, cs["a"].to_list(), a.max_len), encode(model, tok, cp["b"].to_list(), a.max_len)
        t1 = time.time()
        sid, pid = cs["entity_id"].to_numpy(), cp["entity_id"].to_numpy()
        want = cs["entity_id"].is_in(queried["s1"].implode()).to_numpy()
        rev = hits(pid, sid, *topk(P, S, a.k_rev), "bi_rev", False).join(queried, on="s1", how="semi")
        fwd = hits(sid[want], pid, *topk(S[want], P, a.k_fwd), "bi_fwd", True)
        h = pl.concat([rev, fwd])
        h.write_parquet(out / f"bi_hits_{c}.parquet")
        found.append(h)
        log(f"{c}: encoded in {t1 - t:.0f}s, searched in {time.time() - t1:.0f}s, {h.height:,} hits for {int(want.sum()):,} S1")
    H = pl.concat(found)

    # ---- validation, report half: recall on pairs with a non-Latin candidate, next to blocking v4
    vs = s1.select(s1="entity_id").join(val, on="s1", how="semi").filter(pl.col("s1").str.extract(r"(\d+)$").cast(pl.Int64) % 2 == 1)
    truth = gt.join(vs, on="s1", how="semi").join(pool.select(cand="entity_id", group=pl.lit("non-Latin")), on="cand", how="left").with_columns(pl.col("group").fill_null("Latin"))
    v4 = pl.read_parquet(find(a.input, "val_candidates_v4.parquet"), columns=[*KEY, "p_v4"]).join(vs, on="s1", how="semi")
    cur = v4.filter((pl.col("p_v4") >= 0.01) & (pl.col("p_v4").rank("ordinal", descending=True).over("s1") <= 15)).select(KEY)
    h = H.join(vs, on="s1", how="semi")
    R = lambda m, k: h.filter((pl.col("method") == m) & (pl.col("rank") <= k)).select(KEY)
    lists = {"v4 list": cur, "v4 starting list": v4.select(KEY)}
    for k in (1, 2, 3, 5, 10):
        lists[f"bi reverse top-{k}"] = R("bi_rev", k)
    for k in (5, 10, 20):
        lists[f"bi forward top-{k}"] = R("bi_fwd", k)
    for k in (1, 2, 3):
        lists[f"v4 list + bi reverse top-{k}"] = pl.concat([cur, R("bi_rev", k)])
    lists["v4 list + bi reverse top-3 + forward top-10"] = pl.concat([cur, R("bi_rev", 3), R("bi_fwd", 10)])
    tab = recall_table(truth, lists, vs.height)
    log("done\n" + md(tab))
    info = {"model": MODEL, "train": tr, "encode_per_s": rate, "truncated": float(np.mean(lens > a.max_len)), "args": {k: str(v) for k, v in vars(a).items()}, "minutes": (time.time() - T0) / 60}
    (out / "bi_config.json").write_text(json.dumps(info, indent=1))
    (out / "bi_report.md").write_text(f"# Bi-encoder on non-Latin records (report half, {countries})\n\n{md(tab)}\n\n```\n{json.dumps(info, indent=1)}\n```\n")


if __name__ == "__main__":
    main()
