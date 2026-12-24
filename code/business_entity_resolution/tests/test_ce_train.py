"""Two CPU processes: sending only the used embedding rows must give the same weights as plain DDP."""
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
SRC = str(Path(__file__).resolve().parents[1] / "src")


def _run(rank, store, out):
    sys.path.insert(0, SRC)
    import torch.distributed as dist
    from transformers import DebertaV2Config, DebertaV2ForSequenceClassification
    from run_ce_train_v5 import sync_rows, wrap
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=2)
    torch.set_num_threads(1)
    res = []
    for rows_only in (False, True):
        torch.manual_seed(0)
        cfg = DebertaV2Config(vocab_size=500, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, num_labels=1,
                              hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, pooler_hidden_size=16, pooler_dropout=0.0, type_vocab_size=0)
        m = DebertaV2ForSequenceClassification(cfg)
        net, emb = wrap(m) if rows_only else (torch.nn.parallel.DistributedDataParallel(m), None)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(7 + rank)
        for _ in range(4):
            x = torch.randint(1, 500, (4, 9), generator=gen)
            opt.zero_grad(set_to_none=True)
            net(input_ids=x, attention_mask=torch.ones_like(x)).logits.pow(2).sum().backward()
            if rows_only:
                sync_rows(emb, x)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        res.append([p.detach().clone() for p in m.parameters()])
    torch.save(res, f"{out}_{rank}.pt")
    dist.destroy_process_group()


def test_row_sync_equals_ddp(tmp_path):
    torch.multiprocessing.spawn(_run, args=(str(tmp_path / "store"), str(tmp_path / "w")), nprocs=2)
    a, b = (torch.load(tmp_path / f"w_{r}.pt") for r in (0, 1))
    for plain, rows, other in zip(a[0], a[1], b[1]):
        assert torch.allclose(plain, rows, atol=1e-6)  # same as plain DDP
        assert torch.equal(rows, other)  # both ranks agree
