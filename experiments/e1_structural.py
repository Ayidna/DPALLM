"""E1 - bounding the read count structurally instead of by a penalty.

E0 closed the bandwidth argument for locality penalties: with a top-k per half,
a token's reads sit in a grid of k_row rows by k_col columns, so the number of
distinct rows is fixed by the factorized selection, not by the layout.  The
knob that does change it is k_row itself, which the product-key papers leave at
k_row = k_col = topk.

Lowering k_row bounds the distinct rows by construction.  What is open is what
it costs in recall, and whether, once a token is confined to a single row, a
locality penalty on the second half alone finally buys contiguous runs - the
axis it could not reach when selection was spread over both.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

sys.path.insert(0, "/home/user/dpallm")
from dpallm.pkm import ProductKeyMemory  # noqa: E402


@dataclass
class Config:
    name: str
    k_row: int = 8
    k_col: int = 8
    tau_col_keys: float = 0.0      # key-locality penalty on the second half only
    n: int = 64
    d: int = 64
    topk: int = 8
    n_assoc: int = 4000
    steps: int = 8000
    batch: int = 256
    lr: float = 1e-3
    seed: int = 0


def run(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(1234)
    x = F.normalize(torch.randn(cfg.n_assoc, cfg.d, generator=g), dim=-1)
    y = F.normalize(torch.randn(cfg.n_assoc, cfg.d, generator=g), dim=-1)

    mem = ProductKeyMemory(cfg.d, d_key=cfg.d, n=cfg.n, topk=cfg.topk,
                           k_row=cfg.k_row, k_col=cfg.k_col)
    opt = torch.optim.Adam(mem.parameters(), lr=cfg.lr)

    t0 = time.time()
    for step in range(cfg.steps):
        i = torch.randint(0, cfg.n_assoc, (cfg.batch,))
        pred, _ = mem(x[i], track_usage=(step >= cfg.steps - 200))
        loss = (1.0 - F.cosine_similarity(pred, y[i], dim=-1)).mean()
        if cfg.tau_col_keys:
            loss = loss + cfg.tau_col_keys * mem.locality_loss_keys(halves=(1,))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        preds = torch.cat([mem(x[s:s + 512])[0] for s in range(0, cfg.n_assoc, 512)])
        cos = F.cosine_similarity(preds, y, dim=-1)
        contig = mem.read_contiguity(x[:1000])
    return {**asdict(cfg),
            "recall_90": float((cos > 0.90).float().mean()),
            "mean_cos": float(cos.mean()),
            "dead_fraction": mem.dead_fraction(),
            "usage_entropy": mem.usage_entropy(),
            "key_locality": mem.key_locality(),
            "effective_dim": mem.effective_dim(),
            **contig,
            "seconds": round(time.time() - t0, 1)}


CONDITIONS = [
    Config("k_row8", k_row=8),                    # the papers' setting
    Config("k_row4", k_row=4),
    Config("k_row2", k_row=2),
    Config("k_row1", k_row=1),
    Config("k_row1_colkeys10", k_row=1, tau_col_keys=10.0),
    Config("k_row1_colkeys30", k_row=1, tau_col_keys=30.0),
]


def sweep(seeds=(0, 1, 2), n_assoc=4000, out_path=None):
    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            cfg = Config(**{**asdict(cond), "seed": seed, "n_assoc": n_assoc})
            r = run(cfg)
            rows.append(r)
            print(f"{cfg.name:18s} seed{seed}  recall90 {r['recall_90']:.3f}  "
                  f"rows {r['distinct_rows']:.2f}  segments {r['segments']:.2f}  "
                  f"span {r['row_span']:.1f}  dead {r['dead_fraction']:.3f}  "
                  f"keyloc {r['key_locality']:+.3f}  ({r['seconds']}s)", flush=True)
    if out_path:
        json.dump(rows, open(out_path, "w"), indent=1)
    return rows
