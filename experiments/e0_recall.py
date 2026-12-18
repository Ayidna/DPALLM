"""E0 - the memory layer alone on a pure associative-recall task.

M random address vectors must be mapped to M random target vectors.  Nothing
else is learnable downstream, so the measured capacity is the memory's own.
The question is what a locality penalty on the slot grid costs, and whether it
buys back slot utilisation or compressibility.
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
    tau_val: float = 0.0
    tau_key: float = 0.0
    radius: int = 3
    shuffled_grid: bool = False   # negative control: smooth a random relabelling
    n: int = 64
    d: int = 64
    topk: int = 8
    n_assoc: int = 4000
    steps: int = 3000
    batch: int = 256
    lr: float = 1e-3
    seed: int = 0


def run(cfg: Config, log_every: int = 0) -> dict:
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(1234)          # same data for every config
    x = F.normalize(torch.randn(cfg.n_assoc, cfg.d, generator=g), dim=-1)
    y = F.normalize(torch.randn(cfg.n_assoc, cfg.d, generator=g), dim=-1)

    mem = ProductKeyMemory(cfg.d, d_key=cfg.d, n=cfg.n, topk=cfg.topk)
    perm = torch.randperm(mem.n_slots) if cfg.shuffled_grid else None
    opt = torch.optim.Adam(mem.parameters(), lr=cfg.lr)

    t0 = time.time()
    for step in range(cfg.steps):
        i = torch.randint(0, cfg.n_assoc, (cfg.batch,))
        pred, _ = mem(x[i], track_usage=(step >= cfg.steps - 200))
        task = (1.0 - F.cosine_similarity(pred, y[i], dim=-1)).mean()
        loss = task
        if cfg.tau_val:
            loss = loss + cfg.tau_val * mem.locality_loss_values(cfg.radius, perm)
        if cfg.tau_key:
            loss = loss + cfg.tau_key * mem.locality_loss_keys()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_every and step % log_every == 0:
            print(f"  step {step:5d}  task {task.item():.4f}")

    with torch.no_grad():
        preds = torch.cat([mem(x[s:s + 512])[0] for s in range(0, cfg.n_assoc, 512)])
        cos = F.cosine_similarity(preds, y, dim=-1)
        out = dict(
            recall_90=float((cos > 0.90).float().mean()),
            recall_50=float((cos > 0.50).float().mean()),
            mean_cos=float(cos.mean()),
            task_loss=float(1.0 - cos.mean()),
            dead_fraction=mem.dead_fraction(),
            usage_entropy=mem.usage_entropy(),
            morans_i=mem.morans_i(),
            effective_dim=mem.effective_dim(),
            seconds=round(time.time() - t0, 1),
        )
    # compressibility: keep every r-th slot of the grid, average over the block
    with torch.no_grad():
        base = mem.values.weight.clone()
        for r in (2, 4):
            grid = mem.value_grid()
            small = F.avg_pool2d(grid, r, r, ceil_mode=True)
            up = F.interpolate(small, size=(mem.n, mem.n), mode="nearest")
            mem.values.weight.copy_(up.reshape(mem.d_in, -1).t())
            p = torch.cat([mem(x[s:s + 512])[0] for s in range(0, cfg.n_assoc, 512)])
            c = F.cosine_similarity(p, y, dim=-1)
            out[f"recall_90_downsample{r}"] = float((c > 0.90).float().mean())
            out[f"mean_cos_downsample{r}"] = float(c.mean())
            mem.values.weight.copy_(base)
    return {**asdict(cfg), **out}


CONDITIONS = [
    Config("baseline"),
    Config("val_tau0.1", tau_val=0.1),
    Config("val_tau1", tau_val=1.0),
    Config("val_tau10", tau_val=10.0),
    Config("val_tau1_shuffled", tau_val=1.0, shuffled_grid=True),
    Config("key_tau1", tau_key=1.0),
]


def sweep(seeds=(0, 1, 2), steps=3000, out_path=None):
    rows = []
    for cond in CONDITIONS:
        for seed in seeds:
            cfg = Config(**{**asdict(cond), "seed": seed, "steps": steps})
            row = run(cfg)
            rows.append(row)
            print(f"{cfg.name:20s} seed{seed}  recall90 {row['recall_90']:.3f}  "
                  f"dead {row['dead_fraction']:.3f}  I {row['morans_i']:+.3f}  "
                  f"effdim {row['effective_dim']:.1f}  ds2 {row['recall_90_downsample2']:.3f}"
                  f"  ({row['seconds']}s)", flush=True)
    if out_path:
        with open(out_path, "w") as f:
            json.dump(rows, f, indent=1)
    return rows
