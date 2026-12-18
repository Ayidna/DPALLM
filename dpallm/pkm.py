"""Product-key memory layer with optional locality (topographic) constraints.

The product-key construction already induces a 2D grid over the N = n*n memory
slots: slot (i, j) pairs sub-key i of the first half with sub-key j of the
second.  Locality here means locality on that grid.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ProductKeyMemory(nn.Module):
    """y = sum_{(i,j) in topk} softmax(s)_{ij} * v_{ij},
    with s_{ij} = <q1, k1_i> + <q2, k2_j>.

    Args:
        d_in: input/output width.
        d_key: query width; each half has d_key // 2 dims.
        n: sub-keys per half, so N = n * n slots.
        topk: slots read per token (top-k per half is also topk).
    """

    def __init__(self, d_in: int, d_key: int = 64, n: int = 64, topk: int = 8):
        super().__init__()
        assert d_key % 2 == 0
        self.d_in, self.d_key, self.n, self.topk = d_in, d_key, n, topk
        self.n_slots = n * n
        self.query = nn.Linear(d_in, d_key, bias=False)
        self.query_norm = nn.LayerNorm(d_key)
        half = d_key // 2
        self.keys = nn.Parameter(torch.randn(2, n, half) / math.sqrt(half))
        self.values = nn.EmbeddingBag(self.n_slots, d_in, mode="sum", sparse=False)
        nn.init.normal_(self.values.weight, std=d_in ** -0.5)
        self.register_buffer("usage", torch.zeros(self.n_slots), persistent=False)

    def scores(self, x: torch.Tensor):
        q = self.query_norm(self.query(x))
        q1, q2 = q.chunk(2, dim=-1)
        s1 = q1 @ self.keys[0].t()          # (B, n)
        s2 = q2 @ self.keys[1].t()          # (B, n)
        return s1, s2

    def select(self, s1: torch.Tensor, s2: torch.Tensor):
        """Exact top-k over the N slots from the two halves' top-k."""
        k = self.topk
        v1, i1 = s1.topk(k, dim=-1)
        v2, i2 = s2.topk(k, dim=-1)
        cand = v1.unsqueeze(2) + v2.unsqueeze(1)                # (B, k, k)
        flat_idx = i1.unsqueeze(2) * self.n + i2.unsqueeze(1)   # (B, k, k)
        cand, cand_pos = cand.view(cand.size(0), -1).topk(k, dim=-1)
        idx = flat_idx.view(flat_idx.size(0), -1).gather(1, cand_pos)
        return cand, idx

    def forward(self, x: torch.Tensor, track_usage: bool = False):
        flat = x.reshape(-1, self.d_in)
        s1, s2 = self.scores(flat)
        sc, idx = self.select(s1, s2)
        w = F.softmax(sc, dim=-1)
        y = self.values(idx, per_sample_weights=w)
        if track_usage:
            with torch.no_grad():
                self.usage.index_add_(
                    0, idx.reshape(-1), torch.ones(idx.numel(), device=idx.device)
                )
        return y.view(*x.shape[:-1], self.d_in), idx

    # ---- locality penalties -------------------------------------------------

    def value_grid(self, perm: torch.Tensor | None = None) -> torch.Tensor:
        """Values as a (1, d, n, n) cortical sheet; `perm` relabels the slots."""
        w = self.values.weight if perm is None else self.values.weight[perm]
        return w.t().reshape(1, self.d_in, self.n, self.n)

    def locality_loss_values(self, r: int = 3, perm: torch.Tensor | None = None):
        """1 - cos(V, blur_r(V)) on the slot grid (TopoNets-style smoothing)."""
        g = self.value_grid(perm)
        small = F.avg_pool2d(g, kernel_size=r, stride=r, ceil_mode=True)
        blur = F.interpolate(small, size=(self.n, self.n), mode="bilinear",
                             align_corners=False)
        a = g.reshape(self.d_in, -1)
        b = blur.reshape(self.d_in, -1)
        return (1.0 - F.cosine_similarity(a, b, dim=-1)).mean()

    def locality_loss_keys(self, window: int = 8):
        """1/2 (1 - corr(similarity, inverse distance)) over local windows of
        each half's sub-key ordering.  Only 2n vectors are constrained."""
        total = x_count = 0.0
        for h in range(2):
            k = F.normalize(self.keys[h], dim=-1)
            start = int(torch.randint(0, max(1, self.n - window), (1,)).item())
            sub = k[start:start + window]
            m = sub.size(0)
            sim = (sub @ sub.t())
            pos = torch.arange(m, device=k.device, dtype=k.dtype)
            dist = (pos[:, None] - pos[None, :]).abs()
            mask = ~torch.eye(m, dtype=torch.bool, device=k.device)
            inv = 1.0 / dist[mask]
            s = sim[mask]
            s = s - s.mean()
            inv = inv - inv.mean()
            corr = (s * inv).sum() / (s.norm() * inv.norm() + 1e-8)
            total = total + 0.5 * (1.0 - corr)
            x_count += 1
        return total / x_count

    # ---- diagnostics --------------------------------------------------------

    @torch.no_grad()
    def dead_fraction(self) -> float:
        return (self.usage == 0).float().mean().item()

    @torch.no_grad()
    def usage_entropy(self) -> float:
        p = self.usage / self.usage.sum().clamp(min=1)
        p = p[p > 0]
        return float(-(p * p.log()).sum() / math.log(self.n_slots))

    @torch.no_grad()
    def effective_dim(self) -> float:
        """Participation ratio of the value table's spectrum."""
        s = torch.linalg.svdvals(self.values.weight.float())
        s2 = s ** 2
        return float(s2.sum() ** 2 / (s2 ** 2).sum())

    @torch.no_grad()
    def morans_i(self) -> float:
        """Moran's I of the value vectors on the slot grid, rook neighbours."""
        g = self.value_grid()[0]                       # (d, n, n)
        x = g - g.mean(dim=(1, 2), keepdim=True)
        num = (x[:, :, :-1] * x[:, :, 1:]).sum() + (x[:, :-1, :] * x[:, 1:, :]).sum()
        n_pairs = 2 * (self.n * (self.n - 1))
        den = (x ** 2).sum()
        return float((self.n_slots / n_pairs) * num / den)
