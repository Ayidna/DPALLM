# DPALLM

Does a locality constraint on a product-key memory layer produce specialized
memory regions, and what does it buy?

A product-key memory already induces a 2D grid over its `N = n*n` slots: slot
`(i, j)` pairs sub-key `i` of the first half with sub-key `j` of the second.
Regions are therefore contiguous patches of that grid, and locality on it can
be controlled through only `2n` sub-keys instead of `N` slots.

The hypothesis under test is that locality does not buy capacity — a smoothness
penalty is a regularizer and cannot enlarge the representable set — but buys
slot utilisation, compressibility, and contiguous reads.

## Layout

- `dpallm/pkm.py` — the memory layer, the two locality penalties, and the
  diagnostics (dead slots, usage entropy, Moran's I, effective dimension).
- `experiments/e0_recall.py` — E0: the layer alone on pure associative recall.
- `results/` — one JSON per sweep.

## E0

`M` random address vectors must be mapped to `M` random targets, with nothing
else learnable, so the measured capacity is the memory's own. Conditions:
no penalty; a value-smoothing penalty at three strengths; the same penalty on a
randomly relabelled grid, which is the negative control for plain
regularization; and a key-locality penalty. Three seeds each.

```python
from experiments.e0_recall import sweep
sweep(seeds=(0, 1, 2), steps=8000, out_path="results/e0.json")
```
