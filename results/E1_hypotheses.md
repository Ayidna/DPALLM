# E1 — hypotheses, written before the runs

E0 closed the bandwidth argument for locality *penalties*: with a top-k per
half, a token's reads sit in a grid of `k_row` rows by `k_col` columns, so the
count of distinct rows is fixed by the factorized selection and no penalty can
lower it. The knob that does lower it is `k_row` itself, which the product-key
papers leave at `k_row = k_col = topk`. E1 tests that knob, and then asks
whether locality finally has something to bite on once a token is confined to
one row.

Conditions: `k_row` in {8, 4, 2, 1} with `k_col = 8` and `topk = 8`; then
`k_row = 1` with a key-locality penalty on the **second half only**, at tau 10
and 30. Two regimes, three seeds, `N = 4096`, `d = 64`, 8000 steps.

## H1 — the read count follows k_row, by construction

Distinct rows per token equals `k_row` exactly. Not a learning result; a check
that the implementation does what the algebra says. Already confirmed at
initialization: 4.03, 3.19, 1.90, 1.00 for `k_row` 8, 4, 2, 1.

## H2 — the capacity cost is regime-dependent

Confining a token to `k_row` rows restricts it to `k_row * n` of the `N` slots,
chosen by its own query. Predicted: recall holds near 1.000 in the
over-provisioned regime at every `k_row`, because 500 associations have room in
any single row; and degrades in the saturated regime, gracefully to `k_row = 2`
and sharply at `k_row = 1`, where 4000 associations share 64 rows, about 62 per
row against 64 slots per row — roughly the information limit.

Stated as numbers before the fact: over-provisioned recall above 0.99 at
`k_row = 1`; saturated recall between 0.60 and 0.90 at `k_row = 1`, and above
0.95 at `k_row = 2`.

If instead the saturated recall holds at `k_row = 1`, the memory was never
using its cross-row freedom and the papers' `k_row = topk` is simply waste —
a stronger result than the one predicted.

## H3 — the real test: contiguous runs

Confining reads to one row does not by itself make them contiguous: the 8
columns are the row's top 8 of 64, scattered within it. Measured at
initialization, runs stay at 7.13 of 8 even at `k_row = 1`. A token's reads
become one or two memory transactions only if the selected columns are
adjacent, and a locality penalty on the second half is now the only thing that
could pull them together — on one axis, with selection no longer spread over
both.

Predicted: runs fall from about 7 to between 4 and 6 at tau 30, at a recall
cost under 2 points. Confidence is low, about one chance in three. If runs stay
near 7, locality in a product-key memory is finished on every axis, penalties
and structure alike, and E0 plus E1 form a complete negative result with a
mechanism rather than a shrug.

## What would make this worth scaling to a language model

Over-provisioned recall above 0.99 at `k_row = 1` or 2 — an eight- or four-fold
cut in memory accesses per token for nothing — is on its own worth an E2 on
nanoGPT, whatever H3 does. That is the outcome I expect to be the useful one.
