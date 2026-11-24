# vit_ls_soap author notes (not shown to blind agents) — STATUS: FROZEN (shipped SOAP, no spread)

Frozen at 36fae2e31 (`engine/commit.txt`), one runner job, exit=0. Same `model.py` as W7_vit_ls (copied) and the same
trace (axes width (32, 64), depth (1, 2); step 4 x 3 x 8 x 8). Descriptor: the shipped `tensor_engine.SOAP` =
`Chain(Rotated(True, True), "soap")` unchanged: rank "full" turned into "auto" by the traced counts (`declared_rank`),
r = min(uses, fans) a fixed count (16 patch conv, 20 blocks, 4 head; `rank reading` crossovers in rules.json), the
flat reading U V^T. case.md states the executed `Rotated.execute` (L, R EMAs with beta2, eigh(L + eps I) every 10
steps on the uncorrected L, v in rotated coordinates, eps on sqrt(v_hat), bias corrections; vectors Adam; betas
(0.9, 0.99) the case's choice) and the stated premises in neutral words: `rank reading` + `lag lift`,
`orthogonal_flat_spectrum` + `spectrum_sized_eps`, `eigenbasis_diagonal_gradient`, `damping_above_roundoff` +
`degenerate eigenbasis`.

## Refusals: SOAP with a declared spread

Spread (left, right) = (3/4, 1/5) (the measured output / input spreads in `Rotated`'s docstring) on a minimal traced
3-Linear MLP (batch 4), each rank the descriptor offers:

- `repro_soap_spread_one.py` (rank "one"): `ValueError: parameter inp.weight: rank 'one' (rank_one_gradient): the
  declared counts read a gradient of rank 4 at the base and, in the limit, its uses per step (batch x positions,
  summed over its uses) (base 4, exponents 1); give rank='auto' (read off the graph) or the rank`
- `repro_soap_spread_auto.py` (rank "auto"): `tensor_engine.errors.DerivationError: parameter inp.weight: Rotated rank
  ExactRank(r=1, read=True): two-sided SOAP reads a spread or decay only at rank 'one'`
- `repro_soap_spread_full.py` (rank "full", the default): `tensor_engine.errors.DerivationError: Rotated rank 'full':
  two-sided SOAP reads a spread or decay only at rank 'one'` (at construction)

Expected: a derivation with the declared spread. Same refusal as wave 6 (P420_llama_soap): a spread is read only at
rank one, and a traced graph declares its uses, so rank one is refused at any multi-use step. Concession: the case
freezes with the shipped SOAP (no spread), which case.md describes.

## Crashes

- `derivation.undetermined()` raises the fused-QKV `ValueError: cannot capture final desiderata: variables absent
  from solver call: ...` (`engine/undetermined.error.txt`); repro and optimizer-independence in
  `../W7_vit_ls/repro_undetermined_fused_qkv.py` / `control_undetermined.py`. Table unaffected.

## Knobs

None: no `factors.txt`, every multiplier 1, no `free=`. Same gauges as the Muon case: score multiplier n^-1/4 on the
fused qkv (init n^-3/4, lr n^-1/4) undone for v by proj (init n^-1/4, lr n^1/4); depth on the LayerScale vectors
(init L^-1, lr L^-1, wd L), none on proj / fc2.

## Engine output worth a look (not fixed)

- The table equals the Muon case's (W7_vit_ls) in every cell except qkv.weight eps: L^-1 n^(-1/4) here, L^-1 n^(1/4)
  under Muon. Every other matrix's eps agrees across the two optimizers; with a fixed rank (20) the singular value
  ||G||_F / sqrt(r) and Muon's ||M||_F share their width exponent, so the qkv gap is unexplained. qkv (and qkv.bias)
  carry `eps below the trained gradient` here: eps sized at an onset reading below the trained gradient.
- `damping_above_roundoff`: the roundoff floor grows with r; r is a fixed count here (20), so no width crossover is
  expected from it.
- diagnostics: attention scores' nondegenerate desideratum unmet (n^-1/2), as in the Muon case.
- `cls_token` / `pos_embed` run SOAP as n x 1 / n x 5 matrices (R is 1 x 1 for the class token).
- lr * wd = 1 everywhere.
