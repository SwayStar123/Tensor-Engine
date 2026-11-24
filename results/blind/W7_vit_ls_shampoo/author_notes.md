# vit_ls_shampoo author notes (not shown to blind agents) — STATUS: FROZEN (shipped SHAMPOO)

Frozen at 36fae2e31 (`engine/commit.txt`), one runner job, exit=0. Same `model.py` as W7_vit_ls (copied, `cmp` clean)
and the same trace as W7_vit_ls_soap (axes width (32, 64), depth (1, 2); step 4 x 3 x 8 x 8). Descriptor: the shipped
`tensor_engine.SHAMPOO` = `Chain(Kronecker(0.25, 0.25), "shampoo")` unchanged (rank "full" read off the traced counts,
no block, no graft, no declared spread). No concession, no refusal.

case.md states the executed `calculus.Kronecker.execute` / `inverse_root`: L, R EMAs of G G^T, G^T G with beta2, m EMA
with beta1, both bias-corrected; every 10 steps (`every`) P = eigh(stat / correction + eps I) with eigenvalues clamped
below at eps, to the power -1/4; U = P_L m_hat P_R; no grafting (that would be a separate `Graft`); vectors Adam
(`Kronecker.vectors()` = `Elementwise`); decoupled decay first (`torch_optim.EngineOptimizer.step`); betas (0.9, 0.99)
= `torch_optim.DEFAULT_BETAS`. Matrix views are W7_vit_ls_soap's (rows = leading `out_ndim` dims, rest flattened); the
1/4, 1/4 exponents make the pos_embed transpose immaterial.

Premises translated from `engine/stated.txt`: `rank reading` + `lag lift`; `spectrum_sized_eps` (stated because
e_left + e_right = 1/2, in place of SOAP's `orthogonal_flat_spectrum`); `eigenbasis_diagonal_gradient`;
`row-block spectra comparable` (fused qkv); `attained step magnitude` (generic to damped steps; the SOAP case.md left
these last two out, they are in its stated.txt too). SOAP's `damping_above_roundoff` / `degenerate eigenbasis` are not
stated for Shampoo. `eps below the trained gradient` is stated on every parameter (as in the Muon and SOAP cases) and
is not given to the blind solver (it describes the engine's own eps sizing, i.e. the answer).

## Crashes

- `derivation.undetermined()` raises the fused-QKV `ValueError: cannot capture final desiderata: variables absent
  from solver call: ...` (`engine/undetermined.error.txt`), as in W7_vit_ls / W7_vit_ls_soap (repro
  `../W7_vit_ls/repro_undetermined_fused_qkv.py`). Table unaffected.

## Knobs

None: no `factors.txt`, every multiplier 1, no `free=`. init / lr / wd columns equal the Muon and SOAP tables cell for
cell (same gauges: score multiplier n^-1/4 on qkv undone by proj; depth on the LayerScale vectors).

## Engine output worth a look (not fixed)

- Only the matrices' eps differs from SOAP, and for every matrix but one it is exactly SOAP's eps squared (eigenvalue
  units): patch / cls / pos n^-1/2 -> n^-1, proj L^-1 n^-1/4 -> L^-2 n^-1/2, fc1 / fc2 L^-1 -> L^-2, head n^1/2 -> n.
  The exception is `qkv.weight`: L^-2 n^(1/2) here, which is the square of the MUON table's L^-1 n^(1/4), not of
  SOAP's L^-1 n^(-1/4). So Shampoo and Muon agree on qkv's singular-value scale and SOAP is the odd one out (the gap
  the SOAP notes already flag as unexplained); one of the two readings is wrong, or SOAP sizes at a different onset.
- diagnostics: attention scores' nondegenerate desideratum unmet, as in the Muon and SOAP cases; lint identical to
  the SOAP case's.
- lr * wd = 1 everywhere.
