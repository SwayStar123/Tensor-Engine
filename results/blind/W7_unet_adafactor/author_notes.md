# W7_unet_adafactor author notes (not shown to blind agents)

Frozen at 36fae2e31 (`engine/commit.txt`), `engine/freeze.done` exit=0; `table.txt` covers all 128 parameters,
torch names = engine names (`names.json` identity). `model.py` is a copy of `W7_unet/model.py`; trace, axes and
example identical; optimizer `tensor_engine.ADAFACTOR`.

## Engine descriptor

`ADAFACTOR = Chain(Clipped(Elementwise(power=2, moment="factored"), 1.0), "adafactor")` (update_norms.py): factored
V = r c^T / sum r from EMAs of row / column sums of g^2 + eps (eps1 on g^2), beta1 momentum before the normalisation,
clip U / max(1, RMS(U) / 1), absolute lr, no eps2, constant beta2 with bias correction. `torch_optim.EngineOptimizer`
views a parameter as (rows, -1) with rows = the output dims (`_members`): a conv kernel (out, in, k, k) is the matrix
out x (in k k); a 1-d parameter is one row (1 x n). case.md writes this out. Stated: `factored second moment tracks
g^2`, `update clipping changes no exponent` (clip read as inactive).

## Refusals, crashes, concessions

Same model and trace as W7_unet: see `../W7_unet/author_notes.md` (repros and logs live in `W7_unet/`). The freeze
hit the same `derivation.undetermined()` crash (`engine/undetermined.error.txt`: `ValueError: cannot capture final
desiderata: variables absent from solver call: Dlocal[down.0.blocks.0.emb.bias], ...`, all 16 FiLM `emb`
parameters; repro `W7_unet/repro_undetermined_film.py`). Adafactor-specific: the fused improved-DDPM qkv (refused,
see W7_unet) would be one factored matrix 6n x 2n; the concession's separate q / k / v are three factored 2n x 2n
matrices, so this case's row / column statistics differ from the fused original's.

## Knobs

None: no `factors.txt`, every multiplier 1, no `free=`.

## Engine output worth a look (not fixed)

- The table equals W7_unet's (AdamW) in every column except eps, which is exactly the square of AdamW's eps for every
  parameter (eps on g^2): e.g. hidden matrices n^-2, in-sequence parameters L^-2 n^-2, q / k L^-2 n^-5/2, zero-init
  writes n^-2 (no L), `out.*` 1. Lr / init / wd identical (scale-invariant update).
- Stated `row-block spectra comparable` (worded for Muon / Shampoo / SOAP row-coupled steps) appears for Adafactor
  and not for AdamW.
- Same two lint `[conflict]` lines on the attention scores, the `[unchecked] liveness` replay failure, `k.bias` dead,
  and the eps-without-L on the zero-init writes as in W7_unet.
