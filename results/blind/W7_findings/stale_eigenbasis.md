# SOAP / Shampoo between refreshes along width: no new finding (the blow-up is the stated noisy regime)

**Run.** `repro_stale_eigenbasis.py` (log `engine/repro_stale_eigenbasis.log`, exit 1, 575 s), engine 36fae2e31: the ViT
of `W7_vit_ls_soap/model.py`, depth 2, widths 32-256, 3 seeds, 30 steps of its `__main__` task (fresh randn batch per
step), through `trace` / `derive_for` / `parameterize` / `Traced.init_` / `apply_multipliers` / `param_groups` /
`EngineOptimizer`; base lr 1e-3, wd 0.01, betas (0.9, 0.99); refreshes at steps 1, 11, 21. Base eps **tiny** (1e-8 for
every group, as the blind agents ran it) or **sized** (0.3 x each group's step-1 gradient scale at width 32, moved along
width by the engine's eps rule). Controls: `every=1` (`with_settings`), float64, one fixed batch, eps on each width's own scale.

**Log** (`||U||_op` of the transform's output at steps 1 5 9 11 15 19 21 25 29; summary lines condensed).
```
F tiny float64 SOAP, fc1    n=32   1.00e+00  3.90e+01  4.62e+01  3.95e+00  8.44e+00  1.97e+01  3.26e+00  4.86e+00  6.02e+00
                            n=256  1.00e+00  2.98e+02  1.56e+02  1.57e+01  2.42e+01  3.29e+01  7.98e+00  1.01e+01  1.74e+01
                      width slope     -0.00     +0.98     +0.54     +0.74     +0.53     +0.20     +0.50     +0.39     +0.52
A tiny SHAMPOO, patch_embed n=32   1.00e+00  4.41e+01  1.46e+02  6.13e-01  1.97e+00  2.22e+00  5.67e-01  8.95e-01  8.73e-01
                            n=256  1.00e+00  4.61e+01  2.71e+02  6.13e-01  2.30e+00  2.88e+00  5.72e-01  8.60e-01  9.02e-01
B sized SOAP, qkv           n=32   8.73e-01  1.86e+00  1.83e+00  1.43e+00  1.48e+00  1.57e+00  1.40e+00  1.43e+00  1.49e+00
                            n=256  9.50e-01  4.89e+00  4.74e+00  2.39e+00  2.28e+00  2.59e+00  1.71e+00  1.97e+00  2.31e+00
  eps / gradient scale at step 1, n = 32 64 128 256: qkv 3.1e-01 1.9e-01 1.5e-01 1.0e-01; fc1 3.2e-01 2.9e-01 3.2e-01 3.0e-01
SUMMARY largest in-window excess of ||U||_op's width slope over its refresh step's       SOAP   SHAMPOO
  B sized +0.43 +0.03 | E own-width eps +0.17 +0.03 | A tiny +0.59 +0.90 | F tiny float64 +0.98 +0.88
  C tiny every-step +1.14 +0.03 | G tiny every-step f64 +1.17 +0.02 | D tiny fixed-batch +0.43 +0.19
VERDICT (eps sized, fresh batches, every 10): EXCEEDS 0.25 for SOAP
```
All loss curves finite; logit RMS at step 30: width slope within +-0.13, except C SOAP (-0.45).

**Verdict.**
- **Shampoo: non-finding.** Eps sized at the base: width-flat inside every window (+0.03; eps / scale stays 0.3-0.4, so
  its eps exponents track). The blow-up reproduces only at negligible eps (x44-280 by steps 5-9), already at width 32 and
  about width-flat in the first window; later windows fit +0.5 to +0.9 over 32-256 but flatten past 128. `every=1` removes it.
- **SOAP: no new finding.** The blind numbers are real on the shipped path at negligible eps (fc1 39 -> 78 -> 154 -> 298,
  slope +0.98; blind 36 -> 144 at 32, 128), but there the premise fails at every width, the base included. With eps
  sized, patch_embed, fc1 and head are flat (<= +0.07); only the fused qkv exceeds (+0.43), its engine eps n^(-1/4)
  falling behind its gradient scale: the filed `soap_fused_qkv_eps.md`, here with its consequence (the exit 1). With eps
  on qkv's own scale the excess is +0.17.

**Premises** (`tensor_engine/calculus.py`; both cases' `engine/stated.txt`). `eigenbasis_diagonal_gradient` (l. 2596:
"diagonal ... to within eps"; "a cached inverse root (Shampoo) amplifies a fresh direction; that noisy regime is not
derived") is what tiny eps violates, with fresh batches and with one fixed batch. `damping_above_roundoff` (l. 2063) too
for tiny-eps SOAP in float32: fc1 at step 1, a refresh step, is 19 -> 104 (float64: 1.00). With eps sized neither fails,
apart from qkv's drift.

**Unlike the blind agents' runs,** refreshing every step does not cure shipped SOAP at tiny eps (C, G: slope ~ +1):
`Rotated.execute` keeps v in the old coordinates across a refresh (its docstring, l. 2626).

**Unverified.** Base eps between the two tested, where the regime could hold at 32 and fail wider (the engine reports
no crossover for this premise); widths past 256, more steps, other depths, a task with signal, proj / fc2 / pos_embed;
whether Shampoo's tiny-eps slope reaches zero past 256; the origin of SOAP qkv's residual +0.17.
