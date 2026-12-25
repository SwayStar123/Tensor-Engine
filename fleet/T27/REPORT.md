# F200-T27 — mHC mixing logits' gradient from the doubly centred cotangent (todo O21(b))

Verdict: DONE (derivation + numpy check; nothing in the engine changed). Master bbf02df.
Check: `python fleet/T27/check_mixing_gradient.py` (numpy only, 6 s, 19 checks, all pass; output below).

## Derivation

Sublayer, per token: Y_k = sum_j M_jk X_j + c_k b, M = Sinkhorn(Z), Z = alpha_res fn(h) + base_res, s streams of
width n. G_jk = dL/dM_jk = <X_j, g_k>, g_k = dL/dY_k.

1. **Jacobian.** M = diag(u) e^Z diag(v) with fixed row and column sums, so dM = M o (dZ + a 1^T + 1 b^T) with a, b
   set by zero row and column sums of dM. At uniform M = 11^T/s (zero logits, the init): dM = (1/s) P dZ P,
   P = I - 11^T/s; self-adjoint, so
   **dL/dZ = (1/s) sum_t P G_t P = (1/s) sum_t <D_j, dg_k>**, D_j = X_j - mean_j X, dg_k = g_k - mean_k g.
   Of the s^2 cotangent components the (s-1)^2 doubly centred ones survive; <mean X, mean g> (the whole of G for
   copies), <mean X, dg_k> and <D_j, mean g> are annihilated. For an iid cotangent the per-entry factor is
   (1/s)(1 - 1/s). At s = 1 the gradient is zero. Away from uniform M the constants are still annihilated (the
   centring becomes M-weighted).
2. **Spreads.** Uniform M replaces every stream by the mean, so the spread entering a sublayer is the previous
   write's alone: D_j = (c_j - mean c) b_prev, relative size = the write gate's logit spread, n^-1/2 at the engine's
   init (alpha fn(h)). The mixing passes mean g to every stream, so dg_k comes only from the next read gate
   (a_k - mean a) g_y and the next gate map's fn^T path: both n^-1/2 relative to g.
3. **Alignment.** <D_j, dg_k> = (c_j - mean c) <b_prev, dg_k>. At init b_prev ends in a fresh zero-mean weight and
   dg_k starts in another, so the n-coordinate sum is CLT (n^1/2 rms rms), not aligned (n rms rms).
4. **Exponent.** Against the aligned reading n rms(X) rms(g) (the engine's width-flat row):
   **-1/2 (source spread) - 1/2 (target spread) - 1/2 (CLT for LLN) = n^-3/2** at init, times (1/s)(1 - 1/s).
   Measured on the replica (findings_log 2026-12-01): -1.35 .. -1.64.
   Same count for the collapse read: its output feeds an RMSNorm, so <g_y, mean X> vanishes to second order and
   <g_y, D_k> has one spread and CLT: **n^-1** (measured -0.97 .. -1.04).

## Rule for the logits

- Init: zero is fine (no symmetry trap: the gradient at uniform M is nonzero once the gates spread).
- Forward: dY_k = sum_j dM_jk D_j = (1/s) (P dZ P D)_k: a logit step acts only on the spread, so a Theta(1) logit
  change moves the stream by rms(D) ~ n^-1/2 at init.
- Adam-like (degree 0): lr n^0 (the engine's row stands: s^2 entries, Theta(1) logits). **eps must sit below the
  gradient: n^-3/2 at onset** against the engine's n^0; this is #501's damped eps row. Collapse fn.weight: n^-1.
- SGD: lr n^+3/2 for a Theta(1) first step; the engine's flat value is the aligned upper bound's.
- Step-one statement only. Once gate spreads train to Theta(1) and b aligns with g each half-power can return; the
  engine's flat row is that bound. Not derived here: which of the three return, and when.

## Claim statement (proposed)

`sinkhorn_centred_cotangent`: for the exact Sinkhorn projection at uniform output over s streams, the logits' gradient
of a cotangent G is (1/s) P G P; for G_jk = <X_j, g_k> it is (1/s) <X_j - mean X, g_k - mean g>. Exponent reading
(exact at init under `UNCORRELATED_SUMMED_COORDINATES` and gradient independence, upper bound otherwise):
`COEFFICIENT_GRADIENT(grad = centred gradient, count, mean = dev + common, noise = dev)`, with dev and the centred
gradient each at the gates' init spread. The executed op (eps > 0, 20 sweeps) differs by O(eps) (checked: 9e-7).

## Code location

- `tensor_engine/primitives/hyper_residual.py:244-246` (`HyperResidual.copy_backward`): the mixing's centred part is
  read with `grad=g`, the whole output gradient, over the source spread only. Under a mixing whose producer
  annihilates target-constant cotangents it is `grad=c` (`sym.centered[axis]`), both spreads.
- `tensor_engine/primitives/sinkhorn.py:110`: the backward rule (`SINKHORN_STEP_DERIVATIVE(v=G)`) is where the
  producer should declare that annihilation (the fact `copy_backward` reads).
- The spreads: the deviation the engine carries for the stream is generic (width-flat); it is the gates' logit init
  spread n^-1/2 (uniform mixing erases older spread, step 2).
- Init takes the `noise` branch (count/2); `common` (aligned) stays the training bound.
- Collapse: `tensor_engine/primitives/mix.py:289-308` (`Mix.copy_backward`), same spread and branch.

## Check output

```
PASS  J(0) = P(x)P/s, s=2: max err 3.7e-07 (eps = 1e-6)
PASS  rms(J^T G)/rms(G) = (1-1/s)/s, s=2: 0.2490 vs 0.2500
PASS  J(0) = P(x)P/s, s=4: max err 7.0e-07 (eps = 1e-6)
PASS  rms(J^T G)/rms(G) = (1-1/s)/s, s=4: 0.1872 vs 0.1875
PASS  J(0) = P(x)P/s, s=8: max err 8.6e-07 (eps = 1e-6)
PASS  rms(J^T G)/rms(G) = (1-1/s)/s, s=8: 0.1093 vs 0.1094
PASS  random logits: Sinkhorn kills row+column constants: relative 2.9e-16
PASS  NEGATIVE CONTROL row softmax passes a source-constant cotangent: relative 1.25
PASS  manual backward = finite difference: relative 2.2e-06
PASS  Sinkhorn gradient = (1/s) sum_t <D_j, dg_k>: max relative error 5.0e-06
PASS  slope D/X: -0.521 ± 0.010 (derived -0.5)
PASS  slope dg/g: -0.482 ± 0.013 (derived -0.5)
PASS  slope sinkhorn: -1.507 ± 0.040 (derived -1.5)
PASS  NEGATIVE CONTROL slope softmax: -1.099 ± 0.083 (derived -1.0)
PASS  NEGATIVE CONTROL slope raw: -0.546 ± 0.125 (derived -0.5)
PASS  NEGATIVE CONTROL slope flat-spread sinkhorn: -0.500 ± 0.046 (derived -0.5)
PASS  NEGATIVE CONTROL softmax is not -3/2: gap +0.41
PASS  NEGATIVE CONTROL raw is not -3/2: gap +0.96
PASS  NEGATIVE CONTROL flat-spread sinkhorn is not -3/2: gap +1.01
ALL PASS
```

Slopes: widths 128 .. 2048, 8 seeds, mean ± SE, relative to n rms(X) rms(g). Controls: a row softmax centres only
the targets (one spread: -1), no normalisation none (-1/2), a width-flat gate spread under Sinkhorn -1/2.

## Limits

- The toy is a numpy model (one gated write, the mixing, one gated read, a readout), not the shipped engine path or the
  replica: torch and the verified core were not installed. The replica's numbers are the findings log's, not re-run.
- Slope bands are ±0.15, not calibrated against a null; the softmax control (-1.10 ± 0.08) is the loosest.
- The stream-count factor is checked on the Jacobian and an iid cotangent (s = 2, 4, 8), not by a toy sweep over s.
- Alignment at init is the gradient-independence approximation.
