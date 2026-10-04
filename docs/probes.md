# Structural probes

`tensor_engine.probes` measures quantities that the theory treats as structural
inputs.  It never regresses a scaling rule against training outcomes.  The caller
runs ordinary forward/backward passes and captures gradients; supplying those
observations is analogous to supplying tensor dimensions to the frontend.

## Gradient noise scale

For microbatch mean gradients `g_i`, microbatch size `b`, and `n` microbatches,
let `B = nb`, `A = mean_i ||g_i||_P²`, and `C = ||mean_i g_i||_P²`.  The shipped
two-batch-size (McCandlish) decomposition is

```
signal = (B C - b A) / (B - b)
noise  = b B (A - C) / (B - b)
B_noise = noise / signal.
```

The first two estimates are unbiased when equal independent microbatches have a
common mean and covariance; their ratio need not be.  A negative finite-sample
signal is retained and makes the ratio undefined rather than being clipped.
`variance` is the delete-one jackknife variance of the ratio, making the sampling
uncertainty visible.

The quadratic norm uses the optimizer metric `P`: identity for an unpreconditioned
group, and `diag(1 / (sqrt(v) + eps))` from Adam's live second-moment state.  A
caller may supply any positive diagonal metric per parameter. The preconditioner itself is the right metric
only if the loss curvature roughly matches the preconditioner's inverse (H ∝ P⁻¹). Without that assumption the
update-space noise scale uses P², i.e. tr(PHPΣ) / (G P H P G) with H = I. Supply a custom metric for that case.  Muon's
orthogonalisation is nonlinear in the gradient and therefore is not a fixed
quadratic metric; its `B_noise` is explicitly undefined rather than silently
substituting Euclidean geometry.  The result is emitted per parameter group and
overall.  This feeds todo P1.9a's proposed noise/signal crossover and schedule
level; those schedule hypotheses remain hypotheses.

`OnlineNoiseScale` applies an EWMA with new-observation weight `alpha`.  It
propagates the jackknife uncertainty as
`V_t = (1-alpha)² V_(t-1) + alpha² Vhat_t`.  For independent stationary inputs of
variance `V`, its asymptotic variance is `alpha/(2-alpha) V`.  Serially correlated
training observations violate that latter simplification, so the recurrence is
reported rather than claiming extra effective samples.

## Reuse and position structure

Given per-use contributions `g_k` to a shared parameter gradient, the probe uses
`G = sum_k g_k`, `S_qq = ||g_q||²`, `w = ||G||²`, and
`gamma = <g_q, G>`.  It reports exactly the T3 definition

```
P_eff = S_qq w / gamma².
```

This is the inverse energy share of a use's own gradient in the summed gradient
and feeds the engine's sign/update-coherence assumption.  The companion finite-K
position correlation probe reports the engine's `Beta` exponent `K_eff = K^beta`.
It identifies `K_eff` from the engine's equicorrelated-sum model
`||sum g||² / mean||g||² = K + K(K-1)/K_eff`: beta is 1 for orthogonal,
equal-energy uses and 0 for identical aligned uses.  Negative sampled common
correlation is assigned to the independent endpoint.  This is a measured
finite-size assumption, not an extrapolated width law.

## Attention

For supplied attention probabilities, `attention_effective_keys` computes
`K_eff = 1 / sum_k p_k²` per query and averages observations per head.  It feeds
the spread-attention assumption: uniform probabilities over `T` keys give `T`,
while a one-hot retrieval gives 1.  The API accepts probabilities instead of
finding modules by architecture or layer name.

## Matrix-gradient spectra

`muon_effective_rank` is the participation ratio of singular values,
`(sum_i s_i)² / sum_i s_i²`.  It measures the rank supporting the Orthogonal
transform's flat-spectrum assumption; it does not alter or fit Muon's transform.

For SOAP, the caller supplies the live left and right rotation bases.
`soap_rotated_spread` rotates the gradient, sums squared entries over the opposite
side, and reports both the energy participation ratio and the least-squares decay
`a` in `e_i ~ i^-a` after sorting.  This `a` feeds T7's structural
`Rotated(decay=a)` input, from which the theory derives
`spread = clip(2(1-a), 0, 1)`.  A slope from one width is a local spectral
description, not a fitted scaling exponent across model-training results.

## Sampling and limitations

All probes use detached float64 reductions but preserve the device.  Their
uncertainty is sampling uncertainty, so microbatches should be independent and
loss normalization must be identical.  Per-use gradients can be obtained by
backwarding individual positions (or with a vectorized per-sample-gradient
facility); no architecture-specific hooks are installed.  Degenerate zero energy,
an uninitialized Adam state, and an undefined Muon metric are reported rather than
filled with empirical constants.
