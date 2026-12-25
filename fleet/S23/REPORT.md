# F200-S23: static soundness read of `tensor_engine/tp/`

Master bbf02df, torch 2.16.0, verified core built (`tools/build_core.py`). Five findings, four with a runnable repro
here (`python fleet/S23/reproN_*.py` from the repo root).

| # | Severity | What | Where |
|---|---|---|---|
| F1 | high | A float residual threshold zeroes the fresh Gaussian part of `W dx` for a relative change below ~3e-5 | `gaussian.py:46,65,156,300` |
| F5 | high | Taylor expansion of kinked activations: second order exactly zero, floor claims r^-3/2, true remainder r^-3/4 | `series.py:713,822-975` |
| F3 | medium | A map's homogeneity degree and oddness are decided by one random probe with `allclose` | `program.py:170-179,798,896` |
| F2 | medium | `Series.flush` turns a small nonzero order into a decided exact zero, no floor | `series.py:515-521`, `tape.py:463,698,1294` |
| F4 | low (static) | `compare` reads small changes and deviations as "exactly zero" by float tolerance | `compare.py:43,122,198` |

## F1 (high): the conditioning tolerance drops a small change's Gaussian part

`GaussianMatrix._apply_unit` keeps a direction only if its residual eigenvalue exceeds `PINV_RTOL = 1e-9` of the
(unit-RMS) column. For `x1 = x0 + c d` the residual is ~c², so below c ≈ 3.2e-5 the new direction is not sampled
(`sqrt_psd(..., residual_tol)` zeroes it) and not added to the basis: `W x1` is `W x0` rescaled.

`repro1_gaussian_residual.py` (n = 4096, finite = an explicit n x n Gaussian matrix):

```
c=0.001   limit rms(W x1 - W x0)=1.017e-03  finite=1.004e-03  ratio=1.012
c=0.0001  limit rms(W x1 - W x0)=1.017e-04  finite=1.004e-04  ratio=1.012
c=1e-05   limit rms(W x1 - W x0)=1.883e-07  finite=1.004e-05  ratio=0.019
c=1e-06   limit rms(W x1 - W x0)=1.883e-08  finite=1.004e-06  ratio=0.019
```

Expected ratio 1 at every c. Got: the change survives only along `W x0` (c ⟨d, x0⟩ / |x0|², which vanishes like
n^-1/2), so the `W dx` part of every "delta" row downstream of a hidden matrix is lost. The module docstring states
the absolute error sqrt(rho tol); relative to the change it is 100%. Reached whenever a step moves a hidden vector by
less than ~3e-5 of its size in the same order (μP's Θ(1) hidden change with `base_lr` ≲ 3e-5, or late steps of a
converged run). The error is silent: no floor, no refusal, no stated truncation on the trace.

End to end (`repro2_small_lr.py sgd`: `dense_tanh_mlp`, one SGD step, `LimitModel` (virtual 64) vs `finite_trace` at
r = 64, 4 seeds each, RMS of the first-step change; the finite run is exactly linear in lr):

```
lr=0.01   delta W_h1 limit=7.095e-03 finite=7.140e-03 ratio=0.994   delta h1 ratio=0.995
lr=0.0001 delta W_h1 limit=7.064e-05 finite=7.140e-05 ratio=0.989   delta h1 ratio=0.990
lr=1e-06  delta W_h1 limit=6.381e-07 finite=7.140e-07 ratio=0.894   delta h1 ratio=0.908
```

The rows upstream of the hidden matrix (W_in, h0: ratio 0.977 at every lr) and W_out do not move. The limit's
coefficient depends on lr through a float threshold; here it loses 10% of the RMS, the whole `W_h1 dh0` Gaussian part.

General fix: do not decide "in the span" by a tolerance relative to the column. Condition on the change, not the
value: when a column is a previously applied column plus a remainder, apply W to the remainder as its own (unit-RMS
normalised) column, so its residual is O(1). Failing that, a residual below tolerance but above rounding of the Gram
entries (`eps * |x|²`) must give the result a floor or a refusal, as `updates._exact_cancellation` does for gradients.

## F5 (high): kinked activations are Taylor-expanded as if smooth

`series.smooth` expands every activation by JVPs at the base point. For relu, relu6, leaky relu, abs, hardsigmoid and
hardswish the second derivative torch returns is zero, so the r^-1 term is exactly zero and `_second_order_omitted`
puts the floor at third order. The true remainder is not that small: coordinates within r^-1/2 of the kink (a fraction
r^-1/2) are wrong by r^-1/2.

`repro5_relu_remainder.py`, relu(a + r^-1/2 b), a, b standard normal, 4e6 coordinates:

```
limit series: r^0 (rms 0.7076); r^-1/2 (rms 0.7073); floor r^-3/2
r=100:   remainder rms=1.459e-02 mean=1.995e-03
r=10000: remainder rms=4.610e-04 mean=1.993e-05
r=1e+06: remainder rms=1.456e-05 mean=1.980e-07
remainder rms slope -0.750 (floor claims <= -3/2), mean slope -1.001 (theory 0.1995 / r)
```

Expected: a floor at r^-3/4 for the value and the r^-1 mean term E[b² | a=0] p_a(0) / 2 in moments. Got: both decided
as exactly zero above r^-3/2. Any moment, subleading RMS (`subleading.rms_truncation`) or lower-order update read
through a kinked activation is claimed complete where it is not; with the default window 1 the missing r^-1 mean is
inside the kept window.

General fix: one per-activation fact (already available: `activations.Piecewise` knows the breakpoints) sets the
smoothness class; `smooth` floors a C^0-piecewise map's expansion at first-order + 1/4 for values (r^-3/4 relative) and
adds the kink's delta-function moment term (or floors moments at second order). No per-activation case: the rule is
"expansion order ≤ differentiability class".

## F3 (medium): homogeneity and oddness decided by a random probe

`program.symmetry` evaluates fn at one `randn` input (seed 0) and calls it degree 0 / 1 and odd by
`allclose(rtol=1e-9, atol=1e-12)`. `repro3_symmetry_probe.py`:

```
relu6 (4, 1, 8)    -> (degree, odd) = (1, False)   expected (None, False)
relu6 (4, 8, 16)   -> (1, False)                   expected (None, False)
relu6 (4, 8, 1024) -> (None, False)
1e-13 * x          -> (0, True)                    expected (1, True)
x + 1e-13          -> (1, True)                    expected (None, False)
relu6(2 r^1/2) with the probed degree: Series(r^1/2: rms 2)   expected: Saturated (the true value is 6)
```

The verdict depends on the tensor's size (no probe entry beyond 3 on small tensors), and the absolute tolerance makes
small-scale maps degree 0. A degree-1 verdict lets a bounded activation's growing input pass as growth where
`base_points` should raise `Saturated`; a false "odd" feeds parity, which proves moments exactly zero.

General fix: read degree and parity from the activation's declared structure (`activations.Piecewise` /
`closed_forms`, the parameter map's declaration), which is exact; a map with no declaration gets `(None, False)`.

## F2 (medium): `flush` decides an exact zero by magnitude

`Tape._pull` flushes every non-exact VJP against the cotangent's largest leading entry: an order whose largest entry
is ≤ `ROUNDING = 1e-10` of it is deleted, and "the floor stays" means none is added. `repro4_flush.py`: a cotangent of
ones pulled through a Jacobian of 5e-11 (no cancellation anywhere) returns `Series(0)`, `is_zero=True`, `floor=None`.
Downstream that is a decided zero gradient (the parameter reads as untrained, its rows as "exactly zero"). The
reference is the cotangent alone, so the test cannot tell rounding of a cancellation from a small Jacobian
(saturated bounded activations, small constant factors, small base constants).

General fix: flush only what a cancellation certificate covers (the reference must be the sum of |terms| of the
products actually summed, as `l2_clamp_branches` and `updates._residue` already do), and send anything else below the
threshold to a floor, not to zero.

## F4 (low, static only)

- `compare.py:122`: a change with coefficient ≤ 1e-9 of the value is rewritten to order None ("exactly zero"). With
  F1 fixed this is the next threshold a small-lr run hits; it should be the forward's rounding bound
  (`MOVED_TOL`-style, tied to float eps), with anything between reported as undecided.
- `compare.py:198`: `coefficient <= ZERO_TOL` is absolute, so a copy deviation's verdict depends on the units of the
  tensor (a deviation of 1e-10 on a tensor of 1e-8 reads as zero). Make it relative to the tensor's leading coefficient.

## Read and found sound (no finding)

`updates.leading_gradient` (cancellations refused unless `_exact_cancellation` certifies them), `l2_clamp_branches`
(noise relative to the sum of |terms|, ties counted), `select._compare` (ties counted and reported),
`nulltest` (thresholds derived; the symmetric-terms premise is stated as unverified), `Series.prune` (exact-zero
tests only, pruned orders go to the floor), `subleading` (refuses below the floor).

## Not done

- The end-to-end comparison ran with SGD only and at one width; Adam and a width sweep were not run (time).
- `tape.py` beyond the flush sites, `limits.py`, `slices.py`, `spaces.py`, `reference.py` were not read in full.
- No test suite was run; nothing in the engine, tests or docs was edited.
