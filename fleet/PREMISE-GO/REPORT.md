F200-PGO | DONE | 4 of 5 confirmed (coefficients emitted on a premise the graph refutes); case 3 stated-unchecked but only a log-size effect

# Stated premises the graph refutes (master bbf02df)

Setup: Python 3.13, torch 2.16, verified core built (`tools/build_core.py`, no `CoreUnavailableWarning` in any run).
Each repro is `python fleet/PREMISE-GO/<file>`; outputs below are verbatim, trimmed.

| # | premise | verdict | effect on coefficients |
|---|---------|---------|------------------------|
| 1 | gradient-free slice | confirmed | the slice gets `wd = n` and decays as (1 - lr wd)^t exactly |
| 2 | normalised-stream writes uncorrelated | confirmed | wrong depth sum once the step exceeds 1/L (not at the default α = 1) |
| 3 | integrable normalised read | stated and never decided: confirmed. Polynomial coefficient error: not reproduced | parameter gradients grow only like log(heads) |
| 4 | loaded table entries | confirmed at derivation and export; the setup path catches a width^-1/2 drift from 8x the base on | n^1/2 misread downstream; a width^-1/8 drift is never caught |
| 5 | monomial small ball | confirmed | an identically zero product is read Θ(1); its consumer gets rules |

## 1. gradient-free slice: confirmed (public API)

`case1_gradient_free_slice.py`: `a, b = fused(h).chunk(2, -1)`, forward reads `tanh(a) + tanh(b.detach())`.

```
fused.weight+  n8 x n4  1           n^(-1/2)  n^-1  n^-1  n   1        1
gradient-free slice: ... takes no step: it is left out of the row-block comparison and stays at its init ... [no validate check]
fused group: lr 0.000375 weight_decay 0.8
detached slice norm ratio after 200 steps: 0.941758; (1 - lr wd)^t = 0.941756
slice stayed at init: False
```

- Stated at `parts.py:101-104`, attached at `parts.py:136-137`, read into the derivation at `solve.py:5329`.
- The decay is per tensor: `torch_optim.py:386-390` (`p.mul_(keep)`), the gradient of the slice is exactly zero.
- The forward reads the slice (`tanh(b.detach())`), so the "init" the rules size against shrinks at a Θ(1) rate per
  unit of lr·wd·t, while `wd = n` is the rule of the trained slice.
- Fix: decide it. Holds when the parameter's decay is zero or the step is per slice; refuted when the parameter has a
  decay rule and the slice is forward-read (refuse, remedy "split the parameter"); open otherwise. Or make it hold by
  construction: `EngineOptimizer` masks decay on a slice whose gradient is structurally zero, from the same
  `Slices` the statement is derived from.

## 2. normalised-stream writes uncorrelated: confirmed (Graph API)

`case2_uncorrelated_writes.py`: nGPT residual `g.residual(x, branch, "y", normalized="step")`.

```
== branch = tanh(h) + mlp(h), normed      stated: True | refuted premises: []   refused rules: []
== branch = tanh(h), normed               stated: True | refuted premises: []
== branch = tanh(h)                       stated: True | refuted premises: []
== branch = h + mlp(h), normed            stated: True | refuted premises: []
== branch = -h  [affine copy: the control] stated: False | refuted premises: [('y', 'normalised-stream writes uncorrelated')]
n=256: cos(stream, branch) = 0.6852   n=1024: 0.6821   n=4096: 0.6824
```

- The refuter (`defn/fold.py:328`, via `copy_term`, `defn/fold.py:92`) fires only on a bare affine copy. It misses a
  nonlinear function of the stream (cos 0.68, and 0.965 for `norm(tanh(h))`) and even the affine copy `h + mlp(h)`
  once a norm wraps it.
- Used at `primitives/residual.py:96-109`: memory `min(depth, 1/c^2)`.
- At the default depth coherence (ALIGNED) the step is `L^-1` and both memories equal L: no exponent changes. With
  `Assumptions(depth_coherence=Coherence.INDEPENDENT)` the step is `L^(-1/2)` and the engine emits

```
step    hidden   1   L^(-1/2)  L^(-1/2)  n^-1   L^(1/2)
accumulation 'depth': length L, gain L^(1/2), assumes ['normalised-stream writes uncorrelated', 'normalised-stream transport']
```

  i.e. L random writes of size L^-1/2 sum to Θ(1). The stream-correlated part of each write is the same function of
  the stream in every block, so those writes add coherently (L · L^-1/2 = L^1/2). Tangent carried over the L blocks:

```
L=16:   norm(tanh(h) + mlp_l(h)) 1.285e+00 | norm(mlp_l(h)) 1.039e+00
L=64:   1.960e+00 | 1.015e+00
L=256:  4.730e+00 | 9.905e-01
L=1024: 1.510e+01 | 1.013e+00
```

  exp(Θ(√L)) against the Θ(1) the premise gives (the uncorrelated control stays at 1).
- Fix: decide from the branch's read analysis. Holds when the branch's dependence on the stream passes a fresh
  centred weight drawn per block; refuted when the branch has a path from the stream with no fresh centred weight
  (any elementwise or affine map of it, through norms and reshapes) at the stream's scale; open when such a path is
  smaller or its cross moment is not derived. Only open is stated; refuted takes the 1/c memory or refuses.

## 3. integrable normalised read: stated, never decided; coefficient error not reproduced (Graph API)

`case3_integrable_read.py`: delta rule (l2 keys and queries, no decay, no erasure), head-wise eps-free RMS norm
after it, heads growing with width.

```
== eps-free head-wise RMS norm after the read, SGD     stated: True | decided: [] | refused rules: []
W_q^    heads x dk x d  1           n^(-1/2)  n^(1/2)  -    n^(-1/2)
== no norm after the read (the premise is vacuous), SGD  stated: True | decided: [] | refused rules: []
mean over heads of the squared gradient ..., per position:
heads=256:   d/do [1.53e+07 5.32e+02 ...] | d/dq [1.82e-19 4.39e+02 ...] | d/dk [4.70e+02 6.06e+02 ...] | d/dv [3.42e+01 ...]
heads=4096:  d/do [4.68e+06 1.35e+03 ...] | d/dq [1.29e-18 1.10e+03 ...] | d/dk [7.16e+02 9.31e+02 ...] | d/dv [3.58e+01 ...]
heads=65536: d/do [1.91e+07 1.24e+03 ...] | d/dq [4.45e-17 1.41e+03 ...] | d/dk [8.58e+02 1.09e+03 ...] | d/dv [3.56e+01 ...]
```

- Confirmed: stated for every delta rule, norm or no norm (`defn/scan.py:337`, text `primitives/delta_rule.py:123`),
  with no check and no `Decided` entry; the gradient at `o_0` has no finite mean square (first column of d/do).
- Not confirmed: the n^1/2 growth the statement's own text predicts does not reach a parameter. The eps-free norm is
  invariant to the scalar k_0·q_0, so d/dq_0 is exactly zero and d/dv is flat; the growth left is at position 1
  (two-term read, a two-dimensional small ball, E[1/|o|^2] log-divergent): d/dq_1 and d/dk_0 grow about 3x over
  256x heads. No emitted exponent is wrong by a power on this graph; SGD over-steps the smallest heads by a log.
- Not tried: a non-homogeneous op between the read and the norm, which would break the cancellation.
- Fix: decide it. Holds when no normaliser follows the read, when the normaliser keeps a width-free eps, or when the
  read reaches the norm only through maps homogeneous in the vanishing scalar (then state the log); refuted when an
  eps-free norm follows through a non-homogeneous map; open otherwise. The statement's n^1/2 sentence should say it
  is the read's cotangent, not a parameter's gradient.

## 4. loaded table entries: confirmed (public API)

`case4_loaded_table.py`: eval-mode `BatchNorm1d(width, affine=False)` with `running_var = width^power`. The trace
runs the builds in their own mode (`bn.training at trace: False`, read at `frontend.py:6729`).

```
== running_var = width^1.0, trace widths (4, 8)
fc2.weight+   n4 x n4  1           n^(-1/2)  n^-1  n^-1  n
stated: ['loaded table entries'] | export_rules emits [... 'parameters', ...]
derived forward scale of bn_running_var: 1      fc2.weight: 1      tanh: 1
width 16: setup accepted; bn maps unit RMS to 0.2455, fc2 output rms 0.0618 (derived Theta(1))
width 32: setup accepted; bn maps unit RMS to 0.1775, fc2 output rms 0.0569 (derived Theta(1))
width 64: setup refused (... the running variance's inverse deviation has RMS [0.4999, 0.3535, ...] ...)
== running_var = width^0.25, trace widths (4, 8)
width 16: setup accepted; bn maps unit RMS to 0.7287 ...
width 16384: setup accepted; bn maps unit RMS to 0.2974, fc2 output rms 0.0957 (derived Theta(1))
== running_var = width^1.0, trace widths (64, 128)
refused: FrontendError bn: the running variance's inverse deviation has RMS [0.125, 0.0884, 0.0625] that changes with width
```

- Band check: `frontend.py:6202-6216` (`sampling_drift`), called at `frontend.py:6757` (running variance) and
  `frontend.py:9037` (added table); statement `assumptions.py:2242`, attached at `primitives/base.py:3014`.
- The band is 3.21 sds of sqrt(1/2n): at n = 4 it admits a factor e^1.39 per pair, so width^-1/2 passes at 4 / 8 and
  at the third build. Coefficients and `export_rules` are emitted on the Θ(1) reading.
- `apply_multipliers` / `init_` repeat the check with the target build and refuse from width 64, so the shipped setup
  path is exposed only up to 8x the base; a user applying exported rules is not protected. A width^-1/8 drift passes
  at every target tried (unit RMS 0.73 at 16, 0.30 at 16384, all read Θ(1)).
- Fix: a sampling band cannot separate Θ(1) from a drift at n = 4, so the test must be three-way. Holds when the
  drift exponent's confidence interval over the builds excludes every nonzero exponent the solver could read
  (|slope| below the exponent grid's step); refuted when it excludes zero; open otherwise, and open refuses to emit
  until traced at widths that resolve it, or reads the table at its fitted law as `traced power laws along width`
  does for other traced values.

## 5. monomial small ball: confirmed (public API)

`case5_monomial_small_ball.py`: `fc2(relu(h) * relu(-h))`.

```
fc2.weight+   n4 x n4  1           n^(-1/2)  n^-1  n^-1  n
refused rules: [] | refuted premises: []
stated: ['monomial domain', 'monomial moments', 'monomial scales', 'monomial small ball']
decided: []
derived forward scale of the product 'mul': 1; its gradient: n^-1
executed: max |relu(h) * relu(-h)| = 0.0
executed: max |grad| of fc1 0.0 fc2 0.0        (with a live side path: fc1 0.012, fc2 0.0)
```

- Statement `assumptions.py:1484`; the joint reading is `MONOMIAL_EXPONENT` (`defn/rules.py:711`, rests at
  `claims/monomial.py:74`), selected in `defn/rules.py:forward` (~745-766).
- The factors are functions of one tensor with disjoint supports, so the premise's π is 0. `fc2` gets lr, eps and
  wd though its input and gradient are identically zero, which the engine refuses elsewhere
  (`solve._check_gradient_free_rays`). `clamp(h, 0) * clamp(-h, 0)` behaves the same (`runners_up.py`).
- Fix: decide the joint support from the factors' lineage. Holds when the factors are independent (the existing
  `INDEPENDENT_FACTORS` fact) or are monotone maps of one tensor with overlapping supports (closed form or
  quadrature of P(all |X_i| ≥ a_i RMS)); refuted when the factors' supports over a shared source are disjoint
  (the product is `identically_zero`: refuse or mark the consumers gradient-free); open otherwise.

## Runners-up (`runners_up.py`): observed only

All four emit rules with nothing refused. `relu(a(x) * b(x))`, `h * h` and `relu(h) * h` (Muon) are read Θ(1), which
is their true size; I did not establish a wrong coefficient. Two stated premises there look refutable from the graph
and were not pursued: `Gaussian activation input` on `relu(a·b)` (a product of two Gaussians is not Gaussian), and
`orthogonal_flat_spectrum` / `symmetric activation input` on `mid` under Muon fed by `relu(h) * h` (nonzero mean:
a rank-one spike). The clamp tie gradient was not tested.

## General fix

`Decision` already has DERIVED / UNDECIDED / FAILED (`assumptions.py:422`), and `write_correlation_failure` shows the
pattern. Every `Stated` premise attached by structure should come with a decider returning holds / refuted / open,
written once in the verified core; `Derivation.stated` then carries only open ones, holds goes to `decided`, refuted
refuses the rules that rest on it (`refuted premise: ...`). Cases 1, 2 and 5 are decidable from lineage alone.
