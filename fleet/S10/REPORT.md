F200-S10 | DONE | 1 finding (C): LayerNorm first-step reads a post-activation input's centred mean square with the independent count (1 - 1/n), ignoring the entries' shared mean

# F200-S10: norm, activation and elementwise rules, static soundness read

Master bbf02df. Setup as in the task (verified core built). Severity as used here: W wrong exponent, P missing or
unstated premise, C wrong constant, V validation-only. Time ran out at about 45 min: one confirmed finding, the
rest of the scope is listed as checked or not reached.

## Finding 1 (C): LayerNorm of a post-activation read centres as if entries were zero-mean

- **Where:** `tensor_engine/primitives/norm.py:468` (`Norm.first_step`):
  `ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n)`. The claim is the centred mean square of n independent
  zero-mean entries, `ms (1 - 1/n)`. Entries with a shared mean (any phi with E phi != 0) have centred mean square
  `ms (1 - c)(1 - 1/n)`, `c = (E phi)^2 / E phi^2` the pair cosine. The rule already knows the mean: line 484 reads
  `x.along.mean` to zero it on the output, but `ms`, `r`, `expected` (the backward's `1 / (ms + eps)`), `dof` (492)
  and `_concentrates`' Jensen gap (590, uncentred `x.kurt`) do not use it.
- **Effect:** silent, nothing stated. The forward RMS is wrong where eps is comparable to ms; the backward mean
  square is wrong by `1 / (1 - c)` at any eps (6.7x after sigmoid, 3.4x softplus, 1.23x gelu, 1.13x silu).
  Exponents are unaffected (the share kept is Theta(1), stated as `BOUNDED_CENTRED_SHARE`).
- **Repro:** `python fleet/S10/repro_layernorm_mean.py <fn>` (tokens -> embed -> W1 -> phi -> LayerNorm -> head,
  width 1024; got = `step_constants`, measured = the executed `GraphModel`):

  | phi | pair cosine | output RMS at eps 0.5: got / expected / measured | backward ms ratio at eps 1e-12: got / expected / measured |
  |---|---|---|---|
  | sigmoid | 0.851 | 0.608 / 0.283 / 0.282 | 3.41 / 22.91 / 22.90 |
  | softplus | 0.704 | 0.805 / 0.593 / 0.593 | 1.08 / 3.66 / 3.69 |
  | relu | 0.315 | 0.707 / 0.636 / 0.636 | refused (entry atom) |
  | gelu | 0.184 | 0.678 / 0.639 / 0.638 | 2.35 / 2.88 / 2.93 |
  | silu | 0.117 | 0.645 / 0.620 / 0.619 | 2.81 / 3.18 / 3.23 |
  | tanh (control) | 0 | 0.664 / 0.664 / 0.664 | 2.53 / 2.53 / 2.51 |

- **General fix:** the centred statistic reads the carried mean: `ms = x.rms^2 (1 - mean^2)(1 - 1/n)` with
  `mean = x.along.mean`, and the kurtosis used by `_concentrates` and passed downstream is the centred entries'.
  No activation is named: any producer that sets `Along.mean` is covered.
- **Refusal that makes it sound:** for `kind == "layer"`, raise `UnsupportedFirstStepError` when `x.along` is None
  or `x.along.mean` is None or nonzero ("centred mean square of entries with a shared mean is not derived").

## Checked and clean

- `closed_forms`: moments (p = 1, 2, 4), abs means and kernels of relu, relu6, hardsigmoid, hardswish, abs,
  leaky relu, exp, sin, cos, gelu, gelu', relu6', hardswish' against adaptive quadrature at v in {0.25, 1, 4},
  rho in {-0.999, -0.6, 0, 0.3, 0.95, 0.999}: worst relative error 1.7e-9 (`check_closed_forms.py`).
- Activation registry: declared sup |phi'|, magnitude (a, b, cap), nonnegative, one-signed, monotone,
  zero-at-zero and `gaussian_mean_nonzero` hold on a grid for every non-ranged entry (`check_registry.py`).
- `inverse_bounded` (norm.py:63): eps >= ms bounds E 1/(m + eps) within 2x of the at-mean value (Jensen below,
  1/eps above); dof > 2 is the finiteness condition of E 1/m.
- `clamp_error` (norm.py:93): the chi^2 lower-tail bounds read correctly.
- Contraction of two post-relu operands of independent weights: read coherent (scores = a b n), not CLT
  (`probe_contract.py`). `feature_reduce` and `position_reduce` read a non-odd producer as coherent through
  `Act.init_parity` (`par_generic`); read statically only.
- `Act.capture_law`, `Act.entry_tail`, `input_regime` ordering: read, nothing found.

## Not reached

`_tail_guard` order arithmetic (norm.py:801), `FIXED_EPS` settled-statistic crossover, `pointwise.py`,
`crossover.py`, `gauss_quad.py` enclosures, `pointwise_rule`'s kernels in `step_constants.py`, RMS and L2 norm
backward shares, batch-statistics norms.
