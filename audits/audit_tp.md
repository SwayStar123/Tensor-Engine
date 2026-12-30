# Audit: `tensor_engine/tp/` (Tensor Programs limit calculator) and its engine consumers

Read-only, on origin/master `b7a039b1a9`. Nothing built or run: every reproducer below is unexecuted.

**Counts: soundness 0, wrong-coefficient 0, over-refusal 1 (suspected), quality 4 (2 confirmed-by-reading wrong
values in the validation reference, 1 confirmed inconsistency, 1 stale doc).**

No engine coefficient reads a `tp/` value: the engine-side imports are `tp.spaces` (`seeded.py`, `base.linked_slots`:
the union-find only), `tp.MOVED_TOL` (`norm.py`, used only inside the limit hook), `tp.program.SATURATED` (a lint
string) and `tp.updates` cores (`newton_schulz.span_core`, read back only by `tp.updates.muon_core`). `step_constants`
and `constants.py` do not import `tp/`. So every finding is about the reference the engine is validated against
(`limit_reference`, `compare`, the `limit_vs_finite` tests), not about shipped coefficients.

## Findings (newest first)

### T2. Muon's explicit step reshapes a raw-stored parameter as (out, in): `nn.Embedding` tables are scrambled (quality: wrong reference value, CONFIRMED-BY-READING)

- Cause: `tp/limits.py` `Orthogonal.explicit_step` (lines ~150-175): `rows = prod(vsize(d) for d in p.out_dims)`, then
  `term.coef.reshape(members, rows, -1)`. But `LimitModel._init` (`tp/program.py:566-569`) stores a parameter with a
  `parameter_map.storage_shape` in the executor's layout. `frontend.py:6627` gives every `nn.Embedding` table storage
  `(vocab, d)` with `axes=(1, 0)` (also `frontend.py:7381`, a tensor-indexed table), while the engine shape is
  `out=(d,)`, `in=(vocab,)`. The gradient coefficient is `(vocab, d_v)` and is *reshaped* (not transposed) to
  `(d_v, vocab)`.
- The executor handles this: `torch_optim._step_param` views `(rows, -1)` with the group's `transposed` layout
  (`stored_layout`, `transform.transposed()`). The limit has no such read. `Linear` and `AdamEntrywise` explicit steps
  are entrywise, so only Muon is affected.
- Reach: any traced model with `nn.Embedding` under `MUON = Chain(Orthogonal())` (it assigns Muon to every matrix),
  whenever `vocab != d * virtual`. No test covers Muon on a storage-mapped parameter
  (`tests/test_tp_review_regressions.py` has the map with SGD-style checks only).
- Reproducer (sandbox):
  ```python
  import torch
  from tensor_engine import Graph, MUON, derive_for, parameterize
  from tensor_engine.frontend import ParameterMap
  from tensor_engine.objectives import CROSS_ENTROPY
  from tensor_engine.tp.program import LimitModel
  g = Graph()
  vocab, d, out = g.dim("vocab"), g.dim("d", width=1), g.dim("out")
  h = g.linear(g.input("ids", vocab), d, "E")                      # one-hot ids: a row lookup
  h.producer.attrs["parameter_map"] = ParameterMap(0.0, 1.0, torch.t, (), False, (vocab, d), (1, 0))
  g.loss(g.linear(g.act(h, "tanh", "a"), out, "W_out"), CROSS_ENTROPY)
  base = {"vocab": 10, "d": 8, "out": 8}                           # vocab does not divide d * virtual
  dv = derive_for(g, MUON)
  m = LimitModel(g, dv, parameterize(dv, MUON), MUON, base, virtual=32, base_lr=0.1)
  tokens, targets = torch.tensor([[0, 3, 5, 6]]), torch.tensor([[1, 2, 4, 7]])
  e0 = m.params["E__0"].value.coef(0).clone()                      # stored (vocab, d_v)
  m.train(tokens, targets, 1)
  moved = (m.params["E__0"].value.coef(0) - e0).abs().sum(1) > 0   # per id (if the update's order is not r^0, read
  print(moved)                                                     # the delta's leading term instead)
  ```
- Expected: only rows 0, 3, 5, 6 move (the gradient of a lookup is zero on unused ids, and orth(G) = D K X^T keeps G's
  column support), and the moved block equals `newton_schulz.orthogonalise(G.T).T` of the stored gradient up to the
  limit's Gram normalisation. Actual (by reading): the quintic runs on the scrambled `(d_v, vocab)` reshape, so rows of
  unused ids move and the used rows hold a different matrix's orthogonalisation. Exponents likely survive; values,
  later-step deltas and any `limit_vs_finite` RMS check do not.
- Fix (general): `explicit_step` reads the parameter's stored layout once (the same `ParameterMap.axes` the executor's
  `stored_layout` reads): permute the coefficient to `(group, out, in)` before the member split and back after; refuse
  a `None` axis (merged storage axes) as `_mapped_axes` does.

### T1. A non-smooth map's kink terms are decided as zero, not floored (quality: unsound sub-leading orders and floors, CONFIRMED-BY-READING)

- Cause: `tp/series.py` `smooth` (lines ~822-975) Taylor-expands the map at the leading order by pointwise autograd
  JVPs. For relu, abs, leaky-relu, hard-tanh, ... the second JVP is identically zero, so the order `out_e + 2 delta`
  gets a zero coefficient and the only floor is the third-order one (`_second_order_omitted`: `out_e - 3/2` for an
  `r^-1/2` correction). `Tape.smooth`'s VJP (`tp/tape.py:1217-1250`) expands `relu'(x) g` with `all_orders=True`; its
  JVP in `x` is zero too, floor again `r^-3/2` below.
- Theory: for `x = x0 + eps x1`, `eps = r^-1/2`, the remainder `relu(x) - relu(x0) - eps 1[x0>0] x1` is nonzero on
  `|x0| < eps |x1|` (probability `Theta(eps)`), so its mean is `eps^2 p_x0(0) E[x1^2] / 2` (order `r^-1`) and its RMS
  `eps^(3/2) sqrt(p_x0(0) E|x1|^3 / 3)` (order `r^-3/4`). For the gradient, `relu'(x0 + eps x1) - relu'(x0)` has RMS
  `Theta(r^-1/4)` and moments `eps E[delta(x0) x1 g ...]` at `r^-1/2`. The series reports all of these as exactly
  zero above an `r^-3/2` floor: a moment whose leading and first-order terms vanish (parity, a null test) is then
  read as zero or as below the floor instead of at `r^-1` (value) or `r^-1/2` (gradient).
- Scope against Lean: the L4 non-smooth theorems (`claims/nonsmooth.py`, piecewise master theorem) are about limit
  moments, not about a width expansion; `claim_bridge.NOT_BRIDGED` lists `series.smooth` as "truncated-series
  asymptotics (unclaimed)" but does not say the truncation is wrong for non-C² maps. Known nearby and not repeated
  here: `test_growing_slot_step_one_relu_mask_is_pre_asymptotic` pins one consequence ("relu has no Taylor
  correction") as a pre-asymptotic gap; the floor bookkeeping is not recorded anywhere.
- Reproducer (sandbox, unit level):
  ```python
  import torch
  from fractions import Fraction
  from tensor_engine.tp.series import Series, smooth
  torch.manual_seed(0)
  n = 4_000_000
  x0, x1 = torch.randn(n, dtype=torch.float64), torch.randn(n, dtype=torch.float64)
  y = smooth(torch.relu, [Series.of(x0) + Series.of(x1).scale(1.0, Fraction(-1, 2))], [1])
  print(sorted(y.terms), y.floor)             # orders 0 and -1/2 only; floor r^-3/2
  for r in (1e2, 1e4):
      rem = torch.relu(x0 + r ** -0.5 * x1) - y.terms[Fraction(0)].coef - r ** -0.5 * y.terms[Fraction(-1, 2)].coef
      print(r, rem.mean().item() * r, rem.pow(2).mean().sqrt().item() * r ** 0.75)
  ```
  Expected by theory: `r * mean -> 1 / (2 sqrt(2 pi)) = 0.199`, `r^(3/4) * RMS -> 0.461`, both above the claimed
  `r^-3/2` floor. Same construction with `torch.func.vjp` shows the gradient's `r^-1/4` RMS term.
- Fix (general): the activation registry already declares `breakpoints` (`activations.py:389`). A map with a kink in
  its value's derivative floors the value at `out_e + (3/2) delta_max` (RMS) / `out_e + 2 delta_max` (moments), and
  its VJP at `out_e + delta_max / 2`; a C² map keeps today's floors. Maps traced without a registry entry get the
  conservative floor.

### T3. The limit ignores the rules' beta clocks (and weight decay); the finite side applies them (quality, CONFIRMED-BY-READING; effect size SUSPECTED)

- Cause: `tp/program.py:462-470` builds `Hyper(..., betas)` from the caller's base betas for every parameter;
  `rule.one_minus_beta1/2` and `rule.weight_decay` are never read in `tp/`. `tp/finite.py` goes through
  `_measuring_param_groups` -> `bridge_param_groups`, which renders `1 - beta` scaled by the rule at `ratios`
  (`torch_bridge.py:146-150`).
- Reach: `ratios` with a batch or tokens axis other than 1 (the clocks scale only with those, `sde.py:997`). The
  limit then scales lr and eps by the rules at those ratios but runs base betas, so from step 2 Adam's and momentum
  SGD's/Muon's filters differ from the finite run's and from "the engine's rules" the module docstring names.
  Exponents in width are unaffected; coefficients in `limit_vs_finite`-style comparisons are.
- Reproducer: `finite_trace(g, d, rules, ADAM, base, {"width": 64., "batch": 4.}, ...)` against
  `LimitModel(g, d, rules, ADAM, base, ratios={"batch": 4.}).train(..., steps=3)` for any graph whose rule has a
  nonzero batch exponent in `one_minus_beta2`; compare step-3 update RMS coefficients with the same pair at
  `batch: 1.`.
- Fix: `Hyper.betas` per parameter from the rule at `ratios` (the bridge's `_Step.beta()`), or refuse a `ratios` axis
  a clock or decay rule reads.

### T4. A convolution whose two channel sides grow crashes instead of refusing (over-refusal, SUSPECTED: not run)

- Cause: `Linear.conv` declares `in_dims = x.dims + (kernel,)`. `LimitModel._init` makes it a `GrownMatrix` with
  `c_in = kernel * V * base` (`layout.space(p.in_dims)`), but `LimitModel.grown` (`program.py:1039-1052`) feeds
  columns `x.reshape(m, -1).T` with `V * base` rows and treats every position on its own. `_Basis.gram_with`
  (`gaussian.py`) then multiplies `(0, k C)` by `(C, m)`: a torch shape error, which `limit_reference` lets through
  ("any other error is a bug"). `op_gaps` does not list it (`linear` has a limit rule). With `kernel` of size 1 it
  runs and is correct (position-wise).
- Also by reading: a hand-built conv on the explicit path (one growing side) reaches `_convolve` -> `spatial(op, ctx)`
  and raises `UnsupportedMeasurementError`, not `LimitRefusal`.
- Reproducer:
  ```python
  from tensor_engine import Graph, SGD, derive_for, limit_reference
  from tensor_engine.objectives import CROSS_ENTROPY
  g = Graph()
  c, n, k, out = g.dim("in"), g.dim("n", width=1), g.dim("kernel"), g.dim("out")
  h = g.act(g.linear(g.input("x", c, encoding="dense"), n, "W0"), "tanh", "a0")
  g.loss(g.linear(g.act(g.conv(h, n, k, "C1"), "tanh", "a1"), out, "W_out"), CROSS_ENTROPY)
  limit_reference(derive_for(g, SGD), {"in": 8, "n": 8, "kernel": 3, "out": 8}, lr=0.1, steps=1, robust=0,
                  virtual=16, sample=64)
  ```
  Expected: an `OutOfReach` row (a window's Gaussian matrix acts on `kernel` shifted copies of the input; not
  modelled). Actual (by reading): `RuntimeError` from the first product.
- Fix: `MatrixUse.limit` refuses (`LimitRefusal`) a kernel use whose weight is grown, until the product is modelled
  as `W` applied to the unfolded windows (`unfold`'s limit already builds them).

### T5. `claim_bridge.NOT_BRIDGED` is stale on rectangular matrices (quality, doc only)

- `NOT_BRIDGED` says `rho != 1` (W^T's covariance factor and Z-dot factor) is "unclaimed; unproved". Lean has it:
  `cdc_master_real_ratios` and `netsor_master_vardim_real_pl` (`claims/vardim.py:539`, `claims/vardim_pl.py:256`),
  whose `used_by` names `GaussianMatrix rho = n_out / n_in`. I checked the conventions agree: forward hat factor
  `t_B = 1`, transposed `t_B = rho`, corrections `gamma_B^-1 C^+ b` equal the code's `s2 * G^-1 g` (forward `s2 = 1`
  with `G = rho C`, transposed `s2 = rho` with `G = C`). `hat_covariance()` / `zdot_coefficient()` still read the
  square claim only. Fix: point the two entries at the VarDim claims, keep "non-PL nonlinearities, control variates,
  parity zeros" as the unbridged part.

## Checked, no finding

- `gaussian.py`: Z-hat covariance and conditional sampling; Z-dot by Stein regression with pre-opposite controls
  (independent of the opposite family's sampled hats); `var` / `s2` for W and W^T; unit-RMS column rescaling; the
  `independent` gate (dependencies are carried conservatively through sums, moments, updates and the tape).
- `GrownMatrix.act`: the powers of r for unequal growing-dim counts (`skew`, `2 skew`, `-skew`) rederived from the
  true variances; they match.
- `limits.py` / `updates.py`: SGD `-lr mult^2`, Adam and Muon `-lr mult` with `eps / mult` in effective units;
  momentum filters against `Momentum.step`; Adam bias correction and step count against `Elementwise.moments`;
  `newton_schulz_core` against `newton_schulz.orthogonalise` (same normalisation, no shape factor; the transposed
  iteration is equivalent); the damped Adam and Muon series' exponents; `AdamPairs.apply`'s sampled sums.
- `Elementwise.limit_rule` admits only damped, per-entry, power-1, non-amsgrad steps: factored, block and Lion steps
  refuse.
- Stated, so not findings: updates read only the gradient's leading order (`updates` docstring); in-sample
  conditioning (`Trace.fill`, `SATURATED`); quadrature-free moments with a null test whose level holds only for
  symmetric null terms (`nulltest` docstring); `select.topk_mask` refuses untracked or tied selectors.
- Skipped as already open: `docs/todo.md` P0.5 list (growing inputs, feature concat, `width^p` dims, copy-sum
  self-correlation, Muon rank regime), `tp/spaces.py` `axis_links` raising, the unchecked `2 skew` Z-dot at finite
  width and the dropped parity of backward CLT terms (`docs/research/tp_calculator.md`).
- Not reached in depth: `tape.py`'s `bilinear` / `_weighted` / `_radial` backward, `slices.py`, and most of the 44
  primitive `limit` hooks beyond add, bias, gain, scale, residual, lerp, mul, dropout, act, linear, feature_reduce
  and norm's entry point.
