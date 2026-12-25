F200-X10 | DONE | 7 premise kinds (A-M) stated with coefficients offered although the model's own graph refutes them; 3 more kept stated beside a refusal

# F200-X10: stated premises the graph refutes (kinds A-M)

Master bbf02df, verified core built (`libtecore.so`), torch CPU. `tensor_engine/assumptions.py` holds 263 module-level
`Stated` kinds (plus builder functions); A-M is 142 of them. I did not probe all 142 in the 45 min: I took the kinds
whose statement is a structural fact a graph can contradict (independence, zero mean, uncorrelatedness, nonzero RMS,
non-cancellation, support) and built one minimal model per kind. Kinds probed and found handled, and kinds not
probed, are listed at the end.

Repro: `python fleet/X10/repro.py` (output: `repro_output.txt`; whether rules are still offered: `flags_output.txt`).
All models are `Linear(8, w) -> ... -> Linear(w, 2)`, traced at widths (4, 8), MSE, ADAM.

## Findings (severity P)

A: coefficients are offered with no refusal, no `Decided(FAILED)`, no `!` flag.

| # | premise kind | minimal model | why the graph refutes it | stated at |
|---|---|---|---|---|
| 1 | `init sum separation` | `h((a(x) - a(x)) + b(x))` (module `a` called twice) | both addends are the same weight on the same input: E[XY] = -RMS(X) RMS(Y), so no rho < 1 exists; the sum is identically 0 | op `sub`; a/b/h.weight |
| 2 | `dense gradient support` (checkable) | same | a.weight's gradient is exactly 0 in every coordinate (measured 0.0) | a.weight |
| 3 | `dense gradient support beyond the sample` | same | same, at every size | a.weight |
| 4 | `LayerNorm uncorrelated coordinates` | `h(LayerNorm(relu(a(x))))`; also `LayerNorm(cat(a(x), a(x)))`, `LayerNorm(one(x).expand(-1, w))` | the statement itself says a common mean violates it; ReLU output has mean > 0, so sum_{i!=j} E[x_i x_j] = n(n-1)(E relu)^2 (measured 3526 vs sum_i E x_i^2 = 42 at n = 256); cat / expand give identical coordinates, correlation 1 | every parameter |
| 5 | `Gaussian activation input` | `h(tanh(relu(a(x))))` | "centred Gaussian N(0, v)": the input is a rectified Gaussian, mean / rms = 0.56, an atom of mass 1/2 at 0 | a.weight, h.weight |
| 6 | `bounded centred share` | `h(LayerNorm(one(x).expand(-1, w)))`, `one = Linear(8, 1)` | the input is constant along the normalised axis: the centred input is identically 0, its share of the RMS is 0 | ln1.*, h.weight |
| 7 | `correlated operands do not cancel` (`provenance.py:901`, not an `assumptions.py` kind; listed because finding 1 hinges on it) | as 1; also `relu(a(x)) - relu(a(x))` | decided FAILED for `h - h` on one tensor, but stated (not refuted) when the two operands are two calls of one module on one input | op `sub` |

Contrast for 1-3 and 7: with `h = a(x); h - h` the engine decides `correlated operands do not cancel: failed (sub:
... identically zero)` and marks every rule `not derived, not to be applied`. Two calls of the same module (the usual
way a user writes it) trace as two `linear` ops on one parameter and the same input, and the cancellation is missed.

B: the derivation is refused (`h = a(x); h - h`), yet premises that same refutation contradicts stay in
`Derivation.stated` / `param_stated`:

| # | premise kind | model | refuted because |
|---|---|---|---|
| 8 | `consumer-sum noncancellation` (at a.weight) | `h((h - h) + b(x))` | h's two consumer contributions are g and -g: they cancel exactly |
| 9 | `change terms not anticorrelated` (a.weight) | same | the two change terms are dx and -dx, correlation -1 |
| 10 | `monomial domain`, `monomial scales`, `monomial small ball`, `monomial moments` (op `mul`) | `h((h - h) * b(x))` | "each factor has positive finite RMS": one factor is the tensor the engine itself decided identically zero |

Stopped at 10.

## Where, and the general fix

All fixes are "decide the premise from structure, state it only where undecided, refute it where the graph
contradicts it"; none is per-architecture.

- 1, 7: `tensor_engine/defn/rules.py:727-728` (`SumRules.joint_value` states `INIT_SUM_SEPARATION` whenever the core's
  moment fact is not `orthogonal addends`, `rules.py:765-766`) and `provenance.py:901`. The cancellation decision reads
  affine lineage of one tensor; it should read lineage up to identical copies (`copies.computed`: same parameter, same
  input, same ops), so two addends that are fixed multiples c1, c2 of copies decide rho = -sign(c1 c2): refuted when
  c1 + c2 = 0, derived (rho = 0 not needed, sum = (c1 + c2) h) otherwise.
- 2, 3: `tensor_engine/param_geometry.py:463` states `DENSE_GRADIENT_SUPPORT` from the declared support class alone.
  A parameter all of whose loss paths pass an identically-zero tensor has support "none": reuse the zero analysis
  (`onset.gradient_free` / the refuted-sum set) before stating, and report it `gradient-cut parameter`.
- 4, 6: `tensor_engine/defn/normalise.py:98` (and `primitives/norm.py:308`) state both for every centred norm.
  Decide from the input's structure: (a) a mean certificate (the core's parity facts: an input not sign-symmetric,
  e.g. after an activation with nonzero Gaussian mean, has a common mean; the centring factor is then
  1 - mean^2/ms, computable by the existing quadrature, instead of 1 - 1/n); (b) `copies` along the normalised axis
  (an expand or a concat of copies): cross moments are known, and a tensor constant along the axis refutes
  `bounded centred share` (`defn/premises.py:84` already has a `refute_premise` path for it; it does not fire here).
  `measurable.uncorrelated_over` already decides this kind of fact for `uncorrelated summed coordinates`.
- 5: the Gaussian-input premise of the tanh / sin forward lower bound is stated for any input. Decide with
  `scalar_maps.scalar_map_of` (already used by `init kinks at bounded density`): input an affine function of one
  centred Gaussian tensor -> derived; otherwise use the moment form the statement already names (kurtosis bounded),
  or state a differently named premise that does not claim a centred Gaussian.
- 8-10: `solve.py:4980` (`_state_consumer_sums`), the change-rule premise, and the product rule set's premises are
  collected without consulting the refuted set. `Derivation.stated_at` (`solve.py:601`) already drops "those refuted
  there" for one op; apply the same filter to premises whose subject (a consumer sum's tensor, a product's factor, a
  change term) is a tensor decided identically zero, and record them `Decided(FAILED)`.

## Probed and handled (no finding)

- `independent product factors`: never stated for `h*h`, `a(x)*a(x)`, `a(x)*b(x)`, `relu(h)*h`; the monomial reading
  is used unless the core proves independence.
- `orthogonal addends`: derived by `Cert.moment` only where true (`0 + b(x)`); `relu(a x) + relu(b x)`,
  `|a x| + |b x|`, `a^2 + b^2` (nonzero means) fall to `init sum separation`, which holds there.
- `fresh masks` (two dropout calls), `injective selection` (a repeating integer index is refused by the frontend),
  `monomial domain` with a divisor (`b / relu(a)`: tensor division refused by the frontend).

## Not probed

The remaining A-M kinds (optimizer / onset / decay / rounding / routing / depth families, e.g. `decay *`,
`attained *`, `grown *`, `eps *`, `Gaussian gate seeds`, `mean-field *`, `first-step *`, `contraction forward *`,
`independent drawn action`, `blocks fit their positions`, `independent input coordinates`): time. No claim is made
about them.

## Environment notes

`apt-get install libgmp-dev libuv1-dev` needed `apt-get update` first; elan was installed for `lake`. The core built
in ~6 min. No engine, test or doc file was edited; nothing was landed.
