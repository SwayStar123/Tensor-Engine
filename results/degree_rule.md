# Degree rule (census stage 2): not landed; re-scope

Task: make the `aten_lowering` "has no scalar law" sites and `defn/rules.py`'s "other coordinatewise fn" refusal
derive by a core-decided degree rule (homogeneous maps by `Core/Degree.lean`; transcendentals on a certified range read
as scale 1). Kill if a probe needs a fact other than degree, range or nonzero denominator.

Census context: `results/contraction_census.md` §5 makes stage 2 conditional on stage 1 (core-sourced init coherence,
one `Ein` visitor), which has not landed.

**Verdict.** The degree rule alone moves **0** of the target probes. Nothing landed, so no coefficient changed.

- **Kill, by the stated criterion** (an extra fact is needed):
  - temp_inner_simplex: simplex;
  - softmax_live_max, softmax_temp_hand, temp_extra_exp, temp_reordered: an order statistic, or softmax shift
    invariance, which the core does not decide (`core.degrees` has slots only for inputs and parameters);
  - softmax_two_axes: a mixed position×feature reduction law.
- **Not killed by facts, but blocked on reach beyond the degree rule** (allowed facts plus new machinery):
  - softmax_noshift, softmax_mean_shift, mean_abs_norm, powermean4, rms_pool: graph-level broadcast arithmetic,
    plus sign or floor propagation across a chart cut, onset certificates and the literal budget (detail below);
  - softsign: a chart slope for `rect`.

## Method

On master `bbf02df8` with the core built, each probe was run through `g.define` + `derive_for(ADAM)`. Then the rule was
applied as throwaway local patches, never committed, and the probes re-run. The patches:
- the canonical proposal `a/b → a·reciprocal(b)`;
- reading reciprocal, sqrt and rsqrt regions by degree when `core.chart_profile` refuses;
- turning off the unit quadrature check and the literal budget;
- matching `agrees` operands by equality.

An independent reviewer reproduced the master refusals, the chart refusals and the "matching axes" gate. The other
gates in the "first gate" column come from the uncommitted patches only (J).

## Per probe

| probe | master refusal | first gate after the patches | needs |
|---|---|---|---|
| softmax_noshift | `Co(div)`: nonzero denominator | `Co(mul)`: matching axes on pointwise ports | broadcast product `e·(1/Σe)` [reach]. Not independence: `_moment_reading` falls back to `MONOMIAL_EXPONENT`, and `x*recip(x*x+1)` derives on master |
| softmax_mean_shift | same | `Co(sub)`: matching axes | same, plus broadcast subtract [reach] |
| softmax_two_axes | same | `Red[b]`: homogeneous reduction axis | mixed reduction [fact/reach outside D] |
| mean_abs_norm, powermean4 | `Co(div)` / `Co(rsqrt)` | the eps 1e-6 literal budget [2⁻¹⁴, 256] (a Python gate, `defn/regions.py:344`); then the float32 profile re-check | sign/floor lost at the chart cut [range propagation: `x*recip(meanabs+1)` refuses even with literal 1], and broadcast [reach] |
| rms_pool | `Co(sqrt)`: chart refuses | "uniform-input onset certificate" (`Pointwise.forward_value`) | an onset law at a nonnegative input [extra]. `core.degrees` already gives degree 1, and the nonzero premise is allowed |
| softsign | `Co(div)` (abs is a registry boundary) | `Co(reciprocal)`: transfer across a registry boundary | a chart slope for `rect` [core reach] |
| softmax_live_max, softmax_temp_hand, temp_reordered | `Red(max)` in the value path | unchanged | order statistic, or shift invariance (not decided by the core) |
| temp_extra_exp | same | unchanged | the above, plus closed-constant folding (`softmax(x/exp(log 2))` refuses on master even unshifted) |
| temp_inner_simplex | same | unchanged | additionally Σ softmax = 1 |
| abs_max, cumsum_mixer | order statistic / recurrence | unchanged (stay refused, as specified) | — |
| scores_ein, scores_reduce, sigmoid_attention | Gram law | not in scope (stage 1) | — |

## What the core decides today, and why it is not enough

- **The chart's semantics cover all of ℝ.**
  - `calculus.input` carries no sign, `Summary.inv` and `Summary.power` need nonzero and nonnegative arguments, and
    `Dilation` holds for every `x`.
  - So `reciprocal`, `sqrt` and `rsqrt` of a bare port are refused for every sign flag; `positive` only changes the
    unit law.
  - Composite arguments with a provable sign do work: `recip(sq+1)`, `rsqrt(sq+1e-6)` and `x/(sq+1)`.
- **`core.degrees` (`Core/Degree.lean`) gives the value degree only.**
  - rms_pool gets exactly 1; mean_abs_norm, powermean4 and softsign get a FloorDegree.
  - It does not decide its domain hypotheses (nonzero divisors, real roots) and makes no derivative claim.
- **No claim credits a degree-sourced profile.** `CHART_TRANSFER`'s Lean statement is tied to `Chart.compute`.
- **The D rule proper needs:**
  - a half-line domain for the chart (`Dilation` on (0, ∞)), with a sign decision for the arguments of `inv` and
    `power`;
  - Euler's relation (f′ has degree d − 1);
  - a claim over both. That is a new decider plus its proof.
- **The aten site (`aten_lowering.py:417/429`) is reached only by ops with no term** (atan and argmax:
  `tests/test_aten_lowering.py:262,271`).
  - div, pow, reciprocal and rsqrt lower through `SCALAR`, and sqrt lowers as an activation; all of them fail later,
    in `defn/rules.py`.
  - Deriving atan-like transcendentals needs a term for each first. The degree rule cannot supply one.
- **`defn/rules.py:470` is reached by graph arithmetic on tensors with different axes, or with a divisor that is not a
  table**, not by a missing degree.

## Owner metrics (before = after: nothing landed)

- Hand-written per-op rule lines in the area: unchanged.
- Generality probes deriving: 35/52 (17 in `tests/generality_known_failures.txt`), unchanged.
- Certified exponents: unchanged (no graph touched). Reference, from the strict check on the shipped readings these
  probes would map to:

  | reading | certified | uncertified |
  |---|---|---|
  | softmax_temp | 2 | 2 (spread pooling unstated) |
  | rms_user | 3 | 1 (exact minimum) |
  | sigmoid_tanh | 4 | 0 |

## Recommended order (J)

1. **Broadcast arithmetic between graph tensors, plus sign/floor propagation across a chart cut**, so that
   `1/(Σe)` and `1/(mean|x|+ε)` keep their certified positive floor. Allowed facts only.
2. **Chart half-line domain + Euler slope + a claim** (core decider and proof): the D rule proper. Together with item 1
   this targets softmax_noshift, softmax_mean_shift, mean_abs_norm and powermean4 (untested).
3. **Onset certificate for degree-read roots** (rms_pool).
4. **Not stage 2:**
   - shift invariance as a new verified decision: it would be needed for the four max variants, and is not a decision
     `core.degrees` makes today;
   - simplex (temp_inner_simplex);
   - mixed reductions (softmax_two_axes);
   - a `rect` slope in the chart (softsign).
