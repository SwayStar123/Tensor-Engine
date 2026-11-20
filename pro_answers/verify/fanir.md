# Referee: fanir-fable (fan-function IR), read against origin/cl-v41-streams 1971e74d4

**Verdict: the mathematics is right. Implement a fan inside `fixpoint.py`, and a fan as the output of a derivation. Do
not adopt the IR-wide `Fan` Scale or the generator `Graph.along` lifting (Stage A/B).** That design rests on (E), which
is false for shipped rules on the very cell that motivates it.

## 1. The mathematics (re-derived; independent exact check)

Script: `C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref_fan/check.py`,
with `mutate.py`, `mutate_c.py` and `control.py`. Everything is computed in `fractions`.

The random maps are max-min of `a0 + a.w + sum h_k [b_k + beta_k.w >(=) 0]`, with `a, beta, h >= 0` and `h` possibly
+oo. So they are monotone and discontinuous, and both lsc (strict steps) and usc (non-strict steps) occur. A coordinate
at +oo is read by the sup-extension.

| test | oracle | result |
|---|---|---|
| B, 1-D, 3000 maps | infimum of the pre-fixed set, cell by cell | equal on all 3000 |
| C, 2 variables, 1200 systems (600 with many +oo coordinates, 600 capped and finite) | direct 2-D candidates (local-uniqueness lemma), exact fixed-point check, grid falsification of leastness on 300 | equal on all |
| D, continuous systems on rays `(t, 1)`, 4200 (system, t0) pairs | `mu(t0) <= mu(t0 +- 1/1000)` | 0 violations; 203 upward jumps, every face holding the lower value |
| detectors can fire | slope-0-only list; reading `x(y)` from the neighbouring cell | 139/1000 and 42/300 disagree |

Named cases all reproduce:
- `min(x+y,w), min(y+x,w)` gives `(0,0)`.
- `x=min(x+y,w), y=x+y` gives `(0,0)`.
- `x=max(1,x+y), y=min(x,1)` gives `(+oo,1)`.
- The non-lsc `g` has least fixed point `2c`.

Claim by claim:
- **Prop. 1, I2, I3, size bound:** correct and standard.
  - Small inaccuracy: "orthant cut by path signs" is relatively open only if the coordinate faces are split.
  - This is harmless. B needs only `v >= 0`, which supplies candidate 0, and I2 extends by continuity to the closure.
- **Theorem B: correct, but the new candidates are superfluous.** Fix `r`. A finite lfp `b > 0` of a monotone `g` is
  the right end of an open interval on which `g > id`. So `b <= g(b-) <= g(b) <= b`, and `b` is the fixed point of that
  interval's piece. That piece has slope `a < 1`: `a = 1` puts fixed points below `b`, and `a > 1` puts `g < id`
  below `b`.
  - So the **shipped list `{0} u {c/(1-a) : a < 1}` is complete for every monotone PL map, continuous or not**.
    `mutate.py` gives 0/3000 disagreements; `mutate_c.py` runs elimination with the shipped list and gives 0/500.
  - Hence the claim "the general list is needed once G jumps" (3.2) is false. Corollary B' is the shipped
    `_least_candidate` rule unchanged.
  - **T9's mutation "dropping breakpoints from K breaks T4" can never fire**; replace it.
  - The Lean item 2 shrinks to this 1-D lemma.
- **Lemma E and Theorem C: correct**, including the sup-extension at +oo and mutual dependencies through +oo.
  - Caveat: the PR's named "mutual waits" are trivial, since 0 is a fixed point and one Kleene step decides it. The
    random systems are what show generality.
- **Theorem D: correct.** The joint-lsc composition step checks out. Consequence (i) agrees with `_by_cells`' `Jumps`
  ordering. The punctured-hull wording in 3.5 is what makes "neither hull" true.
- **Prop. 2: correct and elementary.** `f^*` is usc, and a least continuous majorant must equal `inf = f^*`.
- **Prop. 3:** correct; sublevel sets of lsc functions are closed.
- **False targets (3.5):** correct.
- **Theorem L:** correct, with one wording fix. A disjunction's lexicographic maximum is a lex-*selection* among the
  branches (Prop. 1.5 `where`), not a pointwise max.
- **Theorem F:** a tautology given (E). Everything rests on (E); see section 2.
- **4.3** ("the per-ray LP already solves its ray's lfp for `S`, `Sprop`"): not checked; treat it as unproved.
- **"1500 random systems":** these were continuous max-min-affine only, against float Kleene with a 1e4 threshold. That
  is weaker than claimed; my run covers discontinuous inputs and +oo.

## 2. The code (git show only)

- **Citations:** accurate up to off-by-ones.
  - Off-by-ones: `exponents.py:572` is the decorator (mono_max is at :573); `:750` is inside `_normal_form`; `fixpoint.py:51` is the decorator
    (bounded is at :52).
  - Misattributions: `_Channels.rule` (:611) is a no-op, and the real hook is `_EvalContext.rule` at `solve.py:5681`.
    `ParameterRegion.nonnegative` is closed, not relatively open (`_parametric_affine.py:229`).
  - `_by_cells` (`fixpoint.py:218-267`) already does what Corollary B' describes: the cell arrangement (`_Cells`), the
    least candidate per cell, and the Ovchinnikov assembly. What it cannot do is *return* a jump, a +oo cell, or a
    parametric result: those raise `Jumps`, `Diverges` or `_Parametric` (:240, :250, :256), and the wait loop is
    :117-127.
- **Raw-reader list (section 5): badly incomplete.**
  - About 150 `is_mono`/`is_envelope` calls in 45 modules treat "not Mono" as "Envelope" (`exponents.py:219-221`).
    Among them are `primitives/base.py`, `calculus.py`, `sde.py`, `rule_memo.py` and `claims/attainment.py`.
  - `claims/core.py:408,534` rebuilds any non-Mono key as an `Envelope`.
  - `EnvelopeRule` certificates (`claims/solver_certificates.py:678-720`) assume an Envelope.
  - `_cone_family.parametric_row` whitelists Mono and Envelope (`solve.py:5469-5475`).
  - `frozen_reads.py:114,148` returns None for a non-Mono.
  - `known` is typed `dict[str, Mono]`.
  - A `Fan` reaching rules unguarded would be silently misread. The proposed `_groups` test does not catch this.
- **"No new LP":** true for the per-ray LP. `.const.at(weights)` (`solve.py:2491, 2421`) is always read at a concrete
  ray: axis rays, diagonals, or `_couplings`' samples.
  - The atlas work is new code: `_bound_cell` must return a region, and `verify_atlas` needs strict and equal analogues
    of `region_implies_nonnegative`. `atlas_scale` and the `parametric_row` whitelist are also new.
  - Pins read `streams[...].get(axis)`, the value on the axis ray only (:4826-4833), and are assembled as products of
    per-axis solves (:4692-4698, :5264).
  - The sampled coupling fallback fits continuous PL with one-sided slopes (:5331-5350). A step constant that reaches
    `_couplings` would be misfit with no warning. Only a per-cell evaluation keeps Fans away from it.
- **Hypothesis (E) is false for shipped rules under a basis change.** The likely violators, ranked:
  1. **Axis-restricted free multipliers.** Examples: `free_axes=(depth,)` residuals (`model_zoo/models.py:258,261`)
     and `("width",)` scores and readouts (:130, :148).
     - `Graph.along` sets `free_axes` to `()` unless every axis in the ray is free (`graph.py:605-606`), and
       `solve.py:4713-4715` then pins alpha to 0.
     - A generator `(width 1, depth 1)`, the generator of mHC's `n >= L` cells, cannot express "alpha depends only on
       depth".
     - This already fails for single-ray `along`, and the tests say so (`test_held_init_certificates.py:46-47`,
       `test_piecewise.py:822-830`).
  2. **`batch` and `tokens` are names, not mapped scales.** See `sde.py:28-29`, the refusal at `:943-952`,
     `primitives/base.py:1303`, `counts.py:73`, `graph.py:165` (`couples_examples`), `solve.py:3584`, and
     `param_geometry.per_example`. A generator that mixes batch or tokens double-counts batch or refuses, and the spec's
     `"~i"` naming breaks even pure coordinate generators.
  3. **Basis-dependent solver pins.**
     - `_crossed_fans` / `_crosses` (`solve.py:5066-5083`) take per-coordinate signs: a gap of (inner 1, outer -1)
       reads 0 on the generator (1,1), so the init is held instead of crossed.
     - `init_independent_of`, `fixed` and `pinned_factors` are keyed by axis.
     - Stream and init pins are products over the basis axes, so in generator coordinates they become an interpolation
       between generator solutions.
  4. **Global predicates over the cone.** These are `strictly_below` (`calculus.py:2313`, `capture.py:435`),
     `exponents.leading` (`concat.py:149`), `capture._rank`, and the `le` guards in `base.py:1295-1304`. A cell run
     takes other branches. That is often better, but it is not "the same rule lifted".
  - The claim that (E) is "the engine's standing premise, what `evaluate_at` checks" is overstated. `evaluate_at`
    projects only the evaluation; the LP runs in the original axes (`solve.py:5214`). Whole-derivation along-ray tests
    cover only hourglass, `readout_into_stack` and `two_branch`, and they carry documented exceptions.
  - **T7 would fail on day one**, so Stage A is blocked by its own test.

## 3. Generality and cost

- The theory is fully general, with no mHC case. Jumps and +oo come out of the fixed-point rule as values.
- **Stage A as specified:**
  - It needs one full derivation per final simplicial cell, faces included, plus the first pass. For V4.1 (795 s,
    findings_log 2026-11-19) the mHC form alone gives 3 cells (two wedges and the face), about 4 × 795 s.
  - With the router's divergence forms, d = 4 axes and m forms, it is O(m^3) cells: hours per model.
  - In d = 2, cells are already simplicial. In d >= 3 a k-gon cell costs k - 2 triangles plus k - 3 interior faces,
    each a derivation.
- **Per-leaf derivation in the original axes** (section 4) costs one derivation per *distinct* leaf vector of the
  streams' fan. For mHC that is 2 (cap, lower), not one per cell; the face shares lower with `n < L`.
- Every graph without a jump stays byte-identical (I3). Today only the V4.1 replica pays.

## 4. Go / no-go and order

1. **GO — fan inside `fixpoint.py`. No IR change.**
   - `_by_cells` returns its per-cell values as a sign-tree fan over (rays and the remaining variables).
   - `substituted` gains the +oo read (`at_infinity`, Lemma E).
   - The wait loop and `_Parametric` go.
   - The result is an `Envelope` where continuous; otherwise it carries the fan, as a value.
   - The candidate rule is unchanged (section 1).
   - Lean: the 1-D completeness lemma above, plus Bekić instantiated over `ℝ≥0∞` with the sup-extension (Fable items
     4-5).
   - Tests: T4, T6, and T5 with a discontinuous, +oo oracle like `check.py`. Replace T9's dead mutation with "neighbour
     read" (`control.py`).
2. **GO — a `Fan` of coefficients as the derivation's output, by per-leaf derivation in the original axes.**
   - For each distinct leaf vector, derive with the streams pinned to it, and read that derivation's rule on its
     cells.
   - This needs only the engine's existing contract (a rule correct on every ray of its own graph), not (E) under a
     basis change.
   - Extrapolation outside a cell can only add refusals; it cannot change a number on the cell.
   - `Fan` lives only in `Derivation`, reports, `rules_data` and codegen at concrete sizes (`Fan.value(ratios)`, exact
     signs).
   - Report jumps and +oo per cell, with 6.3's stated premise.
   - Tests: T3, T10.
3. **LATER — `atlas_scale`** for the LP's own regional jumps (`parametric_verify.py:62`). This is new verification code,
   independent of 1-2.
4. **NO-GO — `Fan` as a third `Scale` through every rule, and generator `Graph.along` (Stage A/B).**
   - Reopen only after (E) has been made true by its own project:
     - free axes as linear-subspace constraints;
     - batch and tokens carried as scales, not names;
     - basis-free pins and crossed-fan tests.
   - Even then, weigh the per-cell cost.
