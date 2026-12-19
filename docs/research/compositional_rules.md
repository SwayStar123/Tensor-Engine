# Compositional rules: the term derives its rules

**Problem** (audit, 2026-12-19, master 2e0665dd31). `Graph.define` and every primitive pass through `rules.read`, which
accepts ~28 compound shapes and rebuilds each with a shipped builder. Novel ops derive 1 of 11, respellings of shipped
ops 0 of 6; 28 of 44 kinds hand-write a `RuleSet`. The inner readers (`laws.evaluate`, `lipschitz._Walk`,
`diff.adjoint`, `run`, `reads`, `copy`, `accumulate`) are already folds over constructors; the gate is not.

**Target.** `read` is one fold over the canonical term: each constructor's `Transfer` is built from its operands'
`Transfer`s (rulelang already composes them: `_binary(fn, a, b)` takes compound operands). Facts composition loses
(exact cancellations, regime lifts) come from three **invariant readers**, each itself a fold with one theorem. Kinds
end as named terms (presets are data); the checker reads a rule from the op's term (`defn_groups.md`, steps 2-3).

## 1. One rule per constructor

| constructor | value / change / backward | claim (new in bold) | premise |
|---|---|---|---|
| `Input`, `Slot` | port | — | — |
| `Param` | σ / UPDATE / broadcast-summed gradient (`rules.broadcast`) | GAIN_PARAM_GRADIENT, BROADCAST_BACKWARD_SUM | uncorrelated copy gradients |
| `Const`, `Buf` | fixed scale, no change, no pull | GAIN_FORWARD (K) | known scale, else MULTIPLIER_SCALE_BOUNDS |
| `Fac` | k / — / — | — | inserted by `define`, never written by a user |
| `Co` univariate region | §2 (a derived `Activation`) | registry leaves' claims; **CHART_TRANSFER** | law small-ball |
| `Co add`, `sub` | max / max / g each (sub: the subtrahend's sign flips no exponent) | ADD_* | orthogonal addends (core) else non-cancellation stated |
| `Co mul` | a+b / MUL_DELTA / g+other | MUL_* (independent, core); **MONOMIAL_LAW** | §3 |
| `Co div` | α − β / quotient rule / g − β, g + α − 2β | **MONOMIAL_LAW** at (1, −1) | §3 |
| `Co pow c` (sq, sqrt, rsqrt, reciprocal) | homogeneous degree c | **CHART_TRANSFER** at c | c<1: inverse moment |
| `Red sum/mean` | coherent / incoherent count | existing reduction claims | independence along the axis (core) |
| `Red max` | ≤ input; pull to the winner | **MAX_REDUCE** (upper; attained on a law) | tie split stated |
| `Ein` (any arity ≥2) | product law per operand pair, CLT/LLN by summed count | MUL_*, matrix claims | independence (core) else MONOMIAL_LAW |
| `Move` | index-map transport (`reads`) | existing movement claims | — |
| `Stop`, `Draw`, `Sel` | port with no pull / fresh law / detached indicator | existing | Sel: margin law stays a refusal outside a selected sum |
| `Fold`, `Rec` | §4 (iii) | existing stream claims; **NONEXPANSIVE_TRANSITION** | — |

Canonicalisation (§5) leaves one spelling per value, so `neg`, `mul(x, x)`, `div` by a constant or a root and
`pow` at 2, ½, −½, −1 need no rules of their own.
`log` is a registry leaf on a floored positive Θ(1) input; on a growing input its scale is logarithmic, not a monomial,
and it is refused by name of that law.

## 2. Scalar functions: univariate regions become derived activations

The maximal `Co` subterm whose leaves are one tensor `x` and constants is a scalar function φ(x). It is read as **one
`act` op whose `Activation` is computed from the expression**, so every existing act hook (limit, lipschitz, parity,
tails, first step) works unchanged. Derived fields, each a fold over the expression:

- **charts** (P494, refereed: transfer and charts accepted; the sum and s = 0 decisions need their own statements): per sign (x > 0, x < 0) at ∞ and at 0, a signed leading record
  (coefficient A, degree h, error constant B, gap η), propagated by substitution for composition, multiplication for
  products, exact cancellation for sums and real powers with domain checks; bounded parts by an interval range fold
  (a range missing 0 gives a lower bound). Degree-only closure is refuted (x₊ inside y₊ vs (−y)₊), so signs are
  carried. `exp` has no chart at ∞ (growing input refused); `log` has no power (refused by name).
- **derivative**: φ′ by `diff`, charted by the same fold, for the change (a path or endpoint chart on the pair) and the
  backward; parity compositional.
- **law constants**: E φ(Z)², E φ′(Z)² under the stated input law, by quadrature (theory-only: quadrature over the
  assumed law, never a fit).

Exponent at input scale s (one transfer principle: an upper majorant certificate and a lower mass event): s > 0, the
top degree d of the signs carrying mass, all signs of degree d alike and the others no higher, with a 2d-th moment
bound; s < 0, the lowest local degree likewise; s = 0, Θ(1) iff E φ(Z)² > 0 under joint convergence with tail control.
Anything else returns a bound or unknown. Polynomials with abs and ReLU are a complete decidable subclass (exact
polynomial charts); no total algorithm exists beyond such a fixed certificate language, so a refusal names the missing
certificate. Registry leaves supply their charts and claims; the hand `scale` labels (`homogeneous` /
`bounded_input`) become derived for compositions and checked for leaves. The claim is one parameterised theorem,
**CHART_TRANSFER**, instantiated per region.

## 3. Dependent products and quotients

`program.product`'s source-disjointness refusal becomes law selection: the core proves independence → MUL_*; otherwise
**MONOMIAL_LAW**; univariate products (x·σ(x), x·x) never reach it (§2).

One parameterised theorem covers products, quotients and powers (P495, refereed: accepted): **MONOMIAL_LAW**.
For M = Π|X_i|^{k_i} under any coupling, with U_i = |X_i|/‖X_i‖₂:
- (upper) ‖M‖₂ / Π‖X_i‖₂^{k_i} ≤ Π‖U_i^{k_i}‖_{2/w_i} for weights w_i ≥ 0, Σw_i ≤ 1 (generalised Hölder); a negative
  power's factor is an inverse moment, the only premise a denominator needs;
- (lower) P(U_i ≥ a_i for every k_i > 0) ≥ π ⇒ ‖M‖₂ / Π‖X_i‖₂^{k_i} ≥ π^{(1+b₋)/2} Π_{k_i>0} a_i^{k_i}, b₋ = Σ_{k_i<0} |k_i|:
  a joint small-ball on the numerator factors only (no denominator small-ball);
- exponent Σ k_i α_i under N-uniform premises; the exact node interface is 0 < c ≤ E Π U_i^{2k_i} ≤ C.
The joint small-ball is decided when the factors converge jointly in law: it holds iff the limit factors are
simultaneously nonzero with positive probability (quadrature over the stated law); marginal convergence does not
suffice (refuted). The same-row quotient needs no inverse moment: ms(x / √(m + ε)) = m / (m + ε) exactly, between
1/(D + e) and 1/(1 + e) with D a fourth-moment bound and e = ε / E m. MUL_* stays the exact independent case.

## 4. Invariant readers (replace the spelling recognisers)

Each is a fold returning a fact with a soundness theorem in the verified core; a region it certifies is read by one
transfer parameterised by the fact, never by a builder chosen from the shape.

**(i) Degree** (shared with hooks packet R2's `ScaleAction`; one reader, not two). deg_i(t) ∈ ℚ ∪ {⊥} per input:
leaves 0/1, `pow c` multiplies, mul/Ein add, add needs equal degrees, Red keeps, registry leaves their envelope degree
if exactly homogeneous; `add(·, Const ε)` gives "degree d up to a floor", recorded as two branches (today's
`FLOOR_BOUND`). Theorem: t(c·x_i) = c^{deg} t(x) for c>0 on its domain.
**Degree-0 region** (P496, refereed: core accepted; the sphere-profile theorem). A map with degree 0 in x is F(x) = a·Φ(x/|x|) (a the profile's known scale, e.g. n^{-1/2}
for an L2 statistic); value: a·|Φ| on the direction law; change ≤ a·min(2 sup|Φ|, J·D) with J the profile's chord
Lipschitz constant and D the chordal distance of the two directions (D ≤ t/α for α = 1 + [x, Δ]/|x|² > 0: the
unrestricted ‖Δ_⊥‖/‖x‖ bound is refuted); backward DF(x)*g = (a/|x|)·T_U* g ⊥ x through the tangential differential,
two-sided on its image under a surviving-share premise (`BOUNDED_RADIAL_SHARE` generalised). Degree and labels give the
form only: the profile's value bounds, J and the tangential singular values are certified from the region (the value by
composition at unit scale, J and T_U from its derivative), never inferred (referee). For x·r(x) with r of degree
−1, T_U is r(I − x wᵀ), wᵀx = 1, restricted to U^⊥ (singular values ≥ 1). A floor on a positive-degree statistic gives
two branches with exact interpolation errors and the crossover; LayerNorm is the same on the centred map, off constant
rows. Covers RMS, L2, LayerNorm (centred x, see (ii)), x/mean|x|, x/m₄^{1/4}, multi-axis statistics.
Deletes `normalise.parts`, `structure.core` / `_statistic` / `projection`, the `_coordinate` normalise arm,
`normalise.applies`, the L2 / CENTRED string flags (sum vs mean is the reduction's count exponent).

**(ii) Shift character** along a label a: each node is invariant, shifted (+c), scaled (·e^c) or unknown. sub of two
shifted is invariant; Red max/mean/logsumexp over a of shifted is shifted; exp of shifted is scaled; Red sum over a and
mul/div by invariant keep scaled; div of two scaled is invariant; Stop keeps. With a **range** fold (intervals; registry
ranges; exp of nonpositive ∈ (0, 1]) it gives: out(x) = out(x − stop(max_a x)) (licenses the bounded-exp regime for
any spelling), D out·1_a = 0 (the centred backward), and ratio-to-own-sum of a positive term ⇒ simplex. A certified
ratio is read by the normalised-exponential claims (attention scale, BOUNDED_LOGITS), applied to the invariant logits,
with key/feature role from the label sort. Deletes `softmax_parts` (rules.py:256, bounds.py:180, queries.py:296), the
patterns at rules.py:200 and queries.py:304, and `selection.parts` (a selected sum is Sel times a ratio).

**(iii) State affinity** for `Rec`: next = A(at)·state + u(at) by the degree fold in the state slot (≤ 1) and `diff`
for A. **NONEXPANSIVE_TRANSITION** (P497, refereed: core accepted): the exact one-step test is A*A ⪯ r²I; it is
compositional (products multiply bounds, orthogonal sums take the max, convex mixtures, isometries, I − VCV* with
‖I − C‖ ≤ 1, I − βkkᵀ iff 0 ≤ β‖k‖² ≤ 2, diag(g) iff |g| ≤ 1; the range fold supplies g, (i) supplies ‖k‖). From the
transition alone the memory is L = min(T, H) (H = 1/(1−ρ)), coherent L², incoherent L in mean square, and erasure does
not shorten it. A shorter memory needs separate evidence: a write tied to the erasure (deterministic min{(βL)², βL}),
and values independent of the keys and centred (exogenous design: min(L, d/β), today's erasure horizon,
`delta_rule_state_cap`). The reader keeps the transition, write relation, cross term and read covariance as separate
facts. Deletes `scan.rank_one`'s slot names (q, k, v, beta, decay) and `Transition.matches`; `alternating.py` and
`Core/Alternating.lean` go once a Sinkhorn step is two certified ratio-to-own-sum regions in a `Fold`.

## 5. Canonical form and metadata-free define / agrees

`defn/canonical.py`: a hash-consed normal form, used for analysis and comparison only (`run` executes the user's
term; the term-vs-torch differential stays). The vocabulary is the engine's existing instruction names, one spelling per
value; exact real identities, each a one-line lemma on the denotation, terminating: neg x, mul(x, −1) → one form;
add(a, neg b) → sub(a, b); mul(x, x), pow(x, 2) → sq; pow ½ on a nonnegative operand → sqrt (`sqrt0`'s zero slope stays
its own leaf); pow −½, reciprocal∘sqrt, div(1, sqrt) → rsqrt; div(x, sqrt y) → mul(x, rsqrt y); div by a Const → mul by
its inverse; nested Const factors folded; commutative operands (add, mul, max, min, Ein) ordered by (leaf class, DAG
size, structural hash), so a constant or parameter factor is always last; Red(sum, mul) → Ein (rules.py:399 today);
labels alpha-normalised. Never a rewrite onto a named function (max(x, 0) is not rewritten to relu: §2 derives it).

- `define` infers `Red.statistic` and axes from labels and the input's recorded layout, and inserts `Fac` at every
  parameter use the gauge multiplies; user terms carry neither.
- `agrees(cell, actual)` = canonical DAG equality up to alpha-renaming. Deletes the field-by-field equality and its
  exceptions in `correspondence.py:39-98` (the Fac swap, the Param-first Ein swap, the `labels/name/axes` exclusions).
- Interim (until §6 step 8): `define` emits one op per canonical atom; a region certified by §2 or §4 is one op whose
  attributes are computed from the region.

## 6. Migration order (each step lands alone, gated by `tests/test_generality.py`'s shrink-only list)

Probe sets: the gate's respellings (R) and novel ops (N); counts are the gate's at each landing.

| step | lands | deletes | probes it should turn |
|---|---|---|---|
| 1 | canonical form; metadata-free define / agrees | correspondence exceptions; operand-order loops in `structure.core`; Const-placement arms (rules.py:369-372 collapse to one) | R: rms_*, half_*, residual_ba, linear_* |
| 2 | §2 derived activations; CHART_TRANSFER (P494) | single-Input activation arm; frontend `FRACTIONAL_POWER` / pow refusals | R: silu_exp, sigmoid_tanh, gelu_tanh_hand, relu_max, abs_relu; N: swish_hand, softsign, sine_skip, smooth_clip, phase_gate, rms_pool |
| 3 | leaf `Param` / `Const` transfers; §3 laws; P495 claims | gain, shift, offset, lerp, scale arms (rules.py:356-372) and `diagonal` / `interpolate` / `fixed` as builders | N: glu_tanh, gated_residual, parallel_act, scaled_residual, lerp_rewritten |
| 4 | degree reader (with R2) + scalar normaliser; P496 claims | §4 (i) list | R: layer_*; N: rms_two_axes, powermean4, mean_abs_norm |
| 5 | shift + range readers, ratio regions | §4 (ii) list; softmax / feature_softmax / sink_softmax as distinct builders | R: softmax_*; N: softmax_bias, softmax_temp*, learned_temperature, softmax_two_axes, softmax_capped |
| 6 | generic `Ein`: summed count + independence; KEY role from label sort | `_contraction` layout shape (rules.py:302), `key_sum.over_keys`, `contract_premises` claim-name matches | R: scores_*; N: transposed_weight, sigmoid_attention |
| 7 | state affinity; P497 claims | §4 (iii) list | N: cumsum_mixer |
| 8 | hand `RuleSet`s → `read(kind.defn)`, add and linear first; then the Lean selector reads the term | the 28 hand `RuleSet`s one kind at a time; `Core/CertData.lean:617-625` op-kind dispatch, `NetsorRowTie` kind arms | — (derive-must-match on the golden) |
| 9 | frontend lowers unregistered fx subgraphs to terms → `define` | `frontend._norm_statistic` rewrite (F-4), registry-name lowering (F-12) | traced respellings |
| 10 | attrs the term can express move into it | `op.attrs` keys in `laws` / `slots` / `init` (init.py:209, 266), `structure.py:426` | — |

Each step: a derive-must-match test (the shipped kind's coefficients from the composed reading equal the hand rule's on
the derivation golden, or the difference is an explained correction), respelling and variant probes as coefficient
tests, no-core conservative path, and the deletions in the same change (CLAUDE.md "Calculus first").

## 7. Hooks plan v2: re-scope, do not switch per kind

The integration review of the first passes (2026-12-19) found none ready: switching D would newly refuse 31 init moments
on 68 corpus graphs and crash provenance on 5; O would change release-model readings (no CLT, own-key-reset or
attainment credit); X and W are partial; E, Z, G and U are blocked on prerequisites. The missing pieces are the same
laws §1 needs: D lacks a proved additive second-moment identity (the `add` constructor's law), O lacks CLT credit (the
`Ein` constructor's law). So:

- **No packet switches a kind.** Each packet is re-scoped to the per-constructor fact its hook needs, written once as a
  case of the constructor fold (§1) and consumed by both the hook and `read`; it lands when the fold covers every
  constructor its corpus uses, judged by the derivation golden and the generality probes, not by kind.
- **D and O** build the `add` and `Ein` moment laws (orthogonal addends with the sum and given-input excuses; CLT over the
  summed count with attainment) in the core, then switch. **X and W** continue as constructor folds (index maps,
  Lipschitz). **E** merges into step 9 (traced surfaces lower to terms). **Z, G, U** proceed when their prerequisites do.
- **R2**'s degree reader is §4 (i)'s; **M2** and **J** consume §2's charts and §4's regions for norms and softmax;
  **T·C4** and **R2·C2** wait for steps 4 and 7. None builds on `normalise.parts`, `softmax_parts`, `selection.parts`
  or `rank_one`.

## 8. Out of scope

- Logarithmic scales (log or exp of a growing input): not a monomial exponent; refused by name.
- Margins of a selection outside a selected sum (top-k jump laws): `Sel` stays a refusal there.
- Joint laws beyond Hölder plus small-ball (e.g. attention concentration at growing logits): the normalised-exponential
  claims keep them, applied through (ii).
- TP limits (`limit*` hooks, parked by the hooks plan) and unit-scaling constants beyond quadrature: Θ only here.
- Canonical forms are never executed; numerics (rsqrt vs 1/√, eps placement) are the user's term's.
