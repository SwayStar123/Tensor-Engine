# Compositional rules: the term derives its rules

**Problem** (audit 2026-12-19, master 2e0665dd31): `rules.read` accepted ~28 compound shapes and rebuilt each with a
shipped builder; novel ops derived 1 of 11, respellings 0 of 6; 28 of 44 kinds hand-write a `RuleSet`.
**Target:** `read` is one fold over the canonical term, each constructor's `Transfer` composed from its operands'.
What composition loses comes from three invariant readers, each a fold with one theorem. Kinds end as named terms; the
checker reads a rule from the op's term (`defn_groups.md`, steps 2-3).

## 1. One rule per constructor

| constructor | value / change / backward | claim | premise |
|---|---|---|---|
| `Input`, `Slot` | port | — | — |
| `Param` | σ / UPDATE / broadcast-summed gradient | GAIN_PARAM_GRADIENT, BROADCAST_BACKWARD_SUM | uncorrelated copy gradients |
| `Const`, `Buf` | fixed scale, no change, no pull | GAIN_FORWARD (K) | known scale, else MULTIPLIER_SCALE_BOUNDS |
| `Fac` | k | — | inserted by `define` |
| univariate `Co` region | §2 | **CHART_*** | law small-ball |
| `add`, `sub` | max / max / g each | ADD_* | orthogonal addends (core), else stated |
| `mul`, `div`, `pow` | Σ kᵢαᵢ | MUL_* if independent (core), else **MONOMIAL_*** | §3 |
| `Red` sum / mean | coherent / incoherent count | reduction claims | independence along the axis (core) |
| `Red` max | ≤ input, pull to the winner | **MAX_REDUCE** | tie split stated |
| `Ein` | per label role (sort): CLT/LLN, key sum, matrix | MUL_*, matrix, attention claims | independence (core) |
| `Move` | index-map transport | movement claims | — |
| `Stop`, `Draw`, `Sel` | no pull / fresh law / detached indicator | existing | `Sel` margins refused outside a selected sum |
| `Fold`, `Rec` | §4 (iii) | stream claims, **TRANSITION_*** | — |

`log` is a leaf on a floored positive Θ(1) input only; on a growing input its scale is not a monomial (refused).

## 2. Scalar regions (P494, refereed)

The maximal `Co` subterm with one tensor leaf x is φ(x), read as one `pointwise` op whose term is the region. Per sign at
∞ and at 0 a chart (signed leading record: coefficient, degree, error, gap; exact polynomials for poly/abs/relu; interval
ranges for bounded parts), propagated by composition, products, exact cancellation and rational powers; signs are carried
(degree-only closure is refuted). Exponent: s > 0 the top degree over signs with mass (all alike, a 2d-moment bound);
s < 0 the lowest local degree; s = 0 Θ(1) iff E φ(Z)² > 0 under joint convergence (P500: a total Gaussian decision is undecidable for the full leaf set; a restricted language is decided). Change and backward from φ′'s chart. Polynomials with
abs and relu are complete; elsewhere a refusal names the missing certificate. Registry leaves supply their own charts.

## 3. Dependent products and quotients (P495, refereed)

For M = Π|Xᵢ|^{kᵢ} under any coupling, Uᵢ = |Xᵢ|/‖Xᵢ‖₂: upper ‖M‖₂/Π‖Xᵢ‖₂^{kᵢ} ≤ Π‖Uᵢ^{kᵢ}‖_{2/wᵢ} (Σwᵢ ≤ 1; a
denominator needs only its inverse moment); lower π^{(1+b)/2} Π aᵢ^{kᵢ} from one joint small-ball event on the numerator
factors (b = Σ_{kᵢ<0}|kᵢ|). The small-ball is decided under joint convergence in law (marginal is refuted). The same-row
quotient is exact: ms(x/√(m + ε)) = m/(m + ε), no inverse moment.

## 4. Invariant readers (replace spelling recognisers)

**(i) Degree.** deg_i(t) ∈ ℚ ∪ {⊥} per input, one rule per constructor; a floor `add(s, ε)` records two branches.
Shared with hooks packet R2. A degree-0 map is F(x) = a·Φ(x/|x|) (P496, refereed): value a|Φ|; change ≤ a·min(2 sup|Φ|,
J·D) with D the chordal distance (the unrestricted ‖Δ⊥‖/‖x‖ bound is refuted); backward (a/|x|)·T_U*g ⊥ x, two-sided under
a surviving share. Profile constants are certified from the expression (P499), never inferred from degree. Deletes
`normalise.parts`, `structure.core` / `_statistic` / `projection`, the normalise arm and the norm-kind string flags.

**(ii) Shift and range.** Under x ↦ x + c·1_a each node is invariant, shifted, scaled (e^c) or unknown; with an interval
range fold this gives out(x) = out(x − stop(max_a x)), a gradient summing to zero along a, and simplex membership of a
positive ratio-to-own-sum. A certified ratio is read by the normalised-exponential claims on its invariant logits.
Deletes the three `softmax_parts`, two spelling patterns and `selection.parts`.

**(iii) Transitions (P497, refereed).** A `Rec` affine in its state with A*A ⪯ r²I, certified compositionally (products,
orthogonal sums, convex mixtures, isometries, I − βkkᵀ iff β‖k‖² ∈ [0, 2], diag(g) iff |g| ≤ 1). Memory L = min(T, H):
coherent L², incoherent L; erasure alone does not shorten it; a tied write or exogenous centred values (today's
`delta_rule_state_cap`) are separate evidence. Deletes `scan.rank_one`'s slot names and `Transition.matches`; Sinkhorn's
fixed list (`alternating.py`, `Core/Alternating.lean`) goes once its steps are certified ratios in a `Fold`.

## 5. Canonical form and define / agrees (step 1)

`defn/canonical.py` proposes one spelling per value (existing instruction names; operand order by leaf class, size and
hash; constants last; x·x → sq; div by a root or a constant rewritten; never onto a named function). `agrees` accepts a
non-identical spelling only through the core's `equivalent` (`Core/Canonical.lean`: equal value and VJP on the evaluable
fragment); without the core, exact equality only. `define` infers `Red.statistic`; users never write `Fac`. Canonical
forms are analysis only: `run` executes the user's term.

## 6. Migration order

Each step: derive-must-match on the derivation golden (or an explained correction), its probes as coefficient tests,
a no-core conservative path, and its deletions in the same change. Probe counts are the generality gate's.

| step | lands | deletes | probes |
|---|---|---|---|
| 1 | §5 | agrees exceptions, operand-order loops, duplicated arms | rms_*, half_*, residual_*, linear_* |
| 2 | §2 charts and the `pointwise` kind | single-input activation arm, frontend pow / rsqrt refusals | silu_exp, sigmoid_tanh, gelu_tanh_hand, relu_max, abs_relu, swish_hand, softsign, sine_skip, smooth_clip, phase_gate |
| 3 | leaf transfers, §3 claims | gain / shift / offset / lerp / scale arms and their builders | glu_tanh, gated_residual, parallel_act, scaled_residual, lerp_rewritten |
| 4 | §4 (i) | §4 (i) list | layer_*, rms_two_axes, powermean4, mean_abs_norm |
| 5 | §4 (ii) | §4 (ii) list | softmax_*, learned_temperature |
| 6 | generic `Ein` by label role | layout shapes, `key_sum.over_keys`, `contract_premises` name matches | scores_*, transposed_weight, sigmoid_attention |
| 7 | §4 (iii) | §4 (iii) list | cumsum_mixer |
| 8 | hand `RuleSet`s → `read(kind.defn)`, add and linear first; Lean selector reads the term | 28 hand rule sets; `CertData.lean` kind dispatch, `NetsorRowTie` arms | derive-must-match |
| 9 | frontend lowers unregistered fx subgraphs to terms | `_norm_statistic`, registry-name lowering | traced respellings |
| 10 | attrs the term can express move into it | `op.attrs` reads in laws / slots / init | — |

## 7. Hook packets: re-scoped, no per-kind switches

The first passes were not ready (D would refuse 31 init moments on 68 graphs; O would change release readings). Each
packet is re-scoped to the per-constructor fact its hook needs, written once in the fold of §1 and consumed by both the
hook and `read`. D and O first build the `add` moment law and the `Ein` CLT law in the core; X and W continue as
constructor folds; E joins step 9; R2's degree reader is §4 (i); M2 and J use §2 and §4; T·C4 and R2·C2 wait for steps
4 and 7. None builds on the recognisers §4 deletes.

## 8. Out of scope

Logarithmic scales; selection margins outside a selected sum; attention concentration at growing logits (kept in the
softmax claims); TP limits; unit-scaling constants beyond quadrature.
