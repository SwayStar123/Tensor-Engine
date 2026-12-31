"""Nondegeneracy at init: per-primitive lower bounds (the rule's exponent is attained) with local side conditions, and how they compose.

The rules return exponent terms whose max is an UPPER bound on a tensor's scale (`rules.py`). A derived exponent is
the maximal one only if the binding terms are attained: the tensor really reaches c N^e with c > 0. This module holds

* the generic composition lemmas (the dual of the max reading): sums of nonnegatively correlated terms are at least
  each term (`noncancel_correlated`, `noncancel_sum`), and a strictly dominant term survives any other term
  (`noncancel_strict_dominance`, reverse triangle inequality, no correlation hypothesis);
* per-primitive lower bounds at init, stated about the executable ops (`Ops.*`), each with LOCAL side conditions
  (about the op's own constants, inputs and laws only, so they compose through any graph);
* `ATTAINS`: for every term every rule in `rules.py` emits, whether it is attained exactly (an exact identity in
  which it is a nonnegative summand), lower-bounded by a named claim, or an upper bound only (with the reason:
  cancellation, an assumption, an over-estimate). `tests/test_claims_positivity.py` checks it is complete.

Each lower-bound claim reuses the `terms` of the upper-bound claim whose term it attains (shared, not copied), so its
exponent reading is the rule's by construction.

Lean: statements generated into `formal/TensorEngine/Generated/Positivity.lean`; proofs in
`formal/TensorEngine/Proofs/Positivity.lean` (helper lemmas in `Proofs/Positivity/*.lean`)."""
from __future__ import annotations

from .attention import ATTEND_MEAN_PLUS_NOISE, CONTRACT_SELF_DIAGONAL, SOFTMAX_DERIVATIVE, SOFTMAX_UNIFORM_INIT
from ..assumptions import (ACT_GRADIENT_INDEPENDENCE, ATTAINED_ACCUMULATED_UPDATE, ATTAINED_ALIGNMENT,
                           ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, ATTAINED_SCORE_SCALE, ATTAINED_STEP_ACTION,
                           ATTAINED_TRAINING_GRADIENT_SUM, BOUNDED_RADIAL_SHARE, COEFFICIENT_GRADIENT_INDEPENDENCE,
                           CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, CONTRACT_GRADIENT_INDEPENDENCE, GAUSSIAN_ACT_INPUT,
                           INIT_STREAM_BRANCH_ORTHOGONALITY, NONCANCELLING_CHANGE_TERMS, NONCANCELLING_SUM_TERMS,
                           OFFSET_MEAN_KEPT, PRODUCT_CHANGE_MOMENTS, REPEATED_SELECTION, ROW_SPACE_SHARE,
                           SPREAD_ATTENTION_BEYOND_SAMPLE,
                           SPREAD_MEMBERS, SPREAD_MEMBERS_DERIVATIVE, SUM_SEPARATION, SYMMETRIC_ACT_INPUT, Stated,
                           UPDATE_INPUT_ALIGNMENT,
                           VALUES_GRADIENT_INDEPENDENCE, floor_attained)
from .act_lower import (ACT_BACKWARD_LOWER, ACT_GELU_BACKWARD_LOWER, ACT_GELU_LOWER, ACT_GELU_TANH_LOWER,
                        ACT_HARDSWISH_LOWER, ACT_RELU6_LOWER, ACT_SILU_LOWER)
from .core import Bounds, Claim, F, GRADIENT_INDEPENDENCE, PROBABILITY, claim_exports
from .elementwise import ACT_HARDSIGMOID_FORWARD, ADD_FORWARD, MUL_FORWARD
from .sums import EQUICORRELATED_SUM
from .norm import (L2_NORM_BACKWARD, L2_NORM_OUTPUT, LAYER_NORM_BACKWARD, NORMALIZED_RESIDUAL_FORWARD, RMS_NORM_BACKWARD,
                   RMS_NORM_OUTPUT)

AREA = "Positivity"
# Lean modules the generated statements import: the executable ops of the areas whose primitives are bounded here, and
# the Gaussian weight law of the Limits area (`Limits.weightLaw`)
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.MeasureTheory.Measure.MeasureSpaceDef", "TensorEngine.Ops.Attention",
                                 "TensorEngine.Ops.Elementwise", "TensorEngine.Ops.Norm", "TensorEngine.OpsReal",
                                 "TensorEngine.Proofs.Limits.Defs")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- generic composition (non-cancellation) -------------------------------------------------------------------

NONCANCEL_CORRELATED = Claim(
    name="noncancel_correlated",
    bounds=Bounds.LOWER,
    used_by=("ATTAINS (add / bias / offset forward, residual and attend sums: a sum attains each summand's term "
             "when the summands do not cancel)"),
    statement=("Sums of nonnegatively correlated terms do not cancel. For X, Y in L^2 (any joint law) whose "
               "correlation is bounded below, E[XY] >= -rho sqrt(E[X^2] E[Y^2]) with 0 <= rho: "
               "(1 - rho)(E[X^2] + E[Y^2]) <= E[(X + Y)^2] (the sum as executed: `Ops.biasAdd`), hence "
               "(1 - rho) E[X^2] and (1 - rho) E[Y^2] are each <= E[(X + Y)^2] (informative for rho < 1). rho = 0 "
               "is the nonnegatively correlated case (E[XY] >= 0), which contains the orthogonal one (E[XY] = 0, "
               "e.g. independent with one of them mean zero, as at init with independent weights): the sum's "
               "second moment is at least the sum of the parts'. Proof: E[(X+Y)^2] = E[X^2] + E[Y^2] + 2 E[XY] "
               "and 2 sqrt(ab) <= a + b. Exponent reading (the lower-bound dual of `add_forward`'s max): with "
               "E[X^2] = c_a N^(2a), E[Y^2] = c_b N^(2b), the sum's scale is at least (1 - rho) max(...), i.e. "
               "exponent max(a, b), attained. Negative correlation close to -1 (rho -> 1) is exactly the "
               "cancellation case this does not cover (see `noncancel_strict_dominance`)."),
    terms=ADD_FORWARD.terms,
    counts=(),
    terms_kind="lower",
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (ρ : ℝ),
  ∀ (hr_memlp_two : MemLp X 2 volume) (hr_memlp_two : MemLp Y 2 volume), 0 ≤ ρ →
  -(ρ * Real.sqrt ((∫ ω, (X ω) ^ 2) * ∫ ω, (Y ω) ^ 2)) ≤ ∫ ω, X ω * Y ω →
  (1 - ρ) * ((∫ ω, (X ω) ^ 2) + ∫ ω, (Y ω) ^ 2) ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2 ∧
  (ρ ≤ 1 → (1 - ρ) * ∫ ω, (X ω) ^ 2 ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2) ∧
  (ρ ≤ 1 → (1 - ρ) * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2)
""",
    lean_scaling="""
∀ (N α β ρ : ℝ), 0 < N → ρ ≤ 1 →
  (1 - ρ) * max ((N ^ ({c0_a} * α)) ^ 2) ((N ^ ({c1_b} * β)) ^ 2) ≤ (1 - ρ) * ((N ^ α) ^ 2 + (N ^ β) ^ 2)
""",
)

NONCANCEL_SUM = Claim(
    name="noncancel_sum",
    used_by=("ATTAINS (sums of many terms: residual stacks, broadcast / gain-parameter gradient sums, concat: each "
             "summand of a sum of pairwise nonnegatively correlated terms is attained)"),
    statement=("A sum of K terms X_j in L^2 (any joint law) with pairwise nonnegative correlations, E[X_i X_j] >= 0 "
               "for i != j (orthogonal terms, E[X_i X_j] = 0, are the init case), has E[(sum_j X_j)^2] >= "
               "sum_j E[X_j^2] >= E[X_i^2] for every i (the sum as executed: `Ops.sumFin`). So any one term "
               "lower-bounds the whole: the generic step behind 'a sum of nonnegative terms attains each term' "
               "(residual stacks, sums over copies, concatenation shares). Deterministic beyond the stated "
               "second moments. No exponent reading of its own (it is applied to the terms of the upper-bound "
               "claims named in ATTAINS)."),
    terms=(),
    lean_identity=PROBABILITY + """
  (K : ℕ) (X : Fin K → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ j, MemLp (X j) 2 volume),
  ∀ (hp_change_terms_not_anticorrelated : ∀ i j, i ≠ j → 0 ≤ ∫ ω, X i ω * X j ω),
  ∑ j, ∫ ω, (X j ω) ^ 2 ≤ ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2 ∧
    ∀ i, ∫ ω, (X i ω) ^ 2 ≤ ∫ ω, (Ops.sumFin K fun j => X j ω) ^ 2
""",
    rests=(NONCANCELLING_CHANGE_TERMS,),
)

CENTRED_SUM_NONCANCEL = Claim(
    name="centred_sum_noncancel",
    used_by="coefficient certificate fresh-weight backward sums (`_combine_uses`)",
    statement=("For square-integrable A and B, E[AB] = 0 and E|A+B| = E|A-B| imply "
               "E(A+B)^2 = EA^2 + EB^2 and E|A+B| >= E|A|. "
               "`centred_sum_noncancel_rademacher` gives a nonzero two-point witness."),
    terms=(),
    lean_identity=PROBABILITY + """
  (A B : Ω → ℝ),
  ∀ (hr_memlp_two : MemLp A 2 volume) (hr_memlp_two : MemLp B 2 volume),
  (∫ ω, A ω * B ω) = 0 →
  (∫ ω, |A ω + B ω|) = ∫ ω, |A ω - B ω| →
  (∫ ω, (Ops.biasAdd (A ω) (B ω)) ^ 2) = (∫ ω, (A ω) ^ 2) + ∫ ω, (B ω) ^ 2 ∧
  (∫ ω, |A ω|) ≤ ∫ ω, |Ops.biasAdd (A ω) (B ω)|
""",
)

FRESH_WEIGHT_CONDITIONING = Claim(
    name="fresh_weight_conditioning",
    used_by="coefficient certificate fresh-weight backward sums (`_combine_uses`, with `centred_sum_noncancel`)",
    statement=("Product-space conditioning for a fresh backward weight. On (Omega, mu) x weightLaw (iid N(0, 1), "
               "the Gaussian init law with the std in the factor), let A, the multiplier k, a linear readout c and "
               "the upstream gradient g be functions of omega only, and B = c . linearT k W g (the executed W^T g, "
               "then any linear readout fixed given omega). If A and every k c_j g_i are in L^2: B is in L^2, "
               "E[AB] = 0 and E|A+B| = E|A-B| (the hypotheses of `centred_sum_noncancel`), E B^2 = "
               "E[k^2 |c|^2 |g|^2], E(A+B)^2 = E A^2 + E B^2 and E|A+B| >= E|A|. Several fresh parts: "
               "`fresh_weight_conditioning_sum`. `fresh_weight_conditioning_witness`: nonconstant A, E B^2 = 1."),
    terms=(),
    lean_identity="""∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [hd_probability_space : IsProbabilityMeasure μ]
  (m n : ℕ) (A k : Ω → ℝ) (c : Ω → Fin n → ℝ) (g : Ω → Fin m → ℝ),
  ∀ (hr_memlp_two : MemLp A 2 μ),
  ∀ (hr_memlp_two : ∀ i j, MemLp (fun ω => k ω * c ω j * g ω i) 2 μ),
  let P := μ.prod (Limits.weightLaw m n)
  let B := fun z : Ω × (Fin m → Fin n → ℝ) => Ops.dot n (c z.1) (Ops.linearT (k z.1) z.2 (g z.1))
  MemLp B 2 P ∧
  (∫ z, A z.1 * B z ∂P) = 0 ∧
  (∫ z, |A z.1 + B z| ∂P) = ∫ z, |A z.1 - B z| ∂P ∧
  (∫ z, (B z) ^ 2 ∂P) = ∫ ω, k ω ^ 2 * (∑ j, c ω j ^ 2) * ∑ i, g ω i ^ 2 ∂μ ∧
  (∫ z, (Ops.biasAdd (A z.1) (B z)) ^ 2 ∂P) = (∫ ω, (A ω) ^ 2 ∂μ) + ∫ z, (B z) ^ 2 ∂P ∧
  (∫ ω, |A ω| ∂μ) ≤ ∫ z, |Ops.biasAdd (A z.1) (B z)| ∂P
""",
)

FRESH_WEIGHT_CONDITIONING_SUM = Claim(
    name="fresh_weight_conditioning_sum",
    used_by="coefficient certificate backward sums with several fresh parts (`_combine_uses`)",
    statement=("K fresh backward parts at once. On (Omega, mu) x (weightLaw(m_1, n_1) x ... x weightLaw(m_K, n_K)) "
               "(K independent iid N(0, 1) weights W_i of any shapes), let A, k_i, c_i, g_i be functions of omega "
               "only and B_i = c_i . linearT k_i W_i g_i (each part reads its own weight, once). If A and every "
               "k_i c_ij g_ia are in L^2: E B_i^2 = E[k_i^2 |c_i|^2 |g_i|^2], E(A + sum_i B_i)^2 = E A^2 + sum_i "
               "E B_i^2 and E|A + sum_i B_i| >= E|A| (the sum as executed: `Ops.biasAdd`, `Ops.sumFin`). Proof: "
               "negating W_i alone preserves the law, fixes A and every B_j (j != i) and negates B_i; induction "
               "over the parts with `centred_sum_noncancel` at each step. `fresh_weight_conditioning_sum_witness`: "
               "K = 2, nonconstant A, E(A + B_1 + B_2)^2 = 3."),
    terms=(),
    lean_identity="""∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [hd_probability_space : IsProbabilityMeasure μ]
  (K : ℕ) (m n : Fin K → ℕ) (A : Ω → ℝ) (k : Fin K → Ω → ℝ) (c : (i : Fin K) → Ω → Fin (n i) → ℝ)
  (g : (i : Fin K) → Ω → Fin (m i) → ℝ),
  ∀ (hr_memlp_two : MemLp A 2 μ),
  ∀ (hr_memlp_two : ∀ i a b, MemLp (fun ω => k i ω * c i ω b * g i ω a) 2 μ),
  let P := μ.prod (Measure.pi fun i => Limits.weightLaw (m i) (n i))
  let B := fun (i : Fin K) (z : Ω × ((j : Fin K) → Fin (m j) → Fin (n j) → ℝ)) =>
    Ops.dot (n i) (c i z.1) (Ops.linearT (k i z.1) (z.2 i) (g i z.1))
  (∀ i, (∫ z, (B i z) ^ 2 ∂P) = ∫ ω, k i ω ^ 2 * (∑ b, c i ω b ^ 2) * ∑ a, g i ω a ^ 2 ∂μ) ∧
  (∫ z, (Ops.biasAdd (A z.1) (Ops.sumFin K fun i => B i z)) ^ 2 ∂P) = (∫ ω, (A ω) ^ 2 ∂μ) + ∑ i, ∫ z, (B i z) ^ 2 ∂P ∧
  (∫ ω, |A ω| ∂μ) ≤ ∫ z, |Ops.biasAdd (A z.1) (Ops.sumFin K fun i => B i z)| ∂P
""",
)

NONCANCEL_STRICT_DOMINANCE = Claim(
    name="noncancel_strict_dominance",
    used_by=("ATTAINS (any sum whose attained term strictly dominates the others in exponent: add / bias / "
             "residual / lerp changes in training, where ties can cancel)"),
    statement=("A strictly dominant term survives any other term, with NO correlation hypothesis (reverse "
               "triangle inequality in L^2): for X, Y in L^2 with 4 E[Y^2] <= E[X^2], E[(X + Y)^2] >= E[X^2] / 4 "
               "(the sum as executed: `Ops.biasAdd`; pointwise (x + y)^2 >= x^2 / 2 - y^2). The same holds "
               "deterministically for vectors (changes, which are correlated by construction): "
               "4 ms(y) <= ms(x) implies ms(x + y) >= ms(x) / 4. Exponent reading: if E[X^2] = a N^(2e) and "
               "E[Y^2] <= b N^(2e') with e' < e (the other terms bounded by the upper-bound soundness of the "
               "rules), then 4 b N^(2e') <= a N^(2e) as soon as N >= N0 = (4b/a)^(1/(2(e - e'))), so the sum "
               "attains the dominant exponent e (with constant 1/4) for N >= N0. Only TIES (e' = e) with possibly "
               "negative correlation need a hypothesis (`noncancel_correlated`); they are the cancellation cases "
               "recorded as upper_only in ATTAINS."),
    terms=((("dominant", F(1)),),),
    lean_identity=PROBABILITY + """,
  (∀ X Y : Ω → ℝ, ∀ (hr_memlp_two : MemLp X 2 volume) (hr_memlp_two : MemLp Y 2 volume), 4 * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (X ω) ^ 2 →
    (∫ ω, (X ω) ^ 2) / 4 ≤ ∫ ω, (Ops.biasAdd (X ω) (Y ω)) ^ 2) ∧
  ∀ (n : ℕ) (x y : Fin n → ℝ), 4 * Ops.meanSquare n y ≤ Ops.meanSquare n x →
    Ops.meanSquare n x / 4 ≤ Ops.meanSquare n (fun i => Ops.biasAdd (x i) (y i))
""",
    lean_scaling="""
∀ (N a b e e' : ℝ), 0 < N → 0 < a → 0 ≤ b → e' < e →
  ∀ (hd_scale_ray : (4 * b / a) ^ (1 / (2 * (e - e'))) ≤ N),
  4 * (b * (N ^ e') ^ 2) ≤ a * (N ^ ({c0_dominant} * e)) ^ 2
""",
)

# ----- norms ----------------------------------------------------------------------------------------------------

RMS_NORM_OUTPUT_LOWER = Claim(
    name="rms_norm_output_lower",
    used_by="ATTAINS (norm forward, rms kind: the gain's term of `rms_norm_output` is attained)",
    statement=("RMSNorm as executed (`Ops.rmsnormGain`, eps >= 0 inside the square root) attains its gain's scale "
               "up to the factor min(1, ms/eps): for any input x with ms(x) > 0 and any gain with lo <= g_i^2 for "
               "all i (lo >= 0; a uniform gain c: lo = c^2), ms(out) >= (lo / 2) min(1, ms(x) / eps), and "
               "ms(out) >= lo / 2 when eps <= ms(x) (from the exact ms(out) = (sum_i g_i^2 x_i^2 / sum_j x_j^2) "
               "ms/(ms + eps), `rms_norm_output_nonuniform`, and ms/(ms + eps) >= min(1, ms/eps) / 2). For a random "
               "input with m = E ms(x), M = E ms(x)^2: lo m^2 <= (M + eps m) E ms(out) (the moment form, as "
               "`act_tanh_lower`'s: ms/(ms + eps) >= 2 l ms - l^2 ms (ms + eps) for every l, at l = m / (M + eps m)), "
               "so E ms(out) >= (lo / (2 kappa)) min(1, m / eps) with kappa = M / m^2. Deterministic (the first "
               "two). Exponent: the rule's branch, gain or gain + x (`defn.normalise.through_floor`), attained "
               "row by row with constant 1/2; over the rows' law it is attained where E min(1, ms / eps) is of the "
               "order min(1, m / eps) (kappa width-uniform; `assumptions.floor_attained`, stated per op). The "
               "scaling statement records the eps window for a fixed eps and an input of negative exponent x < 0: "
               "eps <= c N^(2x) holds exactly for N <= (c/eps)^(1/(-2x)), where the eps-free branch ends "
               "(`solve._eps_crossovers` places it)."),
    terms=RMS_NORM_OUTPUT.terms,
    lean_identity="""
(∀ (n : ℕ) (eps lo : ℝ) (g x : Fin n → ℝ) (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.meanSquare n x →
  ∀ (hd_entry_envelope : 0 ≤ lo) (hd_entry_envelope : ∀ i, lo ≤ g i ^ 2),
    lo / 2 * min 1 (Ops.meanSquare n x / eps) ≤ Ops.meanSquare n (Ops.rmsnormGain eps g x) ∧
      (eps ≤ Ops.meanSquare n x → lo / 2 ≤ Ops.meanSquare n (Ops.rmsnormGain eps g x))) ∧
  """ + PROBABILITY + """
    (n : ℕ) (eps lo : ℝ) (g : Fin n → ℝ) (X : Ω → Fin n → ℝ) (hf_norm_epsilon : 0 ≤ eps) (hd_entry_envelope : 0 ≤ lo)
      (hd_entry_envelope : ∀ i, lo ≤ g i ^ 2),
    ∀ (hr_integrable : Integrable (fun ω => Ops.meanSquare n (X ω)))
      (hr_integrable : Integrable (fun ω => Ops.meanSquare n (X ω) ^ 2)),
    ∀ (hr_integrable : Integrable (fun ω => Ops.meanSquare n (Ops.rmsnormGain eps g (X ω)))),
    lo * (∫ ω, Ops.meanSquare n (X ω)) ^ 2
      ≤ ((∫ ω, Ops.meanSquare n (X ω) ^ 2) + eps * ∫ ω, Ops.meanSquare n (X ω))
        * ∫ ω, Ops.meanSquare n (Ops.rmsnormGain eps g (X ω))
""",
    lean_scaling="""
∀ (N γ ξ c eps : ℝ), 0 < N → 0 < c → 0 < eps → ξ < 0 →
  (N ^ γ) ^ 2 / 2 = (N ^ ({c0_gain} * γ)) ^ 2 / 2 ∧
  (N ≤ (c / eps) ^ (1 / (-(2 * ξ))) → eps ≤ c * (N ^ ξ) ^ 2)
""",
)

L2_NORM_OUTPUT_LOWER = Claim(
    name="l2_norm_output_lower",
    used_by="ATTAINS (norm forward, l2 kind: the term gain - size/2 of `l2_norm_output` is attained)",
    statement=("The unit-L2 norm as executed (`Ops.l2normGain`: x_i / sqrt(S + eps) * g_i, S = sum_j x_j^2, eps >= 0) "
               "attains its scale when S >= eps: for S > 0, eps <= S and lo <= g_i^2 (lo >= 0): "
               "sum_i out_i^2 >= lo / 2, i.e. ms(out) >= lo / (2 n) over the n = D normalised entries. "
               "Deterministic. Exponent gain - size/2 (`l2_norm_output`'s term), attained with constant 1/2. "
               "Side conditions: eps <= S (local) and the gain's entries bounded below."),
    terms=L2_NORM_OUTPUT.terms,
    lean_identity="""
∀ (n : ℕ) (eps lo : ℝ) (g x : Fin n → ℝ) (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.sumSq n x → eps ≤ Ops.sumSq n x →
  ∀ (hd_entry_envelope : 0 ≤ lo),
  ∀ (hd_entry_envelope : ∀ i, lo ≤ g i ^ 2),
  lo / 2 ≤ ∑ i, (Ops.l2normGain eps g x i) ^ 2 ∧
    lo / (2 * n) ≤ Ops.meanSquare n (Ops.l2normGain eps g x)
""",
    lean_scaling="""
∀ (N γ f : ℝ), 0 < N →
  (N ^ γ) ^ 2 / N ^ f / 2 = (N ^ ({c0_gain} * γ + {c0_size} * f)) ^ 2 / 2
""",
)

RMS_NORM_BACKWARD_LOWER_INIT = Claim(
    name="rms_norm_backward_lower_init",
    used_by=("the RMS norm's executed backward constant (its kept fraction 1 - r (2 - r) / n); not the basis of "
             "ATTAINS, whose norm backward rows are conditional on the stated share; the norm-backward coefficient "
             "certificate's lower end under gradient_independence"),
    statement=("For a gradient uncorrelated across coordinates the RMSNorm backward (`Ops.rmsnormVjp`, the executed "
               "vector-Jacobian product) removes only a 1/n share of its energy with the radial component: for a fixed "
               "input x (n > 0, eps >= 0, "
               "ms + eps > 0) and a random gradient u at the normalised output (u = gain * dy) whose coordinates are in L^2, pairwise uncorrelated "
               "(E[u_i u_j] = 0 for i != j: e.g. independent and mean zero, as for u = W^T delta with W random and "
               "independent of x and delta) with E[u_j^2] = s^2: E[ms(dx)] = (1 - r (2 - r) / n) s^2 / (ms + eps), "
               "r = ms/(ms + eps), exactly, hence E[ms(dx)] >= (1 - 1/n) s^2 / (ms + eps) (r (2 - r) <= 1). "
               "(E[(sum_j u_j x_j)^2] = s^2 sum_j x_j^2: the radial share is ~ 1/n.) So, under these hypotheses, the "
               "rule's reading mean(u^2)/(ms + eps), exponent g + gain - x, is attained at init with constant "
               "1 - 1/n >= 1/2 (n >= 2), when ms + eps <= C ms (eps <= ms, C = 2). "
               "Over a random input (u independent of it) Jensen gives E[1 / (ms + eps)] >= 1 / (E ms + eps), i.e. "
               "1 <= (E ms + eps) E[1 / (ms + eps)] (eps > 0): a moment of exponent 0 (E ms <= C) attains the "
               "reading g + gain with constant (1 - 1/n) / (C + eps) below eps too. At init u need not be "
               "uncorrelated (delta built from W applied to the normalised output, e.g. a loss on it): the share can "
               "be Theta(1), the constant then `radial_share_bound`'s. The engine has no per-graph test of "
               "uncorrelatedness. The ATTAINS rows rest on the stated `bounded radial share` (read by "
               "`rms_norm_backward`, constant 1 - c) and `assumptions.floor_attained`, not on this claim. The "
               "norm-backward "
               "coefficient certificate's lower end does cite this claim, under `gradient_independence` "
               "(an independent, coordinate-uncorrelated gradient), with Theta(1) input second-moment bounds. "
               "In TRAINING the radial "
               "share is not controlled (a gradient aligned with x cancels): there the term is an upper bound only "
               "(the assumption stated in `rms_norm_backward`)."),
    terms=RMS_NORM_BACKWARD.terms,
    evaluator=lambda _, n, r: 1 - r * (2 - r) / n,      # the kept fraction E[ms(dx)] (ms + eps) / s^2
    lean_identity="(" + PROBABILITY + """
  (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ),
  ∀ (hr_at_least_one_term : 0 < n) (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.meanSquare n x + eps →
  ∀ (hr_memlp_two : ∀ j, MemLp (u j) 2 volume),
  (∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) →
  (∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) →
  ∫ ω, Ops.meanSquare n (Ops.rmsnormVjp eps (fun j => u j ω) x)
      = (1 - Ops.meanSquare n x / (Ops.meanSquare n x + eps)
            * (2 - Ops.meanSquare n x / (Ops.meanSquare n x + eps)) / n)
        * (s ^ 2 / (Ops.meanSquare n x + eps)) ∧
    (1 - 1 / (n : ℝ)) * (s ^ 2 / (Ops.meanSquare n x + eps))
      ≤ ∫ ω, Ops.meanSquare n (Ops.rmsnormVjp eps (fun j => u j ω) x)) ∧
  """ + PROBABILITY + """ (n : ℕ) (eps : ℝ) (X : Ω → Fin n → ℝ), 0 < eps →
    ∀ (hr_integrable : Integrable (fun ω => Ops.meanSquare n (X ω)))
      (hr_integrable : Integrable (fun ω => 1 / (Ops.meanSquare n (X ω) + eps))),
    1 ≤ ((∫ ω, Ops.meanSquare n (X ω)) + eps) * ∫ ω, 1 / (Ops.meanSquare n (X ω) + eps)
""",
    lean_scaling="""
∀ (N β γ ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ ξ) ^ 2 / 2
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_x} * ξ)) ^ 2 / 2
""",
)

LAYER_NORM_BACKWARD_LOWER_INIT = Claim(
    name="layer_norm_backward_lower_init",
    used_by=("the centred norm's executed backward constant (`Norm.first_step`, its kept fraction "
             "1 - (1 + r (2 - r)) / n); not the basis of ATTAINS, whose norm backward rows are conditional on the share"),
    statement=("The centred analogue of `rms_norm_backward_lower_init` (`Ops.layernormVjp`, z = centre x, "
               "R^2 = ms(z) + eps > 0, r = ms(z)/R^2, n > 0): for u with pairwise uncorrelated L^2 coordinates of "
               "second moment s^2 and a fixed x: E[ms(dx)] = (1 - (1 + r (2 - r)) / n) s^2 / R^2 exactly (centring "
               "removes E(sum u)^2 / n = s^2, the radial part r (2 - r) s^2), hence >= (1 - 2/n) s^2 / R^2. "
               "Under these hypotheses exponent g + gain - x is attained with constant 1 - 2/n >= 1/3 (n >= 3). At init u "
               "need not be uncorrelated (see `rms_norm_backward_lower_init`): its share in span{1, z} can be Theta(1). "
               "The engine has no per-graph test of uncorrelatedness, so at init too the term is attained only "
               "conditionally on the stated `bounded centred share` (read by `layer_norm_backward`, constant 1 - c). "
               "A gradient constant over the entries is annihilated, one along the output shrunk by eps / R^2 "
               "(zero only at eps = 0); without the share premise the term is only an upper bound, at init and in "
               "training."),
    terms=LAYER_NORM_BACKWARD.terms,
    lean_identity=PROBABILITY + """
  (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ),
  ∀ (hr_at_least_one_term : 0 < n) (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.meanSquare n (Ops.centre n x) + eps →
  ∀ (hr_memlp_two : ∀ j, MemLp (u j) 2 volume),
  (∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) →
  (∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) →
  ∫ ω, Ops.meanSquare n (Ops.layernormVjp eps (fun j => u j ω) x)
      = (1 - (1 + Ops.meanSquare n (Ops.centre n x) / (Ops.meanSquare n (Ops.centre n x) + eps)
              * (2 - Ops.meanSquare n (Ops.centre n x) / (Ops.meanSquare n (Ops.centre n x) + eps))) / n)
        * (s ^ 2 / (Ops.meanSquare n (Ops.centre n x) + eps)) ∧
    (1 - 2 / (n : ℝ)) * (s ^ 2 / (Ops.meanSquare n (Ops.centre n x) + eps))
      ≤ ∫ ω, Ops.meanSquare n (Ops.layernormVjp eps (fun j => u j ω) x)
""",
    lean_scaling="""
∀ (N β γ ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ ξ) ^ 2 / 3
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_x} * ξ)) ^ 2 / 3
""",
)

L2_NORM_BACKWARD_LOWER_INIT = Claim(
    name="l2_norm_backward_lower_init",
    used_by="the l2 analogue of `rms_norm_backward_lower_init`; not the basis of ATTAINS (rows conditional on the share)",
    statement=("The unit-L2 analogue of `rms_norm_backward_lower_init` (`Ops.l2normVjp`, S = sum_j x_j^2, "
               "S + eps > 0, n > 0): for u with pairwise uncorrelated L^2 coordinates of second moment s^2 and a fixed "
               "x: E[ms(dx)] = (1 - r (2 - r) / n) s^2 / (S + eps), r = S/(S + eps), exactly, hence "
               ">= (1 - 1/n) s^2 / (S + eps). Exponent g + gain - size/2 - x attained with constant 1 - 1/n under "
               "these hypotheses; at init u need not be uncorrelated (see `rms_norm_backward_lower_init`); an upper "
               "bound only in training (radial gradients)."),
    terms=L2_NORM_BACKWARD.terms,
    lean_identity=PROBABILITY + """
  (n : ℕ) (eps s : ℝ) (x : Fin n → ℝ) (u : Fin n → Ω → ℝ),
  ∀ (hr_at_least_one_term : 0 < n) (hf_norm_epsilon : 0 ≤ eps), 0 < Ops.sumSq n x + eps →
  ∀ (hr_memlp_two : ∀ j, MemLp (u j) 2 volume),
  (∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) →
  (∀ j, ∫ ω, (u j ω) ^ 2 = s ^ 2) →
  ∫ ω, Ops.meanSquare n (Ops.l2normVjp eps (fun j => u j ω) x)
      = (1 - Ops.sumSq n x / (Ops.sumSq n x + eps) * (2 - Ops.sumSq n x / (Ops.sumSq n x + eps)) / n)
        * (s ^ 2 / (Ops.sumSq n x + eps)) ∧
    (1 - 1 / (n : ℝ)) * (s ^ 2 / (Ops.sumSq n x + eps))
      ≤ ∫ ω, Ops.meanSquare n (Ops.l2normVjp eps (fun j => u j ω) x)
""",
    lean_scaling="""
∀ (N β γ f ξ : ℝ), 0 < N →
  (N ^ β) ^ 2 * (N ^ γ) ^ 2 / (N ^ f * (N ^ ξ) ^ 2) / 2
    = (N ^ ({c0_g} * β + {c0_gain} * γ + {c0_size} * f + {c0_x} * ξ)) ^ 2 / 2
""",
)

# ----- attention --------------------------------------------------------------------------------------------------

SOFTMAX_SPREAD_LOWER = Claim(
    name="softmax_spread_lower",
    used_by="ATTAINS (softmax forward: the term -keys of `softmax_uniform_init` is attained for every score vector)",
    statement=("The causal softmax as executed (`Ops.causalSoftmaxRow`) attains the RMS 1/K over its K = q + 1 "
               "unmasked keys for ANY scores: sum_k p_k^2 >= 1/K (Cauchy-Schwarz: the K unmasked weights sum to 1, "
               "the masked ones are 0), i.e. the mean of p^2 over the K keys is >= 1/K^2. No side condition (sharp "
               "attention only makes the weights larger in RMS; the upper side is the fragile one). Entrywise, "
               "scores bounded on the unmasked keys, |s_k| <= B, give every unmasked weight >= e^(-2B)/K (from "
               "the range bound of `softmax_uniform_init`). Exponent -keys, attained (constant 1)."),
    terms=SOFTMAX_UNIFORM_INIT.terms,
    lean_identity="""
(∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ),
    1 / (((q : ℕ) : ℝ) + 1) ≤ ∑ k, (Ops.causalSoftmaxRow q s k) ^ 2) ∧
  ∀ (T : ℕ) (q : Fin T) (s : Fin T → ℝ) (B : ℝ) (hd_entry_envelope : ∀ k, k ≤ q → |s k| ≤ B),
    ∀ (k : Fin T) (hd_visible_index : k ≤ q), Real.exp (-(2 * B)) / (((q : ℕ) : ℝ) + 1) ≤ Ops.causalSoftmaxRow q s k
""",
    lean_scaling="""
∀ (N t : ℝ), 0 < N →
  ((N ^ t)⁻¹) ^ 2 = (N ^ ({c0_keys} * t)) ^ 2
""",
)

ATTEND_NOISE_LOWER = Claim(
    name="attend_noise_lower",
    conditional_on=(GRADIENT_INDEPENDENCE,),
    used_by="ATTAINS (attend forward: the noise term of `attend_mean_plus_noise` is attained for any weights)",
    statement=("Attention's weighted sum as executed (`Ops.attend`: sum_k p_k v_k) of values v_k = m + xi_k "
               "(xi_k in L^2, pairwise uncorrelated, mean zero, second moment s^2) with fixed weights p: "
               "E[out^2] >= (sum_k p_k^2) s^2 (the mean term (sum p)^2 m^2 of `attend_mean_plus_noise` is >= 0), "
               "and for the causal softmax weights of ANY scores (`softmax_spread_lower`: sum p^2 >= 1/K): "
               "E[out^2] >= s^2 / K, K = q + 1. Treating the weights as fixed (independent of the values' noise) "
               "is the gradient-independence / fresh-W_v approximation the upper-bound claim also makes. Exponent: "
               "the noise term size/2 + weight + noise (with weight = -size: noise - size/2), attained. The mean "
               "term (size + weight + mean) is NOT lower-bounded here: it rests on value_independence (beta)."),
    terms=ATTEND_MEAN_PLUS_NOISE.terms[1:],
    lean_identity=PROBABILITY + """
  (T : ℕ) (q : Fin T) (sc p : Fin T → ℝ) (m s : ℝ) (ξ : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ k, MemLp (ξ k) 2 volume),
  (∀ k k', k ≠ k' → ∫ ω, ξ k ω * ξ k' ω = 0) →
  (∀ k, ∫ ω, ξ k ω = 0) →
  (∀ k, ∫ ω, (ξ k ω) ^ 2 = s ^ 2) →
  (∑ k, p k ^ 2) * s ^ 2 ≤ ∫ ω, (Ops.attend p fun k => m + ξ k ω) ^ 2 ∧
    s ^ 2 / (((q : ℕ) : ℝ) + 1) ≤ ∫ ω, (Ops.attend (Ops.causalSoftmaxRow q sc) fun k => m + ξ k ω) ^ 2
""",
    lean_scaling="""
∀ (N k w σ : ℝ), 0 < N →
  (N ^ k * (N ^ w) ^ 2) * (N ^ σ) ^ 2 = (N ^ ({c0_size} * k + {c0_weight} * w + {c0_noise} * σ)) ^ 2
""",
)

SOFTMAX_BACKWARD_LOWER_INIT = Claim(
    name="softmax_backward_lower_init",
    used_by="ATTAINS (softmax backward / delta at init: the term v - keys of `softmax_derivative` is attained)",
    statement=("At init (constant scores: uniform weights 1/K on the K = q + 1 unmasked keys) the causal softmax's "
               "backward map as executed (`Ops.causalSoftmaxBackRow`) loses only the mean of v: for a random v "
               "with L^2 entries, pairwise uncorrelated (E[v_j v_k] = 0, j != k) of second moment s^2: "
               "E[sum_k dS_k^2] = q s^2 / (q + 1)^2 = (1 - 1/K) K s^2 / K^2 exactly, hence >= K s^2 / (2 K^2) for "
               "K >= 2 (q >= 1). So the rule's exponent v - keys (entry scale v/K over the K keys) is attained at "
               "init with constant 1 - 1/K. Away from init: for spread attention (score range <= 2M) the lower "
               "bound e^(-4M) sum (v - mean v)^2 / K^2 of `softmax_derivative` applies; for SHARP attention "
               "dS -> 0 and the term is an upper bound only."),
    terms=SOFTMAX_DERIVATIVE.terms,
    lean_identity=PROBABILITY + """
  (T : ℕ) (q : Fin T) (c s : ℝ) (v : Fin T → Ω → ℝ),
  ∀ (hr_memlp_two : ∀ k, MemLp (v k) 2 volume),
  (∀ j k, j ≠ k → ∫ ω, v j ω * v k ω = 0) →
  (∀ k, ∫ ω, (v k ω) ^ 2 = s ^ 2) →
  ∫ ω, ∑ k, (Ops.causalSoftmaxBackRow q (fun _ => c) (fun j => v j ω) k) ^ 2
      = ((q : ℕ) : ℝ) * s ^ 2 / (((q : ℕ) : ℝ) + 1) ^ 2 ∧
    (0 < (q : ℕ) → (((q : ℕ) : ℝ) + 1) * s ^ 2 / (2 * (((q : ℕ) : ℝ) + 1) ^ 2)
      ≤ ∫ ω, ∑ k, (Ops.causalSoftmaxBackRow q (fun _ => c) (fun j => v j ω) k) ^ 2)
""",
    lean_scaling="""
∀ (N t γ : ℝ), 0 < N →
  N ^ t * ((N ^ γ) ^ 2 / (N ^ t) ^ 2) / 2 = N ^ t * (N ^ ({c0_v} * γ + {c0_keys} * t)) ^ 2 / 2
""",
)

CONTRACT_SELF_LOWER = Claim(
    name="contract_self_lower",
    used_by=("the self-contraction case of the coherent lower bound in `contract_self_diagonal` (which ATTAINS cites for "
             "contract forward), stated with the hypothesis x_qc^2 in L^2 instead of S in L^2"),
    statement=("The diagonal score of a self-contraction as executed (`Ops.contract factor x x`, S_qq = "
               "(sum_c x_qc^2) factor) attains its coherent size in RMS, not only in mean: for coordinates with "
               "E[x_qc^2] = s^2 and x_qc^2 in L^2 (no independence needed), E[S_qq^2] >= (E S_qq)^2 = "
               "(factor d s^2)^2 (Jensen / Var >= 0). Exponent a + b + size + factor, attained (constant 1)."),
    terms=CONTRACT_SELF_DIAGONAL.terms,
    lean_identity=PROBABILITY + """
  (T d : ℕ) (factor s : ℝ) (x : Fin T → Fin d → Ω → ℝ) (q : Fin T),
  ∀ (hr_memlp_two : ∀ c, MemLp (fun ω => x q c ω ^ 2) 2 volume),
  (∀ c, ∫ ω, x q c ω ^ 2 = s ^ 2) →
  (factor * ((d : ℝ) * s ^ 2)) ^ 2
    ≤ ∫ ω, (Ops.contract factor (fun q' c => x q' c ω) (fun q' c => x q' c ω) q q) ^ 2
""",
    lean_scaling="""
∀ (N t α β κ : ℝ), 0 < N →
  (N ^ κ * (N ^ t * (N ^ α * N ^ β))) ^ 2
    = (N ^ ({c0_a} * α + {c0_b} * β + {c0_size} * t + {c0_factor} * κ)) ^ 2
""",
)

# ----- elementwise ------------------------------------------------------------------------------------------------

LERP_LOWER = Claim(
    name="lerp_lower",
    bounds=Bounds.LOWER,
    used_by="Fixed-weight reference only; not a lower certificate for a drawn action",
    statement=("`torch.lerp` as executed (`Ops.lerpMix`) of orthogonal X, Y (L^2, E[XY] = 0) with a fixed weight w: "
               "E[lerp^2] >= (1 - w)^2 E[X^2] and >= w^2 E[Y^2] (both summands of the exact `lerp_forward` "
               "identity are nonnegative); for |w| <= 1/2 the start contributes at least E[X^2] / 4."),
    terms=(),
    lean_identity=PROBABILITY + """
  (X Y : Ω → ℝ) (w : ℝ),
  ∀ (hr_memlp_two : MemLp X 2 volume) (hr_memlp_two : MemLp Y 2 volume), ∫ ω, X ω * Y ω = 0 →
  (1 - w) ^ 2 * ∫ ω, (X ω) ^ 2 ≤ ∫ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2 ∧
    w ^ 2 * ∫ ω, (Y ω) ^ 2 ≤ ∫ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2 ∧
    (|w| ≤ 1 / 2 → (∫ ω, (X ω) ^ 2) / 4 ≤ ∫ ω, (Ops.lerpMix (X ω) (Y ω) w) ^ 2)
""",
)

OFFSET_LOWER = Claim(
    name="offset_lower",
    bounds=Bounds.LOWER,
    used_by="ATTAINS (offset forward: the terms x and 0 of `add_forward` with b = 1)",
    statement=("The offset as executed (`Ops.offsetBy`: X + c) for any X in L^2 (no mean-zero assumption: e.g. X "
               "after a relu has E[X] > 0): E[(X + c)^2] = E[X^2] + 2 c E[X] + c^2 exactly; it is always >= "
               "Var(X) = E[X^2] - E[X]^2 (the fluctuation is never cancelled by a constant), and if c E[X] >= 0 "
               "(c >= 0 after a relu) it is >= E[X^2] + c^2, attaining both terms. Cancellation needs c E[X] < 0 "
               "and a mean-dominated X (c = -E[X], Var X small): then only the fluctuation term remains."),
    terms=ADD_FORWARD.terms,
    counts=(),
    terms_kind="lower",
    rests=(OFFSET_MEAN_KEPT,),
    lean_identity=PROBABILITY + """
  (X : Ω → ℝ) (c : ℝ),
  ∀ (hr_memlp_two : MemLp X 2 volume),
  ∫ ω, (Ops.offsetBy (X ω) c) ^ 2 = (∫ ω, (X ω) ^ 2) + 2 * c * (∫ ω, X ω) + c ^ 2 ∧
    (∫ ω, (X ω) ^ 2) - (∫ ω, X ω) ^ 2 ≤ ∫ ω, (Ops.offsetBy (X ω) c) ^ 2 ∧
    (∀ (hp_offset_mean_not_cancelled : 0 ≤ c * ∫ ω, X ω), (∫ ω, (X ω) ^ 2) + c ^ 2 ≤ ∫ ω, (Ops.offsetBy (X ω) c) ^ 2)
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  max ((N ^ ({c0_a} * α)) ^ 2) ((N ^ ({c1_b} * β)) ^ 2) ≤ (N ^ α) ^ 2 + (N ^ β) ^ 2
""",
)

MUL_LOWER_GLU = Claim(
    name="mul_lower_glu",
    used_by="ATTAINS (mul forward: the term a + b of `mul_forward` is attained for a GLU's two projections)",
    statement=("A GLU gate as executed (`Ops.mulElem` of x = `Ops.linear k1 W1 u` and y = `Ops.linear k2 W2 u`, row i) "
               "with the input u independent of the weights (u on its own probability space; the expectation over "
               "the weights is taken first, which is the expectation on the product space): the rows W1_i, W2_i "
               "each have iid-like entries (independent, mean zero, second moments s1^2, s2^2, in L^2) and are "
               "independent of each other; u has |u|^2 in L^2. Then E[(xy)^2] = k1^2 s1^2 k2^2 s2^2 E[|u|^4] exactly "
               "(conditionally on u, x and y are independent: `mul_forward`), and by Jensen "
               "E[|u|^4] >= E[|u|^2]^2: E[(xy)^2] >= E[x^2] E[y^2]. So the product's term a + b is attained without "
               "any concentration of |u| (the two factors share u, so they are NOT independent unconditionally; "
               "the upper-bound claim needs |u| deterministic, after a norm, for equality). Non-vacuity: Gaussian init of the two "
               "matrices satisfies every weight hypothesis (`mul_lower_glu_gaussian`)."),
    terms=MUL_FORWARD.terms,
    lean_identity="""
""" + PROBABILITY + """
  {Ω' : Type*} [MeasureSpace Ω'] [hd_probability_space : IsProbabilityMeasure (volume : Measure Ω')]
  (m d : ℕ) (k1 k2 s1 s2 : ℝ) (W1 W2 : Fin m → Fin d → Ω → ℝ) (u : Ω' → Fin d → ℝ) (i : Fin m),
  ∀ (hr_memlp_two : ∀ j, MemLp (W1 i j) 2 volume) (hr_memlp_two : ∀ j, MemLp (W2 i j) 2 volume),
  iIndepFun (W1 i) → iIndepFun (W2 i) →
  IndepFun (fun ω j => W1 i j ω) (fun ω j => W2 i j ω) →
  (∀ j, ∫ ω, W1 i j ω = 0) → (∀ j, ∫ ω, W2 i j ω = 0) →
  (∀ j, ∫ ω, (W1 i j ω) ^ 2 = s1 ^ 2) → (∀ j, ∫ ω, (W2 i j ω) ^ 2 = s2 ^ 2) →
  ∀ (hr_memlp_two : MemLp (fun ω' => ∑ j, u ω' j ^ 2) 2 volume),
  ∫ ω', ∫ ω, (Ops.mulElem (Ops.linear k1 (fun i' j => W1 i' j ω) (u ω') i)
      (Ops.linear k2 (fun i' j => W2 i' j ω) (u ω') i)) ^ 2
    = k1 ^ 2 * s1 ^ 2 * (k2 ^ 2 * s2 ^ 2) * ∫ ω', (∑ j, u ω' j ^ 2) ^ 2 ∧
  (∫ ω', ∫ ω, (Ops.linear k1 (fun i' j => W1 i' j ω) (u ω') i) ^ 2)
      * (∫ ω', ∫ ω, (Ops.linear k2 (fun i' j => W2 i' j ω) (u ω') i) ^ 2)
    ≤ ∫ ω', ∫ ω, (Ops.mulElem (Ops.linear k1 (fun i' j => W1 i' j ω) (u ω') i)
      (Ops.linear k2 (fun i' j => W2 i' j ω) (u ω') i)) ^ 2
""",
    lean_scaling="""
∀ (N α β : ℝ), 0 < N →
  (N ^ α) ^ 2 * (N ^ β) ^ 2 = (N ^ ({c0_a} * α + {c0_b} * β)) ^ 2
""",
)

# ----- fourth moments (kappa) -------------------------------------------------------------------------------------

GAUSSIAN_LAYER_KURTOSIS = Claim(
    name="gaussian_layer_kurtosis",
    used_by=("ActLower (the fourth-moment ratio kappa = E[X^4]/E[X^2]^2 its activation lower bounds take as a side "
             "condition) and the depth uniformity of the init constants"),
    statement=("kappa propagation through a Gaussian layer as executed (`Ops.linear k W a`, W with iid N(0, 1) entries: "
               "`Limits.weightLaw`): for a FIXED input a every output entry is N(0, k^2 |a|^2), so "
               "E[y^4] = 3 E[y^2]^2 exactly (kappa = 3; e.g. after a norm, whose output's |a|^2 = n g^2 ms/(ms+eps) "
               "is fixed by its input up to the eps factor). For a random input x independent of W (its own "
               "probability space, the weight expectation inside): E[y^4] = 3 k^4 E[|x|^4] and E[y^2] = "
               "k^2 E[|x|^2], so kappa = 3 E[|x|^4]/E[|x|^2]^2; if lo <= |x|^2 <= hi pointwise (lo > 0: after a norm "
               "with eps <= ms, hi/lo <= 2), E[y^4] <= 3 (hi/lo) E[y^2]^2 (E[|x|^4] <= hi E[|x|^2] <= (hi/lo) E[|x|^2]^2). Without norms kappa compounds through "
               "depth (constants uniform in width only, not in depth). Constant: kurtosis = 3."),
    terms=(),
    constants=(("kurtosis", F(3)),),
    lean_identity="""
(∀ (m d : ℕ) (k : ℝ) (a : Fin d → ℝ) (i : Fin m),
    ∫ W, (Ops.linear k W a i) ^ 4 ∂(Limits.weightLaw m d)
      = {k_kurtosis} * (∫ W, (Ops.linear k W a i) ^ 2 ∂(Limits.weightLaw m d)) ^ 2 ∧
    ∫ W, (Ops.linear k W a i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∑ j, a j ^ 2) ∧
  ∀ {Ω' : Type*} [MeasureSpace Ω'] [hd_probability_space : IsProbabilityMeasure (volume : Measure Ω')]
    (m d : ℕ) (k lo hi : ℝ) (x : Ω' → Fin d → ℝ) (i : Fin m),
    ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
        = {k_kurtosis} * k ^ 4 * ∫ ω', (∑ j, x ω' j ^ 2) ^ 2 ∧
      ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d) = k ^ 2 * ∫ ω', ∑ j, x ω' j ^ 2 ∧
      (∀ (hr_memlp_two : MemLp (fun ω' => ∑ j, x ω' j ^ 2) 2 volume), 0 < lo → (∀ ω', lo ≤ ∑ j, x ω' j ^ 2) →
        (∀ ω', ∑ j, x ω' j ^ 2 ≤ hi) →
        ∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 4 ∂(Limits.weightLaw m d)
          ≤ {k_kurtosis} * (hi / lo) * (∫ ω', ∫ W, (Ops.linear k W (x ω') i) ^ 2 ∂(Limits.weightLaw m d)) ^ 2)
""",
)

# ----- normalised residual (nGPT) at init ------------------------------------------------------------------------

NORMALIZED_RESIDUAL_FORWARD_LOWER = Claim(
    name="normalized_residual_forward_lower",
    used_by="ATTAINS (residual forward, normalized: its unit-RMS term, under the side conditions in STRUCTURAL)",
    statement=("Depth-uniform lower bound for a stack of nGPT residuals as executed (`Ops.normResidual`, eps >= 0): "
               "x_(l+1) = normResidual(x_l, b_l) with a uniform step s_l per layer, c_l = factor s_l. If 0 < a <= "
               "1 - 4 eps, ms(x_0) >= a, every branch has ms(b_l) >= a and every cross moment is small, "
               "2 |c_l (1 - c_l)| |sum_i x_l,i b_l,i / n| <= a / 4, then ms(x_l) >= a at every depth (per draw). "
               "Read with the cross moment at its width-limit value 0, width before depth (stated: init "
               "stream/branch orthogonality): E[x_i b_i] = 0 when a per-layer random weight flips x_i b_i "
               "(`normalized_residual_forward_lower_flip`); the law-of-large-numbers step to the coordinate average is "
               "the reading, not proved; at width n the cross moment is O(n^-1/2) per layer, so at a fixed width a "
               "deep enough stack breaks the hypothesis. a = min(1 - 4 eps, g^2 / 2) for renormalised inputs with "
               "constant gain g (`rms_norm_output_lower`, for inputs with ms >= eps). Exponent 0 attained with "
               "constant a."),
    terms=NORMALIZED_RESIDUAL_FORWARD.terms,
    lean_identity="""
∀ (n : ℕ) (eps a factor : ℝ) (s : ℕ → ℝ) (x b : ℕ → Fin n → ℝ),
  ∀ (hf_residual_epsilon : 0 ≤ eps), 0 < a → a ≤ 1 - 4 * eps →
  (∀ l, a ≤ Ops.meanSquare n (b l)) →
  (∀ l, 2 * |factor * s l * (1 - factor * s l)| * |(∑ i, x l i * b l i) / n| ≤ a / 4) →
  ∀ (hd_layer_step : ∀ l, x (l + 1) = Ops.normResidual eps factor (fun _ => s l) (x l) (b l)),
  a ≤ Ops.meanSquare n (x 0) →
  ∀ l, a ≤ Ops.meanSquare n (x l)
""",
    lean_scaling="""
∀ (N a : ℝ), 0 < N → a * (N ^ (0 : ℝ)) ^ 2 = a
""",
)


# The claim's hypotheses read from the graph, per op (``init``: `attainment.InitStructure`).

def _flipped(op, init) -> bool:
    """A flip source (`InitStructure.flip_sources`) negates the product of op's inputs 0 and 1, so its mean is exactly
    0 (oddness in a pretrained, non-symmetric or depth-shared source, or in a source's own values only, gives no such
    zero)."""
    from ..provenance import odd_sources  # Import cycle: provenance -> primitives -> rules -> claims -> positivity.
    return not init.flip_sources(op).isdisjoint(odd_sources(*(init.parity[t.name] for t in op.inputs[:2])))


def _orthogonal_inputs(op, init) -> bool:
    """Both inputs nonzero at init (a zero tensor has every parity) and `_flipped`: the cross moment's mean is 0, its
    per-draw coordinate average reaching it in the width limit."""
    return all(init.nonzero(t) for t in op.inputs[:2]) and _flipped(op, init)


def _constant_step(op, init) -> bool:
    """The step (the op's parameter) starts at a nonzero constant."""
    return op.param is not None and init.fresh(op.param)


def _renormalised_inputs(op, init) -> bool:
    return all(init.renormalised(t) for t in op.inputs[:2])


# Lower entries whose side conditions are structural: condition name -> predicate (op, `attainment.InitStructure`);
# where one fails the entry reads as upper_only for that op. READINGS: what an attained entry rests on, stated where an
# op of its kind (and activation) meets its structural conditions.
def _backward_entries(op, init) -> bool:
    """The norm passes some direction: span{1, y} (centred, n >= 3) or span{y} (n >= 2) is not everything."""
    from ..defn import normalise
    from ..defn.memo import term_for
    from ..primitives import of
    return normalise.backward_entries(normalise.parts(term_for(of(op), op).out), init.graph)


def _spread_members(op, init) -> bool:
    """The op states `SPREAD_MEMBERS` itself (a grouped softmax over a position axis does not: `own_stated`)."""
    from ..primitives import of  # Import cycle: primitives -> rules -> claims -> positivity.
    return SPREAD_MEMBERS in of(op).own_stated(op)


def several(dim) -> bool:
    """Whether ``dim`` has more than one entry asymptotically: it grows on every axis it moves on (a shrinking one
    does not), or its fixed extent is above 1 (one entry's softmax weight is 1, its derivative 0)."""
    powers = dim.size.powers
    return all(power > 0 for _, power in powers) if powers else (dim.extent or 0) > 1


def _several_members(op, init) -> bool:
    """A softmax over `several` members (a grouped one has no ``over``: `_spread_members` already withholds it)."""
    return "groups" not in op.attrs and several(op.attrs["over"])


# a norm's backward roles on its floor-bound branch (`defn.normalise.through_floor`)
_FLOOR_BOUND_BACKWARD = ('in0: g+sigma', 'in0: g')
# the block softmax's derivative under its op's stated spread: |J v| >= (a/n) |v - mean v| for weights >= a/n, so
# two-sided for a cotangent not concentrated on its mean (as `softmax_derivative_noncancellation` (17)/(19) for
# attention); over one member J = 0
SPREAD_FEATURE_READINGS = {('feature_softmax', 'backward', 'block_softmax_derivative', 0, 'in0: g'):
                           SPREAD_MEMBERS_DERIVATIVE}
# the softmax's backward under its op's stated spread and the cotangent's noncancellation: the e^(-4M) bound of
# `softmax_derivative` (the delta row stays upper_only: a change constant along the keys cancels)
SPREAD_ATTENTION_READINGS = {('softmax', 'backward', 'softmax_derivative', 0, 'in0: g'): SPREAD_ATTENTION_BEYOND_SAMPLE}


# the offset's forward terms, attained on `offset_lower`'s side c E[x] >= 0 (decided where the input's mean is derived:
# `attainment.DECIDED_READS`)
OFFSET_FORWARD_READINGS = {('offset', 'forward', 'add_forward', 0, 'x0'): OFFSET_MEAN_KEPT,
                           ('offset', 'forward', 'add_forward', 1, '1'): OFFSET_MEAN_KEPT}


# a selection that may take an entry twice: its scatter accumulates the copies' gradients, read as attained
SCATTER_KEY = ('reshape', 'backward', 'select_backward_scatter', 0, 'in0: g')


def _repeated_entries(op, init) -> bool:
    from ..defn.structure import op_repeats_positions  # Import cycle: primitives -> rules -> claims -> positivity.
    return op_repeats_positions(op)


def _keeps_input_scale(op, init) -> bool:
    from ..primitives.keymask import keeps_input_scale  # Import cycle: primitives -> rules -> claims -> positivity.
    return keeps_input_scale(op, init.assumptions)


def _unit_entries(op, init) -> bool:
    """An rms statistic, or a layer one over a growing group (one entry centres to 0), as the core's `unitEntries`."""
    powers = [p for _, p in op.attrs["over"].size.powers]
    return op.attrs["norm_kind"] == "rms" or (op.attrs["norm_kind"] == "layer" and any(p > 0 for p in powers)
                                              and all(p >= 0 for p in powers))


_NORM_BACKWARD = {('norm', 'backward', f'{kind}_norm_backward', 0, role): share
                  for kind, share in (('l2', BOUNDED_RADIAL_SHARE.name), ('rms', BOUNDED_RADIAL_SHARE.name),
                                      ('layer', 'bounded centred share'))
                  for role in ('in0: g+sigma-x0', 'in0: g-x0') + _FLOOR_BOUND_BACKWARD}

# a norm's own gain update y dG: scale mu where y's entries have unit mean square (an rms or layer statistic above its
# floor; a unit-L2 entry is D^-1/2 of it), mu + x0 on the floor where y = x / sqrt(eps + ms) is x's own scale (rms: an
# uncentred x; a layer statistic's centred x can be smaller)
NORM_OWN_UPDATE = {('norm', 'delta', 'passthrough', 0, 'mu'): {"unit mean-square entries": _unit_entries},
                   ('norm', 'delta', 'passthrough', 0, 'mu+x0'): {
                       "uncentred entries": lambda op, init: op.attrs["norm_kind"] == "rms"}}

STRUCTURAL = {
    **NORM_OWN_UPDATE,
    ('contract', 'forward', 'contract_self_diagonal', 0, 'factor+x0+x1'): {
        "self-contraction": lambda op, init: op.inputs[0] is op.inputs[1]},
    **{('norm', 'backward', f'{kind}_norm_backward', 0, role): {condition: _backward_entries}
       for kind, condition in (('layer', 'three centred entries'), ('rms', 'two entries'), ('l2', 'two entries'))
       for role in ('in0: g+sigma-x0', 'in0: g-x0') + _FLOOR_BOUND_BACKWARD},
    ('residual', 'forward', 'normalized_residual_forward', 0, '1'): {
        "orthogonal inputs": _orthogonal_inputs, "constant step": _constant_step,
        "renormalised inputs": _renormalised_inputs},
    **{key: {"spread members stated": _spread_members, "several members": _several_members}
       for key in SPREAD_FEATURE_READINGS},
    ('keymask', 'forward', 'keymask_restriction', 0, 'x0'): {"visible scores kept": _keeps_input_scale},
    SCATTER_KEY: {"repeated entries": _repeated_entries},
}

CLAIMS: tuple[Claim, ...] = (
    NONCANCEL_CORRELATED, NONCANCEL_SUM, CENTRED_SUM_NONCANCEL, FRESH_WEIGHT_CONDITIONING, FRESH_WEIGHT_CONDITIONING_SUM,
    NONCANCEL_STRICT_DOMINANCE,
    RMS_NORM_OUTPUT_LOWER, L2_NORM_OUTPUT_LOWER, RMS_NORM_BACKWARD_LOWER_INIT, LAYER_NORM_BACKWARD_LOWER_INIT,
    L2_NORM_BACKWARD_LOWER_INIT,
    SOFTMAX_SPREAD_LOWER, ATTEND_NOISE_LOWER, SOFTMAX_BACKWARD_LOWER_INIT, CONTRACT_SELF_LOWER,
    LERP_LOWER, OFFSET_LOWER, MUL_LOWER_GLU,
    GAUSSIAN_LAYER_KURTOSIS,
    NORMALIZED_RESIDUAL_FORWARD_LOWER,
)

# further Lean theorems whose axioms the tests check: non-vacuity corollaries (independent, mean-zero entries, e.g.
# Gaussian init, satisfy the uncorrelatedness hypotheses)
EXTRA_THEOREMS: tuple[str, ...] = ("centred_sum_noncancel_rademacher", "fresh_weight_conditioning_witness",
                                  "fresh_weight_conditioning_sum_witness",
                                  "rms_norm_backward_lower_init_independent", "layer_norm_backward_lower_init_independent",
                                   "l2_norm_backward_lower_init_independent",
                                   "softmax_backward_lower_init_independent", "attend_noise_lower_independent",
                                   "mul_lower_glu_gaussian",
                                   # the helper lemmas the claims are assembled from (generic, reusable)
                                   "Positivity.correlated_lower", "Positivity.dominance_lower",
                                   "Positivity.dominance_lower_vec", "L2.sq_integral_le",
                                   "Positivity.gaussian_layer_moments", "Positivity.glu_inner",
                                   "normalized_residual_forward_lower_flip",
                                   "normalized_residual_forward_lower_rotation")

# ======================================================================================================================
# ATTAINS: for every term every rule returns, how it is attained.
#
# Key: (op kind, direction, source, term index, role).
# * direction: "forward" (scale at init), "delta" (change per step), "backward" (input gradient), "param_activation"
#   (parameter gradient).
# * source: a claim term the returned term is built from (each one it reads, inner ones fed into an outer claim
#   included, and those of each helper gain, `rules.gain_helper`: a witness row needs every one attained), or
#   "passthrough" for a term built from the rule's inputs alone (no claim: [x], [dx], [g], a parameter's own update
#   mu, x + factor).
# * role: which of the rule's terms it is, as the exponent's dependence on the rule's inputs: x0, x1 (the inputs'
#   scales), dx0, dx1 (their changes), g (the output gradient), sigma, mu, grown (the parameter's init / step / grown
#   scales), factor (the multiplier), gain (a helper gain); "in<i>: " prefixes a backward term with the input it
#   flows to, "emit <channel>: " a delta term a call sends to another channel, "<fn>: " an activation's function;
#   "1" is a term with no input dependence. An op that names its inputs (`attrs["slots"]`) has them named by slot
#   (x_q, dx_beta, in_k: `attainment.input_names`), so an absent optional slot renames nothing; each slot has its own
#   symbol, so an input that is an earlier one's tensor (q is k) gives distinct inputs' roles. Roles separate terms one
#   claim serves twice (e.g. linear's update action on its input, mu + x0, and on the input's change, grown + dx0).
# tests/test_claims_positivity.py derives the keys by running every rule on symbolic inputs (`attainment.Symbolic`,
# also what `nondegeneracy` cites rows with) over many graphs and assumption sets, and checks ATTAINS has exactly
# those keys. The graphs include every builder's first call with each optional bool flipped, each Literal argument
# varied, each optional tensor slot left out and each same-shaped tensor slot aliased, every registered activation and
# the delta rule's decay shapes (its CONFIGURATIONS).
# Value: "exact" (the claim's identity is exact and the term is one of its nonnegative summands, so it is attained
# under the identity's stated hypotheses), "lower: <claim>" (attained by that lower-bound claim, under its side
# conditions; those in STRUCTURAL are checked per op), or "upper_only: <reason>" (no lower bound: cancellation, an
# assumption, a training statement or an over-estimate).
# ======================================================================================================================

class Typed(str):
    """An upper_only row (its text, until the registry resolves it: `type_upper_only`) whose reading is attained under
    ``premise`` where its source claim is EXACT or LOWER."""

    def __new__(cls, premise: Stated, reason: str):
        row = super().__new__(cls, f"upper_only: {reason}")
        row.premise, row.reason = premise, reason
        return row


# an average's weights on the values' change (`rules.value_change_gains`), shared with claims.compression
VALUE_CHANGE_READING = ("the aligned gain is the average's upper bound (activation_alignment aligned); the beta term "
                        "(value_independence) is a typical reading, not a bound (VALUE_CHANGE_COHERENCE)")
_TIES = ("ties with possibly negative correlation can cancel (changes are correlated by construction); a strictly "
         "dominant term is attained by noncancel_strict_dominance")
# the attention backward's mean terms (the sum's common part, aligned with the gradient), read under the alignment their
# rules state: complete alignment in training, the common part per value_independence at init
ALIGNED_MEAN_READINGS = {
    **{('attend', 'backward', claim, 0, 'in0: g+x1'): COEFFICIENT_GRADIENT_INDEPENDENCE
       for claim in ('attend_backward_probs', 'equicorrelated_sum')},
    **{('attend', 'backward', claim, 0, 'in1: g+x0'): VALUES_GRADIENT_INDEPENDENCE
       for claim in ('attend_backward_values', 'equicorrelated_sum')},
    **{('contract', 'backward', claim, 0, role): CONTRACT_GRADIENT_INDEPENDENCE
       for claim, role in (('contract_backward_keys', 'in0: factor+g+x1'), ('equicorrelated_sum', 'in0: factor+g+x1'),
                           ('contract_backward_queries', 'in1: factor+g+x0'),
                           ('equicorrelated_sum', 'in1: factor+g+x0'))},
}
# the attention mean term read through its overlap (claims.ATTENTION_SCORE_SCALE_MOMENT's score-value covariance) and
# its two parts: two-sided for the linearised output, the exact output's comparison stated (`ATTAINED_SCORE_SCALE`)
SCORE_SCALE_READINGS = {
    ('attend', 'forward', 'attend_mean_plus_noise', 0, 'x0+x1+x2'): ATTAINED_SCORE_SCALE,
    ('attend', 'forward', 'attention_score_scale_moment', 0, 'x0+x1'): ATTAINED_SCORE_SCALE,
    ('attend', 'forward', 'attention_score_scale_moment', 1, 'x0+x1+x2'): ATTAINED_SCORE_SCALE,
}
# a linear's own sign update dW x on the input its gradient was built on (G = c x + R): the claim's identity
# E y^2 = n^2 mu^2 + n (1 - mu^2) is exact under the stated coherence, so both terms are attained. A lower replay of the
# layer's change keeps this term alone (`Cert.replay`: the grown part's roles have no row), the change at least it
# where its terms are not anticorrelated
SIGN_OWN_UPDATE_READINGS = {
    ('linear', 'delta', 'sign_update_coherence', term, 'factor+gain+mu+x0'):
        (CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE, NONCANCELLING_CHANGE_TERMS)
    for term in (0, 1)}
# likewise an aligned (SGD) update's, dW x = k u (v . x), attained where its coefficient is (the gradient's
# attainment, decided apart) once the stated alignment makes v . x a law of large numbers over fan-in; and a flat
# (Muon) update's, sum_i y_i^2 = k^2 ||V^T x||^2, once x keeps a width-uniform share in the update's row space
OWN_UPDATE_READINGS = SIGN_OWN_UPDATE_READINGS | {
    ('linear', 'delta', 'aligned_update_action', 0, 'factor+gain+mu+x0'):
        (UPDATE_INPUT_ALIGNMENT, NONCANCELLING_CHANGE_TERMS),
    ('linear', 'delta', 'flat_update_action', 0, 'factor+gain+mu+x0'):
        (ROW_SPACE_SHARE, NONCANCELLING_CHANGE_TERMS)}
# a sum's or product's change terms, attained unless anticorrelated terms tie (`NONCANCELLING_CHANGE_TERMS`)
SIGNED_CHANGE = f"conditional: noncancel_correlated given {SUM_SEPARATION.name}"
TIES_CONDITIONAL = f"conditional: noncancel_sum given {NONCANCELLING_CHANGE_TERMS.name}"
# the update terms: the Pairing area proves the first step descends, but not a constant uniform in N for its action
_PAIRING = ("the Pairing area proves the first step pairs with its gradient (first_step_descent and the optimizers' "
            "*_pairing claims: nonzero whenever G != 0) but gives no constant uniform in N for the update's action on "
            "the layer's input (that needs the step-k coefficient certificates), and no pairing at t >= 2 with "
            "momentum (momentum_late_step_no_pairing)")
# dropout's backward reads claims.DROPOUT_FORWARD's identity with the output gradient for the input
_MASK_GRADIENT = ("the identity needs the mask independent of the output gradient (an assumption: in a real backward "
                  "pass g = dL/dy depends on the mask through the downstream computation)")
OWN_STEP = "a training statement (one step's update): " + _PAIRING
# a linear weight's grown part at init (only a zero-init or pretrained weight has one)
LINEAR_GROWN = "the grown part (exactly 0 at init for a zero-init weight, what training added for a pretrained one); "
GROWN_STEPS = "a training statement (the accumulated updates): " + _PAIRING
_GROWN_ON_CHANGE = "routed separately (the grown map and the input's change are correlated); "
# an aligned changed sum, attained where activation_alignment is aligned (`ATTAINED_ALIGNMENT`)
ALIGNED_ROW = Typed(ATTAINED_ALIGNMENT, "assumed alignment (activation_alignment aligned)")
COMMON_PART = ("upper_only: the common part of the sum, K_eff^-1/2 of it (equicorrelated_sum read at the stated "
               "coherence: activation_alignment, value_independence or gradient_coherence), is an assumption")
_NOT_LOOKUP = ("upper_only: linear_lookup covers a one-hot input through the weight, its grown part and a rank-one "
               "update; an input change or the input's gradient is not one-hot (the lookup's input is a graph input)")
_LIPSCHITZ = "upper_only: Lipschitz bound; attained where act' is bounded below on the input's range"

ATTAINS: dict[tuple[str, str, str, int, str], str] = {
    # ----- act -----
    ('act', 'forward', 'act_bounded_forward', 0, 'gelu: x0'): 'lower: act_gelu_lower',    # every scale, as silu
    # Gaussian (unbounded) inputs: act_bounded_forward's bound needs every entry <= R; ActLower's bounds do not
    ('act', 'forward', 'act_bounded_forward', 0, 'hardswish: x0'): 'lower: act_hardswish_lower',
    ('act', 'forward', 'act_bounded_forward', 0, 'relu6: x0'): 'lower: act_relu6_lower',   # x <= 0 (BOUNDED_INPUT)
    ('act', 'forward', 'act_bounded_forward', 0, 'silu: x0'): 'lower: act_silu_lower',
    ('act', 'forward', 'act_bounded_forward', 0, 'tanh: x0'): 'lower: act_tanh_lower',     # x <= 0 (BOUNDED_INPUT)
    ('act', 'forward', 'act_hardsigmoid_forward', 0, 'hardsigmoid: 1'): 'lower: act_hardsigmoid_forward',
    ('act', 'forward', 'act_relu_forward', 0, 'relu: x0'): 'exact',
    ('act', 'forward', 'act_abs_forward', 0, 'abs: x0'): 'exact',
    ('act', 'forward', 'act_leaky_relu_forward', 0, 'leaky_relu: x0'): 'exact',
    ('act', 'forward', 'act_sigmoid_forward', 0, 'sigmoid: 1'): 'lower: act_sigmoid_forward',
    ('act', 'forward', 'act_exp_forward', 0, 'exp: 1'): 'lower: act_exp_forward',          # read on a bounded input
    # on a sub-Gaussian input (`assumptions.subgaussian_input`): E exp(x)^2 >= e^(2 E x) >= e^(-2v) (Jensen; the
    # MGF bound at -2 gives E x >= -v), Theta(1) for v = O(1) whatever the mean; likewise the gradient's e^(2 E x) E g^2
    ('act', 'forward', 'act_exp_subgaussian_forward', 0, 'exp (subgaussian): 1'):
        'lower: act_exp_subgaussian_forward',
    # on a nonpositive input (`assumptions.nonpositive_input`): ms(exp x) >= e^(-2 sqrt(2M + 1)) / 2 by Markov
    ('act', 'forward', 'act_exp_nonpositive_forward', 0, 'exp (nonpositive): 1'): 'lower: act_exp_nonpositive_forward',
    ('act', 'forward', 'act_sqrt_forward', 0, 'sqrt: 1'): 'lower: act_sqrt_forward',       # m on the floor
    ('act', 'forward', 'act_bounded_forward', 0, 'gelu_tanh: x0'): 'lower: act_gelu_tanh_lower',
    ('act', 'forward', 'act_bounded_forward', 0, 'sin: x0'): 'lower: act_sin_lower',      # x <= 0 (BOUNDED_INPUT)
    ('act', 'forward', 'passthrough', 0, 'identity: x0'): 'exact',
    ('act', 'delta', 'act_lipschitz', 0, 'abs: dx0'): _LIPSCHITZ,
    ('act', 'delta', 'act_lipschitz', 0, 'gelu: dx0'): _LIPSCHITZ,
    ('act', 'delta', 'act_lipschitz', 0, 'gelu_tanh: dx0'): _LIPSCHITZ,
    ('act', 'delta', 'act_lipschitz', 0, 'hardsigmoid: dx0'): _LIPSCHITZ + '; flat outside (-3, 3)',
    ('act', 'delta', 'act_lipschitz', 0, 'hardswish: dx0'): _LIPSCHITZ + '; flat below -3',
    ('act', 'delta', 'act_lipschitz', 0, 'identity: dx0'): 'exact',
    ('act', 'delta', 'act_lipschitz', 0, 'leaky_relu: dx0'): 'lower: act_leaky_relu_change_lower',
    ('act', 'delta', 'act_lipschitz', 0, 'relu6: dx0'): _LIPSCHITZ + '; flat outside (0, 6)',
    ('act', 'delta', 'act_lipschitz', 0, 'silu: dx0'): _LIPSCHITZ,
    ('act', 'delta', 'act_lipschitz', 0, 'sin: dx0'): _LIPSCHITZ,
    ('act', 'delta', 'act_relu_change', 0, 'relu: dx0'): 'lower: act_relu_change',   # its unmasked premise
    ('act', 'delta', 'act_saturating_change', 0, 'sigmoid: dx0'): 'lower: act_saturating_change',   # its regime
    ('act', 'delta', 'act_saturating_change', 0, 'tanh: dx0'): 'lower: act_saturating_change',
    ('act', 'delta', 'act_exp_lipschitz', 0, 'exp: dx0'): 'lower: act_exp_lipschitz',    # read on a bounded input
    # E d^2 <= 2 k e^(4v) E (exp(x + d) - exp x)^2 (the MGF bound at -4 and the change's kurtosis)
    ('act', 'delta', 'act_exp_subgaussian_change', 0, 'exp (subgaussian): dx0'): 'lower: act_exp_subgaussian_change',
    ('act', 'delta', 'act_exp_nonpositive_change', 0, 'exp (nonpositive): dx0'):
        "upper_only: 1-Lipschitz on (-inf, 0]; exp' = exp has no positive floor there (an entry sinking to -inf stops)",
    ('act', 'delta', 'act_sqrt_lipschitz', 0, 'sqrt: dx0'):
        "upper_only: Lipschitz bound on the floor; sqrt' >= 1 / (2 sqrt M) only on a bounded range, not derived",
    # E[act'(X)^2] bounded below for a Gaussian input, and E[(dy act'(X))^2] = E[dy^2] E[act'^2] for dy independent of X
    # (read under ACT_GRADIENT_INDEPENDENCE: `gradient_readings`)
    ('act', 'backward', 'act_backward', 0, 'gelu: in0: g'): 'lower: act_gelu_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'abs: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'gelu_tanh: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'hardsigmoid: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'hardswish: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'leaky_relu: in0: g'): 'lower: act_leaky_relu_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'identity: in0: g'): 'exact',
    ('act', 'backward', 'act_backward', 0, 'relu: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'relu6: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'sigmoid: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'silu: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'sin: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_backward', 0, 'tanh: in0: g'): 'lower: act_backward_lower',
    ('act', 'backward', 'act_exp_backward', 0, 'exp: in0: g'): 'lower: act_exp_backward',  # read on a bounded input
    # e^(2 E x) E g^2 <= E expVjp(g, x)^2 with E x >= -v (the MGF bound at -2)
    ('act', 'backward', 'act_exp_subgaussian_backward', 0, 'exp (subgaussian): in0: g'):
        'lower: act_exp_subgaussian_backward',
    # E expVjp(g, x)^2 = E g^2 E exp(x)^2 >= e^(-2 sqrt(2M + 1)) E g^2 / 2 for g independent of x, E x^2 <= M
    ('act', 'backward', 'act_exp_nonpositive_backward', 0, 'exp (nonpositive): in0: g'):
        'lower: act_exp_nonpositive_backward',
    # ----- add -----
    ('add', 'forward', 'add_forward', 0, 'x0'): 'exact',
    ('add', 'forward', 'add_forward', 1, 'x1'): 'exact',
    ('add', 'backward', 'add_backward', 0, 'in0: g'): 'exact',
    ('add', 'backward', 'add_backward', 0, 'in1: g'): 'exact',
    # ----- attend -----
    # the common part's size (`rulelang.common_part`: equicorrelated_sum's effective count), a factor of the mean term
    ('attend', 'forward', 'equicorrelated_sum', 0, 'x0+x1'): COMMON_PART,
    ('attend', 'forward', 'attend_mean_plus_noise', 0, 'x0+x1'):
        'upper_only: value_independence specifies a scale but does not establish a nonzero common component',
    ('attend', 'forward', 'attend_mean_plus_noise', 1, 'x0+x1'): 'lower: attend_noise_lower',
    # the mean term read through attention_score_scale_moment (`Assumptions.across_overlaps`): attained under its
    # stated reading (`SCORE_SCALE_READINGS`)
    **{key: f'conditional: {key[2]} given {reading.name}' for key, reading in SCORE_SCALE_READINGS.items()},
    ('attend', 'delta', 'equicorrelated_sum', 0, 'dx0+dx1+gain'):
        ALIGNED_ROW,
    ('attend', 'delta', 'equicorrelated_sum', 0, 'dx0+gain+x1'):
        ALIGNED_ROW,
    ('attend', 'delta', 'equicorrelated_sum', 0, 'dx1+gain+x0'):
        'upper_only: ' + VALUE_CHANGE_READING,
    ('attend', 'delta', 'equicorrelated_sum', 1, 'dx0+dx1+gain'): 'exact',
    ('attend', 'delta', 'equicorrelated_sum', 1, 'dx0+gain+x1'): 'exact',
    ('attend', 'delta', 'equicorrelated_sum', 1, 'dx1+gain+x0'): 'exact',
    ('attend', 'delta', 'mul_delta', 0, 'dx0+gain+x1'):
        ('upper_only: aligned attention changes (activation_alignment); '
         + _TIES),
    ('attend', 'delta', 'mul_delta', 1, 'dx1+gain+x0'):
        ('upper_only: aligned attention changes (activation_alignment); '
         + _TIES),
    ('attend', 'delta', 'mul_delta', 2, 'dx0+dx1+gain'): TIES_CONDITIONAL,
    ('attend', 'backward', 'attend_backward_probs', 1, 'in0: g+x1'): 'exact',
    ('attend', 'backward', 'attend_backward_values', 1, 'in1: g+x0'): 'exact',
    # ----- bias -----
    ('bias', 'forward', 'add_forward', 0, 'x0'): 'exact',
    ('bias', 'forward', 'add_forward', 1, 'grown'): Typed(ATTAINED_ACCUMULATED_UPDATE,
                                                          'a zero-init bias is exactly 0 at init; ' + GROWN_STEPS),
    ('bias', 'forward', 'add_forward', 1, 'sigma'): 'exact',
    ('bias', 'forward', 'add_bound', 1, 'grown'): "upper_only: a pretrained bias's accumulated update: " + GROWN_STEPS,
    ('bias', 'delta', 'add_bound', 0, 'dx0'): TIES_CONDITIONAL,
    # the own update is the sum's other term: a tie is the sum's (stated), the update itself rests on the training
    # statement linear's own update dW x does, which no row cuts
    ('bias', 'delta', 'add_bound', 1, 'mu'): TIES_CONDITIONAL,
    ('bias', 'backward', 'add_backward', 0, 'in0: g'): 'exact',
    ('bias', 'param_activation', 'broadcast_backward_sum', 0, '1'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM,
              'the coherent sum over copies rests on training alignment (gradient_scale training)'),
    ('bias', 'param_activation', 'broadcast_backward_sum', 1, '1'): 'exact',
    # ----- concat ----- (its inputs are exchangeable: roles number them as input 0 and another, `Symbolic.run`)
    ('concat', 'forward', 'concat_forward', 0, 'x0'): 'lower: concat_forward',
    ('concat', 'delta', 'concat_forward', 0, 'dx0'): 'lower: concat_forward',
    **{('concat', 'backward', 'concat_forward', 0, role):
       'upper_only: training term (a downstream grown weight adds a part proportional to the activation)'
       for role in ('in0: g', 'in0: g+x0-x1')},
    ('concat', 'backward', 'select_forward', 0, 'in0: g'): 'exact: given representative selection',
    ('concat', 'backward', 'select_forward', 0, 'in0: g+x0-x1'):
        'upper_only: training term (a downstream grown weight adds a part proportional to the activation)',
    # ----- contract -----
    # The two-sided reading is conditional on per-input bounds for sa^2 and sb^2; the rule-model link still only
    # instantiates the unconditional claim and therefore does not cover the self score.
    ('contract', 'forward', 'contract_init_forward', 0, 'factor+x0+x1'): 'exact',
    # Self-contraction has rho = s^2; source overlap (including spread lineage) does not prove a comparable rho.
    ('contract', 'forward', 'contract_self_diagonal', 0, 'factor+x0+x1'): 'lower: contract_self_diagonal',
    # coherent along some dims of distinct operands (`coherent_split`): the diagonal's rho is not theirs
    ('contract', 'forward', 'contract_self_diagonal', 0, 'factor+gain+x0+x1'):
        'upper_only: source overlap (including spread lineage) does not prove a self-contraction\'s rho',
    ('contract', 'forward', 'equicorrelated_sum', 0, 'factor+gain+x0+x1'):
        'upper_only: the coherent partial sums it adds can cancel unless their common contribution is nonzero',
    ('contract', 'forward', 'equicorrelated_sum', 1, 'factor+gain+x0+x1'):
        'upper_only: the coherent partial sums it adds can cancel unless their common contribution is nonzero',
    ('contract', 'delta', 'equicorrelated_sum', 0, 'dx0+dx1+factor+gain'):
        ALIGNED_ROW,
    ('contract', 'delta', 'equicorrelated_sum', 0, 'dx0+factor+gain+x1'):
        ALIGNED_ROW,
    ('contract', 'delta', 'equicorrelated_sum', 0, 'dx1+factor+gain+x0'):
        ALIGNED_ROW,
    ('contract', 'delta', 'equicorrelated_sum', 1, 'dx0+dx1+factor+gain'): 'exact',
    ('contract', 'delta', 'equicorrelated_sum', 1, 'dx0+factor+gain+x1'): 'exact',
    ('contract', 'delta', 'equicorrelated_sum', 1, 'dx1+factor+gain+x0'): 'exact',
    # the summand: the product's change (mul_delta) under the sum's gain
    ('contract', 'delta', 'mul_delta', 0, 'dx0+factor+gain+x1'): TIES_CONDITIONAL,
    ('contract', 'delta', 'mul_delta', 1, 'dx1+factor+gain+x0'): TIES_CONDITIONAL,
    ('contract', 'delta', 'mul_delta', 2, 'dx0+dx1+factor+gain'): TIES_CONDITIONAL,
    ('contract', 'backward', 'contract_backward_keys', 1, 'in0: factor+g+x1'): 'exact',
    ('contract', 'backward', 'contract_backward_queries', 1, 'in1: factor+g+x0'): 'exact',
    # the mean terms and their common part's size: attained under the alignment reading the rule states (`Under`,
    # `Claim.regime`)
    **{key: f'conditional: {key[2]} given {reading.name}' for key, reading in ALIGNED_MEAN_READINGS.items()},
    **{key: f'conditional: {key[2]} given {premises[0].name}' for key, premises in OWN_UPDATE_READINGS.items()},
    # ----- dropout -----
    # forward: claims.DROPOUT_FORWARD, E[y^2] = (1 + r^2) E[x^2] = E[x^2] + r^2 E[x^2] exactly (mask independent of x,
    # which holds at init: the mask is drawn independently of every input and weight), both summands nonnegative
    ('dropout', 'forward', 'dropout_forward', 0, 'x0'): 'exact',
    ('dropout', 'forward', 'dropout_forward', 1, 'factor+x0'): 'exact',
    # delta, a change channel: the mean of the output's change is the input's change (a mask has mean 1), and
    # E[dy^2] >= E[dx^2] with the part above it the mask's noise: for one shared mask exactly (1 + r^2) E[dx^2]
    # (claims.DROPOUT_FORWARD on the change); for fresh masks E[dx^2] + r^2 (E[x^2] + E[x'^2]) (DROPOUT_FORWARD with
    # claims.DROPOUT_FRESH_PAIR's coherent part). The term dx0 is a nonnegative summand
    ('dropout', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    # delta, a noise channel: the input's noise is masked as the input is (the identity of claims.DROPOUT_FORWARD with
    # the input noise for x: the mask is fresh, independent of the noise earlier masks made), and the op's own channel
    # gets claims.DROPOUT_NOISE's r^2 E[x^2] at the input's trained scale, an exact identity in the input's second
    # moment (attained when that scale is, as for every op's x0 term)
    ('dropout', 'delta', 'dropout_forward', 0, 'dx0'): 'exact',
    ('dropout', 'delta', 'dropout_forward', 1, 'dx0+factor'): 'exact',
    ('dropout', 'delta', 'dropout_noise', 0, 'factor+x0'): 'exact',
    # backward: m g / q, the identity of claims.DROPOUT_FORWARD with g for x, which needs the mask independent of the
    # output gradient: an approximation in a real backward pass (assumptions.MASK_INDEPENDENT_GRADIENT: g = dL/dy
    # depends on the mask through the downstream computation; exact for a loss linear in y). The rule returns their
    # maximum for the one input: factor + g dominates g unless the noise ratio fades (a negative factor exponent)
    ('dropout', 'backward', 'dropout_forward', 0, 'in0: g'): 'upper_only: ' + _MASK_GRADIENT,
    ('dropout', 'backward', 'dropout_forward', 1, 'in0: factor+g'): 'upper_only: ' + _MASK_GRADIENT,
    # ----- expand -----
    ('expand', 'forward', 'expand_forward', 0, 'x0'): 'exact',
    ('expand', 'delta', 'expand_forward', 0, 'dx0'): 'exact',
    ('expand', 'backward', 'broadcast_backward_sum', 0, 'in0: g'):
        Typed(ATTAINED_TRAINING_GRADIENT_SUM, 'coherent sum over copies rests on training alignment'),
    ('expand', 'backward', 'broadcast_backward_sum', 1, 'in0: g'): 'exact',
    # ----- grouped ----- (a broadcast group's input gradient: the CLT sum over its members, exact as a copy sum's)
    ('grouped', 'backward', 'grouped_member_sum', 1, 'in0: factor+g+sigma'): 'exact',
    # ----- spatial transform -----
    ('spatial_transform', 'forward', 'passthrough', 0, 'x0'):
        ('upper_only: padding/cropping can remove all input energy; attained for interpolation and when retained '
         'input energy has the input scale'),
    ('spatial_transform', 'forward', 'passthrough', 0, '1'):
        ('upper_only: a nonzero padding constant occupies only the padded region, whose fraction can vanish as '
         'spatial extent grows'),
    ('spatial_transform', 'delta', 'passthrough', 0, 'dx0'):
        ('upper_only: cropping can remove the input change; attained for interpolation and when retained change '
         'energy has the input-change scale'),
    ('spatial_transform', 'backward', 'passthrough', 0, 'in0: g'):
        ('upper_only: padding/cropping can discard output-gradient energy, and interpolation sums repeated-copy '
         'gradients that can cancel'),
    # ----- unfold -----
    ('unfold', 'forward', 'passthrough', 0, 'x0'):
        ('upper_only: F.unfold padding adds zero entries and a stride or step beyond the window drops inputs, so the '
         'gathered energy can fall below the input scale; attained for unpadded windows covering every input'),
    ('unfold', 'delta', 'passthrough', 0, 'dx0'):
        ('upper_only: padding adds zero change and a stride or step beyond the window drops inputs, so the gathered '
         'change energy can fall below the input-change scale; attained for unpadded windows covering every input'),
    ('unfold', 'backward', 'passthrough', 0, 'in0: g'):
        ('upper_only: the gradient of an input is the sum over the windows copying it, which can cancel, and '
         'gradients on padded entries or windows of a dropped stride are discarded'),
    # ----- gain -----
    ('gain', 'forward', 'gain_forward', 0, 'sigma+x0'): 'lower: gain_forward',
    ('gain', 'forward', 'gain_delta', 1, 'grown+x0'):
        "upper_only: a pretrained gain's accumulated update acting on the input: " + GROWN_STEPS,
    ('gain', 'delta', 'gain_delta', 0, 'dx0+sigma'): TIES_CONDITIONAL,
    ('gain', 'delta', 'gain_delta', 1, 'mu+x0'): TIES_CONDITIONAL,     # as the bias's own update
    ('gain', 'delta', 'gain_delta', 2, 'dx0+grown'): TIES_CONDITIONAL,
    ('gain', 'delta', 'gain_delta', 2, 'emit prop_grown: dx0+grown'): TIES_CONDITIONAL,
    ('gain', 'backward', 'gain_backward', 0, 'in0: g+sigma'): 'lower: gain_backward',
    ('gain', 'param_activation', 'gain_param_gradient', 0, 'x0'):
        'upper_only: coherent term needs sum_c x_c not to cancel (assumption)',
    ('gain', 'param_activation', 'gain_param_gradient', 1, 'x0'): 'exact',
    # ----- lerp -----
    ('lerp', 'backward', 'passthrough', 0, 'in0: g'):
        ('upper_only: to the start, dy (1 - w) ~ g for an O(1) weight bounded away from 1 (|w| <= 1/2 '
         'gives |1 - w| >= 1/2); degenerate at w = 1'),
    ('lerp', 'param_activation', 'gain_param_gradient', 0, 'x0'):
        'upper_only: dw = dy (b - a): coherent term needs sum_c (b - a)_c not to cancel (assumption)',
    ('lerp', 'param_activation', 'gain_param_gradient', 0, 'x1'):
        'upper_only: dw = dy (b - a): coherent term needs sum_c (b - a)_c not to cancel (assumption)',
    ('lerp', 'param_activation', 'gain_param_gradient', 1, 'x0'):
        'upper_only: (b - a) cancels for b = a (the reading x = max(a, b) assumes b - a of that scale)',
    ('lerp', 'param_activation', 'gain_param_gradient', 1, 'x1'):
        'upper_only: (b - a) cancels for b = a (the reading x = max(a, b) assumes b - a of that scale)',
    # ----- linear -----
    ('linear', 'forward', 'aligned_update_action', 0, 'factor+gain+grown+x0'):
        'upper_only: ' + LINEAR_GROWN + 'a sum of squares a|x|^2, attained iff a != 0; ' + GROWN_STEPS,
    ('linear', 'forward', 'equicorrelated_sum', 0, 'factor+gain+grown+x0'):
        ('upper_only: ' + LINEAR_GROWN + 'assumed coherence of a fractional update structure; '
         + GROWN_STEPS),
    ('linear', 'forward', 'equicorrelated_sum', 1, 'factor+gain+grown+x0'):
        Typed(ATTAINED_ACCUMULATED_UPDATE, LINEAR_GROWN + GROWN_STEPS),
    ('linear', 'forward', 'flat_update_action', 0, 'factor+gain+grown+x0'):
        ('upper_only: ' + LINEAR_GROWN + 'a flat (Muon) update also needs rank(G) = Theta(min fan) (R1); '
         + GROWN_STEPS),
    ('linear', 'forward', 'independent_update_action', 0, 'factor+gain+grown+x0'):
        Typed(ATTAINED_ACCUMULATED_UPDATE, LINEAR_GROWN + GROWN_STEPS),
    ('linear', 'forward', 'linear_init_coherent', 0, 'factor+sigma+x0'): 'lower: linear_init_coherent',
    # coherent over some summed dims, CLT over the growing rest
    **{('linear', 'forward', source, index, 'factor+gain+sigma+x0'):
       'upper_only: the coherent slice means it sums over the CLT dims are not shown pairwise non-negatively correlated'
       for source, index in (('linear_init_coherent', 0), ('equicorrelated_sum', 0), ('equicorrelated_sum', 1))},
    ('linear', 'forward', 'linear_init_forward', 0, 'factor+sigma+x0'): 'exact',
    # a lookup's fan-in of one (linear_lookup: a one-hot x = e_J through W, W + dW and a rank-one dW, exactly); a
    # one-hot graph input has no change and no gradient consumer, so the lookup covers no term reading one
    **{('linear', direction, 'linear_lookup', 0, role): 'exact' for direction, role in (
        ('forward', 'factor+gain+grown+x0'), ('forward', 'factor+sigma+x0'), ('delta', 'factor+gain+mu+x0'))},
    **{('linear', direction, 'linear_lookup', 0, role): _NOT_LOOKUP for direction, role in (
        ('backward', 'in0: factor+g+gain+grown'), ('delta', 'dx0+factor+gain+grown'),
        ('delta', 'dx0+factor+gain+sigma'), ('delta', 'emit local: dx0+factor+gain+sigma'),
        ('delta', 'emit prop: dx0+factor+gain+sigma'), ('delta', 'emit prop_grown: dx0+factor+gain+grown'))},
    # a flat update on a routed output read on its selected members (`defn.matrix._forward_gains`)
    **{('linear', direction, 'selected_rms', 0, role):
       ("upper_only: selected_rms bounds the selected rows' RMS by sqrt(N / k) times the whole update's, equal only if "
        "the update vanishes off those rows, which polar router rows states and nothing derives")
       for direction, role in (('forward', 'factor+gain+grown+x0'), ('delta', 'dx0+factor+gain+grown'),
                               ('delta', 'factor+gain+mu+x0'), ('delta', 'emit prop_grown: dx0+factor+gain+grown'),
                               ('delta', 'emit shared: dx0+factor+gain+grown'))},
    ('linear', 'forward', 'linear_zero_init_grown', 0, 'factor+gain+grown+x0'):
        Typed(ATTAINED_ACCUMULATED_UPDATE, LINEAR_GROWN + GROWN_STEPS),
    ('linear', 'forward', 'sign_update_coherence', 0, 'factor+gain+grown+x0'):
        ('upper_only: ' + LINEAR_GROWN + 'the coherent part of the grown sign update rests on P_eff; '
         + GROWN_STEPS),
    ('linear', 'forward', 'sign_update_coherence', 1, 'factor+gain+grown+x0'):
        Typed(ATTAINED_ACCUMULATED_UPDATE, LINEAR_GROWN + GROWN_STEPS),
    ('linear', 'delta', 'aligned_update_action', 0, 'dx0+factor+gain+grown'):
        ("upper_only: grown part acting on the input's change: a sum of squares a|x|^2, attained iff a != "
         '0; '
         + GROWN_STEPS),
    ('linear', 'delta', 'equicorrelated_sum', 0, 'dx0+factor+gain+grown'):
        ("upper_only: grown part acting on the input's change: assumed coherence of a fractional update "
         'structure; '
         + GROWN_STEPS),
    ('linear', 'delta', 'equicorrelated_sum', 0, 'factor+gain+mu+x0'):
        ("upper_only: own update dW x (the step acting on the layer's input): assumed coherence of a "
         'fractional update structure; '
         + OWN_STEP),
    ('linear', 'delta', 'equicorrelated_sum', 1, 'dx0+factor+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, "grown part acting on the input's change: " + GROWN_STEPS),
    ('linear', 'delta', 'equicorrelated_sum', 1, 'factor+gain+mu+x0'):
        Typed(ATTAINED_STEP_ACTION, "own update dW x (the step acting on the layer's input): " + OWN_STEP),
    ('linear', 'delta', 'flat_update_action', 0, 'dx0+factor+gain+grown'):
        ("upper_only: grown part acting on the input's change: a flat (Muon) update also needs rank(G) = "
         'Theta(min fan) and x in its row space (R1); '
         + GROWN_STEPS),
    ('linear', 'delta', 'independent_update_action', 0, 'dx0+factor+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, "grown part acting on the input's change: " + GROWN_STEPS),
    ('linear', 'delta', 'independent_update_action', 0, 'factor+gain+mu+x0'):
        Typed(ATTAINED_STEP_ACTION, "own update dW x (the step acting on the layer's input): " + OWN_STEP),
    ('linear', 'delta', 'linear_init_forward', 0, 'dx0+factor+gain+sigma'):
        ('upper_only: W_random @ dx with dx independent of W (no part built through W^T) is exact only'
         ' under that independence, which training breaks (an assumption)'),
    ('linear', 'delta', 'linear_init_forward', 0, 'emit local: dx0+factor+gain+sigma'):
        ('upper_only: W_random @ dx with dx independent of W (no part built through W^T) is exact only'
         ' under that independence, which training breaks (an assumption)'),
    ('linear', 'delta', 'sign_update_coherence', 0, 'dx0+factor+gain+grown'):
        ("upper_only: grown part acting on the input's change: its coherent part rests on the P_eff "
         'assumption; '
         + GROWN_STEPS),
    ('linear', 'delta', 'sign_update_coherence', 1, 'dx0+factor+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, "grown part acting on the input's change: " + GROWN_STEPS),
    ('linear', 'delta', 'propagation_split', 0, 'dx0+factor+gain+sigma'):
        ('upper_only: W_random @ (the part of dx built through W^T) is attained (the mean term of transpose_reuse_action) '
         'only for a built part dx = W^T dy; for other built parts it is an operator-norm upper bound'),
    ('linear', 'delta', 'propagation_split', 0, 'emit local: dx0+factor+gain+sigma'):
        ('upper_only: W_random @ (the part of dx built through W^T) is attained (the mean term of transpose_reuse_action) '
         'only for a built part dx = W^T dy; for other built parts it is an operator-norm upper bound'),
    ('linear', 'delta', 'propagation_split', 1, 'dx0+factor+gain+sigma'):
        ('upper_only: the CLT term of the part of dx independent of W; the whole of a change built through W^T is '
         'bounded by the coherent term, and the bound for the independent part is exact only if it is truly independent '
         'of W (propagation_split)'),
    ('linear', 'delta', 'propagation_split', 1, 'emit local: dx0+factor+gain+sigma'):
        ('upper_only: the CLT term of the part of dx independent of W; the whole of a change built through W^T is '
         'bounded by the coherent term, and the bound for the independent part is exact only if it is truly independent '
         'of W (propagation_split)'),
    ('linear', 'backward', 'equicorrelated_sum', 0, 'in0: factor+g+gain+grown'):
        ('upper_only: grown part acting on the gradient: assumed coherence of a fractional update '
         'structure; '
         + GROWN_STEPS),
    ('linear', 'backward', 'equicorrelated_sum', 1, 'in0: factor+g+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, 'grown part acting on the gradient: ' + GROWN_STEPS),
    ('linear', 'backward', 'flat_update_action', 0, 'in0: factor+g+gain+grown'):
        ('upper_only: grown part acting on the gradient: a flat (Muon) update also needs rank(G) = '
         'Theta(min fan) and x in its row space (R1); '
         + GROWN_STEPS),
    ('linear', 'backward', 'independent_update_action', 0, 'in0: factor+g+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, 'grown part acting on the gradient: ' + GROWN_STEPS),
    ('linear', 'backward', 'linear_backward_aligned', 0, 'in0: factor+g+grown'):
        ('upper_only: grown part acting on the gradient: a sum of squares k c x_j sum_i g_i^2, attained '
         'iff the alignment coefficient c != 0 (alignment assumption); '
         + GROWN_STEPS),
    ('linear', 'backward', 'linear_backward_random', 0, 'in0: factor+g+sigma'): 'exact',
    ('linear', 'backward', 'sign_update_coherence', 0, 'in0: factor+g+gain+grown'):
        ('upper_only: grown part acting on the gradient: its coherent part rests on the P_eff assumption; '
         + GROWN_STEPS),
    ('linear', 'backward', 'sign_update_coherence', 1, 'in0: factor+g+gain+grown'):
        Typed(ATTAINED_GROWN_ACTION_ON_A_NEW_VECTOR, 'grown part acting on the gradient: ' + GROWN_STEPS),
    ('linear', 'param_activation', 'broadcast_backward_sum', 0, 'factor+x0'):
        'upper_only: the coherent sum over the prefix rests on identical terms or a mean read at its largest order',
    ('linear', 'param_activation', 'broadcast_backward_sum', 1, 'factor+x0'): 'exact',
    ('linear', 'param_activation', 'linear_lookup_rows', 0, 'factor+x0'):
        ('upper_only: a row\'s share of the uses holding its id is reached only when those uses carry aligned '
         'gradients (the training reading); linear_lookup_rows proves the bound'),
    ('linear', 'param_activation', 'linear_lookup_rows', 1, 'factor+x0'): 'exact',
    # ----- mul -----
    ('mul', 'forward', 'mul_forward', 0, 'x0+x1'): 'lower: mul_lower_glu',
    ('mul', 'delta', 'mul_delta', 0, 'dx0+x1'): TIES_CONDITIONAL,
    ('mul', 'delta', 'mul_delta', 1, 'dx1+x0'): TIES_CONDITIONAL,
    ('mul', 'delta', 'mul_delta', 2, 'dx0+dx1'): TIES_CONDITIONAL,
    ('mul', 'backward', 'mul_backward', 0, 'in0: g+x1'): 'exact',
    ('mul', 'backward', 'mul_backward', 0, 'in1: g+x0'): 'exact',
    # ----- norm -----
    ('norm', 'forward', 'l2_norm_output', 0, '1'): 'lower: l2_norm_output_lower',
    ('norm', 'forward', 'l2_norm_output', 0, 'sigma'): 'lower: l2_norm_output_lower',
    # floor branch (`defn.normalise.through_floor`): rms_norm_output_lower's min(1, ms / eps) row by row; the l2
    # claim stops at eps
    **{('norm', direction, 'l2_norm_output', 0, role): 'upper_only: l2_norm_output_lower covers S >= eps only'
       for direction, role in (('forward', 'x0'), ('forward', 'sigma+x0'), ('param_activation', 'x0'))},
    ('norm', 'forward', 'passthrough', 0, 'grown'):
        "upper_only: a pretrained norm gain's accumulated update: " + GROWN_STEPS,
    **{('norm', 'forward', 'rms_norm_output', 0, role): 'lower: rms_norm_output_lower'
       for role in ('1', 'sigma', 'x0', 'sigma+x0')},
    # rms: ms(change) >= ms(perp x dx) / (ms(x + dx) + eps) (`NormEntries.rmsnorm_change_perp`); attained would also
    # need a tangential share of dx and a gain floor, which the engine's stream does not provide
    **{('norm', 'delta', claim, 0, role):
       ('upper_only: the change gain + dx at the floor (a divisor sqrt(eps)) is attained where the moment is below '
        'eps; above it only by the tangential part of dx')
       for claim in ('l2_norm_output', 'rms_norm_output') for role in ('dx0', 'dx0+sigma')},
    ('norm', 'delta', 'l2_norm_output', 0, '1'):
        ("upper_only: the saturated bound (the output's own scale): attained only by a change comparable "
         'to the input (a rotation by Theta(1))'),
    ('norm', 'delta', 'l2_norm_output', 0, 'dx0+sigma-x0'):
        ('upper_only: the relative change gain + dx - x is attained only by the tangential part of dx; a '
         "radial change dx = c x is removed by the norm (the backward's radial assumption)"),
    ('norm', 'delta', 'l2_norm_output', 0, 'dx0-x0'):
        ('upper_only: the relative change gain + dx - x is attained only by the tangential part of dx; a '
         "radial change dx = c x is removed by the norm (the backward's radial assumption)"),
    ('norm', 'delta', 'l2_norm_output', 0, 'sigma'):
        ("upper_only: the saturated bound (the output's own scale): attained only by a change comparable "
         'to the input (a rotation by Theta(1))'),
    # the gain's own update y dG on the normalised entries y (`Proofs/Core/NormEntries.lean`), as gain_delta's x dw: a tie
    # with the gain acting on the entries' change is the sum's (stated); its further premises: `ROW_RESTS`
    **{key: TIES_CONDITIONAL for key in NORM_OWN_UPDATE},
    # the floor-bound update dG x / sqrt(eps) has scale mu + x; the rule's nominal mu omits an l2 entry's D^-1/2
    ('norm', 'delta', 'l2_norm_output', 0, 'mu+x0'):
        'upper_only: over-estimates by size / 2 (the vector length times the nominal mu, not the unit-L2 entries)',
    ('norm', 'delta', 'rms_norm_output', 0, '1'):
        ("upper_only: the saturated bound (the output's own scale): attained only by a change comparable "
         'to the input (a rotation by Theta(1))'),
    ('norm', 'delta', 'rms_norm_output', 0, 'dx0+sigma-x0'):
        ('upper_only: the relative change gain + dx - x is attained only by the tangential part of dx; a '
         "radial change dx = c x is removed by the norm (the backward's radial assumption)"),
    ('norm', 'delta', 'rms_norm_output', 0, 'dx0-x0'):
        ('upper_only: the relative change gain + dx - x is attained only by the tangential part of dx; a '
         "radial change dx = c x is removed by the norm (the backward's radial assumption)"),
    ('norm', 'delta', 'rms_norm_output', 0, 'sigma'):
        ("upper_only: the saturated bound (the output's own scale): attained only by a change comparable "
         'to the input (a rotation by Theta(1))'),
    # the init lower bounds need a pairwise uncorrelated cotangent, which the graph does not establish: attained only
    # under the stated share, read by the exact-in-exponent claim itself
    **{key: f'conditional: {key[2]} given {share}' for key, share in _NORM_BACKWARD.items()},
    # an l2 norm's floor-bound branch reads the vector length size / 2 (`defn.normalise.ROOT`)
    **{('norm', 'backward', 'l2_norm_output', 0, role): 'exact' for role in ('in0: g+sigma', 'in0: g')},
    # x: the normalised entries, x / sqrt(eps) on the floor-bound branch (role x0)
    **{('norm', 'param_activation', 'gain_param_gradient', 0, role):
       ('upper_only: the coherent term needs sum_c x_c not to cancel (an assumption: random-sign x over-'
        'estimates)') for role in ('1', 'x0')},
    **{('norm', 'param_activation', 'gain_param_gradient', 1, role): 'exact' for role in ('1', 'x0')},
    ('norm', 'param_activation', 'l2_norm_output', 0, '1'): 'exact',
    # ----- offset -----
    ('offset', 'forward', 'add_forward', 0, 'x0'): 'lower: offset_lower',
    ('offset', 'forward', 'add_forward', 1, '1'): 'lower: offset_lower',
    ('offset', 'delta', 'add_bound', 0, 'dx0'): 'exact',
    ('offset', 'backward', 'add_backward', 0, 'in0: g'): 'exact',
    # ----- reshape -----
    ('reshape', 'forward', 'reshape_forward', 0, 'x0'): 'exact',
    ('reshape', 'delta', 'reshape_forward', 0, 'dx0'): 'exact',
    ('reshape', 'backward', 'reshape_backward_scatter', 0, 'in0: g'): 'exact',
    ('reshape', 'forward', 'select_forward', 0, 'x0'): 'exact: given representative selection',
    ('reshape', 'delta', 'select_forward', 0, 'dx0'): 'exact: given representative selection',
    ('reshape', 'backward', 'select_backward_scatter', 0, 'in0: g'): 'exact',      # its premise: READINGS[SCATTER_KEY]
    # ----- position reduce -----
    ('position_reduce', 'forward', 'equicorrelated_sum', 0, 'factor+gain+x0'): 'exact',
    ('position_reduce', 'forward', 'equicorrelated_sum', 1, 'factor+gain+x0'): 'exact',
    ('position_reduce', 'delta', 'equicorrelated_sum', 0, 'dx0+factor+gain'):
        'upper_only: the coherent count rests on trained changes aligning across the reduced positions',
    ('position_reduce', 'delta', 'equicorrelated_sum', 1, 'dx0+factor+gain'):
        'upper_only: the coherent count rests on trained changes aligning across the reduced positions',
    ('position_reduce', 'backward', 'passthrough', 0, 'in0: factor+g'): 'exact',
    # ----- scan -----
    # a prefix sum over a fixed extent is a fixed map C (lower-triangular ones) with C^-1 = I - shift, so |C v| >=
    # |v| / 2 for any v: its output, change and (C^T) input gradient attain their inputs'. A prefix product's row 0 is
    # its input's row 0, but later rows shrink with shrinking factors (`PREFIX_PRODUCT_ROWS`) and can cancel
    ('scan', 'forward', 'passthrough', 0, 'sum: x0'): 'exact',
    ('scan', 'forward', 'passthrough', 0, 'prod: x0'):
        'upper_only: row q of a prefix product of factors of size N^e (e < 0) has size N^((q+1)e) '
        '(PREFIX_PRODUCT_ROWS)',
    ('scan', 'delta', 'passthrough', 0, 'sum: dx0'): 'exact',
    ('scan', 'delta', 'passthrough', 0, 'prod: dx0'):
        'upper_only: a row\'s change sums the factors\' changes times products of the others, which can cancel',
    ('scan', 'backward', 'passthrough', 0, 'sum: in0: g'): 'exact',
    ('scan', 'backward', 'passthrough', 0, 'prod: in0: g'):
        'upper_only: an entry gradient sums the later rows\' gradients times products of the other factors, which '
        'can cancel',
    # a sum along the positions is that prefix sum built as a chain (`defn.chain.prefix_sum`), with no variant
    ('scan', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('scan', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    ('scan', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    # ----- feature reduce -----
    # forward: a fixed sum of n coordinates; with their off-diagonal products summing to >= 0 (`sum_term_readings`)
    # E[S^2] >= n x^2 factor^2, attained via term 1 when both terms have size sqrt(n). Missing odd parity does not
    # prove a coherent mean;
    # init_parity reads shared sources coherent too (stated), including sharing along only some reduced axes
    ('feature_reduce', 'forward', 'equicorrelated_sum', 0, 'factor+gain+x0'):
        'upper_only: a coordinate mean of nonvanishing relative RMS is proved neither by a shared source nor by '
        'missing odd parity',
    ('feature_reduce', 'forward', 'equicorrelated_sum', 1, 'factor+gain+x0'): 'exact',
    ('feature_reduce', 'forward', 'equicorrelated_sum', 0, 'factor+gain+gain+x0'):     # coherent along some dims
        'upper_only: a coordinate mean of nonvanishing relative RMS is proved neither by a shared source nor by '
        'missing odd parity',
    ('feature_reduce', 'forward', 'equicorrelated_sum', 1, 'factor+gain+gain+x0'): 'exact',
    ('feature_reduce', 'delta', 'equicorrelated_sum', 0, 'dx0+factor+gain'):
        'upper_only: the coherent count n rests on trained changes aligning across the reduced coordinates',
    ('feature_reduce', 'backward', 'passthrough', 0, 'in0: factor+g'): 'exact',
    # ----- feature softmax -----
    ('feature_softmax', 'forward', 'block_softmax_weights', 0, '1'): 'lower: block_softmax_weights',
    ('feature_softmax', 'delta', 'block_softmax_derivative', 0, 'dx0'):
        ('upper_only: attained at constant logits for a change not concentrated on its mean, and for spread weights, '
         'but a sharp softmax gives dp -> 0 (and a change constant along the dim cancels)'),
    **{key: f'conditional: {key[2]} given {reading.name}' for key, reading in SPREAD_FEATURE_READINGS.items()},
    # ----- residual -----
    ('residual', 'forward', 'normalized_residual_forward', 0, '1'): 'lower: normalized_residual_forward_lower',
    ('residual', 'forward', 'residual_forward', 0, 'x0'): 'exact',
    ('residual', 'forward', 'equicorrelated_sum', 0, 'factor+gain+grown+x0'):
        ("upper_only: a pretrained step's accumulated update times the stream, summed over depth "
         '(the stated depth-coherence policy); '
         + GROWN_STEPS),
    ('residual', 'forward', 'equicorrelated_sum', 0, 'factor+gain+grown+x1'):
        ("upper_only: a pretrained step's accumulated update times the branch, summed over depth "
         '(the stated depth-coherence policy); '
         + GROWN_STEPS),
    ('residual', 'delta', 'equicorrelated_sum', 0, 'dx1+factor+gain'):
        "upper_only: coherent depth sum of the blocks' changes (the stated depth-coherence policy)",
    ('residual', 'delta', 'equicorrelated_sum', 0, 'dx1+factor+gain+sigma'):
        "upper_only: coherent depth sum of the blocks' changes (the stated depth-coherence policy)",
    ('residual', 'delta', 'equicorrelated_sum', 0, 'factor+gain+mu+x0'):
        ("upper_only: the residual factor multiplies the learned step's own update exactly; summed over depth: "
         'coherent depth sum (the stated depth-coherence policy); '
         + OWN_STEP),
    ('residual', 'delta', 'equicorrelated_sum', 0, 'factor+gain+mu+x1'):
        ("upper_only: the residual factor multiplies the learned step's own update exactly; summed over depth: "
         'coherent depth sum (the stated depth-coherence policy); '
         + OWN_STEP),
    ('residual', 'delta', 'equicorrelated_sum', 1, 'dx1+factor+gain'):
        ('upper_only: the CLT part of the depth sum is attained for orthogonal block changes '
         "(noncancel_sum), which holds for the 'prop' / 'local' channels at the first step but is not "
         'proved for later steps'),
    ('residual', 'delta', 'equicorrelated_sum', 1, 'dx1+factor+gain+sigma'):
        ('upper_only: the CLT part of the depth sum is attained for orthogonal block changes '
         "(noncancel_sum), which holds for the 'prop' / 'local' channels at the first step but is not "
         'proved for later steps'),
    ('residual', 'delta', 'forced_response_near_identity', 0, 'dx0'):
        'upper_only: the forced response through near-identity steps is bounded above (sqrt(2) exp(K)), not below',
    ('residual', 'delta', 'passthrough', 0, 'dx0'):
        ("upper_only: the stream's own change plus the blocks' changes: ties with the branch terms can "
         'cancel'),
    ('residual', 'backward', 'add_backward', 0, 'in0: g'): 'exact',
    ('residual', 'backward', 'normalized_residual_stream_backward', 0, 'in0: g'):
        ("upper_only: through the stream's RMS norm: an incoming gradient parallel to the pre-norm mix h is scaled "
         'by eps / r^3 (r^2 = ms(h) + eps), a zero stream gradient at eps = 0'),
    ('residual', 'backward', 'normalized_residual_backward', 0, 'in1: factor+g+sigma'):
        ("upper_only: through the stream's RMS norm (radial cancellation in training; at init the factor of"
         ' rms_norm_backward_lower_init, or radial_share_bound\'s where u is built from the output)'),
    ('residual', 'backward', 'residual_backward', 0, 'in1: factor+g'): 'exact',
    # the max of the gain gradient's coherent and noise terms: each needed
    **{('residual', 'param_activation', 'gain_param_gradient', 0, role):
       'upper_only: the coherent term needs sum_c x_c not to cancel (an assumption: random-sign x over-estimates)'
       for role in ('factor+x0', 'factor+x1')},
    **{('residual', 'param_activation', 'gain_param_gradient', 1, role): 'exact'
       for role in ('factor+x0', 'factor+x1')},
    # ----- rope -----
    ('rope', 'forward', 'rope_rotation', 0, 'x0'): 'exact',
    ('rope', 'delta', 'rope_rotation', 0, 'dx0'): 'exact',
    ('rope', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    # ----- scale -----
    ('scale', 'forward', 'gain_forward', 0, 'factor+x0'): 'exact',
    ('scale', 'delta', 'gain_forward', 0, 'dx0+factor'): 'exact',
    ('scale', 'backward', 'gain_backward', 0, 'in0: factor+g'): 'exact',
    # ----- softmax -----
    ('softmax', 'forward', 'softmax_uniform_init', 0, '1'): 'lower: softmax_spread_lower',
    ('softmax', 'delta', 'softmax_derivative', 0, 'dx0'):
        ('upper_only: attained at init (softmax_backward_lower_init) and for spread attention, but trained '
         'attention need not stay spread (it can concentrate after three SGD updates; unproved), giving dS -> 0 '
         '(and ds parallel to a constant shift cancels)'),
    **{key: f'conditional: {key[2]} given {reading.name}' for key, reading in SPREAD_ATTENTION_READINGS.items()},
    # ----- spatial pool -----
    ('spatial_pool', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('spatial_pool', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    ('spatial_pool', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    # ----- stream -----
    ('stream', 'forward', 'passthrough', 0, 'x0'): 'exact',
    ('stream', 'delta', 'passthrough', 0, 'dx0'): 'exact',
    ('stream', 'backward', 'passthrough', 0, 'in0: g'): 'exact',
    # ----- stream_map -----
    ('stream_map', 'forward', 'passthrough', 0, 'x1'): 'exact',
    ('stream_map', 'delta', 'passthrough', 0, 'dx0'):
        "upper_only: the stream's own change beside the map's: ties with it can cancel",
    ('stream_map', 'delta', 'passthrough', 0, 'dx1'): 'exact',
    ('stream_map', 'delta', 'equicorrelated_sum', 0, 'dx1+gain'):
        "upper_only: coherent depth sum of the maps' own changes (the stated depth-coherence policy)",
    ('stream_map', 'backward', 'passthrough', 0, 'in1: g'): 'exact',
    # ----- zero -----
    ('zero', 'forward', 'passthrough', 0, 'x0'):
        ("upper_only: the output is exactly zero, so the source's exponent is a finite upper bound that is never "
         "attained (exponents hold no additive zero)"),
    # ----- step ----- (a range bound, `Core/Step.lean`; attained only under small ball: `STEP_ATTAINMENT`)
    ('step', 'forward', 'passthrough', 0, 'x0'):
        "upper_only: rounding's value is x plus a bounded residual, which can cancel x where |x| is O(1)",
    ('step', 'forward', 'passthrough', 0, '1'):
        "upper_only: a piece's value bounds the output; the input can sit on a zero piece (an indicator's false side)",
    ('step', 'delta', 'passthrough', 0, 'dx0'):
        "upper_only: rounding's change is dx plus a residual change, which can cancel dx",
    ('step', 'delta', 'passthrough', 0, '1'):
        "upper_only: a change crosses a breakpoint only where the input sits within it (no input density law)",
}
# a score bias runs the bias's rules (`primitives.score_bias`): its terms attain alike
ATTAINS.update({("score_bias", *key[1:]): how for key, how in list(ATTAINS.items()) if key[0] == "bias"})

# a routed linear use's change terms sent to the other change channel (`defn.matrix.SPLIT_DELTA`): the same terms.
# A sign update's fluctuation goes to "local" on a member-private input (a grouped use's), else stays with the coherent
# parts in "shared"
_UPDATES = (("aligned_update_action", 0), ("equicorrelated_sum", 0), ("flat_update_action", 0),
            ("independent_update_action", 0), ("sign_update_coherence", 0))
LINEAR_EMITTED = {
    "emit shared: dx0+factor+gain+grown": _UPDATES + (("sign_update_coherence", 1),),
    "emit shared: dx0+factor+gain+sigma": (("propagation_split", 0),),
    "emit prop: dx0+factor+gain+sigma": (("linear_init_forward", 0), ("propagation_split", 0),
                                         ("propagation_split", 1)),
}
# a broadcast stack's shared emission (its stacked rows, `grouped.PROPAGATION_FAN_OUT`) returns both PROPAGATION_SPLIT terms
GROUPED_EMITTED = {**LINEAR_EMITTED, "emit local: dx0+factor+gain+grown": (("sign_update_coherence", 1),),
                   "emit local: factor+gain+mu+x0": (("sign_update_coherence", 1),),
                   "emit shared: dx0+factor+gain+sigma": (("propagation_split", 0), ("propagation_split", 1))}
ATTAINS.update({("linear", "delta", c, i, role): ATTAINS[("linear", "delta", c, i, role.split(": ", 1)[1])]
                for role, terms in LINEAR_EMITTED.items() for c, i in terms})


def _routed(base: str) -> str:
    """The grown map's term on the input change, routed to its own channel: its base row's status and reason."""
    if isinstance(base, Typed):
        return Typed(base.premise, _GROWN_ON_CHANGE + base.reason)
    return "upper_only: " + _GROWN_ON_CHANGE + base.removeprefix("upper_only: ")


ATTAINS.update({("linear", "delta", c, i, "emit prop_grown: dx0+factor+gain+grown"):
                _routed(ATTAINS[("linear", "delta", c, i, "dx0+factor+gain+grown")])
                for c, i in _UPDATES + (("equicorrelated_sum", 1), ("sign_update_coherence", 1))})

# typed row -> (its premise, its upper_only reason) (`type_upper_only`, filled by the registry)
TYPED: dict[tuple[str, str, str, int, str], tuple] = {}


def type_upper_only(entries: dict, claims: dict) -> dict:
    """Resolve in place each `Typed` row of ``entries`` (an ATTAINS dict) conditional on its premise; its source must be
    an EXACT or LOWER claim of ``claims`` (no premise attains an upper bound's reading). Returns each row's (premise,
    reason): READINGS charges the premise."""
    typed = {}
    for key, value in list(entries.items()):
        if not isinstance(value, Typed):
            continue
        if claims[key[2]].bounds is Bounds.UPPER:
            raise ValueError(f"{key}: a typed row of the upper bound {key[2]}")
        entries[key] = f"conditional: {key[2]} given {value.premise.name}"
        typed[key] = value.premise, value.reason
    return typed


# the lower bounds that pair phi(z) with phi(-z) (relu6: relu's half, on a Gaussian), so rest on a symmetric input;
# act_backward_lower pairs them for relu (P(z > 0) = 1/2) and silu only, its tanh / sigmoid clause holds for any law
_PAIRED = {claim.name for claim in (ACT_GELU_LOWER, ACT_GELU_TANH_LOWER, ACT_SILU_LOWER, ACT_RELU6_LOWER,
                                    ACT_HARDSWISH_LOWER, ACT_HARDSIGMOID_FORWARD, ACT_GELU_BACKWARD_LOWER)}
_PAIRED_FUNCTIONS = {ACT_BACKWARD_LOWER.name: ("relu", "silu")}


def _paired(key, how: str) -> bool:
    lower = how.removeprefix('lower: ')
    return (key[0] == 'act' and how.startswith('lower: ')
            and (lower in _PAIRED or key[4].split(':')[0] in _PAIRED_FUNCTIONS.get(lower, ())))


def tie_readings(entries: dict) -> dict:
    """The READINGS of ``entries``' tie rows (`TIES_CONDITIONAL`): attained under `NONCANCELLING_CHANGE_TERMS`."""
    return {key: NONCANCELLING_CHANGE_TERMS for key, how in entries.items() if how == TIES_CONDITIONAL}


# key -> the premises its attained entry rests on (one or more `Stated`)
READINGS = {key: (reading,) for key, reading in {
    ('residual', 'forward', 'normalized_residual_forward', 0, '1'): INIT_STREAM_BRANCH_ORTHOGONALITY,
    **{key: SYMMETRIC_ACT_INPUT for key, how in ATTAINS.items() if _paired(key, how)}, **tie_readings(ATTAINS),
    **ALIGNED_MEAN_READINGS, **SCORE_SCALE_READINGS, **SPREAD_FEATURE_READINGS, **SPREAD_ATTENTION_READINGS,
    **OFFSET_FORWARD_READINGS, SCATTER_KEY: REPEATED_SELECTION}.items()} | OWN_UPDATE_READINGS


# premises the core requires on a row (`attainment._rests`) beyond its `given` and READINGS, stated by their own
# rules: a shared gain's update can sit where its entries are small (`PRODUCT_CHANGE_MOMENTS`), a sampled share needs
# its remainder past the sample, and a floor is compared per row, not at the mean moment (`floor_attained`)
_FLOOR_GRADIENT = floor_attained("gradient", "")
ROW_RESTS = {**{key: (PRODUCT_CHANGE_MOMENTS.name, floor_attained("output", "").remainder.name)
                for key in NORM_OWN_UPDATE},
             **{key: (*((BOUNDED_RADIAL_SHARE.remainder.name,) if share == BOUNDED_RADIAL_SHARE.name else ()),
                      _FLOOR_GRADIENT.name, _FLOOR_GRADIENT.remainder.name)
                for key, share in _NORM_BACKWARD.items()}}


def activation_lower_bounds(claims):
    """The activation pullback passes g. Its own lower credit supplies every condition of that reading."""
    from ..activations import ACTIVATIONS
    for fn, activation in ACTIVATIONS.items():
        claim = claims[(activation.backward_claim or "ACT_BACKWARD").lower()]
        if lower := claim.lower:
            for index, term in enumerate(claim.terms):
                key = ("act", "backward", claim.name, index, f"{fn}: in0: {render_role(sorted(term))}")
                ATTAINS[key] = f"conditional: {claim.name} given {'; '.join(lower.conditions)}"
                for premise in lower.premises:
                    add_readings({key: premise})


def add_readings(extra: dict) -> None:
    """Add the readings of ``extra`` (key -> `Stated`) to READINGS, beside any a key already holds."""
    for key, reading in extra.items():
        if reading not in READINGS.get(key, ()):
            READINGS[key] = (*READINGS.get(key, ()), reading)


def _resting(premise, direction: str) -> dict:
    """The attained act ``direction`` entries whose lower-bound claim rests on ``premise`` (read once every area's
    claims and `ATTAINS_ENTRIES` are in)."""
    from . import CLAIMS
    resting = {name for name, claim in CLAIMS.items() if premise in claim.rests}
    return {key: premise for key, how in ATTAINS.items()
            if key[:2] == ('act', direction) and how.removeprefix('lower: ') in resting}


def gradient_readings() -> dict:
    """The attained act backward entries that rest on the gradient independence."""
    return _resting(ACT_GRADIENT_INDEPENDENCE, 'backward')


def sum_term_readings() -> dict:
    """The attained rows of `equicorrelated_sum`'s CLT term (read once every area's `ATTAINS_ENTRIES` are in): attained
    only where the summed terms are not anticorrelated."""
    clt = EQUICORRELATED_SUM.terms.index((("size", F(1, 2)),))
    return {key: NONCANCELLING_SUM_TERMS for key in ATTAINS
            if key[2:4] == (EQUICORRELATED_SUM.name, clt) and attains(*key)[0] != "upper_only"}


def gaussian_readings() -> dict:
    """The attained act forward entries proved on a Gaussian input only."""
    return _resting(GAUSSIAN_ACT_INPUT, 'forward')


# the pairings proved for every symmetric law: their reading is discharged at a use whose input is odd under a certified
# flip (`attainment.InitStructure.charged`, `measurable.symmetric_input`); relu6's forward (E z^4 = 3 v^2) and the
# backward pairings (relu's P(z > 0) = 1/2: no atom at 0) are proved for gaussianReal 0 v only, so stay stated
_GAUSSIAN_ONLY = frozenset(f'lower: {claim.name}' for claim in (ACT_RELU6_LOWER, ACT_BACKWARD_LOWER,
                                                                ACT_GELU_BACKWARD_LOWER))
SYMMETRIC_READS = frozenset(key for key, readings in READINGS.items() if SYMMETRIC_ACT_INPUT in readings
                            and ATTAINS[key] not in _GAUSSIAN_ONLY)

# conditional: "<lower-bound claim> given <stated premises, joined by '; '>", attained only under that premise (unchecked)
ATTAIN_KINDS = ("exact", "lower", "conditional", "upper_only")


def attains(kind: str, direction: str, source: str, term: int, role: str) -> tuple[str, str]:
    """(how, detail): how in ATTAIN_KINDS; detail = the lower-bound claim's name or the reason (for exact: empty, or
    "given <the entry's primitive's stated assumptions, joined by '; '>")."""
    value = ATTAINS[(kind, direction, source, term, role)]
    how, _, detail = value.partition(":")
    return how.strip(), detail.strip()


def attains_counts() -> dict[str, int]:
    counts = {k: 0 for k in ATTAIN_KINDS}
    for key in ATTAINS:
        counts[attains(*key)[0]] += 1
    return counts


def render_role(parts):
    return "".join(f"+{name}" if p == 1 else f"-{name}" if p == -1 else f"{'+' if p >= 0 else ''}{p}*{name}"
                   for name, p in parts).lstrip("+") or "1"


def parameterized_readings(primitives):
    """Serialize exact formal claim terms at their actual rule-language uses and result slots."""
    from .. import claims, rulelang
    for kind, primitive in primitives.items():
        for direction, roots in primitive.rule_set.roots():
            for i, root in enumerate(roots):
                slot = f"in{i}: " if direction == "backward" else ""
                pending, seen = [root], set()
                while pending:
                    node = pending.pop()
                    if id(node) in seen:
                        continue
                    seen.add(id(node))
                    pending.extend(rulelang.children(node))
                    if not isinstance(node, rulelang.Claim):
                        continue
                    claim = getattr(claims, node.name)
                    if not claim.parameterized or claim.bounds is not Bounds.EXACT:
                        continue
                    given = "; ".join(p.name for p in claim.rests)
                    args = dict(node.args)
                    for index, term in enumerate(claim.terms):
                        if all(name in args for name, _ in term):
                            role = slot + render_role(sorted(term))
                            yield (kind, direction, claim.name, index, role), "exact: given " + given


# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
