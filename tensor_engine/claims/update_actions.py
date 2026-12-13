"""Update and grown-part actions of each update structure (sign / Adam, flat / Muon, SGD) derived from the executed
optimizers' claims, without independence between the step and the layer's input or changes.

Lean: statements generated into `formal/TensorEngine/Generated/UpdateActions.lean`; proofs in
`formal/TensorEngine/Proofs/UpdateActions.lean` (lemmas under `formal/TensorEngine/Proofs/UpdateActions/`:
`Core` (operator-norm bounds), `NewtonSchulz` (Muon's output has operator norm <= 1.21 for every input),
`StepBound` (`step_bound`: the Cauchy-Schwarz constant of a filter over a second moment), `Actions` (the `actions` field of `LinLayer.Claims` from operator-norm bounds), `Entries`, `Adam`, `Muon`, `Sgd`,
`SignCoherence`, `Statements` (the layer-level statements, as named Props)).
Formalization round 4.

The rule-level verification (docs/formalization.md "Rule-level verification") discharges a linear layer's per-op
hypotheses from proven claims except the `actions` field of `LinLayer.Claims` (Proofs/RuleCheck/LinkNode.lean): the
step dW acting on the layer's input X and on the shared change, and the grown part G (the sum of the past steps)
acting on each channel's change, each at most Ka times its model value Gq kf^2 qmu EQ(input) (resp. qG), with Gq ~ the
engine's update gains `rules.update_gains` for the update structure and qmu / qG the step's / grown part's entry
scales. The claims below produce that field (`Rules.Actions.ActionsField`, defeq to it) from the executed optimizers:
for every draw, whatever the dependence between the step, the input and the changes (the worst case), plus the
sign structure's diluted gain from a stated coherence hypothesis.

No rule computes from these claims (terms = ()): they validate the engine's `update_gains` readings.
"""
from __future__ import annotations

from fractions import Fraction as F

from .core import ADAM_BETAS, ADAM_UNIFORM_BETAS, BetaRange, BetaUniformStep, Bounds, PROBABILITY, Claim, claim_exports

AREA = "UpdateActions"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.HasLaw",
                                 "TensorEngine.Proofs.UpdateActions.AdamClock",
                                 "TensorEngine.Proofs.UpdateActions.Statements")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.Actions.nsIter_opBound", "Rules.Actions.exists_orth_diag", "Rules.Actions.actions_of_opBound",
    "Rules.Actions.actions_of_frobenius", "Rules.Actions.actions_of_directions", "Rules.Actions.actions_of_adam",
    "Rules.Actions.actions_of_lion", "Rules.Actions.actions_of_muon", "Rules.Actions.actions_of_sgd",
    "Rules.Actions.actions_of_sign_coherent", "Rules.Actions.EQ_linRV_coherent_le",
    "Rules.Actions.upperSum_sq_aligned", "Rules.Actions.upperSum_sq_sign", "Rules.Actions.upperSum_sq_signGain",
    "Rules.Actions.upperSum_flat", "Rules.Actions.upper_flatEntry", "Rules.Actions.actions_field",
    "Rules.Actions.Witness.actions_of_adam_witness", "Rules.Actions.Witness.actions_of_muon_witness",
    "Rules.Actions.Witness.actions_of_muon_exact_witness",
    "Rules.Actions.actions_of_adam_cs", "Rules.Actions.actions_of_adam_const", "Rules.Actions.adamCS_self",
    "Rules.Actions.abs_adamDir_le_one_of_eq", "Rules.Actions.sign_gaussian_row_action",
)

_LAYER = (
    "Layer (`Rules.LinLayer`, as in `LinLayer.Claims`): kf the multiplier, W0 the init part, G the grown part (the sum of "
    "the past steps), dW the current step, X the layer's input and DX c the changes of the input in the four channels "
    "(shared, local, prop, prop_grown), all random vectors on a probability space per width N; the executed linear map "
    "`Ops.linear` (`Rules.linRV`); the quantity of a tensor is E ms(.) (`Rules.EQ`). `Rules.Actions.LayerCtx`: m, n > 0, "
    "entries of X and of every DX c in L^2, entries of W0 in L^2 with each row independent of each change (used only for "
    "the integrability of the init part's action on a change), entries of dW and G measurable. "
    "`Rules.Actions.ActionsField L A r X DX mu gr gs` is the `actions` field of `LinLayer.Claims`: for some qmu ~ mu "
    "(`Upper`: qmu <= C N^(2 val mu) along the ray), qG ~ gr, Gq ~ gs (`UpperSum`: Gq <= C Sum_t N^(2 val t)) and Ka >= 1, "
    "E ms(kf dW X) <= Ka Gq kf^2 qmu E ms(X), E ms(kf dW DX0) <= Ka Gq kf^2 qG E ms(DX0) and "
    "E ms(kf G DX_c) <= Ka Gq kf^2 qG E ms(DX_c) for every c and N >= 1, the mean squares of these actions and of W0 DX_c "
    "integrable, qmu, qG, Gq >= 0. ")

_STEPS = (
    "The step at count t >= 1 is dW = -eta_t u_t and the grown part is the sum of the earlier steps G = "
    "-Sum_{1 <= s < t} eta_s u_s (the executed trajectory with a per-step learning-rate schedule, |eta_s| <= ηm), "
    "u_s the optimizer's unit-lr direction at count s. NOT covered: weight decay, sphere retraction or normalised "
    "steps, and per-group lr rescaling beyond eta_s (the trajectory is exactly W0 + Sum of the -eta_s u_s); t, the "
    "betas, the Newton-Schulz step count and the momentum are fixed constants (not functions of N), so duration-scaled "
    "betas (1 - beta ~ B/D) are not covered. ")

BOUNDED_MATRIX_ACTION = Claim(
    name="bounded_matrix_action",
    bounds=Bounds.UPPER,
    used_by=("every actions lemma below (`Rules.Actions.actions_of_opBound`): the deterministic content of the update "
             "structures' actions; the optimizers differ only in which bound they supply"),
    statement=("Deterministic, every matrix W : m x n and vector u, no independence or distribution: (a) "
               "Sum_i (Sum_j W_ij u_j)^2 <= ||W||_F^2 ||u||^2 (Cauchy-Schwarz); (b) if every entry has W_ij^2 <= q this "
               "is <= m n q ||u||^2 (the worst case: every entry aligned with the input, so ms(k W u) <= k^2 q n^2 "
               "ms(u): the engine's 'aligned' gain n^2 with entry scale q); (c) a bound s2 on the squared operator norm "
               "(Sum_i (Sum_j W_ij u_j)^2 <= s2 ||u||^2 for every u) gives, for m, n > 0, ms(k W u) <= k^2 s2 (n/m) "
               "ms(u) through the executed linear map `Ops.linear` (`Ops.meanSquare`); (d) T matrices with bounds s2_t "
               "have a sum with bound T Sum_t s2_t. Not covered: the bound is a worst case; a typical (independent, "
               "random) matrix acts more weakly (`updateAction_independent` in Proofs/RuleCheck/LinkActions.lean)."),
    terms=(),
    lean_identity="""
(∀ (m n : ℕ) (W : Fin m → Fin n → ℝ) (u : Fin n → ℝ),
  ∑ i, (∑ j, W i j * u j) ^ 2 ≤ (∑ i, ∑ j, W i j ^ 2) * ∑ j, u j ^ 2) ∧
(∀ (m n : ℕ) (q : ℝ) (W : Fin m → Fin n → ℝ), (∀ i j, W i j ^ 2 ≤ q) → ∀ u : Fin n → ℝ,
  ∑ i, (∑ j, W i j * u j) ^ 2 ≤ (m * n * q) * ∑ j, u j ^ 2) ∧
(∀ (m n : ℕ) (k s2 : ℝ) (W : Fin m → Fin n → ℝ), 0 < m → 0 < n →
  (∀ u : Fin n → ℝ, ∑ i, (∑ j, W i j * u j) ^ 2 ≤ s2 * ∑ j, u j ^ 2) →
  ∀ u : Fin n → ℝ, Ops.meanSquare m (Ops.linear k W u) ≤ k ^ 2 * (s2 * ((n : ℝ) / m)) * Ops.meanSquare n u) ∧
(∀ (m n T : ℕ) (W : Fin T → Fin m → Fin n → ℝ) (s2 : Fin T → ℝ),
  (∀ t (u : Fin n → ℝ), ∑ i, (∑ j, W t i j * u j) ^ 2 ≤ s2 t * ∑ j, u j ^ 2) →
  ∀ u : Fin n → ℝ, ∑ i, (∑ j, (∑ t, W t i j) * u j) ^ 2 ≤ ((T : ℝ) * ∑ t, s2 t) * ∑ j, u j ^ 2)
""",
)

MUON_OPERATOR_NORM = Claim(
    name="muon_operator_norm",
    bounds=Bounds.UPPER,
    used_by=("`muon_actions` (the flat structure's action, calculus.Orthogonal / rules.update_gains 'flat'); "
             "`newton_schulz_band` (the lower band, which needs an SVD of the input and its smallest normalised "
             "singular value) is complemented by this upper bound for every input"),
    statement=("The executed Muon direction `Ops.orthogonalise steps eps g` (= torch_optim.orthogonalise: x = g / "
               "(||g||_F + eps), transposed if rows > cols, `steps` Newton-Schulz steps x <- a x + (b x x^T + (c x x^T)"
               "(x x^T)) x with (a, b, c) = (3.4445, -4.7750, 2.0315)) has operator norm at most 121/100 for EVERY matrix "
               "g (any shape and entries, including the zero matrix, where torch gives nan for eps = 0 (0/0) and Lean 0 "
               "(x/0 = 0), both within the bound; any number of steps; eps >= 0): Sum_i (Sum_j O_ij "
               "u_j)^2 <= (121/100)^2 Sum_j u_j^2 for every u. No SVD of g is assumed: the Gram matrix X^T X of the "
               "normalised input (Frobenius norm <= 1) is diagonalised by Mathlib's spectral theorem, one step maps a Gram "
               "matrix V diag(d) V^T to V diag(d (a + b d + c d^2)^2) V^T (and the step commutes with transposition, so "
               "the transposed case is the same iterate), and the scalar orbit bound p^k(s) <= 121/100 on [0, 1] "
               "(p(t) = a t + b t^3 + c t^5, the upper half of `spectral_entry_scale`'s orbit bounds) bounds every "
               "eigenvalue d_j = s_j^2. An upper bound only: it does not say the singular values are near 1 (small ones "
               "come out as Theta(s) times a step-count constant, see `spectral_entry_scale`, `newton_schulz_band`). Exact "
               "real arithmetic: the float execution matches it to rounding only (tests/test_lean_differential_updates.py)."),
    terms=(),
    lean_identity="""
∀ (m n steps : ℕ) (eps : ℝ), 0 ≤ eps → ∀ (g : Fin m → Fin n → ℝ) (u : Fin n → ℝ),
  ∑ i, (∑ j, Ops.orthogonalise steps eps g i j * u j) ^ 2 ≤ (121 / 100) ^ 2 * ∑ j, u j ^ 2
""",
)

ADAM_DIRECTION_BOUND = Claim(
    name="adam_direction_bound",
    used_by=("`adam_actions`, `lion_actions`, `sgd_actions` (the optimizers' executed step directions as functions of "
             "an entry's gradient sequence); `adam_clock_bound` sharpens (b) to the exact clock-uniform constants; "
             "the beta domain (a) of every step whose slots run Adam's moments (`Elementwise`, `Kronecker`, "
             "`Rotated` also_reads): the engine reads its entry O(1) at every step of the run"),
    statement=("The executed directions of one matrix entry as functions of its gradient sequence g_0, g_1, ... "
               "(Lean `Rules.Actions.mom1`, `mom2`, `adamDir`, `lionDir`, `sgdBuf`, the recursions of "
               "`calculus.Elementwise.execute`, `_lion` and the SGD momentum buffer, zero-initialised): (a) 0 <= b1, b1^2 < b2 < 1 (or b1 = b2 = 0, where the step is g / (|g| + eps) <= 1 = the bound), "
               "eps >= 0: Adam's step (m_t / (1 - b1^t)) / (sqrt(v_t / (1 - b2^t)) + eps) has |step| <= (1 - b1) / ((1 - "
               "b1/sqrt(b2)) sqrt(1 - b2)) at EVERY step count t and for every gradient sequence (claims.ADAM_STEP_BOUND, "
               "the t = n + 1 bound and its uniform form); (b) a sharper bound at a fixed count t >= 1 (0 <= b1 < 1, "
               "0 <= b2 < 1, b2 > 0 unless b1 = 0, eps >= 0, no other relation between the betas): |step| <= S_t = sqrt(Sum_k w_k^2 / u_k) with w_k, "
               "u_k the weights of the bias-corrected first and second moments (Cauchy-Schwarz: m^ = Sum w_k g_k, v^ = "
               "Sum u_k g_k^2); (c) with b1 = b2 the step is at most 1 (S_t = 1: the weights coincide); (d) Lion's step "
               "sign(b1 m + (1 - b1) g) has |step| <= 1 (claims.SIGN_STEP); (e) the SGD momentum buffer is Sum_{k<s} "
               "b^(s-1-k) g_k (claims.SGD_MOMENTUM; not bounded without a bound on the gradients). Engine finding: the "
               "explicit constant of (a) uses the l1 sum Sum (b1/sqrt b2)^k where Cauchy-Schwarz gives the l2 sum Sum "
               "(b1^2/b2)^k, so when the duration rules move 1 - b1 and 1 - b2 together to 0 (1 - beta ~ B/D) it grows "
               "like (1 - beta)^(-1/2) (2/sqrt(1 - beta) at b1 = b2). With b1 = b2 the supremum of the step is 1 "
               "(c); for b1 != b2 S_t is exact and its t- and clock-uniform suprema are `adam_clock_bound`'s. The "
               "exponent-0 reading of claims.ADAM_STEP_BOUND holds; its constant is not duration-independent. Lean "
               "reads x/0 as 0 (torch: nan) so the bounds hold also at zero gradients."),
    terms=(),
    betas=ADAM_UNIFORM_BETAS,
    lean_identity=f"""
(∀ (b1 b2 ε : ℝ), {ADAM_BETAS} → {BetaUniformStep().lean()} → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ),
  |Rules.Actions.adamDir b1 b2 ε g t| ≤ Rules.Actions.adamBound b1 b2) ∧
(∀ (b1 b2 ε : ℝ), {ADAM_BETAS} → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ), 1 ≤ t →
  |Rules.Actions.adamDir b1 b2 ε g t| ≤ Rules.Actions.adamCS b1 b2 t) ∧
(∀ (b ε : ℝ), 0 ≤ b → b < 1 → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ), 1 ≤ t → |Rules.Actions.adamDir b b ε g t| ≤ 1) ∧
(∀ (b1 b2 : ℝ) (g : ℕ → ℝ) (s : ℕ), |Rules.Actions.lionDir b1 b2 g s| ≤ 1) ∧
(∀ (b : ℝ) (g : ℕ → ℝ) (s : ℕ), Rules.Actions.sgdBuf b g s = ∑ k ∈ Finset.range s, b ^ (s - 1 - k) * g k)
""",
)

ADAM_CLOCK_BOUND = Claim(
    name="adam_clock_bound",
    discharges=("moving-beta step bound",),
    used_by=("`sde.schedule`: decides `moving-beta step bound` at the use for Adam's step when both betas run on one clock from "
             "base betas 0 <= b1 < b2 < 1 and base eps > 0 (part (e); at eps = 0 a zero state and gradient make the "
             "executed step 0/0 = nan, Lean's adamDir 0); `MOVING_BETA_STEP_BOUND`'s statement (the rest)"),
    statement=("Adam's step with per-step betas a_i, b_i, one entry, every gradient sequence, eps >= 0, count t >= 1 (pro "
               "answer P45, reconciled). Lean `Rules.Actions.adamDir` is the executable `Ops.adamUpdate` "
               "(differentially checked against `calculus.Elementwise.execute`); `adamDirS`, each moment corrected by "
               "1 minus the product of its betas (`calculus._bias_correction`), is `adamDir` at constant betas and "
               "with per-step betas a mirror of `Elementwise.execute` checked only in Python "
               "(tests/test_adam_clock_bound.py). (a) If every step has 0 <= a_i < 1, 0 < b_i < 1 and (1 - a_i)^2 <= "
               "C (1 - b_i)(1 - a_i^2/b_i), then |step| <= sqrt C. (b) At fixed betas S_t (`adam_direction_bound` "
               "(b)) is attained at eps = 0 by g_k = w_k/u_k and approached for eps > 0; S_t^2 = (1 - a)^2 (1 - b^t)/"
               "((1 - a^t)^2 (1 - b)) Sum_{j<t} (a^2/b)^j. (c) a^2 < b: |step| <= sqrt K, K = (1 - a)^2 b/((1 - b)(b "
               "- a^2)), sharp; b <= a^2: unbounded. (d) On clocks a = 1 - h, b = 1 - kappa h, K = (1 - kappa h)/"
               "(kappa (2 - kappa - h)); the box kappa in [k-, k+], h in (0, h0], k+ h0 < 1, h0 < 2 - k+ keeps |step| "
               "<= sqrt max(K(k-, h0), K(k+, h0)). (e) One clock, 0 < kappa <= 1: |step| <= kappa^(-1/2) for every "
               "schedule of h with 0 < h_i <= 1, kappa h_i < 1 (kappa fixed: a warmup moving b2 alone is outside it). "
               "(f) Refutations: the box as first posed (k+ < 2, k+ h0 < 1, h0 <= 1) contains the unbounded pair "
               "(1/2, 1/4); a monotone warmup b2: 1/2 for L steps, then 0.999, at b1 = 0.9 exceeds every M before its "
               "switch. Not covered: kappa in (1, 2) toward larger h, stochastic gradients, bounded horizons."),
    terms=(),
    lean_identity="""
(∀ (b1 b2 ε : ℝ) (g : ℕ → ℝ) (t : ℕ), Rules.Actions.adamDir b1 b2 ε g t = Ops.adamUpdate b1 b2 ε (fun k => g (k - 1)) t) ∧
(∀ (a b ε : ℝ) (g : ℕ → ℝ) (t : ℕ),
  Rules.Actions.adamDirS (fun _ => a) (fun _ => b) ε g t = Rules.Actions.adamDir a b ε g t) ∧
(∀ (a b : ℕ → ℝ) (C ε : ℝ), 0 ≤ C → 0 ≤ ε → ∀ t : ℕ, 1 ≤ t → (∀ i < t, 0 ≤ a i) → (∀ i < t, a i < 1) →
  (∀ i < t, 0 < b i) → (∀ i < t, b i < 1) → (∀ i < t, (1 - a i) ^ 2 ≤ C * ((1 - b i) * (1 - a i ^ 2 / b i))) →
  ∀ g : ℕ → ℝ, |Rules.Actions.adamDirS a b ε g t| ≤ Real.sqrt C) ∧
(∀ (a b ε lam : ℝ), 0 < b → b < 1 → 0 ≤ lam → ∀ t : ℕ, 1 ≤ t →
  Rules.Actions.adamDir a b ε (fun k => lam * (Rules.Actions.adamW a t k / Rules.Actions.adamW b t k)) t
    = lam * Rules.Actions.adamCS a b t ^ 2 / (lam * Rules.Actions.adamCS a b t + ε)) ∧
(∀ (a b ε : ℝ), 0 < b → b < 1 → 0 ≤ ε → ∀ t : ℕ, 1 ≤ t → ∀ δ : ℝ, 0 < δ →
  ∃ g : ℕ → ℝ, Rules.Actions.adamCS a b t - δ < |Rules.Actions.adamDir a b ε g t|) ∧
(∀ (a b : ℝ), 0 ≤ a → a < 1 → 0 < b → b < 1 → ∀ t : ℕ, 1 ≤ t →
  Rules.Actions.adamCS a b t ^ 2 = (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) *
    ∑ j ∈ Finset.range t, (a ^ 2 / b) ^ j) ∧
(∀ (a b ε : ℝ), 0 ≤ a → a ^ 2 < b → b < 1 → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ), 1 ≤ t →
  |Rules.Actions.adamDir a b ε g t| ≤ Real.sqrt (Rules.Actions.adamK a b)) ∧
(∀ (a b : ℝ), 0 ≤ a → a ^ 2 < b → b < 1 →
  Filter.Tendsto (fun t => Rules.Actions.adamCS a b t ^ 2) Filter.atTop (nhds (Rules.Actions.adamK a b))) ∧
(∀ (a b : ℝ), 0 ≤ a → a < 1 → 0 < b → b < 1 → b ≤ a ^ 2 → ∀ M : ℝ,
  ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.adamDir a b 0 g t|) ∧
(∀ (κ h : ℝ), h ≠ 0 → κ ≠ 0 → Rules.Actions.adamK (1 - h) (1 - κ * h) = Rules.Actions.clockK κ h) ∧
(∀ (κm κp h0 ε : ℝ), 0 < κm → κm ≤ κp → h0 ≤ 1 → κp * h0 < 1 → h0 < 2 - κp → 0 ≤ ε →
  ∀ (h κ : ℕ → ℝ) (t : ℕ), 1 ≤ t → (∀ i < t, 0 < h i ∧ h i ≤ h0) → (∀ i < t, κm ≤ κ i ∧ κ i ≤ κp) →
  ∀ g : ℕ → ℝ, |Rules.Actions.adamDirS (fun i => 1 - h i) (fun i => 1 - κ i * h i) ε g t|
    ≤ Real.sqrt (max (Rules.Actions.clockK κm h0) (Rules.Actions.clockK κp h0))) ∧
(∀ (κ ε : ℝ), 0 < κ → κ ≤ 1 → 0 ≤ ε → ∀ (h : ℕ → ℝ) (t : ℕ), 1 ≤ t → (∀ i < t, 0 < h i) →
  (∀ i < t, h i ≤ 1) → (∀ i < t, κ * h i < 1) → ∀ g : ℕ → ℝ,
  |Rules.Actions.adamDirS (fun i => 1 - h i) (fun i => 1 - κ * h i) ε g t| ≤ (Real.sqrt κ)⁻¹) ∧
(∃ κ h₀ : ℝ, 0 < κ ∧ κ < 2 ∧ 0 < h₀ ∧ h₀ ≤ 1 ∧ κ * h₀ < 1 ∧
  ∀ M : ℝ, ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.adamDir (1 - h₀) (1 - κ * h₀) 0 g t|) ∧
(∀ M : ℝ, ∃ (L t : ℕ) (g : ℕ → ℝ), 1 ≤ t ∧ t ≤ L ∧ Monotone (fun i : ℕ => if i < L then (1 / 2 : ℝ) else 999 / 1000) ∧
  M < |Rules.Actions.adamDirS (fun _ => 9 / 10) (fun i => if i < L then 1 / 2 else 999 / 1000) 0 g t|)
""",
)

ADAM_HORIZON_BOUND = Claim(
    name="adam_horizon_bound",
    discharges=("moving-beta step bound",),
    used_by=("`sde.schedule`: decides `moving-beta step bound` at the use for Adam's step when both betas run on the "
             "run's own step clock (1 - beta ~ B/D) from base betas in [1/2, 1) and base eps > 0, where "
             "`adam_clock_bound` (e) does not apply (b1 > b2), and b1^2 < b2: at b2 <= b1^2 the worst case itself "
             "grows like e^((c2 - 2 c1)/2) and `check_betas` refuses the group"),
    statement=("Adam's executed step (`Ops.adamUpdate`, Lean `Rules.Actions.adamDir`) at betas 1 - c1 h, 1 - c2 h "
               "constant over the run, one entry, every gradient sequence, eps >= 0, with c1, c2 > 0, c1 h <= 1/2, "
               "c2 h <= 1/2 and count t >= 1 inside the horizon t h <= 1: the finite-horizon envelope (10), (11) "
               "that the P59 prompt takes as given (from P45, P47) and its answer uses as (24) in its upper bracket "
               "(50), proved here, the first moment's weight bound sharpened from (11)'s e^(2 c1)/t. (a) The bias-corrected weights: the first "
               "moment's are at most (1 + c1)/t, the second moment's at least e^(-2 c2)/t. (b) |step| <= (1 + c1) "
               "e^(c2), with no relation between the betas (b1^2 >= b2 included). (c) The horizon is needed: at "
               "c1 = 1, c2 = 2 and every h <= 1/4 the step exceeds every M >= 2 e^2 at every eps >= 0, only at "
               "counts with t h > 1. The constant is fixed along the clock but exponential in c2 = (1 - b2) x steps, "
               "and at b2 <= b1^2 the worst case itself grows like e^((c2 - 2 c1)/2) (numerically about 1e174 at betas 0.999, "
               "0.99 over 1e5 steps): a size-uniform bound, possibly an astronomical one. Not covered: (50)'s expectation form E u^2 <= C_univ R (its martingale inputs P47 "
               "(12), (13) are not formalised), betas below 1/2, betas changing within a run, a fixed b1."),
    terms=(),
    lean_identity="""
(∀ (x c : ℝ), 0 < x → x ≤ 1 / 2 → ∀ t : ℕ, 1 ≤ t → (t : ℝ) * x ≤ c → ∀ k : ℕ,
  Rules.Actions.adamW (1 - x) t k ≤ (1 + c) / t ∧ Real.exp (-(2 * c)) / t ≤ Rules.Actions.adamW (1 - x) t k) ∧
(∀ (c1 c2 h ε : ℝ), 0 < c1 → 0 < c2 → 0 < h → c1 * h ≤ 1 / 2 → c2 * h ≤ 1 / 2 → 0 ≤ ε →
  ∀ (g : ℕ → ℝ) (t : ℕ), 1 ≤ t → (t : ℝ) * h ≤ 1 →
  |Ops.adamUpdate (1 - c1 * h) (1 - c2 * h) ε (fun k => g (k - 1)) t| ≤ (1 + c1) * Real.exp c2) ∧
(∀ (h ε M : ℝ), 0 < h → h ≤ 1 / 4 → 0 ≤ ε → 2 * Real.exp 2 ≤ M →
  ∃ (t : ℕ) (g : ℕ → ℝ), 1 < (t : ℝ) * h ∧ M < |Ops.adamUpdate (1 - 1 * h) (1 - 2 * h) ε (fun k => g (k - 1)) t|)
""",
)

ADEMAMIX_SLOW_MOMENT = Claim(
    name="ademamix_slow_moment",
    used_by=("`ADEMAMIX_SLOW_BOUND`'s statement (`filter_transforms.AdEMAMix` at alpha > 0, its degree-0 entries): "
             "(a)-(c) bound the unmultiplied slow term `slowDir`, (d) the step at a given alpha), and "
             "`AdEMAMix.also_reads` (its beta2 domain)"),
    statement=("AdEMAMix's step past its warmup, (m_hat_1 + alpha m_2)/(sqrt(v_hat) + eps) with the uncorrected slow "
               "EMA m_2 of beta3 = c, one entry normalised by its own second moment (the per-entry estimator, not the "
               "factored or block ones), 0 < beta2 < 1, every gradient sequence, eps >= 0, t >= 1 (pro answer P45, "
               "reconciled). Lean `Rules.Actions.ademamixDir` and its slow term `slowDir` mirror `AdEMAMix.execute` for "
               "eps > 0, checked only in Python (tests/test_adam_clock_bound.py); at eps = 0 the Lean division is "
               "total (x / 0 = 0) and the executed step is 0 / 0 = nan at a zero state, so the eps = 0 statements "
               "(the attained constants, the unbounded cases) are Lean's and the executed ones need eps > 0. (a) The step is Adam's plus alpha times the "
               "slow term, (1 - c^t) times Adam's step at (c, b); its exact constant S3_t = (1 - c^t) S_t(c, b) is "
               "attained at eps = 0. (b) On 1 - beta3 = h/mu, 1 - beta2 = kappa h (0 < h <= mu, kappa h < 1): mu "
               "kappa < 2 with h < mu (2 - mu kappa) bounds the slow term by sqrt((1 - kappa h)/(kappa (mu (2 - mu "
               "kappa) - h))); mu kappa >= 2 leaves it unbounded. (c) A history whose latest gradient is the largest "
               "keeps it at most (1 - b)^(-1/2). (d) a^2 < b, c^2 < b: |step| <= sqrt K(a, b) + alpha sqrt K(c, b); at "
               "the paper's defaults (0.9, 0.999, 0.9999, alpha = 5) it is unbounded at eps = 0. Not covered: the "
               "alpha / beta3 warmups, eps > 0 with bounded gradients, stochastic gradients."),
    terms=(),
    betas=(BetaRange(1, F(0), True, F(1), True, "b"),),
    lean_identity="""
(∀ (a c b α ε : ℝ) (g : ℕ → ℝ) (t : ℕ), Rules.Actions.ademamixDir a c b α ε g t
    = Rules.Actions.adamDir a b ε g t + α * Rules.Actions.slowDir c b ε g t) ∧
(∀ (c b ε : ℝ), 0 ≤ c → c < 1 → 0 < b → b < 1 → 0 ≤ ε → ∀ t : ℕ, 1 ≤ t →
  ((1 - c ^ t) * Rules.Actions.adamCS c b t) ^ 2
      = (1 - c) ^ 2 * (1 - b ^ t) / (1 - b) * ∑ j ∈ Finset.range t, (c ^ 2 / b) ^ j ∧
  (∀ g, |Rules.Actions.slowDir c b ε g t| ≤ (1 - c ^ t) * Rules.Actions.adamCS c b t) ∧
  Rules.Actions.slowDir c b 0 (fun k => 1 * (Rules.Actions.adamW c t k / Rules.Actions.adamW b t k)) t
    = (1 - c ^ t) * Rules.Actions.adamCS c b t) ∧
(∀ (μ κ h : ℝ), 0 < μ → 0 < κ → 0 < h → h ≤ μ → κ * h < 1 →
  (μ * κ < 2 → h < μ * (2 - μ * κ) → ∀ ε g t, 0 ≤ ε → 1 ≤ t →
    |Rules.Actions.slowDir (1 - h / μ) (1 - κ * h) ε g t| ≤ Real.sqrt ((1 - κ * h) / (κ * (μ * (2 - μ * κ) - h)))) ∧
  (2 ≤ μ * κ → ∀ M, ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.slowDir (1 - h / μ) (1 - κ * h) 0 g t|)) ∧
(∀ (c b ε : ℝ) (g : ℕ → ℝ) (t : ℕ), 0 ≤ c → c < 1 → 0 < b → b < 1 → 0 ≤ ε → 1 ≤ t →
  (∀ k < t, |g k| ≤ |g (t - 1)|) → |Rules.Actions.slowDir c b ε g t| ≤ (Real.sqrt (1 - b))⁻¹) ∧
(∀ (a c b α ε : ℝ), 0 ≤ a → 0 ≤ c → a ^ 2 < b → c ^ 2 < b → b < 1 → 0 ≤ α → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ),
  1 ≤ t → |Rules.Actions.ademamixDir a c b α ε g t|
    ≤ Real.sqrt (Rules.Actions.adamK a b) + α * Real.sqrt (Rules.Actions.adamK c b)) ∧
(∀ M : ℝ, ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.ademamixDir (9 / 10) (9999 / 10000) (999 / 1000) 5 0 g t|)
""",
)

STEP_BOUND = Claim(
    name="step_bound",
    bounds=Bounds.UPPER,
    used_by=("the executed step bounds (`adam_direction_bound`, `adam_clock_bound`, `ademamix_slow_moment`) and the "
             "refusals of unbounded steps: one Cauchy-Schwarz constant for any step dividing a linear filter of the "
             "gradient history by a power of a running second moment"),
    statement=("A step N / D with N = Sum_k a_k x_k (a linear filter of the gradient history x, weights a : N -> R) and "
               "V = Sum_k b_k x_k^2 (a running second moment, b_k >= 0, a_k != 0 => b_k > 0), S = Sum_k a_k^2 / b_k. "
               "(a) N^2 <= S V for every x (Cauchy-Schwarz, no assumption on the gradients); (b) equality at x = a/b "
               "(sharp); (c) |N| / (sqrt V + eps) <= sqrt S, and with eps on V or on V^e (Adam's form) |N| / D <= sqrt S "
               "V^(1/2 - e): eps only lowers the step, and a total exponent e reads V^(1/2 - e); (d) for a statistic "
               "Sum_k b_k |x_k|^p (p, q Hoelder conjugate) |N| <= (Sum_k |a_k|^q b_k^(1-q))^(1/q) (Sum_k b_k |x_k|^p)^(1/p); "
               "(e) a support failure (a_k != 0, b_k = 0, eps > 0) or a diverging S (b > 0, eps >= 0) gives unbounded "
               "steps, the witnesses of the refusals; (f) S is monotone in the weights (|a| <= a', 0 < b' <= b): bias "
               "correction's majorant is uniform in t; (g) two numerator filters a1 + alpha a2 (alpha >= 0) have "
               "sqrt S <= sqrt S(a1) + alpha sqrt S(a2), the triangle inequality's constant (Minkowski); (h) one clock: "
               "an EMA denominator gamma s (1 - gamma s)^k and a numerator with L head coefficients eta_k s and a tail "
               "sum_j sigma_j s (1 - alpha_j s)^k (2 alpha_j - gamma - alpha_j^2 > 0) have S at most its value at "
               "s = 1 plus m times the tail sums, uniformly over s in (0, 1]; (i) Adam's instance: `Rules.Actions.adamDir` "
               "is the executed `Ops.adamUpdate` and |adamDir| <= `adamCS`, the constant S of its weights. Not covered: "
               "stochastic gradients, a statistic that is not a weighted sum of squares or |x|^p."),
    terms=(),
    lean_identity="""
(∀ (t : ℕ) (a b x : ℕ → ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  (∑ k ∈ Finset.range t, a k * x k) ^ 2
    ≤ (∑ k ∈ Finset.range t, a k ^ 2 / b k) * ∑ k ∈ Finset.range t, b k * x k ^ 2) ∧
(∀ (t : ℕ) (a b : ℕ → ℝ), (∀ k < t, 0 < b k) →
  (∑ k ∈ Finset.range t, a k * (a k / b k)) ^ 2
    = (∑ k ∈ Finset.range t, a k ^ 2 / b k) * ∑ k ∈ Finset.range t, b k * (a k / b k) ^ 2) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (ε : ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) → 0 ≤ ε →
  |(∑ k ∈ Finset.range t, a k * x k) / (Real.sqrt (∑ k ∈ Finset.range t, b k * x k ^ 2) + ε)|
    ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k)) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (ε e : ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) → 0 ≤ ε → 0 < e →
  0 < ∑ k ∈ Finset.range t, b k * x k ^ 2 →
  |∑ k ∈ Finset.range t, a k * x k| / (∑ k ∈ Finset.range t, b k * x k ^ 2 + ε) ^ e
      ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k) * (∑ k ∈ Finset.range t, b k * x k ^ 2) ^ (1 / 2 - e) ∧
  |∑ k ∈ Finset.range t, a k * x k| / ((∑ k ∈ Finset.range t, b k * x k ^ 2) ^ e + ε)
      ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k) * (∑ k ∈ Finset.range t, b k * x k ^ 2) ^ (1 / 2 - e)) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (p q : ℝ), p.HolderConjugate q → (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  |∑ k ∈ Finset.range t, a k * x k|
    ≤ (∑ k ∈ Finset.range t, |a k| ^ q * b k ^ (1 - q)) ^ (1 / q) * (∑ k ∈ Finset.range t, b k * |x k| ^ p) ^ (1 / p)) ∧
(∀ (t k : ℕ) (a b : ℕ → ℝ) (ε M : ℝ), k < t → a k ≠ 0 → b k = 0 → 0 < ε → ∃ x : ℕ → ℝ,
  M < |(∑ j ∈ Finset.range t, a j * x j) / (Real.sqrt (∑ j ∈ Finset.range t, b j * x j ^ 2) + ε)|) ∧
(∀ (a b : ℕ → ℝ) (ε : ℝ), (∀ k, 0 < b k) → 0 ≤ ε → (∀ M : ℝ, ∃ t, M < ∑ k ∈ Finset.range t, a k ^ 2 / b k) →
  ∀ M : ℝ, ∃ (t : ℕ) (x : ℕ → ℝ),
    M < |(∑ k ∈ Finset.range t, a k * x k) / (Real.sqrt (∑ k ∈ Finset.range t, b k * x k ^ 2) + ε)|) ∧
(∀ (t : ℕ) (a a' b b' : ℕ → ℝ), (∀ k < t, |a k| ≤ a' k) → (∀ k < t, 0 < b' k) → (∀ k < t, b' k ≤ b k) →
  ∑ k ∈ Finset.range t, a k ^ 2 / b k ≤ ∑ k ∈ Finset.range t, a' k ^ 2 / b' k) ∧
(∀ (t : ℕ) (a₁ a₂ b : ℕ → ℝ) (α : ℝ), (∀ k < t, 0 < b k) → 0 ≤ α →
  Real.sqrt (∑ k ∈ Finset.range t, (a₁ k + α * a₂ k) ^ 2 / b k)
    ≤ Real.sqrt (∑ k ∈ Finset.range t, a₁ k ^ 2 / b k) + α * Real.sqrt (∑ k ∈ Finset.range t, a₂ k ^ 2 / b k)) ∧
(∀ (L m : ℕ) (η : ℕ → ℝ) (σ α : Fin m → ℝ) (γ s : ℝ), 1 ≤ L → 0 < γ → γ < 1 → 0 < s → s ≤ 1 →
  (∀ j, 0 < 2 * α j - γ - α j ^ 2) → ∀ t : ℕ,
  ∑ k ∈ Finset.range t,
      (if k < L then η k * s else ∑ j, σ j * s * (1 - α j * s) ^ k) ^ 2 / (γ * s * (1 - γ * s) ^ k)
    ≤ ∑ k ∈ Finset.range L, η k ^ 2 / (γ * (1 - γ) ^ k)
      + (m : ℝ) * ∑ j, σ j ^ 2 / (γ * (1 - γ) ^ (L - 1) * (2 * α j - γ - α j ^ 2))) ∧
(∀ (b1 b2 ε : ℝ) (g : ℕ → ℝ) (t : ℕ),
  Rules.Actions.adamDir b1 b2 ε g t = Ops.adamUpdate b1 b2 ε (fun k => g (k - 1)) t) ∧
(∀ (b1 b2 ε : ℝ), 0 ≤ b1 → b1 < 1 → 0 < b2 → b2 < 1 → 0 ≤ ε → ∀ (g : ℕ → ℝ) (t : ℕ), 1 ≤ t →
  |Rules.Actions.adamDir b1 b2 ε g t| ≤ Rules.Actions.adamCS b1 b2 t)
""",
)

SIGN_ROW_ACTION = Claim(
    name="sign_row_action",
    conditional_on=("independence across positions and weak correlation in a trained network",),
    used_by=("`sign_coherent_actions` (rules.update_gains 'sign': the diluted gain n^2/P + n); generalises "
             "`sign_update_coherence`'s Gaussian model"),
    statement=("One output row of a step with bounded entries (the sign structure's action, from a coherence "
               "hypothesis, without Gaussianity): entries W_j with |W_j| <= b for every draw (measurable), inputs x_j in L^2, "
               "the pairs (x_j, W_j) independent across j (the positions enter through the pairs' law), and each input "
               "coordinate only weakly correlated with the entry it drives, (E W_j x_j)^2 <= (b^2 / P) E x_j^2 with P > 0 "
               "the effective number of positions (the engine's P_eff). Then E (Sum_j W_j x_j)^2 <= b^2 (1 + n/P) Sum_j E "
               "x_j^2, i.e. E ms(W x) <= b^2 (n + n^2/P) E ms(x) per row: the engine's sign gain n^2/P + n. Proof: expand "
               "the square; the diagonal terms give E W_j^2 x_j^2 <= b^2 E x_j^2, the cross terms factor by independence "
               "and are bounded by (Sum_j |E W_j x_j|)^2 <= n Sum_j (E W_j x_j)^2. The Gaussian sign model of "
               "`sign_update_coherence` (x_j ~ N(0,1), W_j = sign(c x_j + R_j)) satisfies the hypotheses with b = 1 and "
               "P = (pi/2) P_eff (`sign_stein_identity`: E x sign(c x + R) = sqrt(2/pi) c / sqrt(c^2 + v)); this P_eff is the "
               "covariance one only for Gaussian inputs (`sign_response_sum`). Not derived: "
               "that the hypotheses hold for a network trained by backpropagation (independence across positions and weak "
               "correlation are assumptions of the sign reading); without them the worst case is the aligned gain n^2."),
    terms=(),
    lean_identity=PROBABILITY + """
  {n : ℕ} (X W : Fin n → Ω → ℝ) (b P : ℝ), 0 < P →
  (∀ j, MemLp (X j) 2) → (∀ j, AEStronglyMeasurable (W j) volume) → (∀ j ω, |W j ω| ≤ b) →
  iIndepFun (fun j ω => (X j ω, W j ω)) →
  (∀ j, (∫ ω, W j ω * X j ω) ^ 2 ≤ b ^ 2 / P * ∫ ω, X j ω ^ 2) →
  ∫ ω, (∑ j, W j ω * X j ω) ^ 2 ≤ b ^ 2 * (1 + n / P) * ∑ j, ∫ ω, X j ω ^ 2
""",
)

SIGN_GAUSSIAN_MODEL = Claim(
    name="sign_gaussian_model",
    used_by=("`sign_coherent_actions`: the sign structure's Gaussian model (claims.SIGN_UPDATE_COHERENCE) is a case of "
             "the hypotheses of `sign_row_action`"),
    statement=("The Gaussian sign model of `sign_update_coherence` satisfies the hypotheses of `sign_row_action` with b = 1 "
               "and P = (pi/2)(c^2 + v)/c^2: x_j ~ N(0, 1), R_j ~ N(0, v) (v > 0), the pairs (x_j, R_j) independent across j "
               "with x_j independent of R_j, W_j = sign(c x_j + R_j) (c != 0, sign(0) = 0). Then E (Sum_j W_j x_j)^2 <= (1 + "
               "n/P) Sum_j E x_j^2 = n + n^2/P, by `sign_stein_identity` (E x sign(c x + R) = sqrt(2/pi) c / sqrt(c^2 + v), "
               "whose square is (1/P) E x^2 exactly). So the engine's P_eff = (c^2 + v)/c^2 enters as the coherence "
               "(E W x)^2 / E x^2 = 1/P up to the constant pi/2; the exact value n^2 mu^2 + n (1 - mu^2) of "
               "`sign_update_coherence` lies below the bound."),
    terms=(),
    lean_identity=PROBABILITY + """
  {n : ℕ} {c : ℝ}, c ≠ 0 → ∀ {v : NNReal}, v ≠ 0 → ∀ (X R : Fin n → Ω → ℝ),
  iIndepFun (fun j ω => (X j ω, R j ω)) → (∀ j, IndepFun (X j) (R j)) → (∀ j, HasLaw (X j) (gaussianReal 0 1)) →
  (∀ j, HasLaw (R j) (gaussianReal 0 v)) →
  ∫ ω, (∑ j, Real.sign (c * X j ω + R j ω) * X j ω) ^ 2
    ≤ 1 ^ 2 * (1 + n / (Real.pi / 2 * (c ^ 2 + v) / c ^ 2)) * ∑ j, ∫ ω, X j ω ^ 2
""",
)

UPDATE_GAINS_COVER = Claim(
    name="update_gains_cover",
    bounds=Bounds.UPPER,
    used_by=("rules.update_gains ('aligned', 'sign', 'flat'): the scales Gq the actions are derived with have the scale "
             "of the engine's gains, so `Rules.Actions.ActionsField` can be instantiated at the rule's `gs`"),
    statement=("For a fan-in n of order at most N^fi (`SizeUpper`: n <= c N^fi for N >= 1 with a constant c > 0; sizes are integers, never exact powers) and the engine's gains `gs` of "
               "`updateGains fi fo structure positions rank` (the Lean model of rules.update_gains): (a) 'aligned': "
               "Gq = n^2 has the scale `gs` (UpperSum); (b) 'sign' with P = N^positions (r >= 0): Gq = n^2/P + n has the scale `gs`, "
               "and, if P <= Cp is bounded (e.g. one position), the worst-case aligned gain n^2 also has the scale `gs` "
               "(the worst case of `adam_actions` covers the engine's sign gains only then; for growing positions the "
               "engine's gain is smaller and needs `sign_coherent_actions`' hypotheses); (c) 'flat': Gq = n^2 / rk with "
               "rk = `flatRank` = N^val(min(fan_in, fan_out)) (capped by N^val R for `Orthogonal(rank=R)`; "
               "N^val r for an exact rank r, `assumptions.ExactRank`) has the scale "
               "`gs` (r >= 0). Also (`upper_flatEntry`, in the Lean file; it additionally needs `SizeLower` on fan-in and fan-out): the flat entry scale (121/100 ηm)^2 rk / (m n) "
               "has the scale mu when 2 val s + val(rank) - val fi - val fo <= 2 val mu, the engine's Orthogonal.entry; the "
               "product Gq qmu = (121/100 ηm)^2 n/m does not depend on the rank (the bound's rank-independence): the rank "
               "enters only through how the same product is split between the entry scale and the gain."),
    terms=(),
    lean_identity="Rules.Actions.GainsCoverStatement",
)

ADAM_ACTIONS = Claim(
    name="adam_actions",
    conditional_on=("independence across positions and weak correlation in a trained network",),
    bounds=Bounds.UPPER,
    used_by=("`LinLayer.Claims.actions` for Adam / sign-like updates (rules.update_gains 'aligned' or 'sign' with bounded "
             "positions; `update_gains_cover`)"),
    statement=(_LAYER + _STEPS + "Adam: u_s = `adamDir b1 b2 eps (g_ij) s` per entry on that entry's gradient "
               "sequence, ANY sequence (the gradients may depend on the weights, the input and the changes in any way); "
               "0 <= b1, b1^2 < b2 < 1, eps >= 0. Hypotheses: `LayerCtx`; |eta_s| <= ηm (1 <= s <= t); ηm^2 has the scales "
               "mu and gr (the learning rate times the O(1) entry bound); n^2 has the scale of the gains gs. Conclusion: "
               "the `actions` field holds with Gq = n^2, qmu = (ηm adamBound)^2, qG = T^2 qmu (T = max(1, t - 1) the "
               "number of past steps), Ka = 1, for ANY input and changes: the entries of the step are bounded by "
               "ηm adamBound (`adam_direction_bound`, claims.ADAM_STEP_BOUND), so ms(kf dW u) <= kf^2 qmu n^2 ms(u) "
               "(`bounded_matrix_action`). This is the engine's 'aligned' gain; the engine's 'sign' gain n^2/P + n is "
               "smaller for P > 1 positions and is NOT implied (it needs `sign_coherent_actions`' hypotheses). Several "
               "test graphs grow the positions (deep_modern_tied_pos of the behaviour dump, run with Adam; the *_pos "
               "models of tests/test_rulecheck_differential.py, test_param_geometry.py, test_claims_positivity.py; "
               "test_coherence.py, test_primitives.py): on those Adam's sign gain needs `sign_coherent_actions`' "
               "hypotheses, which are not derived for trained networks. "
               "Also with the Cauchy-Schwarz constant (`adam_direction_bound` (b)): cB = Sum_{s <= t} S_s (a sum over the steps, not the sharp per-step constant) in place of adamBound "
               "(any 0 <= b1 < 1, 0 < b2 < 1), the same conclusion; and Lion / sign descent (u_s = `lionDir`, entries <= 1): "
               "the same conclusion with qmu = ηm^2. Non-vacuity on a growing ray: `Rules.Actions.Witness.actions_of_adam_witness` "
               "instantiates every hypothesis (fan-in = fan-out = ceil(N) with `SizeTheta` along the axis width, the engine's "
               "aligned gains evaluated by the kernel, one real Adam step at count 1, a one-point probability space with zero "
               "input and changes: only that no hypothesis, in particular none about sizes, is contradictory)."),
    terms=(),
    lean_identity=("Rules.Actions.AdamActionsStatement ∧ Rules.Actions.AdamCsActionsStatement ∧ "
                   "Rules.Actions.LionActionsStatement"),
)

SIGN_COHERENT_ACTIONS = Claim(
    name="sign_coherent_actions",
    conditional_on=("independence across positions and weak correlation in a trained network",),
    bounds=Bounds.UPPER,
    used_by=("`LinLayer.Claims.actions` for the 'sign' structure with positions P > 1 (rules.update_gains 'sign': gain "
             "n^2/P + n)"),
    statement=(_LAYER + "Hypotheses: `LayerCtx`; |dW_ij| <= bmu and |G_ij| <= bG for every draw, bmu <= bG; P(N) > 0; "
               "for the step on the input X (bound bmu), the step on the shared change DX 0 (bound bG) and the grown part "
               "on each change DX c (bound bG), the row-wise hypotheses of `sign_row_action`: the pairs (changed vector's "
               "entry j, matrix entry (i, j)) independent across j, and (E W_ij V_j)^2 <= (b^2/P) E V_j^2; bmu^2 has the "
               "scale mu, bG^2 the scale gr, n^2/P + n the scale of the gains gs (`update_gains_cover`: the engine's "
               "'sign' gains, P = N^positions). Conclusion: the `actions` field with Gq = n^2/P + n, qmu = bmu^2, qG = bG^2, "
               "Ka = 1. Nothing is assumed about the dependence of the other entries (other rows, other positions of "
               "the same row beyond the pairs); NOT derived: that the independence and weak-correlation hypotheses "
               "hold for a network trained by backpropagation."),
    terms=(),
    lean_identity="Rules.Actions.SignCoherentActionsStatement",
)

MUON_ACTIONS = Claim(
    name="muon_actions",
    bounds=Bounds.UPPER,
    used_by=("`LinLayer.Claims.actions` for the 'flat' structure (Muon, calculus.Orthogonal; rules.update_gains 'flat', "
             "including the rank cap `Orthogonal(rank=R)` and the exact rank `assumptions.ExactRank`)"),
    statement=(_LAYER + _STEPS + "Muon: u_s = `Ops.orthogonalise ks eps d_s` of ANY matrices d_s (in the optimizer the Nesterov "
               "combination of the gradient and the momentum), eps >= 0, ks any number of steps. Hypotheses: `LayerCtx`; "
               "|eta_s| <= ηm; a rank scale rk > 0 (the model's rank r = min(R, fan_in, fan_out), or an exact rank r; "
               "`flatRank`); qmu = "
               "(121/100 ηm)^2 rk / (m n) has the scales mu and gr, n^2 / rk the scale of the gains gs. Conclusion: the "
               "`actions` field holds with Gq = n^2 / rk, qmu as above, qG = T^2 qmu, Ka = 1, for ANY input and changes: "
               "||dW||_op <= 121/100 ηm (`muon_operator_norm`) so ms(kf dW u) <= kf^2 (121/100 ηm)^2 (n/m) ms(u) "
               "(`bounded_matrix_action`), and the product Gq qmu = (121/100 ηm)^2 n/m is independent of rk. The rank "
               "affects only how this product is split into entry scale and gain: the bound's rank-independence (the bound "
               "does not use the step's actual rank; it is an upper bound, attained by a flat spectrum over r directions "
               "for an input in the row space). Non-vacuity: `Rules.Actions.Witness.actions_of_muon_witness` (fan-in = fan-out = "
               "ceil(N), the engine's flat gains, one real `Ops.orthogonalise` step, flat entry scale mu = width^(-1/2)) and "
               "`Rules.Actions.Witness.actions_of_muon_exact_witness` (the same step at the exact rank r = positions, "
               "seq ~ N^(1/2) below the fans, mu = seq^(1/2) width^(-1))."),
    terms=(),
    lean_identity="Rules.Actions.MuonActionsStatement",
)

SGD_ACTIONS = Claim(
    name="sgd_actions",
    bounds=Bounds.UPPER,
    used_by=("`LinLayer.Claims.actions` for SGD (rules.update_gains 'aligned'): what the engine's aligned gain needs"),
    statement=(_LAYER + _STEPS + "SGD with momentum b in [0, 1]: u_s = `sgdBuf b (g_ij) s`, the momentum buffer of the "
               "entry's gradient history (claims.SGD_MOMENTUM), so the step is lr times a LINEAR function of the gradients "
               "and its action is not bounded without a bound on the gradients. Hypothesis (the gradient's own scale, for "
               "every draw, not an expectation): every gradient matrix g_k of the history (k < t) has Sum_ij g_ij^2 <= m n "
               "gamma(N). Also `LayerCtx`; |eta_s| <= ηm; ηm^2 gamma has the scales mu and gr; n^2 the scale of the gains. "
               "Conclusion: the `actions` field with Gq = n^2, qmu = t^2 ηm^2 gamma, qG = T^2 qmu, Ka = 1 (the Frobenius "
               "norm of the step is at most t ηm sqrt(m n gamma): `bounded_matrix_action`). The engine's 'aligned' gain "
               "therefore needs exactly: the gradient matrix's mean-square entry is bounded by its stated scale almost "
               "surely (e.g. concentrated norms of the layer's input and output gradient for a rank-one gradient delta x^T "
               "of one example). The 'independent' gain n (CLT) is not a bound: it needs independent mean-zero rows "
               "(`updateAction_independent`)."),
    terms=(),
    lean_identity="Rules.Actions.SgdActionsStatement",
)

CLAIMS = (BOUNDED_MATRIX_ACTION, MUON_OPERATOR_NORM, ADAM_DIRECTION_BOUND, ADAM_CLOCK_BOUND, ADAM_HORIZON_BOUND,
          ADEMAMIX_SLOW_MOMENT, STEP_BOUND,
          SIGN_ROW_ACTION, SIGN_GAUSSIAN_MODEL,
          UPDATE_GAINS_COVER,
          ADAM_ACTIONS, SIGN_COHERENT_ACTIONS, MUON_ACTIONS, SGD_ACTIONS)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
