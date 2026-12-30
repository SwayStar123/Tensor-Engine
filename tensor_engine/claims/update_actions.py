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

from .core import ADAM_BETAS, ADAM_BOUND_BETAS, BetaPowerStep, Bounds, PROBABILITY, Claim, claim_exports
from ..assumptions import FLAT_SPECTRUM

AREA = "UpdateActions"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Probability.HasLaw",
                                 "TensorEngine.Proofs.UpdateActions.AdamClock",
                                 "TensorEngine.Proofs.UpdateActions.Power",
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
    "Rules.Actions.sign_gaussian_row_action",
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
(∀ (m n : ℕ) (k s2 : ℝ) (W : Fin m → Fin n → ℝ)
  (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n),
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
∀ (m n steps : ℕ) (eps : ℝ) (hf_nonnegative_eps : 0 ≤ eps) (g : Fin m → Fin n → ℝ) (u : Fin n → ℝ),
  ∑ i, (∑ j, Ops.orthogonalise steps eps g i j * u j) ^ 2 ≤ (121 / 100) ^ 2 * ∑ j, u j ^ 2
""",
    rests=(FLAT_SPECTRUM,),
)

POWER_DIRECTION_BOUND = Claim(
    name="power_direction_bound",
    conditional_on=("gradients diagonal in a common basis (the slice on which Shampoo's step is this entrywise one, as "
                    "for `shampoo_step_bound`)",
                    "fresh roots (`every` = 1; the default 10 reuses roots, `EIGENBASIS_DIAGONAL_GRADIENT`)"),
    used_by=("`calculus.Kronecker.also_reads` at total exponent e = e_left + e_right > 0, e != 1/2: its beta domain "
             "(`BetaPowerStep`, e from the step's gradient degree 1 - 2e != 0; the degree-0 step at e = 1/2 is "
             "`step_bound`'s, decided by `check_betas`)"),
    statement=("The executed Shampoo step with fresh roots on gradients diagonal in a common basis is, per entry, "
               "m^ / (v^ + eps)^e with m^, v^ Adam's bias-corrected moments (Lean `Rules.Actions.powerDir`), e = "
               "e_left + e_right; eps >= 0, 0 <= b1 < 1, 0 <= b2 < 1, b2 > 0 unless b1 = 0, every step count t. Its "
               "gradient degree is 1 - 2e, so a bound uniform in t is against a scale of the history: (a) 0 < e <= 1/2 "
               "and b1 < b2^e (or b2 = 0): |step| <= powerBound M^(1 - 2e), M the history's largest |g|, powerBound = "
               "(1 - b1) / ((1 - b1/b2^e)(1 - b2)^e) (each |g_k| <= M^(1 - 2e) (g_k^2)^e and (g_k^2)^e <= (v / ((1 - "
               "b2) b2^(t-1-k)))^e: an l1 sum of (b1/b2^e)^j); (b) e >= 1/2 and b1^2 < b2 (or b2 = 0): |step| <= "
               "adamBound mu^(1 - 2e) when every |g_k| >= mu > 0 (no zeros; Adam's ratio times (v^ + eps)^(1/2 - e) "
               "with v^ >= mu^2; Adam's uniform bound `Rules.Actions.abs_adamDir_le`); against the largest gradient no bound exists at e > 1/2 "
               "(a shrinking gradient grows the step); (c) b2^e < b1 (0 < b2 < 1, any e > 0): one unit gradient then "
               "zeros (largest gradient 1) give a step of at least (1 - b1)(b1/b2^e)^(t-1) at eps = 0, unbounded; (d) "
               "powerBound at e = 1/2 is adamBound, so at e = 1/2 the domain is Adam's b1^2 < b2. Not "
               "proved: the boundary b1 = b2^e at e < 1/2 (bounded on paper: split the sum at the lag where M^2 b2^j "
               "falls below v^), the general-matrix step, roots reused over `every` > 1 "
               "steps, and necessity at e > 1/2 (the witness's zero tail is outside (b)), so b2^(1/2) <= b1 is refused there "
               "conservatively. `powerDir` mirrors `Kronecker.execute` on that slice, checked only in Python "
               "(tests/test_claims_calculus.py). Lean reads x / 0 as 0 (torch: nan at eps = 0 and a zero state)."),
    terms=(),
    betas=(*ADAM_BOUND_BETAS, BetaPowerStep()),
    lean_identity=f"""
(∀ (b1 b2 ε e : ℝ) (hf_power_direction : 0 < e), e ≤ 1 / 2 → {ADAM_BETAS} → {BetaPowerStep().lean()} →
  ∀ (hf_nonnegative_eps : 0 ≤ ε) (g : ℕ → ℝ) (M : ℝ), (∀ k, |g k| ≤ M) → ∀ t : ℕ,
    |Rules.Actions.powerDir b1 b2 ε e g t| ≤ Rules.Actions.powerBound b1 b2 e * M ^ (1 - 2 * e)) ∧
(∀ (b1 b2 ε e : ℝ), 1 / 2 ≤ e → {ADAM_BETAS} → {BetaPowerStep().lean()} →
  ∀ (hf_nonnegative_eps : 0 ≤ ε) (g : ℕ → ℝ) (μ : ℝ), 0 < μ → (∀ k, μ ≤ |g k|) → ∀ t : ℕ,
    |Rules.Actions.powerDir b1 b2 ε e g t| ≤ Rules.Actions.adamBound b1 b2 * μ ^ (1 - 2 * e)) ∧
(∀ (b1 b2 e : ℝ), 0 < e → 0 < b2 → b2 < 1 → b2 ^ e < b1 → b1 < 1 → ∀ M : ℝ,
  ∃ t : ℕ, M < Rules.Actions.powerDir b1 b2 0 e (fun k => if k = 0 then 1 else 0) t) ∧
(∀ b1 b2 : ℝ, Rules.Actions.powerBound b1 b2 (1 / 2) = Rules.Actions.adamBound b1 b2)
""",
)

ADAM_CLOCK_BOUND = Claim(
    name="adam_clock_bound",
    discharges=("moving-beta step bound",),
    used_by=("`sde.schedule`: decides `moving-beta step bound` at the use for Adam's step when both betas run on one clock from "
             "base betas 0 <= b1 < 1, b1^2 < b2 < 1 and base eps > 0 (part (d); at eps = 0 a zero state and gradient make the "
             "executed step 0/0 = nan, Lean's adamDir 0); `MOVING_BETA_STEP_BOUND`'s statement (the rest)"),
    statement=("Adam's step with per-step betas a_i, b_i, one entry, every gradient sequence, eps >= 0, count t >= 1 (pro "
               "answer P45, reconciled). Lean `Rules.Actions.adamDir` is the executable `Ops.adamUpdate` "
               "(differentially checked against `calculus.Elementwise.execute`); `adamDirS`, each moment corrected by "
               "1 minus the product of its betas (`calculus._bias_correction`), is `adamDir` at constant betas and "
               "with per-step betas a mirror of `Elementwise.execute` checked only in Python "
               "(tests/test_moving_beta_bound.py). (a) If every step has 0 <= a_i < 1, 0 < b_i < 1 and (1 - a_i)^2 <= "
               "C (1 - b_i)(1 - a_i^2/b_i), then |step| <= sqrt C. (b) At fixed betas S_t (`step_bound` (h)) "
               "is attained at eps = 0 by g_k = w_k/u_k and approached for eps > 0; S_t^2 = (1 - a)^2 (1 - b^t)/"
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
(∀ (a b : ℕ → ℝ) (C ε : ℝ), 0 ≤ C → ∀ (hf_nonnegative_eps : 0 ≤ ε) (t : ℕ) (hd_step_count : 1 ≤ t),
  (∀ i < t, 0 ≤ a i) → (∀ i < t, a i < 1) →
  (∀ i < t, 0 < b i) → (∀ i < t, b i < 1) → (∀ i < t, (1 - a i) ^ 2 ≤ C * ((1 - b i) * (1 - a i ^ 2 / b i))) →
  ∀ g : ℕ → ℝ, |Rules.Actions.adamDirS a b ε g t| ≤ Real.sqrt C) ∧
(∀ (a b ε lam : ℝ), 0 < b → ∀ (hf_optimizer_betas : b < 1), 0 ≤ lam → ∀ (t : ℕ) (hd_step_count : 1 ≤ t),
  Rules.Actions.adamDir a b ε (fun k => lam * (Rules.Actions.adamW a t k / Rules.Actions.adamW b t k)) t
    = lam * Rules.Actions.adamCS a b t ^ 2 / (lam * Rules.Actions.adamCS a b t + ε)) ∧
(∀ (a b ε : ℝ), 0 < b → ∀ (hf_optimizer_betas : b < 1) (hf_nonnegative_eps : 0 ≤ ε) (t : ℕ) (hd_step_count : 1 ≤ t)
  (δ : ℝ) (hd_approximation_gap : 0 < δ),
  ∃ g : ℕ → ℝ, Rules.Actions.adamCS a b t - δ < |Rules.Actions.adamDir a b ε g t|) ∧
(∀ (a b : ℝ) (hf_optimizer_betas : 0 ≤ a) (hf_optimizer_betas : a < 1), 0 < b →
  ∀ (hf_optimizer_betas : b < 1) (t : ℕ) (hd_step_count : 1 ≤ t),
  Rules.Actions.adamCS a b t ^ 2 = (1 - a) ^ 2 * (1 - b ^ t) / ((1 - a ^ t) ^ 2 * (1 - b)) *
    ∑ j ∈ Finset.range t, (a ^ 2 / b) ^ j) ∧
(∀ (a b ε : ℝ) (hf_optimizer_betas : 0 ≤ a), a ^ 2 < b →
  ∀ (hf_optimizer_betas : b < 1) (hf_nonnegative_eps : 0 ≤ ε) (g : ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
  |Rules.Actions.adamDir a b ε g t| ≤ Real.sqrt (Rules.Actions.adamK a b)) ∧
(∀ (a b : ℝ) (hf_optimizer_betas : 0 ≤ a), a ^ 2 < b → ∀ (hf_optimizer_betas : b < 1),
  Filter.Tendsto (fun t => Rules.Actions.adamCS a b t ^ 2) Filter.atTop (nhds (Rules.Actions.adamK a b))) ∧
(∀ (a b : ℝ) (hf_optimizer_betas : 0 ≤ a) (hf_optimizer_betas : a < 1), 0 < b → ∀ (hf_optimizer_betas : b < 1), b ≤ a ^ 2 → ∀ M : ℝ,
  ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.adamDir a b 0 g t|) ∧
(∀ (κ h : ℝ), h ≠ 0 → κ ≠ 0 → Rules.Actions.adamK (1 - h) (1 - κ * h) = Rules.Actions.clockK κ h) ∧
(∀ (κm κp h0 ε : ℝ), 0 < κm → κm ≤ κp → h0 ≤ 1 → κp * h0 < 1 → h0 < 2 - κp → ∀ (hf_nonnegative_eps : 0 ≤ ε),
  ∀ (h κ : ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
  (∀ i < t, 0 < h i ∧ h i ≤ h0) → (∀ i < t, κm ≤ κ i ∧ κ i ≤ κp) →
  ∀ g : ℕ → ℝ, |Rules.Actions.adamDirS (fun i => 1 - h i) (fun i => 1 - κ i * h i) ε g t|
    ≤ Real.sqrt (max (Rules.Actions.clockK κm h0) (Rules.Actions.clockK κp h0))) ∧
(∀ (κ ε : ℝ), 0 < κ → κ ≤ 1 → ∀ (hf_nonnegative_eps : 0 ≤ ε) (h : ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
  (∀ i < t, 0 < h i) →
  (∀ i < t, h i ≤ 1) → (∀ i < t, κ * h i < 1) → ∀ g : ℕ → ℝ,
  |Rules.Actions.adamDirS (fun i => 1 - h i) (fun i => 1 - κ * h i) ε g t| ≤ (Real.sqrt κ)⁻¹) ∧
(∃ κ h₀ : ℝ, 0 < κ ∧ κ < 2 ∧ 0 < h₀ ∧ h₀ ≤ 1 ∧ κ * h₀ < 1 ∧
  ∀ M : ℝ, ∃ t g, 1 ≤ t ∧ M < |Rules.Actions.adamDir (1 - h₀) (1 - κ * h₀) 0 g t|) ∧
(∀ M : ℝ, ∃ (L t : ℕ) (g : ℕ → ℝ), 1 ≤ t ∧ t ≤ L ∧ Monotone (fun i : ℕ => if i < L then (1 / 2 : ℝ) else 999 / 1000) ∧
  M < |Rules.Actions.adamDirS (fun _ => 9 / 10) (fun i => if i < L then 1 / 2 else 999 / 1000) 0 g t|)
""",
)

STEP_BOUND = Claim(
    name="step_bound",
    bounds=Bounds.UPPER,
    used_by=("the executed step bounds (`adam_clock_bound`) and the "
             "refusals of unbounded steps of gradient degree 0 (`check_betas`; Kronecker at e != 1/2 is "
             "`power_direction_bound`'s): one Cauchy-Schwarz constant for any step dividing a linear filter of the "
             "gradient history by a power of a running second moment"),
    statement=("A step N / D with N = Sum_k a_k x_k (a linear filter of the gradient history x, weights a : N -> R) and "
               "V = Sum_k b_k x_k^2 (a running second moment, b_k >= 0, a_k != 0 => b_k > 0), S = Sum_k a_k^2 / b_k. "
               "(a) N^2 <= S V for every x (Cauchy-Schwarz, no assumption on the gradients); (b) equality at x = a/b "
               "(sharp); (c) |N| / (sqrt V + eps) <= sqrt S, and with eps on V or on V^e (Adam's form) |N| / D <= sqrt S "
               "V^(1/2 - e): eps only lowers the step, and a total exponent e reads V^(1/2 - e); (d) for a statistic "
               "Sum_k b_k |x_k|^p (p, q Hoelder conjugate) |N| <= (Sum_k |a_k|^q b_k^(1-q))^(1/q) (Sum_k b_k |x_k|^p)^(1/p); "
               "(e) the refusals' witnesses, per-weight at the steps t of a cofinal set T (every n has a t >= n in T: "
               "Kronecker's roots refresh only every few steps): numerators N' = Sum_k a'_tk x_k with a'_tk a_k >= m a_k^2 "
               "(0 < m), denominator weights m_b b_k <= b'_tk <= M b_k (0 < m_b, 0 < M; bias correction only enlarges b), "
               "V' = Sum_k b'_tk x_k^2, and a denominator D_t = phi_t(V') with phi_t > 0 and at most Phi on [m_b/M, 1] "
               "(covers (V' + eps1)^e + eps2 with e > 0: Adam's e = 1/2, Kronecker's e_left + e_right, and the factored "
               "variant's eps-inside form). With b >= 0 and b_0 > 0 and a diverging S, or b_j > 0 and a support failure (a_k != 0 = b_k), "
               "|N'| / phi_t(V') passes every bound at some t in T on a history with V' in [m_b/M, 1], the negation of "
               "(c)'s |N| / D <= C V^(1/2 - e) (V' in a compact positive range), at eps = 0 too (the step form, not Kronecker's executed one below). The support witness is a "
               "large gradient at the unsupported lag k and a unit-scaled one at the supported lag j. The core's verdicts "
               "(`Core.Time.stepBound_growing_unbounded`, `stepBound_unsupported_unbounded`, at constant betas) supply "
               "only b >= 0 and the diverging-S or support disjunct (the support verdict with some b_j > 0); the "
               "per-weight premises (m, m_b, M, phi, T) are the "
               "transform's. Bias-corrected Adam meets them (`Core.Time.stepBound_adam_unbounded`: on `adamDir`, a core "
               "growing or unsupported verdict for (ema beta1, ema beta2) makes |adamDir| exceed every bound over counts "
               "and histories, m = m_b = 1, M = 1/(1 - beta2), phi = sqrt + eps, at every eps >= 0). The refusal reads a "
               "matrix transform's step as this one-entry step where its second moment is the entry's (an entry "
               "EMA), on fresh roots (T) and, for Kronecker, eps > 0 (an executed 0 x inf on a rank-deficient L is NaN); "
               "that reading is the refusal's, not proved here. The refusal reads (e) only for a step of gradient "
               "degree 0 (e = 1/2): at other e a step bounded against the history's scale M^(1 - 2e) is O(1), though "
               "(e)'s witness holds there too. Plain weights are a' = a, b' = b; (f) S is monotone in "
               "the weights (|a| <= a', 0 < b' <= b): bias correction's majorant is uniform in t; (g) two numerator "
               "filters a1 + alpha a2 (alpha >= 0) have sqrt S <= sqrt S(a1) + alpha sqrt S(a2), the triangle "
               "inequality's constant (Minkowski); (h) Adam's instance: `Rules.Actions.adamDir` is the executed "
               "`Ops.adamUpdate` and |adamDir| <= `adamCS`, the constant S of its weights. "
               "Not covered: stochastic gradients, a statistic that is not a weighted sum of squares or |x|^p."),
    terms=(),
    lean_identity="""
(∀ (t : ℕ) (a b x : ℕ → ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  (∑ k ∈ Finset.range t, a k * x k) ^ 2
    ≤ (∑ k ∈ Finset.range t, a k ^ 2 / b k) * ∑ k ∈ Finset.range t, b k * x k ^ 2) ∧
(∀ (t : ℕ) (a b : ℕ → ℝ), (∀ k < t, 0 < b k) →
  (∑ k ∈ Finset.range t, a k * (a k / b k)) ^ 2
    = (∑ k ∈ Finset.range t, a k ^ 2 / b k) * ∑ k ∈ Finset.range t, b k * (a k / b k) ^ 2) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (ε : ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  ∀ (hf_nonnegative_eps : 0 ≤ ε),
  |(∑ k ∈ Finset.range t, a k * x k) / (Real.sqrt (∑ k ∈ Finset.range t, b k * x k ^ 2) + ε)|
    ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k)) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (ε e : ℝ), (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  ∀ (hf_nonnegative_eps : 0 ≤ ε), 0 < e →
  0 < ∑ k ∈ Finset.range t, b k * x k ^ 2 →
  |∑ k ∈ Finset.range t, a k * x k| / (∑ k ∈ Finset.range t, b k * x k ^ 2 + ε) ^ e
      ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k) * (∑ k ∈ Finset.range t, b k * x k ^ 2) ^ (1 / 2 - e) ∧
  |∑ k ∈ Finset.range t, a k * x k| / ((∑ k ∈ Finset.range t, b k * x k ^ 2) ^ e + ε)
      ≤ Real.sqrt (∑ k ∈ Finset.range t, a k ^ 2 / b k) * (∑ k ∈ Finset.range t, b k * x k ^ 2) ^ (1 / 2 - e)) ∧
(∀ (t : ℕ) (a b x : ℕ → ℝ) (p q : ℝ) (hd_holder_pair : p.HolderConjugate q),
  (∀ k < t, 0 ≤ b k) → (∀ k < t, a k ≠ 0 → 0 < b k) →
  |∑ k ∈ Finset.range t, a k * x k|
    ≤ (∑ k ∈ Finset.range t, |a k| ^ q * b k ^ (1 - q)) ^ (1 / q) * (∑ k ∈ Finset.range t, b k * |x k| ^ p) ^ (1 / p)) ∧
(∀ (a b : ℕ → ℝ) (a' b' : ℕ → ℕ → ℝ) (φ : ℕ → ℝ → ℝ) (T : Set ℕ) (m mb M Φ : ℝ), 0 < m → 0 < mb → 0 < M →
  ∀ (hf_step_refusal : ∀ k, 0 ≤ b k), (∀ n, ∃ t ∈ T, n ≤ t) →
  (∀ t ∈ T, ∀ k < t, m * a k ^ 2 ≤ a' t k * a k) → (∀ t ∈ T, ∀ k < t, mb * b k ≤ b' t k ∧ b' t k ≤ M * b k) →
  (∀ t ∈ T, ∀ v, mb / M ≤ v → v ≤ 1 → 0 < φ t v ∧ φ t v ≤ Φ) →
  ∀ (hf_step_refusal : (0 < b 0 ∧ ∀ B : ℝ, ∃ t, B < ∑ k ∈ Finset.range t, a k ^ 2 / b k) ∨
    ∃ k j, a k ≠ 0 ∧ b k = 0 ∧ 0 < b j),
  ∀ B : ℝ, ∃ t ∈ T, ∃ x : ℕ → ℝ, mb / M ≤ ∑ k ∈ Finset.range t, b' t k * x k ^ 2 ∧
    ∑ k ∈ Finset.range t, b' t k * x k ^ 2 ≤ 1 ∧
    B < |∑ k ∈ Finset.range t, a' t k * x k| / φ t (∑ k ∈ Finset.range t, b' t k * x k ^ 2)) ∧
(∀ (t : ℕ) (a a' b b' : ℕ → ℝ), (∀ k < t, |a k| ≤ a' k) → (∀ k < t, 0 < b' k) → (∀ k < t, b' k ≤ b k) →
  ∑ k ∈ Finset.range t, a k ^ 2 / b k ≤ ∑ k ∈ Finset.range t, a' k ^ 2 / b' k) ∧
(∀ (t : ℕ) (a₁ a₂ b : ℕ → ℝ) (α : ℝ), (∀ k < t, 0 < b k) → 0 ≤ α →
  Real.sqrt (∑ k ∈ Finset.range t, (a₁ k + α * a₂ k) ^ 2 / b k)
    ≤ Real.sqrt (∑ k ∈ Finset.range t, a₁ k ^ 2 / b k) + α * Real.sqrt (∑ k ∈ Finset.range t, a₂ k ^ 2 / b k)) ∧
(∀ (b1 b2 ε : ℝ) (g : ℕ → ℝ) (t : ℕ),
  Rules.Actions.adamDir b1 b2 ε g t = Ops.adamUpdate b1 b2 ε (fun k => g (k - 1)) t) ∧
(∀ (b1 b2 ε : ℝ) (hf_optimizer_betas : 0 ≤ b1) (hf_optimizer_betas : b1 < 1), 0 < b2 →
  ∀ (hf_optimizer_betas : b2 < 1) (hf_nonnegative_eps : 0 ≤ ε) (g : ℕ → ℝ) (t : ℕ) (hd_step_count : 1 ≤ t),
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
  ∀ (hr_memlp_two : ∀ j, MemLp (X j) 2 volume) (hr_measurable : ∀ j, AEStronglyMeasurable (W j) volume),
  (∀ j ω, |W j ω| ≤ b) →
  iIndepFun (fun j ω => (X j ω, W j ω)) →
  ∀ (hp_independence_across_positions_and_weak_correlation_in_a_trained_network :
    ∀ j, (∫ ω, W j ω * X j ω) ^ 2 ≤ b ^ 2 / P * ∫ ω, X j ω ^ 2),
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
               "ηm adamBound (the uniform majorant of `step_bound` (f), (h); claims.ADAM_STEP_BOUND), so ms(kf dW u) <= kf^2 qmu n^2 ms(u) "
               "(`bounded_matrix_action`). This is the engine's 'aligned' gain; the engine's 'sign' gain n^2/P + n is "
               "smaller for P > 1 positions and is NOT implied (it needs `sign_coherent_actions`' hypotheses). Several "
               "test graphs grow the positions (deep_modern_tied_pos of the behaviour dump, run with Adam; the *_pos "
               "models of tests/test_rulecheck_differential.py, test_param_geometry.py, test_claims_positivity.py; "
               "test_coherence.py, test_primitives.py): on those Adam's sign gain needs `sign_coherent_actions`' "
               "hypotheses, which are not derived for trained networks. "
               "Also with the Cauchy-Schwarz constant (`step_bound` (a), (h)): cB = Sum_{s <= t} S_s (a sum over the steps, not the sharp per-step constant) in place of adamBound "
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

CLAIMS = (BOUNDED_MATRIX_ACTION, MUON_OPERATOR_NORM, POWER_DIRECTION_BOUND, ADAM_CLOCK_BOUND, STEP_BOUND,
          SIGN_ROW_ACTION, SIGN_GAUSSIAN_MODEL,
          UPDATE_GAINS_COVER,
          ADAM_ACTIONS, SIGN_COHERENT_ACTIONS, MUON_ACTIONS, SGD_ACTIONS)

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
