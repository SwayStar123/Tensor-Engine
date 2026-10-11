"""Sign / Adam updates of a weight used at K > 1 positions (batch x sequence uses of one weight): the exact action in the
Gaussian positions model, the effective number of positions P_eff derived from the positions' covariance, and the
infinite-width statement. Engine finding 6 (`sign_coherent_actions`) rests on the coherence this area derives for the model.

Lean: statements generated into `formal/TensorEngine/Generated/AdamPositions.lean`; proofs in
`formal/TensorEngine/Proofs/AdamPositions.lean` (lemmas under `formal/TensorEngine/Proofs/AdamPositions/`).

The model (`Proofs/AdamPositions/Defs.lean`). A weight row i of a layer with n input coordinates is used at K positions
(the batch's samples times the sequence positions; its gradient is the sum over them, G_ij = Sum_k g_ki x_kj). At input
coordinate j the K positions' inputs are x_kj = <A_k, Z_j> with Z_j = (Z_j1, ..., Z_jR) independent N(0, 1) (any
covariance S = A A^T of the K inputs across positions has such an A), independent across j; g_k = g_ki are the row's K
backward signals. The sign step dW_ij = sign(G_ij) (Adam's first step with eps = 0; with eps the bounded s of
`positions_step_bound`) acts on the input of position q as Sum_j dW_ij x_qj. This is exactly the setting of the
Tensor Programs limit at a fixed number K of uses (fixed batch and positions, width -> infinity: coordinates iid across
j), for a Gaussian input; and for K growing with the width it is the exact finite-size law of the same model.

How this relates to `adam_batch.py`: there the weight is used at B inputs per step and the limit is the master theorem's
(`adam_batch_limit`: the update's action is a Gaussian-program functional Fs of the batch-mean gradient history). Positions
are further uses of the same weight (K = B x positions slots; with a loss that decouples across positions the AdamBatch
network IS this with B' = K), so `adam_batch_limit` gives the existence of the limit at any fixed K but not its
dependence on K (it is an abstract Fs, no closed form). This area gives the closed form for the Gaussian first step.
"""
from __future__ import annotations

from .core import PROBABILITY, Claim

AREA = "AdamPositions"
LEAN_IMPORTS = ("TensorEngine.Proofs.AdamPositions.Defs", "TensorEngine.Proofs.AdamPositions.General",
                "TensorEngine.Proofs.AdamPositions.Linear", "TensorEngine.Proofs.AdamPositions.Structure",
                "TensorEngine.Proofs.AdamPositions.Witness")
EXTRA_THEOREMS: tuple[str, ...] = (
    "AdamPositions.stein_lin", "AdamPositions.stein_sign", "AdamPositions.sign_positions_second_moment",
    "AdamPositions.sign_positions_lln", "AdamPositions.positions_second_moment",
    "AdamPositions.positions_second_moment_le", "AdamPositions.sign_gain_theta", "AdamPositions.witness_two_positions",
    "AdamPositions.sum_abs_sub_card_mul_eps_le_sum_mul_adamFirst",
    "AdamPositions.integral_sq_lin_mul_lin", "AdamPositions.linear_positions",
    "AdamPositions.tested_use_action_cancellation")


def _l(text: str) -> str:
    """Lean text with `§` standing for the namespace `AdamPositions.`."""
    return text.replace("§", "AdamPositions.")


_MODEL = ("Model (`AdamPositions`): n input coordinates, K positions, R independent N(0, 1) noise variables Z_jl per "
          "coordinate (`StdNoise (Z j)`: independent and standard Gaussian; the vectors Z_j independent across j, "
          "`iIndepFun (fun j ω l => Z j l ω)`); position k's input at coordinate j is x_kj = `lin (A k) (Z j)` = "
          "Sum_l A_kl Z_jl, so the positions' covariance is S = `gram A` (S_kk' = Sum_l A_kl A_k'l); the row's backward "
          "signals g_k give the summed gradient entry G_j = Sum_k g_k x_kj = <Aᵀ g, Z_j>. γ = `posGamma A g q` = "
          "Cov(x_qj, G_j) = Sum_k g_k S_qk and w = `posVar A g` = Var G_j = Sum_kk' g_k g_k' S_kk'. ")

POSITIONS_STEIN = Claim(
    name="positions_stein",
    used_by=("`positions_sign_action` and `positions_step_bound` (the coherent part of a step on a summed gradient); "
             "generalises `sign_stein_identity` from the pair (c X + R) to any jointly Gaussian pair"),
    statement=("Stein's identity for linear functionals of standard Gaussians. Z_1..Z_R independent N(0, 1), a, b ∈ ℝ^R "
               "with |a|² = Sum a_l² ≠ 0, G = <a, Z>, X = <b, Z> (the summed gradient entry and a test input): for every "
               "measurable s with |s| ≤ 1, E[X s(G)] = (<a, b> / |a|²) E[G s(G)]; for s = sign, E[X sign G] = "
               "sqrt(2/π) <a, b> / |a|. Proof: X = c G + W with c = <a, b>/|a|²; W = <b − c a, Z> is jointly Gaussian "
               "with G and uncorrelated with it, hence independent, with mean zero (Mathlib's `HasGaussianLaw` "
               "independence criterion). No condition on how G and X are related beyond joint Gaussianity (a "
               "degenerate G ≡ c X is allowed). Approximation: Gaussian inputs. For non-Gaussian features (a ReLU's "
               "output has a nonzero mean) the identity is replaced by the coherence of the feature mean: the positions' "
               "covariance S carries it (a shared mean component is a common noise term in A, giving P_eff = 1 for "
               "fully shared positions)."),
    terms=(),
    lean_identity=PROBABILITY + _l("""
  {R : ℕ} (Z : Fin R → Ω → ℝ), §StdNoise Z → ∀ (a b : Fin R → ℝ), ∑ l, a l * a l ≠ 0 →
    (∀ s : ℝ → ℝ, Measurable s → (∀ x, |s x| ≤ 1) →
      ∫ ω, §lin b Z ω * s (§lin a Z ω)
        = ((∑ l, a l * b l) / ∑ l, a l * a l) * ∫ ω, §lin a Z ω * s (§lin a Z ω)) ∧
    ∫ ω, §lin b Z ω * Real.sign (§lin a Z ω)
      = Real.sqrt (2 / Real.pi) * (∑ l, a l * b l) / Real.sqrt (∑ l, a l * a l)
"""),
)

POSITIONS_SIGN_ACTION = Claim(
    name="positions_sign_action",
    used_by=("`sign_coherent_actions` (rules.update_gains 'sign'): the model satisfies its row-wise hypotheses with "
             "equality and P = (π/2) P_eff; `sign_update_coherence` for K > 1 positions"),
    statement=(_MODEL + "Sign update dW_ij = sign(G_ij) (Adam's first step at ε = 0), acting on the input of position q: "
               "(1) Exact, every n, K, R and every A, g with w ≠ 0: E (Sum_j x_qj sign G_j)² = n (n − 1) (2/π) γ²/w + "
               "n S_qq (S_qq = `gram A q q`); the two terms are the coherent part and the O(1) fluctuation of "
               "`sign_update_coherence`. (2) Per coordinate, the weak-correlation hypothesis of `sign_row_action` "
               "with equality: (E x_qj sign G_j)² = (2/π) γ²/w = (1/P) E x_qj² with "
               "P = (π/2) S_qq w/γ² = (π/2) P_eff, where P_eff := S_qq w / γ² is the effective number of positions "
               "(this is the definition the findings use, 1/P_eff = <c²>, c = the share of the summed gradient that "
               "x_q's own gradient accounts for; `positions_effective` for its values). (3) The infinite-width "
               "statement: the average over the n coordinates converges to the coherent mean μ = sqrt(2/π) γ/sqrt(w) in "
               "mean square with the exact error E ((Sum_j x_qj sign G_j)/n − μ)² = (S_qq − μ²)/n (n > 0): at fixed K, "
               "A, g the action is n μ + O(√n), exactly the TP limit (the coordinates are iid across j). Approximations: "
               "Gaussian inputs, coordinates iid across j, the row's backward signals g fixed (independent of the "
               "coordinates' noise: the leave-one-out step of Tensor Programs), one step (Adam's first, or any step whose "
               "direction is fixed across steps up to a scalar schedule, `sign_update_coherence`). NOT covered: gradient "
               "directions that change between steps (EMA mixing of different examples; that this acts like a larger "
               "P_eff is a hypothesis), and non-Gaussian inputs."),
    terms=(),
    lean_identity=PROBABILITY + _l("""
  {n R K : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ),
  (∀ j, §StdNoise (Z j)) → iIndepFun (fun j ω l => Z j l ω) → §posVar A g ≠ 0 →
  (∫ ω, (∑ j, §lin (A q) (Z j) ω * Real.sign (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
      = n * (n - 1) * ((2 / Real.pi) * §posGamma A g q ^ 2 / §posVar A g) + n * §gram A q q) ∧
  (∀ j, (∫ ω, §lin (A q) (Z j) ω * Real.sign (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
      = (2 / Real.pi) * §posGamma A g q ^ 2 / §posVar A g) ∧
  (0 < n →
    ∫ ω, ((∑ j, §lin (A q) (Z j) ω * Real.sign (∑ k, g k * §lin (A k) (Z j) ω)) / n
        - Real.sqrt (2 / Real.pi) * §posGamma A g q / Real.sqrt (§posVar A g)) ^ 2
      = (§gram A q q - (2 / Real.pi) * §posGamma A g q ^ 2 / §posVar A g) / n)
"""),
)

POSITIONS_STEP_BOUND = Claim(
    name="positions_step_bound",
    used_by="Supporting Gaussian model lemma for bounded steps, including damped Adam; no computational reader",
    statement=(_MODEL + "A step dW_ij = s(G_ij) with s measurable, |s| ≤ 1 (the sign; Adam's first step with damping "
               "`adamFirst ε` x = x/(|x| + ε), ε > 0; the entry bound 1 stands for the O(1) step size of the engine's "
               "rule): (1) exact, E (Sum_j x_qj s(G_j))² = n (n − 1) ((γ/w) m_s)² + Sum_j E (x_qj s(G_j))², where "
               "m_s = `coherentMean s w` = ∫ x s(x) dN(0, w) (Stein: E x_qj s(G_j) = (γ/w) m_s for every j); "
               "(2) |m_s| ≤ E|G| = sqrt(2/π) sqrt(w) (since |x s(x)| ≤ |x|) and E (x_qj s(G_j))² ≤ S_qq, so "
               "E (Sum_j x_qj s(G_j))² ≤ n (n − 1) (2/π) γ²/w + n S_qq, the sign's value: damping, momentum "
               "averaging that keeps |s| ≤ 1 and any other bounded step can only dilute the coherence; (3) pointwise, "
               "|x| - epsilon <= x adamFirst(epsilon,x), so its actual Gaussian coherent mean is at least "
               "sqrt(2/pi) sqrt(w) - epsilon; for Adam's "
               "damped first step the gradient coherent mean is nonnegative; the tested-use mean is (γ/w) m_s. "
               "Its coherence magnitude is |γ|/sqrt(w) = sqrt(S_qq)/sqrt(P_eff) when γ ≠ 0. "
               "The Gaussian lower bound is positive when ε < sqrt(2/π) sqrt(w). Finite-entry pairing does not "
               "ensure tested-use action; the two-coordinate cancellation witness requires a separate joint-law "
               "assumption."),
    terms=(),
    lean_identity=PROBABILITY + _l("""
  {n R K : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ),
  (∀ j, §StdNoise (Z j)) → iIndepFun (fun j ω l => Z j l ω) → §posVar A g ≠ 0 → 0 < n →
  (∀ s : ℝ → ℝ, Measurable s → (∀ x, |s x| ≤ 1) →
    (∫ ω, (∑ j, §lin (A q) (Z j) ω * s (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
        = n * (n - 1) * ((§posGamma A g q / §posVar A g) * §coherentMean s (§posVar A g)) ^ 2
          + ∑ j, ∫ ω, (§lin (A q) (Z j) ω * s (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2) ∧
    (∫ ω, (∑ j, §lin (A q) (Z j) ω * s (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
        ≤ n * (n - 1) * ((2 / Real.pi) * §posGamma A g q ^ 2 / §posVar A g) + n * §gram A q q)) ∧
  (∀ ε : ℝ, 0 < ε → (∀ x, |x| - ε ≤ x * §adamFirst ε x) ∧
    Real.sqrt (2 / Real.pi) * Real.sqrt (§posVar A g) - ε
      ≤ §coherentMean (§adamFirst ε) (§posVar A g) ∧
    (ε < Real.sqrt (2 / Real.pi) * Real.sqrt (§posVar A g) →
      0 < §coherentMean (§adamFirst ε) (§posVar A g)) ∧
    0 ≤ §coherentMean (§adamFirst ε) (§posVar A g) ∧
    ∫ ω, (∑ j, §lin (A q) (Z j) ω * §adamFirst ε (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
      ≤ n * (n - 1) * ((2 / Real.pi) * §posGamma A g q ^ 2 / §posVar A g) + n * §gram A q q)
"""),
)

POSITIONS_LINEAR_STEP = Claim(
    name="positions_linear_step",
    used_by=("`rules.update_gains` 'sign' / `Elementwise.action_ratio`: verifies that the same P_eff coherence dilution "
             "holds in Adam's epsilon-dominant linear regime; it does not compute a trained network's P_eff"),
    statement=(_MODEL + "The unbounded linear step `linearFirst epsilon G = G/epsilon`, Adam's epsilon-dominant "
               "linearisation (not the executed damped update at finite epsilon), has exact Gaussian laws for every "
               "epsilon != 0, without assuming w != 0. Per coordinate, E[X_q G/epsilon] = gamma/epsilon and "
               "E[(X_q G/epsilon)^2] = (S_qq w + 2 gamma^2)/epsilon^2 (Isserlis' fourth-moment term). Across n "
               "independent coordinates, E[(Sum_j X_qj G_j/epsilon)^2] = "
               "(n S_qq w + n(n+1) gamma^2)/epsilon^2, and the averaged action has exact mean-square error "
               "(S_qq w + gamma^2)/(n epsilon^2). Thus the coherent-to-entry ratio is gamma^2/(S_qq w) = "
               "1/P_eff when those quantities are nonzero: the engine's exponent is unchanged from the bounded "
               "regime. Assumptions that may fail in training are Gaussian inputs, iid width coordinates, and fixed "
               "backward signals independent of their coordinate noise; this is a one-step, fixed-K model, not a "
               "multi-step or trained-network theorem."),
    terms=(),
    lean_identity=PROBABILITY + _l("""
  {n R K : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K) (Z : Fin n → Fin R → Ω → ℝ),
  (∀ j, §StdNoise (Z j)) → iIndepFun (fun j ω l => Z j l ω) → ∀ ε : ℝ, ε ≠ 0 →
  (∀ j, ∫ ω, §lin (A q) (Z j) ω * §linearFirst ε
      (∑ k, g k * §lin (A k) (Z j) ω) = §posGamma A g q / ε) ∧
  (∀ j, ∫ ω, (§lin (A q) (Z j) ω * §linearFirst ε
      (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
    = (§gram A q q * §posVar A g + 2 * §posGamma A g q ^ 2) / ε ^ 2) ∧
  (∫ ω, (∑ j, §lin (A q) (Z j) ω * §linearFirst ε
      (∑ k, g k * §lin (A k) (Z j) ω)) ^ 2
    = (n * §gram A q q * §posVar A g + n * (n + 1) * §posGamma A g q ^ 2) / ε ^ 2) ∧
  (0 < n → ∫ ω, ((∑ j, §lin (A q) (Z j) ω * §linearFirst ε
      (∑ k, g k * §lin (A k) (Z j) ω)) / n - §posGamma A g q / ε) ^ 2
    = (§gram A q q * §posVar A g + §posGamma A g q ^ 2) / (n * ε ^ 2))
"""),
)

POSITIONS_EFFECTIVE = Claim(
    name="positions_effective",
    used_by=("`Graph(positions=...)` / `rules.update_gains` 'sign': what the engine's P_eff is; "
             "`SIGN_UPDATE_COHERENCE`'s exponent reading max(fan_in − P_eff/2, fan_in/2)"),
    statement=("P_eff = S_qq w/γ² (`positions_sign_action`) as a functional of the positions' covariance S and the "
               "backward signals g, for the model's `gram`, `posGamma`, `posVar`. (a) Cauchy-Schwarz: γ² ≤ S_qq w for "
               "every A, g, q: 1/P_eff = γ²/(S_qq w) ≤ 1, so P_eff ≥ 1 (equality iff the summed gradient is "
               "perfectly correlated with x_q) and the coherent fraction is at most 2/π. There is no upper bound "
               "by the number K of positions: a test position whose own backward signal is small against the others' "
               "has P_eff >> K (its update is incoherent), so P_eff is the energy share of x_q's own gradient, "
               "not a count. (b) Independent positions (S = I, `idMat`): γ = g_q, w = Sum_k g_k², S_qq = 1; with "
               "equal backward signals γ² K = S_qq w, i.e. P_eff = K (the batch x positions count of the engine's "
               "default reading). (c) Equally correlated positions (unit variance, pairwise correlation ρ ∈ [0, 1], "
               "`equiMat`, backward signals all equal): γ = 1 + (K − 1) ρ, w = K (1 + (K − 1) ρ), S_qq = 1, so "
               "P_eff = K / (1 + (K − 1) ρ) ∈ [1, K], P_eff ≤ 1/ρ: it SATURATES at 1/ρ however many positions "
               "are summed (the effective sample size of correlated positions); this is the closed form behind the "
               "saturation measured for HDiT (findings 2026-09-30: P_eff levels off by width 512-1024). (d) Size "
               "certificate: for n ≥ 2, S ≥ 0 and c = γ²/w ≥ 0 (c = S/P_eff), (1/π)(n S + n² c) ≤ n (n − 1)(2/π) c + n S ≤ "
               "n S + n² c: the exact gain² of (1) is within the factor π of the engine's diluted gain S (n + n²/P_eff) "
               "for every n, P_eff, so its exponent reading is the engine's max(f − p/2, f/2) (n = N^f, P_eff = "
               "N^p). Not a statement about which P_eff a trained network has (a data / training property, a structural "
               "input of the theory; the model gives it for Gaussian inputs with a given covariance)."),
    terms=(),
    lean_identity=_l("""
(∀ {K R : ℕ} (A : Fin K → Fin R → ℝ) (g : Fin K → ℝ) (q : Fin K),
    §posGamma A g q ^ 2 ≤ §gram A q q * §posVar A g) ∧
(∀ (K : ℕ) (g : Fin K → ℝ) (q : Fin K),
    §posGamma (§idMat K) g q = g q ∧ §posVar (§idMat K) g = ∑ k, g k ^ 2 ∧ §gram (§idMat K) q q = 1) ∧
(∀ (K : ℕ) (c : ℝ) (q : Fin K),
    §posGamma (§idMat K) (fun _ => c) q ^ 2 * K = §gram (§idMat K) q q * §posVar (§idMat K) (fun _ => c)) ∧
(∀ (K : ℕ) (ρ : ℝ), 0 ≤ ρ → ρ ≤ 1 → ∀ q : Fin K,
    §posGamma (§equiMat K ρ) (fun _ => 1) q = 1 + (K - 1) * ρ ∧
    §posVar (§equiMat K ρ) (fun _ => 1) = K * (1 + (K - 1) * ρ) ∧ §gram (§equiMat K ρ) q q = 1) ∧
(∀ (K : ℕ) (ρ : ℝ), 1 ≤ K → 0 < ρ → ρ ≤ 1 →
    1 ≤ (K : ℝ) / (1 + (K - 1) * ρ) ∧ (K : ℝ) / (1 + (K - 1) * ρ) ≤ K ∧ (K : ℝ) / (1 + (K - 1) * ρ) ≤ 1 / ρ) ∧
(∀ (n : ℕ), 2 ≤ n → ∀ S c : ℝ, 0 ≤ S → 0 ≤ c →
    (1 / Real.pi) * (n * S + n ^ 2 * c) ≤ n * (n - 1) * ((2 / Real.pi) * c) + n * S ∧
    n * (n - 1) * ((2 / Real.pi) * c) + n * S ≤ n * S + n ^ 2 * c)
"""),
)

POSITIONS_WITNESS = Claim(
    name="positions_witness",
    used_by="non-vacuity of `positions_sign_action` / `positions_step_bound` (their hypotheses are satisfiable for every n, R)",
    statement=("For every number n of input coordinates and noise dimension R there is a probability space (the product "
               "of n x R standard Gaussians, `NoiseSpace n R`, coordinates `noise n R j l ω = ω j l`) on which the "
               "hypotheses hold: `StdNoise (noise n R j)` for every j and the vectors independent across j. On it, with "
               "two independent positions (A = identity, g = (1, 1), q = 0, so γ = 1, w = 2, P_eff = 2), the "
               "headline identity reads E (Sum_j Z_j0 sign(Z_j0 + Z_j1))² = n (n − 1)/π + n for every n (the "
               "instance of `positions_sign_action` (1), proved from it). The identities have no size hypothesis "
               "(they hold at every n, K, R), so the witness is along every ray of n."),
    terms=(),
    lean_identity=_l("""
∀ n R : ℕ, (∀ j : Fin n, §StdNoise (§noise n R j)) ∧
    iIndepFun (fun j (ω : §NoiseSpace n R) l => §noise n R j l ω) ∧
    (R = 2 → ∫ ω : §NoiseSpace n 2, (∑ j, §lin (§idMat 2 0) (§noise n 2 j) ω *
        Real.sign (∑ k, (fun _ : Fin 2 => (1 : ℝ)) k * §lin (§idMat 2 k) (§noise n 2 j) ω)) ^ 2
      = n * (n - 1) * (1 / Real.pi) + n)
"""),
)

CLAIMS = (POSITIONS_STEIN, POSITIONS_SIGN_ACTION, POSITIONS_STEP_BOUND, POSITIONS_LINEAR_STEP,
          POSITIONS_EFFECTIVE, POSITIONS_WITNESS)
