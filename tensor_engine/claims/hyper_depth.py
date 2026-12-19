"""Multi-stream depth claims (`Proofs/HyperDepth/`): the executed Sinkhorn mixer leaks mass, so the executed
`Ops.hyperUpdate` stack contracts in the sup norm; under bounded logits its column defect is at most 4 exp(8 H) eps,
which, with an assumed contraction and stream radius, bounds disagreement and (given a derivative bound) feedback."""
from __future__ import annotations

from .core import Bounds, Claim, claim_exports

AREA = "HyperDepth"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops.Sinkhorn", "TensorEngine.Proofs.HyperDepth.Stack")
# a lazy doubly stochastic mixer (not Sinkhorn: zero column defect) with the mixer's scale derivative instantiates the
# generic stack lemmas; zero logits instantiate the executed disagreement bound with a nonzero defect term
EXTRA_THEOREMS: tuple[str, ...] = ("HyperDepth.depth_scaled_stack_witness", "HyperDepth.sinkhorn_zero_logit_witness")

SINKHORN_LEAKAGE = Claim(
    name="sinkhorn_leakage",
    used_by=("a special case of the \"Sinkhorn leakage over depth\" assumption (defn/alternating.py `_leakage`, "
             "iters >= 2); no rule reads it"),
    statement=("For at least two iterations and any logits, every column sum of the executed mixer is at most "
               "n/(n+eps), so each column leaks at least eps/(n+eps) of a copy-constant stream."),
    terms=(),
    lean_identity="""
∀ {n iters : ℕ} {eps : ℝ}, ∀ (hr_at_least_one_term : 1 ≤ n), ∀ (hf_leakage_epsilon : 0 < eps),
  ∀ (hf_leakage_rounds : 2 ≤ iters), ∀ (Z : Fin n → Fin n → ℝ) (j : Fin n),
  ∑ i, Ops.sinkhorn iters eps Z i j ≤ (n : ℝ) / (n + eps)
""",
)

SINKHORN_STACK_SUP = Claim(
    name="sinkhorn_stack_sup",
    used_by=("a special case of the \"Sinkhorn leakage over depth\" assumption (defn/alternating.py `_leakage`, "
             "its \"only if\"); no rule reads it"),
    statement=("Executed stack: with mixers Ops.sinkhorn iters eps Z_l (eps > 0, iters >= 2, any logits) the "
               "sup norm of the streams obeys |X_l| <= q^l |X_0| + sum_{j<l} q^(l-1-j) |write_j|, "
               "q = n/(n+eps), and, writes bounded by W, |X_l| <= q^l |X_0| + W (n+eps)/eps. So "
               "the stream collapses once eps L / n -> infinity and W n / eps -> 0 (any depth-scaled "
               "write at fixed eps, not if eps shrinks with depth); the factor is large: (n+eps)/eps ~ 4.0e6 at the "
               "default eps = 1e-6 with n = 4 streams (mHC), and the bound halves a write-free stream in "
               "ln 2 / ln(1+eps/n) ~ 2.8e6 blocks; executed column sums measure 1 - eps (|Z| <= 1, float64), not "
               "n/(n+eps), so a copy-constant stream halves about n = 4 times sooner (~6.9e5 blocks)."),
    terms=(),
    lean_identity="""
(∀ {n d iters : ℕ} {eps σ : ℝ}, ∀ (hf_leakage_epsilon : 0 < eps), ∀ (hf_leakage_rounds : 2 ≤ iters),
  ∀ (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ),
    ∀ (hd_layer_step : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)),
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ +
      ∑ j ∈ Finset.range l, ((n : ℝ) / (n + eps)) ^ (l - 1 - j) * ‖fun k r => σ * (c j k * b j r)‖) ∧
  (∀ {n d iters : ℕ} {eps σ : ℝ}, ∀ (hf_leakage_epsilon : 0 < eps), ∀ (hf_leakage_rounds : 2 ≤ iters),
    ∀ (Z : ℕ → Fin n → Fin n → ℝ)
    (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (W : ℝ),
    ∀ (hd_layer_step : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)),
    (∀ j, ‖fun k r => σ * (c j k * b j r)‖ ≤ W) →
    ∀ l, ‖X l‖ ≤ ((n : ℝ) / (n + eps)) ^ l * ‖X 0‖ + W * ((n + eps) / eps))
""",
)

SINKHORN_STACK_CONSENSUS = Claim(
    name="sinkhorn_stack_consensus",
    conditional_on=("the feedback operator's norm bound (not from the Sinkhorn Jacobian)",),
    used_by="nothing reads it",
    statement=("Executed stack, bounded logits |Z| <= H with 4 exp(8 H) eps <= 1, iters >= 2: every column sum of "
               "Ops.sinkhorn is within delta = 4 exp(8 H) eps of one (proved from SINKHORN_EXECUTED's pre-final "
               "floor); at eps = 1e-6 the hypothesis allows H <= ln(1/(4 eps))/8 ~ 1.55, where delta ~ 1 and the "
               "bound is vacuous; delta <= 0.01 needs H <= ln(0.01/(4 eps))/8 ~ 0.98. "
               "If the mixers' transposes contract zero-sum vectors by 1 - g h_beta (assumed, undischarged: "
               "sinkhorn_entries_uniform's entry floor gives a Doeblin contraction in the oscillation norm, not "
               "this l2 one), the streams' sup norm stays <= R and centred writes are <= h_gamma W0, the "
               "disagreement obeys pointwise and depth-summed bounds with per-block forcing "
               "h_gamma W0 + sqrt(n d) delta R. The defect term is O(eps) only if R = O(1) comes from elsewhere: "
               "SINKHORN_STACK_SUP's radius ~ |X_0| + W (n+eps)/eps makes delta R ~ 4 exp(8 H) W (n+eps), O(W) and "
               "eps-free. Given an arbitrary Dm with zero column sums and operator norm DM alpha h_beta on zero-sum "
               "vectors (hop; not derived from the Sinkhorn Jacobian), the summed feedback through Dm is at most "
               "DM alpha / g times the summed bound. Witness (HyperDepth.sinkhorn_zero_logit_witness): at zero logits "
               "the executed mixer has equal entries, so it annihilates zero-sum vectors (the contraction holds for "
               "any g h_beta <= 1), its column defect is >= eps/(n+eps) > 0, and with a centred nonzero write and "
               "SINKHORN_STACK_SUP's radius the forcing sqrt(n d) 4 eps R is positive."),
    terms=(),
    lean_identity="""
(∀ {n iters : ℕ} {eps H : ℝ}, ∀ (hr_at_least_one_term : 1 ≤ n), 2 ≤ iters →
  ∀ (hf_sinkhorn_epsilon : 0 ≤ eps), 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : Fin n → Fin n → ℝ), (∀ i j, |Z i j| ≤ H) →
    ∀ j, |∑ i, Ops.sinkhorn iters eps Z i j - 1| ≤ 4 * Real.exp (8 * H) * eps) ∧
  (∀ {n d iters : ℕ} (L : ℕ) {eps H : ℝ}, ∀ (hr_at_least_one_term : 1 ≤ n), 2 ≤ iters →
    ∀ (hf_sinkhorn_epsilon : 0 ≤ eps), 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
      (σ g hβ hγ W0 R : ℝ),
    (∀ l i j, |Z l i j| ≤ H) → 0 < g → 0 < hβ → g * hβ ≤ 1 → 0 ≤ W0 → 0 ≤ hγ → (∀ l, ‖X l‖ ≤ R) →
    ∀ (hd_layer_step : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)),
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) →
    (∀ l (hd_layer_index : l ≤ L), HyperDepth.frob (HyperDepth.dev (X l)) ≤ (1 - g * hβ) ^ l * HyperDepth.frob (HyperDepth.dev (X 0)) +
        (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R)) / (g * hβ)) ∧
      hβ * ∑ l ∈ Finset.range L, HyperDepth.frob (HyperDepth.dev (X l)) ≤
        (HyperDepth.frob (HyperDepth.dev (X 0)) +
          L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))) / g) ∧
  (∀ {n d iters : ℕ} (L : ℕ) {eps H : ℝ}, ∀ (hr_at_least_one_term : 1 ≤ n), 2 ≤ iters →
    ∀ (hf_sinkhorn_epsilon : 0 ≤ eps), 4 * Real.exp (8 * H) * eps ≤ 1 →
    ∀ (Z : ℕ → Fin n → Fin n → ℝ) (X : ℕ → Fin n → Fin d → ℝ) (Dm : ℕ → Fin n → Fin n → ℝ)
      (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ) (σ g hβ hγ W0 R DM α : ℝ),
    (∀ l i j, |Z l i j| ≤ H) → 0 < g → 0 < hβ → g * hβ ≤ 1 → 0 ≤ DM * α → (∀ l, ‖X l‖ ≤ R) →
    ∀ (hd_layer_step : ∀ l, X (l + 1) = Ops.hyperUpdate σ (X l) (Ops.sinkhorn iters eps (Z l)) (c l) (b l)),
    (∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Ops.sinkhorn iters eps (Z l) j k * v j) ^ 2 ≤ (1 - g * hβ) ^ 2 * ∑ j, v j ^ 2) →
    (∀ l, |σ| * Real.sqrt (∑ k, (c l k - (n : ℝ)⁻¹ * ∑ j, c l j) ^ 2) *
      Real.sqrt (∑ r, b l r ^ 2) ≤ hγ * W0) →
    (∀ l k, ∑ j, Dm l j k = 0) →
    ∀ (hp_the_feedback_operator_s_norm_bound_not_from_the_sinkhorn_jacobian_ :
      ∀ l (v : Fin n → ℝ), ∑ j, v j = 0 →
      ∑ k, (∑ j, Dm l j k * v j) ^ 2 ≤ (DM * α * hβ) ^ 2 * ∑ j, v j ^ 2),
    ∑ l ∈ Finset.range L, HyperDepth.frob (fun k r => ∑ j, Dm l j k * X l j r) ≤
      (DM * α / g) * (HyperDepth.frob (HyperDepth.dev (X 0)) +
        L * (hγ * W0 + Real.sqrt n * Real.sqrt d * (4 * Real.exp (8 * H) * eps * R))))
""",
)

SINKHORN_ROW_DEFECT = Claim(
    name="sinkhorn_row_defect",
    bounds=Bounds.UPPER,
    conditional_on=("each round's step on the row sums' Hilbert distance to 1, from Birkhoff's contraction of "
                    "Hilbert's projective metric by tanh(Delta/4) (Birkhoff 1957, Bushell 1973), not formalised",),
    used_by="defn.alternating.retention_terms, the row sums' defect delta it returns",
    statement=("The executed Sinkhorn's row sums (`torch_ops.sinkhorn`: softmax + eps, column step, iters - 1 (row, "
               "column) rounds, + eps in each denominator) under |Z| <= H with 4 exp(8 H) eps <= 1. Softmax + eps "
               "entries' cross ratios are at most exp(4 H), so the projective diameter of the kernel, and of every "
               "diagonal scaling of it, is Delta <= 4 H and positive maps by it contract Hilbert's metric d by "
               "q = tanh(H) (Birkhoff 1957, Bushell 1973). With D_t = d(row sums after round t, 1) (D_0: after the "
               "initial column step), D_0 <= 4 H q (the kernel's rows sum alike, its column sums lie within "
               "exp(+-2 H)), and each round gives D_(t+1) <= q (q D_t + g) + g, g = log(1 + eps / m), "
               "m = 1 / (4 exp(8 H)) (SINKHORN_EXECUTED's pre-step floor: a step's +eps moves its scaling by at most "
               "that factor, and adding a constant to a positive vector never increases its distance to 1). Proved "
               "here: that recursion gives D_t <= q^(2 t) D_0 + g (1 - q^(2 t)) / (1 - q) (t = iters - 1 for the "
               "executed op); and positive r with every ratio r_i / r_j <= exp(d) and sum in [(1 - e) n, n] (the "
               "final column sums, e = eps / (m + eps)) has 1 - e <= exp(d) r_j and r_j <= exp(d), so every row sum "
               "lies within delta = max(exp(d) - 1, 1 - (1 - e) exp(-d)) of 1."),
    terms=(),
    lean_identity="""
(∀ (q g D0 : ℝ) (D : ℕ → ℝ), 0 ≤ q → q < 1 → ∀ (hd_initial_bound : D 0 ≤ D0),
    ∀ (hp_each_round_s_step_on_the_row_sums_hilbert_distance_to_1_from_birkhoff_s_contraction_of_hilbert_s_projective_metric_by_tanh_delta_4_birkhoff_1957_bushell_1973_not_formalised :
      ∀ t, D (t + 1) ≤ q * (q * D t + g) + g),
    ∀ t, D t ≤ q ^ (2 * t) * D0 + g * (1 - q ^ (2 * t)) / (1 - q)) ∧
  (∀ (n : ℕ) (r : Fin n → ℝ) (d e : ℝ), ∀ (hr_at_least_one_term : 0 < n),
    (∀ i j, r i ≤ Real.exp d * r j) → (1 - e) * n ≤ ∑ i, r i → ∑ i, r i ≤ n →
    ∀ j, 1 - e ≤ Real.exp d * r j ∧ r j ≤ Real.exp d)
""",
)

STREAM_MEAN_RETENTION = Claim(
    name="stream_mean_retention",
    bounds=Bounds.LOWER,
    conditional_on=("the averaged bounds of one block: E||mean Y||^2 from the pointwise ||mean Y|| >= r_bar ||mu|| - "
                    "delta sqrt(S / n), E S' from ||D'|| <= sqrt(n) e ||mu|| + tau sqrt(S), and the centred write's "
                    "cross terms vanishing in expectation; their pointwise parts are not formalised",),
    used_by="defn.alternating.mean_retention, the per-block share rho it returns",
    statement=("One block Y_k = sum_j M_jk X_j + s c_k b of streams X = 1 mu^T + D (S = ||D||_F^2) mixed by the "
               "executed Sinkhorn under |Z| <= H: its row sums are within delta of 1 (SINKHORN_ROW_DEFECT), its "
               "column sums in [1 - e, 1), n times its least entry alpha >= m (SINKHORN_EXECUTED), so M^T = "
               "(alpha / n) J + N with N >= 0 and the centring P has ||P M^T P|| <= sqrt(||N||_1 ||N||_inf) <= tau = "
               "sqrt((1 - m) (1 + delta - m)). The mean reads the row sums: mean Y = r_bar mu + (1/n) "
               "(r - r_bar 1)^T D and ||r - r_bar 1|| <= ||r - 1|| <= sqrt(n) delta, so ||mean Y|| >= (1 - delta) ||mu|| - delta "
               "sqrt(S / n); ||D'|| <= sqrt(n) e ||mu|| + tau sqrt(S). A write b odd in a fresh draw that X, M and c "
               "are not computed from, with c_k >= 0 (sum_k (c_k - c_bar)^2 <= n (n - 1) c_bar^2), adds W to "
               "E||mean||^2 and at most n (n - 1) W to E S. Proved here: (1 - phi) a^2 - (1/phi - 1) b^2 <= y^2 for "
               "y >= a - b, y >= 0 (stated times phi); with E S <= K E||mu||^2, K >= n (n - 1), and (1 + theta) "
               "tau^2 K + (1 + 1/theta) n e^2 <= K rho, rho = (1 - phi) (1 - delta)^2 - (1/phi - 1) delta^2 K / n, "
               "the block keeps E||mean||^2 >= rho times its input's and E S <= K E||mean||^2, so over L blocks from "
               "a start with E S <= K E||mu||^2 (exact copies, S = 0, or the output of blocks keeping it) it keeps "
               "rho^L; and at K = n x^2, phi = delta x / (1 - delta), "
               "theta = e / (tau x) (delta, e, tau > 0) with tau + e / x <= 1 - delta - delta x those hypotheses hold "
               "and rho = (1 - delta - delta x)^2, the engine's closed form at x = sqrt(n - 1)."),
    terms=(),
    lean_identity="""
(∀ (a b φ y : ℝ), 0 ≤ a → 0 ≤ b → 0 < φ → φ ≤ 1 → a - b ≤ y → 0 ≤ y →
    φ * ((1 - φ) * a ^ 2) - (1 - φ) * b ^ 2 ≤ φ * y ^ 2) ∧
  (∀ (n K τ e δ φ θ ρ a s a' s' W : ℝ), ∀ (hr_at_least_one_term : 1 ≤ n), 0 < φ → φ ≤ 1 → 0 < θ → 0 ≤ a → 0 ≤ W →
    n * (n - 1) ≤ K → s ≤ K * a →
    ∀ (hd_retention_parameters : ρ = (1 - φ) * (1 - δ) ^ 2 - (1 / φ - 1) * (δ ^ 2 * K / n)),
    ∀ (hp_the_averaged_bounds_of_one_block_e_mean_y_2_from_the_pointwise_mean_y_r_bar_mu_delta_sqrt_s_n_e_s_from_d_sqrt_n_e_mu_tau_sqrt_s_and_the_centred_write_s_cross_terms_vanishing_in_expectation_their_pointwise_parts_are_not_formalised :
      (1 - φ) * (1 - δ) ^ 2 * a - (1 / φ - 1) * (δ ^ 2 / n) * s ≤ a'),
    ∀ (hp_the_averaged_bounds_of_one_block_e_mean_y_2_from_the_pointwise_mean_y_r_bar_mu_delta_sqrt_s_n_e_s_from_d_sqrt_n_e_mu_tau_sqrt_s_and_the_centred_write_s_cross_terms_vanishing_in_expectation_their_pointwise_parts_are_not_formalised :
      s' ≤ (1 + 1 / θ) * n * e ^ 2 * a + (1 + θ) * τ ^ 2 * s),
    (1 + θ) * τ ^ 2 * K + (1 + 1 / θ) * n * e ^ 2 ≤ K * ρ →
    ρ * a ≤ a' + W ∧ s' + n * (n - 1) * W ≤ K * (a' + W)) ∧
  (∀ (n δ e τ x φ θ : ℝ), ∀ (hr_at_least_one_term : 1 ≤ n), 0 < δ → 0 < e → 0 < τ → ∀ (hf_mean_retention : 0 < x),
    ∀ (hf_mean_retention : 0 < 1 - δ - δ * x),
    ∀ (hf_mean_retention : τ + e / x ≤ 1 - δ - δ * x), ∀ (hd_retention_parameters : φ = δ * x / (1 - δ)),
      ∀ (hd_retention_parameters : θ = e / (τ * x)),
    0 < φ ∧ φ ≤ 1 ∧ 0 < θ ∧
      (1 - φ) * (1 - δ) ^ 2 - (1 / φ - 1) * (δ ^ 2 * (n * x ^ 2) / n) = (1 - δ - δ * x) ^ 2 ∧
      (1 + θ) * τ ^ 2 * (n * x ^ 2) + (1 + 1 / θ) * n * e ^ 2 ≤ n * x ^ 2 * (1 - δ - δ * x) ^ 2)
""",
)

CLAIMS = (SINKHORN_LEAKAGE, SINKHORN_STACK_SUP, SINKHORN_STACK_CONSENSUS, SINKHORN_ROW_DEFECT, STREAM_MEAN_RETENTION)

__all__ = claim_exports(globals())
