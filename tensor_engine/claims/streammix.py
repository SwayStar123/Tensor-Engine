"""StreamMix: weighted sums over a fixed dim (`mix`), Sinkhorn projections (`sinkhorn`) and multi-stream residuals
(`hyper_residual`, mHC's X'_k = sum_j M_jk X_j + c_k b with the executed finite Sinkhorn M).

Three groups of exact finite-size identities:

* weighted sums y = s sum_i w_i x_i (mix's forward, a stream read; the branch gradient of a multi-stream write) and
  their gradients: a coherent sum is at most n times the sum of squares (Cauchy-Schwarz, attained by equal terms),
  an orthogonal sum is exactly the sum of the second moments; the gradient to the weights is a sum over the summed
  coordinates (mean plus noise), the gradient to the values is the weight times the output gradient;
* the Sinkhorn iteration: every iterate is a diagonal scaling of a matrix whose entries lie within kappa of each other
  for logits of range log kappa; the eps = 0 entries lie in [1 / (n kappa^2), kappa^2 / n], the executed eps-final
  map has an entry floor and column defects eps / (s_k + eps) (a cross-ratio argument); one normalisation step's
  derivative is the weighted-mean subtraction of the relative change, with an l2 gain bounded by 2 (1 + n max y);
* stream mixing by a nonnegative matrix with column sums at most one: transport without expansion (max over streams
  forward, sum over streams backward), closed under products; exact column sums annihilate copies under a change;
  an entry floor contracts copy deviations geometrically, a column-sum spread forces them from the mean.

Lean: statements generated into `formal/TensorEngine/Generated/StreamMix.lean`, proofs in
`formal/TensorEngine/Proofs/StreamMix.lean`; self-contained Mathlib statements, except `sinkhorn_executed`, which also
reads the executed `Ops.sinkhorn`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY, claim_exports

AREA = "StreamMix"
LEAN_IMPORTS = (
    "Mathlib.Algebra.BigOperators.Ring.Finset",
    "Mathlib.MeasureTheory.Integral.Bochner.Basic",
    "Mathlib.Probability.Independence.Basic",
    "Mathlib.Probability.Moments.Basic",
    "TensorEngine.OpsReal.Sinkhorn",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- weighted sums: y = s sum_i w_i x_i ------------------------------------------------------------------------

WEIGHTED_SUM_COHERENT = Claim(
    name="weighted_sum_coherent",
    used_by=("the mix primitive's forward when the sum is coherent at init (the weights and values share a random "
             "source: `provenance`, e.g. streams that start as copies), and the multi-stream residual's branch "
             "gradient in training (sum_i c_i g_i over the streams, aligned)"),
    statement=("A weighted sum as executed (mix: y = s sum_i w_i x_i over n terms) satisfies, deterministically, "
               "(s sum_i w_i x_i)^2 <= n s^2 sum_i (w_i x_i)^2 (Cauchy-Schwarz), with equality when every term "
               "w_i x_i equals one value u (identical copies: the coherent sum, n s u). Exponent reading with n = "
               "N^size terms of scale N^(weight + x) (the products' second moments at one scale; exact when weights "
               "and values are independent, an upper bound for bounded weights) and s = N^factor: size + weight + x "
               "+ factor (a law-of-large-numbers sum). An upper bound for every joint law; attained by equal terms."),
    terms=((("size", F(1)), ("weight", F(1)), ("x", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (n : ℕ) (s : ℝ) (w x : Fin n → ℝ),
  (s * ∑ i, w i * x i) ^ 2 ≤ (n : ℝ) * (s ^ 2 * ∑ i, (w i * x i) ^ 2) ∧
  ∀ u : ℝ, (∀ i, w i * x i = u) →
    (s * ∑ i, w i * x i) ^ 2 = (n : ℝ) * (s ^ 2 * ∑ i, (w i * x i) ^ 2)
""",
    lean_scaling="""
∀ (N k κ a ξ : ℝ), 0 < N →
  N ^ k * ((N ^ κ) ^ 2 * (N ^ k * ((N ^ a) ^ 2 * (N ^ ξ) ^ 2)))
    = (N ^ ({c0_size} * k + {c0_weight} * a + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
)

WEIGHTED_SUM_ORTHOGONAL = Claim(
    name="weighted_sum_orthogonal",
    used_by=("the mix primitive's forward when the sum is not coherent at init (the products w_i x_i are odd under "
             "some random source, so E[w_i x_i] = 0: `provenance`), and the multi-stream residual's branch gradient "
             "at init (CLT over the streams)"),
    statement=("A weighted sum y = s sum_i u_i (u_i = w_i x_i, random, in L^2) whose terms are pairwise orthogonal, "
               "E[u_i u_j] = 0 for i != j (e.g. mean zero and uncorrelated; independence and mean zero are not "
               "needed), has exactly E[y^2] = s^2 sum_i E[u_i^2]. Exponent reading with n = N^size terms of second "
               "moment N^(2 (weight + x)) and s = N^factor: size/2 + weight + x + factor (CLT). The orthogonality "
               "across terms is the reading's assumption (as for a contraction's coordinates); the provenance "
               "analysis decides between this and `weighted_sum_coherent`."),
    terms=((("size", F(1, 2)), ("weight", F(1)), ("x", F(1)), ("factor", F(1))),),
    lean_identity=PROBABILITY + """
  (n : ℕ) (s : ℝ) (u : Fin n → Ω → ℝ),
  (∀ i, MemLp (u i) 2) →
  (∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0) →
  ∫ ω, (s * ∑ i, u i ω) ^ 2 = s ^ 2 * ∑ i, ∫ ω, (u i ω) ^ 2
""",
    lean_scaling="""
∀ (N k κ a ξ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * (N ^ k * ((N ^ a) ^ 2 * (N ^ ξ) ^ 2))
    = (N ^ ({c0_size} * k + {c0_weight} * a + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
)

COEFFICIENT_GRADIENT = Claim(
    name="coefficient_gradient",
    used_by=("the mix primitive's weight gradient (dw_i = s sum_r g_r x_ir over the values' other coordinates, and "
             "the keys for pair-valued values) and the multi-stream residual's mixing and write gradients "
             "(dM_jk = sum_r g_kr X_jr, dc_k = s sum_r g_kr b_r over the stream's feature coordinates)"),
    statement=("The gradient of a coefficient that multiplies a vector, d = s sum_c g_c v_c over K coordinates, for "
               "a fixed output gradient g and v_c = mu_c + xi_c (xi_c in L^2, pairwise uncorrelated, mean zero, "
               "second moment sigma^2): E[d^2] = s^2 ((sum_c g_c mu_c)^2 + (sum_c g_c^2) sigma^2) exactly, and "
               "(sum_c g_c mu_c)^2 <= (sum_c g_c^2)(sum_c mu_c^2) (Cauchy-Schwarz, equality iff aligned). Exponent "
               "reading (upper bound) with K = N^count, g = N^grad, mu = N^mean, xi = N^noise, s = N^factor: "
               "max(grad + count + mean + factor, grad + count/2 + noise + factor). The rule's training case is the "
               "aligned one (mean = v's scale: an LLN sum), its init case independent terms (+ count/2). Taking g "
               "fixed (independent of v's noise) is the gradient-independence approximation."),
    terms=((("grad", F(1)), ("count", F(1)), ("mean", F(1)), ("factor", F(1))),
           (("grad", F(1)), ("count", F(1, 2)), ("noise", F(1)), ("factor", F(1)))),
    lean_identity=PROBABILITY + """
  (K : ℕ) (s σ : ℝ) (g μ : Fin K → ℝ) (ξ : Fin K → Ω → ℝ),
  (∀ c, MemLp (ξ c) 2) →
  (∀ c c', c ≠ c' → ∫ ω, ξ c ω * ξ c' ω = 0) →
  (∀ c, ∫ ω, ξ c ω = 0) →
  (∀ c, ∫ ω, (ξ c ω) ^ 2 = σ ^ 2) →
  ∫ ω, (s * ∑ c, g c * (μ c + ξ c ω)) ^ 2
      = s ^ 2 * ((∑ c, g c * μ c) ^ 2 + (∑ c, g c ^ 2) * σ ^ 2) ∧
    (∑ c, g c * μ c) ^ 2 ≤ (∑ c, g c ^ 2) * ∑ c, μ c ^ 2
""",
    lean_scaling="""
∀ (N t γ m σ κ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ t * (N ^ γ) ^ 2) * (N ^ t * (N ^ m) ^ 2) + (N ^ t * (N ^ γ) ^ 2) * (N ^ σ) ^ 2)
    = (N ^ ({c0_grad} * γ + {c0_count} * t + {c0_mean} * m + {c0_factor} * κ)) ^ 2
      + (N ^ ({c1_grad} * γ + {c1_count} * t + {c1_noise} * σ + {c1_factor} * κ)) ^ 2
""",
)

WEIGHTED_SUM_VJP = Claim(
    name="weighted_sum_vjp",
    used_by=("the mix primitive's backward (the gradient to the values, s w_i g, and the weight gradient's formula, "
             "s sum_r g_r x_ir, whose moments are `coefficient_gradient`)"),
    statement=("The backward maps of y_r = s sum_i w_i x_ir: the derivative at t = 0 of t -> sum_r g_r y_r(x + t v) "
               "is sum_ir (s w_i g_r) v_ir (the values' gradient is s w_i g_r), and of t -> sum_r g_r y_r(w + t u) "
               "is sum_i (s sum_r g_r x_ir) u_i (HasDerivAt); and sum_r (s w_i g_r)^2 = s^2 w_i^2 sum_r g_r^2 "
               "exactly. Deterministic. Exponent of the values' gradient: grad + weight + factor (the weights at "
               "one scale N^weight; an upper bound by the largest weight otherwise)."),
    terms=((("grad", F(1)), ("weight", F(1)), ("factor", F(1))),),
    lean_identity="""
∀ (n m : ℕ) (s : ℝ) (w u : Fin n → ℝ) (g : Fin m → ℝ) (x v : Fin n → Fin m → ℝ),
  HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, w i * (x i r + t * v i r)))
      (∑ i, ∑ r, (s * w i * g r) * v i r) 0 ∧
    HasDerivAt (fun t : ℝ => ∑ r, g r * (s * ∑ i, (w i + t * u i) * x i r))
      (∑ i, (s * ∑ r, g r * x i r) * u i) 0 ∧
    ∀ i, ∑ r, (s * w i * g r) ^ 2 = s ^ 2 * w i ^ 2 * ∑ r, g r ^ 2
""",
    lean_scaling="""
∀ (N κ a γ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * ((N ^ a) ^ 2 * (N ^ γ) ^ 2) = (N ^ ({c0_grad} * γ + {c0_weight} * a + {c0_factor} * κ)) ^ 2
""",
)

# ----- Sinkhorn ------------------------------------------------------------------------------------------------------

SINKHORN_ENTRIES = Claim(
    name="sinkhorn_entries",
    used_by="the sinkhorn primitive's forward (entries ~ 1/n for logits of bounded range)",
    statement=("Every Sinkhorn iterate after a column step is P_ij = Q_ij / sum_k Q_kj with Q = diag(a) K diag(b) "
               "a diagonal scaling of K = exp(logits) (a, b > 0: every normalisation multiplies rows or columns by "
               "positive constants) whose rows sum to 1 (the preceding row step; the first is the row softmax). For "
               "positive K whose entries are within a factor kappa of each other (K_ij <= kappa K_kl for all "
               "entries: logits of range log kappa), exactly: every column of P sums to 1, every entry is in "
               "[0, 1], and 1 / (n kappa^2) <= P_ij <= kappa^2 / n (n x n). Proof: the cross ratio "
               "Q_ij Q_kl / (Q_il Q_kj) = K_ij K_kl / (K_il K_kj) is in [kappa^-2, kappa^2]; summing "
               "kappa^2 Q_ij Q_kl >= Q_il Q_kj over k, l gives kappa^2 Q_ij n >= 1 * sum_k Q_kj. The executed "
               "iteration adds eps to the first softmax and to every normaliser: the identity is exact for eps = 0; "
               "for eps > 0 `sinkhorn_executed` gives the floor, n-uniform while n eps = O(1). Exponent "
               "reading with n = N^size and kappa bounded (bounded logits, the rule requires its input O(1)): "
               "-size, two-sided."),
    terms=((("size", F(-1)),),),
    lean_identity="""
∀ (n : ℕ) (κ : ℝ) (K : Fin n → Fin n → ℝ) (a b : Fin n → ℝ),
  (∀ i j, 0 < K i j) → (∀ i j k l, K i j ≤ κ * K k l) →
  (∀ i, 0 < a i) → (∀ j, 0 < b j) →
  (∀ i, ∑ j, a i * K i j * b j = 1) →
  (∀ j, ∑ i, (a i * K i j * b j) / ∑ k, a k * K k j * b j = 1) ∧
  (∀ i j, 0 ≤ (a i * K i j * b j) / ∑ k, a k * K k j * b j ∧
    (a i * K i j * b j) / ∑ k, a k * K k j * b j ≤ 1) ∧
  (∀ i j, 1 / ((n : ℝ) * κ ^ 2) ≤ (a i * K i j * b j) / ∑ k, a k * K k j * b j ∧
    (a i * K i j * b j) / ∑ k, a k * K k j * b j ≤ κ ^ 2 / n)
""",
    lean_scaling="""
∀ (N k : ℝ), 0 < N →
  (N ^ k)⁻¹ = N ^ ({c0_size} * k)
""",
)

SINKHORN_STEP_DERIVATIVE = Claim(
    name="sinkhorn_step_derivative",
    used_by="the sinkhorn primitive's backward and change rules (derivative ~ v / n)",
    statement=("One Sinkhorn normalisation step y_i = x_i / sum_k x_k (positive x, along a column or a row) moves "
               "under a relative change x_i (1 + t w_i) by dy_i = y_i (w_i - sum_k y_k w_k) at t = 0 (HasDerivAt): "
               "the relative change loses its y-weighted mean, and the next step sees y's relative change w_i - m. "
               "For weights y_k >= 0 summing to 1 with y_k <= ymax, deterministically sum_i (w_i - m)^2 <= "
               "2 (1 + n ymax) sum_i w_i^2 and sum_i (y_i (w_i - m))^2 <= ymax^2 2 (1 + n ymax) sum_i w_i^2 "
               "(m^2 <= sum_k y_k w_k^2 <= ymax sum_k w_k^2, Jensen). With entries ymax <= kappa^2 / n "
               "(`sinkhorn_entries`) each step's relative-change map has l2 gain at most sqrt(2 (1 + kappa^2)), "
               "independent of n; composing the 2 T steps of T iterations (a fixed count) and dP = P (x) w with "
               "P <= kappa^2 / n gives |dP| <= C(kappa, T) |dlogits| / n, and the backward map (its adjoint) the "
               "same: exponent v - size, an upper bound (the composition's constant is not optimised, and the "
               "lower bound is not proved). The first step's softmax is the same map with x = exp(logits)."),
    terms=((("v", F(1)), ("size", F(-1))),),
    unattained=("not attained for streams that are copies: the executed map factors through the column sums "
                "s_k / (s_k + eps), so its backward passes a source-constant part of the mixing's gradient "
                "<g_k, X_j> only with the factor eps (exactly zero for eps = 0); the source-centered part, first order "
                "in the streams' deviation, passes fully (`hyper_residual`'s conformance case)"),
    lean_identity="""
(∀ (n : ℕ) (x w : Fin n → ℝ) (i : Fin n),
    (∀ k, 0 < x k) →
    HasDerivAt (fun t : ℝ => (x i * (1 + t * w i)) / ∑ k, x k * (1 + t * w k))
      ((x i / ∑ k, x k) * (w i - ∑ k, (x k / ∑ k', x k') * w k)) 0) ∧
  ∀ (n : ℕ) (ymax : ℝ) (y w : Fin n → ℝ),
    (∀ k, 0 ≤ y k) → (∀ k, y k ≤ ymax) → ∑ k, y k = 1 →
    ∑ i, (w i - ∑ k, y k * w k) ^ 2 ≤ 2 * (1 + n * ymax) * ∑ i, w i ^ 2 ∧
      ∑ i, (y i * (w i - ∑ k, y k * w k)) ^ 2 ≤ ymax ^ 2 * (2 * (1 + n * ymax) * ∑ i, w i ^ 2)
""",
    lean_scaling="""
∀ (N ν k : ℝ), 0 < N →
  (N ^ ν) ^ 2 / (N ^ k) ^ 2 = (N ^ ({c0_v} * ν + {c0_size} * k)) ^ 2
""",
)

SINKHORN_EXECUTED = Claim(
    name="sinkhorn_executed",
    used_by=("the sinkhorn primitive as a stream mixing (`Sinkhorn.mixing_bound`): the entry floor and column defects "
             "of the executed eps-final map that `hyper_stream_deviation` and `column_substochastic_transport` read"),
    statement=("The executed Sinkhorn (`torch_ops.sinkhorn`, the Lean `Ops.sinkhorn` checked against it) is "
               "positive with every column sum at most 1 - eps / (n (1 + n eps) + eps), for every iters and eps >= 0 "
               "(proved on `Ops.sinkhorn` itself: it is M_jk = y_jk / (s_k + eps) on its last column step with y "
               "positive of total at most n (1 + n eps)). Here s_k = sum_i y_ik and y = diag(a) K diag(b) "
               "(every step divides rows or columns by positive numbers) and K = exp(Z) + eps R 1^T up to a row "
               "scaling (softmax(Z) + eps, R the softmax denominators), whose entries lie within a factor kappa of "
               "each other for logits of range log kappa ((x + eps c) / (x' + eps c') <= max(x / x', c / c')). "
               "Exactly: the column sums are s_k / (s_k + eps) <= 1; if y's row sums lie in [rho_lo, rho_hi] "
               "(rho_lo > 0) every entry is at least (s_k / (s_k + eps)) rho_lo / (n kappa^2 rho_hi) (within a "
               "column y_ik / y_jk >= (rho_i / rho_j) / kappa^2); and if y's total is at most T the column defect "
               "eps / (s_k + eps) is at least eps / (T + eps). The last row step makes y's row sums t / (t + eps) < 1 "
               "(T <= n; iters = 1: y = softmax + eps, rows 1 + n eps, T = n (1 + n eps)), and every iterate is "
               "positive and continuous in the row-shifted logits, a compact set for bounded range, so rho_lo and "
               "min_k s_k are positive constants of (kappa, n, eps, iters): a depth-uniform entry floor delta, and "
               "column defects in [eta_lo, eta_hi] with eta_lo >= eps / (n (1 + n eps) + eps) > 0 for eps > 0. "
               "eps = 0 gives unit column sums and `sinkhorn_entries`. A variation of y moves a column sum by "
               "eps ds_k / (s_k + eps)^2, at most eps / s_k times the relative variation ds_k / s_k. Exponent "
               "reading with eps = N^eps: the column defect is eps, two-sided for a fixed side (eps / (n (1 + n eps) "
               "+ eps) <= eta_k <= eps / s_min)."),
    terms=((("eps", F(1)),),),
    lean_identity="""
∀ (n : ℕ) (κ ε ρlo ρhi T : ℝ) (K : Fin n → Fin n → ℝ) (a b : Fin n → ℝ),
  (∀ i j, 0 < K i j) → (∀ i j k l, K i j ≤ κ * K k l) → (∀ i, 0 < a i) → (∀ j, 0 < b j) → 0 ≤ ε →
  0 < ρlo → (∀ i, ρlo ≤ ∑ j, a i * K i j * b j) → (∀ i, ∑ j, a i * K i j * b j ≤ ρhi) →
  (∑ i, ∑ j, a i * K i j * b j ≤ T) →
  (∀ j, ∑ i, (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)
      = (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ i j, (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε) * (ρlo / (n * κ ^ 2 * ρhi))
      ≤ (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ j, ε / (T + ε) ≤ 1 - (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ (s : ℝ → ℝ) (s' t : ℝ), HasDerivAt s s' t → 0 < s t →
    HasDerivAt (fun u => s u / (s u + ε)) (ε * s' / (s t + ε) ^ 2) t) ∧
  ∀ (iters : ℕ) (Z : Fin n → Fin n → ℝ),
    (∀ i j, 0 < Ops.sinkhorn iters ε Z i j) ∧
    ∀ j, ∑ i, Ops.sinkhorn iters ε Z i j ≤ 1 - ε / (n * (1 + n * ε) + ε)
""",
    lean_scaling="""
∀ (N e : ℝ), 0 < N →
  (N ^ e) ^ 2 = (N ^ ({c0_eps} * e)) ^ 2
""",
)

# ----- stream mixing ------------------------------------------------------------------------------------------------

FIXED_SUM_ANNIHILATION = Claim(
    name="fixed_sum_annihilation",
    used_by=("the change of a weighted sum (`mix`, the multi-stream residual's mixing) when the values are copies "
             "plus a deviation: the weights' change acts on the deviation, and on the mean only through its sums"),
    statement=("A change D of weights acting on values X splits exactly into its action on the values' deviation "
               "and its sums times the mean: sum_j D_jk X_jr = sum_j D_jk (X_jr - m_r) + (sum_j D_jk) m_r for every "
               "m. Weights whose sums over the summed index stay fixed (sum_j D_jk = 0) therefore annihilate values "
               "equal along it, and the change moves the output only through the values' deviation from their mean. "
               "Deterministic. Exponent reading with the change N^change and the deviation N^deviation: change + "
               "deviation (the sum over the index is the rule's gain; the sums' part is `hyper_stream_deviation`)."),
    terms=((("change", F(1)), ("deviation", F(1))),),
    lean_identity="""
∀ (n d : ℕ) (D : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
  (∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r) + (∑ j, D j k) * m r) ∧
    ((∀ k, ∑ j, D j k = 0) → ∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r))
""",
    lean_scaling="""
∀ (N c v : ℝ), 0 < N →
  (N ^ c * N ^ v) ^ 2 = (N ^ ({c0_change} * c + {c0_deviation} * v)) ^ 2
""",
)

HYPER_STREAM_DEVIATION = Claim(
    name="hyper_stream_deviation",
    used_by=("the multi-stream residual's deviation (`Channel.DEVIATION`) and mixing change: the streams' deviation "
             "from their mean over streams is the earlier blocks' contracted, one block's write and the column sums' "
             "variation times the mean, not a sum over depth; a mixing change reaches the mean only through its "
             "column sums"),
    statement=("A nonnegative M (n x n, [source, target]) with entries >= delta >= 0 and column sums in "
               "[1 - eta_hi, 1 - eta_lo] (the executed eps-final Sinkhorn: `sinkhorn_executed`) contracts the "
               "transpose action modulo copy-constant vectors by 1 - n delta - eta_lo and forces it from the mean by "
               "the spread of the column sums: if |v_j - m| <= R, every coordinate of M^T v differs from the "
               "copy-constant delta sum_j v_j + (1 - n delta - eta_lo) m by at most "
               "(1 - n delta - eta_lo) R + (eta_hi - eta_lo) |m|. Proof: subtracting delta from every entry leaves "
               "nonnegative columns summing to c_k - n delta <= 1 - eta_lo - n delta, and c_k - (1 - eta_lo) lies in "
               "[eta_lo - eta_hi, 0]. Deterministic. With m the stream mean and per-block writes w_l, the deviation "
               "after L blocks is at most rate^L R_0 + sup_l ((eta_hi - eta_lo) |m_l| + w_l) / (n delta + eta_lo): "
               "geometric memory, uniform in depth, for every eps >= 0 when delta is (`sinkhorn_executed`). Likewise "
               "a change dM acts on the mean only through its column sums (sum_j dM_jk m). For the executed map both "
               "column-sum variations are eps times the pre-final sums' relative variation (`sinkhorn_executed`), "
               "bounded through the logits' variation like the mixing's change bound (`sinkhorn_step_derivative`, "
               "composed over the iterations; the mixing's actual change can be smaller). Exponent reading with that "
               "bound as change: eps + change + mean (zero for eps = 0, exact column sums)."),
    terms=((("eps", F(1)), ("change", F(1)), ("mean", F(1))),),
    lean_identity="""
∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (delta etaLo etaHi R : ℝ) (v : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
    0 ≤ delta → 0 ≤ R → (∀ j k, delta ≤ M j k) →
    (∀ k, 1 - etaHi ≤ ∑ j, M j k) → (∀ k, ∑ j, M j k ≤ 1 - etaLo) →
    (∀ j r, |v j r - m r| ≤ R) →
    ∀ k r, |(∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r)|
      ≤ (1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r|
""",
    lean_scaling="""
∀ (N e c μ : ℝ), 0 < N →
  (N ^ e * N ^ c * N ^ μ) ^ 2 = (N ^ ({c0_eps} * e + {c0_change} * c + {c0_mean} * μ)) ^ 2
""",
)

COLUMN_SUBSTOCHASTIC_TRANSPORT = Claim(
    name="column_substochastic_transport",
    used_by=("the multi-stream residual's stream terms: the stream through the mixing (forward and delta) and the "
             "stream's gradient M g (backward), for the executed matrix whose rows are not normalised"),
    statement=("A mixing M with nonnegative entries and column sums at most 1 (rows unconstrained: the executed "
               "Sinkhorn ends on a column step) does not expand its transpose action in the max over streams, per "
               "feature coordinate: |sum_j M_jk v_jr| <= B when every |v_jr| <= B; nor its backward map in the sum "
               "over streams: sum_j |sum_k M_jk g_kr| <= sum_k |g_kr|. Such matrices are closed under products, a "
               "product's column sums at most a b for factors whose column sums are at most a and b: so L blocks "
               "transport the stream and its gradient uniformly in depth (with n fixed both norms are within n of l2), "
               "and blocks with column sums at most 1 - eta move copies (M^T (x, ..., x) = (c_k x)_k) by at most "
               "(1 - eta)^L, a leak of the stream's copy-constant part for eta > 0. Deterministic. Exponent reading: "
               "the output's (and the gradient's) scale is at most the input's, x."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (v : Fin n → Fin d → ℝ) (B : ℝ),
    (∀ j k, 0 ≤ M j k) → (∀ k, ∑ j, M j k ≤ 1) → 0 ≤ B → (∀ j r, |v j r| ≤ B) →
    ∀ k r, |∑ j, M j k * v j r| ≤ B) ∧
  (∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (g : Fin n → Fin d → ℝ),
    (∀ j k, 0 ≤ M j k) → (∀ k, ∑ j, M j k ≤ 1) →
    ∀ r, ∑ j, |∑ k, M j k * g k r| ≤ ∑ k, |g k r|) ∧
  ∀ (n : ℕ) (P Q : Fin n → Fin n → ℝ) (a b : ℝ),
    0 ≤ a → 0 ≤ b → (∀ i j, 0 ≤ P i j) → (∀ j, ∑ i, P i j ≤ a) → (∀ i j, 0 ≤ Q i j) → (∀ j, ∑ i, Q i j ≤ b) →
    (∀ i j, 0 ≤ ∑ k, P i k * Q k j) ∧ ∀ j, ∑ i, ∑ k, P i k * Q k j ≤ a * b
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

HYPER_DEPTH_BOUND = Claim(
    name="hyper_depth_bound",
    used_by=("the multi-stream residual's forward (the constraint require_le(gap, ONE): the writes summed over "
             "depth stay within the stream's scale)"),
    statement=("With a depth multiplier s = c L^-alpha and per-block write moments E||c_l (x) b_l||^2 = s0^2 "
               "(orthogonal across blocks, each transported without expansion: `column_substochastic_transport`), "
               "the writes' share of the stream's second moment is at most n L (c L^-alpha)^2 s0^2 = "
               "n L^(1 - 2 alpha) c^2 s0^2: for alpha >= 1/2 and L >= 1 it is <= n c^2 s0^2 (bounded uniformly in "
               "depth), and for alpha < 1/2 and c s0 != 0 the bound L (c L^-alpha)^2 s0^2 exceeds every constant "
               "from some depth on. Real arithmetic. The reading is the gap of the rule's constraint: factor + "
               "depth/2 + write + branch - stream <= 0 (the stream is not dominated by the writes)."),
    terms=((("factor", F(1)), ("depth", F(1, 2)), ("write", F(1)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity="""
(∀ (L : ℕ) (c α s : ℝ), 1 ≤ L → 1 / 2 ≤ α →
    (L : ℝ) * ((c * (L : ℝ) ^ (-α)) ^ 2 * s ^ 2) ≤ c ^ 2 * s ^ 2) ∧
  ∀ (c α s M : ℝ), α < 1 / 2 → c * s ≠ 0 → ∃ L0 : ℕ, ∀ L : ℕ, L0 ≤ L →
    M < (L : ℝ) * ((c * (L : ℝ) ^ (-α)) ^ 2 * s ^ 2)
""",
    lean_scaling="""
∀ (N D φ ω β ς : ℝ), 0 < N →
  N ^ D * ((N ^ φ) ^ 2 * ((N ^ ω) ^ 2 * (N ^ β) ^ 2)) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_write} * ω + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
)

CLAIMS = (WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL, COEFFICIENT_GRADIENT, WEIGHTED_SUM_VJP,
          SINKHORN_ENTRIES, SINKHORN_STEP_DERIVATIVE, SINKHORN_EXECUTED,
          FIXED_SUM_ANNIHILATION, HYPER_STREAM_DEVIATION, COLUMN_SUBSTOCHASTIC_TRANSPORT, HYPER_DEPTH_BOUND)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# ----- attainment of the terms the primitives' rules return (`positivity.ATTAINS`, merged by `claims/__init__.py`) ----
_TIES = ("ties with possibly negative correlation can cancel (changes are correlated by construction); a strictly "
         "dominant term is attained by noncancel_strict_dominance")
_ALIGNED = "upper_only: assumed alignment (activation_alignment aligned)"
_DEPTH_COHERENT = "upper_only: coherent depth sum of the blocks' changes (the stated depth-coherence policy)"
_DEPTH_CLT = ("upper_only: the CLT part of the depth sum is attained for orthogonal block changes (noncancel_sum), "
              "which holds for the 'prop' / 'local' channels at the first step but is not proved for later steps")
_SINKHORN = ("upper_only: the composition of the per-step bounds of sinkhorn_step_derivative (constant C(kappa, iters)); "
             "no lower bound is proved")
_HYPER_DELTA = {
    "dx0+dx1+gain+gain": ("the mixing's change on the stream's change, its deviation (fixed_sum_annihilation) and, "
                          "with a column defect, its mean (hyper_stream_deviation): bounded by the change; "),
    "dx1+gain+gain+x0": ("the mixing's change on the stream, its deviation (fixed_sum_annihilation) and, with a "
                         "column defect, its mean (hyper_stream_deviation): bounded by the stream; "),
    "dx2+dx3+factor+gain": "second-order term (the write's change on the branch's change); ",
    "dx2+factor+gain+x3": "the write vector's change on the branch; ",
    "dx3+factor+gain+x2": "the branch's change through the write vector; ",
}

ATTAINS_ENTRIES: dict[tuple[str, str, str, int, str], str] = {
    # ----- mix: s sum_i w_i x_i -----
    # orthogonal terms: E[y^2] = s^2 sum_i E[u_i^2] exactly, the term is the whole (nonnegative) sum
    ("mix", "forward", "weighted_sum_orthogonal", 0, "factor+x0+x1"): "exact",
    **{("mix", "delta", "equicorrelated_sum", 0, role): _ALIGNED
       for role in ("dx0+dx1+factor+gain", "dx0+factor+gain+x1", "dx1+factor+gain+x0")},
    **{("mix", "delta", "equicorrelated_sum", 1, role): "exact"
       for role in ("dx0+dx1+factor+gain", "dx0+factor+gain+x1", "dx1+factor+gain+x0")},
    ("mix", "backward", "coefficient_gradient", 0, "in0: factor+g+x1"):
        "upper_only: the mean term needs g aligned with the values (training alignment)",
    ("mix", "backward", "coefficient_gradient", 1, "in0: factor+g+x1"): "exact",
    # the values' gradient s sum_k w_ik g_k: exact per target, summed over the targets (one term without targets)
    ("mix", "backward", "weighted_sum_vjp", 0, "in1: factor+g+gain+x0"): "exact",
    ("mix", "backward", "equicorrelated_sum", 0, "in1: factor+g+gain+x0"): _ALIGNED,
    ("mix", "backward", "equicorrelated_sum", 1, "in1: factor+g+gain+x0"): "exact",
    # ----- sinkhorn -----
    # entries in [1/(n kappa^2), kappa^2/n]: the claim's own lower half (bounded logits)
    ("sinkhorn", "forward", "sinkhorn_entries", 0, "1"): "lower: sinkhorn_entries",
    ("sinkhorn", "delta", "sinkhorn_step_derivative", 0, "dx0"): _SINKHORN,
    ("sinkhorn", "backward", "sinkhorn_step_derivative", 0, "in0: g"): _SINKHORN,
    # ----- hyper_residual: X' = mix(M, X) + s c (x) b -----
    ("hyper_residual", "forward", "passthrough", 0, "x0"):
        ("upper_only: column-substochastic transport has no proved lower forward order (a column defect leaks the "
         "start)"),
    ("hyper_residual", "delta", "column_substochastic_transport", 0, "dx0"):
        "upper_only: the transport does not expand the stream change; ties with the blocks' changes can cancel",
    **{("hyper_residual", "delta", "equicorrelated_sum", 0, role): _DEPTH_COHERENT for role in _HYPER_DELTA},
    **{("hyper_residual", "delta", "equicorrelated_sum", 1, role): _DEPTH_CLT for role in _HYPER_DELTA},
    **{("hyper_residual", "delta", "fixed_sum_annihilation", 0, role): "upper_only: " + _HYPER_DELTA[role] + _TIES
       for role in ("dx1+gain+gain+x0", "dx0+dx1+gain+gain")},
    **{("hyper_residual", "delta", "hyper_stream_deviation", 0, role): "upper_only: " + _HYPER_DELTA[role] + _TIES
       for role in ("dx1+gain+gain+x0", "dx0+dx1+gain+gain")},
    ("hyper_residual", "backward", "column_substochastic_transport", 0, "in0: g"):
        "upper_only: the transport does not expand the gradient (sum over streams); no lower order is proved",
    ("hyper_residual", "backward", "coefficient_gradient", 0, "in1: g+x0"):
        "upper_only: the mean term needs g aligned with the stream (training alignment)",
    ("hyper_residual", "backward", "coefficient_gradient", 1, "in1: g+x0"): "exact",
    ("hyper_residual", "backward", "coefficient_gradient", 0, "in2: factor+g+x3"):
        "upper_only: the mean term needs g aligned with the branch (training alignment)",
    ("hyper_residual", "backward", "coefficient_gradient", 1, "in2: factor+g+x3"): "exact",
    ("hyper_residual", "backward", "weighted_sum_coherent", 0, "in3: factor+g+x2"):
        "upper_only: the coherent sum over streams needs their gradients aligned (training alignment)",
    ("hyper_residual", "backward", "weighted_sum_orthogonal", 0, "in3: factor+g+x2"): "exact",
}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
