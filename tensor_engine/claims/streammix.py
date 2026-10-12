"""StreamMix: weighted sums over a fixed dim (`mix`), Sinkhorn projections (`sinkhorn`) and multi-stream residuals
(`hyper_residual`, mHC's X' = M X + c (x) b with a doubly-stochastic M).


Three groups of exact finite-size identities:

* weighted sums y = s sum_i w_i x_i (mix's forward, a stream read; the branch gradient of a multi-stream write) and
  their gradients: a coherent sum is at most n times the sum of squares (Cauchy-Schwarz, attained by equal terms),
  an orthogonal sum is exactly the sum of the second moments; the gradient to the weights is a sum over the summed
  coordinates (mean plus noise), the gradient to the values is the weight times the output gradient;
* the Sinkhorn iteration: every iterate after a column step is a diagonal scaling of exp(logits) with unit column
  sums, whose entries lie in [1 / (n kappa^2), kappa^2 / n] for logits of range log kappa (a cross-ratio argument);
  one normalisation step's derivative is the weighted-mean subtraction of the relative change, with an l2 gain
  bounded by 2 (1 + n max y);
* doubly-stochastic matrices: an l2 contraction (Schur test), closed under products, preserving equal streams and
  the stream sum; so a stream written by L blocks through products of mixings has second moment at most the start's
  plus the writes' (orthogonal writes), and at least 1/n of the stream sums' (the stream sum is conserved), which
  gives the same depth bound as a residual stack.

Lean: statements generated into `formal/TensorEngine/Generated/StreamMix.lean`, proofs in
`formal/TensorEngine/Proofs/StreamMix.lean`; self-contained Mathlib statements, no `Ops.*`."""
from __future__ import annotations

from .core import F, Claim, PROBABILITY

AREA = "StreamMix"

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
               "iteration adds eps (1e-6) to the first softmax and to every normaliser: the identity is exact for "
               "eps = 0, and eps << 1/(n kappa^2) is the stated approximation (`primitives.sinkhorn`). Exponent "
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
    unattained=("not attained for streams that are copies: the backward of Sinkhorn annihilates the column-constant "
                "part of the mixing's gradient <g_k, X_j>, which is all of it for copies, so only the streams' "
                "deviation survives (the mixing's deviations in `hyper_residual`'s conformance case)"),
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

# ----- doubly-stochastic mixing ---------------------------------------------------------------------------------------

DOUBLY_STOCHASTIC_CONTRACTION = Claim(
    name="doubly_stochastic_contraction",
    used_by=("the multi-stream residual's stream terms: the stream's change through the mixing (delta) and the "
             "stream's gradient M^T g (backward)"),
    statement=("A mixing P with nonnegative entries, row sums <= 1 and column sums <= 1 (a doubly-stochastic "
               "matrix, e.g. a Sinkhorn projection) is an l2 contraction over streams, applied per feature "
               "coordinate to X in R^(n x d): sum_ir (sum_j P_ij X_jr)^2 <= sum_jr X_jr^2, and so is its transpose "
               "(the backward map, and DeepSeek [source, target] orientation). Proof (Schur test): "
               "(sum_j P_ij X_jr)^2 <= (sum_j P_ij)(sum_j P_ij X_jr^2) <= sum_j P_ij X_jr^2, then sum over i with "
               "the column sums. Deterministic. Exponent reading: the output's (and the gradient's) scale is at "
               "most the input's, x (an upper bound: the stream-mean component is preserved exactly, "
               "`doubly_stochastic_mean`, the mean-zero part contracts)."),
    terms=((("x", F(1)),),),
    lean_identity="""
∀ (n d : ℕ) (P : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ),
  (∀ i j, 0 ≤ P i j) → (∀ i, ∑ j, P i j ≤ 1) → (∀ j, ∑ i, P i j ≤ 1) →
  ∑ i, ∑ r, (∑ j, P i j * X j r) ^ 2 ≤ ∑ j, ∑ r, X j r ^ 2 ∧
    ∑ j, ∑ r, (∑ i, P i j * X i r) ^ 2 ≤ ∑ i, ∑ r, X i r ^ 2
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

DOUBLY_STOCHASTIC_PRODUCT = Claim(
    name="doubly_stochastic_product",
    used_by=("the multi-stream residual's depth reading: a branch written at block l reaches the final stream "
             "through the product of the later blocks' mixings, again doubly stochastic, so "
             "`hyper_stream_forward` applies to it"),
    statement=("Doubly-stochastic matrices (nonnegative, every row and every column summing to 1) are closed under "
               "products: (PQ)_ij = sum_k P_ik Q_kj is nonnegative and its rows and columns sum to 1 (exchange the "
               "sums). Deterministic. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n : ℕ) (P Q : Fin n → Fin n → ℝ),
  (∀ i j, 0 ≤ P i j) → (∀ i, ∑ j, P i j = 1) → (∀ j, ∑ i, P i j = 1) →
  (∀ i j, 0 ≤ Q i j) → (∀ i, ∑ j, Q i j = 1) → (∀ j, ∑ i, Q i j = 1) →
  (∀ i j, 0 ≤ ∑ k, P i k * Q k j) ∧ (∀ i, ∑ j, ∑ k, P i k * Q k j = 1) ∧
    (∀ j, ∑ i, ∑ k, P i k * Q k j = 1)
""",
)

DOUBLY_STOCHASTIC_MEAN = Claim(
    name="doubly_stochastic_mean",
    used_by=("the multi-stream residual's forward reading: streams that start as copies stay copies under the "
             "mixing, and the stream sum (the mean over streams) is conserved, which is the lower bound of "
             "`hyper_stream_forward`"),
    statement=("A mixing whose rows sum to 1 maps equal streams to themselves (X_j = x for all j gives "
               "sum_j P_ij X_j = x); one whose columns sum to 1 conserves the stream sum (sum_i sum_j P_ij X_j = "
               "sum_j X_j). Deterministic. So a doubly-stochastic mixing preserves the mean over streams exactly "
               "and only redistributes (and contracts) the deviations from it. No exponent reading."),
    terms=(),
    lean_identity="""
∀ (n d : ℕ) (P : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) (x : Fin d → ℝ),
  ((∀ i, ∑ j, P i j = 1) → (∀ j, X j = x) → ∀ i r, ∑ j, P i j * X j r = x r) ∧
    ((∀ j, ∑ i, P i j = 1) → ∀ r, ∑ i, ∑ j, P i j * X j r = ∑ j, X j r)
""",
)

HYPER_STREAM_FORWARD = Claim(
    name="hyper_stream_forward",
    used_by=("the multi-stream residual's forward (the stream at a typical layer: its start and the blocks' writes "
             "summed over depth through products of mixings)"),
    statement=("A multi-stream residual stack X_l = M_l X_(l-1) + V_l (V_l = s c_l (x) b_l, the write vector times "
               "the branch) unrolls to X_L = P_0 X_0 + sum_l P_l V_l with P_l the product of the later mixings "
               "(doubly stochastic, `doubly_stochastic_product`). For fixed doubly-stochastic P_0, P_l, a fixed "
               "start X_0 and writes V_l with entries in L^2, mean zero and orthogonal across blocks "
               "(E[V_ljr V_l'kr] = 0 for l != l'; e.g. each block's last weight independent of everything before "
               "it, as at init), exactly: E||X_L||^2 <= ||X_0||^2 + sum_l E||V_l||^2 (the cross terms vanish and "
               "each P is an l2 contraction, `doubly_stochastic_contraction`), and E||X_L||^2 >= (||sum_j X_0j||^2 "
               "+ sum_l E||sum_j V_lj||^2) / n (columns summing to 1 conserve the stream sum, "
               "`doubly_stochastic_mean`, and ||Z||^2 >= ||sum_i Z_i||^2 / n). For a write vector whose entries "
               "do not cancel in sum_j c_j (positive, as a sigmoid gate) the lower bound is of the upper bound's "
               "order: the reading is two-sided. Exponent reading with V's entries N^(factor + write + branch), "
               "L = N^depth blocks: max(stream, factor + depth/2 + write + branch), the residual stack's "
               "(`residual_forward`) with the branch replaced by the write times the branch. Fixed mixings are the "
               "reading's approximation: at init the mixing depends on the stream through a gated (small) "
               "coefficient projection (`primitives.hyper_residual`)."),
    terms=((("stream", F(1)),), (("factor", F(1)), ("depth", F(1, 2)), ("write", F(1)), ("branch", F(1)))),
    lean_identity=PROBABILITY + """
  (L n d : ℕ) (P0 : Fin n → Fin n → ℝ) (P : Fin L → Fin n → Fin n → ℝ)
  (X0 : Fin n → Fin d → ℝ) (V : Fin L → Fin n → Fin d → Ω → ℝ),
  (∀ i j, 0 ≤ P0 i j) → (∀ i, ∑ j, P0 i j = 1) → (∀ j, ∑ i, P0 i j = 1) →
  (∀ l i j, 0 ≤ P l i j) → (∀ l i, ∑ j, P l i j = 1) → (∀ l j, ∑ i, P l i j = 1) →
  (∀ l j r, MemLp (V l j r) 2) →
  (∀ l j r, ∫ ω, V l j r ω = 0) →
  (∀ l l' j k r, l ≠ l' → ∫ ω, V l j r ω * V l' k r ω = 0) →
  ∫ ω, ∑ i, ∑ r, (∑ j, P0 i j * X0 j r + ∑ l, ∑ j, P l i j * V l j r ω) ^ 2
      ≤ ∑ j, ∑ r, X0 j r ^ 2 + ∑ l, ∫ ω, ∑ j, ∑ r, (V l j r ω) ^ 2 ∧
    (∑ r, (∑ j, X0 j r) ^ 2 + ∑ l, ∫ ω, ∑ r, (∑ j, V l j r ω) ^ 2) / n
      ≤ ∫ ω, ∑ i, ∑ r, (∑ j, P0 i j * X0 j r + ∑ l, ∑ j, P l i j * V l j r ω) ^ 2
""",
    lean_scaling="""
∀ (N ς D φ ω β : ℝ), 0 < N →
  (N ^ ς) ^ 2 + N ^ D * ((N ^ φ) ^ 2 * ((N ^ ω) ^ 2 * (N ^ β) ^ 2))
    = (N ^ ({c0_stream} * ς)) ^ 2 + (N ^ ({c1_factor} * φ + {c1_depth} * D + {c1_write} * ω + {c1_branch} * β)) ^ 2
""",
)

FIXED_SUM_ANNIHILATION = Claim(
    name="fixed_sum_annihilation",
    used_by=("the change of a weighted sum (`mix`, the multi-stream residual's mixing) whose weights keep their sums "
             "over the summed index (a doubly-stochastic producer) when the values are copies plus a deviation: the "
             "weights' change acts on the deviation only"),
    statement=("A change D of weights whose sums over the summed index stay fixed (sum_j D_jk = 0 for every k) "
               "annihilates values equal along that index: sum_j D_jk X_jr = sum_j D_jk (X_jr - m_r) for every m "
               "(exactly), so the weights' change moves the output only through the values' deviation from their "
               "mean. Deterministic. Exponent reading with the change N^change and the deviation N^deviation: "
               "change + deviation (the sum over the index is the rule's gain)."),
    terms=((("change", F(1)), ("deviation", F(1))),),
    lean_identity="""
∀ (n d : ℕ) (D : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
  (∀ k, ∑ j, D j k = 0) → ∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r)
""",
    lean_scaling="""
∀ (N c v : ℝ), 0 < N →
  (N ^ c * N ^ v) ^ 2 = (N ^ ({c0_change} * c + {c0_deviation} * v)) ^ 2
""",
)

HYPER_STREAM_DEVIATION = Claim(
    name="hyper_stream_deviation",
    used_by=("the multi-stream residual's deviation (`Channel.DEVIATION`): the streams' deviation from their mean over "
             "streams is the earlier blocks' contracted and one block's write, not a sum over depth"),
    statement=("(1) A doubly-stochastic P with entries >= m >= 0 contracts the streams' deviation: for v with "
               "sum_j v_jr = 0 (every feature r), sum_ir (sum_j P_ij v_jr)^2 <= (1 - n m)^2 sum_jr v_jr^2 (P - m J has "
               "row and column sums 1 - n m >= 0 and kills v; Schur test). (2) A deviation that a factor rho in [0, 1) "
               "contracts per block and each block's write adds at most w to obeys d_(l+1) <= rho d_l + w, hence d_L <= "
               "rho^L d_0 + w / (1 - rho) for every L. (3) For a depth-indexed family whose common n*m is at "
               "least delta > 0, every block contracts by at most 1-delta and the recurrence is bounded by "
               "d_0 + w/delta, independently of depth. Deterministic. Exponent reading, conditional on n m "
               "being bounded below uniformly in depth (`sinkhorn_entries`' lower half, bounded logits), with the write's deviation "
               "N^(factor + write): max(start, factor + write): the earlier deviation (contracted) and one block's "
               "write, no depth term."),
    terms=((("start", F(1)),), (("factor", F(1)), ("write", F(1)))),
    lean_identity="""
(∀ (n d : ℕ) (P : Fin n → Fin n → ℝ) (m : ℝ) (v : Fin n → Fin d → ℝ),
    0 ≤ m → (∀ i j, m ≤ P i j) → (∀ i, ∑ j, P i j = 1) → (∀ j, ∑ i, P i j = 1) → (∀ r, ∑ j, v j r = 0) →
    ∑ i, ∑ r, (∑ j, P i j * v j r) ^ 2 ≤ (1 - n * m) ^ 2 * ∑ j, ∑ r, v j r ^ 2) ∧
  (∀ (ρ w : ℝ) (d : ℕ → ℝ), 0 ≤ ρ → ρ < 1 → 0 ≤ w → (∀ l, d (l + 1) ≤ ρ * d l + w) →
    ∀ L, d L ≤ ρ ^ L * d 0 + w / (1 - ρ)) ∧
  ∀ (L n d : ℕ) (P : Fin L → Fin n → Fin n → ℝ) (m δ w : ℝ)
      (v : Fin n → Fin d → ℝ) (a : ℕ → ℝ),
    0 < δ → δ ≤ n * m → n * m ≤ 1 →
    (∀ l i j, m ≤ P l i j) → (∀ l i, ∑ j, P l i j = 1) →
    (∀ l j, ∑ i, P l i j = 1) → (∀ r, ∑ j, v j r = 0) →
    0 ≤ w → 0 ≤ a 0 → (∀ l, a (l + 1) ≤ (1 - δ) * a l + w) →
    (∀ l, ∑ i, ∑ r, (∑ j, P l i j * v j r) ^ 2 ≤ (1 - δ) ^ 2 * ∑ j, ∑ r, v j r ^ 2) ∧
      ∀ k, a k ≤ a 0 + w / δ
""",
    lean_scaling="""
∀ (N ς φ ω : ℝ), 0 < N →
  (N ^ ς) ^ 2 + (N ^ φ * N ^ ω) ^ 2
    = (N ^ ({c0_start} * ς)) ^ 2 + (N ^ ({c1_factor} * φ + {c1_write} * ω)) ^ 2
""",
)

HYPER_DEPTH_BOUND = Claim(
    name="hyper_depth_bound",
    used_by=("the multi-stream residual's forward (the constraint require_le(gap, ONE): the writes summed over "
             "depth stay within the stream's scale)"),
    statement=("With a depth multiplier s = c L^-alpha and per-block write moments E||c_l (x) b_l||^2 = s0^2, the "
               "writes' share of `hyper_stream_forward`'s bound is L (c L^-alpha)^2 s0^2 = L^(1 - 2 alpha) c^2 "
               "s0^2: for alpha >= 1/2 and L >= 1 it is <= c^2 s0^2 (bounded uniformly in depth), and for alpha < "
               "1/2 and c s0 != 0 it exceeds every bound from some depth on (and so does the stream, by the lower "
               "bound of `hyper_stream_forward` for non-cancelling writes). Real arithmetic. The reading is the gap "
               "of the rule's constraint: factor + depth/2 + write + branch - stream <= 0 (the stream is not "
               "dominated by the writes)."),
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
          SINKHORN_ENTRIES, SINKHORN_STEP_DERIVATIVE,
          DOUBLY_STOCHASTIC_CONTRACTION, DOUBLY_STOCHASTIC_PRODUCT, DOUBLY_STOCHASTIC_MEAN,
          HYPER_STREAM_FORWARD, FIXED_SUM_ANNIHILATION, HYPER_STREAM_DEVIATION, HYPER_DEPTH_BOUND)

# further Lean theorems whose axioms the tests check
EXTRA_THEOREMS: tuple[str, ...] = ()

# ----- attainment of the terms the primitives' rules return (`positivity.ATTAINS`, merged by `claims/__init__.py`) ----
_TIES = ("ties with possibly negative correlation can cancel (changes are correlated by construction); a strictly "
         "dominant term is attained by noncancel_strict_dominance")
_ALIGNED = "upper_only: assumed alignment (activation_alignment aligned)"
_DEPTH_COHERENT = "upper_only: coherent depth sum of the blocks' changes (depth_alignment / dilution assumption)"
_DEPTH_CLT = ("upper_only: the CLT part of the depth sum is attained for orthogonal block changes (noncancel_sum), "
              "which holds for the 'prop' / 'local' channels at the first step but is not proved for later steps")
_SINKHORN = ("upper_only: the composition of the per-step bounds of sinkhorn_step_derivative (constant C(kappa, iters)); "
             "no lower bound is proved")
_HYPER_DELTA = {
    "dx0+dx1+gain+gain": ("the mixing's change on the stream's change, of which it sees only the deviation "
                          "(fixed_sum_annihilation): bounded by the change; "),
    "dx1+gain+gain+x0": ("the mixing's change on the stream, of which it sees only the deviation "
                         "(fixed_sum_annihilation): bounded by the stream; "),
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
    # the start's term: hyper_stream_forward's lower half, (||sum_j X0_j||^2) / n, equals ||X0||^2 for copies
    ("hyper_residual", "forward", "hyper_stream_forward", 0, "x0"): "lower: hyper_stream_forward",
    ("hyper_residual", "delta", "doubly_stochastic_contraction", 0, "dx0"):
        ("upper_only: the stream's change contracts through the mixing (its mean over streams is kept, the rest "
         "shrinks) and ties with the blocks' changes can cancel"),
    **{("hyper_residual", "delta", "equicorrelated_sum", 0, role): _DEPTH_COHERENT for role in _HYPER_DELTA},
    **{("hyper_residual", "delta", "equicorrelated_sum", 1, role): _DEPTH_CLT for role in _HYPER_DELTA},
    **{("hyper_residual", "delta", "fixed_sum_annihilation", 0, role): "upper_only: " + _HYPER_DELTA[role] + _TIES
       for role in ("dx1+gain+gain+x0", "dx0+dx1+gain+gain")},
    ("hyper_residual", "backward", "doubly_stochastic_contraction", 0, "in0: g"):
        ("upper_only: M g keeps the gradient's mean over streams and contracts the rest: the whole gradient's "
         "scale only when the streams' gradients are alike"),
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
__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
