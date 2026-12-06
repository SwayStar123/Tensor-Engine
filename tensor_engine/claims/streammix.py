"""Finite weighted sums, executed Sinkhorn bounds, and multi-stream residual identities."""
from __future__ import annotations

from .core import Bounds, F, Claim, PROBABILITY, claim_exports
from .positivity import COMMON_PART, TIES_CONDITIONAL

AREA = "StreamMix"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops.HyperResidual", "TensorEngine.Ops.Sinkhorn",
                                 "TensorEngine.OpsReal", "TensorEngine.Proofs.SinkhornSensitivity.Constants")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- weighted sums: y = s sum_i w_i x_i ------------------------------------------------------------------------

WEIGHTED_SUM_COHERENT = Claim(
    name="weighted_sum_coherent",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("the mix primitive's forward when the sum is coherent at init (the weights and values share a random "
             "source: `provenance`, e.g. streams that start as copies), the route primitive's forward over a top k "
             "read coherent (`Assumptions.init_coherent`, its averaged count), and the multi-stream residual's branch "
             "gradient in "
             "training (sum_i c_i g_i over the streams, aligned)"),
    statement=("A weighted sum as executed (mix: y = s sum_i w_i x_i over n terms) satisfies, deterministically, "
               "(s sum_i w_i x_i)^2 <= n s^2 sum_i (w_i x_i)^2 (Cauchy-Schwarz), with equality when every term "
               "w_i x_i equals one value u (identical copies: the coherent sum, n s u). Exponent reading with n = "
               "N^size terms of scale N^(weight + x) (the products' second moments at one scale; exact when weights "
               "and values are independent, an upper bound for bounded weights) and s = N^factor: size + weight + x "
               "+ factor (a law-of-large-numbers sum). The finite inequality holds pointwise; its exponent reading "
               "at the separate operand scales needs the product moment bound."),
    terms=((("size", F(1)), ("weight", F(1)), ("x", F(1)), ("factor", F(1))),),
    cancels="its n terms are of one order and attain it only when equal; unequal ones can cancel",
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
    bounds=Bounds.EXACT,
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
    bounds=Bounds.UPPER,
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
    counts=("count",),                  # the coherent term is a Cauchy-Schwarz bound: no constants
    terms_kind="bound",
    cancels="its mean term sums count products g_c mu_c of one order, attained only aligned; they can cancel",
    unattained=("the mean term is Cauchy-Schwarz's bound, attained only where g aligns with the vector's mean, and g "
                "is not independent of the vector for a multi-stream mixing M: <M, dM> = <X', g'> - c . dc exactly "
                "(X' = M^T X + c b), and where every other later reader of the stream is degree 0 in it (a norm at "
                "a finite eps only approximately) <X', g'> is the next block's <M, dM> (0 after the last), so "
                "<M, dM> is minus the write alignments c . dc summed over this and the later blocks. Where the "
                "streams and their cotangents are both in consensus (the cotangents': measured, not derived) dM is "
                "one constant, that sum over the stream count: orthogonal over blocks at init (L^-1/2 below the "
                "exponent along depth, L^-1 in the last blocks; measured), coherent in training. Not a rule "
                "(docs/todo.md). The bound is the full count: a reading discounted to sqrt(count) (init) is the "
                "independence reading, no bound along an axis the count grows on (`bound_types._independence_counts`). "
                "Where a use fails is its primitive's `unattained_inputs`"),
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
    bounds=Bounds.EXACT,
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

SINKHORN_STEP_DERIVATIVE = Claim(
    name="sinkhorn_step_derivative",
    bounds=Bounds.UPPER,
    used_by="the sinkhorn primitive's backward and change rules (derivative ~ v / n)",
    statement=("For the executed T-iteration Sinkhorn with T >= 1, n >= 1, |Z_ij| <= H, eps >= 0 and "
               "4 exp(8H) eps <= 1, there is a Jacobian J giving the directional derivative of every output entry "
               "along Z + t dZ at t = 0. J and its transpose have Frobenius-norm gain at most C(H,T)/n, where "
               "C(H,T) = 2 exp(8H) (2 (1 + 8 exp(16H)))^T. The squared power-law factor reads as v - size."),
    terms=((("v", F(1)), ("size", F(-1))),),
    cancels="the cotangent's gauge parts, of its own order, are annihilated: what passes may be their remainder",
    unattained=("two-sided only on the cotangent's part S-weighted orthogonal to the gauge matrices a 1^T + 1 b^T "
                "(findings 2026-11-19); gauge parts pass only through the sums' defects, eps (sigma^2 + eps)^(K-1) "
                "per nonconstant balanced mode for a copy stream's whole mixing gradient, with a crossover eps ~ "
                "sigma^2 the logits' law sets, so mHC's mixer reaches the output at ~L^-0.93 against L^0 "
                "(`experiments/mhc_depth_checks.py`)"),
    lean_identity="""
∀ (n T : ℕ) (ε H : ℝ) (Z : Fin n → Fin n → ℝ),
  1 ≤ n → 1 ≤ T → 0 ≤ ε → (∀ i j, |Z i j| ≤ H) → 4 * Real.exp (8 * H) * ε ≤ 1 →
  let C := 2 * Real.exp (8 * H) * (2 * (1 + 8 * Real.exp (16 * H))) ^ T
  ∃ J : Fin n → Fin n → Fin n → Fin n → ℝ,
    (∀ (dZ : Fin n → Fin n → ℝ) i j,
      HasDerivAt (fun t : ℝ => Ops.sinkhorn T ε (fun a b => Z a b + t * dZ a b) i j)
        (∑ a, ∑ b, J i j a b * dZ a b) 0) ∧
    (∀ dZ : Fin n → Fin n → ℝ,
      ∑ i, ∑ j, (∑ a, ∑ b, J i j a b * dZ a b) ^ 2
        ≤ (C / n) ^ 2 * ∑ a, ∑ b, dZ a b ^ 2) ∧
    ∀ G : Fin n → Fin n → ℝ,
      ∑ a, ∑ b, (∑ i, ∑ j, J i j a b * G i j) ^ 2
        ≤ (C / n) ^ 2 * ∑ i, ∑ j, G i j ^ 2
""",
    lean_scaling="""
∀ (N ν k : ℝ), 0 < N →
  (N ^ ν) ^ 2 / (N ^ k) ^ 2 = (N ^ ({c0_v} * ν + {c0_size} * k)) ^ 2
""",
)

SINKHORN_EXECUTED = Claim(
    name="sinkhorn_executed",
    bounds=Bounds.UPPER,
    used_by=("the sinkhorn primitive's forward and fixed-size column-defect sensitivity rules, and the "
             "hyper_residual deviation rule"),
    statement=("The executed Sinkhorn (`torch_ops.sinkhorn`, the Lean `Ops.sinkhorn` checked against it) is "
               "positive with every column sum at most 1 - eps / (n (1 + n eps) + eps), for every iters and eps >= 0 "
               "and eps = 0 gives unit column sums. If |Z_ij| <= H and 4 exp(8 H) eps <= 1, every entry is between "
               "1 / (4 exp(8 H) n) and 2 exp(8 H) / n, uniformly in the iteration count (with n = N^size, the entries' "
               "two-sided exponent is -size). Thus the deviation "
               "contraction is at most 1 - 1 / (4 exp(8 H)). If every pre-final column sum is at least "
               "m = 1 / (4 exp(8 H)), each defect lies between eps / (T + eps) and eps / (m + eps), hence is "
               "Theta(eps) when n eps = O(1) (in particular for fixed n). The final column-sum map is "
               "eps / m^2-Lipschitz on [m, infinity). A row or column normalization doubles any symmetric "
               "entrywise log-ratio bound between positive inputs. A pointwise v logit perturbation changes "
               "softmax-plus-eps entries by at most exp(+-2 v); each complete row/column round quadruples that "
               "log-ratio bound. After the initial column normalization and r further rounds, the bound is "
               "exp(+-4^(r+1) v); consequently each column sum changes by at most its original value times "
               "exp(4^(r+1) v) - 1. Under the bounded-logit assumptions, every pre-final column sum is at least "
               "1 / (4 exp(8 H)). For two bounded-logit inputs, the next final column step has "
               "column-defect change at most eps / m^2 times the pre-final column-sum change, with the latter "
               "bounded by s_j (exp(2 * 4^(r+1) v) - 1). For a matrix size constant along every declared scaling "
               "axis, the resulting source-constant cotangent bound has exponent eps + cotangent; no growing-size "
               "dimension factor is claimed."),
    terms=((("eps", F(1)), ("change", F(1))), (("size", F(-1)),)),
    counts=("size",),
    terms_kind="bound",
    lean_identity="""
∀ (n : ℕ) (κ ε ρlo ρhi T m : ℝ) (K : Fin n → Fin n → ℝ) (a b : Fin n → ℝ),
  (∀ i j, 0 < K i j) → (∀ i j k l, K i j ≤ κ * K k l) → (∀ i, 0 < a i) → (∀ j, 0 < b j) → 0 ≤ ε →
  0 < ρlo → (∀ i, ρlo ≤ ∑ j, a i * K i j * b j) → (∀ i, ∑ j, a i * K i j * b j ≤ ρhi) →
  0 < m → (∀ j, m ≤ ∑ i, a i * K i j * b j) →
  (∑ i, ∑ j, a i * K i j * b j ≤ T) →
  (∀ j, ∑ i, (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)
      = (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ i j, (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε) * (ρlo / (n * κ ^ 2 * ρhi))
      ≤ (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ j, ε / (T + ε) ≤ 1 - (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ j, 1 - (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε) ≤ ε / (m + ε)) ∧
  (∀ (s : ℝ → ℝ) (s' t : ℝ), HasDerivAt s s' t → m ≤ s t →
    HasDerivAt (fun u => s u / (s u + ε)) (ε * s' / (s t + ε) ^ 2) t ∧
      ε / (s t + ε) ^ 2 ≤ ε / m ^ 2) ∧
  (∀ s s' : ℝ, m ≤ s → m ≤ s' →
    |s / (s + ε) - s' / (s' + ε)| ≤ (ε / m ^ 2) * |s - s'|) ∧
  (∀ (d : ℝ) (A B : Fin n → Fin n → ℝ), 0 ≤ d →
    (∀ i j, 0 < A i j) → (∀ i j, 0 < B i j) →
    (∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) →
    (∀ i j, Real.exp (-2 * d) * Ops.sinkhornRows ε A i j ≤ Ops.sinkhornRows ε B i j ∧
      Ops.sinkhornRows ε B i j ≤ Real.exp (2 * d) * Ops.sinkhornRows ε A i j) ∧
    (∀ i j, Real.exp (-2 * d) * Ops.sinkhornCols ε A i j ≤ Ops.sinkhornCols ε B i j ∧
      Ops.sinkhornCols ε B i j ≤ Real.exp (2 * d) * Ops.sinkhornCols ε A i j)) ∧
  (∀ (v : ℝ) (Z Z' : Fin n → Fin n → ℝ),
    (∀ i j, |Z i j - Z' i j| ≤ v) →
    ∀ i j, Real.exp (-2 * v) * Ops.sinkhornSoftmax ε Z i j ≤ Ops.sinkhornSoftmax ε Z' i j ∧
      Ops.sinkhornSoftmax ε Z' i j ≤ Real.exp (2 * v) * Ops.sinkhornSoftmax ε Z i j) ∧
  (∀ (r : ℕ) (d : ℝ) (A B : Fin n → Fin n → ℝ), 0 ≤ d →
    (∀ i j, 0 < A i j) → (∀ i j, 0 < B i j) →
    (∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) →
    ∀ i j, Real.exp (-((4 : ℝ) ^ r * d)) * Ops.sinkhornRounds ε r A i j ≤ Ops.sinkhornRounds ε r B i j ∧
      Ops.sinkhornRounds ε r B i j ≤ Real.exp ((4 : ℝ) ^ r * d) * Ops.sinkhornRounds ε r A i j) ∧
  (∀ (r : ℕ) (v : ℝ) (Z Z' : Fin n → Fin n → ℝ),
    (∀ i j, |Z i j - Z' i j| ≤ v) →
    ∀ i j, Real.exp (-((4 : ℝ) ^ (r + 1) * v)) *
        Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z)) i j ≤
      Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z')) i j ∧
      Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z')) i j ≤
        Real.exp ((4 : ℝ) ^ (r + 1) * v) *
          Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z)) i j) ∧
  (∀ (d : ℝ) (A B : Fin n → Fin n → ℝ), 0 ≤ d → (∀ i j, 0 ≤ A i j) →
    (∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j) →
    ∀ j, |(∑ i, A i j) - ∑ i, B i j| ≤ (Real.exp d - 1) * ∑ i, A i j) ∧
  (∀ (iters : ℕ) (Z : Fin n → Fin n → ℝ),
    (∀ i j, 0 < Ops.sinkhorn iters ε Z i j) ∧
    (∀ j, ∑ i, Ops.sinkhorn iters ε Z i j ≤ 1 - ε / (n * (1 + n * ε) + ε)) ∧
    (ε = 0 → ∀ j, ∑ i, Ops.sinkhorn iters ε Z i j = 1)) ∧
  (∀ (iters : ℕ) (H : ℝ) (Z : Fin n → Fin n → ℝ), 1 ≤ n →
    (∀ i j, |Z i j| ≤ H) → 4 * Real.exp (8 * H) * ε ≤ 1 →
    ∀ i j, 1 / (4 * Real.exp (8 * H) * n) ≤ Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i j ≤ 2 * Real.exp (8 * H) / n) ∧
  (∀ (r : ℕ) (H : ℝ) (Z : Fin n → Fin n → ℝ), 1 ≤ n →
    (∀ i j, |Z i j| ≤ H) → 4 * Real.exp (8 * H) * ε ≤ 1 →
    ∀ j, 1 / (4 * Real.exp (8 * H)) ≤ ∑ i, Ops.sinkhornRows ε
      (Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z))) i j) ∧
  ∀ (r : ℕ) (H v : ℝ) (Z Z' : Fin n → Fin n → ℝ), 1 ≤ n →
    (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) →
    (∀ i j, |Z i j - Z' i j| ≤ v) → 4 * Real.exp (8 * H) * ε ≤ 1 →
    let A := Ops.sinkhornRows ε (Ops.sinkhornRounds ε r
      (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z)))
    let B := Ops.sinkhornRows ε (Ops.sinkhornRounds ε r
      (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z')))
    ∀ j, |(1 - ∑ i, Ops.sinkhornCols ε A i j) - (1 - ∑ i, Ops.sinkhornCols ε B i j)| ≤
      (ε / (1 / (4 * Real.exp (8 * H))) ^ 2) *
        ((Real.exp (2 * (4 : ℝ) ^ (r + 1) * v) - 1) * ∑ i, A i j)
""",
    lean_scaling="""
∀ (N e v k : ℝ), 0 < N →
  (N ^ (e + v)) ^ 2 = (N ^ ({c0_eps} * e + {c0_change} * v)) ^ 2 ∧
    (N ^ k)⁻¹ = N ^ ({c1_size} * k)
""",
    facts={"eps_zero_column_sums_one": """
∀ (n iters : ℕ) (Z : Fin n → Fin n → ℝ) (j : Fin n), ∑ i, Ops.sinkhorn iters 0 Z i j = 1"""},
)

# ----- stream mixing ------------------------------------------------------------------------------------------------

FIXED_SUM_ANNIHILATION = Claim(
    name="fixed_sum_annihilation",
    bounds=Bounds.EXACT,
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
    bounds=Bounds.UPPER,
    used_by=("the multi-stream residual's deviation (`Channel.DEVIATION`) and mixing change: the streams' deviation "
             "from their mean over streams is the earlier blocks' contracted, one block's write and the column sums' "
             "variation times the mean, not a sum over depth; a mixing change reaches the mean only through its "
             "column sums"),
    statement=("If M has entry floor delta >= 0 and column sums in [1 - eta_hi, 1 - eta_lo], the transpose action "
               "on inputs within R of a copy-constant m differs from delta sum_j v_j + (1 - n delta - eta_lo) m by "
               "at most (1 - n delta - eta_lo) R + (eta_hi - eta_lo) |m| per coordinate. For any two mixers, "
               "the change acting on a copy-constant m equals their column-sum change times m. For two executed "
               "Sinkhorn mixers at the same eps and T >= 1, n >= 1, with 0 <= eps <= 1/2 and bounded logits "
               "(|Z_ij|, |Z'_ij| <= H), a pointwise logit difference <= v gives a bound "
               "eps C(H) rho(H)^(T-1) v |m| on this action, using the constants of sinkhorn_column_sensitivity. "
               "The action is zero at eps = 0. Exponent reading eps + change + mean, change the mixer's change as "
               "the sinkhorn delta rule bounds it (v - size): at a fixed stream count, the logit change's exponent."),
    terms=((("eps", F(1)), ("change", F(1)), ("mean", F(1))),),
    lean_identity="""
(∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (delta etaLo etaHi R : ℝ) (v : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
    0 ≤ delta → 0 ≤ R → (∀ j k, delta ≤ M j k) →
    (∀ k, 1 - etaHi ≤ ∑ j, M j k) → (∀ k, ∑ j, M j k ≤ 1 - etaLo) →
    (∀ j r, |v j r - m r| ≤ R) →
    ∀ k r, |(∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r)|
      ≤ (1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r|) ∧
  (∀ (n d : ℕ) (M M' : Fin n → Fin n → ℝ) (m : Fin d → ℝ) (k : Fin n) (r : Fin d),
    ∑ j, (M' j k - M j k) * m r = ((∑ j, M' j k) - ∑ j, M j k) * m r) ∧
  ∀ (n d T : ℕ) (ε H v : ℝ) (Z Z' : Fin n → Fin n → ℝ) (m : Fin d → ℝ),
    1 ≤ n → 1 ≤ T → 0 ≤ ε → ε ≤ 1 / 2 →
    (∀ i j, |Z i j| ≤ H) → (∀ i j, |Z' i j| ≤ H) → (∀ i j, |Z' i j - Z i j| ≤ v) →
    let M := Ops.sinkhorn T ε Z
    let M' := Ops.sinkhorn T ε Z'
    let ρ := 1 - 1 / (SinkhornSensitivity.sinkR (H + 1) + 1) ^ 5
    ∀ k r, |∑ j, (M' j k - M j k) * m r|
      ≤ ε * SinkhornSensitivity.sinkC1Bar H * ρ ^ (T - 1) * v * |m r|
""",
    lean_scaling="""
∀ (N e c μ : ℝ), 0 < N →
  (N ^ e * N ^ c * N ^ μ) ^ 2 = (N ^ ({c0_eps} * e + {c0_change} * c + {c0_mean} * μ)) ^ 2
""",
)

COLUMN_SUBSTOCHASTIC_TRANSPORT = Claim(
    name="column_substochastic_transport",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    used_by=("the multi-stream residual's stream terms: the stream through the mixing (forward and delta) and the "
             "stream's gradient M g (backward), for the executed matrix whose rows are not normalised"),
    statement=("A nonnegative matrix with column sums at most one is nonexpansive in the forward maximum norm and "
               "backward summed norm. Products remain nonnegative and have column bound at most the product of the "
               "factor bounds. The exponent reading x is upper-only."),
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
    bounds=Bounds.UPPER,
    used_by=("the multi-stream residual's forward (the constraint require_le(gap, ONE): the writes summed over "
             "depth stay within the stream's scale)"),
    statement=("With fixed nonnegative column-substochastic mixers, compare an executed Ops.hyperUpdate stack "
               "with the same stack with writes disabled. For L >= 1, writes with square-integrable, mean-zero "
               "coordinates, uncorrelated in every pair of coordinates across distinct blocks, and total "
               "second moment at most s0^2 per block, the expected squared Frobenius deviation is at most "
               "n L (c L^-alpha)^2 s0^2, hence at most n c^2 s0^2 for alpha >= 1/2. For the one-stream "
               "one-feature stack with the exact Sinkhorn mixer at zero logits, zero initial stream, and "
               "orthogonal centered scalar writes of second moment s0^2, the executed output's second moment "
               "exceeds every constant for all sufficiently large L if alpha < 1/2 and c s0 is nonzero. "
               "The upper write-to-stream RMS gap reads as factor + depth/2 + write + branch - stream."),
    terms=((("factor", F(1)), ("depth", F(1, 2)), ("write", F(1)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity=PROBABILITY + """,
  (∀ (L n d : ℕ) (c α s₀ : ℝ) (M : ℕ → Fin n → Fin n → ℝ)
      (w : ℕ → Ω → Fin n → ℝ) (b : ℕ → Ω → Fin d → ℝ) (X Y : ℕ → Ω → Fin n → Fin d → ℝ),
    1 ≤ L →
    (∀ l j k, 0 ≤ M l j k) → (∀ l k, ∑ j, M l j k ≤ 1) →
    (∀ l < L, ∀ k r, MemLp (fun ω => w l ω k * b l ω r) 2) →
    (∀ l < L, ∀ k r, ∫ ω, w l ω k * b l ω r = 0) →
    (∀ l < L, ∀ i < L, l ≠ i → ∀ k j r q,
      ∫ ω, (w l ω k * b l ω r) * (w i ω j * b i ω q) = 0) →
    (∀ l < L, (∫ ω, ∑ k, ∑ r, (w l ω k * b l ω r) ^ 2) ≤ s₀ ^ 2) →
    Y 0 = X 0 →
    let s := c * (L : ℝ) ^ (-α)
    (∀ l < L, ∀ ω, X (l + 1) ω = Ops.hyperUpdate s (X l ω) (M l) (w l ω) (b l ω)) →
    (∀ l < L, ∀ ω, Y (l + 1) ω = Ops.hyperUpdate 0 (Y l ω) (M l) (w l ω) (b l ω)) →
    let D := fun ω => ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2
    Integrable D ∧ (∫ ω, D ω) ≤ (n : ℝ) * L * s ^ 2 * s₀ ^ 2 ∧
      (1 / 2 ≤ α → (∫ ω, D ω) ≤ (n : ℝ) * c ^ 2 * s₀ ^ 2)) ∧
  ∀ (c α s₀ B : ℝ) (u : ℕ → Ω → ℝ),
    α < 1 / 2 → c * s₀ ≠ 0 →
    (∀ l, MemLp (u l) 2) → (∀ l, ∫ ω, u l ω = 0) →
    (∀ l i, l ≠ i → ∫ ω, u l ω * u i ω = 0) →
    (∀ l, ∫ ω, (u l ω) ^ 2 = s₀ ^ 2) →
    let M := Ops.sinkhorn (n := 1) 1 (0 : ℝ) (fun _ _ => 0)
    let X : ℝ → ℕ → Ω → Fin 1 → Fin 1 → ℝ := fun s =>
      Nat.rec (fun _ _ _ => 0) (fun l Xl ω => Ops.hyperUpdate s (Xl ω) M (fun _ => 1) (fun _ => u l ω))
    ∃ L₀ : ℕ, ∀ L : ℕ, L₀ ≤ L →
      B < ∫ ω, (X (c * (L : ℝ) ^ (-α)) L ω 0 0) ^ 2
""",
    lean_scaling="""
∀ (N D φ ω β ς : ℝ), 0 < N →
  N ^ D * ((N ^ φ) ^ 2 * ((N ^ ω) ^ 2 * (N ^ β) ^ 2)) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_write} * ω + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
)

HYPER_DEPTH_SUM_COHERENT = Claim(
    name="hyper_depth_sum_coherent",
    used_by=("the multi-stream residual's forward for writes read as one vector (`Assumptions.depth_tied`): the "
             "constraint require_le(gap, ONE) in place of `hyper_depth_bound`'s orthogonal reading"),
    statement=("The executed stack X_(l+1) = `Ops.hyperUpdate` s X_l M_l c_l b_l (`torch_ops.hyper_update`) with "
               "nonnegative mixings whose column sums are at most one, in real arithmetic, any mixings, writes and "
               "branches (no independence): its writes' part X_L - Y_L (Y the same stack at s = 0) has "
               "||X_L - Y_L||_F^2 <= n L s^2 sum_(l<L) ||c_l||^2 ||b_l||^2 (each feature's streams move by at most "
               "the largest write per block, then Cauchy-Schwarz over the blocks). Column sums exactly one (the "
               "executed Sinkhorn at eps = 0) and one write c = 1, b in every block give X_L - Y_L = s L b on every "
               "stream, n s^2 L^2 ||b||^2. The reading (n = O(1), the sum over blocks at most L times the largest) is "
               "the gap of the rule's constraint: factor + depth + write + branch - stream <= 0."),
    terms=((("factor", F(1)), ("depth", F(1)), ("write", F(1)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity="""
(∀ (L n d : ℕ) (s : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Fin n → ℝ) (b : ℕ → Fin d → ℝ)
    (X Y : ℕ → Fin n → Fin d → ℝ),
    (∀ l j k, 0 ≤ M l j k) → (∀ l k, ∑ j, M l j k ≤ 1) → Y 0 = X 0 →
    (∀ l, X (l + 1) = Ops.hyperUpdate s (X l) (M l) (c l) (b l)) →
    (∀ l, Y (l + 1) = Ops.hyperUpdate 0 (Y l) (M l) (c l) (b l)) →
    ∑ k, ∑ r, (X L k r - Y L k r) ^ 2
      ≤ (n : ℝ) * L * s ^ 2 * ∑ l ∈ Finset.range L, (∑ k, c l k ^ 2) * ∑ r, b l r ^ 2) ∧
  ∀ (L n d : ℕ) (s : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (b : Fin d → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ),
    (∀ l k, ∑ j, M l j k = 1) → Y 0 = X 0 →
    (∀ l, X (l + 1) = Ops.hyperUpdate s (X l) (M l) (fun _ => 1) b) →
    (∀ l, Y (l + 1) = Ops.hyperUpdate 0 (Y l) (M l) (fun _ => 1) b) →
    ∀ k r, X L k r - Y L k r = s * L * b r
""",
    lean_scaling="""
∀ (N D φ ω β ς : ℝ), 0 < N →
  (N ^ D) ^ 2 * ((N ^ φ) ^ 2 * ((N ^ ω) ^ 2 * (N ^ β) ^ 2)) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_write} * ω + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
)

CLAIMS = (WEIGHTED_SUM_COHERENT, WEIGHTED_SUM_ORTHOGONAL, COEFFICIENT_GRADIENT, WEIGHTED_SUM_VJP,
          SINKHORN_STEP_DERIVATIVE, SINKHORN_EXECUTED,
          FIXED_SUM_ANNIHILATION, HYPER_STREAM_DEVIATION, COLUMN_SUBSTOCHASTIC_TRANSPORT, HYPER_DEPTH_BOUND,
          HYPER_DEPTH_SUM_COHERENT)

# further Lean theorems whose axioms the tests check
# spectral_view.md §1 (S1, S2, S2′(a)); not read by a rule
EXTRA_THEOREMS: tuple[str, ...] = (
    "sinkhorn_cross_ratio_invariant",
    "sinkhorn_eps_step_hasDerivAt",
    "sinkhorn_round_osc",
    "sinkhorn_round_kernels_executed",
    "sinkhorn_round_osc_executed",
    "sinkhorn_round_osc_invariant",
    "sinkhorn_step_weighted_contraction",
)

# ----- attainment of the terms the primitives' rules return (`positivity.ATTAINS`, merged by `claims/__init__.py`) ----
_TIES = ("ties with possibly negative correlation can cancel (changes are correlated by construction); a strictly "
         "dominant term is attained by noncancel_strict_dominance")
_ALIGNED = "upper_only: assumed alignment (activation_alignment aligned)"
_DEPTH_COHERENT = "upper_only: coherent depth sum of the blocks' changes (the stated depth-coherence policy)"
_DEPTH_CLT = ("upper_only: the CLT part of the depth sum is attained for orthogonal block changes (noncancel_sum), "
              "which holds for the 'prop' / 'local' channels at the first step but is not proved for later steps")
_SINKHORN = ("upper_only: the composition of the per-step bounds of sinkhorn_step_derivative (constant C(kappa, "
             "iters)); no lower bound is proved")
_HYPER_DELTA = {
    "dx0+dx1+gain+gain": ("the mixing's change on the stream's change, its deviation (fixed_sum_annihilation) and, "
                          "with a column defect, its mean (hyper_stream_deviation): bounded by the change; "),
    "dx1+gain+gain+x0": ("the mixing's change on the stream, its deviation (fixed_sum_annihilation) and, with a "
                         "column defect, its mean (hyper_stream_deviation): bounded by the stream; "),
    "dx2+dx3+factor+gain": "second-order term (the write's change on the branch's change); ",
    "dx2+factor+gain+x3": "the write vector's change on the branch; ",
    "dx3+factor+gain+x2": "the branch's change through the write vector; ",
}
# the deviation channel (the change rule on the streams' deviations): over the streams only, no depth sum
_HYPER_DEVIATION = {
    "dev0+dx1+gain+gain": "the mixing's change on the stream's deviation (fixed_sum_annihilation): bounded by it; ",
    "dx0+dx1+gain": "the mixing's change on the deviation's change (fixed_sum_annihilation): bounded by it; ",
    "dx1+gain+x0": "the mixing's change on the mean through the column sums (hyper_stream_deviation); ",
    "dx2+factor+x3": _HYPER_DELTA["dx2+factor+gain+x3"], "dx3+factor+x2": _HYPER_DELTA["dx3+factor+gain+x2"],
    "dx2+dx3+factor": _HYPER_DELTA["dx2+dx3+factor+gain"],
}
_STREAMS_CLT = ("upper_only: the CLT part of the sum over the streams needs their terms uncorrelated, not established "
                "for the mixing's change")

# the CLT sum over the dims a mix is not coherent along, of its coherent partial sums: attained where those are
_COHERENT_PARTS = "upper_only: the coherent partial sums it adds can cancel unless their common contribution is nonzero"

ATTAINS_ENTRIES: dict[tuple[str, str, str, int, str], str] = {
    # ----- mix: s sum_i w_i x_i -----
    # coherent along some summed dims: that coherent sum (per CLT coordinate) under the CLT sum over the rest
    ("mix", "forward", "weighted_sum_coherent", 0, "factor+gain+x_values+x_weights"):
        "upper_only: attainment needs a nonvanishing common contribution (stated: coherent averages)",
    **{("mix", "forward", "equicorrelated_sum", term, "factor+gain+x_values+x_weights"): _COHERENT_PARTS
       for term in (0, 1)},
    # orthogonal terms: E[y^2] = s^2 sum_i E[u_i^2] exactly, the term is the whole (nonnegative) sum
    ("mix", "forward", "weighted_sum_orthogonal", 0, "factor+x_values+x_weights"): "exact",
    **{("mix", "delta", "equicorrelated_sum", 0, role): _ALIGNED
       for role in ("dx_values+dx_weights+factor+gain", "dx_weights+factor+gain+x_values",
                    "dx_values+factor+gain+x_weights")},
    **{("mix", "delta", "equicorrelated_sum", 1, role): "exact"
       for role in ("dx_values+dx_weights+factor+gain", "dx_weights+factor+gain+x_values",
                    "dx_values+factor+gain+x_weights")},
    # the summand: the product's change (mul_delta) under the sum's gain
    **{("mix", "delta", "mul_delta", term, role): TIES_CONDITIONAL
       for term, role in ((0, "dx_weights+factor+gain+x_values"), (1, "dx_values+factor+gain+x_weights"),
                          (2, "dx_values+dx_weights+factor+gain"))},
    # the common part's size (`rulelang.common_part`), a factor of the coefficient gradient's mean term
    ("mix", "backward", "equicorrelated_sum", 0, "in_weights: factor+g+x_values"): COMMON_PART,
    ("mix", "backward", "coefficient_gradient", 0, "in_weights: factor+g+x_values"):
        "upper_only: the mean term needs g aligned with the values (training alignment)",
    ("mix", "backward", "coefficient_gradient", 1, "in_weights: factor+g+x_values"): "exact",
    # the values' gradient s sum_k w_ik g_k: exact per target, summed over the targets (one term without targets)
    ("mix", "backward", "weighted_sum_vjp", 0, "in_values: factor+g+gain+x_weights"): "exact",
    ("mix", "backward", "equicorrelated_sum", 0, "in_values: factor+g+gain+x_weights"): _ALIGNED,
    ("mix", "backward", "equicorrelated_sum", 1, "in_values: factor+g+gain+x_weights"): "exact",
    # ----- sinkhorn -----
    # entries Theta(1/n): the claim's own lower half (bounded logits)
    ("sinkhorn", "forward", "sinkhorn_executed", 1, "1"): "lower: sinkhorn_executed",
    ("sinkhorn", "delta", "sinkhorn_step_derivative", 0, "dx0"): _SINKHORN,
    ("sinkhorn", "backward", "sinkhorn_step_derivative", 0, "in0: g"): _SINKHORN,
    # the copy rule's source-constant part (`Sinkhorn.copy_backward`): the column defect's sensitivity times g
    ("sinkhorn", "backward", "sinkhorn_executed", 0, "in0: g"):
        ("upper_only: sinkhorn_executed bounds the column defect's change by eps / m^2 times the pre-final column "
         "sums' change, not below (a logit change along a column's own scaling leaves the defect fixed)"),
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
    **{("hyper_residual", "delta", claim, 0, "emit prop_grown: " + role): "upper_only: " + _HYPER_DELTA[role] + _TIES
       for claim in ("fixed_sum_annihilation", "hyper_stream_deviation")
       for role in ("dx1+gain+gain+x0", "dx0+dx1+gain+gain")},
    **{("hyper_residual", "delta", "equicorrelated_sum", term, "emit prop_grown: " + role):
       (_DEPTH_COHERENT if term == 0 else _DEPTH_CLT)
       for term in (0, 1) for role in ("dx1+gain+gain+x0", "dx0+dx1+gain+gain")},
    **{("hyper_residual", "delta", "mul_delta", term, role): TIES_CONDITIONAL
       for term, role in ((0, "dx2+factor+gain+x3"), (1, "dx3+factor+gain+x2"), (2, "dx2+dx3+factor+gain"))},
    **{("hyper_residual", "delta", "mul_delta", term, role): TIES_CONDITIONAL
       for term, role in ((0, "dx2+factor+x3"), (1, "dx3+factor+x2"), (2, "dx2+dx3+factor"))},
    **{("hyper_residual", "delta", "fixed_sum_annihilation", 0, prefix + role):
       "upper_only: " + _HYPER_DEVIATION[role] + _TIES
       for role, prefix in (("dev0+dx1+gain+gain", ""), ("dev0+dx1+gain+gain", "emit prop_grown: "),
                            ("dx0+dx1+gain", ""))},
    ("hyper_residual", "delta", "hyper_stream_deviation", 0, "dx1+gain+x0"):
        "upper_only: " + _HYPER_DEVIATION["dx1+gain+x0"] + _TIES,
    **{("hyper_residual", "delta", "equicorrelated_sum", term, prefix + "dev0+dx1+gain+gain"):
       _DEPTH_COHERENT if term == 0 else _DEPTH_CLT for term in (0, 1) for prefix in ("", "emit prop_grown: ")},
    **{("hyper_residual", "delta", "equicorrelated_sum", term, role): _ALIGNED if term == 0 else _STREAMS_CLT
       for term in (0, 1) for role in ("dx0+dx1+gain", "dx1+gain+x0")},
    ("hyper_residual", "backward", "column_substochastic_transport", 0, "in0: g"):
        "upper_only: the transport does not expand the gradient (sum over streams); no lower order is proved",
    **{("hyper_residual", "backward", "equicorrelated_sum", 0, role): COMMON_PART
       for role in ("in1: g+x0", "in2: factor+g+x3")},
    ("hyper_residual", "backward", "coefficient_gradient", 0, "in1: g+x0"):
        "upper_only: the mean term needs g aligned with the stream (training alignment)",
    ("hyper_residual", "backward", "coefficient_gradient", 1, "in1: g+x0"): "exact",
    ("hyper_residual", "backward", "coefficient_gradient", 0, "in2: factor+g+x3"):
        "upper_only: the mean term needs g aligned with the branch (training alignment)",
    ("hyper_residual", "backward", "coefficient_gradient", 1, "in2: factor+g+x3"): "exact",
    ("hyper_residual", "backward", "weighted_sum_coherent", 0, "in3: factor+g+x2"):
        "upper_only: attainment needs aligned stream gradients (stated: stream-gradient independence)",
    ("hyper_residual", "backward", "weighted_sum_orthogonal", 0, "in3: factor+g+x2"): "exact",
}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
