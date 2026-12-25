"""Finite weighted sums, executed Sinkhorn bounds, and multi-stream residual identities."""
from __future__ import annotations

from .core import Bounds, F, Claim, LowerCredit, PROBABILITY, claim_exports
from .positivity import ALIGNED_ROW, COMMON_PART, TIES_CONDITIONAL
from ..assumptions import (BOUNDED_LOGITS, COEFFICIENT_GRADIENT_INDEPENDENCE, COHERENT_AVERAGE, ORTHOGONAL_TERMS,
                          STREAM_GRADIENT_INDEPENDENCE)

AREA = "StreamMix"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.Calculus.Deriv.Basic", "Mathlib.Probability.Moments.Basic",
                                 "TensorEngine.Ops.HyperResidual", "TensorEngine.Ops.Sinkhorn",
                                 "TensorEngine.OpsReal")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")

# ----- weighted sums: y = s sum_i w_i x_i ------------------------------------------------------------------------

WEIGHTED_SUM_COHERENT = Claim(
    name="weighted_sum_coherent",
    bounds=Bounds.UPPER,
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
    rests=(COHERENT_AVERAGE,),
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
  (n : ℕ) (s : ℝ) (u : Fin n → Ω → ℝ)
  (hr_memlp_two : ∀ i, MemLp (u i) 2 volume)
  (hp_orthogonal_mixed_terms : ∀ i j, i ≠ j → ∫ ω, u i ω * u j ω = 0),
  ∫ ω, (s * ∑ i, u i ω) ^ 2 = s ^ 2 * ∑ i, ∫ ω, (u i ω) ^ 2
""",
    lean_scaling="""
∀ (N k κ a ξ : ℝ), 0 < N →
  (N ^ κ) ^ 2 * (N ^ k * ((N ^ a) ^ 2 * (N ^ ξ) ^ 2))
    = (N ^ ({c0_size} * k + {c0_weight} * a + {c0_x} * ξ + {c0_factor} * κ)) ^ 2
""",
    rests=(STREAM_GRADIENT_INDEPENDENCE, ORTHOGONAL_TERMS),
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
  ∀ (hr_memlp_two : ∀ c, MemLp (ξ c) 2 volume),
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
    rests=(COEFFICIENT_GRADIENT_INDEPENDENCE,),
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
    terms_kind="bound",
    used_by="the sinkhorn primitive's backward and change rules (derivative ~ v / n)",
    statement=("One executed Sinkhorn step y_i = x_i / (sum_k x_k + eps) (positive x, eps >= 0, a row or a column) "
               "along any curve with relative derivative w has dy_i = y_i (w_i - sum_k x_k w_k / (sum_k x_k + eps)) "
               "(HasDerivAt), i.e. y_i (w_i - m) with m = sum_k y_k w_k. "
               "For weights y_k >= 0 summing to at most 1 (the step's sum is 1 - eps / (sum_k x_k + eps)) with y_k <= "
               "ymax, deterministically sum_i (w_i - m)^2 <= 2 (1 + n ymax) sum_i w_i^2 and sum_i (y_i (w_i - m))^2 <= "
               "ymax^2 2 (1 + n ymax) sum_i w_i^2 (m^2 <= (sum_k y_k) sum_k y_k w_k^2 <= ymax sum_k w_k^2, Jensen). "
               "With entries ymax <= kappa^2 / n "
               "(`sinkhorn_executed`) each step's relative-change map has l2 gain at most sqrt(2 (1 + kappa^2)), "
               "independent of n; composing the 2 T steps of T iterations (a fixed count) and dP = P (x) w with "
               "P <= kappa^2 / n gives |dP| <= C(kappa, T) |dlogits| / n, and the backward map (its adjoint) the "
               "same: exponent v - size, an upper bound (the composition's constant is not optimised, and the "
               "lower bound is not proved). The first step's softmax is the same map with x = exp(logits)."),
    terms=((("v", F(1)), ("size", F(-1))),),
    unattained=("two-sided only on the cotangent's part S-weighted orthogonal to the gauge matrices a 1^T + 1 b^T "
                "(findings 2026-11-19); gauge parts pass only through the sums' defects, eps (sigma^2 + eps)^(K-1) "
                "per nonconstant balanced mode for a copy stream's whole mixing gradient, with a crossover eps ~ "
                "sigma^2 the logits' law sets, so mHC's mixer reaches the output at ~L^-0.93 against L^0 "
                "(`experiments/mhc_depth_checks.py`)"),
    lean_identity="""
(∀ (n : ℕ) (ε t₀ : ℝ) (x : ℝ → Fin n → ℝ) (w : Fin n → ℝ) (i : Fin n),
    ∀ (hf_sinkhorn_epsilon : 0 ≤ ε), ∀ (hd_sinkhorn_positive : ∀ k, 0 < x t₀ k),
    ∀ (hd_relative_velocity : ∀ k, HasDerivAt (fun t => x t k) (x t₀ k * w k) t₀),
    HasDerivAt (fun t : ℝ => x t i / ((∑ k, x t k) + ε))
      ((x t₀ i / ((∑ k, x t₀ k) + ε)) * (w i - (∑ k, x t₀ k * w k) / ((∑ k, x t₀ k) + ε))) t₀) ∧
  ∀ (n : ℕ) (ymax : ℝ) (y w : Fin n → ℝ),
    ∀ (hd_subprobability_row : ∀ k, 0 ≤ y k), ∀ (hd_entry_envelope : ∀ k, y k ≤ ymax),
    ∀ (hd_subprobability_row : ∑ k, y k ≤ 1),
    ∑ i, (w i - ∑ k, y k * w k) ^ 2 ≤ 2 * (1 + n * ymax) * ∑ i, w i ^ 2 ∧
      ∑ i, (y i * (w i - ∑ k, y k * w k)) ^ 2 ≤ ymax ^ 2 * (2 * (1 + n * ymax) * ∑ i, w i ^ 2)
""",
    lean_scaling="""
∀ (N ν k : ℝ), 0 < N →
  (N ^ ν) ^ 2 / (N ^ k) ^ 2 = (N ^ ({c0_v} * ν + {c0_size} * k)) ^ 2
""",
    rests=(BOUNDED_LOGITS,),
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
  ∀ (hd_sinkhorn_positive : ∀ i j, 0 < K i j), (∀ i j k l, K i j ≤ κ * K k l) →
  ∀ (hd_sinkhorn_positive : ∀ i, 0 < a i), ∀ (hd_sinkhorn_positive : ∀ j, 0 < b j), ∀ (hf_sinkhorn_epsilon : 0 ≤ ε),
  ∀ (hd_sinkhorn_mass : 0 < ρlo), ∀ (hd_sinkhorn_mass : ∀ i, ρlo ≤ ∑ j, a i * K i j * b j), ∀ (hd_sinkhorn_mass : ∀ i,
  ∑ j, a i * K i j * b j ≤ ρhi),
  ∀ (hd_sinkhorn_mass : 0 < m), ∀ (hd_sinkhorn_mass : ∀ j, m ≤ ∑ i, a i * K i j * b j),
  ∀ (hd_sinkhorn_mass : (∑ i, ∑ j, a i * K i j * b j ≤ T)),
  (∀ j, ∑ i, (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)
      = (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ i j, (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε) * (ρlo / (n * κ ^ 2 * ρhi))
      ≤ (a i * K i j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ j, ε / (T + ε) ≤ 1 - (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε)) ∧
  (∀ j, 1 - (∑ k, a k * K k j * b j) / (∑ k, a k * K k j * b j + ε) ≤ ε / (m + ε)) ∧
  (∀ (s : ℝ → ℝ) (s' t : ℝ), ∀ (hd_curve_derivative : HasDerivAt s s' t), ∀ (hd_sinkhorn_mass : m ≤ s t),
    HasDerivAt (fun u => s u / (s u + ε)) (ε * s' / (s t + ε) ^ 2) t ∧
      ε / (s t + ε) ^ 2 ≤ ε / m ^ 2) ∧
  (∀ s s' : ℝ, ∀ (hd_sinkhorn_mass : m ≤ s), ∀ (hd_sinkhorn_mass : m ≤ s'),
    |s / (s + ε) - s' / (s' + ε)| ≤ (ε / m ^ 2) * |s - s'|) ∧
  (∀ (d : ℝ) (A B : Fin n → Fin n → ℝ), ∀ (hd_perturbation_radius : 0 ≤ d),
    ∀ (hd_sinkhorn_positive : ∀ i j, 0 < A i j), ∀ (hd_sinkhorn_positive : ∀ i j, 0 < B i j),
    ∀ (hd_perturbation_radius : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j),
    (∀ i j, Real.exp (-2 * d) * Ops.sinkhornRows ε A i j ≤ Ops.sinkhornRows ε B i j ∧
      Ops.sinkhornRows ε B i j ≤ Real.exp (2 * d) * Ops.sinkhornRows ε A i j) ∧
    (∀ i j, Real.exp (-2 * d) * Ops.sinkhornCols ε A i j ≤ Ops.sinkhornCols ε B i j ∧
      Ops.sinkhornCols ε B i j ≤ Real.exp (2 * d) * Ops.sinkhornCols ε A i j)) ∧
  (∀ (v : ℝ) (Z Z' : Fin n → Fin n → ℝ),
    ∀ (hd_perturbation_radius : ∀ i j, |Z i j - Z' i j| ≤ v),
    ∀ i j, Real.exp (-2 * v) * Ops.sinkhornSoftmax ε Z i j ≤ Ops.sinkhornSoftmax ε Z' i j ∧
      Ops.sinkhornSoftmax ε Z' i j ≤ Real.exp (2 * v) * Ops.sinkhornSoftmax ε Z i j) ∧
  (∀ (r : ℕ) (d : ℝ) (A B : Fin n → Fin n → ℝ), ∀ (hd_perturbation_radius : 0 ≤ d),
    ∀ (hd_sinkhorn_positive : ∀ i j, 0 < A i j), ∀ (hd_sinkhorn_positive : ∀ i j, 0 < B i j),
    ∀ (hd_perturbation_radius : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j),
    ∀ i j, Real.exp (-((4 : ℝ) ^ r * d)) * Ops.sinkhornRounds ε r A i j ≤ Ops.sinkhornRounds ε r B i j ∧
      Ops.sinkhornRounds ε r B i j ≤ Real.exp ((4 : ℝ) ^ r * d) * Ops.sinkhornRounds ε r A i j) ∧
  (∀ (r : ℕ) (v : ℝ) (Z Z' : Fin n → Fin n → ℝ),
    ∀ (hd_perturbation_radius : ∀ i j, |Z i j - Z' i j| ≤ v),
    ∀ i j, Real.exp (-((4 : ℝ) ^ (r + 1) * v)) *
        Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z)) i j ≤
      Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z')) i j ∧
      Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z')) i j ≤
        Real.exp ((4 : ℝ) ^ (r + 1) * v) *
          Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z)) i j) ∧
  (∀ (d : ℝ) (A B : Fin n → Fin n → ℝ), ∀ (hd_perturbation_radius : 0 ≤ d), (∀ i j, 0 ≤ A i j) →
    ∀ (hd_perturbation_radius : ∀ i j, Real.exp (-d) * A i j ≤ B i j ∧ B i j ≤ Real.exp d * A i j),
    ∀ j, |(∑ i, A i j) - ∑ i, B i j| ≤ (Real.exp d - 1) * ∑ i, A i j) ∧
  (∀ (iters : ℕ) (Z : Fin n → Fin n → ℝ),
    (∀ i j, 0 < Ops.sinkhorn iters ε Z i j) ∧
    (∀ j, ∑ i, Ops.sinkhorn iters ε Z i j ≤ 1 - ε / (n * (1 + n * ε) + ε)) ∧
    (∀ (hf_unit_sinkhorn_columns : ε = 0), ∀ j, ∑ i, Ops.sinkhorn iters ε Z i j = 1)) ∧
  (∀ (iters : ℕ) (H : ℝ) (Z : Fin n → Fin n → ℝ), ∀ (hr_at_least_one_term : 1 ≤ n),
    ∀ (hp_bounded_sinkhorn_logits : ∀ i j, |Z i j| ≤ H), ∀ (hp_bounded_sinkhorn_logits : 4 * Real.exp (8 * H) * ε ≤ 1),
    ∀ i j, 1 / (4 * Real.exp (8 * H) * n) ≤ Ops.sinkhorn iters ε Z i j ∧
      Ops.sinkhorn iters ε Z i j ≤ 2 * Real.exp (8 * H) / n) ∧
  (∀ (r : ℕ) (H : ℝ) (Z : Fin n → Fin n → ℝ), ∀ (hr_at_least_one_term : 1 ≤ n),
    ∀ (hp_bounded_sinkhorn_logits : ∀ i j, |Z i j| ≤ H), ∀ (hp_bounded_sinkhorn_logits : 4 * Real.exp (8 * H) * ε ≤ 1),
    ∀ j, 1 / (4 * Real.exp (8 * H)) ≤ ∑ i, Ops.sinkhornRows ε
      (Ops.sinkhornRounds ε r (Ops.sinkhornCols ε (Ops.sinkhornSoftmax ε Z))) i j) ∧
  ∀ (r : ℕ) (H v : ℝ) (Z Z' : Fin n → Fin n → ℝ), ∀ (hr_at_least_one_term : 1 ≤ n),
    ∀ (hp_bounded_sinkhorn_logits : ∀ i j, |Z i j| ≤ H), ∀ (hp_bounded_sinkhorn_logits : ∀ i j, |Z' i j| ≤ H),
    ∀ (hd_perturbation_radius : ∀ i j, |Z i j - Z' i j| ≤ v),
    ∀ (hp_bounded_sinkhorn_logits : 4 * Real.exp (8 * H) * ε ≤ 1),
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
    rests=(BOUNDED_LOGITS,),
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
               "With |X_jr - m_r| <= R the fixed-sum action is at most (sum_j |D_jk|) R. Deterministic. Exponent "
               "reading with the change N^change and the deviation N^deviation: change + deviation (the sum over "
               "the index is the rule's gain; the sums' part is `hyper_stream_deviation`)."),
    terms=((("change", F(1)), ("deviation", F(1))),),
    lean_identity="""
∀ (n d : ℕ) (D : Fin n → Fin n → ℝ) (X : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
  (∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r) + (∑ j, D j k) * m r) ∧
    (∀ (hf_fixed_weight_sum : ∀ k, ∑ j, D j k = 0), ∀ k r, ∑ j, D j k * X j r = ∑ j, D j k * (X j r - m r)) ∧
    ∀ (hf_fixed_weight_sum : ∀ k, ∑ j, D j k = 0) (R : ℝ), ∀ (hd_entry_envelope : ∀ j r, |X j r - m r| ≤ R),
      ∀ k r, |∑ j, D j k * X j r| ≤ (∑ j, |D j k|) * R
""",
    lean_scaling="""
∀ (N c v : ℝ), 0 < N →
  (N ^ c * N ^ v) ^ 2 = (N ^ ({c0_change} * c + {c0_deviation} * v)) ^ 2
""",
)

HYPER_STREAM_DEVIATION = Claim(
    name="hyper_stream_deviation",
    rests=(BOUNDED_LOGITS,),
    bounds=Bounds.UPPER,
    used_by=("the multi-stream residual's deviation (`Channel.DEVIATION`) and mixing change: the streams' deviation "
             "from their mean over streams is the earlier blocks' contracted, one block's write and the column sums' "
             "variation times the mean, not a sum over depth; a mixing change reaches the mean only through its "
             "column sums"),
    statement=("A nonnegative M (n x n, [source, target]) with entries >= delta >= 0 and column sums in "
               "[1 - eta_hi, 1 - eta_lo] contracts the "
               "transpose action modulo copy-constant vectors by 1 - n delta - eta_lo and forces it from the mean by "
               "the spread of the column sums: if |v_j - m| <= R, every coordinate of M^T v differs from the "
               "copy-constant delta sum_j v_j + (1 - n delta - eta_lo) m by at most "
               "(1 - n delta - eta_lo) R + (eta_hi - eta_lo) |m|. A change dM acts on the mean only through its "
               "column sums (`fixed_sum_annihilation`'s split). Summed in squares over the n target streams the bound costs the stream count, at "
               "most K for n <= K (the builder refuses a growing stream axis). Conditional exponent reading at a "
               "fixed stream count: eps + change + mean; it is zero for exact column sums."),
    terms=((("eps", F(1)), ("change", F(1)), ("mean", F(1))),),
    lean_identity="""
∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (delta etaLo etaHi R : ℝ) (v : Fin n → Fin d → ℝ) (m : Fin d → ℝ),
    ∀ (hp_bounded_sinkhorn_logits : 0 ≤ delta) (hd_entry_envelope : 0 ≤ R)
      (hp_bounded_sinkhorn_logits : ∀ j k, delta ≤ M j k)
      (hp_bounded_sinkhorn_logits : ∀ k, 1 - etaHi ≤ ∑ j, M j k)
      (hp_bounded_sinkhorn_logits : ∀ k, ∑ j, M j k ≤ 1 - etaLo),
    ∀ (hd_entry_envelope : ∀ j r, |v j r - m r| ≤ R),
    (∀ k r, |(∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r)|
      ≤ (1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r|) ∧
    ∀ (K : ℝ) (hf_fixed_stream_count : (n : ℝ) ≤ K), ∀ r,
      ∑ k, ((∑ j, M j k * v j r) - (delta * ∑ j, v j r + (1 - n * delta - etaLo) * m r)) ^ 2
        ≤ K * ((1 - n * delta - etaLo) * R + (etaHi - etaLo) * |m r|) ^ 2
""",
    lean_scaling="""
∀ (N e c μ : ℝ), 0 < N →
  (N ^ e * N ^ c * N ^ μ) ^ 2 = (N ^ ({c0_eps} * e + {c0_change} * c + {c0_mean} * μ)) ^ 2
""",
)

COLUMN_SUBSTOCHASTIC_TRANSPORT = Claim(
    name="column_substochastic_transport",
    bounds=Bounds.UPPER,
    used_by=("the multi-stream residual's stream terms: the stream through the mixing (forward and delta) and the "
             "stream's gradient M g (backward), for the executed matrix whose rows are not normalised"),
    statement=("A nonnegative matrix with column sums at most one is nonexpansive in the forward maximum norm and "
               "backward summed norm. Products remain nonnegative and have column bound at most the product of the "
               "factor bounds. In the summed square over the streams, forward and backward, it expands by at most "
               "the stream count, at most K for n <= K (the builder refuses a growing stream axis). The exponent "
               "reading x, at a fixed stream count, is upper-only."),
    terms=((("x", F(1)),),),
    lean_identity="""
(∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (v : Fin n → Fin d → ℝ) (B : ℝ),
    ∀ (hd_substochastic : ∀ j k, 0 ≤ M j k), ∀ (hd_substochastic : ∀ k, ∑ j, M j k ≤ 1), ∀ (hd_entry_envelope : 0 ≤ B),
    ∀ (hd_entry_envelope : ∀ j r, |v j r| ≤ B),
    ∀ k r, |∑ j, M j k * v j r| ≤ B) ∧
  (∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (g : Fin n → Fin d → ℝ),
    ∀ (hd_substochastic : ∀ j k, 0 ≤ M j k), ∀ (hd_substochastic : ∀ k, ∑ j, M j k ≤ 1),
    ∀ r, ∑ j, |∑ k, M j k * g k r| ≤ ∑ k, |g k r|) ∧
  (∀ (n d : ℕ) (M : Fin n → Fin n → ℝ) (v : Fin n → Fin d → ℝ) (K : ℝ),
    ∀ (hd_substochastic : ∀ j k, 0 ≤ M j k), ∀ (hd_substochastic : ∀ k, ∑ j, M j k ≤ 1),
    ∀ (hf_fixed_stream_count : (n : ℝ) ≤ K),
    ∀ r, (∑ k, (∑ j, M j k * v j r) ^ 2 ≤ K * ∑ j, v j r ^ 2) ∧
      ∑ j, (∑ k, M j k * v k r) ^ 2 ≤ K * ∑ k, v k r ^ 2) ∧
  ∀ (n : ℕ) (P Q : Fin n → Fin n → ℝ) (a b : ℝ),
    ∀ (hd_column_mass : 0 ≤ a), ∀ (hd_column_mass : 0 ≤ b), (∀ i j, 0 ≤ P i j) → ∀ (hd_column_mass : ∀ j,
    ∑ i, P i j ≤ a), (∀ i j, 0 ≤ Q i j) → ∀ (hd_column_mass : ∀ j, ∑ i, Q i j ≤ b),
    (∀ i j, 0 ≤ ∑ k, P i k * Q k j) ∧ ∀ j, ∑ i, ∑ k, P i k * Q k j ≤ a * b
""",
    lean_scaling="""
∀ (N ξ : ℝ), 0 < N →
  (N ^ ξ) ^ 2 = (N ^ ({c0_x} * ξ)) ^ 2
""",
)

_STACK = """
    ∀ (hd_stream_trajectory : Y 0 = X 0),
    ∀ (hd_stream_trajectory : ∀ l ω,
      X (l + 1) ω = Ops.hyperUpdate (a * (L : ℝ) ^ (-α)) (X l ω) (M l) (c l ω) (b l ω)),
    ∀ (hd_stream_trajectory : ∀ l ω, Y (l + 1) ω = Ops.hyperUpdate 0 (Y l ω) (M l) (c l ω) (b l ω)),
    ∀ (hr_memlp_two : ∀ l k r, MemLp (fun ω => c l ω k * b l ω r) 2 volume),
    ∀ (hp_mixing_independent_of_the_writes : ∀ l l', l ≠ l' → ∀ j k r,
      ∫ ω, (c l ω j * b l ω r) * (c l' ω k * b l' ω r) = 0),"""     # the executed stack, shared by both sides

HYPER_DEPTH_BOUND = Claim(
    name="hyper_depth_bound",
    bounds=Bounds.UPPER,
    terms_kind="bound",
    conditional_on=("mixing independent of the writes",),       # primitives.hyper_residual.FIXED_MIXING
    used_by=("the multi-stream residual's forward (the constraint require_le(gap, ONE): the writes summed over "
             "depth stay within the stream's scale)"),
    statement=("The executed stack X_(l+1) = `Ops.hyperUpdate` s X_l M_l c_l b_l (`torch_ops.hyper_update`), s = "
               "a L^-alpha, L >= 1, with fixed nonnegative mixings of column sums at most one and random writes "
               "c_l (x) b_l whose entries are uncorrelated across blocks within a feature (`mixing independent of "
               "the writes`, which reads the writes as orthogonal across blocks): its writes' part X_L - Y_L (Y the "
               "same stack at s = 0) has E||X_L - Y_L||_F^2 = s^2 sum_(l<L) E||K_l^T (c_l (x) b_l)||_F^2 for "
               "nonnegative kernels K_l of column sums at most one (no cross terms). With an envelope |c_l| <= u_l "
               "sample by sample and E[u_l^2 ||b_l||^2] <= shi^2 it is <= n L^(1 - 2 alpha) a^2 shi^2, so <= n a^2 "
               "shi^2 at every L for alpha >= 1/2. The reading, at a fixed stream count n, is the gap of the "
               "rule's constraint: factor + depth/2 + write + branch - stream <= 0 (shi = Theta of the write's "
               "envelope times the branch's norm over its features, the stream's norm over them too). Below, with "
               "column sums exactly one (the executed Sinkhorn at eps = 0) and a floor c_l >= m_l >= 0 sample by "
               "sample with E[m_l^2 ||b_l||^2] >= slo^2 (a moment floor: a sigmoid write of Gaussian logits has "
               "one, a write changing sign across streams none), it is >= n L^(1 - 2 alpha) a^2 slo^2, so for "
               "alpha < 1/2 and a slo != 0 it exceeds every constant from some depth on."),
    terms=((("factor", F(1)), ("depth", F(1, 2)), ("write", F(1)), ("branch", F(1)), ("stream", F(-1))),),
    lean_identity=PROBABILITY + """
    (L n d : ℕ) (a α shi : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Ω → Fin n → ℝ)
    (b : ℕ → Ω → Fin d → ℝ) (X Y : ℕ → Ω → Fin n → Fin d → ℝ) (u : ℕ → Ω → ℝ),
    ∀ (hd_substochastic : ∀ l j k, 0 ≤ M l j k), ∀ (hd_substochastic : ∀ l k, ∑ j, M l j k ≤ 1),""" + _STACK + """
    ∀ (hd_entry_envelope : ∀ l ω k, |c l ω k| ≤ u l ω),
    ∀ (hr_memlp_two : ∀ l r, MemLp (fun ω => u l ω * b l ω r) 2 volume),
    (∀ l, ∫ ω, u l ω ^ 2 * ∑ r, b l ω r ^ 2 ≤ shi ^ 2) →
    ∀ (hr_at_least_one_term : 1 ≤ L),
    (∃ K : ℕ → Fin n → Fin n → ℝ, (∀ l j k, 0 ≤ K l j k) ∧ (∀ l k, ∑ j, K l j k ≤ 1) ∧
        ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2 = (a * (L : ℝ) ^ (-α)) ^ 2 *
          ∑ l ∈ Finset.range L, ∫ ω, ∑ k, ∑ r, (∑ j, K l j k * (c l ω j * b l ω r)) ^ 2) ∧
      ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2 ≤ (n : ℝ) * ((L : ℝ) ^ (1 - 2 * α) * (a ^ 2 * shi ^ 2)) ∧
      (1 / 2 ≤ α → ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2 ≤ (n : ℝ) * (a ^ 2 * shi ^ 2))
""",
    lean_scaling="""
∀ (N D φ ω β ς : ℝ), 0 < N →
  N ^ D * ((N ^ φ) ^ 2 * ((N ^ ω) ^ 2 * (N ^ β) ^ 2)) / (N ^ ς) ^ 2
    = (N ^ ({c0_factor} * φ + {c0_depth} * D + {c0_write} * ω + {c0_branch} * β + {c0_stream} * ς)) ^ 2
""",
    lower=LowerCredit(
        conditions=("mixing independent of the writes",),
        lean="(" + PROBABILITY + """
    (L n d : ℕ) (a α slo : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Ω → Fin n → ℝ)
    (b : ℕ → Ω → Fin d → ℝ) (X Y : ℕ → Ω → Fin n → Fin d → ℝ) (m : ℕ → Ω → ℝ),
    ∀ (hd_substochastic : ∀ l j k, 0 ≤ M l j k), ∀ (hf_unit_sinkhorn_columns : ∀ l k, ∑ j, M l j k = 1),""" + _STACK + """
    (∀ l ω, 0 ≤ m l ω) →
    ∀ (hd_entry_envelope : ∀ l ω k, m l ω ≤ c l ω k),
    ∀ (hr_memlp_two : ∀ l r, MemLp (fun ω => m l ω * b l ω r) 2 volume),
    (∀ l, slo ^ 2 ≤ ∫ ω, m l ω ^ 2 * ∑ r, b l ω r ^ 2) →
    ∀ (hr_at_least_one_term : 1 ≤ L),
    (n : ℝ) * ((L : ℝ) ^ (1 - 2 * α) * (a ^ 2 * slo ^ 2)) ≤ ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2) ∧
  ∀ (a α slo B : ℝ), α < 1 / 2 → a * slo ≠ 0 → ∃ L0 : ℕ,
    """ + PROBABILITY + """
      (L n d : ℕ) (M : ℕ → Fin n → Fin n → ℝ) (c : ℕ → Ω → Fin n → ℝ) (b : ℕ → Ω → Fin d → ℝ)
      (X Y : ℕ → Ω → Fin n → Fin d → ℝ) (m : ℕ → Ω → ℝ),
      (∀ l j k, 0 ≤ M l j k) → (∀ l k, ∑ j, M l j k = 1) → Y 0 = X 0 →
      (∀ l ω, X (l + 1) ω = Ops.hyperUpdate (a * (L : ℝ) ^ (-α)) (X l ω) (M l) (c l ω) (b l ω)) →
      (∀ l ω, Y (l + 1) ω = Ops.hyperUpdate 0 (Y l ω) (M l) (c l ω) (b l ω)) →
      (∀ l k r, MemLp (fun ω => c l ω k * b l ω r) 2 volume) →
      (∀ l l', l ≠ l' → ∀ j k r, ∫ ω, (c l ω j * b l ω r) * (c l' ω k * b l' ω r) = 0) →
      (∀ l ω, 0 ≤ m l ω) → (∀ l ω k, m l ω ≤ c l ω k) → (∀ l r, MemLp (fun ω => m l ω * b l ω r) 2 volume) →
      (∀ l, slo ^ 2 ≤ ∫ ω, m l ω ^ 2 * ∑ r, b l ω r ^ 2) → 1 ≤ n → L0 ≤ L →
      B < ∫ ω, ∑ k, ∑ r, (X L ω k r - Y L ω k r) ^ 2
""",
    ),
)

HYPER_DEPTH_SUM_COHERENT = Claim(
    name="hyper_depth_sum_coherent",
    bounds=Bounds.UPPER,
    terms_kind="bound",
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
    ∀ (hd_substochastic : ∀ l j k, 0 ≤ M l j k), ∀ (hd_substochastic : ∀ l k, ∑ j, M l j k ≤ 1),
    ∀ (hd_stream_trajectory : Y 0 = X 0),
    ∀ (hd_stream_trajectory : ∀ l, X (l + 1) = Ops.hyperUpdate s (X l) (M l) (c l) (b l)),
    ∀ (hd_stream_trajectory : ∀ l, Y (l + 1) = Ops.hyperUpdate 0 (Y l) (M l) (c l) (b l)),
    ∑ k, ∑ r, (X L k r - Y L k r) ^ 2
      ≤ (n : ℝ) * L * s ^ 2 * ∑ l ∈ Finset.range L, (∑ k, c l k ^ 2) * ∑ r, b l r ^ 2) ∧
  ∀ (L n d : ℕ) (s : ℝ) (M : ℕ → Fin n → Fin n → ℝ) (b : Fin d → ℝ) (X Y : ℕ → Fin n → Fin d → ℝ),
    ∀ (hf_unit_sinkhorn_columns : ∀ l k, ∑ j, M l j k = 1), ∀ (hd_stream_trajectory : Y 0 = X 0),
    ∀ (hd_stream_trajectory : ∀ l, X (l + 1) = Ops.hyperUpdate s (X l) (M l) (fun _ => 1) b),
    ∀ (hd_stream_trajectory : ∀ l, Y (l + 1) = Ops.hyperUpdate 0 (Y l) (M l) (fun _ => 1) b),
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
        "upper_only: coherent weighted terms can cancel unless their common contribution is nonzero",
    **{("mix", "forward", "equicorrelated_sum", term, "factor+gain+x_values+x_weights"): _COHERENT_PARTS
       for term in (0, 1)},
    # orthogonal terms: E[y^2] = s^2 sum_i E[u_i^2] exactly, the term is the whole (nonnegative) sum
    ("mix", "forward", "weighted_sum_orthogonal", 0, "factor+x_values+x_weights"): "exact",
    **{("mix", "delta", "equicorrelated_sum", 0, role): ALIGNED_ROW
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
    ("mix", "backward", "equicorrelated_sum", 0, "in_values: factor+g+gain+x_weights"): ALIGNED_ROW,
    ("mix", "backward", "equicorrelated_sum", 1, "in_values: factor+g+gain+x_weights"): "exact",
    # ----- sinkhorn -----
    # entries Theta(1/n): the claim's own lower half (bounded logits)
    ("sinkhorn", "forward", "sinkhorn_executed", 1, "1"): "lower: sinkhorn_executed",
    ("sinkhorn", "delta", "sinkhorn_step_derivative", 0, "dx0"): _SINKHORN,
    ("sinkhorn", "backward", "sinkhorn_step_derivative", 0, "in0: g"): _SINKHORN,
    # the copy rule's source-constant part (`defn.alternating.copy_backward`): the column defect's sensitivity times g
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
    **{("hyper_residual", "delta", "equicorrelated_sum", term, role): ALIGNED_ROW if term == 0 else _STREAMS_CLT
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
        "upper_only: the coherent sum over streams needs their gradients aligned (training alignment)",
    ("hyper_residual", "backward", "weighted_sum_orthogonal", 0, "in3: factor+g+x2"): "exact",
}

# the claims, exported by name from `tensor_engine.claims`
__all__ = claim_exports(globals())
