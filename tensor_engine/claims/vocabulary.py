"""The vocabulary's laws (`Proofs/Vocabulary/`): the softmax cross-entropy cotangent's norms and its head backward
bound, the Rényi sums of a Zipf id law (`id_growth.IdGrowth`), a lookup row's gradient moments under i.i.d. ids, a
sparsely hit row's Adam moments and the softmax loss at init. Law-free except where the id law is named."""
from __future__ import annotations

from .core import PROBABILITY, Bounds, Claim, claim_exports

AREA = "Vocabulary"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Ops", "Mathlib.Analysis.SpecialFunctions.Pow.Real",
                                 "Mathlib.MeasureTheory.Integral.Bochner.Basic",
                                 "Mathlib.MeasureTheory.Measure.Typeclasses.Probability")
LEAN_OPENS = ("MeasureTheory",)
EXTRA_THEOREMS: tuple[str, ...] = ()

_DELTA = "(p k - (if k = y then 1 else 0))"
_ROW = "∀ (hd_softmax_row : (∀ k, 0 ≤ p k) ∧ ∑ k, p k = 1)"

CE_COTANGENT_NORMS = Claim(
    name="ce_cotangent_norms",
    bounds=Bounds.EXACT,
    used_by=("assumptions.UNIT_LOSS_GRADIENT (cross-entropy's clause: the seed per entry is one in max norm, its l1 "
             "over the classes at most 2 and its RMS at most (2 / classes)^1/2, exact at uniform logits)"),
    statement=("A softmax row (exp z_k / sum_j exp z_j over V >= 1 classes) is nonnegative and sums to one. For any "
               "such row p and class y, the cotangent delta = p - e_y has ||delta||_1 = 2 (1 - p_y) exactly and "
               "(1 - p_y)^2 <= ||delta||_2^2 <= 2 (1 - p_y)^2; at the uniform row ||delta||_2^2 = 1 - 1/V. Law-free "
               "and deterministic. The two-sided Theta(1) of ||delta||_2 needs 1 - p_y bounded below, true at an "
               "init with bounded logits, false once training fits the target."),
    terms=(),
    lean_identity="""
(∀ (V : ℕ) (z : Fin V → ℝ), ∀ (hr_at_least_one_term : 0 < V),
  (∀ k, 0 ≤ Real.exp (z k) / ∑ j, Real.exp (z j)) ∧ ∑ k, Real.exp (z k) / ∑ j, Real.exp (z j) = 1) ∧
(∀ (V : ℕ) (p : Fin V → ℝ) (y : Fin V), """ + _ROW + f""",
  (∑ k, |{_DELTA}| = 2 * (1 - p y)) ∧
  ((1 - p y) ^ 2 ≤ ∑ k, {_DELTA} ^ 2) ∧
  (∑ k, {_DELTA} ^ 2 ≤ 2 * (1 - p y) ^ 2) ∧
  (∀ (hd_uniform_row : ∀ k, p k = 1 / (V : ℝ)), ∑ k, {_DELTA} ^ 2 = 1 - 1 / (V : ℝ)))
""",
)

CE_HEAD_BACKWARD_BOUND = Claim(
    name="ce_head_backward_bound",
    bounds=Bounds.UPPER,
    used_by=("assumptions.UNIT_LOSS_GRADIENT (the backward of a matrix whose rows the target's one-hot selects: "
             "class-count free through the cotangent's l1 norm, not its RMS times the class count)"),
    statement=("The executed transposed linear (`Ops.linearT`) of the cross-entropy cotangent delta = p - e_y, p any "
               "softmax row over the V rows of W, with entries |W_kj| <= M: each backward entry obeys "
               "|sum_k delta_k W_kj kappa| <= 2 (1 - p_y) M |kappa|, free of V. An upper bound: attained in order at "
               "an init with independent rows (the -W_y term), with no law-free lower bound (sum_k delta_k = 0 kills "
               "a part common to all rows)."),
    terms=(),
    lean_identity="""
∀ (V n : ℕ) (κ M : ℝ) (W : Fin V → Fin n → ℝ) (p : Fin V → ℝ) (y : Fin V), """ + _ROW + f""",
  ∀ (hd_entry_envelope : ∀ k j, |W k j| ≤ M), ∀ j,
  |Ops.linearT κ W (fun k => {_DELTA}) j| ≤ 2 * (1 - p y) * M * |κ|
""",
)

_H = "(∑ k : Fin V, (((k : ℕ) : ℝ) + 1) ^ (-a))"
_RENYI = "(∑ k, π k ^ (1 + θ))"

ZIPF_RENYI_EXPONENT = Claim(
    name="zipf_renyi_exponent",
    bounds=Bounds.EXACT,
    used_by=("id_growth.IdGrowth.tau (the Rényi exponent every row reader reads: `param_geometry.LookupLaw`'s share "
             "and collision, `assumptions.declared_growth`)"),
    statement=("Two-sided at every finite V >= 1. Generalised harmonic sums H(a) = sum_(k=1..V) k^-a: "
               "V^(1-a) <= H(a) <= V^(1-a) / (1 - a) for 0 <= a < 1; ln(V + 1) <= H(1) <= 1 + ln V; "
               "1 <= H(a) <= a / (a - 1) for a > 1. Any probability row pi with largest entry pi_max and theta > 0: "
               "max(V^-theta, pi_max^(1+theta)) <= sum_k pi_k^(1+theta) <= pi_max^theta. The Zipf law "
               "pi_k = k^-s / H(s) has sum_k pi_k^(1+theta) = H(s (1+theta)) / H(s)^(1+theta), so the bounds give "
               "Theta(V^-tau(theta)), tau(theta) = (1+theta)(1-s)_+ - (1 - s(1+theta))_+ (min(theta, "
               "(1+theta)(1-s)_+) for theta >= 0), with a factor ln V at s (1+theta) = 1 and (ln V)^-(1+theta) "
               "at s = 1; the top row's share 1 / H(s) is Theta(V^-(1-s)_+) off s = 1. Proved: the harmonic "
               "bounds at every a >= 0, the law-free sandwich, and the Zipf brackets for 0 <= s < 1, theta > 0 off "
               "s (1+theta) = 1; s >= 1, theta <= 0 (the rarest and typical rows) and the critical points are the "
               "same harmonic bounds through the stated quotient, arithmetic not carried in Lean."),
    terms=(),
    lean_identity="""
∀ (V : ℕ), ∀ (hr_at_least_one_term : 0 < V),
  (∀ (a : ℝ), ∀ (hd_zipf_exponent : 0 ≤ a ∧ a < 1),
    (V : ℝ) ^ (1 - a) ≤ """ + _H + " ∧ " + _H + """ ≤ (V : ℝ) ^ (1 - a) / (1 - a)) ∧
  (Real.log ((V : ℝ) + 1) ≤ (∑ k : Fin V, (((k : ℕ) : ℝ) + 1) ^ (-(1 : ℝ))) ∧
    (∑ k : Fin V, (((k : ℕ) : ℝ) + 1) ^ (-(1 : ℝ))) ≤ 1 + Real.log (V : ℝ)) ∧
  (∀ (a : ℝ), ∀ (hd_zipf_exponent : 1 < a), 1 ≤ """ + _H + " ∧ " + _H + """ ≤ a / (a - 1)) ∧
  (∀ (π : Fin V → ℝ) (θ top : ℝ),
    ∀ (hd_probability_range : ∀ k, 0 ≤ π k), ∀ (hd_weights_sum_to_one : ∑ k, π k = 1),
    ∀ (hd_row_maximum : (∀ k, π k ≤ top) ∧ ∃ k, π k = top), ∀ (hd_renyi_order : 0 < θ),
    (V : ℝ) ^ (-θ) ≤ """ + _RENYI + " ∧ top ^ (1 + θ) ≤ " + _RENYI + " ∧ " + _RENYI + """ ≤ top ^ θ) ∧
  (∀ (s θ : ℝ), ∀ (hd_zipf_exponent : 0 ≤ s ∧ s < 1), ∀ (hd_renyi_order : 0 < θ),
    let H : ℝ → ℝ := fun a => ∑ k : Fin V, (((k : ℕ) : ℝ) + 1) ^ (-a)
    let R : ℝ := ∑ k : Fin V, ((((k : ℕ) : ℝ) + 1) ^ (-s) / H s) ^ (1 + θ)
    R = H (s * (1 + θ)) / H s ^ (1 + θ) ∧
    (s * (1 + θ) < 1 →
      (1 - s) ^ (1 + θ) * (V : ℝ) ^ (-θ) ≤ R ∧ R ≤ (V : ℝ) ^ (-θ) / (1 - s * (1 + θ))) ∧
    (1 < s * (1 + θ) →
      (1 - s) ^ (1 + θ) * (V : ℝ) ^ (-((1 + θ) * (1 - s))) ≤ R ∧
      R ≤ s * (1 + θ) / (s * (1 + θ) - 1) * (V : ℝ) ^ (-((1 + θ) * (1 - s)))))
""",
)

ROW_GRADIENT_MOMENTS = Claim(
    name="row_gradient_moments",
    bounds=Bounds.EXACT,
    used_by=("rulelang.vocabulary.read_share (a lookup row's mean-loss gradient under i.i.d. ids: its mean is the "
             "row's share of the uses' mean gradient, the coherent term `claims.LINEAR_LOOKUP_ROWS` bounds; its "
             "second moment adds the hit noise share (1 - share) / uses)"),
    statement=("U uses with ids drawn i.i.d. from a law pi over V rows (each id map weighted by prod_u pi(id u)), use "
               "u carrying the output gradient g_u in R^m, the ids' draw independent of the g: row t's mean-loss "
               "gradient G_t = (1/U) sum_(u: id u = t) g_u has E G_t = pi_t gbar (gbar the uses' mean gradient) and "
               "E ||G_t||^2 = pi_t (1 - pi_t) (sum_u ||g_u||^2) / U^2 + pi_t^2 ||gbar||^2. Exact; uses of one "
               "sequence are not independent in text, so i.i.d. ids are the premise `INDEPENDENT_TOKENS`."),
    terms=(),
    lean_identity="""
∀ (V U m : ℕ) (π : Fin V → ℝ) (g : Fin U → Fin m → ℝ) (t : Fin V),
  ∀ (hd_weights_sum_to_one : ∑ k, π k = 1),
  let E : ((Fin U → Fin V) → ℝ) → ℝ := fun f => ∑ ids : Fin U → Fin V, (∏ u, π (ids u)) * f ids
  let G : (Fin U → Fin V) → Fin m → ℝ := fun ids i => (∑ u, if ids u = t then g u i else 0) / (U : ℝ)
  (∀ i, E (fun ids => G ids i) = π t * ((∑ u, g u i) / (U : ℝ))) ∧
  E (fun ids => ∑ i, G ids i ^ 2)
    = π t * (1 - π t) * (∑ u, ∑ i, g u i ^ 2) / (U : ℝ) ^ 2 + π t ^ 2 * ∑ i, ((∑ u, g u i) / (U : ℝ)) ^ 2
""",
)

SPARSE_ROW_ADAM_MOMENTS = Claim(
    name="sparse_row_adam_moments",
    bounds=Bounds.EXACT,
    used_by=("assumptions.ROW_MEMORY (a lookup row's Adam statistics at exposure q = batch x uses x its frequency per "
             "step: the dense law is the q -> 1 end; below it the first moment keeps q g, its fluctuation "
             "q (1 - q) g^2 (1 - beta1) / (1 + beta1), the second moment q g^2)"),
    statement=("A row hit independently each step with chance q, gradient g when hit and 0 otherwise, from zero "
               "moments: x_t = g Bernoulli(q) independent of the past has E x = q g and E x^2 = q g^2, so "
               "M_t = E m_t, S_t = E m_t^2 and W_t = E v_t obey M' = b1 M + (1 - b1) q g, "
               "S' = b1^2 S + 2 b1 (1 - b1) q g M + (1 - b1)^2 q g^2, W' = b2 W + (1 - b2) q g^2. Their solutions: "
               "M_t = (1 - b1^t) q g, S_t = M_t^2 + (1 - b1^(2t)) (1 - b1) / (1 + b1) q (1 - q) g^2, "
               "W_t = (1 - b2^t) q g^2; stationary: q g, q^2 g^2 + q (1 - q) g^2 (1 - b1) / (1 + b1), q g^2. Exact "
               "for the moment recursions; E[m / sqrt v] is their ratio only where v concentrates, "
               "q / (1 - b2) >> 1."),
    terms=(),
    lean_identity="""
∀ (b1 b2 q g : ℝ) (M S W : ℕ → ℝ),
  ∀ (hd_zero_state : M 0 = 0 ∧ S 0 = 0 ∧ W 0 = 0),
  ∀ (hd_moment_update : ∀ t, M (t + 1) = b1 * M t + (1 - b1) * (q * g) ∧
    S (t + 1) = b1 ^ 2 * S t + 2 * b1 * (1 - b1) * (q * g) * M t + (1 - b1) ^ 2 * (q * g ^ 2) ∧
    W (t + 1) = b2 * W t + (1 - b2) * (q * g ^ 2)),
  ∀ (hd_ema_coefficient : 0 ≤ b1), ∀ t,
  M t = (1 - b1 ^ t) * (q * g) ∧
  S t = M t ^ 2 + (1 - b1 ^ (2 * t)) * ((1 - b1) / (1 + b1)) * (q * (1 - q) * g ^ 2) ∧
  W t = (1 - b2 ^ t) * (q * g ^ 2)
""",
)

_LOSS = "(-Real.log (Real.exp (z y) / ∑ k, Real.exp (z k)))"

SOFTMAX_INIT_LOSS = Claim(
    name="softmax_init_loss",
    bounds=Bounds.UPPER,
    used_by=("assumptions.UNIT_LOSS_GRADIENT (a readout over a growing class count keeps Theta(1) logits: the loss "
             "exceeds ln classes by at most the logits' variance proxy / 2, so no init falls with the class count)"),
    statement=("Cross-entropy of logits z over V classes at target y. Deterministic: ln V + mean_k z_k - z_y <= "
               "-ln p_y <= ln V + max_k z_k - z_y. In expectation, for integrable logits with E exp z_k <= "
               "exp(sigma^2 / 2) for every k (Gaussian N(0, sigma^2) entries meet it with equality) and E z_y = 0: "
               "E[-ln p_y] <= ln V + sigma^2 / 2 (Jensen on ln sum exp; no independence across the entries)."),
    terms=(),
    lean_identity="""
(∀ (V : ℕ) (z : Fin V → ℝ) (y : Fin V) (Z : ℝ), ∀ (hd_entry_envelope : ∀ k, z k ≤ Z),
  """ + _LOSS + """ ≤ Real.log (V : ℝ) + Z - z y ∧
  Real.log (V : ℝ) + (∑ k, z k) / (V : ℝ) - z y ≤ """ + _LOSS + """) ∧
(""" + PROBABILITY + """ (V : ℕ) (z : Ω → Fin V → ℝ) (y : Fin V) (σ : ℝ),
  ∀ (hr_integrable : (∀ k, Integrable (fun ω => z ω k)) ∧ ∀ k, Integrable (fun ω => Real.exp (z ω k))),
  ∀ (hd_moment_generating_envelope : ∀ k, ∫ ω, Real.exp (z ω k) ≤ Real.exp (σ ^ 2 / 2)),
  ∀ (hd_centred_target_logit : ∫ ω, z ω y = 0),
  ∫ ω, (-Real.log (Real.exp (z ω y) / ∑ k, Real.exp (z ω k))) ≤ Real.log (V : ℝ) + σ ^ 2 / 2)
""",
)

CLAIMS = (CE_COTANGENT_NORMS, CE_HEAD_BACKWARD_BOUND, ZIPF_RENYI_EXPONENT, ROW_GRADIENT_MOMENTS,
          SPARSE_ROW_ADAM_MOMENTS, SOFTMAX_INIT_LOSS)

__all__ = claim_exports(globals())
