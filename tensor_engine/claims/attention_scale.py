"""Attention's score scale (gpt-6-pro p36, Theorem A and B1 (9)) on the executed ops: the linearised output's second
moment, the exact output's pointwise distance from it, and the exact output's moment under bounded scores.

Lean: statement generated into `formal/TensorEngine/Generated/AttentionScale.lean`; proof in
`formal/TensorEngine/Proofs/AttentionScale.lean` from `Proofs/AttentionScale/{Moment,Remainder,Exact}.lean`
(witnesses in `Witness.lean`, `Exact.lean`)."""
from __future__ import annotations

from ..assumptions import ATTAINED_SCORE_SCALE, GAUSSIAN_SCORE_MOMENT_REGIME, SCORE_REMAINDER
from .core import F, Bounds, PROBABILITY, Claim, claim_exports

AREA = "AttentionScale"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AttentionScale.Moment",)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
AXIOM_IMPORTS = ("TensorEngine.Proofs.AttentionScale.Exact",)
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"AttentionScale.{name}" for name in (
    "linCoef_eq", "linCoef_bounds", "attend_softmax_remainder", "attention_linearized_moment",
    "attention_linearized_comparable", "attention_linearized_witness", "attention_linearized_witness_masked",
    "attention_exact_moment_le", "attention_exact_moment_le_two", "attention_exact_moment_dominated",
    "attention_exact_witness"))

_OUT = """(Ops.attend (Ops.causalSoftmaxRow t0 s0) (fun s => Ops.linear 1 (Wv ω) (h s) j)
      + Ops.attend (Ops.causalSoftmaxBackRow t0 s0
          (Ops.contract c (fun t => Ops.linear 1 (Wq ω) (h t)) (fun s => Ops.linear 1 (Wk ω) (h s)) t0))
        (fun s => Ops.linear 1 (Wv ω) (h s) j))"""

ATTENTION_SCORE_SCALE_MOMENT = Claim(
    name="attention_score_scale_moment",
    bounds=Bounds.UPPER,
    used_by=("primitives.attend.Attend.rule_set.forward (an average read coherent with a derived "
             "`Assumptions.across_overlaps` entry): the mean term's amplitude, the values' common part against "
             "sd(logits) P^1/2 (`core.overlaps`), i.e. m + lambda P on squares"),
    statement=("(1) The executed output at scores s0 + t z (`causal_softmax`, `attend`) has derivative "
               "attend(causalSoftmaxBackRow(s0) z, v) at t = 0. (2) p36 B1 (9), deterministic: if |z_k| <= M on the "
               "attended keys, the executed output at s0 + z is within 2 e^{2M} M^2 sum_k w_k |v_k| of "
               "attend(w, v) + attend(back(z), v), w = softmax(s0). (3) p36 Theorem A on the executed ops: queries "
               "W_q h_t, keys W_k h_s, values W_v h_s of one input h (factor-1 `linear`), scores of row t0 by "
               "`contract` with factor c; W_q independent of W_k, W_v of (W_q, W_k), entry covariances delta "
               "sigma^2 / d (W_q across rows too), E W_k = 0: the linearised output has exactly E[o_j^2] = "
               "sigma_v^2 (m + lambda A), lambda = c^2 n sigma_q^2 sigma_k^2 C_{t0 t0}, C = Gram / d, A = tr S^2 of "
               "the weighted covariance S = Q - mu mu^T (`AttentionScale.linCoef_eq`), not m + lambda P. (4) "
               "Deterministic, weights w >= 0 summing to 1, inputs of squared norm d, lambda >= 0: "
               "(m + lambda P) / (1 + 2 lambda) <= m + lambda A <= m + lambda P, and m^2 <= P - H_0 <= 4 m for "
               "p36's H_0 = P - 4 mu^T Q mu + 3 m^2. Exponent reading, a bound: m + lambda P bounds (3)'s m + lambda A above, "
               "and below within 1 + 2 lambda ((4)). The exact output (SCORE_REMAINDER), for scores within M on the "
               "attended keys for every draw: E o^2 <= sigma_v^2 (sqrt(m + lambda A) + 2 e^{2M} M^2 P^1/4)^2 "
               "(`AttentionScale.attention_exact_moment_le`; `_le_two`, `_dominated`; witness "
               "`attention_exact_witness`), an upper bound; entries +-sigma/sqrt(d) give |z_k| <= c n sigma_q "
               "sigma_k |h_t0|_1 |h_k|_1 / d, width-independent when that is <~ 1; Gaussian W_q, W_k give no such M "
               "(p36 (2) / (50), cited only with lambda <= s_0 and head_dim > 32 s_0 eventually; "
               "`Gaussian score moment regime` is stated, not inferred from score exponents)."),
    terms=((("common", F(1)),), (("logits", F(1)), ("overlap", F(1)))),
    counts=(),
    terms_kind="bound",
    power=2,
    regime=SCORE_REMAINDER,
    lean_identity="""
(∀ (T : ℕ) (t0 : Fin T) (s0 z v : Fin T → ℝ),
  HasDerivAt (fun t : ℝ => Ops.attend (Ops.causalSoftmaxRow t0 (fun k => s0 k + t * z k)) v)
    (Ops.attend (Ops.causalSoftmaxBackRow t0 s0 z) v) 0) ∧
(∀ (T : ℕ) (t0 : Fin T) (s0 z v : Fin T → ℝ) (M : ℝ)
    (hp_score_remainder : ∀ k, k ≤ t0 → |z k| ≤ M),
  |Ops.attend (Ops.causalSoftmaxRow t0 (fun k => s0 k + z k)) v - Ops.attend (Ops.causalSoftmaxRow t0 s0) v
      - Ops.attend (Ops.causalSoftmaxBackRow t0 s0 z) v|
    ≤ 2 * Real.exp (2 * M) * M ^ 2 * ∑ k, Ops.causalSoftmaxRow t0 s0 k * |v k|) ∧
(""" + PROBABILITY + """
  (T n m d : ℕ) (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ) (σq σk σv : ℝ) (j : Fin m)
  (h : Fin T → Fin d → ℝ) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T),
  ∀ (hp_gaussian_score_moment_regime : IndepFun Wq Wk volume)
    (hp_gaussian_score_moment_regime : IndepFun Wv (fun ω => (Wq ω, Wk ω)) volume),
  ∀ (hr_memlp_two : ∀ i a, MemLp (fun ω => Wq ω i a) 2 volume)
    (hr_memlp_two : ∀ i a, MemLp (fun ω => Wk ω i a) 2 volume),
  ∀ (hr_memlp_two : ∀ a, MemLp (fun ω => Wv ω j a) 2 volume),
  ∀ (hp_gaussian_score_moment_regime : ∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b = if i = i' ∧ a = b then σq ^ 2 / d else 0),
  ∀ (hp_gaussian_score_moment_regime : ∀ i a b, ∫ ω, Wk ω i a * Wk ω i b = if a = b then σk ^ 2 / d else 0),
  ∀ (hp_gaussian_score_moment_regime : ∀ i a, ∫ ω, Wk ω i a = 0),
  ∀ (hp_gaussian_score_moment_regime : ∀ a b, ∫ ω, Wv ω j a * Wv ω j b = if a = b then σv ^ 2 / d else 0),
  ∫ ω, """ + _OUT + """ ^ 2
    = σv ^ 2 * (AttentionScale.meanSq h (Ops.causalSoftmaxRow t0 s0)
      + c ^ 2 * n * σq ^ 2 * σk ^ 2 * AttentionScale.gram h t0 t0 * AttentionScale.linCoef h (Ops.causalSoftmaxRow t0 s0))) ∧
∀ (T d : ℕ) (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (lam : ℝ)
    (hd_nonnegative_weights : ∀ s, 0 ≤ w s) (hd_weights_sum_to_one : ∑ s, w s = 1),
  ∀ (hp_gaussian_score_moment_regime : ∀ s, ∑ a, h s a ^ 2 = d) (hp_gaussian_score_moment_regime : 0 ≤ lam),
  (AttentionScale.meanSq h w + lam * DeltaMemory.gramQuad h w) / (1 + 2 * lam)
      ≤ AttentionScale.meanSq h w + lam * AttentionScale.linCoef h w ∧
    AttentionScale.meanSq h w + lam * AttentionScale.linCoef h w
      ≤ AttentionScale.meanSq h w + lam * DeltaMemory.gramQuad h w ∧
    AttentionScale.meanSq h w ^ 2 ≤ DeltaMemory.gramQuad h w - AttentionScale.secondOrder h w ∧
    DeltaMemory.gramQuad h w - AttentionScale.secondOrder h w ≤ 4 * AttentionScale.meanSq h w
""",
    lean_scaling="""
∀ (N μ ℓ ρ : ℝ), 0 < N →
  (N ^ μ) ^ 2 + (N ^ ℓ) ^ 2 * (N ^ ρ) ^ 2
    = (N ^ ({c0_common} * μ)) ^ 2 + (N ^ ({c1_logits} * ℓ + {c1_overlap} * ρ)) ^ 2
""",
    rests=(SCORE_REMAINDER, ATTAINED_SCORE_SCALE, GAUSSIAN_SCORE_MOMENT_REGIME),
)

CLAIMS = (ATTENTION_SCORE_SCALE_MOMENT,)

__all__ = claim_exports(globals())
