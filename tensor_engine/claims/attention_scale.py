"""Attention's score scale (gpt-6-pro p36, Theorem A and B1 (9)) on the executed ops: the linearised output's second
moment and the exact output's pointwise distance from it.

Lean: statement generated into `formal/TensorEngine/Generated/AttentionScale.lean`; proof in
`formal/TensorEngine/Proofs/AttentionScale.lean` from `Proofs/AttentionScale/{Moment,Remainder}.lean` (witnesses in
`Witness.lean`)."""
from __future__ import annotations

from .core import PROBABILITY, Claim, claim_exports

AREA = "AttentionScale"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.AttentionScale.Moment",
                                 "TensorEngine.Proofs.AttentionScale.Remainder")
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
AXIOM_IMPORTS = ("TensorEngine.Proofs.AttentionScale.Witness",)
EXTRA_THEOREMS: tuple[str, ...] = tuple(f"AttentionScale.{name}" for name in (
    "linCoef_eq", "linCoef_bounds", "attend_softmax_remainder", "attention_linearized_moment",
    "attention_linearized_comparable", "attention_linearized_witness", "attention_linearized_witness_masked"))

_OUT = """(Ops.attend (Ops.causalSoftmaxRow t0 s0) (fun s => Ops.linear 1 (Wv ω) (h s) j)
      + Ops.attend (Ops.causalSoftmaxBackRow t0 s0
          (Ops.contract c (fun t => Ops.linear 1 (Wq ω) (h t)) (fun s => Ops.linear 1 (Wk ω) (h s)) t0))
        (fun s => Ops.linear 1 (Wv ω) (h s) j))"""

ATTENTION_SCORE_SCALE_MOMENT = Claim(
    name="attention_score_scale_moment",
    used_by=("behind attend's forward max(m, lambda P) read (`provenance.gram_overlap`), exponents only: for the "
             "linearised output, E[o_j^2] / sigma_v^2 = m + lambda A is comparable to m + lambda P with constant "
             "1 / (1 + 2 lambda); the exact output's bound (p36 (2), from (13)) is cited, not proved"),
    statement=("(1) The executed output at scores s0 + t z (`causal_softmax` then `attend`) has derivative "
               "attend(causalSoftmaxBackRow(s0) z, v) at t = 0, so attend(w, v) + attend(back(z), v), w = "
               "softmax(s0), is its linearisation. (2) p36 B1 (9), deterministic: if |z_k| <= M on the attended "
               "keys k <= t0, the executed output at scores s0 + z is within 2 e^{2M} M^2 sum_k w_k |v_k| of that "
               "linearisation. (3) p36 Theorem A on the executed ops: queries W_q h_t, keys W_k h_s, values W_v h_s "
               "of one input h (factor-1 `linear`), scores of row t0 by `contract` with factor c; W_q independent of "
               "W_k, W_v of (W_q, W_k), entry covariances delta sigma^2 / d (W_q across rows too), E W_k = 0: the "
               "linearised output has exactly E[o_j^2] = sigma_v^2 (m + lambda A), lambda = c^2 n sigma_q^2 "
               "sigma_k^2 C_{t0 t0}, C = Gram / d, A = tr S^2 of the weighted covariance S = Q - mu mu^T (A = P - 2 "
               "mu^T Q mu + m^2, `AttentionScale.linCoef_eq`), not m + lambda P. (4) Deterministic, weights w >= 0 "
               "summing to 1, inputs of squared norm d, lambda >= 0: (m + lambda P) / (1 + 2 lambda) <= m + lambda A "
               "<= m + lambda P, and m^2 <= P - H_0 <= 4 m for p36's second-order coefficient H_0 = P - 4 mu^T Q mu "
               "+ 3 m^2. Cited, not proved: p36 (13), |E[o_j^2] / sigma_v^2 - m - lambda H_0| <= 256 lambda^2 P for "
               "the exact softmax output and 0 <= lambda <= 1/128 (Gaussian maps; Gaussian integration by parts and "
               "Poincare; (2) does not give it, since M is unbounded under Gaussian maps), which with (4) gives p36 "
               "(2), |E[o_j^2] / sigma_v^2 - (m + lambda P)| <= 4 lambda m + 256 lambda^2 P."),
    terms=(),
    lean_identity="""
(∀ (T : ℕ) (t0 : Fin T) (s0 z v : Fin T → ℝ),
  HasDerivAt (fun t : ℝ => Ops.attend (Ops.causalSoftmaxRow t0 (fun k => s0 k + t * z k)) v)
    (Ops.attend (Ops.causalSoftmaxBackRow t0 s0 z) v) 0) ∧
(∀ (T : ℕ) (t0 : Fin T) (s0 z v : Fin T → ℝ) (M : ℝ), (∀ k, k ≤ t0 → |z k| ≤ M) →
  |Ops.attend (Ops.causalSoftmaxRow t0 (fun k => s0 k + z k)) v - Ops.attend (Ops.causalSoftmaxRow t0 s0) v
      - Ops.attend (Ops.causalSoftmaxBackRow t0 s0 z) v|
    ≤ 2 * Real.exp (2 * M) * M ^ 2 * ∑ k, Ops.causalSoftmaxRow t0 s0 k * |v k|) ∧
(""" + PROBABILITY + """
  (T n m d : ℕ) (Wq Wk : Ω → Fin n → Fin d → ℝ) (Wv : Ω → Fin m → Fin d → ℝ) (σq σk σv : ℝ) (j : Fin m)
  (h : Fin T → Fin d → ℝ) (c : ℝ) (s0 : Fin T → ℝ) (t0 : Fin T),
  IndepFun Wq Wk → IndepFun Wv (fun ω => (Wq ω, Wk ω)) →
  (∀ i a, MemLp (fun ω => Wq ω i a) 2) → (∀ i a, MemLp (fun ω => Wk ω i a) 2) →
  (∀ a, MemLp (fun ω => Wv ω j a) 2) →
  (∀ i i' a b, ∫ ω, Wq ω i a * Wq ω i' b = if i = i' ∧ a = b then σq ^ 2 / d else 0) →
  (∀ i a b, ∫ ω, Wk ω i a * Wk ω i b = if a = b then σk ^ 2 / d else 0) →
  (∀ i a, ∫ ω, Wk ω i a = 0) →
  (∀ a b, ∫ ω, Wv ω j a * Wv ω j b = if a = b then σv ^ 2 / d else 0) →
  ∫ ω, """ + _OUT + """ ^ 2
    = σv ^ 2 * (AttentionScale.meanSq h (Ops.causalSoftmaxRow t0 s0)
      + c ^ 2 * n * σq ^ 2 * σk ^ 2 * AttentionScale.gram h t0 t0 * AttentionScale.linCoef h (Ops.causalSoftmaxRow t0 s0))) ∧
∀ (T d : ℕ) (h : Fin T → Fin d → ℝ) (w : Fin T → ℝ) (lam : ℝ),
  (∀ s, 0 ≤ w s) → ∑ s, w s = 1 → (∀ s, ∑ a, h s a ^ 2 = d) → 0 ≤ lam →
  (AttentionScale.meanSq h w + lam * DeltaMemory.gramQuad h w) / (1 + 2 * lam)
      ≤ AttentionScale.meanSq h w + lam * AttentionScale.linCoef h w ∧
    AttentionScale.meanSq h w + lam * AttentionScale.linCoef h w
      ≤ AttentionScale.meanSq h w + lam * DeltaMemory.gramQuad h w ∧
    AttentionScale.meanSq h w ^ 2 ≤ DeltaMemory.gramQuad h w - AttentionScale.secondOrder h w ∧
    DeltaMemory.gramQuad h w - AttentionScale.secondOrder h w ≤ 4 * AttentionScale.meanSq h w
""",
)

CLAIMS = (ATTENTION_SCORE_SCALE_MOMENT,)

__all__ = claim_exports(globals())
