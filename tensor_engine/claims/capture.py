"""Input capture of Muon's executed update (`tensor_engine.capture`): the facts its certificates rest on.

Lean: statements generated into `formal/TensorEngine/Generated/Capture.lean`, proofs in
`formal/TensorEngine/Proofs/Capture.lean`. Source: docs/research/adam_clock_rule.md, sixth and seventh follow-ups
(rule A, the momentum ledger, the softmax key null, the CE depth cone), here with the constants of the executed quintic.
"""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "Capture"
LEAN_IMPORTS = ("Mathlib.Analysis.Normed.Module.Basic", "Mathlib.Analysis.SpecificLimits.Normed",
                "TensorEngine.OpsReal.Updates")
EXTRA_THEOREMS: tuple[str, ...] = ()

CAPTURE_FRAME = Claim(
    name="capture_frame",
    used_by=("capture.certificates (rule A: the own-input and dictionary capture bounds and kappa_in <= upper^2); "
             "calculus.ORTHOGONAL_INPUT_CAPTURE"),
    statement=("For every m x n matrix g, eps >= 0 and step count k, the executed Muon direction U = "
               "`Ops.orthogonalise k eps g` (Frobenius normalisation by ||g||_F + eps, then k Newton-Schulz "
               "quintic steps, either orientation) satisfies, for every input u: lower^2 ||g u||^2 / (||g||_F + "
               "eps)^2 <= ||U u||^2 <= upper^2 ||u||^2 with lower = 17/25 and upper = 121/100: U^T U lies between "
               "lower^2 g^T g / (||g||_F + eps)^2 and upper^2 I. Hence rule A: if every row g_i of g has sum_j "
               "(g_i . x_j)^2 >= gamma ||g_i||^2 over the evaluated inputs x_j (rows in a frame where the input "
               "second moment is at least gamma), then sum_j ||U x_j||^2 >= lower^2 gamma ||g||_F^2 / (||g||_F + "
               "eps)^2. With gamma = c sum_j ||x_j||^2 / r (the frame gap c of rank r, unnormalised) and v0 = "
               "||g||_F / (||g||_F + eps) this is kappa_in >= lower^2 c v0^2 / r (the source's 4/9 replaced by the"
               " executed 289/625), and kappa_in <= upper^2 always. The proof bounds the iterated Gram's "
               "eigenvalues with `newton_schulz_band`."),
    terms=(),
    constants=(("lower", F(17, 25)), ("upper", F(121, 100))),
    lean_identity="""
∀ (m n N k : ℕ) (eps γ : ℝ) (g : Fin m → Fin n → ℝ) (x : Fin N → Fin n → ℝ), 0 ≤ eps →
  (∀ u : Fin n → ℝ,
    {k_lower} ^ 2 * (∑ i, (∑ l, g i l * u l) ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
        ≤ ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ∧
      ∑ i, (∑ l, Ops.orthogonalise k eps g i l * u l) ^ 2 ≤ {k_upper} ^ 2 * ∑ l, u l ^ 2) ∧
  ((∀ i, γ * ∑ l, g i l ^ 2 ≤ ∑ j, (∑ l, g i l * x j l) ^ 2) →
    {k_lower} ^ 2 * γ * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps) ^ 2
      ≤ ∑ j, ∑ i, (∑ l, Ops.orthogonalise k eps g i l * x j l) ^ 2)
""",
)

CAPTURE_DESCENT = Claim(
    name="capture_descent",
    used_by="capture.certificates (the depth obligation: <r, J_l U_l> >= 0 for first-update tangents)",
    statement=("For every m x n matrix g, eps >= 0 and step count k, the executed Muon direction U = "
               "`Ops.orthogonalise k eps g` descends along g: <g, U>_F >= lower ||g||_F^2 / (||g||_F + eps), lower = "
               "17/25. Each Newton-Schulz step is a right multiplication by a polynomial of the Gram with positive "
               "values (the quintic's factor a + b t + c t^2 has no real root), so U = X V diag(psi) V^T with psi >= 0 "
               "and d psi(d)^2 the iterated Gram eigenvalue, whence <X, U> = sum_j d_j psi_j >= lower sum_j d_j. "
               "Not in the Lean statement, a one-line consequence: for a linear map J (a parameter's Jacobian to the "
               "outputs) and residual r, the first update U = orthogonalise(J* r) moves the outputs along J U with "
               "<r, J U> = <J* r, U> >= 0 (the map r -> J U is not linear, so this is not a PSD operator)."),
    terms=(),
    constants=(("lower", F(17, 25)),),
    lean_identity="""
∀ (m n k : ℕ) (eps : ℝ) (g : Fin m → Fin n → ℝ), 0 ≤ eps →
  {k_lower} * (∑ i, ∑ l, g i l ^ 2) / (Real.sqrt (∑ i, ∑ l, g i l ^ 2) + eps)
    ≤ ∑ i, ∑ l, g i l * Ops.orthogonalise k eps g i l
""",
)

LEDGER_BOUND = Claim(
    name="momentum_ledger",
    used_by="capture.certificates (the persistence obligation's constant mu^2 / (1 - mu), `ledger`)",
    statement=("Stated for an abstract normed space (no executed op): for gradients G_0..G_T and decay 0 <= mu < "
               "1, (1) the Nesterov input G_T + mu b_T, b_T = sum_s mu^(T - s) G_s, of "
               "`calculus.Orthogonal.execute`, times (1 - mu) is the EMA form Y_T = (1 - mu) G_T + mu M_T, M_T = "
               "sum_s (1 - mu) mu^(T - s) G_s (an algebraic identity; the normalised updates then differ only "
               "through eps, since `Ops.orthogonalise` divides by ||Y||_F + eps); (2) for a linear map P (the "
               "projection off the current input frame) with P G_T = 0 (the current gradient's rows lie in the "
               "current inputs' span) and ||P G_s|| <= q_s sum_{s < k <= T} d_k (q the backward RMS, d the paired "
               "input drift per step): ||P Y_T|| <= mu R_T, R_T = sum_s (1 - mu) mu^(T - s) q_s sum_{s < k <= T} "
               "d_k; (3) with q <= qmax and d <= dmax, mu R_T <= mu^2 / (1 - mu) qmax dmax (18.05 qmax dmax at mu "
               "= 0.95), uniformly in T."),
    terms=(),
    lean_identity="""
∀ {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E] (μ qmax dmax : ℝ) (T : ℕ) (G : ℕ → E) (P : E →ₗ[ℝ] E)
    (q d : ℕ → ℝ), 0 ≤ μ → μ < 1 →
  (1 - μ) • (G T + μ • ∑ s ∈ Finset.range (T + 1), μ ^ (T - s) • G s)
      = (1 - μ) • G T + μ • ∑ s ∈ Finset.range (T + 1), ((1 - μ) * μ ^ (T - s)) • G s ∧
  (P (G T) = 0 → (∀ s ∈ Finset.range (T + 1), ‖P (G s)‖ ≤ q s * ∑ k ∈ Finset.Ioc s T, d k) →
    ‖P ((1 - μ) • G T + μ • ∑ s ∈ Finset.range (T + 1), ((1 - μ) * μ ^ (T - s)) • G s)‖
      ≤ μ * ∑ s ∈ Finset.range (T + 1), (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)) ∧
  ((∀ s, 0 ≤ q s ∧ q s ≤ qmax) → (∀ k, 0 ≤ d k ∧ d k ≤ dmax) →
    μ * ∑ s ∈ Finset.range (T + 1), (1 - μ) * μ ^ (T - s) * (q s * ∑ k ∈ Finset.Ioc s T, d k)
      ≤ μ ^ 2 / (1 - μ) * qmax * dmax)
""",
)

KEY_POSITION_NULL = Claim(
    name="key_position_null",
    used_by=("primitives.softmax.Softmax.invariance (KEYS) and primitives.contract.Contract.invariance (POSITION on "
             "the keys' operand), which `onset.invariances` composes into capture's ``position_null``"),
    statement=("(1) The executed causal softmax (`Ops.causalSoftmax`) is invariant under adding to every score of "
               "a query row the same constant: the engine's KEYS invariance. (2) For row weights p summing to one "
               "and any upstream gradient g, the softmax vector-Jacobian product in its textbook form E_ij = p_ij "
               "(g_ij - sum_j' p_ij' g_ij') (not derived here from the executed op's derivative) sums to zero over"
               " the keys of each row; the keys' cotangent dk_j = sum_i E_ij q_i of scores q_i . k_j then sums to "
               "zero over the key positions; and the gradient G = sum_j dk_j x_j^T of a key projection k_j = W x_j"
               " annihilates every input direction v with x_j . v the same at every position: G v = 0. A "
               "per-position rotation or normalisation of the keys between W and the scores breaks (2)'s premise."),
    terms=(),
    lean_identity="""
(∀ (T : ℕ) (s : Fin T → Fin T → ℝ) (c : Fin T → ℝ),
  Ops.causalSoftmax (fun i j => s i j + c i) = Ops.causalSoftmax s) ∧
∀ (T dk n : ℕ) (p g : Fin T → Fin T → ℝ) (q : Fin T → Fin dk → ℝ) (x : Fin T → Fin n → ℝ) (v : Fin n → ℝ) (c : ℝ),
  (∀ i, ∑ j, p i j = 1) → (∀ j, ∑ l, x j l * v l = c) →
  (∀ i, ∑ j, p i j * (g i j - ∑ j', p i j' * g i j') = 0) ∧
  (∀ a, ∑ j, ∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a = 0) ∧
  (∀ a, ∑ l, (∑ j, (∑ i, p i j * (g i j - ∑ j', p i j' * g i j') * q i a) * x j l) * v l = 0)
""",
)

CONE_BOUND = Claim(
    name="depth_cone",
    used_by="capture.DEPTH_CONE (a pure inequality, tied to the engine only through that stated assumption)",
    statement=("Weighted Kantorovich: for weights w >= 0 and eigenvalues lam in [a, b], 0 < a, 4 a b (sum w) "
               "(sum w lam^2) <= (a + b)^2 (sum w lam)^2. Applied to a first-update output tangent K r (K >= 0, "
               "positive eigenvalues in [a, b], w the squared components of r in K's range, sum w >= rho^2 |r|^2): "
               "cos(r, K r) >= rho 2 sqrt(Q) / (1 + Q), Q = b / a; so L blocks of comparable tangent sizes have "
               "coherence >= (rho 2 sqrt(Q) / (1 + Q))^2 (d- / d+)^2 L."),
    terms=(),
    lean_identity="""
∀ (r : ℕ) (w lam : Fin r → ℝ) (a b : ℝ), 0 < a → a ≤ b → (∀ i, 0 ≤ w i) → (∀ i, a ≤ lam i ∧ lam i ≤ b) →
  4 * a * b * (∑ i, w i) * (∑ i, w i * lam i ^ 2) ≤ (a + b) ^ 2 * (∑ i, w i * lam i) ^ 2
""",
)


def ledger(mu: float) -> float:
    """`LEDGER_BOUND` (3)'s constant mu^2 / (1 - mu): old momentum's leak per unit q d / F."""
    return mu ** 2 / (1 - mu)


CLAIMS: tuple[Claim, ...] = (CAPTURE_FRAME, CAPTURE_DESCENT, LEDGER_BOUND, KEY_POSITION_NULL, CONE_BOUND)

__all__ = claim_exports(globals())
