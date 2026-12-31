"""Grown-map operator norms: how far an update's RMS operator norm can sit from its action on a tested input, the
block Jacobian change of a two-matrix residual branch, and the conditional depth certificate that feeds the forced
response (`assumptions.GROWN_MAP_NEAR_IDENTITY`). Here ||U||_R = sqrt(n/m) ||U||_op, the RMS-to-RMS gain
(claims.BOUNDED_MATRIX_ACTION (c)).

Lean: statements generated into `formal/TensorEngine/Generated/GrownMap.lean`; proofs in
`formal/TensorEngine/Proofs/GrownMap.lean` (lemmas in `Proofs/GrownMap/Core.lean`)."""
from __future__ import annotations

from .core import F, Claim, claim_exports

AREA = "GrownMap"
LEAN_IMPORTS: tuple[str, ...] = ("Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv",
                                 "TensorEngine.Proofs.HDepth.ForcedResponse")
EXTRA_THEOREMS: tuple[str, ...] = ()

NORMALIZED_UPDATE_OPERATOR = Claim(
    name="normalized_update_operator",
    credit=True,
    used_by=("rules.grown_operator: a tested gain at the ceiling fan_in bounds the grown map's update operator, one below "
             "the floor is refuted as its operator scale"),
    statement=("Deterministic, every m x n matrix U with m, n > 0 and sum U_ij^2 = m n: (a) ||U u||^2 <= m n ||u||^2 for "
               "every u (RMS operator <= n); (b) some unit u has ||U u||^2 >= m (a column carries the average: RMS "
               ">= sqrt(n)); (c) some unit u has ||U u||^2 >= n (a row carries the average: RMS >= n / sqrt(m)), so "
               "every bound on ||U u||^2 over unit u is at least m and n (the read lower side); (d) "
               "a unit u attains m n iff U = a b^T (rank at most one), and such U exist at every m, n. (A flat rank-r "
               "spectrum: claims.FLAT_UPDATE_ACTION.) Exponent reading (n = N^f, m = N^o): the RMS operator is at least N^max(f/2, f - o/2). "
               "Not covered: the random-matrix asymptotics of independent or sign updates (Bai-Yin, sign "
               "concentration), which are stated, not formalised."),
    terms=((("fan_in", F(1, 2)),), (("fan_in", F(1)), ("fan_out", F(-1, 2)))),
    counts=("fan_in", "fan_out"),
    terms_kind="lower",
    lean_identity="""
(∀ (m n : ℕ) (U : Fin m → Fin n → ℝ) (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n)
    (hd_unit_rms_update : ∑ i, ∑ j, U i j ^ 2 = (m : ℝ) * n),
  (∀ u : Fin n → ℝ, ∑ i, (∑ j, U i j * u j) ^ 2 ≤ ((m : ℝ) * n) * ∑ j, u j ^ 2) ∧
  (∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ (m : ℝ) ≤ ∑ i, (∑ j, U i j * u j) ^ 2) ∧
  (∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ (n : ℝ) ≤ ∑ i, (∑ j, U i j * u j) ^ 2) ∧
  (∀ (B : ℝ) (hd_norm_envelope : ∀ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 → ∑ i, (∑ j, U i j * u j) ^ 2 ≤ B), (m : ℝ) ≤ ⟪B⟫ ∧ (n : ℝ) ≤ ⟪B⟫) ∧
  ((∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ ∑ i, (∑ j, U i j * u j) ^ 2 = (m : ℝ) * n) ↔
    ∃ (a : Fin m → ℝ) (b : Fin n → ℝ), ∀ i j, U i j = a i * b j)) ∧
∀ (m n : ℕ) (hr_at_least_one_term : 0 < m) (hr_at_least_one_term : 0 < n), ∃ U : Fin m → Fin n → ℝ, ∑ i, ∑ j, U i j ^ 2 = (m : ℝ) * n ∧
  ∃ u : Fin n → ℝ, ∑ j, u j ^ 2 = 1 ∧ ∑ i, (∑ j, U i j * u j) ^ 2 = (m : ℝ) * n
""",
    lean_scaling="""
∀ (N f o : ℝ), 0 < N →
  N ^ f = (N ^ ({c0_fan_in} * f)) ^ 2 ∧ (N ^ f) ^ 2 / N ^ o = (N ^ ({c1_fan_in} * f + {c1_fan_out} * o)) ^ 2
""",
)

_BLOCK = """
  ‖((W2 + η2 • U2).comp (D.comp (W1 + η1 • U1)) - W2.comp (D0.comp W1))‖ ≤
    β * (|η2| * ‖U2‖ * ‖W1‖ + |η1| * ‖W2‖ * ‖U1‖ + |η1 * η2| * ‖U1‖ * ‖U2‖) + ‖W2‖ * ‖W1‖ * ‖D - D0‖"""

GROWN_BLOCK_JACOBIAN = Claim(
    name="grown_block_jacobian",
    used_by="no rule reads it: a special case of assumptions.GROWN_MAP_NEAR_IDENTITY (the block bound it needs)",
    statement=("Deterministic, any normed spaces E (stream) and F (hidden), init maps W1: E -> F, W2: F -> E, updates "
               "eta_i U_i, gates D, D0: F -> F (D at the trained point, D0 at init) with ||D|| <= beta: the branch "
               "Jacobian change J_full = (W2 + eta2 U2) D (W1 + eta1 U1) - W2 D0 W1 has ||J_full|| <= beta (|eta2| q2 g1 "
               "+ |eta1| g2 q1 + |eta1 eta2| q1 q2) + g2 g1 ||D - D0|| (q_i = ||U_i||, g_i = ||W_i||: init factors, "
               "e.g. ||W1||_op = (1 + sqrt(h/n)) (1 + o_P(1)) for Gaussian entries of variance 1/n in an n -> h -> n "
               "branch); ||D - D0|| <= 2 beta when ||D0|| <= beta too; a diagonal gate whose entries are M-Lipschitz in "
               "the pre-activation z changes by at most M max|z - z0|. "
               "Scalar witness that the gate term is first order: for phi = sin on w2 sin(w1 x), x = 1, it is w2 (cos(w1 "
               "+ e) - cos w1) w1, of derivative -w2 w1 sin w1 at e = 0 (nonzero at w1 = w2 = 1). With RMS norms on E, F the norms are "
               "the ||.||_R ones."),
    terms=(),
    lean_identity="""
(∀ {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) (η1 η2 β : ℝ), ‖D‖ ≤ β →""" + _BLOCK + """ ∧
    (‖D0‖ ≤ β → ‖D - D0‖ ≤ 2 * β)) ∧
(∀ (h : ℕ) (d d0 z z0 : Fin h → ℝ) (M s : ℝ), 0 ≤ M → (∀ k, |d k - d0 k| ≤ M * |z k - z0 k|) →
  (∀ k, |z k - z0 k| ≤ s) → ∀ v : Fin h → ℝ, ∑ k, ((d k - d0 k) * v k) ^ 2 ≤ (M * s) ^ 2 * ∑ k, v k ^ 2) ∧
(∀ w1 w2 : ℝ, HasDerivAt (fun ε => w2 * (Real.cos (w1 + ε) - Real.cos w1) * w1) (-(w2 * w1 * Real.sin w1)) 0) ∧
∃ w1 w2 : ℝ, w2 * w1 * Real.sin w1 ≠ 0
""",
)

GROWN_STEP_CERTIFICATE = Claim(
    name="grown_step_certificate",
    used_by=("no rule reads it: a special case of assumptions.GROWN_MAP_NEAR_IDENTITY (sufficient step budgets the "
             "engine does not check; the gate term's split)"),
    statement=("Deterministic, normed spaces as in claims.GROWN_BLOCK_JACOBIAN at a fixed input, L >= 1, s >= 1 (s = "
               "sqrt(h) for hidden width h): |eta1| q1 <= 1 / (L s), |eta2| q2 <= 1 / L, init operators <= G, |kappa| "
               "<= kappa0, ||D|| <= beta and ||D - D0|| <= M s |eta1| q1 R (M-Lipschitz phi', input RMS R) give "
               "||kappa J_full|| <= kappa0 (beta (2G + 1) + G^2 M R) / L. Split: if kappa J (J_full without the "
               "sandwiched gate term W2 (D - D0) W1) is <= B / L, a K / L bound on kappa J_full forces kappa times the "
               "gate term <= (K + B) / L. These budgets are sufficient, not necessary (with unchanged gates a 1/L "
               "update operator suffices); a 1/L budget on the first layer alone does not suffice (tanh counterexample, "
               "docs/findings_log.md 2026-11-10)."),
    terms=(),
    lean_identity="""
(∀ {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) (η1 η2 κ κ0 β G M R s L : ℝ),
    ∀ (hr_at_least_one_term : 1 ≤ L) (hr_sqrt_width : 1 ≤ s),
    0 ≤ β → 0 ≤ M → 0 ≤ R → ‖D‖ ≤ β → ‖W1‖ ≤ G → ‖W2‖ ≤ G → |κ| ≤ κ0 →
    |η1| * ‖U1‖ ≤ 1 / (L * s) → |η2| * ‖U2‖ ≤ 1 / L → ‖D - D0‖ ≤ M * s * (|η1| * ‖U1‖) * R →
    ‖κ • ((W2 + η2 • U2).comp (D.comp (W1 + η1 • U1)) - W2.comp (D0.comp W1))‖ ≤
      κ0 * (β * (2 * G + 1) + G ^ 2 * M * R) / L) ∧
∀ {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
    (W1 U1 : E →L[ℝ] F) (W2 U2 : F →L[ℝ] E) (D D0 : F →L[ℝ] F) (η1 η2 κ K B L : ℝ),
    ‖κ • ((W2 + η2 • U2).comp (D.comp (W1 + η1 • U1)) - W2.comp (D0.comp W1))‖ ≤ K / L →
    ‖κ • (((W2 + η2 • U2).comp (D.comp (W1 + η1 • U1)) - W2.comp (D0.comp W1)) - W2.comp ((D - D0).comp W1))‖ ≤ B / L →
    ‖κ • W2.comp ((D - D0).comp W1)‖ ≤ (K + B) / L
""",
)

GROWN_DEPTH_CERTIFICATE = Claim(
    name="grown_depth_certificate",
    used_by=("no rule reads it: a special case of assumptions.GROWN_MAP_NEAR_IDENTITY (its hypothesis from per-block "
             "bounds holding at every depth at once; then claims.FORCED_RESPONSE_NEAR_IDENTITY)"),
    statement=("Block maps A_l^(L) = I + kappa J_full (claims.GROWN_BLOCK_JACOBIAN) with ||D|| <= beta and |kappa| "
               "(beta (|eta2| q2 g1 + |eta1| g2 q1 + |eta1 eta2| q1 q2) + g2 g1 ||D - D0||) <= K / L for EVERY depth L "
               ">= 1 and block l < L, one fixed K >= 0: the forced response u_(l+1) = A_l u_l + d_l has ||u_m|| <= "
               "sqrt(2) e^K sqrt(||u_0||^2 + L sum ||d_l||^2) for all m <= L. Not covered: that the bounds hold at once "
               "over all depths (individual high-probability bounds do not give that event), and the sizes of g_i and "
               "||D - D0||, which the engine does not compute."),
    terms=(),
    lean_identity="""
∀ {E F : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]
  (W1 U1 : ℕ → ℕ → E →L[ℝ] F) (W2 U2 : ℕ → ℕ → F →L[ℝ] E) (D D0 : ℕ → ℕ → F →L[ℝ] F)
  (κ η1 η2 β : ℕ → ℕ → ℝ) (K : ℝ), 0 ≤ K →
  (∀ L, 1 ≤ L → ∀ l < L, ‖D L l‖ ≤ β L l) →
  (∀ L, 1 ≤ L → ∀ l < L, |κ L l| * (β L l * (|η2 L l| * ‖U2 L l‖ * ‖W1 L l‖ +
      |η1 L l| * ‖W2 L l‖ * ‖U1 L l‖ + |η1 L l * η2 L l| * ‖U1 L l‖ * ‖U2 L l‖) +
      ‖W2 L l‖ * ‖W1 L l‖ * ‖D L l - D0 L l‖) ≤ K / L) →
  ∀ A : ℕ → ℕ → E →L[ℝ] E,
  ∀ (hd_grown_block_map : ∀ L l, A L l = 1 + κ L l •
    ((W2 L l + η2 L l • U2 L l).comp ((D L l).comp (W1 L l + η1 L l • U1 L l)) -
      (W2 L l).comp ((D0 L l).comp (W1 L l)))),
  ∀ {L : ℕ} (hr_at_least_one_term : 1 ≤ L), ∀ d u : ℕ → E,
    ∀ (hd_forced_response : ∀ l < L, u (l + 1) = A L l (u l) + d l),
    ∀ {m : ℕ} (hd_response_index : m ≤ L),
    ‖u m‖ ≤ Real.sqrt 2 * Real.exp K * Real.sqrt (HDepth.forcingSq L (u 0) d)
""",
)

CLAIMS = (NORMALIZED_UPDATE_OPERATOR, GROWN_BLOCK_JACOBIAN, GROWN_STEP_CERTIFICATE, GROWN_DEPTH_CERTIFICATE)

__all__ = claim_exports(globals())
