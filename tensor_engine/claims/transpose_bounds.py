"""The transposed-use bounds of P39 (`Proofs/TransposeBounds/`): Hilbert-space cores of the ordered sandwich, the
unordered bounds and the radial share of a norm's output gradient (`Core.lean`), and the ordered sandwich for the
engine's limit row map, the real-ratio recursion `VardimReal.Spec.stage`, with its finite-width reading
(`Limit.lean`, `Width.lean`). Special cases of `RANDOM_BACKWARD_INDEPENDENCE` and the norm's `bounded radial share`;
no rule reads them. `TRANSPOSE_EVENT_CORE` (`Event.lean`) is P51's deterministic step, an abstract inequality not tied
to `VardimReal.execute`; `TRANSPOSE_EVENT_PROGRAM` is P51 Theorem 1A on the executed program, which the per-use guard
`chronology.ordered` reads (its Lean statement is a placeholder until task 123's proof lands)."""
from __future__ import annotations

import math
from fractions import Fraction

from .core import Claim, claim_exports

AREA = "TransposeBounds"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TransposeBounds.Limit", "TensorEngine.Proofs.VardimReal.Coupled")
LEAN_OPENS = ("Finset", "MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = ("TransposeBounds.sandwich_witness", "TransposeBounds.unordered_witness",
                                   "TransposeBounds.radial_witness", "TransposeBounds.separated_witness",
                                   "TransposeBounds.sandwich_limit_witness",
                                   "TransposeBounds.sandwich_limit_reuse_witness", "TransposeBounds.event_witness")

_SPACE = "∀ {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"


def _sandwich(_, rho, projected):
    """‖Z‖² / ‖X‖² = rho + rho² P / ‖X‖², `projected` = P / ‖X‖²."""
    return rho + rho ** 2 * projected


TRANSPOSE_SANDWICH = Claim(
    name="transpose_sandwich",
    used_by="RANDOM_BACKWARD_INDEPENDENCE (special case: its reading under per-matrix ordering); read by no rule",
    statement=("A transposed use whose matrix's forward uses all came first (P39, ordered sandwich), in a real inner "
               "product space (the width limit's L² over the limit row map's Gaussians): ξ_t the forward uses' "
               "Gaussians and dir_t their Gram-Schmidt directions (nonzero pivots), both orthonormal; X the use's "
               "input; H its Gaussian part, orthogonal to every dir_t, with ‖H‖² = ρ ‖X‖² (ρ = fan_out / fan_in). "
               "Then Z = H + ρ Σ_t ⟨ξ_t, X⟩ dir_t, the use with its Z-dot term, has ‖Z‖² = ρ ‖X‖² + ρ² P with "
               "P = Σ_t ⟨ξ_t, X⟩² ≤ ‖X‖² (Bessel): ρ ‖X‖² ≤ ‖Z‖² ≤ ρ (1 + ρ) ‖X‖², within [1, 1 + ρ] of the CLT "
               "size. For ρ > 0 the Z-dot term vanishes iff every ⟨ξ_t, X⟩ = 0, the lower bound is attained iff "
               "so, the upper iff X = Σ_t ⟨ξ_t, X⟩ ξ_t. Witness (`TransposeBounds.sandwich_witness`): the limit of the "
               "loss |W y|² / 2 at ρ = 4, where the Z-dot term's mean square is ρ times the CLT term's. That the "
               "engine's limit row map has this form is `transpose_sandwich_limit`."),
    terms=(),
    evaluator=_sandwich,
    lean_identity=_SPACE + """ {ι : Type} [Fintype ι] (ξ dir : ι → E) (X H : E) (ρ : ℝ),
  Orthonormal ℝ ξ → Orthonormal ℝ dir → (∀ t, inner ℝ H (dir t) = 0) → ‖H‖ ^ 2 = ρ * ‖X‖ ^ 2 →
  ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 + ρ ^ 2 * ∑ t, inner ℝ (ξ t) X ^ 2 ∧
  ∑ t, inner ℝ (ξ t) X ^ 2 ≤ ‖X‖ ^ 2 ∧
  ρ * ‖X‖ ^ 2 ≤ ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ∧
  ‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ≤ ρ * (1 + ρ) * ‖X‖ ^ 2 ∧
  (0 < ρ →
    (ρ • ∑ t, inner ℝ (ξ t) X • dir t = 0 ↔ ∀ t, inner ℝ (ξ t) X = 0) ∧
    (‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * ‖X‖ ^ 2 ↔ ∀ t, inner ℝ (ξ t) X = 0) ∧
    (‖H + ρ • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 = ρ * (1 + ρ) * ‖X‖ ^ 2 ↔ X = ∑ t, inner ℝ (ξ t) X • ξ t))
""",
)

TRANSPOSE_SANDWICH_LIMIT = Claim(
    name="transpose_sandwich_limit",
    used_by=("RANDOM_BACKWARD_INDEPENDENCE (special case); read by no rule: no shipped graph meets its hypotheses "
             "(moment-free, all classes growing; docs/todo.md)"),
    statement=("The ordered sandwich for the engine's limit row map (P39, Q1): VardimReal.Spec.stage, whose class "
               "averages are the width limit of VardimReal.execute. Guard: a pseudo-Lipschitz moment-free program, "
               "positive class ratios, and a transposed use k of a matrix none of whose forward uses before k "
               "follows a transposed one. Then k's limit row has transpose_sandwich's form at r = fan_out / fan_in, "
               "so r E X² ≤ E Z² ≤ r (1 + r) E X²; at finite width (n_c(m) / m → ρ_c) the executed output and input "
               "class averages converge in probability to E Z² and E X² and leave the band [r, r (1 + r)] times the "
               "input average, widened by any ε > 0, with probability → 0. Witnesses "
               "(TransposeBounds.sandwich_limit_witness, sandwich_limit_reuse_witness): r E X² < E Z² at k = 1 (r = "
               "1/√2) and at k = 2 after two forward uses of a square A, one on a non-constant input. Not covered: "
               "moment feedback (RMSNorm, LayerNorm inside the program), a forward reuse after a transposed one "
               "(transpose_unordered), ratios growing with width, trained matrices."),
    terms=(),
    evaluator=_sandwich,
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.PLProgram S T L p → (∀ c, 0 < ρ c) → ∀ {k : ℕ} (hk : k < T), S.tr k = true →
  (∀ i j, i < j → j < k → S.mat i = S.mat k → S.mat j = S.mat k → S.tr i = true → S.tr j = true) →
  (∃ (d : ℕ) (ξ dir : Fin d → Lp ℝ 2 (TransposeBounds.hatLaw S ρ T)) (Z H X : Lp ℝ 2 (TransposeBounds.hatLaw S ρ T)),
    Z =ᵐ[TransposeBounds.hatLaw S ρ T] (fun ω => S.realRow ρ T (S.outputClass k) ω ⟨k, hk⟩) ∧
    H =ᵐ[TransposeBounds.hatLaw S ρ T] (fun ω => VardimReal.padHats ω k) ∧
    X =ᵐ[TransposeBounds.hatLaw S ρ T] (fun ω => S.rowInput (S.realRow ρ T (S.inputClass k) ω) k) ∧
    Submodule.span ℝ (Set.range ξ) = Submodule.span ℝ {F : Lp ℝ 2 (TransposeBounds.hatLaw S ρ T) |
      ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
        F =ᵐ[TransposeBounds.hatLaw S ρ T] fun ω => VardimReal.padHats ω i} ∧
    (∀ t, dir t ∈ Submodule.span ℝ {F : Lp ℝ 2 (TransposeBounds.hatLaw S ρ T) |
      ∃ i < k, S.mat i = S.mat k ∧ S.tr i = false ∧
        F =ᵐ[TransposeBounds.hatLaw S ρ T] fun ω => S.rowInput (S.realRow ρ T (S.inputClass i) ω) i}) ∧
    Orthonormal ℝ ξ ∧ Orthonormal ℝ dir ∧ (∀ t, inner ℝ H (dir t) = 0) ∧
    ‖H‖ ^ 2 = S.hatScale ρ k * ‖X‖ ^ 2 ∧
    Z = H + S.hatScale ρ k • ∑ t, inner ℝ (ξ t) X • dir t ∧
    S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) =
      S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) +
        S.hatScale ρ k ^ 2 * ∑ t, inner ℝ (ξ t) X ^ 2 ∧
    S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) ≤
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ∧
    S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2) ≤
      S.hatScale ρ k * (1 + S.hatScale ρ k) *
        S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2)) ∧
  ∀ [Fintype C] (n : ℕ → C → ℕ), (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
        fun u => u ⟨k, hk⟩ ^ 2)
      (S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hk⟩ ^ 2)) ∧
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
        fun u : Fin T → ℝ => S.rowInput u k ^ 2)
      (S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2)) ∧
    ∀ ε > 0, Tendsto (fun m => VardimReal.law S (n m) {W |
      VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
          (fun u => u ⟨k, hk⟩ ^ 2) <
        S.hatScale ρ k * VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
          (fun u : Fin T → ℝ => S.rowInput u k ^ 2) - ε ∨
      S.hatScale ρ k * (1 + S.hatScale ρ k) *
          VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
            (fun u : Fin T → ℝ => S.rowInput u k ^ 2) + ε <
        VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
          (fun u => u ⟨k, hk⟩ ^ 2)}) atTop (𝓝 0)
""",
)

TRANSPOSE_EVENT_CORE = Claim(
    name="transpose_event_core",
    used_by=("read by no rule: the deterministic step of P51's depth-uniform init sandwich, an abstract inequality "
             "whose normalisation and events are not tied to VardimReal.execute"),
    statement=("The deterministic core of P51 Theorem 1A (refereed constants), x = t / d: T a matrix, S the span of "
               "its forward inputs, y = Tᵀ δ, on Lemma 3's events for the forward table (‖T s‖ ≤ (√ρ + 2 √x) ‖s‖ on "
               "S) and the fresh transpose table Ξ (P_S^⊥ Ξ keeps (1 - q) ‖c‖² up to (4 √x + 4x) ‖c‖², q = dim S / d "
               "≤ x), with Lemma 2's representation y = p + P_S^⊥ Ξ c, p ∈ S, ‖c‖ = ‖δ‖: (1 - ε) ρ Q ≤ R ≤ (1 + ρ + "
               "ε) ρ Q (R = ‖y‖² / d, ρ Q = ‖δ‖² / d) once x ≤ ε² / (1024 (1 + ρ)), 0 < ε ≤ 1 (condition (1.3)). Not "
               "formalised: Lemma 2, Lemma 3 and the union bound, so the event's probability is P51's; the "
               "normalisation and events are not tied to VardimReal.execute. Witness "
               "(TransposeBounds.event_witness): the hypotheses are jointly satisfiable with p and P_S^⊥ Ξ c nonzero "
               "(ℝ², q a free real)."),
    terms=(),
    lean_identity="""
(∀ {F G K : Type} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [NormedAddCommGroup G] [InnerProductSpace ℝ G]
    [NormedAddCommGroup K] [InnerProductSpace ℝ K] (S : Submodule ℝ F) (T : F →ₗ[ℝ] G) (Ξ : K →ₗ[ℝ] F)
    (Pc : F →ₗ[ℝ] F) (δ : G) (y p : F) (c : K) (ρ x q : ℝ), 0 ≤ ρ → 0 ≤ x → 0 ≤ q → q ≤ x →
  (∀ s ∈ S, inner ℝ s y = inner ℝ (T s) δ) → (∀ s ∈ S, ‖T s‖ ≤ (Real.sqrt ρ + 2 * Real.sqrt x) * ‖s‖) →
  (∀ s ∈ S, ∀ u, inner ℝ s (Pc u) = 0) →
  (∀ c', |‖Pc (Ξ c')‖ ^ 2 - (1 - q) * ‖c'‖ ^ 2| ≤ (4 * Real.sqrt x + 4 * x) * ‖c'‖ ^ 2) →
  p ∈ S → y = p + Pc (Ξ c) → ‖c‖ = ‖δ‖ →
  (1 - (5 * x + 4 * Real.sqrt x)) * ‖δ‖ ^ 2 ≤ ‖y‖ ^ 2 ∧
    ‖y‖ ^ 2 ≤ (1 + ρ + (4 * (1 + Real.sqrt ρ) * Real.sqrt x + 8 * x)) * ‖δ‖ ^ 2) ∧
  ∀ (ρ x ε : ℝ), 0 ≤ ρ → 0 ≤ x → 0 < ε → ε ≤ 1 → x ≤ ε ^ 2 / (1024 * (1 + ρ)) →
    5 * x + 4 * Real.sqrt x ≤ ε ∧ 4 * (1 + Real.sqrt ρ) * Real.sqrt x + 8 * x ≤ ε
""",
)

def _band(constants, rho, counts, sources, delta, d):
    """P51 Theorem 1A's band (1 - eps, 1 + rho + eps) of R / (rho Q) at u / d = eps^2 / (tail (1 + rho)),
    u = max(f_w, b_w) log net + log(union M / delta); None where eps > 1 (the theorem is silent)."""
    u = max(counts) * math.log(constants["net"]) + math.log(constants["union"] * sources / delta)
    eps = math.sqrt(constants["tail"] * (1 + rho) * u / d)
    return None if eps > 1 else (1 - eps, 1 + rho + eps)


TRANSPOSE_EVENT_PROGRAM = Claim(
    name="transpose_event_program",
    used_by=("chronology.ordered (per use: discharges RANDOM_BACKWARD_INDEPENDENCE's init reading where its hypotheses "
             "are decided from the graph, `chronology.analyse`)"),
    statement=("P51 Theorem 1A on the executed program (GenX): matrix-vector uses Ops.linear / Ops.linearT of iid "
               "Gaussian sources, every input an arbitrary measurable function of earlier outputs and of fixed data "
               "(norms, empirical moments, the loss gradient at a fixed-size readout and gates allowed). For each "
               "certified source w (m_w x d_w, entries N(0, 1/d_w)) whose every forward use precedes every transposed "
               "use in the executed schedule, f_w, b_w its forward and transposed matrix-vector uses (vectors), with "
               "probability at least 1 - delta, simultaneously for every transposed use: (1 - eps) rho_w Q <= R <= "
               "(1 + rho_w + eps) rho_w Q (R = |T^T delta|^2 / d, rho Q = |delta|^2 / d, rho_w = m_w / d_w), provided "
               "u / d_w <= eps^2 / (1024 (1 + rho_w)) for every certified w, u = max_w max(f_w, b_w) log 9 + "
               "log(4 M / delta), M the number of certified sources. On a scaling ray the reading of rms(W^T g) at "
               "sigma + f/2 + gamma + kappa (claims.LINEAR_BACKWARD_RANDOM) is then a tolerated two-sided size "
               "where rho_w = O(1) and (1 + rho*)(max cap + log M) = o(min_w d_w)."),
    terms=(),
    constants=(("tail", Fraction(1024)), ("net", Fraction(9)), ("union", Fraction(4))),
    evaluator=_band,
    lean_identity="""
-- TODO(task 123): the lead replaces this placeholder with the Lean statement of P51 Theorem 1A on the executed program.
True
""",
)

TRANSPOSE_UNORDERED = Claim(
    name="transpose_unordered",
    used_by="RANDOM_BACKWARD_INDEPENDENCE (special case: its upper side in any order of uses); read by no rule",
    statement=("A use of a matrix in any order of its uses (P39, no ordering): ξ_t, dir_t the opposite orientation's "
               "Gaussians and directions (orthonormal), X the use's input, H its Gaussian part with ‖H‖² = q ‖X‖² "
               "(q = 1 forward, fan_out / fan_in transposed; h = the use's input over output size: fan_in / fan_out "
               "forward, fan_out / fan_in transposed), with no orthogonality between H and "
               "the directions. Then Z = H + √(q h) Σ_t ⟨ξ_t, X⟩ dir_t has q (1 - √h)_+² ‖X‖² ≤ ‖Z‖² ≤ "
               "q (1 + √h)² ‖X‖². Witness (`TransposeBounds.unordered_witness`): the limit of a square W used "
               "transposed, forward, then transposed on X = h - c: ‖Z‖² / ‖X‖² = ((2 - c)² + 1) / ((1 - c)² + 1), "
               "1/2 at c = 2 (below the ordered lower end), 5/2 at c = 0 (above the ordered upper end). The lower "
               "constant, 0 for h >= 1, is approached only as programs lengthen (P39, witnessed for square W). Not "
               "formalised: the limit row map's form."),
    terms=(),
    # (lower, upper) bounds of ‖Z‖² / ‖X‖²
    evaluator=lambda _, q, h: (q * max(1 - math.sqrt(h), 0) ** 2, q * (1 + math.sqrt(h)) ** 2),
    lean_identity=_SPACE + """ {ι : Type} [Fintype ι] (ξ dir : ι → E) (X H : E) (q h : ℝ),
  Orthonormal ℝ ξ → Orthonormal ℝ dir → 0 ≤ q → 0 ≤ h → ‖H‖ ^ 2 = q * ‖X‖ ^ 2 →
  q * max (1 - Real.sqrt h) 0 ^ 2 * ‖X‖ ^ 2 ≤ ‖H + Real.sqrt (q * h) • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ∧
  ‖H + Real.sqrt (q * h) • ∑ t, inner ℝ (ξ t) X • dir t‖ ^ 2 ≤ q * (1 + Real.sqrt h) ^ 2 * ‖X‖ ^ 2
""",
)

RADIAL_SHARE_BOUND = Claim(
    name="radial_share_bound",
    used_by="the norm's `bounded radial share` (special case: at init under per-matrix ordering); read by no rule",
    statement=("The radial share of a norm's output gradient (P39, Q3), share_y(z) = ⟨z, y⟩² / (‖z‖² ‖y‖²) "
               "(`TransposeBounds.share`, x/0 = 0), y the norm's output, z = Σ_j (H_j + D_j) the gradient at y "
               "summed over its consuming matrices j in the order of their first transposed use, H_j the Gaussian "
               "part of consumer j's transposed use, D_j its Z-dot term. (1) Step: a ⟂ y, x, d and ‖d‖² ≤ ρ ‖a‖², "
               "ρ > 0, give share_y(x + d + a) ≤ (ρ + share_y(x)) / (1 + ρ). (2) Product: if each H_j is orthogonal "
               "to y, to D_j and to the earlier consumers' sum, and ‖D_j‖² ≤ ρ_j ‖H_j‖² (the ordered sandwich), "
               "then share ≤ 1 - Π_j (1 + ρ_j)^-1, so the norm's backward keeps at least Π_j (1 + ρ_j)^-1 of its "
               "bound (`rms_norm_backward`: one square consumer, 1/2). (3) Separated: H ⟂ y, D with ‖D‖² ≤ R ‖H‖² "
               "gives share ≤ R / (1 + R), the sum bound (R = Σ_j ρ_j for the summed consumers), which needs every "
               "consumer's forward directions and y independent of every consumer's transpose Gaussians. Witnesses: "
               "`TransposeBounds.radial_witness`, the limit of P39's two square consumers, attains 3/4 = 1 - 1/4 > "
               "2/3 = R / (1 + R) (under ordering alone the sum bound fails); `TransposeBounds.separated_witness` "
               "attains R / (1 + R) at R = 1. "
               "Not formalised: that the limit row map supplies these orthogonalities. Hypotheses of the limit "
               "reading (P39): a finite Gaussian-init Tensor Program of fixed length, a fixed consumer set at fixed "
               "aspect ratios, width limit; the executed cos^2(g, y) converges to the limit share only for positive "
               "limit energies E G^2 E Y^2 > 0 (the cosine's quotient). A consumer's backward built from its own "
               "output can make the share Theta(1); one that does not depend on it (a cubic loss on W y: every "
               "covariance E[xi X] is E[xi^3] = 0) leaves it ~1/n."),
    terms=(),
    # the product bound over the consumers' ratios, or the separated bound R / (1 + R)
    evaluator=lambda _, ratios=None, R=None: (R / (1 + R) if R is not None
                                              else 1 - math.prod(1 / (1 + r) for r in ratios)),
    lean_identity=_SPACE + """,
  (∀ (y x d a : E) (ρ : ℝ), 0 < ρ → inner ℝ a y = 0 → inner ℝ a x = 0 → inner ℝ a d = 0 →
    ‖d‖ ^ 2 ≤ ρ * ‖a‖ ^ 2 →
    TransposeBounds.share y (x + d + a) ≤ (ρ + TransposeBounds.share y x) / (1 + ρ)) ∧
  (∀ (J : ℕ) (y : E) (H D : ℕ → E) (ρ : ℕ → ℝ),
    (∀ j < J, 0 < ρ j ∧ inner ℝ (H j) y = 0 ∧ inner ℝ (H j) (D j) = 0 ∧
      inner ℝ (H j) (∑ i ∈ range j, (H i + D i)) = 0 ∧ ‖D j‖ ^ 2 ≤ ρ j * ‖H j‖ ^ 2) →
    TransposeBounds.share y (∑ i ∈ range J, (H i + D i)) ≤ 1 - ∏ i ∈ range J, (1 + ρ i)⁻¹) ∧
  (∀ (y H D : E) (R : ℝ), 0 ≤ R → inner ℝ H y = 0 → inner ℝ H D = 0 → ‖D‖ ^ 2 ≤ R * ‖H‖ ^ 2 →
    TransposeBounds.share y (H + D) ≤ R / (1 + R))
""",
)

CLAIMS = (TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT, TRANSPOSE_EVENT_CORE, TRANSPOSE_EVENT_PROGRAM, TRANSPOSE_UNORDERED,
          RADIAL_SHARE_BOUND)

__all__ = claim_exports(globals())
