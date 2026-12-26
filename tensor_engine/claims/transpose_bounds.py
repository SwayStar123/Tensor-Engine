"""The transposed-use bounds of P39 (`Proofs/TransposeBounds/`): Hilbert-space cores of the ordered sandwich, the
unordered bounds and the radial share of a norm's output gradient (`Core.lean`), and the ordered sandwich for the
limit row map of the real-ratio recursion `VardimReal.Spec.stage`, with its finite-width reading (`Limit.lean`,
`Width.lean`), which reaches no engine graph. The sandwich limit and the program bound are special cases of
`RANDOM_BACKWARD_INDEPENDENCE`; the Hilbert-space sandwich and the radial bounds are algebraic cores whose tie to a
network (the radial share's) is not formalised; the unordered bounds are the triangle inequality, evidence for neither.
No rule reads them. `TRANSPOSE_EVENT_CORE` (`Event.lean`) is P51's deterministic step, an abstract inequality not tied
to `VardimReal.execute`; `TRANSPOSE_EVENT_PROGRAM` is P51 Theorem 1A on GenX programs (`Program.lean`, using the
core's band arithmetic, not its split; with probability >= 1 - delta, only at d_w >= 64 ln 9 (1 + rho) cap / eps^2,
no realistic width), research toward task 129's sum lemma (P51 Theorem 1B).
P509 (`Proofs/RandomBackward.lean`): a fresh transposed read has the CLT second moment exactly and concentrates
(`FRESH_BACKWARD_READ`, `FRESH_BACKWARD_CONCENTRATION`); W read by k W (k W^T dy) need not (`TRANSPOSE_REUSE_EXCESS`).
`PER_TOKEN_STEP0_BACKWARD` (`PerToken.lean`) is the per-token step-0 backward band of a Gaussian source used once, for
any token count (its eps grows like sqrt(log Q / min(n_in, n_out))), read by `backward_scale` at init."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import certified
from .core import PROBABILITY, Bounds, Claim, claim_exports

AREA = "TransposeBounds"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.RandomBackward", "TensorEngine.Proofs.TransposeBounds.Limit",
                                 "TensorEngine.Proofs.TransposeBounds.Program", "TensorEngine.Proofs.VardimReal.Coupled")
LEAN_OPENS = ("Finset", "MeasureTheory", "Filter", "Topology")
EXTRA_THEOREMS: tuple[str, ...] = ("TransposeBounds.sandwich_witness", "TransposeBounds.unordered_witness",
                                   "TransposeBounds.radial_witness", "TransposeBounds.separated_witness",
                                   "TransposeBounds.sandwich_limit_witness",
                                   "TransposeBounds.sandwich_limit_reuse_witness",
                                   "TransposeBounds.sandwich_limit_ordered_witness",
                                   "TransposeBounds.event_core_witness", "TransposeBounds.event_program_witness",
                                   "TransposeBounds.per_token_witness", "RandomBackward.fresh_row",
                                   "RandomBackward.fresh_witness", "RandomBackward.reuse_rademacher")

_SPACE = "∀ {E : Type} [NormedAddCommGroup E] [InnerProductSpace ℝ E]"


def _sandwich(_, rho, projected):
    """‖Z‖² / ‖X‖² = rho + rho² P / ‖X‖², `projected` = P / ‖X‖²."""
    return rho + rho ** 2 * projected


TRANSPOSE_SANDWICH = Claim(
    name="transpose_sandwich",
    used_by=("the algebraic core of RANDOM_BACKWARD_INDEPENDENCE's reading under per-matrix ordering; proves no "
             "setting of it alone; read by no rule"),
    statement=("A transposed use whose matrix's forward uses all came first (P39, ordered sandwich), in a real inner "
               "product space (the width limit's L² over the limit row map's Gaussians): ξ_t the forward uses' "
               "Gaussians and dir_t their Gram-Schmidt directions (nonzero pivots), both orthonormal; X the use's "
               "input; H its Gaussian part, orthogonal to every dir_t, with ‖H‖² = ρ ‖X‖² (ρ = fan_out / fan_in). "
               "Then Z = H + ρ Σ_t ⟨ξ_t, X⟩ dir_t, the use with its Z-dot term, has ‖Z‖² = ρ ‖X‖² + ρ² P with "
               "P = Σ_t ⟨ξ_t, X⟩² ≤ ‖X‖² (Bessel): ρ ‖X‖² ≤ ‖Z‖² ≤ ρ (1 + ρ) ‖X‖², within [1, 1 + ρ] of the CLT "
               "size. For ρ > 0 the Z-dot term vanishes iff every ⟨ξ_t, X⟩ = 0, the lower bound is attained iff "
               "so, the upper iff X = Σ_t ⟨ξ_t, X⟩ ξ_t. Witness (`TransposeBounds.sandwich_witness`): a configuration "
               "in ℝ⁴ with the hypotheses' shape at ρ = 4 (ξ = X = e1, dir = e0, H = 2 e2) attaining the upper end, "
               "the Z-dot term's square norm ρ times the CLT term's. That VardimReal's limit row map has this form is "
               "`transpose_sandwich_limit`; that the witness is the limit of the loss |W y|² / 2 is P39's reading, "
               "not formalised."),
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
             "(moment-free, all classes growing; docs/findings_log.md 2026-11-10); task 123 is the engine route"),
    statement=("The ordered sandwich for the limit row map of VardimReal.Spec.stage (P39, Q1), whose class "
               "averages are the width limit of VardimReal.execute (reaching no engine graph: used_by). Guard: a "
               "pseudo-Lipschitz moment-free program, positive class ratios, and a transposed use k of a matrix none "
               "of whose forward uses before k follows a transposed one. Then k's limit row has transpose_sandwich's form at r = fan_out / fan_in, "
               "so r E X² ≤ E Z² ≤ r (1 + r) E X²; at finite width (n_c(m) / m → ρ_c) the executed output and input "
               "class averages converge in probability to E Z² and E X² and leave the band [r, r (1 + r)] times the "
               "input average, widened additively by any ε > 0 (so nothing relative where E X² is small against ε), "
               "with probability → 0. Witnesses "
               "(TransposeBounds.sandwich_limit_witness, sandwich_limit_reuse_witness, "
               "sandwich_limit_ordered_witness): r E X² < E Z² at k = 1 (r = 1/√2), at k = 2 after two forward uses "
               "of a square A, one on a non-constant input (ordering vacuous in both), and at k = 3 on a square A "
               "used F, T, T, T with X_3 = tanh(1 + Z_0) + Z_2, where the ordering hypothesis's antecedent holds at "
               "(i, j) = (1, 2). Not covered: "
               "moment feedback (RMSNorm, LayerNorm inside the program), a forward reuse after a transposed one "
               "(transpose_unordered), ratios growing with width, trained matrices."),
    terms=(),
    evaluator=_sandwich,
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ},
  VardimReal.PLProgram S T L p → (∀ c, 0 < ρ c) →
  ∀ {k : ℕ} (hd_program_index : k < T), ∀ (hd_transposed_use : S.tr k = true),
  (∀ i j, i < j → j < k → S.mat i = S.mat k → S.mat j = S.mat k → S.tr i = true → S.tr j = true) →
  (∃ (d : ℕ) (ξ dir : Fin d → Lp ℝ 2 (TransposeBounds.hatLaw S ρ T)) (Z H X : Lp ℝ 2 (TransposeBounds.hatLaw S ρ T)),
    Z =ᵐ[TransposeBounds.hatLaw S ρ T] (fun ω => S.realRow ρ T (S.outputClass k) ω ⟨k, hd_program_index⟩) ∧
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
    S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hd_program_index⟩ ^ 2) =
      S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) +
        S.hatScale ρ k ^ 2 * ∑ t, inner ℝ (ξ t) X ^ 2 ∧
    S.hatScale ρ k * S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2) ≤
      S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hd_program_index⟩ ^ 2) ∧
    S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hd_program_index⟩ ^ 2) ≤
      S.hatScale ρ k * (1 + S.hatScale ρ k) *
        S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2)) ∧
  ∀ [Fintype C] (n : ℕ → C → ℕ), (∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) →
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
        fun u => u ⟨k, hd_program_index⟩ ^ 2)
      (S.realLimit ρ (S.outputClass k) (fun u => u ⟨k, hd_program_index⟩ ^ 2)) ∧
    Programs.CvP (fun m => VardimReal.law S (n m))
      (fun m W => VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
        fun u : Fin T → ℝ => S.rowInput u k ^ 2)
      (S.realLimit ρ (S.inputClass k) (fun u : Fin T → ℝ => S.rowInput u k ^ 2)) ∧
    ∀ (ε : ℝ) (hd_positive_tolerance : ε > 0), Tendsto (fun m => VardimReal.law S (n m) {W |
      VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
          (fun u => u ⟨k, hd_program_index⟩ ^ 2) <
        S.hatScale ρ k * VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
          (fun u : Fin T → ℝ => S.rowInput u k ^ 2) - ε ∨
      S.hatScale ρ k * (1 + S.hatScale ρ k) *
          VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.inputClass k)
            (fun u : Fin T → ℝ => S.rowInput u k ^ 2) + ε <
        VardimReal.empiricalAverage S (n m) (VardimReal.execute S (n m) W T) (S.outputClass k)
          (fun u => u ⟨k, hd_program_index⟩ ^ 2)}) atTop (𝓝 0)
""",
)

TRANSPOSE_EVENT_CORE = Claim(
    name="transpose_event_core",
    used_by=("read by no rule: the deterministic step of P51's depth-uniform init sandwich, an abstract inequality "
             "whose normalisation and events are not tied to VardimReal.execute"),
    statement=("The deterministic core of P51 (refereed, unverified until formalised), Theorem 1A, "
               "x = t / d: T a matrix, S the span of "
               "its forward inputs, y = Tᵀ δ, on Lemma 3's events for the forward table (‖T s‖ ≤ (√ρ + 2 √x) ‖s‖ on "
               "S) and the fresh transpose table Ξ (P_S^⊥ Ξ keeps (1 - q) ‖c‖² up to (4 √x + 4x) ‖c‖², 0 ≤ q ≤ x; "
               "P51's q is dim S / d, here a free real), with Lemma 2's representation y = p + P_S^⊥ Ξ c, p ∈ S, "
               "‖c‖ = ‖δ‖: (1 - ε) ρ Q ≤ R ≤ (1 + ρ + ε) ρ Q (R = ‖y‖² / d, ρ Q = ‖δ‖² / d) once "
               "x ≤ ε² / (64 (1 + ρ)), 0 < ε ≤ 1 (condition (1.3) with constant 64; P51 has 1024). "
               "Its last step, the band arithmetic (the second part: P = ‖p‖² ≤ (ρ + 4 √ρ √x + 4x) Δ and V = "
               "‖P_S^⊥ Ξ c‖² within (4 √x + 4x) Δ of (1 - q) Δ, with 0 ≤ q ≤ x and P, Δ ≥ 0, put P + V in the band "
               "times Δ), and condition (1.3) "
               "(the third) are steps of transpose_event_program; the split (the first part) is not: the program "
               "theorem proves its own on the executed program. This core is not tied to VardimReal.execute. Witness "
               "(TransposeBounds.event_core_witness): the hypotheses are jointly satisfiable with p and P_S^⊥ Ξ c "
               "nonzero (ℝ²)."),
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
  (∀ (ρ x q Δ P V : ℝ), 0 ≤ q → q ≤ x → 0 ≤ Δ → 0 ≤ P →
    P ≤ (ρ + 4 * Real.sqrt ρ * Real.sqrt x + 4 * x) * Δ → |V - (1 - q) * Δ| ≤ (4 * Real.sqrt x + 4 * x) * Δ →
    (1 - (5 * x + 4 * Real.sqrt x)) * Δ ≤ P + V ∧ P + V ≤ (1 + ρ + (4 * (1 + Real.sqrt ρ) * Real.sqrt x + 8 * x)) * Δ) ∧
  ∀ (ρ x ε : ℝ), 0 ≤ ρ → 0 ≤ x → 0 < ε → ε ≤ 1 → x ≤ ε ^ 2 / (64 * (1 + ρ)) →
    5 * x + 4 * Real.sqrt x ≤ ε ∧ 4 * (1 + Real.sqrt ρ) * Real.sqrt x + 8 * x ≤ ε
""",
)

TRANSPOSE_EVENT_PROGRAM = Claim(
    name="transpose_event_program",
    used_by=("read by no rule: research toward task 129's sum lemma (P51 Theorem 1B), which would discharge "
             "RANDOM_BACKWARD_INDEPENDENCE where transposed vectors are summed (every stored parameter gradient)"),
    statement=("P51 Theorem 1A on the executed program (GenX; Lean `TransposeBounds.event_program`): matrix-vector "
               "uses Ops.linear / Ops.linearT of iid Gaussian sources (N x N), every input a measurable function of "
               "earlier outputs and of fixed data (norms, empirical moments, gates and the loss gradient allowed). "
               "Certified source w: the top-left m_w x d_w block (m_w, d_w <= N; `linearT_topBlk`: Ops.linearT on "
               "it is √(N/d) times topV d of the padded square op), forward inputs supported on the first d_w "
               "coordinates, transposed inputs on the first m_w, every forward use before every transposed use "
               "within all K instructions (`Ordered`: one pass at most; the next step's forward use of W0 + dW, a "
               "tied embedding or checkpointing breaks it), at most `cap` matrix-vector uses in each direction (each "
               "batch row and position is one). If u >= cap, |Wc| 4 9^cap e^-u <= delta and u / d_w <= eps^2 / (64 "
               "(1 + m_w / d_w)) for every certified w (0 < eps <= 1), then with probability >= 1 - delta, "
               "simultaneously over every transposed use of every certified source: (1 - eps) rho_w Q "
               "<= R <= (1 + rho_w + eps) rho_w Q (R = |y|^2 / d, rho Q = |delta|^2 / d, rho_w = m_w / d_w). Width "
               "condition (Wc nonempty, d_w > 0, delta <= 1): some u meets the hypotheses iff d_w >= 64 (1 + rho_w) "
               "(cap ln 9 + ln(4 |Wc| / delta)) / eps^2 > 64 ln 9 (1 + rho_w) cap / eps^2 ~ 140.6 (1 + rho_w) cap "
               "/ eps^2: unsatisfiable at realistic widths and use counts (10^6 uses "
               "at eps = 0.1 need d_w >= 1.4 10^10 (1 + rho_w)). Not formalised: integrating over the data and "
               "randomness independent of the matrices (Fubini), and reading the engine's pass as such a program. "
               "Proof: transpose_event_core's band arithmetic and condition (1.3), not its split. Witness "
               "(`TransposeBounds.event_program_witness`): all hypotheses discharged for two matrices (matrix 1 "
               "uncertified, transposed before forward), certified source 0 the top-left m x 2^19 block of a 2^20 "
               "square for every m <= 2^19 (at m = 2^19 the band allows R up to 2.1 rho Q; that k = 4 attains about "
               "2 rho Q is a Marchenko-Pastur heuristic), two forward then two transposed uses among K = 6, moment "
               "feedback in the inputs, cap = 2, u = 20, eps = 1/10, delta = 10^-6."),
    terms=(),
    lean_identity="""
(∀ {m d N : ℕ} (W : Fin N → Fin N → ℝ) (δ : Fin m → ℝ),
  Ops.linearT (1 / Real.sqrt d) (TransposeBounds.topBlk m d W) δ =
    Real.sqrt (N / d) • TransposeBounds.topV d (Ops.linearT (1 / Real.sqrt N) W (TransposeBounds.padV N δ))) ∧
∀ {M N K : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : Programs.GenX.InMap), ∀ (hr_measurable : Programs.GenX.Meas X),
  ∀ (Wc : Finset (Fin M)) (m d : Fin M → ℕ), ∀ (hd_submatrix_dimensions : ∀ w ∈ Wc, m w ≤ N ∧ d w ≤ N),
  (∀ w ∈ Wc, TransposeBounds.Ordered mat tr w K) →
  (∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = false →
    ∀ i : Fin N, d w ≤ (i : ℕ) → Programs.GenX.xin X G t i = 0) →
  (∀ w ∈ Wc, ∀ G : Fin N → Fin K → ℝ, ∀ t < K, mat t = w → tr t = true →
    ∀ i : Fin N, m w ≤ (i : ℕ) → Programs.GenX.xin X G t i = 0) →
  ∀ (cap : ℕ), (∀ w ∈ Wc, (univ.filter fun t : Fin K => mat t = w ∧ tr t = false).card ≤ cap ∧
    (univ.filter fun t : Fin K => mat t = w ∧ tr t = true).card ≤ cap) →
  ∀ {u ε δ : ℝ}, (cap : ℝ) ≤ u → 0 < ε → ε ≤ 1 →
  (Wc.card : ℝ) * (4 * 9 ^ cap) * Real.exp (-u) ≤ δ →
  (∀ w ∈ Wc, u / d w ≤ ε ^ 2 / (64 * (1 + m w / d w))) →
  Programs.matsLaw M N {W | ∃ w ∈ Wc, ∃ k < K, mat k = w ∧ tr k = true ∧
    ¬ ((1 - ε) * ((∑ i, TransposeBounds.topV (m w) (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X N K W) k) i ^ 2) /
          d w)
        ≤ (∑ j, Ops.linearT (1 / Real.sqrt (d w)) (TransposeBounds.topBlk (m w) (d w) (Programs.blk W w))
            (TransposeBounds.topV (m w) (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X N K W) k)) j ^ 2) / d w ∧
      (∑ j, Ops.linearT (1 / Real.sqrt (d w)) (TransposeBounds.topBlk (m w) (d w) (Programs.blk W w))
            (TransposeBounds.topV (m w) (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X N K W) k)) j ^ 2) / d w
        ≤ (1 + m w / d w + ε) *
          ((∑ i, TransposeBounds.topV (m w) (Programs.GenX.xin X (Programs.GenX.gvarsT mat tr X N K W) k) i ^ 2) /
            d w))}
    ≤ ENNReal.ofReal δ
""",

)

TRANSPOSE_UNORDERED = Claim(
    name="transpose_unordered",
    used_by="read by no rule, evidence for no assumption (the triangle inequality)",
    statement=("A use of a matrix in any order of its uses (P39, no ordering): ξ_t, dir_t orthonormal (the opposite "
               "orientation's Gaussians and directions), X the use's input, H with ‖H‖² = q ‖X‖² (its Gaussian part; "
               "q = 1 forward, fan_out / fan_in transposed; h = the use's input over output size: fan_in / fan_out "
               "forward, fan_out / fan_in transposed), with no orthogonality between H and the directions. Then "
               "Z = H + √(q h) Σ_t ⟨ξ_t, X⟩ dir_t has q (1 - √h)_+² ‖X‖² ≤ ‖Z‖² ≤ q (1 + √h)² ‖X‖²: the triangle "
               "inequality with Bessel's bound on the correction, nothing more. Witness "
               "(`TransposeBounds.unordered_witness`): a configuration in ℝ⁴ with the hypotheses' shape (q = h = 1, "
               "ξ = e2, dir = e1, X = (1 - c) e0 + e2, H = (1 - c) e1 + e3) with ‖Z‖² / ‖X‖² = "
               "((2 - c)² + 1) / ((1 - c)² + 1): 1/2 at c = 2, below the ordered lower end; 5/2 at c = 0, above the "
               "ordered upper end. Not formalised (P39's unverified answer): the limit row map's form, that the witness is the "
               "limit of a square W used transposed, forward, then transposed on h - c, and that both bounds are "
               "approached as programs lengthen."),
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
    used_by=("the algebraic core of the norm's `bounded radial share beyond the sample` (that the width limit "
             "supplies its orthogonalities is not formalised); read by no rule"),
    statement=("The radial share of a norm's output gradient (P39, Q3), share_y(z) = ⟨z, y⟩² / (‖z‖² ‖y‖²) "
               "(`TransposeBounds.share`, x/0 = 0), y the norm's output, z = Σ_j (H_j + D_j) the gradient at y "
               "summed over its consuming matrices j in the order of their first transposed use, H_j the Gaussian "
               "part of consumer j's transposed use, D_j its Z-dot term. (1) Step: a ⟂ y, x, d and ‖d‖² ≤ ρ ‖a‖², "
               "ρ > 0, give share_y(x + d + a) ≤ (ρ + share_y(x)) / (1 + ρ). (2) Product: if each ρ_j > 0, H_j is orthogonal "
               "to y, to D_j and to the earlier consumers' sum, and ‖D_j‖² ≤ ρ_j ‖H_j‖² (the ordered sandwich), "
               "then share ≤ 1 - Π_j (1 + ρ_j)^-1, so the norm's backward keeps at least Π_j (1 + ρ_j)^-1 of its "
               "bound (`rms_norm_backward`: one square consumer, 1/2). (3) Separated: H ⟂ y, D with ‖D‖² ≤ R ‖H‖² "
               "gives share ≤ R / (1 + R), the sum bound (R = Σ_j ρ_j for the summed consumers), which needs every "
               "consumer's forward directions and y independent of every consumer's transpose Gaussians. Witnesses: "
               "`TransposeBounds.radial_witness`, a configuration in ℝ⁴ with (2)'s hypotheses at ρ ≡ 1 (two "
               "consumers), attains 3/4 = 1 - 1/4 > 2/3 = R / (1 + R), so (2)'s hypotheses alone do not give the sum "
               "bound (P39 reads it as two square consumers; not formalised); `TransposeBounds.separated_witness`, a "
               "configuration with (3)'s hypotheses (H = e1, D = y = e0), attains R / (1 + R) at R = 1. "
               "Not formalised: that the limit row map supplies these orthogonalities. Hypotheses of the limit "
               "reading (P39): a finite Gaussian-init Tensor Program of fixed length, a fixed consumer set at fixed "
               "aspect ratios, width limit; the executed cos^2(g, y) converges to the limit share only for positive "
               "limit energies E G^2 E Y^2 > 0 (the cosine's quotient). A consumer's backward built from its own "
               "output can make the share Theta(1) (measured), but need not: a cubic loss on W y has the backward h^2, "
               "built from its forward output, yet every relevant covariance E[xi X] is E[xi^3] = 0, so the share "
               "stays O(1/n) (hand bound 15 n^2 / ((n + 2) (n + 4) (n - 3)), measured at n = 512; "
               "tests/test_transpose_bounds.py)."),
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


def per_token_u(tokens, delta) -> float:
    """Round ln(3Q / delta) up so 3Q exp(-u) <= delta, including for a rational delta."""
    ratio = 3 * Fraction(tokens) / Fraction(delta)
    return certified.directed(lambda a: a.ln(ratio), up=True)


def band_eps(u: float, n_in: int, n_out: int, *, family: bool) -> float:
    """Each deviation is offset + sqrt(square). Check all three against the exact float that leaves the engine."""
    t = Fraction(u)
    m = n_in if family else n_in - 1
    deviations = ((Fraction(1, n_in), 4 * m * t / n_in ** 2),
                  ((m - n_in + 2 * t) / n_in, 4 * m * t / n_in ** 2),
                  (2 * t / n_out, 4 * t / n_out))
    return max(certified.upper_radical(offset, square) for offset, square in deviations)


def _per_token_eps(_, n_in, n_out, tokens, delta):
    return band_eps(per_token_u(tokens, delta), n_in, n_out, family=False)


_PER_TOKEN_SET = """{p | ∃ q, ¬ ((1 - EPS) * N_IN * ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2
      ≤ ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2 ∧
    ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2
      ≤ (1 + EPS + (1 + EPS) * (n_out / N_IN)) * N_IN * ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2)}"""

_PER_TOKEN_BAND = """(∀ {n_out n_in Q : ℕ} {Θ : Type} [MeasurableSpace Θ]
  (ν : Measure Θ) [hd_probability_space : IsProbabilityMeasure ν]
  (h : Fin Q → Θ → Fin n_in → ℝ), ∀ (hr_measurable : ∀ q, Measurable (h q)),
  ∀ (F : Fin Q → (Fin n_out → ℝ) → Θ → Fin n_out → ℝ),
  ∀ (hr_measurable : ∀ q, Measurable (Function.uncurry (F q))), ∀ {u ε : ℝ}, ∀ (hf_token_tail_parameter : 0 ≤ u),
  (1 - ε) * n_in ≤ ((n_in : ℝ) - 1) - 2 * √(((n_in : ℝ) - 1) * u) →
  ((n_in : ℝ) - 1) + 2 * √(((n_in : ℝ) - 1) * u) + 2 * u ≤ (1 + ε) * n_in →
  (n_out : ℝ) + 2 * √(n_out * u) + 2 * u ≤ (1 + ε) * n_out →
  ((Limits.weightLaw n_out n_in).prod ν) """ + _PER_TOKEN_SET.replace("EPS", "ε").replace("N_IN", "n_in") + """
    ≤ ENNReal.ofReal (3 * Q * Real.exp (-u)))"""

PER_TOKEN_STEP0_BACKWARD = Claim(
    name="per_token_step0_backward",
    used_by=("backward_scale._per_token: a Gaussian source used once whose downstream `separable.separable` finds "
             "token-separable reads at the CLT exponent at init per token, eps = `evaluate` at the base build's n_in, "
             "n_out, per-step Q and delta, bounded from the base build up while ln(3Q / delta) / fan does not grow "
             "along any family axis (refused at eps >= 1), band(1, aspect) in the width limit, "
             "PRODUCT_SCALE_COEFFICIENT"),
    statement=("The per-token step-0 backward band of a Gaussian weight used once (Lean "
               "`TransposeBounds.per_token_band`): W0 an n_out x n_in table of iid N(0, 1) entries "
               "(`Limits.weightLaw`), theta of any probability law independent of W0 (a product measure), Q tokens "
               "with inputs h_q(theta) and backward signals g_q = F_q(W0 h_q(theta), theta), h_q and F_q jointly "
               "measurable (h_q = 0 allowed): downstream sees W0 only through z_q = W0 h_q. With rho = n_out / n_in "
               "and R_q = |W0^T g_q|^2 / (n_in |g_q|^2), stated multiplied by n_in |g_q|^2 (g_q = 0 needs no "
               "convention): if (1 - eps) n_in <= (n_in - 1) - 2 sqrt((n_in - 1) u), (n_in - 1) + 2 sqrt((n_in - 1) u) "
               "+ 2u <= (1 + eps) n_in and n_out + 2 sqrt(n_out u) + 2u <= (1 + eps) n_out (u >= 0), then outside "
               "probability 3 Q e^-u every token has 1 - eps <= R_q <= 1 + eps + (1 + eps) rho, whatever Q against "
               "n_in. Release reading (`TransposeBounds.per_token_release`): n_in = 4096, Q = 2^18, any n_out >= 4096 "
               "(rho = 1; rho ~ 8/3 at n_out = 10923): eps = 0.177 (u = 27.4) at failure <= 10^-6, i.e. 0.823 <= R_q "
               "<= 1.177 (1 + rho) for all tokens at once. The smallest eps the bound certifies there (u = ln(3 Q / "
               "10^-6), `evaluate`) is 0.17693 at n_out = 4096 (set by the chi^2_{n_out} upper deviation) and 0.17666 "
               "at n_out = 10923 (set by the chi^2_{n_in - 1} upper deviation). Witness "
               "(`TransposeBounds.per_token_witness`): every hypothesis discharged at n_out = 10923, n_in = 4096, Q = "
               "2^18 inputs h_q(theta) = (1 + q / 4096 + theta^2) e_{q mod 4096} spanning R^4096 and reading the theta "
               "~ N(0, 1) that g_q = (z_i^3 + q theta)_i also reads (nonconstant in z and theta), failure <= 10^-6 < "
               "1. Not formalised: that the engine's traced graph meets the hypotheses (a Gaussian source used once, "
               "every h_q independent of it, decided by `backward_scale._per_token`; a token-separable downstream, "
               "decided in the verified core, `Core/Separable.lean`, from the primitives' index maps; each loss term "
               "a function of its own token's boundary entry, premised from the declared per-entry laws "
               "`objectives.LAWS`, a supplied cotangent law refused); that the family eps from the base build "
               "(`backward_scale._family_eps`) bounds `evaluate` at every larger build while ln(3Q / delta) / n is "
               "nonincreasing and n_in does not shrink (a hand argument, tested numerically); and floating-point "
               "rounding."),
    terms=(),
    constants=(("eps", Fraction(177, 1000)), ("delta", Fraction(1, 1000000))),
    evaluator=_per_token_eps,
    facts={"any_token_count": _PER_TOKEN_BAND},
    bounds=Bounds.EXACT,
    lean_identity="\n" + _PER_TOKEN_BAND + """ ∧
∀ {n_out : ℕ}, 4096 ≤ n_out → ∀ {Θ : Type} [MeasurableSpace Θ]
  (ν : Measure Θ) [hd_probability_space : IsProbabilityMeasure ν]
  (h : Fin (2 ^ 18) → Θ → Fin 4096 → ℝ), ∀ (hr_measurable : ∀ q, Measurable (h q)),
  ∀ (F : Fin (2 ^ 18) → (Fin n_out → ℝ) → Θ → Fin n_out → ℝ),
  ∀ (hr_measurable : ∀ q, Measurable (Function.uncurry (F q))),
  ((Limits.weightLaw n_out 4096).prod ν) """ +
    _PER_TOKEN_SET.replace("EPS", "{k_eps}").replace("N_IN", "((4096 : ℕ) : ℝ)") + """
    ≤ ENNReal.ofReal {k_delta}
""",
)

_LINEAR_T = "Ops.linearT 1 (fun i l => W i l ω) g j"

FRESH_BACKWARD_READ = Claim(
    name="fresh_backward_read",
    used_by=("evidence that assumptions.RANDOM_BACKWARD_INDEPENDENCE is not needed at a fresh read (the cotangent "
             "built from no draw sharing W); read by no rule: no use of llama-dense or the derivation grid's graphs is "
             "fresh (a cross-entropy or mse seed reads the logits, which every drawn matrix reaching the loss feeds)"),
    statement=("A fresh transposed read has the CLT second moment exactly (P509, Lean `RandomBackward.fresh_energy`): "
               "W an m x n init draw whose entries are centred, of second moment s^2 and pairwise independent within "
               "each column (`RandomBackward.EntryLaw`, implied by an iid declaration: `iid_law`), g the incoming "
               "cotangent with L^2 entries. A `RandomBackward.Binding` ties draw ids to independent source "
               "sigma-algebras (`AbsInt.Sources`): W's columns read source w, g reads the sources `atoms`, w in "
               "`draws` declares W's law. If the core's `Premises.fresh w draws atoms grown` holds (w is a declared "
               "draw outside g's sources, and grown = false, a flag the binding does not tie to the model) then "
               "E (k W^T g)_j^2 = k^2 s^2 sum_i E g_i^2 for every column j. The column's independence of g is not a "
               "separate hypothesis: it follows from the sources' independence and g's declared support. "
               "`RandomBackward.fresh_row` feeds it to the rule model's "
               "init backward hypothesis (`bwdHyp_linearInit_of_claim`) in place of its independence hypothesis. Not "
               "formalised: a reverse support analysis computing `atoms` from the graph; the binding is trusted, as "
               "`AbsInt.Facts`' sources. The CLT exponent's lower side needs E g_i^2 bounded below, which this does "
               "not give. Witness (`RandomBackward.fresh_witness`): W an m x n table of iid N(0, 1) entries (source 0), g "
               "iid N(0, 1) entries of source 1, `fresh 0 [0] [1] false`, the binding inhabited, each column's "
               "second moment m."),
    terms=(),
    lean_identity=PROBABILITY + """ {m n : ℕ} {W : Fin m → Fin n → Ω → ℝ} {s : ℝ} {g : Ω → Fin m → ℝ}
  {w : ℕ} {draws atoms : List ℕ} {grown : Bool},
  RandomBackward.Binding w draws atoms W s g → Core.Premises.fresh w draws atoms grown = true →
  ∀ (hr_memlp_two : ∀ i, MemLp (fun ω => g ω i) 2 volume) (k : ℝ) (j : Fin n),
  ∫ ω, (Ops.linearT k (fun i a => W i a ω) (g ω) j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, ∫ ω, (g ω i) ^ 2)
""",
)

FRESH_BACKWARD_CONCENTRATION = Claim(
    name="fresh_backward_concentration",
    used_by="the whole-vector reading of FRESH_BACKWARD_READ; read by no rule",
    statement=("A fixed cotangent g read through a standardized fresh matrix concentrates (P509, Lean "
               "`RandomBackward.fresh_vector`, `fresh_tail`): W m x n with independent columns, independent entries "
               "within each, mean 0, second moment 1, fourth moment kappa. With T = |g|^2 the energy deviation "
               "V = |W^T g|^2 - n T has E V^2 = n (2 T^2 + (kappa - 3) sum_i g_i^4), so for T > 0, n > 0, eta > 0, "
               "P(|V| >= eta n T) <= (2 + (kappa - 3) sum_i g_i^4 / T^2) / (n eta^2) <= max(2, kappa - 1) / "
               "(n eta^2) (Chebyshev; the last step on paper): 1/32 at n = 1024, eta = 1/4 and uniform entries. For "
               "a cotangent from independent side draws, condition on them (on paper). Witness: on paper, iid "
               "Rademacher or uniform entries."),
    terms=(),
    lean_identity=PROBABILITY + f""" {{m n : ℕ}} (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → ℝ) (κ : ℝ),
  ProbabilityTheory.iIndepFun (fun j ω i => W i j ω) volume →
  (∀ j, ProbabilityTheory.iIndepFun (fun i => W i j) volume) →
  ∀ (hr_memlp_four : ∀ i j, MemLp (W i j) 4 volume), (∀ i j, ∫ ω, W i j ω = 0) →
  (∀ i j, ∫ ω, W i j ω ^ 2 = 1) → (∀ i j, ∫ ω, W i j ω ^ 4 = κ) →
  ∫ ω, (∑ j, (({_LINEAR_T}) ^ 2 - ∑ i, g i ^ 2)) ^ 2 =
      (n : ℝ) * (2 * (∑ i, g i ^ 2) ^ 2 + (κ - 3) * ∑ i, g i ^ 4) ∧
  (0 < ∑ i, g i ^ 2 → 0 < n → ∀ η : ℝ, 0 < η →
    (volume : Measure Ω).real {{ω | η * (n * ∑ i, g i ^ 2) ≤ |∑ j, ({_LINEAR_T}) ^ 2 - n * ∑ i, g i ^ 2|}} ≤
      (2 + (κ - 3) * (∑ i, g i ^ 4) / (∑ i, g i ^ 2) ^ 2) / (n * η ^ 2))
""",
)

TRANSPOSE_REUSE_EXCESS = Claim(
    name="transpose_reuse_excess",
    used_by=("evidence against reading assumptions.RANDOM_BACKWARD_INDEPENDENCE at a reused draw whatever the aspect "
             "(a fan ratio growing with width); read by no rule"),
    statement=("A read whose vector reuses its draw need not have the fresh second moment (P509, Lean "
               "`RandomBackward.reuse_excess`), shown for one pattern: W p x m with iid entries, mean 0, second moment s^2, fourth moment "
               "mu4, g = k W^T dy built from the same draw and read again by k W g. Its energy is the fresh "
               "prediction (p outputs, each k^2 s^2 sum_j E g_j^2) plus k^4 m ((m - 2) s^4 + mu4) |dy|^2, at least "
               "k^4 m (m - 1) s^4 |dy|^2, positive for m >= 2, s != 0, dy != 0: the ratio 1 + (m - 2 + mu4 / s^4) / p, "
               "unbounded in the aspect m / p. "
               "Witness (`RandomBackward.reuse_rademacher`): iid Rademacher entries on the product space, dy = e0, "
               "k = 1: energy m (m + p - 1) against the fresh p m."),
    terms=(),
    lean_identity=PROBABILITY + """ {m : ℕ} (p : ℕ) (k s μ4 : ℝ) (W : Fin p → Fin m → Ω → ℝ) (dy : Fin p → ℝ),
  ∀ (hr_memlp_four : ∀ i j, MemLp (W i j) 4 volume),
  ProbabilityTheory.iIndepFun (fun q : Fin p × Fin m => W q.1 q.2) volume →
  (∀ i j, ∫ ω, W i j ω = 0) → (∀ i j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) → (∀ i j, ∫ ω, (W i j ω) ^ 4 = μ4) → 0 < p →
  ∑ i, ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (Ops.linearT k (fun i' j => W i' j ω) dy) i) ^ 2 =
      p * (k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (Ops.linearT k (fun i' j => W i' j ω) dy j) ^ 2)) +
        k ^ 4 * (m * ((m - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2) ∧
    k ^ 4 * (m * (m - 1) * s ^ 4 * ∑ i, dy i ^ 2) ≤ k ^ 4 * (m * ((m - 2) * s ^ 4 + μ4) * ∑ i, dy i ^ 2)
""",
)

CLAIMS = (TRANSPOSE_SANDWICH, TRANSPOSE_SANDWICH_LIMIT, TRANSPOSE_EVENT_CORE, TRANSPOSE_EVENT_PROGRAM,
          TRANSPOSE_UNORDERED, RADIAL_SHARE_BOUND, PER_TOKEN_STEP0_BACKWARD, FRESH_BACKWARD_READ,
          FRESH_BACKWARD_CONCENTRATION, TRANSPOSE_REUSE_EXCESS)

__all__ = claim_exports(globals())
