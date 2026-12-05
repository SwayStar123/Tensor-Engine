"""TP3's Z with computed moments at variable dimensions: local feedback and initial vectors."""
from .core import Claim, claim_exports

AREA = "VardimZdot"
LEAN_IMPORTS = (
    "TensorEngine.Proofs.Programs.BPLikePlus.YangDerivative",
    "TensorEngine.Proofs.VardimEpsFree.Projection",
    "TensorEngine.Proofs.Programs.BPLikePlus.ClassCovariance",
)
LEAN_OPENS = ("MeasureTheory", "ProbabilityTheory")
EXTRA_THEOREMS = ()

LOCAL_FEEDBACK_ZDOT_IDENTIFICATION = Claim(
    name="local_feedback_zdot_identification",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's ZVarDim recursion ([A:321], [A:338], [A:346]) for the frozen limit of "
        "local_feedback_master_real_ratios, including ε-free norms: input and moment maps, including the terminal "
        "moment, jointly pseudo-Lipschitz on a box of positive radius around the limiting scalars, at positive "
        "real ratios. The hat covariance is the orientation-adjusted input second moment, the hats are "
        "independent across matrix/orientation classes, each scalar limit is its recursive expectation, and the "
        "aspect-ratio-scaled normal equations determine Ż almost surely, also for singular Grams. When the "
        "frozen input maps through an instruction are differentiable, Ż is the expected-partial sum of [A:338]. "
        "The normal equations are stated for both orientations; TP3's adjunction footnote [P:1424] states them "
        "for forward W only, so the transposed case is an extension."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] (S : VardimReal.Spec C) (ρ : C → ℝ) {T : ℕ} {r L : ℝ} {p : ℕ},
  VardimReal.LocalFeedbackPLProgram S T (S.alpha ρ) r L p →
  VardimReal.JointPLOnMomentBox (S.ψ T) (S.alpha ρ) r L p → (∀ c, 0 < ρ c) →
  let F := S.freeze (S.alpha ρ)
  let ν := S.feedbackHats ρ T
  let X := S.feedbackInput ρ (T := T)
  let D := S.feedbackDot ρ (T := T)
  ((F.stage ρ T).hatCov T).PosSemidef ∧
  (∀ i j : Fin T, (F.stage ρ T).hatCov T i j = if S.sameClass i j then
    S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
  iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
    fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν ∧
  (∀ b (hb : b ≤ T), S.alpha ρ b = ∫ h, S.ψ b (fun j => S.alpha ρ j)
    (fun i => S.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂ν) ∧
  (∀ k : Fin T,
    (∀ h, S.feedbackRow ρ T (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
      (F.stage ρ k).coefVec F ρ k i * X (Fin.castLE k.isLt.le i) h else 0) ∧
    (∀ i : Fin k, S.reverse k i →
      (∫ h, X (Fin.castLE k.isLt.le i) h * D k h ∂ν) =
        (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) ∧
    ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
      (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0) →
      (∀ i : Fin k, S.reverse k i →
        (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) → Y =ᵐ[ν] D k) ∧
  ∀ k : Fin T, (∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) →
    D k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k (S.feedbackUnwinding ρ k) j * X (Fin.castLE k.isLt.le j) h else 0
""",
)

CLASS_ZDOT_IDENTIFICATION = Claim(
    name="class_zdot_identification",
    used_by="No rule consumes this claim",
    statement=(
        "TP3's ZVarDim recursion ([A:321]) with Gaussian initial vectors per class (setup [A:311], ZInit [N:111]) "
        "for jointly pseudo-Lipschitz input and moment maps at positive real ratios, rank-free. Each initial "
        "vector has zero correction; the initial block of each class has law N(mean, cov), independent across "
        "classes and of every program hat (ZHat [N:124]), including singular covariances. Program corrections "
        "regress only on opposite-use program inputs, which apply the user's maps to the decoded row. The "
        "program's hats, scalars and corrections satisfy cdc_plus_zdot_identification's equations (normal "
        "equations in both orientations; [P:1424] states forward W only, the transposed case is an extension); "
        "cdc_plus_initial_master_as gives convergence to this limit. Three conjuncts are definitional: decode = "
        "id on program coordinates, X k h = σ_k φ_k(decode …), and reverse k i → D ≤ i."
    ),
    terms=(),
    lean_identity="""
∀ {C : Type} [DecidableEq C] [Fintype C] {S : VardimReal.Spec C} {D T : ℕ}
  (E : VardimReal.ClassSeeds S D T) (ρ : C → ℝ) {L : ℝ} {p : ℕ},
  VardimReal.FeedbackPLProgram E.body T L p → E.body.MomentPL T → (∀ c, 0 < ρ c) →
  let α := E.encoded.alpha ρ
  let F := E.encoded.freeze α
  let ν := E.encoded.feedbackHats ρ T
  let X := E.encoded.feedbackInput ρ (T := T)
  let Z := E.encoded.feedbackRow ρ T
  (∀ c i, E.encoded.feedbackDot ρ (E.seed c i) = 0) ∧
  Measure.map (fun h c i => E.decode c (Z c h) (E.seed c i)) ν =
    Measure.pi (fun c => Programs.IV.ivRow (E.mean c) (E.cov c)) ∧
  IndepFun (fun h c i => E.decode c (Z c h) (E.seed c i)) (fun h (k : {k : Fin T // D ≤ k.val}) => h k.val) ν ∧
  (∀ (k : Fin T) (i : Fin k), S.reverse k i → D ≤ i.val) ∧
  (∀ (c : C) (k : Fin T), D ≤ k.val → ∀ h, E.decode c (Z c h) k = Z c h k) ∧
  (∀ k : Fin T, D ≤ k.val → ∀ h, X k h = S.σ k * S.φ k (fun b => α b)
    (fun j => E.decode (S.inputClass k) (Z (S.inputClass k) h) (Fin.castLE k.isLt.le j))) ∧
  ((F.stage ρ T).hatCov T).PosSemidef ∧
  (∀ i j : Fin T, (F.stage ρ T).hatCov T i j = if S.sameClass i j then
    S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
  iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
    fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν ∧
  (∀ b (hb : b ≤ T), α b = ∫ h, E.encoded.ψ b (fun j => α j)
    (fun i => Z (S.momentClass b) h (Fin.castLE hb i)) ∂ν) ∧
  ∀ k : Fin T,
    (∀ h, Z (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
      (F.stage ρ k).coefVec F ρ k i * X (Fin.castLE k.isLt.le i) h else 0) ∧
    (∀ i : Fin k, S.reverse k i →
      (∫ h, X (Fin.castLE k.isLt.le i) h * E.encoded.feedbackDot ρ k h ∂ν) =
        (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) ∧
    ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
      (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0) →
      (∀ i : Fin k, S.reverse k i →
        (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) →
      Y =ᵐ[ν] E.encoded.feedbackDot ρ k
""",
)

CLAIMS = (LOCAL_FEEDBACK_ZDOT_IDENTIFICATION, CLASS_ZDOT_IDENTIFICATION)

__all__ = claim_exports(globals())
