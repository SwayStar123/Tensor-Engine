import TensorEngine.Proofs.CLT.LayeredGram
import TensorEngine.Proofs.Programs.BPLikePlus.ClassExecution
import TensorEngine.Proofs.Programs.BPLikePlus.Yang

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.ClassSeeds

open Programs

variable {C : Type} [DecidableEq C] {S : Spec C} {D T : ℕ} (E : ClassSeeds S D T) (ρ : C → ℝ)

/-- The row coordinate of the i-th initial vector of class c. -/
abbrev seed (c : C) (i : Fin (E.dim c)) : Fin T := Fin.castLE E.prefix_le (E.slot ⟨c, i⟩)

omit [DecidableEq C] in
theorem seed_injective : Function.Injective fun x : (Σ c, Fin (E.dim c)) => E.seed x.1 x.2 :=
  fun _ _ h => E.slot.injective (Fin.castLE_injective E.prefix_le h)

omit [DecidableEq C] in
include E in
/-- A seed label is used by its own instruction only. -/
theorem mat_ne_seed (k : Fin T) (s : Fin D) (hk : k.val ≠ s.val) : S.mat k ≠ S.mat s := by
  intro h
  by_cases hkD : k.val < D
  · exact hk (congrArg Fin.val (E.distinct (a₁ := ⟨k, hkD⟩) h))
  · exact E.reserved k (Nat.le_of_not_gt hkD) s h

omit [DecidableEq C] in
include E in
/-- Every opposite use preceding an instruction is a program MatMul, never an initial vector. -/
theorem reverse_program (k : Fin T) (i : Fin k) (h : S.reverse k i) : D ≤ i.val := by
  by_contra hi
  exact mat_ne_seed E k ⟨i, Nat.lt_of_not_ge hi⟩ (Nat.ne_of_gt i.isLt) h.1.symm

omit [DecidableEq C] in
theorem outputClass_seed (c : C) (i : Fin (E.dim c)) : S.outputClass (E.seed c i) = c := by
  have ht : S.tr (E.slot ⟨c, i⟩) = false := E.forward _
  have hc : S.target (S.mat (E.slot ⟨c, i⟩)) = c := by
    rw [E.target_eq, Equiv.symm_apply_apply]
  simpa only [Spec.outputClass, Fin.val_castLE, ht, Bool.false_eq_true, ite_false] using hc

theorem decode_seed (c : C) (i : Fin (E.dim c)) (u : Fin T → ℝ) :
    E.decode c u (E.seed c i) = E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * u (E.seed c l) := by
  let read (s : Σ a : C, Fin (E.dim a)) : ℝ :=
    if s.1 = c then E.mean s.1 s.2 + ∑ l, CFC.sqrt (E.cov s.1) s.2 l * eg u (E.slot ⟨s.1, l⟩) else 0
  have hi : (E.seed c i).val < D := (E.slot ⟨c, i⟩).isLt
  have hs : E.slot.symm ⟨(E.seed c i).val, hi⟩ = ⟨c, i⟩ := E.slot.symm_apply_apply ⟨c, i⟩
  have he (l : Fin (E.dim c)) : eg u (E.slot ⟨c, l⟩) = u (E.seed c l) := dite_eq_left (E.seed c l).isLt
  calc
    E.decode c u (E.seed c i) = read (E.slot.symm ⟨(E.seed c i).val, hi⟩) := dite_eq_left hi
    _ = read ⟨c, i⟩ := congrArg read hs
    _ = _ := by
      change (if c = c then E.mean c i + ∑ l, CFC.sqrt (E.cov c) i l * eg u (E.slot ⟨c, l⟩) else 0) = _
      simp only [he, ite_true]

/-- Off the initial block, the decoded row is the executed row. -/
theorem decode_program (c : C) (k : Fin T) (hk : D ≤ k.val) (u : Fin T → ℝ) : E.decode c u k = u k :=
  dite_eq_right (Nat.not_lt.2 hk)

/-- Decoding commutes with restriction to the prefix read by a program instruction. -/
theorem decode_prefix (c : C) (k : Fin T) (hk : D ≤ k.val) (u : Fin T → ℝ) :
    E.decode c (fun t => u (Fin.castLE k.isLt.le t)) = fun t => E.decode c u (Fin.castLE k.isLt.le t) := by
  have he (s : Fin D) : eg (fun t => u (Fin.castLE k.isLt.le t)) s = eg u s := by
    simp [eg, s.isLt.trans_le hk, s.isLt.trans_le E.prefix_le]
  funext t
  simp only [decode, Fin.val_castLE, he]

/-- The affine read of each class's initial block from the standardized seed hats. -/
def seedRead (x : (Σ c, Fin (E.dim c)) → ℝ) (c : C) : Fin (E.dim c) → ℝ :=
  E.mean c + CFC.sqrt (E.cov c) *ᵥ fun l => x ⟨c, l⟩

omit [DecidableEq C] in
theorem measurable_seedRead : Measurable E.seedRead :=
  measurable_pi_iff.2 fun _ => (IV.measurable_mulVec_add _ _).comp (measurable_pi_iff.2 fun _ => measurable_pi_apply _)

variable {L : ℝ} {p : ℕ}

/-- ZInit [N:111]: no opposite use precedes a seed, so its correction vanishes. -/
theorem seed_dot (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) (c : C) (i : Fin (E.dim c)) :
    E.encoded.feedbackDot ρ (E.seed c i) = 0 := by
  funext h
  rw [feedback_dot_fit E.encoded ρ P hρ]
  refine Finset.sum_eq_zero fun j _ => ite_eq_right fun hj => ?_
  exact absurd (reverse_program E _ j hj) (Nat.not_le.2 (j.isLt.trans (E.slot ⟨c, i⟩).isLt))

theorem seed_row (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) (c : C) (i : Fin (E.dim c))
    (h : EuclideanSpace ℝ (Fin T)) : E.encoded.feedbackRow ρ T c h (E.seed c i) = h (E.seed c i) := by
  have hd := congrFun (E.seed_dot ρ P hρ c i) h
  unfold Spec.feedbackDot at hd
  rw [show E.encoded.outputClass (E.seed c i) = c from E.outputClass_seed c i] at hd
  exact sub_eq_zero.mp hd

theorem initial_read (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) :
    (fun h (c : C) (i : Fin (E.dim c)) => E.decode c (E.encoded.feedbackRow ρ T c h) (E.seed c i)) =
      E.seedRead ∘ fun h (x : Σ c, Fin (E.dim c)) => h (E.seed x.1 x.2) := by
  funext h c i
  simp only [Function.comp_apply, seedRead, decode_seed, seed_row E ρ P hρ, Pi.add_apply, Matrix.mulVec,
    dotProduct]

variable [Fintype C]

omit [DecidableEq C] in
theorem seedRead_law :
    MeasurePreserving E.seedRead (stdG (Σ c, Fin (E.dim c))) (Measure.pi fun c => IV.ivRow (E.mean c) (E.cov c)) := by
  have (c : C) : IsProbabilityMeasure (IV.ivRow (E.mean c) (E.cov c)) := by
    unfold IV.ivRow
    infer_instance
  -- Currying splits the standard Gaussian into independent class blocks.
  have hc : MeasurePreserving (MeasurableEquiv.piCurry (fun (c : C) (_ : Fin (E.dim c)) => ℝ))
      (stdG (Σ c, Fin (E.dim c))) (Measure.pi fun c => stdPi (E.dim c)) := by
    refine ⟨MeasurableEquiv.measurable _, ?_⟩
    simpa only [stdG, stdPi, Measure.infinitePi_eq_pi] using
      Measure.infinitePi_map_piCurry (fun (c : C) (_ : Fin (E.dim c)) => gaussianReal 0 1)
  have hrow (c : C) : MeasurePreserving (fun u => E.mean c + CFC.sqrt (E.cov c) *ᵥ u)
      (stdPi (E.dim c)) (IV.ivRow (E.mean c) (E.cov c)) :=
    ⟨IV.measurable_mulVec_add _ _, (IV.ivRow_eq _ _).symm⟩
  exact (measurePreserving_pi _ _ hrow).comp hc

/-- The seed hats are independent standard Gaussians, including for singular input covariances. -/
theorem seed_hats_law (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) :
    (E.encoded.feedbackHats ρ T).map (fun h (x : Σ c, Fin (E.dim c)) => h (E.seed x.1 x.2)) =
      stdG (Σ c, Fin (E.dim c)) := by
  classical
  let F := E.encoded.freeze (E.encoded.alpha ρ)
  have hpsd := F.stage_posSemidef ρ (P.freeze_pl _) hρ (le_refl T)
  -- Distinct fresh labels make the seed block of the hat covariance the identity.
  have hsub : ((F.stage ρ T).hatCov T).submatrix (fun x : (Σ c, Fin (E.dim c)) => E.seed x.1 x.2)
      (fun x : (Σ c, Fin (E.dim c)) => E.seed x.1 x.2) = 1 := by
    ext x y
    rw [Matrix.submatrix_apply, feedback_hat_cov E.encoded ρ P hρ, Matrix.one_apply]
    by_cases hxy : x = y
    · subst hxy
      have hscale : E.encoded.hatScale ρ (E.seed x.1 x.2) = 1 := by
        change ρ (S.inputClass _) / ρ (S.source (S.mat _)) = 1
        simp [Spec.inputClass, E.forward, (hρ _).ne']
      have hX (h : EuclideanSpace ℝ (Fin T)) : E.encoded.feedbackInput ρ (E.seed x.1 x.2) h = 1 := by
        simp [Spec.feedbackInput, encoded, body, (E.slot ⟨x.1, x.2⟩).isLt]
      rw [ite_eq_left ⟨rfl, rfl⟩, ite_eq_left rfl, hscale]
      simp [hX]
    · have hne : ¬ E.encoded.sameClass (E.seed x.1 x.2) (E.seed y.1 y.2) := fun h =>
        hxy (E.slot.injective (E.distinct h.1))
      rw [ite_eq_right hne, ite_eq_right hxy]
  have hmap := CLT.map_select_multivariateGaussian hpsd E.seed_injective
  rw [hsub, multivariateGaussian_zero_one, ← map_pi_eq_stdGaussian] at hmap
  calc
    _ = ((E.encoded.feedbackHats ρ T).map fun h => (WithLp.toLp 2 fun x : (Σ c, Fin (E.dim c)) =>
          h (E.seed x.1 x.2) : EuclideanSpace ℝ _)).map WithLp.ofLp := by
      rw [Measure.map_map (by fun_prop) (by fun_prop)]
      rfl
    _ = _ := by
      rw [hmap, Measure.map_map (by fun_prop) (by fun_prop)]
      exact Measure.map_id

/-- ZInit in the user's coordinates: Z^{𝔠∩𝒱} ~ N(mean_𝔠, cov_𝔠), independent over classes. -/
theorem initial_law (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) :
    (E.encoded.feedbackHats ρ T).map (fun h c i => E.decode c (E.encoded.feedbackRow ρ T c h) (E.seed c i)) =
      Measure.pi fun c => IV.ivRow (E.mean c) (E.cov c) := by
  rw [E.initial_read ρ P hρ, ← Measure.map_map E.measurable_seedRead (by fun_prop), E.seed_hats_law ρ P hρ]
  exact E.seedRead_law.map_eq

/-- ZHat [N:124]: the initial block is independent of every program hat. -/
theorem initial_indep (P : FeedbackPLProgram E.encoded T L p) (hρ : ∀ c, 0 < ρ c) :
    IndepFun (fun h c i => E.decode c (E.encoded.feedbackRow ρ T c h) (E.seed c i))
      (fun h (k : {k : Fin T // D ≤ k.val}) => h k.val) (E.encoded.feedbackHats ρ T) := by
  classical
  let F := E.encoded.freeze (E.encoded.alpha ρ)
  have hpsd := F.stage_posSemidef ρ (P.freeze_pl _) hρ (le_refl T)
  let pick : EuclideanSpace ℝ (Fin T) →L[ℝ] ((Σ c, Fin (E.dim c)) → ℝ) × ({k : Fin T // D ≤ k.val} → ℝ) :=
    (ContinuousLinearMap.pi fun x => EuclideanSpace.proj (E.seed x.1 x.2)).prod
      (ContinuousLinearMap.pi fun k => EuclideanSpace.proj k.val)
  have hg : HasGaussianLaw (fun h : EuclideanSpace ℝ (Fin T) =>
      (fun x : (Σ c, Fin (E.dim c)) => h (E.seed x.1 x.2), fun k : {k : Fin T // D ≤ k.val} => h k.val))
      (E.encoded.feedbackHats ρ T) :=
    (IsGaussian.hasGaussianLaw_id (μ := E.encoded.feedbackHats ρ T)).map_fun pick
  -- A program hat never shares the fresh label of a seed hat.
  have hind := hg.indepFun_of_covariance_eval fun x k => by
    rw [covariance_eval_multivariateGaussian hpsd, feedback_hat_cov E.encoded ρ P hρ, ite_eq_right]
    exact fun hs => mat_ne_seed E k.val (E.slot x) (Nat.ne_of_gt ((E.slot x).isLt.trans_le k.2)) hs.1.symm
  rw [E.initial_read ρ P hρ]
  exact hind.comp E.measurable_seedRead measurable_id

local notation "α" => E.encoded.alpha ρ
local notation "ν" => E.encoded.feedbackHats ρ T
local notation "X" => E.encoded.feedbackInput ρ (T := T)
local notation "Fe" => E.encoded.freeze (E.encoded.alpha ρ)

/-- TP3 defn:ZVarDim [A:321] with initial vectors (ZInit [N:111], ZHat [N:124]) for jointly PL feedback at positive real ratios, rank-free. -/
theorem class_zdot_identification (P : FeedbackPLProgram E.body T L p) (hT : E.body.MomentPL T)
    (hρ : ∀ c, 0 < ρ c) :
    (∀ c i, E.encoded.feedbackDot ρ (E.seed c i) = 0) ∧
    Measure.map (fun h c i => E.decode c (E.encoded.feedbackRow ρ T c h) (E.seed c i)) ν =
      Measure.pi (fun c => IV.ivRow (E.mean c) (E.cov c)) ∧
    IndepFun (fun h c i => E.decode c (E.encoded.feedbackRow ρ T c h) (E.seed c i))
      (fun h (k : {k : Fin T // D ≤ k.val}) => h k.val) ν ∧
    (∀ (k : Fin T) (i : Fin k), S.reverse k i → D ≤ i.val) ∧
    (∀ (c : C) (k : Fin T), D ≤ k.val → ∀ h,
      E.decode c (E.encoded.feedbackRow ρ T c h) k = E.encoded.feedbackRow ρ T c h k) ∧
    (∀ k : Fin T, D ≤ k.val → ∀ h, X k h = S.σ k * S.φ k (fun b => α b)
      (fun j => E.decode (S.inputClass k) (E.encoded.feedbackRow ρ T (S.inputClass k) h) (Fin.castLE k.isLt.le j))) ∧
    (((Fe).stage ρ T).hatCov T).PosSemidef ∧
    (∀ i j : Fin T, ((Fe).stage ρ T).hatCov T i j = if S.sameClass i j then
      S.hatScale ρ i * ∫ h, X i h * X j h ∂ν else 0) ∧
    iIndepFun (fun a : Fin S.M × Bool => fun h : EuclideanSpace ℝ (Fin T) =>
      fun i : {i : Fin T // (S.mat i, S.tr i) = a} => h i.val) ν ∧
    (∀ b (hb : b ≤ T), α b = ∫ h, E.encoded.ψ b (fun j => α j)
      (fun i => E.encoded.feedbackRow ρ T (S.momentClass b) h (Fin.castLE hb i)) ∂ν) ∧
    ∀ k : Fin T,
      (∀ h, E.encoded.feedbackRow ρ T (S.outputClass k) h k = h k + ∑ i : Fin k, if S.reverse k i then
        ((Fe).stage ρ k).coefVec (Fe) ρ k i * X (Fin.castLE k.isLt.le i) h else 0) ∧
      (∀ i : Fin k, S.reverse k i →
        (∫ h, X (Fin.castLE k.isLt.le i) h * E.encoded.feedbackDot ρ k h ∂ν) =
          (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) ∧
      ∀ (a : Fin k → ℝ) (Y : EuclideanSpace ℝ (Fin T) → ℝ),
        (∀ h, Y h = ∑ j : Fin k, if S.reverse k j then a j * X (Fin.castLE k.isLt.le j) h else 0) →
        (∀ i : Fin k, S.reverse k i →
          (∫ h, X (Fin.castLE k.isLt.le i) h * Y h ∂ν) =
            (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) → Y =ᵐ[ν] E.encoded.feedbackDot ρ k := by
  obtain ⟨⟨L', p', PE⟩, hTE⟩ := E.encoded_pl P hT
  refine ⟨E.seed_dot ρ PE hρ, E.initial_law ρ PE hρ, E.initial_indep ρ PE hρ, reverse_program E,
    fun c k hk _ => E.decode_program c k hk _, fun k hk h => ?_, cdc_plus_zdot_identification E.encoded ρ PE hρ hTE⟩
  have hk' : ¬ k.val < D := Nat.not_lt.2 hk
  -- A program input applies the user's map to the decoded prefix of its input class.
  change (if k.val < D then 1 else S.σ k) * (if k.val < D then 1 else S.φ k (fun b => α b)
    (E.decode (S.inputClass k) fun j => E.encoded.feedbackRow ρ T (S.inputClass k) h (Fin.castLE k.isLt.le j))) = _
  rw [ite_eq_right hk', ite_eq_right hk', E.decode_prefix _ k hk]

end TensorEngine.VardimReal.ClassSeeds
