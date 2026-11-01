import TensorEngine.Proofs.LongTraining.ActivationVariance
import TensorEngine.Proofs.LongTraining.PivotBounds
import TensorEngine.Proofs.LongTraining.RatePivot
import TensorEngine.Proofs.Programs.General.X.MlpT

/-! A fresh Gaussian coordinate gives quantitative lower bounds for the actual
Gram--Schmidt residuals of the training program. -/

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX Limits

lemma integrable_inner_insertNth {m : ℕ} (j : Fin (m + 1))
    {g : (Fin (m + 1) → ℝ) → ℝ} (hg : Integrable g (stdPi (m + 1))) :
    Integrable (fun x => ∫ z, g (Fin.insertNth (α := fun _ => ℝ) j z x)
      ∂gaussianReal 0 1) (stdPi m) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) (fun _ => gaussianReal 0 1) j).symm
  have hint : Integrable (fun z => g ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z))
      ((gaussianReal 0 1).prod (Measure.pi fun _ : Fin m => gaussianReal 0 1)) :=
    (hmp.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr hg
  have he : ∀ z : ℝ × (Fin m → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z = Fin.insertNth (α := fun _ => ℝ) j z.1 z.2 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
  simpa only [he, stdPi] using hint.integral_prod_right

/-- Conditional lower bounds survive integration over the other Gaussian coordinates. -/
lemma integral_lower_of_fresh_coordinate {k : ℕ} (j : Fin k)
    {R g : (Fin k → ℝ) → ℝ} (hR : Integrable (fun ξ => R ξ ^ 2) (stdPi k))
    (hg0 : ∀ ξ, 0 ≤ g ξ)
    (hind : ∀ ξ z, g (Function.update ξ j z) = g ξ)
    (hcond : ∀ ξ, g ξ ≤ ∫ z, R (Function.update ξ j z) ^ 2 ∂gaussianReal 0 1) :
    ∫ ξ, g ξ ∂stdPi k ≤ ∫ ξ, R ξ ^ 2 ∂stdPi k := by
  by_cases hg : Integrable g (stdPi k)
  swap
  · rw [integral_undef hg]
    exact integral_nonneg fun ξ => sq_nonneg _
  cases k with
  | zero => exact Fin.elim0 j
  | succ m =>
    rw [integral_stdPi_insertNth j hg, integral_stdPi_insertNth j hR]
    have he : ∀ x : Fin m → ℝ,
        (∫ z, g (Fin.insertNth (α := fun _ => ℝ) j z x) ∂gaussianReal 0 1)
          = g (Fin.insertNth (α := fun _ => ℝ) j 0 x) := by
      intro x
      have hh : ∀ z, g (Fin.insertNth (α := fun _ => ℝ) j z x)
          = g (Fin.insertNth (α := fun _ => ℝ) j 0 x) := by
        intro z
        rw [← Fin.update_insertNth (α := fun _ => ℝ) j 0 z x, hind]
      simp [hh]
    simp_rw [he]
    refine integral_mono_of_nonneg (Eventually.of_forall fun x => hg0 _)
      (integrable_inner_insertNth j hR) (Eventually.of_forall fun x => ?_)
    simpa only [Fin.update_insertNth] using hcond (Fin.insertNth (α := fun _ => ℝ) j 0 x)

section Generic

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma resStar_fresh_update {K k : ℕ} (j : Fin k)
    (hj : ∀ s < k, cls mat tr s = cls mat tr k → s < j)
    (ξ : Fin k → ℝ) (z : ℝ) :
    resStar mat tr σ φ ψ K k (Function.update ξ j z) =
      inpM σ φ (thetaStarG mat tr σ φ ψ K k) k k
        (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) (Function.update ξ j z)) -
      (inpM σ φ (thetaStarG mat tr σ φ ψ K k) k k
        (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) - resStar mat tr σ φ ψ K k ξ) := by
  unfold resStar
  have hsum : (∑ s : Fin k, if cls mat tr s = cls mat tr k then
        cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k s *
          sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) (Function.update ξ j z)) 1 s else 0)
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
        cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k s *
          sg (stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ) 1 s else 0 := by
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs with hc
    · rw [sg_of_lt, sg_of_lt, stG_update_lt mat tr σ φ _ ξ j z s (hj s s.isLt hc)]
    · rfl
  rw [hsum]
  ring

lemma pivot_conditional_lower (hφ : JointPL φ) {K k : ℕ} (hk : k < K) (j : Fin k)
    {g : (Fin k → ℝ) → ℝ} (hg0 : ∀ ξ, 0 ≤ g ξ)
    (hind : ∀ ξ z, g (Function.update ξ j z) = g ξ)
    (hcond : ∀ ξ, g ξ ≤ ∫ z, resStar mat tr σ φ ψ K k (Function.update ξ j z) ^ 2 ∂gaussianReal 0 1) :
    ∫ ξ, g ξ ∂stdPi k ≤
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k k ^ 2 := by
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K k
  have hsq := PseudoLipschitz.mul' hpl hpl
  have hi : Integrable (fun ξ => resStar mat tr σ φ ψ K k ξ ^ 2) (stdPi k) := by
    simpa only [pow_two] using integrable_stdPi_of_growth hsq.continuous.aestronglyMeasurable hsq.growth
  have he := (pivot_sq_and_row_sum mat tr σ φ ψ hφ hk).1
  rw [← he]
  simpa only [pow_two] using integral_lower_of_fresh_coordinate j hi hg0 hind hcond

end Generic

section Training

variable (act dact dl : ℝ → ℝ) (η : ℝ) (T : ℕ)

lemma h1F_fresh_affine {k t : ℕ} (j : Fin k) (hj : (j : ℕ) = bIdx T t)
    (ξ : Fin k → ℝ) (z : ℝ) :
    h1F act dact η T (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) (t + 1) =
      h1F act dact η T (tRow act dact dl η T k (Function.update ξ j 0)) (tMom act dact dl η T k) (t + 1) +
      (-η * pg (tTh act dact dl η T k) 0 j j *
        dact (h1F act dact η T (tRow act dact dl η T k (Function.update ξ j 0))
          (tMom act dact dl η T k) t)) * z := by
  have hsh := h1F_shift (act := act) (dact := dact) (η := η) (T := T)
    (tRow act dact dl η T k (Function.update ξ j 0))
    (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) t
    (pg (tTh act dact dl η T k) 0 j j * z)
    (fun i hi => by
      rw [tRow_update_lt act dact dl η T ξ j 0 (by omega),
        tRow_update_lt act dact dl η T ξ j z (by omega)])
    (by
      rw [← hj, tRow_update_self, tRow_update_self]
      ring)
  rw [hsh]
  ring

lemma h2F_fresh_affine {k t : ℕ} (j : Fin k) (hj : (j : ℕ) = fIdx T t)
    (ξ : Fin k → ℝ) (z : ℝ) :
    h2F act dact dl η T (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) t =
      h2F act dact dl η T (tRow act dact dl η T k (Function.update ξ j 0)) (tMom act dact dl η T k) t +
      pg (tTh act dact dl η T k) 0 j j * z := by
  exact h2F_shift (act := act) (dact := dact) (dl := dl) (η := η) (T := T)
    (tRow act dact dl η T k (Function.update ξ j 0))
    (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) t
    (pg (tTh act dact dl η T k) 0 j j * z)
    (fun i hi => by
      rw [tRow_update_lt act dact dl η T ξ j 0 (by omega),
        tRow_update_lt act dact dl η T ξ j z (by omega)])
    (by
      rw [← hj, tRow_update_self, tRow_update_self]
      ring)

lemma vF_fresh_invariant {k t : ℕ} (j : Fin k) (hj : (j : ℕ) = fIdx T t)
    (ξ : Fin k → ℝ) (z : ℝ) :
    vF act dact dl η T (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) t =
      vF act dact dl η T (tRow act dact dl η T k ξ) (tMom act dact dl η T k) t := by
  exact vF_congr _ _ _ t (fun i hi => tRow_update_lt act dact dl η T ξ j z (by omega)) t le_rfl

lemma h1F_fresh_invariant {k t : ℕ} (j : Fin k) (hj : (j : ℕ) = bIdx T t)
    (ξ : Fin k → ℝ) (z : ℝ) :
    h1F act dact η T (tRow act dact dl η T k (Function.update ξ j z)) (tMom act dact dl η T k) t =
      h1F act dact η T (tRow act dact dl η T k ξ) (tMom act dact dl η T k) t := by
  exact h1F_congr _ _ _ t (fun i hi => tRow_update_lt act dact dl η T ξ j z (by omega)) t le_rfl

end Training

def forwardFresh (T t : ℕ) : Fin (fIdx T (t + 1)) := ⟨bIdx T t, bIdx_lt_fIdx_succ T t⟩

def backwardFresh (T t : ℕ) : Fin (bIdx T t) := ⟨fIdx T t, fIdx_lt_bIdx T t⟩

def forwardOffset (η : ℝ) (T t : ℕ) (ξ : Fin (fIdx T (t + 1)) → ℝ) : ℝ :=
  h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
    (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T _ (Function.update ξ (forwardFresh T t) 0))
    (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) (t + 1)

def forwardSlope (η : ℝ) (T t : ℕ) (ξ : Fin (fIdx T (t + 1)) → ℝ) : ℝ :=
  -η * pg (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1)))
    0 (bIdx T t) (bIdx T t) *
    (1 - Real.tanh (h1F Real.tanh (fun x => 1 - Real.tanh x ^ 2) η T
      (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T _ (Function.update ξ (forwardFresh T t) 0))
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) t) ^ 2)

def backwardOffset (η : ℝ) (T t : ℕ) (ξ : Fin (bIdx T t) → ℝ) : ℝ :=
  h2F Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T
    (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T _ (Function.update ξ (backwardFresh T t) 0))
    (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) t

def backwardSlope (η : ℝ) (T t : ℕ) : ℝ :=
  pg (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) 0 (fIdx T t) (fIdx T t)

def backwardScale (η : ℝ) (T t : ℕ) (ξ : Fin (bIdx T t) → ℝ) : ℝ :=
  dlogistic (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) (outIdx T t)) *
    vF Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T
      (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T _ ξ)
      (tMom Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) t

lemma prior_forward_lt_fresh {T t : ℕ} (ht : t + 1 ≤ T) :
    ∀ s < fIdx T (t + 1), cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (fIdx T (t + 1)) →
      s < forwardFresh T t := by
  intro s hs hc
  obtain ⟨r, rfl⟩ := cls_eq_fwd T (hs.trans (fIdx_lt_tK T ht)) hc
  have hrt : r < t + 1 := by
    by_contra h
    rcases (not_lt.mp h).lt_or_eq with h | h
    · exact (not_lt_of_ge (fIdx_lt_fIdx T h).le) hs
    · exact (ne_of_lt hs) (congrArg (fIdx T) h.symm)
  exact fIdx_lt_bIdx_of_le T (Nat.lt_succ_iff.mp hrt)

lemma prior_backward_lt_fresh {T t : ℕ} (ht : t < T) :
    ∀ s < bIdx T t, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (bIdx T t) →
      s < backwardFresh T t := by
  intro s hs hc
  obtain ⟨r, hr, rfl⟩ := cls_eq_bwd T ht (hs.trans (bIdx_lt_tK T ht.le)) hc
  have hrt : r < t := by
    by_contra h
    rcases (not_lt.mp h).lt_or_eq with h | h
    · exact (not_lt_of_ge (bIdx_lt_bIdx T h).le) hs
    · exact (ne_of_lt hs) (congrArg (bIdx T) h.symm)
  exact bIdx_lt_fIdx T hrt

/-- The forward-use residual contains the full fresh-coordinate tanh variance. -/
theorem forward_conditional_lower (η : ℝ) {T t : ℕ} (ht : t + 1 ≤ T)
    (ξ : Fin (fIdx T (t + 1)) → ℝ) :
    forwardSlope η T t ξ ^ 2 * Real.exp (-(2 * (forwardOffset η T t ξ ^ 2 + forwardSlope η T t ξ ^ 2))) ≤
      ∫ z, resStar (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
        (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) (tK T) (fIdx T (t + 1))
        (Function.update ξ (forwardFresh T t) z) ^ 2 ∂gaussianReal 0 1 := by
  let R := resStar (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) (tK T) (fIdx T (t + 1))
  let c := inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) (fIdx T (t + 1)) (fIdx T (t + 1))
    (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) _
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1))) ξ) - R ξ
  have he : ∀ z, R (Function.update ξ (forwardFresh T t) z) =
      Real.tanh (forwardOffset η T t ξ + forwardSlope η T t ξ * z) - c := by
    intro z
    dsimp only [R]
    rw [resStar_fresh_update _ _ _ _ _ (forwardFresh T t) (prior_forward_lt_fresh ht)]
    change _ - c = _
    rw [t_inp, tPhi_fIdx, h1F_fresh_affine _ _ _ _ _ (forwardFresh T t) rfl]
    rfl
  change _ ≤ ∫ z, R (Function.update ξ (forwardFresh T t) z) ^ 2 ∂gaussianReal 0 1
  simp_rw [he]
  exact tanh_gaussian_residual_lower _ _ _

/-- The backward-use residual contains a scaled sech-squared variance. -/
theorem backward_conditional_lower (η : ℝ) {T t : ℕ} (ht : t < T)
    (ξ : Fin (bIdx T t) → ℝ) :
    backwardScale η T t ξ ^ 2 * (sechVarianceMass / 4 * backwardSlope η T t ^ 4 *
      Real.exp (-(32 * (backwardOffset η T t ξ ^ 2 + backwardSlope η T t ^ 2 + 1)))) ≤
      ∫ z, resStar (tMat T) (tTr T) (fun _ => 1)
        (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
        (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) (tK T) (bIdx T t)
        (Function.update ξ (backwardFresh T t) z) ^ 2 ∂gaussianReal 0 1 := by
  let R := resStar (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) (tK T) (bIdx T t)
  let c := inpM (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) (bIdx T t) (bIdx T t)
    (zG (tMat T) (tTr T) (fun _ => 1) (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) _
      (tTh Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t)) ξ) - R ξ
  have he : ∀ z, R (Function.update ξ (backwardFresh T t) z) =
      backwardScale η T t ξ * (1 - Real.tanh (backwardOffset η T t ξ + backwardSlope η T t * z) ^ 2) - c := by
    intro z
    dsimp only [R]
    rw [resStar_fresh_update _ _ _ _ _ (backwardFresh T t) (prior_backward_lt_fresh ht)]
    change _ - c = _
    rw [t_inp, tPhi_bIdx _ _ _ _ _ ht]
    unfold d2F
    rw [h2F_fresh_affine _ _ _ _ _ (backwardFresh T t) rfl,
      vF_fresh_invariant _ _ _ _ _ (backwardFresh T t) rfl]
    rfl
  change _ ≤ ∫ z, R (Function.update ξ (backwardFresh T t) z) ^ 2 ∂gaussianReal 0 1
  simp_rw [he]
  exact scaled_sech_gaussian_residual_lower _ _ _ _

theorem forward_pivot_integral_lower (η : ℝ) {T t : ℕ} (ht : t + 1 ≤ T) :
    (∫ ξ, forwardSlope η T t ξ ^ 2 *
      Real.exp (-(2 * (forwardOffset η T t ξ ^ 2 + forwardSlope η T t ξ ^ 2))) ∂stdPi (fIdx T (t + 1))) ≤
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T (t + 1)) ^ 2 := by
  apply pivot_conditional_lower (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) (fIdx_lt_tK T ht) (forwardFresh T t)
  · intro ξ
    positivity
  · intro ξ z
    simp only [forwardSlope, forwardOffset, Function.update_idem]
  · exact forward_conditional_lower η ht

theorem backward_pivot_integral_lower (η : ℝ) {T t : ℕ} (ht : t < T) :
    (∫ ξ, backwardScale η T t ξ ^ 2 * (sechVarianceMass / 4 * backwardSlope η T t ^ 4 *
      Real.exp (-(32 * (backwardOffset η T t ξ ^ 2 + backwardSlope η T t ^ 2 + 1)))) ∂stdPi (bIdx T t)) ≤
      trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (bIdx T t) ^ 2 := by
  apply pivot_conditional_lower (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) (bIdx_lt_tK T ht.le) (backwardFresh T t)
  · intro ξ
    have hm := sechVarianceMass_pos
    positivity
  · intro ξ z
    simp only [backwardOffset, backwardScale, Function.update_idem]
    rw [vF_fresh_invariant _ _ _ _ _ (backwardFresh T t) rfl]
  · exact backward_conditional_lower η ht

/-- The first forward pivot already has an absolute quantitative lower bound. -/
theorem first_forward_pivot_sq_lower (η : ℝ) (T : ℕ) :
    Real.exp (-2) ≤ trainingPivot Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T 0) ^ 2 := by
  let j : Fin (fIdx T 0) := ⟨0, by unfold fIdx; omega⟩
  have hprev : ∀ s < fIdx T 0, cls (tMat T) (tTr T) s = cls (tMat T) (tTr T) (fIdx T 0) → s < j := by
    intro s hs hc
    obtain ⟨t, rfl⟩ := cls_eq_fwd T (hs.trans (fIdx_lt_tK T (Nat.zero_le T))) hc
    unfold fIdx at hs
    omega
  have hh := pivot_conditional_lower (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (jointPL_tPhi lip_tanh lip_dtanh lip_dlogistic) (fIdx_lt_tK T (Nat.zero_le T)) j
    (g := fun _ => Real.exp (-2)) (fun _ => (Real.exp_pos _).le) (fun _ _ => rfl) ?_
  · simpa [trainingPivot] using hh
  intro ξ
  let R := resStar (tMat T) (tTr T) (fun _ => 1)
    (tPhi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T)
    (tPsi Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T) (tK T) (fIdx T 0)
  let c := Real.tanh (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T 0) ξ 0) - R ξ
  have he : ∀ z, R (Function.update ξ j z) = Real.tanh z - c := by
    intro z
    dsimp only [R]
    rw [resStar_fresh_update _ _ _ _ _ j hprev, t_inp, t_inp, tPhi_fIdx, tPhi_fIdx, h1F_zero, h1F_zero]
    change Real.tanh (tRow Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T (fIdx T 0)
      (Function.update ξ j z) 0) - c = Real.tanh z - c
    rw [tRow_first _ _ _ _ _ (k := 0) (by norm_num) (by unfold fIdx; omega)]
    simp [j]
  change _ ≤ ∫ z, R (Function.update ξ j z) ^ 2 ∂gaussianReal 0 1
  simp_rw [he]
  simpa using tanh_gaussian_residual_lower 0 1 c

#print axioms forward_conditional_lower
#print axioms backward_conditional_lower
#print axioms forward_pivot_integral_lower
#print axioms backward_pivot_integral_lower
#print axioms first_forward_pivot_sq_lower

end TensorEngine.LongTraining
