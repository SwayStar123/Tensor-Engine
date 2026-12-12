-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.StageStep
import TensorEngine.Proofs.VardimRate.BetaStar.FitQueryIndices
import TensorEngine.Proofs.VardimRate.BetaStar.NormalEquations

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

private theorem H_mask (θ : P.Params) (z : Fin P.T → ℝ) (i : Fin P.T) (c : C)
    (hi : P.spec.inputClass i = c) : P.rowH θ (P.mask c z) i = P.rowH θ z i :=
  (P.row_class_local θ _ _ i).2 fun j h => if_pos (h.trans hi)

private theorem hat_mask (θ : P.Params) (z : Fin P.T → ℝ) (r : Fin P.T) (c : C)
    (hc : P.spec.outputClass r = c) : P.hats θ (P.mask c z) r = P.hats θ z r := by
  unfold hats
  refine sum_congr rfl fun j hj => ?_
  have hs := ((P.hatMatrix_mem r j).mp hj).2
  have hjc : P.spec.outputClass j = c := by
    rw [← hc]
    simp only [Spec.outputClass,← hs.1,← hs.2]
  simp only [mask,if_pos hjc]

/-- The normal equations can be read on the unmasked standard Gaussian. -/
theorem normal_unmasked (ρ : C → ℝ) (θ : P.Params) (t r : Fin P.T) (hr : r ∈ P.opposite t)
    (hnormal :
      P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
        (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t)) :
    (∫ z, P.rowH θ z r * P.zdot θ t z ∂Programs.stdPi P.T) =
      (P.spec.aspect ρ t)⁻¹ * ∫ z, P.hats θ z r * P.rowH θ z t ∂Programs.stdPi P.T := by
  have hd (z : Fin P.T → ℝ) : P.zdot θ t (P.mask (P.spec.inputClass r) z) = P.zdot θ t z := by
    unfold zdot
    refine sum_congr rfl fun j hj => ?_
    rw [P.H_mask θ z j (P.spec.inputClass r)
      ((P.reverse_classes hj).1.trans (P.reverse_classes hr).1.symm)]
  simpa only [rowMean,hd,P.H_mask θ _ _ _ rfl,P.hat_mask θ _ r _ (P.reverse_classes hr).2] using hnormal

private theorem feedbackInput_of_agree (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (θ : P.Params)
    {k : ℕ} (hk : k < P.T) (z : Fin P.T → ℝ) (hr : P.RowsAgree ρ θ k hk.le z)
    (hμ : P.ScalarsAgree ρ θ k) (i : Fin (k+1)) :
    P.rowH θ z (Fin.castLE hk i) =
      P.spec.feedbackInput ρ i (P.prefixHats θ hk z) := by
  let S := P.frozen ρ
  have hi : i.val ≤ k := Nat.le_of_lt_succ i.isLt
  rw [P.input_of_prefix_agreement p q hp ρ θ hk.le z hr hμ _ hi, feedbackInput_eq_stage P.spec ρ]
  change (S.stage ρ k).input S k i (P.hatAt θ z) =
    (S.stage ρ (k+1)).input S (k+1) i (padHats (P.prefixHats θ hk z))
  rw [(S.stage ρ k).input_eq S hi,(S.stage ρ (k+1)).input_eq S i.isLt.le]
  rw [S.row_congr (a' := (S.stage ρ (k+1)).coef)
    (h' := padHats (P.prefixHats θ hk z))
    (fun t ht s => (S.stage_coef_of_le ρ (Nat.le_succ k) (ht.trans_le hi) s).symm)
    (fun _ ht => (P.pad_prefixHats θ hk z (ht.trans_le (hi.trans (Nat.le_succ k)))).symm)]

/-- Identify the next correction using the shipped uniqueness theorem, not coefficient uniqueness. -/
theorem correction_agreement_step (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) {k : ℕ} (hk : k < P.T) (hcov : P.CovAgree ρ θ (k+1) hk)
    (hrow : ∀ᵐ z ∂Programs.stdPi P.T, P.RowsAgree ρ θ k hk.le z)
    (hμ : P.ScalarsAgree ρ θ k)
    (hnormal : ∀ t r : Fin P.T, r ∈ P.opposite t →
      P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
        (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t)) :
    ∀ᵐ z ∂Programs.stdPi P.T,
      P.zdot θ ⟨k,hk⟩ z =
        P.spec.feedbackDot ρ (Fin.last k) (P.prefixHats θ hk z) := by
  let S := P.frozen ρ
  let t : Fin P.T := ⟨k,hk⟩
  let e (i : Fin k) : Fin P.T := Fin.castLE hk.le i
  let e' (i : Fin k) : Fin (k+1) := i.castSucc
  let X (i : Fin (k+1)) := P.spec.feedbackInput ρ i
  let D (h : Vec (Fin (k+1))) := P.spec.feedbackDot ρ (Fin.last k) h
  let μ := Programs.stdPi P.T
  let ν := multivariateGaussian 0 ((S.stage ρ (k+1)).hatCov (k+1))
  let a (i : Fin k) := θ.gamma t (e i)
  let Y (h : Vec (Fin (k+1))) :=
    ∑ i : Fin k, if P.spec.reverse k i then a i * X (e' i) h else 0
  have hmap : μ.map (P.prefixHats θ hk) = ν := P.prefixHats_law p q hp ρ hρ θ hk hcov
  obtain ⟨L,hL⟩ := hp.regularity
  have hXC (l : Fin (k+1)) : Continuous (X l) := by
    have he : X l = fun h => (S.stage ρ (k+1)).input S (k+1) l (padHats h) :=
      funext fun h => feedbackInput_eq_stage P.spec ρ l h
    rw [he]
    simp only [Stage.input]
    obtain ⟨B,b,hB⟩ := S.exists_prefixPL_rowInput (hL.freeze_pl _) (S.stage ρ (k+1)).coef
      hk l.isLt.le (l.isLt.trans_le hk)
    exact hB.continuous _
  have hYC : Continuous Y := by
    unfold Y
    refine continuous_finsetSum (univ : Finset (Fin k)) fun i _ => ?_
    by_cases h : P.spec.reverse k i
    · simpa only [if_pos h] using (hXC (e' i)).const_mul (a i)
    · simpa only [if_neg h] using (continuous_const : Continuous fun _ : Vec (Fin (k+1)) => (0:ℝ))
  have hfit : ∀ᵐ z ∂μ, P.zdot θ t z = Y (P.prefixHats θ hk z) := by
    let emb : Fin k ↪ Fin P.T := ⟨e,Fin.castLE_injective _⟩
    have hS : ((univ : Finset (Fin k)).filter (fun i : Fin k => P.spec.reverse k i)).map emb = P.opposite t := by
      ext i
      constructor
      · intro h
        obtain ⟨l,hl,rfl⟩ := mem_map.mp h
        exact mem_filter.mpr ⟨mem_univ _,l.isLt,(mem_filter.mp hl).2⟩
      · intro h
        obtain ⟨hlt,hrev⟩ := (mem_filter.mp h).2
        exact mem_map.mpr ⟨⟨i,hlt⟩,mem_filter.mpr ⟨mem_univ _,hrev⟩,Fin.ext rfl⟩
    filter_upwards [hrow] with z hz
    unfold zdot Y
    have hy : (∑ j : Fin k, if P.spec.reverse k j then a j * X (e' j) (P.prefixHats θ hk z) else 0) =
      ∑ j ∈ (univ : Finset (Fin k)).filter (fun j : Fin k => P.spec.reverse k j),
        a j * X (e' j) (P.prefixHats θ hk z) := (sum_filter _ _).symm
    rw [hy,← hS,sum_map]
    refine sum_congr rfl fun j _ => ?_
    have heq : P.rowH θ z (emb j) = X (e' j) (P.prefixHats θ hk z) :=
      P.feedbackInput_of_agree p q hp ρ θ hk z hz hμ (e' j)
    exact congrArg (a j * ·) heq
  have hn (i : Fin k) (hi : P.spec.reverse k i) :
      (∫ h, X (e' i) h*Y h ∂ν) = (P.spec.aspect ρ k)⁻¹ * ∫ h,
        h.ofLp (e' i)*X (Fin.last k) h ∂ν := by
    have hi' : e i ∈ P.opposite t := mem_filter.mpr ⟨mem_univ _,i.isLt,hi⟩
    have h := P.normal_unmasked ρ θ t (e i) hi' (hnormal t (e i) hi')
    let f (y : Vec (Fin (k+1))) := X (e' i) y * Y y
    let g (y : Vec (Fin (k+1))) := y.ofLp (e' i) * X (Fin.last k) y
    have hf : AEStronglyMeasurable f (μ.map (P.prefixHats θ hk)) :=
      ((hXC (e' i)).mul hYC).aestronglyMeasurable
    have hg : AEStronglyMeasurable g (μ.map (P.prefixHats θ hk)) :=
      ((EuclideanSpace.proj (𝕜 := ℝ) (e' i)).continuous.mul (hXC (Fin.last k))).aestronglyMeasurable
    change (∫ y, f y ∂ν) = (P.spec.aspect ρ k)⁻¹ * ∫ y, g y ∂ν
    rw [← hmap, integral_map (P.prefixHats_measurable θ hk).aemeasurable hf,
      integral_map (P.prefixHats_measurable θ hk).aemeasurable hg]
    refine (integral_congr_ae ?_).trans (h.trans (congrArg _ (integral_congr_ae ?_)))
    · filter_upwards [hrow,hfit] with z hz hY
      unfold f X
      rw [← hY, ← P.feedbackInput_of_agree p q hp ρ θ hk z hz hμ (e' i)]
      rfl
    · filter_upwards [hrow] with z hz
      unfold g X
      rw [← P.feedbackInput_of_agree p q hp ρ θ hk z hz hμ (Fin.last k)]
      rfl
  have huniq : Y =ᵐ[ν] D :=
    feedback_dot_unique P.spec ρ (hL.mono hk) hρ (Fin.last k) a Y (fun _ => rfl) hn
  rw [← hmap] at huniq
  have he := ae_eq_comp (P.prefixHats_measurable θ hk).aemeasurable huniq
  filter_upwards [hfit,he] with z hz h
  exact hz.trans h

/-- Adjoining the real correction and the current hat extends the row agreement. -/
theorem rows_agreement_step (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) {k : ℕ} (hk : k < P.T) (hcov : P.CovAgree ρ θ (k+1) hk)
    (hrow : ∀ᵐ z ∂Programs.stdPi P.T, P.RowsAgree ρ θ k hk.le z)
    (hμ : P.ScalarsAgree ρ θ k)
    (hnormal : ∀ t r : Fin P.T, r ∈ P.opposite t →
      P.rowMean (P.spec.inputClass r) (fun z => P.rowH θ z r * P.zdot θ t z) =
        (P.spec.aspect ρ t)⁻¹ * P.rowMean (P.spec.inputClass t) (fun z => P.hats θ z r * P.rowH θ z t)) :
    ∀ᵐ z ∂Programs.stdPi P.T, P.RowsAgree ρ θ (k+1) hk z := by
  let S := P.frozen ρ
  filter_upwards [hrow,P.correction_agreement_step p q hp ρ hρ θ hk hcov hrow hμ hnormal] with z hz hd
  intro i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · let t : Fin P.T := ⟨k,hk⟩
    change P.rowG θ z t = S.row (S.stage ρ (k+1)).coef (P.hatAt θ z) (k+1) (Fin.last k)
    rw [P.rowG_eq]
    change P.hats θ z t + P.zdot θ t z = _
    rw [hd]
    have hmask : S.outputClass (Fin.last k) = P.spec.outputClass (Fin.last k) := rfl
    change P.hats θ z t + ((if S.outputClass (Fin.last k) = P.spec.outputClass (Fin.last k) then
      S.row (S.stage ρ (k+1)).coef (padHats (P.prefixHats θ hk z)) (k+1) (Fin.last k) else 0) -
      (P.prefixHats θ hk z).ofLp (Fin.last k)) = _
    rw [if_pos hmask,S.row_congr (a' := (S.stage ρ (k+1)).coef) (h' := P.hatAt θ z)
      (fun _ _ _ => rfl) (fun _ h => P.pad_prefixHats θ hk z h)]
    change P.hats θ z t + (_ - P.hats θ z t) = _
    abel
  · exact (hz j).trans (P.canonical_row_prefix ρ θ z (Nat.le_succ k) j).symm

end TensorEngine.VardimReal.BetaStar.Program
