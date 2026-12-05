/- A weak LLN for test functions of Gaussian rows with a random covariance. -/
import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.CLT.JointGaussian
import TensorEngine.Proofs.Programs.Training.LocPoly

open MeasureTheory ProbabilityTheory Filter Topology Matrix Set
open scoped MatrixOrder Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.TopKLimit

open Programs

private lemma locPL_mulVec {k : ℕ} (T : Fin k → Fin k → ℝ) (j : Fin k) :
    LocPL (fun (C : Fin k → Fin k → ℝ) (z : Fin k → ℝ) => (Matrix.of C *ᵥ z) j) T := by
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply]
  refine LocPL.finset_sum _ fun l _ => LocPL.mul ?_ ?_
  · apply LocPL.param
    intro C D
    exact (by simpa [Real.norm_eq_abs] using norm_le_pi_norm ((C - D) j) l :
      |C j l - D j l| ≤ ‖(C - D) j‖).trans (norm_le_pi_norm (C - D) j)
  · exact LocPL.of_pl (pseudoLipschitz_coord l)

private lemma cvp_local_row_mean {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} {k : ℕ} {a : ∀ n, Ω n → (Fin k → Fin k → ℝ)}
    {C : Fin k → Fin k → ℝ} {F : (Fin k → Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hF : LocPL F C) (Y : ∀ n, Ω n → Fin n → Fin k → ℝ)
    (hY : ∀ n, Measurable (Y n))
    (hrow : ∀ n, (P n).map (Y n) = Limits.weightLaw n k)
    (ha : CvP P (fun n ω => ‖a n ω - C‖) 0) :
    CvP P (fun n ω => (∑ i, F (a n ω) (Y n ω i)) / n)
      (∫ z, F C z ∂stdPi k) := by
  obtain ⟨L, p, hL, h⟩ := hF.abs
  let K (z : Fin k → ℝ) := (L * 2 ^ p) * (1 + ‖z‖) ^ (p + 1)
  have hK : MemLp K 2 (stdPi k) :=
    (memLp_two_of_pl (Limits.pseudoLipschitz_one_add_norm_pow p)).const_mul _
  have hFC : Limits.PseudoLipschitz (F C) L p := by
    intro x y
    simpa using h C C x y (by simp) (by simp)
  have hn := CvP.transport hY hrow (CvP.pi_mean (stdPi k) (memLp_two_of_pl hFC))
  have hm := CvP.transport hY hrow (CvP.pi_mean (stdPi k) hK)
  refine Training.lln_param_of_dist F C (fun D => ‖D - C‖) K (fun _ => norm_nonneg _) ?_
    Y hn hm (fun ε hε => ?_)
  · intro D z hD
    have hh := h D C z z hD (by simp)
    simp only [sub_self, norm_zero, add_zero] at hh
    refine hh.trans ?_
    have hb : (1 + ‖z‖ + ‖z‖) ^ p ≤ 2 ^ p * (1 + ‖z‖) ^ (p + 1) := by
      calc
        _ ≤ (2 * (1 + ‖z‖)) ^ p := pow_le_pow_left₀ (by positivity) (by linarith) _
        _ = 2 ^ p * (1 + ‖z‖) ^ p := by rw [mul_pow]
        _ ≤ _ := mul_le_mul_of_nonneg_left
          (pow_le_pow_right₀ (le_add_of_nonneg_right (norm_nonneg z)) (Nat.le_succ p)) (by positivity)
    have hmul := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hb hL) (norm_nonneg (D - C))
    simpa only [K, mul_assoc, mul_left_comm, mul_comm] using hmul
  · simpa only [sub_zero, abs_norm] using ha ε hε

private lemma sqrtCov_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} {k : ℕ} (S : ∀ n, Ω n → Matrix (Fin k) (Fin k) ℝ)
    (K : Matrix (Fin k) (Fin k) ℝ) (hKS : K.PosSemidef)
    (hS : ∀ n ω, (S n ω).PosSemidef)
    (hK : ∀ i j, CvP P (fun n ω => S n ω i j) (K i j)) :
    CvP P (fun n ω => ‖CFC.sqrt (S n ω) - CFC.sqrt K‖) 0 := by
  let unpack (z : Fin k × Fin k → ℝ) : Matrix (Fin k) (Fin k) ℝ := Matrix.of fun i j => z (i,j)
  let kflat (j : Fin k × Fin k) := K j.1 j.2
  have hu : Continuous unpack := continuous_pi fun i => continuous_pi fun j => continuous_apply (i,j)
  have hsq : ContinuousWithinAt (fun D : Matrix (Fin k) (Fin k) ℝ => ‖CFC.sqrt D - CFC.sqrt K‖)
      {D | D.PosSemidef} (unpack kflat) :=
    ((CLT.continuousOn_sqrt_matrix K hKS).sub continuousWithinAt_const).norm
  have hh := hsq.comp (f := unpack) (x := kflat) hu.continuousWithinAt
    (show MapsTo unpack {z | (unpack z).PosSemidef} {D | D.PosSemidef} from fun _ h => h)
  have h := Blocks.CvP.comp_within (κ := Fin k × Fin k)
    (fun i => hK i.1 i.2) (fun n ω => hS n ω)
    (fun z => ‖CFC.sqrt (unpack z) - CFC.sqrt K‖) hh
  change CvP P (fun n ω => ‖CFC.sqrt (S n ω) - CFC.sqrt K‖) ‖CFC.sqrt K - CFC.sqrt K‖ at h
  simpa only [sub_self, norm_zero] using h

private lemma map_rows_sqrt {Ω α : Type*} [MeasurableSpace Ω] [Fintype α] [DecidableEq α]
    {μ : Measure Ω} [IsProbabilityMeasure μ] {n k : ℕ}
    (A : Ω → Matrix (Fin k) α ℝ) (hA : Measurable A) :
    (μ.prod (Measure.pi fun _ : Fin n => stdG α)).map
        (fun q i => A q.1 *ᵥ q.2 i) =
      (μ.prod (Limits.weightLaw n k)).map
        (fun q i => CFC.sqrt (A q.1 * (A q.1).transpose) *ᵥ q.2 i) := by
  have hS : Measurable (fun ω => A ω * (A ω).transpose) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    exact Finset.measurable_sum _ fun a _ =>
      (((measurable_pi_apply a).comp (measurable_pi_apply i)).comp hA).mul
        (((measurable_pi_apply a).comp (measurable_pi_apply j)).comp hA)
  apply Programs.map_prod_congr
  · exact measurable_pi_iff.mpr fun i =>
      (CLT.measurable_random_mulVec hA).comp (measurable_fst.prodMk ((measurable_pi_apply i).comp measurable_snd))
  · exact measurable_pi_iff.mpr fun i =>
      CLT.measurable_sqrt_mulVec.comp ((hS.comp measurable_fst).prodMk ((measurable_pi_apply i).comp measurable_snd))
  · intro ω
    have hrow := Blocks.map_rows_eq (A ω) (CFC.sqrt (A ω * (A ω).transpose))
      (CLT.sqrt_mul_transpose (Blocks.posSemidef_mul_transpose (A ω))).symm
    change (Measure.pi fun _ : Fin n => stdG α).map (fun q i => A ω *ᵥ q i) =
      (Measure.pi fun _ : Fin n => stdG (Fin k)).map (fun q i => CFC.sqrt (A ω * (A ω).transpose) *ᵥ q i)
    rw [Measure.pi_map_pi (fun _ => (Blocks.measurable_mulVec _).aemeasurable),
      Measure.pi_map_pi (fun _ => (Blocks.measurable_mulVec _).aemeasurable)]
    simp_rw [hrow]

private lemma sqrt_rows_cvp {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    {P : ∀ n, Measure (Ω n)} [∀ n, IsProbabilityMeasure (P n)] {k : ℕ}
    (S : ∀ n, Ω n → Matrix (Fin k) (Fin k) ℝ) (K : Matrix (Fin k) (Fin k) ℝ)
    (hKS : K.PosSemidef) (hS : ∀ n ω, (S n ω).PosSemidef)
    (hK : ∀ i j, CvP P (fun n ω => S n ω i j) (K i j))
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : Limits.PseudoLipschitz ψ L p) :
    CvP (fun n => (P n).prod (Limits.weightLaw n k))
      (fun n q => (∑ i, ψ (CFC.sqrt (S n q.1) *ᵥ q.2 i)) / n)
      (∫ z, ψ (CFC.sqrt K *ᵥ z) ∂stdPi k) := by
  let Ω' n := Ω n × (Fin n → Fin k → ℝ)
  let Q (n : ℕ) : Measure (Ω' n) := (P n).prod (Limits.weightLaw n k)
  let T : Fin k → Fin k → ℝ := (CFC.sqrt K : Matrix (Fin k) (Fin k) ℝ)
  let D (n : ℕ) (q : Ω' n) : Fin k → Fin k → ℝ := (CFC.sqrt (S n q.1) : Matrix (Fin k) (Fin k) ℝ)
  have hQmap (n : ℕ) : (Q n).map (fun q : Ω' n => q.1) = P n :=
    (measurePreserving_fst (μ := P n) (ν := Limits.weightLaw n k)).map_eq
  have hc : CvP P (fun n ω => ‖CFC.sqrt (S n ω) - CFC.sqrt K‖) 0 :=
    sqrtCov_cvp S K hKS hS hK
  have hQ := CvP.transport (μ' := Q) (μ := P) (f := fun n (q : Ω' n) => q.1)
    (fun _ => measurable_fst) hQmap hc
  change CvP Q (fun n q => ‖D n q - T‖) 0 at hQ
  let F (A : Fin k → Fin k → ℝ) (z : Fin k → ℝ) := ψ (Matrix.of A *ᵥ z)
  have hF : LocPL F T := LocPL.comp_pl hψ (locPL_mulVec T)
  have hQrows (n : ℕ) : (Q n).map (fun q : Ω' n => q.2) = Limits.weightLaw n k :=
    (measurePreserving_snd (μ := P n) (ν := Limits.weightLaw n k)).map_eq
  have h := cvp_local_row_mean (Ω := Ω') (P := Q) (a := D) (C := T) hF
    (fun n (q : Ω' n) => q.2) (fun _ => measurable_snd) hQrows hQ
  exact h

/-- A fresh Gaussian matrix, conditionally on the coefficient rows, obeys an empirical row LLN.
The limit factor need not be nonsingular or the positive square root. -/
theorem gaussianRows_cvp {Ω α : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)]
    [∀ n, Fintype (α n)] [∀ n, DecidableEq (α n)] {P : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (P n)] {k : ℕ}
    (A : ∀ n, Ω n → Matrix (Fin k) (α n) ℝ) (hA : ∀ n, Measurable (A n))
    (R : Matrix (Fin k) (Fin k) ℝ)
    (hK : ∀ i j, CvP P (fun n ω => (A n ω * (A n ω).transpose) i j) ((R * R.transpose) i j))
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : Limits.PseudoLipschitz ψ L p) :
    CvP (fun n => (P n).prod (Measure.pi fun _ : Fin n => stdG (α n)))
      (fun n q => (∑ i, ψ (A n q.1 *ᵥ q.2 i)) / n)
      (∫ z, ψ (R *ᵥ z) ∂stdPi k) := by
  let K := R * R.transpose
  have hKq : K.PosSemidef := Blocks.posSemidef_mul_transpose _
  have he := sqrt_rows_cvp (fun n ω => A n ω * (A n ω).transpose)
    K hKq (fun n ω => Blocks.posSemidef_mul_transpose _) hK hψ
  have hR : (∫ z, ψ (CFC.sqrt K *ᵥ z) ∂stdPi k) = ∫ z, ψ (R *ᵥ z) ∂stdPi k := by
    change (∫ z, ψ (CFC.sqrt K *ᵥ z) ∂stdG (Fin k)) = ∫ z, ψ (R *ᵥ z) ∂stdG (Fin k)
    rw [Blocks.integral_mulVec_stdG _ _ hψ.continuous.measurable,
      Blocks.integral_mulVec_stdG _ _ hψ.continuous.measurable, CLT.sqrt_mul_transpose hKq]
  rw [hR] at he
  intro ε hε
  let E (n : ℕ) := {y : Fin n → Fin k → ℝ | ε ≤
    |(∑ i, ψ (y i)) / n - ∫ z, ψ (R *ᵥ z) ∂stdPi k|}
  have hm n : MeasurableSet (E n) :=
    measurableSet_le measurable_const
      (((Finset.measurable_sum _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i)).div_const _).sub_const _).abs
  refine (he ε hε).congr fun n => ?_
  let F (q : Ω n × (Fin n → α n → ℝ)) := fun i => A n q.1 *ᵥ q.2 i
  let G (q : Ω n × (Fin n → Fin k → ℝ)) := fun i => CFC.sqrt (A n q.1 * (A n q.1).transpose) *ᵥ q.2 i
  have hFm : Measurable F := measurable_pi_iff.mpr fun i =>
    (CLT.measurable_random_mulVec (hA n)).comp (measurable_fst.prodMk ((measurable_pi_apply i).comp measurable_snd))
  have hS : Measurable (fun ω => A n ω * (A n ω).transpose) := by
    refine measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun j => ?_
    simp only [Matrix.mul_apply, Matrix.transpose_apply]
    exact Finset.measurable_sum _ fun a _ =>
      (((measurable_pi_apply a).comp (measurable_pi_apply i)).comp (hA n)).mul
        (((measurable_pi_apply a).comp (measurable_pi_apply j)).comp (hA n))
  have hGm : Measurable G := measurable_pi_iff.mpr fun i =>
    CLT.measurable_sqrt_mulVec.comp ((hS.comp measurable_fst).prodMk ((measurable_pi_apply i).comp measurable_snd))
  change ((P n).prod (Limits.weightLaw n k)) (G ⁻¹' E n) =
    ((P n).prod (Measure.pi fun _ : Fin n => stdG (α n))) (F ⁻¹' E n)
  rw [← Measure.map_apply hGm (hm n), ← Measure.map_apply hFm (hm n), map_rows_sqrt _ (hA n)]

end TensorEngine.TopKLimit
