-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.ApproxEquations
import TensorEngine.Proofs.VardimRate.BetaStar.RowGrowth
import TensorEngine.Proofs.VardimRate.BetaStar.RowStructure
import TensorEngine.Proofs.Programs.Measurable.Projected
import TensorEngine.Proofs.VardimReal.GaussianHats

open MeasureTheory ProbabilityTheory Finset
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The full masked lower-triangular hat matrix. -/
def hatMatrix (θ : P.Params) : Matrix (Fin P.T) (Fin P.T) ℝ :=
  Matrix.of fun r s => if s ∈ insert r (P.same r) then θ.a r s else 0

theorem hatMatrix_mulVec (θ : P.Params) (z : Fin P.T → ℝ) :
    P.hatMatrix θ *ᵥ z = P.hats θ z := by
  funext t
  rw [Matrix.mulVec_apply_eq_sum,hats]
  calc
    _ = ∑ i ∈ insert t (P.same t), (P.hatMatrix θ) t i*z i :=
      (sum_subset (subset_univ _) (fun i _ hi => by simp only [hatMatrix,Matrix.of_apply,if_neg hi,zero_mul])).symm
    _ = _ := sum_congr rfl fun i hi => by simp only [hatMatrix,Matrix.of_apply,if_pos hi]

/-- The candidate hats on any prefix have the Gaussian law specified by their block Gram. -/
theorem map_hats_prefix (θ : P.Params) {k : ℕ} (hk : k ≤ P.T) (V : Matrix (Fin k) (Fin k) ℝ)
    (hV : V.PosSemidef) (hcov : ∀ i j : Fin k,
      (P.hatMatrix θ*(P.hatMatrix θ).transpose) (Fin.castLE hk i) (Fin.castLE hk j) = V i j) :
    (Programs.stdPi P.T).map (fun z => (WithLp.toLp 2
      fun j : Fin k => P.hats θ z (Fin.castLE hk j) : Vec (Fin k))) = multivariateGaussian 0 V := by
  let A := P.hatMatrix θ
  have hA : (A*A.transpose).PosSemidef := by
    simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.posSemidef_self_mul_conjTranspose A
  have hmap := Programs.Measurable.map_stdGaussian_toEuclideanCLM A
  have hGauss : (Programs.stdPi P.T).map
      (fun z => WithLp.toLp 2 (P.hats θ z)) = multivariateGaussian 0 (A*A.transpose) := by
    rw [← map_pi_eq_stdGaussian,Measure.map_map (by fun_prop) (by fun_prop)] at hmap
    have hE : (⇑(Matrix.toEuclideanCLM (𝕜 := ℝ) (n := Fin P.T) A) ∘ WithLp.toLp 2) =
        (fun z => WithLp.toLp 2 (P.hats θ z)) := by
      funext z
      change Matrix.toEuclideanCLM (𝕜 := ℝ) (n := Fin P.T) A (WithLp.toLp 2 z) = _
      rw [Matrix.toEuclideanCLM_toLp]
      exact congrArg (WithLp.toLp 2) (P.hatMatrix_mulVec θ z)
    rw [hE] at hmap
    exact hmap
  have hm : Measurable (fun z => WithLp.toLp 2 (P.hats θ z)) := by
    simp_rw [← P.hatMatrix_mulVec]
    fun_prop
  have htr := map_trunc hk hA hV hcov
  rw [← hGauss,Measure.map_map (trunc hk).continuous.measurable hm] at htr
  exact htr

/-- The exact population equations determine every entry of the candidate hat covariance. -/
theorem hat_matrix_covariance (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (θ : P.Params)
    (h : P.ApproxEquations ρ θ 0) (r s : Fin P.T) :
    (P.hatMatrix θ*(P.hatMatrix θ).transpose) r s =
      if P.spec.sameClass r s then P.spec.hatScale ρ r *
        ∫ z, P.rowH θ z r*P.rowH θ z s ∂Programs.stdPi P.T
      else 0 := by
  let A := P.hatMatrix θ
  by_cases hrs : P.spec.sameClass r s
  · let k := max r s
    have hkr : P.spec.sameClass k r := by
      rcases le_total r s with he | he
      · simpa only [k,max_eq_right he] using
          (show P.spec.sameClass s r from ⟨hrs.1.symm,hrs.2.symm⟩)
      · simpa only [k,max_eq_left he] using (show P.spec.sameClass r r from ⟨rfl,rfl⟩)
    have hks : P.spec.sameClass k s := by
      rcases le_total r s with he | he
      · simpa only [k,max_eq_right he] using (show P.spec.sameClass s s from ⟨rfl,rfl⟩)
      · simpa only [k,max_eq_left he] using hrs
    have hr : r ∈ insert k (P.same k) := (P.hatMatrix_mem k r).2 ⟨le_max_left _ _,hkr⟩
    have hs : s ∈ insert k (P.same k) := (P.hatMatrix_mem k s).2 ⟨le_max_right _ _,hks⟩
    have ht (u : Fin P.T) (hu : P.spec.sameClass k u) (i : Fin P.T)
        (hi : i ∈ insert k (P.same k)) : A u i = if i ≤ u then θ.a u i else 0 := by
      have hki := ((P.hatMatrix_mem k i).1 hi).2
      have hui : P.spec.sameClass u i := ⟨hu.1.symm.trans hki.1,hu.2.symm.trans hki.2⟩
      simp only [A,hatMatrix,Matrix.of_apply,P.hatMatrix_mem,hui,and_true]
    have hzero (i : Fin P.T) (_ : i ∈ univ) (hi : i ∉ insert k (P.same k)) : A r i*A s i = 0 := by
      have hir : i ∉ insert r (P.same r) := by
        intro hin
        obtain ⟨hle,hri⟩ := (P.hatMatrix_mem r i).1 hin
        exact hi ((P.hatMatrix_mem k i).2 ⟨hle.trans (le_max_left _ _),
          hkr.1.trans hri.1,hkr.2.trans hri.2⟩)
      simp only [A,hatMatrix,Matrix.of_apply,if_neg hir,zero_mul]
    have hh := sub_eq_zero.mp (abs_nonpos_iff.mp (h.1 k r hr s hs))
    have ha : P.spec.hatScale ρ k = P.spec.hatScale ρ r := by
      simp only [Spec.hatScale,Spec.inputClass,hkr.1,hkr.2]
    have hrcl : P.spec.inputClass r = P.spec.inputClass k := by
      simp only [Spec.inputClass,← hkr.1,← hkr.2]
    have hscl : P.spec.inputClass s = P.spec.inputClass k := by
      simp only [Spec.inputClass,← hks.1,← hks.2]
    have hm (z : Fin P.T → ℝ) (u : Fin P.T) (hu : P.spec.inputClass u = P.spec.inputClass k) :
        P.rowH θ (P.mask (P.spec.inputClass k) z) u = P.rowH θ z u :=
      (P.row_class_local θ _ _ u).2 fun j hj => if_pos (hj.trans hu)
    change (A*A.transpose) r s = _
    rw [Matrix.mul_apply,if_pos hrs]
    simp only [Matrix.transpose_apply]
    rw [← sum_subset (subset_univ _) hzero]
    calc
      _ = _ := sum_congr rfl fun i hi => by rw [ht r hkr i hi,ht s hks i hi]
      _ = _ := by rw [hh,ha]; simp only [rowMean,hm _ r hrcl,hm _ s hscl]
  · rw [if_neg hrs,Matrix.mul_apply]
    refine sum_eq_zero fun i _ => ?_
    by_cases hi : i ∈ insert r (P.same r)
    · have hj : i ∉ insert s (P.same s) := by
        intro h'
        have hri := ((P.hatMatrix_mem r i).1 hi).2
        have hsi := ((P.hatMatrix_mem s i).1 h').2
        exact hrs ⟨hri.1.trans hsi.1.symm,hri.2.trans hsi.2.symm⟩
      simp only [Matrix.transpose_apply,hatMatrix,Matrix.of_apply,if_neg hj,mul_zero]
    · simp only [hatMatrix,Matrix.of_apply,if_neg hi,zero_mul]

end TensorEngine.VardimReal.BetaStar.Program
