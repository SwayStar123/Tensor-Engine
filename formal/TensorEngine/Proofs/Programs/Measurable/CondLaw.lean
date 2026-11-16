/- The finite-width conditional law of a projected innovation coordinate (P76 (2.9), §5.6; gap G5a).

   On ρ ⊗ N(0, I_n) (a prefix f ~ ρ and a fresh column e), a functional ζ = Σ_l e_l w_l(f) whose weights have unit
   norm for every prefix is N(0, 1) and independent of the prefix (`indep_unit_functional`). For an orthogonal
   projection P with P_ii < 1, the i-th row of the standardised projector D^{-1/2}(I − P) has unit norm
   (`sum_projStd_sq`), and ((I − P)e)_i = √(1 − P_ii) (D^{-1/2}(I − P)e)_i (`projStd_row_scale`): the instance
   ζ_i = ((I − P_U)e)_i/√(1 − ℓ_i) of `restricted_ac_step`. -/
import TensorEngine.Proofs.Programs.Measurable.Projected
import TensorEngine.Proofs.Programs.Stability.Tail
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Matrix Finset

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section Indep

variable {β : Type*} [MeasurableSpace β] {n : ℕ} (ρ : Measure β) [IsProbabilityMeasure ρ] {w : β → Fin n → ℝ}

instance : IsProbabilityMeasure (stdPi n) := by
  unfold stdPi
  infer_instance

/-- The functional Σ_l e_l w_l(f) of the prefix f and the fresh column e. -/
def unitFun (w : β → Fin n → ℝ) (p : β × (Fin n → ℝ)) : ℝ := ∑ l, p.2 l * w p.1 l

lemma measurable_unitFun (hw : Measurable w) : Measurable (unitFun w) :=
  Finset.measurable_sum _ fun l _ =>
    ((measurable_pi_apply l).comp measurable_snd).mul ((measurable_pi_apply l).comp (hw.comp measurable_fst))

/-- (f, ζ) has law ρ ⊗ N(0, 1) when every weight vector has unit norm. -/
lemma map_prod_unitFun (hw : Measurable w) (hu : ∀ f, ∑ l, w f l ^ 2 = 1) :
    (ρ.prod (stdPi n)).map (fun p => (p.1, unitFun w p)) = ρ.prod (gaussianReal 0 1) := by
  have hid : (ρ.prod (gaussianReal 0 1)) = (ρ.prod (gaussianReal 0 1)).map fun p => (p.1, p.2) := by
    rw [show (fun p : β × ℝ => (p.1, p.2)) = id from rfl, Measure.map_id]
  rw [hid]
  refine map_prod_congr ρ _ _ (measurable_fst.prodMk (measurable_unitFun hw)) (by fun_prop) fun f => ?_
  have hl : Measurable fun e : Fin n → ℝ => ∑ l, e l * w f l := by fun_prop
  change (stdPi n).map (Prod.mk f ∘ fun e => ∑ l, e l * w f l) = (gaussianReal 0 1).map (Prod.mk f)
  rw [← Measure.map_map measurable_prodMk_left hl]
  unfold stdPi
  rw [Stab.map_sum_gaussian, hu f, Real.toNNReal_one]

/-- **The innovation functional is N(0, 1) and independent of the prefix**: under ρ ⊗ N(0, I_n),
    ζ = Σ_l e_l w_l(f) with Σ_l w_l(f)² = 1 for every prefix f. -/
theorem indep_unit_functional (hw : Measurable w) (hu : ∀ f, ∑ l, w f l ^ 2 = 1) :
    IndepFun Prod.fst (unitFun w) (ρ.prod (stdPi n)) ∧
      (ρ.prod (stdPi n)).map (unitFun w) = gaussianReal 0 1 := by
  have hmap := map_prod_unitFun ρ hw hu
  have hζ : (ρ.prod (stdPi n)).map (unitFun w) = gaussianReal 0 1 := by
    have h := congrArg (Measure.map Prod.snd) hmap
    rwa [Measure.map_map measurable_snd (measurable_fst.prodMk (measurable_unitFun hw)), Measure.map_snd_prod,
      measure_univ, one_smul] at h
  refine ⟨?_, hζ⟩
  rw [indepFun_iff_map_prod_eq_prod_map_map measurable_fst.aemeasurable (measurable_unitFun hw).aemeasurable,
    hζ, Measure.map_fst_prod, measure_univ, one_smul]
  exact hmap

end Indep

section Row

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {P : Matrix ι ι ℝ}

/-- A row of D^{-1/2}(I − P) has unit norm when P is an orthogonal projection and P_ii < 1. -/
theorem sum_projStd_sq (hs : Pᵀ = P) (hP : P * P = P) {i : ι} (hlev : P i i < 1) :
    ∑ l, projStd P i l ^ 2 = 1 := by
  rw [← projCorr_diag hlev, ← projStd_mul_transpose hs hP, mul_apply]
  exact sum_congr rfl fun l _ => by rw [transpose_apply, sq]

/-- ((I − P)e)_i = √(1 − P_ii) (D^{-1/2}(I − P)e)_i when P_ii < 1. -/
theorem projStd_row_scale {i : ι} (hlev : P i i < 1) (e : ι → ℝ) :
    ((1 - P) *ᵥ e) i = √(1 - P i i) * (projStd P *ᵥ e) i := by
  have h : 0 < √(1 - P i i) := Real.sqrt_pos.2 (sub_pos.2 hlev)
  rw [projStd, ← mulVec_mulVec, mulVec_diagonal, projScale, ← mul_assoc, mul_inv_cancel₀ h.ne', one_mul]

end Row

end TensorEngine.Programs.Measurable
