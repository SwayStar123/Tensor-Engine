import TensorEngine.Proofs.BorelFeedback.VarDim.ReturnPopulation
import TensorEngine.Proofs.WidthRegion.Program
import TensorEngine.Proofs.WidthRegion.Rates

open Finset MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.WidthRegion

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

/-- Convention II: unit input scales and the profile ratios on the program's Stein edges. -/
def twoUseScales (h : ℝ → ℝ) (n : PosProfile (Fin 2)) : Scales :=
  let P := twoUseProgram h
  P.edgeScales (edgeRatios (P.steinEdges 2) n)

variable {h f v : ℝ → ℝ} (n : PosProfile (Fin 2))

private lemma return_ratio (h : ℝ → ℝ) : (twoUseScales h n).γ 1 = √((n.1 0 : ℝ) / n.1 1) := by
  let P := twoUseProgram h
  have he : P.edge 1 ∈ P.steinEdges 2 := ⟨1, by decide, ⟨0, by decide, rfl⟩, rfl⟩
  change edgeRatios (P.steinEdges 2) n (P.edge 1) = _
  rw [edgeRatios, ite_eq_left he]
  rfl

/-- Appending the transpose leaves the first column standard normal. -/
theorem two_use_limit_a (hh : Measurable h) (hf : Measurable f) :
    (twoUseProgram h).realLimit (twoUseScales h n) 0 (columnTest 0 f) = ∫ z, f z ∂gaussianReal 0 1 := by
  let P := twoUseProgram h
  let p := twoUseScales h n
  have hprefix := population_window_restrRow (p := p) (twoUse_borel hh) (show 1 ≤ 2 by decide) le_rfl
  have hm : Measurable (fun u : Row 1 => f (u 0)) := hf.comp (measurable_pi_apply 0)
  simp only [Program.realLimit, columnTest, twoUse_mask]
  refine Eq.trans ?_ (first_unit_integral P p (fun _ => rfl) rfl hm)
  rw [← hprefix, integral_map (GenX.measurable_restrRow _).aemeasurable hm.aestronglyMeasurable]
  rfl

/-- The sole opposite regressor is the constant 1, with unit Gram and no same-class subtraction. -/
private lemma return_parameters (hh : Measurable h) :
    let P := twoUseProgram h
    let p := twoUseScales h n
    P.pivot p 1 = varCoeff h ∧
      ∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u =
        √((n.1 0 : ℝ) / n.1 1) * meanCoeff h := by
  intro P p
  let μ := (P.pop p 1).law
  let φ := P.freeze p
  have : IsProbabilityMeasure μ := population_probability (twoUse_borel hh) (by decide : 1 ≤ 2)
  have h0 (u : Row 1) : inp p.σ φ 1 0 u = 1 := one_mul 1
  have hΓ : popGram p.σ φ μ 0 0 = 1 := by simp [popGram, h0]
  have hne : cls P.mat P.tr 0 ≠ cls P.mat P.tr 1 := by
    exact fun he => Bool.false_ne_true ((cls_eq_iff P.mat P.tr).1 he).2
  have hop : cls P.mat P.tr 0 = oppClass P.mat P.tr 1 := rfl
  have hs : retained P.mat P.tr p.σ φ μ (cls P.mat P.tr 1) = ∅ := by
    simp [retained, range_one, hne]
  have ho : retained P.mat P.tr p.σ φ μ (oppClass P.mat P.tr 1) = {0} := by
    simp [retained, range_one, hop, cholRec_diag, hΓ]
  have hr (u : Row 1) : resStar P.mat P.tr p.σ φ μ u = h (u 0) := by
    rw [resStar, hs, sum_empty, sub_zero]
    change 1 * (twoUseProgram h).gate 1 u _ = _
    rw [one_mul, twoUse_gate_one]
  have hm : Measurable (fun u : Row 1 => h (u 0)) := hh.comp (measurable_pi_apply 0)
  constructor
  · change qStar P.mat P.tr p.σ φ μ = _
    simp only [qStar, hr]
    exact first_unit_integral P p (fun _ => rfl) rfl (hm.pow_const 2)
  have hGram : gramMat (popGram p.σ φ μ) {0} = 1 := by
    ext i j
    rw [Subsingleton.elim j i, Matrix.one_apply_eq]
    exact (congrArg (fun t => popGram p.σ φ μ t t) (mem_singleton.mp i.2)).trans hΓ
  have hd : dStar P.mat P.tr p.σ φ p.γ μ 0 = p.γ 1 * meanCoeff h := by
    rw [dStar, ho, solveMat, dite_eq_left (mem_singleton_self 0), hGram, inv_one, Matrix.one_mulVec]
    simp only [hr]
    exact congrArg (p.γ 1 * ·) (first_unit_integral P p (fun _ => rfl) rfl ((measurable_pi_apply 0).mul hm))
  intro u
  change meanStar P.mat P.tr p.σ φ p.γ μ u = _
  rw [meanStar, hs, sum_empty, zero_add, ho, sum_singleton, hd, h0, mul_one, return_ratio]

/-- At every profile the transpose centre includes the Stein shift, even at zero innovation variance. -/
theorem two_use_limit_b (hh : Measurable h) (hv : Measurable v) :
    (twoUseProgram h).realLimit (twoUseScales h n) 1 (columnTest 1 v) =
      centre h v (√((n.1 0 : ℝ) / n.1 1)) := by
  have hB := twoUse_borel hh
  have : IsProbabilityMeasure ((twoUseProgram h).pop (twoUseScales h n) 1).law :=
    population_probability hB (by decide : 1 ≤ 2)
  obtain ⟨hq, hm⟩ := return_parameters n hh
  simp only [Program.realLimit, columnTest, twoUse_mask]
  rw [centre_eq_psi, psi_eq _ _ _ hv, Real.coe_sqrt, Real.coe_toNNReal _ (varCoeff_nonneg h)]
  exact last_integral hB (by decide : 1 < 2) hm hq hv

end TensorEngine.WidthRegion
