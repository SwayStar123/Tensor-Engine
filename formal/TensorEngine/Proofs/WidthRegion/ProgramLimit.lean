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

private lemma polyBounded_gate (hh : PolyBdd h) : PolyBounded fun u : Row 1 => h (u 0) := by
  obtain ⟨-, C, q, hC⟩ := hh
  refine ⟨2 * |C|, q, fun u => ?_⟩
  have hu : |u 0| ≤ ‖u‖ := norm_le_pi_norm u 0
  have h1 : 1 + |u 0| ^ q ≤ 2 * (1 + ‖u‖) ^ q := by
    have := pow_le_pow_left₀ (abs_nonneg _) (show |u 0| ≤ 1 + ‖u‖ by linarith) q
    have := one_le_pow₀ (show 1 ≤ 1 + ‖u‖ by linarith [norm_nonneg u]) (n := q)
    linarith
  calc |h (u 0)| ≤ C * (1 + |u 0| ^ q) := hC _
    _ ≤ |C| * (1 + |u 0| ^ q) := mul_le_mul_of_nonneg_right (le_abs_self C) (by positivity)
    _ ≤ |C| * (2 * (1 + ‖u‖) ^ q) := mul_le_mul_of_nonneg_left h1 (abs_nonneg C)
    _ = 2 * |C| * (1 + ‖u‖) ^ q := by ring

/-- At every profile the transpose centre includes the Stein shift, even at zero innovation variance. -/
theorem two_use_limit_b (hh : PolyBdd h) (hv : Measurable v) :
    (twoUseProgram h).realLimit (twoUseScales h n) 1 (columnTest 1 v) =
      centre h v (√((n.1 0 : ℝ) / n.1 1)) := by
  let P := twoUseProgram h
  let p := twoUseScales h n
  have hB := twoUse_borel hh.1
  have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 2)
  have hg : ∀ i < 2, PolyBounded (P.freeze p i) := by
    intro i hi
    interval_cases i
    · exact PolyBounded.const 1
    · exact (funext fun u => twoUse_gate_one u _ : P.freeze p 1 = fun u => h (u 0)) ▸ polyBounded_gate hh
  obtain ⟨-, hq, hm⟩ := unit_return_gate (g := h) hB hg (by decide : 1 < 2) rfl (fun _ => rfl)
    (fun u => twoUse_gate_one u _) hh.1 rfl
  have hσ : p.σ 1 = 1 := rfl
  have hq' : P.pivot p 1 = varCoeff h := by
    rw [hq, hσ, one_pow, one_mul]
    rfl
  have hm' : ∀ u, meanStar P.mat P.tr p.σ (P.freeze p) p.γ (P.pop p 1).law u =
      √((n.1 0 : ℝ) / n.1 1) * meanCoeff h := fun u => by
    rw [hm u, hσ, mul_one, return_ratio]
    rfl
  simp only [Program.realLimit, columnTest, twoUse_mask]
  rw [centre_eq_psi, psi_eq _ _ _ hv, Real.coe_sqrt, Real.coe_toNNReal _ (varCoeff_nonneg h)]
  exact last_integral hB (by decide : 1 < 2) hm' hq' hv

end TensorEngine.WidthRegion
