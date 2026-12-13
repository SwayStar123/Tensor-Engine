import Mathlib.Probability.IdentDistrib
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators
import TensorEngine.Proofs.Programs.UsedOnce
import TensorEngine.Proofs.WidthRegion.Law

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.WidthRegion

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward

/-- Class 0 has width a, class 1 width b. Only the transpose reads the forward column. -/
def twoUseUsage (h : ℝ → ℝ) : Usage (Fin 2) 1 where
  skeleton := {
    mat := fun _ => 0
    source := fun _ => 1
    target := fun _ => 0
    tr := fun k => decide (k = 1)
    time := Fin.elim0
    ordered := fun {i} => Fin.elim0 i
    scalar := fun j => Fin.elim0 j
    momentClass := Fin.elim0
    φ := fun k x => if k = 1 then h (eg x.1 0) else 1 }
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    split_ifs at hj with hk
    · subst k
      obtain rfl := Finset.mem_singleton.mp hj
      exact ⟨Nat.zero_lt_one, rfl⟩
    · exact (Finset.notMem_empty j hj).elim

abbrev twoUseProgram (h : ℝ → ℝ) := (twoUseUsage h).skeleton

variable {h f v : ℝ → ℝ} (n : PosProfile (Fin 2))

lemma twoUse_gate_one (h : ℝ → ℝ) (u : Row 1) (t : Row 0) :
    (twoUseProgram h).gate 1 u t = h (u 0) := by
  change h (if (0 : Fin 2) = 0 then u 0 else 0) = _
  rw [ite_eq_left rfl]

lemma twoUse_borel (hh : Measurable h) : (twoUseProgram h).jointBorel 2 := by
  apply moment_free_borel
  intro k hk
  interval_cases k
  · exact measurable_const (a := (1 : ℝ))
  · simp only [twoUse_gate_one]
    exact hh.comp (measurable_pi_apply 0)

/-- Read column c on its own active window after both instructions have run. -/
def activeColumn (h : ℝ → ℝ) (n : PosProfile (Fin 2)) (c : Fin 2) (W : Draw 1 n) : Row (n.1 c) :=
  fun i => (twoUseProgram h).run .input n 2 W (Fin.castLE (le_outerWidth n.1 c) i) c

private def crop (h : ℝ → ℝ) (n : PosProfile (Fin 2)) (W : Draw 1 n) (ij : Fin (n.1 0) × Fin (n.1 1)) :=
  activeMatrix (twoUseProgram h) n 0 W ij.1 ij.2

private lemma forward_eq (h : ℝ → ℝ) (W : Draw 1 n) (i : Fin (n.1 0)) :
    (twoUseProgram h).run .input n 1 W (Fin.castLE (le_outerWidth n.1 0) i) 0 =
      firstUse (n.1 1) (crop h n W) i := by
  refine (window_run_active_last (twoUseProgram h) .input n 0 W i).trans ?_
  change √((n.1 1 : ℝ)⁻¹) * (∑ j : Fin (n.1 1), crop h n W (i, j) * 1) = _
  simp only [mul_one, firstUse, Real.sqrt_inv, div_eq_inv_mul]

private lemma activeColumns_eq (h : ℝ → ℝ) (W : Draw 1 n) :
    (activeColumn h n 0 W, activeColumn h n 1 W) =
      (firstUse (n.1 1) (crop h n W), secondUse h (crop h n W)) := by
  let P := twoUseProgram h
  apply Prod.ext
  · funext i
    refine Eq.trans ?_ (forward_eq n h W i)
    exact congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr (P.paddedWith .input n (fun _ => none))
      (show 1 ≤ 2 by decide) W) (Fin.castLE (le_outerWidth n.1 0) i)) 0
  · funext j
    refine (window_run_active_last P .input n 1 W j).trans ?_
    change √((n.1 0 : ℝ)⁻¹) * (∑ i : Fin (n.1 0), crop h n W (i, j) *
      (twoUseProgram h).gate 1 ((twoUseProgram h).run .input n 1 W (Fin.castLE (le_outerWidth n.1 0) i))
        (P.scalars n (P.run .input n 1 W))) = secondUse h (crop h n W) j
    simp only [twoUse_gate_one, forward_eq, secondUse, Real.sqrt_inv, div_eq_inv_mul]

/-- The two active columns jointly have the flat model's law, with the same rectangle in both uses. -/
theorem two_use_program_law (hh : Measurable h) :
    IdentDistrib (fun W => (activeColumn h n 0 W, activeColumn h n 1 W))
      (fun ω => (firstUse (n.1 1) ω, secondUse h ω))
      (matsLaw 1 (Width n)) (stdG (Fin (n.1 0) × Fin (n.1 1))) := by
  have hc : IdentDistrib (crop h n) id (matsLaw 1 (Width n)) (stdG (Fin (n.1 0) × Fin (n.1 1))) := by
    refine ⟨(measurable_pi_iff.2 fun ij => measurable_pi_apply
      (activeMatrixIndex (twoUseProgram h) n 0 ij.1 ij.2)).aemeasurable, aemeasurable_id, ?_⟩
    rw [Measure.map_id]
    exact stdG_map_comp (activeMatrixIndex_injective (twoUseProgram h) n 0)
  rw [funext (activeColumns_eq n h)]
  exact hc.comp (measurable_firstUse.prodMk (measurable_secondUse hh))

/-- Each class sees just its own column in the masked terminal row. -/
def columnTest (c : Fin 2) (f : ℝ → ℝ) (x : Row 2 × Row 0) := f (x.1 c)

lemma twoUse_mask (h : ℝ → ℝ) (c : Fin 2) (u : Row 2) : (twoUseProgram h).mask c u c = u c := by
  have hc : (twoUseProgram h).outputClass c = c := by fin_cases c <;> rfl
  simp only [Program.mask, hc, ite_true]

private lemma average_eq (h : ℝ → ℝ) (c : Fin 2) (f : ℝ → ℝ) (W : Draw 1 n) :
    (twoUseProgram h).average .input n c (columnTest c f) W =
      (∑ i, f (activeColumn h n c W i)) / n.1 c := by
  simp only [Program.average, columnTest, twoUse_mask, winAvg_eq (le_outerWidth n.1 c),
    activeColumn, div_eq_inv_mul]

/-- Joint law of both terminal class averages for arbitrary Borel tests. -/
theorem two_use_average_law (hh : Measurable h) (hf : Measurable f) (hv : Measurable v) :
    IdentDistrib (fun W => ((twoUseProgram h).average .input n 0 (columnTest 0 f) W,
      (twoUseProgram h).average .input n 1 (columnTest 1 v) W))
      (fun ω => ((∑ i, f (firstUse (n.1 1) ω i)) / n.1 0, (∑ j, v (secondUse h ω j)) / n.1 1))
      (matsLaw 1 (Width n)) (stdG (Fin (n.1 0) × Fin (n.1 1))) := by
  simp only [average_eq]
  exact (two_use_program_law n hh).comp (u := fun p =>
    ((∑ i, f (p.1 i)) / n.1 0, (∑ j, v (p.2 j)) / n.1 1)) (by fun_prop)

end TensorEngine.WidthRegion
