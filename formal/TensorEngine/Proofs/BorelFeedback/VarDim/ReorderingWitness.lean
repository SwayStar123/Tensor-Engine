import TensorEngine.Proofs.BorelFeedback.VarDim.Directed
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.FrozenReconstruction

open Set Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

/-- Two independent instructions in the dependency graph, but one shared matrix. -/
private def pairProgram (transposeFirst : Bool) : Program (Fin 2) 1 0 where
  mat _ := 0
  tr k := if k = 0 then transposeFirst else !transposeFirst
  source _ := 0
  target _ := 1
  time := Fin.elim0
  ordered := fun i => Fin.elim0 i
  scalar := fun i => Fin.elim0 i
  momentClass := Fin.elim0
  φ _ _ := 1

private def pairTest (b : Bool) (x : Row 2 × Row 0) : ℝ := x.1 (if b then 0 else 1)

private lemma pair_exact (b : Bool) (r : Edge (Fin 2) → ℝ) :
    ExactHyp (pairProgram b) ((pairProgram b).edgeScales r) 2 0 (pairTest b) := by
  let P := pairProgram b
  apply constant_to_exact
  · exact moment_free_constant P _ (fun _ _ => measurable_const)
      (fun _ _ => PolyBounded.const 1) ⟨1, fun _ => one_ne_zero, rfl⟩
  · let i : Fin 2 := if b then 0 else 1
    have hi : P.outputClass i = 0 := by cases b <;> rfl
    have he : P.classTest 0 (pairTest b) = (fun x : Row 2 × Row 0 => x.1 i) := by
      funext x
      exact ite_eq_left (show P.outputClass i = 0 from hi)
    rw [show (pairProgram b).classTest 0 (pairTest b) = _ from he]
    exact h1_parameterFree (measurable_pi_apply i) (by
      refine ⟨1, 1, fun u => ?_⟩
      simpa only [one_mul, pow_one, Real.norm_eq_abs] using
        (norm_le_pi_norm u i).trans (le_add_of_nonneg_left zero_le_one)) _ _

private lemma pair_edges (b : Bool) :
    (pairProgram b).steinEdges 2 = {(pairProgram b).edge 1} := by
  apply Set.ext
  intro e
  constructor
  · rintro ⟨k, hk, ⟨j, hj, _⟩, rfl⟩
    have : k = 1 := by omega
    subst k
    rfl
  · intro he
    have : e = (pairProgram b).edge 1 := he
    subst e
    exact ⟨1, by decide, ⟨0, Nat.zero_lt_one, by cases b <;> rfl⟩, rfl⟩

private lemma pair_average (n : PosProfile (Fin 2)) (W : Draw 1 n) :
    (pairProgram true).average .input n 0 (pairTest true) W =
      (pairProgram false).average .input n 0 (pairTest false) W := by
  let P := pairProgram true
  let Q := pairProgram false
  let X : GenX.InMap := P.paddedWith .input n (fun _ => none)
  let Y : GenX.InMap := Q.paddedWith .input n (fun _ => none)
  have h0 (i : Fin (Width n)) :
      P.run .input n 2 W i 0 = P.run .input n 1 W i (Fin.last 0) :=
    congrFun (congrFun (GenX.gvarsT_restrictD P.mat P.tr X (show 1 ≤ 2 by decide) W) i) (Fin.last 0)
  have hX (i : Fin (Width n)) :
      P.run .input n 1 W i (Fin.last 0) = ClipMom.act P.mat P.tr W 0 (X 0 (P.run .input n 0 W)) i :=
    congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) X (k := 0) W) i
  have hY (i : Fin (Width n)) :
      Q.run .input n 2 W i 1 = ClipMom.act Q.mat Q.tr W 1 (Y 1 (Q.run .input n 1 W)) i :=
    congrFun (ClipMom.gvarsT_last (mat := Q.mat) (tr := Q.tr) Y (k := 1) W) i
  unfold Program.average
  apply winAvg_congr
  intro i _
  change (if P.outputClass 0 = 0 then P.run .input n 2 W i 0 else 0) =
    (if Q.outputClass 1 = 0 then Q.run .input n 2 W i 1 else 0)
  rw [ite_eq_left (show P.outputClass 0 = 0 from rfl), ite_eq_left (show Q.outputClass 1 = 0 from rfl),
    h0, hX, hY]
  rfl

/-- Two topological orders of the disconnected A1 and Aᵀ1 uses exercise different directed boxes. -/
lemma instance_reordering_boxes :
    ∃ (P : Program (Fin 2) 1 0) (f : Row 2 × Row 0 → ℝ) (Q : Reordered P 0 f),
      Q.program.steinEdges 2 ≠ P.steinEdges 2 ∧
      directedBox (Q.program.steinEdges 2) 1 ≠ directedBox (P.steinEdges 2) 1 ∧
      (∀ r ∈ gammaBox (P.steinEdges 2) 1, ExactHyp P (P.edgeScales r) 2 0 f) ∧
      (∀ r ∈ gammaBox (Q.program.steinEdges 2) 1,
        ExactHyp Q.program (Q.program.edgeScales r) 2 0 Q.test) := by
  let Q : Reordered (pairProgram false) 0 (pairTest false) :=
    ⟨pairProgram true, pairTest true, Equiv.refl _, pair_average, fun _ _ j => Fin.elim0 j⟩
  have hbox : directedBox (pairProgram true |>.steinEdges 2) 1 ≠
      directedBox (pairProgram false |>.steinEdges 2) 1 := by
    rw [pair_edges, pair_edges]
    let n : PosProfile (Fin 2) := ⟨![1,2], by
      intro i
      fin_cases i <;> norm_num⟩
    have hn : n ∈ directedBox {(pairProgram true).edge 1} 1 := by
      intro e he
      have : e = (pairProgram true).edge 1 := he
      subst e
      change ((1 : ℕ) : ℝ) ≤ 1 * ((2 : ℕ) : ℝ)
      norm_num
    intro he
    rw [he] at hn
    have hh := hn _ (Set.mem_singleton _)
    change ((2 : ℕ) : ℝ) ≤ 1 * ((1 : ℕ) : ℝ) at hh
    norm_num at hh
  exact ⟨pairProgram false, pairTest false, Q, fun h => hbox (congrArg (fun E => directedBox E 1) h),
    hbox, fun r _ => pair_exact false r, fun r _ => pair_exact true r⟩

end TensorEngine.BorelFeedback.VarDim
