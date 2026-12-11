import TensorEngine.Proofs.BorelFeedback.VarDim.Companion
import TensorEngine.Proofs.BorelFeedback.VarDim.ClassFactor
import TensorEngine.Proofs.BorelFeedback.VarDim.Counterexamples

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Reuse C1's scalar block and first gates in a rectangular lift of the exact witness. -/
def rectWitness : Program (Fin 2) 1 1 where
  toProgram := {BorelFeedback.c1 with
    tr := fun k => decide (k = 2)
    φ := fun k x => if h : 2 ≤ k then
      (1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩) * eg x.1 0 else BorelFeedback.c1.φ k x}
  source _ := 0
  target _ := 1
  momentClass _ := 1

/-- Reuse C1b's scalar block, with a dead reuse followed by a fresh rectangular read. -/
def rectDeadWitness : Program (Fin 2) 2 1 where
  toProgram := {BorelFeedback.c1b with
    mat := fun k => if k < 2 then 0 else 1
    φ := fun k x => if h : 1 ≤ k then
      if k = 1 then 1 + x.2 ⟨0,h⟩ * eg x.1 0 else eg x.1 0 + eg x.1 1
      else BorelFeedback.c1b.φ k x}
  source _ := 0
  target m := if m = 0 then 0 else 1
  momentClass _ := 0

/-- The repaired hybrid witness has a genuine dead step, not just an exact partition. -/
lemma instance_dead_hybrid :
    ∀ r ∈ ratioBox 2,
    let p := rectDeadWitness.balanced r
    ∃ b, ExactCore rectDeadWitness p 3 {1} b ∧
      rectDeadWitness.integrands (fun _ => rectDeadWitness.osc p {1} b) 3 ∧
      rectDeadWitness.osc p {1} b (rectDeadWitness.classTest 1 (fun x : Row 3 × Row 1 => x.1 2)) ∧
      rectDeadWitness.pivot p 1 = 0 ∧ 0 < rectDeadWitness.pivot p 2 := by
  sorry

/-- The forward variant multiplies the third constant vector by a feedback scalar. -/
def controlledWitness : Program (Fin 2) 1 1 :=
  {rectWitness with toProgram := {rectWitness.toProgram with
    tr := fun _ => false
    φ := fun k x => if h : 2 ≤ k then 1 + x.2 ⟨0, by
        change 1 ≤ k
        omega⟩ else 1}}

abbrev rectTest : Row 3 × Row 1 → ℝ := (fun x : Row 3 × Row 1 => x.1 2)

/-- Positive/zero/positive pivots make the exact, restricted, hybrid, and rank-free instances nonvacuous. -/
lemma instance_balanced_feedback :
    ∀ r ∈ ratioBox 2,
    let p := rectWitness.balanced r
    ExactHyp rectWitness p 3 0 rectTest ∧ HybridHyp rectWitness p 3 0 rectTest ∧
    ConstantHyp rectWitness p 3 ∧ RestrictedHyp rectWitness p 3 ∧
    rectWitness.zeroOsc p (rectWitness.classTest 0 rectTest) ∧ RankFreeHyp rectWitness p 3 0 rectTest ∧
    0 < rectWitness.pivot p 0 ∧ rectWitness.pivot p 1 = 0 ∧ 0 < rectWitness.pivot p 2 := by
  sorry

/-- The duplicate first input persists exactly, so the rank events have full mass on a genuine box. -/
lemma instance_box_rank :
    ConstantZeros rectWitness 3 2 ∧
    (∀ n, rectWitness.rankEvent (rectWitness.balanced 1) .source n 3 = Set.univ) ∧
    DominatesLocally rectWitness (allDraws 1) 3 2 ∧ FloorNonvanishing (C := Fin 2) (allDraws 1) 2 := by
  sorry

/-- The forward controlled instance has scalar feedback rather than just a frozen Gaussian column. -/
lemma instance_controlled :
    CtrlHyp controlledWitness 1 rectTest unitScales ∧ (∀ k < 3, controlledWitness.tr k = false) ∧
    0 < controlledWitness.pivot unitScales 0 ∧ controlledWitness.globalPoly 3 := by
  sorry

/-- Freeze the rectangular exact witness to get an explicitly nonzero moment-free instance. -/
abbrev momentFreeWitness := rectWitness.frozen (rectWitness.balanced 1)

/-- The same frozen gates certify the positive and zero pivots in the two-scale null theorem. -/
lemma instance_momentfree :
    MomentFreeRegular momentFreeWitness ∧
    0 < momentFreeWitness.pivot unitScales 0 ∧ momentFreeWitness.pivot unitScales 1 = 0 := by
  sorry

/-- Both Convention-II box hypotheses are satisfied by the rectangular Gaussian feedback witness. -/
lemma instance_directed_feedback :
    (∀ g ∈ gammaBox (rectWitness.steinEdges 3) 2,
      ExactHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest ∧
      ConstantHyp rectWitness (rectWitness.edgeScales g) 3) ∧
    ∀ g ∈ gammaBox (rectWitness.allEdges 3) 2,
      RankFreeHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest := by
  sorry

/-- The directed companion of a forward/transpose pair has an actual vanishing-variance boundary. -/
lemma instance_companion :
    (∀ σ ∈ sigmaBox rectWitness 3 2, CompanionHyp rectWitness 0 rectTest σ) ∧
    ((0 : Fin 1 → ℝ) ∈ sigmaBox rectWitness 3 2) := by
  sorry

/-- A seeded Gaussian column whose scale actually uses the deterministic initial scalar. -/
def seededWitness : Program (Fin 2) 1 1 :=
  {controlledWitness with toProgram := {controlledWitness.toProgram with
    time := fun _ => 0
    ordered := fun _ _ _ => le_rfl
    scalar := fun _ => .map fun _ => 1
    φ := fun _ x => x.2 ⟨0, Nat.zero_le _⟩}}

lemma instance_initial_scalars :
    let η := fun n : PosProfile (Fin 2) => fun _ : Fin 1 => some (1 + (minDim n.1 : ℝ)⁻¹)
    let p := unitScales
    let F := comap (fun n : PosProfile (Fin 2) => minDim n.1) atTop
    InitialScalars seededWitness η (fun _ => some 1) F ∧ ActiveLimits seededWitness .input p F 1 ∧
      ExactHyp (seededWitness.seeded (fun _ => some 1)) p 1 1 (fun x => x.1 0) ∧
      0 < (seededWitness.seeded (fun _ => some 1)).pivot p 0 := by
  sorry

/-- A two-use usage graph contains a direct Stein edge and its smallest refocusing tree. -/
def directUsage : Usage (Fin 2) 1 where
  skeleton := {momentFreeWitness with toProgram := {momentFreeWitness.toProgram with tr := fun k => decide (k = 1)}}
  reads k := if k = 1 then {0} else ∅
  causal := by
    intro k j hj
    by_cases hk : k = 1
    · subst k
      simp at hj
      subst j
      exact ⟨Nat.zero_lt_one, rfl⟩
    · simp [hk] at hj

lemma instance_necessity :
    directUsage.Opp 0 1 ∧ 0 ∈ directUsage.reads 1 ∧ Nonempty (Refocusing directUsage 1 0) := by
  sorry

/-- Matrix-orientation diagram A, B, C, Cᵀ, D, Dᵀ, Bᵀ, Aᵀ on classes a=0, x=1. -/
def erratumProgram : Program (Fin 2) 4 0 where
  mat k := if k = 0 ∨ k = 7 then 0 else if k = 1 ∨ k = 6 then 1
    else if k = 2 ∨ k = 3 then 2 else 3
  tr k := decide (k = 3 ∨ k = 5 ∨ k = 6 ∨ k = 7)
  source m := if m = 2 ∨ m = 3 then 1 else 0
  target m := if m = 1 then 1 else 0
  time := Fin.elim0
  ordered := fun i => Fin.elim0 i
  scalar := fun i => Fin.elim0 i
  φ := fun k x => if k = 0 then 1 else eg x.1 (k-1)
  momentClass := Fin.elim0

/-- Refocusing self-loop erratum: a positive exponent need not make its own edge ratio diverge. -/
theorem refocusing_self_loop_erratum :
    ∃ (U : Usage (Fin 2) 4) (T : Refocusing U 7 0),
      U.skeleton = erratumProgram ∧ U.skeleton.edge 7 = (0,0) ∧
      Refocusing.exponent U T 0 = 1 ∧
      (∀ j, Refocusing.monomial U T (wideClass 0 j) = √((j : ℝ)+1)) ∧
      (∀ j, ((wideClass (0 : Fin 2) j).1 0 : ℝ) / (wideClass (0 : Fin 2) j).1 0 = 1) := by
  sorry

/-- Two topological orders of the disconnected A1 and Aᵀ1 uses exercise different directed boxes. -/
lemma instance_reordering_boxes :
    ∃ (P : Program (Fin 2) 1 0) (f : Row 2 × Row 0 → ℝ) (Q : Reordered P 0 f),
      Q.program.steinEdges 2 ≠ P.steinEdges 2 ∧
      directedBox (Q.program.steinEdges 2) 1 ≠ directedBox (P.steinEdges 2) 1 ∧
      (∀ r ∈ gammaBox (P.steinEdges 2) 1, ExactHyp P (P.edgeScales r) 2 0 f) ∧
      (∀ r ∈ gammaBox (Q.program.steinEdges 2) 1,
        ExactHyp Q.program (Q.program.edgeScales r) 2 0 Q.test) := by
  sorry

/-- A positive-probability but nonuniversal rank event on an actual feedback program. -/
lemma instance_nontrivial_rank_event :
    ∃ (P : Program (Fin 2) 2 1) (f : Row 3 × Row 1 → ℝ),
      ConstantZeros P 3 2 ∧
      (∀ r ∈ ratioBox 2, RestrictedHyp P (P.balanced r) 3 ∧
        P.zeroOsc (P.balanced r) (P.classTest 0 f)) ∧
      ∀ n ∈ widthBox 2, 2 ≤ n.1 0 →
        matsLaw 2 (Width n) (P.rankEvent (P.balanced 1) .source n 3) = 1/2 := by
  sorry

end TensorEngine.BorelFeedback.VarDim
