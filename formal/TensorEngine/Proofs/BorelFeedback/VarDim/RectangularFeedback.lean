import TensorEngine.Proofs.BorelFeedback.VarDim.OscillationNorm
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectedGeometry
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic
import TensorEngine.Proofs.BorelFeedback.VarDim.RectangularRepeat
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowContinuity

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable

abbrev rectTest : Row 3 × Row 1 → ℝ := (fun x : Row 3 × Row 1 => x.1 2)

/-- The second moment with a unit offset gives a positive diagnostic even on a singular law. -/
def energyRead {K L : ℕ} (i : Fin K) (x : Row K × Row L) : ℝ := 1 + x.1 i ^ 2

section Energy

variable {C : Type} [DecidableEq C] [Fintype C] [Nonempty C] {M L K : ℕ}
    {P : Program C M L} {p : Scales} {q : StagePolicy L} {c : C} {i : Fin K}

lemma energy_growth (i : Fin K) : PolyBounded (fun u : Row K => 1 + u i ^ 2) := by
  have h : PolyBounded (fun u : Row K => u i) := by
    simpa [eg] using (polyBounded_eg (k := K) i.val)
  simpa only [sq] using (PolyBounded.const 1).add (h.mul h)

omit [Fintype C] [Nonempty C] in
lemma energy_h1 (hi : P.outputClass i = c) :
    H1 (P.pop p K).law (P.pop p K).θ (P.classTest c (energyRead i)) := by
  have he : P.classTest c (energyRead i) = (fun x : Row K × Row L => 1 + x.1 i ^ 2) := by
    funext x
    simp only [Program.classTest, energyRead, Program.mask, hi, ite_true]
  rw [he]
  exact h1_parameterFree (measurable_const.add ((measurable_pi_apply i).pow_const 2)) (energy_growth i) _ _

lemma energy_limit (h : Valid P p q K) (hi : P.outputClass i = c) :
    1 ≤ P.realLimit p c (energyRead i) := by
  have : IsProbabilityMeasure (P.pop p K).law := population_probability (valid_jointBorel h) le_rfl
  have hm : Measurable (fun u : Row K => 1 + u i ^ 2) := by fun_prop
  have hg := (valid_polynomial_population h le_rfl).integrable hm.aestronglyMeasurable (energy_growth i)
  simp only [Program.realLimit, energyRead, Program.mask, hi, ite_true]
  simpa using integral_mono (integrable_const (1 : ℝ)) hg
    (fun u => le_add_of_nonneg_right (sq_nonneg (u i)))

lemma exact_energy_limit (h : ExactHyp P p K c (energyRead i)) (hi : P.outputClass i = c) :
    1 ≤ P.realLimit p c (energyRead i) := by
  obtain ⟨dead,b,he,ha,_⟩ := comp_to_hybrid h
  exact energy_limit (q := .hybrid dead b) ⟨he,ha⟩ hi

omit [Fintype C] [Nonempty C] in
lemma energy_osc {dead : Set ℕ} {b : Coefficients L} (hm : PolyMoments (P.reducedLaw p K))
    (h : P.osc p dead b (P.classTest c (fun x : Row K × Row L => x.1 i))) :
    P.osc p dead b (P.classTest c (energyRead i)) :=
  ⟨measurable_const.add (h.1.pow_const 2), oscillation_add (oscillation_const _ 1) (oscillation_pow hm h.2 2)⟩

end Energy

private lemma rect_instructions : rectWitness.jointBorel 3 ∧
    ∀ p : Scales, ∀ k < 3, PolyBounded (rectWitness.freeze p k) := by
  refine ⟨⟨⟨?_,?_⟩,fun _ => trivial⟩,?_⟩
  · intro k hk
    interval_cases k
    · exact measurable_const
    · exact measurable_const
    · change Measurable (fun x : Row 2 × Row 1 => (1 + x.2 0) * x.1 0)
      fun_prop
  · intro j
    change Measurable (fun x : Row 1 × Row 1 => x.1 0)
    fun_prop
  · intro p k hk
    interval_cases k
    · exact PolyBounded.const 1
    · exact PolyBounded.const 1
    · exact (PolyBounded.const (1 + (rectWitness.pop p 2).θ 0)).mul (polyBounded_eg 0)

/-- Only the orientation multipliers, not the Stein ratios, enter this admission check. -/
private lemma rect_admission (p : Scales) (hs : ClassScales rectWitness p)
    (h0 : p.σ 0 = 1) (h1 : p.σ 1 = 1) (h2 : 0 < p.σ 2) :
    ExactHyp rectWitness p 3 0 rectTest ∧ ConstantHyp rectWitness p 3 ∧
    RestrictedHyp rectWitness p 3 ∧ rectWitness.zeroOsc p (rectWitness.classTest 0 rectTest) ∧
    RankFreeHyp rectWitness p 3 0 rectTest := by
  let P := rectWitness
  have hB := rect_instructions.1
  have hg := rect_instructions.2 p
  have hreg : P.scalarRegular p 3 := ⟨fun _ => (by decide : 1 ≤ 3),fun _ => trivial⟩
  have hi (k : ℕ) (hk : k < 3) :
      HCont 1 (P.pop p k).law (P.pop p k).θ (fun x => P.gate k x.1 x.2) := by
    interval_cases k
    · exact hcont_const _ _ 1 _
    · exact hcont_const _ _ 1 _
    · let θ := (P.pop p 2).θ
      have hh := hcont_affine_coord (polynomial_population hB hg (by decide : 2 ≤ 3)) θ 0 0
        (g := fun t => 1+t 0) (by fun_prop) (by
          intro t
          simpa only [add_sub_add_left_eq_sub,Pi.sub_apply,Real.norm_eq_abs] using norm_le_pi_norm (t-θ) 0)
      simp only [zero_add] at hh
      exact hh
  have hm : HCont 2 (P.pop p 1).law (P.pop p 1).θ (fun x => x.1 0) := by
    have : IsProbabilityMeasure (P.pop p 1).law := population_probability hB (by decide : 1 ≤ 3)
    exact hcont_coord _ _ _ (by decide)
  have ht : HCont 2 (P.pop p 3).law (P.pop p 3).θ (P.classTest 0 rectTest) := by
    have : IsProbabilityMeasure (P.pop p 3).law := population_probability hB le_rfl
    exact hcont_coord _ _ (2 : Fin 3) (by decide : 1 ≤ 2)
  obtain ⟨hp0,hp1,hp2,hkeep,hcoef⟩ := rect_pivots p h0 h1 h2
  have hc : ConstantHyp P p 3 := by
    refine ⟨hs.prefix _,hreg,⟨fun k hk => (hi k hk).h1,fun _ => hm.h1⟩,?_⟩
    intro k hk hz
    have he : k = 1 := by
      interval_cases k
      · exact (hp0.ne' hz).elim
      · rfl
      · exact (hp2.ne' hz).elim
    subst k
    refine ⟨1,one_pos,∅,MeasurableSet.empty,measure_empty,?_⟩
    intro u _ t _
    unfold P
    rw [hkeep,Finset.sum_singleton,hcoef,one_mul]
    rfl
  exact ⟨constant_to_exact hc ht.h1,hc,⟨hreg,
    fun k hk => (hi k hk).osc hB hg hk.le (fun _ _ _ => Set.mem_univ _),
    fun _ => hm.osc hB hg (by decide : 1 ≤ 3) (fun _ _ _ => Set.mem_univ _)⟩,
    ht.osc hB hg le_rfl (fun _ _ _ => Set.mem_univ _),hreg,hi,fun _ => hm,ht⟩

/-- Positive/zero/positive pivots make the feedback and rank instances nonvacuous. -/
lemma instance_balanced_feedback :
    ∀ r ∈ ratioBox 2,
    let p := rectWitness.balanced r
    ExactHyp rectWitness p 3 0 rectTest ∧ HybridHyp rectWitness p 3 0 rectTest ∧
    ConstantHyp rectWitness p 3 ∧ RestrictedHyp rectWitness p 3 ∧
    rectWitness.zeroOsc p (rectWitness.classTest 0 rectTest) ∧ RankFreeHyp rectWitness p 3 0 rectTest ∧
    0 < rectWitness.pivot p 0 ∧ rectWitness.pivot p 1 = 0 ∧ 0 < rectWitness.pivot p 2 ∧
    ExactHyp rectWitness p 3 0 (energyRead 2) ∧ 1 ≤ rectWitness.realLimit p 0 (energyRead (L := 1) (2 : Fin 3)) := by
  intro r hr p
  have hpos (i : Fin 2) : 0 < r i := zero_lt_one.trans_le (hr.1 i).1
  have hs : √(r 0 / r 0) = 1 := by rw [div_self (hpos _).ne', Real.sqrt_one]
  have h₂ : 0 < p.σ 2 := Real.sqrt_pos.2 (div_pos (hpos 1) (hpos 0))
  obtain ⟨he,hc,hr',ht,hf⟩ := rect_admission p (balanced_class_scales _ hpos) hs hs h₂
  obtain ⟨h0,h1,h2,_⟩ := rect_pivots p hs hs h₂
  have hE : ExactHyp rectWitness p 3 0 (energyRead 2) := constant_to_exact hc (energy_h1 rfl)
  exact ⟨he,comp_to_hybrid he,hc,hr',ht,hf,h0,h1,h2,hE,exact_energy_limit hE rfl⟩

/-- Both Convention-II box hypotheses are satisfied by the rectangular Gaussian feedback witness. -/
lemma instance_directed_feedback :
    (∀ g ∈ gammaBox (rectWitness.steinEdges 3) 2,
      ExactHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest ∧
      ConstantHyp rectWitness (rectWitness.edgeScales g) 3 ∧
      ExactHyp rectWitness (rectWitness.edgeScales g) 3 0 (energyRead 2) ∧
      1 ≤ rectWitness.realLimit (rectWitness.edgeScales g) 0 (energyRead (2 : Fin 3))) ∧
    ∀ g ∈ gammaBox (rectWitness.allEdges 3) 2,
      RankFreeHyp rectWitness (rectWitness.edgeScales g) 3 0 rectTest := by
  have ha (g : Edge (Fin 2) → ℝ) :=
    rect_admission (rectWitness.edgeScales g) ⟨1,fun _ => one_ne_zero,rfl⟩ rfl rfl one_pos
  refine ⟨?_,fun g _ => (ha g).2.2.2.2⟩
  intro g _
  have hE : ExactHyp rectWitness (rectWitness.edgeScales g) 3 0 (energyRead 2) :=
    constant_to_exact (ha g).2.1 (energy_h1 rfl)
  exact ⟨(ha g).1,(ha g).2.1,hE,exact_energy_limit hE rfl⟩

end TensorEngine.BorelFeedback.VarDim
