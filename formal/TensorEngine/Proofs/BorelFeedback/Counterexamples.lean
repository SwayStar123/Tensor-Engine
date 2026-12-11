-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Pivots
import TensorEngine.Proofs.BorelFeedback.Selector

open Filter MeasureTheory
open scoped Topology ENNReal Classical

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

/-- G4: reuse one matrix on a vector scaled by 1+the sample mean of the first output. -/
def g4 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨0,h⟩ else 1

/-- G4's exact but parameter-dependent coefficient. -/
def g4Coef : Coefficients 1 := fun k t _ => if k = 1 then 1 + t 0 else 0

lemma g4_strict : HybridHyp g4 2 ∅ g4Coef ∧ ¬ ConstantHyp g4 2 := by
  sorry

/-- C1: one initial Gaussian column and its empirical mean. -/
def c1 : Program 1 1 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun _ _ => 1

/-- The bounded discontinuity which detects a nonzero sample mean. -/
def c1Test : Row 1 × Row 1 → ℝ := fun x => if x.2 0 ≠ 0 then 1 else 0

theorem counterexample_c1 : ConstantHyp c1 1 ∧ 0 < c1.pivot 0 ∧ Measurable c1Test ∧
    ¬ H1 (c1.pop 1).law (c1.pop 1).θ c1Test ∧ c1.center c1Test = 0 ∧
    ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, c1.stat c1Test (c1.run n 1 W) = 1 := by
  sorry

/-- C1b: the second Gaussian column uses a discontinuous scalar-dependent scale. -/
def c1b : Program 2 1 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun _ => .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + (if x.2 ⟨0,h⟩ ≠ 0 then 1 else 0) else 1

/-- C1c: move the discontinuous scalar operation from the G-input to a scalar map. -/
def c1c : Program 2 2 where
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  time := fun _ => 1
  ordered := fun _ _ _ => le_rfl
  scalar := fun j => if h : 0 < j.val then .map (fun t => if t ⟨0,h⟩ ≠ 0 then 1 else 0)
    else .moment (fun x => x.1 0)
  φ := fun k x => if h : 1 ≤ k then 1 + x.2 ⟨1,h⟩ else 1

theorem counterexample_c1b :
    Standing c1b 2 ∧ (∀ k < 2, 0 < c1b.pivot k) ∧
    ¬ H1 (c1b.pop 1).law (c1b.pop 1).θ (c1b.inputTest 1) ∧
    c1b.center (fun x : Row 2 × Row 1 => x.1 1 ^ 2) = 1 ∧
    Tendsto (fun n => matsLaw 2 n (c1b.run n 2 ⁻¹'
      {G | 2 ≤ |avg (fun i => G i 1 ^ 2) - 1|})) atTop (nhds 1) := by
  sorry

theorem counterexample_c1c :
    (∀ k < 2, 0 < c1c.pivot k) ∧
    c1c.integrands 2 (fun k F => H1 (c1c.pop k).law (c1c.pop k).θ F) ∧
    ¬ Standing c1c 2 ∧ (c1c.pop 2).θ 1 = 0 ∧
    ∀ n > 0, ∀ᵐ W ∂matsLaw 2 n, c1c.evalScalars (c1c.run n 2 W) 1 = 1 := by
  sorry

/-- C3: the fourth scalar decodes the two multiset moments and steers a later use of A. -/
def c3 (Φ : Row 3 → ℝ) : Program 1 4 where
  mat := fun _ => 0
  tr := fun _ => false
  time := fun j => if j = 0 then 1 else 2
  ordered := by
    intro i j h
    by_cases hi : i = 0
    · by_cases hj : j = 0 <;> simp [hi,hj]
    · have hj : j ≠ 0 := fun hj => hi (Fin.le_zero_iff.1 (hj ▸ h))
      simp [hi,hj]
  scalar := fun j =>
    if j = 0 then .moment (fun x => eg x.1 0)
    else if j = 1 then .moment (fun x => independentMoment (eg x.1 0))
    else if j = 2 then .moment (fun x => independentMoment (eg x.1 1))
    else .map (fun t => Φ (fun i => eg t i.val))
  φ := fun k x =>
    if h : 2 ≤ k then (1 + x.2 ⟨3, by simpa using h⟩) * eg x.1 0
    else if h' : 1 ≤ k then 1 + x.2 ⟨0, by simpa using h'⟩ * eg x.1 0
    else 1

theorem counterexample_c3 :
    ∃ (q : ℕ ≃ ℚ) (Φ : Row 3 → ℝ),
      let P := c3 Φ
      let F := fun x : Row 3 × Row 4 => if x.1 2 ∈ selectorTarget q then 1 else 0
      Measurable Φ ∧ (∀ t, |Φ t| ≤ min (|t 0|) (1/2)) ∧ Standing P 3 ∧
      P.integrands 3 (fun _ F => P.osc F) ∧ P.osc F ∧
      ¬ (∃ c : Coefficients 4, HybridHyp P 3 ∅ c) ∧
      (∀ n ≥ 2, ∀ᵐ W ∂matsLaw 1 n, Module.finrank ℝ
        (Submodule.span ℝ {x | ∃ j < 3, x = GenX.xin P.X (P.run n 3 W) j}) = 2) ∧
      P.center F = 0 ∧ ∀ n > 0, ∀ᵐ W ∂matsLaw 1 n, P.stat F (P.run n 3 W) = 1 := by
  sorry


/-- G4 is strict inclusion; C3 witnesses that oscillation alone does not imply reduced exactness. -/
lemma oscillation_relation_witnesses :
    (∃ (Q : Program 1 1) (c : Coefficients 1), HybridHyp Q 2 ∅ c ∧ ¬ ConstantHyp Q 2) ∧
    (∃ Q : Program 1 4, Standing Q 3 ∧ Q.integrands 3 (fun _ F => Q.osc F) ∧
      ¬ ∃ c : Coefficients 4, HybridHyp Q 3 ∅ c) := by
  obtain ⟨q, Φ, _, _, h, hi, _, hn, _, _, _⟩ := counterexample_c3
  exact ⟨⟨g4, _, g4_strict⟩, ⟨c3 Φ, h, hi, hn⟩⟩

end TensorEngine.BorelFeedback
