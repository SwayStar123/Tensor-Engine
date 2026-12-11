import TensorEngine.Proofs.ParamControlled.External

open Filter MeasureTheory Topology

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

/-- P447b Lemma 1.2(2), polynomial Borel composition. -/
lemma pb_comp_pb {k d : ℕ} {f : Fin d → (Fin k → ℝ) → ℝ} {g : (Fin d → ℝ) → ℝ}
    (hf : ∀ i, PB (f i)) (hg : PB g) : PB (fun ξ => g (fun i => f i ξ)) := by
  sorry

/-- Cor 1.5, TP III parameter control uses a finite local envelope rather than ∞ away from the centre. -/
theorem localRegAt_of_paramControl {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (hm : Measurable (Function.uncurry f)) (hctrl : ParamControl f m₀)
    (hF : RegAt (f m₀) z) : LocalRegAt f m₀ z := by
  sorry

/-- Cor 1.6(2), the global jointly pseudo-Lipschitz subclass. -/
theorem classA_of_jointPL {M : ℕ} (p : Spec M) (hφ : JointPL p.φ) (hψ : JointPL p.ψ) :
    p.Global := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
