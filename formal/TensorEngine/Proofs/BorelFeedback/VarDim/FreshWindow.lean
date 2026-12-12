import TensorEngine.Proofs.BorelFeedback.FreshColumnMoments
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C]
variable {L k : ℕ}

/-- The fresh Gaussian column cropped to any active window has the independent Gaussian window law. -/
lemma weightLaw_map_active_column {n r : ℕ} (hr : r ≤ n) :
    (Limits.weightLaw n (k+1)).map (fun E (i : Fin r) => E (Fin.castLE hr i) (Fin.last k)) = stdPi r := by
  let f (E : Fin n → Row (k+1)) := fun i => E i (Fin.last k)
  let e (u : Row n) := fun i : Fin r => u (Fin.castLE hr i)
  have hf : MeasurePreserving f (Limits.weightLaw n (k+1)) (stdPi n) :=
    measurePreserving_pi (fun _ : Fin n => stdPi (k+1)) (fun _ => gaussianReal 0 1)
      (f := fun _ x => x (Fin.last k))
      (fun _ => measurePreserving_eval (fun _ => gaussianReal 0 1) (Fin.last k))
  have he : Measurable e := measurable_pi_iff.2 fun _ => measurable_pi_apply _
  change (Limits.weightLaw n (k+1)).map (e ∘ f) = stdPi r
  rw [← Measure.map_map he hf.measurable, hf.map_eq, stdPi_map_castLE n r hr]

/-- A fresh-column power cutoff costs the active width, never the auxiliary padded width. -/
lemma fresh_active_column_bound (p : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ s : ℕ, ∃ A : ℝ≥0∞, A ≠ ⊤ ∧
      ∀ (n : PosProfile C) (c : C),
        Limits.weightLaw (Width n) (k+1) {E | H ≤ winAvg (n.1 c) (fun i => |E i (Fin.last k)|^p)} ≤
          A / (minDim n.1 : ℝ≥0∞)^s := by
  obtain ⟨H,hH,hCut⟩ := fresh_column_power_cutoff k p
  refine ⟨H,hH,fun s => ?_⟩
  obtain ⟨A,hA,h⟩ := hCut s
  refine ⟨A,hA,fun n c => ?_⟩
  let r := n.1 c
  have hr := le_outerWidth n.1 c
  let G (E : Fin (Width n) → Row (k+1)) : Row r := fun i => E (Fin.castLE hr i) (Fin.last k)
  have hG : Measurable G := measurable_pi_iff.2 fun i =>
    (measurable_pi_apply (Fin.last k)).comp (measurable_pi_apply (Fin.castLE hr i))
  have hpre : {E : Fin (Width n) → Row (k+1) | H ≤ winAvg r (fun i => |E i (Fin.last k)|^p)} =
      G ⁻¹' {u | H ≤ avg (fun i => |u i|^p)} := by
    ext E
    simp only [Set.mem_setOf_eq, Set.mem_preimage, avg, winAvg_self, G]
    rw [winAvg_eq (show r ≤ Width n from hr)]
  have hμ := Measure.le_map_apply (μ := Limits.weightLaw (Width n) (k+1)) hG.aemeasurable
    {u | H ≤ avg (fun i => |u i|^p)}
  have hm : Measurable (fun (E : Fin r → Row (k+1)) (i : Fin r) =>
      E (Fin.castLE (le_refl r) i) (Fin.last k)) := by fun_prop
  have hs : MeasurableSet {u : Row r | H ≤ avg (fun i => |u i|^p)} := by
    refine measurableSet_le measurable_const ?_
    simp only [avg, winAvg_self]
    fun_prop
  rw [weightLaw_map_active_column hr, ← weightLaw_map_active_column (k := k) (le_refl r),
    Measure.map_apply hm hs] at hμ
  rw [hpre]
  exact (hμ.trans (h r (n.2 c))).trans (ENNReal.div_le_div_left
    (pow_le_pow_left' (by exact_mod_cast minDim_le n.1 c) _) _)

/-- Compact-seed families inherit the same fresh-column cutoff with no seed dependence. -/
lemma uniform_fresh_active_column_cutoff {F : Filter (PosProfile C)} {B : Set (Row L)} {x₀ : Row L}
    (c : C) (p : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ UniformSeedRate F B x₀ (fun z =>
      Limits.weightLaw (Width z.1) (k+1) {E | H ≤ winAvg (z.1.1 c) (fun i => |E i (Fin.last k)|^p)}) := by
  obtain ⟨H,hH,h⟩ := fresh_active_column_bound (C := C) (k := k) p
  refine ⟨H,hH,fun s => ?_⟩
  obtain ⟨A,hA,hTail⟩ := h s
  exact ⟨1,one_pos,A,hA,Filter.Eventually.of_forall fun n _ _ _ => hTail n c⟩

end TensorEngine.BorelFeedback.VarDim
