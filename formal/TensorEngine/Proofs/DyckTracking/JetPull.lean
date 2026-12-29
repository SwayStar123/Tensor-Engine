import TensorEngine.Proofs.DyckTracking.ThetaJet

/-! A gate can use the same polynomial θ-jet after inserting unused scalar slots. -/

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)

variable {k L p : ℕ} {ι : Fin L → Fin p}

/-- On masks supported on the selected slots, rescaling the cube uses the same derivative order. -/
lemma cubeJ_pullJ (hι : Function.Injective ι) (c : Row p) (r : ℝ) (Γ : Jet L) :
    cubeJ c r (pullJ ι Γ) = pullJ ι (cubeJ (c ∘ ι) r Γ) := by
  funext a x
  by_cases ha : ∀ i, a i = true → i ∈ Set.range ι
  · have hc : (univ.filter fun l => a (ι l) = true).card = (univ.filter fun i => a i = true).card := by
      refine card_bij (fun l _ => ι l) (fun l hl => mem_filter.2 ⟨mem_univ _, (mem_filter.1 hl).2⟩)
        (fun _ _ _ _ h => hι h) ?_
      intro i hi
      obtain ⟨l, rfl⟩ := ha i (mem_filter.1 hi).2
      exact ⟨l, mem_filter.2 ⟨mem_univ _, (mem_filter.1 hi).2⟩, rfl⟩
    simp only [cubeJ, pullJ, ite_eq_left ha, hc, Function.comp_apply]
  · simp only [cubeJ, pullJ, ite_eq_right ha, mul_zero]

/-- Pull a global polynomial jet back to an ordered selection of scalar coordinates. -/
lemma PolyJet.pull {g : Row k → Row L → ℝ} (h : PolyJet Set.univ g) (hι : StrictMono ι) :
    PolyJet Set.univ fun u (θ : Row p) => g u (θ ∘ ι) := by
  obtain ⟨A, d, e, hm, Γ, hΓ⟩ := h
  refine ⟨|A|, d, e, hm.comp (measurable_fst.prodMk
    (measurable_pi_iff.mpr fun l => (measurable_pi_apply (ι l)).comp measurable_snd)),
    fun u => pullJ ι (Γ u), fun c r hr hr1 _ => ?_⟩
  have ht := hΓ (c ∘ ι) r hr hr1 (Set.subset_univ _)
  have he : A * (2 + ‖c ∘ ι‖) ^ e ≤ |A| * (2 + ‖c‖) ^ e :=
    mul_le_mul (le_abs_self _) (pow_le_pow_left₀ (by positivity)
      (add_le_add_right (pi_norm_comp_le c ι) _) _) (by positivity) (abs_nonneg _)
  refine ⟨fun u => ?_, JM.pull (J := Γ) ht.meas, fun u => ?_, fun u a θ hθ => ?_⟩
  · funext θ
    rw [pullJ_base, ht.at_base]
    rfl
  · rw [cubeJ_pullJ hι.injective]
    exact (ht.reg u).pull hι
  · unfold pullJ
    split_ifs
    · exact (ht.mono_amp he).growth u _ _ ((pi_norm_comp_le (θ - c) ι).trans hθ)
    · rw [abs_zero]
      positivity

end TensorEngine.DyckTracking
