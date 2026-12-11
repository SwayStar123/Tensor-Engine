-- owner: S-G9
import Mathlib.Probability.Independence.Basic

open MeasureTheory ProbabilityTheory Finset Set

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- A finite sequence has product law if each observation is independent of its entire prefix. -/
theorem map_pi_of_fresh_prefix {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {T : ℕ} {X : Fin T → Type} [∀ i, MeasurableSpace (X i)]
    (Y : ∀ i, Ω → X i) (hm : ∀ i, Measurable (Y i))
    (hi : ∀ i : Fin T, IndepFun (Y i) (fun x (j : Fin i.val) => Y (Fin.castLE i.isLt.le j) x) μ) :
    μ.map (fun x i => Y i x) = Measure.pi (fun i => μ.map (Y i)) := by
  symm
  refine Measure.pi_eq fun A hA => ?_
  rw [Measure.map_apply (Measurable.of_eval hm) (MeasurableSet.univ_pi hA)]
  have heq : (fun x i => Y i x) ⁻¹' univ.pi A = {x | ∀ i, Y i x ∈ A i} := by
    ext x
    simp [Set.mem_univ_pi]
  rw [heq]
  simp_rw [Measure.map_apply (hm _) (hA _)]
  suffices h : ∀ k (hk : k ≤ T),
      μ {x | ∀ i : Fin k, Y (Fin.castLE hk i) x ∈ A (Fin.castLE hk i)} =
        ∏ i : Fin k, μ (Y (Fin.castLE hk i) ⁻¹' A (Fin.castLE hk i)) from h T le_rfl
  intro k hk
  induction k with
  | zero =>
    have he : {x : Ω | ∀ i : Fin 0, Y (Fin.castLE hk i) x ∈ A (Fin.castLE hk i)} = univ := by
      ext x
      simp
    rw [he,measure_univ, Fintype.prod_empty]
  | succ k ih =>
    let t : Fin T := ⟨k,hk⟩
    let hk' : k ≤ T := Nat.le_of_succ_le hk
    let B : Set (∀ j : Fin k, X (Fin.castLE hk' j)) :=
      univ.pi (fun j => A (Fin.castLE hk' j))
    let prior (x : Ω) (j : Fin k) := Y (Fin.castLE hk' j) x
    have hB : MeasurableSet B := MeasurableSet.univ_pi (fun j => hA _)
    have hsplit :
        {x | ∀ i : Fin (k+1), Y (Fin.castLE hk i) x ∈ A (Fin.castLE hk i)} =
          (Y t ⁻¹' A t) ∩ (prior ⁻¹' B) := by
      ext x
      simp only [Set.mem_setOf_eq, Fin.forall_fin_succ', Set.mem_inter_iff, Set.mem_preimage,
        Set.mem_univ_pi, B, prior]
      tauto
    have hprefix :
        prior ⁻¹' B = {x | ∀ j : Fin k, Y (Fin.castLE hk' j) x ∈ A (Fin.castLE hk' j)} := by
      ext x
      simp only [Set.mem_preimage, B, Set.mem_univ_pi, prior, Set.mem_setOf_eq]
    rw [hsplit, (hi t).measure_inter_preimage_eq_mul (A t) B (hA t) hB, hprefix, ih hk',
      Fin.prod_univ_castSucc]
    have he (j : Fin k) : Fin.castLE hk j.castSucc = Fin.castLE hk' j := Fin.ext rfl
    have ht : Fin.castLE hk (Fin.last k) = t := Fin.ext rfl
    let F (j : Fin T) := μ (Y j ⁻¹' A j)
    change F t*(∏ i : Fin k, F (Fin.castLE hk' i)) =
      (∏ i : Fin k, F (Fin.castLE hk i.castSucc))*F (Fin.castLE hk (Fin.last k))
    simp only [ht,he,mul_comm (F t)]

end TensorEngine.VardimReal.BetaStar
