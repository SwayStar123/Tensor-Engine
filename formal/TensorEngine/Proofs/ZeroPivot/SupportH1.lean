import TensorEngine.Proofs.BorelFeedback.EnvelopeAlgebra

open Finset MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback

variable {d l : ℕ} {ν : Measure (Row d)} {θ : Row l}

/-- Finite weighted sums of `H1` functions are `H1`. -/
lemma h1_sum {ι : Type*} (s : Finset ι) (c : ι → ℝ) (F : ι → Row d × Row l → ℝ)
    (h : ∀ i ∈ s, H1 ν θ (F i)) : H1 ν θ fun x => ∑ i ∈ s, c i * F i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using h1_const ν θ 0
  | insert a s ha ih =>
    have hs := h1_linear (h a (mem_insert_self a s)) (ih fun i hi => h i (mem_insert_of_mem hi)) (c a) 1
    simpa only [sum_insert ha, one_mul] using hs

/-- Two `H1` functions that agree at the population parameter glue along a Borel set of parameters
containing it. -/
lemma h1_piecewise {S : Set (Row l)} (hS : MeasurableSet S) (hθ : θ ∈ S) {A B : Row d × Row l → ℝ}
    (hA : H1 ν θ A) (hB : H1 ν θ B) {N : Set (Row d)} (hN : MeasurableSet N) (hN0 : ν N = 0)
    (hAB : ∀ u ∉ N, A (u, θ) = B (u, θ)) : H1 ν θ fun x => if x.2 ∈ S then A x else B x := by
  obtain ⟨⟨hmA, rA, hrA, CA, pA, hbA⟩, r₁, DA, heA, NA, hmNA, hNA, hoA⟩ := hA
  obtain ⟨⟨hmB, rB, hrB, CB, pB, hbB⟩, r₂, DB, heB, NB, hmNB, hNB, hoB⟩ := hB
  have hCA : 0 ≤ CA := by
    have h := hbA 0 θ (by simpa using hrA.le)
    simpa using (abs_nonneg _).trans h
  have hCB : 0 ≤ CB := by
    have h := hbB 0 θ (by simpa using hrB.le)
    simpa using (abs_nonneg _).trans h
  obtain ⟨C₁, p₁, hD₁⟩ := heA.bound
  obtain ⟨C₂, p₂, hD₂⟩ := heB.bound
  refine ⟨⟨Measurable.ite (hS.preimage measurable_snd) hmA hmB, min rA rB, lt_min hrA hrB,
    CA + CB, pA + pB, fun u t ht => ?_⟩, min r₁ r₂, fun r u => |(1 : ℝ)| * DA r u + |(1 : ℝ)| * DB r u,
    envelope_linear heA heB 1 1, NA ∪ NB ∪ N, (hmNA.union hmNB).union hN,
    measure_union_null (measure_union_null hNA hNB) hN0, fun r hr hle u hu t ht => ?_⟩
  · have hw : 1 ≤ 1 + ‖u‖ := by linarith [norm_nonneg u]
    have hA' := hbA u t (ht.trans (min_le_left _ _))
    have hB' := hbB u t (ht.trans (min_le_right _ _))
    have hpA : (1 + ‖u‖) ^ pA ≤ (1 + ‖u‖) ^ (pA + pB) := pow_le_pow_right₀ hw (Nat.le_add_right _ _)
    have hpB : (1 + ‖u‖) ^ pB ≤ (1 + ‖u‖) ^ (pA + pB) := pow_le_pow_right₀ hw (Nat.le_add_left _ _)
    have h1 : CA * (1 + ‖u‖) ^ pA ≤ (CA + CB) * (1 + ‖u‖) ^ (pA + pB) :=
      mul_le_mul (by linarith) hpA (by positivity) (by positivity)
    have h2 : CB * (1 + ‖u‖) ^ pB ≤ (CA + CB) * (1 + ‖u‖) ^ (pA + pB) :=
      mul_le_mul (by linarith) hpB (by positivity) (by positivity)
    dsimp only
    split_ifs
    · exact hA'.trans h1
    · exact hB'.trans h2
  · have hr₁ : r ≤ r₁ := hle.trans (min_le_left _ _)
    have hr₂ : r ≤ r₂ := hle.trans (min_le_right _ _)
    have hDA := ((hD₁ r hr hr₁).2 u).1
    have hDB := ((hD₂ r hr hr₂).2 u).1
    have huA : u ∉ NA := fun h => hu (Or.inl (Or.inl h))
    have huB : u ∉ NB := fun h => hu (Or.inl (Or.inr h))
    have huN : u ∉ N := fun h => hu (Or.inr h)
    simp only [abs_one, one_mul, if_pos hθ]
    split_ifs with hts
    · have := hoA r hr hr₁ u huA t ht
      linarith
    · have := hoB r hr hr₂ u huB t ht
      rw [hAB u huN]
      linarith

end TensorEngine.BorelFeedback
