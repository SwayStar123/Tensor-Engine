import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Card

open Finset

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Tuples surviving the centered moment expansion: no label occurs exactly once. -/
def nonSingletonTuples (n p : ℕ) : Finset (Fin (2 * p) → Fin n) :=
  univ.filter fun f => ∀ i, (univ.filter fun j => f j = i).card ≠ 1

lemma card_image_of_nonSingleton {n p : ℕ} {f : Fin (2 * p) → Fin n}
    (hf : f ∈ nonSingletonTuples n p) : (univ.image f).card ≤ p := by
  have hcount := (mem_filter.mp hf).2
  let labels := univ.image f
  have htwo (i : Fin n) (hi : i ∈ labels) : 2 ≤ (univ.filter fun j => f j = i).card := by
    obtain ⟨j, _, hj⟩ := mem_image.mp hi
    have hp : 0 < (univ.filter fun j => f j = i).card :=
      card_pos.mpr ⟨j, mem_filter.mpr ⟨mem_univ _, hj⟩⟩
    have he := hcount i
    omega
  have ht := sum_card_fiberwise_eq_card_filter (univ : Finset (Fin (2 * p))) labels f
  have he : (univ.filter fun j => f j ∈ labels) = univ := by
    ext j
    simp [labels]
  rw [he, card_univ, Fintype.card_fin] at ht
  have hle := sum_le_sum htwo
  rw [sum_const, Nat.nsmul_eq_mul, ht] at hle
  change labels.card ≤ p
  omega

/-- Each surviving tuple factors through at most p labels; padding yields a uniform product-space count. -/
lemma card_nonSingletonTuples_le (n p : ℕ) (hp : 0 < p) :
    (nonSingletonTuples n p).card ≤ n ^ p * p ^ (2 * p) := by
  let compose : ((Fin p → Fin n) × (Fin (2 * p) → Fin p)) → (Fin (2 * p) → Fin n) :=
    fun v => v.1 ∘ v.2
  have hsub : nonSingletonTuples n p ⊆ univ.image compose := by
    intro f hf
    let I := ↥(univ.image f)
    let i₀ : Fin (2 * p) := ⟨0, by omega⟩
    let : Nonempty I := ⟨⟨f i₀, mem_image_of_mem f (mem_univ _)⟩⟩
    have hI : Fintype.card I ≤ p := by
      change Fintype.card (↥(univ.image f)) ≤ p
      rw [Fintype.card_coe]
      exact card_image_of_nonSingleton hf
    let e : I → Fin p := fun v => Fin.castLE hI (Fintype.equivFin I v)
    have he : Function.Injective e := (Fin.castLE_injective hI).comp (Fintype.equivFin I).injective
    have hleft := Function.leftInverse_invFun he
    let b : Fin (2 * p) → Fin p := fun j => e ⟨f j, mem_image_of_mem f (mem_univ _)⟩
    let a : Fin p → Fin n := fun i => (Function.invFun e i).val
    refine mem_image.mpr ⟨(a, b), mem_univ _, ?_⟩
    funext j
    exact congrArg Subtype.val (hleft ⟨f j, mem_image_of_mem f (mem_univ _)⟩)
  calc
    (nonSingletonTuples n p).card ≤ (univ.image compose).card := card_le_card hsub
    _ ≤ (univ : Finset ((Fin p → Fin n) × (Fin (2 * p) → Fin p))).card := card_image_le
    _ = n ^ p * p ^ (2 * p) := by simp [Fintype.card_fun]

end TensorEngine.Programs.RankFree
