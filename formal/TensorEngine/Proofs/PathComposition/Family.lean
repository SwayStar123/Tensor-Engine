/- The RMS² of a row is a nonnegative combination of the atoms' monomials; the atoms are enumerated. -/
import TensorEngine.Proofs.PathComposition.Defs
namespace TensorEngine.PathComposition

theorem mem_atomFamily {K : ℕ} (C : Fin K → Fin K → Bool) (e : Fin K → ℕ) :
    e ∈ atomFamily C ↔ ∃ A B : Finset (Fin K), IsClique C A ∧ IsClique C B ∧ e = atomExp A B := by
  simp only [atomFamily, Finset.mem_image, Finset.mem_product, Finset.mem_filter, Finset.mem_univ, true_and,
    Prod.exists]
  constructor
  · rintro ⟨A, B, ⟨hA, hB⟩, rfl⟩
    exact ⟨A, B, hA, hB, rfl⟩
  · rintro ⟨A, B, hA, hB, rfl⟩
    exact ⟨A, B, ⟨hA, hB⟩, rfl⟩

private theorem prod_pair {K : ℕ} (A B : Finset (Fin K)) (z : Fin K → ℝ) :
    (∏ k ∈ A, z k) * ∏ k ∈ B, z k = ∏ k, z k ^ atomExp A B k := by
  have h : ∀ S : Finset (Fin K), ∏ k ∈ S, z k = ∏ k, if k ∈ S then z k else 1 := fun S => by
    rw [Finset.prod_ite_mem]
    simp
  rw [h A, h B, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun k _ => ?_
  simp only [atomExp]
  split_ifs <;> ring

theorem containment {n K : ℕ} (A : Fin n → Finset (Fin K)) (G : Matrix (Fin n) (Fin n) ℝ)
    (C : Fin K → Fin K → Bool) (hG : ∀ i j, 0 ≤ G i j) (hA : ∀ i, IsClique C (A i)) :
    ∃ c : (Fin K → ℕ) → ℝ, (∀ e, 0 ≤ c e) ∧ (∀ e, c e ≠ 0 → e ∈ atomFamily C) ∧
      ∀ z, pathRms2 A G z = ∑ e ∈ atomFamily C, c e * ∏ k, z k ^ e k := by
  have hmem : ∀ i j, atomExp (A i) (A j) ∈ atomFamily C := fun i j =>
    (mem_atomFamily C _).2 ⟨A i, A j, hA i, hA j, rfl⟩
  refine ⟨fun e => ∑ i, ∑ j, if atomExp (A i) (A j) = e then G i j else 0, ?_, ?_, ?_⟩
  · intro e
    refine Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => ?_
    split_ifs
    exacts [hG i j, le_rfl]
  · intro e he
    by_contra hne
    apply he
    refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
    rw [ite_eq_right_iff]
    rintro rfl
    exact absurd (hmem i j) hne
  · intro z
    have hterm : ∀ i j, ∑ e ∈ atomFamily C, (if atomExp (A i) (A j) = e then G i j else 0) * ∏ k, z k ^ e k
        = G i j * ((∏ k ∈ A i, z k) * ∏ k ∈ A j, z k) := fun i j => by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq, hmem i j, ite_true]
      rw [prod_pair]
    calc pathRms2 A G z
        = ∑ i, ∑ j, ∑ e ∈ atomFamily C, (if atomExp (A i) (A j) = e then G i j else 0) * ∏ k, z k ^ e k :=
          Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => (hterm i j).symm
      _ = ∑ i, ∑ e ∈ atomFamily C, ∑ j, (if atomExp (A i) (A j) = e then G i j else 0) * ∏ k, z k ^ e k :=
          Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ e ∈ atomFamily C, ∑ i, ∑ j, (if atomExp (A i) (A j) = e then G i j else 0) * ∏ k, z k ^ e k :=
          Finset.sum_comm
      _ = _ := by simp only [Finset.sum_mul]

/-- The chain 0-1-2: only neighbours compose. -/
def chain (k l : Fin 3) : Bool := decide (k.val + 1 = l.val ∨ l.val + 1 = k.val)

/-- The chain's crossovers 0 and 2 do not compose: reading both once each (two paths) is an atom, twice each is not. -/
theorem atomFamily_chain :
    (fun k : Fin 3 => if k = 1 then 0 else 1) ∈ atomFamily chain ∧
    (fun k : Fin 3 => if k = 1 then 0 else 2) ∉ atomFamily chain := by
  decide +kernel

end TensorEngine.PathComposition
