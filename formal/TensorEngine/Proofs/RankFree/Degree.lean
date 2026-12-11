-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.Transfer

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

lemma low_degree_admissible {k l q : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hq : q = 1 ∨ q = 2) (h : HCont (2 / q) f ν θ) : Admissible ∅ q f ν θ := by
  sorry

lemma all_degree_admissible {k l p q : ℕ} {f : Kernel k l} {ν : Measure (Row k)} {θ : Row l}
    (hq : 0 < q) (h : HCont p f ν θ) : Admissible Set.univ q f ν θ := by
  sorry

lemma degree_program_mixed (hφ : P.gateCont (fun _ => 1)) (hψ : P.scalarCont (fun _ => 2)) :
    P.Mixed ∅ := by
  refine ⟨fun k hk => low_degree_admissible (Or.inr rfl) (hφ k hk), ?_⟩
  intro l hl
  have hs := hψ l hl
  cases he : P.scalar l with
  | inl f => rw [he] at hs; exact low_degree_admissible (Or.inl rfl) hs
  | inr f => rw [he] at hs; exact hs

lemma all_degree_program_mixed (hφ : ∃ p, P.gateCont p) (hψ : ∃ p, P.scalarCont p) :
    P.Mixed Set.univ := by
  obtain ⟨p, hp⟩ := hφ
  obtain ⟨q, hq⟩ := hψ
  refine ⟨fun k hk => all_degree_admissible (by decide : 0 < 2) (hp k hk), ?_⟩
  intro l hl
  have hs := hq l hl
  cases he : P.scalar l with
  | inl f => rw [he] at hs; exact all_degree_admissible Nat.one_pos hs
  | inr f => rw [he] at hs; exact hs

lemma empty_moments (k : ℕ) : P.momBdd .fast ∅ k := by
  intro t _ ht
  exact False.elim ht

/-- P446 Thm 4.2, with scalar convergence encoded coordinatewise and the coupling error included. -/
theorem linear_rank_free_rate (hφ : P.gateCont (fun _ => 1)) (hψ : P.scalarCont (fun _ => 2))
    (f : Kernel K (count L P.stage K)) (hf : HCont 2 f (P.law K) (fun l => P.star K l)) :
    P.transfer Rate.FastRate f := by
  have hm := degree_program_mixed P hφ hψ
  have hp := transfer_prefix P .fast ∅ hm (fun k _ _ _ _ => empty_moments P (k + 1))
  exact ⟨hp.1, hp.2.1, transfer_test P .fast ∅ le_rfl hm hp f (low_degree_admissible (Or.inl rfl) hf)⟩

end TensorEngine.Programs.RankFree
