import TensorEngine.Proofs.DyckRegion.PathSum

open Finset
open scoped Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs VardimReal VardimReal.Forward

variable {C : Type} {M : ℕ}

/-- A non-crossing matching of a read path `v`: the positions strictly between `a` and `e` form a
concatenation of primitive blocks `[α, c]` (`α` matched to `c` by opposite uses, interior again
balanced), and `ys` lists the right ends of the matched pairs. -/
inductive Usage.Balanced (U : Usage C M) (v : ℕ → ℕ) : ℕ → ℕ → List ℕ → Prop
  | empty (a : ℕ) : Usage.Balanced U v a (a + 1) []
  | snoc {a α c : ℕ} {ys zs : List ℕ} : a < α → α < c → U.Opp (v α) (v c) →
      Usage.Balanced U v a α ys → Usage.Balanced U v α c zs →
      Usage.Balanced U v a (c + 1) (ys ++ c :: zs)

/-- Lemma (★) of the A15 fix: a balanced concatenation is a derivation, with the matched right ends
as its closing instructions. -/
lemma Usage.Balanced.derivation {U : Usage C M} {v : ℕ → ℕ} {a e : ℕ} {ys : List ℕ}
    (h : U.Balanced v a e ys) :
    (∀ j, a ≤ j → j < e → v j ∈ U.reads (v (j + 1))) →
      ∃ D : Derivation U (v e) (v a), D.right.Perm (ys.map v) := by
  induction h with
  | empty a =>
    exact fun hp => ⟨.leaf (hp a le_rfl (Nat.lt_succ_self a)), List.Perm.refl _⟩
  | @snoc a α c ys zs haα hαc hopp _ _ ih₁ ih₂ =>
    intro hp
    obtain ⟨D₂, h₂⟩ := ih₁ fun j hj hjα => hp j hj (by omega)
    obtain ⟨D₁, h₁⟩ := ih₂ fun j hj hjc => hp j (by omega) (by omega)
    refine ⟨.node (hp c (by omega) (Nat.lt_succ_self c)) hopp D₁ D₂, ?_⟩
    simp only [Derivation.right, List.map_append, List.map_cons]
    exact ((h₂.append h₁).append (List.Perm.refl [v c])).trans
      ((List.Perm.refl _).append_left _ |>.trans <| by
        rw [List.append_assoc]
        exact (List.Perm.append_left _ (List.perm_append_singleton _ _)))

/-- Lemma A15-fix: a primitive balanced block on a read path is a valid refocusing tree, with weight
the product of the closing ratios of its matched pairs; no simplicity of the usage is used. -/
theorem primitive_block_refocusing {U : Usage C M} {v : ℕ → ℕ} {a b : ℕ} {zs : List ℕ}
    (hpath : ∀ j, a ≤ j → j < b → v j ∈ U.reads (v (j + 1))) (hint : U.Balanced v a b zs)
    (hopp : U.Opp (v a) (v b)) :
    ∃ T : Refocusing U (v b) (v a), T.right.Perm ((zs ++ [b]).map v) ∧
      ∀ n : PosProfile C, T.monomial U n = (((zs ++ [b]).map v).map fun j => U.edgeRatio j n).prod := by
  obtain ⟨D, hD⟩ := hint.derivation hpath
  have hr : (Refocusing.mk hopp D).right.Perm ((zs ++ [b]).map v) := by
    simpa [Refocusing.right] using hD.append (List.Perm.refl [v b])
  exact ⟨⟨hopp, D⟩, hr, fun n => (hr.map _).prod_eq⟩

end TensorEngine.BorelFeedback.VarDim
