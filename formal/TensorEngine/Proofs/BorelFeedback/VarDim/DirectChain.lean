import TensorEngine.Proofs.Blocks.RectangularTranspose
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCore
import TensorEngine.Proofs.BorelFeedback.VarDim.DirectCosine
import TensorEngine.Proofs.BorelFeedback.VarDim.MomentFreeBasic

open Set Finset Filter MeasureTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}

variable (U : Usage C M)

/-- Linear witness gates read only the specified predecessors and are Borel with polynomial growth. -/
lemma chain_regular (chain : List ℕ) (hchain : chain.IsChain fun a b => a ∈ U.reads b)
    (hnodup : chain.Nodup) :
    (∀ j, ∀ u v : Row j, ∀ t : Row 0,
      (∀ i : Fin j, i.val ∈ U.reads j → u i = v i) →
        (chainProgram U chain).gate j u t = (chainProgram U chain).gate j v t) ∧
    ((∀ j, Measurable (fun u => (chainProgram U chain).gate j u 0)) ∧
      (∀ j, PolyBounded (fun u => (chainProgram U chain).gate j u 0))) := by
  have hz : ∀ (l : List ℕ), l.IsChain (fun a b => a ∈ U.reads b) →
      ∀ e ∈ l.zip l.tail, e.1 ∈ U.reads e.2 := by
    intro l h
    induction l with
    | nil => simp
    | cons a l ih =>
      cases l with
      | nil => simp
      | cons b l =>
        intro e he
        change e ∈ (a, b) :: (b :: l).zip l at he
        rcases List.mem_cons.1 he with rfl | he
        · exact h.rel
        · exact ih h.tail e he
  have select (j : ℕ) :
      (∃ x, ∀ u t, (chainProgram U chain).gate j u t = x) ∨
      ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u t, (chainProgram U chain).gate j u t = u i := by
    let masked := U.skeleton.mask (U.skeleton.inputClass j) (k := j)
    have fold (l : List (ℕ × ℕ)) (hl : ∀ e ∈ l, e.1 ∈ U.reads e.2) (g : Row j → ℝ)
        (hg : (∃ x, ∀ u, g u = x) ∨ ∃ i : Fin j, i.val ∈ U.reads j ∧ ∀ u, g u = u i) :
        (∃ x, ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = x) ∨
        ∃ i : Fin j, i.val ∈ U.reads j ∧
          ∀ u, l.foldl (fun x e => if j = e.2 then eg (masked u) e.1 else x) (g u) = u i := by
      induction l generalizing g with
      | nil => exact hg
      | cons e l ih =>
        have ht : ∀ e ∈ l, e.1 ∈ U.reads e.2 := fun a ha => hl _ (List.mem_cons_of_mem _ ha)
        simp only [List.foldl_cons]
        apply ih ht
        by_cases hj : j = e.2
        · have he : e.1 ∈ U.reads j := by
            rw [hj]
            exact hl e (by simp)
          have hc := U.causal j e.1 he
          exact Or.inr ⟨⟨e.1, hc.1⟩, he, fun u => by
            rw [ite_eq_left hj]
            simp [eg, hc.1, masked, Program.mask, hc.2]⟩
        · simpa only [ite_eq_right hj] using hg
    cases chain with
    | nil => exact Or.inl ⟨0, fun _ _ => rfl⟩
    | cons a l =>
      by_cases hj : j = a
      · exact Or.inl ⟨1, fun u t => by
          simp [Program.gate, chainProgram, TensorEngine.BorelFeedback.Program.input, chainGate, hj]⟩
      · obtain h | ⟨i, hi, h⟩ :=
          fold ((a :: l).zip l) (hz _ hchain) (fun _ => 0) (Or.inl ⟨0, fun _ => rfl⟩)
        · obtain ⟨x, hx⟩ := h
          exact Or.inl ⟨x, fun u t => by
            change chainGate (a :: l) j (masked u) = x
            simpa only [chainGate, ite_eq_right hj] using hx u⟩
        · exact Or.inr ⟨i, hi, fun u t => by
            change chainGate (a :: l) j (masked u) = u i
            simpa only [chainGate, ite_eq_right hj] using h u⟩
  refine ⟨?_, ?_, ?_⟩
  · intro j u v t h
    rcases select j with ⟨x, hx⟩ | ⟨i, hi, hx⟩
    · rw [hx, hx]
    · rw [hx, hx, h i hi]
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · simpa only [hx] using (measurable_const : Measurable (fun _ : Row j => x))
    · simpa only [hx] using measurable_pi_apply i
  · intro j
    rcases select j with ⟨x, hx⟩ | ⟨i, _, hx⟩
    · exact ⟨|x|, 0, fun u => by simp [hx]⟩
    · refine ⟨1, 1, fun u => ?_⟩
      simpa [hx] using
        (norm_le_pi_norm u i).trans (le_add_of_nonneg_left (zero_le_one (α := ℝ)))

lemma chain_admissible (chain : List ℕ) (k : ℕ)
    (hc : chain.IsChain fun a b => a ∈ U.reads b) (hn : chain.Nodup) :
    ChainAdmissible U chain k := by
  obtain ⟨hreads, hm, hp⟩ := chain_regular U chain hc hn
  exact ⟨hreads, ⟨hm,hp⟩, fun g => moment_free_constant _ _
    (fun j _ => hm j) (fun j _ => hp j) ⟨1,fun _ => one_ne_zero,rfl⟩⟩

end TensorEngine.BorelFeedback.VarDim
