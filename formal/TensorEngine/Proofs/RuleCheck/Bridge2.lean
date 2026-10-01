/- Bridges from the per-op backward theorems to the backward graph theorem: `BwdHyp` packages, op kind by op kind,
   the hypotheses of a per-op backward theorem (its claim on the real gradient quantities, the forward scales it
   reads, its parameters' scales) besides the output gradient's scale; `bwdHyp_slots` derives every input slot's
   contribution from it; `backward_graph_sound_of_claims` instantiates the reverse-order graph theorem: every
   tensor's gradient has the scale the backward pass computes. Concat has no constructor yet (its per-op theorems
   are stated slot by slot over zips). -/
import TensorEngine.Proofs.RuleCheck.Bridge

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The reverse-order graph theorem over any family of ops (`toNode` gives each its node), with local soundness as
    an `UpperSum` of the contributions an op makes to a tensor (an op may read a tensor in several slots). -/
theorem backward_graph_sound_gen {α : Type} (hr : ∀ a, 0 ≤ r a) (nodes : List α) (toNode : α → BNode)
    (seed : Nat → List Exp) (G : Nat → Option Exp)
    (hG : ∀ t, G t = maxList (seed t ++ nodes.flatMap (fun b => bcontrib G (toNode b) t)))
    (htopo : ∀ b ∈ nodes, ∀ j ∈ (toNode b).inputs, j < (toNode b).output)
    (q : Nat → ℝ → ℝ) (seedQ : Nat → ℝ → ℝ) (qc : α → Nat → ℝ → ℝ) (K : ℝ)
    (hsum : ∀ t (N : ℝ), 1 ≤ N → q t N ≤ K * (seedQ t N + (nodes.map fun b => qc b t N).sum))
    (hseed : ∀ t, UpperSum A r (seedQ t) (seed t)) (nseed : ∀ t, Nonneg (seedQ t))
    (nqc : ∀ b t, Nonneg (qc b t))
    (hzero : ∀ b ∈ nodes, ∀ {t}, (G (toNode b).output = none ∨ t ∉ (toNode b).inputs) → ∀ N : ℝ, 1 ≤ N →
      qc b t N = 0)
    (hloc : ∀ b ∈ nodes, ∀ g, G (toNode b).output = some g → Upper A r (q (toNode b).output) g →
      ∀ t, UpperSum A r (qc b t) (bcontrib G (toNode b) t)) :
    ∀ t e, G t = some e → Upper A r (q t) e := by
  let B : Nat := (nodes.map fun b => (toNode b).output).foldr Nat.max 0 + 1
  have hB : ∀ b ∈ nodes, (toNode b).output < B := by
    intro b hb
    have key : ∀ (l : List Nat) (x : Nat), x ∈ l → x ≤ l.foldr Nat.max 0 := by
      intro l
      induction l with
      | nil => simp
      | cons y l ih =>
        intro x hx
        simp only [List.foldr_cons]
        rcases List.mem_cons.mp hx with rfl | hx
        · exact Nat.le_max_left _ _
        · exact le_trans (ih x hx) (Nat.le_max_right _ _)
    have := key (nodes.map fun b => (toNode b).output) _ (List.mem_map.mpr ⟨b, hb, rfl⟩)
    omega
  suffices hP : ∀ (n t : Nat), B - t = n → ∀ e, G t = some e → Upper A r (q t) e from fun t e he => hP _ t rfl e he
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    intro t ht e he
    have hcon : ∀ b ∈ nodes, UpperSum A r (qc b t) (bcontrib G (toNode b) t) := by
      intro b hb
      by_cases hin : t ∈ (toNode b).inputs
      · cases hgo : G (toNode b).output with
        | none =>
          have : bcontrib G (toNode b) t = [] := by unfold bcontrib; rw [hgo]
          rw [this]; exact upperSum_nil fun N hN => (hzero b hb (Or.inl hgo) N hN).le
        | some g =>
          have hlt : t < (toNode b).output := htopo b hb t hin
          have hout : Upper A r (q (toNode b).output) g :=
            ih (B - (toNode b).output) (by have := hB b hb; omega) (toNode b).output rfl g hgo
          exact hloc b hb g hgo hout t
      · have : bcontrib G (toNode b) t = [] := by
          cases hc : bcontrib G (toNode b) t with
          | nil => rfl
          | cons c cs => exact absurd (mem_inputs_of_bcontrib (hc ▸ List.mem_cons_self)) hin
        rw [this]; exact upperSum_nil fun N hN => (hzero b hb (Or.inr hin) N hN).le
    have hall : UpperSum A r (fun N => seedQ t N + (nodes.map fun b => qc b t N).sum)
        (seed t ++ nodes.flatMap (fun b => bcontrib G (toNode b) t)) :=
      upperSum_append (hseed t) (upperSum_sum_flatMap nodes (fun b => qc b t) (fun b => bcontrib G (toNode b) t) hcon
        (fun b _ => nqc b t)) (fun N _ => le_refl _)
    have hq : UpperSum A r (q t) (seed t ++ nodes.flatMap (fun b => bcontrib G (toNode b) t)) :=
      upperSum_of_le hall K (hsum t) (fun N hN => add_nonneg (nseed t N hN)
        (List.sum_nonneg fun y hy => by
          obtain ⟨b, _, rfl⟩ := List.mem_map.mp hy
          exact nqc b t N hN))
    exact upper_of_upperSum hr hq (by rw [← hG t]; exact he)

end TensorEngine.Rules
