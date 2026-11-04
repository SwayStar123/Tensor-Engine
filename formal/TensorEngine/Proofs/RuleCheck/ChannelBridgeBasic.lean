/- The part of `Proofs/RuleCheck/ChannelBridge.lean` with the lemmas that use neither the proven claims nor the rule
   model. -/
import TensorEngine.Proofs.RuleCheck.ChannelGraphBasic
import TensorEngine.Proofs.RuleCheck.ConcatBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- Channel c (0 shared, 1 local, 2 prop, 3 prop_grown) of a change quantity / value; its name, parameters (live only
    in shared), context. -/
def chq (q : ChangeQ) : Fin 4 → (ℝ → ℝ)
  | 0 => q.2.1
  | 1 => q.2.2.1
  | 2 => q.2.2.2.1
  | 3 => q.2.2.2.2

def chv (v : ChangeVal) : Fin 4 → Option Exp
  | 0 => v.2.1
  | 1 => v.2.2.1
  | 2 => v.2.2.2.1
  | 3 => v.2.2.2.2

def chName : Fin 4 → String
  | 0 => "shared"
  | 1 => "local"
  | 2 => "prop"
  | 3 => "prop_grown"

theorem ChangeR.fwd {q : ChangeQ} {v : ChangeVal} (h : ChangeR A r q v) : Upper A r q.1 v.1 := h.1

theorem ChangeR.ch {q : ChangeQ} {v : ChangeVal} (h : ChangeR A r q v) (c : Fin 4) : OptScale A r (chq q c) (chv v c) := by
  obtain ⟨_, h1, h2, h3, h4⟩ := h
  match c with
  | 0 => exact h1
  | 1 => exact h2
  | 2 => exact h3
  | 3 => exact h4

theorem forall₂_zip_concat_ch (c : Fin 4) {qIn : List ChangeQ} {vs : List ChangeVal} {sizes : List Exp}
    {ns : List (ℝ → ℝ)} (hvs : List.Forall₂ (ChangeR A r) qIn vs)
    (hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) ns sizes)
    (h0 : ∀ q ∈ qIn, Nonneg (chq q c)) :
    List.Forall₂ (ConcatPart A r) ((vs.map (chv · c)).zip sizes) ((qIn.map (chq · c)).zip ns) := by
  induction hvs generalizing sizes ns with
  | nil => simp
  | @cons q v qs vs' hqv _ ih =>
    cases hns with
    | nil => simp
    | @cons n sz ns' sizes' hn hrest =>
      simp only [List.map_cons, List.zip_cons_cons]
      exact List.Forall₂.cons ⟨hqv.ch c, h0 q List.mem_cons_self, hn⟩
        (ih hrest (fun q' hq' => h0 q' (List.mem_cons_of_mem _ hq')))

end TensorEngine.Rules
