/- The part of `Proofs/RuleCheck/Bridge3.lean` with the lemmas that use neither the proven claims nor the rule model. -/
import Mathlib.Probability.Independence.Basic
import TensorEngine.Proofs.RuleCheck.Backward2Basic
import TensorEngine.Proofs.RuleCheck.Backward3
import TensorEngine.Proofs.RuleCheck.BridgeBasic
import TensorEngine.Proofs.RuleCheck.Delta4Basic
import TensorEngine.Proofs.RuleCheck.Forward2Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 2000000

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- An input slot's contribution is present, and its quantity has its exponent's scale. -/
def SlotOK (A : Finset String) (r : String → ℝ) (o : Option Exp) (q : ℝ → ℝ) : Prop := ∃ m, o = some m ∧ Upper A r q m

/-- A gradient's common part, through a quantity relation: qm · N^eff ≤ K qg gives the scale g - eff/2. -/
theorem upper_common' {qm qg : ℝ → ℝ} {g eff : Exp} (hg : Upper A r qg g) (K : ℝ)
    (h : ∀ N : ℝ, 1 ≤ N → qm N * N ^ val A r eff ≤ K * qg N) (n0 : Nonneg qg) :
    Upper A r qm (g.add ((eff.neg).smul (1 / 2))) := upper_common hg K h n0

/-- The scatter bound uses the power of r M / P, with an attained ceiling on a maximal broadcast fibre.
    Real cotangents can have less energy on the part or cancel at either gradient scale. -/
theorem concat_scatter_slot_upper {g c : Exp} {qg qi : ℝ → ℝ} (hg : Upper A r qg g) (h0 : Nonneg qg) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qi N ≤ K * (N ^ val A r c * qg N)) :
    Upper A r qi ((one.add g).add (c.smul (1 / 2))) := by
  have hc : Upper A r (fun N => N ^ val A r c) (c.smul (1 / 2)) := upper_count_half (fun _ _ => rfl)
  have hn : Nonneg (fun N => N ^ val A r c) := fun N hN => Real.rpow_nonneg (by linarith) _
  apply upper_of_val_eq (upper_of_single (upper_mul hc hg hn h0) K hid (nonneg_mul hn h0))
  simp only [val_add, val_one, zero_add]
  ring

theorem slots1 {out : List (Option Exp)} {q : ℝ → ℝ} (h : ∃ m, out = [some m] ∧ Upper A r q m) :
    List.Forall₂ (SlotOK A r) out [q] := by
  obtain ⟨m, rfl, hU⟩ := h
  exact List.Forall₂.cons ⟨m, rfl, hU⟩ List.Forall₂.nil

theorem slots2 {out : List (Option Exp)} {q1 q2 : ℝ → ℝ}
    (h : ∃ m1 m2, out = [some m1, some m2] ∧ Upper A r q1 m1 ∧ Upper A r q2 m2) :
    List.Forall₂ (SlotOK A r) out [q1, q2] := by
  obtain ⟨m1, m2, rfl, h1, h2⟩ := h
  exact List.Forall₂.cons ⟨m1, rfl, h1⟩ (List.Forall₂.cons ⟨m2, rfl, h2⟩ List.Forall₂.nil)

/-- The quantity of op b's contributions to tensor t: the sum over its slots that read t. -/
noncomputable def slotSum (inputs : List Nat) (qs : List (ℝ → ℝ)) (t : Nat) (N : ℝ) : ℝ :=
  (((inputs.zip qs).filter fun jq => jq.1 = t).map fun jq => jq.2 N).sum

theorem upperSum_slots (t : Nat) :
    ∀ (inputs : List Nat) (out : List (Option Exp)) (qs : List (ℝ → ℝ)), List.Forall₂ (SlotOK A r) out qs →
      (∀ q ∈ qs, Nonneg q) →
      UpperSum A r (slotSum inputs qs t) ((inputs.zip out).filterMap fun (j, c) => if j = t then c else none) := by
  intro inputs
  induction inputs with
  | nil => intro out qs _ _; exact upperSum_nil fun N _ => by simp [slotSum]
  | cons j js ih =>
    intro out qs hf hn
    cases hf with
    | nil => exact upperSum_nil fun N _ => by simp [slotSum]
    | @cons o q out' qs' hoq hrest =>
      have ih' := ih out' qs' hrest (fun q' hq' => hn q' (List.mem_cons_of_mem _ hq'))
      obtain ⟨m, rfl, hU⟩ := hoq
      by_cases hj : j = t
      · subst hj
        have := upperSum_append (upperSum_single hU) ih' (q := slotSum (j :: js) (q :: qs') j)
          (fun N _ => by simp [slotSum])
        simpa using this
      · have : slotSum (j :: js) (q :: qs') t = slotSum js qs' t := by
          funext N; simp [slotSum, hj]
        rw [this]
        simpa [hj] using ih'

end TensorEngine.Rules
