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

/-- One slot of a concatenation's training-scale backward: max(g, g + x - cat). -/
theorem concat_slot_upper (hr : ∀ a, 0 ≤ r a) {g cat x : Exp} {qg qc qi qx : ℝ → ℝ} (hg : Upper A r qg g)
    (hcatq : Lower A r qc cat) (n0 : Nonneg qg) (hx : Upper A r qx x) (nx : Nonneg qx) (K : ℝ)
    (hid : ∀ N : ℝ, 1 ≤ N → qi N ≤ K * (qg N + qg N * qx N / qc N)) :
    Upper A r qi ((one.add g).max (((one.add g).add x).sub cat)) := by
  have hqcpos : ∀ N : ℝ, 1 ≤ N → 0 < qc N := fun N hN => by
    obtain ⟨c, hc, hcq⟩ := hcatq
    exact lt_of_lt_of_le (mul_pos hc (Real.rpow_pos_of_pos (by linarith) _)) (hcq N hN)
  refine upper_max2 hr (q1 := fun N => max K 0 * qg N) (q2 := fun N => max K 0 * (qg N * qx N / qc N))
    (upper_of_val_eq (upper_const_mul hg K n0) (by simp)) ?_ (fun N hN => ?_)
  · have := upper_const_mul (upper_div_lower (upper_mul hg hx n0 nx) hcatq (nonneg_mul n0 nx)) K
      (fun N hN => div_nonneg (mul_nonneg (n0 N hN) (nx N hN)) (hqcpos N hN).le)
    exact upper_of_val_eq this (by simp <;> ring)
  · have := hid N hN
    have a1 := n0 N hN
    have a2 : 0 ≤ qg N * qx N / qc N := div_nonneg (mul_nonneg (n0 N hN) (nx N hN)) (hqcpos N hN).le
    nlinarith [le_max_left K 0, le_max_right K 0]

theorem concat_training_slots (hr : ∀ a, 0 ≤ r a) {g cat : Exp} {qg qc : ℝ → ℝ} (hg : Upper A r qg g)
    (hcatq : Lower A r qc cat) (n0 : Nonneg qg) (K : ℝ) :
    ∀ (n : Nat) (xs : List Exp) (qs qx : List (ℝ → ℝ)), xs.length ≤ n → qs.length = xs.length →
      List.Forall₂ (fun x (p : (ℝ → ℝ) × (ℝ → ℝ)) => Upper A r p.2 x ∧ Nonneg p.2 ∧
        ∀ N : ℝ, 1 ≤ N → p.1 N ≤ K * (qg N + qg N * p.2 N / qc N)) xs (qs.zip qx) →
      List.Forall₂ (SlotOK A r) (List.map (some ∘ fun x => x.1.max ((x.1.add x.2).sub cat))
        ((List.replicate n (one.add g)).zip xs)) qs := by
  intro n xs
  induction xs generalizing n with
  | nil => intro qs qx _ hq _; simp at hq; subst hq; simp
  | cons x xs ih =>
    intro qs qx hn hq hf
    cases n with
    | zero => simp at hn
    | succ n =>
      cases qs with
      | nil => simp at hq
      | cons q qs =>
        cases qx with
        | nil => cases hf
        | cons qxx qx =>
          cases hf with
          | cons hx hrest =>
            simp only [List.replicate_succ, List.zip_cons_cons, List.map_cons]
            exact List.Forall₂.cons ⟨_, rfl, concat_slot_upper hr hg hcatq n0 hx.1 hx.2.1 K hx.2.2⟩
              (ih n qs qx (by simp at hn; omega) (by simpa using hq) hrest)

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
