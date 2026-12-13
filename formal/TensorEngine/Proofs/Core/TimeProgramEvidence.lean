/- Conditions discharged by a schedule instruction, as distinct from assumptions
   on which its stochastic interpretation still rests. -/
import TensorEngine.Core.StepBound
import TensorEngine.Core.TimeProgram
import Mathlib.Tactic.Linarith

namespace TensorEngine.Core.Time.Program

def Law (i : Input) : Prop :=
  i.gaussian = some true ∧ i.window = some true ∧ ¬i.declared ∧ i.dominant ≠ some true ∧
  (i.fixed → i.stationary ≠ .centred)

theorem law_of_gaussian {i : Input} (h : gaussian i) : Law i := by
  simp [gaussian] at h
  obtain ⟨⟨hg,hw⟩,h⟩ := h
  unfold unused at h
  simp [whenP, Option.isSome_iff_ne_none] at h hg hw
  unfold Law
  cases he : i.gaussian <;> cases hf : i.window <;> simp_all
  split_ifs at h
  grind

/-- What a moving-beta bound rests on, with gap coordinates a = 1 - β₁, b = 1 - β₂. -/
def Discharged (i : Input) (condition : Rat → Rat → Prop) : Prop :=
  i.sized ∧ i.positiveEps ∧ ¬i.zeroEps ∧
  i.seen i.clocks.first = i.seen i.clocks.second ∧ i.seen i.clocks.second ≠ [] ∧
  ∃ a b, i.clocks.base = some (a,b) ∧ 0 < a ∧ a ≤ 1 ∧ 0 < b ∧ b < 1 ∧ condition a b

/-- The decided step bound of every pair (claim `step_bound` (d)), at the base gaps. -/
def StepBounded (i : Input) (a b : Rat) : Prop :=
  i.bounds ≠ [] ∧ ∀ p ∈ i.bounds, Filter.homogeneous p = true ∧ Filter.boundedAt (a, b) p = true

private theorem stepBounded_spec {i : Input} {a b : Rat} (h : i.stepBounded (a, b) = true) : StepBounded i a b := by
  simp only [Input.stepBounded, Bool.and_eq_true, Bool.not_eq_true', List.all_eq_true, Bool.and_eq_true] at h
  exact ⟨fun e => by simp [e] at h, h.2⟩

/-- The bias-corrected EMA over an EMA of claim `adam_clock_bound` (d): κ = b / a, h₀ = a. -/
def CorrectedEmas (i : Input) (a b : Rat) : Prop :=
  i.emas = true ∧ i.corrected ∧ i.secondCorrected ∧ (1 - a) ^ 2 < 1 - b

def Certified (i : Input) : Premise → Prop
  | .stepBound => Discharged i fun a b => ¬i.corrected ∧ ¬i.secondCorrected ∧ StepBounded i a b
  | .clock => Discharged i (CorrectedEmas i)
  | .gaussian => Law i
  | .offset pass lhs => offset i = .offset pass lhs
  | .filterBase => i.clocks.base.isSome
  | .dominant | .hybrid => ¬i.zeroEps
  | _ => True

def Granted (i : Input) (ps : List Premise) : Prop := ∀ p ∈ ps, Certified i p

variable {i : Input} {ps qs : List Premise}

@[simp] theorem granted_append : Granted i (ps ++ qs) ↔ Granted i ps ∧ Granted i qs := by
  simp [Granted,or_imp,forall_and]

@[simp] theorem granted_cons {p} : Granted i (p :: ps) ↔ Certified i p ∧ Granted i ps := List.forall_mem_cons

@[simp] theorem granted_nil : Granted i [] := by simp [Granted]

@[simp] theorem granted_when {b p} : Granted i (whenP b p) ↔ (b → Certified i p) := by
  cases b <;> simp [whenP]

theorem clock_bound_spec (i : Input) :
    match clockBound i with
    | .none => ¬i.sized ∨ i.seen i.clocks.second = []
    | .assumed => True
    | .bounded => Certified i .stepBound
    | .ema => Certified i .clock := by
  simp only [clockBound]
  cases he : i.clocks.base with
  | none => split_ifs <;> simp_all
  | some p =>
    rcases p with ⟨a,b⟩
    simp only
    split_ifs <;> simp_all [Certified,Discharged,CorrectedEmas,stepBounded_spec]

theorem granted_clock (i : Input) : Granted i (clockPremises i) := by
  have hb := clock_bound_spec i
  simp only [clockPremises, granted_append, granted_when, granted_cons, Certified, granted_nil, and_true]
  cases he : clockBound i <;> rw [he] at hb <;> split_ifs <;> simp_all [Certified]

theorem granted_offset (i : Input) (ps : List Premise) (h : Granted i ps) : Granted i (withOffset i ps) := by
  have ok : Certified i (offset i) ∧ ((offset i matches .offset ..) → i.clocks.base.isSome) := by
    generalize he : offset i = p
    have eq := he
    simp only [offset,Id.run,pure,Pure.pure] at he
    cases hb : i.clocks.base <;> simp only [hb,Option.isNone] at he
    all_goals
      repeat' first
      | (cases he
         exact ⟨by first | exact eq | trivial,by simp⟩)
      | split at he
  simp only [withOffset,granted_append,granted_when,granted_cons,granted_nil]
  exact ⟨⟨h,fun e => ok.2 (Bool.and_eq_true_iff.mp e).2⟩,ok.1,by simp⟩

end TensorEngine.Core.Time.Program
