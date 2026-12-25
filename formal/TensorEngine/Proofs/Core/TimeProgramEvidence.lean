/- Conditions discharged by a schedule instruction, as distinct from assumptions
   on which its stochastic interpretation still rests. -/
import Mathlib.Tactic.Linarith
import TensorEngine.Core.TimeProgram
import TensorEngine.Proofs.Core.TimePoly
import TensorEngine.Proofs.UpdateActions.AdamClock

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

/-- What `.clock` rests on (`clockBound`'s test), with gap coordinates a = 1 - β₁, b = 1 - β₂. -/
def Discharged (i : Input) : Prop :=
  i.sized ∧ i.positiveEps ∧ ¬i.zeroEps ∧ i.seen i.clocks.second ≠ [] ∧
  i.clocks.first = i.clocks.second ∧ i.clocks.first.le .zero = true ∧
  i.corrected ∧ i.secondCorrected ∧ i.damping = [(0, 1)] ∧ i.emas = true ∧
  ∃ a b, i.clocks.base = some (a,b) ∧ 0 < a ∧ a ≤ 1 ∧ 0 < b ∧ b < 1 ∧ (1 - a) ^ 2 < 1 - b

def Certified (i : Input) : Premise → Prop
  | .clock => Discharged i
  | .gaussian => Law i
  | .offset pass lhs => offset i = .offset pass lhs
  | .filterBase => i.clocks.base.isSome
  | .dominant | .hybrid => ¬i.zeroEps
  | .covarianceBound => ∃ b g, dominant i.toDemand i.stepNoise = .ok b ∧ i.grade = some g ∧ i.atMean b g (some false)
  | .noiseResponse => ∃ b g, dominant i.toDemand i.stepNoise = .ok b ∧ i.grade = some g ∧ i.atMean b g none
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
    | .ema => Certified i .clock := by
  simp only [clockBound]
  cases he : i.clocks.base with
  | none => split_ifs <;> simp_all
  | some p =>
    rcases p with ⟨a,b⟩
    simp only
    split_ifs <;> simp_all [Certified,Discharged] <;> grind

/-- The decided clock is claim `adam_clock_bound` (d) at κ = b / a, h₀ = a: on the gaps the one clock gives every
    step (batch B ≥ 1, counts K_n ≥ 1), Adam's corrected step is at most √(clockK κ h₀). The executed step is
    `adamDirS` through the program's `emas`, `corrected` and `damping` tests (differential-tested, not proved). -/
theorem certified_clock_bound {i : Input} (h : Certified i .clock) :
    ∃ a b : ℚ, i.clocks.base = some (a, b) ∧ ∀ (B : ℝ) (K : ℕ → ℝ) (ε : ℝ) (g : ℕ → ℝ) (t : ℕ), 1 ≤ B → 0 ≤ ε →
      1 ≤ t → (∀ n < t, 1 ≤ K n) →
      |Rules.Actions.adamDirS (fun n => 1 - (i.clocks.gaps (a, b) B (K n)).1)
        (fun n => 1 - (i.clocks.gaps (a, b) B (K n)).2) ε g t| ≤ Real.sqrt (Rules.Actions.clockK (b / a) a) := by
  obtain ⟨-, -, -, -, hcl, hle, -, -, -, -, a, b, hbase, ha0, ha1, hb0, hb1, hst⟩ := h
  refine ⟨a, b, hbase, fun B K ε g t hB hε ht hK => ?_⟩
  have ha : (0 : ℝ) < a := by exact_mod_cast ha0
  have hb : (0 : ℝ) < b := by exact_mod_cast hb0
  have ha1' : (a : ℝ) ≤ 1 := by exact_mod_cast ha1
  have hb1' : (b : ℝ) < 1 := by exact_mod_cast hb1
  have hst' : (1 - (a : ℝ)) ^ 2 < 1 - b := by exact_mod_cast hst
  have hκ : (b : ℝ) = (b / a) * a := by field_simp
  have hκ0 : (0 : ℝ) < b / a := div_pos hb ha
  have hph : (b : ℝ) / a * a < 1 := by rw [← hκ]; exact hb1'
  have hsta : (a : ℝ) < 2 - b / a := by
    by_contra hn
    nlinarith [mul_nonneg ha.le (show 0 ≤ (a : ℝ) - (2 - b / a) by linarith)]
  have hv : ∀ n < t, 0 < i.clocks.first.val B (K n) ∧ i.clocks.first.val B (K n) ≤ 1 := fun n hn =>
    ⟨Order.val_pos _ hB (hK n hn), by
      simpa [Order.val, Order.zero] using Order.le_val hle hB (hK n hn)⟩
  have key := Rules.Actions.abs_adamDirS_box_le (κm := b / a) (κp := b / a) (h0 := a) (ε := ε)
    (h := fun n => a * i.clocks.first.val B (K n)) (κ := fun _ => b / a) (t := t) hκ0 le_rfl ha1'
    hph hsta hε ht (fun n hn => ⟨mul_pos ha (hv n hn).1, by nlinarith [(hv n hn).2]⟩)
    (fun _ _ => ⟨le_rfl, le_rfl⟩) g
  rw [max_self] at key
  have e1 : (fun n => 1 - (i.clocks.gaps (a, b) B (K n)).1) = fun n => 1 - a * i.clocks.first.val B (K n) := by
    funext n
    simp [Clocks.gaps]
  have e2 : (fun n => 1 - (i.clocks.gaps (a, b) B (K n)).2) =
      fun n => 1 - b / a * (a * i.clocks.first.val B (K n)) := by
    funext n
    simp only [Clocks.gaps, ← hcl]
    rw [← mul_assoc, div_mul_cancel₀ _ ha.ne']
  rw [e1, e2]
  exact key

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
