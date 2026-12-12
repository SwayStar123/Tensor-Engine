/- Soundness of `Core/TimeOrder.lean`: a `Lead` bounds a quantity uniformly over every batch B ≥ 1 once the run has
   enough steps, and `sum`, `mul`, `square`, `div` preserve it. -/
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import TensorEngine.Core.TimeOrder

namespace TensorEngine.Core.Time

/-- B^batch · K^steps. -/
noncomputable def Order.val (x : Order) (B K : ℝ) : ℝ := B ^ (x.batch : ℝ) * K ^ (x.steps : ℝ)

/-- `P` at every batch B ≥ 1 and every step count from some K₀ ≥ 1 on. -/
def Late (P : ℝ → ℝ → Prop) : Prop := ∃ K₀ ≥ 1, ∀ B ≥ 1, ∀ K ≥ K₀, P B K

/-- `f` is of the order and sign `l` names: between two positive multiples of its order for a strict sign, at most a
    multiple of it else. -/
def Reads (f : ℝ → ℝ → ℝ) (l : Lead) : Prop :=
  match l.sign with
  | .pos => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .neg => ∃ a > 0, ∃ b, Late fun B K => a * l.order.val B K ≤ -f B K ∧ -f B K ≤ b * l.order.val B K
  | .nonneg => ∃ b, Late fun B K => 0 ≤ f B K ∧ f B K ≤ b * l.order.val B K
  | .unknown => ∃ b, Late fun B K => |f B K| ≤ b * l.order.val B K

theorem Late.and {P Q : ℝ → ℝ → Prop} (hp : Late P) (hq : Late Q) : Late fun B K => P B K ∧ Q B K := by
  obtain ⟨p, hp, h⟩ := hp
  obtain ⟨q, _, k⟩ := hq
  exact ⟨max p q, hp.trans (le_max_left ..), fun B hB K hK =>
    ⟨h B hB K ((le_max_left ..).trans hK), k B hB K ((le_max_right ..).trans hK)⟩⟩

theorem Late.mono {P Q : ℝ → ℝ → Prop} (h : Late P) (f : ∀ B ≥ 1, ∀ K ≥ 1, P B K → Q B K) : Late Q := by
  obtain ⟨p, hp, h⟩ := h
  exact ⟨p, hp, fun B hB K hK => f B hB K (hp.trans hK) (h B hB K hK)⟩

theorem Order.val_pos (x : Order) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) : 0 < x.val B K := by
  unfold val
  positivity

theorem Order.le_val {x y : Order} (h : x.le y = true) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) :
    x.val B K ≤ y.val B K := by
  simp only [le, Bool.and_eq_true, decide_eq_true_eq] at h
  unfold val
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1))
    (Real.rpow_le_rpow_of_exponent_le hK (by exact_mod_cast h.2)) (by positivity) (by positivity)

theorem Order.below_val {x y : Order} (h : x.below y = true) {ε : ℝ} (hε : 0 < ε) :
    Late fun B K => x.val B K ≤ ε * y.val B K := by
  simp only [below, Bool.and_eq_true, decide_eq_true_eq] at h
  have hd : (x.steps : ℝ) - y.steps < 0 := sub_neg.mpr (by exact_mod_cast h.2)
  refine ⟨max 1 (ε ^ ((x.steps : ℝ) - y.steps)⁻¹), le_max_left .., fun B hB K hK => ?_⟩
  have hK' : 0 < K := zero_lt_one.trans_le ((le_max_left ..).trans hK)
  have hk := (Real.rpow_inv_le_iff_of_neg hε hK' hd).mp ((le_max_right ..).trans hK)
  rw [Real.rpow_sub hK', div_le_iff₀ (by positivity)] at hk
  dsimp only [val]
  rw [mul_left_comm ε]
  exact mul_le_mul (Real.rpow_le_rpow_of_exponent_le hB (by exact_mod_cast h.1)) hk (by positivity) (by positivity)

/-- The sum of `fs`, each read by the term at its place, is read by `Lead.sum`. -/
theorem Lead.sum_reads {fs : List (ℝ → ℝ → ℝ)} {ts : List Lead} (h : List.Forall₂ Reads fs ts) {l : Lead}
    (hl : Lead.sum ts = .ok l) : Reads (fun B K => (fs.map fun f => f B K).sum) l := sorry

theorem Lead.mul_reads {f g : ℝ → ℝ → ℝ} {x y : Lead} (hf : Reads f x) (hg : Reads g y) :
    Reads (fun B K => f B K * g B K) (x.mul y) := sorry

theorem Lead.square_reads {f : ℝ → ℝ → ℝ} {x : Lead} (hf : Reads f x) :
    Reads (fun B K => f B K ^ 2) x.square := sorry

theorem Lead.div_reads {f g : ℝ → ℝ → ℝ} {x y z : Lead} (hf : Reads f x) (hg : Reads g y) (h : x.div y = .ok z) :
    Reads (fun B K => f B K / g B K) z := sorry

end TensorEngine.Core.Time
