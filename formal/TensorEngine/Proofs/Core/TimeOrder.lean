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

theorem Order.le_val {x y : Order} (h : x.le y = true) {B K : ℝ} (hB : 1 ≤ B) (hK : 1 ≤ K) :
    x.val B K ≤ y.val B K := sorry

theorem Order.below_val {x y : Order} (h : x.below y = true) {ε : ℝ} (hε : 0 < ε) :
    Late fun B K => x.val B K ≤ ε * y.val B K := sorry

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
