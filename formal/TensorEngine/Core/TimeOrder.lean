/- Growth orders of a training run, and the leading part of a sum of terms with known orders and signs (verified core).

   A quantity of a run of K steps at batch B (the parameter's own batch, D = B K examples) has order B^batch K^steps.
   A `Lead` bounds it uniformly over every batch B ≥ 1 as K grows: two-sided where its sign is known, from above where
   not. `sum` adds terms: one strictly below another as K grows drops out, the others share one sign or the sum's is
   open; two orders that cross between the batch and the steps have no common leading monomial and are refused with
   both. Soundness: `Proofs/Core/TimeOrder.lean`. -/
import TensorEngine.Rules.Exp

namespace TensorEngine.Core.Time

/-- B^batch · K^steps. -/
structure Order where
  batch : Rat
  steps : Rat
deriving DecidableEq, Repr, Inhabited

namespace Order

def zero : Order := ⟨0, 0⟩

/-- 1 / K = B / D. -/
def horizon : Order := ⟨0, -1⟩

def add (x y : Order) : Order := ⟨x.batch + y.batch, x.steps + y.steps⟩

def sub (x y : Order) : Order := ⟨x.batch - y.batch, x.steps - y.steps⟩

def smul (k : Rat) (x : Order) : Order := ⟨k * x.batch, k * x.steps⟩

/-- At most `y` at every batch and step count ≥ 1. -/
def le (x y : Order) : Bool := x.batch ≤ y.batch && x.steps ≤ y.steps

/-- Vanishing against `y` as the steps grow, uniformly in the batch. -/
def below (x y : Order) : Bool := x.batch ≤ y.batch && x.steps < y.steps

end Order

/-- Why an order is not read. -/
inductive Refusal where
  | crossing (x y : Order)                -- neither is at most the other: they meet at a batch K^s
  | growing (i : Nat)                     -- gap 1 - beta_i grows along the batch or the steps
  | pole                                  -- a denominator is zero, or its sign is not known
  | ratio (j : Nat)                       -- tail j's ratio is not in (0, 1)
  | cancels (x : Order)                   -- the terms at the leading order may cancel
  | empty                                 -- a sum of no terms
deriving DecidableEq, Repr

/-- What is known of a quantity's sign: `nonneg` and `unknown` bound it from above only. -/
inductive Sgn where
  | pos | neg | nonneg | unknown
deriving DecidableEq, Repr, Inhabited

namespace Sgn

def mul : Sgn → Sgn → Sgn
  | pos, s | s, pos => s
  | neg, neg => pos
  | nonneg, nonneg => nonneg
  | _, _ => unknown

def square : Sgn → Sgn
  | pos | neg => pos
  | _ => nonneg

/-- Two-sided: the sign is strict. -/
def exact : Sgn → Bool
  | pos | neg => true
  | _ => false

end Sgn

structure Lead where
  order : Order
  sign : Sgn
deriving DecidableEq, Repr, Inhabited

/-- The larger of two orders, one of which is at most the other everywhere. -/
def top (x y : Order) : Except Refusal Order :=
  if x.le y then .ok y else if y.le x then .ok x else .error (.crossing x y)

namespace Lead

/-- The terms not strictly below an exact one. -/
def survivors (terms : List Lead) : List Lead :=
  terms.filter fun t => !terms.any fun u => u.sign.exact && t.order.below u.order

/-- The sign of a sum of `terms` whose largest order is `o`. -/
def sumSign (o : Order) (terms : List Lead) : Sgn :=
  if terms.all (·.sign == .neg) then .neg
  else if terms.all fun t => t.sign == .pos || t.sign == .nonneg then
    if terms.any fun t => t.order == o && t.sign == .pos then .pos else .nonneg
  else .unknown

/-- The leading part of a sum. -/
def sum (terms : List Lead) : Except Refusal Lead :=
  match survivors terms with
  | [] => .error .empty
  | t :: ts => do
    let o ← ts.foldlM (init := t.order) fun o u => top o u.order
    return ⟨o, sumSign o (t :: ts)⟩

def mul (x y : Lead) : Lead := ⟨x.order.add y.order, x.sign.mul y.sign⟩

def square (x : Lead) : Lead := ⟨x.order.smul 2, x.sign.square⟩

/-- `x / y`, `y` two-sided. -/
def div (x y : Lead) : Except Refusal Lead :=
  if y.sign.exact then .ok ⟨x.order.sub y.order, x.sign.mul y.sign⟩ else .error .pole

end Lead

end TensorEngine.Core.Time
