/- The scalar program fed to jets.Jet: its value and executed pullback factor
   (not the derivative through a stop). The coefficient ring can itself consist
   of truncated series; activation values and slopes are external Taylor data. -/
import Mathlib.Tactic.Ring
import Mathlib.Algebra.Field.Rat
import TensorEngine.Core.ScalarMap

namespace TensorEngine.Core.ScalarMap

variable {R : Type} [CommRing R]

abbrev Pair (R : Type) := R × R

def scale (c : R) (x : Pair R) : Pair R := (c * x.1, c * x.2)

structure Env (R : Type) where
  input : Nat → Pair R
  literal : ℚ → R
  act : Nat → R → Pair R

abbrev Other (R : Type) := Nat → Pair R → Pair R → Pair R

def eval (env : Env R) (f : R) (o : Other R) : Expr → Pair R
  | .input i => env.input i
  | .literal q => (env.literal q, 0)
  | .fac => (f, 0)
  | .act i =>
    let a := env.act i (env.input i).1
    (a.1, a.2 * (env.input i).2)
  | .stop a => ((eval env f o a).1, 0)
  | .add a b => eval env f o a + eval env f o b
  | .mul a b =>
    let x := eval env f o a
    let y := eval env f o b
    (x.1 * y.1, x.2 * y.1 + x.1 * y.2)
  | .other i a b => o i (eval env f o a) (eval env f o b)

/-- Changing every coordinate-dependent operation leaves both series unchanged.
    A free or growing factor can vary too, unless its value is fixed (including zero). -/
theorem scalar_sound (e : Expr) (env : Env R) (o p : Other R) (f g : R) (fixed : Bool)
    (same : fixed = true → f = g) (ok : scalar fixed e = true) :
    eval env f o e = eval env g p e := by
  induction e <;> simp [scalar] at ok <;> simp_all [eval]

/-- At degree one the output and pullback equal their unit-factor versions times f,
    without assuming f is invertible. Opaque operations need no homogeneity law. -/
theorem degree_sound (e : Expr) (env : Env R) (o : Other R) (f : R) (n : Nat)
    (ok : degree e = some n) :
    eval env f o e = scale (f ^ n) (eval env 1 o e) := by
  induction e generalizing n with
  | mul a b ha hb =>
    cases da : degree a <;> cases db : degree b <;> simp [degree, da, db, Seq.seq] at ok
    subst n
    rw [eval, ha _ da, hb _ db, eval]
    simp [scale, pow_add]
    constructor <;> ring
  | add a b ha hb | other _ a b ha hb =>
    simp [degree] at ok
    obtain ⟨⟨da, db⟩, rfl⟩ := ok
    simp [eval, ha 0 da, hb 0 db, scale] <;> rfl
  | stop a ha =>
    simp [degree] at ok
    obtain ⟨da, rfl⟩ := ok
    simp [eval, ha 0 da, scale]
  | _ =>
    simp [degree] at ok
    subst n
    simp [eval, scale]

/-- The coefficient and monomial returned to affine_lineage, for every value
    of the power, including a power not yet solved for. -/
theorem multiple_sound (e : Expr) (env : Env ℚ) (lit : env.literal = id) (o : Other ℚ)
    (base power q : ℚ) (known usePower : Bool) (ok : multiple base known e = some (q, usePower)) :
    (usePower = true → known = true) ∧
    eval env (base * power) o e = scale (if usePower then q * power else q) (env.input 0) := by
  unfold multiple at ok
  split at ok <;> (try split_ifs at ok) <;> simp_all [eval, scale, mul_comm]
  all_goals rw [← ok.1]; simp

end TensorEngine.Core.ScalarMap
