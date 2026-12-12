/- Forward regime reads in certificates: ordinary operands only, witnessed at the solved point
   without a divisor premise or assumed at that use. -/
import TensorEngine.Core.Divisor

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

def regime : Expr → Bool
  | .regime .. => true
  | _ => false

/-- Bare operands of the specialized rule. A named input uses the same slot lookup as `eval`. -/
def operand (env : Env) : Expr → Except String (Option Nat)
  | .input i => pure (some i)
  | .item .input (some n) => (env.op.slots.findIdx? (· == n)).elim (throw s!"no input {n}") (pure ∘ some)
  | .var .sigma | .var .grown => pure Option.none
  | _ => throw "a regime operand is not a bare input or parameter scale"

/-- The reads in the specialized expression. Refuse an untracked context rather than lose a read. -/
def regimeReads (axis : String) (env : Env) : Expr → Except String (List Regime)
  | .regime x gain _ what => do
    if gain.has regime then throw "nested regime gain"
    let [t] ← (eval env gain).run' {} | throw "a regime gain is not one term"
    let some r := termRow axis t [] | throw s!"a regime gain is not along {axis}"
    if !r.form.isEmpty then throw "a regime gain reads an unknown"
    pure [⟨← operand env x, -r.bound, what⟩]
  | .seq a b | .sum a b | .cat a b => return (← regimeReads axis env a) ++ (← regimeReads axis env b)
  | .letE n a b => do
    let some inner := binding env n a | throw "a regime binding does not evaluate"
    return (← regimeReads axis env a) ++ (← regimeReads axis inner b)
  | .ite (.flag .floorBound) a b =>
    if env.flag .floorBound then regimeReads axis env a else regimeReads axis env b
  | e => if e.has regime then throw "a regime read in an unsupported position" else pure []

/-- A member contributes imposed rows, or uses its own premise. Roots are attained forward witnesses. -/
structure Assessment where
  rows : List Entry := []
  assumed : List String := []
  roots : List String := []

def fallback (c : Cert) (name : String) (rows : List Entry) : Assessment :=
  if rows.any (·.toOption.isNone) && statedMember c name then
    { rows := rows.filter (·.toOption.isSome), assumed := [name] }
  else
    { rows := rows.map fun r => r.mapError fun e =>
        { e with text := s!"{e.text}; needs {name}, not stated or decided" } }

/-- No forward scale used here may depend on a divisor attainment premise, even transitively. -/
def witnessed (c : Cert) (rs : List Replay) : List Replay :=
  rs.map fun r => do
    let rp ← r
    if !rp.attained || (c.ops[rp.op]?).all (fun g => (g.node c).zero) then
      throw (Rejection.mk "desideratum coverage" "forward scale not attained without a divisor premise")
    pure rp

def Regime.tensor (g : GOp) (r : Regime) : Option String :=
  match r.input with
  | some i => g.ins[i]?
  | none => g.param

def regimePremise (g : GOp) (r : Regime) (t : String) : String :=
  let slot := r.input.elim "parameter" fun i => s!"input {i}"
  memberName "nondegenerate" s!"{Protocol.pctEncode t} ({slot}, {Protocol.pctEncode r.what}) at {g.out}"

def regimeScale (c : Cert) (ss : Scales) (r : Regime) (t : String) : Option Rat :=
  if r.input.isNone then (varOf c "sigma" t).map c.lp.at
  else if produced c t then (ss.lookup t).bind Except.toOption
  else some 0

def regimeAssessment (c : Cert) (ss : Scales) (g : GOp) (r : Regime) : Assessment :=
  match r.tensor g with
  | none => { rows := [.error (.other s!"missing regime operand at {g.out}")] }
  | some t =>
    if (regimeScale c ss r t).any (fun q => 0 ≤ q + r.gain) then
      { roots := if r.input.isSome then [t] else [] }
    else fallback c (regimePremise g r t)
      [.error ⟨"desideratum coverage", s!"no attained forward witness for {t} at {g.out} with gain {r.gain}"⟩]

def regimeCalls (c : Cert) (rs : List Replay) (ss : Scales) (j : Nat) (g : GOp) : List Assessment :=
  let ks := recipeCalls c "F" j "forward"
  if ks.isEmpty then [{ rows := [.error (.other s!"no recipe forward call for {g.out}'s regime reads")] }]
  else ks.flatMap fun k => match rs.getD k (.error (.other s!"no call {k}")) with
    | .error e => [{ rows := [.error (e.prefixed s!"regime reads of call {k}: ")] }]
    | .ok rp => rp.regimes.map (regimeAssessment c ss g)

end TensorEngine.Core.Cert
