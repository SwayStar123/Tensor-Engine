/- The non-vacuity witness of `EndToEnd.end_to_end`: a decider per conjunct of `Accepted ∧ Scope` on a certificate's
   `ready` form, evaluated by the compiled core (`witness` request). Soundness: `Proofs/Core/Witness.lean`,
   `EndToEnd.witness_sound`. -/
import TensorEngine.Core.Chain
import TensorEngine.Core.NetsorTrain

namespace TensorEngine.Core.Witness

open TensorEngine.Rules Cert Netsor

/-- The same bound graph at exponent point `y`. -/
def atPoint (c : Cert) (y : List Rat) : Cert := { c with lp := { c.lp with point := y } }

/-- Every coefficient is certified in the strict check (no what-if, no prior solve). -/
def accepted (c : Cert) : Bool :=
  c.whatIf.isEmpty && (List.range c.lp.steps.length).all fun k =>
    (verdict c (splitsOf c (replays c)) (errors c) (unmet c) (pinWhy [] c) k).isNone

def ray (c : Cert) : Bool := decide (c.weights = [(c.axis, 1)])

def depth (c : Cert) : Bool := c.streams.isEmpty

def given (c : Cert) : Bool := c.given.isEmpty

/-- Every certified coefficient is an init scale or an update size. -/
def targets (c : Cert) : Bool :=
  c.lp.steps.all fun st => match c.vars[st.target]? with
    | some ("sigma", _) | some ("mu", _) => true
    | _ => false

/-- Every parameter's op passes it a gradient. -/
def live (c : Cert) : Bool := c.ops.all fun g => g.param.isNone || g.live

def isPlain : Option Structure.Desc → Bool
  | some .plain => true
  | _ => false

/-- Plain SGD for every trained parameter. -/
def plain (c : Cert) : Bool :=
  c.ops.all fun g => match g.param with
    | some q => isPlain (c.xfOf q)
    | none => true

/-- The graph compiles at the certificate's own point and passes the SGD check. -/
def compiles (c : Cert) : Except Refusal Unit := do
  let p ← compile (atPoint c c.lp.point)
  trainCheck (atPoint c c.lp.point) p

def isOk : Except Refusal Unit → Bool
  | .ok () => true
  | .error _ => false

def all (c : Cert) : Bool :=
  accepted c && ray c && depth c && given c && targets c && live c && plain c && isOk (compiles c)

/-- One line per conjunct on the parsed certificate's `ready` form: `<name> true|false[: reason]`. -/
def answer (text : String) : Except String String := do
  let c := ready (← parse text)
  let line (name : String) (ok : Bool) (why : String := "") :=
    s!"{name} {ok}" ++ if ok then "" else s!": {why}"
  let compiled := match compiles c with
    | .ok () => line "compiles" true
    | .error e => line "compiles" false e
  pure ("\n".intercalate [
    line "accepted" (accepted c) "a coefficient is not strictly certified",
    line "ray" (ray c) "not one axis at rate one",
    line "depth" (depth c) "a repeated block",
    line "given" (given c) "an exponent is given",
    line "targets" (targets c) "a certified coefficient is neither sigma nor mu",
    line "live" (live c) "a parameter gets no gradient",
    line "plain" (plain c) "a parameter is not plain SGD",
    compiled])

end TensorEngine.Core.Witness
