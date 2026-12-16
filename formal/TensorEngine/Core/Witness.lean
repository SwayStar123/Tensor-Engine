/- The non-vacuity witness of `EndToEnd.end_to_end`: a decider per conjunct of `Accepted ∧ Scope` on a certificate's
   `ready` form, evaluated by the compiled core (`witness` request). Soundness: `Proofs/Core/Witness.lean`,
   `EndToEnd.witness_sound`. -/
import TensorEngine.Core.CertData
import TensorEngine.Core.Chain
import TensorEngine.Core.Netsor
import TensorEngine.Core.NetsorLimit
import TensorEngine.Core.NetsorTrain
import TensorEngine.Core.Pins
import TensorEngine.Core.Verdict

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

/-- `f` holds on the graph's program, if it compiles (`compiles` asks that it does). -/
def onProg (c : Cert) (f : Prog → Bool) : Bool :=
  match compile c with
  | .ok p => f p
  | .error _ => true

/-- Every backward instruction passes `Prog.bwdOk`. -/
def bwdAll (p : Prog) : Bool := (List.range p.instrs.length).all fun j => decide (j < p.forward) || p.bwdOk j

/-- Every forward instruction passes `Prog.fwdFresh`. -/
def fwdAll (p : Prog) : Bool := (List.range p.forward).all p.fwdFresh

/-- Each conjunct as `(name, holds, why not)`; one list, so what `answer` prints is what `all` conjoins. -/
def conjuncts (c : Cert) : List (String × Bool × String) :=
  let built := compiles c
  [("accepted", accepted c, "a coefficient is not strictly certified"), ("ray", ray c, "not one axis at rate one"),
   ("depth", depth c, "a repeated block"), ("given", given c, "an exponent is given"),
   ("targets", targets c, "a certified coefficient is neither sigma nor mu"),
   ("live", live c, "a parameter gets no gradient"), ("plain", plain c, "a parameter is not plain SGD"),
   match built with
   | .ok () => ("compiles", true, "")
   | .error e => ("compiles", false, e),
   ("gaussFwd", onProg c Prog.gaussFwd, "a forward instruction is not a Gaussian pre-activation through one map"),
   ("bwdOk", onProg c bwdAll, "a backward instruction fails Prog.bwdOk"),
   ("fwdFresh", onProg c fwdAll, "a forward instruction fails Prog.fwdFresh")]

def all (c : Cert) : Bool := (conjuncts c).all (·.2.1)

/-- One line per conjunct on the parsed certificate's `ready` form: `<name> true|false[: reason]`. -/
def answer (text : String) : Except String String := do
  let c := ready (← parse text)
  pure ("\n".intercalate ((conjuncts c).map fun (name, ok, why) => s!"{name} {ok}" ++ if ok then "" else s!": {why}"))

end TensorEngine.Core.Witness
