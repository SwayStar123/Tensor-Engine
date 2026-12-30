/- The non-vacuity witness of `EndToEnd.end_to_end`: a decider per conjunct of `Accepted ∧ Scope` on a certificate's
   `ready` form, evaluated by the compiled core (`witness` request). Soundness: `Proofs/Core/Witness.lean`,
   `EndToEnd.witness_sound`. -/
import TensorEngine.Core.Chain
import TensorEngine.Core.NetsorTrain

namespace TensorEngine.Core.Witness

open TensorEngine.Rules Cert Netsor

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

/-- Plain SGD for every trained parameter, its descriptor bound to the executed optimizer (`Optim.unboundXf`). -/
def plain (c : Cert) : Bool :=
  c.ops.all fun g => match g.param with
    | some q => isPlain (c.xfOf q) && (Optim.unboundXf c q).isNone
    | none => true

/-- The conjuncts on the compiled program, compiled once: the SGD check and the program checks. -/
def progConjuncts (c : Cert) : List (String × Bool × String) :=
  match compile c with
  | .error e => [("compiles", false, e)]
  | .ok p =>
    [match trainCheck c p with
     | .ok () => ("compiles", true, "")
     | .error e => ("compiles", false, e),
     ("gaussFwd", p.atInit.gaussFwd, "a forward instruction is not a Gaussian pre-activation through one map"),
     ("bwdOk", p.atInit.bwdAll, "a backward instruction fails Prog.bwdOk"),
     ("fwdFresh", p.fwdAll, "a forward instruction fails Prog.fwdFresh"),
     ("gateFresh", p.gateFresh, "a backward VJP gate is not a fresh Gaussian pre-activation"),
     ("unshared", p.unshared, "a matrix is applied twice in one pass, or the program reads a norm-only form"),
     ("kinkFree", p.atInit.kinkFree, "gaussFwd fails, a relu VJP does not read a Gaussian pre-activation, or the readout applies a VJP"),
     ("kinkFresh", p.trainKinkFresh, "a relu VJP's pre-activation is not moved freshly by step 1")]

/-- `f` holds on the graph's program, if it compiles (`compiles` asks that it does). -/
def onProg (c : Cert) (f : Prog → Bool) : Bool :=
  match compile c with
  | .ok p => f p
  | .error _ => true

/-- Each conjunct as `(name, holds, why not)`; one list, so what `answer` prints is what `all` conjoins. -/
def conjuncts (c : Cert) : List (String × Bool × String) :=
  [("accepted", accepted c, "a coefficient is not strictly certified"), ("ray", ray c, "not one axis at rate one"),
   ("depth", depth c, "a repeated block"), ("given", given c, "an exponent is given"),
   ("targets", targets c, "a certified coefficient is neither sigma nor mu"),
   ("live", live c, "a parameter gets no gradient"), ("plain", plain c, "a parameter is not bound plain SGD")] ++
  progConjuncts c

def all (c : Cert) : Bool := (conjuncts c).all (·.2.1)

/-- One line per conjunct on the certificate's `ready` form, read as the strict check reads it (or the what-if
    `whatIf`, where `accepted` never holds): `<name> true|false[: reason]`; `accepted` false where it carries a no-safe
    trusted value (`Cert.trust`). -/
def answer (text : String) (whatIf : List String := []) : Except String String := do
  let c := ready { (← parse text ⟨true, whatIf, []⟩) with whatIf }
  let lines := (conjuncts c).map fun (name, ok, why) => match name, c.trust with
    | "accepted", some e => s!"{name} false: {e.text}"
    | _, _ => s!"{name} {ok}" ++ if ok then "" else s!": {why}"
  pure ("\n".intercalate lines)

end TensorEngine.Core.Witness
