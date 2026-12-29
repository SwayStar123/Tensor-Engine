/- A backward product has CLT scale for arbitrary signals if its Gaussian
   transpose stays tall. Read the entire family, not just this solve's ray. -/
import TensorEngine.Core.CertData

namespace TensorEngine.Core.Cert.Spectral

open TensorEngine.Rules

structure Fans where
  rows : Nat
  cols : Nat
  out : Exp
  inp : Exp

/-- Either a strict gap at the base that cannot close, or strict separation on
    every axis growing the input (so the ratio tends to zero on every width ray). -/
def Fans.tall (f : Fans) : Bool :=
  0 < f.rows && 0 < f.cols && f.out.le f.inp &&
    (f.rows < f.cols || f.inp.axes.all fun x => f.inp.get x ≤ 0 || f.out.get x < f.inp.get x)

/-- Oriented base sizes and full powers from the bound graph. Missing data refuses. -/
def fans (g : GOp) : Option Fans := do
  let f := g.fields
  return ⟨← (Protocol.str f "foutBase").toNat?, ← (Protocol.str f "finBase").toNat?,
    ← (Protocol.parseMono (Protocol.str f "foutFamily")).toOption,
    ← (Protocol.parseMono (Protocol.str f "finFamily")).toOption⟩

/-- Match the powers the rule reads, including at a transposed use. -/
def Fans.matchesRay (f : Fans) (c : Cert) (g : GOp) : Bool :=
  let tr := Protocol.bool g.fields "transpose"
  let matchesSide := fun key e =>
    (Protocol.parseMono (Protocol.str g.fields key)).toOption == some (Structure.along c.weights c.axis e)
  matchesSide (if tr then "pin" else "pout") f.out && matchesSide (if tr then "pout" else "pin") f.inp

/-- The selected ray itself must send fan-in to infinity. -/
def Fans.grows (f : Fans) (weights : Exp) : Bool :=
  Exp.one.le weights && Exp.one.le f.out && Exp.one.le f.inp &&
    f.inp.axes.any fun x => 0 < f.inp.get x && 0 < weights.get x

/-- Only the random matrix term of a backward edge. No patch scatter,
    grouped reduction, value map or in-place renormalisation. -/
def eligible (c : Cert) (g : GOp) (pass : Pass) : Bool :=
  pass == .backward && !c.premised g.out bwdPremise && g.param.isSome && g.draw && !g.mapped &&
    Protocol.str g.fields "law" == "gaussian" && Protocol.str g.fields "kernel" == "_" &&
    Protocol.str g.fields "groups" == "0" && Protocol.str g.fields "ball" == "0" &&
    Protocol.str g.fields "pview" == "0" && Protocol.str g.fields "weightRead" == "0" &&
    (fans g).any fun f => f.tall && f.grows c.weights && f.matchesRay c g

def bandClaim : String := "tall_backward_scale"

/-- Reread only the exponent, never the independent-column moment identity.
    Check the new claim's own rests and credit at this edge. -/
def reading (c : Cert) (j : Nat) (pass : Pass) (claims : List String) : List String :=
  match c.ops[j]? with
  | none => claims
  | some g =>
    if eligible c g pass then
      claims.map fun cl => if Generated.rests.contains (cl, bwdPremise) then bandClaim else cl
    else claims

end TensorEngine.Core.Cert.Spectral
