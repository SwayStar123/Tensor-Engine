/- Update structure (`assumptions.Structure`, the rules' `structure`): how an optimizer's matrix update acts on a layer's
   input (`rules.update_gains`), decided from its transform's structure-relevant fields (`calculus.Transform.descriptor`,
   trusted as the transform's). The engine's `Transform.structure` is this decision (`tensor_engine/core.py`
   `structure`), and a certificate's replay reads it from the `xf` lines in place of the `st` entry (`Core/Cert.lean`).
   An entrywise normalised step (`PostSecondMoment`) is read only over an inner step that is not flat below full rank
   (`Desc.wf`; its flat reading rests on the stated `ENTRY_MOMENTS_SPREAD`): the parser refuses the others.
   Soundness: `Proofs/Core/Structure.lean`. Lean core only. -/
import TensorEngine.Rules.Fields

namespace TensorEngine.Core.Structure

open TensorEngine.Rules

/-- A rank cap (`calculus._rank_cap`): none (R ≥ every fan), a cap's exponent, or an exact rank (`ExactRank`, whose
    value no structure reads). -/
inductive Cap
  | none
  | mono (e : Exp)
  | exact
deriving DecidableEq, Repr

/-- The cap Θ(1). -/
def Cap.one : Cap := .mono Exp.one

/-- A transform's structure-relevant fields (`calculus.Transform.descriptor`). -/
inductive Desc
  | plain                                           -- `Transform`'s default (SGD)
  | elementwise                                     -- an entrywise normalised step (`Elementwise`, `Dual`'s sign line)
  | spectral (cap : Cap)                            -- orthogonalised (`Orthogonal`, `Kronecker`, `Dual`'s spectral)
  | rotated (left right : Bool) (spreadLeft spreadRight : Rat) (blocked : Bool) (cap : Cap)    -- SOAP (`Rotated`)
  | balanced (rankOne : Bool) (iterations : Nat)    -- Sinkhorn-balanced (`update_norms.Balanced`)
  | entrywise (inner : Desc)                        -- the inner's step over its entries' own RMS (`PostSecondMoment`)
deriving DecidableEq, Repr

inductive Kind
  | aligned
  | flat
  | sign
deriving DecidableEq, Repr

/-- `assumptions.Structure`'s value. -/
def Kind.str : Kind → String
  | .aligned => "aligned"
  | .flat => "flat"
  | .sign => "sign"

/-- `claims.BALANCED_RANK_ONE_SIGN`'s `sign_iterations`. -/
def signIterations : Nat := 3

/-- SOAP's flat regime: two-sided at a rank other than one (`Rotated._flat`). -/
def rotatedFlat (left right : Bool) (cap : Cap) : Bool := left && right && cap != Cap.one

/-- SOAP in the gradient's own eigenbases (both sides, spread 0), unblocked. -/
def ownEigenbases (left right : Bool) (spreadLeft spreadRight : Rat) (blocked : Bool) : Bool :=
  left && right && spreadLeft == 0 && spreadRight == 0 && !blocked

/-- Normalisations that make a rank-one gradient's balanced step its sign outer product: odd (rows first and last),
    at least `signIterations`. -/
def signOuter (iterations : Nat) : Bool := iterations % 2 == 1 && signIterations ≤ iterations

/-- The structure: an orthogonalised step of rank one, SOAP's unit rank-one step (`rotated_rank_one`) and the balanced
    sign outer product (`balanced_rank_one_sign`) aligned; an orthogonalised step of more directions, two-sided SOAP
    off rank one and a rank-one gradient's balanced step of too few normalisations (`balanced_diagonal`) flat; an
    entrywise normalised step and the other SOAP and balanced steps sign-like. Normalising a step entrywise makes a
    plain gradient sum sign-like (Adam's step) and keeps any other step's structure. -/
def Desc.decide : Desc → Kind
  | .plain => .aligned
  | .elementwise => .sign
  | .spectral cap => if cap == Cap.one then .aligned else .flat
  | .rotated l r sl sr b cap =>
    if rotatedFlat l r cap then .flat else if ownEigenbases l r sl sr b then .aligned else .sign
  | .balanced rankOne n => if !rankOne then .sign else if signOuter n then .aligned else .flat
  | .entrywise d => if d = .plain then .sign else d.decide

/-- The rank cap of the descriptor's flat step: an orthogonalised or SOAP step's own, one for a rank-one gradient's
    balanced step (`update_norms.Balanced.cap`), none for the others (an entrywise normalised step: its inner is
    uncapped where flat, `wf`). -/
def Desc.cap : Desc → Cap
  | .spectral c | .rotated _ _ _ _ _ c => c
  | .balanced true _ => Cap.one
  | _ => .none

/-- An entrywise normalised flat step below full rank is not derived. -/
def cappedFlat (d : Desc) : Bool := d.decide == .flat && d.cap != .none

/-- Every entrywise normalisation is of a step that is not `cappedFlat`. -/
def Desc.wf : Desc → Bool
  | .entrywise d => d.wf && !cappedFlat d
  | _ => true

def bool : String → Except String Bool
  | "1" => pure true
  | "0" => pure false
  | t => throw s!"expected 0 or 1, got '{t}'"

/-- `_` none, `exact` an exact rank, else a cap's mono. -/
def cap (t : String) : Except String Cap :=
  if t == "_" then pure .none else if t == "exact" then pure .exact else Cap.mono <$> Protocol.parseMono t

def rat (t : String) : Except String Rat := (parseRat t).elim (throw s!"bad rational '{t}'") pure

/-- A descriptor's tokens: `plain`, `elementwise`, `spectral <cap>`, `rotated <left> <right> <spread left>
    <spread right> <blocked> <cap>`, `balanced <rank one> <iterations>` or `entrywise <descriptor>`. -/
def Desc.parse : List String → Except String Desc
  | ["plain"] => pure .plain
  | ["elementwise"] => pure .elementwise
  | ["spectral", c] => .spectral <$> Structure.cap c
  | ["rotated", l, r, sl, sr, b, c] => do
    pure (.rotated (← bool l) (← bool r) (← rat sl) (← rat sr) (← bool b) (← Structure.cap c))
  | ["balanced", one, n] => do
    let some iterations := n.toNat? | throw s!"bad iteration count '{n}'"
    pure (.balanced (← bool one) iterations)
  | "entrywise" :: ts => do
    let d ← Desc.parse ts
    if cappedFlat d then throw "an entrywise normalised flat step below full rank is not derived"
    pure (.entrywise d)
  | ts => throw s!"bad transform descriptor {ts}"

end TensorEngine.Core.Structure
