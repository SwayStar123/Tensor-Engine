/- AX's extent expressions: an axis extent as an integer expression in runtime counts (a graph input's extent, a
   parameter slot's leaf), with floors and residues by positive literals. `eqv` decides equality for every count
   (sound: `Proofs/Core/Ext.lean`); `max` / `min` are outside it. -/

namespace TensorEngine.Core.Ext

/-- `var`: a runtime count; `fdiv` / `fmod` by a literal (`Int.fdiv` / `Int.fmod`; a zero literal is never typed). -/
inductive Ext where
  | lit (z : Int)
  | var (id : String)
  | add (a b : Ext)
  | mul (a b : Ext)
  | fdiv (a : Ext) (n : Nat)
  | fmod (a : Ext) (n : Nat)
  | max (a b : Ext)
  | min (a b : Ext)
  deriving Repr, Inhabited, DecidableEq

namespace Ext

def eval (ρ : String → Int) : Ext → Int
  | lit z => z
  | var i => ρ i
  | add a b => a.eval ρ + b.eval ρ
  | mul a b => a.eval ρ * b.eval ρ
  | fdiv a n => Int.fdiv (a.eval ρ) n
  | fmod a n => Int.fmod (a.eval ρ) n
  | max a b => Max.max (a.eval ρ) (b.eval ρ)
  | min a b => Min.min (a.eval ρ) (b.eval ρ)

def sub (a b : Ext) : Ext := .add a (.mul (.lit (-1)) b)

def prod (es : List Ext) : Ext := es.foldr .mul (.lit 1)

def sum (es : List Ext) : Ext := es.foldr .add (.lit 0)

end Ext

end TensorEngine.Core.Ext
