/- nest\n<box> <m> (<program> <slot> <uniform> <left> <right>)… <program> <slot> <left> <right> <G> <Z> <start>
   followed by lines <nz> <z points> <nv> <v stops>. Each line shares a Gaussian grid.
   nest-shift uses one exponent (G = Z) and shares a translated expansion per line.
   Slopes are rationals; the grid units are 2^-G in v and 2^-Z in z. -/
import TensorEngine.Core.Shift
import TensorEngine.Core.GaussApi

namespace TensorEngine.Core.NestApi

open Protocol Interval Interval.Nest GaussApi

def header : Parser (Request × Nat × Nat × Int) := do
  let bs ← box
  let gs ← boundedList (do
    let p ← program (bs.length + 1)
    return (⟨p, ← slot p, ← rat, ← rat, ← rat⟩ : Inner))
  let p ← program (gs.length + bs.length)
  let q : Request := ⟨bs, gs, p, ← slot p, ← rat, ← rat⟩
  let g ← nat
  let z ← nat
  let a ← int
  if !(← get).isEmpty then throw "trailing input in nest header"
  return (q, g, z, a)

def block : Parser Block := do
  let pts ← ints (← nat)
  let stops ← ints (← nat)
  if !(← get).isEmpty then throw "trailing input in nest grid"
  return ⟨pts, stops⟩

def answer (shift : Bool) : List String → Except String String
  | [] => .error "missing nest header"
  | h :: lines => do
    let (q, g, z, a) ← header.run' (tokens h)
    if shift && g != z then throw "nest-shift requires equal grid exponents"
    let blocks ← lines.mapM fun line => block.run' (tokens line)
    let result := if shift then translated q g a blocks else
      integrate q g z a (blocks.flatMap fun b => b.stops.map fun stop => ⟨stop, b.pts⟩)
    match result with
    | none => throw "nest: invalid grid, no tail bound or no cell enclosure"
    | some I => return s!"{showEnd I.lo} {showEnd I.hi}"

end TensorEngine.Core.NestApi
