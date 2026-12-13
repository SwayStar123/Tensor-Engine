/- nest\n<box> <m> (<program> <slot> <uniform> <left> <right>)… <program> <slot> <left> <right> <G> <Z> <start>
   followed by lines <nz> <z points> <nv> <v stops>. Each line shares a Gaussian grid.
   Slopes are rationals; the grid units are 2^-G in v and 2^-Z in z. -/
import TensorEngine.Core.Nest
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

def block : Parser (List Panel) := do
  let pts ← ints (← nat)
  let stops ← ints (← nat)
  if !(← get).isEmpty then throw "trailing input in nest grid"
  return stops.map fun stop => ⟨stop, pts⟩

def answer : List String → Except String String
  | [] => .error "missing nest header"
  | h :: lines => do
    let (q, g, z, a) ← header.run' (tokens h)
    let blocks ← lines.mapM fun line => block.run' (tokens line)
    match integrate q g z a blocks.flatten with
    | none => throw "nest: invalid grid, no tail bound or no cell enclosure"
    | some I => return s!"{showEnd I.lo} {showEnd I.hi}"

end TensorEngine.Core.NestApi
