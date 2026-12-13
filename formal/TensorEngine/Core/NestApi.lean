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

deriving instance DecidableEq for Instr, Inner

/-- Cache the shared inner expansions. Lookup carries equality to the uncached computation. -/
abbrev Entries {α β : Type} (f : α → β) := List ((x : α) × {y : β // y = f x})

def fill {α β : Type} (f : α → β) (xs : List α) : Entries f :=
  xs.map fun x => ⟨x, f x, rfl⟩

def lookup {α β : Type} [DecidableEq α] (f : α → β) (x : α) : Entries f → {y : β // y = f x}
  | [] => ⟨f x, rfl⟩
  | e :: es => if h : x = e.1 then ⟨e.2.val, h.symm ▸ e.2.property⟩ else lookup f x es

def cache (qs : List Request) (G : Nat) (a : Int) (ps : List Block) : {e : Expansion // e = expansion} :=
  let keys := (qs.flatMap fun q => q.ins.map (·, q.box)).eraseDups
  let rec grids (a : Int) : List Block → List (Int × Int × List Int)
    | [] => []
    | b :: bs => (a, b.stops.getLastD a - a, b.pts) :: grids (b.stops.getLastD a) bs
  let f := fun (k : Int × Int × List Int) (t : Inner × List (Rat × Rat)) =>
    expansion t.1 t.2 G k.1 k.2.1 k.2.2
  let entries := (grids a ps).map fun k => (⟨k, fill (f k) keys⟩ : (k : Int × Int × List Int) × Entries (f k))
  let rec find (k : Int × Int × List Int) : List ((j : Int × Int × List Int) × Entries (f j)) → Entries (f k)
    | [] => []
    | e :: es => if h : k = e.1 then h.symm ▸ e.2 else find k es
  ⟨fun i b g u w p => if g = G then (lookup (f (u,w,p)) (i,b) (find (u,w,p) entries)).val
    else expansion i b g u w p, by
    funext i b g u w p
    split
    · subst g
      exact (lookup (f (u,w,p)) (i,b) (find (u,w,p) entries)).property
    · rfl⟩

def render : Option Ival → Except String String
  | none => .error "nest: invalid grid, no tail bound or no cell enclosure"
  | some I => .ok s!"{showEnd I.lo} {showEnd I.hi}"

/-- Many shift requests with a common grid, separated by | on the header line. -/
def batch (h : String) (ps : List Block) : Except String String := do
  let hs ← (h.splitOn "|").mapM fun line => header.run' (tokens line)
  let some (_, G, _, a) := hs.head? | throw "missing nest header"
  let expand := cache (hs.map Prod.fst) G a ps
  let replies ← hs.mapM fun (q, g, z, u) => do
    if g != G || z != G || u != a then throw "different grids in nest batch"
    render (translatedWith expand.val q G a ps)
  return "\n".intercalate replies

def answer (shift : Bool) : List String → Except String String
  | [] => .error "missing nest header"
  | h :: lines => do
    let blocks ← lines.mapM fun line => block.run' (tokens line)
    if shift && h.contains '|' then return ← batch h blocks
    let (q, g, z, a) ← header.run' (tokens h)
    if shift && g != z then throw "nest-shift requires equal grid exponents"
    let result := if shift then translated q g a blocks else
      integrate q g z a (blocks.flatMap fun b => b.stops.map fun stop => ⟨stop, b.pts⟩)
    render result

end TensorEngine.Core.NestApi
