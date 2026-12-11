/- AX's axis types: every tensor axis is a word of atoms (sort, extent, origin), and each index instruction has a typing
   rule mirroring `Ix.outExts` slot by slot, in particular reshape as a per-build digit certificate. Facts about the
   rules: `Proofs/Core/Axes.lean`. -/
import TensorEngine.Core.Ix

namespace TensorEngine.Core.Ext.Ext

/-- No runtime variable occurs. -/
def isFixed : Ext → Bool
  | .lit _ => true
  | .var _ => false
  | .add a b | .mul a b | .max a b | .min a b => a.isFixed && b.isFixed
  | .fdiv a _ | .fmod a _ => a.isFixed

end TensorEngine.Core.Ext.Ext

namespace TensorEngine.Core.Axes

open TensorEngine.Core.Ext

/-- An axis role; `U` (extent 1, or a broadcast axis not yet unified) joins any sort. To be unified with `Term.Kind`
    (batch, position, key, feature) plus `U` when stage 1 lands. -/
inductive AxSort where
  | B | P | K | F | U
  deriving Repr, Inhabited, DecidableEq

/-- Where an atom comes from (`inp`: a graph input's axis, `pr`: a parameter slot, `lit`: an op literal, `fresh`: made
    by an instruction at a site). -/
inductive Origin where
  | inp (input : String) (k : Nat)
  | pr (param : String) (slot : Nat)
  | lit (site k : Nat)
  | fresh (site k : Nat)
  deriving Repr, Inhabited, DecidableEq

structure Atom where
  sort : AxSort
  ext : Ext
  origin : Origin
  deriving Repr, Inhabited, DecidableEq

/-- A mixed-radix word of atoms, row-major digits. -/
abbrev Slot := List Atom

/-- Torch's logical axis order. -/
abbrev Ty := List Slot

/-- The extent of a slot (the product of its atoms'). -/
def extProd : List Ext → Ext
  | [] => .lit 1
  | [e] => e
  | e :: es => .mul e (extProd es)

def slotExt (σ : Slot) : Ext := extProd (σ.map (·.ext))

/-- A sort with whether its extent has no runtime variable. -/
abbrev Tag := AxSort × Bool

/-- The merge-join policy on non-`U` sorts: `B·P = B`, `B·B = B`, `P·P = P`, `F·F = F`, a fixed `P` with `F` is `F`;
    `B·F`, `K` with anything, and a non-fixed `P` with `F` are refused. The flags say whether the extent has no
    variable. -/
def AxSort.join : AxSort → Bool → AxSort → Bool → Option AxSort
  | .B, _, .B, _ => some .B
  | .B, _, .P, _ => some .B
  | .P, _, .B, _ => some .B
  | .P, _, .P, _ => some .P
  | .F, _, .F, _ => some .F
  | .P, true, .F, _ => some .F
  | .F, _, .P, true => some .F
  | _, _, _, _ => none

/-- `U` is neutral. -/
def Tag.join : Tag → Tag → Option Tag
  | (.U, f), (.U, f') => some (.U, f && f')
  | (.U, _), t => some t
  | t, (.U, _) => some t
  | (s, f), (s', f') => (AxSort.join s f s' f').map (·, f && f')

/-- `U` atoms are tagged fixed (the identity of the join, whatever their extent). -/
def Atom.tag (a : Atom) : Tag := (a.sort, a.sort == .U || a.ext.isFixed)

def joinTags (acc : Tag) : List Tag → Option Tag
  | [] => some acc
  | t :: ts => (acc.join t).bind (joinTags · ts)

/-- The sort of the atoms merged into one (`U` for none). -/
def joinSort (as : List Atom) : Option AxSort := (joinTags (.U, true) (as.map Atom.tag)).map (·.1)

/-- Atoms unify when their extents agree and their sorts join; the result keeps the first's origin. -/
def Atom.unify (a b : Atom) : Option Atom :=
  if a.ext = b.ext then (a.tag.join b.tag).map fun t => { a with sort := t.1 } else none

def unify : Slot → Slot → Option Slot
  | [], [] => some []
  | a :: s, b :: t => do
    let x ← a.unify b
    let r ← unify s t
    some (x :: r)
  | _, _ => none

/-- Slot-wise unification of two types. -/
def unifyTy : Ty → Ty → Option Ty
  | [], [] => some []
  | s :: ss, t :: ts => do
    let u ← unify s t
    let r ← unifyTy ss ts
    some (u :: r)
  | _, _ => none

def unifyTys (s : Ty) : List Ty → Option Ty
  | [] => some s
  | t :: ts => (unifyTy s t).bind (unifyTys · ts)

/-! ### Reshape -/

/-- A value per build. -/
abbrev Val := (String → Int) → Int

/-- A reshape output: its extent expression and its value at each build (an inferred `.lit (-1)` has no value of its
    own: the input product over the other outputs'). -/
structure Out where
  ext : Ext
  val : Val

def prodA (ρ : String → Int) (as : List Atom) : Int := (as.map fun a => a.ext.eval ρ).foldr (· * ·) 1

def prodO (ρ : String → Int) (os : List Out) : Int := (os.map fun o => o.val ρ).foldr (· * ·) 1

/-- Both sides have the same product at every build. -/
def eqP (builds : List (String → Int)) (as : List Atom) (os : List Out) : Bool :=
  builds.all fun ρ => prodA ρ as == prodO ρ os

def leP (builds : List (String → Int)) (as : List Atom) (os : List Out) : Bool :=
  builds.all fun ρ => decide (prodA ρ as ≤ prodO ρ os)

def geP (builds : List (String → Int)) (as : List Atom) (os : List Out) : Bool :=
  builds.all fun ρ => decide (prodO ρ os ≤ prodA ρ as)

/-- The outputs with their values; at most one `.lit (-1)`, inferred. Needs a build, all values positive, and the
    inferred one an exact quotient. -/
def mkOuts (builds : List (String → Int)) (ins : List Atom) (outs : List Ext) : Option (List Out) :=
  let known : Val := fun ρ => ((outs.filter (· != .lit (-1))).map (·.eval ρ)).foldr (· * ·) 1
  let os : List Out := outs.map fun e => if e == .lit (-1) then ⟨e, fun ρ => prodA ρ ins / known ρ⟩ else ⟨e, e.eval⟩
  if (outs.filter (· == .lit (-1))).length ≤ 1 && !builds.isEmpty
      && builds.all (fun ρ => ins.all (0 < ·.ext.eval ρ) && os.all (0 < ·.val ρ) && prodA ρ ins % known ρ == 0) then
    some os
  else none

/-- Which sides take their next atom / output: the side whose product is at most the other's at every build (a crossing
    is no chain: `none`); at a cut, size-1 heads first. -/
def pick (builds : List (String → Int)) (cur : Bool) (ca : List Atom) (co : List Out) (ins : List Atom)
    (outs : List Out) : Option (Bool × Bool) :=
  if cur then
    if leP builds ca co then some (true, false) else if geP builds ca co then some (false, true) else none
  else
    let ui := ins.head?.any fun a => builds.all (a.ext.eval · == 1)
    let uo := outs.head?.any fun o => builds.all (o.val · == 1)
    if ui && uo then some (true, true)
    else if uo then some (false, true)
    else if ui then some (true, false)
    else if ins.isEmpty then some (false, true)
    else some (true, false)

def take1 {α : Type} (b : Bool) (cur : List α) : List α → Option (List α × List α)
  | [] => if b then none else some (cur, [])
  | x :: r => if b then some (cur ++ [x], r) else some (cur, x :: r)

/-- Cut both sides where their prefix products agree at every build: the segments, each with the input atoms and the
    outputs it spans. Size-1 atoms attach to the segment at hand; `none` where the products differ at a build. -/
def segments (builds : List (String → Int)) :
    Nat → List Atom → List Out → List Atom → List Out → Option (List (List Atom × List Out))
  | 0, _, _, _, _ => none
  | fuel + 1, ca, co, ins, outs =>
    let cur := !ca.isEmpty || !co.isEmpty
    if cur && eqP builds ca co then
      (segments builds fuel [] [] ins outs).map ((ca, co) :: ·)
    else if !cur && ins.isEmpty && outs.isEmpty then some []
    else do
      let (ti, to) ← pick builds cur ca co ins outs
      let (ca', ins') ← take1 ti ca ins
      let (co', outs') ← take1 to co outs
      segments builds fuel ca' co' ins' outs'

def litProd : List Ext → Option Nat
  | [] => some 1
  | .lit z :: es => if 0 < z then (litProd es).map (z.toNat * ·) else none
  | _ => none

/-- The extent of an output of segment `(as, os)`: itself, or for an inferred `.lit (-1)`, the segment's product (a
    merge) or its product over the other outputs' literals (a split or carry; exact by the per-build certificate). -/
def outExt (as : List Atom) (os : List Out) (e : Ext) : Option Ext :=
  if e != .lit (-1) then some e
  else match os with
    | [_] => some (slotExt as)
    | _ => (litProd ((os.map (·.ext)).filter (· != .lit (-1)))).map (.fdiv (slotExt as) ·)

def freshSlots (site : Nat) (s : AxSort) (as : List Atom) (os : List Out) : Nat → List Out → Option (List Slot)
  | _, [] => some []
  | k, o :: r => do
    let e ← outExt as os o.ext
    let rest ← freshSlots site s as os (k + 1) r
    some ([⟨s, e, .fresh site k⟩] :: rest)

/-- A merge (one output) is the word of the segment's atoms; a split (one atom) or a carry gives each output one fresh
    atom of the join of the segment's sorts. -/
def segSlots (site k : Nat) (as : List Atom) (os : List Out) : Option (List Slot) :=
  match os with
  | [o] =>
    if as.isEmpty then (outExt as os o.ext).map fun e => [[⟨.U, e, .fresh site k⟩]] else some [as]
  | _ => (joinSort as).bind fun s => freshSlots site s as os k os

def segTys (site : Nat) : Nat → List (List Atom × List Out) → Option Ty
  | _, [] => some []
  | k, (as, os) :: rest => do
    let s ← segSlots site k as os
    let r ← segTys site (k + os.length) rest
    some (s ++ r)

/-- A row-major reshape of the slots' digit word to `outs`. -/
def reshape (site : Nat) (builds : List (String → Int)) (σs : List Slot) (outs : List Ext) : Option Ty :=
  (mkOuts builds σs.flatten outs).bind fun os =>
    (segments builds (2 * (σs.flatten.length + os.length) + 2) [] [] σs.flatten os).bind (segTys site 0)

end TensorEngine.Core.Axes

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext TensorEngine.Core.Axes

/-- The output type of an instruction from its operands' types, mirroring `Ix.outExts` slot by slot. A slot of several
    atoms under `aff` / `mod` / `gat` / `cat` is read as one atom of the join of its sorts. `site` numbers the fresh
    atoms and literals; `builds` are the extent assignments the reshape certificate is checked at. -/
def Ix.type (site : Nat) (builds : List (String → Int)) : Ix → List Ty → Option Ty
  | .perm π, [τ] => if isPerm π τ.length then some (π.map fun i => τ.getD i []) else none
  | .bc a e, [τ] => if a ≤ τ.length then some (τ.insertIdx a [⟨.U, e, .lit site 0⟩]) else none
  | .drop a, [τ] => match τ[a]? with
    | some σ => if slotExt σ = .lit 1 then some (τ.eraseIdx a) else none
    | none => none
  | .radix outs, [τ] => reshape site builds τ outs
  | .aff a w, [τ] => match τ[a]? with
    | some σ =>
      if w.wf then
        (joinSort σ).map fun s =>
          τ.take a ++ [[⟨s, w.ext (slotExt σ), .fresh site 0⟩],
            [⟨if w.kernel = 1 then .U else .P, .lit w.kernel, .lit site 1⟩]] ++ τ.drop (a + 1)
      else none
    | none => none
  | .mod a n _, [τ] | .gat a n, [τ] => match τ[a]? with
    | some σ => (joinSort σ).map fun s => τ.set a [⟨s, n, .fresh site 0⟩]
    | none => none
  | .cat a, x :: xs =>
    let parts := x :: xs
    if a < x.length && parts.all (·.length == x.length) then do
      let s ← joinSort (parts.flatMap (·.getD a []))
      let rest ← unifyTys (x.set a []) (xs.map (·.set a []))
      some (rest.set a [⟨s, Ext.sum (parts.map fun y => slotExt (y.getD a [])), .fresh site 0⟩])
    else none
  | _, _ => none

end TensorEngine.Core.Ix
