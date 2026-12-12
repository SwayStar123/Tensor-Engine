/- AX's axis types: every tensor axis is a word of atoms (sort, extent), and each index instruction has a typing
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

structure Atom where
  sort : AxSort
  ext : Ext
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

/-- The merge-join policy (the carry segments of a reshape, folded major digit first) on non-`U` sorts: `B·B = B`,
    `B·P = P·B = B`, `P·P = P`, `K·K = K`, `F·F = F`; a fixed minor digit takes the major's sort among `P` / `F` (`P·F = P`,
    `F·P = F`: depth-to-space, space-to-depth), and a fixed major `P` with a non-fixed minor `F` is `F`. `B·F`, `K` with
    another sort and a non-fixed `P` under an `F` are refused. The flags say whether the extent has no variable. -/
def AxSort.join : AxSort → Bool → AxSort → Bool → Option AxSort
  | .B, _, .B, _ => some .B
  | .B, _, .P, _ => some .B
  | .P, _, .B, _ => some .B
  | .P, _, .P, _ => some .P
  | .K, _, .K, _ => some .K
  | .F, _, .F, _ => some .F
  | .P, _, .F, true => some .P
  | .F, _, .P, true => some .F
  | .P, true, .F, false => some .F
  | _, _, _, _ => none

/-- The merge join; `U` is neutral. Not commutative (the major digit wins among fixed `P` / `F`) and not associative. -/
def Tag.join : Tag → Tag → Option Tag
  | (.U, f), (.U, f') => some (.U, f && f')
  | (.U, _), t => some t
  | t, (.U, _) => some t
  | (s, f), (s', f') => (AxSort.join s f s' f').map (·, f && f')

/-- The join of the sorts one label (or a `cat`'s other axis) names: equal sorts join to themselves, `U` is neutral,
    `K` with `P` or `F` is `K` (a key axis read by a mask or a bias table), anything else is the merge join. -/
def Tag.labelJoin : Tag → Tag → Option Tag
  | (.U, f), (.U, f') => some (.U, f && f')
  | (.U, _), t => some t
  | t, (.U, _) => some t
  | (s, f), (s', f') =>
    if s = s' then some (s, f && f')
    else if s = .K && s' ∈ [.P, .F] || s' = .K && s ∈ [.P, .F] then some (.K, f && f')
    else Tag.join (s, f) (s', f')

/-- `U` atoms are tagged fixed (the identity of the join, whatever their extent). -/
def Atom.tag (a : Atom) : Tag := (a.sort, a.sort == .U || a.ext.isFixed)

/-- Fold a join over tags, the accumulated (major) side first. -/
def joinTags (j : Tag → Tag → Option Tag) (acc : Tag) : List Tag → Option Tag
  | [] => some acc
  | t :: ts => (j acc t).bind (joinTags j · ts)

/-- The tag of the atoms merged into one (`U` for none). -/
def slotTag (σ : Slot) : Option Tag := joinTags Tag.join (.U, true) (σ.map Atom.tag)

/-- The sort of the atoms merged into one (`U` for none). -/
def joinSort (as : List Atom) : Option AxSort := (slotTag as).map (·.1)

/-- Atoms unify when their extents agree and their sorts label-join. -/
def Atom.unify (a b : Atom) : Option Atom :=
  if a.ext = b.ext then (a.tag.labelJoin b.tag).map fun t => { a with sort := t.1 } else none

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

/-! ### Label unification -/

/-- The extent assignments (builds) a certificate is checked at. -/
abbrev Env := List (String → Int)

/-- Whether a slot's extent is 1 at every build. -/
def unit (env : Env) (σ : Slot) : Bool := env.all fun ρ => (slotExt σ).eval ρ == 1

/-- An untyped node's stand-in slot: it carries no extent of its own (a fresh count `fr:<node>:<k>`). -/
def standInSlot (σ : Slot) : Bool :=
  σ.all fun a => a.sort == .U && match a.ext with
    | .var i => i.startsWith "fr:"
    | _ => false

/-- Which slot of equal extents a label keeps: a real slot over a stand-in, then one whose extent mentions no `pr:`
    variable (a parameter or buffer table's declared length) over one that does, so an activation axis broadcast
    against a fixed buffer keeps the activation's extent. Lower is preferred. -/
def Slot.rank (σ : Slot) : Nat :=
  (if standInSlot σ then 2 else 0) + (if (slotExt σ).vars.any (·.startsWith "pr:") then 1 else 0)

/-- The first slot of least rank, given the first. -/
def bestSlot (σ₀ : Slot) (l : List Slot) : Slot := l.foldl (fun b τ => if τ.rank < b.rank then τ else b) σ₀

/-- The label join of the sorts of the slots that are neither stand-ins nor units. -/
def labelTag (env : Env) (slots : List Slot) : Option Tag :=
  ((slots.filter fun σ => !unit env σ && !standInSlot σ).mapM slotTag).bind (joinTags Tag.labelJoin (.U, true))

/-- The slots one label names (or one axis of a `cat`'s parts), a per-build certificate: those of extent 1 at every
    build give way to the others, whose extents must agree at every build; the one kept is `bestSlot`, its sort the
    label join of the real slots' sorts (set on a single atom). All-unit slots give the first. -/
def unifyLabel (env : Env) (slots : List Slot) : Except String Slot :=
  match slots.filter (!unit env ·) with
  | [] => match slots with
    | σ :: _ => pure σ
    | [] => throw "a label no operand names"
  | σ₀ :: rest =>
    let real := σ₀ :: rest
    let best := bestSlot σ₀ rest
    if !real.all fun τ => env.all fun ρ => (slotExt τ).eval ρ == (slotExt best).eval ρ then
      throw "a label's slots differ at a build"
    else match labelTag env slots, best with
      | none, _ => throw "a label's sorts do not join"
      | some t, [a] => pure [{ a with sort := t.1 }]
      | some _, _ => pure best

/-- Every atom of the slot takes the sort. -/
def Slot.setSort (s : AxSort) (σ : Slot) : Slot := σ.map fun a => { a with sort := s }

/-- The operand indices of an `ein` that name a label. -/
def homes (ops : List (List Nat)) (l : Nat) : List Nat := (List.range ops.length).filter fun i => (ops.getD i []).contains l

def soleHome (ops : List (List Nat)) (l : Nat) : Option Nat :=
  match homes ops l with
  | [i] => some i
  | _ => none

/-- Whether an output label becomes `K`: stage-1 approximation of the key rule. The output keeps another label of the
    same sort `B` or `P`, each named by exactly one operand and the two operands different; the later operand's label
    is the keys (in-batch scores `(B, B) → (B, K)`, attention scores `(P, P) → (P, K)`). Stage 1's rule also asks for
    a normaliser over the label, which this does not check. -/
def keyed (ops : List (List Nat)) (out : List Nat) (sortOf : Nat → Option AxSort) (l : Nat) : Bool :=
  match soleHome ops l with
  | some j => (sortOf l == some .B || sortOf l == some .P) &&
      out.any fun l' => l' != l && sortOf l' == sortOf l && (soleHome ops l').any (· < j)
  | none => false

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

/-- The product of literal extents (`none` if one is not a positive literal). -/
def litProd : List Ext → Option Nat
  | [] => some 1
  | .lit z :: es => if 0 < z then (litProd es).map (z.toNat * ·) else none
  | _ => none

/-- The inferred output (`.lit (-1)`), its value `q` at a build: a literal where it is one literal at every build and
    the other outputs are not all literals (so `outExt` has no quotient by a literal to give it). -/
def inferredOut (builds : List (String → Int)) (q : Val) (others : List Ext) : Out :=
  match builds, litProd others with
  | ρ :: _, none => if builds.all (q · == q ρ) then ⟨.lit (q ρ), (Ext.lit (q ρ)).eval⟩ else ⟨.lit (-1), q⟩
  | _, _ => ⟨.lit (-1), q⟩

/-- The outputs with their values; at most one `.lit (-1)`, inferred (`inferredOut`). Needs a build, all values
    positive, and the inferred one an exact quotient. -/
def mkOuts (builds : List (String → Int)) (ins : List Atom) (outs : List Ext) : Option (List Out) :=
  let known : Val := fun ρ => ((outs.filter (· != .lit (-1))).map (·.eval ρ)).foldr (· * ·) 1
  let inferred := inferredOut builds (fun ρ => prodA ρ ins / known ρ) (outs.filter (· != .lit (-1)))
  let os : List Out := outs.map fun e => if e == .lit (-1) then inferred else ⟨e, e.eval⟩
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

/-- The extent of an output of segment `(as, os)`: itself, or for an inferred `.lit (-1)`, the segment's product (a
    merge) or its product over the other outputs' literals (a split or carry; exact by the per-build certificate). -/
def outExt (as : List Atom) (os : List Out) (e : Ext) : Option Ext :=
  if e != .lit (-1) then some e
  else match os with
    | [_] => some (slotExt as)
    | _ => (litProd ((os.map (·.ext)).filter (· != .lit (-1)))).map (.fdiv (slotExt as) ·)

def freshSlots (s : AxSort) (as : List Atom) (os : List Out) : List Out → Option (List Slot)
  | [] => some []
  | o :: r => do
    let e ← outExt as os o.ext
    let rest ← freshSlots s as os r
    some ([⟨s, e⟩] :: rest)

/-- A merge (one output) is the word of the segment's atoms; a split (one atom) or a carry gives each output one fresh
    atom of the join of the segment's sorts. -/
def segSlots (as : List Atom) (os : List Out) : Option (List Slot) :=
  match os with
  | [o] =>
    if as.isEmpty then (outExt as os o.ext).map fun e => [[⟨.U, e⟩]] else some [as]
  | _ => (joinSort as).bind fun s => freshSlots s as os os

def segTys : List (List Atom × List Out) → Option Ty
  | [] => some []
  | (as, os) :: rest => do
    let s ← segSlots as os
    let r ← segTys rest
    some (s ++ r)

/-- A row-major reshape of the slots' digit word to `outs`. -/
def reshape (builds : List (String → Int)) (σs : List Slot) (outs : List Ext) : Option Ty :=
  (mkOuts builds σs.flatten outs).bind fun os =>
    (segments builds (2 * (σs.flatten.length + os.length) + 2) [] [] σs.flatten os).bind segTys

/-- The equation a segment rests on: its input atoms' product is its outputs' (an inferred one as `outExt` gives it).
    `segments` certifies it at every build; none when both sides are syntactically equal. -/
def segPremise (as : List Atom) (os : List Out) : Option (Ext × Ext) :=
  (os.mapM fun o => outExt as os o.ext).bind fun es =>
    if slotExt as = extProd es then none else some (slotExt as, extProd es)

/-- The premises of a reshape, one per segment. -/
def reshapePremises (builds : List (String → Int)) (σs : List Slot) (outs : List Ext) : List (Ext × Ext) :=
  match mkOuts builds σs.flatten outs with
  | none => []
  | some os => match segments builds (2 * (σs.flatten.length + os.length) + 2) [] [] σs.flatten os with
    | none => []
    | some segs => segs.filterMap fun seg => segPremise seg.1 seg.2

end TensorEngine.Core.Axes

namespace TensorEngine.Core.Ix

open TensorEngine.Core.Ext TensorEngine.Core.Axes

/-- The output type of an instruction from its operands' types, mirroring `Ix.outExts` slot by slot. A slot of several
    atoms under `aff` / `mod` / `gat` / `cat` is read as one atom of the join of its sorts.
    `builds` are the extent assignments the reshape certificate is checked at. -/
def Ix.type (builds : List (String → Int)) : Ix → List Ty → Option Ty
  | .perm π, [τ] => if isPerm π τ.length then some (π.map fun i => τ.getD i []) else none
  | .bc a e, [τ] => if a ≤ τ.length then some (τ.insertIdx a [⟨.U, e⟩]) else none
  | .drop a, [τ] => match τ[a]? with
    | some σ => if slotExt σ = .lit 1 then some (τ.eraseIdx a) else none
    | none => none
  | .radix outs, [τ] => reshape builds τ outs
  | .aff a w, [τ] => match τ[a]? with
    | some σ =>
      if w.wf then
        (joinSort σ).map fun s =>
          τ.take a ++ [[⟨s, w.ext (slotExt σ)⟩],
            [⟨if w.kernel = 1 then .U else .P, .lit w.kernel⟩]] ++ τ.drop (a + 1)
      else none
    | none => none
  | .mod a n _, [τ] | .gat a n, [τ] => match τ[a]? with
    | some σ => (joinSort σ).map fun s => τ.set a [⟨s, n⟩]
    | none => none
  | .cat a, x :: xs =>
    let parts := x :: xs
    if a < x.length && parts.all (·.length == x.length) then do
      let s ← joinSort (parts.flatMap (·.getD a []))
      let rest ← unifyTys (x.set a []) (xs.map (·.set a []))
      some (rest.set a [⟨s, Ext.sum (parts.map fun y => slotExt (y.getD a []))⟩])
    else none
  | _, _ => none

/-- The equations a typing rests on (each holds at every build of `builds`): a reshape's segment products. -/
def Ix.premises (builds : List (String → Int)) : Ix → List Ty → List (Ext × Ext)
  | .radix outs, [τ] => reshapePremises builds τ outs
  | _, _ => []

end TensorEngine.Core.Ix
