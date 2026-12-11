/- AX's protocol (`Core/Api.lean` dispatches `axes.*` here; `tensor_engine/axes.py` writes them): a traced program typed
   node by node (`Ix.type`, label unification) and every slot's extent evaluated against the executed shape at every
   build.

   Tokens: an extent is `c <int>`, `v <id>`, `+ e e`, `* e e`, `/ e <n>`, `% e <n>`, `M e e`, `m e e`, and in a
   program also `s <node> <k>` (that node's slot `k`) and `?` (a reshape output torch infers, `.lit (-1)`). A sort is
   `B P K F U`. An instruction is `perm <r> <i>…`, `bc <a> e`, `drop <a>`, `radix <r> e…`, `aff <a> e e <stride>
   <dilation> <kernel>` (lo, hi), `mod <a> e <shift>`, `gat <a> e`. A node is `<name>` then its body: `in <r> (<sort>
   e)…` (declared atoms), `ix <node> <m> <instruction>…` (applied in order), `cat <a> <k> <node>…` (its parts' other slots unified as a label's), or `ein <k> (<node>
   <r> <label>…)… <r> <label>…` (equal labels unify their slots: the slots of every build value 1 give way to the
   others, which must agree at every build; the first stays, its sort joined with theirs); then its executed shape
   `_` or `<r>` and the builds' extents, build by build, comes after the name, then the body's token count.

   Ops: `axes.check <builds> <k> (<id> <value>…)… <k> <node>…` answers `<k>` then per node `<name> no <reason>` (whitespace as `_`) or
   `<name> ok <r> (<sort> e <checked 0|1>)…` (`?` for a sort the join refuses; an untyped node with a shape stands in
   as fresh counts `fr:<name>:<k>` for its users); `axes.eqv <cap> <builds> <k> (<id>
   <value>…)… e e` answers `equal` (`Ext.eqv`), `differ` (unequal at a build) or `unproved`.

   `axes.eval <k> (<rank> e…)… <n> <id>… <m> <instruction>…` (one concrete build: extents are `c <int>`; the first
   instruction takes the `k` operands, each later one the previous output; `<id>…` is every `gat`'s index tensor) answers
   `ok <N>` then, per output coordinate in row-major order of the chain's output box (`Ix.outExts`), `<operand>:<flat
   row-major index in that operand>` or `-1` (a padding fill); an output box over 1000000 entries is refused. -/
import TensorEngine.Core.Axes
import TensorEngine.Core.AxesEval
import TensorEngine.Core.Protocol

namespace TensorEngine.Core.AxesApi

open TensorEngine.Core.Protocol TensorEngine.Core.Ext TensorEngine.Core.Ix TensorEngine.Core.Axes

abbrev Env := List (String → Int)

/-- The typed nodes so far, by name (`none`: not typed). -/
abbrev Types := List (String × Option Ty)

def lookup (types : Types) (name : String) : Except String Ty :=
  match types.find? (·.1 == name) with
  | some (_, some τ) => pure τ
  | some (_, none) => throw s!"operand {name} is not typed"
  | none => throw s!"unknown operand {name}"

partial def extP (types : Types) : Parser Ext := do
  match ← token with
  | "c" => .lit <$> int
  | "v" => .var <$> token
  | "+" => do let a ← extP types; .add a <$> extP types
  | "*" => do let a ← extP types; .mul a <$> extP types
  | "/" => do let a ← extP types; .fdiv a <$> nat
  | "%" => do let a ← extP types; .fmod a <$> nat
  | "M" => do let a ← extP types; .max a <$> extP types
  | "m" => do let a ← extP types; .min a <$> extP types
  | "?" => pure (.lit (-1))
  | "s" => do
    let τ ← StateT.lift (lookup types (← token))
    let k ← nat
    match τ[k]? with
    | some σ => pure (slotExt σ)
    | none => throw s!"no slot {k}"
  | t => throw s!"expected an extent, got '{t}'"

def showExt : Ext → String
  | .lit z => s!"c {z}"
  | .var i => s!"v {i}"
  | .add a b => s!"+ {showExt a} {showExt b}"
  | .mul a b => s!"* {showExt a} {showExt b}"
  | .fdiv a n => s!"/ {showExt a} {n}"
  | .fmod a n => s!"% {showExt a} {n}"
  | .max a b => s!"M {showExt a} {showExt b}"
  | .min a b => s!"m {showExt a} {showExt b}"

def sortP : Parser AxSort := do
  match ← token with
  | "B" => pure .B
  | "P" => pure .P
  | "K" => pure .K
  | "F" => pure .F
  | "U" => pure .U
  | t => throw s!"expected a sort, got '{t}'"

def showSort : Option AxSort → String
  | some .B => "B"
  | some .P => "P"
  | some .K => "K"
  | some .F => "F"
  | some .U => "U"
  | none => "?"

def instrP (types : Types) : Parser Ix := do
  match ← token with
  | "perm" => .perm <$> repeatP nat (← nat)
  | "bc" => do let a ← nat; .bc a <$> extP types
  | "drop" => .drop <$> nat
  | "radix" => .radix <$> repeatP (extP types) (← nat)
  | "aff" => do
    let a ← nat
    let lo ← extP types
    let hi ← extP types
    let stride ← nat
    let dilation ← nat
    pure (.aff a ⟨lo, hi, stride, dilation, ← nat⟩)
  | "mod" => do let a ← nat; let n ← extP types; .mod a n <$> int
  | "gat" => do let a ← nat; .gat a <$> extP types
  | t => throw s!"expected an instruction, got '{t}'"

/-- A variable assignment per build: `<id>` then one value per build. -/
def envP (builds : Nat) : Parser Env := do
  let vars ← repeatP (do let i ← token; pure (i, ← repeatP int builds)) (← nat)
  pure ((List.range builds).map fun b i => ((vars.find? (·.1 == i)).bind (·.2[b]?)).getD 0)

/-- Whether a slot's extent is 1 at every build. -/
def unit (env : Env) (σ : Slot) : Bool := env.all fun ρ => (slotExt σ).eval ρ == 1

/-- An untyped node's stand-in slot (`standIn`): it carries no extent of its own. -/
def standInSlot (σ : Slot) : Bool :=
  σ.all fun a => a.sort == .U && match a.ext with
    | .var i => i.startsWith "fr:"
    | _ => false

/-- The slots one label names (or one axis of a `cat`'s parts): those of extent 1 at every build give way to the
    others, which must agree at every build (the per-build certificate); the first that is no stand-in stays, its sort
    joined with the others'. -/
def unifyLabel (env : Env) (slots : List Slot) : Except String Slot := do
  let real := slots.filter (!unit env ·)
  match (real.filter (!standInSlot ·)) ++ real.filter standInSlot with
  | [] => match slots with
    | σ :: _ => pure σ
    | [] => throw "a label no operand names"
  | σ :: rest =>
    if !rest.all fun τ => env.all fun ρ => (slotExt τ).eval ρ == (slotExt σ).eval ρ then
      throw "a label's slots differ at a build"
    match σ, joinSort ((real.filter (!standInSlot ·)).flatMap id) with
    | [a], some s => pure [{ a with sort := s }]
    | _, some _ => pure σ
    | _, none => throw "a label's sorts do not join"

def einP (env : Env) (types : Types) : Parser Ty := do
  let operands ← repeatP (do
    let τ ← StateT.lift (lookup types (← token))
    let labels ← repeatP nat (← nat)
    if labels.length != τ.length then throw "labels do not match the operand's rank"
    pure (labels.zip τ)) (← nat)
  let out ← repeatP nat (← nat)
  let named := operands.flatten
  let unified ← (named.map (·.1)).eraseDups.mapM fun l => do
    pure (l, ← StateT.lift (unifyLabel env ((named.filter (·.1 == l)).map (·.2))))
  out.mapM fun l => match unified.lookup l with
    | some σ => pure σ
    | none => throw "an output label no operand names"

def body (site : Nat) (env : Env) (types : Types) : Parser Ty := do
  match ← token with
  | "in" => repeatP (do
      let s ← sortP
      let e ← extP types
      pure [⟨s, e, .fresh site 0⟩]) (← nat)
  | "ix" => do
    let τ ← StateT.lift (lookup types (← token))
    let instrs ← repeatP (instrP types) (← nat)
    instrs.foldlM (fun τ i => match Ix.type site env i [τ] with
      | some τ' => pure τ'
      | none => throw s!"{reprStr i |>.takeWhile (· != ' ')} does not type") τ
  | "cat" => do
    let a ← nat
    let parts ← repeatP (do StateT.lift (lookup types (← token))) (← nat)
    let rank := (parts.head?.map List.length).getD 0
    let shared ← StateT.lift ((List.range rank).mapM fun k =>
      if k == a then pure [] else unifyLabel env (parts.map (·.getD k [])))
    match Ix.type site env (.cat a) (parts.map fun τ => shared.set a (τ.getD a [])) with
    | some τ => pure τ
    | none => throw "cat does not type"
  | "ein" => einP env types
  | t => throw s!"expected a node body, got '{t}'"

/-- The executed shape at each build, or none. -/
def shapeP (builds : Nat) : Parser (Option (List (List Int))) := do
  match ← get with
  | "_" :: ts => set ts; pure none
  | _ => do let r ← nat; some <$> repeatP (repeatP int r) builds

def verdict (env : Env) (τ : Ty) (shapes : Option (List (List Int))) : String :=
  let checked (k : Nat) := match shapes with
    | none => true
    | some shapes => (env.zip shapes).all fun (ρ, shape) => (slotExt (τ.getD k [])).eval ρ == shape.getD k (-1)
  s!"ok {τ.length} " ++ " ".intercalate ((List.range τ.length).map fun k =>
    let σ := τ.getD k []
    s!"{showSort (joinSort σ)} {showExt (slotExt σ)} {if checked k then 1 else 0}")

/-- An untyped node's stand-in: per executed axis a `U` atom of a fresh count `fr:<name>:<k>`, valued at each build
    by the executed extent. -/
def standIn (name : String) (env : Env) (shapes : List (List Int)) : Env × Ty :=
  let rank := (shapes.head?.map List.length).getD 0
  let key (k : Nat) := s!"fr:{name}:{k}"
  let env' := (env.zip shapes).map fun (ρ, shape) i =>
    match (List.range rank).find? (key · == i) with
    | some k => shape.getD k 0
    | none => ρ i
  (env', (List.range rank).map fun k => [⟨.U, .var (key k), .fresh 0 k⟩])

def check : Parser String := do
  let builds ← nat
  let mut env ← envP builds
  let count ← nat
  let mut types : Types := []
  let mut lines : List String := []
  for site in List.range count do
    let name ← token
    let shapes ← shapeP builds
    let size ← nat
    let tokens ← get
    set (tokens.drop size)
    if tokens.length < size then throw "a truncated node"
    match (body site env types).run (tokens.take size) with
    | .ok (_, t :: _) => throw s!"node {name}: a body token '{t}' left unread"
    | .ok (τ, []) =>
      if rankOk τ shapes then
        types := types ++ [(name, some τ)]
        lines := lines ++ [s!"{name} {verdict env τ shapes}"]
      else
        let (env', τ') := standIn name env (shapes.getD [])
        env := env'
        types := types ++ [(name, some τ')]
        lines := lines ++ [s!"{name} no rank_differs_from_execution"]
    | .error e =>
      let (env', τ') := standIn name env (shapes.getD [])
      env := env'
      types := types ++ [(name, if shapes.isSome then some τ' else none)]
      lines := lines ++ [s!"{name} no {e.map fun c => if c.isWhitespace then '_' else c}"]
  pure (" ".intercalate (toString lines.length :: lines))
where
  rankOk (τ : Ty) : Option (List (List Int)) → Bool
    | none => true
    | some shapes => shapes.all (·.length == τ.length)

def eqv : Parser String := do
  let cap ← nat
  let builds ← nat
  let env ← envP builds
  let e ← extP []
  let e' ← extP []
  if Ext.eqv cap e e' then pure "equal"
  else if env.any fun ρ => e.eval ρ != e'.eval ρ then pure "differ"
  else pure "unproved"

def evalOp : Parser String := do
  let operands ← repeatP (do repeatP (extP []) (← nat)) (← nat)
  let ids ← repeatP nat (← nat)
  let instrs ← repeatP (instrP []) (← nat)
  let some (stages, out) := chainStages instrs operands | throw "the instructions do not apply"
  let ρ : String → Int := fun _ => 0
  let dims := dom ρ out
  if dims.prod > 1000000 then throw "the output box is too large"
  let reads := (List.range dims.prod).map fun n => match evalStages ρ ids stages (unflatten dims n) with
    | some (k, c) => s!"{k}:{flatten (((operands.map (dom ρ))[k]?).getD []) c}"
    | none => "-1"
  pure (" ".intercalate (s!"ok {reads.length}" :: reads))

def run : Parser String := do
  let answer ← match ← token with
    | "axes.check" => check
    | "axes.eqv" => eqv
    | "axes.eval" => evalOp
    | op => throw s!"unknown op '{op}'"
  if !(← get).isEmpty then throw "trailing input"
  pure answer

end TensorEngine.Core.AxesApi
