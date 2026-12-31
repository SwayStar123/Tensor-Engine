/- Declaration dependencies of the formalization, for `tools/formalization_map.py` (run by it with `lake env lean`;
   not part of the lake build).

   Input (the file named by the environment variable TE_ROOTS): one root per line, `<group> <root> <area>`. A root is
   a fully qualified theorem name, or `module:<Module>` for every declaration of that module (e.g. the executable models
   the differential tests run; the executables themselves are not imported, their `main`s clash). A group is any token
   without spaces (the map uses its bridges); the area is the root's claim area (`-` for none). TE_AREAS names a file
   of `<module> <area>` lines (the map's attribution of every Lean module to an area).

   Output (the file named by TE_OUT): one line per hand-written declaration of the project,

     <module> <start line> <end line> <group> <group> ...

   listing the groups some root of which uses the declaration (in its type or value, transitively, through project
   declarations only). Declarations no root reaches are listed with no group, so the output also gives the total
   volume. Auxiliary declarations without a source range (`foo.proof_1`, `match_1`, equation lemmas) are skipped; their
   parent declaration carries the lines. One search per group, from all its roots at once.

   Statement-based group (optional). When TE_MODEL_ENTRY names modules (the rule model's evaluator, e.g.
   `TensorEngine.Rules.Sweep TensorEngine.Rules.Backward`) and TE_MODEL_GROUP a group, the evaluator's modules are the
   project modules in the entries' import closure minus those in the import closure of TE_MODEL_ALGEBRA (the exponent
   algebra, e.g. `TensorEngine.Rules.Exp`): the import graph decides, not names. A theorem root whose STATEMENT (its
   type, expanded through the project definitions it mentions, not through proofs) mentions a function of the
   evaluator's modules (`isEvaluation`) is added to TE_MODEL_GROUP as well: the theorem is about the model, whatever
   area it is filed under. Data (types, structure fields, constants, literal tables) and exponent arithmetic are not
   such functions. Everything those roots use is then in the group too. Such roots are also listed as

     model-root <root>

   A requested root whose conclusion is one-sided (`oneSided`: after its binders and hypotheses, through `∧`, `∃` and
   unfolding project definitions at the head, a conclusion's head is one of TE_UPPER's predicates and none TE_LOWER's,
   or the reverse) is listed as `one-sided-root <root>`. A flagged root joins, instead of TE_MODEL_GROUP, the group
   the file TE_DEMOTE gives it (`<root> <group>` lines), else TE_ONE_SIDED_GROUP when its conclusion is one-sided.

   Every requested theorem root is listed, and so are the theorems its proof applies (seen through auxiliary
   declarations without a source range, such as `proof_1`, and through the definitions of its area, such as a
   hypothesis bundle built from lemmas) that lie in its area, transitively through such theorems,
   with the groups of the roots OTHER than the theorem itself that use it (a theorem counts for a group because a root
   uses it, never because it is one), and the applications between them:

     requested-root <root>
     theorem <name> <module> <start line> <group> <group> ...
     apply <name> <applied theorem>

   Every requested root's statement shape, through `∧` and the project definitions at its head (`statement`):

     hypothesis <root> <kind> <binder name, or -> <leaves, comma-separated, or -> <the hypothesis>
     conclusion <root> <leaf> <head constant, or - for none> <side>

   A conclusion's leaf is its index in the root's conclusion list; its side is `upper` or `lower` when a marker
   (the identity on `Prop`, a constant of TE_SIDES named by its last component) wraps it, else `exact`, `upper` or `lower`
   when its head is one of TE_EXACT, TE_UPPER, TE_LOWER, else `-`. A hypothesis's leaves are the conclusions in its scope.

   A hypothesis is a `Prop` binder (kind `input`), or a binder that carries or assumes a proof (`bundle@<head>`:
   a type restricting its values, `carriesProof`; a class on a term, `constrainsTerm`; an unused index, `indexBinder`;
   the head is the type's head constant, - when a domain or type argument carries a proof; an unused index whose type
   has a `Nonempty` instance free of local instances is kind `inhabited` instead: it restricts nothing).
   Kind `base` instead of `input`: a closed lower bound (`c < N`, `c ≤ N`) on the first binder of its
   telescope (the scale) when the conclusions use it only as the base of real powers, a scale every large width
   satisfies. With TE_STATEMENTS_ONLY set
   the dump holds these lines and the `requested-root` ones only (the map decides the groups from them first).
   Coverage mode (TE_PRIMCHECK_OUT): write resolved dependencies, parametric equation summaries with their
   axioms, and observable mutation witnesses on TE_PRIMCHECK_CASES queries, for the declarations coverage reads:
   the closure of `main` and the probe's own over runtime and proof references, and every certificate candidate.
   The coverage test imports one primcheck per probe because their root `main`s clash.

   Readers tell these apart from declaration lines by their first token. -/
import TensorEngine
import TensorEngine.Rules.Protocol
import TensorEngine.Proofs.RuleCheck.ClassifierFixtures
import PrimCheck.Parse
import Lean

open Lean Meta

namespace DeclDeps

/-- Whether a module is the project's (TensorEngine.*, PrimCheck*, RuleCheckExe). -/
def isProjectModule (mod : Name) : Bool :=
  (`TensorEngine).isPrefixOf mod || (`PrimCheck).isPrefixOf mod || mod == `RuleCheckExe

/-- The module of every project declaration (indexing `env.header.moduleNames` per declaration costs ~0.3 ms each and
    made the dump take over an hour). -/
abbrev ModuleOf := Std.HashMap Name Name

/-- The module of a project declaration, or none. -/
def projectModule (moduleOf : ModuleOf) (n : Name) : Option Name := moduleOf[n]?

/-- The project declarations `n` uses directly (in its type or value). -/
def projectUses (env : Environment) (moduleOf : ModuleOf) (n : Name) : Array Name :=
  match env.find? n with
  | none => #[]
  | some info => info.getUsedConstantsAsSet.toArray.filter fun c => (projectModule moduleOf c).isSome

/-- `projectUses` of every project declaration, computed once (each group's searches share it). -/
abbrev UseTable := Std.HashMap Name (Array Name)

def useTable (env : Environment) (moduleOf : ModuleOf) (project : Array (Name × Name)) : UseTable :=
  project.foldl (fun table (n, _) => table.insert n (projectUses env moduleOf n)) {}

/-- The names reachable through the table's edges, including the roots. -/
def depClosure (table : UseTable) (roots : Array Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := roots
  while !todo.isEmpty do
    let n := todo.back!
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    for c in table.getD n #[] do
      if !seen.contains c then
        todo := todo.push c
  return seen

/-- The project modules the entry modules import, transitively (the entries included). -/
def importClosure (env : Environment) (entries : Array Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := entries
  while !todo.isEmpty do
    let m := todo.back!
    todo := todo.pop
    if seen.contains m then continue
    seen := seen.insert m
    let some idx := env.getModuleIdx? m | continue
    for imp in env.header.moduleData[idx.toNat]!.imports do
      if (`TensorEngine).isPrefixOf imp.module && !seen.contains imp.module then
        todo := todo.push imp.module
  return seen

/-- A callable declaration, rather than a type-level definition such as an abbreviation or type constructor. -/
def isValueFunction (type : Expr) : MetaM Bool := do
  if !type.isForall then return false
  forallTelescopeReducing type fun _ result => do
    return !(← whnf result).isSort

/-- A function of the evaluator (`evaluator`: its modules): a definition there whose type is a function returning a
    value. Structure fields and instances are data access, not evaluation; constants and literal tables take no
    argument; the exponent algebra's modules are not in `evaluator`. -/
def isEvaluation (env : Environment) (moduleOf : ModuleOf) (evaluator : NameSet) (c : Name) : MetaM Bool := do
  let some mod := projectModule moduleOf c | return false
  if !evaluator.contains mod || env.isProjectionFn c || (← isInstance c) then return false
  match env.find? c with
  | some (.defnInfo v) => isValueFunction v.type
  | some (.opaqueInfo v) => isValueFunction v.type
  | _ => return false

/-- Whether the statement of `root` mentions a function of the evaluator (`isEvaluation`). Definitions are expanded
because a statement may reach the evaluation through a predicate defined elsewhere. `clean` collects constants known
not to reach it across roots. -/
def statementUsesModel (env : Environment) (moduleOf : ModuleOf) (evaluator : NameSet) (root : Name)
    (clean : IO.Ref NameSet) : MetaM Bool := do
  let some info := env.find? root | return false
  let mut seen : NameSet := {}
  let mut todo : Array Name := info.type.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || (← clean.get).contains c then continue
    seen := seen.insert c
    if (projectModule moduleOf c).isNone then continue
    if ← isEvaluation env moduleOf evaluator c then return true
    match env.find? c with
    | some (.defnInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.opaqueInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.inductInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.ctors.toArray
    | some (.ctorInfo v) => todo := todo ++ v.type.getUsedConstants
    | _ => pure ()
  clean.modify fun s => seen.foldl (fun acc c => acc.insert c) s
  return false

/-- The project theorems with a source range that the proof of `root` applies directly, seen through declarations
    without a source range and through the definitions `seeThrough` accepts (a definition is not a proof step; the
    theorems its value applies are). A structure's proof field (`h.bound` of a hypothesis bundle) reads a
    hypothesis; it applies no lemma. -/
def directTheorems (env : Environment) (moduleOf : ModuleOf) (seeThrough : Name → Bool) (root : Name) :
    MetaM (Array Name) := do
  let some (.thmInfo info) := env.find? root | return #[]
  let mut seen : NameSet := {}
  let mut out : Array Name := #[]
  let mut todo : Array Name := info.value.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || c == root || (projectModule moduleOf c).isNone || env.isProjectionFn c then continue
    seen := seen.insert c
    let ranged := (← findDeclarationRanges? c).isSome
    match env.find? c with
    | some (.thmInfo v) => if ranged then out := out.push c else todo := todo ++ v.value.getUsedConstants
    | some (.defnInfo v) => if !ranged || seeThrough c then todo := todo ++ v.value.getUsedConstants
    | _ => pure ()
  return out

/-- `<module> <start line>` of a project declaration with a source range. -/
def location (moduleOf : ModuleOf) (n : Name) : MetaM (Option String) := do
  let some mod := projectModule moduleOf n | return none
  let some ranges ← findDeclarationRanges? n | return none
  return some s!"{mod} {ranges.range.pos.line}"

/-- The modules named (space-separated) by an environment variable; each must be imported. -/
def modulesOf (env : Environment) (var : String) : MetaM (Array Name) := do
  let some names := ← IO.getEnv var | throwError "{var} is not set"
  let names := ((names.splitOn " ").filter (· ≠ "")).toArray.map String.toName
  for m in names do
    if (env.getModuleIdx? m).isNone then throwError "{var}: no module {m}"
  return names

/-- The heads among `preds` of a statement's conclusions: past binders and hypotheses, through `∧`, `∨` and `∃`,
    unfolding a project definition at the head (up to `fuel` times). An `↔` counts only when both sides have such heads
    (an equivalence with an equation is two-sided); a negation concludes no bound. -/
partial def conclusionHeads (moduleOf : ModuleOf) (preds : Array Name) (fuel : Nat) (e : Expr) : MetaM (Array Name) :=
  forallTelescope e fun _ body => do
    if body.isAppOfArity ``And 2 || body.isAppOfArity ``Or 2 then
      return (← conclusionHeads moduleOf preds fuel body.appFn!.appArg!) ++
        (← conclusionHeads moduleOf preds fuel body.appArg!)
    if body.isAppOfArity ``Exists 2 then
      -- `etaExpand` of a lambda applies it to the new variable: reduce that redex
      return (← lambdaTelescope (← etaExpand body.appArg!) fun _ inner =>
        conclusionHeads moduleOf preds fuel inner.headBeta)
    if body.isAppOfArity ``Not 1 then
      return #[]
    if body.isAppOfArity ``Iff 2 then
      let left ← conclusionHeads moduleOf preds fuel body.appFn!.appArg!
      let right ← conclusionHeads moduleOf preds fuel body.appArg!
      return if left.isEmpty || right.isEmpty then #[] else left ++ right
    let some head := body.getAppFn.constName? | return #[]
    if preds.contains head then return #[head]
    if (projectModule moduleOf head).isNone then return #[]
    let some unfolded ← unfoldDefinition? body | return #[]
    if fuel == 0 then throwError "out of fuel unfolding {head}"
    conclusionHeads moduleOf preds (fuel - 1) unfolded

/-- Whether a constant's statement concludes an upper bound and no lower one, or the reverse. -/
def oneSided (moduleOf : ModuleOf) (upper lower : Array Name) (root : Name) : MetaM Bool := do
  let heads ← conclusionHeads moduleOf (upper ++ lower) 8 (← getConstInfo root).type
  return heads.any upper.contains != heads.any lower.contains

/-- (bases, others): the free variables of `e` occurring as the base of a real power `b ^ (x : ℝ)`, and those
    occurring anywhere else. -/
partial def occurrences (e : Expr) (acc : FVarIdSet × FVarIdSet) : FVarIdSet × FVarIdSet :=
  if e.isAppOfArity ``HPow.hPow 6 && (e.getArg! 4).isFVar && (e.getArg! 1).isConstOf ``Real then
    occurrences (e.getArg! 5) (acc.1.insert (e.getArg! 4).fvarId!, acc.2)
  else match e with
    | .fvar id => (acc.1, acc.2.insert id)
    | .app f a => occurrences a (occurrences f acc)
    | .lam _ t b _ => occurrences b (occurrences t acc)
    | .forallE _ t b _ => occurrences b (occurrences t acc)
    | .letE _ t v b _ => occurrences b (occurrences v (occurrences t acc))
    | .mdata _ b => occurrences b acc
    | .proj _ _ b => occurrences b acc
    | _ => acc

def subtype (type : Expr) : MetaM Bool := return (← whnf type).isAppOf ``Subtype

/-- Whether a function type has a domain that is a `Prop` or unfolds to a `Subtype` (`ℝ≥0`, `ℕ+`, `↥(Set.Ioi 0)`). -/
def restrictedDomain (type : Expr) : MetaM Bool :=
  forallTelescope type fun xs _ => xs.anyM fun x => do
    let t ← inferType x
    isProp t <||> subtype t

/-- Whether a type, or a domain of it as a function type, is a `Prop` or unfolds to a `Subtype`. -/
def restricted (type : Expr) : MetaM Bool :=
  restrictedDomain type <||> forallTelescope type fun _ body => subtype body

/-- The library types whose every inhabitant is a valid input: no proof obligation on it (`Fin n` is an index domain).
    Any other library type former in a binder's type (`ℝ≥0`, `ℝˣ`, `↥(Set.Ioi 0)`, `List ℝ≥0`) restricts the input. -/
def domainTypes : List Name :=
  [``Real, ``Nat, ``Int, ``Rat, ``Complex, ``Float, ``Bool, ``Unit, ``Fin, ``Matrix, ``List, ``Array, ``Prod, ``Sum,
   ``Option, ``Set, ``Finset]

/-- Whether a constant is a type former (its type ends in a sort). -/
def typeFormer (c : Name) : MetaM Bool := do
  let some info := (← getEnv).find? c | return false
  forallTelescope info.type fun _ body => return body.isSort

/-- Whether a binder's type bundles a proof with its data: it is `restricted`, or mentions, through project definitions
    and structure fields, a restricted type, a project structure with a `Prop` field, or a library type former outside
    `domainTypes`. -/
def carriesProof (env : Environment) (moduleOf : ModuleOf) (type : Expr) : MetaM Bool := do
  if ← restricted type then return true
  let mut seen : NameSet := {}
  let mut todo : Array Name := type.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c then continue
    seen := seen.insert c
    if c == ``Subtype then return true
    if (projectModule moduleOf c).isNone then
      if (← typeFormer c) && !domainTypes.contains c then return true
      continue
    match env.find? c with
    | some (.defnInfo v) => todo := todo ++ v.value.getUsedConstants
    | some (.inductInfo v) =>
      for ctor in v.ctors do
        let (proofField, used) ← forallTelescope (← getConstInfo ctor).type fun fields _ => do
          let types ← fields.mapM inferType
          return (← types.anyM fun t => isProp t <||> restricted t, types.foldl (fun acc t => acc ++ t.getUsedConstants) #[])
        if proofField then return true
        todo := todo ++ used
    | _ => pure ()
  return false

/-- Whether a class binder, instance or explicit, constrains a term (`[Invertible x]`: x ≠ 0): a field of its
    constructor is a proof or carries one (a parent class, a `Subtype`). A class on types (`[Fintype ι]`) is a
    domain. -/
def constrainsTerm (env : Environment) (moduleOf : ModuleOf) (type : Expr) : MetaM Bool := do
  let type ← whnf type
  let some c := type.getAppFn.constName? | return false
  if (← isClass? type).isNone then return false
  let some (.inductInfo v) := env.find? c | return false
  let some ctor := v.ctors.head? | return false
  let proofField ← forallTelescope (← getConstInfo ctor).type fun fields _ =>
    fields.anyM fun field => do
      let t ← inferType field
      isProp t <||> restricted t <||> carriesProof env moduleOf t
  let term (a : Expr) : MetaM Bool := do
    let t ← inferType a
    return !t.isSort && (← isClass? t).isNone && !(← isProp t)
  return proofField && (← type.getAppArgs.anyM term)

/-- Whether a binder ranges over an index or a type variable (`i : Fin n`, `i : ι`), not a function out of one. The
    statement then holds for each index, which is no restriction unless the conclusions never use the index: the
    binder is then only the assumption that one exists. -/
def indexBinder (type : Expr) : MetaM Bool :=
  forallTelescope type fun _ body => return body.isAppOf ``Fin || body.getAppFn.isFVar

/-- A statement's hypotheses (printed, with the variable a closed lower bound bounds), proof-bundling binders
    (printed), the types of its other binders, and its conclusions with their heads. -/
structure Binder where
  text : String
  name : String                  -- the binder's name, - when anonymous or inaccessible
  fvar : FVarId
  bounded : Option FVarId := none
  lo : Nat                       -- the conclusions pushed while it is bound: lo until hi
  hi : Option Nat := none
  inhabited : Bool := false      -- an index whose type has a `Nonempty` instance
  head : String := "-"           -- a bundle's type head, - unless every type argument is free of proofs

structure Statement where
  hypotheses : Array Binder := #[]
  bundles : Array Binder := #[]
  domains : Array Expr := #[]
  indexes : Array Binder := #[]
  scales : FVarIdSet := {}     -- the scale: the first binder of the first telescope with one
  conclusions : Array (Expr × String × Array FVarId) := #[]     -- with the indexes in scope at each
  sides : Array String := #[]     -- each conclusion's marked side (`-` unmarked)

/-- The variable `b` of a hypothesis `c < b` or `c ≤ b` with `c` closed. -/
def lowerBounded (type : Expr) : Option FVarId :=
  if (type.isAppOfArity ``LT.lt 4 || type.isAppOfArity ``LE.le 4) && type.appArg!.isFVar
      && !type.appFn!.appArg!.hasFVar then
    some type.appArg!.fvarId!
  else
    none

def oneLine (e : Expr) : MetaM String := do
  return ((← ppExpr e).pretty 1000000).replace "\n" " "

/-- Whether an equation's type is a proposition, `Bool`, a `Set` or a function into one: the equation is between
    predicates, which can hide any statement. -/
def predicateLike (type : Expr) : MetaM Bool := do
  forallTelescope (← whnf type) fun _ body => return body.isProp || body.isConstOf ``Bool || body.isAppOf ``Set

/-- Whether a function type (up to aliases) takes an argument that is a proof or a restricting type. -/
def restrictedArguments (env : Environment) (moduleOf : ModuleOf) (type : Expr) : MetaM Bool := do
  forallTelescope (← whnf type) fun xs _ => xs.anyM fun x => do
    let t ← inferType x
    isProp t <||> carriesProof env moduleOf t

/-- A conclusion's head constant (- for none); `Eq@restricted` for an equation between predicates or between functions
    on a restricted domain (`Set.restrict`), which holds only where that domain does. -/
def conclusionHead (env : Environment) (moduleOf : ModuleOf) (body : Expr) : MetaM String := do
  if body.isAppOfArity ``Eq 3 && ((← predicateLike (body.getArg! 0)) ||
      (← restrictedArguments env moduleOf (body.getArg! 0))) then
    return "Eq@restricted"
  return (body.getAppFn.constName?.map toString).getD "-"

/-- The indexes a statement quantifies over but some conclusion in their scope never uses: the binder is then only
    the assumption that one exists. A trivial use is not told apart. -/
def unusedIndexes (s : Statement) : Array Binder :=
  s.indexes.filter fun b =>
    s.conclusions.any fun (c, _, scope) =>
      scope.contains b.fvar && !(let o := occurrences c ({}, {}); o.1.contains b.fvar || o.2.contains b.fvar)

/-- Whether a statement restricts an input: a hypothesis, a proof-bundling binder or an unused index. -/
def restrictsInput (s : Statement) : Bool :=
  !s.hypotheses.isEmpty || !s.bundles.isEmpty || !(unusedIndexes s).isEmpty

/-- The head constant of a binder's type (after its arguments), - when some type argument carries a proof: a data
    structure over a restricted type restricts that type. -/
def bundleHead (env : Environment) (moduleOf : ModuleOf) (type : Expr) : MetaM String :=
  forallTelescope type fun xs body => do
    let some head := body.getAppFn.constName? | return "-"
    for x in xs do
      let t ← inferType x
      if (← isProp t) || (← carriesProof env moduleOf t) then return "-"
    for a in body.getAppArgs do
      if (← isType a) && (← carriesProof env moduleOf a) then return "-"
    return head.toString

/-- Whether `Nonempty type` holds with no local instance or hypothesis: the instance term mentions no local of a class
    or `Prop` type (`[Inhabited ι]` does not make an unused `i : ι` free). -/
def inhabitedOutright (type : Expr) : MetaM Bool := do
  let some inst ← synthInstance? (← mkAppM ``Nonempty #[type]) | return false
  for fv in (collectFVars {} (← instantiateMVars inst)).fvarIds do
    let t ← inferType (.fvar fv)
    if (← isProp t) || (← isClass? t).isSome then return false
  return true

/-- A binder as the dump prints it, open from conclusion ``lo``. -/
def binderOf (x type : Expr) (lo : Nat) : MetaM Binder := do
  let userName := (← x.fvarId!.getDecl).userName
  let name := if userName.isAnonymous || userName.hasMacroScopes || userName.isInaccessibleUserName then "-"
    else userName.toString
  let text ← oneLine type
  return { text, name, fvar := x.fvarId!, lo }

mutual

/-- The shape of a statement without closing its binders (`statement`): ``scope``: the indexes bound around it. -/
partial def statementOpen (env : Environment) (moduleOf : ModuleOf) (exact sided marks : Array Name) (side : String)
    (fuel : Nat) (scope : Array FVarId) (e : Expr) (acc : Statement) : MetaM Statement :=
  forallTelescope e fun xs body => do
    let mut acc := acc
    let mut here := scope
    if let some x := xs[0]? then
      if acc.scales.isEmpty then
        acc := { acc with scales := acc.scales.insert x.fvarId! }
    for x in xs do
      let type ← inferType x
      let isInst := (← x.fvarId!.getDecl).binderInfo.isInstImplicit
      let project := (type.getAppFn.constName?.bind (projectModule moduleOf)).isSome
      if ← isProp type then
        let binder ← binderOf x type acc.conclusions.size
        acc := { acc with hypotheses := acc.hypotheses.push { binder with bounded := lowerBounded type } }
      else if ← indexBinder type then
        here := here.push x.fvarId!
        let inhabited ← inhabitedOutright type
        acc := { acc with indexes := acc.indexes.push { (← binderOf x type acc.conclusions.size) with inhabited },
                          domains := acc.domains.push type }
      else if ← constrainsTerm env moduleOf type <||>
          (pure (!isInst || project) <&&> carriesProof env moduleOf type) then
        let head ← bundleHead env moduleOf type
        acc := { acc with bundles := acc.bundles.push { (← binderOf x type acc.conclusions.size) with head } }
      else
        acc := { acc with domains := acc.domains.push type }
    if body.isAppOfArity ``And 2 then
      return ← statement env moduleOf exact sided marks side fuel here body.appArg!
        (← statement env moduleOf exact sided marks side fuel here body.appFn!.appArg! acc)
    if let some head := body.getAppFn.constName? then
      if (projectModule moduleOf head).isSome then
        if let some unfolded ← unfoldDefinition? body then
          -- a side marker is the identity (no fuel): its side holds for every conclusion and hypothesis inside
          if marks.contains head then
            return ← statement env moduleOf exact sided marks head.getString! fuel here unfolded acc
          -- an opaque definition would hide its binders
          if fuel == 0 then throwError "out of fuel unfolding {head}"
          if !sided.contains head then
            return ← statement env moduleOf exact sided marks side (fuel - 1) here unfolded acc
          -- a sided predicate stays the head, but its body's binders are hypotheses of that conclusion
          let sub ← statement env moduleOf exact sided marks side (fuel - 1) here unfolded {}
          let n := acc.conclusions.size
          let reroot (bs : Array Binder) := bs.map fun b => { b with lo := n, hi := some (n + 1) }
          acc := { acc with hypotheses := acc.hypotheses ++ reroot sub.hypotheses,
                            bundles := acc.bundles ++ reroot sub.bundles }
    let mut head ← conclusionHead env moduleOf body
    if body.isAppOfArity ``Iff 2 then
      for part in [body.appFn!.appArg!, body.appArg!] do
        let sub ← statement env moduleOf exact sided marks side fuel here part {}
        if !part.isConstOf ``True && (restrictsInput sub ||
            sub.conclusions.any fun (_, h, _) => !exact.contains h.toName) then
          head := "Iff@restricted"
    return { acc with conclusions := acc.conclusions.push (body, head, here), sides := acc.sides.push side }

/-- The shape of a statement: its binders' hypotheses and its conclusions, through `∧` and a project definition at
    the head (up to `fuel` times; a `sided` head, an upper or lower bound, stays the conclusion's head, its body's
    binders become hypotheses), each binder with the conclusions it scopes. An `∃` is a conclusion: it pins nothing by itself. -/
partial def statement (env : Environment) (moduleOf : ModuleOf) (exact sided marks : Array Name) (side : String)
    (fuel : Nat) (scope : Array FVarId) (e : Expr) (acc : Statement) : MetaM Statement := do
  let (h, b, i) := (acc.hypotheses.size, acc.bundles.size, acc.indexes.size)
  let s ← statementOpen env moduleOf exact sided marks side fuel scope e acc
  let close (bs : Array Binder) (first : Nat) : Array Binder :=
    bs.mapIdx fun k x => if k >= first && x.hi.isNone then { x with hi := some s.conclusions.size } else x
  return { s with hypotheses := close s.hypotheses h, bundles := close s.bundles b, indexes := close s.indexes i }

end

/-- The side of a conclusion head: `exact`, `upper`, `lower` or `-`. -/
def sideOf (exact upper lower : Array Name) (head : String) : String :=
  if exact.contains head.toName then "exact"
  else if upper.contains head.toName then "upper"
  else if lower.contains head.toName then "lower"
  else "-"

/-- The `hypothesis` and `conclusion` lines of a root. -/
def statementLines (env : Environment) (moduleOf : ModuleOf) (exact upper lower marks : Array Name) (root : Name) :
    MetaM (Array String) := do
  let found ← try statement env moduleOf exact (upper ++ lower) marks "-" 8 #[] (← getConstInfo root).type {}
    catch e => throwError "{root}: {e.toMessageData}"
  let (bases, used) := found.conclusions.foldl (fun acc (c, _, _) => occurrences c acc) (({}, {}) : FVarIdSet × FVarIdSet)
  let others := found.domains.foldl (fun acc t => (collectFVars {} t).fvarIds.foldl .insert acc) used
  let line (kind : String) (b : Binder) : String :=
    let leaves := (List.range (b.hi.getD 0 - b.lo)).map (fun k => toString (b.lo + k))
    s!"hypothesis {root} {kind} {b.name} {if leaves.isEmpty then "-" else ",".intercalate leaves} {b.text}"
  let mut out : Array String := #[]
  for b in found.hypotheses do
    let kind := match b.bounded with
      | some v => if bases.contains v && !others.contains v && found.scales.contains v then "base" else "input"
      | none => "input"
    out := out.push (line kind b)
  for b in found.bundles do
    out := out.push (line s!"bundle@{b.head}" b)
  for b in unusedIndexes found do
    out := out.push (line (if b.inhabited then "inhabited" else "bundle@-") b)
  let mut k := 0
  for (_, head, _) in found.conclusions do
    let marked := found.sides[k]!
    out := out.push s!"conclusion {root} {k} {head} {if marked == "-" then sideOf exact upper lower head else marked}"
    k := k + 1
  return out

/-- The constants (space-separated) an environment variable names; each must exist. -/
def namesOf (var : String) : MetaM (Array Name) := do
  let names := ((((← IO.getEnv var).getD "").splitOn " ").filter (· ≠ "")).toArray.map String.toName
  for n in names do
    unless (← getEnv).contains n do throwError "{var}: no constant {n}"
  return names

def dumpDeps : MetaM Unit := do
  let env ← getEnv
  let rootsFile := (← IO.getEnv "TE_ROOTS").getD "roots.txt"
  let outFile := (← IO.getEnv "TE_OUT").getD "deps.txt"
  let lines := ((← IO.FS.readFile rootsFile).splitOn "\n").map String.trim |>.filter (· ≠ "") |>.toArray
  let mut areaOf : Std.HashMap Name String := {}
  if let some file := ← IO.getEnv "TE_AREAS" then
    for line in (← IO.FS.readFile file).splitOn "\n" do
      if let module :: area@(_ :: _) := line.splitOn " " then
        areaOf := areaOf.insert module.toName (" ".intercalate area)
  let mut project : Array (Name × Name) := #[]
  let mut byModule : Std.HashMap Name (Array Name) := {}
  let mut moduleOf : ModuleOf := {}
  let moduleNames := env.header.moduleNames
  let moduleData := env.header.moduleData
  for h : i in [0:moduleNames.size] do
    let mod := moduleNames[i]
    if isProjectModule mod then
      let names := moduleData[i]!.constNames
      project := project ++ names.map (·, mod)
      byModule := byModule.insert mod names
      for n in names do
        moduleOf := moduleOf.insert n mod
  let mut demote : Std.HashMap Name String := {}
  if let some file := ← IO.getEnv "TE_DEMOTE" then
    for line in (← IO.FS.readFile file).splitOn "\n" do
      if let [root, group] := line.splitOn " " then
        unless env.contains root.toName do throwError "TE_DEMOTE: no constant {root}"
        demote := demote.insert root.toName group
      else if line ≠ "" then
        throwError "TE_DEMOTE: malformed line {line}"
  let upper ← namesOf "TE_UPPER"
  let lower ← namesOf "TE_LOWER"
  let oneSidedGroup := (← IO.getEnv "TE_ONE_SIDED_GROUP").getD "one-sided"
  -- the roots of every group
  let mut groups : Array String := #[]
  let mut rootsOf : Std.HashMap String (Array Name) := {}
  let mut requestedRoots : Array (Name × String) := #[]
  for line in lines do
    let some (group, root, area) := (match line.splitOn " " with
      | [g, r, a] => some (g, r, a)
      | _ => none) | throwError "bad root line {line}"
    let names : Array Name :=
      if root.startsWith "module:" then byModule.getD (root.drop 7).toString.toName #[] else #[root.toName]
    if names.isEmpty || (env.find? names[0]!).isNone then
      IO.eprintln s!"missing root {root}"
      continue
    if !root.startsWith "module:" then
      requestedRoots := requestedRoots.push (root.toName, area)
    if !groups.contains group then
      groups := groups.push group
    rootsOf := rootsOf.insert group ((rootsOf.getD group #[]) ++ names)
  let mut oneSidedRoots : Array Name := #[]
  for (root, _) in requestedRoots do
    if (← oneSided moduleOf upper lower root) then
      oneSidedRoots := oneSidedRoots.push root
  let mut statements : Array String := #[]
  for (root, _) in requestedRoots do
    statements := statements ++
      (← statementLines env moduleOf (← namesOf "TE_EXACT") upper lower (← namesOf "TE_SIDES") root)
  if (← IO.getEnv "TE_STATEMENTS_ONLY").isSome then
    let requested := requestedRoots.map fun (root, _) => s!"requested-root {root}"
    IO.FS.writeFile outFile ("\n".intercalate (requested ++ statements).toList ++ "\n")
    return
  let table := useTable env moduleOf project
  -- the statement-based group: theorem roots whose statement mentions a function of the evaluator
  let mut modelRoots : Array Name := #[]
  if (← IO.getEnv "TE_MODEL_ENTRY").isSome then
    let group := (← IO.getEnv "TE_MODEL_GROUP").getD "model"
    let algebra := importClosure env (← modulesOf env "TE_MODEL_ALGEBRA")
    let evaluator := (importClosure env (← modulesOf env "TE_MODEL_ENTRY")).filter (!algebra.contains ·)
    IO.eprintln s!"evaluator modules: {evaluator.toList.map toString}"
    let clean ← IO.mkRef ({} : NameSet)
    let mut flagged : Array (String × Name) := #[]
    for (root, _) in requestedRoots do
      if (← statementUsesModel env moduleOf evaluator root clean) then
        let target := (demote.get? root).getD (if oneSidedRoots.contains root then oneSidedGroup else group)
        flagged := flagged.push (target, root)
    modelRoots := (flagged.map (·.2)).qsort (fun a b => a.toString < b.toString)
    if !groups.contains group then
      groups := groups.push group
    for (g, root) in flagged do
      if !groups.contains g then
        groups := groups.push g
      rootsOf := rootsOf.insert g ((rootsOf.getD g #[]).push root)
  -- per group: what its roots use (`reach`, the roots included) and what some root uses through its dependencies
  -- (`users`: a root is there only when a root uses it)
  let mut reach : Std.HashMap Name (Array String) := {}
  let mut users : Std.HashMap Name (Array String) := {}
  for group in groups do
    let roots := rootsOf.getD group #[]
    for n in depClosure table roots do
      reach := reach.insert n ((reach.getD n #[]).push group)
    for n in depClosure table (roots.foldl (fun acc r => acc ++ table.getD r #[]) #[]) do
      users := users.insert n ((users.getD n #[]).push group)
  let mut out : Array String := statements
  for (n, mod) in project do
    let some ranges ← findDeclarationRanges? n | continue
    let line := s!"{mod} {ranges.range.pos.line} {ranges.range.endPos.line} " ++
      " ".intercalate (reach.getD n #[]).toList
    out := out.push line
  for r in modelRoots do
    out := out.push s!"model-root {r}"
  for r in oneSidedRoots do
    out := out.push s!"one-sided-root {r}"
  -- the requested roots and, transitively, the theorems of their area their proofs apply
  let mut listed : NameSet := {}
  let mut expanded : Std.HashSet (Name × String) := {}
  for (r, area) in requestedRoots do
    out := out.push s!"requested-root {r}"
    let mut todo : Array Name := #[r]
    while !todo.isEmpty do
      let n := todo.back!
      todo := todo.pop
      if expanded.contains (n, area) then continue
      expanded := expanded.insert (n, area)
      if !listed.contains n then
        listed := listed.insert n
        let some here ← location moduleOf n | IO.eprintln s!"theorem {n} has no source range"
        out := out.push (s!"theorem {n} {here} " ++ " ".intercalate (users.getD n #[]).toList)
      let inArea := fun c => (projectModule moduleOf c).bind areaOf.get? == some area
      for c in ← directTheorems env moduleOf inArea n do
        if inArea c then
          out := out.push s!"apply {n} {c}"
          todo := todo.push c
  IO.FS.writeFile outFile ("\n".intercalate out.toList ++ "\n")

/-- The expression's resolved constant names in a sorted JSON array. -/
def constantNames (e : Expr) : Json :=
  toJson (e.getUsedConstants.toList.map toString |>.mergeSort (· < ·))

/-- Candidate runtime references, not execution evidence. Exclude erased proof/type arguments. -/
partial def valueConstants (e : Expr) : MetaM (List Name) := do
  if (← isProof e) || (← whnf (← inferType e)).isSort then return []
  match e with
  | .const n _ => return [n]
  | .app f a => return (← valueConstants f) ++ (← valueConstants a)
  | .lam n type body bi =>
    withLocalDecl n bi type fun x => valueConstants (body.instantiate1 x)
  | .letE n type value body _ =>
    let refs ← valueConstants value
    withLetDecl n type value fun x => do
      return refs ++ (← valueConstants (body.instantiate1 x))
  | .mdata _ body => valueConstants body
  | .proj structName _ body => return structName :: (← valueConstants body)
  | _ => return []

/-- Certificates are parametric in EVERY op argument, including scalar types and instances.
    No additional context is allowed: even a Type-valued bundle can contain a false premise. -/
def applicationRefusal (env : Environment) (params : Array Expr) (lhs : Expr) : MetaM (Option String) := do
  let .const n _ := lhs.getAppFn | return some "nonconstant_lhs"
  if (env.find? n).isNone then return some "unknown_lhs"
  if !(`TensorEngine.Ops).isPrefixOf n then return some s!"unsupported_lhs_operation:{n}"
  let mut seen : NameSet := {}
  for arg in lhs.getAppArgs do
    let .fvar id := arg | return some "specialized_parameter"
    if seen.contains id.name then return some "repeated_parameter"
    seen := seen.insert id.name
  if params.any (fun p => !seen.contains p.fvarId!.name) then
    return some "additional_context"
  -- Equality of functions quantifies over every remaining argument; eta expansion is unnecessary.
  return none

/-- A deliberately closed composition language: op applications and bound variables only.
    Arithmetic, Real-only functions, helper definitions, literals, and constructed instances
    require their own executable coverage; no unknown RHS term is silently discarded. -/
partial def compositionData (env : Environment) (e : Expr) : MetaM (Array Name × Option String) := do
  match e with
  | .mdata _ body => compositionData env body
  | .fvar _ => return (#[], none)
  | .app .. | .const .. =>
    let head := e.getAppFn
    let mut ops := #[]
    match head with
    | .fvar _ => pure ()
    | .const n _ =>
      if !(`TensorEngine.Ops).isPrefixOf n then
        return (#[], some s!"unsupported_rhs_operation:{n}")
      if (env.find? n).isNone then return (#[], some "unknown_rhs_operation")
      if env.isProjectionFn n || (← isInstance n) then
        return (#[], some s!"unsupported_rhs_operation:{n}")
      ops := #[n]
    | _ => return (#[], some "unsupported_rhs_expression")
    for arg in e.getAppArgs do
      let (dependencies, refusal) ← compositionData env arg
      if refusal.isSome then return (#[], refusal)
      ops := ops ++ dependencies
    return (ops, none)
  | _ => return (#[], some "unsupported_rhs_expression")

def equationData (env : Environment) (type : Expr) : MetaM Json :=
  forallTelescope type fun params result => do
    let mut premises := false
    for param in params do
      if ← isProp (← inferType param) then premises := true
    let args := result.getAppArgs
    let equation ← if result.isAppOfArity ``Eq 3 then do
      let lhs := args[1]!
      let lhsRefusal ← applicationRefusal env params lhs
      let (dependencies, rhsRefusal) ← compositionData env args[2]!
      let refusal := if premises then some "prop_premise"
        else if lhsRefusal.isSome then lhsRefusal else rhsRefusal
      pure <| Json.mkObj [
        ("lhs", toJson (lhs.getAppFn.constName?.map toString)),
        ("refusal", toJson refusal),
        ("rhs", toJson (dependencies.toList.map toString))]
      else pure Json.null
    return Json.mkObj [("premises", toJson premises), ("equation", equation)]

/-- Generic intervention candidates; the replay kernel-checks their types before evaluation. -/
def valueMutants (value : Expr) : MetaM (Array Expr) := do
  let type ← inferType value
  forallTelescope type fun params result => do
    let applied := mkAppN value params
    let mut mutants := #[]
    for projection in [``Zero.zero, ``Inhabited.default] do
      try
        let replacement ← mkAppOptM projection #[some result, none]
        mutants := mutants.push (← mkLambdaFVars params (← instantiateMVars replacement))
      catch _ => pure ()
    for param in params do
      if ← isDefEq (← inferType param) result then
        mutants := mutants.push (← mkLambdaFVars params param)
      if (← whnf (← inferType param)).isAppOf ``Fin then
        let reversed ← mkAppM ``Fin.rev #[param]
        mutants := mutants.push (← mkLambdaFVars params (applied.replaceFVars #[param] #[reversed]))
    return mutants

def operationMutants (info : DefinitionVal) : MetaM (Array Expr) := do
  let original := mkConst info.name (info.levelParams.map Level.param)
  let initial ← valueMutants original
  forallTelescope info.type fun params _ => do
    let mut mutants := initial
    -- Also intervene on function-valued inputs (e.g. an index map or a stored matrix's producer).
    for h : i in [0:params.size] do
      if !(← inferType params[i]).isForall then continue
      for replacement in ← valueMutants params[i] do
        let args := params.set! i replacement
        mutants := mutants.push (← mkLambdaFVars params (mkAppN original args))
    -- Literal intervention covers closed numeric constants without assuming scalar operations.
    let literals := info.value.replace fun e => match e with
      | .lit (.natVal n) => some (mkNatLit (n + 1))
      | _ => none
    if literals != info.value then mutants := mutants.push literals
    return mutants

/-- Clone only definitions affected by an intervention. The kernel checks every clone; unsupported
    dependent or recursive shapes refuse instead of borrowing the unmodified computation. -/
partial def replayClone (affected : NameSet) (target : Name) (mutant : Expr) (n : Name)
    (renamed : IO.Ref (Std.HashMap Name Name)) (active : NameSet := {}) : MetaM Name := do
  if let some replacement := (← renamed.get)[n]? then return replacement
  if !affected.contains n then return n
  if active.contains n then throwError "recursive_replay_dependency:{n}"
  let env ← getEnv
  let some (.defnInfo info) := env.find? n | throwError "unsupported_replay_dependency:{n}"
  let mut replacements : Std.HashMap Name Name := {}
  if n != target then
    for dependency in info.value.getUsedConstants do
      let replacement ← replayClone affected target mutant dependency renamed (active.insert n)
      if replacement != dependency then replacements := replacements.insert dependency replacement
  if n != target && replacements.isEmpty then
    throwError "unrewritten_replay_dependency:{n}"
  let name ← mkFreshUserName `primcheckReplay
  let value := if n == target then mutant else info.value.replace fun e => match e with
    | .const c levels => (replacements[c]?).map fun replacement => mkConst replacement levels
    | _ => none
  addAndCompile (.defnDecl { info with name, value, hints := .opaque, all := [name] })
    (logCompileErrors := false)
  renamed.modify (·.insert n name)
  return name

/-- Reverse the runtime edges so a closure from an op finds the definitions that depend on it. -/
def dependentDefinitions (runtime : UseTable) : UseTable := Id.run do
  let mut dependents : UseTable := {}
  for (name, dependencies) in runtime.toList do
    for dependency in dependencies do
      dependents := dependents.insert dependency ((dependents.getD dependency #[]).push name)
  return dependents

def validAnswer (answer : String) : Bool :=
  !answer.isEmpty && (answer.splitOn " ").all (fun word => word.toNat?.isSome)

unsafe def replayEvaluator (runName : Name) : MetaM (String → String) := do
  let expression := mkApp (mkConst ``PrimCheck.evalLine) (mkConst runName)
  evalExpr (String → String) (← inferType expression) expression (checkMeta := false)

/-- A witness is a successful query whose numeric output changes under a checked intervention.
    Merely calling, constructing, or retaining a function cannot earn coverage. -/
unsafe def observableOps (runtime : UseTable) (ops : Array Name) (reached : NameSet) : MetaM Json := do
  let some file ← IO.getEnv "TE_PRIMCHECK_CASES" | throwError "missing_primcheck_queries"
  let queries := ((← IO.FS.readFile file).splitOn "\n").filter (· != "")
  if queries.isEmpty then throwError "missing_primcheck_queries"
  let evaluate ← replayEvaluator `run
  let tB ← IO.monoMsNow
  let baselines := queries.map fun query => (query, evaluate query)
  IO.eprintln s!"PROF baselines {baselines.length} in {(← IO.monoMsNow) - tB} ms"
  let tCompile ← IO.mkRef 0
  let tEval ← IO.mkRef 0
  let nEval ← IO.mkRef 0
  let nMut ← IO.mkRef 0
  let nWit ← IO.mkRef 0
  let validBaselines := baselines.filter fun (_, answer) => validAnswer answer
  let dependents := dependentDefinitions runtime
  let mut observations := #[]
  let mut refusals := #[]
  for op in ops do
    if !reached.contains op then
      refusals := refusals.push <| Json.mkObj [("op", toJson op.toString),
        ("reason", toJson "no_runtime_reference")]
      continue
    let some (.defnInfo info) := (← getEnv).find? op | do
      refusals := refusals.push <| Json.mkObj [("op", toJson op.toString),
        ("reason", toJson "unsupported_replay"), ("errors", toJson ["not a transparent definition"])]
      continue
    let mut witness := Json.null
    let mut checked := false
    let mut errors : Array String := #[]
    let affected := depClosure dependents #[op]
    for mutant in ← operationMutants info do
      try
        let found ← withoutModifyingEnv do
          let renamed ← IO.mkRef ({} : Std.HashMap Name Name)
          let c0 ← IO.monoMsNow
          let cloned ← replayClone affected op mutant `run renamed
          let mutated ← replayEvaluator cloned
          let c1 ← IO.monoMsNow
          tCompile.modify (· + (c1 - c0))
          nMut.modify (· + 1)
          for (query, baseline) in validBaselines do
            nEval.modify (· + 1)
            let e0 ← IO.monoMsNow
            let answer := mutated query
            let e1 ← IO.monoMsNow
            tEval.modify (· + (e1 - e0))
            if answer != baseline && validAnswer answer then
              return Json.mkObj [("op", toJson op.toString), ("query", toJson query),
                ("baseline", toJson baseline), ("mutated", toJson answer)]
          return Json.null
        checked := true
        if found != Json.null then
          witness := found
          break
      catch error => errors := errors.push (← error.toMessageData.toString)
    if witness != Json.null then nWit.modify (· + 1)
    if witness != Json.null then observations := observations.push witness
    else refusals := refusals.push <| Json.mkObj [("op", toJson op.toString),
      ("reason", toJson (if checked then "no_observable_mutation" else "unsupported_replay")),
      ("errors", toJson errors)]
  IO.eprintln s!"PROF compile {← tCompile.get} ms eval {← tEval.get} ms nMut {← nMut.get} nEval {← nEval.get} witnessed {← nWit.get} of {ops.size}"
  return Json.mkObj [("baselines", toJson baselines),
    ("witnesses", Json.arr observations), ("refusals", Json.arr refusals)]

/-- A definition's or theorem's kind and value (none for any other constant). -/
def declarationValue : ConstantInfo → Option (String × Expr)
  | .defnInfo v => some ("definition", v.value)
  | .opaqueInfo v => some ("definition", v.value)
  | .thmInfo v => some ("theorem", v.value)
  | _ => none

/-- Coverage mode: run separately with each executable imported, since their `main`s clash. Unlike
    `projectUses`, body edges here exclude types: a type annotation never executes an op. -/
unsafe def dumpPrimcheck (outFile : String) : MetaM Unit := do
  let env ← getEnv
  let T0 ← IO.monoMsNow
  let some (.defnInfo mainInfo) := env.find? `main | throwError "missing_primcheck_main"
  unless ← isDefEq mainInfo.value (mkApp (mkConst ``PrimCheck.mainWith) (mkConst `run)) do
    throwError "unsupported_primcheck_main: expected mainWith run"
  let mut declarations : Array Json := #[]
  let mut ops : Array String := #[]
  let mut opsModules : Array String := #[]
  let mut entries : Array (Name × Name) := #[]
  let mut runtime : UseTable := {}
  let moduleNames := env.header.moduleNames
  let moduleData := env.header.moduleData
  for h : i in [0:moduleNames.size] do
    let mod := moduleNames[i]
    if (`TensorEngine.Ops).isPrefixOf mod then opsModules := opsModules.push mod.toString
    if isProjectModule mod then
      for n in moduleData[i]!.constNames do
        entries := entries.push (n, mod)
  -- Include inline regression declarations too: they are elaborated in this probe, not imported.
  for (n, _) in env.constants.map₂.toList do
    entries := entries.push (n, env.mainModule)
  -- Equation lemmas (`f.eq_1`) are realized in every module that unfolds `f`: keep one entry per name.
  let mut emitted : NameSet := {}
  let mut kept : Array (Name × Name) := #[]
  for (n, mod) in entries do
    if emitted.contains n then continue
    emitted := emitted.insert n
    let some info := env.find? n | continue
    let some (kind, _) := declarationValue info | continue
    -- not an op: a structure's projections, its generated `casesOn` / `recOn` / `noConfusion`, an instance
    if kind == "definition" && (`TensorEngine.Ops).isPrefixOf mod && (`TensorEngine.Ops).isPrefixOf n &&
        !env.isProjectionFn n && !isAuxRecursor env n && !isNoConfusion env n && !(← isInstance n) &&
        (← findDeclarationRanges? n).isSome then
      ops := ops.push n.toString
    kept := kept.push (n, mod)
  -- Recorded: the closure over runtime and proof references of `main` and the probe's own declarations (holding every
  -- closure coverage follows), and the certificate candidates, whose references are not followed.
  let keptNames := kept.foldl (fun set (n, _) => set.insert n) ({} : NameSet)
  let mut bodies : Std.HashMap Name (List Name) := {}
  let mut visited : NameSet := {}
  let mut pending : Array Name := #[`main] ++ (kept.filter (·.2 == env.mainModule)).map (·.1)
  while !pending.isEmpty do
    let n := pending.back!
    pending := pending.pop
    if visited.contains n then continue
    visited := visited.insert n
    if !keptNames.contains n then continue
    let some (_, value) := (env.find? n).bind declarationValue | continue
    let body := (← valueConstants value).eraseDups
    bodies := bodies.insert n body
    for c in body ++ value.getUsedConstants.toList do
      if !visited.contains c then pending := pending.push c
  for (n, mod) in kept do
    let some info := env.find? n | continue
    let some (kind, value) := declarationValue info | continue
    let candidate := kind == "theorem" &&
      info.type.getUsedConstants.any (fun c => (`TensorEngine.Ops).isPrefixOf c)
    if !bodies.contains n && !candidate then continue
    let statement ← if candidate then equationData env info.type else pure Json.null
    let axioms ← if candidate then
        pure (toJson ((← collectAxioms n).toList.map toString |>.mergeSort (· < ·)))
      else pure Json.null
    let type ← if candidate then
        withOptions (fun opts => opts.setBool `pp.fullNames true) do
          pure (toJson (← ppExpr info.type).pretty)
      else pure Json.null
    let body ← match bodies[n]? with
      | some body => pure body
      | none => List.eraseDups <$> valueConstants value
    runtime := runtime.insert n body.toArray
    declarations := declarations.push <| Json.mkObj [
      ("name", toJson n.toString), ("module", toJson mod.toString), ("kind", toJson kind),
      ("body", toJson (body.map toString)),
      ("proofBody", constantNames value),
      ("typeConstants", constantNames info.type),
      ("type", type), ("statement", statement), ("axioms", axioms)]
  IO.eprintln s!"PROF pre-observable {(← IO.monoMsNow) - T0} ms, ops {ops.size}"
  let observations ← observableOps runtime (ops.map String.toName) (depClosure runtime #[`run])
  IO.eprintln s!"PROF total {(← IO.monoMsNow) - T0} ms"
  IO.FS.writeFile outFile (Json.mkObj [
    ("ops", toJson ops), ("opsModules", toJson opsModules),
    ("observations", observations),
    ("declarations", Json.arr declarations)]).compress

end DeclDeps

-- one command walks every root's definitions and proofs: no heartbeat budget (a tool, not a proof)
-- synchronous kernel checks: a replay clone the kernel rejects throws (and is refused) instead of being logged
set_option maxHeartbeats 0 in
set_option Elab.async false in
#eval (do
  if let some outFile ← IO.getEnv "TE_PRIMCHECK_OUT" then
    DeclDeps.dumpPrimcheck outFile
  else
    DeclDeps.dumpDeps : MetaM Unit)
