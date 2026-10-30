/- Declaration dependencies of the formalization, for `tools/formalization_map.py` (run by it with `lake env lean`;
   not part of the lake build).

   Input (the file named by the environment variable TE_ROOTS): one root per line, `<group> <root>`. A root is a fully
   qualified theorem name, or `module:<Module>` for every declaration of that module (e.g. the executable models the
   differential tests run; the executables themselves are not imported, their `main`s clash). A group is any token
   without spaces (the map uses its bridges).

   Output (the file named by TE_OUT): one line per hand-written declaration of the project,

     <module> <start line> <end line> <group> <group> ...

   listing the groups some root of which uses the declaration (in its type or value, transitively, through project
   declarations only). Declarations no root reaches are listed with no group, so the output also gives the total
   volume. Auxiliary declarations without a source range (`foo.proof_1`, `match_1`, equation lemmas) are skipped; their
   parent declaration carries the lines. One search per group, from all its roots at once.

   Statement-based group (optional). When TE_MODEL_ENTRY names a module (the rule model's entry point, e.g.
   `TensorEngine.Rules.Protocol`) and TE_MODEL_GROUP a group, the model's modules are the project modules in the
   entry's import closure (the import graph decides, not names). A theorem root whose STATEMENT (its type, expanded
   through the project definitions it mentions, not through proofs) uses the model's evaluation is added to
   TE_MODEL_GROUP as well: the theorem is about the model, whatever area it is filed under. The evaluation is a
   function of the model's modules that threads the rule state TE_MODEL_STATE (it runs a rule), or a value or relation
   whose type contains the evaluator's per-tensor result type TE_MODEL_VALUE (`isEvaluation`); exponent literals and
   exponent arithmetic are not. Everything those roots use is then in the group too. Such roots are also listed as

     model-root <root>

   Every requested theorem root is listed with its declaration and the project theorems its proof applies directly
   (seen through auxiliary declarations without a source range, such as `proof_1`):

     requested-root <root> <module> <start line>
     root-use <root> <module> <start line>

   Readers tell these apart from declaration lines by their first token. -/
import TensorEngine
import TensorEngine.Rules.Protocol
import TensorEngine.Proofs.RuleCheck.ClassifierFixtures
import PrimCheck.Parse

open Lean Meta

namespace DeclDeps

/-- The module of a project declaration (TensorEngine.*, PrimCheck*, RuleCheckExe), or none. -/
def projectModule (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let mod := env.header.moduleNames[idx.toNat]!
  if (`TensorEngine).isPrefixOf mod || (`PrimCheck).isPrefixOf mod || mod == `RuleCheckExe then some mod else none

/-- The project declarations the roots use, transitively (the roots included). -/
def depClosure (env : Environment) (roots : Array Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := roots
  while !todo.isEmpty do
    let n := todo.back!
    todo := todo.pop
    if seen.contains n then continue
    seen := seen.insert n
    match env.find? n with
    | none => pure ()
    | some info =>
      for c in info.getUsedConstantsAsSet do
        if !seen.contains c && (projectModule env c).isSome then
          todo := todo.push c
  return seen

/-- The project modules the entry module imports, transitively (the entry included). -/
def importClosure (env : Environment) (entry : Name) : NameSet := Id.run do
  let mut seen : NameSet := {}
  let mut todo : Array Name := #[entry]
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

/-- A type former (its type ends in `Type u`), rather than a value, a function or a predicate. -/
def isTypeFormer (type : Expr) : MetaM Bool :=
  forallTelescopeReducing type fun _ result => do
    match ← whnf result with
    | .sort u => return !u.isZero
    | _ => return false

/-- The model's evaluation, as a statement can mention it (memoised in `cache`):
    (i) a function defined in `modelModules` whose definition threads the rule state `state` (it runs a rule), or
    (ii) a definition other than a type former whose type names the evaluator's per-tensor result type `value`
    (a model value, or a relation on model values).
    Exponent literals and exponent arithmetic are neither. -/
def isEvaluation (env : Environment) (modelModules : NameSet) (state value c : Name)
    (cache : IO.Ref (Std.HashMap Name Bool)) : MetaM Bool := do
  if let some known := (← cache.get).get? c then return known
  let some mod := projectModule env c | return false
  let (type, isDef) := match env.find? c with
    | some (.defnInfo v) => (v.type, true)
    | some (.opaqueInfo v) => (v.type, true)
    | _ => (Expr.sort 0, false)
  let found ← if !isDef then pure false else do
    let runsRule := modelModules.contains mod && (← isValueFunction type) && (depClosure env #[c]).contains state
    pure (runsRule || (type.getUsedConstants.contains value && !(← isTypeFormer type)))
  cache.modify (·.insert c found)
  return found

/-- Whether the statement of `root` uses the model's evaluation (`isEvaluation`). Merely mentioning model data
types, claim constants or exponent literals does not count. Definitions are expanded because a statement may reach
the evaluation through a predicate defined elsewhere. `clean` collects constants known not to reach it across
roots. -/
def statementUsesModel (env : Environment) (modelModules : NameSet) (state value root : Name)
    (clean : IO.Ref NameSet) (cache : IO.Ref (Std.HashMap Name Bool)) : MetaM Bool := do
  let some info := env.find? root | return false
  let mut seen : NameSet := {}
  let mut todo : Array Name := info.type.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || (← clean.get).contains c then continue
    seen := seen.insert c
    if (projectModule env c).isNone then continue
    if ← isEvaluation env modelModules state value c cache then return true
    match env.find? c with
    | some (.defnInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.opaqueInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.inductInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.ctors.toArray
    | some (.ctorInfo v) => todo := todo ++ v.type.getUsedConstants
    | _ => pure ()
  clean.modify fun s => seen.foldl (fun acc c => acc.insert c) s
  return false

/-- The project theorems with a source range that the proof of `root` applies directly. -/
def directTheorems (env : Environment) (root : Name) : MetaM (Array Name) := do
  let some (.thmInfo info) := env.find? root | return #[]
  let mut seen : NameSet := {}
  let mut out : Array Name := #[]
  let mut todo : Array Name := info.value.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || c == root || (projectModule env c).isNone then continue
    seen := seen.insert c
    if let some (.thmInfo v) := env.find? c then
      if (← findDeclarationRanges? c).isSome then out := out.push c
      else todo := todo ++ v.value.getUsedConstants
  return out

/-- `<module> <start line>` of a project declaration with a source range. -/
def location (env : Environment) (n : Name) : MetaM (Option String) := do
  let some mod := projectModule env n | return none
  let some ranges ← findDeclarationRanges? n | return none
  return some s!"{mod} {ranges.range.pos.line}"

def dumpDeps : MetaM Unit := do
  let env ← getEnv
  let rootsFile := (← IO.getEnv "TE_ROOTS").getD "roots.txt"
  let outFile := (← IO.getEnv "TE_OUT").getD "deps.txt"
  let lines := ((← IO.FS.readFile rootsFile).splitOn "\n").map String.trim |>.filter (· ≠ "") |>.toArray
  let project := env.constants.map₁.toList.filterMap fun (n, _) => (projectModule env n).map (n, ·)
  let mut byModule : Std.HashMap Name (Array Name) := {}
  for (n, mod) in project do
    byModule := byModule.insert mod ((byModule.getD mod #[]).push n)
  -- the roots of every group
  let mut groups : Array String := #[]
  let mut rootsOf : Std.HashMap String (Array Name) := {}
  let mut requestedRoots : Array Name := #[]
  for line in lines do
    let some (group, root) := (match line.splitOn " " with
      | [g, r] => some (g, r)
      | _ => none) | IO.eprintln s!"bad root line {line}"
    let names : Array Name :=
      if root.startsWith "module:" then byModule.getD (root.drop 7).toString.toName #[] else #[root.toName]
    if names.isEmpty || (env.find? names[0]!).isNone then
      IO.eprintln s!"missing root {root}"
      continue
    if !root.startsWith "module:" then
      requestedRoots := requestedRoots.push root.toName
    if !groups.contains group then
      groups := groups.push group
    rootsOf := rootsOf.insert group ((rootsOf.getD group #[]) ++ names)
  -- the statement-based group: theorem roots whose statement uses the rule model
  let mut modelRoots : Array Name := #[]
  if let some entry := ← IO.getEnv "TE_MODEL_ENTRY" then
    let group := (← IO.getEnv "TE_MODEL_GROUP").getD "model"
    let modelModules := importClosure env entry.toName
    IO.eprintln s!"model modules: {modelModules.toList.map toString}"
    let anchor (var : String) : MetaM Name := do
      let some n := (← IO.getEnv var).map String.toName | throwError "{var} is not set"
      if (env.find? n).isNone then throwError "{var}: no declaration {n}"
      return n
    let state ← anchor "TE_MODEL_STATE"
    let value ← anchor "TE_MODEL_VALUE"
    let clean ← IO.mkRef ({} : NameSet)
    let cache ← IO.mkRef ({} : Std.HashMap Name Bool)
    let mut flagged : Array Name := #[]
    for line in lines do
      let [_, root] := line.splitOn " " | continue
      if root.startsWith "module:" then continue
      if (← statementUsesModel env modelModules state value root.toName clean cache) then
        flagged := flagged.push root.toName
    modelRoots := flagged.qsort (fun a b => a.toString < b.toString)
    if !groups.contains group then
      groups := groups.push group
    rootsOf := rootsOf.insert group ((rootsOf.getD group #[]) ++ modelRoots)
  let mut reach : Std.HashMap Name (Array String) := {}
  for group in groups do
    for n in depClosure env (rootsOf.getD group #[]) do
      reach := reach.insert n ((reach.getD n #[]).push group)
  let mut out : Array String := #[]
  for (n, mod) in project do
    let some ranges ← findDeclarationRanges? n | continue
    let line := s!"{mod} {ranges.range.pos.line} {ranges.range.endPos.line} " ++
      " ".intercalate (reach.getD n #[]).toList
    out := out.push line
  for r in modelRoots do
    out := out.push s!"model-root {r}"
  for r in requestedRoots do
    let some here ← location env r | IO.eprintln s!"requested root {r} has no source range"
    out := out.push s!"requested-root {r} {here}"
    for c in ← directTheorems env r do
      if let some there ← location env c then
        out := out.push s!"root-use {r} {there}"
  IO.FS.writeFile outFile ("\n".intercalate out.toList ++ "\n")

end DeclDeps

#eval DeclDeps.dumpDeps
