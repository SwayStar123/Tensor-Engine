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
   through the project definitions it mentions, not through proofs) uses a function defined in one of them is added
   to TE_MODEL_GROUP as well: the theorem is about the model, whatever area it is filed under. Everything those
   roots use is then in the group too. Such roots are also listed in the output as

     model-root <root>

   (two tokens, where a declaration line has at least three, so readers can tell them apart). -/
import TensorEngine
import TensorEngine.Rules.Protocol
import TensorEngine.Proofs.RuleCheck.ClassifierFixtures
import PrimCheck.Parse

open Lean Meta

namespace DeclDeps

/-- Whether a module is the project's (TensorEngine.*, PrimCheck*, RuleCheckExe). -/
def isProjectModule (mod : Name) : Bool :=
  (`TensorEngine).isPrefixOf mod || (`PrimCheck).isPrefixOf mod || mod == `RuleCheckExe

/-- The module of a project declaration, or none. -/
def projectModule (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let mod := env.header.moduleNames[idx.toNat]!
  if isProjectModule mod then some mod else none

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

/-- Whether the statement of `root` uses a function defined in one of `modelModules`. Merely mentioning model data
types or claim constants does not count. Definitions are expanded because a statement may reach a model function
through a predicate defined elsewhere. `clean` collects constants known to reach no model function across roots. -/
def statementUsesModel (env : Environment) (modelModules : NameSet) (root : Name) (clean : IO.Ref NameSet) :
    MetaM Bool := do
  let some info := env.find? root | return false
  let mut seen : NameSet := {}
  let mut todo : Array Name := info.type.getUsedConstants
  while !todo.isEmpty do
    let c := todo.back!
    todo := todo.pop
    if seen.contains c || (← clean.get).contains c then continue
    seen := seen.insert c
    let some mod := projectModule env c | continue
    if modelModules.contains mod then
      match env.find? c with
      | some (.defnInfo v) => if ← isValueFunction v.type then return true
      | some (.opaqueInfo v) => if ← isValueFunction v.type then return true
      | _ => pure ()
    match env.find? c with
    | some (.defnInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.opaqueInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.value.getUsedConstants
    | some (.inductInfo v) => todo := todo ++ v.type.getUsedConstants ++ v.ctors.toArray
    | some (.ctorInfo v) => todo := todo ++ v.type.getUsedConstants
    | _ => pure ()
  clean.modify fun s => seen.foldl (fun acc c => acc.insert c) s
  return false

def dumpDeps : MetaM Unit := do
  let env ← getEnv
  let rootsFile := (← IO.getEnv "TE_ROOTS").getD "roots.txt"
  let outFile := (← IO.getEnv "TE_OUT").getD "deps.txt"
  let lines := ((← IO.FS.readFile rootsFile).splitOn "\n").map String.trim |>.filter (· ≠ "") |>.toArray
  let project := Id.run do
    let mut acc : Array (Name × Name) := #[]
    for h : i in [0:env.header.moduleNames.size] do
      let mod := env.header.moduleNames[i]
      if isProjectModule mod then
        for n in env.header.moduleData[i]!.constNames do
          acc := acc.push (n, mod)
    return acc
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
    let clean ← IO.mkRef ({} : NameSet)
    let mut flagged : Array Name := #[]
    for line in lines do
      let [_, root] := line.splitOn " " | continue
      if root.startsWith "module:" then continue
      if (← statementUsesModel env modelModules root.toName clean) then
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
    out := out.push s!"requested-root {r}"
  IO.FS.writeFile outFile ("\n".intercalate out.toList ++ "\n")

end DeclDeps

#eval DeclDeps.dumpDeps
