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
   parent declaration carries the lines. One search per group, from all its roots at once. -/
import TensorEngine
import TensorEngine.Rules.Protocol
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

def dumpDeps : MetaM Unit := do
  let env ← getEnv
  let rootsFile := (← IO.getEnv "TE_ROOTS").getD "roots.txt"
  let outFile := (← IO.getEnv "TE_OUT").getD "deps.txt"
  let lines := ((← IO.FS.readFile rootsFile).splitOn "\n").filter (· ≠ "") |>.toArray
  let project := env.constants.map₁.toList.filterMap fun (n, _) => (projectModule env n).map (n, ·)
  let mut byModule : Std.HashMap Name (Array Name) := {}
  for (n, mod) in project do
    byModule := byModule.insert mod ((byModule.getD mod #[]).push n)
  -- the roots of every group
  let mut groups : Array String := #[]
  let mut rootsOf : Std.HashMap String (Array Name) := {}
  for line in lines do
    let some (group, root) := (match line.splitOn " " with
      | [g, r] => some (g, r)
      | _ => none) | IO.eprintln s!"bad root line {line}"
    let names : Array Name :=
      if root.startsWith "module:" then byModule.getD (root.drop 7).toString.toName #[] else #[root.toName]
    if names.isEmpty || (env.find? names[0]!).isNone then
      IO.eprintln s!"missing root {root}"
      continue
    if !groups.contains group then
      groups := groups.push group
    rootsOf := rootsOf.insert group ((rootsOf.getD group #[]) ++ names)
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
  IO.FS.writeFile outFile ("\n".intercalate out.toList ++ "\n")

end DeclDeps

#eval DeclDeps.dumpDeps
