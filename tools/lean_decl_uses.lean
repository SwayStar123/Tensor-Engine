/- The project constants each project declaration uses, for `tools/lean_imports.py` (run by it with
   `lake env lean --run`; not part of the lake build).

   Arguments: the output file, then the modules to import. Output: one line per project constant,

     <name> TAB <module> TAB <first line> TAB <last line> TAB <used project constant> ...

   with the source lines of its declaration (0 0 for constants without a range: auxiliary and generated ones) and the
   project constants its type and value use. -/
import Lean

open Lean

def isProject (m : Name) : Bool :=
  m.getRoot == `TensorEngine

def main (args : List String) : IO Unit := do
  let out := args.head!
  initSearchPath (← findSysroot)
  let env ← importModules ((args.drop 1).toArray.map fun n => { module := n.toName }) {} (loadExts := false)
  let mods := env.header.moduleNames
  let moduleOf (n : Name) : Option Name := (env.getModuleIdxFor? n).map fun i => mods[i.toNat]!
  let mut lines : Array String := #[]
  for (n, info) in env.constants.map₁.toList do
    let some m := moduleOf n | continue
    if !isProject m then continue
    let (l0, l1) := match declRangeExt.find? (level := .server) env n with
      | some r => (r.range.pos.line, r.range.endPos.line)
      | none => (0, 0)
    let used := info.getUsedConstantsAsSet.toList.filter fun c => (moduleOf c).any isProject
    lines := lines.push s!"{n}\t{m}\t{l0}\t{l1}\t{" ".intercalate (used.map toString)}"
  IO.FS.writeFile out ("\n".intercalate lines.toList ++ "\n")
