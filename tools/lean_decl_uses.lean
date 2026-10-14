/- The constants each project declaration uses, for `tools/lean_imports.py` (run by it with `lake env lean --run`;
   not part of the lake build).

   Arguments: the output file, then the modules to import. Output: one line per project constant,

     <name> TAB <module> TAB <first line> TAB <last line> TAB <used project constant> ... TAB <external module> ...

   with the source lines of its declaration (0 0 for constants without a range: auxiliary and generated ones), the
   project constants its type and value use, and the modules outside the project (Mathlib, ...) defining the other
   constants they use. -/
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
    let used := info.getUsedConstantsAsSet.toList
    let own := used.filter fun c => (moduleOf c).any isProject
    let ext := (used.filterMap moduleOf).filter (!isProject ·) |>.eraseDups
    lines := lines.push
      s!"{n}\t{m}\t{l0}\t{l1}\t{" ".intercalate (own.map toString)}\t{" ".intercalate (ext.map toString)}"
  IO.FS.writeFile out ("\n".intercalate lines.toList ++ "\n")
