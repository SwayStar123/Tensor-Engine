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

   Every requested theorem root is listed, and so are the theorems its proof applies (seen through auxiliary
   declarations without a source range, such as `proof_1`, and through the definitions of its area, such as a
   hypothesis bundle built from lemmas) that lie in its area, transitively through such theorems,
   with the groups of the roots OTHER than the theorem itself that use it (a theorem counts for a group because a root
   uses it, never because it is one), and the applications between them:

     requested-root <root>
     theorem <name> <module> <start line> <group> <group> ...
     apply <name> <applied theorem>

   Coverage mode (TE_PRIMCHECK_OUT): instead write JSON body/type constant sets, executable Ops
   declarations, and elaborated theorem types with premise/equation summaries. The coverage test
   prepends one primcheck module import per run because the executables' root `main`s clash.

   Readers tell these apart from declaration lines by their first token. -/
import TensorEngine
import TensorEngine.Rules.Protocol
import TensorEngine.Proofs.RuleCheck.ClassifierFixtures
import PrimCheck.Parse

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

/-- The project declarations the roots use, transitively (the roots included). -/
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
  let table := useTable env moduleOf project
  -- the roots of every group
  let mut groups : Array String := #[]
  let mut rootsOf : Std.HashMap String (Array Name) := {}
  let mut requestedRoots : Array (Name × String) := #[]
  for line in lines do
    let some (group, root, area) := (match line.splitOn " " with
      | [g, r, a] => some (g, r, a)
      | _ => none) | IO.eprintln s!"bad root line {line}"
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
  -- the statement-based group: theorem roots whose statement mentions a function of the evaluator
  let mut modelRoots : Array Name := #[]
  if (← IO.getEnv "TE_MODEL_ENTRY").isSome then
    let group := (← IO.getEnv "TE_MODEL_GROUP").getD "model"
    let algebra := importClosure env (← modulesOf env "TE_MODEL_ALGEBRA")
    let evaluator := (importClosure env (← modulesOf env "TE_MODEL_ENTRY")).filter (!algebra.contains ·)
    IO.eprintln s!"evaluator modules: {evaluator.toList.map toString}"
    let clean ← IO.mkRef ({} : NameSet)
    let mut flagged : Array Name := #[]
    for (root, _) in requestedRoots do
      if (← statementUsesModel env moduleOf evaluator root clean) then
        flagged := flagged.push root
    modelRoots := flagged.qsort (fun a b => a.toString < b.toString)
    if !groups.contains group then
      groups := groups.push group
    rootsOf := rootsOf.insert group ((rootsOf.getD group #[]) ++ modelRoots)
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
  let mut out : Array String := #[]
  for (n, mod) in project do
    let some ranges ← findDeclarationRanges? n | continue
    let line := s!"{mod} {ranges.range.pos.line} {ranges.range.endPos.line} " ++
      " ".intercalate (reach.getD n #[]).toList
    out := out.push line
  for r in modelRoots do
    out := out.push s!"model-root {r}"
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

/-- JSON constants retain Lean's resolved names; pretty-printed types are diagnostic only. -/
def constantNames (e : Expr) : Json :=
  toJson (e.getUsedConstants.toList.map toString |>.mergeSort (· < ·))

/-- Runtime references only. Open binders before inspecting argument types so erased proof/type
    arguments (including proofs passed to helpers) cannot fabricate executable calls. -/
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
  let some info := env.find? n | return some "unknown_lhs"
  forallTelescope info.type fun opParams _ => do
    let args := lhs.getAppArgs
    if opParams.size != args.size then return some "partial_lhs"
    let mut seen : NameSet := {}
    for arg in args do
      let .fvar id := arg | return some "specialized_parameter"
      if seen.contains id.name then return some "repeated_parameter"
      seen := seen.insert id.name
    if params.any (fun p => !seen.contains p.fvarId!.name) then
      return some "additional_context"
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
      let some info := env.find? n | return (#[], some "unknown_rhs_operation")
      if env.isProjectionFn n || (← isInstance n) then
        return (#[], some s!"unsupported_rhs_operation:{n}")
      let full ← forallTelescope info.type fun args _ => pure (args.size == e.getAppArgs.size)
      if !full then return (#[], some "partial_rhs_operation")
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

/-- Coverage mode: run separately with each executable imported, since their `main`s clash. Unlike
    `projectUses`, body edges here exclude types: a type annotation never executes an op. -/
def dumpPrimcheck (outFile : String) : MetaM Unit := do
  let env ← getEnv
  let mut declarations : Array Json := #[]
  let mut ops : Array String := #[]
  let mut opsModules : Array String := #[]
  let mut entries : Array (Name × Name) := #[]
  for h : i in [0:env.header.moduleNames.size] do
    let mod := env.header.moduleNames[i]
    if (`TensorEngine.Ops).isPrefixOf mod then opsModules := opsModules.push mod.toString
    for n in env.header.moduleData[i]!.constNames do
      if isProjectModule mod then entries := entries.push (n, mod)
  -- Include inline regression declarations too: they are elaborated in this probe, not imported.
  for (n, _) in env.constants.map₂.toList do
    entries := entries.push (n, env.mainModule)
  for (n, mod) in entries do
    let some info := env.find? n | continue
    let (kind, value) := match info with
      | .defnInfo v => ("definition", v.value)
      | .opaqueInfo v => ("definition", v.value)
      | .thmInfo v => ("theorem", v.value)
      | _ => ("other", info.type)
    if kind == "other" then continue
    let opsModule := (`TensorEngine.Ops).isPrefixOf mod
    if kind == "definition" && opsModule && (`TensorEngine.Ops).isPrefixOf n &&
        !env.isProjectionFn n && !(← isInstance n) && (← findDeclarationRanges? n).isSome then
      ops := ops.push n.toString
    let candidate := kind == "theorem" &&
      info.type.getUsedConstants.any (fun c => (`TensorEngine.Ops).isPrefixOf c)
    let statement ← if candidate then equationData env info.type else pure Json.null
    let type ← if candidate then
        withOptions (fun opts => opts.setBool `pp.fullNames true) do
          pure (toJson (← ppExpr info.type).pretty)
      else pure Json.null
    declarations := declarations.push <| Json.mkObj [
      ("name", toJson n.toString), ("module", toJson mod.toString), ("kind", toJson kind),
      ("body", toJson ((← valueConstants value).eraseDups.map toString)),
      ("proofBody", constantNames value),
      ("typeConstants", constantNames info.type),
      ("type", type), ("statement", statement)]
  IO.FS.writeFile outFile (Json.mkObj [
    ("ops", toJson ops), ("opsModules", toJson opsModules),
    ("declarations", Json.arr declarations)]).compress

end DeclDeps

-- one command walks every root's definitions and proofs: no heartbeat budget (a tool, not a proof)
set_option maxHeartbeats 0 in
#eval (do
  if let some outFile ← IO.getEnv "TE_PRIMCHECK_OUT" then
    DeclDeps.dumpPrimcheck outFile
  else
    DeclDeps.dumpDeps : MetaM Unit)
