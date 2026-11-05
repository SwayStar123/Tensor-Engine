/- Run the shipped `AbsInt.depsRun` on graphs read from stdin, for `tests/test_absint_deps.py` (not part of the lake
   build). Tab-separated lines: `graph <name>`; `input <name>` per graph input (its own source); `op <kind>
   <param or _> <random init: 1 or 0> <input indices, comma-separated, or ->` per op; `end`. Output per graph:
   `graph <name>`, then per tensor `sources` and its sources, tab-separated, or `untracked` (`none`); `failed` if the
   run fails. -/
import TensorEngine.AbsInt.Compose

open TensorEngine.Rules TensorEngine.AbsInt

def readOp (kind pname random ins : String) : FOp :=
  { op := { kind, paramName := if pname == "_" then none else some pname },
    inputs := if ins == "-" then [] else (ins.splitOn ",").map String.toNat!,
    p := if pname == "_" then none else some ⟨if random == "1" then some Exp.one else none, none, none⟩,
    ctx := {} }

def showDeps : Option (List String) → String
  | none => "untracked"
  | some ds => "\t".intercalate ("sources" :: ds)

def main : IO Unit := do
  let stdin ← IO.getStdin
  let mut env : List (Option (List String)) := []
  let mut ops : List FOp := []
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    match line.trimAsciiEnd.toString.splitOn "\t" with
    | ["graph", name] =>
      IO.println s!"graph\t{name}"
      env := []
      ops := []
    | ["input", name] => env := env ++ [some [name]]
    | ["op", kind, pname, random, ins] => ops := ops ++ [readOp kind pname random ins]
    | ["end"] =>
      match depsRun env ops with
      | some ds => for d in ds do IO.println (showDeps d)
      | none => IO.println "failed"
    | _ => throw (IO.userError s!"bad line: {line}")
