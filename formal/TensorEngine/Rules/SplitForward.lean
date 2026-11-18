/- `solve._forward`: an op's forward reading split by solve's own component and write means (`Split`). Lean core
   only (run by `Sweep.lean`'s `nodeRun`, compared with solve by the `sweep` query). -/
import TensorEngine.Rules.Graph
import TensorEngine.Rules.Model

namespace TensorEngine.Rules

/-- `solve._incoherent`: `ctx` without `op` among the outputs coherent at init. Entries are matched by output name (as
    `initCoherent`); solve matches by source, so a structural copy of `op`'s output stays coherent there only. -/
def incoherentCtx (op : OpInfo) (ctx : Ctx) : Ctx :=
  { ctx with assumptions := { ctx.assumptions with
      initCoherent := ctx.assumptions.initCoherent.map (·.filter (·.1 != op.outputName)) } }

/-- `solve._one_vector`: `ctx` with the update `op`'s writes read as one vector in every block. -/
def oneVectorCtx (op : OpInfo) (ctx : Ctx) : Ctx :=
  { ctx with assumptions := { ctx.assumptions with depthTied := ctx.assumptions.depthTied ++ [op.outputName] } }

/-- `solve._substituted`: each choice of one scale per summed write, as (input index, scale) substitutions. -/
def meanChoices : List (Nat × List Exp) → List (List (Nat × Exp))
  | [] => [[]]
  | (i, ms) :: rest => ms.flatMap fun m => (meanChoices rest).map ((i, m) :: ·)

/-- One `forward` call of `splitForward`: the inputs it reads at another scale (index, scale) and its context. -/
structure Reading where
  subst : List (Nat × Exp)
  ctx : Ctx

/-- `xs` with a reading's substitutions applied. -/
def Reading.inputs (rd : Reading) (xs : List Exp) : List Exp :=
  rd.subst.foldl (fun ys im => ys.set im.1 im.2) xs

/-- `solve._forward`'s calls: with an own component, the coherent reading at each own scale (input 0) and the
    incoherent one at the input's scale, else the plain reading; with write means, the one-vector reading at each
    choice of the writes' identical parts' scales. -/
def readings (sp : Split) (op : OpInfo) (ctx : Ctx) : List Reading :=
  (match sp.own with
    | none => [⟨[], ctx⟩]
    | some os => os.map (fun o => ⟨[(0, o)], ctx⟩) ++ [⟨[], incoherentCtx op ctx⟩]) ++
  (match sp.means with
    | none => []
    | some ms => (meanChoices ms).map fun c => ⟨c, oneVectorCtx op ctx⟩)

/-- `solve._forward`: every reading's `forward` terms, in order (the effects of every call kept). -/
def splitForward (sp : Split) (op : OpInfo) (xs : List Exp) (p : Option ParamScales) (ctx : Ctx) :
    RuleM (List Exp) := do
  let tss ← (readings sp op ctx).mapM fun rd => forward op (rd.inputs xs) p rd.ctx
  pure tss.flatten

end TensorEngine.Rules
