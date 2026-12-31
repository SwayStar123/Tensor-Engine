/- Split forward reads: an op whose forward is not one rule reading of its inputs. A parameter use whose input may
   carry the parameter's own rows (`claims.LINEAR_INIT_COHERENT`; some input in `Dependence.dependents`, past fresh
   maps) or whose sum is declared coherent at init (`ic`); an op updating a stream whose writes `DepthTie.decide` does
   not show mean zero (they may share a part identical in every block). A fresh map of another parameter (`freshMaps`:
   an i.i.d. Gaussian draw used once, summing all its input's features, no input of it depending on the draw) carries
   none of that parameter's rows: per position its output is a draw independent of the input given the input's Gram
   (trusted, as `LINEAR_INIT_COHERENT`'s fresh-matrix remainder, `own_rows`), so the decision reads it as reading no
   input (`cut`). Soundness: `Proofs/Core/Split.lean`.
   Lean core only. -/
import TensorEngine.Core.DepthTie

namespace TensorEngine.Core.Split

open Dependence

/-- Some input of `n` may depend on parameter `p`'s value: it is in `dependents`, or that closure did not settle. -/
def readsOwn (deps : Option (List String)) (n : Node) : Bool :=
  match deps with
  | some ts => n.ins.any ts.contains
  | none => true

/-- Per op, a fresh map (`Split.decide`'s `maps`): where `shape` (a map summing all its input's features) holds, a
    parameter of this op alone whose draw no input of it depends on (`Analysis.fresh`). -/
def freshMaps (ns : List Node) (cs : List Carry) (shape : List Bool) : List Bool :=
  let a := analyse ns cs
  ns.zipIdx.map fun (n, j) => shape.getD j false && n.param.any fun q =>
    a.fresh n q && (ns.filter (·.param == some q)).length == 1

/-- The graph seen from parameter `p`: each fresh map of another parameter (`maps`) reads no input. -/
def cut (ns : List Node) (maps : List Bool) (p : String) : List Node :=
  ns.zipIdx.map fun (n, j) => if maps.getD j false && n.param != some p then { n with ins := [] } else n

/-- Per op, whether its forward reads may be split (`mean`: `DepthTie.decide`; `coherent`: its sum read coherent at
    init; `maps`: fresh maps). -/
def decide (ns : List Node) (cs : List Carry) (mean maps : List Bool) (coherent : String → Bool) : List Bool :=
  ns.zipIdx.map fun (n, j) =>
    (n.param.any fun p => readsOwn (dependents (cut ns maps p) cs p) n || coherent n.out) ||
      (n.stream.any (· != n.out) && !mean.getD j false)

end TensorEngine.Core.Split
