/- Sums over copies in an op's gradients (`claims.BROADCAST_BACKWARD_SUM`): per operand, the output feature labels its
   term copies it along (`copied`). A copy sum read coherent (declared `ic`, `cc`, `bm`) is a bound
   (`solve.copy_cut_sites`); so is one without a term, of a grouped parameter's members or of a parameter shared by a
   stream's layers. Trusted, not proved against `TermEval`: the term's labelling (`vt`), that `copied` over-approximates
   the copy labels, and that a drawn parameter's entries differ along its labels. Lean core only. -/
import TensorEngine.Core.TermEval

namespace TensorEngine.Core.Copies

open Term

/-- A product of its operands: a contraction, or a multiplication or division. -/
def product : Node → Bool
  | .ein .. => true
  | .co _ fn _ => [some Fn.mul, some Fn.div].contains (Fn.ofName fn)
  | _ => false

/-- A move that reads each operand coordinate once: every edge copies, regroups or rolls untiled (a tiled roll repeats:
    `Term.lean`'s `gather`). -/
def oneToOne (es : List Movement) : Bool :=
  es.all fun (_, _, a) => match a with
    | .copy | .radix .. => true
    | .roll _ _ tile => !tile
    | _ => false

/-- The labels a regroup edge of operand labels `ls` makes: its outputs where it regroups labels of `ls` alone. -/
def regrouped (ls : List Nat) : Action → List Nat
  | .radix ins outs => if ins.all ls.contains then outs else []
  | _ => []

/-- The labels a regroup edge makes of any of the labels `ls` (a copied input digit copies the packed output). -/
def packs (ls : List Nat) : Action → List Nat
  | .radix ins outs => if ins.any ls.contains then outs else []
  | _ => []

/-- Per node, the labels its value varies along through the op's drawn parameter (`draws`: the parameter is a fresh
    draw): a parameter leaf's, kept by products and by one-to-one moves (and regrouped), else none. -/
def varying (v : Valued) (draws : Bool) : Array (List Nat) :=
  v.term.nodes.toList.zipIdx.foldl (init := #[]) fun st (n, k) =>
    let get := fun a => st.getD a []
    st.push <| List.eraseDups <| match n with   -- deduplicated: shared subterms would double the lists per layer
      | .leaf ls => if draws && v.vals[k]? == some .param then ls else []
      | .ein .. | .co .. => if product n then (n.operands.flatMap get).filter n.labels.contains else []
      | .move ls es => if oneToOne es then (es.flatMap fun (a, _, x) => get a ++ regrouped (get a) x).filter ls.contains
        else []
      | _ => []

/-- Per node in order, whether it depends on the nodes `src` picks and the labels it copies them along: a label it
    has that a dependent operand lacks, unless (`weigh`) the node is a product whose other factors vary along it
    (`varying`: a weighted contraction); every label of a node read other than one to one. -/
def copied (v : Valued) (draws weigh : Bool) (src : Nat → Node → Bool) : Array (Bool × List Nat) :=
  let w := varying v draws
  v.term.nodes.toList.zipIdx.foldl (init := #[]) fun st (n, k) =>
    let get := fun a => st.getD a (false, [])
    let labels := fun a => ((v.term.nodes[a]?).map Node.labels).getD []
    let fresh := fun a (made : List Nat) => n.labels.filter fun l => !(labels a).contains l && !made.contains l
    st.push <| Prod.map id List.eraseDups <|   -- deduplicated, as in `varying`
      if src k n then (true, []) else if !n.refs.any fun a => (get a).1 then (false, []) else match n with
      | .ein .. | .co .. | .red .. | .stop .. =>
        let others := fun i => if weigh && product n then (n.operands.eraseIdx i).flatMap (w.getD · []) else []
        (true, n.operands.zipIdx.flatMap fun (a, i) => if (get a).1 then (get a).2 ++ fresh a (others i) else [])
      | .move ls es => if !oneToOne es then (true, ls) else
        (true, (es.filter fun (a, _, _) => (get a).1).flatMap fun (a, _, x) =>
          (get a).2 ++ packs (get a).2 x ++ fresh a (regrouped (labels a) x))
      | _ => (true, n.labels)

/-- The output feature dims (`y`: dim and label) along labels in `copies`. -/
def copyDims (copies : List Nat) (y : Dims) : List String :=
  (y.filter fun d => copies.contains d.2).map (·.1)

/-- A parameter leaf of the valued term. -/
def isParam (v : Valued) (k : Nat) : Node → Bool
  | .leaf _ => v.vals[k]? == some .param
  | _ => false

/-- Per input, the dims its gradient sums copies along (a drawn parameter's factors weigh them: `draws`), and those
    of the parameter's own gradient (unweighed: `broadcast_axes`). -/
def sums (v : Valued) (draws : Bool) (arity : Nat) (y : Dims) : List (List String) × List String :=
  let along := fun weigh src => match (copied v draws weigh src)[v.term.root]? with
    | some (_, ls) => copyDims ls y
    | none => y.map (·.1)
  ((List.range arity).map fun i => along true fun _ n => match n with
      | .input j _ => j == i
      | _ => false,
   along false (isParam v))

/-- What the decisions read beside the term's copy dims (`sums`; none without a parsed term). -/
structure Facts where
  sums : Option (List (List String) × List String)
  param : Bool
  grouped : Bool       -- its parameter has group axes, read alike by every member (`member_axes`)
  coherent : Bool      -- its copies read coherent: declared (`ic`, `cc`, an init `bm` mean)
  shared : Bool        -- its parameter is shared by its stream's layers (not a block's own)

/-- A copy sum along `ds` read coherent: a bound. -/
def bounded (f : Facts) (ds : List String) : Bool := f.coherent && !ds.isEmpty

/-- A bounded copy sum cuts some input's gradient (`csum`). -/
def inputs (f : Facts) : Bool :=
  match f.sums with
  | none => true
  | some (ins, _) => f.grouped || ins.any (bounded f)

/-- A bounded copy sum cuts the parameter's own gradient (`osum`). -/
def own (f : Facts) : Bool :=
  f.param && (f.shared || match f.sums with
    | none => true
    | some (_, ds) => bounded f ds)

-- `copied` on small terms (output dim `h`): a broadcast, a tiled roll and a scan copy, an untiled roll does not; a
-- contraction weighs only along a drawn parameter's varying labels
private def lab : Label := { sort := .feature, base := 0, scale := 0, extent := .unknown }
private def ex (nodes : Array Node) (vals : Array Val) (draws : Bool) : List String :=
  ((sums ⟨⟨#[lab, lab], nodes, nodes.size - 1, []⟩, vals⟩ draws 1 [("h", 1)]).1.head?).getD []
#guard ex #[.input 0 [0], .move [0, 1] [(0, [], .copy)]] #[.none, .none] true == ["h"]
#guard ex #[.input 0 [1], .move [1] [(0, [1], .roll 1 (.lit 1) true)]] #[.none, .none] true == ["h"]
#guard ex #[.input 0 [1], .move [1] [(0, [1], .roll 1 (.lit 1) false)]] #[.none, .none] true == []
#guard ex #[.input 0 [1], .fold [1] 0 0] #[.none, .none] true == ["h"]
#guard ex #[.input 0 [0], .leaf [0, 1], .ein [1] [0, 1]] #[.none, .param, .none] true == []
#guard ex #[.input 0 [0], .leaf [0, 1], .ein [1] [0, 1]] #[.none, .param, .none] false == ["h"]
#guard ex #[.input 0 [0], .leaf [0], .move [0, 1] [(1, [], .copy)], .ein [1] [0, 2]] #[.none, .param, .none, .none]
  true == ["h"]
-- a repeat: a broadcast digit (label 1) packed with the input's label 0 into the output's label 2
private def ex3 (nodes : Array Node) : List String :=
  ((sums ⟨⟨#[lab, lab, lab], nodes, nodes.size - 1, []⟩, nodes.map fun _ => .none⟩ true 1 [("h", 2)]).1.head?).getD []
#guard ex3 #[.input 0 [0], .move [0, 1] [(0, [], .copy)], .move [2] [(1, [0, 1], .radix [0, 1] [2])]] == ["h"]

end TensorEngine.Core.Copies
