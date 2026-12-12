/- The init-coherence decision of a certificate's ops (`Core/CertData.lean` binds their lines,
   `Proofs/Core/Coherence.lean` proves it sound). An op's sums are read CLT, its `Assumptions.init_coherent` entry
   empty, where
   - bounded: every dim its entry can name has a bounded extent on the ray (`CertData`'s `GOp.node` reads `sums`);
   - its parameter: a sign-symmetric draw paired with every summed coordinate, which nothing it reads depends on;
   - an operand: linear in input `i`, it sums only over output coordinates of the draw of `i`'s one producer, linear
     in it, which nothing else it reads and nothing the producer reads depends on.
   In the last two, flipping one summed coordinate's draw entries negates that coordinate's terms alone. A stream
   entry depends on the parameters its other layers' writes read (`layers`). Trusted (Python analyses, primitive
   declarations): the op lines' `draw`, `psum`, `sums`, `lin`, `fsum`, `layers` and read tensors, and that a summed
   coordinate indexes one row of the producer's draw. Elsewhere the engine's entry stays decided. Lean core only. -/

namespace TensorEngine.Core.Coherence

/-- What the decision reads of an op: the tensors its rules read (its inputs first), its output, its parameter,
    whether that parameter is a sign-symmetric zero-mean draw, whether every coordinate it sums over has a parameter
    axis, whether every coordinate its entry could name is bounded, the inputs it is linear in, whether it is linear in
    its parameter, and per input whether every coordinate it sums over is there an output coordinate of the input's
    producer's parameter; a stream entry's, the parameters its other layers' writes read; whether it is exactly zero
    at init or its parameter is (`Core/Independence.lean`), and a stream entry's block output. -/
structure Node where
  ins : List String
  out : String
  param : Option String
  draw : Bool
  psum : Bool
  bounded : Bool
  lin : List Nat
  plin : Bool
  fsum : List Bool
  layers : List String
  zero : Bool
  writes : Option String

/-- Every tensor op `k` reads is a graph input or the output of an op before it: no op at or after `k` outputs it. -/
def ordered (ns : List Node) : Bool :=
  (List.range ns.length).all fun k => (ns.drop k).all fun m => (ns[k]?).all fun n => !n.ins.contains m.out

/-- Op `n` reads parameter `p`: its own, or one its other layers' writes read. -/
def Node.reads (n : Node) (p : String) : Bool := n.param == some p || n.layers.contains p

/-- The outputs of `ns` that depend on parameter `p`: an op reading `p` or a tensor already found. -/
def tainted (p : String) (ns : List Node) : List String :=
  ns.foldl (fun ts n => if n.reads p || n.ins.any ts.contains then ts ++ [n.out] else ts) []

/-- Whether no op before `j` that `p` taints outputs a tensor of `ts`. -/
def clean (ns : List Node) (j : Nat) (p : String) (ts : List String) : Bool :=
  !ts.any (tainted p (ns.take j)).contains

/-- The one op outputting `t` (none: no op or several). -/
def producer (ns : List Node) (t : String) : Option Nat :=
  match (List.range ns.length).filter fun k => (ns[k]?).any (·.out == t) with
  | [k] => some k
  | _ => none

/-- Op `n` at `j` sums CLT through input `i`: it is linear there, sums only over output coordinates of the parameter
    of `i`'s one producer, which is linear in that parameter, a draw no op feeding its inputs or `n`'s other operands
    reads, and not `n`'s own. -/
def operandAt (ns : List Node) (j : Nat) (n : Node) (i : Nat) : Bool :=
  n.lin.contains i && n.fsum.getD i false && (n.ins[i]?).any fun t => (producer ns t).any fun k =>
    (ns[k]?).any fun m => match m.param with
      | some p => n.param != some p && m.draw && m.plin && clean ns k p m.ins &&
          clean ns j p ((n.ins.zipIdx.filter (·.2 != i)).map (·.1))
      | none => false

/-- Op `j`'s sums are CLT at init (on graph-ordered ops, `decide`). -/
def cltAt (ns : List Node) (j : Nat) : Bool :=
  match ns[j]? with
  | some n => n.bounded || (match n.param with
      | some p => n.draw && n.psum && clean ns j p n.ins
      | none => false) || (List.range n.ins.length).any (operandAt ns j n)
  | none => false

/-- Each op's decision: none off graph order. -/
def decide (ns : List Node) : List Bool :=
  if ordered ns then (List.range ns.length).map (cltAt ns) else ns.map fun _ => false

end TensorEngine.Core.Coherence
