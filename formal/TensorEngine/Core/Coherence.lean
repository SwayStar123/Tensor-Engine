/- The init-coherence decision of a certificate's ops (`Core/CertData.lean` binds their lines,
   `Proofs/Core/Coherence.lean` proves it sound). An op's sums are read CLT at init, its `Assumptions.init_coherent`
   entry empty, where every coordinate it sums over pairs a read tensor's entry with an entry of its parameter, that
   parameter is a sign-symmetric zero-mean draw (`primitives.base.sign_symmetric_draw`), and no op reading the
   parameter is upstream of what the op reads: flipping one summed coordinate's parameter entries is then a symmetry of
   the init law that fixes the read tensors, so the sum's terms are pairwise orthogonal (`provenance`'s parity, the
   independence claims.LINEAR_INIT_FORWARD rests on). Trusted: the op lines' `draw` and `psum` (Python analyses), the
   tensors each op reads (`in`, `reads`). Elsewhere the engine's entry stays decided. Lean core only. -/

namespace TensorEngine.Core.Coherence

/-- What the decision reads of an op: the tensors its rules read, its output, its parameter, whether that parameter
    is a sign-symmetric zero-mean draw and whether every coordinate it sums over has a parameter axis. -/
structure Node where
  ins : List String
  out : String
  param : Option String
  draw : Bool
  psum : Bool

/-- Every tensor op `k` reads is a graph input or the output of an op before it: no op at or after `k` outputs it. -/
def ordered (ns : List Node) : Bool :=
  (List.range ns.length).all fun k => (ns.drop k).all fun m => (ns[k]?).all fun n => !n.ins.contains m.out

/-- The outputs of `ns` that depend on parameter `p`: an op reading `p` or a tensor already found. -/
def tainted (p : String) (ns : List Node) : List String :=
  ns.foldl (fun ts n => if n.param == some p || n.ins.any ts.contains then ts ++ [n.out] else ts) []

/-- Op `j`'s sums are CLT at init (on graph-ordered ops, `decide`). -/
def cltAt (ns : List Node) (j : Nat) : Bool :=
  match ns[j]? with
  | some n => match n.param with
    | some p => n.draw && n.psum && !n.ins.any (tainted p (ns.take j)).contains
    | none => false
  | none => false

/-- Each op's decision: none off graph order. -/
def decide (ns : List Node) : List Bool :=
  if ordered ns then (List.range ns.length).map (cltAt ns) else ns.map fun _ => false

end TensorEngine.Core.Coherence
