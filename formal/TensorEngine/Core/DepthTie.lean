/- Depth tying: a stream update's writes mean zero given the earlier blocks. Each write (an input slot not of its
   stream) carries a slice fact (`Core/Slices.lean`) of draws local to the update's block, read through that slot
   alone: flipping a layer's copy of those draws negates its write and fixes its stream input and every earlier
   block's tensors, so a write has mean zero and is orthogonal to every earlier block's (`Proofs/Orthogonal.lean`'s
   `Negates`), the hypotheses of `residual_forward` and of `residual_depth_sums`' orthogonal reading. Trusted, beyond
   `Slices`: an update's stream input is its slot produced by its stream's chain (the bound `stream` field), and the
   blocks' local draws are fresh per layer (the `stream` lines). Soundness: `Proofs/Core/DepthTie.lean`.

   The reads (`Own.meanZero`, `Linear.lean`'s `Env.tieDecided`): an update read untied where the core shows its writes
   mean zero; a change channel's depth reading names its premise (`readings`, generated into `Generated.rests` from
   `tensor_engine/claims/rests.py`). Lean core only. -/
import TensorEngine.Core.Linear
import TensorEngine.Core.Slices

namespace TensorEngine.Core.DepthTie

open Dependence Slices TensorEngine.Rules

/-- The carry of the stream `n` updates (not starts). -/
def carryOf (cs : List Carry) (n : Node) : Option Carry :=
  n.stream.bind fun s => if n.out == s then none else cs.find? (·.start == s)

/-- `n`'s input slots not produced by its stream's start or updates. -/
def writes (ns : List Node) (c : Carry) (n : Node) : List Nat :=
  (List.range n.ins.length).filter fun i => !(n.ins[i]?).any fun t => ns.any fun m => m.out == t && m.stream == some c.start

/-- Slot `i` of `n` carries a slice fact of draws local to `c`'s block, read through that slot alone. -/
def localFlip (a : Analysis) (fs : Facts) (c : Carry) (n : Node) (i : Nat) : Bool :=
  (n.ins[i]?).any fun t => (fs.at t).any fun (_, ps, _) => !ps.isEmpty && ps.all c.own.contains && through a n i ps

/-- `n` updates a stream, and each of its writes, of which there is one or more, flips under its block's own draws. -/
def meanZeroAt (ns : List Node) (cs : List Carry) (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  match carryOf cs n with
  | none => false
  | some c => let ws := writes ns c n
    !ws.isEmpty && ws.all (localFlip a fs c n)

/-- Per op, whether it is a stream update whose writes are mean zero given the earlier blocks. -/
def decide (ns : List Node) (cs : List Carry) : List Bool :=
  let a := analyse ns cs
  let fs := facts ns cs a
  ns.map (meanZeroAt ns cs a fs)

/-! ### Reads -/

/-- A depth reading's key (`claims/rests.py`'s `DEPTH_READINGS`): the update-built changes summed aligned or as
    asserted, the inherited ones independently. -/
def builtAligned : String := "depth_how built=aligned"
def builtAsserted : String := "depth_how built=asserted"
def propIndependent : String := "depth_how prop=independent"

/-- The depth reading the rule's `depth_how` gives in `env`, by the premise it rests on (none: no premise covers it). -/
def reading (env : Env) : Option String :=
  let how := opDepthCoherencePolicy env.op env.ctx.assumptions env.ctx.channel
  if builtChannels.contains env.ctx.channel then some (if how == "aligned" then builtAligned else builtAsserted)
  else if env.ctx.channel == "prop" && how == "independent" then some propIndependent
  else none

def readsHow : Str → Bool
  | .var .depthHow => true
  | _ => false

def _root_.TensorEngine.Rules.Cond.readsHow : Cond → Bool
  | .strIn s _ => DepthTie.readsHow s
  | .not c => c.readsHow
  | .and a b | .or a b => a.readsHow || b.readsHow
  | _ => false

/-- A node that reads `depth_how` itself. -/
def nodeReadsHow : Expr → Bool
  | .times _ s | .effectiveCount _ s | .sumGains _ s | .case s _ | .updateGains _ _ s _ _ _ => readsHow s
  | .ite c _ _ => c.readsHow
  | _ => false

/-- The depth readings the rule expressions `runs` read. -/
def readings (runs : List (Env × Expr)) : List String :=
  runs.filterMap fun (env, e) => if e.has nodeReadsHow then reading env else none

end TensorEngine.Core.DepthTie
