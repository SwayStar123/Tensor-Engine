/- Depth tying: a stream update's writes mean zero given the earlier blocks. The update has one stream slot (produced by
   its stream's start or updates) and each other slot, a write, carries a slice fact (`Core/Slices.lean`) of draws
   local to the update's block, read through that slot alone. At depth a whole-draw flip suffices: every
   coordinate selected in the valued term's slice question. `Proofs/Core/DepthFlips.lean` proves that one joint
   involution negates all the write tensors and fixes the stream input and every earlier layer's tensors
   (`decide_involution`), hence `Flips` for their sum (`decide_flips`). Trusted graph data: the scheduled block and
   its inputs, the valued terms and their environments (including fixed buffers and local kernels outside
   TermEval), and the `stream ... own` draws' per-copy sign symmetries with other data fixed.
   Also trusted: the executed residual update returns the stream input plus the multiplier times the sum of write slots.
   With finite second moments, each write entry then has mean zero and is orthogonal to every earlier
   layer's (`FlipsOver`, `Flips`), the hypotheses of `residual_forward`, `residual_depth_bound` and of
   `residual_depth_sums`' orthogonal reading. Soundness: `Proofs/Core/DepthTie.lean`, `DepthTieClaims.lean`.

   The reads (`Own.meanZero`, `Linear.lean`'s `Env.tieDecided`): an update read untied where the core shows its writes
   mean zero; a `depth_how` read in a change channel names its premise (`readings`; the key-to-premise table is
   `tensor_engine/claims/rests.py`'s, generated into `Generated.rests`); `Cert.flipShows` (`Core/CertData.lean`): the
   residual claims' depth premises unneeded at such an untied update. Lean core only. -/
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

/-- `n` updates a stream through one stream slot, and each of its other slots, its writes, flips under its block's
    own draws. -/
def meanZeroAt (ns : List Node) (cs : List Carry) (a : Analysis) (fs : Facts) (n : Node) : Bool :=
  match carryOf cs n with
  | none => false
  | some c => let ws := writes ns c n
    !ws.isEmpty && ws.length + 1 == n.ins.length && ws.all (localFlip a fs c n)

/-- Per op, whether it is a stream update whose writes are mean zero given the earlier blocks. -/
def decide (ns : List Node) (cs : List Carry) : List Bool :=
  let a := analyse ns cs
  let fs := facts ns cs a
  ns.map (meanZeroAt ns cs a fs)

/-! ### Reads -/

/-- A depth reading's key (`claims/rests.py`'s `readings`): the update-built changes summed aligned or as
    asserted, the inherited ones independently. -/
def builtAligned : String := "depth_how built=aligned"
def builtAsserted : String := "depth_how built=asserted"
def propIndependent : String := "depth_how prop=independent"

/-- The depth reading the rule's `depth_how` gives in `env`, by the premise it rests on (none: no premise covers it;
    `Env.tieDecided` then refuses the read). -/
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
