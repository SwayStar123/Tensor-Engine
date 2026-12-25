/- time.dominant <demand> <noise> <axis> answers whether orders tie, then the dominance result.
   time.clip <bounded?> <rms?> checks whether a cap may bind.
   time.schedule <demand> <noise> <delta> <batch> <tokens> <exposure> <unit?> <memory> <clock pair> <base gaps?>
     <momentum filter?> <step filter?> <step bounds: count, then (numerator, denominator) filters>
     <separateDamping> <secondCorrected> <zeroEps>
     <corrected> <executable> <sized> <positiveEps>
     <uncorrected> <grade?> <damping grades> <dominant?> <stationary> <meanResponse?> <covariance?>
     <centred> <monotone?> <invariant> <floor: _, 0 (not given) or 1 and a monomial> <entryBall?> <gaussian?>
     <window?> <change> <relative> <boundedClip?>
     <duration?> <parameter?> <zeroInit?> <centring> <entrywise> <exposure constant> <rho3 and eps_bias?> <S3 S2?>
   Demand: mean monomial, optional rational ratio, list of (name, low, high). All data sizes and gradient
   monomials already shifted. The unit is included in A and sigma where known. Clocks and filters as in TimeFilterApi.
   Lists start with their length, flags are 0/1, ? allows _, grades are pairs of rationals. Answers: steps and clocks,
   response source, results for lr, gain, eps, wd, per-step decay, coupled L2, RMS and diffusion, then premises
   in order. A result is 'ok' and a monomial, the refusal with its data, or _ for absent eps or L2. -/
import TensorEngine.Core.TimeApi
import TensorEngine.Core.TimeProgram

namespace TensorEngine.Core.TimeProgramApi

open TensorEngine.Rules Protocol ScaleCodec Time Time.Program
open TimeApi (optional)

def pair : Parser (Rat × Rat) := do return (← rat, ← rat)

def demand : Parser Demand := do
  let mean ← mono
  let ratio ← optional rat
  let ranges ← repeatP (do return (← ScaleCodec.name, ← pair)) (← nat)
  return { mean, ratio, ranges }

def memory : Parser Memory := do
  match ← token with
  | "fixed" => return .fixed
  | "hybrid" => return .hybrid
  | "slow" => return .slow
  | _ => throw "unknown memory"

def stationary : Parser Response := do
  match ← token with
  | "_" | "above_sqrt_duration" => return .auto
  | "centred" => return .centred
  | "undetermined" => return .undetermined
  | "sqrt_duration" => return .critical
  | "below_sqrt_duration" => return .below
  | _ => throw "unknown stationary response"

def input : Parser Input := do
  let d ← demand
  let noise ← mono
  let delta ← mono
  let batch ← mono
  let tokens ← mono
  let exposure ← mono
  let unit ← optional mono
  let m ← memory
  let clocks : Clocks := { first := ← TimeFilterApi.clock, second := ← TimeFilterApi.clock, base := ← optional pair }
  if !valid m clocks then throw "memory_clocks: clock contradicts memory class"
  return {
    toDemand := d, noise, delta, batch, tokens, exposure, unit, clocks
    momentum := ← optional TimeFilterApi.filter, step := ← optional TimeFilterApi.filter
    bounds := ← repeatP (do return (← TimeFilterApi.filter, ← TimeFilterApi.filter)) (← nat)
    separateDamping := ← flag, secondCorrected := ← flag, zeroEps := ← flag
    corrected := ← flag, executable := ← flag, sized := ← flag
    positiveEps := ← flag, uncorrected := ← flag
    grade := ← optional pair, damping := ← repeatP pair (← nat), dominant := ← optional flag
    stationary := ← stationary, meanResponse := ← optional mono, covariance := ← optional mono
    centred := ← flag, monotone := ← optional flag, invariant := ← flag
    floor := ← optional (do if ← flag then some <$> mono else pure none)
    entryBall := ← optional flag
    gaussian := ← optional flag, window := ← optional flag, change := ← flag
    relative := ← flag, boundedClip := ← optional flag, duration := ← optional rat
    parameter := ← optional mono, zeroInit := ← optional flag, centring := ← flag, entrywise := ← flag
    constant := ← rat, skew := ← optional pair, sums := ← optional pair }

/-- The derived representation of a nullary constructor is its qualified name. -/
def tag {α : Type} [Repr α] (x : α) : String := (reprStr x).splitOn "." |>.getLast?.getD ""

def reason : Reason → String
  | .missing axes => "missing " ++ " ".intercalate (toString axes.length :: axes.map escape)
  | .moment m e => tag m ++ " " ++ reason e
  | .floor e => "floor " ++ reason e
  | .filter e => "filter " ++ TimeFilterApi.refusal e
  | .total e => "total " ++ TimeFilterApi.refusal e
  | .squares e => "squares " ++ TimeFilterApi.refusal e
  | .scale e => "scale " ++ reason e
  | .readout e => "readout " ++ reason e
  | .clipUnknown e => "clipUnknown " ++ reason e
  | .clip u => "clip " ++ showMono u
  | .unasserted x => "unasserted " ++ showMono x
  | .unavailable step => if step then "noStep" else "noMomentum"
  | .weight neg => if neg then "negative" else "unknown"
  | .damping xs => "damping " ++ " ".intercalate (toString xs.length :: xs.map showMono)
  | .cancel x => "cancel " ++ TimeFilterApi.showOrder x
  | .growing x => "growing " ++ TimeFilterApi.showOrder x
  | e => tag e

def premise : Premise → String
  | .duration x => "duration " ++ Exp.ratToString x
  | .noRanges xs => "noRanges " ++ " ".intercalate (toString xs.length :: xs.map escape)
  | .offset pass lhs =>
    " ".intercalate ([if pass then "passed" else "failed", toString lhs.length] ++
      lhs.flatMap fun (v, p) => [Exp.ratToString v, Exp.ratToString p])
  | p => tag p

def result : Result → String
  | .ok x => "ok " ++ showMono x
  | .error e => reason e

def answer (i : Input) : String :=
  let o := schedule i
  let opt := fun x : Option Result => (x.map result).getD "_"
  " ".intercalate ([showMono (Forms.steps i.tokens i.batch), showMono (i.seen i.clocks.first),
    showMono (i.seen i.clocks.second), tag o.source, result o.lr, result o.gain, opt o.eps, result o.decay,
    result o.decoupled, opt o.coupled, result o.update, result o.diffusion] ++ o.rests.map premise)

def run : Parser String := do
  let reply ← match ← token with
    | "time.schedule" => answer <$> input
    | "time.clip" => do return toString (clipBinds (← optional flag) (← optional mono))
    | "time.dominant" => do
      let d ← demand
      let noise := Forms.moment_candidate (← mono) (← mono)
      return toString (d.mean == noise) ++ " " ++ result (dominant d noise)
    | _ => throw "unknown schedule op"
  if !(← get).isEmpty then throw "trailing input"
  return reply

end TensorEngine.Core.TimeProgramApi
