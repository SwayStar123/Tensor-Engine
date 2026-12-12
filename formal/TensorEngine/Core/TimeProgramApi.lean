/- time.dominant <demand> <noise> <axis> answers whether orders tie, then the dominance result.
   time.schedule <demand> <noise> <delta> <batch> <tokens> <exposure> <memory> <clock pair> <base gaps?>
     <momentum filter?> <step filter?> <follows> <corrected> <executable> <sized> <adamForm> <positiveEps>
     <uncorrected> <grade?> <damping grades> <dominant?> <stationary> <meanResponse?> <covariance?>
     <centred> <monotone?> <entryBall?> <gaussian?> <window?> <change> <relative> <boundedClip?>
     <duration?> <parameter?> <zeroInit?> <centring> <entrywise> <exposure constant> <rho3 and eps_bias?> <S3 S2?>
   Demand: mean monomial, optional rational ratio, list of (name, low, high). All data sizes and gradient
   monomials already in the parameter's units. Clocks and filters as in TimeFilterApi. Lists start with
   their length, flags are 0/1, ? allows _, grades are pairs of rationals. Answers: steps, rendered clocks,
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
  let ranges ← repeatP (do return (← TimeApi.name, ← pair)) (← nat)
  return ⟨mean, ratio, ranges⟩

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
  let m ← memory
  let c : Clocks := ⟨← TimeFilterApi.clock, ← TimeFilterApi.clock, ← optional pair⟩
  if !valid m c then throw "memory_clocks: clock contradicts memory class"
  return ⟨d, noise, delta, batch, tokens, exposure, c, ← optional TimeFilterApi.filter, ← optional TimeFilterApi.filter,
    ← flag, ← flag, ← flag, ← flag, ← flag, ← flag, ← flag, ← optional pair, ← repeatP pair (← nat),
    ← optional flag, ← stationary, ← optional mono, ← optional mono, ← flag, ← optional flag, ← optional flag,
    ← optional flag, ← optional flag, ← flag, ← flag, ← optional flag, ← optional rat, ← optional mono, ← optional flag,
    ← flag, ← flag, ← rat, ← optional pair, ← optional pair⟩

def reason : Reason → String
  | .missing axes => "missing " ++ " ".intercalate (toString axes.length :: axes.map escape)
  | .moment m e => (match m with | .first => "first " | .second => "second " | .rms => "rms ") ++ reason e
  | .filter e => "filter " ++ TimeFilterApi.refusal e
  | .total e => "total " ++ TimeFilterApi.refusal e
  | .squares e => "squares " ++ TimeFilterApi.refusal e
  | .batchClock => "batchClock"
  | .scale e => "scale " ++ reason e
  | .readout e => "readout " ++ reason e
  | .clipUnknown e => "clipUnknown " ++ reason e
  | .clip u => "clip " ++ showMono u
  | .unasserted x => "unasserted " ++ showMono x
  | .unavailable step => if step then "noStep" else "noMomentum"
  | .weight neg => if neg then "negative" else "unknown"
  | .damping xs => "damping " ++ " ".intercalate (toString xs.length :: xs.map showMono)
  | .missingRatio => "missingRatio"
  | .boundary => "boundary"
  | .crossing => "crossing"
  | .undecided => "undecided"
  | .off => "off"
  | .uncertain => "uncertain"
  | .beyond => "beyond"
  | .custom => "custom"
  | .stationary => "stationary"
  | .skew => "skew"
  | .heterogeneous => "heterogeneous"
  | .movement => "movement"
  | .mismatch => "mismatch"
  | .ignored => "ignored"
  | .gain => "gain"
  | .cancel x => "cancel " ++ TimeFilterApi.showOrder x
  | .growing x => "growing " ++ TimeFilterApi.showOrder x
  | .carrier => "carrier"
  | .underived => "underived"
  | .law => "law"
  | .unbounded => "unbounded"
  | .ball => "ball"
  | .incomplete => "incomplete"
  | .rows => "rows"
  | .unread => "unread"
  | .relative => "relative"
  | .init => "init"
  | .trained => "trained"
  | .coupled => "coupled"
  | .nonlinear => "nonlinear"

def source : Source → String
  | .dominance => "dominance"
  | .transform => "transform"
  | .stated => "stated"
  | .derived => "derived"
  | .transform_declared => "transform_declared"
  | .underived => "underived"

def premise : Premise → String
  | .duration x => "duration " ++ Exp.ratToString x
  | .iso => "iso"
  | .dominance => "dominance"
  | .memory => "memory"
  | .forgetting => "forgetting"
  | .displacement => "displacement"
  | .kept => "kept"
  | .moving => "moving"
  | .clock => "clock"
  | .equal => "equal"
  | .run => "run"
  | .within => "within"
  | .representable => "representable"
  | .filter => "filter"
  | .fixed => "fixed"
  | .declared => "declared"
  | .slow => "slow"
  | .hybrid => "hybrid"
  | .fast => "fast"
  | .exponents => "exponents"
  | .degree => "degree"
  | .centred => "centred"
  | .gaussian => "gaussian"
  | .law => "law"
  | .susceptibility => "susceptibility"
  | .monotonicity => "monotonicity"
  | .sign => "sign"
  | .norm => "norm"
  | .innovations => "innovations"
  | .mehler => "mehler"
  | .negative => "negative"
  | .unknown => "unknown"
  | .ownBatch => "ownBatch"
  | .customLimit => "customLimit"
  | .filterBase => "filterBase"
  | .sameOrders => "sameOrders"
  | .exactOffset => "exactOffset"
  | .cumulants => "cumulants"
  | .noBetas => "noBetas"
  | .noInputs => "noInputs"
  | .noSums => "noSums"
  | .openOffset => "openOffset"
  | .noRanges xs => "noRanges " ++ " ".intercalate (toString xs.length :: xs.map escape)
  | .offset pass lhs =>
    " ".intercalate ([if pass then "passed" else "failed", toString lhs.length] ++
      lhs.flatMap fun (v, p) => [Exp.ratToString v, Exp.ratToString p])
  | .balance => "balance"
  | .rms => "rms"
  | .diffusion => "diffusion"
  | .clip => "clip"
  | .dominant => "dominant"
  | .coscaled => "coscaled"
  | .shared => "shared"
  | .statedInputs => "statedInputs"
  | .statedCentred => "statedCentred"
  | .symmetric => "symmetric"
  | .fixedEps => "fixedEps"
  | .outside => "outside"
  | .noJoint => "noJoint"

def result : Result → String
  | .ok x => "ok " ++ showMono x
  | .error e => reason e

def answer (i : Input) : String :=
  let o := schedule i
  let opt := fun x : Option Result => (x.map result).getD "_"
  " ".intercalate ([showMono (Forms.steps i.tokens i.batch), showMono (i.seen i.clocks.first),
    showMono (i.seen i.clocks.second), source o.source, result o.lr, result o.gain, opt o.eps, result o.decay,
    result o.decoupled, opt o.coupled, result o.update, result o.diffusion] ++ o.rests.map premise)

def run : Parser String := do
  let reply ← match ← token with
    | "time.schedule" => answer <$> input
    | "time.dominant" => do
      let d ← demand
      let noise := Forms.moment_candidate (← mono) (← mono)
      return toString (d.mean == noise) ++ " " ++ result (dominant d noise)
    | _ => throw "unknown schedule op"
  if !(← get).isEmpty then throw "trailing input"
  return reply

end TensorEngine.Core.TimeProgramApi
