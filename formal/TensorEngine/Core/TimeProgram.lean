/- Schedule instructions. Orders of filters live on batch and step count; the rows, damping and decay read
   monomials after exposure. The linear forms are generated from the claims in claims/schedules.py. -/
import TensorEngine.Core.SignLog
import TensorEngine.Core.TimeFilter
import TensorEngine.Core.TimeForms
import TensorEngine.Core.TimeUnits

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Forms

inductive Memory where | fixed | hybrid | slow deriving DecidableEq
inductive Response where | auto | centred | undetermined | critical | below deriving DecidableEq
inductive Regime where | declared | weak | drift | off deriving DecidableEq
inductive Limit where | fixed | declared | fast | slow | hybrid deriving DecidableEq
inductive Moment where | first | second | rms
inductive Source where | dominance | transform | stated | derived | transform_declared | underived
inductive Premise where
  | iso | dominance | sameOrders | memory | forgetting | displacement | kept | moving
  | ownBatch | customLimit | filterBase
  | clock | equal | run | within | representable
  | filter | fixed | declared | slow | hybrid | fast | exponents | degree | centred | gaussian | law | susceptibility
  | monotonicity | sign | norm | innovations | mehler | negative | unknown
  | exactOffset | cumulants | noBetas | noInputs | noRanges (axes : List String) | noSums | openOffset
  | offset (pass : Bool) (lhs : List (Rat × Rat))
  | balance | rms | diffusion | clip | dominant | coscaled | shared | duration (matched : Rat)
  | statedInputs | statedCentred | symmetric | fixedEps | outside | noJoint

inductive Reason where
  | missingRatio | missing (axes : List String) | boundary | crossing | undecided
  | moment (which : Moment) (why : Reason)
  | off | uncertain | beyond | custom | stationary | skew | heterogeneous
  | unavailable (step : Bool) | filter (why : Refusal) | movement | mismatch | ignored
  | gain | cancel (o : Order) | growing (v : Order) | carrier
  | scale (why : Reason) | readout (why : Reason)
  | total (why : Refusal) | squares (why : Refusal) | batchClock
  | underived | law | unbounded | ball | weight (negative : Bool)
  | incomplete | rows | unread | relative | unasserted (effective : Exp)
  | damping (scales : List Exp) | init | trained | coupled | nonlinear | clipUnknown (why : Reason) | clip (rms : Exp)

abbrev Grade := Rat × Rat
abbrev Result := Except Reason Exp
structure Demand where
  mean : Exp
  ratio : Option Rat
  ranges : List (String × Rat × Rat)

structure Input extends Demand where
  noise : Exp
  delta : Exp
  batch : Exp
  tokens : Exp
  exposure : Exp
  clocks : Clocks
  momentum : Option Filter
  step : Option Filter
  follows : Bool
  corrected : Bool
  executable : Bool
  sized : Bool
  adamForm : Bool
  positiveEps : Bool
  uncorrected : Bool
  grade : Option Grade
  damping : List Grade
  dominant : Option Bool
  stationary : Response
  meanResponse : Option Exp
  covariance : Option Exp
  centred : Bool
  monotone : Option Bool
  entryBall : Option Bool
  gaussian : Option Bool
  window : Option Bool
  change : Bool
  relative : Bool
  boundedClip : Option Bool
  duration : Option Rat
  parameter : Option Exp
  zeroInit : Option Bool
  centring : Bool
  entrywise : Bool
  constant : Rat
  skew : Option (Rat × Rat)
  sums : Option (Rat × Rat)

structure Output where
  lr : Result
  gain : Result
  eps : Option Result
  decay : Result
  decoupled : Result
  coupled : Option Result
  update : Result
  diffusion : Result
  source : Source
  rests : List Premise

def valid (m : Memory) (c : Clocks) : Bool :=
  (c.first == .zero) == (m != .slow) && (c.second == .zero) == (m == .fixed)

def ofOrder (o : Order) : Exp :=
  Exp.smul (o.batch - o.steps) [("batch", 1)] + Exp.smul o.steps [("tokens", 1)]
def H := Exp.sub [("batch", 1)] [("tokens", 1)]
def Input.fixed (i : Input) := i.clocks.second == .zero
def Input.gaps (i : Input) := [i.clocks.first, i.clocks.second]
def Input.custom (i : Input) := i.gaps.any fun x => x != .zero && x != .horizon
def Input.declared (i : Input) := i.meanResponse.isSome || i.covariance.isSome
def Input.seen (i : Input) (o : Order) := shiftMono i.exposure (ofOrder o)
def Input.stepNoise (i : Input) := moment_candidate i.noise i.batch

def dominant (d : Demand) (noise : Exp) : Result := do
  if d.mean == noise then return noise
  let some r := d.ratio | throw .missingRatio
  let powers := d.mean - noise
  let missing := powers.axes.filter fun a => (d.ranges.lookup a).isNone
  if !missing.isEmpty then throw (.missing missing)
  let corners := powers.foldr (fun (a, q) xs =>
    let (lo, hi) := (d.ranges.lookup a).getD (1, 1)
    if lo == hi then xs.map ((lo, q) :: ·) else xs.flatMap fun x => [(lo, q) :: x, (hi, q) :: x]) [[(r, 1)]]
  let signs ← (corners.mapM signLog).mapError fun _ => .undecided
  if signs.contains 0 then throw .boundary
  if signs.contains 1 && signs.contains (-1) then throw .crossing
  return if signs.contains 1 then d.mean else noise

/-- At the corner maximizing sqrt(D)/B, compare the sufficient offset bound exactly. -/
def offset (i : Input) : Premise := Id.run do
  if i.gaussian.isSome && i.centring then return .exactOffset
  if !i.entrywise then return .cumulants
  if i.clocks.base.isNone then return .noBetas
  let some (rho, eps) := i.skew | return .noInputs
  let axes := Exp.sortAxes (i.batch.axes ++ i.tokens.axes)
  let missing := axes.filter fun a => (i.ranges.lookup a).isNone
  if !missing.isEmpty then return .noRanges missing
  let some (s3, s2) := i.sums | return .noSums
  if rho == 0 then return .offset true []
  let corner := axes.map fun a =>
    let q := i.tokens.get a / 2 - i.batch.get a
    let (lo, hi) := (i.ranges.lookup a).getD (1, 1)
    (if q ≤ 0 then lo else hi, q)
  let lhs := [(2 * rho, 1), (s3, 1), (s2, -3/2), (i.constant, -1/2)] ++ corner
  if eps == 0 then return .offset false lhs
  let .ok sign := signLog ((eps, -1) :: lhs) | return .openOffset
  return .offset (sign ≤ 0) lhs

def regime (i : Input) (b : Exp) : Regime :=
  if i.declared then .declared else if i.mean != moment_candidate i.noise i.tokens then .off
  else if b == i.stepNoise then .weak else .drift

private def whenP (b : Bool) (p : Premise) : List Premise := if b then [p] else []

def clockPremises (i : Input) : List Premise :=
  let x := i.seen i.clocks.first
  let y := i.seen i.clocks.second
  let dom := if i.mean == i.stepNoise then Premise.sameOrders else .dominance
  let base : List Premise := [.iso, dom, .memory] ++ whenP i.change .forgetting ++
    whenP (i.delta != []) .displacement ++ whenP (x != [] || y != []) .kept ++
    whenP (i.gaps.any (·.batch != 0)) .ownBatch
  if !i.sized || y == [] then base else
  base ++ match i.clocks.base with
  | some (a, b) =>
    if !i.positiveEps || !i.adamForm || x != y || !(0 < a && a ≤ 1 && 0 < b && b ≤ 1) then [.moving]
    else if a > b then [.clock, .representable]
    else if a == b then [.equal, .representable]
    else if x == H && b ≤ 1/2 then [.run, .within, .representable] else [.moving]
  | none => [.moving]

def checkMemory (i : Input) (r : Filter.Report) : Except Reason Unit := do
  for moves in (if r.moves.isEmpty then [some false] else r.moves) do
    let some moves := moves | throw .movement
    if moves == (i.clocks.first == .zero) then throw .mismatch

abbrev Report := Except Reason Filter.Report

/-- All uses of a filter require a certified nonzero sum, even when bias correction divides it out. -/
def inspectFilter (i : Input) (step : Bool) (c : Clocks) : Report := do
  let some f := if step then i.step else i.momentum | throw (.unavailable step)
  let r ← (Filter.report c f).mapError .filter
  if !i.fixed then checkMemory i r
  let s ← r.total.mapError .total
  if !s.sign.exact then throw (.cancel s.order)
  return r

/-- Prefer a reading valid throughout the open box. A zero beta is outside that domain. -/
def report (i : Input) (step needRatio needSign : Bool) : Report × Bool :=
  let generic := inspectFilter i step {i.clocks with base := none}
  let retry := match generic with
    | .error _ => true
    | .ok r => needRatio && match r.ratio with
      | .error _ => true
      | .ok v => !step && v != .horizon && (!r.carried.isOk || (needSign && r.nonneg.isNone))
  if i.clocks.base.any (fun (a, b) => retry || !(0 < a && a < 1 && 0 < b && b < 1)) then
    (inspectFilter i step i.clocks, true)
  else (generic, false)

def gain (i : Input) (r : Filter.Report) : Result := do
  if i.corrected then return []
  let s ← r.total.mapError .total
  if s.sign != .pos then throw .gain
  return i.seen s.order

def ratio (r : Filter.Report) : Except Reason Order := do
  let v ← r.ratio.mapError .squares
  if !v.le .zero then throw (.growing v)
  return v

def limit (i : Input) (v : Option Exp) (p : Rat) : Limit :=
  if i.fixed then .fixed else if i.declared then .declared
  else if v.any (· != H) && !(p == 1 && i.clocks.first == .zero) then .fast
  else if i.clocks.first != .zero then .slow else .hybrid

def gated (i : Input) (l : Limit) := l == .fast || (l == .fixed && !i.declared)

def unused (i : Input) : List Premise :=
  if i.window.isNone || i.gaussian.isNone then []
  else if i.declared then [.statedInputs]
  else if i.fixed && i.stationary == .centred then [.statedCentred]
  else if i.gaussian == some false then [.symmetric]
  else if i.dominant == some true then [.fixedEps]
  else whenP (i.window == some false) .outside

inductive Answer where
  | derived | declared | refuse (why : Reason)

def gate (i : Input) (g : Grade) (v : Option Exp) (nonneg : Option Bool) (proved : Bool) :
    Answer × List Premise :=
  if i.centred || i.stationary == .centred then
    let ps := whenP (!i.centred) .degree ++ whenP (i.stationary == .centred) .centred
    if proved then (.derived, ps ++ [.gaussian]) else (.declared, ps ++ [.law, .susceptibility])
  else if g.1 == 1 || v.isNone || i.monotone != some true then
    (.refuse .underived, whenP (i.monotone == some false) .monotonicity)
  else if i.gaussian != some true then (.refuse .law, [])
  else if g.1 != 0 || g.2 != 0 then (.refuse .unbounded, [])
  else match i.entryBall with
  | none => (.refuse .ball, [.monotonicity])
  | some entries =>
    let ps : List Premise := [.monotonicity, if entries then .sign else .norm, .innovations]
    if nonneg == some true then (.declared, ps ++ [.mehler])
    else if v != some [] then (.refuse (.weight nonneg.isSome), ps)
    else (.declared, ps ++ [if nonneg.isSome then .negative else .unknown])

def rows (m : Exp) (cov : Option Exp) (delta : Exp) : Result :=
  if cov.all (fixed_matching m · == H) then
    .ok (horizon_response H m delta []) else .error .rows

def least (xs : List Exp) : Result :=
  match xs.find? (fun x => xs.all (x.le ·)) with
  | some x => .ok x
  | none => .error (.damping xs)

def trained (i : Input) : Result :=
  if i.zeroInit == some true || i.delta == [] then .ok i.delta
  else if i.zeroInit.isNone then .error .init
  else if i.delta.le [] then .ok []
  else if Exp.le [] i.delta then .ok i.delta else .error .trained

def decay (delta trained lr : Exp) := decay_displacement H delta trained - lr

def read (f b : Exp) (g : Grade) := transform_response (Exp.smul g.1 f) (Exp.smul g.2 b)

/-- Size of the step-scale first moment. Its noise is averaged by the executed weights, not a proxy EMA. -/
def firstSize (i : Input) (r : Filter.Report) (k : Exp) : Result := do
  let v ← (ratio r).mapError .scale
  let f ← (dominant i.toDemand (filtered_noise i.stepNoise (i.seen v))).mapError (.moment .rms)
  return f + k

def output (i : Input) (lr gain eps wd perStep l2 update diffusion : Result) (src : Source) (ps : List Premise) :
    Output :=
  ⟨lr, gain, i.damping.head?.map (fun _ => eps), wd, perStep, i.parameter.map (fun _ => l2), update, diffusion, src, ps⟩

def refuse (i : Input) (r : Reason) (source : Source) (ps : List Premise) : Output :=
  let e := Except.error r
  output i e e e e e e e e source ps

/-- The gate and row instructions share one reading of the filter and of the two states. -/
structure Reading where
  g : Grade
  b : Exp
  gain : Exp
  v : Option Exp
  nonneg : Option Bool
  size : Result
  fault : Option Reason
  meanResponse : Exp
  baseline : Result
  cov : Option Exp
  rests : List Premise

def Reading.limitOf (r : Reading) (i : Input) := limit i r.v r.g.1

def gaussian (i : Input) := i.gaussian.isSome && i.window.isSome && (unused i).isEmpty

def Reading.check (r : Reading) (i : Input) :=
  gate i r.g r.v r.nonneg (i.fixed && gaussian i && regime i r.b == .weak)

def finish (i : Input) (r : Reading) (source : Source) (ps : List Premise) : Output := Id.run do
  if let some e := r.fault then return refuse i e source ps
  let x ← match r.baseline with
    | .ok x => pure x
    | .error e => return refuse i e source ps
  let weak := regime i r.b == .weak
  if !weak && i.duration.isSome then return refuse i .unread source ps
  if i.relative && !i.delta.le [] then return refuse i .relative source ps
  let effective := x + r.gain - i.delta
  let matched := effective.get "tokens"
  let shift := Exp.smul (i.duration.getD matched - matched) i.tokens
  let lr : Result := if weak && i.duration.isNone then .error (.unasserted effective)
    else .ok (horizon_response H r.meanResponse i.delta shift)
  let joint := [Limit.fixed, .fast, .declared].contains (r.limitOf i)
  let damped := if i.damping.any (·.1 != 0) then r.size else .ok []
  let scales := damped.map fun f => (i.damping.map (read f r.b)).eraseDups
  let eps := if i.dominant == some true then Except.ok [] else scales.bind least
  let size := trained i
  let perStep := size.map (decay_displacement H i.delta)
  let wd := size.bind fun t => lr.map (decay i.delta t)
  let l2 := if joint then Except.error Reason.coupled else
    lr.bind fun _ => size.map fun t => i.mean - i.parameter.getD [] - t - shift
  let update := lr.bind fun l =>
    let first := if r.g.1 == 0 then .ok [] else r.size.map (Exp.smul r.g.1)
    first.map fun f => step_rms l f (Exp.smul r.g.2 r.b)
  let diffusion := lr.bind fun l =>
    if joint then .ok (step_diffusion l (Exp.smul (1/2) (r.cov.getD [])) [])
    else if r.g.1 == 1 then .ok (step_diffusion l (Exp.smul r.g.2 r.b + i.stepNoise) r.gain)
    else .error Reason.nonlinear
  let ps := ps ++ whenP (i.parameter.isSome && !joint && lr.isOk) .balance ++
    whenP (update.isOk && r.g.1 != 0) .rms ++ whenP diffusion.isOk .diffusion
  if i.boundedClip == some false then
    if let .ok l := lr then
      match update with
      | .error e => return refuse i (.clipUnknown e) source ps
      | .ok u => if !(u - l).le [] then return refuse i (.clip (u - l)) source ps
  let ps := ps ++ whenP (i.boundedClip.isSome && lr.isOk) .clip ++
    whenP (!i.damping.isEmpty && eps.isOk) (if i.dominant == some true then .dominant else .coscaled) ++
    whenP (i.dominant != some true && eps.isOk && (scales.toOption.getD []).length > 1) .shared ++
    whenP (weak && lr.isOk) (.duration matched)
  return output i lr (.ok r.gain) eps wd perStep l2 update diffusion source ps

def issue (i : Input) (r : Reading) : Output :=
  let l := r.limitOf i
  let ps := r.rests ++ whenP i.custom .customLimit ++ match l with
    | .fixed => [.fixed]
    | .declared => [.declared]
    | .fast => []
    | _ => whenP (!i.custom) (if l == .slow then .slow else .hybrid) ++ whenP (gaussian i) .gaussian
  if gated i l then
    let (answer, proof) := r.check i
    let ps := ps ++ whenP r.v.isSome .fast ++ proof
    match answer with
    | .refuse e => refuse i (r.fault.getD e) .underived ps
    | _ =>
      let src := if i.stationary == .centred then Source.stated else
        match answer with | .derived => .derived | _ => .transform_declared
      finish i r src (if i.fixed then ps ++ [offset i] else ps)
  else if i.declared then finish i r .stated (ps ++ [.exponents])
  else finish i r .transform ps

def failure {α : Type} : Except Reason α → Option Reason
  | .error e => some e
  | .ok _ => none

def prepare (i : Input) : Except (Reason × Source × List Premise) Reading := do
  let a := if i.fixed then .ok i.mean else dominant i.toDemand (moment_candidate i.noise i.tokens)
  let b := dominant i.toDemand i.stepNoise
  let root := b.toOption.getD []
  let mode := regime i root
  let err := (failure a).map (.moment .first) <|> (failure b).map (.moment .second)
  let ps := clockPremises i
  let src := if i.fixed && i.stationary == .undetermined then Source.underived else .dominance
  if i.gaps.any (fun x => classify x == .batch) then throw (.batchClock, src, ps)
  if i.dominant.isNone then throw (.uncertain, src, ps)
  if let some e := err then throw ((if mode == .off then .off else e), src, ps)
  if i.uncorrected then
    for x in i.gaps do
      if let .error e := top x .horizon then throw (.filter e, src, ps)
    if i.gaps.any (fun x => classify x == .read .beyond .horizon) then throw (.beyond, src, ps)
  if i.custom && mode != .weak && !i.declared then throw (.custom, src, ps)
  let ps := ps ++ whenP (!i.executable) .filter
  if i.fixed && i.stationary == .undetermined then throw (.stationary, src, ps)
  if i.fixed && i.stationary == .below then throw (.skew, src, ps)
  let some g := i.grade | throw (.heterogeneous, src, ps)
  let weak := mode == .weak
  let sized := g.1 != 0 || i.damping.any (·.1 != 0)
  let signs := weak && !i.centred && i.stationary != .centred && g.1 != 1 && i.monotone == some true
  let (mr, mb) := report i false weak signs
  let (sr, sb) := report i true sized false
  let mom ← mr.mapError fun e => (.readout e, src, ps)
  let step ← sr.mapError fun e => (.scale e, src, ps)
  let ps := ps ++ whenP (mb || sb) .filterBase
  let k ← (if sized then gain i step else .ok []).mapError fun e => (.scale e, src, ps)
  let size := if sized then firstSize i step k else .ok []
  let measured : Except Reason (Option Order) := do
    if !weak then return none
    if i.clocks.first != .zero && !i.follows then throw .ignored
    return some (← ratio mom)
  let v := measured.toOption.join.map i.seen
  let carrier : Except Reason Unit := do
    if measured.toOption.join.any (· != .horizon) then
      if ← mom.carried.mapError .filter then throw .carrier
  let f := (v.elim (if i.fixed then root else a.toOption.getD []) (filtered_noise root)) + k
  let u := read f root g
  let joint := v.isSome || i.fixed
  let m := if i.declared then i.meanResponse.getD [] else if joint then fixed_mean_response i.mean k f u else u
  let cov := if i.declared then i.covariance else
    if joint then some (fixed_integrated_covariance u (v.getD [])) else none
  let fault := (failure measured <|> failure carrier).map .readout
  let baseline : Result := do
    if mode == .off then throw .off
    if i.declared && (i.meanResponse.isNone || cov.isNone) then throw .incomplete
    rows m cov i.delta
  return ⟨g, root, k, v, mom.nonneg, size, fault, m, baseline, cov, ps⟩

def schedule (i : Input) : Output :=
  match prepare i with
  | .error (e, src, ps) => refuse i e src ps
  | .ok r =>
    let o := issue i r
    let tail := if !i.fixed then [] else unused i ++
      whenP (!i.declared && gaussian i && i.centred && regime i r.b != .weak) .noJoint
    {o with rests := o.rests ++ tail}

end TensorEngine.Core.Time.Program
