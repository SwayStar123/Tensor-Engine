/- Schedule instructions. Orders of filters live on batch and step count; the rows, damping and decay read
   monomials after exposure. The linear forms are generated from the claims in claims/schedules.py. -/
import TensorEngine.Core.SignLog
import TensorEngine.Core.StepBound
import TensorEngine.Core.TimeForms
import TensorEngine.Core.TimeUnits

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules

inductive Memory where | fixed | hybrid | slow deriving DecidableEq
inductive Response where | auto | centred | undetermined | critical | below deriving DecidableEq
inductive Regime where | declared | weak | drift | off deriving DecidableEq
inductive Limit where | fixed | declared | fast | slow | hybrid deriving DecidableEq
inductive Moment where | first | second | rms
deriving Repr
inductive Source where | dominance | transform | stated | derived | transform_declared | underived
deriving Repr
inductive Premise where
  | iso | convergence | hybridGeneral | dominance | sameOrders | memory | forgetting | displacement | kept | moving
  | units | ownBatch | customLimit | filterBase
  | clock | representable
  | filter | fixed | declared | slow | hybrid | fast | exponents | degree | centred | gaussian | law | susceptibility
  | monotonicity | sign | norm | response | equivariant | spectral | innovations | mehler | negative | unknown
  | exactOffset | cumulants | noBetas | noInputs | noRanges (axes : List String) | noSums | badSums | openOffset
  | offset (pass : Bool) (lhs : List (Rat × Rat))
  | balance | rms | diffusion | clip | dominant | coscaled | shared | duration (matched : Rat)
  | statedInputs | statedCentred | symmetric | fixedEps | outside | notWeak
  | covarianceBound | noiseResponse
deriving Repr

inductive Reason where
  | unit | zeroDominant | tokenExposure | separateDamping
  | missingRatio | missing (axes : List String) | boundary | crossing | undecided
  | moment (which : Moment) (why : Reason)
  | off | uncertain | beyond | custom | stationary | skew | heterogeneous
  | unavailable (step : Bool) | filter (why : Refusal) | movement | mismatch | ignored
  | gain | cancel (o : Order) | growing (v : Order) | carrier
  | scale (why : Reason) | readout (why : Reason)
  | total (why : Refusal) | squares (why : Refusal) | batchClock
  | underived | law | unbounded | ball | weight (negative : Bool)
  | rank | floor (why : Reason) | split | averaged
  | incomplete | rows | unread | relative | unasserted (effective : Exp)
  | damping (scales : List Exp) | init | trained | coupled | nonlinear | bounded | clipUnknown (why : Reason) | clip (rms : Exp)
deriving Repr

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
  unit : Option Exp  -- included in mean and noise; none when only their ratio is known
  clocks : Clocks
  momentum : Option Filter
  step : Option Filter
  bounds : List (Filter × Filter)  -- (numerator, denominator) of each step bound, on one sequence
  separateDamping : Bool
  secondCorrected : Bool
  zeroEps : Bool
  corrected : Bool
  executable : Bool
  sized : Bool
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
  -- declares an invariant response (degree 0, signed-permutation equivariant) whose response along the force is stated
  invariant : Bool
  -- the readout ball's noise floor under the entry one: none where it has none, some none where it is not given
  floor : Option (Option Exp)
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

def fixedClocks (c : Clocks) := c.second == .zero

def valid (m : Memory) (c : Clocks) : Bool :=
  (c.first == .zero) == (m != .slow) && fixedClocks c == (m == .fixed)

def ofOrder (o : Order) : Exp :=
  Exp.smul (o.batch - o.steps) [("batch", 1)] + Exp.smul o.steps [("tokens", 1)]
def H := Exp.neg (Forms.steps [("tokens", 1)] [("batch", 1)])
def Input.fixed (i : Input) := fixedClocks i.clocks
def Input.gaps (i : Input) := [i.clocks.first, i.clocks.second]
def Input.custom (i : Input) := i.gaps.any fun x => x != .zero && x != .horizon
def Input.declared (i : Input) := i.meanResponse.isSome || i.covariance.isSome
def Input.seen (i : Input) (o : Order) := shiftMono i.exposure (ofOrder o)
def Input.stepNoise (i : Input) := Forms.moment_candidate i.noise i.batch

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
  if s2 ≤ 0 || s3 < 0 then return .badSums
  if rho == 0 || s3 == 0 then return .offset true []
  let corner := axes.map fun a =>
    let q := i.tokens.get a / 2 - i.batch.get a
    let (lo, hi) := (i.ranges.lookup a).getD (1, 1)
    (if q ≤ 0 then lo else hi, q)
  let lhs := [(2 * rho, 1), (s3, 1), (s2, -3/2), (i.constant, -1/2)] ++ corner
  if eps == 0 then return .offset false lhs
  let .ok sign := signLog ((eps, -1) :: lhs) | return .openOffset
  return .offset (sign ≤ 0) lhs

def regime (i : Input) (b : Exp) : Regime :=
  if i.declared then .declared else if i.mean != Forms.moment_candidate i.noise i.tokens then .off
  else if b == i.stepNoise then .weak else .drift

def whenP (b : Bool) (p : Premise) : List Premise := if b then [p] else []

def readsGradient (g : Grade) := g.1 + g.2 != 0

/-- Whether the readout's first-order response to its states' common noise has a nonzero DC gain at the mean state:
    its total grade times phi / A (Euler; claim `sde_fixed_integrated_covariance`). A co-scaled eps breaks the
    homogeneity and a readout across entries of grade 0 responds transversally: neither is decided. -/
def Input.susceptible (i : Input) (g : Grade) : Option Bool :=
  if !(i.damping.isEmpty || i.zeroEps || i.dominant == some true) then none
  else if readsGradient g then some true
  else if i.entrywise then some false else none

/-- Mean-dominated fixed memory, where the covariance law is an equality only under a nonzero noise response. -/
def Input.atMean (i : Input) (b : Exp) (g : Grade) (chi : Option Bool) :=
  i.fixed && regime i b == .drift && i.susceptible g == chi

/-- `ema`: a bias-corrected EMA over an EMA, Adam's step. -/
inductive Bound where
  | none | assumed | ema
deriving DecidableEq

/-- One pair, the EMA in g₁ over the EMA in g₂, of an entrywise step. -/
def Input.emas (i : Input) : Bool :=
  match i.bounds with
  | [(m, d)] => i.entrywise && m.isEma 0 && d.isEma 1
  | _ => false

/-- At most one bound can be discharged. The base pair consists of gaps, not betas. -/
def clockBound (i : Input) : Bound :=
  if !i.sized || i.seen i.clocks.second == [] then .none else
  match i.clocks.base with
  | some (a, b) =>
    -- claim `adam_clock_bound` (d) at kappa = b / a, h0 = a, on the one clock the gaps share
    if !i.positiveEps || i.zeroEps || i.clocks.first != i.clocks.second || !i.clocks.first.le .zero ||
        !(0 < a && a ≤ 1 && 0 < b && b < 1) then .assumed
    else if i.corrected && i.secondCorrected && i.damping == [(0, 1)] && i.emas && (1 - a) ^ 2 < 1 - b then .ema
    else .assumed
  | none => .assumed

def clockPremises (i : Input) : List Premise :=
  let dom := if i.mean == i.stepNoise then Premise.sameOrders else .dominance
  [if i.declared then .convergence else .iso, dom, .memory] ++ whenP i.change .forgetting ++
    whenP (i.delta != []) .displacement ++ whenP (i.gaps.any (fun x => i.seen x != [])) .kept ++
    whenP (i.gaps.any (·.batch != 0)) .ownBatch ++ match clockBound i with
      | .none => []
      | .assumed => [.moving]
      | .ema => [.clock, .representable]

def checkMemory (i : Input) (r : Filter.Report) : Except Reason Unit := do
  for moves in (if r.moves.isEmpty then [some false] else r.moves) do
    let some moves := moves | throw .movement
    if moves == (i.clocks.first == .zero) then throw .mismatch

/-- Dependence on g₁ after adding equal-ratio tails. A denominator alone is not evidence:
    test the numerator of the derivative of the rational function. -/
def varies (x : Gaps) : Bool :=
  let diff : Poly → Poly := fun p => p.filterMap fun ((a, b), q) =>
    if a == 0 then none else some ((a - 1, b), q * a)
  !(((diff x.num).mul x.den).add (x.num.mul (diff x.den)).neg).isEmpty

def follows (c : Clocks) (f : Filter) : Bool :=
  let live := fun x => (c.lead x).toOption.join.any (·.sign.exact)
  (f.heads.any fun h => live h && varies h) || f.tails.any fun (_, r) =>
    let same := f.tails.filter fun (_, s) => ((r.num.mul s.den).add (s.num.mul r.den).neg).isEmpty
    let a := same.foldl (fun x p => x.add p.1) (Gaps.const 0)
    live r && live a && (varies a || varies r)

abbrev Report := Except Reason Filter.Report

/-- All uses of a filter require a certified nonzero sum, even when bias correction divides it out. -/
def inspectFilter (i : Input) (step readSum : Bool) (c : Clocks) : Report := do
  let some f := if step then i.step else i.momentum | throw (.unavailable step)
  let r ← (Filter.report c f).mapError .filter
  if !i.fixed then checkMemory i r
  if readSum then
    let s ← r.total.mapError .total
    if !s.sign.exact then throw (.cancel s.order)
    if !step && c.first != .zero && !follows c f then throw .ignored
  return r

/-- Prefer a reading valid throughout the open box. A zero beta is outside that domain. -/
def report (i : Input) (step needRatio needSign : Bool) : Report × Bool :=
  let generic := inspectFilter i step needRatio {i.clocks with base := none}
  let retry := match generic with
    | .error _ => true
    | .ok r => needRatio && match r.ratio with
      | .error _ => true
      | .ok v => !step && v != .horizon && (!r.carried.isOk || (needSign && r.nonneg.isNone))
  if i.clocks.base.any (fun (a, b) => retry || !(0 < a && a < 1 && 0 < b && b < 1)) then
    (inspectFilter i step needRatio i.clocks, true)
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

/-- Whether the readout's own comparison, A raised by its ball's noise floor against the step noise, lies on the
    entry comparison's side `b`; a window that averages the noise (`v` nonzero) has no such comparison. -/
def floorFault (i : Input) (v : Option Exp) (b : Exp) : Option Reason :=
  match i.floor with
  | none => none
  | some none => some .rank
  | some (some f) =>
    if f == [] then none else if v != some [] then some .averaged else
    match dominant {i.toDemand with mean := i.mean + f} i.stepNoise with
    | .error e => some (.floor e)
    | .ok y => if (y == i.stepNoise) == (b == i.stepNoise) then none else some .split

/-- The routes of a degree-zero readout's susceptibility: monotone on a unit ball, or an invariant response with a
    stated nonzero response along the force (its refuted monotonicity stays stated). -/
def route (i : Input) : Option (List Premise) :=
  match if i.monotone == some true then i.entryBall else none with
  | some entries => some [.monotonicity, if entries then .sign else .norm, .innovations]
  | none =>
    if i.invariant then some (whenP (i.monotone == some false) .monotonicity ++ [.response, .equivariant, .innovations])
    else none

def gate (i : Input) (g : Grade) (v : Option Exp) (nonneg : Option Bool) (proved : Bool) (b : Exp) :
    Answer × List Premise :=
  if i.centred || i.stationary == .centred then
    let ps := whenP (!i.centred) .degree ++ whenP (i.stationary == .centred) .centred
    if proved then (.derived, ps ++ [.gaussian]) else (.declared, ps ++ [.law, .susceptibility])
  else if g.1 == 1 || v.isNone || (i.monotone != some true && !i.invariant) then
    (.refuse .underived, whenP (i.monotone == some false) .monotonicity)
  else if i.gaussian != some true then (.refuse .law, [])
  else if g.1 != 0 || g.2 != 0 then (.refuse .unbounded, [])
  else match route i with
  | none => (.refuse .ball, [.monotonicity])
  | some ps =>
    let ps := ps ++ whenP i.floor.isSome .spectral
    if let some e := floorFault i v b then (.refuse e, ps)
    else if nonneg == some true then (.declared, ps ++ [.mehler])
    else if v != some [] then (.refuse (.weight nonneg.isSome), ps)
    else (.declared, ps ++ [if nonneg.isSome then .negative else .unknown])

def rows (m : Exp) (cov : Option Exp) (delta : Exp) : Result :=
  if cov.all (Forms.fixed_matching m · == H) then
    .ok (Forms.horizon_response H m delta []) else .error .rows

def least (xs : List Exp) : Result :=
  match xs.find? (fun x => xs.all (x.le ·)) with
  | some x => .ok x
  | none => .error (.damping xs)

def trained (i : Input) : Result :=
  if i.zeroInit == some true || i.delta == [] then .ok i.delta
  else if i.zeroInit.isNone then .error .init
  else if i.delta.le [] then .ok []
  else if Exp.le [] i.delta then .ok i.delta else .error .trained

def decay (delta trained lr : Exp) := Forms.decay_displacement H delta trained - lr

def read (f b : Exp) (g : Grade) := Forms.transform_response (Exp.smul g.1 f) (Exp.smul g.2 b)

/-- Size of the step-scale first moment. Its noise is averaged by the executed weights, not a proxy EMA. -/
def firstSize (i : Input) (r : Filter.Report) (k : Exp) : Result := do
  let v ← (ratio r).mapError .scale
  let f ← (dominant i.toDemand (Forms.filtered_noise i.stepNoise (i.seen v))).mapError (.moment .rms)
  return f + k

def refuse (i : Input) (r : Reason) (source : Source) (rests : List Premise) : Output :=
  let err := Except.error r
  { lr := err, gain := err, eps := i.damping.head?.map (fun _ => err), decay := err, decoupled := err
    coupled := i.parameter.map (fun _ => err), update := err, diffusion := err, source, rests }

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
  cov : Option Exp
  rests : List Premise

def Reading.baseline (r : Reading) (i : Input) : Result := do
  if regime i r.b == .off then throw .off
  if i.declared && (i.meanResponse.isNone || r.cov.isNone) then throw .incomplete
  rows r.meanResponse r.cov i.delta

def Reading.limitOf (r : Reading) (i : Input) := limit i r.v r.g.1

def gaussian (i : Input) := i.gaussian.isSome && i.window.isSome && (unused i).isEmpty

def derived (i : Input) (b : Exp) :=
  i.fixed && i.centred && gaussian i && regime i b == .weak

def Reading.check (r : Reading) (i : Input) := gate i r.g r.v r.nonneg (derived i r.b) r.b

def Reading.transmitted (r : Reading) := Exp.smul r.g.1 r.gain

def clipBinds (bounded : Option Bool) (rms : Option Exp) : Bool :=
  bounded == some false && !rms.any (·.le [])

def Input.epsReadsUnit (i : Input) := i.dominant != some true && i.damping.any readsGradient

def Input.missingResponse (i : Input) := i.unit.isNone && !i.declared

def finish (i : Input) (r : Reading) (source : Source) (ps : List Premise) : Output := Id.run do
  if let some e := r.fault then return refuse i e source ps
  let x ← match r.baseline i with
    | .ok x => pure x
    | .error e => return refuse i e source ps
  let weak := regime i r.b == .weak
  if !weak && i.duration.isSome then return refuse i .unread source ps
  if i.relative && !i.delta.le [] then return refuse i .relative source ps
  let effective := x + r.transmitted - i.delta
  let matched := effective.get "tokens"
  let shift := Exp.smul (i.duration.getD matched - matched) i.tokens
  let lr : Result := if i.missingResponse then .error .unit
    else if weak && i.duration.isNone then .error (.unasserted effective)
    else .ok (Forms.horizon_response H r.meanResponse i.delta shift)
  let joint := [Limit.fixed, .fast, .declared].contains (r.limitOf i)
  let firstDamped := i.damping.any (·.1 != 0)
  let damped := if firstDamped then r.size else .ok []
  let scales := damped.map fun f => (i.damping.map (read f r.b)).eraseDups
  let eps := if i.dominant == some true then Except.ok []
    else if i.missingResponse || (i.unit.isNone && i.epsReadsUnit) then .error .unit
    else if firstDamped && i.separateDamping then .error .separateDamping else scales.bind least
  let size := trained i
  let perStep := size.map (Forms.decay_displacement H i.delta)
  let wd := if i.missingResponse then .error Reason.unit else size.bind fun t => lr.map (decay i.delta t)
  let l2 := if i.missingResponse then Except.error Reason.unit else if joint then .error .coupled else
    lr.bind fun _ => size.map fun t => i.mean - i.parameter.getD [] - t - shift
  let update := lr.bind fun l => do
    if i.unit.isNone && readsGradient r.g then throw .unit
    let first := if r.g.1 == 0 then .ok [] else r.size.map (Exp.smul r.g.1)
    first.map fun f => Forms.step_rms l f (Exp.smul r.g.2 r.b)
  let diffusion := lr.bind fun l =>
    if joint then match r.cov with
      | some c => .ok (Forms.step_diffusion l (Exp.smul (1/2) c) [])
      | none => .error .bounded
    else if r.g.1 == 1 then .ok (Forms.step_diffusion l (Exp.smul r.g.2 r.b + i.stepNoise) r.gain)
    else .error Reason.nonlinear
  let epsRms := firstDamped && i.dominant != some true && eps.isOk
  let ps := ps ++ whenP (i.parameter.isSome && !joint && lr.isOk) .balance ++
    whenP (epsRms || (update.isOk && r.g.1 != 0)) .rms ++ whenP diffusion.isOk .diffusion ++
    whenP (i.atMean r.b r.g (some false) && lr.isOk) .covarianceBound ++
    whenP (i.atMean r.b r.g none && lr.isOk) .noiseResponse
  if let .ok l := lr then
    if clipBinds i.boundedClip (update.toOption.map (· - l)) then
      let cause := match update with
        | .error e => Reason.clipUnknown e
        | .ok u => .clip (u - l)
      return refuse i cause source ps
  let ps := ps ++ whenP (i.boundedClip.isSome && lr.isOk) .clip ++
    whenP (!i.damping.isEmpty && eps.isOk) (if i.dominant == some true then .dominant else .coscaled) ++
    whenP (i.dominant != some true && eps.isOk && (scales.toOption.getD []).length > 1) .shared ++
    whenP (weak && lr.isOk) (.duration matched)
  return {
    lr, gain := .ok r.gain, eps := i.damping.head?.map (fun _ => eps)
    decay := wd, decoupled := perStep, coupled := i.parameter.map (fun _ => l2)
    update, diffusion, source := if i.missingResponse then .underived else source, rests := ps }

def movingLimit (i : Input) (r : Reading) (l : Limit) : Premise :=
  if l == .slow then .slow
  else if r.g.1 == 1 && i.secondCorrected && i.damping == [(0, 1)] && i.emas && i.momentum.any (·.isEma 0) &&
      !i.zeroEps && i.dominant == some false &&
      regime i r.b != .drift then .hybrid
  else .hybridGeneral

def withOffset (i : Input) (ps : List Premise) : List Premise :=
  let cert := offset i
  let bound := ps.any fun p => p matches .filterBase
  ps ++ whenP (!bound && (cert matches .offset ..)) .filterBase ++ [cert]

def issue (i : Input) (r : Reading) : Output :=
  let l := r.limitOf i
  let ps := r.rests ++ whenP i.custom .customLimit ++ match l with
    | .fixed => [.fixed]
    | .declared => [.declared]
    | .fast => []
    | _ => whenP (!i.custom) (movingLimit i r l) ++ whenP (gaussian i) .gaussian
  if gated i l then
    let (answer, proof) := r.check i
    let ps := ps ++ whenP r.v.isSome .fast ++ proof
    match answer with
    | .refuse e => refuse i (r.fault.getD e) .underived ps
    | _ =>
      let src := if i.stationary == .centred then Source.stated else
        match answer with | .derived => .derived | _ => .transform_declared
      finish i r src (if i.fixed then withOffset i ps else ps)
  else if i.declared then finish i r .stated (ps ++ [.exponents])
  else finish i r .transform ps

def failure {α : Type} : Except Reason α → Option Reason
  | .error e => some e
  | .ok _ => none

structure Failure where
  why : Reason
  source : Source
  rests : List Premise

/-- Moving clocks require the memory check, even where nothing reads the sum. -/
def needed (i : Input) (step useSum signs : Bool) (src : Source) (ps : List Premise) :
    Except Failure (Option Filter.Report × Bool) := do
  if i.fixed && !useSum then return (none, i.clocks.base.any fun (a, b) => a == 1 || b == 1)
  let (result, bound) := report i step useSum signs
  let r ← result.mapError fun e => Failure.mk (if step then .scale e else .readout e) src ps
  return (if useSum then some r else none, bound)

/-- At the mean state the mean passes the readout filter: its sum is certified as on the weak force. -/
def passes (i : Input) (atMean : Bool) (src : Source) (ps : List Premise) :
    Except Failure (Option Filter.Report × Bool) :=
  if atMean then needed i false true false src ps else pure (none, false)

def prepare (i : Input) : Except Failure Reading := do
  let a := if i.fixed then .ok i.mean else dominant i.toDemand (Forms.moment_candidate i.noise i.tokens)
  let b := dominant i.toDemand i.stepNoise
  let root := b.toOption.getD []
  let mode := regime i root
  let err := (failure a).map (.moment .first) <|> (failure b).map (.moment .second)
  let ps := clockPremises i
  let src := if i.fixed && i.stationary == .undetermined then Source.underived else .dominance
  if i.exposure.get "tokens" != 0 || i.tokens.get "tokens" != 1 then throw ⟨.tokenExposure, src, ps⟩
  if i.gaps.any (fun x => classify x == .batch) then throw ⟨.batchClock, src, ps⟩
  if i.zeroEps && !i.damping.isEmpty && i.dominant == some true then throw ⟨.zeroDominant, src, ps⟩
  -- the user's explicit fixed-memory statements win over every reading-derived refusal below
  let qs := ps ++ whenP (!i.executable) .filter
  if i.fixed && i.stationary == .undetermined then throw ⟨.stationary, src, qs⟩
  if i.fixed && i.stationary == .below then throw ⟨.skew, src, qs⟩
  if i.dominant.isNone then throw ⟨.uncertain, src, ps⟩
  if let some e := err then throw ⟨(if mode == .off then .off else e), src, ps⟩
  if i.uncorrected then
    for x in i.gaps do
      if let .error e := top x .horizon then throw ⟨.filter e, src, ps⟩
    if i.gaps.any (fun x => classify x == .read .beyond .horizon) then throw ⟨.beyond, src, ps⟩
  if i.custom && mode != .weak && !i.declared then throw ⟨.custom, src, ps⟩
  let ps := qs
  let some g := i.grade | throw ⟨.heterogeneous, src, ps⟩
  let weak := mode == .weak
  let sized := g.1 != 0 || (i.dominant != some true && i.damping.any (·.1 != 0))
  let signs := weak && !i.centred && i.stationary != .centred && g.1 != 1 && (i.monotone == some true || i.invariant)
  let (mom, mb) ← needed i false weak signs src ps
  let (step, sb) ← needed i true (weak || sized) false src ps
  let (_, db) ← passes i (i.fixed && mode == .drift) src ps
  let ps := ps ++ whenP (mb || sb || db) .filterBase
  let k ← (step.elim (.ok []) (gain i)).mapError fun e => ⟨.scale e, src, ps⟩
  let size := if sized then step.elim (.ok []) (firstSize i · k) else .ok []
  let measured := mom.mapM ratio
  let v := measured.toOption.join.map i.seen
  let carrier : Except Reason Unit := do
    if let some r := mom then
      if measured.toOption.join.any (· != .horizon) then
        if ← r.carried.mapError .filter then throw .carrier
  let f := (v.elim (if i.fixed then root else a.toOption.getD []) (Forms.filtered_noise root)) + k
  let u := read f root g
  let joint := v.isSome || i.fixed
  let m := if i.declared then i.meanResponse.getD []
    else if joint then Forms.fixed_mean_response i.mean k f u else u
  let bound := i.atMean root g (some false)
  let cov := if i.declared then i.covariance else
    if joint && !bound then some (Forms.fixed_integrated_covariance u root i.stepNoise (v.getD [])) else none
  let fault := (failure measured <|> failure carrier).map .readout
  return { g, b := root, gain := k, v, nonneg := mom.bind (·.nonneg), size, fault, meanResponse := m, cov,
           rests := ps }

/-- A declared response already uses rule units. Only its actual size consumers need the conversion. -/
def readsUnit (i : Input) (g : Grade) (o : Output) :=
  (!i.declared && o.lr.isOk) || (readsGradient g && o.update.isOk) || (i.epsReadsUnit && o.eps.any (·.isOk))

def schedule (i : Input) : Output :=
  match prepare i with
  | .error e => refuse i e.why e.source e.rests
  | .ok r =>
    let o := issue i r
    let tail := if !i.fixed then [] else unused i ++
      whenP (gaussian i && i.centred && !derived i r.b) .notWeak
    let units := whenP (i.unit.any (· != []) && readsUnit i r.g o) .units
    {o with rests := o.rests ++ tail ++ units}

end TensorEngine.Core.Time.Program
