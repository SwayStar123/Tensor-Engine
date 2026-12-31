/- The step coefficients of a certificate (`coef` lines: each parameter's gradient, lr, eps and weight decay exponents
   as the engine renders them in the multiplier-free gauge), re-derived at `x*` and reported certified or uncertified
   with the first rejection (`docs/research/derivation_certificates.md`, "Step coefficients").

   Backward: every op's backward rule is replayed at the forward scales (`scales`, with the premises they rest on) and its parameter's values at
   `x*`, its output gradient a stand-in axis, so each term is that gradient times a gain; the tensors' gradients are the
   least values meeting those rows and the loss seeds (`MaxPlus.solve`, `Proofs/Core/MaxPlus.lean`), a stream's ops
   sharing one. A parameter's gradient is its uses' largest. Step: lr, eps and weight decay are read off their claims
   on the parameter's step reading (`Rules/Step.lean`); an eps the engine sizes at another reading than the stored
   gradient (`size_eps`) at the smaller of its gradients at both gradient scales, the second replayed with `gs`
   flipped (the other lines, the trained evaluation's, trusted to hold there).

   A coefficient is certified (`coefVerdict`) where its rows give the stated value, every reading is attained with its
   premises stated, every listed LP variable is settled (an exact minimum is cleared first: `Cert.offMinima`; a
   lookup-led sum's `F` is re-checked against its replayed scale: `ledFault`), its step claims are credited exact, its
   backward rows' from above, its tight rows' witness claims (`BackRow.lowerBy`) from below, and a tie rests on its
   noncancellation premise.

   Proved: the gate (`gradRows_fans`) and that the lines do not depend on the minima's coordinates
   (`Proofs/Core/StepCoef.lean`); that sizes realizing the rows within their credited bounds, attained and passing
   where tight, have the swept orders (`sweep_order`, `upTo_fan`, `atLeast_step`, `Proofs/Core/MaxPlusOrder.lean`).
   Not proved: `rowRun`'s checks, and that a credited claim's bound holds of its row's size. Trusted beside the
   checker's (`Core/Cert.lean`): the rows are the generated rules' (the engine's refinements of them are not rebuilt:
   where one moves a value the coefficient is uncertified), the `sx` readings' damping and flags are the transforms'
   (`readingOf` checks the entry against `xf`), the seeds the objectives'. lr and the update-radius weight decay are
   generated from `calculus.STEP_RULES` (`Rules/Step.lean` says what is not); the `sx` reading's eps is its damped
   claim times its power.
   Lean core only. -/
import TensorEngine.Core.AdamCredit
import TensorEngine.Core.Cert
import TensorEngine.Core.MaxPlus
import TensorEngine.Core.Pins

namespace TensorEngine.Core.Cert

open TensorEngine.Rules

/-- The formal gradient degree. A colon cannot occur in a monomial key (Protocol.parseMono);
    gain also rejects a colliding axis header even on a constant-only solve. -/
def gradAxis : String := ":g"

/-- A coefficient the checker does not rebuild: a limitation, never a refutation (an open family). -/
def unbuilt (why : String) : Rejection := ⟨"not implemented", why⟩

/-- `q` along the certificate's axis. -/
def Cert.along (c : Cert) (q : Rat) : Exp := Exp.normalize [(c.axis, q)]

/-- The variable of `kind` that `owner` owns, at `x*`. -/
def Cert.varAt (c : Cert) (kind owner : String) : Option Exp :=
  (varOf c kind owner).map fun i => c.along (c.lp.at i)

/-- Tensor `t`'s forward scale at `x*`: an op output's attained scale (`scales`), a graph input's 1. -/
def scaleAt (c : Cert) (ss : Scales) (t : String) : Checked Exp :=
  if !produced c t then pure Exp.one else match ss.lookup t with
    | some (.ok q) => pure (c.along q)
    | some (.error e) => throw (e.prefixed s!"the forward scale of {t}: ")
    | none => throw (unbuilt s!"no forward scale of {t}")

/-- `t`'s exponent along the axis where it is the output gradient to the power `k` times a gain along it. -/
def Cert.gain (c : Cert) (k : Rat) (t : Exp) : Option Rat :=
  if c.axis != gradAxis && t.get gradAxis == k && t.axes.all (fun a => a == gradAxis || a == c.axis) then
    some (t.get c.axis)
  else none

/-- Return the singleton exponents at a unit training mean and at absence, holding training inputs fixed,
    if the table hides that mean at init and the first exponent is greater on this axis. Otherwise return none. -/
def trainingMeanGap (axis : String) (env : Env) (e : Expr) : Option (Exp × Exp) :=
  let a := env.ctx.assumptions
  let absent := { env with ctx.assumptions.broadcastMeans := [(env.op.outputName, none, false)] }
  if a.gradientScale == "training" then
    match (broadcastMeanOf env.op a).run' {}, (broadcastMeanOf env.op { a with gradientScale := "init" }).run' {},
        (eval env e).run' {}, (eval absent e).run' {} with
    | .ok (some []), .ok none, .ok [x], .ok [y] =>
      if y.get axis < x.get axis then some (x, y) else none
    | _, _, _, _ => none
  else none

/-- A rule expression's terms in `env`, the claims they read and the premises they rest on: every branch fixed by a
    bound field or a fact the core decides, every claim's premises stated (`restsOn`) and every reading attained
    (`witnesses`, whose lower claims bound the terms from below). No term: nothing read. -/
def rowRun (c : Cert) (j : Nat) (g : GOp) (own : Own) (pass : Pass) (direction : String) (slot : Option Nat)
    (env : Env) (e : Expr) : Checked (List Exp × List String × List Source × List String) := do
  let result ← (((e.specialize env own []).run ([], [])).run.run' {}).mapError .other
  let (taken, chosen, branches) ← result.mapError (Rejection.mk "symbolic branch")
  if !taken.linear [] then
    throw (Rejection.mk "symbolic branch" s!"the {direction} rule of {env.op.kind} compares an unknown")
  let ts ← ((eval env taken).run' {}).mapError .other
  if let some item := (chosen ++ taken.decided env own false).find? fun item => !c.acceptsDecided (label item) then
    let why := s!"the {direction} rule of {env.op.kind} reads {item}, decided by the engine: no core fact checker"
    if Var.decided env own .broadcastMean == some item then
      if let some (x, y) := trainingMeanGap c.axis env e then
        throw (Rejection.mk (label item)
          (why ++ ". The table resolves to a unit mean at training and absence at init. " ++
           s!"Evaluating at fixed training inputs on {c.axis}: unit mean {x.get c.axis} > absent {y.get c.axis}; " ++
           "no single value holds across all admissible mean tables (trainingMeanGap_sound)."))
    throw (Rejection.mk (label item) why)
  let some used := (usedExpr env [] taken).all | throw (.other s!"{g.out}: cannot resolve a gain helper's claims")
  let claims := (branchClaims branches ++ used).eraseDups
  let bands ← Spectral.checkedReading c j pass claims
  let read := Spectral.tokenReading c j pass bands
  let rests := gradientRests c j pass direction env bands read
  if let some why := unstated c j rests then throw why
  let rests := rests ++ (← termMomentRests c env.op.kind direction claims)
  if ts.isEmpty then return ([], read, rests.map fun (claim, premise) => { premise, claim := some claim }, [])
  let some ps := witnesses c { g, channel := env.ctx.channel } direction [taken] claims slot
    | throw (Rejection.mk "unattained" s!"a {direction} reading of {g.out} is not shown attained")
  let sources := (ps.premises.map fun premise => ({ premise } : Source)) ++
    rests.map fun (claim, premise) => ({ premise, claim := some claim } : Source)
  -- the witnesses' claims and those the table lists no row of, reread as the terms' claims are (`Spectral.reading`)
  let unlisted := claims.filter fun claim => (claimRows g direction claim).isEmpty
  let lowerBy := Spectral.tokenReading c j pass (Spectral.reading c j pass (ps.lowerBy ++ unlisted).eraseDups)
  pure (ts, read, sources.eraseDups.map fun s => { s with site := some (j, pass) }, lowerBy)

/-- Op `j`'s rule environment at `x*`: its inputs at their forward scales, its parameter and factor at their variables'
    values, its output gradient the stand-in axis. -/
def backEnv (c : Cert) (ss : Scales) (j : Nat) (g : GOp) : Checked (Env × Own) := do
  let (_, f, own) ← fieldsOf c 0 ⟨j, "backward", [("channel", "shared")]⟩
  -- both sides are read: a CLT reading over blocks or an above-only average bounds from above only
  let own := { own with coherent := own.coherent && !c.coreUpperOnly j,
                        fixedAverage := own.fixedAverage.filter (· == true) }
  let op ← (Protocol.opInfo f).mapError .other
  let ctx ← (Protocol.context f).mapError .other
  let xs ← (g.ins.take op.inputSizes.length).mapM (scaleAt c ss)
  let p := g.param.map fun n =>
    ({ sigma := c.varAt "sigma" n, mu := c.varAt "mu" n,
       grown := (c.varAt "grown" n).orElse fun _ => c.varAt "mu" n } : ParamScales)
  let factor ← match g.factor with
    | none => pure none
    | some (some e) => pure (some e)
    | some none => match c.varAt "alpha" g.out with
      | some e => pure (some e)
      | none => throw (.other s!"no multiplier variable of {g.out}")
  let a := c.withRanks (c.withStructures ctx.assumptions)
  pure ({ op, xs, g := some [(gradAxis, 1)], p, ctx := { assumptions := a, factor } }, own)

/-- A rebuilt row: the gains its terms carry, the claims they read and the premises they rest on. -/
structure BackRow where
  gains : List Rat
  claims : List (String × String)   -- claim, output of the op that read it
  premises : List Source
  lowerBy : List (String × String) := []   -- claims bounding its terms from below (`Witness.lowerBy`), as `claims`
  inputs : List Exp := []    -- forward arguments of a sent row

/-- The row op `j` sends input `i`: its backward rule's terms there, each its output gradient times a gain. -/
def backRow (c : Cert) (ss : Scales) (j : Nat) (g : GOp) (i : Nat) : Checked BackRow := do
  if g.csum then throw (unbuilt s!"{g.out} sends its inputs' gradients through a bounded copy sum")
  let (env, own) ← backEnv c ss j g
  let some rs := Gen.backwardRules env.op.kind | throw (unbuilt s!"no backward rule for {env.op.kind}")
  let (env, e) ← match rs.backward with
    | .each e => pure ({ env with item := some i }, e)
    | .inputs es => match es[i]? with
      | some e => pure (env, e)
      | none => throw (unbuilt s!"no backward rule for input {i} of {g.out}")
  let (ts, claims, premises, lowerBy) ← rowRun c j g own .backward "backward" (some i) env e
  let some gains := ts.mapM (c.gain 1)
    | throw (unbuilt s!"a backward term of {g.out} is not its output gradient times a gain along {c.axis}")
  pure { gains, claims := claims.map (·, g.out), premises, lowerBy := lowerBy.map (·, g.out), inputs := env.xs }

/-- The row op `j` sends its parameter: its `param_activation` terms, each a gain on its output gradient. -/
def useRow (c : Cert) (ss : Scales) (j : Nat) (g : GOp) : Checked BackRow := do
  if g.osum then throw (unbuilt s!"{g.out} sends its parameter's gradient through a bounded copy sum")
  let (env, own) ← backEnv c ss j g
  let some e := (Gen.paramActivationRules env.op.kind).bind (·.paramActivation)
    | throw (unbuilt s!"no parameter rule for {env.op.kind}")
  let env := { env with g := none, p := none, ctx := { env.ctx with factor := some (env.ctx.factor.getD Exp.one) } }
  let (ts, claims, premises, lowerBy) ← rowRun c j g own .change "param_activation" Option.none env e
  let some gains := ts.mapM (c.gain 0)
    | throw (unbuilt s!"a parameter term of {g.out} is not a gain along {c.axis}")
  pure { gains, claims := claims.map (·, g.out), premises, lowerBy := lowerBy.map (·, g.out) }

/-- A gradient edge of the graph: from an op's output to an input it sends a gradient (its rebuilt row), or between
    two ops of one stream, which share the stream's gradient (no row: gain 0 both ways). -/
structure Sent where
  src : String
  dst : String
  row : Checked BackRow
  port : Option (Nat × Nat)  -- sending op and slot; none on a stream edge

/-- Each lead contributes its table variables unconditionally (none) when read from
    both sides, otherwise only where its output is needed. Materialize once per sweep. -/
def leadReads (table : List Lead) : List (Option String × List Nat) :=
  table.map fun l => (if l.active then none else l.out, l.vars)

/-- The backward pass: the tensors (op outputs, then graph inputs), every gradient edge, and the least gradients
    meeting the rebuilt rows and the loss seeds (`MaxPlus.solve`; none: they do not settle). -/
structure Swept where
  names : List String
  sent : List Sent
  values : Option MaxPlus.Values
  fault : Option Rejection
  covers : Overlap.ByName (List Source → Bool)
  leadSupport : List Nat
  leadPremises : List Source
  leadReads : List (Option String × List Nat)

/-- The ops of each stream in turn, each sharing its gradient with the next and the last with the first. -/
def streamEdges (c : Cert) : List Sent :=
  ((c.ops.filterMap (·.stream)).eraseDups).flatMap fun s =>
    let outs := (c.ops.filter (·.stream == some s)).map (·.out)
    (outs.zip (outs.rotateLeft 1)).filterMap fun (a, b) =>
      if a == b then none else some ⟨a, b, .ok { gains := [0], claims := [], premises := [] }, none⟩

/-- A tensor a block's op reads from outside the block and its stream: read once per block, its gradient sums over the
    depth, which the rows do not rebuild. -/
def repeatedRead (c : Cert) : Option String :=
  c.streams.findSome? fun carry => c.ops.findSome? fun g =>
    if !carry.block.contains g.out then none else
      g.ins.find? fun t => produced c t && !carry.block.contains t && t != carry.start && t != carry.output &&
        (streamOf c t).isNone

/-- The rebuilt rows of `sent` as max-plus edges over `names`: one per gain, none for a row not rebuilt. -/
def edgesOf (names : List String) (sent : List Sent) : List MaxPlus.Edge :=
  sent.flatMap fun s => match s.row with
    | .ok row => row.gains.map fun gain => ⟨names.idxOf s.src, names.idxOf s.dst, gain⟩
    | .error _ => []

/-- Each tensor's seed: a loss input's stated one. -/
def seedsOf (c : Cert) (names : List String) : MaxPlus.Values :=
  names.map fun t => (c.ops.find? (·.out == t)).bind fun g =>
    if g.loss && !g.ignored then g.seed.map (·.get c.axis) else none

/-- Conservative variable support at `x*` for `outs`: the parameter and multiplier variables of the ops and of every
    op their inputs descend from (`backEnv`), those in these ops' forward terms and exact forms (`scales`), less the
    forward scales (read at `scales`) and the exact minima (cleared: `Cert.offMinima`), plus the lookups' scales a
    lookup-led average reads at `x*` (`Cert.ledVars`), including every active lead in the shared sweep. -/
def readVars (c : Cert) (rs : List Replay) (ex : List (String × Exact)) (outs : List String)
    (reads : List (Option String × List Nat)) : List Nat :=
  let needed := c.needed outs
  let neededIndex := nameIndex (needed.map (·, ()))
  let needs := fun t => (neededIndex t).isSome
  let owners := needed ++ (c.ops.filter (needs ·.out)).filterMap (·.param)
  let forms := c.ops.zipIdx.flatMap fun (g, j) => if !needs g.out then [] else
    (((forwardTerms c rs j g true).toOption.getD []).flatMap fun p => p.1.form ++ p.2.form) ++
      match ex.lookup g.out with
      | some (.ok (some (fs, _))) => (fs.filterMap (termRow c.axis · [])).flatMap (·.form)
      | _ => []
  let led := reads.flatMap fun (out, vs) => if out.all needs then vs else []
  let byOwner := nameIndex (owners.map (·, ()))
  let byForm := nameIndex (forms.map (·.1, ()))
  let index := nameIndex (led.map (·, ()))
  (List.range c.vars.size).filter fun i => (c.vars[i]?).any fun (kind, owner) => !c.minimum i &&
    ((free kind && (byOwner owner).isSome) || (kind != "F" && (byForm i).isSome) || (index i).isSome)

/-- Union in variable order, without a linear search for each variable. -/
def readUnion (c : Cert) (a b : List Nat) : List Nat :=
  let index := nameIndex ((a ++ b).map (·, ()))
  (List.range c.vars.size).filter fun i => (index i).isSome

def sweep (c : Cert) (ss : Scales) (rs := replays c) (ex := exacts c) : Swept :=
  let names := (c.ops.map (·.out)) ++ ((c.ops.flatMap (·.ins)).filter (!produced c ·)).eraseDups
  let sent := (c.ops.zipIdx.flatMap fun (g, j) =>
      if g.ignored then [] else (List.range g.ins.length).filterMap fun i =>
        if g.sends.getD i false then (g.ins[i]?).map fun t => ⟨g.out, t, backRow c ss j g i, some (j,i)⟩ else none) ++
    streamEdges c
  let table := c.leadTable
  let roots := ledSums table
  let reads := leadReads table
  let rests := if roots.isEmpty then [] else (scalePremises c rs ex roots).map fun premise => ({ premise } : Source)
  ⟨names, sent, MaxPlus.solve (edgesOf names sent) (seedsOf c names), leadFailure c rs table ss, momentChecks c,
    readVars c rs ex roots reads, rests, reads.filter (·.1.isSome)⟩

/-- The tensors whose gradient reaches `ts`: those sending along a chain of edges into one of them. -/
def Swept.above (w : Swept) (ts : List String) : List String :=
  (List.range w.names.length).foldl (init := ts.eraseDups) fun found _ =>
    (found ++ (w.sent.filter (found.contains ·.dst)).map (·.src)).eraseDups

/-- A re-derived coefficient: its value, the claims its backward rows (`rows`) and step rules (`claims`) read, their
    premises, conservative LP variable support at `x*` and the outputs of the ops whose rows it reads. -/
structure Derived where
  value : Rat
  rows : List (String × String) := []
  claims : List String := []
  premises : List Source := []
  vars : List Nat := []
  ops : List String := []
  -- the claims read from below: the tight contributions' witnesses (`BackRow.lowerBy`)
  lower : List (String × String) := []
  -- the engine may size it at a reading not rebuilt (a step of its run): a stated value off it is open, not refuted
  runRead : Bool := false

/-- The smaller of two re-derived gradients, resting on both. -/
def Derived.least (a b : Derived) : Derived :=
  { value := min a.value b.value, rows := (a.rows ++ b.rows).eraseDups, claims := (a.claims ++ b.claims).eraseDups,
    premises := (a.premises ++ b.premises).eraseDups, vars := (a.vars ++ b.vars).eraseDups,
    ops := (a.ops ++ b.ops).eraseDups, lower := (a.lower ++ b.lower).eraseDups }

/-- Parameter `p`'s live uses, with their op indices. -/
def Cert.usesOf (c : Cert) (p : String) : List (GOp × Nat) :=
  c.ops.zipIdx.filter fun (g, _) => g.param == some p && g.live && !g.ignored

/-- A sent edge's rebuilt row. -/
def Sent.checked (s : Sent) : Checked BackRow := s.row.mapError (·.prefixed s!"the backward row of {s.src} to {s.dst}: ")

/-- Use `(g, j)`'s parameter row and its output's gradient at `values`. -/
def paramRow (c : Cert) (ss : Scales) (w : Swept) (values : MaxPlus.Values) : GOp × Nat → Checked (BackRow × Option Rat)
  | (g, j) => do
    let row ← (useRow c ss j g).mapError (·.prefixed s!"the parameter row of {g.out}: ")
    pure (row, values.at (w.names.idxOf g.out))

/-- The parameter's gradient value: the largest over its uses' rows of output value plus gain. -/
def useValue (own : List (BackRow × Option Rat)) : Option Rat :=
  (own.flatMap fun (row, v) => (v.map fun v => row.gains.map (v + ·)).getD []).foldl (fun m v => MaxPlus.omax m (some v)) none

/-- The edges sending a gradient into one of `ts`. -/
def Swept.into (w : Swept) (ts : List String) : List Sent := w.sent.filter (ts.contains ·.dst)

/-- A row's largest gain (none: no term). -/
def BackRow.top (r : BackRow) : Option Rat := r.gains.foldl (fun m q => MaxPlus.omax m (some q)) none

/-- What a row sends from a gradient of value `v`: `v` plus its largest gain. -/
def BackRow.sends (r : BackRow) (v : Option Rat) : Option Rat := v.bind fun b => r.top.map (b + ·)

/-- A gradient of value `a` summing `parts` (each a row and its source's value) and seed `seed`: the rows sending it `a`
    (tight), and whether one row or seed only is at `a`, so strictly above the rest (`passes_dominant`). Rows, not
    terms: a row's witnesses attain its terms in the op's whole output, so its own terms cannot cancel. -/
def tight (parts : List (BackRow × Option Rat)) (seed : Option Rat) (a : Rat) : List BackRow × Bool :=
  let rows := (parts.filter fun (r, v) => r.sends v == some a).map (·.1)
  (rows, rows.length + (if seed == some a then 1 else 0) ≤ 1)

/-- A tie (no strictly dominant row) at a gradient read at `outs` rests on noncancellation premise `premise`, stated
    for each of `outs` (`Cert.premised`; a premise the derivation states without an op holds at every op). -/
def tieFault (c : Cert) (premise what : String) (outs : List String) (single : Bool) : Option Rejection :=
  if single || outs.all (c.premised · premise) || c.accepts "noncancellation" then none else
    some ⟨"noncancellation", s!"{what} sums contributions at its order, none strictly above the rest: {premise} not stated"⟩

/-- Each tensor of `ts` with a value at `values`: its tight rows among `rows` (each sent row with its row) and whether it
    has one tight part only (`tight`). -/
def fanIns (c : Cert) (w : Swept) (values : MaxPlus.Values) (ts : List String) (rows : List (Sent × BackRow)) :
    List (String × List BackRow × Bool) :=
  let valueAt := fun t => values.at (w.names.idxOf t)
  ts.filterMap fun t => (valueAt t).map fun a =>
    (t, tight (rows.filterMap fun (s, r) => if s.dst == t then some (r, valueAt s.src) else none)
      ((seedsOf c w.names).at (w.names.idxOf t)) a)

/-- Parameter `p`'s gradient exponent: the largest over its uses of the use's row on its output's gradient. The value is
    read from both sides: every row from above, each tight contribution's witnesses from below (`Derived.lower`), at every
    tensor above `p`'s uses and at `p`, where a tie rests on its noncancellation premise (`gradRows_fans`; what that
    gives the sizes: `Proofs/Core/MaxPlusOrder.lean`). -/
def gradRows (c : Cert) (rs : List Replay) (ss : Scales) (w : Swept) (p : String) : Checked Derived := do
  if let some t := repeatedRead c then
    throw (unbuilt s!"{t} is read once per block: its gradient's depth sum is not rebuilt")
  if let some g := c.ops.find? fun g => g.loss && !g.ignored && g.seed.isNone then
    throw (unbuilt s!"the loss input {g.out} states no seed")
  let some values := w.values | throw (unbuilt "the backward rows do not settle")
  let outs := (c.usesOf p).map (·.1.out)
  let above := w.above outs
  if w.sent.any fun s => above.contains s.dst && !above.contains s.src then
    throw (unbuilt s!"the tensors whose gradient reaches {p} are not closed under the backward edges")
  let sent := w.into above
  let rows ← sent.mapM Sent.checked
  let own ← (c.usesOf p).mapM (paramRow c ss w values)
  let some value := useValue own | throw (unbuilt s!"no gradient reaches {p}")
  let read := rows ++ own.map (·.1)
  let sources := read.flatMap (·.premises)
  if !w.covers p sources then
    throw ⟨"unstated premise", s!"{Generated.sumTermMoments} not stated for every live use of {p}"⟩
  let fans := fanIns c w values above (sent.zip rows)
  let consumer := Generated.consumerSumNoncancellation
  if let some why := fans.findSome? fun (t, _, single) =>
      tieFault c consumer s!"the gradient of {t}" [t] single then throw why
  let useSum := Generated.useSumNoncancellation
  let (useRows, single) := tight own none value
  if let some why := tieFault c useSum s!"the gradient of {p}" outs single then throw why
  let ties := (if fans.all (·.2.2) then [] else [consumer]) ++ if single then [] else [useSum]
  let ex := exacts c
  let scaled := (scalePremises c rs ex above).map fun premise => ({ premise } : Source)
  pure { value, rows := (read.flatMap (·.claims)).eraseDups,
         lower := ((fans.flatMap (·.2.1) ++ useRows).flatMap (·.lowerBy)).eraseDups,
         premises := (sources ++ scaled ++ ties.map fun premise => ({ premise } : Source)).eraseDups ++ w.leadPremises,
         vars := readUnion c (readVars c rs ex above w.leadReads) w.leadSupport, ops := above }

/-- `gradRows` with the cached lead gate. Requires `w` from the sweep at this same certificate and scales. -/
def gradOf (c : Cert) (rs : List Replay) (ss : Scales) (w : Swept) (p : String) : Checked Derived := do
  let d ← gradRows c rs ss w p
  if let some why := w.fault then throw why
  pure d

/-- The (claim, premise) pairs step claims `claims` rest on at parameter `p`'s uses, each stated for the use or for
    `p`'s step (`stepStated`: its rendered rule's, which no exponent row reads) and not decided there by the engine. -/
def stepRests (c : Cert) (p : String) (claims : List String) : Checked (List Source) :=
  (c.ops.zipIdx.filter (·.1.param == some p)).flatMapM fun (g, j) => do
    let rests := restsOn c j .change claims
    if let some (claim, premise) := rests.find? fun (_, premise) =>
        !(c.statedFor g.out premise || c.stepStated.contains (premise, p)) || c.decidedHere g.out premise then
      throw ⟨"unstated premise", s!"{claim} rests on {premise}, not stated undecided for {p}'s step"⟩
    pure (rests.map fun (claim, premise) => ({ premise, claim := some claim, site := some (j, .change) } : Source))

/-- A step rule `rule` of the stored gradient, read on `claims` at parameter `p` over `base`: evaluated on the stand-in
    gradient first, so one that does not read the gradient (a scale-invariant step) rests on no backward row. -/
def stepRule (c : Cert) (p : String) (claims : List String) (rule : Exp → Except String Exp)
    (grad : Checked Derived) (base : Derived) : Checked Derived := do
  let probe ← (rule [(gradAxis, 1)]).mapError unbuilt
  let (e, g) ← if probe.get gradAxis == 0 then pure (probe, ({ value := 0 } : Derived)) else do
    let g ← grad
    pure (← (rule (c.along g.value)).mapError unbuilt, g)
  let some value := c.gain 0 e | throw (unbuilt s!"a step rule of {p} is not along {c.axis}")
  let uses := (c.ops.filter (·.param == some p)).map (·.out)
  pure { value, rows := (base.rows ++ g.rows).eraseDups, lower := (base.lower ++ g.lower).eraseDups,
         claims := (claims ++ base.claims).eraseDups,
         premises := ((← stepRests c p claims) ++ base.premises ++ g.premises).eraseDups,
         vars := (base.vars ++ g.vars).eraseDups, ops := (uses ++ base.ops ++ g.ops).eraseDups }

/-- The power of the stored gradient a step of transform descriptor `d` reads (`Structure.Desc`): a plain step is
    linear in it, an entrywise normalised one scale-invariant; none: a descriptor the step rules do not rebuild. -/
def entryPower : Structure.Desc → Option Rat
  | .plain => some 1
  | .elementwise => some 0
  | _ => none

/-- Parameter `p`'s step reading, one the rules rebuild, cross-checked against its transform descriptor (`xf`): the
    entry claim reads the stored gradient at the descriptor's power. Its damping and flags are trusted as stated. -/
def readingOf (c : Cert) (p : String) : Checked Rules.Step.Reading := do
  let some r := c.sxs.lookup p | throw (unbuilt s!"no step reading of {p}")
  if r.relative then throw (unbuilt s!"{p}'s step is per unit of its weight's scale, which the rules do not rebuild")
  let desc := (c.ops.filter (·.param == some p)).findSome? fun g => c.xfOf (Protocol.str g.fields "pname" "_")
  let some power := desc.bind entryPower | throw (unbuilt s!"{p}'s transform descriptor is not one the step rules rebuild")
  let probe ← (Rules.Step.entry r [(gradAxis, 1)]).mapError unbuilt
  if probe.get gradAxis != power then
    throw ⟨"step reading", s!"{p}'s step reading enters at gradient power {probe.get gradAxis}, its transform at {power}"⟩
  pure r

/-- The claims step rule `e` reads (`usedExpr`). -/
def stepClaims (e : Expr) : Checked (List String) := do
  let some used := (usedExpr (Rules.Step.env []) [] e).all | throw (unbuilt "a step rule's claims do not resolve")
  pure used

/-- Parameter `p`'s lr exponent (`Step.lr`) at its update's value. -/
def lrOf (c : Cert) (grad : Checked Derived) (p : String) : Checked Derived := do
  let r ← readingOf c p
  if r.peak then throw (unbuilt s!"{p}'s step is sized at its run's peak gradient, which the rows do not rebuild")
  let some i := varOf c "mu" p | throw (unbuilt s!"no update variable of {p}")
  stepRule c p (r.entry :: (← stepClaims StepRules.lr)) (Rules.Step.lr r (c.along (c.lp.at i))) grad
    { value := 0, vars := [i] }

/-- `c` with its gradients read at its other gradient scale (`gs`): init for training, training for init. -/
def Cert.otherScale (c : Cert) : Cert :=
  let gs := if Protocol.str c.assume "gs" "training" == "training" then "init" else "training"
  { c with assume := c.assume.filter (·.1 != "gs") ++ [("gs", gs)] }

/-- The first loss input whose law is not proved to have a nonzero gradient at every readout (`Netsor.provedLoss`): its
    seed, which the rows read as attained, may vanish at init. -/
def unprovedSeed (c : Cert) : Option String :=
  (c.ops.find? fun g => g.loss && !g.ignored && !Netsor.provedLoss (Protocol.str g.fields "lossLaw" "-")
    ((Protocol.str g.fields "lossDim" "0").toNat?.getD 0)).map (·.out)

/-- `c`'s backward pass at its other gradient scale (`Cert.otherScale`): its replays, forward scales and sweep there. -/
structure Rescaled where
  cert : Cert
  rs : List Replay
  ss : Scales
  w : Swept

def Cert.rescaled (c : Cert) : Rescaled :=
  let o := c.otherScale
  let rs := replays o
  let ex := exacts o
  let ss := scales o rs ex
  ⟨o, rs, ss, sweep o ss rs ex⟩

/-- Parameter `p`'s gradient in `o`, `c` at its other gradient scale (`Cert.rescaled`). At init, every loss input's
    law must be proved to keep its seed. -/
def otherGrad (c : Cert) (o : Rescaled) (p : String) : Checked Derived := do
  if Protocol.str o.cert.assume "gs" == "init" then
    if let some t := unprovedSeed c then
      throw (unbuilt s!"the loss input {t}'s law is not proved to keep its seed at init")
  (gradOf o.cert o.rs o.ss o.w p).mapError (·.prefixed "at the other gradient scale: ")

/-- Parameter `p`'s eps exponent (`Step.eps`) at its gradient; where the engine sizes it at another reading than the
    stored gradient (`epsSized`: its run's smallest, `size_eps`), at the smaller of it and its gradient at the other
    scale (`other`), the two readings rebuilt here. -/
def epsOf (c : Cert) (grad : Checked Derived) (other : Unit → Checked Derived) (p : String) : Checked Derived := do
  let r ← readingOf c p
  let some (claim, _) := r.eps | throw ⟨"step reading", s!"{p}'s step reading is undamped, the certificate states an eps"⟩
  let sized := if r.epsSized then (do pure ((← grad).least (← other ()))) else grad
  let d ← stepRule c p [claim] (fun g => do
    match ← Rules.Step.eps r g with
    | some e => pure e
    | none => throw "undamped") sized { value := 0 }
  pure { d with runRead := r.epsSized }

/-- Parameter `p`'s weight-decay exponent (`Step.weightDecay`) at its lr. -/
def wdOf (c : Cert) (grad : Checked Derived) (p : String) : Checked Derived := do
  let lr ← lrOf c grad p
  stepRule c p (← stepClaims StepRules.weightDecay) (fun _ => Rules.Step.weightDecay (c.along lr.value)) grad lr

/-- Coefficient `kind` of parameter `p`, re-derived. -/
def derive (c : Cert) (rs : List Replay) (ss : Scales) (w : Swept) (o : Thunk Rescaled) (kind p : String) :
    Checked Derived :=
  let grad := gradOf c rs ss w p
  match kind with
  | "grad" => grad
  | "lr" => lrOf c grad p
  | "eps" => epsOf c grad (fun _ => otherGrad c o.get p) p
  | "wd" => wdOf c grad p
  | _ => throw (unbuilt s!"no rule for coefficient {kind}")

/-- `c` with `x*` cleared at every exact minimum: the point the step coefficients are re-derived at, so they do not
    depend on the minima's coordinates (`stepLines_minima`). On well-scoped non-minimum forward forms, the
    lines agree with re-derivation at `x*` itself (`stepLines_uncleared`). -/
def Cert.offMinima (c : Cert) : Cert :=
  { c with lp := { c.lp with point := (List.range c.vars.size).map fun i => if c.minimum i then 0 else c.lp.at i } }

/-- Shared indices of the actual max-plus solution and input edges.
    Stream edges have no port. A missing or failed row cannot supply a label. -/
structure SweepIndex where
  dy : String → Option (Option Rat)
  edges : Nat × Nat → Option Sent

def Swept.index (w : Swept) : SweepIndex :=
  ⟨(AdamCompile.materialized (w.names.zip (w.values.getD []))).val,
   (AdamCompile.materialized (w.sent.filterMap fun s => s.port.map (·,s))).val⟩

def SweepIndex.read (ix : SweepIndex) (j : Nat) (out : String) (b : Bool) : Option String := do
  let s ← ix.edges (j,b.toNat)
  guard (s.src == out)
  let r ← s.row.toOption
  AdamCredit.reading out (ix.dy out) r.inputs r.gains r.claims

def SweepIndex.pair (ix : SweepIndex) : AdamCredit.Pullbacks := fun j out => do
  return (← ix.read j out false, ← ix.read j out true)

def Cert.primary (c : Cert) : Rescaled :=
  let rs := replays c
  let ex := exacts c
  let ss := scales c rs ex
  ⟨c, rs, ss, sweep c ss rs ex⟩

/-- Conservative on single-scale reads too: require both sweeps before
    coalescing any reads. Build each index at most once, only on demand. -/
def orderReads (c : Cert) (w : Swept) (o : Thunk Rescaled) : List (String × String) :=
  let first := Thunk.mk fun _ => w.index
  let other := Thunk.mk fun _ => o.get.w.index
  AdamCredit.orders c SweepIndex.pair first other

/-- Soundness requires the same sweeps as derive: sharedOrders carries
    those equalities; both start from this cleared solve. -/
def Cert.orderEvidence (c : Cert) : List (String × String) :=
  let c := c.offMinima
  orderReads c c.primary.w (Thunk.mk fun _ => c.rescaled)

/-- Use data as the thunk result: a function-valued thunk can be
    eta-expanded by the native compiler and rebuilt on every query. -/
def orderIndex (xs : List (String × String)) : Option (String × String → Option Unit) :=
  if xs.isEmpty then none else some (AdamCompile.materialized (xs.map (·, ()))).val

/-- The named read is the key, not a string selecting an order theorem.
    A cache is valid only for the exact cleared solve. -/
abbrev OrderCache (c : Cert) :=
  {t : Thunk (Option (String × String → Option Unit)) // t.get = orderIndex c.orderEvidence}

def Cert.orderCache (c : Cert) : OrderCache c :=
  ⟨Thunk.mk fun _ => orderIndex c.orderEvidence, rfl⟩

theorem Cert.clear_twice (c : Cert) : c.offMinima.offMinima = c.offMinima := by
  simp only [Cert.offMinima]
  congr 2
  refine List.map_congr_left fun i hi => ?_
  have hi := List.mem_range.mp hi
  simp [Cert.minimum, Solver.Certificate.at, List.getD_eq_getElem?_getD, hi]
  exact fun h hn => (hn h).elim

/-- In the report use the very same sweep and other-scale thunk as derive. -/
def Cert.sharedOrders (c : Cert) (w : Swept) (o : Thunk Rescaled)
    (hc : c.offMinima = c) (hw : w = c.primary.w) (ho : o.get = c.rescaled) : OrderCache c :=
  ⟨Thunk.mk fun _ => orderIndex (orderReads c w o), by
    have h : o = Thunk.mk (fun _ => c.rescaled) := Thunk.ext ho
    simp only [Cert.orderEvidence, hc, hw, Thunk.get, h]⟩

/-- The first claim of `d` not credited for its ops on its premises (`creditFault`): a step claim exact, a backward
    row's from above at its reading op, a tight one's witnesses (`Derived.lower`) from below. A backward product row can
    instead use the two-sided trained order proof. -/
def Derived.uncredited (c : Cert) (d : Derived) (cache := c.orderCache) : Option Rejection :=
  let premises := d.premises.map (·.premise)
  let rows := d.rows.map fun (name, out) => (name, Generated.Side.upper, [out])
  let lower := d.lower.map fun (name, out) => (name, Generated.Side.lower, [out])
  (rows ++ lower ++ d.claims.map (·, Generated.Side.exact, d.ops)).findSome? fun (name, side, ops) =>
    if claimless name || c.accepts s!"credit {name}" then none
    else if side != .exact && ops.any (fun out => (cache.val.get.bind (· (name,out))).isSome) then none
    else (creditFault c side ops premises name).map fun why =>
      ⟨s!"credit {name}", s!"{name}: {why}"⟩

/-- A coefficient stated at `stated` is certified (`none`) where its rows re-derive that value, every listed
    variable is settled (`settled`, else `refusal`), every claim is credited and the point passed its recipe.
    No verdict certifies an unstated value. -/
def coefVerdict (c : Cert) (settled : List Nat) (refusal : Nat → Rejection) (fault : Option Rejection)
    (stated : Option Rat) (r : Checked Derived) (cache := c.orderCache) : Option Rejection :=
  if stated.isNone then some ⟨"unstated coefficient", "the engine states no one scale for it"⟩ else match r with
  | .error e => some e
  | .ok d =>
    if some d.value != stated then
      -- more readings only lower a minimum: a size below the rebuilt readings' may read one not rebuilt, one above not
      some (if d.runRead && stated.getD 0 < d.value then
        unbuilt s!"its rebuilt readings give {d.value}, the engine's size {stated.getD 0} reads one below them"
      else ⟨"step value", s!"its rows give {d.value}, the certificate states {stated.getD 0}"⟩)
    else match d.vars.find? (!settled.contains ·) with
      | some i => some ((refusal i).prefixed s!"reads variable {i}: ")
      | none => (d.uncredited c cache).orElse fun _ => fault

/-- A rejected coefficient's report lines: its first rejection, and that rejection's family. -/
def rejectedLines (kind p : String) (why : Rejection) : List String :=
  let state := if refusedFamilies.contains why.family then "refused" else "open"
  [s!"coef {kind} {Protocol.pctEncode p} uncertified: {Protocol.pctEncode why.text}",
   s!"cblocker {kind} {Protocol.pctEncode p} {Protocol.pctEncode why.family} {state}"]

/-- A coefficient's report lines: certified at its value with its claims, premises (`solve`: the solve's shared ones)
    and its listed variable support, or rejected (`rejectedLines`). -/
def coefLines (s : Solved) (rs : List Replay) (solve : List Source) (ss : Scales) (w : Swept) (o : Thunk Rescaled)
    (cache := s.cert.orderCache) : String × String × Option Rat → List String := fun coef =>
  let (kind, p, stated) := coef
  let d := derive s.cert rs ss w o kind p
  match coefVerdict s.cert s.settled s.refusal s.pointFault stated d cache, d with
  | none, .ok d =>
    let premises := ((solve ++ d.premises).map (·.premise)).eraseDups
    [s!"coef {kind} {Protocol.pctEncode p} certified {d.value} {encode (d.claims ++ (d.rows.map Prod.fst).eraseDups)} {encode premises} {
      encode (d.vars.map toString)}"]
  | some why, _ | none, .error why => rejectedLines kind p why

/-- The report's lines for the certificate's `coef` lines, in order, re-derived (with their replays) on
    `Cert.offMinima`. -/
def stepLines (s : Solved) (solve : List Source) : List String :=
  if s.cert.coefs.isEmpty then [] else
    let s := { s with cert := s.cert.offMinima }
    let rs := replays s.cert
    let ex := exacts s.cert
    let ss := scales s.cert rs ex
    let w := sweep s.cert ss rs ex
    let o := Thunk.mk fun _ => s.cert.rescaled
    let cache := s.cert.sharedOrders w o (Cert.clear_twice _) rfl rfl
    s.cert.coefs.flatMap (coefLines s rs solve ss w o cache)

end TensorEngine.Core.Cert
