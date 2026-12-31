/- Trace from a schedule result to the reading, row solution, enabled gate and all issued quantities.
   A stop refuses all quantities. A missing duration can instead leave gain and damping available. -/
import TensorEngine.Proofs.Core.TimeProgramRead

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp Forms

variable {i : Input} {r : Reading} {o : Output}

def effective (i : Input) (r : Reading) (x : Exp) := x + Exp.smul r.g.1 r.gain - i.delta

def correction (i : Input) (r : Reading) (x : Exp) :=
  let t := (effective i r x).get "tokens"
  Exp.smul (i.duration.getD t - t) i.tokens

def joint (i : Input) (r : Reading) := [Limit.fixed, .fast, .declared].contains (r.limitOf i)

def demandSize (i : Input) (r : Reading) : Result :=
  if i.damping.any (·.1 != 0) then r.size else .ok []

def sizes (i : Input) (r : Reading) (f : Exp) :=
  i.damping.map fun g => transform_response (Exp.smul g.1 f) (Exp.smul g.2 r.b)

def candidates (i : Input) (r : Reading) :=
  (demandSize i r).map fun f => (sizes i r f).eraseDups

def damping (i : Input) (r : Reading) : Result :=
  if i.dominant == some true then .ok []
  else if i.missingResponse || (i.unit.isNone && i.epsReadsUnit) then .error .unit
  else if i.damping.any (·.1 != 0) && i.separateDamping then .error .separateDamping
  else (candidates i r).bind (least i.exposure)

def charges (i : Input) (r : Reading) (x : Exp) (o : Output) : List Premise :=
  let eps := damping i r
  let first := i.damping.any (·.1 != 0) && i.dominant != some true && eps.isOk
  whenP (i.parameter.isSome && !joint i r && o.lr.isOk) .balance ++
    whenP (first || (o.update.isOk && r.g.1 != 0)) .rms ++ whenP o.diffusion.isOk .diffusion ++
    whenP (i.atMean r.b r.g (some false) && o.lr.isOk) .covarianceBound ++
    whenP (i.atMean r.b r.g none && o.lr.isOk) .noiseResponse ++
    whenP (i.boundedClip.isSome && o.lr.isOk) .clip ++
    whenP (!i.damping.isEmpty && eps.isOk) (if i.dominant == some true then .dominant else .coscaled) ++
    whenP (i.dominant != some true && eps.isOk && ((candidates i r).toOption.getD []).length > 1) .shared ++
    whenP (regime i r.b == .weak && o.lr.isOk) (.duration ((effective i r x).get "tokens"))

structure Quoted (i : Input) (r : Reading) (x : Exp) (o : Output) : Prop where
  lr : o.lr = if i.missingResponse then .error .unit
    else if regime i r.b == .weak && i.duration.isNone then .error (.unasserted (effective i r x))
    else .ok (horizon_response H r.meanResponse i.delta (correction i r x))
  gain : o.gain = .ok r.gain
  eps : o.eps = i.damping.head?.map (fun _ => damping i r)
  decay : o.decay = if i.missingResponse then .error .unit else
    (trained i).bind fun t => o.lr.map fun l => decay_displacement H i.delta t - l
  perStep : o.decoupled = (trained i).map (decay_displacement H i.delta)
  coupled : o.coupled = i.parameter.map fun _ =>
    if i.missingResponse then .error .unit else if joint i r then .error .coupled else
    o.lr.bind fun _ => (trained i).map fun t => i.mean - i.parameter.getD [] - t - correction i r x
  update : o.update = o.lr.bind fun l => do
    if i.unit.isNone && readsGradient r.g then throw .unit
    (if r.g.1 == 0 then Except.ok [] else r.size.map (Exp.smul r.g.1)).map fun f =>
      step_rms l f (Exp.smul r.g.2 r.b)
  diffusion : o.diffusion = o.lr.bind fun l =>
    if joint i r then match r.cov with
      | some c => .ok (step_diffusion l (Exp.smul (1/2) c) [])
      | none => .error .bounded
    else if r.g.1 == 1 then .ok (step_diffusion l (Exp.smul r.g.2 r.b + moment_candidate i.noise i.batch) r.gain)
    else .error .nonlinear

def Stopped (i : Input) (o : Output) (e : Reason) :=
  ∃ src ps, o = refuse i e src ps

def Blocked (i : Input) (o : Output) := ∃ e, Early e ∧ Stopped i o e

def NoRows (i : Input) (r : Reading) (o : Output) :=
  Stopped i o .rows ∧ rows r.meanResponse r.cov i.delta = .error .rows

structure Offer (i : Input) (r : Reading) (o : Output) (x : Exp) : Prop where
  base : rows r.meanResponse r.cov i.delta = .ok x
  mode : regime i r.b ≠ .off
  complete : i.declared → i.meanResponse.isSome ∧ r.cov.isSome
  duration : regime i r.b ≠ .weak → i.duration = none
  relative : i.relative → ownLe i.exposure i.delta [] = true
  clip : ∀ l, o.lr = .ok l → i.boundedClip = some false →
    ∃ u, o.update = .ok u ∧ ownLe i.exposure (u - l) [] = true
  fields : Quoted i r x o

def SourceOK (i : Input) (s : Source) := s = .derived →
  i.fixed ∧ i.centred ∧ Law i ∧ ∃ b, dominant i.toDemand i.stepNoise = .ok b ∧ regime i b = .weak

def Authorized (i : Input) (o : Output) := SourceOK i o.source ∧ Granted i o.rests

private def Finished (i : Input) (r : Reading) (ps : List Premise) (o : Output) :=
  Authorized i o ∧
  (Blocked i o ∨ r.fault = none ∧ (NoRows i r o ∨ ∃ x, Offer i r o x ∧ o.rests = ps ++ charges i r x o))

private theorem halt {e : Reason} {src : Source} {ps ps' : List Premise} (he : Early e)
    (hs : SourceOK i src) (hp : Granted i ps') :
    Finished i r ps (refuse i e src ps') := ⟨⟨hs,hp⟩,Or.inl ⟨_,he,_,_,rfl⟩⟩

private theorem baseline_ok {x} (h : r.baseline i = .ok x) :
    rows r.meanResponse r.cov i.delta = .ok x ∧ regime i r.b ≠ .off ∧
    (i.declared → i.meanResponse.isSome ∧ r.cov.isSome) := by
  simp only [Reading.baseline] at h
  split at h
  · contradiction
  split at h
  · contradiction
  simp_all [Option.isSome_iff_ne_none]

private theorem baseline_error {e} (h : r.baseline i = .error e) :
    Early e ∨ e = .rows ∧ rows r.meanResponse r.cov i.delta = .error .rows := by
  simp only [Reading.baseline] at h
  split at h
  · cases h
    exact Or.inl True.intro
  split at h
  · cases h
    exact Or.inl True.intro
  right
  refine ⟨?_,?_⟩ <;> unfold rows at * <;> split at h <;> cases h <;> simp_all

private theorem clip_guard {d : Prop} [Decidable d] {u : Result} {l : Exp} {src : Source}
    {ps ps' : List Premise} (hs : SourceOK i src) (hp : Granted i ps') (h : ¬d → Finished i r ps o) :
    Finished i r ps (if d then refuse i (match u with
      | .error e => .clipUnknown e
      | .ok v => .clip (v-l)) src ps' else o) := by
  split
  · cases u <;> exact halt (by trivial) hs hp
  · exact h (by assumption)

private theorem clip_ok {u : Result} {l : Exp}
    (h : ¬clipBinds (ownLe i.exposure · []) i.boundedClip (u.toOption.map (· - l))) :
    i.boundedClip = some false → ∃ y, u = .ok y ∧ ownLe i.exposure (y - l) [] = true := by
  intro hb
  cases u <;> simp_all [clipBinds, Except.toOption]

private theorem at_mean (hr : ReadingSpec i r) (chi : Option Bool) (hc : i.atMean r.b r.g chi = true) :
    ∃ b, dominant i.toDemand i.stepNoise = .ok b ∧ ∃ a c, i.grade = some (a,c) ∧ i.atMean b (a,c) chi = true := by
  obtain ⟨_,_,_,_,_,h⟩ := hr
  exact ⟨r.b,h.second,r.g.1,r.g.2,h.grade,hc⟩

private theorem paid {ps} (hp : Granted i ps) (hr : ReadingSpec i r) (src : Source) (hs : SourceOK i src)
    (eq : o.rests = ps ++ charges i r x o) (he : o.source = if i.missingResponse then .underived else src) :
    Authorized i o := by
  constructor
  · rw [he]
    split
    · simp [SourceOK]
    · exact hs
  have mean := at_mean hr
  obtain ⟨_,_,_,_,_,h⟩ := hr
  rw [eq,granted_append]
  refine ⟨hp,?_⟩
  have guard := h.guards.eps
  unfold charges
  split_ifs <;> simp +contextual [Certified, mean]
  grind

private theorem finish_spec (hr : ReadingSpec i r) {src : Source} {ps : List Premise}
    (hs : SourceOK i src) (hp : Granted i ps) :
    Finished i r ps (finish i r src ps) := by
  simp only [finish, Id.run, pure, Pure.pure, Bind.bind]
  cases hf : r.fault with
  | some e =>
    obtain ⟨_,_,_,_,_,h⟩ := hr
    exact halt (h.fault e hf) hs hp
  | none =>
    cases hb : r.baseline i with
    | error e =>
      rcases baseline_error hb with he | ⟨rfl,he⟩
      · exact halt he hs hp
      · exact ⟨⟨hs,hp⟩,Or.inr ⟨hf,Or.inl ⟨⟨_,_,rfl⟩,he⟩⟩⟩
    | ok x =>
      obtain ⟨hrow,hmode,hc⟩ := baseline_ok hb
      dsimp only
      split
      · exact halt (e := .unread) True.intro hs hp
      rename_i hd
      have dur : regime i r.b ≠ .weak → i.duration = none := by simpa using hd
      split
      · exact halt (e := .relative) True.intro hs hp
      rename_i hrel
      have rel : i.relative → ownLe i.exposure i.delta [] = true := by simpa using hrel
      generalize hl : (if i.missingResponse then Except.error Reason.unit
        else if (regime i r.b == .weak && i.duration.isNone) = true then
          Except.error (Reason.unasserted (x + r.transmitted - i.delta)) else
          Except.ok (horizon_response H r.meanResponse i.delta
            (Exp.smul (i.duration.getD ((x + r.transmitted - i.delta).get "tokens") -
              (x + r.transmitted - i.delta).get "tokens") i.tokens))) = lr
      cases lr
      case' ok =>
        dsimp only
        refine clip_guard hs (by simp +contextual [hp, Certified, at_mean hr]) fun hclip => ?_
      all_goals
        refine ⟨paid (x := x) hp hr src hs ?_ rfl,Or.inr ⟨hf,Or.inr ⟨x,⟨hrow,hmode,hc,dur,rel,?_,
          ⟨hl.symm,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩⟩, ?_⟩⟩⟩
      all_goals
        first
        | intro l e
          cases e
          all_goals exact clip_ok hclip
        | simp only [charges, List.append_assoc]
          rfl

/-- The mutually exclusive limit rows select sets of premises, not necessarily single tags:
    fixed weak readings can also invoke fast diffusion, and custom clocks add their own condition. -/
def limitTags (i : Input) (r : Reading) : List Premise :=
  whenP i.custom .customLimit ++ match r.limitOf i with
  | .fixed => [.fixed]
  | .declared => [.declared]
  | .fast => []
  | l => whenP (!i.custom) (movingLimit i r l) ++ whenP (gaussian i) .gaussian

def withGate (i : Input) (r : Reading) : List Premise :=
  let ps := r.rests ++ limitTags i r
  if gated i (r.limitOf i) then
    let gatedPs := ps ++ whenP r.v.isSome .fast ++ (r.check i).2
    if i.fixed then withOffset i gatedPs else gatedPs
  else if i.declared then ps ++ [.exponents] else ps

def GateOK (i : Input) (r : Reading) :=
  gated i (r.limitOf i) → (r.check i).1 = .derived ∨ (r.check i).1 = .declared

private theorem gate_error {e ps} (h : r.check i = (.refuse e,ps)) : Early e := by
  simp only [Reading.check,gate] at h
  cases hball : i.entryBall <;> simp only [hball] at h <;> split_ifs at h <;> cases h <;> trivial

private theorem granted_gate (hr : ReadingSpec i r) :
    Granted i (r.check i).2 ∧ ((r.check i).1 = .derived → SourceOK i .derived) := by
  obtain ⟨_,_,_,_,_,h⟩ := hr
  have law : derived i r.b → Law i ∧ SourceOK i .derived := by
    intro hd
    simp [derived] at hd
    have hg := law_of_gaussian hd.1.2
    exact ⟨hg,fun _ => ⟨hd.1.1.1,hd.1.1.2,hg,r.b,h.second,hd.2⟩⟩
  simp only [Reading.check,gate]
  cases i.entryBall with
  | none =>
    split_ifs <;> simp [Certified]
    grind
  | some b => cases b <;> split_ifs <;> simp [Certified] <;> grind

private theorem granted_limit (hr : ReadingSpec i r) : Granted i (r.rests ++ limitTags i r) := by
  rw [granted_append]
  constructor
  · obtain ⟨_,_,_,_,_,hp⟩ := hr
    obtain ⟨_,hq,hdb,_⟩ := hp.premises
    rw [hq]
    simp [granted_clock,Certified]
    exact Or.rec (Or.rec hp.momentum.recorded hp.stepScale.recorded) hdb
  · have := law_of_gaussian (i := i)
    unfold limitTags
    cases r.limitOf i <;> simp [Certified,movingLimit]
    all_goals first | exact this | split_ifs <;> simp <;> grind

private theorem issue_spec (hr : ReadingSpec i r) :
    Authorized i (issue i r) ∧ Blocked i (issue i r) ∨ (GateOK i r ∧ Finished i r (withGate i r) (issue i r)) := by
  have eq : r.rests ++ limitTags i r = r.rests ++ whenP i.custom .customLimit ++
      (match r.limitOf i with
       | .fixed => [.fixed]
       | .declared => [.declared]
       | .fast => []
       | _ => whenP (!i.custom) (movingLimit i r (r.limitOf i)) ++ whenP (gaussian i) .gaussian) := by
    unfold limitTags
    rw [← List.append_assoc]
    cases r.limitOf i <;> rfl
  have hp := granted_limit hr
  rw [eq] at hp
  simp [Certified] at hp
  obtain ⟨hs,hd⟩ := granted_gate hr
  simp only [withGate, eq, GateOK, issue]
  by_cases hg : gated i (r.limitOf i) = true
  · simp only [hg, ite_true, true_implies]
    cases he : r.check i with
    | mk a ps =>
      rw [he] at hs hd
      cases a with
      | derived =>
        refine Or.inr ⟨Or.inl rfl,finish_spec hr ?_ ?_⟩
        · split
          · simp [SourceOK]
          · exact hd rfl
        · split <;> first | apply granted_offset | skip
          all_goals simp [hp,hs,Certified]
      | declared =>
        refine Or.inr ⟨Or.inr rfl,finish_spec hr ?_ ?_⟩
        · split <;> simp [SourceOK]
        · split <;> first | apply granted_offset | skip
          all_goals simp [hp,hs,Certified]
      | refuse e =>
        have early : Early (r.fault.getD e) := by
          obtain ⟨_,_,_,_,_,h⟩ := hr
          cases hf : r.fault with
          | none => exact gate_error he
          | some g => exact h.fault g hf
        refine Or.inl ⟨⟨by simp [SourceOK,refuse],?_⟩,_,early,_,_,rfl⟩
        simp [refuse,hp,hs,Certified]
        exact hp.2
  · right
    refine ⟨fun h => (hg h).elim,?_⟩
    simp only [ite_eq_right hg]
    cases hd : i.declared <;> exact finish_spec hr (by simp [SourceOK]) (by simp [hp,Certified])

def diagnostics (i : Input) (r : Reading) :=
  if !i.fixed then [] else unused i ++
    whenP (gaussian i && i.centred && !derived i r.b) .notWeak

def unitTags (i : Input) (g : Grade) (o : Output) :=
  whenP (i.unit.any (· != []) && readsUnit i g o) .units

structure Emitted (i : Input) (o : Output) (r : Reading) (x : Exp) : Prop extends Offer i r o x where
  prepared : prepare i = .ok r
  spec : ReadingSpec i r
  gate : GateOK i r
  clean : r.fault = none
  rests : o.rests = withGate i r ++ charges i r x o ++ diagnostics i r ++ unitTags i r.g o

def Trace (i : Input) (o : Output) : Prop :=
  Blocked i o ∨
    (∃ r, prepare i = .ok r ∧ ReadingSpec i r ∧ GateOK i r ∧ r.fault = none ∧ NoRows i r o) ∨
    ∃ r x, Emitted i o r x

private theorem stopped_append {e} (h : Stopped i o e) (ps ts : List Premise) :
    Stopped i {o with rests := o.rests ++ ps ++ ts} e := by
  obtain ⟨src,qs,rfl⟩ := h
  exact ⟨src,qs ++ ps ++ ts,rfl⟩

private theorem schedule_spec (i : Input) : Authorized i (schedule i) ∧ Trace i (schedule i) := by
  unfold schedule
  cases hp : prepare i with
  | error e =>
    obtain ⟨he,hs,hg⟩ := prepare_error hp
    exact ⟨⟨fun h => (hs h).elim,hg⟩,Or.inl ⟨_,he,_,_,rfl⟩⟩
  | ok r =>
    have hr := prepare_spec hp
    have spec := issue_spec hr
    constructor
    · have h : Authorized i (issue i r) := spec.elim And.left (fun h => h.2.1)
      refine ⟨h.1,granted_append.mpr ⟨granted_append.mpr ⟨h.2,?_⟩,by simp [Certified]⟩⟩
      simp only [unused]
      split_ifs <;> simp [Certified]
    rcases spec with ⟨_,h⟩ | ⟨hg,_,h | ⟨hc,⟨hs,he⟩ | ⟨x,hx,hrest⟩⟩⟩
    · obtain ⟨e,he,hs⟩ := h
      exact Or.inl ⟨_,he,stopped_append hs _ _⟩
    · obtain ⟨e,he,hs⟩ := h
      exact Or.inl ⟨_,he,stopped_append hs _ _⟩
    · exact Or.inr (Or.inl ⟨_,hp,hr,hg,hc,stopped_append hs _ _,he⟩)
    · refine Or.inr (Or.inr ⟨r,x,⟨hx.base,hx.mode,hx.complete,hx.duration,hx.relative,hx.clip,?_⟩,hp,hr,hg,hc,?_⟩)
      · exact ⟨hx.fields.lr,hx.fields.gain,hx.fields.eps,hx.fields.decay,hx.fields.perStep,
          hx.fields.coupled,hx.fields.update,hx.fields.diffusion⟩
      · exact congrArg (fun ps => ps ++ diagnostics i r ++ unitTags i r.g (issue i r)) hrest

theorem schedule_trace (i : Input) : Trace i (schedule i) := (schedule_spec i).2

/-- Discharge conditions apply even to a partial or refused schedule. -/
theorem schedule_certified (i : Input) : Authorized i (schedule i) := (schedule_spec i).1

/-- `time.clip` answering false is sound: the step is not gradient-sized with an unbounded cap, or its RMS's ratio `r`
    to the base's does not grow at sizes at least the base's (`w` the log size ratios). -/
theorem clip_sound {bounded : Option Bool} {rms : Option Exp} (h : clipBinds (·.le []) bounded rms = false) :
    bounded ≠ some false ∨
      ∃ r, rms = some r ∧ ∀ (A : Finset String) (w : String → ℝ), (∀ a, 0 ≤ w a) → val A w r ≤ 0 := by
  by_cases hb : bounded = some false
  · right
    simp only [clipBinds, hb, beq_self_eq_true, Bool.true_and, Bool.not_eq_false', Option.any_eq_true] at h
    obtain ⟨r, rfl, hr⟩ := h
    refine ⟨r, rfl, fun A w hw => ?_⟩
    simpa [val, Exp.get] using val_mono A w hw ((le_true_iff r []).1 hr)
  · exact Or.inl hb

end TensorEngine.Core.Time.Program
