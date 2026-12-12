/- Trace from a schedule result to the reading, row solution, enabled gate and all issued quantities.
   A stop refuses all quantities. A missing duration can instead leave gain and damping available. -/
import TensorEngine.Proofs.Core.TimeProgramRead

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules Exp Forms

variable {i : Input} {r : Reading} {o : Output}

def effective (i : Input) (r : Reading) (x : Exp) := x + r.gain - i.delta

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
  else if i.damping.any (·.1 != 0) && i.separateDamping then .error .separateDamping
  else (candidates i r).bind least

def charge (b : Bool) (p : Premise) : List Premise := if b then [p] else []

def charges (i : Input) (r : Reading) (x : Exp) (o : Output) : List Premise :=
  let eps := damping i r
  let first := i.damping.any (·.1 != 0) && i.dominant != some true && eps.isOk
  charge (i.parameter.isSome && !joint i r && o.lr.isOk) .balance ++
    charge (first || (o.update.isOk && r.g.1 != 0)) .rms ++ charge o.diffusion.isOk .diffusion ++
    charge (i.boundedClip.isSome && o.lr.isOk) .clip ++
    charge (!i.damping.isEmpty && eps.isOk) (if i.dominant == some true then .dominant else .coscaled) ++
    charge (i.dominant != some true && eps.isOk && ((candidates i r).toOption.getD []).length > 1) .shared ++
    charge (regime i r.b == .weak && o.lr.isOk) (.duration ((effective i r x).get "tokens"))

structure Quoted (i : Input) (r : Reading) (x : Exp) (o : Output) : Prop where
  lr : o.lr = if regime i r.b == .weak && i.duration.isNone then .error (.unasserted (effective i r x))
    else .ok (horizon_response H r.meanResponse i.delta (correction i r x))
  gain : o.gain = .ok r.gain
  eps : o.eps = i.damping.head?.map (fun _ => damping i r)
  decay : o.decay = (trained i).bind fun t => o.lr.map fun l => decay_displacement H i.delta t - l
  perStep : o.decoupled = (trained i).map (decay_displacement H i.delta)
  coupled : o.coupled = i.parameter.map fun _ => if joint i r then .error .coupled else
    o.lr.bind fun _ => (trained i).map fun t => i.mean - i.parameter.getD [] - t - correction i r x
  update : o.update = o.lr.bind fun l =>
    (if r.g.1 == 0 then Except.ok [] else r.size.map (Exp.smul r.g.1)).map fun f =>
      step_rms l f (Exp.smul r.g.2 r.b)
  diffusion : o.diffusion = o.lr.bind fun l =>
    if joint i r then .ok (step_diffusion l (Exp.smul (1/2) (r.cov.getD [])) [])
    else if r.g.1 == 1 then .ok (step_diffusion l (Exp.smul r.g.2 r.b + moment_candidate i.noise i.batch) r.gain)
    else .error .nonlinear

def Stopped (i : Input) (o : Output) (e : Reason) :=
  ∃ src ps, o = refuse i e src ps

def Blocked (i : Input) (o : Output) := ∃ e, Early e ∧ Stopped i o e

def NoRows (i : Input) (r : Reading) (o : Output) :=
  Stopped i o .rows ∧ rows r.meanResponse r.cov i.delta = .error .rows

structure Offer (i : Input) (r : Reading) (ps : List Premise) (o : Output) (x : Exp) : Prop where
  baseline : rows r.meanResponse r.cov i.delta = .ok x
  mode : regime i r.b ≠ .off
  complete : i.declared → i.meanResponse.isSome ∧ r.cov.isSome
  duration : regime i r.b ≠ .weak → i.duration = none
  fields : Quoted i r x o
  rests : o.rests = ps ++ charges i r x o

private def Finished (i : Input) (r : Reading) (ps : List Premise) (o : Output) :=
  Blocked i o ∨ r.fault = none ∧ (NoRows i r o ∨ ∃ x, Offer i r ps o x)

private theorem halt {e : Reason} {src : Source} {ps ps' : List Premise} (he : Early e) :
    Finished i r ps (refuse i e src ps') := Or.inl ⟨_,he,_,_,rfl⟩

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
    {ps ps' : List Premise} (h : Finished i r ps o) :
    Finished i r ps (if d then refuse i (match u with
      | .error e => .clipUnknown e
      | .ok v => .clip (v-l)) src ps' else o) := by
  split
  · cases u <;> exact halt (by trivial)
  · exact h

set_option maxHeartbeats 600000 in
private theorem finish_spec (hr : ReadingSpec i r) (src : Source) (ps : List Premise) :
    Finished i r ps (finish i r src ps) := by
  simp only [finish, Id.run, pure, Pure.pure, Bind.bind]
  cases hf : r.fault with
  | some e =>
    obtain ⟨_,_,_,_,_,h⟩ := hr
    exact halt (h.fault e hf)
  | none =>
    cases hb : r.baseline i with
    | error e =>
      rcases baseline_error hb with he | ⟨rfl,he⟩
      · exact halt he
      · exact Or.inr ⟨hf,Or.inl ⟨⟨_,_,rfl⟩,he⟩⟩
    | ok x =>
      obtain ⟨hrow,hmode,hc⟩ := baseline_ok hb
      dsimp only
      split
      · exact halt (e := .unread) True.intro
      rename_i hd
      have dur : regime i r.b ≠ .weak → i.duration = none := by simpa using hd
      split
      · exact halt (e := .relative) True.intro
      generalize hl : (if (regime i r.b == .weak && i.duration.isNone) = true then
          Except.error (Reason.unasserted (x + r.gain - i.delta)) else
          Except.ok (horizon_response H r.meanResponse i.delta
            (Exp.smul (i.duration.getD ((x + r.gain - i.delta).get "tokens") -
              (x + r.gain - i.delta).get "tokens") i.tokens))) = lr
      cases lr
      case' ok =>
        dsimp only
        apply clip_guard
      all_goals
        refine Or.inr ⟨hf,Or.inr ⟨x,hrow,hmode,hc,dur,
          ⟨hl.symm,rfl,rfl,rfl,rfl,rfl,rfl,rfl⟩, ?_⟩⟩
        simp only [charges, List.append_assoc]
        rfl

/-- The mutually exclusive limit rows select sets of premises, not necessarily single tags:
    fixed weak readings can also invoke fast diffusion, and custom clocks add their own condition. -/
def limitTags (i : Input) (r : Reading) : List Premise :=
  charge i.custom .customLimit ++ match r.limitOf i with
  | .fixed => [.fixed]
  | .declared => [.declared]
  | .fast => []
  | l => charge (!i.custom) (movingLimit i r l) ++ charge (gaussian i) .gaussian

def withGate (i : Input) (r : Reading) : List Premise :=
  let ps := r.rests ++ limitTags i r
  if gated i (r.limitOf i) then
    let gatedPs := ps ++ charge r.v.isSome .fast ++ (r.check i).2
    if i.fixed then withOffset i gatedPs else gatedPs
  else if i.declared then ps ++ [.exponents] else ps

def GateOK (i : Input) (r : Reading) :=
  gated i (r.limitOf i) → (r.check i).1 = .derived ∨ (r.check i).1 = .declared

private theorem gate_error {e ps} (h : r.check i = (.refuse e,ps)) : Early e := by
  simp only [Reading.check,gate] at h
  cases hball : i.entryBall <;> simp only [hball] at h <;> split_ifs at h <;> cases h <;> trivial

private theorem issue_spec (hr : ReadingSpec i r) :
    Blocked i (issue i r) ∨ (GateOK i r ∧ Finished i r (withGate i r) (issue i r)) := by
  have eq : r.rests ++ limitTags i r = r.rests ++ whenP i.custom .customLimit ++
      (match r.limitOf i with
       | .fixed => [.fixed]
       | .declared => [.declared]
       | .fast => []
       | _ => whenP (!i.custom) (movingLimit i r (r.limitOf i)) ++ whenP (gaussian i) .gaussian) := by
    unfold limitTags
    rw [← List.append_assoc]
    cases r.limitOf i <;> rfl
  simp only [withGate, eq, GateOK, issue]
  by_cases hg : gated i (r.limitOf i) = true
  · simp only [hg, ite_true, true_implies]
    cases he : r.check i with
    | mk a ps =>
      cases a with
      | derived => exact Or.inr ⟨Or.inl rfl,finish_spec hr _ _⟩
      | declared => exact Or.inr ⟨Or.inr rfl,finish_spec hr _ _⟩
      | refuse e =>
        have early : Early (r.fault.getD e) := by
          obtain ⟨_,_,_,_,_,h⟩ := hr
          cases hf : r.fault with
          | none => exact gate_error he
          | some g => exact h.fault g hf
        exact Or.inl ⟨_,early,_,_,rfl⟩
  · right
    refine ⟨fun h => (hg h).elim,?_⟩
    simp only [ite_eq_right hg]
    cases hd : i.declared <;> exact finish_spec hr _ _

def diagnostics (i : Input) (r : Reading) :=
  if !i.fixed then [] else unused i ++
    charge (!i.declared && gaussian i && i.centred && regime i r.b != .weak) .noJoint

structure Emitted (i : Input) (o : Output) (r : Reading) (x : Exp) : Prop where
  prepared : prepare i = .ok r
  spec : ReadingSpec i r
  gate : GateOK i r
  clean : r.fault = none
  base : rows r.meanResponse r.cov i.delta = .ok x
  mode : regime i r.b ≠ .off
  complete : i.declared → i.meanResponse.isSome ∧ r.cov.isSome
  duration : regime i r.b ≠ .weak → i.duration = none
  fields : Quoted i r x o
  rests : o.rests = withGate i r ++ charges i r x o ++ diagnostics i r

def Trace (i : Input) (o : Output) : Prop :=
  Blocked i o ∨
    (∃ r, prepare i = .ok r ∧ ReadingSpec i r ∧ GateOK i r ∧ r.fault = none ∧ NoRows i r o) ∨
    ∃ r x, Emitted i o r x

private theorem stopped_append {e} (h : Stopped i o e) (ps : List Premise) :
    Stopped i {o with rests := o.rests ++ ps} e := by
  obtain ⟨src,qs,rfl⟩ := h
  exact ⟨src,qs ++ ps,rfl⟩

theorem schedule_trace (i : Input) : Trace i (schedule i) := by
  unfold schedule
  cases hp : prepare i with
  | error e => exact Or.inl ⟨_,prepare_error hp,_,_,rfl⟩
  | ok r =>
    have hr := prepare_spec hp
    rcases issue_spec hr with h | ⟨hg,h | ⟨hc,⟨hs,he⟩ | ⟨x,hx⟩⟩⟩
    · obtain ⟨e,he,hs⟩ := h
      exact Or.inl ⟨_,he,stopped_append hs _⟩
    · obtain ⟨e,he,hs⟩ := h
      exact Or.inl ⟨_,he,stopped_append hs _⟩
    · exact Or.inr (Or.inl ⟨_,hp,hr,hg,hc,stopped_append hs _,he⟩)
    · refine Or.inr (Or.inr ⟨r,x,hp,hr,hg,hc,hx.baseline,hx.mode,hx.complete,hx.duration,?_,?_⟩)
      · exact ⟨hx.fields.lr,hx.fields.gain,hx.fields.eps,hx.fields.decay,hx.fields.perStep,
          hx.fields.coupled,hx.fields.update,hx.fields.diffusion⟩
      · exact congrArg (· ++ diagnostics i r) hx.rests

end TensorEngine.Core.Time.Program
