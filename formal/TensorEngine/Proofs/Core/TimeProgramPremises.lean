/- Premises for every emitted field, including partial successes. The exclusive limit is a row:
   fixed can carry the declared-response or fast-diffusion conditions as well. -/
import TensorEngine.Proofs.Core.TimeProgramDepend
import TensorEngine.Proofs.Core.TimeProgramOutput

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules

variable {i : Input} {o : Output} {r : Reading} {x : Exp}

private theorem charge_mem (b : Bool) (p : Premise) (h : b) : p ∈ whenP b p := by simp [whenP,h]

theorem prefix_rest (h : Emitted i o r x) :
    r.rests ++ limitTags i r ⊆ o.rests := by
  rw [h.rests,withGate]
  split
  · split <;> simp [withOffset, List.subset_def] <;> grind
  · split <;> simp [List.subset_def] <;> grind

private theorem clocks_in (h : Emitted i o r x) : clockPremises i ⊆ o.rests := by
  obtain ⟨_,_,_,_,_,p⟩ := h.spec
  intro tag ht
  apply prefix_rest h
  obtain ⟨_,hq,_⟩ := p.premises
  simp [hq,ht]

theorem charges_in (h : Emitted i o r x) : charges i r x o ⊆ o.rests := by
  intro tag ht
  rw [h.rests]
  simp [ht]

structure FieldPremises (i : Input) (r : Reading) (x : Exp) (o : Output) : Prop where
  duration : regime i r.b = .weak → o.lr.isOk → .duration ((effective i r x).get "tokens") ∈ o.rests
  balance : ∀ w, o.coupled = some (.ok w) → .balance ∈ o.rests
  clip : i.boundedClip.isSome → o.lr.isOk → .clip ∈ o.rests
  rms : o.update.isOk → r.g.1 ≠ 0 → .rms ∈ o.rests
  diffusion : o.diffusion.isOk → .diffusion ∈ o.rests
  epsilon : ∀ e, o.eps = some (.ok e) →
    (if i.dominant == some true then Premise.dominant else .coscaled) ∈ o.rests ∧
    (i.dominant ≠ some true → i.damping.any (·.1 != 0) → .rms ∈ o.rests) ∧
    (i.dominant ≠ some true → ((candidates i r).toOption.getD []).length > 1 → .shared ∈ o.rests)

private theorem field_names (h : Emitted i o r x) : FieldPremises i r x o := by
  constructor
  · intro hw hl
    apply charges_in h
    exact List.mem_append_right _ (charge_mem _ _ (by simp [hw,hl]))
  · intro w hw
    rw [h.fields.coupled] at hw
    cases hp : i.parameter <;> rw [hp] at hw
    · cases hw
    split at hw
    · cases hw
    split at hw
    · cases hw
    rename_i hj
    cases hl : o.lr <;> rw [hl] at hw
    · cases hw
    apply charges_in h
    simp [charges,whenP,hp,hj,hl,Except.isOk,Except.toBool]
  · intro hc hl
    apply charges_in h
    simp [charges,whenP,hc,hl]
  · intro hu hg
    apply charges_in h
    simp [charges,whenP,hu,hg]
  · intro hd
    apply charges_in h
    simp [charges,whenP,hd]
  · intro e he
    rw [h.fields.eps] at he
    have hh : !i.damping.isEmpty ∧ damping i r = .ok e := by
      cases hd : i.damping <;> rw [hd] at he <;> simp_all
    refine ⟨charges_in h ?_,fun hn hf => charges_in h ?_,fun hn hs => charges_in h ?_⟩
    · simp [charges,whenP,hh.1,hh.2,Except.isOk,Except.toBool]
    · simp [charges,whenP,hh.2,Except.isOk,Except.toBool,hn,hf]
    · simp [charges,whenP,hh.2,Except.isOk,Except.toBool,hn,hs]

def ClockNames (i : Input) (ps : List Premise) : Prop :=
  (if i.declared then Premise.convergence else .iso) ∈ ps ∧
  (if i.mean == i.stepNoise then Premise.sameOrders else .dominance) ∈ ps ∧
  .memory ∈ ps ∧ (i.change → .forgetting ∈ ps) ∧ (i.delta ≠ [] → .displacement ∈ ps) ∧
  (i.seen i.clocks.first ≠ [] ∨ i.seen i.clocks.second ≠ [] → .kept ∈ ps) ∧
  (i.gaps.any (·.batch != 0) → .ownBatch ∈ ps) ∧
  (i.sized → i.seen i.clocks.second ≠ [] → .moving ∈ ps ∨
    .representable ∈ ps ∧ .clock ∈ ps)

private theorem clock_names (h : Emitted i o r x) : ClockNames i o.rests := by
  have hc := clocks_in h
  unfold ClockNames
  simp only [clockPremises] at hc
  have hb := clock_bound_spec i
  cases he : clockBound i <;> rw [he] at hc hb <;> split_ifs at hc <;>
    simp [Input.gaps,whenP,List.subset_def] at hc hb ⊢ <;> grind

def limitTag : Premise → Bool
  | .customLimit | .fixed | .declared | .fast | .slow | .hybrid | .hybridGeneral | .exponents => true
  | _ => false

private theorem charge_filter (b : Bool) (p : Premise) :
    (whenP b p).filter limitTag = if limitTag p then whenP b p else [] := by
  cases b <;> simp [whenP, List.filter_cons]

private theorem no_clock_tags (i : Input) : (clockPremises i).filter limitTag = [] := by
  simp only [clockPremises]
  cases clockBound i <;> split_ifs <;>
    simp [whenP, limitTag, apply_ite (List.filter limitTag)]

private theorem no_gate_tags (i : Input) (r : Reading) : (r.check i).2.filter limitTag = [] := by
  rw [List.filter_eq_nil_iff]
  intro p hp
  simp only [Reading.check,gate,route] at hp
  rcases hb : i.entryBall with _ | (_ | _) <;> cases hf : floorFault i r.v r.b <;> simp only [hb,hf] at hp <;>
    split_ifs at hp <;> simp [whenP] at hp <;> (try casesm* _ ∨ _, _ ∧ _) <;> subst_vars <;>
    first | simp [limitTag] | (split_ifs <;> simp [limitTag]) | (split <;> simp [limitTag])

private theorem no_offset_tag (i : Input) : limitTag (offset i) = false := by
  simp only [offset,Id.run,pure,Pure.pure]
  repeat' first | rfl | split

private theorem no_charges (i : Input) (r : Reading) (x : Exp) (o : Output) :
    (charges i r x o).filter limitTag = [] := by
  simp only [charges, List.filter_append, charge_filter]
  by_cases h : i.dominant = some true <;> simp [h, limitTag]

private theorem no_diagnostics (i : Input) (r : Reading) : (diagnostics i r).filter limitTag = [] := by
  simp only [diagnostics,unused]
  split_ifs <;> simp [whenP,limitTag,apply_ite (List.filter limitTag)]

private theorem filter_offset (i : Input) (ps : List Premise) :
    (withOffset i ps).filter limitTag = ps.filter limitTag := by
  unfold withOffset
  simp [whenP, apply_ite (List.filter limitTag), no_offset_tag, show limitTag .filterBase = false from rfl]

def limitNames (i : Input) (r : Reading) (l : Limit) : List Premise :=
  whenP i.custom .customLimit ++ match l with
    | .fixed => [.fixed] ++ if i.declared then [.exponents] else whenP r.v.isSome .fast
    | .declared => [.declared,.exponents]
    | .fast => [.fast]
    | .slow => whenP (!i.custom) .slow
    | .hybrid => whenP (!i.custom)
        (if r.g.1 == 1 && i.secondCorrected && i.damping == [(0, 1)] && i.emas && i.momentum.any (·.isEma 0) &&
          !i.zeroEps && i.dominant == some false && regime i r.b != .drift then .hybrid else .hybridGeneral)

private theorem active_tags (i : Input) (r : Reading) (l : Limit) (he : r.limitOf i = l) :
    (limitTags i r).filter limitTag = whenP i.custom .customLimit ++
      match (generalizing := false) l with
      | .fixed => [.fixed]
      | .declared => [.declared]
      | .fast => []
      | .slow => whenP (!i.custom) .slow
      | .hybrid => whenP (!i.custom) (movingLimit i r .hybrid) := by
  cases l <;> simp only [limitTags,he,List.filter_append,charge_filter] <;> simp [limitTag,movingLimit]
  split_ifs <;> simp

private theorem limit_names (h : Emitted i o r x) :
    o.rests.filter limitTag = limitNames i r (r.limitOf i) := by
  have none : r.rests.filter limitTag = [] := by
    obtain ⟨_,_,_,_,_,hp⟩ := h.spec
    obtain ⟨_,hq,_⟩ := hp.premises
    rw [hq]
    simp [no_clock_tags,whenP,limitTag,apply_ite (List.filter limitTag)]
  have nu : (unitTags i r.g o).filter limitTag = [] := by simp [unitTags,charge_filter,limitTag]
  rw [h.rests,List.filter_append,nu,List.append_nil]
  rw [List.filter_append, no_diagnostics, List.append_nil, List.filter_append, no_charges, List.append_nil]
  unfold withGate
  have ea : Applies i r.v r.g.1 (r.limitOf i) := (applies ..).mpr rfl
  have ht := active_tags i r _ rfl
  cases el : r.limitOf i <;> rw [el] at ea ht <;> simp only [Applies] at ea
  · have hf := ea
    cases hd : i.declared <;>
      simp [gated,hf,filter_offset,List.filter_append,none,ht,hd,no_gate_tags,limitNames,charge_filter,limitTag]
  · simp [gated,ea.2,none,ht,limitNames,limitTag]
  · obtain ⟨hf,hd,⟨v,hv,_⟩,_⟩ := ea
    simp [gated,hf,hd,hv,none,ht,no_gate_tags,limitNames,whenP,List.filter_cons,limitTag]
  · simp [gated,ea.2.1,none,ht,limitNames]
  · simp [gated,ea.2.1,none,ht,limitNames,movingLimit]

private theorem filter_bound {ps : List Premise} {pass lhs} (he : offset i = .offset pass lhs) :
    Premise.filterBase ∈ withOffset i ps := by
  simp only [withOffset,he]
  by_cases h : Premise.filterBase ∈ ps
  · exact List.mem_append_left _ (List.mem_append_left _ h)
  simp [whenP,h]
  intro p hp
  cases p <;> simp_all

/-- Even on a refusal the reported numeric certificate has a defined power-sum quotient. -/
theorem offset_sound {lhs} (h : Premise.offset true lhs ∈ (schedule i).rests) :
    ∃ rho eps s3 s2, i.skew = some (rho,eps) ∧ i.sums = some (s3,s2) ∧ 0 < s2 ∧ 0 ≤ s3 ∧
      (0 : ℝ) < (s2 : ℝ) ^ (3/2 : ℝ) ∧ (0 ≤ eps → ∀ x, InBox i.toDemand x → OffsetBound i rho eps s3 s2 x) :=
  offset_pass (i := i) (lhs := lhs) ((schedule_certified i).2 _ h)

theorem schedule_offset (ho : AnyOK (schedule i)) (hf : i.fixed) (hd : ¬i.declared) :
    offset i ∈ (schedule i).rests ∧
    ∀ pass lhs, offset i = .offset pass lhs → Premise.filterBase ∈ (schedule i).rests := by
  obtain ⟨r,x,h⟩ := schedule_emits ho
  have hg : gated i (r.limitOf i) := by simp [Reading.limitOf,limit,hf,gated,hd]
  rw [h.rests]
  simp only [withGate, hg, hf, ite_true]
  constructor
  · simp [withOffset]
  intro pass lhs he
  exact List.mem_append_left _ (List.mem_append_left _ (List.mem_append_left _ (filter_bound he)))

/-- The gate's admissible routes: a centred response law, or a bounded readout with its innovation and covariance
    conditions that is monotone on a unit ball or declares an invariant response, on its ball's side of the noise
    floor (`floor_sound`). -/
def GateNames (i : Input) (r : Reading) (ps : List Premise) : Prop :=
  (i.centred ∨ i.stationary = .centred) ∧
    (¬i.centred → .degree ∈ ps) ∧ (i.stationary = .centred → .centred ∈ ps) ∧
    ((r.check i).1 = .derived ∧ .gaussian ∈ ps ∨
      (r.check i).1 = .declared ∧ .law ∈ ps ∧ .susceptibility ∈ ps) ∨
  (r.check i).1 = .declared ∧ i.gaussian = some true ∧
    r.g.1 = 0 ∧ r.g.2 = 0 ∧ r.v.isSome ∧ .innovations ∈ ps ∧
    (i.monotone = some true ∧ .monotonicity ∈ ps ∧
        (∃ entries, i.entryBall = some entries ∧ (if entries then Premise.sign else .norm) ∈ ps) ∨
      i.invariant ∧ .response ∈ ps ∧ .equivariant ∈ ps ∧ (i.monotone = some false → .monotonicity ∈ ps)) ∧
    floorFault i r.v r.b = none ∧ (i.floor.isSome → .spectral ∈ ps) ∧
    (r.nonneg = some true ∧ .mehler ∈ ps ∨
     r.v = some [] ∧ (if r.nonneg.isSome then Premise.negative else .unknown) ∈ ps)

/-- A passed floor check with a floor: the window does not average the noise, and the mean raised by the floor is
    compared with the step noise soundly (`Dominates`: one side throughout the stated box, or the same exponent),
    landing on the side `b` names; the gate passes the entries' own comparison as `b` (`Reading.check`). -/
theorem floor_sound {v : Option Exp} {b f : Exp} (h : floorFault i v b = none) (hf : i.floor = some (some f))
    (hne : f ≠ []) :
    v = some [] ∧ ∃ y, Dominates {i.toDemand with mean := i.mean + f} i.stepNoise y ∧
      ((y == i.stepNoise) = (b == i.stepNoise)) := by
  simp only [floorFault, hf, beq_iff_eq, hne, if_false] at h
  split_ifs at h with hv
  refine ⟨by simpa using hv, ?_⟩
  cases hd : dominant {i.toDemand with mean := i.mean + f} i.stepNoise with
  | error e => simp [hd] at h
  | ok y =>
    simp only [hd] at h
    refine ⟨y, dominant_sound hd, ?_⟩
    by_contra hc
    simp [hc] at h

set_option maxHeartbeats 3200000 in
private theorem gate_names (h : Emitted i o r x) (need : gated i (r.limitOf i)) : GateNames i r o.rests := by
  have ok := h.gate need
  have sub : (r.check i).2 ⊆ o.rests := by
    intro tag ht
    rw [h.rests]
    simp only [withGate, need,ite_true]
    split <;> simp [withOffset,ht]
  unfold GateNames
  simp only [Reading.check,gate,route] at ok sub ⊢
  cases he : i.entryBall <;> cases hf : floorFault i r.v r.b <;> simp only [he] at * <;> split_ifs at * <;>
    simp [whenP, List.subset_def, Option.isSome_iff_ne_none] at * <;> grind

theorem schedule_premises (ho : AnyOK (schedule i)) :
    ∃ r x, Emitted i (schedule i) r x ∧ ClockNames i (schedule i).rests ∧
      FieldPremises i r x (schedule i) ∧ (gated i (r.limitOf i) → GateNames i r (schedule i).rests) ∧
      (¬i.executable → .filter ∈ (schedule i).rests) ∧
      (∀ p ∈ r.rests, p ∈ (schedule i).rests) ∧
      ∃! l, Applies i r.v r.g.1 l ∧ (schedule i).rests.filter limitTag = limitNames i r l := by
  obtain ⟨r,x,h⟩ := schedule_emits ho
  have sub : r.rests ⊆ (schedule i).rests := fun _ ht => prefix_rest h (List.mem_append_left _ ht)
  refine ⟨r,x,h,clock_names h,field_names h,gate_names h,?_,fun _ ht => sub ht,?_⟩
  · intro hn
    obtain ⟨_,_,_,_,_,hs⟩ := h.spec
    apply sub
    obtain ⟨_,hq,_⟩ := hs.premises
    simp [hq,whenP,hn]
  · refine ⟨r.limitOf i,⟨(applies ..).mpr rfl,limit_names h⟩,?_⟩
    exact fun _ hl => ((applies ..).mp hl.1).symm

/-- Interpret the limit using the validated memory and the supplied pair of response inputs,
    independently of the executable's clock selectors. -/
def ByMemory (m : Memory) (i : Input) (r : Reading) (l : Limit) : Prop :=
  let stated := i.meanResponse.isSome ∧ i.covariance.isSome
  let fast := (∃ x, r.v = some x ∧ x ≠ H) ∧ ¬(r.g.1 = 1 ∧ m = .hybrid)
  match l with
  | .fixed => m = .fixed
  | .declared => m ≠ .fixed ∧ stated
  | .fast => m ≠ .fixed ∧ ¬stated ∧ fast
  | .slow => m = .slow ∧ ¬stated ∧ ¬fast
  | .hybrid => m = .hybrid ∧ ¬stated ∧ ¬fast

theorem schedule_class {m : Memory} (hm : valid m i.clocks) (ho : AnyOK (schedule i)) :
    ∃ r x, Emitted i (schedule i) r x ∧
      (i.fixed ↔ m = .fixed) ∧ (i.clocks.first = .zero ∧ ¬i.fixed ↔ m = .hybrid) ∧
      (i.declared ↔ i.meanResponse.isSome ∧ i.covariance.isSome) ∧
      (∀ l, r.limitOf i = l ↔ ByMemory m i r l) ∧
      ((r.limitOf i = .fast ∨ (m = .fixed ∧ ¬i.declared)) →
        (r.check i).1 = .derived ∨ (r.check i).1 = .declared) := by
  obtain ⟨r,x,h⟩ := schedule_emits ho
  have pat := (class_is_pattern ..).mp hm
  have hf : i.fixed ↔ m = .fixed := by
    simp [Input.fixed,fixedClocks]
    grind
  have hd : i.declared ↔ i.meanResponse.isSome ∧ i.covariance.isSome := by
    have hc := h.complete
    obtain ⟨_,_,_,_,_,hs⟩ := h.spec
    constructor
    · intro he
      simpa [hs.covariance,he] using hc he
    · simp [Input.declared]
      grind
  refine ⟨r,x,h,hf,?_,hd,?_,fun e => h.gate ?_⟩
  · grind
  · intro l
    rw [Reading.limitOf, ← applies]
    cases l <;> simp only [Applies,ByMemory,← hd, hf] <;> grind
  · have eq : r.limitOf i = .fixed ↔ m = .fixed := (applies i r.v r.g.1 .fixed).symm.trans hf
    simpa [gated,eq] using e

theorem schedule_guards {l} (hl : (schedule i).lr = .ok l) :
    ∃ r x, Emitted i (schedule i) r x ∧ Guards i r.b ∧
      (i.relative → i.delta.le []) ∧ (i.boundedClip = some false →
        ∃ u, (schedule i).update = .ok u ∧ (u - l).le []) ∧ (i.unit.isSome ∨ i.declared) := by
  obtain ⟨r,x,h,_⟩ := schedule_lr hl
  obtain ⟨_,_,_,_,_,hp⟩ := h.spec
  refine ⟨r,x,h,hp.guards,h.relative,h.clip _ hl,?_⟩
  rw [h.fields.lr] at hl
  split at hl
  · contradiction
  rename_i e
  cases hu : i.unit <;> simp_all [Input.missingResponse]

/-- Every weak reading on a moving first clock uses a live, first-gap-dependent component
    of the supplied momentum filter. -/
theorem schedule_follows (h : Emitted i (schedule i) r x) (hw : regime i r.b = .weak)
    (hf : i.clocks.first ≠ .zero) {b} (hb : i.clocks.Base b) :
    ∃ f, i.momentum = some f ∧ UsesFirst i.clocks b f := by
  rcases schedule_readout h with ⟨_,bound,p,_,hc,_⟩ | ⟨hne,_⟩
  · obtain ⟨f,q,hm,hq,_,hs⟩ := hc.checked (by simp)
    have follows := (hs rfl).2.2 (by simp) hf
    have dep := follows_live (hc.base (by simp) _ hb) hq follows
    refine ⟨f,hm,?_⟩
    cases bound <;> exact dep
  · exact (hne hw).elim

/-- A declared response can supply an lr without a gradient unit. Its size consumers
    of nonzero total grade still need the unit. -/
theorem schedule_units (h : Emitted i (schedule i) r x) :
    (¬i.declared ∧ (schedule i).lr.isOk) ∨ (r.g.1 + r.g.2 ≠ 0 ∧ (schedule i).update.isOk) ∨
    (i.dominant ≠ some true ∧ (∃ g ∈ i.damping, g.1 + g.2 ≠ 0) ∧ (schedule i).eps.any (·.isOk)) →
    i.unit.isSome ∧ (i.unit ≠ some [] → Premise.units ∈ (schedule i).rests) := by
  intro consumer
  have uses : readsUnit i r.g (schedule i) := by
    simpa [readsUnit, Input.epsReadsUnit, readsGradient, List.any_eq_true, or_assoc, and_assoc] using consumer
  cases unit : i.unit with
  | some e =>
    refine ⟨rfl, fun hn => ?_⟩
    rw [h.rests]
    simp at hn
    exact List.mem_append_right _ (charge_mem _ _ (by simp [unit,uses,hn]))
  | none =>
    exfalso
    simp only [readsUnit, Bool.or_eq_true, Bool.and_eq_true] at uses
    rcases uses with (⟨hd,hl⟩ | ⟨hg,hu⟩) | ⟨hg,he⟩
    · simp [h.fields.lr,Input.missingResponse,unit,show i.declared = false by simpa using hd,
        Except.isOk,Except.toBool] at hl
    · rw [h.fields.update] at hu
      cases hl : (schedule i).lr <;> simp [hl,Except.bind,unit,hg,Except.isOk,Except.toBool] at hu
      contradiction
    · rw [h.fields.eps] at he
      have hd : i.dominant ≠ some true := by
        simp [Input.epsReadsUnit] at hg
        exact hg.1
      cases hh : i.damping.head? <;> simp [hh,damping,unit,hg,hd,Except.isOk,Except.toBool] at he

/-- A weak match uses the momentum ratio and the step filter's actual sum,
    even if its output transmits no first-grade power. -/
theorem schedule_weights (h : Emitted i (schedule i) r x) (hw : regime i r.b = .weak)
    {c} (hc : i.clocks.Base c) :
    ∃ (mom step : Filter) (s : Lead) (v : Order), i.momentum = some mom ∧ i.step = some step ∧
      r.v = some (i.seen v) ∧ r.gain = (if i.corrected then [] else i.seen s.order) ∧
      s.sign.exact ∧ ReadsRun (fun B n => step.run (i.clocks.gaps c B n) 1 n) s ∧
      ReadsRun (fun B n => mom.run (i.clocks.gaps c B n) 2 n /
        mom.run (i.clocks.gaps c B n) 1 n ^ 2) ⟨v,.pos⟩ := by
  obtain ⟨a,mom,step,mb,sb,hp⟩ := h.spec
  have hm := hp.momentum
  have hs := hp.stepScale
  simp only [needStep,hw,beq_self_eq_true,Bool.true_or] at hm hs
  have sm := hm.shape
  have ss := hs.shape
  cases mom with
  | none => contradiction
  | some p =>
    cases step with
    | none => contradiction
    | some q =>
      obtain ⟨m,_,em,_,_,_,hr⟩ := hm.weights hc
      obtain ⟨f,s,ef,ht,hex,hsum,_⟩ := hs.weights hc
      obtain ⟨v,hv,_,ev,_⟩ := hp.clean h.clean p rfl
      refine ⟨m,f,s,v,em,ef,ev,?_,hex,?_,?_⟩
      · rcases gain_ok (i := i) (p := q) hp.gainEq with ⟨e,he⟩ | ⟨e,o,ho,he⟩
        · simp [e,he]
        · rw [ho] at ht
          cases ht
          simp [e,he]
      · cases sb <;> exact hsum
      · cases mb <;> exact hr _ hv

end TensorEngine.Core.Time.Program
