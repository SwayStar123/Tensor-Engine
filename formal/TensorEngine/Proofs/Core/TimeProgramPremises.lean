/- Premises for every emitted field, including partial successes. The exclusive limit is a row:
   fixed can carry the declared-response or fast-diffusion conditions as well. -/
import TensorEngine.Proofs.Core.TimeProgramOutput

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules

variable {i : Input} {o : Output} {r : Reading} {x : Exp}

private theorem charge_mem (b : Bool) (p : Premise) (h : b) : p ∈ whenP b p := by simp [whenP,h]

private theorem prefix_rest (h : Emitted i o r x) :
    r.rests ++ limitTags i r ⊆ o.rests := by
  rw [h.rests,withGate]
  split
  · split <;> simp [withOffset, List.subset_def] <;> grind
  · split <;> simp [List.subset_def] <;> grind

private theorem clocks_in (h : Emitted i o r x) : clockPremises i ⊆ o.rests := by
  obtain ⟨_,_,_,_,_,p⟩ := h.spec
  intro tag ht
  apply prefix_rest h
  simp [p.premises,ht]

private theorem charges_in (h : Emitted i o r x) : charges i r x o ⊆ o.rests := by
  intro tag ht
  rw [h.rests]
  exact List.mem_append_left _ (List.mem_append_right _ ht)

structure FieldPremises (i : Input) (r : Reading) (x : Exp) (o : Output) : Prop where
  duration : regime i r.b = .weak → o.lr.isOk → .duration ((x + r.gain - i.delta).get "tokens") ∈ o.rests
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
    .representable ∈ ps ∧ (.clock ∈ ps ∨ .equal ∈ ps ∨ .run ∈ ps ∧ .within ∈ ps))

private theorem clock_names (h : Emitted i o r x) : ClockNames i o.rests := by
  have hc := clocks_in h
  unfold ClockNames
  simp only [clockPremises] at hc
  cases he : i.clocks.base <;> simp only [he] at hc <;> split_ifs at hc <;>
    simp [whenP, List.subset_def] at hc ⊢ <;> grind

def limitTag : Premise → Bool
  | .customLimit | .fixed | .declared | .fast | .slow | .hybrid | .hybridGeneral | .exponents => true
  | _ => false

private theorem charge_filter (b : Bool) (p : Premise) :
    (whenP b p).filter limitTag = if limitTag p then whenP b p else [] := by
  cases b <;> simp [whenP, List.filter_cons]

private theorem no_clock_tags (i : Input) : (clockPremises i).filter limitTag = [] := by
  simp only [clockPremises]
  cases he : i.clocks.base <;> split_ifs <;>
    simp [whenP, limitTag, apply_ite (List.filter limitTag)]

private theorem no_gate_tags (i : Input) (r : Reading) : (r.check i).2.filter limitTag = [] := by
  simp only [Reading.check,gate]
  cases i.entryBall with
  | none => split_ifs <;> simp [whenP, limitTag, apply_ite (List.filter limitTag)]
  | some b => cases b <;> split_ifs <;>
    simp [whenP, limitTag, apply_ite (List.filter limitTag)]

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
        (if r.g.1 == 1 && i.secondCorrected && i.adamForm && !i.zeroEps && i.dominant == some false &&
          regime i r.b != .drift then .hybrid else .hybridGeneral)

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
    rw [hp.premises]
    simp [no_clock_tags,whenP,limitTag,apply_ite (List.filter limitTag)]
  rw [h.rests, List.filter_append, no_diagnostics, List.append_nil, List.filter_append, no_charges, List.append_nil]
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

theorem schedule_offset (ho : AnyOK (schedule i)) (hf : i.fixed) (hd : ¬i.declared) :
    offset i ∈ (schedule i).rests ∧
    (∀ pass lhs, offset i = .offset pass lhs → Premise.filterBase ∈ (schedule i).rests) ∧
    ∀ rho eps s3 s2 lhs, i.skew = some (rho,eps) → 0 ≤ eps → i.sums = some (s3,s2) →
      offset i = .offset true lhs → ∀ x, InBox i.toDemand x → OffsetBound i rho eps s3 s2 x := by
  obtain ⟨r,x,h⟩ := schedule_emits ho
  have hg : gated i (r.limitOf i) := by simp [Reading.limitOf,limit,hf,gated,hd]
  rw [h.rests]
  simp only [withGate, hg, hf, ite_true]
  refine ⟨?_,?_,fun _ _ _ _ _ hk he hs hh _ hx => offset_sound hk he hs hh hx⟩
  · simp [withOffset]
  intro pass lhs he
  exact List.mem_append_left _ (List.mem_append_left _ (filter_bound he))

/-- The gate's two admissible routes: a centred response law, or a bounded,
    monotone readout with its innovation and covariance conditions. -/
def GateNames (i : Input) (r : Reading) (ps : List Premise) : Prop :=
  (i.centred ∨ i.stationary = .centred) ∧
    (¬i.centred → .degree ∈ ps) ∧ (i.stationary = .centred → .centred ∈ ps) ∧
    ((r.check i).1 = .derived ∧ .gaussian ∈ ps ∨
      (r.check i).1 = .declared ∧ .law ∈ ps ∧ .susceptibility ∈ ps) ∨
  (r.check i).1 = .declared ∧ i.monotone = some true ∧ i.gaussian = some true ∧
    r.g.1 = 0 ∧ r.g.2 = 0 ∧ r.v.isSome ∧ .monotonicity ∈ ps ∧ .innovations ∈ ps ∧
    (∃ entries, i.entryBall = some entries ∧ (if entries then Premise.sign else .norm) ∈ ps) ∧
    (r.nonneg = some true ∧ .mehler ∈ ps ∨
     r.v = some [] ∧ (if r.nonneg.isSome then Premise.negative else .unknown) ∈ ps)

private theorem gate_names (h : Emitted i o r x) (need : gated i (r.limitOf i)) : GateNames i r o.rests := by
  have hg := need
  have ok := h.gate hg
  have sub : (r.check i).2 ⊆ o.rests := by
    intro tag ht
    rw [h.rests]
    simp only [withGate, hg,ite_true]
    split <;> simp [withOffset,ht]
  unfold GateNames
  simp only [Reading.check,gate] at ok sub ⊢
  cases he : i.entryBall <;> simp only [he] at * <;> split_ifs at * <;>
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
    simp [hs.premises,whenP,hn]
  · refine ⟨r.limitOf i,⟨(applies ..).mpr rfl,limit_names h⟩,?_⟩
    exact fun _ hl => ((applies ..).mp hl.1).symm

end TensorEngine.Core.Time.Program
