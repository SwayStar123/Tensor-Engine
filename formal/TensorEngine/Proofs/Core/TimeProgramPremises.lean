/- Premises for every emitted field, including partial successes. The exclusive limit is a row:
   fixed can carry the declared-response or fast-diffusion conditions as well. -/
import TensorEngine.Proofs.Core.TimeProgramOutput

namespace TensorEngine.Core.Time.Program

open TensorEngine.Rules

variable {i : Input} {o : Output} {r : Reading} {x : Exp}

private theorem charge_mem (b : Bool) (p : Premise) (h : b) : p ∈ charge b p := by simp [charge,h]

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
    simp [charges,charge,hp,hj,hl,Except.isOk,Except.toBool]
  · intro hc hl
    apply charges_in h
    simp [charges,charge,hc,hl]
  · intro hu hg
    apply charges_in h
    simp [charges,charge,hu,hg]
  · intro hd
    apply charges_in h
    simp [charges,charge,hd]
  · intro e he
    rw [h.fields.eps] at he
    have hh : !i.damping.isEmpty ∧ damping i r = .ok e := by
      cases hd : i.damping <;> rw [hd] at he <;> simp_all
    refine ⟨charges_in h ?_,fun hn hf => charges_in h ?_,fun hn hs => charges_in h ?_⟩
    · simp [charges,charge,hh.1,hh.2,Except.isOk,Except.toBool]
    · simp [charges,charge,hh.2,Except.isOk,Except.toBool,hn,hf]
    · simp [charges,charge,hh.2,Except.isOk,Except.toBool,hn,hs]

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
  let common : List Premise :=
    [if i.declared then .convergence else .iso, if i.mean == i.stepNoise then .sameOrders else .dominance, .memory] ++
    whenP i.change .forgetting ++ whenP (i.delta != []) .displacement ++
    whenP (i.seen i.clocks.first != [] || i.seen i.clocks.second != []) .kept ++ whenP
      (i.gaps.any (·.batch != 0)) .ownBatch
  simp only [clockPremises] at hc
  have hb : common ⊆ o.rests := by
    by_cases et : (!i.sized || i.seen i.clocks.second == []) = true
    · rw [ite_eq_left et] at hc
      exact hc
    · rw [ite_eq_right et] at hc
      exact fun _ ht => hc (List.mem_append_left _ ht)
  refine ⟨hb ?_,hb ?_,hb ?_,fun hc => hb ?_,fun hd => hb ?_,fun hk => hb ?_,fun ho => hb ?_,?_⟩
  · simp [common]
  · simp [common]
  · simp [common]
  · simp [common,whenP,hc]
  · simp [common,whenP,hd]
  · rcases hk with hk | hk <;> simp [common,whenP,hk]
  · simp [common,whenP,ho]
  · intro hs hy
    have et : ¬(!i.sized || i.seen i.clocks.second == []) = true := by simp [hs,hy]
    rw [ite_eq_right et] at hc
    have takeRight {a b : List Premise} (hs : a ++ b ⊆ o.rests) : b ⊆ o.rests :=
      fun _ hh => hs (List.mem_append_right _ hh)
    have ht := takeRight hc
    cases he : i.clocks.base <;> rw [he] at ht
    · exact Or.inl (ht (by simp))
    dsimp only at ht
    split_ifs at ht <;> simp [List.subset_def] at ht <;> grind

def limitTag : Premise → Bool
  | .customLimit | .fixed | .declared | .fast | .slow | .hybrid | .hybridGeneral | .exponents => true
  | _ => false

private theorem charge_filter (b : Bool) (p : Premise) :
    (charge b p).filter limitTag = if limitTag p then charge b p else [] := by
  cases b <;> simp [charge, List.filter_cons]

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
  split_ifs <;> simp [charge_filter,whenP,limitTag,apply_ite (List.filter limitTag)]

private theorem filter_offset (i : Input) (ps : List Premise) :
    (withOffset i ps).filter limitTag = ps.filter limitTag := by
  unfold withOffset
  simp [whenP, apply_ite (List.filter limitTag), no_offset_tag, show limitTag .filterBase = false from rfl]

def limitNames (i : Input) (r : Reading) (l : Limit) : List Premise :=
  charge i.custom .customLimit ++ match l with
    | .fixed => [.fixed] ++ if i.declared then [.exponents] else charge r.v.isSome .fast
    | .declared => [.declared,.exponents]
    | .fast => [.fast]
    | .slow => charge (!i.custom) .slow
    | .hybrid => charge (!i.custom)
        (if r.g.1 == 1 && i.secondCorrected && i.adamForm && !i.zeroEps && i.dominant == some false &&
          regime i r.b != .drift then .hybrid else .hybridGeneral)

private theorem active_tags (i : Input) (r : Reading) (l : Limit) (he : r.limitOf i = l) :
    (limitTags i r).filter limitTag = charge i.custom .customLimit ++
      match (generalizing := false) l with
      | .fixed => [.fixed]
      | .declared => [.declared]
      | .fast => []
      | .slow => charge (!i.custom) .slow
      | .hybrid => charge (!i.custom) (movingLimit i r .hybrid) := by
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
    simp [gated,hf,hd,hv,none,ht,no_gate_tags,limitNames,charge,List.filter_cons,limitTag]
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

def needsGate (i : Input) (r : Reading) :=
  r.limitOf i = .fast ∨ (r.limitOf i = .fixed ∧ ¬i.declared)

private theorem needs_gate : needsGate i r ↔ gated i (r.limitOf i) := by
  simp [needsGate, gated]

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

private theorem gate_names (h : Emitted i o r x) (need : needsGate i r) : GateNames i r o.rests := by
  have hg := needs_gate.mp need
  have ok := h.gate hg
  have sub : (r.check i).2 ⊆ o.rests := by
    intro tag ht
    rw [h.rests]
    simp only [withGate, hg,ite_true]
    split <;> simp [withOffset,ht]
  unfold GateNames
  simp only [Reading.check,gate] at ok sub ⊢
  split at ok
  · rename_i centred
    rw [ite_eq_left centred] at sub ⊢
    left
    refine ⟨by simpa using centred,?_,?_,?_⟩
    · intro hn
      apply sub
      split <;> simp [whenP,hn]
    · intro hc
      apply sub
      split <;> simp [whenP,hc]
    · split at sub
      · rename_i hd
        rw [ite_eq_left hd]
        exact Or.inl ⟨rfl,sub (by simp)⟩
      · rename_i hd
        rw [ite_eq_right hd]
        exact Or.inr ⟨rfl,sub (by simp),sub (by simp)⟩
  rename_i nc
  rw [ite_eq_right nc] at sub ⊢
  right
  split at ok
  · simp at ok
  rename_i mono
  rw [ite_eq_right mono] at sub ⊢
  split at ok
  · simp at ok
  rename_i gauss
  rw [ite_eq_right gauss] at sub ⊢
  split at ok
  · simp at ok
  rename_i grade
  rw [ite_eq_right grade] at sub ⊢
  cases hb : i.entryBall with
  | none => simp [hb] at ok
  | some b =>
    simp at mono gauss grade
    simp only [hb] at sub ok
    have hv : r.v.isSome := by cases he : r.v <;> simp_all
    split at ok
    · rename_i e
      simp only [e,ite_true] at sub ⊢
      exact ⟨trivial,mono.2,gauss,grade.1,grade.2,hv,sub (by simp),sub (by simp),⟨b,rfl,sub (by simp)⟩,
        Or.inl ⟨beq_iff_eq.mp e,sub (by simp)⟩⟩
    rename_i e
    simp only [ite_eq_right e] at sub ⊢
    split at ok
    · simp at ok
    rename_i e'
    simp only [ite_eq_right e'] at sub ⊢
    exact ⟨trivial,mono.2,gauss,grade.1,grade.2,hv,sub (by simp),sub (by simp),⟨b,rfl,sub (by simp)⟩,
      Or.inr ⟨by simpa using e',sub (by simp)⟩⟩

theorem schedule_premises (ho : AnyOK (schedule i)) :
    ∃ r x, Emitted i (schedule i) r x ∧ ClockNames i (schedule i).rests ∧
      FieldPremises i r x (schedule i) ∧ (needsGate i r → GateNames i r (schedule i).rests) ∧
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
