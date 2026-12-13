/- The state text echoed by `time.round`: exact on admitted well-formed states, including unreduced envelopes.
   `Encoding` accounts for the separators, the token parser and the unconsumed suffix. -/
import TensorEngine.Core.TimeApi
import TensorEngine.Proofs.Core.Protocol
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Time

open TensorEngine.Rules Protocol ScaleCodec TimeApi

def ValidMono (m : Exp) : Prop := Exp.normalize m = m ∧ "" ∉ m.axes

theorem valid_build {L : List String} (h : "" ∉ L) (f : String → Rat) : ValidMono (Exp.build L f) := by
  obtain ⟨_, sub, eq, _⟩ := Scale.build_facts L f
  exact ⟨eq, fun ha => h (sub ha)⟩

def ValidScale (s : Scale) : Prop := s.wf ∧ ∀ g ∈ s, ∀ m ∈ g, ValidMono m

def ValidOpt (x : Option Scale) : Prop := ∀ s, x = some s → ValidScale s

structure ValidDesc (d : StepDesc) : Prop where
  mu : ValidScale d.mu
  sized : ValidScale d.sized
  eps : ValidOpt d.eps

structure ValidNames (names : List String) : Prop where
  distinct : names.Nodup
  nonempty : "" ∉ names

def ValidOrders (names : List String) (f : Key → Option Scale) : Prop :=
  ∀ q s, f q = some s → q ∈ copies names ∧ ValidScale s

def ValidFlags (names : List String) (f : Key → Bool) : Prop := ∀ q, f q → q ∈ copies names

structure Valid (names : List String) (x : State) : Prop where
  grown : ValidOrders names x.grown
  history : ValidOrders names x.history
  update : ValidOrders names x.update
  attained : ValidOrders names x.attained
  historyUpper : ValidFlags names x.historyUpper
  bounded : ValidFlags names x.bounded

theorem mem_copies {names : List String} {q : Key} : q ∈ copies names ↔ q.1 ∈ names := by
  unfold copies
  simp only [List.mem_flatMap, List.mem_cons, List.not_mem_nil, or_false]
  constructor
  · rintro ⟨n, hn, h⟩
    rcases h with rfl | rfl <;> exact hn
  · intro h
    refine ⟨q.1, h, ?_⟩
    obtain ⟨a, b⟩ := q
    rcases (by decide : ∀ b : Fin 2, b = 0 ∨ b = 1) b with rfl | rfl <;> simp

private theorem copies_nodup {names : List String} (h : names.Nodup) : (copies names).Nodup := by
  induction names with
  | nil => simp [copies]
  | cons n names ih =>
    rw [List.nodup_cons] at h
    change ((n, 0) :: (n, 1) :: copies names).Nodup
    simp [ih h.2, mem_copies, h.1]

private theorem mono_parses {m : Exp} (hm : ValidMono m) (hc : m.length ≤ countLimit) :
    Encoding mono (monoTokens m) m := by
  have hd : m.axes.Nodup := by
    rw [← hm.1]
    exact (Scale.build_facts _ _).1
  unfold mono monoTokens
  apply Encoding.thenPure (Encoding.bounded m hc
    (write := fun p => [escape p.1, showInt p.2.num, showInt p.2.den]) ?_)
  · simp [show (m.map Prod.fst).Nodup from hd, hm.1]
  · intro p hp
    have hn : p.1 ≠ "" := fun he => hm.2 (List.mem_map.mpr ⟨p, hp, he⟩)
    refine (Encoding.escaped hn).bind (us := [showInt p.2.num, showInt p.2.den]) ?_
    apply Encoding.thenPure (Encoding.rational p.2)
    rfl

private theorem scale_parses {s : Scale} (hs : ValidScale s) (hc : fitsScale s) :
    Encoding wfScale (scaleTokens s) s := by
  have h : Encoding scale (scaleTokens s) s := by
    simp only [fitsScale, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hc
    apply Encoding.bounded s hc.1 (write := fun g => toString g.length :: g.flatMap monoTokens)
    intro g hg
    obtain ⟨hl, hm⟩ := hc.2 g hg
    exact Encoding.bounded g hl (fun m h => mono_parses (hs.2 g hg m h) (hm m h))
  unfold wfScale
  apply h.thenPure
  simp [hs.1]

private theorem key_parses {names : List String} (hn : ValidNames names) {q : Key} (hq : q ∈ copies names) :
    Encoding (key names) [escape q.1, toString q.2.val] q := by
  have h := mem_copies.mp hq
  have ne : q.1 ≠ "" := fun e => hn.nonempty (e ▸ h)
  unfold key
  refine (Encoding.escaped ne).bind (us := [toString q.2.val]) ?_
  simp only [List.contains_iff_mem.mpr h, Bool.not_true, Bool.false_eq_true, ↓reduceIte]
  apply Encoding.thenPure (Encoding.one (clean_nat q.2.val))
  obtain ⟨a, b⟩ := q
  rcases (by decide : ∀ b : Fin 2, b = 0 ∨ b = 1) b with rfl | rfl
  · rw [show toString (0 : Fin 2).val = "0" by decide +kernel]
    split <;> simp_all
  · rw [show toString (1 : Fin 2).val = "1" by decide +kernel]
    split <;> simp_all

private theorem entries_lookup (f : Key → Option Scale) (qs : List Key) (q : Key) :
    let l := qs.filterMap fun k => (f k).map (k, ·)
    (l.find? (·.1 == q)).map (·.2) = if q ∈ qs then f q else none := by
  induction qs with
  | nil => simp
  | cons a qs ih =>
    by_cases h : a = q
    · subst a
      cases hf : f q <;> simp [-List.find?_filterMap, hf, ih]
    · cases hf : f a <;> simp [-List.find?_filterMap, hf, ih, h, Ne.symm h]

private theorem orders_parses {names : List String} (hn : ValidNames names) {f : Key → Option Scale}
    (hf : ValidOrders names f) (hc : fitsOrders names f) :
    Encoding (orders names) (orderTokens names f) f := by
  let l := (copies names).filterMap fun q => (f q).map (q, ·)
  have hd : (l.map Prod.fst).Nodup := by
    have h : l.map Prod.fst = (copies names).filter fun q => (f q).isSome := by
      unfold l
      rw [List.map_filterMap, ← List.filterMap_eq_filter]
      apply List.filterMap_congr
      intro q _
      cases h : f q <;> simp [Option.guard, h]
    rw [h]
    exact (copies_nodup hn.distinct).filter _
  unfold orders
  refine (Encoding.natural l.length).bind (us := l.flatMap fun p =>
    escape p.1.1 :: toString p.1.2.val :: scaleTokens p.2) ?_
  apply Encoding.thenPure (Encoding.repeated l ?_)
  · simp only [hd, not_true_eq_false, ↓reduceIte]
    congr 1
    funext q
    rw [entries_lookup]
    split
    · rfl
    · rename_i h
      cases he : f q with
      | none => rfl
      | some s => exact (h (hf _ _ he).1).elim
  · rintro ⟨q, s⟩ h
    obtain ⟨k, hk, h⟩ := List.mem_filterMap.mp h
    obtain ⟨u, hu, he⟩ := Option.map_eq_some_iff.mp h
    cases he
    refine (key_parses hn hk).bind (us := scaleTokens s) ?_
    have hs := List.all_eq_true.mp hc q hk
    rw [hu, Option.all_some] at hs
    apply (scale_parses (hf q s hu).2 hs).thenPure
    rfl

private theorem flags_parses {names : List String} (hn : ValidNames names) {f : Key → Bool}
    (hf : ValidFlags names f) : Encoding (flags names) (flagTokens names f) f := by
  let l := (copies names).filter f
  unfold flags
  refine (Encoding.natural l.length).bind (us := l.flatMap fun q => [escape q.1, toString q.2.val]) ?_
  apply Encoding.thenPure (Encoding.repeated l (fun q hq => key_parses hn (List.mem_filter.mp hq).1))
  congr 1
  funext q
  rw [Bool.eq_iff_iff, List.contains_iff_mem, List.mem_filter]
  exact ⟨And.right, fun h => ⟨hf q h, h⟩⟩

/-- The state parser recovers all six fields, consumes the derived inflated flags too, and leaves no input. -/
theorem parse_showState {names : List String} {x : State} (hn : ValidNames names) (hx : Valid names x)
    (hc : fits names x) :
    (state names).run (tokens (showState names x)) = .ok (x, []) := by
  have hi : ValidFlags names ((inflatedKeys names x).contains ·) := fun _ h =>
    (List.mem_filter.mp (List.contains_iff_mem.mp h)).1
  simp only [fits, Bool.and_eq_true] at hc
  obtain ⟨⟨⟨hg, hh⟩, hu⟩, ha⟩ := hc
  unfold showState
  generalize he : _ ++ flagTokens names ((inflatedKeys names x).contains ·) = ts
  have hp : Encoding (state names) ts x := by
    rw [← he]
    simp only [List.append_assoc]
    unfold state
    apply (orders_parses hn hx.grown hg).bind
    apply (orders_parses hn hx.history hh).bind
    apply (orders_parses hn hx.update hu).bind
    apply (orders_parses hn hx.attained ha).bind
    apply (flags_parses hn hx.historyUpper).bind
    apply (flags_parses hn hx.bounded).bind
    apply (flags_parses hn hi).thenPure
    rfl
  rw [tokens_intercalate ts hp.clean]
  simpa using hp.run []

theorem roundTrip_eq {names : List String} {x : State} (hn : ValidNames names) (hx : Valid names x) :
    roundTrip names x = if fits names x then .ok x else .error countError := by
  unfold roundTrip emit
  split
  · rename_i h
    simp only [bind, Except.bind, StateT.run'_eq, parse_showState hn hx h]
    rfl
  · rfl

end TensorEngine.Core.Time

namespace TensorEngine.Core.Protocol.Post

open TensorEngine.Rules ScaleCodec TimeApi Time

variable {names : List String}

private theorem nonempty : Post name (· ≠ "") := by
  unfold name
  refine Post.skip fun _ => ?_
  refine Post.skip fun s => ?_
  split
  · exact Post.fail
  · exact Post.done (by simpa using ‹¬s.isEmpty = true›)

private theorem mono_valid : Post mono ValidMono := by
  unfold mono
  have hr : Post rat (fun _ => True) := ⟨fun _ => trivial⟩
  refine (nonempty.pair hr).bounded.bind fun l hl => ?_
  split
  · exact Post.fail
  · apply Post.done
    apply valid_build
    intro ha
    obtain ⟨p, hp, he⟩ := List.mem_map.mp ha
    exact (hl p hp).1 he

private theorem scale_valid : Post wfScale ValidScale := by
  unfold wfScale
  refine mono_valid.bounded.bounded.bind fun s hs => ?_
  split
  · exact Post.done ⟨by assumption, hs⟩
  · exact Post.fail

private theorem key_valid : Post (key names) (fun k => k.1 ∈ names) := by
  unfold key
  refine Post.skip fun n => ?_
  split
  · exact Post.fail
  · rename_i hn
    have hm : n ∈ names := by simpa using hn
    refine Post.skip fun t => ?_
    split
    · exact Post.done hm
    · exact Post.done hm
    · exact Post.fail

theorem orders_valid : Post (orders names) (ValidOrders names) := by
  unfold orders
  refine Post.skip fun n => ?_
  refine ((key_valid.pair scale_valid).repeated n).bind fun l hl => ?_
  split
  · exact Post.fail
  · apply Post.done
    intro q s he
    obtain ⟨p, hp, hs⟩ := Option.map_eq_some_iff.mp he
    have hq : p.1 = q := by simpa using List.find?_some hp
    rw [← hq, ← hs, mem_copies]
    exact hl p (List.mem_of_find?_eq_some hp)

private theorem flags_valid : Post (flags names) (ValidFlags names) := by
  unfold flags
  refine Post.skip fun n => ?_
  refine (key_valid.repeated n).bind fun l hl => ?_
  exact Post.done fun q hq => mem_copies.mpr (hl q (List.contains_iff_mem.mp hq))

theorem state_valid : Post (state names) (Valid names) := by
  unfold state
  refine orders_valid.bind fun _ hg => ?_
  refine orders_valid.bind fun _ hh => ?_
  refine orders_valid.bind fun _ hu => ?_
  refine orders_valid.bind fun _ ha => ?_
  refine flags_valid.bind fun _ hh' => ?_
  refine flags_valid.bind fun _ hb => ?_
  exact Post.skip fun _ => Post.done ⟨hg, hh, hu, ha, hh', hb⟩

private theorem optional_scale : Post (TimeApi.optional wfScale) ValidOpt := by
  unfold TimeApi.optional
  refine Post.skip fun ts => ?_
  split
  · apply Post.skip
    exact fun _ => Post.done (by simp [ValidOpt])
  · rw [← bind_pure_comp]
    exact scale_valid.bind fun s hs => Post.done (by simpa [ValidOpt] using hs)

private theorem step_valid : Post stepDesc ValidDesc := by
  unfold stepDesc
  refine Post.skip fun _ => Post.skip fun _ => Post.skip fun _ => ?_
  refine scale_valid.bind fun _ hm => ?_
  refine scale_valid.bind fun _ hs => ?_
  exact optional_scale.bind fun _ he => Post.done ⟨hm, hs, he⟩

private theorem param_valid : Post param (fun p => ValidDesc p.desc) := by
  unfold param
  refine step_valid.bind fun _ hd => ?_
  exact Post.skip fun _ => Post.skip fun _ => Post.skip fun _ => Post.done hd

theorem params_valid : Post params (fun table => ValidNames (table.map Prod.fst) ∧
    ∀ n ∈ table.map Prod.fst, ValidDesc ((table.lookup n).getD default).desc) := by
  unfold params
  refine Post.skip fun n => ?_
  refine ((nonempty.pair param_valid).repeated n).bind fun l hall => ?_
  split
  · exact Post.fail
  · rename_i hn
    apply Post.done
    refine ⟨⟨by simpa using hn, ?_⟩, ?_⟩
    · intro he
      obtain ⟨p, hp, he⟩ := List.mem_map.mp he
      exact (hall p hp).1 he
    · intro k hk
      cases he : l.lookup k with
      | none =>
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hk
        have := List.lookup_eq_none_iff.mp he p hp
        simp at this
      | some p =>
        obtain ⟨a, b, rfl, _⟩ := List.lookup_eq_some_iff.mp he
        exact (hall (k, p) (by simp)).2

end TensorEngine.Core.Protocol.Post
