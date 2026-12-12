/- Compaction keeps exactly the same order. Every successful round preserves the state codec's invariant. -/
import TensorEngine.Proofs.Core.TimeCodec
import TensorEngine.Proofs.Except

namespace TensorEngine.Core.Time

open TensorEngine.Rules

theorem join_idem (h g : Option Scale) : join (join h g) g = join h g := by
  rcases h with _ | a <;> rcases g with _ | b
  · rfl
  · simp [join, merge]
  · rfl
  · rw [join, merge]
    split
    · rename_i h
      rw [join, merge, ite_eq_left h]
    · dsimp only
      split
      · rename_i h
        rw [join, merge, ite_eq_left (by simp [h])]
      · have hb : b.all (· ∈ Scale.max a b) = true := by
          exact List.all_eq_true.mpr fun _ hg => decide_eq_true (List.mem_append_right _ hg)
        rw [join, merge, ite_eq_left (by simp [hb])]

variable {A : Finset String} {r : String → ℝ}

private theorem holds_true {e : Except String Bool} (h : holds e) : e = .ok true := by
  unfold holds at h
  split at h
  · rfl
  · contradiction

private theorem quickLe_sound {n : Nat} {s t : Scale} (h : quickLe n s t) (hr : ∀ a, 0 ≤ r a) :
    Scale.sval A r s ≤ Scale.sval A r t := by
  simp only [quickLe, Bool.and_eq_true, Bool.or_eq_true] at h
  obtain ⟨⟨hs, ht⟩, h⟩ := h
  rcases h with h | h
  · simp only [groupLe, List.all_eq_true, List.any_eq_true] at h
    simp [Scale.wf] at hs ht
    obtain ⟨g, hg, eg⟩ := Scale.exists_sval_eq (A := A) (r := r) hs.1
    obtain ⟨k, hk, h⟩ := h g hg
    obtain ⟨m, hm, em⟩ := Scale.exists_gval_eq (A := A) (r := r) (ht.2 k hk)
    obtain ⟨l, hl, hle⟩ := h m hm
    rw [eg]
    exact (Scale.gval_le hl).trans ((Exp.val_mono A r hr ((Exp.le_true_iff _ _).mp hle)).trans
      (em.symm.trans_le (Scale.le_sval hk)))
  · exact Scale.le_true (holds_true h.2) hr

private theorem sval_reduceTo (n : Nat) (s t : Scale) (hr : ∀ a, 0 ≤ r a) :
    Scale.sval A r (reduceTo n s t) = Scale.sval A r s := by
  unfold reduceTo
  split
  · rename_i h
    simp only [Bool.and_eq_true] at h
    exact le_antisymm (quickLe_sound h.1.2 hr) (quickLe_sound h.2 hr)
  · rfl

theorem sval_compact (s : Scale) (hr : ∀ a, 0 ≤ r a) : Scale.sval A r (compact s) = Scale.sval A r s := by
  dsimp only [compact]
  split_ifs <;> simp only [sval_reduceTo _ _ _ hr]

private theorem sval_sublist {x y : Scale} (hx : x ≠ []) (hs : x ⊆ y) :
    Scale.sval A r x ≤ Scale.sval A r y := by
  obtain ⟨g, hg, he⟩ := Scale.exists_sval_eq (A := A) (r := r) hx
  exact he.trans_le (Scale.le_sval (hs hg))

/-- The order stored for two present readings is their exact maximum on every nonnegative ray. -/
theorem sval_merge {x u : Scale} (hx : x.wf) (hu : u.wf) (hr : ∀ a, 0 ≤ r a) :
    Scale.sval A r (merge x u) = max (Scale.sval A r x) (Scale.sval A r u) := by
  have hn : u ≠ [] := by
    rintro rfl
    contradiction
  unfold merge
  split
  · rename_i h
    apply (max_eq_left _).symm
    rw [Bool.or_eq_true] at h
    rcases h with h | h
    · exact sval_sublist hn (fun _ hg => of_decide_eq_true (List.all_eq_true.mp h _ hg))
    · exact quickLe_sound h hr
  · dsimp only
    split
    · rw [sval_compact _ hr, Scale.sval_max hx hu]
    · exact Scale.sval_max hx hu

def ValidOpt (x : Option Scale) : Prop := ∀ s, x = some s → ValidScale s

structure ValidDesc (d : StepDesc) : Prop where
  mu : ValidScale d.mu
  sized : ValidScale d.sized
  eps : ValidOpt d.eps

namespace ValidScale

variable {x y : Scale}

theorem some (hx : ValidScale x) : ValidOpt (Option.some x) := by
  rintro _ h
  cases h
  exact hx

theorem max (hx : ValidScale x) (hy : ValidScale y) : ValidScale (Scale.max x y) := by
  refine ⟨Scale.wf_max hx.1 hy.1, fun g hg => ?_⟩
  exact (List.mem_append.mp hg).elim (hx.2 g) (hy.2 g)

theorem add (hx : ValidScale x) (hy : ValidScale y) : ValidScale (Scale.add x y) := by
  refine ⟨Scale.wf_add hx.1 hy.1, fun g hg m hm => ?_⟩
  obtain ⟨a, ha, h⟩ := List.mem_flatMap.mp hg
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp h
  obtain ⟨p, hp, h⟩ := List.mem_flatMap.mp hm
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp h
  exact valid_build (by simp [(hx.2 _ ha _ hp).2, (hy.2 _ hb _ hq).2]) _

theorem min (hx : ValidScale x) (hy : ValidScale y) : ValidScale (Scale.min x y) := by
  refine ⟨Scale.wf_min hx.1 hy.1, fun g hg m hm => ?_⟩
  obtain ⟨a, ha, h⟩ := List.mem_flatMap.mp hg
  obtain ⟨b, hb, rfl⟩ := List.mem_map.mp h
  exact (List.mem_append.mp hm).elim (hx.2 a ha m) (hy.2 b hb m)

theorem neg (hx : ValidScale x) : ValidScale (Scale.neg x) := by
  have single : ∀ g, ValidScale [g] → ValidScale (g.map fun m => [Exp.neg m]) := by
    intro g hg
    refine ⟨Scale.wf_neg hg.1, fun a ha m hm => ?_⟩
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp ha
    rw [List.mem_singleton.mp hm]
    exact valid_build (hg.2 g (by simp) p hp).2 _
  induction x using Scale.neg.induct with
  | case1 => exact hx
  | case2 => exact single _ hx
  | case3 g h s ih =>
    simp [ValidScale, Scale.wf] at hx
    apply ValidScale.min
    · exact single g (by simpa [ValidScale, Scale.wf] using And.intro hx.1.1 hx.2.1)
    · exact ih (by simpa [ValidScale, Scale.wf] using And.intro hx.1.2 hx.2.2)

theorem one : ValidScale [[Exp.one]] := ⟨rfl, by simp [ValidMono, Exp.axes, Exp.one, Exp.normalize, Exp.build,
  Exp.sortAxes]⟩

theorem sub (hx : ValidScale x) (hy : ValidScale y) : ValidScale (Scale.sub x y) := hx.add hy.neg

theorem smul (hx : ValidScale x) (k : Rat) : ValidScale (Scale.smul k x) := by
  refine ⟨Scale.wf_smul _ hx.1, ?_⟩
  have h : ∀ c y, ValidScale y → ∀ g ∈ Scale.scaleBy c y, ∀ m ∈ g, ValidMono m := by
    intro c y hy g hg m hm
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp hg
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hm
    exact valid_build (hy.2 a ha p hp).2 _
  unfold Scale.smul
  split
  · simp only [List.mem_singleton, forall_eq]
    exact ⟨rfl, by simp [Exp.axes, Exp.one]⟩
  · split
    · exact h _ _ hx
    · exact h _ _ hx.neg

private theorem reduceTo (hx : ValidScale x) (n : Nat) (y : Scale) : ValidScale (Time.reduceTo n x y) := by
  unfold Time.reduceTo
  split
  · rename_i h
    simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
    have hw := h.1.2
    simp only [quickLe, Bool.and_eq_true] at hw
    refine ⟨hw.1.1, fun g hg m hm => ?_⟩
    obtain ⟨g', hg', hm'⟩ := List.mem_flatten.mp (h.1.1.2 m (List.mem_flatten.mpr ⟨g, hg, hm⟩))
    exact hx.2 g' hg' m hm'
  · exact hx

theorem compact (hx : ValidScale x) : ValidScale (Time.compact x) := by
  dsimp only [Time.compact]
  split_ifs <;> repeat' first | assumption | apply ValidScale.reduceTo

theorem maybeCompact (hx : ValidScale x) (b : Bool) : ValidScale (if b then x else Time.compact x) := by
  split
  · exact hx
  · exact hx.compact

theorem merge (hx : ValidScale x) (hy : ValidScale y) : ValidScale (Time.merge x y) := by
  unfold Time.merge
  split
  · exact hx
  · dsimp only
    split
    · exact (hx.max hy).compact
    · exact hx.max hy

end ValidScale

theorem valid_none : ValidOpt none := by simp [ValidOpt]

theorem ValidOpt.join {a b : Option Scale} (ha : ValidOpt a) (hb : ValidOpt b) : ValidOpt (Time.join a b) := by
  cases a with
  | none => exact hb
  | some x =>
    cases b with
    | none => exact ha
    | some y =>
      exact ((ha x rfl).merge (hb y rfl)).some

/-- Uncompacted formula at one ray. The damping correction vanishes wherever the top is the reading itself. -/
noncomputable def stepValue (v : Scale → ℝ) (d : StepDesc) (h : Option Scale) (g : Scale) : ℝ :=
  let seen := h.elim (v g) (fun s => max (v s) (v g))
  let z := if d.degree ≥ 0 && d.damped.all (0 ≤ ·) then seen else v g
  let base := fun a => v d.mu + d.degree * (a - v d.sized)
  match d.eps with
  | none => base z
  | some e =>
    if d.degree < 0 then
      if d.matched then base (v e) else base (v e) + (seen - v e)
    else match d.damped with
      | none => base z
      | some δ => base (max z (v e)) + δ * (z - max z (v e))

private theorem steady_value {d : StepDesc} {g : Scale} (hd : ValidDesc d) (hg : ValidScale g)
    (hr : ∀ a, 0 ≤ r a) :
    ValidOpt (some (steadyUpdate d g)) ∧ Scale.sval A r (steadyUpdate d g) =
      Scale.sval A r d.mu + d.degree * (Scale.sval A r g - Scale.sval A r d.sized) := by
  have hw := hg.sub hd.sized
  unfold steadyUpdate
  refine ⟨((hd.mu.add (hw.smul _)).maybeCompact _).some, ?_⟩
  dsimp only
  split <;> simp only [sval_compact _ hr, Scale.sval_add hd.mu.1 (Scale.wf_smul _ hw.1),
    Scale.sval_smul _ hw.1, Scale.sval_sub hg.1 hd.sized.1]

private theorem damped_value {d : StepDesc} {g e : Scale} {δ : Rat} (hd : ValidDesc d) (hg : ValidScale g)
    (he : ValidScale e) (hr : ∀ a, 0 ≤ r a) :
    let v := Scale.sval A r
    ValidOpt (some (dampedUpdate d g e δ)) ∧ v (dampedUpdate d g e δ) =
      v d.mu + d.degree * (max (v g) (v e) - v d.sized) + δ * (v g - max (v g) (v e)) := by
  have ht := hg.merge he
  have ha := ht.sub hd.sized
  have hu := hd.mu.add (ha.smul d.degree)
  have hw := hg.sub he
  have hb := ValidScale.one.min hw
  refine ⟨(hu.add (hb.smul _)).compact.some, ?_⟩
  dsimp only [dampedUpdate]
  rw [sval_compact _ hr, Scale.sval_add hu.1 (Scale.wf_smul _ hb.1),
    Scale.sval_add hd.mu.1 (Scale.wf_smul _ ha.1), Scale.sval_smul _ ha.1, Scale.sval_sub ht.1 hd.sized.1,
    sval_merge hg.1 he.1 hr, Scale.sval_smul _ hb.1, Scale.sval_min ValidScale.one.1 hw.1,
    Scale.sval_sub hg.1 he.1]
  have zero : Scale.sval A r [[Exp.one]] = 0 := by simp [Scale.sval, Scale.gval]
  rw [zero]
  rcases le_total (Scale.sval A r g) (Scale.sval A r e) with h | h
  · rw [max_eq_right h, min_eq_right (sub_nonpos.mpr h)]
  · rw [max_eq_left h, sub_self, min_eq_left (sub_nonneg.mpr h)]

private theorem seen_value {g : Scale} {h : Option Scale} (hg : ValidScale g) (hh : ValidOpt h)
    (hr : ∀ a, 0 ≤ r a) :
    let v := Scale.sval A r
    ValidScale (h.elim g (merge · g)) ∧ v (h.elim g (merge · g)) = h.elim (v g) (fun s => max (v s) (v g)) := by
  cases h with
  | none => exact ⟨hg, rfl⟩
  | some s => exact ⟨(hh s rfl).merge hg, sval_merge (hh s rfl).1 hg.1 hr⟩

private theorem leMax_value {e g : Scale} {h : Option Scale} (hg : ValidScale g) (hh : ValidOpt h)
    (hr : ∀ a, 0 ≤ r a) (he : leMax e g h = .ok true) :
    Scale.sval A r e ≤ Scale.sval A r (h.elim g (merge · g)) := by
  unfold leMax at he
  obtain ⟨b, hb, he⟩ := bind_ok he
  cases h with
  | none =>
    cases b
    · cases he
    · exact Scale.le_true hb hr
  | some s =>
    change Scale.sval A r e ≤ Scale.sval A r (merge s g)
    rw [sval_merge (hh s rfl).1 hg.1 hr]
    cases b
    · rw [max_comm, ← Scale.sval_max hg.1 (hh s rfl).1]
      exact Scale.le_true he hr
    · exact (Scale.le_true hb hr).trans (le_max_right _ _)

private theorem order_spec {d : StepDesc} {g h u : Option Scale} (hd : ValidDesc d)
    (hg : ValidOpt g) (hh : ValidOpt h) (hr : ∀ a, 0 ≤ r a) (he : stepOrder d g h = .ok u) :
    ValidOpt u ∧ u.map (Scale.sval A r) = g.map (stepValue (Scale.sval A r) d h) := by
  cases g with
  | none =>
    cases he
    exact ⟨valid_none, rfl⟩
  | some g =>
    have hv := hg g rfl
    obtain ⟨hh', ev⟩ := seen_value (A := A) hv hh hr
    let z := if d.degree ≥ 0 && d.damped.all (0 ≤ ·) then h.elim g (merge · g) else g
    have hz : ValidScale z := by
      unfold z
      split <;> assumption
    have base := steady_value (A := A) hd hz hr
    unfold stepOrder at he
    simp only at he
    simp only [Option.map_some, stepValue, ← ev, ← apply_ite (Scale.sval A r)]
    cases heps : d.eps with
    | none =>
      simp only [heps, ite_self] at he
      cases he
      exact ⟨base.1, congrArg some base.2⟩
    | some e =>
      have he' := hd.eps e heps
      simp only [heps] at he
      by_cases hn : d.degree < 0
      · simp only [hn, ↓reduceIte] at he ⊢
        have ha := he'.sub hd.sized
        have hc := hd.mu.add (ha.smul d.degree)
        cases hm : d.matched <;> simp only [hm, Bool.false_eq_true, ↓reduceIte] at he ⊢ <;> cases he
        · refine ⟨(hc.add (hh'.sub he')).compact.some, ?_⟩
          rw [Option.map_some, sval_compact _ hr, Scale.sval_add hc.1 (hh'.sub he').1,
            Scale.sval_add hd.mu.1 (ha.smul _).1, Scale.sval_smul _ ha.1, Scale.sval_sub he'.1 hd.sized.1,
            Scale.sval_sub hh'.1 he'.1]
        · refine ⟨hc.compact.some, ?_⟩
          rw [Option.map_some, sval_compact _ hr, Scale.sval_add hd.mu.1 (ha.smul _).1,
            Scale.sval_smul _ ha.1, Scale.sval_sub he'.1 hd.sized.1]
      · simp only [hn, ↓reduceIte] at he ⊢
        cases hδ : d.damped with
        | none =>
          simp only [hδ] at he
          cases he
          unfold z at base
          rw [hδ] at base
          exact ⟨base.1, congrArg some base.2⟩
        | some δ =>
          simp only [hδ] at he
          have hdamp := damped_value (A := A) (δ := δ) hd hz he' hr
          unfold z at base hdamp
          rw [hδ] at base hdamp
          split at he <;> rename_i hcarry
          all_goals
            simp only [hcarry, Bool.false_eq_true, ↓reduceIte] at base hdamp ⊢
            obtain ⟨b, hb, he⟩ := bind_ok he
            cases b <;> cases he
            · exact ⟨hdamp.1, congrArg some hdamp.2⟩
            · first
              | rw [max_eq_left (leMax_value hv hh hr hb)]
              | rw [max_eq_left (Scale.le_true hb hr)]
              simpa using And.intro base.1 (congrArg some base.2)

/-- A successful step, including its compacted damping correction, has the uncompacted formula's value. -/
theorem sval_stepOrder {d : StepDesc} {g h u : Option Scale} (hd : ValidDesc d)
    (hg : ValidOpt g) (hh : ValidOpt h) (hr : ∀ a, 0 ≤ r a) (he : stepOrder d g h = .ok u) :
    u.map (Scale.sval A r) = g.map (stepValue (Scale.sval A r) d h) :=
  (order_spec hd hg hh hr he).2

private theorem valid_key {p : Param} {k : Nat} {r : Key → Option Scale} {x : State}
    {up : Bool} {q : Key} {s : Step} (hp : ValidDesc p.desc) (hr : ValidOpt (r q)) (hx : ValidOpt (x.history q))
    (he : stepKey p k r x up q = .ok s) : ValidOpt s.update ∧ ValidOpt s.read := by
  let g0 := if reads p k then r (q.1, 0) else none
  let g := g0.bind fun _ => r q
  have hg : ValidOpt g := by
    unfold g
    cases g0 with
    | none => exact valid_none
    | some => exact hr
  unfold stepKey at he
  dsimp only at he
  generalize he0 : (if reads p k then r (q.1, 0) else none) = t at he
  have ht : t.bind (fun _ => r q) = g := by rw [← he0]
  rw [ht] at he
  split at he
  · cases he
    exact ⟨hp.mu.some, hg⟩
  · obtain ⟨u, hu, he⟩ := bind_ok he
    have hv := (order_spec (A := ∅) (r := fun _ => 0) hp hg hx (fun _ => le_rfl) hu).1
    cases hge : g with
    | none =>
      rw [hge] at he
      cases he
      exact ⟨hv, valid_none⟩
    | some a =>
      rw [hge] at he hg
      cases he
      exact ⟨hv, hg⟩

variable {names : List String} {x y : State} {ps : String → Param} {r : Key → Option Scale}
    {k : Nat} {up : String → Bool}

theorem valid_zero (names : List String) : Valid names State.zero := by
  constructor <;> simp [ValidOrders, ValidFlags, State.zero]

private theorem ValidOrders.atKey {q : Key} (hf : ValidOrders names r) : ValidOpt (r q) :=
  fun _ hs => (hf _ _ hs).2

private theorem ValidOrders.put {q : Key} {v : Option Scale} (hf : ValidOrders names r)
    (hq : q ∈ copies names) (hv : ValidOpt v) : ValidOrders names (Time.put r q v) := by
  intro a s hs
  unfold Time.put at hs
  split at hs
  · subst a
    exact ⟨hq, hv _ hs⟩
  · exact hf _ _ hs

private theorem ValidFlags.put {f : Key → Bool} {q : Key} {b : Bool} (hf : ValidFlags names f)
    (hq : q ∈ copies names) : ValidFlags names (Time.put f q b) := by
  intro a ha
  unfold Time.put at ha
  split at ha
  · subst a
    exact hq
  · exact hf _ ha

private theorem valid_absorb {s : Step} {q : Key} (hx : Valid names x) (hy : Valid names y)
    (hq : q ∈ copies names) (hu : ValidOpt s.update) (hr : ValidOpt s.read) :
    Valid names (absorb x s y q) := by
  refine ⟨hy.grown.put hq (hx.grown.atKey.join hu), hy.history.put hq (hx.history.atKey.join hr),
    hy.update.put hq hu, hy.attained.put hq (hx.attained.atKey.join ?_), hy.historyUpper.put hq, hy.bounded.put hq⟩
  split
  · exact hu
  · exact valid_none

private theorem valid_fold {f : State → Key → Except String State} {qs : List Key} (hx : Valid names x)
    (hf : ∀ a b q, q ∈ qs → Valid names a → f a q = .ok b → Valid names b)
    (he : qs.foldlM f x = .ok y) : Valid names y := by
  induction qs generalizing x with
  | nil =>
    cases he
    exact hx
  | cons q qs ih =>
    rw [List.foldlM] at he
    obtain ⟨a, ha, he⟩ := bind_ok he
    exact ih (hf _ _ _ (by simp) hx ha) (fun _ _ _ h => hf _ _ _ (List.mem_cons_of_mem _ h)) he

/-- All rounds, not only those in the staircase class. -/
theorem valid_round (hp : ∀ n ∈ names, ValidDesc (ps n).desc) (hr : ValidOrders names r)
    (hx : Valid names x) (he : round ps names k r up x = .ok y) : Valid names y := by
  unfold round at he
  obtain ⟨a, ha, he⟩ := bind_ok he
  obtain ⟨over, _, he⟩ := bind_ok he
  split at he
  · cases he
    refine valid_fold ?_ ?_ ha
    · exact ⟨hx.grown, hx.history, (valid_zero names).update, hx.attained, hx.historyUpper,
        (valid_zero names).bounded⟩
    · intro a b q hq hv hs
      obtain ⟨s, hstep, hb⟩ := bind_ok hs
      cases hb
      obtain ⟨hu, hr⟩ := valid_key (hp _ (mem_copies.mp hq)) hr.atKey hx.history.atKey hstep
      exact valid_absorb hx hv hq hu hr
  · contradiction

open Protocol ScaleCodec TimeApi

/-- An output of a protocol parser, on any input with any unconsumed suffix. -/
def Parsed {α : Type} (p : Parser α) (a : α) : Prop :=
  ∃ ts rest, p.run ts = .ok (a, rest)

namespace Parsed

variable {α β : Type} {p : Parser α} {a : α} {b : β}

private theorem bind {f : α → Parser β} (h : Parsed (p >>= f) b) : ∃ a, Parsed p a ∧ Parsed (f a) b := by
  obtain ⟨ts, rest, he⟩ := h
  rw [StateT.run_bind] at he
  obtain ⟨⟨a, us⟩, ha, hb⟩ := bind_ok he
  exact ⟨a, ⟨ts, us, ha⟩, ⟨us, rest, hb⟩⟩

private theorem done {a' : α} (h : Parsed (pure a') a) : a = a' := by
  obtain ⟨ts, rest, he⟩ := h
  cases he
  rfl

private theorem fail {e : String} (h : Parsed (throw e) a) : False := by
  obtain ⟨ts, rest, he⟩ := h
  contradiction

private theorem repeated {l : List α} {n : Nat} (h : Parsed (repeatP p n) l) : ∀ a ∈ l, Parsed p a := by
  induction n generalizing l with
  | zero =>
    rw [h.done]
    simp
  | succ n ih =>
    rw [repeatP] at h
    obtain ⟨x, hx, tail⟩ := h.bind
    obtain ⟨xs, hxs, he⟩ := tail.bind
    rw [he.done]
    exact List.forall_mem_cons.mpr ⟨hx, ih hxs⟩

private theorem nonempty {s : String} (h : Parsed name s) : s ≠ "" := by
  unfold name at h
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨s', _, h⟩ := h.bind
  split at h
  · exact h.fail.elim
  · rename_i hs
    rw [h.done]
    simpa using hs

private theorem scale_valid {s : Scale} (h : Parsed wfScale s) : ValidScale s := by
  unfold wfScale at h
  obtain ⟨s', hu, h⟩ := h.bind
  split at h
  · rw [h.done]
    refine ⟨by assumption, fun g hg m hm => ?_⟩
    unfold scale at hu
    obtain ⟨_, _, hu⟩ := hu.bind
    obtain ⟨_, _, hv⟩ := (hu.repeated g hg).bind
    have hw := hv.repeated m hm
    unfold mono at hw
    obtain ⟨_, _, hw⟩ := hw.bind
    obtain ⟨l, hl, hw⟩ := hw.bind
    split at hw
    · exact hw.fail.elim
    · rw [hw.done]
      apply valid_build
      intro ha
      obtain ⟨p, hp, he⟩ := List.mem_map.mp ha
      obtain ⟨_, hn, h⟩ := (hl.repeated p hp).bind
      obtain ⟨_, _, h⟩ := h.bind
      rw [h.done] at he
      exact hn.nonempty he
  · exact h.fail.elim

private theorem key_valid {k : Key} (hk : Parsed (key names) k) : k.1 ∈ names := by
  unfold key at hk
  obtain ⟨n, _, hk⟩ := hk.bind
  split at hk
  · exact hk.fail.elim
  · rename_i hn
    obtain ⟨_, _, hk⟩ := hk.bind
    split at hk
    · rw [hk.done]
      simpa using hn
    · rw [hk.done]
      simpa using hn
    · exact hk.fail.elim

theorem orders_valid (h : Parsed (orders names) r) : ValidOrders names r := by
  unfold orders at h
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨l, hl, h⟩ := h.bind
  split at h
  · exact h.fail.elim
  · rw [h.done]
    intro q s he
    obtain ⟨p, hp, hs⟩ := Option.map_eq_some_iff.mp he
    have hq : p.1 = q := by simpa using List.find?_some hp
    obtain ⟨k, hk, h⟩ := (hl.repeated p (List.mem_of_find?_eq_some hp)).bind
    obtain ⟨u, hu, h⟩ := h.bind
    rw [← hq, ← hs, h.done, mem_copies]
    exact ⟨hk.key_valid, hu.scale_valid⟩

private theorem flags_valid {f : Key → Bool} (h : Parsed (flags names) f) : ValidFlags names f := by
  unfold flags at h
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨l, hl, h⟩ := h.bind
  rw [h.done]
  intro q hq
  exact mem_copies.mpr (hl.repeated q (List.contains_iff_mem.mp hq)).key_valid

theorem state_valid (h : Parsed (state names) x) : Valid names x := by
  unfold state at h
  obtain ⟨_, hg, h⟩ := h.bind
  obtain ⟨_, hh, h⟩ := h.bind
  obtain ⟨_, hu, h⟩ := h.bind
  obtain ⟨_, ha, h⟩ := h.bind
  obtain ⟨_, hh', h⟩ := h.bind
  obtain ⟨_, hb, h⟩ := h.bind
  obtain ⟨_, _, h⟩ := h.bind
  rw [h.done]
  exact ⟨hg.orders_valid, hh.orders_valid, hu.orders_valid, ha.orders_valid, hh'.flags_valid, hb.flags_valid⟩

private theorem optional_some (h : Parsed (TimeApi.optional p) (some a)) : Parsed p a := by
  unfold TimeApi.optional at h
  obtain ⟨_, _, h⟩ := h.bind
  split at h
  · obtain ⟨_, _, h⟩ := h.bind
    cases h.done
  · rw [← bind_pure_comp] at h
    obtain ⟨_, ha, h⟩ := h.bind
    cases h.done
    exact ha

private theorem param_valid {p : Param} (h : Parsed param p) : ValidDesc p.desc := by
  unfold param at h
  obtain ⟨_, hd, h⟩ := h.bind
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨_, _, h⟩ := h.bind
  unfold stepDesc at hd
  obtain ⟨_, _, hd⟩ := hd.bind
  obtain ⟨_, _, hd⟩ := hd.bind
  obtain ⟨_, _, hd⟩ := hd.bind
  obtain ⟨_, hm, hd⟩ := hd.bind
  obtain ⟨_, hs, hd⟩ := hd.bind
  obtain ⟨_, he, hd⟩ := hd.bind
  rw [h.done, hd.done]
  refine ⟨hm.scale_valid, hs.scale_valid, fun s hs => ?_⟩
  dsimp only at hs
  rw [hs] at he
  exact he.optional_some.scale_valid

theorem params_valid {table : List (String × Param)} (h : Parsed params table) :
    ValidNames (table.map Prod.fst) ∧ ∀ n ∈ table.map Prod.fst, ValidDesc ((table.lookup n).getD default).desc := by
  unfold params at h
  obtain ⟨_, _, h⟩ := h.bind
  obtain ⟨l, hl, h⟩ := h.bind
  split at h
  · exact h.fail.elim
  · rename_i hn
    rw [h.done]
    have hall : ∀ a ∈ l, a.1 ≠ "" ∧ ValidDesc a.2.desc := by
      intro a ha
      obtain ⟨_, hn, h⟩ := (hl.repeated a ha).bind
      obtain ⟨_, hp, h⟩ := h.bind
      rw [h.done]
      exact ⟨hn.nonempty, hp.param_valid⟩
    refine ⟨⟨by simpa using hn, ?_⟩, ?_⟩
    · intro he
      obtain ⟨p, hp, he⟩ := List.mem_map.mp he
      exact (hall p hp).1 he
    · intro n hn
      cases he : l.lookup n with
      | none =>
        obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hn
        have := List.lookup_eq_none_iff.mp he p hp
        simp at this
      | some p =>
        obtain ⟨a, b, rfl, _⟩ := List.lookup_eq_some_iff.mp he
        exact (hall (n, p) (by simp)).2

end Parsed

/-- On every successful round with parsed inputs, not merely on normal-form histories. -/
theorem round_roundTrip {table : List (String × Param)} (ht : Parsed params table)
    (hr : Parsed (orders (table.map Prod.fst)) r) (hx : Parsed (state (table.map Prod.fst)) x)
    (he : round (fun n => (table.lookup n).getD default) (table.map Prod.fst) k r up x = .ok y) :
    roundTrip (table.map Prod.fst) y = .ok y := by
  obtain ⟨hn, hp⟩ := ht.params_valid
  exact roundTrip_eq hn (valid_round hp hr.orders_valid hx.state_valid he)

end TensorEngine.Core.Time
