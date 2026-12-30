/- In one layer, local slice facts negate the entire tensor. `Through` lets us take a union of
   flips without changing any other slot, both at joint carries and at the final sum of writes. -/
import TensorEngine.Proofs.Core.DepthKernel
import TensorEngine.Proofs.Core.Slices

noncomputable section

namespace TensorEngine.Core.DepthTie

open Dependence Slices

abbrev Params := String → Nat → Value
abbrev State := String → Value

def twist (θ : Params) (l : Nat) (ps : List String) : Params :=
  fun p m => if m = l ∧ p ∈ ps then -θ p m else θ p m

theorem twist_nil (θ : Params) (l : Nat) : twist θ l [] = θ := by
  funext q m
  simp [twist]

variable {ns : List Node} {cs : List Carry} {c : Carry} {n : Node}
  {l i : Nat} {ids : List Nat} {ps : List String} {f : Nat → Nat → Op}

/-- State before the next op in this layer; `s` includes the carried stream and all external inputs. -/
def layer (ns : List Node) (cs : List Carry) (f : Nat → Nat → Op) (l : Nat) (ids : List Nat)
    (θ : Params) (s : State) : State :=
  exec ns cs f θ (ids.map (Step.op · l)) s

/-- Independence extends to changing any subset of the listed copies. -/
private theorem off {t : String}
    (hn : ∀ p ∈ ps, ∃ n, t ∈ n.ins ∧ Independent.{0, 0} ns cs n p)
    {θ θ' : Params} (same : ∀ q m, m = l → q ∉ ps → θ q m = θ' q m)
    (other : ∀ q m, m ≠ l → θ q m = θ' q m)
    {s : State} : layer ns cs f l ids θ s t = layer ns cs f l ids θ' s t := by
  induction ps generalizing θ with
  | nil =>
    have : θ = θ' := by
      funext q m
      by_cases h : m = l
      · exact same q m h (by simp)
      · exact other q m h
    rw [this]
  | cons p ps ih =>
    let η : Params := fun q m => if (q, m) = (p, l) then θ' q m else θ q m
    have eq : ∀ q m, (q, m) ≠ (p, l) → θ q m = η q m := fun q m h => by simp only [η, ite_eq_right h]
    obtain ⟨n, ht, ind⟩ := hn p List.mem_cons_self
    have h := ind f θ η (ids.map (Step.op · l)) s
    trans layer ns cs f l ids η s t
    · by_cases own : ∃ c ∈ cs, p ∈ c.own
      · exact h.1 own l ⟨[], _, rfl, by simp, by simp [NoCarry]⟩ eq t ht
      · push Not at own
        exact h.2 own (fun q m hq => eq q m (by simp [hq])) t ht
    · apply ih (fun q hq => hn q (List.mem_cons_of_mem _ hq))
      · intro q m hm hq
        by_cases he : q = p
        · simp [η, he, hm]
        · simpa [η, he] using same q m hm (by simp [he, hq])
      · intro q m hm
        simpa [η, hm] using other q m hm

private theorem erased {j : Nat} {t : String} (ht : n.ins[j]? = some t) (hne : j ≠ i) :
    t ∈ (without n i).ins := by
  apply List.mem_iff_getElem?.mpr
  rcases lt_or_gt_of_ne hne with h | h
  · exact ⟨j, (List.getElem?_eraseIdx_of_lt h).trans ht⟩
  · refine ⟨j - 1, ?_⟩
    rw [without, List.getElem?_eraseIdx_of_ge (by omega : i ≤ j - 1), Nat.sub_add_cancel (by omega), ht]

def inputs (ns : List Node) (cs : List Carry) (f : Nat → Nat → Op) (l : Nat) (ids : List Nat)
    (n : Node) (θ : Params) (s : State) : List Value := n.ins.map (layer ns cs f l ids θ s)

/-- A family with a local flip at each listed slot can be flipped simultaneously. Membership in
    the union, not the number of occurrences, determines the sign of a draw. -/
theorem together {is : List Nat} {good : String → Prop}
    (h : ∀ i ∈ is, ∃ qs, (∀ p ∈ qs, good p) ∧ Through.{0, 0} ns cs n i qs ∧
      ∀ f, Bound ns f → ∀ θ s, (inputs ns cs f l ids n (twist θ l qs) s).getD i 0 =
        -(inputs ns cs f l ids n θ s).getD i 0) :
    ∃ ps, (∀ p ∈ ps, good p ∧ n.param ≠ some p ∧ Drawn ns p) ∧
      ∀ f, Bound ns f → ∀ θ s i, (inputs ns cs f l ids n (twist θ l ps) s).getD i 0 =
        if i ∈ is then -(inputs ns cs f l ids n θ s).getD i 0 else (inputs ns cs f l ids n θ s).getD i 0 := by
  choose! qs hgood hth hneg using h
  let ps := is.flatMap qs
  refine ⟨ps, fun p hp => ?_, fun f hf θ s i => ?_⟩
  · obtain ⟨i, hi, hq⟩ := List.mem_flatMap.mp hp
    exact ⟨hgood i hi p hq, (hth i hi p hq).1, (hth i hi p hq).2.2⟩
  let keep := if i ∈ is then qs i else []
  have sub : ∀ p ∈ keep, p ∈ ps := by
    intro p hp
    unfold keep at hp
    split at hp
    · exact List.mem_flatMap.mpr ⟨i, by assumption, hp⟩
    · contradiction
  trans (inputs ns cs f l ids n (twist θ l keep) s).getD i 0
  · simp only [inputs, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases ht : n.ins[i]? with
    | none => rfl
    | some t =>
      change layer _ _ _ _ _ _ _ _ = layer _ _ _ _ _ _ _ _
      let rest := ps.filter fun p => !keep.contains p
      refine off (ps := rest) ?_ (fun q m hm hq => ?_) (fun q m hm => by simp [twist, hm])
      · intro p hp
        obtain ⟨hm, hk⟩ := List.mem_filter.mp hp
        obtain ⟨j, hj, hq⟩ := List.mem_flatMap.mp hm
        have hne : i ≠ j := by
          intro he
          subst j
          simp [keep, hj, hq] at hk
        exact ⟨without n j, erased ht hne, (hth j hj p hq).2.1⟩
      by_cases hk : q ∈ keep
      · simp [twist, hk, sub q hk]
      · have : q ∉ ps := fun hp => hq (by simp [rest, hk, hp])
        simp [twist, hk, this]
  · by_cases hi : i ∈ is
    · simpa only [keep, hi, ↓reduceIte] using hneg i hi f hf θ s
    · simp [keep, hi, twist_nil]

/-- A path from a block-local parameter, stopping at stream starts. -/
inductive LocalPath (ns : List Node) (cs : List Carry) (c : Carry) : String → Prop
  | own {n : Node} {p : String} : n ∈ ns → (∀ d ∈ cs, d.start ≠ n.out) → n.param = some p →
      p ∈ c.own → LocalPath ns cs c n.out
  | read {n : Node} {t : String} : n ∈ ns → (∀ d ∈ cs, d.start ≠ n.out) → t ∈ n.ins →
      LocalPath ns cs c t → LocalPath ns cs c n.out

/-- Topological order at a read: an external input, or its producer in this layer with no intervening
    overwrite. The prefix at the producer must in turn supply its inputs. -/
inductive Ready (ns : List Node) (cs : List Carry) (c : Carry) : List Nat → String → Prop
  | external {ids t} : ¬LocalPath ns cs c t → Ready ns cs c ids t
  | op {a b : List Nat} {i : Nat} {n : Node} : ns[i]? = some n →
      (∀ m ∈ ns, m.out = n.out → m = n) →
      (∀ j ∈ b, ∀ m, ns[j]? = some m → m.out ≠ n.out) →
      (∀ t ∈ n.ins, Ready ns cs c a t) → Ready ns cs c (a ++ i :: b) n.out

private theorem at_producer (hr : Ready ns cs c ids n.out) (hn : n ∈ ns) (hp : LocalPath ns cs c n.out) :
    ∃ a i, ns[i]? = some n ∧ (∀ t ∈ n.ins, Ready ns cs c a t) ∧
      ∀ f θ s, layer ns cs f l ids θ s n.out = f i l (n.param.map (θ · l)) (inputs ns cs f l a n θ s) := by
  generalize he : n.out = t at hr
  cases hr with
  | external h => exact (h (he ▸ hp)).elim
  | @op a b i m hm uniq free earlier =>
    obtain rfl := uniq n hn he
    refine ⟨a, i, hm, earlier, fun f θ s => ?_⟩
    have skip : ∀ v, layer ns cs f l b θ v n.out = v n.out := by
      intro v
      induction b generalizing v with
      | nil => rfl
      | cons j b ih =>
        simp only [layer, List.map_cons, exec, List.foldl_cons]
        unfold layer exec at ih
        rw [ih (fun j hj => free j (List.mem_cons_of_mem _ hj))]
        cases hj : ns[j]? with
        | none => simp [run, hj]
        | some u => simp [run, hj, (free j List.mem_cons_self u hj).symm]
    change exec _ _ _ _ _ _ _ = _
    simp only [List.map_append, List.map_cons, exec, List.foldl_append, List.foldl_cons]
    unfold layer exec at skip
    rw [skip]
    simp [run, hm, inputs, layer, exec]

private theorem joint_slot {k : Nat} {ss : List (Nat × Nat)} {ch : List (Nat × List String × Nat)}
    (h : JointOk.{0, 0} ns cs n k ss ch) (hi : i ∈ List.range n.ins.length) :
    ∃ ax g t, ((i, ax), g) ∈ ss.zip ch ∧ n.ins[i]? = some t := by
  have ht := List.getElem?_eq_getElem (List.mem_range.mp hi : i < n.ins.length)
  rw [← h.2.1, ← List.map_fst_zip (l₂ := ch) (le_of_eq h.2.2.1.symm)] at hi
  rw [List.map_map] at hi
  obtain ⟨⟨⟨j, ax⟩, g⟩, hm, rfl⟩ := List.mem_map.mp hi
  exact ⟨ax, g, _, hm, ht⟩

private theorem local_path {t : String} {k b : Nat} (h : Sliced.{0, 0} ns cs t k ps b)
    (hp : ∀ p ∈ ps, p ∈ c.own) : LocalPath ns cs c t := by
  induction h with
  | own hn hs _ _ he _ _ => exact .own hn hs he (hp _ List.mem_cons_self)
  | carry hn hs _ _ ht _ _ _ ih => exact .read hn hs (List.mem_iff_getElem?.mpr ⟨_, ht⟩) (ih hp)
  | @joint n k ss ch hn hs _ ok _ ih =>
    have ne : List.range n.ins.length ≠ [] := by
      rw [← ok.2.1]
      simpa using ok.1
    obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil _ ne
    obtain ⟨ax, g, t, hz, ht⟩ := joint_slot ok hi
    exact .read hn hs (List.mem_iff_getElem?.mpr ⟨_, ht⟩)
      (ih _ _ hz t ht fun p hq => hp p (List.mem_flatMap.mpr ⟨g, (List.of_mem_zip hz).2, hq⟩))

private theorem fixed_param (hp : ∀ p ∈ ps, n.param ≠ some p) (θ : Params) (l : Nat) :
    n.param.map (twist θ l ps · l) = n.param.map (θ · l) := by
  cases he : n.param with
  | none => rfl
  | some p =>
    have : p ∉ ps := fun h => hp p h he
    simp [twist, this]

/-- Every local slice has a whole-tensor flip supported on its listed draws. -/
theorem sliced_neg {t : String} {k b : Nat} (h : Sliced.{0, 0} ns cs t k ps b)
    (hp : ∀ p ∈ ps, p ∈ c.own) (hr : Ready ns cs c ids t) (l : Nat) :
    ∃ qs, (∀ p ∈ qs, p ∈ ps) ∧ ∀ f, Bound ns f → ∀ θ s,
      layer ns cs f l ids (twist θ l qs) s t = -layer ns cs f l ids θ s t := by
  have path := local_path h hp
  induction h generalizing ids with
  | @own n k p hn hs hc _ he hind _ =>
    obtain ⟨a, j, hj, _, read⟩ := at_producer (l := l) hr hn path
    refine ⟨[p], fun _ h => h, fun f hf θ s => ?_⟩
    obtain ⟨K, hK, _, hop⟩ := hf j n hj (Or.inl (List.ne_nil_of_mem hc)) l
    rw [read, read, hop]
    apply K.carry (hK ▸ hc : (k, none) ∈ K.info.carry)
    · simp [he, twist]
    · have eq : inputs ns cs f l a n (twist θ l [p]) s = inputs ns cs f l a n θ s := by
        apply List.map_congr_left
        intro t ht
        refine off (ps := [p]) ?_ ?_ (fun q m hm => by simp [twist, hm])
        · intro q hq
          obtain rfl := List.mem_singleton.mp hq
          exact ⟨n, ht, hind⟩
        · intro q m _ hq
          simp [twist, hq]
      simp [eq]
  | @carry n k i ax b t ps hn hs hc _ ht child _ through ih =>
    obtain ⟨a, j, hj, earlier, read⟩ := at_producer (l := l) hr hn path
    obtain ⟨qs, sub, neg⟩ := ih hp (earlier t (List.mem_iff_getElem?.mpr ⟨i, ht⟩)) (local_path child hp)
    obtain ⟨rs, good, flip⟩ := together (ns := ns) (cs := cs) (n := n) (ids := a) (l := l)
        (good := (· ∈ ps)) (is := [i]) (by
      intro r hr
      obtain rfl := List.mem_singleton.mp hr
      exact ⟨qs, sub, fun p hq => through p (sub p hq), fun f hf θ s => by
        simpa [inputs, List.getD_eq_getElem?_getD, ht] using neg f hf θ s⟩)
    refine ⟨rs, fun p hp => (good p hp).1, fun f hf θ s => ?_⟩
    obtain ⟨K, hK, _, hop⟩ := hf j n hj (Or.inl (List.ne_nil_of_mem hc)) l
    rw [read, read, hop, fixed_param (fun p hp => (good p hp).2.1)]
    apply K.carry (hK ▸ hc : (k, some (i, ax)) ∈ K.info.carry)
    · simp
    · simpa [eq_comm] using flip f hf θ s
  | @joint n k ss ch hn hs hc ok child ih =>
    obtain ⟨a, j, hj, earlier, read⟩ := at_producer (l := l) hr hn path
    obtain ⟨rs, good, flip⟩ := together (ns := ns) (cs := cs) (n := n) (ids := a) (l := l)
        (good := (· ∈ ch.flatMap (·.2.1))) (is := List.range n.ins.length) (by
      intro i hi
      obtain ⟨ax, g, t, hz, ht⟩ := joint_slot ok hi
      have sub : ∀ p ∈ g.2.1, p ∈ ch.flatMap (·.2.1) :=
        fun p hg => List.mem_flatMap.mpr ⟨g, (List.of_mem_zip hz).2, hg⟩
      have own := fun p hg => hp p (sub p hg)
      obtain ⟨qs, sub', neg⟩ := ih _ _ hz t ht own (earlier t (List.mem_iff_getElem?.mpr ⟨i, ht⟩))
        (local_path (child _ _ hz t ht) own)
      exact ⟨qs, fun p hq => sub p (sub' p hq), fun p hq => (ok.2.2.2.2.2 _ _ hz).1 p (sub' p hq),
        fun f hf θ s => by simpa [inputs, List.getD_eq_getElem?_getD, ht] using neg f hf θ s⟩)
    refine ⟨rs, fun p hp => (good p hp).1, fun f hf θ s => ?_⟩
    obtain ⟨K, _, hK, hop⟩ := hf j n hj (Or.inr (List.ne_nil_of_mem hc)) l
    rw [read, read, hop, fixed_param (fun p hp => (good p hp).2.1)]
    apply K.joint (hK ▸ hc : (k, ss) ∈ K.info.joint)
    intro i
    by_cases hi : i < n.ins.length
    · simpa [hi] using flip f hf θ s i
    · simp [inputs, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hi)]

end TensorEngine.Core.DepthTie
