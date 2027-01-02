/- The tie of flat monomials to the rules' `Exp` (`Rules/Exp.lean`, the certificate checker's and `Core/Scale.lean`'s
   monomials): over names in code-point order (`core.py` interns ids in that order), the flat operations refine
   `Exp`'s, and a flat scale's value is the value `Core/Scale.lean` gives its image. -/
import TensorEngine.Proofs.Core.Flat
import TensorEngine.Proofs.Core.Scale

namespace TensorEngine.Core.Flat

variable {a b m : Mono}

/-- A monomial over axis names, `names[id]`: the rules' and `Core/Scale.lean`'s `Exp`. -/
def toExp (names : Array String) (m : Mono) : Rules.Exp := (Mono.pairs m).map fun p => (names[p.1.toNat]!, p.2)

/-- Names in code-point order, as `core.py` interns them, so that ids are in the names' order. -/
def Ordered (names : Array String) : Prop := names.toList.Pairwise (· < ·)

/-- Every id of `m` indexes a name. -/
def Named (names : Array String) (m : Mono) : Prop := ∀ p ∈ Mono.pairs m, 0 ≤ p.1 ∧ p.1.toNat < names.size

/-- Canonical `Exp`: strictly sorted by axis, no zero exponent. -/
private def Canon (e : Rules.Exp) : Prop := e.Pairwise (fun p q => p.1 < q.1) ∧ ∀ p ∈ e, p.2 ≠ 0

private theorem get_of_mem_sorted {e : Rules.Exp} (he : e.Pairwise (fun p q => p.1 < q.1)) {p : String × Rat}
    (hp : p ∈ e) : Rules.Exp.get e p.1 = p.2 := by
  induction e with
  | nil => simp at hp
  | cons q e ih =>
    rw [Rules.Exp.get_cons]
    rcases List.mem_cons.mp hp with rfl | hp
    · simp
    · rw [ite_eq_right (ne_of_lt (List.rel_of_pairwise_cons he hp))]
      exact ih he.of_cons hp

private theorem Canon.mem_iff {e : Rules.Exp} (he : Canon e) (p : String × Rat) :
    p ∈ e ↔ Rules.Exp.get e p.1 = p.2 ∧ p.2 ≠ 0 := by
  refine ⟨fun hp => ⟨get_of_mem_sorted he.1 hp, he.2 p hp⟩, fun ⟨hg, h0⟩ => ?_⟩
  have hx : p.1 ∈ Rules.Exp.axes e := by
    by_contra hx
    exact h0 (hg.symm.trans (Rules.Exp.get_eq_zero_of_not_mem e _ hx))
  obtain ⟨q, hq, hqp⟩ := List.mem_map.mp hx
  have h2 : q.2 = p.2 := by rw [← get_of_mem_sorted he.1 hq, hqp, hg]
  rwa [← Prod.ext hqp h2]

private theorem Canon.ext {e g : Rules.Exp} (he : Canon e) (hg : Canon g)
    (h : ∀ x, Rules.Exp.get e x = Rules.Exp.get g x) : e = g := by
  have nodup : ∀ {l : Rules.Exp}, Canon l → l.Nodup := fun hl =>
    hl.1.imp fun hpq => ne_of_apply_ne Prod.fst (ne_of_lt hpq)
  have hperm : e.Perm g := (List.perm_ext_iff_of_nodup (nodup he) (nodup hg)).2 fun p => by
    rw [he.mem_iff, hg.mem_iff, h]
  exact List.Perm.eq_of_pairwise (le := fun p q => p.1 < q.1)
    (fun _ _ _ _ hpq hqp => absurd hqp (lt_asymm hpq)) he.1 hg.1 hperm

private theorem nodup_keys : ∀ l : List String, l.eraseDups.Nodup
  | [] => by simp
  | a :: l => by
    rw [List.eraseDups_cons, List.nodup_cons]
    refine ⟨by simp [List.mem_eraseDups], nodup_keys _⟩
termination_by l => l.length
decreasing_by exact Nat.lt_succ_of_le (List.length_filter_le _ _)

private theorem canon_build (L : List String) (f : String → Rat) : Canon (Rules.Exp.build L f) := by
  have hnd : (Rules.Exp.sortAxes L).Nodup :=
    (Rules.Exp.perm_isort _).nodup_iff.2 (nodup_keys L)
  have hlt : (Rules.Exp.sortAxes L).Pairwise (· < ·) :=
    ((Rules.Exp.sorted_isort _).and hnd).imp fun h => lt_of_le_of_ne h.1 h.2
  have hval : ∀ a p, (if f a == 0 then none else some (a, f a)) = some p → p.1 = a ∧ p.2 ≠ 0 := by
    intro a p h
    split at h
    · simp at h
    · rename_i h0
      cases h
      exact ⟨rfl, by simpa using h0⟩
  constructor
  · refine List.pairwise_filterMap.2 (hlt.imp fun hab p hp q hq => ?_)
    rw [(hval _ p hp).1, (hval _ q hq).1]
    exact hab
  · intro p hp
    obtain ⟨a, _, ha⟩ := List.mem_filterMap.mp hp
    exact (hval a p ha).2

private theorem name_lt {names : Array String} (hn : Ordered names) {i j : Nat} (hij : i < j) (hj : j < names.size) :
    names[i]! < names[j]! := by
  have h := List.pairwise_iff_getElem.mp hn i j (by simpa using hij.trans hj) (by simpa using hj) hij
  simpa [getElem!_pos names i (hij.trans hj), getElem!_pos names j hj] using h

private theorem name_inj {names : Array String} (hn : Ordered names) {i j : Nat} (hi : i < names.size)
    (hj : j < names.size) (h : names[i]! = names[j]!) : i = j := by
  rcases lt_trichotomy i j with hij | hij | hij
  · exact absurd h (ne_of_lt (name_lt hn hij hj))
  · exact hij
  · exact absurd h.symm (ne_of_lt (name_lt hn hij hi))

private theorem name_mem {names : Array String} {i : Nat} (hi : i < names.size) : names[i]! ∈ names.toList := by
  rw [getElem!_pos names i hi]
  exact Array.getElem_mem_toList hi

private theorem canon_toExp {names : Array String} (hn : Ordered names) (hm : Mono.wf m = true)
    (nm : Named names m) : Canon (toExp names m) := by
  obtain ⟨hsort, hp⟩ := pairs_wf hm
  constructor
  · refine List.pairwise_map.2 ((List.pairwise_map.1 hsort).imp_of_mem fun {p q} hpm hqm hpq => ?_)
    have h0 := (hp p hpm).1
    exact name_lt hn (by omega) (nm q hqm).2
  · intro q hq
    obtain ⟨p, hpm, rfl⟩ := List.mem_map.mp hq
    exact (hp p hpm).2

private theorem get_toExp_of_not_mem {names : Array String} (nm : Named names m) {x : String}
    (hx : x ∉ names.toList) : Rules.Exp.get (toExp names m) x = 0 := by
  refine Rules.Exp.get_eq_zero_of_not_mem _ _ fun h => hx ?_
  obtain ⟨q, hq, rfl⟩ := List.mem_map.mp h
  obtain ⟨p, hpm, rfl⟩ := List.mem_map.mp hq
  exact name_mem (nm p hpm).2

private theorem get_toExp {names : Array String} (hn : Ordered names) (hm : Mono.wf m = true) (nm : Named names m)
    {k : Nat} (hk : k < names.size) : Rules.Exp.get (toExp names m) names[k]! = Mono.get m k := by
  by_cases h : ∃ p ∈ Mono.pairs m, p.1 = (k : Int)
  · obtain ⟨p, hpm, hpk⟩ := h
    have hmem : (names[k]!, p.2) ∈ toExp names m := List.mem_map.mpr ⟨p, hpm, by simp [hpk]⟩
    rw [get_of_mem_sorted (canon_toExp hn hm nm).1 hmem, ← hpk, get_of_mem hm hpm]
  · rw [get_of_not_mem fun p hpm hpk => h ⟨p, hpm, hpk⟩]
    refine Rules.Exp.get_eq_zero_of_not_mem _ _ fun hx => h ?_
    obtain ⟨q, hq, hqk⟩ := List.mem_map.mp hx
    obtain ⟨p, hpm, rfl⟩ := List.mem_map.mp hq
    have := name_inj hn (nm p hpm).2 hk hqk
    have h0 := (nm p hpm).1
    exact ⟨p, hpm, by omega⟩

/-- A canonical `Exp` with a monomial's coordinates is its image. -/
private theorem toExp_eq {names : Array String} (hn : Ordered names) (hm : Mono.wf m = true) (nm : Named names m)
    {e : Rules.Exp} (he : Canon e) (hin : ∀ k < names.size, Rules.Exp.get e names[k]! = Mono.get m k)
    (hout : ∀ x ∉ names.toList, Rules.Exp.get e x = 0) : toExp names m = e := by
  refine (canon_toExp hn hm nm).ext he fun x => ?_
  by_cases hx : x ∈ names.toList
  · obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.mp hx
    have hk' : k < names.size := by simpa using hk
    have hname : names.toList[k] = names[k]! := by simp [getElem!_pos names k hk']
    rw [hname, get_toExp hn hm nm hk', hin k hk']
  · rw [get_toExp_of_not_mem nm hx, hout x hx]

private theorem Named.of_get_ne_zero {names : Array String} (nm : Named names m) {i : Int} (h : Mono.get m i ≠ 0) :
    0 ≤ i ∧ i.toNat < names.size := by
  by_contra hc
  exact h (get_of_not_mem fun p hpm hpi => hc (hpi ▸ nm p hpm))

private theorem named_of_get {names : Array String} (hm : Mono.wf m = true)
    (h : ∀ i, Mono.get m i ≠ 0 → 0 ≤ i ∧ i.toNat < names.size) : Named names m := fun p hp =>
  h p.1 (get_of_mem hm hp ▸ ((pairs_wf hm).2 p hp).2)

theorem toExp_add {names : Array String} (hn : Ordered names) (ha : Mono.wf a = true) (hb : Mono.wf b = true)
    (na : Named names a) (nb : Named names b) :
    toExp names (Mono.add a b) = Rules.Exp.add (toExp names a) (toExp names b) := by
  have nm : Named names (Mono.add a b) := named_of_get (wf_add ha hb) fun i h => by
    by_cases hi : Mono.get a i = 0
    · refine nb.of_get_ne_zero fun hi' => h ?_
      rw [get_add ha hb, hi, hi']
      simp
    · exact na.of_get_ne_zero hi
  refine toExp_eq hn (wf_add ha hb) nm (canon_build _ _) (fun k hk => ?_) (fun x hx => ?_)
  · rw [Rules.Exp.get_add, get_toExp hn ha na hk, get_toExp hn hb nb hk, get_add ha hb]
  · rw [Rules.Exp.get_add, get_toExp_of_not_mem na hx, get_toExp_of_not_mem nb hx]
    simp

theorem toExp_sub {names : Array String} (hn : Ordered names) (ha : Mono.wf a = true) (hb : Mono.wf b = true)
    (na : Named names a) (nb : Named names b) :
    toExp names (Mono.sub a b) = Rules.Exp.sub (toExp names a) (toExp names b) := by
  have nm : Named names (Mono.sub a b) := named_of_get (wf_sub ha hb) fun i h => by
    by_cases hi : Mono.get a i = 0
    · refine nb.of_get_ne_zero fun hi' => h ?_
      rw [get_sub ha hb, hi, hi']
      simp
    · exact na.of_get_ne_zero hi
  refine toExp_eq hn (wf_sub ha hb) nm (canon_build _ _) (fun k hk => ?_) (fun x hx => ?_)
  · rw [Rules.Exp.get_sub, get_toExp hn ha na hk, get_toExp hn hb nb hk, get_sub ha hb]
  · rw [Rules.Exp.get_sub, get_toExp_of_not_mem na hx, get_toExp_of_not_mem nb hx]
    simp

theorem toExp_smul {names : Array String} (k : Int) (hn : Ordered names) (hm : Mono.wf m = true)
    (nm : Named names m) : toExp names (Mono.smul k m) = Rules.Exp.smul k (toExp names m) := by
  have nm' : Named names (Mono.smul k m) := named_of_get (wf_smul k hm) fun i h => by
    refine nm.of_get_ne_zero fun hi => h ?_
    rw [get_smul k hm, hi, mul_zero]
  refine toExp_eq hn (wf_smul k hm) nm' (canon_build _ _) (fun j hj => ?_) (fun x hx => ?_)
  · rw [Rules.Exp.get_smul, get_toExp hn hm nm hj, get_smul k hm]
  · rw [Rules.Exp.get_smul, get_toExp_of_not_mem nm hx, mul_zero]

/-- On a canonical `Exp` inside the axes, `val` is the sum over its entries. -/
private theorem val_eq_sum {e : Rules.Exp} (he : e.Pairwise (fun p q => p.1 < q.1)) (A : Finset String)
    (hA : ∀ p ∈ e, p.1 ∈ A) (r : String → ℝ) : Rules.Exp.val A r e = (e.map fun p => (p.2 : ℝ) * r p.1).sum := by
  induction e with
  | nil => exact Rules.Exp.val_one A r
  | cons p e ih =>
    have hp : Rules.Exp.get e p.1 = 0 := Rules.Exp.get_eq_zero_of_not_mem _ _ fun h => by
      obtain ⟨q, hq, hqp⟩ := List.mem_map.mp h
      exact ne_of_lt (List.rel_of_pairwise_cons he hq) hqp.symm
    have hsplit : ∀ x, (Rules.Exp.get (p :: e) x : ℝ) * r x =
        (if p.1 = x then (p.2 : ℝ) * r x else 0) + (Rules.Exp.get e x : ℝ) * r x := by
      intro x
      rw [Rules.Exp.get_cons]
      split
      · subst x
        simp [hp]
      · simp
    rw [List.map_cons, List.sum_cons, ← ih he.of_cons fun q hq => hA q (List.mem_cons_of_mem _ hq)]
    simp only [Rules.Exp.val, hsplit, Finset.sum_add_distrib, Finset.sum_ite_eq, ite_eq_left (hA p List.mem_cons_self)]

private theorem val_toExp {names : Array String} (hn : Ordered names) (hm : Mono.wf m = true) (nm : Named names m)
    (A : Finset String) (hA : ∀ x ∈ names.toList, x ∈ A) (r : String → ℝ) :
    Rules.Exp.val A r (toExp names m) = val (fun i => r names[i.toNat]!) m := by
  rw [val_eq_sum (canon_toExp hn hm nm).1 A (fun q hq => ?_) r]
  · simp only [toExp, val, List.map_map, Function.comp_def]
  · obtain ⟨p, hpm, rfl⟩ := List.mem_map.mp hq
    exact hA _ (name_mem (nm p hpm).2)

/-- A flat scale's value is `Core/Scale.lean`'s value of its image, on the rates read through the names, over any
    axes holding the names. -/
theorem sval_toExp {names : Array String} {s : List (List Mono)} (hn : Ordered names)
    (hs : ∀ G ∈ s, ∀ m ∈ G, Mono.wf m = true ∧ Named names m) (A : Finset String)
    (hA : ∀ x ∈ names.toList, x ∈ A) (r : String → ℝ) :
    Core.Scale.sval A r (s.map (·.map (toExp names))) = sval (fun i => r names[i.toNat]!) s := by
  have hg : ∀ G ∈ s, Core.Scale.gval A r (G.map (toExp names)) = gval (fun i => r names[i.toNat]!) G := by
    intro G hG
    have hv : ∀ m ∈ G, Rules.Exp.val A r (toExp names m) = val (fun i => r names[i.toNat]!) m := fun m hm =>
      val_toExp hn (hs G hG m hm).1 (hs G hG m hm).2 A hA r
    clear hs hG
    induction G with
    | nil => simp [Core.Scale.gval, gval]
    | cons m G ih =>
      cases G with
      | nil => simpa [Core.Scale.gval, gval] using hv m (by simp)
      | cons n G =>
        simp only [List.map_cons, Core.Scale.gval, gval] at ih ⊢
        rw [hv m (by simp), ih fun k hk => hv k (List.mem_cons_of_mem _ hk)]
  clear hs
  induction s with
  | nil => simp [Core.Scale.sval, sval]
  | cons G s ih =>
    cases s with
    | nil => simpa [Core.Scale.sval, sval] using hg G (by simp)
    | cons H s =>
      simp only [List.map_cons, Core.Scale.sval, sval] at ih ⊢
      rw [hg G (by simp), ih fun K hK => hg K (List.mem_cons_of_mem _ hK)]

end TensorEngine.Core.Flat
