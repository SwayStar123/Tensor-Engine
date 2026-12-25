/- Soundness of the step-law normaliser: wherever the reported premises hold, every node's normal form has the node's
   value, for any interpretation of the leaves and functions whose `pow` is 1 at base 1 and the power at a natural
   exponent. -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Core.StepLaw

namespace TensorEngine.Core.StepLaw
noncomputable section

variable (env : Nat → ℝ) (F : String → List ℝ → ℝ)

def evalMono (v : Nat → ℝ) (m : Mono) : ℝ := (m.map fun f => v f.1 ^ f.2).prod

def evalPoly (v : Nat → ℝ) (p : Poly) : ℝ := (p.map fun x => (x.2 : ℝ) * evalMono v x.1).sum

def atomVal (v : Nat → ℝ) : Atom → ℝ
  | .leaf i => env i
  | .root a => Real.sqrt (v a)
  | .abs p => |evalPoly v p|
  | .sum p => evalPoly v p
  | .app f args => F f (args.map (evalPoly v))

def atomList (atoms : List Atom) : List ℝ := atoms.foldl (fun vs a => vs ++ [atomVal env F (vs.getD · 0) a]) []

/-- The value of atom `k`, read from the atoms before it. -/
def atomValue (atoms : List Atom) (k : Nat) : ℝ := (atomList env F atoms).getD k 0

def nodeVal (v : Nat → ℝ) : Node → ℝ
  | .leaf i => env i
  | .lit q => q
  | .add a b => v a + v b
  | .mul a b => v a * v b
  | .inv a => (v a)⁻¹
  | .sqrt a => Real.sqrt (v a)
  | .abs a => |v a|
  | .app f args => F f (args.map v)

def nodeValues (ns : List Node) : List ℝ := ns.foldl (fun vs n => vs ++ [nodeVal env F (vs.getD · 0) n]) []

/- Monomials and polynomials. -/

/-- Every atom that `m` divides by is nonzero. -/
def Good (v : Nat → ℝ) (m : Mono) : Prop := ∀ f ∈ m, f.2 < 0 → v f.1 ≠ 0

def PolyWF (n : Nat) (p : Poly) : Prop := ∀ x ∈ p, x.2 ≠ 0 ∧ ∀ f ∈ x.1, f.1 < n

lemma PolyWF.mono {n m : Nat} {p : Poly} (h : PolyWF n p) (hnm : n ≤ m) : PolyWF m p :=
  fun x hx => ⟨(h x hx).1, fun f hf => lt_of_lt_of_le ((h x hx).2 f hf) hnm⟩

@[simp] lemma evalMono_nil (v : Nat → ℝ) : evalMono v [] = 1 := rfl

@[simp] lemma evalMono_cons (v : Nat → ℝ) (f : Nat × Int) (m : Mono) :
    evalMono v (f :: m) = v f.1 ^ f.2 * evalMono v m := by simp [evalMono]

@[simp] lemma evalPoly_nil (v : Nat → ℝ) : evalPoly v [] = 0 := rfl

@[simp] lemma evalPoly_cons (v : Nat → ℝ) (x : Term) (p : Poly) :
    evalPoly v (x :: p) = x.2 * evalMono v x.1 + evalPoly v p := by simp [evalPoly]

lemma evalPoly_append (v : Nat → ℝ) (p q : Poly) : evalPoly v (p ++ q) = evalPoly v p + evalPoly v q := by
  simp [evalPoly]

@[simp] lemma evalPoly_atomPoly (v : Nat → ℝ) (k : Nat) : evalPoly v (atomPoly k) = v k := by simp [atomPoly]

lemma atomPoly_wf {n k : Nat} (h : k < n) : PolyWF n (atomPoly k) := by simp [PolyWF, atomPoly, h]

lemma good_cons {v : Nat → ℝ} {f : Nat × Int} {m : Mono} :
    Good v (f :: m) ↔ (f.2 < 0 → v f.1 ≠ 0) ∧ Good v m := by simp [Good]

lemma mulMono_mem (xs ys : Mono) : ∀ f ∈ mulMono xs ys, ∃ g ∈ xs ++ ys, g.1 = f.1 := by
  induction xs, ys using mulMono.induct with
  | case1 ys => exact fun f hf => ⟨f, by simpa [mulMono] using hf, rfl⟩
  | case2 xs h => exact fun f hf => ⟨f, by simpa [mulMono] using hf, rfl⟩
  | case3 a m xs b n ys hab ih =>
    intro f hf
    rw [mulMono, ite_eq_left hab, List.mem_cons] at hf
    rcases hf with rfl | hf
    · exact ⟨(a, m), by simp, rfl⟩
    · obtain ⟨g, hg, e⟩ := ih f hf
      exact ⟨g, List.mem_cons_of_mem _ hg, e⟩
  | case4 a m xs b n ys hab hba ih =>
    intro f hf
    rw [mulMono, ite_eq_right hab, ite_eq_left hba, List.mem_cons] at hf
    rcases hf with rfl | hf
    · exact ⟨(b, n), by simp, rfl⟩
    · obtain ⟨g, hg, e⟩ := ih f hf
      refine ⟨g, ?_, e⟩
      simp only [List.mem_append, List.mem_cons] at hg ⊢
      tauto
  | case5 a m xs b n ys hab hba h0 ih =>
    intro f hf
    rw [mulMono, ite_eq_right hab, ite_eq_right hba, ite_eq_left h0] at hf
    obtain ⟨g, hg, e⟩ := ih f hf
    refine ⟨g, ?_, e⟩
    simp only [List.mem_append, List.mem_cons] at hg ⊢
    tauto
  | case6 a m xs b n ys hab hba h0 ih =>
    intro f hf
    rw [mulMono, ite_eq_right hab, ite_eq_right hba, ite_eq_right h0, List.mem_cons] at hf
    rcases hf with rfl | hf
    · exact ⟨(a, m), by simp, rfl⟩
    · obtain ⟨g, hg, e⟩ := ih f hf
      refine ⟨g, ?_, e⟩
      simp only [List.mem_append, List.mem_cons] at hg ⊢
      tauto

lemma mulMono_wf {n : Nat} {xs ys : Mono} (hx : ∀ f ∈ xs, f.1 < n) (hy : ∀ f ∈ ys, f.1 < n) :
    ∀ f ∈ mulMono xs ys, f.1 < n := by
  intro f hf
  obtain ⟨g, hg, e⟩ := mulMono_mem xs ys f hf
  rcases List.mem_append.mp hg with h | h
  · exact e ▸ hx g h
  · exact e ▸ hy g h

lemma zpow_add_good {x : ℝ} {m n : Int} (hm : m < 0 → x ≠ 0) (hn : n < 0 → x ≠ 0) :
    x ^ (m + n) = x ^ m * x ^ n := by
  by_cases hx : x = 0
  · have h1 : 0 ≤ m := not_lt.mp fun h => hm h hx
    have h2 : 0 ≤ n := not_lt.mp fun h => hn h hx
    lift m to ℕ using h1
    lift n to ℕ using h2
    exact_mod_cast pow_add x m n
  · exact zpow_add₀ hx m n

lemma mulMono_sound (v : Nat → ℝ) (xs ys : Mono) (hx : Good v xs) (hy : Good v ys) :
    evalMono v (mulMono xs ys) = evalMono v xs * evalMono v ys ∧ Good v (mulMono xs ys) := by
  induction xs, ys using mulMono.induct with
  | case1 ys => simp [mulMono, hy]
  | case2 xs h => simp [mulMono, hx]
  | case3 a m xs b n ys hab ih =>
    rw [good_cons] at hx
    obtain ⟨e, g⟩ := ih hx.2 hy
    rw [mulMono, ite_eq_left hab]
    refine ⟨?_, good_cons.mpr ⟨hx.1, g⟩⟩
    rw [evalMono_cons, e, evalMono_cons v (a, m)]
    ring
  | case4 a m xs b n ys hab hba ih =>
    rw [good_cons] at hy
    obtain ⟨e, g⟩ := ih hx hy.2
    rw [mulMono, ite_eq_right hab, ite_eq_left hba]
    refine ⟨?_, good_cons.mpr ⟨hy.1, g⟩⟩
    rw [evalMono_cons, e, evalMono_cons v (b, n)]
    ring
  | case5 a m xs b n ys hab hba h0 ih =>
    rw [good_cons] at hx hy
    obtain ⟨e, g⟩ := ih hx.2 hy.2
    rw [mulMono, ite_eq_right hab, ite_eq_right hba, ite_eq_left h0]
    have hab' : a = b := by omega
    subst hab'
    have h1 : v a ^ m * v a ^ n = 1 := by
      rw [← zpow_add_good hx.1 hy.1, beq_iff_eq.mp h0, zpow_zero]
    refine ⟨?_, g⟩
    rw [e, evalMono_cons, evalMono_cons, mul_mul_mul_comm, h1, one_mul]
  | case6 a m xs b n ys hab hba h0 ih =>
    rw [good_cons] at hx hy
    obtain ⟨e, g⟩ := ih hx.2 hy.2
    rw [mulMono, ite_eq_right hab, ite_eq_right hba, ite_eq_right h0]
    have hab' : a = b := by omega
    subst hab'
    refine ⟨?_, good_cons.mpr ⟨fun h => ?_, g⟩⟩
    · rw [evalMono_cons, e, evalMono_cons, evalMono_cons, zpow_add_good hx.1 hy.1]
      ring
    · change m + n < 0 at h
      rcases lt_or_ge m 0 with hm | hm
      · exact hx.1 hm
      · exact hy.1 (by change n < 0; omega)

lemma evalPoly_insert (v : Nat → ℝ) (x : Term) (p : Poly) :
    evalPoly v (StepLaw.insert x p) = x.2 * evalMono v x.1 + evalPoly v p := by
  induction p with
  | nil => simp [StepLaw.insert]
  | cons y ys ih =>
    unfold StepLaw.insert
    split
    · next h =>
      simp only [evalPoly_cons, Rat.cast_add, beq_iff_eq.mp h]
      ring
    · rw [evalPoly_cons, ih, evalPoly_cons]
      ring

lemma insert_mem (x : Term) (p : Poly) : ∀ z ∈ StepLaw.insert x p, ∃ u ∈ x :: p, u.1 = z.1 := by
  induction p with
  | nil => exact fun z hz => ⟨z, by simpa [StepLaw.insert] using hz, rfl⟩
  | cons y ys ih =>
    intro z hz
    unfold StepLaw.insert at hz
    split at hz
    · rcases List.mem_cons.mp hz with rfl | hz
      · exact ⟨x, by simp, rfl⟩
      · exact ⟨z, by simp [hz], rfl⟩
    · rcases List.mem_cons.mp hz with rfl | hz
      · exact ⟨z, by simp, rfl⟩
      · obtain ⟨u, hu, e⟩ := ih z hz
        refine ⟨u, ?_, e⟩
        simp only [List.mem_cons] at hu ⊢
        tauto

lemma evalPoly_foldr (v : Nat → ℝ) (p : Poly) : evalPoly v (p.foldr StepLaw.insert []) = evalPoly v p := by
  induction p with
  | nil => rfl
  | cons x p ih => rw [List.foldr_cons, evalPoly_insert, ih, evalPoly_cons]

lemma foldr_mem (p : Poly) : ∀ z ∈ p.foldr StepLaw.insert [], ∃ u ∈ p, u.1 = z.1 := by
  induction p with
  | nil => simp
  | cons x p ih =>
    intro z hz
    obtain ⟨u, hu, e⟩ := insert_mem _ _ z hz
    rcases List.mem_cons.mp hu with rfl | hu
    · exact ⟨u, by simp, e⟩
    · obtain ⟨w, hw, e'⟩ := ih u hu
      exact ⟨w, List.mem_cons_of_mem _ hw, e'.trans e⟩

lemma evalPoly_filter (v : Nat → ℝ) (p : Poly) : evalPoly v (p.filter (·.2 != 0)) = evalPoly v p := by
  induction p with
  | nil => rfl
  | cons x p ih =>
    by_cases h : x.2 = 0
    · simp [h, ih]
    · simp [h, ih]

lemma evalPoly_collect (v : Nat → ℝ) (p : Poly) : evalPoly v (collect p) = evalPoly v p := by
  have perm : ∀ {a b : Poly}, a.Perm b → evalPoly v a = evalPoly v b := fun h => (h.map _).sum_eq
  rw [collect, perm (List.mergeSort_perm _ _), evalPoly_filter, evalPoly_foldr]

lemma collect_mem (p : Poly) : ∀ z ∈ collect p, z.2 ≠ 0 ∧ ∃ u ∈ p, u.1 = z.1 := by
  intro z hz
  rw [collect, List.mem_mergeSort, List.mem_filter] at hz
  exact ⟨by simpa using hz.2, foldr_mem p z hz.1⟩

lemma collect_wf {n : Nat} {p : Poly} (h : ∀ x ∈ p, ∀ f ∈ x.1, f.1 < n) : PolyWF n (collect p) := by
  intro z hz
  obtain ⟨h0, u, hu, e⟩ := collect_mem p z hz
  exact ⟨h0, e ▸ h u hu⟩

lemma addPoly_wf {n : Nat} {p q : Poly} (hp : PolyWF n p) (hq : PolyWF n q) : PolyWF n (addPoly p q) :=
  collect_wf fun x hx => (List.mem_append.mp hx).elim (fun h => (hp x h).2) fun h => (hq x h).2

lemma evalPoly_addPoly (v : Nat → ℝ) (p q : Poly) : evalPoly v (addPoly p q) = evalPoly v p + evalPoly v q := by
  rw [addPoly, evalPoly_collect, evalPoly_append]

lemma mulPoly_wf {n : Nat} {p q : Poly} (hp : PolyWF n p) (hq : PolyWF n q) : PolyWF n (mulPoly p q) := by
  refine collect_wf fun z hz => ?_
  simp only [List.mem_flatMap, List.mem_map] at hz
  obtain ⟨x, hx, y, hy, rfl⟩ := hz
  exact mulMono_wf (hp x hx).2 (hq y hy).2

lemma evalPoly_scale (v : Nat → ℝ) (c : Rat) {m : Mono} {p : Poly} (hm : Good v m) (hp : ∀ x ∈ p, Good v x.1) :
    evalPoly v (scale c m p) = c * evalMono v m * evalPoly v p := by
  induction p with
  | nil => simp [scale]
  | cons x p ih =>
    have ht : scale c m (x :: p) = (mulMono m x.1, c * x.2) :: scale c m p := rfl
    rw [ht, evalPoly_cons, ih fun y hy => hp y (List.mem_cons_of_mem _ hy), evalPoly_cons,
      (mulMono_sound v m x.1 hm (hp x List.mem_cons_self)).1, Rat.cast_mul]
    ring

lemma evalPoly_mulPoly (v : Nat → ℝ) {p q : Poly} (hp : ∀ x ∈ p, Good v x.1) (hq : ∀ x ∈ q, Good v x.1) :
    evalPoly v (mulPoly p q) = evalPoly v p * evalPoly v q := by
  rw [mulPoly, evalPoly_collect]
  induction p with
  | nil => simp
  | cons x p ih =>
    have hs : (q.map fun y => (mulMono x.1 y.1, x.2 * y.2)) = scale x.2 x.1 q := rfl
    rw [List.flatMap_cons, evalPoly_append, ih fun y hy => hp y (List.mem_cons_of_mem _ hy), hs,
      evalPoly_scale v _ (hp x List.mem_cons_self) hq, evalPoly_cons]
    ring

lemma good_of_negatives {v : Nat → ℝ} {p : Poly} (h : ∀ a ∈ negatives p, v a ≠ 0) : ∀ x ∈ p, Good v x.1 := by
  intro x hx f hf hneg
  refine h f.1 ?_
  simp only [negatives, List.mem_flatMap, List.mem_map, List.mem_filter]
  exact ⟨x, hx, f, ⟨hf, by simpa using hneg⟩, rfl⟩

/- The atom table. -/

def AtomWF (n : Nat) : Atom → Prop
  | .leaf _ => True
  | .root a => a < n
  | .abs p => PolyWF n p
  | .sum p => PolyWF n p
  | .app _ args => ∀ p ∈ args, PolyWF n p

def AtomsWF (atoms : List Atom) : Prop := ∀ k a, atoms[k]? = some a → AtomWF k a

def Agree (v : Nat → ℝ) (atoms : List Atom) : Prop := ∀ k a, atoms[k]? = some a → v k = atomVal env F v a

lemma evalPoly_congr {n : Nat} {p : Poly} {v w : Nat → ℝ} (hp : PolyWF n p) (h : ∀ i < n, v i = w i) :
    evalPoly v p = evalPoly w p := by
  refine congrArg List.sum (List.map_congr_left fun x hx => ?_)
  have : evalMono v x.1 = evalMono w x.1 :=
    congrArg List.prod (List.map_congr_left fun f hf => by rw [h _ ((hp x hx).2 f hf)])
  rw [this]

lemma atomVal_congr {n : Nat} {a : Atom} {v w : Nat → ℝ} (ha : AtomWF n a) (h : ∀ i < n, v i = w i) :
    atomVal env F v a = atomVal env F w a := by
  cases a with
  | leaf i => rfl
  | root a => simp only [atomVal, h a ha]
  | abs p => simp only [atomVal, evalPoly_congr ha h]
  | sum p => simp only [atomVal, evalPoly_congr ha h]
  | app f args =>
    exact congrArg (F f) (List.map_congr_left fun p hp => evalPoly_congr (ha p hp) h)

lemma atomList_append (atoms : List Atom) (a : Atom) :
    atomList env F (atoms ++ [a]) = atomList env F atoms ++ [atomVal env F (atomValue env F atoms) a] := by
  simp only [atomList, List.foldl_append, List.foldl_cons, List.foldl_nil]
  rfl

lemma atomList_length (atoms : List Atom) : (atomList env F atoms).length = atoms.length := by
  induction atoms using List.reverseRecOn with
  | nil => rfl
  | append_singleton atoms a ih => simp [atomList_append, ih]

lemma agree_atomValue {atoms : List Atom} (h : AtomsWF atoms) : Agree env F (atomValue env F atoms) atoms := by
  induction atoms using List.reverseRecOn with
  | nil => simp [Agree]
  | append_singleton atoms a ih =>
    have old : ∀ i < atoms.length, atomValue env F (atoms ++ [a]) i = atomValue env F atoms i := by
      intro i hi
      simp [atomValue, atomList_append, List.getD_eq_getElem?_getD,
        List.getElem?_append_left (show i < (atomList env F atoms).length by rwa [atomList_length])]
    have hpre : AtomsWF atoms := fun k b hk =>
      h k b (by rwa [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hk).1])
    intro k b hk
    have hwf := h k b hk
    have hlen : k < (atoms ++ [a]).length := (List.getElem?_eq_some_iff.mp hk).1
    rw [List.length_append, List.length_singleton] at hlen
    rcases Nat.lt_succ_iff_lt_or_eq.mp hlen with hk' | rfl
    · rw [List.getElem?_append_left hk'] at hk
      rw [old k hk', ih hpre k b hk]
      exact atomVal_congr env F hwf fun i hi => (old i (hi.trans hk')).symm
    · rw [List.getElem?_concat_length, Option.some.injEq] at hk
      subst hk
      have hlast : atomValue env F (atoms ++ [a]) atoms.length = atomVal env F (atomValue env F atoms) a := by
        simp [atomValue, atomList_append, List.getD_eq_getElem?_getD, atomList_length]
      rw [hlast]
      exact atomVal_congr env F hwf fun i hi => (old i hi).symm

/- The operations. -/

structure Le (s t : State) : Prop where
  atoms : s.atoms.toList <+: t.atoms.toList
  forms : t.forms = s.forms
  nonzero : s.nonzero ⊆ t.nonzero
  nonneg : s.nonneg ⊆ t.nonneg

lemma Le.refl (s : State) : Le s s := ⟨List.prefix_rfl, rfl, List.Subset.refl _, List.Subset.refl _⟩

lemma Le.trans {s t u : State} (a : Le s t) (b : Le t u) : Le s u :=
  ⟨a.atoms.trans b.atoms, b.forms.trans a.forms, List.Subset.trans a.nonzero b.nonzero,
    List.Subset.trans a.nonneg b.nonneg⟩

lemma Le.size {s t : State} (h : Le s t) : s.atoms.size ≤ t.atoms.size := by simpa using h.atoms.length_le

lemma Agree.of_le {v : Nat → ℝ} {s t : State} (h : Agree env F v t.atoms.toList) (l : Le s t) :
    Agree env F v s.atoms.toList := by
  intro k a hk
  obtain ⟨rest, e⟩ := l.atoms
  refine h k a ?_
  rw [← e, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hk).1, hk]

def Premises (v : Nat → ℝ) (s : State) : Prop := (∀ a ∈ s.nonzero, v a ≠ 0) ∧ ∀ a ∈ s.nonneg, 0 ≤ v a

lemma Premises.of_le {v : Nat → ℝ} {s t : State} (h : Premises v t) (l : Le s t) : Premises v s :=
  ⟨fun a ha => h.1 a (l.nonzero ha), fun a ha => h.2 a (l.nonneg ha)⟩

lemma intern_spec {a : Atom} {s : State} (hs : AtomsWF s.atoms.toList) (ha : AtomWF s.atoms.size a) :
    Le s (intern a s).2 ∧ AtomsWF (intern a s).2.atoms.toList ∧ (intern a s).1 < (intern a s).2.atoms.size ∧
      (intern a s).2.atoms.toList[(intern a s).1]? = some a := by
  unfold intern
  split
  · next k hk =>
    obtain ⟨hlt, he, -⟩ := Array.findIdx?_eq_some_iff_getElem.mp hk
    have he' : s.atoms[k] = a := by simpa using he
    exact ⟨Le.refl s, hs, hlt, by simp [hlt, he']⟩
  · refine ⟨⟨by simp, rfl, List.Subset.refl _, List.Subset.refl _⟩, ?_, by simp, by simp⟩
    intro k b hk
    simp only [Array.toList_push] at hk
    have hlen := (List.getElem?_eq_some_iff.mp hk).1
    rw [List.length_append, List.length_singleton] at hlen
    rcases Nat.lt_succ_iff_lt_or_eq.mp hlen with h | h
    · exact hs k b (by rwa [List.getElem?_append_left h] at hk)
    · subst h
      rw [List.getElem?_concat_length, Option.some.injEq] at hk
      subst hk
      simpa using ha

/-- An operation's reply `r` from `s` denotes `x` wherever the premises it reports hold. -/
def Spec (s : State) (r : Poly × State) (x : (Nat → ℝ) → ℝ) : Prop :=
  Le s r.2 ∧ AtomsWF r.2.atoms.toList ∧ PolyWF r.2.atoms.size r.1 ∧
    ∀ v, Agree env F v r.2.atoms.toList → Premises v r.2 → evalPoly v r.1 = x v

lemma intern_atom_spec {a : Atom} {s : State} (hs : AtomsWF s.atoms.toList) (ha : AtomWF s.atoms.size a) :
    Spec env F s (atomPoly (intern a s).1, (intern a s).2) (fun v => atomVal env F v a) := by
  obtain ⟨l, wf, hk, he⟩ := intern_spec hs ha
  exact ⟨l, wf, atomPoly_wf hk, fun v hv _ => by rw [evalPoly_atomPoly]; exact hv _ _ he⟩

lemma absolute_spec {p : Poly} {s : State} (hs : AtomsWF s.atoms.toList) (hp : PolyWF s.atoms.size p) :
    Spec env F s (absolute p s) (fun v => |evalPoly v p|) := by
  unfold absolute
  split
  · exact ⟨Le.refl s, hs, by simp [PolyWF], fun v _ _ => by simp⟩
  · next c =>
    have hc : c ≠ 0 := (hp _ List.mem_cons_self).1
    refine ⟨Le.refl s, hs, ?_, fun v _ _ => ?_⟩
    · have h0 : (if c < 0 then -c else c) ≠ 0 := by
        split
        · exact neg_ne_zero.mpr hc
        · exact hc
      simpa [PolyWF] using h0
    · have : (if c < 0 then -c else c) = |c| := by
        split
        · next h => exact (abs_of_neg h).symm
        · next h => exact (abs_of_nonneg (not_lt.mp h)).symm
      simp [this]
  · next m c rest _ =>
    set p := (m, c) :: rest
    have scale_wf : PolyWF s.atoms.size (scale (-1) [] p) := by
      intro z hz
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hz
      exact ⟨mul_ne_zero (by norm_num) (hp x hx).1, by simpa [mulMono] using (hp x hx).2⟩
    have neg : ∀ v : Nat → ℝ, evalPoly v (scale (-1) [] p) = -evalPoly v p := by
      intro v
      have : ∀ q : Poly, evalPoly v (scale (-1) [] q) = -evalPoly v q := by
        intro q
        induction q with
        | nil => simp [scale]
        | cons x q ih =>
          have ht : scale (-1) [] (x :: q) = (x.1, -1 * x.2) :: scale (-1) [] q := by simp [scale, mulMono]
          rw [ht, evalPoly_cons, ih, evalPoly_cons]
          push_cast
          ring
      exact this p
    have ha : AtomWF s.atoms.size (.abs (if c < 0 then scale (-1) [] p else p)) := by
      change PolyWF s.atoms.size (if c < 0 then scale (-1) [] p else p)
      split
      · exact scale_wf
      · exact hp
    obtain ⟨l, wf, out, val⟩ := intern_atom_spec env F hs ha
    refine ⟨l, wf, out, fun v hv hP => (val v hv hP).trans ?_⟩
    change |evalPoly v (if c < 0 then scale (-1) [] p else p)| = |evalPoly v p|
    split
    · rw [neg, abs_neg]
    · rfl

lemma evalMono_invMono (v : Nat → ℝ) (m : Mono) : evalMono v (invMono m) = (evalMono v m)⁻¹ := by
  induction m with
  | nil => simp [invMono]
  | cons f m ih =>
    have ht : invMono (f :: m) = (f.1, -f.2) :: invMono m := rfl
    rw [ht, evalMono_cons, ih, evalMono_cons, mul_inv, zpow_neg]

lemma evalMono_ne_zero {v : Nat → ℝ} {m : Mono} (h : ∀ f ∈ m, v f.1 ≠ 0) : evalMono v m ≠ 0 := by
  refine List.prod_ne_zero fun h0 => ?_
  obtain ⟨f, hf, e⟩ := List.mem_map.mp h0
  exact zpow_ne_zero _ (h f hf) e

lemma common_mem {p : Poly} : ∀ f ∈ common p, ∃ x ∈ p, ∃ g ∈ x.1, g.1 = f.1 := by
  intro f hf
  simp only [common, List.mem_filter, List.mem_map] at hf
  obtain ⟨⟨a, ha, rfl⟩, -⟩ := hf
  have ha' := (List.mergeSort_perm _ _).mem_iff.mp ha
  rw [List.mem_eraseDups] at ha'
  obtain ⟨x, hx, hax⟩ := List.mem_flatMap.mp ha'
  obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hax
  exact ⟨x, hx, g, hg, rfl⟩

lemma inverse_spec {p : Poly} {s : State} {r : Poly × State} (h : inverse p s = some r)
    (hs : AtomsWF s.atoms.toList) (hp : PolyWF s.atoms.size p) (hneg : negatives p ⊆ s.nonzero) :
    Spec env F s r (fun v => (evalPoly v p)⁻¹) := by
  unfold inverse at h
  split at h
  · cases h
  · next m c =>
    cases h
    have hx := hp _ List.mem_cons_self
    refine ⟨Le.refl s, hs, ?_, fun v _ _ => ?_⟩
    · have wf : ∀ f ∈ invMono m, f.1 < s.atoms.size := by
        intro f hf
        obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
        exact hx.2 g hg
      intro x hx'
      rw [List.mem_singleton] at hx'
      subst hx'
      exact ⟨one_div_ne_zero hx.1, wf⟩
    · simp [evalMono_invMono, mul_comm]
  · next m0 c rest _ =>
    set p := (m0, c) :: rest
    set m := common p with hm
    set q := collect (scale (1 / c) (invMono m) p) with hq
    have hc : c ≠ 0 := (hp _ List.mem_cons_self).1
    have mwf : ∀ f ∈ invMono m, f.1 < s.atoms.size := by
      intro f hf
      obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
      obtain ⟨x, hx, g', hg', e⟩ := common_mem g hg
      exact e ▸ (hp x hx).2 g' hg'
    have qwf : PolyWF s.atoms.size q := by
      refine collect_wf fun z hz => ?_
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hz
      exact mulMono_wf mwf (hp x hx).2
    obtain ⟨l, wf, hk, he⟩ := intern_spec (a := .sum q) hs qwf
    set k := (intern (.sum q) s).1
    set t := (intern (.sum q) s).2
    have hr : r = ([(mulMono (invMono m) [(k, -1)], 1 / c)], { t with nonzero := m.map (·.1) ++ t.nonzero }) :=
      (Option.some.inj h).symm
    subst hr
    refine ⟨⟨l.atoms, l.forms, List.Subset.trans l.nonzero (List.subset_append_right _ _), l.nonneg⟩, wf, ?_,
      fun v hv hP => ?_⟩
    · have out : ∀ f ∈ mulMono (invMono m) [(k, -1)], f.1 < t.atoms.size :=
        mulMono_wf (fun f hf => (mwf f hf).trans_le l.size) (by simpa using hk)
      intro x hx
      rw [List.mem_singleton] at hx
      subst hx
      exact ⟨one_div_ne_zero hc, out⟩
    have vm : ∀ f ∈ m, v f.1 ≠ 0 := fun f hf => hP.1 _ (List.mem_append_left _ (List.mem_map_of_mem hf))
    have im : Good v (invMono m) := by
      intro f hf _
      obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
      exact vm g hg
    have vneg : ∀ a ∈ negatives p, v a ≠ 0 :=
      fun a ha => hP.1 a (List.mem_append_right _ (l.nonzero (hneg ha)))
    have vq : v k = evalPoly v q := hv _ _ he
    have eq : evalPoly v q = (1 / c : ℚ) * (evalMono v m)⁻¹ * evalPoly v p := by
      rw [hq, evalPoly_collect, evalPoly_scale v _ im (good_of_negatives vneg), evalMono_invMono]
    have ik : v k ≠ 0 → Good v [(k, -1)] := fun h0 => by simpa [Good] using h0
    have hm0 := evalMono_ne_zero vm
    have hc' : (c : ℝ) ≠ 0 := by exact_mod_cast hc
    have prod : evalMono v (mulMono (invMono m) [(k, -1)]) = (evalMono v m)⁻¹ * (v k)⁻¹ := by
      by_cases h0 : v k = 0
      · have knz : k ∉ (invMono m).map (·.1) := by
          intro hmem
          obtain ⟨f, hf, e⟩ := List.mem_map.mp hmem
          obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hf
          exact vm g hg (by rw [show g.1 = k from e]; exact h0)
        -- a zero new atom cannot merge with `m`, whose atoms are nonzero
        have zero : ∀ xs : Mono, k ∉ xs.map (·.1) → evalMono v (mulMono xs [(k, -1)]) = 0 := by
          intro xs
          induction xs with
          | nil => simp [mulMono, h0]
          | cons f xs ih =>
            intro hk'
            simp only [List.map_cons, List.mem_cons, not_or] at hk'
            obtain ⟨a, n⟩ := f
            rcases Nat.lt_or_gt_of_ne hk'.1 with hlt | hgt
            · have : ¬ a < k := by omega
              rw [mulMono, ite_eq_right this, ite_eq_left hlt]
              simp [h0]
            · rw [mulMono, ite_eq_left hgt, evalMono_cons, ih hk'.2, mul_zero]
        rw [zero _ knz, h0, inv_zero, mul_zero]
      · rw [(mulMono_sound v _ _ im (ik h0)).1, evalMono_invMono]
        simp
    change evalPoly v [(mulMono (invMono m) [(k, -1)], 1 / c)] = (evalPoly v p)⁻¹
    rw [evalPoly_cons, evalPoly_nil, add_zero, prod, vq, eq]
    push_cast
    field_simp

lemma squareRoot_spec {c r : Rat} (h : squareRoot c = some r) : 0 ≤ r ∧ r * r = c := by
  unfold squareRoot at h
  simp only at h
  split at h
  · next hc =>
    cases h
    simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hc
    obtain ⟨⟨h0, hn⟩, hd⟩ := hc
    have hnum : ((c.num.natAbs.sqrt : ℤ) : ℚ) * ((c.num.natAbs.sqrt : ℤ) : ℚ) = (c.num : ℚ) := by
      have : (c.num.natAbs.sqrt : ℤ) * (c.num.natAbs.sqrt : ℤ) = c.num := by
        rw [← Nat.cast_mul, hn, Int.natAbs_of_nonneg h0]
      exact_mod_cast this
    have hden : (c.den.sqrt : ℚ) * (c.den.sqrt : ℚ) = (c.den : ℚ) := by exact_mod_cast hd
    rw [Rat.mkRat_eq_div]
    refine ⟨div_nonneg (by positivity) (by positivity), ?_⟩
    rw [div_mul_div_comm, hnum, hden, Rat.num_div_den]
  · cases h

/-- The atoms `rootFactor` adds are nonzero wherever it divides by them. -/
lemma rootFactor_spec {f : Nat × Int} {s : State} (hs : AtomsWF s.atoms.toList) (hf : f.1 < s.atoms.size) :
    Le s (rootFactor f s).2 ∧ AtomsWF (rootFactor f s).2.atoms.toList ∧
      (∀ g ∈ (rootFactor f s).1, g.1 < (rootFactor f s).2.atoms.size) ∧
      ∀ v, Agree env F v (rootFactor f s).2.atoms.toList → Premises v (rootFactor f s).2 →
        (f.2 < 0 → v f.1 ≠ 0) → evalMono v (rootFactor f s).1 = Real.sqrt (v f.1 ^ f.2) ∧
          0 ≤ v f.1 ^ f.2 ∧ Good v (rootFactor f s).1 := by
  obtain ⟨a, n⟩ := f
  unfold rootFactor
  split
  · next h =>
    have heven : n % 2 = 0 := by simpa using h
    obtain ⟨j, rfl⟩ : ∃ j, n = 2 * j := ⟨n / 2, by omega⟩
    have half : (2 * j) / 2 = j := by omega
    obtain ⟨l, wf, hk, he⟩ := intern_spec (a := .abs (atomPoly a)) hs (atomPoly_wf hf)
    refine ⟨l, wf, by simpa using hk, fun v hv _ hnz => ?_⟩
    have vk : v (intern (.abs (atomPoly a)) s).1 = |v a| := by
      simpa [atomVal] using hv _ _ he
    have sq : v a ^ (2 * j) = (|v a| ^ j) ^ 2 := by
      rw [sq, ← mul_zpow, abs_mul_abs_self, zpow_mul, zpow_two]
    refine ⟨?_, sq ▸ sq_nonneg _, ?_⟩
    · simp only [half, evalMono_cons, evalMono_nil, mul_one, vk]
      rw [sq, Real.sqrt_sq (zpow_nonneg (abs_nonneg _) _)]
    · intro g hg hneg
      simp only [List.mem_singleton] at hg
      subst hg
      simp only [half] at hneg
      rw [vk]
      exact abs_ne_zero.mpr (hnz (show 2 * j < 0 by omega))
  · obtain ⟨l, wf, hk, he⟩ := intern_spec (a := .root a) hs hf
    refine ⟨⟨l.atoms, l.forms, l.nonzero, List.subset_cons_of_subset _ l.nonneg⟩, wf, by simpa using hk,
      fun v hv hP hnz => ?_⟩
    have vk : v (intern (.root a) s).1 = Real.sqrt (v a) := hv _ _ he
    have va : 0 ≤ v a := hP.2 a List.mem_cons_self
    refine ⟨?_, zpow_nonneg va _, ?_⟩
    · simp only [evalMono_cons, evalMono_nil, mul_one, vk]
      symm
      rw [Real.sqrt_eq_iff_mul_self_eq (zpow_nonneg va _) (zpow_nonneg (Real.sqrt_nonneg _) _),
        ← mul_zpow, Real.mul_self_sqrt va]
    · intro g hg hneg
      simp only [List.mem_singleton] at hg
      subst hg
      rw [vk]
      exact (Real.sqrt_ne_zero va).mpr (hnz hneg)

def rootStep (acc : Mono × State) (f : Nat × Int) : Mono × State :=
  let (g, s) := rootFactor f acc.2
  (mulMono acc.1 g, s)

lemma rootFold_spec (m : Mono) : ∀ (acc : Mono × State), AtomsWF acc.2.atoms.toList →
    (∀ g ∈ acc.1, g.1 < acc.2.atoms.size) → (∀ f ∈ m, f.1 < acc.2.atoms.size) →
    Le acc.2 (m.foldl rootStep acc).2 ∧ AtomsWF (m.foldl rootStep acc).2.atoms.toList ∧
      (∀ g ∈ (m.foldl rootStep acc).1, g.1 < (m.foldl rootStep acc).2.atoms.size) ∧
      ∀ v, Agree env F v (m.foldl rootStep acc).2.atoms.toList → Premises v (m.foldl rootStep acc).2 →
        Good v m → Good v acc.1 →
        evalMono v (m.foldl rootStep acc).1 = evalMono v acc.1 * Real.sqrt (evalMono v m) := by
  induction m with
  | nil => exact fun acc hs ha _ => ⟨Le.refl _, hs, ha, fun v _ _ _ _ => by simp⟩
  | cons f m ih =>
    intro acc hs ha hm
    obtain ⟨l, wf, out, val⟩ := rootFactor_spec env F (f := f) hs (hm f List.mem_cons_self)
    have acc' : ∀ g ∈ (rootStep acc f).1, g.1 < (rootStep acc f).2.atoms.size :=
      mulMono_wf (fun g hg => (ha g hg).trans_le l.size) out
    obtain ⟨l2, wf2, out2, val2⟩ :=
      ih (rootStep acc f) wf acc' fun g hg => (hm g (List.mem_cons_of_mem _ hg)).trans_le l.size
    refine ⟨l.trans l2, wf2, out2, fun v hv hP hg hacc => ?_⟩
    rw [good_cons] at hg
    obtain ⟨e, nn, good⟩ := val v (hv.of_le env F l2) (hP.of_le l2) hg.1
    obtain ⟨prod, good'⟩ := mulMono_sound v _ _ hacc good
    rw [List.foldl_cons, val2 v hv hP hg.2 good', evalMono_cons, Real.sqrt_mul nn, ← e]
    change evalMono v (mulMono acc.1 (rootFactor f acc.2).1) * _ = _
    rw [prod, mul_assoc]

lemma root_spec {p : Poly} {s : State} (hs : AtomsWF s.atoms.toList) (hp : PolyWF s.atoms.size p)
    (hneg : negatives p ⊆ s.nonzero) : Spec env F s (root p s) (fun v => Real.sqrt (evalPoly v p)) := by
  have whole : Spec env F s
      (atomPoly (intern (.root (intern (.sum p) s).1) (intern (.sum p) s).2).1,
        (intern (.root (intern (.sum p) s).1) (intern (.sum p) s).2).2)
      (fun v => Real.sqrt (evalPoly v p)) := by
    obtain ⟨l, wf, hk, he⟩ := intern_spec (a := .sum p) hs hp
    obtain ⟨l2, wf2, out, val⟩ := intern_atom_spec env F (a := .root (intern (.sum p) s).1) wf hk
    refine ⟨l.trans l2, wf2, out, fun v hv hP => (val v hv hP).trans ?_⟩
    exact congrArg Real.sqrt ((hv.of_le env F l2) _ _ he)
  unfold root
  split
  · exact ⟨Le.refl s, hs, by simp [PolyWF], fun v _ _ => by simp⟩
  · next m c =>
    split
    · next r hr =>
      obtain ⟨r0, rr⟩ := squareRoot_spec hr
      have hx := hp _ List.mem_cons_self
      obtain ⟨l, wf, out, val⟩ := rootFold_spec env F m ([], s) hs (by simp) hx.2
      change Spec env F s ([((m.foldl rootStep ([], s)).1, r)], (m.foldl rootStep ([], s)).2) _
      have hr0 : r ≠ 0 := fun h0 => hx.1 (by rw [← rr, h0, mul_zero])
      refine ⟨l, wf, ?_, fun v hv hP => ?_⟩
      · intro x hx'
        rw [List.mem_singleton] at hx'
        subst hx'
        exact ⟨hr0, out⟩
      have gm : Good v m := by
        have vneg : ∀ a ∈ negatives [(m, c)], v a ≠ 0 := fun a ha => hP.1 a (l.nonzero (hneg ha))
        exact good_of_negatives vneg _ List.mem_cons_self
      have r0' : (0 : ℝ) ≤ r := by exact_mod_cast r0
      have sc : Real.sqrt c = r := by
        rw [← rr, Rat.cast_mul, Real.sqrt_mul_self r0']
      have c0 : (0 : ℝ) ≤ c := by
        rw [← rr, Rat.cast_mul]
        exact mul_self_nonneg _
      simp only [evalPoly_cons, evalPoly_nil, add_zero]
      rw [val v hv hP gm (by simp [Good]), Real.sqrt_mul c0, sc, evalMono_nil, one_mul]
    · exact whole
  · exact whole

lemma literalNat_spec {e : Poly} {n : Nat} (h : literalNat e = some n) (v : Nat → ℝ) : evalPoly v e = n := by
  unfold literalNat at h
  split at h
  · cases h
    simp
  · next q =>
    split at h
    · next hq =>
      cases h
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at hq
      have : q = (q.num.toNat : ℚ) := by
        conv_lhs => rw [← Rat.num_div_den q, hq.1.1, Nat.cast_one, div_one]
        exact_mod_cast (Int.toNat_of_nonneg hq.1.2).symm
      simpa using congrArg (fun r : ℚ => (r : ℝ)) this
    · cases h
  · cases h

lemma powNat_wf {m : Nat} {p : Poly} (hp : PolyWF m p) (n : Nat) : PolyWF m (powNat p n) := by
  induction n with
  | zero => simp [powNat, PolyWF]
  | succ n ih => exact mulPoly_wf ih hp

lemma good_mulPoly {v : Nat → ℝ} {p q : Poly} (hp : ∀ x ∈ p, Good v x.1) (hq : ∀ x ∈ q, Good v x.1) :
    ∀ x ∈ mulPoly p q, Good v x.1 := by
  intro z hz
  obtain ⟨-, u, hu, e⟩ := collect_mem _ z hz
  simp only [List.mem_flatMap, List.mem_map] at hu
  obtain ⟨x, hx, y, hy, rfl⟩ := hu
  exact e ▸ (mulMono_sound v _ _ (hp x hx) (hq y hy)).2

lemma evalPoly_powNat {v : Nat → ℝ} {p : Poly} (hp : ∀ x ∈ p, Good v x.1) (n : Nat) :
    evalPoly v (powNat p n) = evalPoly v p ^ n ∧ ∀ x ∈ powNat p n, Good v x.1 := by
  induction n with
  | zero => simp [powNat, Good]
  | succ n ih =>
    refine ⟨?_, good_mulPoly ih.2 hp⟩
    rw [powNat, evalPoly_mulPoly v ih.2 hp, ih.1, pow_succ]

lemma applyFn_spec (hone : ∀ y : ℝ, F "pow" [1, y] = 1) (hpow : ∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n)
    {f : String} {args : List Poly} {s : State} (hs : AtomsWF s.atoms.toList)
    (hargs : ∀ p ∈ args, PolyWF s.atoms.size p) (hneg : ∀ p ∈ args, negatives p ⊆ s.nonzero) :
    Spec env F s (applyFn f args s) (fun v => F f (args.map (evalPoly v))) := by
  have atom := intern_atom_spec env F (a := .app f args) hs hargs
  by_cases hf : f = "pow" ∧ ∃ b e, args = [b, e]
  · obtain ⟨rfl, b, e, rfl⟩ := hf
    simp only [applyFn]
    split
    · next h =>
      obtain rfl := beq_iff_eq.mp h
      exact ⟨Le.refl s, hs, by simp [PolyWF], fun v _ _ => by simp [hone]⟩
    · split
      · next n hn =>
        refine ⟨Le.refl s, hs, powNat_wf (hargs b (by simp)) n, fun v _ hP => ?_⟩
        have good : ∀ x ∈ b, Good v x.1 := good_of_negatives fun a ha => hP.1 a (hneg b (by simp) ha)
        simp only [(evalPoly_powNat good n).1, List.map_cons, List.map_nil, literalNat_spec hn, hpow]
      · exact atom
  · simp only [applyFn]
    split
    · exact (hf ⟨rfl, _, _, rfl⟩).elim
    · exact atom

/- The run. -/

structure WF (s : State) : Prop where
  atoms : AtomsWF s.atoms.toList
  forms : ∀ p ∈ s.forms.toList, PolyWF s.atoms.size p ∧ negatives p ⊆ s.nonzero

lemma read_mem {s : State} {a : Nat} {p : Poly} (h : s.forms[a]? = some p) : p ∈ s.forms.toList :=
  Array.mem_toList_iff.mpr (Array.mem_of_getElem? h)

lemma read_val {s : State} {v : Nat → ℝ} {vs : List ℝ} (h : s.forms.toList.map (evalPoly v) = vs) {a : Nat}
    {p : Poly} (ha : s.forms[a]? = some p) : evalPoly v p = vs.getD a 0 := by
  subst h
  simp [ha]

lemma reads {s : State} {args : List Nat} {ps : List Poly} (h : args.mapM (fun i => s.forms[i]?) = some ps) :
    (∀ p ∈ ps, p ∈ s.forms.toList) ∧ ∀ (v : Nat → ℝ) vs, s.forms.toList.map (evalPoly v) = vs →
      ps.map (evalPoly v) = args.map (vs.getD · 0) := by
  induction args generalizing ps with
  | nil =>
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at h
    subst h
    simp
  | cons a args ih =>
    simp only [List.mapM_cons, Option.pure_def, Option.bind_eq_bind, Option.bind_eq_some_iff,
      Option.some.injEq] at h
    obtain ⟨p, hp, qs, hqs, rfl⟩ := h
    obtain ⟨mem, val⟩ := ih hqs
    refine ⟨List.forall_mem_cons.mpr ⟨read_mem hp, mem⟩, fun v vs hvs => ?_⟩
    rw [List.map_cons, List.map_cons, val v vs hvs, read_val hvs hp]

/-- One node's operation, before `step` checks the size and records the form. -/
lemma step_op (hone : ∀ y : ℝ, F "pow" [1, y] = 1)
    (hpow : ∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n) {s t : State}
    {n : Node} (h : step s n = some t) (hs : WF s) :
    ∃ r : Poly × State, t = { r.2 with forms := r.2.forms.push r.1, nonzero := negatives r.1 ++ r.2.nonzero } ∧
      Le s r.2 ∧ AtomsWF r.2.atoms.toList ∧ PolyWF r.2.atoms.size r.1 ∧
      ∀ v vs, Agree env F v r.2.atoms.toList → Premises v r.2 → s.forms.toList.map (evalPoly v) = vs →
        evalPoly v r.1 = nodeVal env F (vs.getD · 0) n := by
  have good : ∀ {r : State} {v : Nat → ℝ}, Le s r → Premises v r → ∀ p ∈ s.forms.toList, ∀ x ∈ p, Good v x.1 :=
    fun l hP p hp => good_of_negatives fun a ha => hP.1 a (l.nonzero ((hs.forms p hp).2 ha))
  cases n <;> simp only [step, Option.bind_eq_bind, Option.pure_def, Option.bind_eq_some_iff] at h
  case leaf i =>
    obtain ⟨r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    obtain ⟨l, wf, out, val⟩ := intern_atom_spec env F (a := .leaf i) hs.atoms trivial
    exact ⟨_, rfl, l, wf, out, fun v _ hv hP _ => val v hv hP⟩
  case lit q =>
    obtain ⟨r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    refine ⟨_, rfl, Le.refl s, hs.atoms, ?_, fun v _ _ _ _ => ?_⟩
    · by_cases hq : q = 0 <;> simp [hq, PolyWF]
    · by_cases hq : q = 0 <;> simp [hq, nodeVal]
  case add a b =>
    obtain ⟨p, hp, q, hq, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    refine ⟨_, rfl, Le.refl s, hs.atoms,
      addPoly_wf (hs.forms _ (read_mem hp)).1 (hs.forms _ (read_mem hq)).1, fun v vs _ _ hvs => ?_⟩
    rw [evalPoly_addPoly, read_val hvs hp, read_val hvs hq]
    rfl
  case mul a b =>
    obtain ⟨p, hp, q, hq, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    refine ⟨_, rfl, Le.refl s, hs.atoms,
      mulPoly_wf (hs.forms _ (read_mem hp)).1 (hs.forms _ (read_mem hq)).1, fun v vs _ hP hvs => ?_⟩
    rw [evalPoly_mulPoly v (good (Le.refl s) hP _ (read_mem hp)) (good (Le.refl s) hP _ (read_mem hq)),
      read_val hvs hp, read_val hvs hq]
    rfl
  case inv a =>
    obtain ⟨p, hp, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    have hw := hs.forms _ (read_mem hp)
    obtain ⟨l, wf, out, val⟩ := inverse_spec env F hr hs.atoms hw.1 hw.2
    refine ⟨r, rfl, l, wf, out, fun v vs hv hP hvs => ?_⟩
    exact (val v hv hP).trans (congrArg (·⁻¹) (read_val hvs hp))
  case sqrt a =>
    obtain ⟨p, hp, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    have hw := hs.forms _ (read_mem hp)
    obtain ⟨l, wf, out, val⟩ := root_spec env F hs.atoms hw.1 hw.2
    refine ⟨_, rfl, l, wf, out, fun v vs hv hP hvs => ?_⟩
    exact (val v hv hP).trans (congrArg Real.sqrt (read_val hvs hp))
  case abs a =>
    obtain ⟨p, hp, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    obtain ⟨l, wf, out, val⟩ := absolute_spec env F hs.atoms (hs.forms _ (read_mem hp)).1
    refine ⟨_, rfl, l, wf, out, fun v vs hv hP hvs => ?_⟩
    exact (val v hv hP).trans (congrArg (|·|) (read_val hvs hp))
  case app f args =>
    obtain ⟨ps, hps, r, hr, _, -, h⟩ := h
    cases Option.some.inj h
    cases Option.some.inj hr
    obtain ⟨mem, val'⟩ := reads hps
    obtain ⟨l, wf, out, val⟩ :=
      applyFn_spec env F hone hpow (f := f) hs.atoms (fun p hp => (hs.forms p (mem p hp)).1)
        fun p hp => (hs.forms p (mem p hp)).2
    refine ⟨_, rfl, l, wf, out, fun v vs hv hP hvs => ?_⟩
    exact (val v hv hP).trans (congrArg (F f) (val' v vs hvs))

lemma step_sound (hone : ∀ y : ℝ, F "pow" [1, y] = 1)
    (hpow : ∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n) {s t : State}
    {n : Node} (h : step s n = some t) (hs : WF s) :
    WF t ∧ s.atoms.toList <+: t.atoms.toList ∧ s.nonzero ⊆ t.nonzero ∧ s.nonneg ⊆ t.nonneg ∧
      ∀ v vs, Agree env F v t.atoms.toList → Premises v t → s.forms.toList.map (evalPoly v) = vs →
        t.forms.toList.map (evalPoly v) = vs ++ [nodeVal env F (vs.getD · 0) n] := by
  obtain ⟨r, rfl, l, wf, out, val⟩ := step_op env F hone hpow h hs
  refine ⟨⟨wf, ?_⟩, l.atoms, fun a ha => List.mem_append_right _ (l.nonzero ha), l.nonneg,
    fun v vs hv hP hvs => ?_⟩
  · intro p hp
    simp only [Array.toList_push, List.mem_append, List.mem_singleton] at hp
    rcases hp with hp | rfl
    · rw [l.forms] at hp
      exact ⟨(hs.forms p hp).1.mono l.size,
        fun a ha => List.mem_append_right _ (l.nonzero ((hs.forms p hp).2 ha))⟩
    · exact ⟨out, List.subset_append_left _ _⟩
  · have hP' : Premises v r.2 := ⟨fun a ha => hP.1 a (List.mem_append_right _ ha), hP.2⟩
    simp only [Array.toList_push, List.map_append, List.map_cons, List.map_nil, l.forms, hvs]
    rw [val v vs hv hP' hvs]

lemma foldlM_sound (hone : ∀ y : ℝ, F "pow" [1, y] = 1)
    (hpow : ∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n) (ns : List Node) : ∀
    {s t : State}, ns.foldlM step s = some t → WF s →
    WF t ∧ s.atoms.toList <+: t.atoms.toList ∧ s.nonzero ⊆ t.nonzero ∧ s.nonneg ⊆ t.nonneg ∧
      ∀ v vs, Agree env F v t.atoms.toList → Premises v t → s.forms.toList.map (evalPoly v) = vs →
        t.forms.toList.map (evalPoly v) =
          ns.foldl (fun vs n => vs ++ [nodeVal env F (vs.getD · 0) n]) vs := by
  induction ns with
  | nil =>
    intro s t h hs
    cases h
    exact ⟨hs, List.prefix_rfl, List.Subset.refl _, List.Subset.refl _, fun _ _ _ _ hvs => hvs⟩
  | cons n ns ih =>
    intro s t h hs
    rw [List.foldlM_cons] at h
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨wu, a1, z1, g1, val1⟩ := step_sound env F hone hpow hu hs
    obtain ⟨wt, a2, z2, g2, val2⟩ := ih h wu
    refine ⟨wt, a1.trans a2, List.Subset.trans z1 z2, List.Subset.trans g1 g2, fun v vs hv hP hvs => ?_⟩
    have hvu : Agree env F v u.atoms.toList := by
      intro k a hk
      obtain ⟨rest, e⟩ := a2
      exact hv k a (by rw [← e, List.getElem?_append_left (List.getElem?_eq_some_iff.mp hk).1, hk])
    exact val2 v _ hv hP (val1 v vs hvu ⟨fun a ha => hP.1 a (z2 ha), fun a ha => hP.2 a (g2 ha)⟩ hvs)

/-- Under the reported premises the normal forms have the nodes' values, node by node. -/
theorem run_sound (hone : ∀ y : ℝ, F "pow" [1, y] = 1)
    (hpow : ∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n) {ns : List Node} {s : State}
    (h : run ns = some s)
    (hnz : ∀ a ∈ s.nonzero, atomValue env F s.atoms.toList a ≠ 0)
    (hnn : ∀ a ∈ s.nonneg, 0 ≤ atomValue env F s.atoms.toList a) :
    s.forms.toList.map (evalPoly (atomValue env F s.atoms.toList)) = nodeValues env F ns := by
  have h0 : WF {} := ⟨by simp [AtomsWF], by simp⟩
  obtain ⟨wf, -, -, -, val⟩ := foldlM_sound env F hone hpow ns h h0
  exact val _ [] (agree_atomValue env F wf.atoms) ⟨hnz, hnn⟩ rfl

/-- `run_sound` is not vacuous: its hypotheses hold together on x⁻¹ at x = 2 under real powers, where the run
    reports the premise x ≠ 0 and the form's value is the program's. -/
theorem run_sound_witness : ∃ (env : Nat → ℝ) (F : String → List ℝ → ℝ) (ns : List Node) (s : State),
    (∀ y : ℝ, F "pow" [1, y] = 1) ∧ (∀ (x : ℝ) (n : ℕ), F "pow" [x, (n : ℝ)] = x ^ n) ∧ run ns = some s ∧
    s.nonzero = [0] ∧ (∀ a ∈ s.nonzero, atomValue env F s.atoms.toList a ≠ 0) ∧
    (∀ a ∈ s.nonneg, 0 ≤ atomValue env F s.atoms.toList a) ∧ nodeValues env F ns = [2, 2⁻¹] := by
  classical
  refine ⟨fun _ => 2, fun _ xs => if h : ∃ n : ℕ, xs.getD 1 0 = n then xs.getD 0 0 ^ h.choose else 1,
    [.leaf 0, .inv 0], ⟨#[.leaf 0], #[[([(0, 1)], 1)], [([(0, -1)], 1)]], [0], []⟩, ?_, ?_, ?_, rfl, ?_, ?_, ?_⟩
  · intro y
    show (if h : ∃ n : ℕ, ([1, y] : List ℝ).getD 1 0 = n then ([1, y] : List ℝ).getD 0 0 ^ h.choose else 1) = 1
    split <;> simp
  · intro x n
    have h : ∃ k : ℕ, ([x, (n : ℝ)] : List ℝ).getD 1 0 = k := ⟨n, rfl⟩
    show (if h : ∃ k : ℕ, ([x, (n : ℝ)] : List ℝ).getD 1 0 = k then ([x, (n : ℝ)] : List ℝ).getD 0 0 ^ h.choose
      else 1) = x ^ n
    simp only [h, ↓reduceDIte]
    have e : (h.choose : ℝ) = n := h.choose_spec.symm
    rw [Nat.cast_injective e]
    rfl
  · with_unfolding_all rfl
  · simp [atomValue, atomList, atomVal]
  · simp
  · simp [nodeValues, nodeVal]

end
end TensorEngine.Core.StepLaw
