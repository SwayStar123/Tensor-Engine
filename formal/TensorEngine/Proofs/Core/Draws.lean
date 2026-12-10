/- Soundness of the draw-independence deciders (`Core/Draws.lean`, `tensor_engine/draws.py`).

   `apart_sound`: accepted source sets are pairwise disjoint, the streamed one beside empty sets only; `apart_indep`:
   with the sources other than the streamed one mutually independent (graph inputs among them: an assumption of
   `draws.summands_apart`), the source tuples of the sets without it are mutually independent, and a set with it
   leaves every other set empty (its tuple constant).

   The flip model (`freshSum_sound`, `isPrivate_sound`). A value is a function of the draws' signs `σ` (the init
   with its draws' signs flipped) into an additive group `R`. `Interp` states what each fact the engine supplies says of
   the values (`Model`): a node's value reads only its `reads`, a zero node is zero, a fixed one constant; an op's
   output is its `map` of its input slots and its parameter, additive in each linear slot (in the parameter, an
   unmapped matrix), a sum of one additive term per slot plus its parameter term (`sum`, `Primitive.slot_sum`), affine at a fixed parameter
   and zero at zero inputs (`affine`, `zeroAffine`); a drawn parameter is odd in its draw's sign, an unmapped
   parameter term additive in it. `Balanced U v`: `v` averages to zero over the sign flips of the draws `U`, so its
   pairing with any value the flips fix does too (`pairing`), hence has expectation zero under an init law invariant
   under them (a centred symmetric draw's). `freshSum_sound`: every live summand but one is balanced over draws that
   fix every other summand. Not covered: that the facts hold (the provenance's reads, the primitives' rules), the
   growth conditions and the Gaussian law (they carry the limit step: relative overlaps vanish at growing width), the
   text protocol. -/
import Mathlib.Algebra.BigOperators.Group.Finset.Powerset
import Mathlib.Probability.Independence.Basic
import TensorEngine.Core.Draws

namespace TensorEngine.Core.Draws

open Finset

/-! ### apart -/

theorem apart_sound_aux (s : ℕ) : ∀ (parts : List (List ℕ)) (seen : List ℕ), apart s seen parts = true →
    (∀ p ∈ parts, (∀ x ∈ p, x ∉ seen) ∧ (s ∈ p ++ seen → p = [] ∨ seen = [])) ∧
    parts.Pairwise fun a b => (∀ x ∈ a, x ∉ b) ∧ (s ∈ a ++ b → a = [] ∨ b = [])
  | [], _, _ => by simp
  | p :: ps, seen, h => by
    simp only [apart] at h
    simp at h
    obtain ⟨⟨hdis, hs⟩, hrest⟩ := h
    obtain ⟨hps, hpw⟩ := apart_sound_aux s ps (seen ++ p) hrest
    have hp : (∀ x ∈ p, x ∉ seen) ∧ (s ∈ p ++ seen → p = [] ∨ seen = []) := by
      refine ⟨hdis, fun hm => ?_⟩
      rcases hs with hs | hs
      · exact hs
      · exact absurd hm (by simpa using hs)
    refine ⟨fun q hq => ?_, List.pairwise_cons.2 ⟨fun q hq => ?_, hpw⟩⟩
    · rcases List.mem_cons.1 hq with rfl | hq
      · exact hp
      · obtain ⟨h1, h2⟩ := hps q hq
        refine ⟨fun x hx hm => h1 x hx (List.mem_append_left _ hm), fun hm => ?_⟩
        rcases h2 (by simp only [List.mem_append] at hm ⊢; tauto) with h | h
        · exact Or.inl h
        · exact Or.inr (List.append_eq_nil_iff.1 h).1
    · obtain ⟨h1, h2⟩ := hps q hq
      refine ⟨fun x hx hm => h1 x hm (List.mem_append_right _ hx), fun hm => ?_⟩
      rcases h2 (by simp only [List.mem_append] at hm ⊢; tauto) with h | h
      · exact Or.inr h
      · exact Or.inl (List.append_eq_nil_iff.1 h).2

/-- Accepted source sets are pairwise disjoint, and one holding the streamed source `s` meets only empty ones. -/
theorem apart_sound {s : ℕ} {parts : List (List ℕ)} (h : apart s [] parts = true) :
    parts.Pairwise fun a b => (∀ x ∈ a, x ∉ b) ∧ (s ∈ a ++ b → a = [] ∨ b = []) :=
  (apart_sound_aux s parts [] h).2

open MeasureTheory ProbabilityTheory in
/-- Mutually independent σ-algebras, joined over pairwise disjoint blocks, stay mutually independent. -/
lemma iIndep_blocks {Ω ι κ : Type*} [mΩ : MeasurableSpace Ω] {μ : Measure Ω} {m : κ → MeasurableSpace Ω}
    (h_le : ∀ i, m i ≤ mΩ) (h : iIndep m μ) {B : ι → Set κ} (hB : Pairwise fun a b => Disjoint (B a) (B b)) :
    iIndep (fun b => ⨆ i ∈ B b, m i) μ := by
  classical
  refine iIndepSets.iIndep (fun b => iSup₂_le fun i _ => h_le i)
    (fun b => piiUnionInter (fun n => {s | MeasurableSet[m n] s}) (B b))
    (fun b => isPiSystem_piiUnionInter _ (fun n => @MeasurableSpace.isPiSystem_measurableSet Ω (m n)) _)
    (fun b => (generateFrom_piiUnionInter_measurableSet m (B b)).symm) ?_
  rw [iIndepSets_iff]
  intro s f hf
  have hex : ∀ b, ∃ (t : Finset κ) (g : κ → Set Ω), b ∈ s →
      ↑t ⊆ B b ∧ (∀ x ∈ t, MeasurableSet[m x] (g x)) ∧ f b = ⋂ x ∈ t, g x := fun b => by
    by_cases hb : b ∈ s
    · obtain ⟨t, ht, g, hg, hfg⟩ := hf b hb
      exact ⟨t, g, fun _ => ⟨ht, hg, hfg⟩⟩
    · exact ⟨∅, fun _ => Set.univ, fun h => absurd h hb⟩
  choose p g hpg using hex
  have hdis : ∀ b ∈ s, ∀ b' ∈ s, ∀ i, i ∈ p b → i ∈ p b' → b = b' := fun b hb b' hb' i hi hi' => by
    by_contra hne
    exact Set.disjoint_left.1 (hB hne) ((hpg b hb).1 hi) ((hpg b' hb').1 hi')
  let G : κ → Set Ω := fun i => ⋂ b ∈ s.filter (fun b => i ∈ p b), g b i
  have hG : ∀ b ∈ s, ∀ i ∈ p b, G i = g b i := fun b hb i hi => by
    have : s.filter (fun b => i ∈ p b) = {b} := by
      ext b'
      simp only [Finset.mem_filter, Finset.mem_singleton]
      exact ⟨fun h => hdis b' h.1 b hb i h.2 hi, fun h => h ▸ ⟨hb, hi⟩⟩
    change ⋂ b' ∈ s.filter (fun b => i ∈ p b), g b' i = g b i
    rw [this, Finset.set_biInter_singleton]
  have hGm : ∀ i ∈ s.biUnion p, MeasurableSet[m i] (G i) := fun i _ =>
    @Finset.measurableSet_biInter _ _ (m i) _ _ fun b hb =>
      (hpg b (Finset.mem_filter.1 hb).1).2.1 i (Finset.mem_filter.1 hb).2
  have hinter : ⋂ b ∈ s, f b = ⋂ i ∈ s.biUnion p, G i := by
    ext ω
    simp only [Set.mem_iInter, Finset.mem_biUnion, G, Finset.mem_filter]
    constructor
    · intro hω i _ b hb
      have := hω b hb.1
      rw [(hpg b hb.1).2.2] at this
      exact Set.mem_iInter₂.1 this i hb.2
    · intro hω b hb
      rw [(hpg b hb).2.2]
      exact Set.mem_iInter₂.2 fun i hi => hω i ⟨b, hb, hi⟩ b ⟨hb, hi⟩
  rw [hinter, h.meas_biInter hGm, Finset.prod_biUnion fun b hb b' hb' hne =>
    Finset.disjoint_left.2 fun i hi hi' => hne (hdis b hb b' hb' i hi hi')]
  refine Finset.prod_congr rfl fun b hb => ?_
  rw [(hpg b hb).2.2, h.meas_biInter fun i hi => (hpg b hb).2.1 i hi]
  exact Finset.prod_congr rfl fun i hi => by rw [hG b hb i hi]

open MeasureTheory ProbabilityTheory in
/-- With the sources other than the streamed `s` mutually independent, an accepted family's source tuples are: those
    of the sets without `s` mutually independent, and a set holding `s` leaves every other set empty. -/
theorem apart_indep {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {β : ℕ → Type*} [∀ i, MeasurableSpace (β i)]
    {X : ∀ i, Ω → β i} {s : ℕ} (hX : iIndepFun (fun k : {k // k ≠ s} => X k) μ) (hm : ∀ i, Measurable (X i))
    {parts : List (List ℕ)} (h : apart s [] parts = true) :
    (∀ (i j : Fin parts.length), i ≠ j → s ∈ parts[i] → parts[j] = []) ∧
      iIndepFun (fun (i : {i : Fin parts.length // s ∉ parts[i]}) ω (k : parts[i.1].toFinset) => X k ω) μ := by
  have hpw := List.pairwise_iff_getElem.1 (apart_sound h)
  have pair : ∀ i j : Fin parts.length, i ≠ j →
      (∀ x ∈ parts[i], x ∉ parts[j]) ∧ (s ∈ parts[i] ++ parts[j] → parts[i] = [] ∨ parts[j] = []) := by
    intro i j hij
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hij) with hlt | hlt
    · exact hpw i j i.2 j.2 hlt
    · obtain ⟨h1, h2⟩ := hpw j i j.2 i.2 hlt
      exact ⟨fun x hx hx' => h1 x hx' hx, fun hs => (h2 (by simp only [List.mem_append] at hs ⊢; tauto)).symm⟩
  refine ⟨fun i j hij hs => ((pair i j hij).2 (List.mem_append_left _ hs)).resolve_left
    fun he => by simp [he] at hs, ?_⟩
  rw [iIndepFun_iff_iIndep] at hX
  refine (iIndepFun_iff_iIndep (fun _ => MeasurableSpace.pi) _ _).2 <| iIndep_of_iIndep_of_le (iIndep_blocks (fun k => (hm k.1).comap_le) hX
    (B := fun i : {i : Fin parts.length // s ∉ parts[i]} => Set.ofPred fun k : {k // k ≠ s} => k.1 ∈ parts[i.1])
    fun i j hij => Set.disjoint_left.2 fun k hk hk' => (pair i.1 j.1 fun he => hij (Subtype.ext he)).1 k.1 hk hk')
    fun i => ?_
  simp only [MeasurableSpace.pi, MeasurableSpace.comap_iSup, MeasurableSpace.comap_comp]
  refine iSup_le fun k => ?_
  have hk := List.mem_toFinset.1 k.2
  have hks : (k : ℕ) ≠ s := fun he => i.2 (by rwa [he] at hk)
  exact le_iSup₂ (f := fun (k' : {k // k ≠ s}) (_ : k' ∈ Set.ofPred fun k : {k // k ≠ s} => k.1 ∈ parts[i.1]) =>
    MeasurableSpace.comap (X k') inferInstance) ⟨k, hks⟩ hk

/-! ### Flips -/

variable {R : Type*} [AddCommGroup R]

/-- The signs `σ` with the draws in `s` flipped. -/
def flip (s : Finset ℕ) (σ : ℕ → ℤ) : ℕ → ℤ := fun i => if i ∈ s then -σ i else σ i

/-- `v` averages to zero over the flips of the draws `U`. -/
def Balanced (U : Finset ℕ) (v : (ℕ → ℤ) → R) : Prop := ∀ σ, ∑ s ∈ U.powerset, v (flip s σ) = 0

/-- The flips of `U` leave `v` unchanged. -/
def Fixed (U : Finset ℕ) (v : (ℕ → ℤ) → R) : Prop := ∀ σ, ∀ s ⊆ U, v (flip s σ) = v σ

/-- `v` reads only the draws in `r`. -/
def ReadsOnly (r : List ℕ) (v : (ℕ → ℤ) → R) : Prop := ∀ σ τ, (∀ i ∈ r, σ i = τ i) → v σ = v τ

def Const (v : (ℕ → ℤ) → R) : Prop := ∀ σ τ, v σ = v τ

def Additive (f : R → R) : Prop := ∀ a b, f (a + b) = f a + f b

lemma flip_empty (σ : ℕ → ℤ) : flip ∅ σ = σ := by
  funext i
  simp [flip]

lemma flip_insert {a : ℕ} {t : Finset ℕ} (ha : a ∉ t) (σ : ℕ → ℤ) : flip (insert a t) σ = flip t (flip {a} σ) := by
  funext i
  by_cases hi : i = a
  · subst hi
    simp [flip, ha]
  · simp [flip, hi]

lemma balanced_insert {U : Finset ℕ} {v : (ℕ → ℤ) → R} (a : ℕ) (h : Balanced U v) : Balanced (insert a U) v := by
  intro σ
  by_cases ha : a ∈ U
  · rw [Finset.insert_eq_of_mem ha]
    exact h σ
  rw [Finset.sum_powerset_insert ha, h σ, zero_add, ← h (flip {a} σ)]
  refine Finset.sum_congr rfl fun t ht => ?_
  rw [flip_insert fun hat => ha (Finset.mem_powerset.1 ht hat)]

lemma Balanced.mono {U V : Finset ℕ} {v : (ℕ → ℤ) → R} (h : Balanced U v) (hUV : U ⊆ V) : Balanced V v := by
  have key : ∀ D : Finset ℕ, Balanced (U ∪ D) v := by
    intro D
    induction D using Finset.induction_on with
    | empty => simpa using h
    | insert a D _ ih => simpa [Finset.union_insert] using balanced_insert a ih
  simpa [Finset.union_sdiff_of_subset hUV] using key (V \ U)

lemma balanced_of_odd {w : ℕ} {v : (ℕ → ℤ) → R} (h : ∀ σ, v (flip {w} σ) = -v σ) : Balanced {w} v := by
  intro σ
  rw [← Finset.insert_empty, Finset.sum_powerset_insert (Finset.notMem_empty w)]
  simp [flip_empty, h]

omit [AddCommGroup R] in
lemma fixed_of_reads {r : List ℕ} {U : Finset ℕ} {v : (ℕ → ℤ) → R} (hv : ReadsOnly r v) (hU : ∀ w ∈ U, w ∉ r) :
    Fixed U v := fun σ s hs => hv _ _ fun i hi => by
  have : i ∉ s := fun h => hU i (hs h) hi
  simp [flip, this]

omit [AddCommGroup R] in
lemma fixed_of_const {U : Finset ℕ} {v : (ℕ → ℤ) → R} (hv : Const v) : Fixed U v := fun _ _ _ => hv _ _

lemma Balanced.congr {U : Finset ℕ} {v v' : (ℕ → ℤ) → R} (h : Balanced U v) (e : ∀ σ, v' σ = v σ) :
    Balanced U v' := fun σ => by simpa [e] using h σ

lemma balanced_zero {U : Finset ℕ} : Balanced U fun _ => (0 : R) := fun σ => by simp

lemma Balanced.add {U : Finset ℕ} {a b : (ℕ → ℤ) → R} (ha : Balanced U a) (hb : Balanced U b) :
    Balanced U fun σ => a σ + b σ := fun σ => by rw [Finset.sum_add_distrib, ha σ, hb σ, add_zero]

lemma Balanced.hom {U : Finset ℕ} {v : (ℕ → ℤ) → R} (h : Balanced U v) (A : R →+ R) :
    Balanced U fun σ => A (v σ) := fun σ => by rw [← map_sum, h σ, map_zero]

lemma balanced_sum {U : Finset ℕ} {n : ℕ} {v : ℕ → (ℕ → ℤ) → R} (h : ∀ i < n, Balanced U (v i)) :
    Balanced U fun σ => ∑ i ∈ range n, v i σ := fun σ => by
  rw [Finset.sum_comm]
  exact Finset.sum_eq_zero fun i hi => h i (Finset.mem_range.1 hi) σ

/-- Through a map additive in slot `i`, the flips fixing the map and the other slots: a balanced slot `i` gives a
    balanced output. -/
lemma balanced_slot {F : (ℕ → ℤ) → (ℕ → R) → R} {xs : (ℕ → ℤ) → ℕ → R} {U : Finset ℕ} {i : ℕ}
    (hF : ∀ σ f, Additive fun a => F σ (Function.update f i a)) (hFU : ∀ σ, ∀ s ⊆ U, F (flip s σ) = F σ)
    (hi : Balanced U fun σ => xs σ i) (hj : ∀ j ≠ i, Fixed U fun σ => xs σ j) :
    Balanced U fun σ => F σ (xs σ) := by
  intro σ
  let G : R →+ R := AddMonoidHom.mk' (fun a => F σ (Function.update (xs σ) i a)) (hF σ (xs σ))
  have e : ∀ s ∈ U.powerset, F (flip s σ) (xs (flip s σ)) = G (xs (flip s σ) i) := fun s hs => by
    have hs := Finset.mem_powerset.1 hs
    rw [hFU σ s hs]
    congr 1
    funext j
    by_cases hji : j = i
    · subst hji
      simp
    · simp [hji, hj j hji σ s hs]
  rw [Finset.sum_congr rfl e, ← map_sum, hi σ, map_zero]

lemma additive_neg {f : R → R} (hf : Additive f) (a : R) : f (-a) = -f a :=
  (AddMonoidHom.mk' f hf).map_neg a

/-- A balanced value's pairing with a value the flips fix averages to zero. -/
theorem pairing {S T : Type*} [AddCommGroup S] [AddCommGroup T] {U : Finset ℕ} {a : (ℕ → ℤ) → R}
    {b : (ℕ → ℤ) → S} (ha : Balanced U a) (hb : Fixed U b) (B : R →+ S →+ T) (σ : ℕ → ℤ) :
    ∑ s ∈ U.powerset, B (a (flip s σ)) (b (flip s σ)) = 0 := by
  rw [Finset.sum_congr rfl fun s hs => by rw [hb σ s (Finset.mem_powerset.1 hs)], ← AddMonoidHom.finsetSum_apply,
    ← map_sum, ha σ, map_zero, AddMonoidHom.zero_apply]

/-! ### The model -/

/-- Values of a graph's nodes, its ops' parameters and parameter terms, and its ops' maps (slots, parameter). -/
structure Model (R : Type*) where
  val : ℕ → (ℕ → ℤ) → R
  par : ℕ → (ℕ → ℤ) → R
  own : ℕ → (ℕ → ℤ) → R
  map : ℕ → (ℕ → R) → R → R

def Model.term (M : Model R) (t : Term) : (ℕ → ℤ) → R := if t.own then M.own t.node else M.val t.node

/-- The input slots of an op reading `args` (zero past them). -/
def Model.slots (M : Model R) (args : List ℕ) (σ : ℕ → ℤ) : ℕ → R := fun j => (args.map fun a => M.val a σ).getD j 0

/-- What the facts of graph `g` state of the model's values. -/
structure Interp (g : Graph) (M : Model R) : Prop where
  reads : ∀ k n, g[k]? = some n → ReadsOnly n.reads (M.val k)
  zero : ∀ k n, g[k]? = some n → n.zero = true → ∀ σ, M.val k σ = 0
  fixed : ∀ k n, g[k]? = some n → n.random = false → Const (M.val k)
  out : ∀ k o, opAt g k = some o → ∀ σ, M.val k σ = M.map k (M.slots o.args σ) (M.par k σ)
  linear : ∀ k o, opAt g k = some o → ∀ i ∈ o.linear, ∀ f p, Additive fun a => M.map k (Function.update f i a) p
  sum : ∀ k o, opAt g k = some o → o.sum = true → ∃ A : ℕ → R →+ R, ∀ σ,
    M.val k σ = ∑ i ∈ range o.args.length, A i (M.slots o.args σ i) + if o.param.isSome then M.own k σ else 0
  affine : ∀ k o, opAt g k = some o → o.affine = true → ∀ p, ∃ A : ℕ → R →+ R, ∀ f,
    M.map k f p = ∑ i ∈ range o.args.length, A i (f i) + M.map k 0 p
  zeroAffine : ∀ k o, opAt g k = some o → o.zeroAffine = true → ∀ σ, M.map k 0 (M.par k σ) = 0
  known : ∀ k, (paramAt g k).all (!·.random) = true → Const (M.par k) ∧ Const (M.own k)
  param : ∀ k p, paramAt g k = some p → ReadsOnly [p.draw] (M.par k) ∧ ReadsOnly [p.draw] (M.own k)
  drawn : ∀ k p, paramAt g k = some p → p.drawn = true → ∀ σ, M.par k (flip {p.draw} σ) = -M.par k σ
  own : ∀ k p, paramAt g k = some p → p.mapped = false → ∃ A : R →+ R, ∀ σ, M.own k σ = A (M.par k σ)
  matrix : ∀ k p, paramAt g k = some p → p.mapped = false → p.linear = true → ∀ f, Additive (M.map k f)
  zeroParam : ∀ k p, paramAt g k = some p → p.zero = true → ∀ σ, M.own k σ = 0

/-- The graph's draws. -/
def draws (g : Graph) : List ℕ := (List.range g.size).filterMap fun k => (paramAt g k).map (·.draw)

/-- The draws no term of `other` reads. -/
def free (g : Graph) (other : List Term) : Finset ℕ := ((draws g).filter fun w => other.all (unread g w)).toFinset

variable {g : Graph} {M : Model R}

lemma opAt_node {k : ℕ} {o : Op} (h : opAt g k = some o) : ∃ n, g[k]? = some n ∧ n.op = some o := by
  unfold opAt at h
  cases hn : g[k]? with
  | none => simp [hn] at h
  | some n => exact ⟨n, rfl, by simpa [hn] using h⟩

lemma paramAt_of_opAt {k : ℕ} {o : Op} (h : opAt g k = some o) : paramAt g k = o.param := by
  simp [paramAt, h]

lemma mem_draws {k : ℕ} {p : Param} (h : paramAt g k = some p) : p.draw ∈ draws g := by
  have hk : k < g.size := by
    unfold paramAt opAt at h
    by_contra hk
    simp [Array.getElem?_eq_none (by omega : g.size ≤ k)] at h
  exact List.mem_filterMap.2 ⟨k, List.mem_range.2 hk, by simp [h]⟩

lemma free_mono {other other' : List Term} (h : ∀ t ∈ other, t ∈ other') : free g other' ⊆ free g other := by
  intro w hw
  simp only [free, List.mem_toFinset, List.mem_filter, List.all_eq_true] at hw ⊢
  exact ⟨hw.1, fun t ht => hw.2 t (h t ht)⟩

lemma unread_of_free {other : List Term} {w : ℕ} (hw : w ∈ free g other) {t : Term} (ht : t ∈ other) :
    unread g w t = true := by
  simp only [free, List.mem_toFinset, List.mem_filter, List.all_eq_true] at hw
  exact hw.2 t ht

lemma unreadAt_node {w i : ℕ} (h : unreadAt g w i = true) : ∃ n, g[i]? = some n ∧ w ∉ n.reads := by
  unfold unreadAt at h
  cases hn : g[i]? with
  | none => simp [hn] at h
  | some n => exact ⟨n, rfl, by simpa [hn] using h⟩

lemma fixed_val (hI : Interp g M) {U : Finset ℕ} {i : ℕ} (h : ∀ w ∈ U, unreadAt g w i = true) :
    Fixed U (M.val i) := by
  cases hn : g[i]? with
  | none =>
    intro σ s hs
    by_cases hU : U = ∅
    · subst hU
      simp [Finset.subset_empty.1 hs, flip_empty]
    · obtain ⟨w, hw⟩ := Finset.nonempty_iff_ne_empty.2 hU
      obtain ⟨n, hn', _⟩ := unreadAt_node (h w hw)
      simp [hn] at hn'
  | some n =>
    exact fixed_of_reads (hI.reads i n hn) fun w hw => by
      obtain ⟨n', hn', hr⟩ := unreadAt_node (h w hw)
      rw [hn] at hn'
      cases hn'
      exact hr

/-- A term of `other` is fixed by the flips of the draws `other` leaves free. -/
lemma fixed_term (hI : Interp g M) {other : List Term} {t : Term} (ht : t ∈ other) :
    Fixed (free g other) (M.term t) := by
  unfold Model.term
  by_cases ho : t.own
  · simp only [ho, ite_true]
    cases hp : paramAt g t.node with
    | none =>
      have := (hI.known t.node (by simp [hp])).2
      exact fixed_of_const this
    | some p =>
      refine fixed_of_reads (hI.param t.node p hp).2 fun w hw hm => ?_
      have := unread_of_free hw ht
      simp [unread, ho, hp] at this
      simp at hm
      exact this hm.symm
  · simp only [ho, ite_false, Bool.false_eq_true]
    exact fixed_val hI fun w hw => by simpa [unread, ho] using unread_of_free hw ht

lemma fixed_slots (hI : Interp g M) {U : Finset ℕ} {args : List ℕ} {i : ℕ}
    (h : ∀ w ∈ U, ∀ a ∈ args.eraseIdx i, unreadAt g w a = true) {j : ℕ} (hji : j ≠ i) :
    Fixed U fun σ => M.slots args σ j := by
  intro σ s hs
  simp only [Model.slots, List.getD_eq_getElem?_getD, List.getElem?_map]
  cases hj : args[j]? with
  | none => rfl
  | some a =>
    have hmem : a ∈ args.eraseIdx i := by
      obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hj
      exact List.mem_eraseIdx_iff_getElem.2 ⟨j, hlt, hji, rfl⟩
    simp only [Option.map_some, Option.getD_some]
    exact fixed_val hI (fun w hw => h w hw a hmem) σ s hs

lemma slots_at {args : List ℕ} {i a : ℕ} (h : args[i]? = some a) (σ : ℕ → ℤ) : M.slots args σ i = M.val a σ := by
  simp [Model.slots, List.getD_eq_getElem?_getD, h]

lemma fixed_factor {l : List Term} {U : Finset ℕ} {m : ℕ} (h : ∀ t, l[m]? = some t → Fixed U (M.term t)) :
    Fixed U fun σ => (l.map fun t => M.term t σ).getD m 0 := by
  intro σ s hs
  simp only [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases hm : l[m]? with
  | none => rfl
  | some t => simpa using h t hm σ s hs

lemma factor_at {l : List Term} {j : ℕ} (hj : j < l.length) (σ : ℕ → ℤ) :
    (l.map fun t => M.term t σ).getD j 0 = M.term (l.getD j default) σ := by
  simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj]

/-- Each slot of an op whose arguments are zero or balanced is balanced. -/
lemma balanced_slots (hI : Interp g M) {U : Finset ℕ} {args : List ℕ}
    (h : ∀ a ∈ args, zero g ⟨a, false⟩ = true ∨ Balanced U (M.val a)) : ∀ i < args.length,
    Balanced U fun σ => M.slots args σ i := by
  intro i hi
  have hs := slots_at (M := M) (List.getElem?_eq_getElem hi)
  rcases h _ (List.getElem_mem hi) with hz | hb
  · simp only [zero, Bool.false_eq_true, ite_false] at hz
    cases hn : g[args[i]]? with
    | none => simp [hn] at hz
    | some n =>
      have hz' := hI.zero _ n hn (by simpa [hn] using hz)
      exact balanced_zero.congr fun σ => by rw [hs, hz']
  · exact hb.congr fun σ => hs σ

/-- Soundness of `fresh`: a fresh term averages to zero over the flips of the draws no term of `other` reads. -/
theorem fresh_sound (hI : Interp g M) : ∀ (fuel : ℕ) (t : Term) (other : List Term), fresh g fuel t other = true →
    Balanced (free g other) (M.term t)
  | 0, _, _, h => by simp [fresh] at h
  | fuel + 1, t, other, h => by
    unfold fresh at h
    cases ho : opAt g t.node with
    | none => simp [ho] at h
    | some o =>
      simp only [ho, Bool.and_eq_true, Bool.or_eq_true] at h
      obtain ⟨-, hcarried | ⟨hnot, hrest⟩⟩ := h
      · -- a private draw carried linearly
        cases hp : o.param with
        | none => simp [hp] at hcarried
        | some p =>
          simp only [hp, Option.any_some, Bool.and_eq_true, Bool.not_eq_true', Bool.or_eq_true] at hcarried
          obtain ⟨⟨⟨⟨hmapped, hlin⟩, hpriv⟩, -⟩, hother⟩ := hcarried
          have hpa : paramAt g t.node = some p := by rw [paramAt_of_opAt ho, hp]
          have hpriv' : p.drawn = true ∧ ∀ a ∈ o.args, unreadAt g p.draw a = true := by
            simpa [isPrivate, ho, hp] using hpriv
          have hodd := hI.drawn _ _ hpa hpriv'.1
          have hw : p.draw ∈ free g other := by
            simp only [free, List.mem_toFinset, List.mem_filter]
            exact ⟨mem_draws hpa, hother⟩
          refine (balanced_of_odd fun σ => ?_).mono (Finset.singleton_subset_iff.2 hw)
          unfold Model.term
          by_cases hown : t.own
          · obtain ⟨A, hA⟩ := hI.own _ _ hpa hmapped
            simp only [hown, ite_true, hA, hodd, map_neg]
          · have hl : p.linear = true := by simpa [hown] using hlin
            simp only [hown, Bool.false_eq_true, ite_false]
            have hslots : M.slots o.args (flip {p.draw} σ) = M.slots o.args σ := by
              funext j
              simp only [Model.slots, List.getD_eq_getElem?_getD, List.getElem?_map]
              cases hj : o.args[j]? with
              | none => rfl
              | some a =>
                simp only [Option.map_some, Option.getD_some]
                exact fixed_val hI (fun w hw => by
                  rw [Finset.mem_singleton.1 hw]
                  exact hpriv'.2 a (List.mem_of_getElem? hj)) σ _ subset_rfl
            rw [hI.out _ _ ho, hI.out _ _ ho, hslots, hodd]
            exact additive_neg (hI.matrix _ _ hpa hmapped hl _) _
      · have hown : t.own = false := by simpa using hnot
        have hval : M.term t = M.val t.node := by simp [Model.term, hown]
        rw [hval]
        have hpo := paramAt_of_opAt ho
        split_ifs at hrest with hsum haff
        · -- a sum of one linear term per slot
          simp only [Bool.and_eq_true, List.all_eq_true, List.mem_append, List.mem_map, Bool.or_eq_true] at hrest
          obtain ⟨-, hterms⟩ := hrest
          obtain ⟨A, hA⟩ := hI.sum _ _ ho hsum
          have hargs : ∀ a ∈ o.args, zero g ⟨a, false⟩ = true ∨ Balanced (free g other) (M.val a) :=
            fun a ha => (hterms ⟨a, false⟩ (Or.inl ⟨a, ha, rfl⟩)).imp id fun hf => by
              simpa [Model.term] using fresh_sound hI fuel _ other hf
          refine (Balanced.add (balanced_sum fun i hi => (balanced_slots hI hargs i hi).hom (A i)) ?_).congr
            (hA ·)
          cases hp : o.param with
          | none => simpa using balanced_zero
          | some p =>
            have hpa : paramAt g t.node = some p := by rw [hpo, hp]
            simp only [Option.isSome_some, ite_true]
            rcases hterms ⟨t.node, true⟩ (Or.inr (by simp [ownTerm, hp])) with hz | hf
            · have hz' := hI.zeroParam _ _ hpa (by simpa [zero, hpa] using hz)
              exact balanced_zero.congr hz'
            · simpa [Model.term] using fresh_sound hI fuel _ other hf
        · -- affine at a fixed parameter, zero at zero inputs
          simp only [Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true] at hrest haff
          obtain ⟨hza, hargs⟩ := hrest
          have hargs' : ∀ a ∈ o.args, zero g ⟨a, false⟩ = true ∨ Balanced (free g other) (M.val a) :=
            fun a ha => (hargs a ha).imp id fun hf => by simpa [Model.term] using fresh_sound hI fuel _ other hf
          have hc := (hI.known t.node (by rw [hpo]; exact haff.2)).1
          obtain ⟨A, hA⟩ := hI.affine _ _ ho haff.1 (M.par t.node fun _ => 0)
          refine (balanced_sum fun i hi => (balanced_slots hI hargs' i hi).hom (A i)).congr fun σ => ?_
          rw [hI.out _ _ ho, hc σ (fun _ => 0), hA, ← hc σ (fun _ => 0), hI.zeroAffine _ _ ho hza, add_zero]
        · -- linear in one slot, the others and the parameter read by `other`'s extension
          simp only [List.any_eq_true] at hrest
          obtain ⟨i, hi, hai⟩ := hrest
          cases ha : o.args[i]? with
          | none => simp [ha] at hai
          | some a =>
            simp only [ha] at hai
            set other' := other ++ (o.args.eraseIdx i).map (Term.mk · false) ++ ownTerm o t.node
            have hb : Balanced (free g other') (M.val a) := by
              simpa [Model.term] using fresh_sound hI fuel _ other' hai
            refine (Balanced.mono ?_ (free_mono (other' := other') fun u hu => List.mem_append_left _ (List.mem_append_left _ hu))).congr (hI.out _ _ ho)
            refine balanced_slot (F := fun σ f => M.map t.node f (M.par t.node σ)) (i := i)
              (fun σ f => hI.linear _ _ ho i hi f _) (fun σ s hs => ?_) (hb.congr (slots_at ha)) fun j hji =>
              fixed_slots hI (fun w hw b hbm => ?_) hji
            · cases hp : o.param with
              | none =>
                have := (hI.known t.node (by rw [hpo, hp]; rfl)).1
                simp only [this (flip s σ) σ]
              | some p =>
                have hpa : paramAt g t.node = some p := by rw [hpo, hp]
                have hfix : Fixed (free g other') (M.par t.node) := fixed_of_reads (hI.param _ _ hpa).1 fun w hw hm => by
                  have := unread_of_free hw (t := ⟨t.node, true⟩) (by simp [other', ownTerm, hp])
                  simp [unread, hpa] at this
                  simp at hm
                  exact this hm.symm
                simp only [hfix σ s hs]
            · have := unread_of_free hw (t := ⟨b, false⟩) (by simp [other', hbm])
              simpa [unread] using this

/-- Soundness of `isPrivate`: op `k`'s parameter is odd in its draw's sign, which leaves its inputs and the
    readers unchanged. -/
theorem isPrivate_sound (hI : Interp g M) {k : ℕ} {readers : List ℕ} (h : isPrivate g k readers = true) :
    ∃ o p, opAt g k = some o ∧ o.param = some p ∧ (∀ σ, M.par k (flip {p.draw} σ) = -M.par k σ) ∧
      ∀ i ∈ o.args ++ readers, Fixed {p.draw} (M.val i) := by
  unfold isPrivate at h
  cases ho : opAt g k with
  | none => simp [ho] at h
  | some o =>
    cases hp : o.param with
    | none => simp [ho, hp] at h
    | some p =>
      simp only [ho, hp, Option.any_some, Bool.and_eq_true, List.all_eq_true] at h
      have hpa : paramAt g k = some p := by rw [paramAt_of_opAt ho, hp]
      exact ⟨o, p, rfl, hp, hI.drawn _ _ hpa h.1, fun i hi => fixed_val hI fun w hw => by
        rw [Finset.mem_singleton.1 hw]
        exact h.2 i hi⟩

/-! ### Sums -/

lemma at_most_one {l : List ℕ} {P : ℕ → Bool} (h : (l.filter P).length ≤ 1) :
    ∃ u, ∀ i ∈ l, P i = true → i = u := by
  match hf : l.filter P, h with
  | [], _ => exact ⟨0, fun i hi hP => by simpa [hf] using List.mem_filter.2 ⟨hi, hP⟩⟩
  | [u], _ =>
    exact ⟨u, fun i hi hP => by simpa [hf] using List.mem_filter.2 ⟨hi, hP⟩⟩

/-- Soundness of `freshSum`: with summand `i` a map `mul i`, additive in each factor, of its factors' terms, every
    live summand but one averages to zero over the flips of draws that fix every other summand. -/
theorem freshSum_sound (hI : Interp g M) {gaussian : Bool} {parts : List (List Term)}
    (h : freshSum g gaussian parts = true) {S : ℕ → (ℕ → ℤ) → R} {mul : ℕ → (ℕ → R) → R}
    (hS : ∀ i σ, S i σ = mul i fun j => ((parts.getD i []).map fun t => M.term t σ).getD j 0)
    (hmul : ∀ i j f, Additive fun a => mul i (Function.update f j a)) :
    ∃ u, ∀ i < parts.length, i ≠ u → live g (parts.getD i []) = true →
      ∃ U, Balanced U (S i) ∧ ∀ j < parts.length, j ≠ i → Fixed U (S j) := by
  set alive := (List.range parts.length).filter fun i => live g (parts.getD i [])
  have mem_alive : ∀ i < parts.length, live g (parts.getD i []) = true → i ∈ alive :=
    fun i hi hl => List.mem_filter.2 ⟨List.mem_range.2 hi, hl⟩
  -- a summand all of whose factors the flips fix, or with no random factor, is fixed
  have fixed_part : ∀ (U : Finset ℕ) j, (∀ t ∈ parts.getD j [], Fixed U (M.term t)) → Fixed U (S j) :=
    fun U j hj σ s hs => by
      rw [hS, hS]
      congr 1
      funext m
      exact fixed_factor (fun t hm => hj t (List.mem_of_getElem? hm)) σ s hs
  have fixed_dead : ∀ (U : Finset ℕ) j, live g (parts.getD j []) = false → Fixed U (S j) :=
    fun U j hj => fixed_part U j fun t ht => fixed_of_const <| by
      have hr : random g t = false := by simpa [live] using (List.any_eq_false.1 hj) t ht
      unfold Model.term
      by_cases ho : t.own
      · simp only [ho, ite_true]
        refine (hI.known t.node ?_).2
        cases hp : paramAt g t.node <;> simp_all [random]
      · simp only [ho, Bool.false_eq_true, ite_false]
        cases hn : g[t.node]? with
        | none => simp [random, ho, hn] at hr
        | some n => exact hI.fixed _ n hn (by simpa [random, ho, hn] using hr)
  have prove : ∀ i < parts.length, proved g (restOf g parts i) (parts.getD i []) = true →
      ∃ U, Balanced U (S i) ∧ ∀ j < parts.length, j ≠ i → Fixed U (S j) := by
    intro i hi hp
    simp only [proved, List.any_eq_true, List.mem_range] at hp
    obtain ⟨jj, hjj, hf⟩ := hp
    set part := parts.getD i []
    set other := restOf g parts i ++ part.eraseIdx jj
    have hb := fresh_sound hI _ _ other hf
    refine ⟨free g other, ?_, fun j hj hji => ?_⟩
    · refine balanced_slot (F := fun _ f => mul i f) (i := jj) (fun _ f => hmul i jj f) (fun _ _ _ => rfl)
        (hb.congr fun σ => ?_) (fun m hm => ?_) |>.congr (hS i)
      · exact factor_at hjj σ
      · refine fixed_factor fun t hmm => fixed_term hI (List.mem_append_right _ ?_)
        obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hmm
        exact List.mem_eraseIdx_iff_getElem.2 ⟨m, hlt, hm, rfl⟩
    · cases hl : live g (parts.getD j []) with
      | false => exact fixed_dead _ j hl
      | true =>
        refine fixed_part _ j fun t ht => fixed_term hI (List.mem_append_left _ ?_)
        refine List.mem_flatten.2 ⟨parts.getD j [], List.mem_filter.2 ⟨?_, hl⟩, ht⟩
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
        exact List.mem_eraseIdx_iff_getElem.2 ⟨j, hj, hji, rfl⟩
  simp only [freshSum, Bool.or_eq_true, decide_eq_true_eq, Bool.and_eq_true] at h
  rcases h with h | ⟨-, h⟩
  · obtain ⟨u, hu⟩ := at_most_one h
    exact ⟨u, fun i hi hiu hl => absurd (hu i (List.mem_range.2 hi) hl) hiu⟩
  · obtain ⟨u, hu⟩ := at_most_one h
    refine ⟨u, fun i hi hiu hl => prove i hi ?_⟩
    by_contra hp
    exact hiu (hu i (mem_alive i hi hl) (by simpa using hp))

end TensorEngine.Core.Draws
