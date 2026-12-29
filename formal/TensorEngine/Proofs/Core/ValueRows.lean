/- Structural soundness of the supplemental lead. The three states are
   certificates about a single physical position slot, not scale estimates.
   The share check and the peak comparison are in Proofs/Core/Divisor. -/
import TensorEngine.Proofs.Core.Overlap
import TensorEngine.Core.ValueRows

namespace TensorEngine.Core.ValueRows

open Overlap Dependence TensorEngine.Rules

universe u v

variable {ops : List Op} {cs : List Carry} {get : Get} {o : Op} {x y : String} {z : State}

def Live (ops : List Op) (o : Op) : Prop :=
  o ∈ ops ∧ o.node.stream = none ∧ o.node.zero = false

/-- All views lie *after* a fully refreshed projection. All writes leave the
    preceding sum unchanged under a redraw, as well as their own inputs. -/
inductive Path (ops : List Op) (cs : List Carry) : String → State → Prop
  | seed {o i x q} : Live ops o → o.node.ins = [x] → o.data.rowAxis = some i →
      o.data.column = true → o.node.param = some q → Independent.{u,v} (ops.map (·.node)) cs o.node q →
      Path ops cs o.node.out (.residual i o.node.out)
  | add {o i seed x y w q axes kept} :
      Live ops o → o.data.roles = [some Role.sum, some Role.sum] →
      (o.node.ins = [x,y] ∨ o.node.ins = [y,x]) → Path ops cs x (.residual i seed) →
      w ∈ ops → w.node.out = y → w.node.stream = none → w.data.rowAxis = some i →
      w.declared = some [Role.map axes kept] → (∀ k ∈ kept, k = none) → w.node.param = some q →
      Independent.{u,v} (ops.map (·.node)) cs w.node q →
      Independent.{u,v} (ops.map (·.node)) cs {w.node with ins := [x]} q →
      Path ops cs o.node.out (.residual i seed)
  | norm {o i seed x axes} :
      Live ops o → o.node.ins = [x] → o.data.rowAxis = some i →
      o.data.roles = [some (Role.norm axes)] → o.node.draw = false → axes ≠ [] →
      Path ops cs x (.residual i seed) → Path ops cs o.node.out (.norm i axes (x,[seed]))
  | project {o i x l q axes kept over} :
      Live ops o → o.node.ins = [x] → o.data.rowAxis = some i →
      o.data.roles = [some (Role.map axes kept)] → (∀ k ∈ kept, k = none) →
      sameAxes axes over = true → o.node.param = some q →
      Independent.{u,v} (ops.map (·.node)) cs o.node q →
      Path ops cs x (.norm i over l) → Path ops cs o.node.out (.value i q l)
  | move {o i x l q} :
      Live ops o → o.node.ins = [x] → o.data.rowAxis = some i →
      o.data.view = true → o.node.param = none →
      Path ops cs x (.value i q l) → Path ops cs o.node.out (.value i q l)

abbrev cache (ops : List Op) (cs : List Carry) := carried (analyse (ops.map (·.node)) cs) ops cs

def Sound (ops : List Op) (cs : List Carry) (get : Get) : Prop :=
  ∀ s z, get s = some z → Path.{u,v} ops cs s z

private theorem extend_sound (hg : Sound.{u,v} ops cs get) (ho : Live ops o)
    (hs : o.data.roles = [some Role.sum, some Role.sum]) (hi : o.node.ins = [x,y] ∨ o.node.ins = [y,x])
    (h : extend (cache ops cs) get x y = some z) : Path.{u,v} ops cs o.node.out z := by
  simp only [extend, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨r, hr, h⟩ := h
  split at h <;> try contradiction
  obtain ⟨w, hw, h⟩ := Option.bind_eq_some_iff.mp h
  split at h <;> try contradiction
  rename_i hd
  simp only [Option.bind_eq_some_iff, Option.some.injEq] at h
  obtain ⟨q, hq, _, hc, rfl⟩ := h
  split at hc <;> try contradiction
  clear hc
  rename_i hc
  simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none, List.all_eq_true, and_assoc] at hc
  obtain ⟨w', hw', he⟩ := List.mem_map.mp (index_sound hw)
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj he
  exact .add ho hs hi (hg _ _ hr) hw' rfl hc.1 hc.2.1 hd hc.2.2.1 hq
    (fresh_independent (draws_sound hc.2.2.2.1)) (fresh_independent (draws_sound (n := { w'.node with ins := [x] }) hc.2.2.2.2))

private theorem unary_sound (hg : Sound.{u,v} ops cs get) (ho : Live ops o) (hi : o.node.ins = [x])
    (h : unary (cache ops cs) get o x = some z) : Path.{u,v} ops cs o.node.out z := by
  simp only [unary, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨i, hi', h⟩ := h
  split at h <;> try contradiction
  case h_1 | h_2 =>
    split at h
    · rename_i hv
      obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
      split at h <;> try contradiction
      obtain ⟨_, hc, hz⟩ := Option.bind_eq_some_iff.mp h
      cases hz
      split at hc <;> try contradiction
      clear hc
      rename_i hc
      simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at hc
      obtain ⟨rfl, hp⟩ := hc
      exact .move ho hi hi' hv hp (hg _ _ hr)
    · simp only [Option.bind_eq_some_iff, Option.some.injEq] at h
      obtain ⟨_, hc, q, hq, _, hf, rfl⟩ := h
      split at hc <;> try contradiction
      split at hf <;> try contradiction
      clear hf
      rename_i hf
      rw [← hi] at hf
      exact .seed ho hi hi' (by assumption) hq (fresh_independent (draws_sound hf))
  · rename_i hd
    obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
    split at h <;> try contradiction
    obtain ⟨_, hc, hz⟩ := Option.bind_eq_some_iff.mp h
    cases hz
    split at hc <;> try contradiction
    clear hc
    rename_i hc
    simp only [Bool.and_eq_true, beq_iff_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff] at hc
    obtain ⟨⟨rfl, hdraw⟩, haxes⟩ := hc
    exact .norm ho hi hi' hd hdraw haxes (hg _ _ hr)
  · rename_i hd
    obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
    split at h <;> try contradiction
    simp only [Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨q, hq, _, hc, rfl⟩ := h
    split at hc <;> try contradiction
    clear hc
    rename_i hc
    simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, Option.isNone_iff_eq_none] at hc
    obtain ⟨⟨⟨rfl, ha⟩, hk⟩, hf⟩ := hc
    rw [← hi] at hf
    exact .project ho hi hi' hd hk ha hq (fresh_independent (draws_sound hf)) (hg _ _ hr)

private theorem advance_sound (hg : Sound.{u,v} ops cs get) (ho : o ∈ ops)
    (h : advance (cache ops cs) get o = some z) : Path.{u,v} ops cs o.node.out z := by
  simp only [advance, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨_, hc, h⟩ := h
  split at hc <;> try contradiction
  clear hc
  rename_i hc
  have hl : Live ops o := ⟨ho, by simpa using hc⟩
  split at h <;> try contradiction
  · exact unary_sound hg hl (by assumption) h
  · rename_i x y hi
    obtain ⟨_, hs, h⟩ := Option.bind_eq_some_iff.mp h
    split at hs <;> try contradiction
    clear hs
    rename_i hs
    cases he : extend (cache ops cs) get x y with
    | none =>
      simp only [he] at h
      exact extend_sound hg hl (eq_of_beq hs) (.inr hi) h
    | some a =>
      simp [he] at h
      subst a
      exact extend_sound hg hl (eq_of_beq hs) (.inl hi) he

/-- Every entry found in the memo table has a derivation in the graph. -/
theorem rows_sound (ops : List Op) (cs : List Carry) :
    Sound.{u,v} ops cs (rows (cache ops cs) ops).query := by
  let size := ops.length + 1
  let step := put size (cache ops cs)
  let valid := fun bs : Memo => ∀ i, ∀ p ∈ bs.getD i [], Path.{u,v} ops cs p.1 p.2
  have lookup {bs : Memo} (h : valid bs) : Sound.{u,v} ops cs (read size bs) := by
    intro s z hsz
    obtain ⟨l, r, he, _⟩ := List.lookup_eq_some_iff.mp hsz
    exact h (bucket size s) (s,z) (by rw [he]; simp)
  have inv (ps : List Op) (hsub : ps ⊆ ops) :
      valid (ps.foldl step (Array.replicate size [])) := by
    induction ps using List.reverseRecOn with
    | nil =>
      intro i
      by_cases hi : i < size <;> simp [hi]
    | append_singleton ps o ih =>
      have ho := hsub (List.mem_append_right _ (List.mem_singleton_self o))
      specialize ih (fun _ h => hsub (List.mem_append_left _ h))
      rw [List.foldl_append, List.foldl_cons, List.foldl_nil]
      generalize ps.foldl step (Array.replicate size []) = bs at ih ⊢
      unfold step put
      split
      · exact ih
      rename_i z hz
      have hp := advance_sound (lookup ih) ho hz
      intro i
      specialize ih i
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_modify] at *
      split
      · generalize bs[i]? = entry at *
        cases entry <;> simp at *
        grind
      · exact ih
  exact lookup (inv ops (fun _ h => h))

/-- The selected draw leaves the weights unchanged, and the values come
    from that very draw along the checked path on the average's key slot. -/
theorem lead_sound {l : Lead} (h : lead (cache ops cs) (rows (cache ops cs) ops).query o = some l) :
    ∃ w v i q, o.data.sizes[0]? = some Exp.one ∧ o.data.rowAxis = some i ∧
      (some Role.weights,w) ∈ o.data.roles.zip o.node.ins ∧ o.data.valueInput o.node.ins = some v ∧
      Independent.{u,v} (ops.map (·.node)) cs {o.node with ins := [w]} q ∧
      Path.{u,v} ops cs v (.value i q l) := by
  simp only [lead, bind, Option.bind_eq_some_iff, guard, pure] at h
  obtain ⟨v, hv, w, hw, r, hr, h⟩ := h
  split at h <;> try contradiction
  obtain ⟨_, hc, he⟩ := Option.bind_eq_some_iff.mp h
  cases he
  split at hc <;> try contradiction
  clear hc
  rename_i hc
  simp only [Bool.and_eq_true, beq_iff_eq] at hc
  exact ⟨_, _, _, _, hc.1.1, hc.1.2, inputOf_sound hw, hv, fresh_independent (draws_sound (n := { o.node with ins := [w] }) hc.2), rows_sound _ _ _ _ hr⟩

/-- At every supplemented entry the evidence is for that op and that lead;
    no previous positive witness is changed. -/
theorem supplement_at {av : List (Option Bool)} {leads : List (Option Lead)} {j : Nat}
    {d : Option Bool} {l : Option Lead} (ho : ops[j]? = some o) (ha : av[j]? = some d)
    (hl : leads[j]? = some l) :
    (supplement ops (cache ops cs) av leads)[j]? =
      some (if d = some false then lead (cache ops cs) (rows (cache ops cs) ops).query o else l) := by
  unfold supplement
  split
  · rename_i h
    have hd : d ≠ some false := by
      rintro rfl
      have hh := List.contains_iff_mem.mpr (List.mem_of_getElem? ha)
      simp only [hh] at h; contradiction
    simpa [hd] using hl
  have hz : (ops.zip (av.zip leads))[j]? = some (o,d,l) :=
    List.getElem?_zip_eq_some.mpr ⟨ho, List.getElem?_zip_eq_some.mpr ⟨ha, hl⟩⟩
  rw [List.getElem?_map, hz]
  simp [cache]

end TensorEngine.Core.ValueRows
