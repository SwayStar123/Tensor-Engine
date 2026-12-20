/- Restrict the adjoint encoded by defn.blocks. Coordinates are assigned
   by label, as in TermEval. The shape at a Differential is its "like"
   shape (defn.run._ein), not the shape of the intermediate einsum. -/
import Mathlib.Data.List.Induction
import TensorEngine.Core.Blocks
import TensorEngine.Proofs.Core.Scale
import TensorEngine.Proofs.Core.ScalarTerm

namespace TensorEngine.Core.Blocks

/-- A count DAG read in physical occurrence order. The unmeasured
    instruction can stand for an arbitrary extent at this position. -/
def Image.eval (axis : Nat → Nat) (v : Array Nat) (unknown : Nat) : Image → Nat
  | .unknown | .require .. | .positive _ | .fitsAxis .. => unknown
  | .literal n => n
  | .atom i => axis i
  | .gather _ ids => (ids.map (fun _ => ())).length
  | .roll i none => v[i]?.getD 0
  | .roll _ (some i) | .radix i | .expand i => v[i]?.getD 0
  | .plus i j => v[i]?.getD 0 + v[j]?.getD 0
  | .times i j => v[i]?.getD 0 * v[j]?.getD 0
  | .quotient i j => v[i]?.getD 0 / v[j]?.getD 0
  | .slice i lo hi step => spanOf (v[i]?.getD 0) lo hi step
  | .common i j => if v[i]?.getD 0 = 1 then v[j]?.getD 0 else v[i]?.getD 0

def interpretLength (axis : Nat → Nat) (a : Length) :=
  a.1 * (a.2.map axis).getD 1

def Accurate (axis : Nat → Nat) (st : Array (Option Length)) (v : Array Nat) :=
  st.size = v.size ∧ ∀ i a, getLength st i = some a → v[i]?.getD 0 = interpretLength axis a

private theorem image_step {axis st v} (h : Accurate axis st v)
    {x : Image} {a : Length} (known : x.length st = some a) (u : Nat) :
    Image.eval axis v u x = interpretLength axis a := by
  cases x <;> simp only [Image.length, Image.eval, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Option.some.injEq, reduceCtorEq] at known ⊢
  · subst a
    simp [interpretLength]
  · subst a
    simp [interpretLength]
  · obtain ⟨b,hb,c,hc,k⟩ := known
    split at k
    · rename_i same
      rw [h.2 _ _ hb, h.2 _ _ hc, ← Option.some.inj k]
      simp only [interpretLength, beq_iff_eq.mp same, add_mul]
    contradiction
  · obtain ⟨b,hb,c,hc,k⟩ := known
    rw [h.2 _ _ hb, h.2 _ _ hc]
    split at k
    · rename_i hb'
      rw [← Option.some.inj k]
      simp [interpretLength, Option.isNone_iff_eq_none.mp hb', Nat.mul_assoc]
    split at k
    · rename_i hc'
      rw [← Option.some.inj k]
      simp [interpretLength, Option.isNone_iff_eq_none.mp hc', Nat.mul_right_comm]
    contradiction
  · obtain ⟨b,hb,c,hc,k⟩ := known
    split at k
    · rename_i divide
      simp only [Bool.and_eq_true, Option.isNone_iff_eq_none, bne_iff_ne, beq_iff_eq] at divide
      rw [h.2 _ _ hb, h.2 _ _ hc, ← Option.some.inj k]
      simp only [interpretLength, divide.1.1, Option.map_none, Option.getD_none, mul_one]
      rw [Nat.mul_comm b.1, Nat.mul_div_assoc _ (Nat.dvd_of_mod_eq_zero divide.2), Nat.mul_comm]
    contradiction
  · subst a
    simp [interpretLength]
  · rename_i i lo hi step
    obtain ⟨b,hb,k⟩ := known
    rw [h.2 _ _ hb]
    split at k
    · rename_i fixed
      rw [← Option.some.inj k]
      simp [interpretLength, Option.isNone_iff_eq_none.mp fixed]
    split at k
    · rename_i full
      rw [← Option.some.inj k]
      simp only [Bool.and_eq_true, beq_iff_eq, Option.isNone_iff_eq_none] at full
      obtain ⟨⟨start,rfl⟩,stride⟩ := full
      cases lo <;> cases step <;> simp_all [spanOf, Reads.sliceLen, Reads.indices]
    contradiction
  · rename_i i count
    cases count <;> exact h.2 _ _ known
  · exact h.2 _ _ known
  · exact h.2 _ _ known
  · obtain ⟨b,hb,c,hc,k⟩ := known
    rw [h.2 _ _ hb, h.2 _ _ hc]
    split at k
    · rename_i one
      simp [← Option.some.inj k, beq_iff_eq.mp one, interpretLength]
    split at k
    · rename_i eq
      rw [← Option.some.inj k]
      simp only [Bool.or_eq_true] at eq
      rcases eq with one | same
      · split
        · rename_i h1
          rw [h1, beq_iff_eq.mp one]
          simp [interpretLength]
        rfl
      simp [beq_iff_eq.mp same]
    contradiction

def Image.consistent (v : Array Nat) : Image → Prop
  | .require i j => v[i]?.getD 0 = v[j]?.getD 0
  | .common i j => v[i]?.getD 0 = 1 ∨ v[j]?.getD 0 = 1 ∨ v[i]?.getD 0 = v[j]?.getD 0
  | .positive i => 0 < v[i]?.getD 0
  | .fitsAxis i width => width = 1 ∨ width = v[i]?.getD 0
  | .slice _ _ _ step => step.getD 1 ≠ 0
  | .gather i ids => ∀ k ∈ ids,
      let n : Int := v[i]?.getD 0
      let index := if k < 0 then k + n else k
      0 ≤ index ∧ index < n
  | _ => True

def Matches (axis unknown : Nat → Nat) (v : Array Nat) : List Image → Prop
  | [] => True
  | x :: xs =>
    x.consistent v ∧ Matches axis unknown (v.push (x.eval axis v (unknown v.size))) xs

/-- All requested images agree in every build, under arbitrary values
    for the unsupported occurrences. No assumed equality of fresh lengths. -/
theorem images_sound {xs} (ok : images #[] xs) (axis unknown : Nat → Nat) :
    Matches axis unknown #[] xs := by
  suffices go : ∀ {st v ys}, Accurate axis st v → images st ys → Matches axis unknown v ys by
    exact go ⟨rfl, by simp [getLength]⟩ ok
  intro st v ys h good
  induction ys generalizing st v with
  | nil => trivial
  | cons x xs ih =>
    rw [images] at good
    split at good
    · rename_i accepted
      rw [Matches]
      constructor
      · cases x <;> try trivial
        case common i j =>
          simp only [Image.ok, Image.length, Option.isSome_iff_exists, Option.bind_eq_bind,
            Option.bind_eq_some_iff] at accepted
          obtain ⟨_,b,hb,c,hc,k⟩ := accepted
          simp only [Image.consistent, h.2 _ _ hb, h.2 _ _ hc]
          split at k
          · rename_i one
            simp [beq_iff_eq.mp one, interpretLength]
          split at k
          · rename_i eq
            simp only [Bool.or_eq_true] at eq
            rcases eq with one | same
            · simp [beq_iff_eq.mp one, interpretLength]
            simp [beq_iff_eq.mp same]
          contradiction
        case fitsAxis i width =>
          simp only [Image.ok, Bool.or_eq_true, beq_iff_eq] at accepted
          rcases accepted with rfl | eq
          · exact Or.inl rfl
          exact Or.inr (by simp [h.2 _ _ eq, interpretLength])
        case positive i =>
          simp only [Image.ok] at accepted
          split at accepted
          · rename_i n get
            simp only [Image.consistent, h.2 _ _ get, interpretLength, Option.map_none,
              Option.getD_none, mul_one]
            exact Nat.pos_of_ne_zero (bne_iff_ne.mp accepted)
          contradiction
        case gather i ids =>
          simp only [Image.ok] at accepted
          split at accepted
          · rename_i n get
            simp only [List.all_eq_true, decide_eq_true_eq] at accepted
            simp only [Image.consistent, h.2 _ _ get, interpretLength, Option.map_none,
              Option.getD_none, mul_one]
            intro k hk
            have := accepted k hk
            split <;> omega
          contradiction
        case slice => simpa [Image.consistent, Image.ok] using accepted
        case require i j =>
          simp only [Image.ok, Bool.and_eq_true, beq_iff_eq, Option.isSome_iff_exists] at accepted
          obtain ⟨⟨a,ha⟩,eq⟩ := accepted
          exact (h.2 i a ha).trans (h.2 j a (eq.symm.trans ha)).symm
      apply ih _ good
      refine ⟨by simp [h.1], fun i a hi => ?_⟩
      unfold getLength at hi
      rw [Array.getElem?_push, h.1] at hi
      rw [Array.getElem?_push]
      split at hi
      · rename_i same
        simp only [same, ite_true, Option.getD_some]
        exact image_step h hi _
      · rename_i diff
        simp only [diff, ite_false]
        exact h.2 _ _ hi
    contradiction

/-- Each returned length has the same value as the corresponding
    instruction under every interpretation of the symbolic axes. Hence
    a downstream image program may substitute that normal form. -/
theorem lengths_sound (xs : List Image) (axis unknown : Nat → Nat) :
    Accurate axis (lengths xs)
      (xs.foldl (fun v x => v.push (x.eval axis v (unknown v.size))) #[]) := by
  induction xs using List.reverseRecOn with
  | nil => exact ⟨rfl, by simp [lengths, getLength]⟩
  | append_singleton pre x ih =>
    let v := pre.foldl (fun (v : Array Nat) x => v.push (x.eval axis v (unknown v.size))) #[]
    have prev : Accurate axis (lengths pre) v := ih
    have eq : lengths (pre ++ [x]) = (lengths pre).push (x.length (lengths pre)) := by
      simp [lengths, List.foldl_append]
    rw [eq, List.foldl_append, List.foldl_cons, List.foldl_nil]
    change Accurate axis _ (v.push _)
    refine ⟨by simp [prev.1], fun i a hi => ?_⟩
    unfold getLength at hi
    rw [Array.getElem?_push, prev.1] at hi
    rw [Array.getElem?_push]
    split at hi
    · rename_i same
      simp only [same, ite_true, Option.getD_some]
      exact image_step prev hi _
    · rename_i diff
      simp only [diff, ite_false]
      exact prev.2 _ _ hi

/-- Reindexing the physical shape by the recorded view gives exactly
    the declared shape at every build. The execution adapter additionally
    checks the actual result of a callable view at the point of use. -/
theorem storage_sound {stored axes declared} (ok : storage stored axes declared)
    (build : Nat → Nat) :
    axes.length = stored.size ∧ axes.eraseDups.length = axes.length ∧
    axes.map (fun i => stored[i]?.map build) = (declared.map build).map some := by
  simp only [storage, Bool.and_eq_true, beq_iff_eq] at ok
  have eq := congrArg (List.map (Option.map build)) ok.2
  exact ⟨ok.1.1, ok.1.2, by simpa [List.map_map, Function.comp_def] using eq⟩

/-- A seed or a nonempty chain from a seed, passing every vertex's
    gate. The strict result excludes a length-zero witness. -/
inductive Reached (rows : List Vertex) : Nat → Prop
  | start {i x} : rows[i]? = some x → x.gate → x.seed → Reached rows i
  | follow {i j x} : rows[i]? = some x → x.gate → j ∈ x.prev → Reached rows j → Reached rows i

def StrictReach (rows : List Vertex) (i : Nat) :=
  ∃ x, rows[i]? = some x ∧ x.gate ∧ ∃ j ∈ x.prev, Reached rows j

private theorem mark_sound {rows : List Vertex} {i x} (row : rows[i]? = some x)
    {st : ReachTable} (prev : ∀ j ∈ x.prev, (entry st j).1 ↔ Reached rows j) :
    ((mark st x).1 ↔ Reached rows i) ∧ ((mark st x).2 ↔ StrictReach rows i) := by
  have strict : (mark st x).2 ↔ StrictReach rows i := by
    simp only [mark, Bool.and_eq_true, List.any_eq_true, StrictReach, row, Option.some.injEq,
      exists_eq_left']
    exact and_congr_right fun _ => exists_congr fun j => and_congr_right fun hj => prev j hj
  refine ⟨?_,strict⟩
  have hm : (mark st x).1 ↔ x.gate ∧ x.seed ∨ StrictReach rows i := by
    rw [← strict]
    simp only [mark, Bool.or_eq_true, Bool.and_eq_true]
  rw [hm]
  constructor
  · rintro (⟨g,s⟩ | ⟨y,r,g,j,m,h⟩)
    · exact .start row g s
    exact .follow r g m h
  intro hi
  cases hi with
  | start r g s =>
    rw [row] at r
    cases r
    exact Or.inl ⟨g,s⟩
  | follow r g m h => exact Or.inr ⟨_,r,g,_,m,h⟩

theorem reach_sound {rows : List Vertex} (ok : ordered rows) :
    ∀ i < rows.length, ((entry (reach rows) i).1 ↔ Reached rows i) ∧
                        ((entry (reach rows) i).2 ↔ StrictReach rows i) := by
  have before : ∀ (i : Nat) (x : Vertex), rows[i]? = some x → ∀ j ∈ x.prev, j < i := by
    intro i x row
    have mem : (x,i) ∈ rows.zipIdx := by
      exact List.mem_zipIdx_iff_getElem?.mpr row
    simpa [List.all_eq_true] using (List.all_eq_true.mp ok (x,i) mem)
  suffices go : ∀ pre post : List Vertex, rows = pre ++ post →
      (reach pre).size = pre.length ∧ ∀ i < pre.length,
        ((entry (reach pre) i).1 ↔ Reached rows i) ∧
        ((entry (reach pre) i).2 ↔ StrictReach rows i) by
    exact (go rows [] (by simp)).2
  intro pre
  induction pre using List.reverseRecOn with
  | nil => simp [reach]
  | append_singleton pre x ih =>
    intro post same
    have splitAt : rows = pre ++ x :: post := by simpa using same
    obtain ⟨sz,old⟩ := ih (x :: post) splitAt
    have row : rows[pre.length]? = some x := by simp [splitAt]
    have eq : reach (pre ++ [x]) = (reach pre).push (mark (reach pre) x) := by
      simp [reach, List.foldl_append]
    rw [eq]
    refine ⟨by simp [sz],fun i hi => ?_⟩
    simp only [List.length_append, List.length_cons, List.length_nil] at hi
    unfold entry
    rw [Array.getElem?_push,sz]
    split
    · rename_i h
      subst i
      exact mark_sound row fun j hj => (old j (before _ _ row j hj)).1
    exact old i (by omega)

/-- A fixed table's broadcast result on compatible carriers. -/
def expanded : List Nat → List Nat → List Nat
  | [], ns => ns
  | ts, [] => ts
  | t :: ts, n :: ns => (if t = 1 then n else t) :: expanded ts ns

theorem fits_sound {ts ns : List Nat} (ok : fits ts ns) {actual : List Nat}
    (shape : List.Forall₂ (fun known width => known = 0 ∨ known = width) ns actual) :
    expanded ts actual = actual := by
  induction ts generalizing ns actual with
  | nil => simp [expanded]
  | cons t ts ih =>
    cases shape with
    | nil => contradiction
    | cons h tail =>
      simp only [fits, Bool.and_eq_true, Bool.or_eq_true, bne_iff_ne, beq_iff_eq] at ok
      rw [expanded, ih ok.2 tail]
      rcases ok.1 with h1 | ⟨nz,eq⟩
      · simp [h1]
      rcases h with z | same
      · exact (nz (eq.trans z)).elim
      simp [eq,same]

theorem tableSign_sound {lo hi : ℚ} {v : ℝ} (lower : (lo : ℝ) ≤ v) (upper : v ≤ (hi : ℝ)) :
    Scalar.Holds (tableSign lo hi) v := by
  constructor <;> simp only [tableSign, decide_eq_true_eq] <;> intro h
  · exact le_trans (by exact_mod_cast h : (0 : ℝ) ≤ lo) lower
  · exact le_trans upper (by exact_mod_cast h : (hi : ℝ) ≤ 0)
  · exact lt_of_lt_of_le (by exact_mod_cast h : (0 : ℝ) < lo) lower
  · exact lt_of_le_of_lt upper (by exact_mod_cast h : (hi : ℝ) < 0)

theorem nonexpanding_sound {xs : List ℚ} (ok : nonexpanding xs) :
    ∀ q ∈ xs, ∀ x : ℝ, |(q : ℝ) * x| ≤ |x| := by
  simp only [nonexpanding, List.all_eq_true, decide_eq_true_eq] at ok
  intro gain mem x
  obtain ⟨lo,hi⟩ := ok gain mem
  have h : |(gain : ℝ)| ≤ 1 := abs_le.mpr ⟨by exact_mod_cast lo, by exact_mod_cast hi⟩
  rw [abs_mul]
  exact mul_le_of_le_one_left (abs_nonneg _) h

/-- A rounded result stays inside any exactly representable enclosing
    power of two. This tests static arithmetic on normalized inputs,
    not the range of arbitrary data, parameters or upstream gradients. -/
def Enclosed (x y : ℝ) : Prop :=
  ∀ k : Nat, k ≤ 15 → |x| ≤ 2^k → |y| ≤ 2^k

/-- The actual number of summands is the product of the lengths of
    the omitted Einstein indices, after singleton broadcasting. -/
theorem volume_sound {p e k i j} (ok : volume p e k i j ≠ 0)
    (left right : Nat → Nat)
    (sizes : ∀ a ∈ contracted p k i j,
      (width p e i a = 0 ∨ width p e i a = left a) ∧
      (width p e j a = 0 ∨ width p e j a = right a))
    (compatible : ∀ a ∈ contracted p k i j, left a = 1 ∨ right a = 1 ∨ left a = right a) :
    volume p e k i j =
      ((contracted p k i j).map fun a => if left a = 1 then right a else left a).prod := by
  unfold volume at ok ⊢
  congr 1
  apply List.map_congr_left
  intro a ha
  have nz : span (width p e i a) (width p e j a) ≠ 0 := by
    intro h
    apply ok
    apply List.prod_eq_zero
    exact List.mem_map.mpr ⟨a,ha,h⟩
  have h := sizes a ha
  have c := compatible a ha
  simp only [span] at nz ⊢
  split_ifs at nz ⊢ <;> try omega
  all_goals
    simp only [ne_eq, mul_eq_zero, not_or] at nz
    have l : width p e i a = 1 := by omega
    have r : width p e j a = 1 := by omega
    rw [l,r]
    omega

/-- This covers both evaluation (one) and every training sample,
    rounded within an exactly representable power of two. -/
theorem drawBound_sound {q : ℚ} (ok : drawBound q ≠ 0) {y v : ℝ}
    (sample : v = 0 ∨ v = 1 ∨ v = 1 / (q : ℝ)) (rounded : Enclosed v y) :
    |y| ≤ (drawBound q : ℝ) := by
  unfold drawBound at ok ⊢
  split
  · rename_i h
    cases e : (List.range 16).find? (fun k => decide (1 ≤ (2 : ℚ)^k * q)) with
    | none => simp [h,e] at ok
    | some k =>
      have bound := List.find?_some e
      simp only [decide_eq_true_eq] at bound
      have small := List.mem_range.mp (List.mem_of_find?_eq_some e)
      simp only [Option.map_some, Option.getD_some, Nat.cast_pow, Nat.cast_ofNat]
      apply rounded k (by omega)
      have pos : (0 : ℝ) < q := by exact_mod_cast h.1
      rcases sample with rfl | rfl | rfl
      · simp
      · rw [abs_one]
        exact one_le_pow₀ (by norm_num)
      rw [abs_of_pos (by positivity), div_le_iff₀ pos]
      exact_mod_cast bound
  · rename_i h
    simp [h] at ok

def Bounded (st : Array Nat) (v : Array ℝ) :=
  st.size = v.size ∧ ∀ i : Nat, |v[i]?.getD 0| ≤ (2 : ℝ)^(st[i]?.getD 0)

def Calculation (inputs v : Array ℝ) (y : ℝ) : Arithmetic → Prop
  | .source i => y = inputs[i]?.getD 0
  | .literal q => y = (q : ℝ)
  | .add i j sub => Enclosed (if sub then v[i]?.getD 0 - v[j]?.getD 0 else v[i]?.getD 0 + v[j]?.getD 0) y
  | .mul i j => Enclosed (v[i]?.getD 0 * v[j]?.getD 0) y
  | .unitLeaf => |y| ≤ 1
  | .carry js => y = 0 ∨ ∃ i ∈ js, |y| ≤ |v[i]?.getD 0|
  | .contraction i j c => ∃ terms : List ℝ, terms.length ≤ c ∧
      (∀ a ∈ terms, |a| ≤ |v[i]?.getD 0| * |v[j]?.getD 0|) ∧ Enclosed terms.sum y
  | .draw c => |y| ≤ (c : ℝ)
  | .unknown => True

private theorem sum_bound {m : ℝ} {terms : List ℝ} (h : ∀ a ∈ terms, |a| ≤ m) :
    |terms.sum| ≤ m * terms.length := by
  induction terms with
  | nil => simp
  | cons a xs ih =>
    rw [List.sum_cons,List.length_cons,Nat.cast_add,Nat.cast_one,mul_add,mul_one,add_comm (m * (xs.length : ℝ)) m]
    exact (abs_add_le a xs.sum).trans (add_le_add (h _ (by simp)) (ih fun b hb => h b (by simp [hb])))

private theorem level_sound {counts : Array Nat} {inputs st x v n y}
    (src : Bounded inputs x) (prev : Bounded st v)
    (step : Calculation x v y (arithmetic (counts[st.size]?.getD 0) n)) (ok : level counts inputs st n ≤ 15) :
    |y| ≤ (2 : ℝ) ^ level counts inputs st n := by
  simp only [level] at ok ⊢
  cases h : arithmetic (counts[st.size]?.getD 0) n <;> rw [h] at step <;> simp only [h] at ok
  · rename_i i
    rw [show y = _ from step]
    exact src.2 i
  · rename_i q
    cases e : (List.range 16).find? (encloses q) with
    | none => simp [e] at ok
    | some k =>
      have mag := List.find?_some e
      simp only [encloses, decide_eq_true_eq] at mag
      rw [show y = (q : ℝ) from step]
      change |(q : ℝ)| ≤ (2 : ℝ) ^ (((List.range 16).find? (encloses q)).getD 16)
      rw [e]
      change |(q : ℝ)| ≤ (2 : ℝ) ^ k
      exact abs_le.mpr ⟨by exact_mod_cast mag.1, by exact_mod_cast mag.2⟩
  · rename_i i j sub
    apply step _ ok
    let a := st[i]?.getD 0
    let b := st[j]?.getD 0
    have le : |v[i]?.getD 0| + |v[j]?.getD 0| ≤ (2 : ℝ)^(max a b + 1) := by
      rw [pow_succ, mul_two]
      exact add_le_add ((prev.2 i).trans (pow_le_pow_right₀ (by norm_num) (le_max_left a b)))
        ((prev.2 j).trans (pow_le_pow_right₀ (by norm_num) (le_max_right a b)))
    split
    · exact (abs_sub _ _).trans le
    exact (abs_add_le _ _).trans le
  · rename_i i j
    apply step _ ok
    rw [abs_mul, pow_add]
    exact mul_le_mul (prev.2 i) (prev.2 j) (abs_nonneg _) (by positivity)
  · exact le_trans step (one_le_pow₀ (by norm_num))
  · rename_i js
    rcases step with rfl | ⟨i,hi,le⟩
    · simp
    apply le.trans
    apply (prev.2 i).trans
    apply pow_le_pow_right₀ (by norm_num)
    have bound (ls : List Nat) (a : Nat) (h : a ≥ st[i]?.getD 0 ∨ i ∈ ls) :
        st[i]?.getD 0 ≤ ls.foldl (fun k j => max k (st[j]?.getD 0)) a := by
      induction ls generalizing a with
      | nil => simpa using h
      | cons j ls ih =>
        rw [List.foldl_cons]
        rcases h with ge | mem
        · exact ih _ (Or.inl (le_trans ge (le_max_left _ _)))
        rcases List.mem_cons.mp mem with rfl | here
        · exact ih _ (Or.inl (le_max_right _ _))
        exact ih _ (Or.inr here)
    exact bound js 0 (Or.inr hi)
  · rename_i i j c
    obtain ⟨terms,len,bounded,rounding⟩ := step
    apply rounding _ ok
    change |terms.sum| ≤ (2 : ℝ) ^ (st[i]?.getD 0 + st[j]?.getD 0 +
      (if c == 0 then 16 else ((List.range 16).find? fun k => decide (c ≤ 2^k)).getD 16))
    rw [pow_add, pow_add]
    refine (sum_bound bounded).trans (mul_le_mul
      (mul_le_mul (prev.2 i) (prev.2 j) (abs_nonneg _) (by positivity)) ?_ (by positivity) (by positivity))
    by_cases zero : c = 0
    · simp [zero] at ok
    cases e : (List.range 16).find? (fun k => decide (c ≤ 2^k)) with
    | none => simp [zero,e] at ok
    | some k =>
      have mag := List.find?_some e
      simp only [decide_eq_true_eq] at mag
      simp only [zero, beq_iff_eq, ite_false, Option.getD_some]
      exact_mod_cast len.trans mag
  · rename_i c
    apply le_trans (show |y| ≤ (c : ℝ) from step)
    change (c : ℝ) ≤ (2 : ℝ) ^ (if c == 0 then 16 else ((List.range 16).find? fun k => decide (c ≤ 2^k)).getD 16)
    by_cases zero : c = 0
    · simp [zero] at ok
    cases e : (List.range 16).find? (fun k => decide (c ≤ 2^k)) with
    | none => simp [zero,e] at ok
    | some k =>
      have mag := List.find?_some e
      simp only [decide_eq_true_eq] at mag
      simp only [zero, beq_iff_eq, ite_false, Option.getD_some]
      exact_mod_cast mag
  · contradiction

/-- The entries of every tensor at a program point. Each use may
    select its own coordinates, even on a shared instruction. -/
abbrev Entries := Array (ℝ → Prop)

def Uniform (st : Array Nat) (v : Entries) :=
  st.size = v.size ∧ ∀ i : Nat, ∀ y : ℝ, (v[i]?.getD (· = 0)) y → |y| ≤ (2 : ℝ)^(st[i]?.getD 0)

def Selects (v : Entries) (xs : Array ℝ) :=
  v.size = xs.size ∧ ∀ i : Nat, xs[i]?.getD 0 = 0 ∨ (v[i]?.getD (· = 0)) (xs[i]?.getD 0)

private theorem selected {st v xs} (u : Uniform st v) (s : Selects v xs) : Bounded st xs := by
  refine ⟨u.1.trans s.1, fun i => ?_⟩
  rcases s.2 i with h | h
  · rw [h, abs_zero]
    positivity
  exact u.2 i _ h

inductive Runs (counts : Array Nat) (inputs : Entries) : Entries → List Scalar.Node → Entries → Prop
  | done {v} : Runs counts inputs v [] v
  | next {v : Entries} {n ns out} {entries : ℝ → Prop} :
      (∀ y, entries y → ∃ x w, Selects inputs x ∧ Selects v w ∧
        Calculation x w y (arithmetic (counts[v.size]?.getD 0) n)) →
      Runs counts inputs (v.push entries) ns out → Runs counts inputs v (n :: ns) out

/-- All entries of every intermediate, including the output level
    passed to the next program, are enclosed by the verified levels.
    For a contraction the witnesses can select magnitude maxima. -/
theorem rangePass_sound {counts inputs st ns bounds x v out}
    (ok : rangePass counts inputs st ns = some bounds) (run : Runs counts x v ns out)
    (src : Uniform inputs x) (prev : Uniform st v) (limited : ∀ k ∈ st, k ≤ 15) :
    Uniform bounds out ∧ ∀ k ∈ bounds, k ≤ 15 := by
  induction run generalizing st with
  | done =>
    simp only [rangePass, Option.some.injEq] at ok
    subst bounds
    exact ⟨prev,limited⟩
  | @next v n ns out entries step run ih =>
    rw [rangePass] at ok
    split at ok
    · rename_i small
      apply ih ok
      · refine ⟨by simp [prev.1], fun i => ?_⟩
        rw [Array.getElem?_push, Array.getElem?_push, ← prev.1]
        split
        · intro y hy
          obtain ⟨u,w,hu,hw,h⟩ := step y hy
          rw [← prev.1] at h
          exact level_sound (selected src hu) (selected prev hw) h small
        exact prev.2 _
      intro k hk
      rcases Array.mem_push.mp hk with h | rfl
      · exact limited _ h
      exact small
    contradiction

private theorem noMask {st : Array Scalar.Fact} {K env v n}
    (ok : realNode n) (prev : ∀ j ∈ n.args, ¬v j none) :
    ¬Scalar.Exec K env st v n none := by
  intro h
  rcases n with ⟨op,args⟩
  cases op <;> simp [realNode, Scalar.Exec, Scalar.Contains] at ok h prev <;> try contradiction
  · rename_i k r
    simp [ok] at h
  · rename_i f
    split at h <;> simp_all
  all_goals
    cases args with
    | nil => simp at ok
    | cons i is =>
      simp at h prev
      grind

/-- The mask-free carrier required by the support and motion laws. -/
theorem realEntries_sound {gains} {p : Scalar.Program} (ok : realEntries gains p) {K v}
    (run : Scalar.Executes K ⟨.exact,[],none,none,none⟩ p.nodes v) :
    (∀ gain ∈ gains, ∀ x : ℝ, |(gain : ℝ) * x| ≤ |x|) ∧ ∀ i, i < p.nodes.length → ¬v i none := by
  simp only [realEntries, Bool.and_eq_true, List.all_eq_true] at ok
  refine ⟨nonexpanding_sound ok.1.1, ?_⟩
  intro i
  induction i using Nat.strong_induction_on with
  | h i ih =>
    intro hi bad
    have eq : p.nodes = p.nodes.take i ++ p.nodes[i] :: p.nodes.drop (i+1) := by
      rw [List.getElem_cons_drop, List.take_append_drop]
    have mem : (p.nodes[i],i) ∈ p.nodes.zipIdx :=
      List.mk_mem_zipIdx_iff_getElem?.mpr (List.getElem?_eq_getElem hi)
    obtain ⟨good,earlier⟩ := ok.2 _ mem
    simp only [decide_eq_true_eq] at earlier
    have exec := run _ _ _ eq
    rw [List.length_take_of_le hi.le] at exec
    exact noMask good (fun j hj => ih j (earlier _ hj) (Nat.lt_trans (earlier j hj) hi)) (exec none bad)

/-- Edges run both ways: a cotangent can depend on the result of a
    consumer and two tensor uses can depend on the same parameter. -/
inductive Connected (edges : List (Nat × Nat)) : Nat → Nat → Prop
  | refl (i) : Connected edges i i
  | edge {i j} : (i,j) ∈ edges → Connected edges i j
  | symm {i j} : Connected edges i j → Connected edges j i
  | trans {i j k} : Connected edges i j → Connected edges j k → Connected edges i k

theorem covers_sound {marked good edges} (ok : covers marked good edges)
    {i j : Nat} (start : marked[i]?.getD false) (path : Connected edges i j) :
    marked[j]?.getD false ∧ good[j]?.getD false := by
  simp only [covers, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq] at ok
  have same {a b : Nat} (p : Connected edges a b) :
      marked[a]?.getD false = marked[b]?.getD false := by
    induction p with
    | refl => rfl
    | edge h => exact ok.2 _ h
    | symm _ ih => exact ih.symm
    | trans _ _ left right => exact left.trans right
  have hj : marked[j]?.getD false := (same path).symm.trans start
  have hlt : j < marked.size := by
    by_contra h
    rw [Array.getElem?_eq_none (Nat.le_of_not_gt h)] at hj
    contradiction
  exact ⟨hj, by simpa [hj] using ok.1 _ hlt⟩

/-- Any two measured occurrences of one label are compatible.
    Unmeasured slots require another check at execution. -/
theorem broadcastable_sound {rows} (ok : broadcastable rows) {row : List Nat} (mem : row ∈ rows)
    {a b : Nat} (left : a + 1 ∈ row) (right : b + 1 ∈ row) : a = 1 ∨ b = 1 ∨ a = b := by
  by_cases x : a = 1
  · exact Or.inl x
  by_cases y : b = 1
  · exact Or.inr (Or.inl y)
  have h := List.all_eq_true.mp ok row mem
  simp only [List.all_eq_true, beq_iff_eq] at h
  have ha := h (a + 1) (by simp [left, x])
  have hb := h (b + 1) (by simp [right, y])
  exact Or.inr (Or.inr (Nat.add_right_cancel (ha.trans hb.symm)))

/-- Actual arithmetic on a tensor entry, rounded in an execution
    format which represents every integer in [-256,256]. -/
def SmallExact (z y : ℝ) :=
  ∀ k : ℤ, -256 ≤ k → k ≤ 256 → z = k → y = k

def Computes (v : Nat → ℝ → Prop) (y : ℝ) : Arithmetic → Prop
  | .literal q => y = (q : ℝ)
  | .add i j sub => ∃ a b, v i a ∧ v j b ∧ SmallExact (if sub then a - b else a + b) y
  | .mul i j => ∃ a b, v i a ∧ v j b ∧ SmallExact (a * b) y
  | _ => True

def FixedRun (ns : List Scalar.Node) (v : Nat → ℝ → Prop) :=
  ∀ pre n post, ns = pre ++ n :: post → ∀ y, v pre.length y → Computes v y (arithmetic 0 n)

private theorem computed {q r : ℚ} {y} (h : exactResult q = some r)
    (rounds : SmallExact (q : ℝ) y) : y = (r : ℝ) := by
  unfold exactResult at h
  split at h
  · rename_i good
    simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at good
    have eq : q = (q.num : ℚ) := Rat.ext (by simp) (by simp [good.1])
    have realEq : (q : ℝ) = (q.num : ℝ) := by exact_mod_cast eq
    rw [← Option.some.inj h, realEq]
    exact rounds q.num good.2.1 good.2.2 realEq
  contradiction

private theorem fixedStep {st : Array (Option ℚ)} {v : Nat → ℝ → Prop}
    (prev : ∀ (i : Nat) (q : ℚ), st[i]?.join = some q → ∀ a, v i a → a = (q : ℝ))
    {op q y} (ok : evaluateFixed st op = some q) (run : Computes v y op) : y = (q : ℝ) := by
  cases op <;> simp only [evaluateFixed, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Option.some.injEq, reduceCtorEq] at ok
  · subst q
    exact run
  · obtain ⟨a,ha,b,hb,h⟩ := ok
    obtain ⟨u,w,hu,hw,r⟩ := run
    rw [prev _ _ ha _ hu, prev _ _ hb _ hw] at r
    apply computed h
    split <;> simp_all only [ite_true, ite_false, Rat.cast_sub, Rat.cast_add, Bool.false_eq_true]
  · obtain ⟨a,ha,b,hb,h⟩ := ok
    obtain ⟨u,w,hu,hw,r⟩ := run
    rw [prev _ _ ha _ hu, prev _ _ hb _ hw] at r
    apply computed h
    simpa using r

private theorem fixed_sound {ns v} (h : FixedRun ns v) :
    ∀ (i : Nat) (q : ℚ), (fixedValues ns)[i]?.join = some q → ∀ y, v i y → y = (q : ℝ) := by
  have size (xs : List Scalar.Node) : (fixedValues xs).size = xs.length := by
    induction xs using List.reverseRecOn <;> simp_all [fixedValues, List.foldl_append]
  induction ns using List.reverseRecOn with
  | nil => simp [fixedValues]
  | append_singleton pre n ih =>
    have prev := ih (fun l a r eq => h l a (r ++ [n]) (by simp [eq]))
    have eq : fixedValues (pre ++ [n]) =
        (fixedValues pre).push (evaluateFixed (fixedValues pre) (arithmetic 0 n)) := by
      simp [fixedValues, List.foldl_append]
    intro i q ok y hy
    rw [eq, Array.getElem?_push, size] at ok
    split at ok
    · rename_i e
      subst i
      exact fixedStep prev ok (h pre n [] rfl y hy)
    exact prev i q ok y hy

theorem divisor_sound {p : Scalar.Program} {gain} (ok : realEntries gain p)
    {i j : Nat} (read : (⟨.co "div", [i,j]⟩ : Scalar.Node) ∈ p.nodes)
    {v} (run : FixedRun p.nodes v) {d} (hd : v j d) :
    d ≠ 0 ∧ ∀ x : ℝ, |x / d| ≤ |x| := by
  simp only [realEntries, Bool.and_eq_true, List.all_eq_true] at ok
  have safe := ok.1.2 _ read
  have someValue : ∃ q, (fixedValues p.nodes)[j]?.join = some q ∧ (q ≤ -1 ∨ 1 ≤ q) := by
    cases hq : (fixedValues p.nodes)[j]?.join with
    | none => simp [divisor,hq] at safe
    | some q => exact ⟨q,rfl,by simpa [divisor,hq] using safe⟩
  obtain ⟨q,hq,bound⟩ := someValue
  rw [fixed_sound run _ _ hq d hd]
  have mag : (1 : ℝ) ≤ |(q : ℝ)| := by
    rcases bound with hn | hp
    · exact le_trans (by exact_mod_cast neg_le_neg hn : (1 : ℝ) ≤ -(q : ℝ)) (neg_le_abs _)
    · exact le_trans (by exact_mod_cast hp : (1 : ℝ) ≤ (q : ℝ)) (le_abs_self _)
  refine ⟨abs_pos.mp (lt_of_lt_of_le zero_lt_one mag),fun x => ?_⟩
  rw [abs_div]
  exact div_le_self (abs_nonneg _) mag

/-- Along a ray, a vanishing input has log-scale -t times its own
    positive rate. The LP and evaluated rows use the same sign convention. -/
def charge : List ℚ → (Nat → ℝ) → ℝ
  | [], _ => 0
  | q :: ps, r => (q : ℝ) * r 0 + charge ps (fun i => r (i+1))

private theorem charge_sign (ps : List ℚ) (r : Nat → ℝ) (pos : ∀ i, 0 < r i)
    (ok : ∀ q ∈ ps, 0 ≤ q) :
    0 ≤ charge ps r ∧ (charge ps r = 0 ↔ ∀ q ∈ ps, q = 0) := by
  induction ps generalizing r with
  | nil => simp [charge]
  | cons q ps ih =>
    simp only [List.forall_mem_cons] at ok ⊢
    obtain ⟨le,eq⟩ := ih (fun i => r (i+1)) (fun i => pos _) ok.2
    have nonneg : 0 ≤ (q : ℝ) * r 0 := mul_nonneg (by exact_mod_cast ok.1) (pos 0).le
    rw [charge]
    refine ⟨add_nonneg nonneg le, ?_⟩
    rw [add_eq_zero_iff_of_nonneg nonneg le, eq, mul_eq_zero]
    simp [(pos 0).ne']

/-- For an arbitrary threshold, the minimum of the terms eventually
    reaches it exactly when the alternative is kept and its finite
    terms reach it. A maximum over alternatives is their disjunction.
    In particular no positive power can license dropping a divisor. -/
theorem project_sound {ps keep} (ok : project ps = some keep)
    (r : List ℚ → Nat → ℝ) (pos : ∀ p i, 0 < r p i) (base : List ℚ → ℝ) (level : ℝ) :
    ∃ T : ℝ, ∀ t ≥ T,
      (∀ p ∈ ps, level ≤ base p - t * charge p (r p)) ↔
      keep = true ∧ ∀ p ∈ ps, level ≤ base p := by
  unfold project at ok
  split at ok
  · rename_i valid
    simp only [List.all_eq_true, decide_eq_true_eq] at valid
    have signs := fun p hp => charge_sign p (r p) (pos p) (valid p hp)
    have iff : keep = true ↔ ∀ p ∈ ps, charge p (r p) = 0 := by
      cases ok
      simp only [List.all_eq_true, beq_iff_eq]
      exact forall_congr' fun p => forall_congr' fun hp => (signs p hp).2.symm
    by_cases h : keep = true
    · refine ⟨0,fun t _ => ?_⟩
      simp only [h, true_and]
      exact forall_congr' fun p => forall_congr' fun hp => by rw [iff.mp h p hp,mul_zero,sub_zero]
    have missing := mt iff.mpr h
    obtain ⟨p,hp⟩ := not_forall.mp missing
    obtain ⟨mem,ne⟩ := not_forall.mp hp
    have gt := lt_of_le_of_ne (signs p mem).1 (Ne.symm ne)
    refine ⟨(base p - level) / charge p (r p) + 1, fun t ht => ⟨fun all => ?_,fun keep => (h keep.1).elim⟩⟩
    have large := (div_lt_iff₀ gt).mp (lt_of_lt_of_le (lt_add_one _) ht)
    exact (large.not_ge (le_sub_comm.mp (all p mem))).elim
  contradiction

abbrev Coord := Nat → Nat
abbrev Tensor := Coord → ℝ

/-- Executed extents, one for a missing axis. The checked label is
    already expanded to the joint width (unused coordinates ignored).
    The source is the peer join. Ordinary products inherit its extent;
    a Differential retaining the label must target the matching join. -/
structure Layout where
  axis : Nat
  total : Nat
  labels : Array (List Nat)
  size : Nat → Nat → Nat

def Layout.dim (s : Layout) (i l : Nat) : Nat :=
  if l = s.axis then s.total else s.size i l

def Layout.span (s : Layout) (i j l : Nat) : Nat :=
  if s.dim i l = 1 then s.dim j l else s.dim i l

/-- Operand coordinate after expansion to the common shape. -/
def Layout.arg (s : Layout) (k i j : Nat) (x : Coord) : Coord :=
  fun l => if s.dim i l = 1 ∧ (s.span i j l ≠ 1 ∨ s.dim k l ≠ 1) then 0 else x l

/-- Contracted axes and singleton targets of sum_to_size. Expansion
    from singleton operands to a larger target just repeats the value. -/
def Layout.over (s : Layout) (k i j : Nat) :=
  (((s.labels[i]?.getD []) ++ (s.labels[j]?.getD [])).eraseDups).filter fun l =>
    !(s.labels[k]?.getD []).contains l || (s.dim k l == 1 && s.span i j l != 1)

def box (span : Nat → Nat) (f : Tensor) : List Nat → Tensor
  | [], x => f x
  | l :: ls, x => ((List.range (span l)).map fun n => box span f ls (Function.update x l n)).sum

def product (s : Layout) (k i j : Nat) (a b : Tensor) : Tensor :=
  box (s.span i j) (fun x => a (s.arg k i j x) * b (s.arg k j i x)) (s.over k i j)

/-- Evaluation of one node of the labelled VJP. Fixed values include
    the seed; unsupported nodes are unconstrained in both executions. -/
def Eval (s : Layout) (src : Tensor) (fixed v : Nat → Tensor) (k : Nat) : Kernel → Prop
  | .unknown => True
  | .fixed => v k = fixed k
  | .source => v k = src
  | .product i j => v k = product s k i j (v i) (v j)
  | .plus i j sub => v k = fun x =>
    let a := v i (s.arg k i j x)
    let b := v j (s.arg k j i x)
    if sub then a - b else a + b

def scaleAt (axis : Nat) (c : Nat → ℝ) (u : Tensor) : Tensor := fun x => c (x axis) * u x

def Holds (axis : Nat) (c : Nat → ℝ) (x y : Tensor) : Weight → Prop
  | .unknown => True
  | .fixed => y = x
  | .linear => y = scaleAt axis c x

private theorem scale_box {axis : Nat} (c : Nat → ℝ) (span : Nat → Nat) (f : Tensor)
    {ls : List Nat} (h : axis ∉ ls) :
    box span (scaleAt axis c f) ls = scaleAt axis c (box span f ls) := by
  induction ls with
  | nil => rfl
  | cons l ls ih =>
    simp only [List.mem_cons, not_or] at h
    funext x
    rw [box, ih h.2]
    simp [scaleAt, box, Function.update_of_ne h.1, List.sum_map_mul_left]

@[simp] private theorem arg_axis (s : Layout) (k i j : Nat) (x : Coord) :
    s.arg k i j x s.axis = x s.axis := by
  simp [Layout.arg, Layout.span, Layout.dim]

private theorem keeps {s : Layout} {k i j t p like n}
    (h : kernel t p s.axis like s.labels k n = .product i j) : s.axis ∉ s.over k i j := by
  simp only [kernel] at h
  split at h <;> (try split at h) <;> try contradiction
  all_goals
    rename_i cond
    obtain ⟨rfl,rfl⟩ := Kernel.product.inj h
    have e := beq_iff_eq.mp (Bool.and_eq_true_iff.mp cond).1
    have eq := congrArg (· = true) e
    simp [Layout.over, Layout.span, Layout.dim] at eq ⊢
    tauto

private theorem step_sound {s : Layout} {c : Nat → ℝ} {u v : Nat → Tensor} {src fixed}
    {st : Array Weight} {op}
    (ih : ∀ i, Holds s.axis c (u i) (v i) (st[i]?.getD .unknown))
    (h : Eval s src fixed u st.size op) (h' : Eval s (scaleAt s.axis c src) fixed v st.size op)
    (keep : ∀ i j, op = .product i j → s.axis ∉ s.over st.size i j) :
    Holds s.axis c (u st.size) (v st.size) (step st op) := by
  cases op with
  | unknown => trivial
  | fixed | source => simp [Eval] at h h'; simp [step, Holds, h, h']
  | product i j =>
    have hi := ih i
    have hj := ih j
    generalize ei : st[i]?.getD .unknown = a at hi
    generalize ej : st[j]?.getD .unknown = b at hj
    simp only [Eval] at h h'
    cases a <;> cases b <;> simp [step, ei, ej, Holds, h, h'] at hi hj ⊢
    · rw [hi, hj]
    all_goals
      rw [hi, hj, product, product, ← scale_box _ _ _ (keep i j rfl)]
      congr 1
      funext x
      simp [scaleAt, mul_left_comm, mul_assoc]
  | plus i j sub =>
    simp only [step]
    split
    · rename_i e
      have hi := ih i
      have hj := ih j
      rw [← beq_iff_eq.mp e] at hj
      generalize st[i]?.getD .unknown = a at *
      simp only [Eval] at h h'
      cases a <;> simp [Holds, h, h'] at hi hj ⊢
      all_goals funext x; cases sub <;> simp [hi, hj, scaleAt, mul_add, mul_sub]
    trivial

def Executes (s : Layout) (src : Tensor) (fixed v : Nat → Tensor) (t p : Nat) (like : Array Nat)
    (ns : List Scalar.Node) :=
  ∀ l n r, ns = l ++ n :: r → Eval s src fixed v l.length (kernel t p s.axis like s.labels l.length n)

private theorem weights_sound {s : Layout} {src fixed u v t p like ns} {c : Nat → ℝ}
    (a : Executes s src fixed u t p like ns) (b : Executes s (scaleAt s.axis c src) fixed v t p like ns) :
    let w := weights (kernel t p s.axis like s.labels) ns
    w.size = ns.length ∧ ∀ i, Holds s.axis c (u i) (v i) (w[i]?.getD .unknown) := by
  let f := kernel t p s.axis like s.labels
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ => by simp [weights,Holds]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l m r eq => a l m (r ++ [n]) (by simp [eq]))
      (fun l m r eq => b l m (r ++ [n]) (by simp [eq]))
    have eq : weights f (pre ++ [n]) = (weights f pre).push
        (step (weights f pre) (f (weights f pre).size n)) := by simp [weights,List.foldl_append]
    dsimp only
    rw [eq]
    refine ⟨by simp [f, size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      exact step_sound ok (by rw [size]; exact a pre n [] rfl) (by rw [size]; exact b pre n [] rfl)
        (fun _ _ h => keeps h)
    exact ok i

/-- Along any fixed row the actual ordered Cat of the child fibres
    has the width used as a single input by the next placement check. -/
theorem assembled_sound {width parts} (ok : assembled width parts) {α : Type}
    (fibres : List (List α)) (shape : fibres.map List.length = parts) :
    0 < width ∧ fibres.flatten.length = width := by
  simp only [assembled, Bool.and_eq_true, bne_iff_ne, beq_iff_eq] at ok
  exact ⟨Nat.pos_of_ne_zero ok.1.1, by rw [List.length_flatten, shape, ok.2]⟩

theorem agrees_sound {xs ys} (ok : agrees xs ys) :
    xs.length = ys.length ∧ ∀ (i a : Nat), xs[i]? = some a → a ≠ 0 → ys[i]? = some a := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [agrees] at ok ⊢
  | cons a xs ih =>
    cases ys with
    | nil => contradiction
    | cons b ys =>
      simp only [agrees, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq] at ok
      obtain ⟨len,slots⟩ := ih ok.2
      refine ⟨by simp [len], fun i k h nz => ?_⟩
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at h ⊢
        subst k
        exact (ok.1.resolve_left nz).symm
      | succ i => exact slots i k h nz

/-- Row-major Cat on the joined label. Coordinates outside the shape
    go to a sentinel slot; tensors are zero-extended there. -/
def locate : List Nat → Nat → Nat × Nat
  | [], k => (0,k)
  | w :: widths, k =>
    if k < w then (0,k) else
      let p := locate widths (k-w)
      (p.1+1,p.2)

private theorem located (pre : List Nat) (w : Nat) (post : List Nat) (i : Nat) (hi : i < w) (k : Nat) :
    locate (pre ++ w :: post) k = (pre.length,i) ↔ k = pre.sum + i := by
  induction pre generalizing k with
  | nil =>
    by_cases h : k < w
    · simp [locate,h]
    simp [locate,h]
    omega
  | cons n pre ih =>
    by_cases h : k < n
    · simp [locate,h]
      omega
    have e := ih (k-n)
    rw [List.cons_append, locate, ite_eq_right h]
    simp only [List.length_cons, List.sum_cons, Prod.mk.injEq, Nat.succ.injEq]
    rw [← Prod.mk.injEq, Prod.mk.eta, e]
    omega

abbrev Frame := List (Nat × Nat)

/-- Aligned labelled coordinates: collapse singleton axes expanded to the
    common row. Axis names and lengths are the decoded placement keys. -/
def expandRow (build : Nat → Nat) (part : Frame) (frames : List Frame) (x : Coord) : Coord :=
  fun l => if (part.lookup l).map build = some 1 ∧
    frames.any (fun f => (f.lookup l).map build != some 1) then 0 else x l

def executedWidths (j : Join) (build : Nat → Nat) := j.cuts.map fun n => (n.map build).getD 0

def catAddress (j : Join) (build : Nat → Nat) (k : Nat) (x : Coord) :=
  let p := locate (executedWidths j build) k
  let common := j.frames.headD []
  ((j.slots[p.1]?).getD p.1, p.2, expandRow build ((j.frames[p.1]?).getD common) j.frames x)

/-- Transpose of gather: sum the output cotangents at *all* addresses
    reading this input entry, including any broadcast copies. -/
noncomputable def catPull (j : Join) (build : Nat → Nat) (rows : Finset Coord)
    (g : Nat → Tensor) (input : Nat × Nat × Coord) : ℝ := by
  classical
  exact ∑ k ∈ Finset.range (executedWidths j build).sum, ∑ y ∈ rows,
    if catAddress j build k y = input then g k y else 0

private theorem slot_at (n i : Nat) : ((List.range n)[i]?).getD i = i := by
  by_cases h : i < n
  · rw [List.getElem?_range h]
    rfl
  rw [List.getElem?_eq_none (by simpa using Nat.le_of_not_gt h : (List.range n).length ≤ i)]
  rfl

/-- At every build the executed Cat reads exactly the indicated block
    and local coordinate. The transpose is restriction, not a sum over
    copies. Rows range over the common frame, excluding the joined axis. -/
theorem direct_sound {j : Join} (ok : j.direct) (build : Nat → Nat) :
    let widths := j.sizes.map build
    j.placements.map Prod.snd = j.declared ∧
    executedWidths j build = widths ∧
    (∀ k x, catAddress j build k x = ((locate widths k).1, (locate widths k).2, x)) ∧
    ∀ pre w post, widths = pre ++ w :: post → ∀ i, i < w → ∀ (rows : Finset Coord) x, x ∈ rows →
      ∀ g, catPull j build rows g (pre.length,i,x) = g (pre.sum+i) x := by
  classical
  simp only [Join.direct, Bool.and_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨_,slots⟩,cuts⟩,frames⟩,declared⟩ := ok
  have widths : executedWidths j build = j.sizes.map build := by
    simp [executedWidths,cuts,Function.comp_def]
  have addr (k : Nat) (x : Coord) :
      catAddress j build k x = ((locate (j.sizes.map build) k).1, (locate (j.sizes.map build) k).2, x) := by
    unfold catAddress
    simp only [widths, slots, slot_at]
    generalize (locate (j.sizes.map build) k).1 = n
    have row : (j.frames[n]?).getD (j.frames.headD []) = j.frames.headD [] := by
      conv => lhs; arg 1; rw [frames, List.getElem?_replicate]
      split <;> rfl
    simp only [row]
    congr 2
    funext l
    simp only [expandRow]
    apply ite_eq_right
    rintro ⟨single,h⟩
    obtain ⟨f,mem,bad⟩ := List.any_eq_true.mp h
    rw [frames] at mem
    have same := (List.mem_replicate.mp mem).2
    change ((f.lookup l).map build != some 1) = true at bad
    rw [same,single] at bad
    simp at bad
  refine ⟨declared,widths,addr,?_⟩
  intro pre w post eq i hi rows x hx g
  have mem : pre.sum + i ∈ Finset.range (executedWidths j build).sum := by
    rw [widths,eq,Finset.mem_range,List.sum_append,List.sum_cons]
    omega
  have pick (k : Nat) (y : Coord) :
      catAddress j build k y = (pre.length,i,x) ↔ k = pre.sum+i ∧ y = x := by
    rw [addr,eq,← located pre w post i hi k]
    cases locate (pre ++ w :: post) k
    simp [and_assoc]
  simp only [catPull, pick, ite_and]
  simp [Finset.sum_ite_eq', hx, mem]

/-- Product of radices to the right of a joined label among the axes
    flattened by a reader. The caller can flatten any ordered suffix. -/
def stride (build : Nat → Nat) (ls : List Nat) (frame : Frame) :=
  (ls.map fun l => ((frame.lookup l).map build).getD 1).prod

/-- Flattening in a checked frame and decoding with the declared
    radices preserves the shared block coordinate. The column inside
    the suffix is minor, the index on the preceding axes is major. -/
theorem stride_sound {j : Join} (ok : j.direct) (build : Nat → Nat) (ls : List Nat)
    {i axis : Nat} {physical declared : Frame} (arg : j.placements[i]? = some (axis, physical))
    (expected : j.declared[i]? = some declared) (major k minor : Nat)
    (hk : k < (j.sizes.map build).sum) (hm : minor < stride build ls physical) :
    let width := (executedWidths j build).sum
    let flat := minor + (k + major * width) * stride build ls physical
    flat / stride build ls declared % width = k := by
  obtain ⟨eq,widths,_⟩ := direct_sound ok build
  rw [← eq, List.getElem?_map, arg] at expected
  have same : physical = declared := Option.some.inj (show some physical = some declared from expected)
  subst declared
  dsimp only
  rw [Nat.add_mul_div_right _ _ (by omega : 0 < stride build ls physical),
      Nat.div_eq_of_lt hm, zero_add, Nat.add_mul_mod_self_right, widths, Nat.mod_eq_of_lt hk]

/-- The actual adjoint commutes with arbitrary coordinate multipliers,
    including masks of any block. No equality of distributions is asserted.
    `cuts` decodes the interned vectors certified by direct_sound. -/
theorem paired_sound {a b target peer like} {p : Scalar.Program} (ok : paired a b target peer like p)
    (cuts : Nat → List Nat) (build : Nat → Nat) (size : Nat → Nat → Nat) {c : Nat → ℝ} {src fixed u v}
    (run : Executes ⟨b.axis,((cuts b.cuts).map build).sum,p.labels,size⟩ src fixed u target peer like p.nodes)
    (scaled : Executes ⟨b.axis,((cuts b.cuts).map build).sum,p.labels,size⟩
      (scaleAt b.axis c src) fixed v target peer like p.nodes) :
    a.axis = b.axis ∧ a.output = a.input ∧ b.output = b.input ∧ a.rows = b.rows ∧
    cuts a.cuts = cuts b.cuts ∧
    v (p.nodes.length-1) = scaleAt b.axis c (u (p.nodes.length-1)) := by
  simp only [paired, Bool.and_eq_true, beq_iff_eq] at ok
  obtain ⟨⟨⟨⟨⟨ha,hb⟩,rows⟩,axis⟩,sizes⟩,last⟩ := ok
  refine ⟨axis,ha,hb,rows,congrArg cuts sizes,?_⟩
  obtain ⟨size',h⟩ := weights_sound run scaled
  rw [Array.back?_eq_getElem?,size'] at last
  specialize h (p.nodes.length-1)
  rw [last] at h
  exact h

/-- The actual adjoint sum at one coordinate. A transport's scalar
    multiplier is fixed and nonzero (the scalar.direction certificate
    and the stated transport law). Nothing is assumed about loss seeds. -/
def contribution (seed grad read : Nat → Tensor) (gain : Nat → ℝ)
    (i : Nat) (q : Coord) : Use → ℝ
  | .seed => seed i q
  | .reader k => read k q
  | .transport j => gain j * grad j q

def Sums (rows : List (List Use)) (seed grad read : Nat → Tensor) (gain : Nat → ℝ) :=
  ∀ l es r, rows = l ++ es :: r →
    ∀ q, grad l.length q = (es.map (contribution seed grad read gain l.length q)).sum

private theorem flow_sound {rows : List (List Use)} {seed grad read gain}
    (law : Sums rows seed grad read gain) (nz : ∀ j, gain j ≠ 0) :
    (flow rows).size = rows.length ∧ ∀ i k, (flow rows)[i]?.join = some k →
      ∃ c : ℝ, c ≠ 0 ∧ ∀ q, grad i q = c * read k q := by
  induction rows using List.reverseRecOn with
  | nil => exact ⟨rfl, fun _ _ h => by simp [flow] at h⟩
  | append_singleton pre es ih =>
    obtain ⟨size,prev⟩ := ih (fun l a r eq => law l a (r ++ [es]) (by simp [eq]))
    have eq : flow (pre ++ [es]) = (flow pre).push (uniqueUse (flow pre) es) := by
      simp [flow, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size],fun i k h => ?_⟩
    rw [Array.getElem?_push] at h
    split at h
    · rename_i e
      subst i
      rw [size]
      have row := law pre es [] rfl
      have u : uniqueUse (flow pre) es = some k := h
      clear h
      unfold uniqueUse at u
      split at u
      · cases u
        exact ⟨1,one_ne_zero,fun q => by simp [row,contribution]⟩
      · rename_i j
        obtain ⟨c,hc,step⟩ := prev j k u
        exact ⟨gain j * c,mul_ne_zero (nz j) hc,fun q => by rw [row]; simp [contribution,step,mul_assoc]⟩
      contradiction
    exact prev i k h

/-- A returned occurrence supplies the entire gradient up to one common
    multiplier, not just a contribution to a sum with another path or a seed. -/
theorem single_sound {rows : List (List Use)} {i k : Nat} (ok : (flow rows)[i]?.join = some k)
    {seed grad read gain} (law : Sums rows seed grad read gain) (nz : ∀ j, gain j ≠ 0) :
    ∃ c : ℝ, c ≠ 0 ∧ ∀ q, grad i q = c * read k q :=
  (flow_sound law nz).2 i k ok

open Scale

/-- Under the same normalized adjoint gain on each block, its exponent is
    G + (x - whole). Even equality at all single-axis readings would not
    suffice: either this equals G everywhere or it differs on some ray. -/
theorem alike_sound {x whole : Scale} {b : Bool} (ok : alike x whole = some b)
    {axes : Finset String} (covers : ∀ a ∈ x.axes ++ whole.axes, a ∈ axes)
    (G : (String → ℝ) → ℝ) :
    b = true ↔ ∀ r : String → ℝ, (∀ a, 0 ≤ r a) →
      G r + (sval axes r x - sval axes r whole) = G r := by
  simp only [add_eq_left, sub_eq_zero]
  unfold alike at ok
  split at ok
  · rename_i h k
    simp only [Option.some.injEq] at ok
    exact ⟨fun _ r hr => le_antisymm (le_true h hr) (le_true k hr), fun _ => ok.symm⟩
  · have h := ‹x.le whole = .ok false›
    obtain ⟨w,hr,lt⟩ := le_false h covers
    cases ok
    exact ⟨by simp, fun e => (lt.ne (e _ hr).symm).elim⟩
  · have h := ‹whole.le x = .ok false›
    obtain ⟨w,hr,lt⟩ := le_false h (A := axes) (by simpa [List.mem_append, or_comm] using covers)
    cases ok
    exact ⟨by simp, fun e => (lt.ne (e _ hr)).elim⟩
  · cases ok


/-- For a fixed joined coordinate, which results are forced zero? -/
def Off (mask : Mask) (block : Nat) : Need → Prop
  | .any => False
  | .left => (mask[block]?.getD (true,true)).1 = true
  | .right => (mask[block]?.getD (true,true)).2 = true
  | .zero => True

private theorem meet_off {mask : Mask} (apart : ∀ m ∈ mask, m.1 = true ∨ m.2 = true)
    {x y : Nat} {keep : Bool} (same : keep → x = y) {a b : Need}
    (h : Off mask x (meet keep a b)) : Off mask y a ∨ Off mask y b := by
  have dis : (mask[y]?.getD (true,true)).1 = true ∨ (mask[y]?.getD (true,true)).2 = true := by
    cases e : mask[y]? with
    | none => exact Or.inl rfl
    | some m => exact apart m (List.mem_of_getElem? e)
  cases keep
  · cases a <;> cases b <;> simp [Off, meet] at h ⊢ <;> tauto
  · rw [same rfl] at h
    cases a <;> cases b <;> simp [Off, meet] at h ⊢ <;> tauto

private theorem zero_box {s : Layout} {ls : List Nat} {f : Tensor} {q : Coord} {span}
    (h : ∀ x : Coord, (s.axis ∉ ls → q s.axis = x s.axis) → f x = 0) : box span f ls q = 0 := by
  induction ls generalizing q with
  | nil => exact h q (fun _ => rfl)
  | cons l ls ih =>
    have hz (n : Nat) : box span f ls (Function.update q l n) = 0 := by
      apply ih
      intro x hx
      apply h x
      simp only [List.mem_cons, not_or]
      intro e
      simpa [Function.update_of_ne e.1] using hx e.2
    simp [box, hz]

def combine (s : Layout) (k i j : Nat) (sub : Bool) (v : Nat → Tensor) : Tensor := fun x =>
  let a := v i (s.arg k i j x)
  let b := v j (s.arg k j i x)
  if sub then a - b else a + b

/-- A source is zero off its live blocks; no law about the live entries. -/
def Forward (s : Layout) (block : Nat → Nat) (mask : Mask) (v : Nat → Tensor) (k : Nat) : Factor → Prop
  | .input b => ∀ x : Coord, Off mask (block (x s.axis)) (if b then .right else .left) → v k x = 0
  | .plus i j sub => v k = combine s k i j sub v
  | .times i j => v k = product s k i j (v i) (v j)
  | .other => True

def Forced (s : Layout) (block : Nat → Nat) (mask : Mask) (x : Tensor) (n : Need) :=
  ∀ q : Coord, Off mask (block (q s.axis)) n → x q = 0

private theorem require_sound {s : Layout} {block} {mask : Mask} {v : Nat → Tensor} {st : Array Need} {op}
    (apart : ∀ m ∈ mask, m.1 = true ∨ m.2 = true)
    (ih : ∀ i, Forced s block mask (v i) (st[i]?.getD .any))
    (h : Forward s block mask v st.size op) :
    Forced s block mask (v st.size) (requireAt st ((s.labels[st.size]?.getD []).contains s.axis) op) := by
  intro q hq
  cases op with
  | other => contradiction
  | input b =>
    simp only [requireAt] at hq
    split at hq
    · cases b <;> exact h q hq
    contradiction
  | plus i j sub =>
    simp only [requireAt, common] at hq
    split at hq
    · rename_i same
      have a := ih i (s.arg st.size i j q) (by rwa [arg_axis])
      have b := ih j (s.arg st.size j i q) (by rw [arg_axis, ← beq_iff_eq.mp same]; exact hq)
      simp only [Forward] at h
      simp [h,combine,a,b]
    contradiction
  | times i j =>
    simp only [Forward] at h
    rw [h]
    apply zero_box (s := s)
    intro x hx
    have same : (s.labels[st.size]?.getD []).contains s.axis → block (q s.axis) = block (x s.axis) := by
      intro mem
      apply congrArg block
      apply hx
      have hm := List.contains_iff_mem.mp mem
      simp [Layout.over, hm, Layout.dim, Layout.span]
    rcases meet_off apart same (a := st[i]?.getD .any) (b := st[j]?.getD .any) hq with a | b
    · exact mul_eq_zero_of_left (ih i _ (by simpa only [arg_axis] using a)) _
    · exact mul_eq_zero_of_right _ (ih j _ (by simpa only [arg_axis] using b))

private theorem needs_sound {s : Layout} {block} {mask : Mask} {v : Nat → Tensor} {ns}
    (apart : ∀ m ∈ mask, m.1 = true ∨ m.2 = true)
    (run : ∀ pre n tail, ns = pre ++ n :: tail → Forward s block mask v pre.length (factor n)) :
    let w := needs s.axis s.labels ns
    w.size = ns.length ∧ ∀ i, Forced s block mask (v i) (w[i]?.getD .any) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ => by simp [needs,Forced,Off]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,ok⟩ := ih (fun l m r eq => run l m (r ++ [n]) (by simp [eq]))
    let w := needs s.axis s.labels pre
    have eq : needs s.axis s.labels (pre ++ [n]) = w.push
        (requireAt w ((s.labels[w.size]?.getD []).contains s.axis) (factor n)) := by
      simp [w,needs,List.foldl_append]
    dsimp only
    rw [eq]
    refine ⟨by simp [w, size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      exact require_sound apart ok (by dsimp only [w]; rw [size]; exact run pre n [] rfl)
    exact ok i

/-- At every layout of the shared cuts proved by paired_sound, disjoint
    supports force an exact zero, even when the joined label is reduced. -/
theorem disjoint_sound {axis mask} {p : Scalar.Program} (ok : disjoint mask) (bound : restricts axis p)
    (widths : List Nat) (size : Nat → Nat → Nat) (v : Nat → Tensor)
    (run : ∀ pre n tail, p.nodes = pre ++ n :: tail →
      Forward ⟨axis,widths.sum,p.labels,size⟩ (fun k => (locate widths k).1) mask v pre.length (factor n)) :
    ∀ q, v (p.nodes.length-1) q = 0 := by
  simp only [disjoint, List.all_eq_true, Bool.or_eq_true] at ok
  obtain ⟨size',h⟩ := needs_sound ok run
  have last : (needs axis p.labels p.nodes).back? = some .zero := by simpa [restricts] using bound
  rw [Array.back?_eq_getElem?,size'] at last
  specialize h (p.nodes.length-1)
  rw [last] at h
  exact fun q => h q trivial

/-- For changes .zero means zero difference. A left or right factor
    also vanishes at both endpoints wherever that side stays zero. -/
def Stable (m : Motion) (x y : ℝ) : Need → Prop
  | .any => True
  | .zero => x = y
  | .left => (m.left → x = 0 ∧ y = 0) ∧ (m.fixed → x = y)
  | .right => (m.right → x = 0 ∧ y = 0) ∧ (m.fixed → x = y)

private theorem times_stable {m n : Motion} {keep : Bool} (same : keep → m = n)
    (ok : n.ok) {a b : Need} {x y u v : ℝ} (h : Stable n x y a) (k : Stable n u v b) :
    Stable m (x*u) (y*v) (moving keep a b) := by
  simp only [Motion.ok, Bool.or_eq_true] at ok
  cases keep
  · cases a <;> cases b <;> simp [Stable, moving] at h k ⊢ <;> grind
  · rw [same rfl]
    cases a <;> cases b <;> simp [Stable, moving] at h k ⊢ <;> grind

private theorem stable_box {s : Layout} {ls : List Nat} {f g : Tensor} {q : Coord} {span n m}
    (h : ∀ x : Coord, (s.axis ∉ ls → q s.axis = x s.axis) → Stable m (f x) (g x) n) :
    Stable m (box span f ls q) (box span g ls q) n := by
  have eq (e : ∀ x : Coord, (s.axis ∉ ls → q s.axis = x s.axis) → f x = g x) :
      box span f ls q = box span g ls q := by
    clear h
    induction ls generalizing q with
    | nil => exact e q (fun _ => rfl)
    | cons l ls ih =>
      rw [box, box]
      congr 1
      apply List.map_congr_left
      intro i _
      apply ih
      intro x hx
      apply e x
      simp only [List.mem_cons, not_or]
      intro a
      simpa [Function.update_of_ne a.1] using hx a.2
  cases n with
  | any => trivial
  | zero => exact eq h
  | left | right =>
    constructor
    · intro a
      exact ⟨zero_box (s := s) (fun x hx => ((h x hx).1 a).1),
             zero_box (s := s) (fun x hx => ((h x hx).1 a).2)⟩
    · intro a
      exact eq fun x hx => (h x hx).2 a

def Endpoints (s : Layout) (m : Nat → Motion) (u v : Nat → Tensor) (k : Nat) : Change → Prop
  | .fixed => u k = v k
  | .input b => ∀ x : Coord, Stable (m (x s.axis)) (u k x) (v k x) (if b then .right else .left)
  | .plus i j sub => u k = combine s k i j sub u ∧ v k = combine s k i j sub v
  | .times i j => u k = product s k i j (u i) (u j) ∧ v k = product s k i j (v i) (v j)
  | .other => True

private theorem propagate_sound {s : Layout} {m : Nat → Motion} {u v : Nat → Tensor} {st : Array Need} {op}
    (ok : ∀ i, (m i).ok)
    (ih : ∀ i (x : Coord), Stable (m (x s.axis)) (u i x) (v i x) (st[i]?.getD .any))
    (h : Endpoints s m u v st.size op) (q : Coord) :
    Stable (m (q s.axis)) (u st.size q) (v st.size q)
      (propagate st ((s.labels[st.size]?.getD []).contains s.axis) op) := by
  cases op with
  | other => trivial
  | fixed => exact congrFun h q
  | input b =>
    simp only [propagate]
    split
    · exact h q
    trivial
  | plus i j sub =>
    simp only [Endpoints] at h
    rw [h.1,h.2]
    have a := ih i (s.arg st.size i j q)
    have b := ih j (s.arg st.size j i q)
    rw [arg_axis] at a b
    simp only [propagate,common]
    split
    · rename_i same
      rw [← beq_iff_eq.mp same] at b
      generalize st[i]?.getD .any = n at a b ⊢
      cases n <;> cases sub <;> simp [Stable,combine] at a b ⊢ <;> grind
    trivial
  | times i j =>
    simp only [Endpoints] at h
    rw [h.1,h.2]
    apply stable_box (s := s)
    intro x hx
    have same : (s.labels[st.size]?.getD []).contains s.axis → m (q s.axis) = m (x s.axis) := by
      intro mem
      apply congrArg m
      apply hx
      have hm := List.contains_iff_mem.mp mem
      simp [Layout.over, hm, Layout.dim, Layout.span]
    have a := ih i (s.arg st.size i j x)
    have b := ih j (s.arg st.size j i x)
    rw [arg_axis] at a b
    exact times_stable same (ok _) a b

private theorem motions_sound {s : Layout} {m : Nat → Motion} {u v : Nat → Tensor} {ns}
    (ok : ∀ i, (m i).ok)
    (run : ∀ pre n tail, ns = pre ++ n :: tail → Endpoints s m u v pre.length (change n)) :
    let w := motions s.axis s.labels ns
    w.size = ns.length ∧ ∀ i (x : Coord), Stable (m (x s.axis)) (u i x) (v i x) (w[i]?.getD .any) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ _ => by simp [motions,Stable]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,prev⟩ := ih (fun l a r eq => run l a (r ++ [n]) (by simp [eq]))
    let w := motions s.axis s.labels pre
    have eq : motions s.axis s.labels (pre ++ [n]) = w.push
        (propagate w ((s.labels[w.size]?.getD []).contains s.axis) (change n)) := by
      simp [w,motions,List.foldl_append]
    dsimp only
    rw [eq]
    refine ⟨by simp [w, size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      exact propagate_sound ok prev (by dsimp only [w]; rw [size]; exact run pre n [] rfl)
    exact prev i

theorem still_sound {axis ms} {p : Scalar.Program} (ok : still ms) (bound : preserves axis p)
    (widths : List Nat) (size : Nat → Nat → Nat) (u v : Nat → Tensor)
    (run : ∀ pre n tail, p.nodes = pre ++ n :: tail →
      Endpoints ⟨axis,widths.sum,p.labels,size⟩ (fun i => ms[(locate widths i).1]?.getD ⟨true,true,true⟩)
        u v pre.length (change n)) :
    u (p.nodes.length-1) = v (p.nodes.length-1) := by
  simp only [still, List.all_eq_true] at ok
  have valid : ∀ i, (ms[(locate widths i).1]?.getD ⟨true,true,true⟩).ok := by
    intro i
    cases e : ms[(locate widths i).1]? with
    | none => rfl
    | some a => exact ok a (List.mem_of_getElem? e)
  obtain ⟨size',h⟩ := motions_sound valid run
  have last : (motions axis p.labels p.nodes).back? = some .zero := by simpa [preserves] using bound
  rw [Array.back?_eq_getElem?,size'] at last
  specialize h (p.nodes.length-1)
  rw [last] at h
  exact funext h

/-- Exact execution at every entry and input. Only an unlabelled nonzero
    literal or the fixed nonzero graph factor supplies a scalar. -/
def GainEval (v : Nat → Tensor → Tensor) (k : Nat) : Kernel → Prop
  | .source => ∀ x q, v k x q = x q
  | .fixed => ∃ c : ℝ, c ≠ 0 ∧ ∀ x q, v k x q = c
  | .product i j => ∀ x q, v k x q = v i x q * v j x q
  | _ => True

def Gain (v : Tensor → Tensor) : Weight → Prop
  | .unknown => True
  | .fixed => ∃ c : ℝ, c ≠ 0 ∧ ∀ x q, v x q = c
  | .linear => ∃ c : ℝ, c ≠ 0 ∧ ∀ x q, v x q = c * x q

private theorem gainStep {st : Array Weight} {v : Nat → Tensor → Tensor} {op}
    (prev : ∀ i, Gain (v i) (st[i]?.getD .unknown)) (h : GainEval v st.size op)
    (noSum : ∀ i j b, op ≠ .plus i j b) : Gain (v st.size) (step st op) := by
  cases op with
  | unknown => trivial
  | fixed => exact h
  | source => exact ⟨1,one_ne_zero,fun x q => by rw [one_mul]; exact h x q⟩
  | plus i j b => exact (noSum i j b rfl).elim
  | product i j =>
    have hi := prev i
    have hj := prev j
    generalize ei : st[i]?.getD .unknown = a at hi
    generalize ej : st[j]?.getD .unknown = b at hj
    simp only [GainEval] at h
    cases a <;> cases b <;> simp [step, ei, ej, Gain] at hi hj ⊢
    all_goals
      obtain ⟨c,hc,ec⟩ := hi
      obtain ⟨d,hd,ed⟩ := hj
      exact ⟨c*d,mul_ne_zero hc hd,fun x q => by rw [h,ec,ed] <;> ring⟩

private theorem gains {p : Scalar.Program} {fac : Array Bool} {v : Nat → Tensor → Tensor} {ns}
    (run : ∀ pre n tail, ns = pre ++ n :: tail → GainEval v pre.length (gainOp p fac pre.length n)) :
    let w := weights (gainOp p fac) ns
    w.size = ns.length ∧ ∀ i, Gain (v i) (w[i]?.getD .unknown) := by
  induction ns using List.reverseRecOn with
  | nil => exact ⟨rfl,fun _ => by simp [weights,Gain]⟩
  | append_singleton pre n ih =>
    obtain ⟨size,prev⟩ := ih (fun l a r eq => run l a (r ++ [n]) (by simp [eq]))
    let w := weights (gainOp p fac) pre
    have eq : weights (gainOp p fac) (pre ++ [n]) = w.push (step w (gainOp p fac w.size n)) := by
      simp [w,weights,List.foldl_append]
    dsimp only
    rw [eq]
    refine ⟨by simp [w, size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      apply gainStep prev
      · dsimp only [w]
        rw [size]
        exact run pre n [] rfl
      · intro i j b
        simp only [gainOp]
        split <;> (try split) <;> simp
    exact prev i

/-- One fixed nonzero scalar for all blocks and both endpoints.
    The increment against any cotangent is the input increment against
    the same scalar times that cotangent, coordinate by coordinate. -/
theorem transport_sound {bank : GainBank} {i} {v : Nat → Tensor → Tensor}
    (ok : bank.accepts i)
    (run : ∀ pre n tail, bank.program.nodes = pre ++ n :: tail →
      GainEval v pre.length (gainOp bank.program bank.fac pre.length n)) :
    let y := v i
    ∃ c : ℝ, c ≠ 0 ∧ ∀ x z q, y x q = c * x q ∧
      ∀ g : ℝ, (y z q - y x q) * g = (z q - x q) * (c*g) := by
  have selected : bank.classes[i]? = some .linear := beq_iff_eq.mp (Bool.and_eq_true_iff.mp ok).2
  rw [bank.checked] at selected
  have h := (gains run).2 i
  rw [selected] at h
  obtain ⟨c,hc,e⟩ := show Gain _ .linear from h
  exact ⟨c,hc,fun x z q => ⟨e x q,fun g => by rw [e,e]; ring⟩⟩

/-- Rounding preserves an attained normal power-of-two lower bound.
    Literals are supplied after conversion to the execution dtype. -/
def Magnitude (k : Nat) (x : ℝ) := 1 ≤ 2^k * |x|

def Multiplies (limit source : Nat) (v : Nat → ℝ) (k : Nat) : Multiplier → Prop
  | .input => Magnitude source (v k)
  | .literal q => v k = (q : ℝ)
  | .product i j => ∀ r ≤ limit, Magnitude r (v i * v j) → Magnitude r (v k)
  | .other => True

private theorem attenuation_step {limit source : Nat} {st : Array Nat} {v : Nat → ℝ} {op : Multiplier}
    (prev : ∀ i, (st[i]?.getD (limit+1)) ≤ limit → Magnitude (st[i]?.getD (limit+1)) (v i))
    (run : Multiplies limit source v st.size op) (small : attenuation limit source st op ≤ limit) :
    Magnitude (attenuation limit source st op) (v st.size) := by
  cases op with
  | input => exact run
  | other => simp [attenuation] at small
  | literal q =>
    simp only [attenuation] at small ⊢
    cases h : (List.range (limit+1)).find? (fun k => decide (1 ≤ (2 : ℚ)^k * q ∨ 1 ≤ (2 : ℚ)^k * (-q))) with
    | none => rw [h] at small; simp at small
    | some k =>
      have lower := List.find?_some h
      simp only [decide_eq_true_eq] at lower
      simp only [Multiplies] at run
      simp only [Option.getD_some, Magnitude, run]
      rcases lower with l | l
      · exact le_trans (by exact_mod_cast l : (1 : ℝ) ≤ 2^k * (q : ℝ))
          (mul_le_mul_of_nonneg_left (le_abs_self _) (by positivity))
      · exact le_trans (by exact_mod_cast l : (1 : ℝ) ≤ 2^k * -(q : ℝ))
          (mul_le_mul_of_nonneg_left (neg_le_abs _) (by positivity))
  | product i j =>
    simp only [attenuation] at small ⊢
    rw [min_eq_right (by omega)]
    apply run _ (by omega)
    have a := prev i (by omega)
    have b := prev j (by omega)
    unfold Magnitude at *
    rw [pow_add, abs_mul, mul_mul_mul_comm]
    exact one_le_mul_of_one_le_of_one_le a b

/-- Compose the unit-reference lower bound through each rounded
    multiplication. Its output may seed the next transport. This does
    not assume all activations are themselves bounded away from zero. -/
theorem losses_sound {limit source gain fac ns} {v : Nat → ℝ}
    (run : ∀ pre n tail, ns = pre ++ n :: tail →
      Multiplies limit source v pre.length (multiplier gain fac pre.length n)) :
    let st := losses limit source gain fac ns
    st.size = ns.length ∧ ∀ i, st[i]?.getD (limit+1) ≤ limit → Magnitude (st[i]?.getD (limit+1)) (v i) := by
  induction ns using List.reverseRecOn with
  | nil => simp [losses]
  | append_singleton pre n ih =>
    obtain ⟨size,prev⟩ := ih (fun l a r eq => run l a (r ++ [n]) (by simp [eq]))
    let st := losses limit source gain fac pre
    have eq : losses limit source gain fac (pre ++ [n]) =
        st.push (attenuation limit source st (multiplier gain fac st.size n)) := by
      simp [st, losses, List.foldl_append]
    dsimp only
    rw [eq]
    refine ⟨by simp [st, size],fun i => ?_⟩
    rw [Array.getElem?_push]
    split
    · rename_i e
      subst i
      exact attenuation_step prev (by dsimp only [st]; rw [size]; exact run pre n [] rfl)
    exact prev i

/-- At each of the two endpoints a transport use reads its sole
    operand and executes its certified scalar program. -/
def Carries (rows : List Producer) (values : Nat → Bool → Tensor) :=
  ∀ pre row tail, rows = pre ++ row :: tail →
    ∀ i bank k, row.inputs = [i] → row.gain = some (bank,k) →
      ∃ v, (∀ left n right, bank.program.nodes = left ++ n :: right →
        GainEval v left.length (gainOp bank.program bank.fac left.length n)) ∧
        ∀ b, values pre.length b = v k (values i b)

private theorem origins_sound {rows values} (run : Carries rows values) :
    (origins rows).size = rows.length ∧
    ∀ i j : Nat, (origins rows)[i]?.join = some j →
      (∃ row, rows[j]? = some row ∧ row.joined) ∧
      ∃ c : ℝ, c ≠ 0 ∧ ∀ b q, values i b q = c * values j b q := by
  induction rows using List.reverseRecOn with
  | nil => exact ⟨rfl, by simp [origins]⟩
  | append_singleton pre row ih =>
    obtain ⟨size,old⟩ := ih (fun l a r eq => run l a (r ++ [row]) (by simp [eq]))
    have eq : origins (pre ++ [row]) = (origins pre).push (inheritJoin (origins pre) row) := by
      simp [origins, List.foldl_append]
    rw [eq]
    refine ⟨by simp [size],fun i j h => ?_⟩
    have extend : (∃ x, pre[j]? = some x ∧ x.joined) →
        ∃ x, (pre ++ [row])[j]? = some x ∧ x.joined := by
      rintro ⟨x,hx,hj⟩
      exact ⟨x,by rw [List.getElem?_append_left (List.getElem?_eq_some_iff.mp hx).choose]; exact hx, hj⟩
    rw [Array.getElem?_push,size] at h
    split at h
    · rename_i e
      subst i
      have root : inheritJoin (origins pre) row = some j := h
      unfold inheritJoin at root
      split at root
      · rename_i joined
        rw [size] at root
        cases root
        exact ⟨⟨row,by simp,joined⟩,1,one_ne_zero,fun b q => by simp⟩
      split at root
      · rename_i k bank selected inputs gain
        split at root
        · rename_i proof
          obtain ⟨source,c,hc,hval⟩ := old k j root
          obtain ⟨v,hv,step⟩ := run pre row [] rfl k bank selected inputs gain
          obtain ⟨d,hd,act⟩ := transport_sound proof hv
          refine ⟨extend source,d*c,mul_ne_zero hd hc,fun b q => ?_⟩
          rw [step, (act _ (values k b) q).1, hval, mul_assoc]
        contradiction
      contradiction
    obtain ⟨source,scale⟩ := old i j h
    exact ⟨extend source,scale⟩

/-- At the actual reader input port, zero masks on either endpoint
    and stillness masks pass from the supplied join. No exclusivity
    condition is needed in the forward direction. -/
theorem linked_sound {rows : List Producer} {l values}
    (ok : linked rows.toArray (origins rows) l) (run : Carries rows values) :
    ∃ reader input, rows[l.reader]? = some reader ∧ reader.inputs[l.port]? = some input ∧
      (∃ source, rows[l.source]? = some source ∧ source.joined) ∧
      ∀ q, (∀ b, values l.source b q = 0 → values input b q = 0) ∧
        (values l.source true q = values l.source false q → values input true q = values input false q) := by
  simp only [linked, beq_iff_eq, Option.bind_eq_bind, Option.bind_eq_some_iff,
    List.getElem?_toArray] at ok
  obtain ⟨reader,hr,input,hi,h⟩ := ok
  obtain ⟨source,c,_,transfer⟩ := (origins_sound run).2 input l.source h
  exact ⟨reader,input,hr,hi,source,fun q =>
    ⟨fun b hz => by rw [transfer, hz, mul_zero],fun eq => by rw [transfer,transfer,eq]⟩⟩

end TensorEngine.Core.Blocks
