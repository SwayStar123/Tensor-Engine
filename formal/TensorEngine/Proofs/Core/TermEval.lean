/- Over ℝ, `Core/TermEval`'s reverse sweep (`cotangents`, `vjpInput`, `vjpLeaf`) is the derivative of its `eval` with
   each `stop` held (torch's `detach`), wherever every `co` node is differentiable (`Valued.vjp_hasDerivAt`; with
   `eval` itself for stop-free terms, `vjp_hasDerivAt_eval`; per entry, `vjpInput_hasDerivAt`, `vjpLeaf_hasDerivAt`).
   This is the value semantics the term compiler builds on and the torch differential tests check. -/
import TensorEngine.Core.TermEval
import TensorEngine.Proofs.ElementwiseBasic

open Finset

namespace TensorEngine.Core.Term

open TensorEngine.Ops

noncomputable instance : Num ℝ := { decLt := Classical.decRel _ }

/-! ### Box sums -/

/-- `f` reads only the labels satisfying `P`. -/
def Reads (f : Tensor ℝ) (P : Nat → Prop) : Prop := ∀ c c' : Coord, (∀ l, P l → c l = c' l) → f c = f c'

lemma Reads.mono {f : Tensor ℝ} {P Q : Nat → Prop} (h : Reads f P) (hPQ : ∀ l, P l → Q l) : Reads f Q :=
  fun c c' hc => h c c' fun l hl => hc l (hPQ l hl)

lemma Reads.const (a : ℝ) (P : Nat → Prop) : Reads (fun _ => a) P := fun _ _ _ => rfl

lemma Reads.comp {f g : Tensor ℝ} {P : Nat → Prop} (op : ℝ → ℝ → ℝ) (hf : Reads f P) (hg : Reads g P) :
    Reads (fun c => op (f c) (g c)) P := fun c c' h => congrArg₂ op (hf c c' h) (hg c c' h)

lemma Reads.list {β : Type} (L : List β) {P : Nat → Prop} (g : List ℝ → ℝ) {F : β → Tensor ℝ}
    (h : ∀ x ∈ L, Reads (F x) P) : Reads (fun c => g (L.map (F · c))) P :=
  fun c c' hc => congrArg g (List.map_congr_left fun x hx => h x hx c c' hc)

lemma Reads.ofMap (ls : List Nat) (g : List Nat → ℝ) : Reads (fun c => g (ls.map c)) (· ∈ ls) :=
  fun _ _ hc => congrArg g (List.map_congr_left hc)

lemma reads_prodList {args : List Nat} {F : Nat → Tensor ℝ} {P : Nat → Prop} (h : ∀ a ∈ args, Reads (F a) P) :
    Reads (fun c => prodList (args.map (F · c))) P := Reads.list args prodList h

lemma Coord.set_apply (c : Coord) (l k m : Nat) : c.set l k m = if m = l then k else c m := rfl

@[simp] lemma Coord.set_same (c : Coord) (l k : Nat) : c.set l k l = k := by simp [Coord.set_apply]

lemma Coord.set_ne (c : Coord) {l m : Nat} (k : Nat) (h : m ≠ l) : c.set l k m = c m := by simp [Coord.set_apply, h]

@[simp] lemma Coord.set_set (c : Coord) (l k j : Nat) : (c.set l k).set l j = c.set l j := by
  funext x
  simp only [Coord.set_apply]
  split_ifs <;> rfl

lemma foldl_add_range {M : Type} [AddCommMonoid M] (n : Nat) (g : Nat → M) (a : M) :
    (List.range n).foldl (fun acc k => acc + g k) a = a + ∑ k ∈ range n, g k := by
  induction n generalizing a with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.foldl_append, ih, sum_range_succ]
    simp [add_assoc]

variable (ext : Nat → Nat)

@[simp] lemma boxSum_nil (f : Tensor ℝ) : boxSum ext [] f = f := rfl

lemma boxSum_cons (l : Nat) (ls : List Nat) (f : Tensor ℝ) (c : Coord) :
    boxSum ext (l :: ls) f c = ∑ k ∈ range (ext l), boxSum ext ls f (c.set l k) := by
  rw [boxSum, foldl_add_range, zero_add]

lemma boxSum_congr (ls : List Nat) {f g : Tensor ℝ} (c : Coord)
    (h : ∀ c' : Coord, (∀ l, l ∉ ls → c' l = c l) → (∀ l ∈ ls, c' l < ext l) → f c' = g c') :
    boxSum ext ls f c = boxSum ext ls g c := by
  induction ls generalizing c with
  | nil => exact h c (fun _ _ => rfl) (by simp)
  | cons l ls ih =>
    rw [boxSum_cons, boxSum_cons]
    refine sum_congr rfl fun k hk => ih _ fun c' h1 h2 => h c' (fun m hm => ?_) fun m hm => ?_
    · simp only [List.mem_cons, not_or] at hm
      rw [h1 m hm.2, Coord.set_ne _ _ hm.1]
    · rcases List.mem_cons.1 hm with rfl | hm
      · by_cases hm' : m ∈ ls
        · exact h2 m hm'
        · rw [h1 m hm', Coord.set_same]
          exact mem_range.1 hk
      · exact h2 m hm

lemma boxSum_reads (ls : List Nat) {f : Tensor ℝ} {P : Nat → Prop} (hf : Reads f P) :
    Reads (boxSum ext ls f) fun l => P l ∧ l ∉ ls := by
  induction ls generalizing f P with
  | nil => exact fun c c' h => hf c c' fun l hl => h l ⟨hl, List.not_mem_nil⟩
  | cons l ls ih =>
    intro c c' h
    rw [boxSum_cons, boxSum_cons]
    refine sum_congr rfl fun k _ => ih hf _ _ fun m hm => ?_
    rw [Coord.set_apply, Coord.set_apply]
    split_ifs with hml
    · rfl
    · exact h m ⟨hm.1, by simp [hml, hm.2]⟩

lemma boxSum_append (ls ms : List Nat) (f : Tensor ℝ) (c : Coord) :
    boxSum ext (ls ++ ms) f c = boxSum ext ls (boxSum ext ms f) c := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih => simp only [List.cons_append, boxSum_cons, ih]

lemma Coord.set_comm (c : Coord) {l m : Nat} (h : l ≠ m) (k j : Nat) : (c.set l k).set m j = (c.set m j).set l k := by
  funext x
  simp only [Coord.set_apply]
  split_ifs <;> simp_all

lemma boxSum_perm {ls ms : List Nat} (h : ls.Perm ms) (f : Tensor ℝ) (c : Coord) :
    boxSum ext ls f c = boxSum ext ms f c := by
  induction h generalizing c with
  | nil => rfl
  | cons l _ ih => simp only [boxSum_cons, ih]
  | swap l m ls =>
    simp only [boxSum_cons]
    by_cases hlm : l = m
    · subst hlm
      simp only [Coord.set_set]
    · rw [sum_comm]
      refine sum_congr rfl fun j _ => sum_congr rfl fun k _ => ?_
      rw [Coord.set_comm c hlm]
  | trans _ _ ih1 ih2 => rw [ih1, ih2]

lemma boxSum_mul_left (ls : List Nat) {g : Tensor ℝ} {P : Nat → Prop} (hg : Reads g P) (hls : ∀ l ∈ ls, ¬ P l)
    (h : Tensor ℝ) (c : Coord) : g c * boxSum ext ls h c = boxSum ext ls (fun c' => g c' * h c') c := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih =>
    rw [boxSum_cons, boxSum_cons, mul_sum]
    refine sum_congr rfl fun k _ => ?_
    rw [← ih (fun m hm => hls m (List.mem_cons_of_mem _ hm))]
    congr 1
    refine hg _ _ fun m hm => ?_
    refine (Coord.set_ne _ _ ?_).symm
    rintro rfl
    exact hls m (List.mem_cons_self ..) hm

lemma boxSum_mul_right (ls : List Nat) {g : Tensor ℝ} {P : Nat → Prop} (hg : Reads g P) (hls : ∀ l ∈ ls, ¬ P l)
    (h : Tensor ℝ) (c : Coord) : boxSum ext ls h c * g c = boxSum ext ls (fun c' => h c' * g c') c := by
  rw [mul_comm, boxSum_mul_left ext ls hg hls]
  simp only [mul_comm]

lemma boxSum_add (ls : List Nat) (f g : Tensor ℝ) (c : Coord) :
    boxSum ext ls (fun c' => f c' + g c') c = boxSum ext ls f c + boxSum ext ls g c := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih => simp only [boxSum_cons, ih, sum_add_distrib]

lemma boxSum_zero (ls : List Nat) (c : Coord) : boxSum ext ls (fun _ => (0 : ℝ)) c = 0 := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih => simp only [boxSum_cons, ih, sum_const_zero]

lemma boxSum_list_sum {β : Type} (ls : List Nat) (L : List β) (F : β → Tensor ℝ) (c : Coord) :
    boxSum ext ls (fun c' => (L.map fun x => F x c').sum) c = (L.map fun x => boxSum ext ls (F x) c).sum := by
  induction L with
  | nil => exact boxSum_zero ext ls c
  | cons x L ih => simp only [List.map_cons, List.sum_cons, boxSum_add, ih]

lemma boxSum_list_sum' {β : Type} (ls : List Nat) (L : List β) (F : β → Tensor ℝ) :
    boxSum ext ls (fun c' => (L.map fun x => F x c').sum) = fun c => (L.map fun x => boxSum ext ls (F x) c).sum :=
  funext (boxSum_list_sum ext ls L F)

lemma boxSum_div (ls : List Nat) (f : Tensor ℝ) (a : ℝ) (c : Coord) :
    boxSum ext ls (fun c' => f c' / a) c = boxSum ext ls f c / a := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih => simp only [boxSum_cons, ih, sum_div]

lemma boxSum_hasDerivAt (ls : List Nat) (F : ℝ → Tensor ℝ) (G : Tensor ℝ) (c : Coord)
    (h : ∀ c' : Coord, (∀ l, l ∉ ls → c' l = c l) → (∀ l ∈ ls, c' l < ext l) →
      HasDerivAt (fun s => F s c') (G c') 0) :
    HasDerivAt (fun s => boxSum ext ls (F s) c) (boxSum ext ls G c) 0 := by
  induction ls generalizing c with
  | nil => exact h c (fun _ _ => rfl) (by simp)
  | cons l ls ih =>
    simp only [boxSum_cons]
    refine HasDerivAt.fun_sum fun k hk => ih _ fun c' h1 h2 => h c' (fun m hm => ?_) fun m hm => ?_
    · simp only [List.mem_cons, not_or] at hm
      rw [h1 m hm.2, Coord.set_ne _ _ hm.1]
    · rcases List.mem_cons.1 hm with rfl | hm
      · by_cases hm' : m ∈ ls
        · exact h2 m hm'
        · rw [h1 m hm', Coord.set_same]
          exact mem_range.1 hk
      · exact h2 m hm

/-- The pairing of two tensors over the box of the labels `ls`. -/
noncomputable def pair (ls : List Nat) (a b : Tensor ℝ) : ℝ := boxSum ext ls (fun c => a c * b c) fun _ => 0

lemma pair_add_left (ls : List Nat) (a b e : Tensor ℝ) :
    pair ext ls (fun c => a c + b c) e = pair ext ls a e + pair ext ls b e := by
  simp only [pair, add_mul, boxSum_add]

lemma pair_zero_left (ls : List Nat) (e : Tensor ℝ) : pair ext ls (fun _ => 0) e = 0 := by
  simp only [pair, zero_mul, boxSum_zero]

lemma pair_zero_right (ls : List Nat) (e : Tensor ℝ) : pair ext ls e (fun _ => 0) = 0 := by
  simp only [pair, mul_zero, boxSum_zero]

lemma nodup_eraseDups (l : List Nat) : l.eraseDups.Nodup := by
  induction h : l.length using Nat.strong_induction_on generalizing l with
  | _ k ih =>
    cases l with
    | nil => simp
    | cons a as =>
      rw [List.eraseDups_cons, List.nodup_cons]
      refine ⟨fun hm => by simp [List.mem_eraseDups] at hm, ih _ ?_ _ rfl⟩
      have := List.length_filter_le (fun b => !b == a) as
      simp only [List.length_cons] at h
      omega

/-- `la` and the rest of `all` (both without repeats, `la` inside `all`) are a reordering of `all`. -/
lemma perm_split {la all : List Nat} (h1 : la.Nodup) (h2 : all.Nodup) (hsub : ∀ l ∈ la, l ∈ all) :
    (la ++ all.filter fun l => !la.contains l).Perm all := by
  refine (List.perm_ext_iff_of_nodup ?_ h2).2 fun l => ?_
  · refine List.nodup_append.2 ⟨h1, h2.sublist List.filter_sublist, fun a ha b hb => ?_⟩
    rintro rfl
    simp [ha] at hb
  · by_cases hl : l ∈ la
    · simp [hl, hsub l hl]
    · simp [hl]

/-- `Σ_ls a · Σ_ms b`, with `a` free of `ms` and `ms` apart from `ls`, is a sum over `ls ++ ms`. -/
lemma boxSum_mul_boxSum {ls ms : List Nat} {a : Tensor ℝ} (ha : Reads a (· ∈ ls)) (hd : ∀ l ∈ ms, l ∉ ls)
    (b : Tensor ℝ) (c : Coord) :
    boxSum ext ls (fun c' => a c' * boxSum ext ms b c') c = boxSum ext (ls ++ ms) (fun c' => a c' * b c') c := by
  rw [boxSum_append]
  exact boxSum_congr ext ls c fun c' _ _ => boxSum_mul_left ext ms ha hd b c'

/-- The adjoint of a box sum: `⟪a, Σ_ms b e⟫` over `ls` is `⟪Σ_rest a e, b⟫` over `lb`, when `lb ++ rest`
    reorders `ls ++ ms`. -/
lemma pair_boxSum {ls ms lb rest : List Nat} {a b : Tensor ℝ} (e : Tensor ℝ) (ha : Reads a (· ∈ ls))
    (hb : Reads b (· ∈ lb)) (hd : ∀ l ∈ ms, l ∉ ls) (hr : ∀ l ∈ rest, l ∉ lb)
    (hp : (lb ++ rest).Perm (ls ++ ms)) :
    pair ext ls a (boxSum ext ms fun c => b c * e c) = pair ext lb (boxSum ext rest fun c => a c * e c) b := by
  unfold pair
  rw [boxSum_mul_boxSum ext ha hd, ← boxSum_perm ext hp, boxSum_append]
  refine boxSum_congr ext lb _ fun c' _ _ => ?_
  rw [boxSum_mul_right ext rest hb hr]
  exact boxSum_congr ext rest _ fun _ _ _ => by ring

lemma pair_list_sum {β : Type} (ls : List Nat) (a : Tensor ℝ) (L : List β) (F : β → Tensor ℝ) :
    pair ext ls a (fun c => (L.map (F · c)).sum) = (L.map fun x => pair ext ls a (F x)).sum := by
  unfold pair
  simp only [← List.sum_map_mul_left]
  exact boxSum_list_sum ext ls L (fun x c => a c * F x c) _

lemma pair_div_right (ls : List Nat) (a b : Tensor ℝ) (k : ℝ) :
    pair ext ls a (fun c => b c / k) = pair ext ls a b / k := by
  simp only [pair, mul_div_assoc', boxSum_div]

lemma pair_div_left (ls : List Nat) (a b : Tensor ℝ) (k : ℝ) :
    pair ext ls (fun c => a c / k) b = pair ext ls a b / k := by
  simp only [pair, div_mul_eq_mul_div, boxSum_div]

/-- Over the box of `ls`, the indicator of one in-box point sums to its weight. -/
lemma boxSum_indicator {ls : List Nat} (hnd : ls.Nodup) {c' : Coord} (hc : ∀ l ∈ ls, c' l < ext l) (a : ℝ)
    (c0 : Coord) : boxSum ext ls (fun c => if ls.map c = ls.map c' then a else 0) c0 = a := by
  induction ls generalizing c0 with
  | nil => simp
  | cons l ls ih =>
    rw [List.nodup_cons] at hnd
    rw [boxSum_cons, sum_congr rfl (g := fun k => if k = c' l then a else 0) fun k _ => ?_]
    · simp [hc l (List.mem_cons_self ..)]
    · rw [boxSum_congr ext ls _ (g := fun c => if k = c' l then (if ls.map c = ls.map c' then a else 0) else 0)
        fun c h1 _ => by simp [h1 l hnd.1, ite_and]]
      split_ifs
      · exact ih hnd.2 (fun m hm => hc m (List.mem_cons_of_mem _ hm)) _
      · exact boxSum_zero ext ls _

/-! ### The scalar catalogue -/

/-- Where `f` is differentiable at `xs` (and `Fn.partial` is its derivative). -/
def Fn.Smooth : Fn → List ℝ → Prop
  | .relu, [a] => a ≠ 0
  | .max, [a, b] | .min, [a, b] => a ≠ b
  | .sqrt, [a] | .rsqrt, [a] => 0 < a
  | .div, [_, b] => b ≠ 0
  | _, _ => True

lemma hasDerivAt_max_left {u v : ℝ → ℝ} {u' : ℝ} (hu : HasDerivAt u u' 0) (hv : ContinuousAt v 0)
    (h : v 0 < u 0) : HasDerivAt (fun s => max (u s) (v s)) u' 0 :=
  hu.congr_of_eventuallyEq <| ((hu.continuousAt.sub hv).eventually (lt_mem_nhds (sub_pos.2 h))).mono
    fun _ hs => max_eq_left (sub_pos.1 hs).le

lemma hasDerivAt_min_left {u v : ℝ → ℝ} {u' : ℝ} (hu : HasDerivAt u u' 0) (hv : ContinuousAt v 0)
    (h : u 0 < v 0) : HasDerivAt (fun s => min (u s) (v s)) u' 0 :=
  hu.congr_of_eventuallyEq <| ((hv.sub hu.continuousAt).eventually (lt_mem_nhds (sub_pos.2 h))).mono
    fun _ hs => min_eq_left (sub_pos.1 hs).le

/-- The chain rule through `f`: along operand curves `F a`, `f`'s value moves by its partials times their
    derivatives. -/
lemma Fn.hasDerivAt (f : Fn) (args : List Nat) (F : Nat → ℝ → ℝ) (F' : Nat → ℝ)
    (hF : ∀ a ∈ args, HasDerivAt (F a) (F' a) 0) (har : f.arity = args.length)
    (hs : f.Smooth (args.map (F · 0))) :
    HasDerivAt (fun s => f.apply (args.map (F · s)))
      ((args.zipIdx.map fun (a, k) => f.partial k (args.map (F · 0)) * F' a).sum) 0 := by
  match args, har, hF, hs with
  | [a], har, hF, hs =>
    have ha := hF a (by simp)
    cases f <;> simp [Fn.arity] at har <;>
      simp only [Fn.apply, Fn.partial, Fn.Smooth, List.map, List.zipIdx, List.sum_cons,
        List.sum_nil, add_zero] at hs ⊢
    case neg =>
      convert ha.neg using 1
      simp
    case sq =>
      convert ha.mul ha using 1
      simp
      ring
    case sqrt =>
      convert (Real.hasDerivAt_sqrt hs.ne').comp 0 ha using 1
      rfl
    case rsqrt =>
      have hq := Real.sqrt_pos.2 hs
      convert ((Real.hasDerivAt_sqrt hs.ne').comp 0 ha).inv hq.ne' using 1
      · funext s
        simp
      · simp only [sqrt_real, ofNat_real, Function.comp_apply, Nat.cast_ofNat]
        rw [Real.sq_sqrt hs.le]
        field_simp
    case exp => exact (Real.hasDerivAt_exp _).comp 0 ha
    case identity => simpa using ha
    case relu =>
      rcases hs.lt_or_gt with h | h
      · have := hasDerivAt_max_left (hasDerivAt_const (0 : ℝ) (0 : ℝ)) ha.continuousAt h
        simp only [relu_real, reluVjp_real, not_lt.2 h.le, ↓reduceIte, zero_mul]
        simpa [max_comm] using this
      · simpa [reluVjp_real, h] using hasDerivAt_max_left ha continuousAt_const h
    case tanh =>
      convert (hasDerivAt_tanh' _).comp 0 ha using 1
      · rfl
      · rw [tanhVjp_real]
        ring
    case sigmoid =>
      convert (Real.hasDerivAt_sigmoid _).comp 0 ha using 1
      · funext s
        simp [sigmoid_real]
      · rw [sigmoidVjp_real]
        ring
    case silu =>
      convert ha.mul ((Real.hasDerivAt_sigmoid _).comp 0 ha) using 1
      · funext s
        simp [silu_real]
      · simp [siluVjp_real]
        ring
  | [a, b], har, hF, hs =>
    have ha := hF a (by simp)
    have hb := hF b (by simp)
    cases f <;> simp [Fn.arity] at har <;>
      simp only [Fn.apply, Fn.partial, Fn.Smooth, List.map, List.zipIdx, List.sum_cons,
        List.sum_nil, add_zero] at hs ⊢
    case add =>
      convert ha.add hb using 1
      simp
    case sub =>
      convert ha.sub hb using 1
      simp [sub_eq_add_neg]
    case mul =>
      convert ha.mul hb using 1
      simp
      ring
    case div =>
      convert ha.div hb hs using 1
      simp
      field_simp
      ring
    case max =>
      rcases hs.lt_or_gt with h | h
      · simpa [h, not_lt.2 h.le, max_comm] using hasDerivAt_max_left hb ha.continuousAt h
      · simpa [h, not_lt.2 h.le] using hasDerivAt_max_left ha hb.continuousAt h
    case min =>
      rcases hs.lt_or_gt with h | h
      · simpa [h, not_lt.2 h.le] using hasDerivAt_min_left ha hb.continuousAt h
      · simpa [h, not_lt.2 h.le, min_comm] using hasDerivAt_min_left hb ha.continuousAt h
  | [], har, _, _ => cases f <;> simp [Fn.arity] at har
  | _ :: _ :: _ :: _, har, _, _ => cases f <;> simp [Fn.arity] at har

/-! ### Node-order folds -/

/-- The array a node-order fold pushes `F`'s values into (as `Valued.values` pushes `step`'s), read by index. -/
def build {β : Type} (d : β) (F : (Nat → β) → Nat → β) (N : Nat) (n : Nat) : β :=
  ((List.range N).foldl (fun vs n => vs.push (F (vs.getD · d) n)) #[]).getD n d

private def pre {β : Type} (d : β) (F : (Nat → β) → Nat → β) (m : Nat) : Array β :=
  (List.range m).foldl (fun vs n => vs.push (F (vs.getD · d) n)) #[]

private lemma pre_succ {β : Type} (d : β) (F : (Nat → β) → Nat → β) (m : Nat) :
    pre d F (m + 1) = (pre d F m).push (F ((pre d F m).getD · d) m) := by
  simp only [pre, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil]

private lemma pre_size {β : Type} (d : β) (F : (Nat → β) → Nat → β) (m : Nat) : (pre d F m).size = m := by
  induction m with
  | zero => rfl
  | succ m ih => rw [pre_succ, Array.size_push, ih]

private lemma pre_stable {β : Type} (d : β) (F : (Nat → β) → Nat → β) {k m : Nat} (hk : k < m) (m' : Nat) :
    (pre d F (m + m')).getD k d = (pre d F m).getD k d := by
  induction m' with
  | zero => rfl
  | succ m' ih =>
    rw [← Nat.add_assoc, pre_succ, ← ih]
    simp [Array.getElem?_push, pre_size, show k ≠ m + m' by omega]

/-- A node-order fold is the fixpoint of its step, when each step reads only earlier nodes. -/
lemma build_eq {β : Type} (d : β) (F : (Nat → β) → Nat → β) (N : Nat)
    (hF : ∀ n < N, ∀ f g : Nat → β, (∀ a < n, f a = g a) → F f n = F g n) {n : Nat} (hn : n < N) :
    build d F N n = F (build d F N) n := by
  obtain ⟨m', rfl⟩ := Nat.exists_eq_add_of_lt hn
  show (pre d F (n + m' + 1)).getD n d = F (fun x => (pre d F (n + m' + 1)).getD x d) n
  rw [Nat.add_right_comm, pre_stable d F (Nat.lt_succ_self n), pre_succ]
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_push, pre_size, ite_true, Option.getD_some]
  refine hF n (by omega) _ _ fun a ha => ?_
  have := pre_stable d F ha (m' + 1)
  rw [← Nat.add_assoc, Nat.add_right_comm] at this
  simpa using this.symm

lemma prodList_eq (l : List ℝ) : prodList l = l.prod := by
  suffices ∀ a : ℝ, l.foldl (· * ·) a = a * l.prod from (this 1).trans (one_mul _)
  induction l with
  | nil => simp
  | cons x l ih =>
    intro a
    rw [List.foldl_cons, ih, List.prod_cons, mul_assoc]

/-- The product rule over a list (operands may repeat). -/
lemma hasDerivAt_prodList (as : List Nat) (F : Nat → ℝ → ℝ) (F' : Nat → ℝ)
    (hF : ∀ a ∈ as, HasDerivAt (F a) (F' a) 0) :
    HasDerivAt (fun s => prodList (as.map (F · s)))
      ((leaveOut as).map fun (a, os) => F' a * prodList (os.map (F · 0))).sum 0 := by
  simp only [prodList_eq]
  induction as with
  | nil => simpa [leaveOut] using hasDerivAt_const (0 : ℝ) (1 : ℝ)
  | cons a as ih =>
    have h := (hF a (List.mem_cons_self ..)).mul (ih fun b hb => hF b (List.mem_cons_of_mem _ hb))
    simp only [List.map_cons, List.prod_cons, leaveOut, List.sum_cons, List.map_map]
    convert h using 1
    rw [← List.sum_map_mul_left]
    congr 2
    refine List.map_congr_left fun x _ => ?_
    simp only [Function.comp_apply, List.map_cons, List.prod_cons]
    ring

/-- An invariant carried down a reverse node-order fold. -/
lemma foldr_range_inv {β : Type} (P : Nat → β → Prop) (G : Nat → β → β) (init : β) (N : Nat)
    (h0 : P N init)
    (hs : ∀ n < N, ∀ cs, P (n + 1) cs → P n (G n cs)) : P 0 ((List.range N).foldr G init) := by
  have key : ∀ k ≤ N, P (N - k) ((List.range' (N - k) k).foldr G init) := by
    intro k
    induction k with
    | zero => exact fun _ => by simpa using h0
    | succ k ih =>
      intro hk
      have e : List.range' (N - (k + 1)) (k + 1) = (N - (k + 1)) :: List.range' (N - k) k := by
        rw [List.range'_succ, show N - (k + 1) + 1 = N - k by omega]
      rw [e, List.foldr_cons]
      refine hs _ (by omega) _ ?_
      rw [show N - (k + 1) + 1 = N - k by omega]
      exact ih (by omega)
  simpa [List.range_eq_range'] using key N le_rfl

lemma Coord.put_not_mem (c : Coord) {ls xs : List Nat} {l : Nat} (hl : l ∉ ls) : c.put ls xs l = c l := by
  induction ls generalizing c xs with
  | nil => rfl
  | cons y ls ih =>
    cases xs with
    | nil => rfl
    | cons x xs =>
      simp only [List.mem_cons, not_or] at hl
      rw [Coord.put, ih _ hl.2, Coord.set_ne _ _ hl.1]

lemma Coord.put_map (c0 c : Coord) {ls : List Nat} (hnd : ls.Nodup) {l : Nat} (hl : l ∈ ls) :
    c0.put ls (ls.map c) l = c l := by
  induction ls generalizing c0 with
  | nil => simp at hl
  | cons y ls ih =>
    rw [List.nodup_cons] at hnd
    rw [List.map_cons, Coord.put]
    by_cases hls : l ∈ ls
    · exact ih _ hnd.2 hls
    · rw [Coord.put_not_mem _ hls, (List.mem_cons.1 hl).resolve_right hls, Coord.set_same]

namespace Valued

variable (t : Valued)

lemma refs_of_operands {nd : Node} {a : Nat} (h : a ∈ nd.operands) : a ∈ nd.refs := by
  cases nd <;> simp_all [Node.refs, Node.operands]

/-- What `evaluable` gives at a node. -/
lemma evaluable_node (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) :
    t.nodeOk n ∧ (∀ a ∈ (t.nd n).operands, a < n) ∧ (t.labelsOf n).Nodup := by
  simp only [evaluable, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq, beq_iff_eq] at ht
  have h := ht.2 n hn
  exact ⟨h.1.1.1, fun a ha => h.1.1.2 a (refs_of_operands ha), h.1.2⟩

/-- Each op input is read by one node. -/
def InputsOnce : Prop :=
  ∀ m < t.term.nodes.size, ∀ n < t.term.nodes.size, ∀ i ls ls',
    t.nd m = .input i ls → t.nd n = .input i ls' → m = n

lemma evaluable_inputsOnce (ht : t.evaluable) : t.InputsOnce := by
  intro m hm n hn i ls ls' h1 h2
  simp only [evaluable, Bool.and_eq_true, List.all_eq_true, List.mem_range, decide_eq_true_eq, beq_iff_eq] at ht
  simpa [h1, h2] using (ht.2 m hm).2 n hn

lemma evaluable_root (ht : t.evaluable) : t.term.root < t.term.nodes.size := by
  simp only [evaluable, Bool.and_eq_true, beq_iff_eq] at ht
  omega

lemma step_congr (env : Env ℝ) (n : Nat) {f g : Nat → Tensor ℝ} (h : ∀ a ∈ (t.nd n).operands, f a = g a) :
    t.step env f n = t.step env g n := by
  unfold step
  split <;> simp_all [Node.operands]
  all_goals
    have hm : ∀ c, List.map (fun x => f x c) _ = List.map (fun x => g x c) _ :=
      fun c => List.map_congr_left fun a ha => by rw [h a ha]
    simp only [hm]

/-! ### Values, held values and tangents -/

noncomputable def v (env : Env ℝ) (n : Nat) : Tensor ℝ := (t.values env).getD n fun _ => 0

lemma v_fix (ht : t.evaluable) (env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) :
    t.v env n = t.step env (t.v env) n :=
  build_eq _ _ _ (fun m hm _ _ h => t.step_congr env m fun a ha => h a ((t.evaluable_node ht hm).2.1 a ha)) hn

lemma mem_summed {ls args : List Nat} {l : Nat} :
    l ∈ t.summed ls args ↔ (∃ a ∈ args, l ∈ t.labelsOf a) ∧ l ∉ ls := by
  simp [summed, List.mem_eraseDups, List.mem_flatMap]

lemma mem_leaveOut {β : Type} {l : List β} {a : β} {os : List β} (h : (a, os) ∈ leaveOut l) :
    a ∈ l ∧ ∀ b ∈ os, b ∈ l := by
  induction l generalizing a os with
  | nil => simp [leaveOut] at h
  | cons x l ih =>
    simp only [leaveOut, List.mem_cons, Prod.mk.injEq, List.mem_map, Prod.exists] at h
    rcases h with ⟨rfl, rfl⟩ | ⟨b, bs, hb, rfl, rfl⟩
    · exact ⟨List.mem_cons_self .., fun b hb => List.mem_cons_of_mem _ hb⟩
    · obtain ⟨h1, h2⟩ := ih hb
      refine ⟨List.mem_cons_of_mem _ h1, fun c hc => ?_⟩
      rcases List.mem_cons.1 hc with rfl | hc
      · exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem _ (h2 c hc)

end Valued

/-- A perturbation of an op's inputs and supplied leaves. -/
structure Dir where
  input : Nat → List Nat → ℝ
  leaf : Nat → List Nat → ℝ

/-- `env` moved by `s` along `d`. -/
def Env.shift (env : Env ℝ) (d : Dir) (s : ℝ) : Env ℝ :=
  { env with input := fun i xs => env.input i xs + s * d.input i xs
             leaf := fun n xs => env.leaf n xs + s * d.leaf n xs }

@[simp] lemma Env.shift_ext (env : Env ℝ) (d : Dir) (s : ℝ) : (env.shift d s).ext = env.ext := rfl

lemma hasDerivAt_shift (a b : ℝ) : HasDerivAt (fun s : ℝ => a + s * b) b 0 := by
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const b).const_add a

@[simp] lemma Env.shift_zero (env : Env ℝ) (d : Dir) : env.shift d 0 = env := by
  cases env
  simp [Env.shift]

namespace Valued

variable (t : Valued)

/-- `step`, with each `stop` node held at its value under `env0`. -/
noncomputable def stepHeld (env0 env : Env ℝ) (f : Nat → Tensor ℝ) (n : Nat) : Tensor ℝ :=
  match t.nd n with
  | .stop _ a => t.v env0 a
  | _ => t.step env f n

/-- Every node's value under `env`, `stop` nodes held at their value under `env0` (torch's `detach`). -/
noncomputable def held (env0 env : Env ℝ) : Nat → Tensor ℝ :=
  build (fun _ => 0) (t.stepHeld env0 env) t.term.nodes.size

noncomputable def evalHeld (env0 env : Env ℝ) : Tensor ℝ := t.held env0 env t.term.root

lemma held_fix (ht : t.evaluable) (env0 env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) :
    t.held env0 env n = t.stepHeld env0 env (t.held env0 env) n := by
  refine build_eq _ _ _ (fun m hm f g h => ?_) hn
  unfold stepHeld
  split
  · rfl
  · exact t.step_congr env m fun a ha => h a ((t.evaluable_node ht hm).2.1 a ha)

/-- Holding the stops changes nothing where each stop's operand has the same value under `env0` and `env`. -/
lemma held_eq (ht : t.evaluable) (env0 env : Env ℝ)
    (h0 : ∀ m < t.term.nodes.size, ∀ ls a, t.nd m = .stop ls a → t.v env0 a = t.v env a) {n : Nat}
    (hn : n < t.term.nodes.size) : t.held env0 env n = t.v env n := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    have hops := (t.evaluable_node ht hn).2.1
    rw [t.held_fix ht env0 env hn, t.v_fix ht env hn]
    unfold stepHeld
    split
    · next ls a h => simp [step, h, h0 n hn ls a h]
    · exact t.step_congr env n fun a ha => ih a (hops a ha) ((hops a ha).trans hn)

lemma held_self (ht : t.evaluable) (env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) :
    t.held env env n = t.v env n :=
  t.held_eq ht env env (fun _ _ _ _ _ => rfl) hn

/-- No `stop` node. -/
def StopFree : Prop := ∀ n < t.term.nodes.size, ∀ ls a, t.nd n ≠ .stop ls a

lemma evalHeld_eq_eval (ht : t.evaluable) (hst : t.StopFree) (env0 env : Env ℝ) :
    t.evalHeld env0 env = t.eval env :=
  t.held_eq ht env0 env (fun m hm ls a h => absurd h (hst m hm ls a)) (t.evaluable_root ht)

lemma evalHeld_self (ht : t.evaluable) (env : Env ℝ) : t.evalHeld env env = t.eval env :=
  t.held_self ht env (t.evaluable_root ht)

/-- Node `n`'s tangent along `d`: forward mode, linear in its operands' tangents. -/
noncomputable def tstep (env : Env ℝ) (d : Dir) (T : Nat → Tensor ℝ) (n : Nat) : Tensor ℝ :=
  match t.nd n with
  | .input i ls => fun c => d.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit _ => fun _ => 0
    | _ => fun c => d.leaf n (ls.map c)
  | .ein ls args => boxSum env.ext (t.summed ls args) fun c =>
    ((leaveOut args).map fun (a, os) => T a c * prodList (os.map (t.v env · c))).sum
  | .co _ fn args => match Fn.ofName fn with
    | some f => fun c => (args.zipIdx.map fun (a, k) => f.partial k (args.map (t.v env · c)) * T a c).sum
    | none => fun _ => 0
  | .red _ over a _ => match t.val n with
    | .how .sum => boxSum env.ext over (T a)
    | .how .mean => fun c => boxSum env.ext over (T a) c / Scalar.ofNat (count env.ext over)
    | _ => fun _ => 0
  | _ => fun _ => 0

noncomputable def tangent (env : Env ℝ) (d : Dir) : Nat → Tensor ℝ :=
  build (fun _ => 0) (t.tstep env d) t.term.nodes.size

lemma tangent_fix (ht : t.evaluable) (env : Env ℝ) (d : Dir) {n : Nat} (hn : n < t.term.nodes.size) :
    t.tangent env d n = t.tstep env d (t.tangent env d) n := by
  refine build_eq _ _ _ (fun m hm f g h => ?_) hn
  have hops := (t.evaluable_node ht hm).2.1
  unfold tstep
  split <;> simp_all [Node.operands]
  · congr 1
    funext c
    congr 1
    refine List.map_congr_left fun x hx => ?_
    rw [h x.1 (hops _ (mem_leaveOut hx).1)]
  · split
    · funext c
      congr 1
      refine List.map_congr_left fun x hx => ?_
      rw [h x.1 (hops _ (List.fst_mem_of_mem_zipIdx hx))]
    · rfl

lemma co_ok {n : Nat} {ls : List Nat} {fn : String} {args : List Nat} (hok : t.nodeOk n)
    (h : t.nd n = .co ls fn args) :
    ∃ f, Fn.ofName fn = some f ∧ f.arity = args.length ∧ ∀ a ∈ args, ∀ l ∈ t.labelsOf a, l ∈ ls := by
  simp only [nodeOk, h, Bool.and_eq_true, List.all_eq_true, List.contains_iff_mem] at hok
  obtain ⟨f, hf, har⟩ := (Option.any_eq_true _ _).1 hok.1
  exact ⟨f, hf, by simpa using har, hok.2⟩

lemma stop_ok {n : Nat} {ls : List Nat} {a : Nat} (hok : t.nodeOk n) (h : t.nd n = .stop ls a) :
    ∀ l ∈ t.labelsOf a, l ∈ ls := by
  simpa [nodeOk, h] using hok

lemma red_ok {n : Nat} {ls over : List Nat} {a : Nat} {b : Bool} (hok : t.nodeOk n)
    (h : t.nd n = .red ls over a b) :
    ∃ w, t.val n = .how w ∧ (ls ++ over).Nodup ∧ ∀ l, l ∈ t.labelsOf a ↔ l ∈ ls ∨ l ∈ over := by
  cases hv : t.val n <;> simp [nodeOk, h, hv] at hok
  exact ⟨_, rfl, hok.1.1.2, fun l => ⟨hok.1.2 l, fun hl => hl.elim (hok.2.1 l) (hok.2.2 l)⟩⟩

lemma v_reads (ht : t.evaluable) (env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) :
    Reads (t.v env n) (· ∈ t.labelsOf n) := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    obtain ⟨hok, hops, -⟩ := t.evaluable_node ht hn
    have ih' : ∀ a ∈ (t.nd n).operands, Reads (t.v env a) (· ∈ t.labelsOf a) :=
      fun a ha => ih a (hops a ha) ((hops a ha).trans hn)
    rw [t.v_fix ht env hn, show t.labelsOf n = (t.nd n).labels from rfl]
    unfold step
    cases h : t.nd n <;> simp only [h, Node.labels, Node.operands] at ih' ⊢
    all_goals first | exact Reads.const _ _ | exact Reads.ofMap _ _ | skip
    case leaf ls => split <;> first | exact Reads.const _ _ | exact Reads.ofMap _ _
    case stop ls a => exact (ih' a (by simp)).mono fun l hl => t.stop_ok hok h l hl
    case ein ls args =>
      refine (boxSum_reads _ _ (reads_prodList (P := fun l => l ∈ ls ∨ l ∈ t.summed ls args)
        fun a ha => (ih' a ha).mono fun l hl => ?_)).mono fun l hl => hl.1.resolve_right hl.2
      by_cases hls : l ∈ ls
      · exact Or.inl hls
      · exact Or.inr (t.mem_summed.2 ⟨⟨a, ha, hl⟩, hls⟩)
    case co ls fn args =>
      obtain ⟨f, hf, -, hla⟩ := t.co_ok hok h
      rw [hf]
      exact Reads.list args f.apply fun a ha => (ih' a ha).mono fun l hl => hla a ha l hl
    case red ls over a b =>
      obtain ⟨w, hv, -, hla⟩ := t.red_ok hok h
      have hr := (boxSum_reads env.ext over (ih' a (by simp))).mono fun l hl =>
        ((hla l).1 hl.1).resolve_right hl.2
      rw [hv]
      cases w
      · exact hr
      · exact Reads.comp (· / ·) hr (Reads.const _ _)


lemma tangent_reads (ht : t.evaluable) (env : Env ℝ) (d : Dir) {n : Nat} (hn : n < t.term.nodes.size) :
    Reads (t.tangent env d n) (· ∈ t.labelsOf n) := by
  induction n using Nat.strong_induction_on with
  | _ n ih =>
    obtain ⟨hok, hops, -⟩ := t.evaluable_node ht hn
    have ih' : ∀ a ∈ (t.nd n).operands, Reads (t.tangent env d a) (· ∈ t.labelsOf a) :=
      fun a ha => ih a (hops a ha) ((hops a ha).trans hn)
    have hv : ∀ a ∈ (t.nd n).operands, Reads (t.v env a) (· ∈ t.labelsOf a) :=
      fun a ha => t.v_reads ht env ((hops a ha).trans hn)
    rw [t.tangent_fix ht env d hn, show t.labelsOf n = (t.nd n).labels from rfl]
    unfold tstep
    cases h : t.nd n <;> simp only [h, Node.labels, Node.operands] at ih' hv ⊢
    all_goals first | exact Reads.const _ _ | exact Reads.ofMap _ _ | skip
    case leaf ls => split <;> first | exact Reads.const _ _ | exact Reads.ofMap _ _
    case ein ls args =>
      have hP : ∀ a ∈ args, ∀ l ∈ t.labelsOf a, l ∈ ls ∨ l ∈ t.summed ls args := fun a ha l hl => by
        by_cases hls : l ∈ ls
        · exact Or.inl hls
        · exact Or.inr (t.mem_summed.2 ⟨⟨a, ha, hl⟩, hls⟩)
      refine (boxSum_reads _ _ (Reads.list (leaveOut args) List.sum
        (P := fun l => l ∈ ls ∨ l ∈ t.summed ls args)
        (F := fun x c => t.tangent env d x.1 c * prodList (x.2.map (t.v env · c))) fun x hx => ?_)).mono
        fun l hl => hl.1.resolve_right hl.2
      obtain ⟨h1, h2⟩ := mem_leaveOut hx
      exact Reads.comp (· * ·) ((ih' _ h1).mono (hP _ h1))
        (reads_prodList fun b hb => (hv b (h2 b hb)).mono (hP b (h2 b hb)))
    case co ls fn args =>
      obtain ⟨f, hf, -, hla⟩ := t.co_ok hok h
      rw [hf]
      refine Reads.list args.zipIdx List.sum
        (F := fun x c => f.partial x.2 (args.map (t.v env · c)) * t.tangent env d x.1 c) fun x hx => ?_
      have ha := List.fst_mem_of_mem_zipIdx hx
      exact Reads.comp (· * ·) (Reads.list args (f.partial x.2) fun b hb => (hv b hb).mono (hla b hb))
        ((ih' _ ha).mono (hla _ ha))
    case red ls over a b =>
      obtain ⟨w, hw, -, hla⟩ := t.red_ok hok h
      have hr := (boxSum_reads env.ext over (ih' a (by simp))).mono fun l hl =>
        ((hla l).1 hl.1).resolve_right hl.2
      rw [hw]
      cases w
      · exact hr
      · exact Reads.comp (· / ·) hr (Reads.const _ _)


/-! ### Forward mode is the derivative -/

/-- Every `co` node, at every in-box coordinate of its labels, is differentiable at its operands' values. -/
def Smooth (env : Env ℝ) : Prop :=
  ∀ n < t.term.nodes.size, ∀ c : Coord, (∀ l ∈ t.labelsOf n, c l < env.ext l) →
    ∀ ls fn args f, t.nd n = .co ls fn args → Fn.ofName fn = some f → f.Smooth (args.map (t.v env · c))

lemma held_zero (ht : t.evaluable) (env : Env ℝ) (d : Dir) {a : Nat} (ha : a < t.term.nodes.size) :
    t.held env (env.shift d 0) a = t.v env a := by
  rw [Env.shift_zero, t.held_self ht env ha]

/-- Forward mode is the derivative: along `env.shift d`, each node's value (at an in-box coordinate) moves by its
    tangent. -/
theorem held_hasDerivAt (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env) (d : Dir) {n : Nat}
    (hn : n < t.term.nodes.size) (c : Coord) (hc : ∀ l ∈ t.labelsOf n, c l < env.ext l) :
    HasDerivAt (fun s => t.held env (env.shift d s) n c) (t.tangent env d n c) 0 := by
  induction n using Nat.strong_induction_on generalizing c with
  | _ n ih =>
    obtain ⟨hok, hops, -⟩ := t.evaluable_node ht hn
    have hlt : ∀ a ∈ (t.nd n).operands, a < t.term.nodes.size := fun a ha => (hops a ha).trans hn
    have ih' : ∀ a ∈ (t.nd n).operands, ∀ c : Coord, (∀ l ∈ t.labelsOf a, c l < env.ext l) →
        HasDerivAt (fun s => t.held env (env.shift d s) a c) (t.tangent env d a c) 0 :=
      fun a ha => ih a (hops a ha) (hlt a ha)
    have hz : ∀ a ∈ (t.nd n).operands, t.held env (env.shift d 0) a = t.v env a :=
      fun a ha => t.held_zero ht env d (hlt a ha)
    have hsm := hs n hn c hc
    simp only [t.held_fix ht _ _ hn, t.tangent_fix ht env d hn]
    rw [show t.labelsOf n = (t.nd n).labels from rfl] at hc
    unfold stepHeld step tstep
    cases h : t.nd n <;> simp only [h, Node.labels, Node.operands] at ih' hz hc hsm ⊢
    all_goals first | exact hasDerivAt_const _ _ | exact hasDerivAt_shift _ _ | skip
    case leaf ls =>
      cases t.val n
      all_goals first | exact hasDerivAt_const _ _ | exact hasDerivAt_shift _ _
    case ein ls args =>
      simp only [Env.shift_ext]
      refine boxSum_hasDerivAt _ _ _ _ _ fun c' h1 h2 => ?_
      refine (hasDerivAt_prodList args (fun a s => t.held env (env.shift d s) a c') (t.tangent env d · c')
        fun a ha => ih' a ha c' fun l hl => ?_).congr_deriv ?_
      · by_cases hS : l ∈ t.summed ls args
        · exact h2 l hS
        · rw [h1 l hS]
          refine hc l (by_contra fun hls => hS (t.mem_summed.2 ⟨⟨a, ha, hl⟩, hls⟩))
      · refine congrArg List.sum (List.map_congr_left fun x hx => ?_)
        exact congrArg (_ * ·) (congrArg prodList
          (List.map_congr_left fun b hb => by rw [hz b ((mem_leaveOut hx).2 b hb)]))
    case co ls fn args =>
      obtain ⟨f, hf, har, hla⟩ := t.co_ok hok h
      simp only [hf]
      have hm : args.map (fun a => t.held env (env.shift d 0) a c) = args.map (fun a => t.v env a c) :=
        List.map_congr_left fun a ha => by rw [hz a ha]
      have := f.hasDerivAt args (fun a s => t.held env (env.shift d s) a c) (t.tangent env d · c)
        (fun a ha => ih' a ha c fun l hl => hc l (hla a ha l hl)) har (hm ▸ hsm ls fn args f rfl hf)
      simpa only [hm] using this
    case red ls over a b =>
      obtain ⟨w, hw, hnd, hla⟩ := t.red_ok hok h
      simp only [hw, Env.shift_ext]
      have hb : HasDerivAt (fun s => boxSum env.ext over (t.held env (env.shift d s) a) c)
          (boxSum env.ext over (t.tangent env d a) c) 0 :=
        boxSum_hasDerivAt _ _ _ _ _ fun c' h1 h2 => ih' a (by simp) c' fun l hl => by
          by_cases ho : l ∈ over
          · exact h2 l ho
          · rw [h1 l ho]
            exact hc l (((hla l).1 hl).resolve_right ho)
      cases w
      · exact hb
      · exact hb.div_const _


/-! ### The reverse sweep is the adjoint of forward mode -/

lemma send_ops (env : Env ℝ) (n : Nat) (D : Tensor ℝ) :
    ∀ x ∈ t.send env (t.v env) n D, x.1 ∈ (t.nd n).operands := by
  intro x hx
  unfold send at hx
  cases h : t.nd n <;> simp only [h, Node.operands] at hx ⊢
  all_goals try exact absurd hx List.not_mem_nil
  case ein ls args =>
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    exact (mem_leaveOut (a := y.1) (os := y.2) hy).1
  case co ls fn args =>
    split at hx
    · obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
      exact List.fst_mem_of_mem_zipIdx hy
    · simp at hx
  case red ls over a b => split at hx <;> simp_all

lemma summed_nodup (ls args : List Nat) : (t.summed ls args).Nodup :=
  (nodup_eraseDups _).sublist List.filter_sublist

lemma ein_nodup (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) {ls args : List Nat}
    (h : t.nd n = .ein ls args) : (ls ++ t.summed ls args).Nodup := by
  have hnd := (t.evaluable_node ht hn).2.2
  simp only [labelsOf, h, Node.labels] at hnd
  exact List.nodup_append.2 ⟨hnd, t.summed_nodup ls args, fun a ha b hb => by
    rintro rfl
    exact (t.mem_summed.1 hb).2 ha⟩

lemma ein_sub {ls args : List Nat} {a : Nat} (ha : a ∈ args) : ∀ l ∈ t.labelsOf a, l ∈ ls ++ t.summed ls args :=
  fun l hl => by
    by_cases hls : l ∈ ls
    · exact List.mem_append_left _ hls
    · exact List.mem_append_right _ (t.mem_summed.2 ⟨⟨a, ha, hl⟩, hls⟩)

lemma send_reads (ht : t.evaluable) (env : Env ℝ) {n : Nat} (hn : n < t.term.nodes.size) {D : Tensor ℝ}
    (hD : Reads D (· ∈ t.labelsOf n)) : ∀ x ∈ t.send env (t.v env) n D, Reads x.2 (· ∈ t.labelsOf x.1) := by
  obtain ⟨hok, hops, -⟩ := t.evaluable_node ht hn
  have hv : ∀ a ∈ (t.nd n).operands, Reads (t.v env a) (· ∈ t.labelsOf a) :=
    fun a ha => t.v_reads ht env ((hops a ha).trans hn)
  intro x hx
  rw [show t.labelsOf n = (t.nd n).labels from rfl] at hD
  unfold send at hx
  cases h : t.nd n <;> simp only [h, Node.labels, Node.operands] at hx hv hD
  all_goals try exact absurd hx List.not_mem_nil
  case ein ls args =>
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    obtain ⟨h1, h2⟩ := mem_leaveOut (a := y.1) (os := y.2) hy
    refine (boxSum_reads _ _ (P := (· ∈ ls ++ t.summed ls args)) (Reads.comp (· * ·)
      (hD.mono fun l hl => List.mem_append_left _ hl)
      (reads_prodList fun b hb => (hv b (h2 b hb)).mono (t.ein_sub (h2 b hb))))).mono fun l hl => ?_
    by_contra hla
    exact hl.2 (List.mem_filter.2 ⟨hl.1, by simp [hla]⟩)
  case co ls fn args =>
    obtain ⟨f, hf, -, hla⟩ := t.co_ok hok h
    simp only [hf] at hx
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 hx
    refine (boxSum_reads _ _ (P := (· ∈ ls)) (Reads.comp (· * ·) hD
      (Reads.list args (f.partial y.2) fun b hb => (hv b hb).mono (hla b hb)))).mono fun l hl => ?_
    by_contra hla'
    exact hl.2 (List.mem_filter.2 ⟨hl.1, by simp [hla']⟩)
  case red ls over a b =>
    obtain ⟨w, hw, -, hla⟩ := t.red_ok hok h
    have hDa : Reads D (· ∈ t.labelsOf a) := hD.mono fun l hl => (hla l).2 (Or.inl hl)
    simp only [hw] at hx
    cases w <;> simp only [List.mem_singleton] at hx <;> subst hx
    · exact hDa
    · exact Reads.comp (· / ·) hDa (Reads.const _ _)


/-- A source node's share of the derivative: a cotangent `D` paired with the perturbation of its input or leaf. -/
noncomputable def srcPair (env : Env ℝ) (d : Dir) (n : Nat) (D : Tensor ℝ) : ℝ :=
  match t.nd n with
  | .input i ls => pair env.ext ls D fun c => d.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit _ => 0
    | _ => pair env.ext ls D fun c => d.leaf n (ls.map c)
  | _ => 0

/-- `send` is the adjoint of each node's tangent: a cotangent `D` paired with node `n`'s tangent is its source share
    plus what it sends, paired with the operands' tangents. -/
lemma adjoint (ht : t.evaluable) (env : Env ℝ) (d : Dir) {n : Nat} (hn : n < t.term.nodes.size) {D : Tensor ℝ}
    (hD : Reads D (· ∈ t.labelsOf n)) :
    pair env.ext (t.labelsOf n) D (t.tangent env d n) = t.srcPair env d n D +
      ((t.send env (t.v env) n D).map fun x => pair env.ext (t.labelsOf x.1) x.2 (t.tangent env d x.1)).sum := by
  obtain ⟨hok, hops, hnd⟩ := t.evaluable_node ht hn
  have hT : ∀ a ∈ (t.nd n).operands, Reads (t.tangent env d a) (· ∈ t.labelsOf a) :=
    fun a ha => t.tangent_reads ht env d ((hops a ha).trans hn)
  rw [t.tangent_fix ht env d hn, show t.labelsOf n = (t.nd n).labels from rfl]
  rw [show t.labelsOf n = (t.nd n).labels from rfl] at hD hnd
  have hla : ∀ a ∈ (t.nd n).operands, (t.labelsOf a).Nodup :=
    fun a ha => (t.evaluable_node ht ((hops a ha).trans hn)).2.2
  have hr : ∀ (la all : List Nat), ∀ l ∈ all.filter (fun l => !la.contains l), l ∉ la :=
    fun _ _ l hl => by simpa using (List.mem_filter.1 hl).2
  unfold tstep send srcPair
  cases h : t.nd n <;> simp only [h, Node.labels, Node.operands] at hT hD hnd hla ⊢
  all_goals try (simp [pair_zero_right] <;> done)
  case leaf ls => cases t.val n <;> simp [pair_zero_right]
  case ein ls args =>
    rw [boxSum_list_sum', pair_list_sum, List.map_map, zero_add]
    refine congrArg List.sum (List.map_congr_left fun x hx => ?_)
    have h1 := (mem_leaveOut (a := x.1) (os := x.2) hx).1
    exact pair_boxSum env.ext (fun c => prodList (x.2.map (t.v env · c))) hD (hT x.1 h1)
      (fun l hl => (t.mem_summed.1 hl).2) (hr _ _) (perm_split (hla x.1 h1) (t.ein_nodup ht hn h) (t.ein_sub h1))
  case co ls fn args =>
    obtain ⟨f, hf, -, hsub⟩ := t.co_ok hok h
    simp only [hf]
    rw [pair_list_sum, List.map_map, zero_add]
    refine congrArg List.sum (List.map_congr_left fun x hx => ?_)
    have h1 := List.fst_mem_of_mem_zipIdx hx
    have := pair_boxSum env.ext (ms := []) (fun c => f.partial x.2 (args.map (t.v env · c))) hD (hT x.1 h1)
      (by simp) (hr _ _) (by simpa using perm_split (hla x.1 h1) hnd (hsub x.1 h1))
    exact (congrArg (pair env.ext ls D) (funext fun c => mul_comm _ _)).trans this
  case red ls over a b =>
    obtain ⟨w, hw, hnd2, hsub⟩ := t.red_ok hok h
    have hsum : pair env.ext ls D (boxSum env.ext over (t.tangent env d a)) =
        pair env.ext (t.labelsOf a) D (t.tangent env d a) := by
      have := pair_boxSum env.ext (fun _ => 1) (ms := over) (rest := []) hD (hT a (by simp))
        (fun l hl hl' => List.nodup_append.1 hnd2 |>.2.2 l hl' l hl rfl) (by simp)
        ((List.perm_ext_iff_of_nodup (by simpa using hla a (by simp)) hnd2).2 fun l => by
          simpa using hsub l)
      simpa only [mul_one, boxSum_nil] using this
    simp only [hw]
    cases w
    · simp [hsum]
    · simp [pair_div_right, pair_div_left, hsum]

/-- What `cotangents` adds at node `a` for one contribution `f`. -/
def addAt (cs : Array (Tensor ℝ)) (a : Nat) (f : Tensor ℝ) : Array (Tensor ℝ) :=
  cs.modify a fun g c => g c + f c

lemma addAt_size (cs : Array (Tensor ℝ)) (a : Nat) (f : Tensor ℝ) : (addAt cs a f).size = cs.size :=
  Array.size_modify

lemma addAt_getD (cs : Array (Tensor ℝ)) (a : Nat) (f : Tensor ℝ) (j : Nat) :
    (addAt cs a f).getD j (fun _ => 0) =
      if a = j ∧ j < cs.size then fun c => cs.getD j (fun _ => 0) c + f c else cs.getD j fun _ => 0 := by
  simp only [addAt, Array.getD_eq_getD_getElem?, Array.getElem?_modify]
  by_cases haj : a = j
  · subst haj
    by_cases hj : a < cs.size
    · simp [hj]
    · simp [hj]
  · simp [haj]

/-- The reverse sweep's ledger before node `m`: unswept nodes' cotangents paired with their tangents, swept ones'
    source shares. -/
noncomputable def ledger (env : Env ℝ) (d : Dir) (m : Nat) (cs : Array (Tensor ℝ)) : ℝ :=
  ∑ j ∈ range t.term.nodes.size,
    if j < m then pair env.ext (t.labelsOf j) (cs.getD j fun _ => 0) (t.tangent env d j)
    else t.srcPair env d j (cs.getD j fun _ => 0)

lemma ledger_addAt (env : Env ℝ) (d : Dir) {m : Nat} (cs : Array (Tensor ℝ)) (hs : cs.size = t.term.nodes.size)
    (hm : m ≤ t.term.nodes.size) {a : Nat} (ha : a < m) (f : Tensor ℝ) :
    t.ledger env d m (addAt cs a f) = t.ledger env d m cs + pair env.ext (t.labelsOf a) f (t.tangent env d a) := by
  unfold ledger
  have hP : (∑ j ∈ range t.term.nodes.size,
      if a = j then pair env.ext (t.labelsOf a) f (t.tangent env d a) else 0) =
      pair env.ext (t.labelsOf a) f (t.tangent env d a) := by simp [show a < t.term.nodes.size by omega]
  rw [← hP, ← sum_add_distrib]
  refine sum_congr rfl fun j hj => ?_
  rw [addAt_getD]
  by_cases haj : a = j
  · subst haj
    simp [ha, hs ▸ mem_range.1 hj, pair_add_left]
  · simp [haj]

lemma fold_addAt (env : Env ℝ) (d : Dir) {m : Nat} (hm : m ≤ t.term.nodes.size) (L : List (Nat × Tensor ℝ))
    (hL : ∀ x ∈ L, x.1 < m) (cs : Array (Tensor ℝ)) (hs : cs.size = t.term.nodes.size) :
    (L.foldl (fun cs (a, f) => addAt cs a f) cs).size = t.term.nodes.size ∧
      (∀ j, m ≤ j → (L.foldl (fun cs (a, f) => addAt cs a f) cs).getD j (fun _ => 0) = cs.getD j fun _ => 0) ∧
      t.ledger env d m (L.foldl (fun cs (a, f) => addAt cs a f) cs) =
        t.ledger env d m cs + (L.map fun x => pair env.ext (t.labelsOf x.1) x.2 (t.tangent env d x.1)).sum ∧
      ((∀ j, Reads (cs.getD j fun _ => 0) (· ∈ t.labelsOf j)) →
        (∀ x ∈ L, Reads x.2 (· ∈ t.labelsOf x.1)) →
        ∀ j, Reads ((L.foldl (fun cs (a, f) => addAt cs a f) cs).getD j fun _ => 0) (· ∈ t.labelsOf j)) := by
  induction L generalizing cs with
  | nil => simpa using hs
  | cons x L ih =>
    obtain ⟨a, f⟩ := x
    have ha : a < m := hL _ (List.mem_cons_self ..)
    obtain ⟨h1, h2, h3, h4⟩ := ih (fun y hy => hL y (List.mem_cons_of_mem _ hy)) (addAt cs a f)
      (by rw [addAt_size, hs])
    simp only [List.foldl_cons, List.map_cons, List.sum_cons]
    refine ⟨h1, fun j hj => ?_, ?_, fun hcs hx => h4 (fun j => ?_) fun y hy => hx y (List.mem_cons_of_mem _ hy)⟩
    · rw [h2 j hj, addAt_getD]
      simp only [show a ≠ j by omega, false_and, ↓reduceIte]
    · rw [h3, t.ledger_addAt env d cs hs hm ha, add_assoc]
    · rw [addAt_getD]
      split_ifs with hj
      · obtain ⟨rfl, -⟩ := hj
        exact Reads.comp (· + ·) (hcs a) (hx _ (List.mem_cons_self ..))
      · exact hcs j


lemma ledger_succ (env : Env ℝ) (d : Dir) {n : Nat} (hn : n < t.term.nodes.size) (cs : Array (Tensor ℝ)) :
    t.ledger env d (n + 1) cs = t.ledger env d n cs +
      (pair env.ext (t.labelsOf n) (cs.getD n fun _ => 0) (t.tangent env d n) -
        t.srcPair env d n (cs.getD n fun _ => 0)) := by
  unfold ledger
  have hP : (∑ j ∈ range t.term.nodes.size, if n = j then
      pair env.ext (t.labelsOf n) (cs.getD n fun _ => 0) (t.tangent env d n) -
        t.srcPair env d n (cs.getD n fun _ => 0) else 0) =
      pair env.ext (t.labelsOf n) (cs.getD n fun _ => 0) (t.tangent env d n) -
        t.srcPair env d n (cs.getD n fun _ => 0) := by simp [hn]
  rw [← hP, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rcases lt_trichotomy j n with hj | rfl | hj
  · simp [hj, Nat.lt_succ_of_lt hj, hj.ne']
  · simp
  · simp [show ¬ j < n + 1 by omega, show ¬ j < n by omega, hj.ne]

/-- What the reverse sweep keeps before node `m`. -/
def SweepInv (env : Env ℝ) (d : Dir) (dy : Tensor ℝ) (m : Nat) (cs : Array (Tensor ℝ)) : Prop :=
  cs.size = t.term.nodes.size ∧ (∀ j, Reads (cs.getD j fun _ => 0) (· ∈ t.labelsOf j)) ∧
    pair env.ext (t.labelsOf t.term.root) dy (t.tangent env d t.term.root) = t.ledger env d m cs

lemma sweep_step (ht : t.evaluable) (env : Env ℝ) (d : Dir) (dy : Tensor ℝ) {n : Nat}
    (hn : n < t.term.nodes.size) (cs : Array (Tensor ℝ)) (hI : t.SweepInv env d dy (n + 1) cs) :
    t.SweepInv env d dy n ((t.send env (t.v env) n (cs.getD n fun _ => 0)).foldl
      (fun cs (a, f) => addAt cs a f) cs) := by
  obtain ⟨hsz, hrd, hled⟩ := hI
  have hL : ∀ x ∈ t.send env (t.v env) n (cs.getD n fun _ => 0), x.1 < n :=
    fun x hx => (t.evaluable_node ht hn).2.1 _ (t.send_ops env n _ x hx)
  obtain ⟨h1, -, h3, h4⟩ := t.fold_addAt env d hn.le _ hL cs hsz
  refine ⟨h1, h4 hrd (t.send_reads ht env hn (hrd n)), ?_⟩
  rw [h3, hled, t.ledger_succ env d hn, t.adjoint ht env d hn (hrd n)]
  ring

lemma sweep_init (ht : t.evaluable) (env : Env ℝ) (d : Dir) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) :
    t.SweepInv env d dy t.term.nodes.size
      ((Array.replicate t.term.nodes.size fun _ => 0).set! t.term.root dy) := by
  have hr := t.evaluable_root ht
  have hg : ∀ j, ((Array.replicate t.term.nodes.size fun _ => (0 : ℝ)).set! t.term.root dy).getD j (fun _ => 0) =
      if j = t.term.root then dy else fun _ => 0 := fun j => by
    by_cases hj : j = t.term.root
    · subst hj
      simp [hr]
    · simp [Array.getElem?_replicate, Ne.symm hj, hj]
      split_ifs <;> rfl
  refine ⟨by simp, fun j => ?_, ?_⟩
  · rw [hg]
    split_ifs with hj
    · subst hj
      exact hdy
    · exact Reads.const _ _
  · unfold ledger
    rw [sum_eq_single t.term.root]
    · simp [hr]
    · intro j hj hne
      simp only [mem_range.1 hj, ↓reduceIte, hg, hne, pair_zero_left]
    · simp [hr]

lemma cotangents_inv (ht : t.evaluable) (env : Env ℝ) (d : Dir) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) : t.SweepInv env d dy 0 (t.cotangents env dy) :=
  foldr_range_inv (t.SweepInv env d dy) _ _ _ (t.sweep_init ht env d hdy)
    fun _ hn cs hI => t.sweep_step ht env d dy hn cs hI

/-- Over ℝ, the reverse sweep is the derivative of `eval` with each `stop` held (torch's `detach`): along any
    perturbation `d` of the inputs and supplied leaves, the output paired with `dy` moves by each source node's
    cotangent paired with its perturbation, wherever every `co` node is differentiable. -/
theorem vjp_hasDerivAt_nodes (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) (d : Dir) :
    HasDerivAt (fun s => pair env.ext (t.labelsOf t.term.root) dy (t.evalHeld env (env.shift d s)))
      (∑ n ∈ range t.term.nodes.size, t.srcPair env d n ((t.cotangents env dy).getD n fun _ => 0)) 0 := by
  have hI := t.cotangents_inv ht env d hdy
  have hsum : t.ledger env d 0 (t.cotangents env dy) =
      ∑ n ∈ range t.term.nodes.size, t.srcPair env d n ((t.cotangents env dy).getD n fun _ => 0) := by
    simp [ledger]
  rw [← hsum, ← hI.2.2]
  exact boxSum_hasDerivAt _ _ (fun s c => dy c * t.evalHeld env (env.shift d s) c) _ _ fun c _ h2 =>
    (t.held_hasDerivAt ht env hs d (t.evaluable_root ht) c h2).const_mul (dy c)


lemma vjpInput_eq (ht : t.evaluable) (env : Env ℝ) (dy : Tensor ℝ) {n i : Nat} {ls : List Nat}
    (hn : n < t.term.nodes.size) (h : t.nd n = .input i ls) (xs : List Nat) :
    t.vjpInput env dy i xs = (t.cotangents env dy).getD n (fun _ => 0) (Coord.put (fun _ => 0) ls xs) := by
  unfold vjpInput
  rw [List.foldl_ext _ (fun acc m => acc + match t.nd m with
    | .input j ls => if j = i then (t.cotangents env dy).getD m (fun _ => 0) (Coord.put (fun _ => 0) ls xs) else 0
    | _ => 0) _ fun acc m _ => ?_, foldl_add_range, zero_add]
  · rw [sum_eq_single n]
    · simp [h]
    · intro m hm hne
      split
      · next j ls' hm' =>
        split_ifs with hj
        · subst hj
          exact absurd (t.evaluable_inputsOnce ht m (mem_range.1 hm) n hn _ _ _ hm' h) hne
        · rfl
      · rfl
    · simp [hn]
  · cases t.nd m <;> simp only [add_zero]
    split_ifs <;> simp

/-- A source node's share of the derivative, read through `vjpInput` and `vjpLeaf`. -/
noncomputable def gradPair (env : Env ℝ) (dy : Tensor ℝ) (d : Dir) (n : Nat) : ℝ :=
  match t.nd n with
  | .input i ls => pair env.ext ls (fun c => t.vjpInput env dy i (ls.map c)) fun c => d.input i (ls.map c)
  | .leaf ls => match t.val n with
    | .lit _ => 0
    | _ => pair env.ext ls (fun c => t.vjpLeaf env dy n (ls.map c)) fun c => d.leaf n (ls.map c)
  | _ => 0

/-- Over ℝ, `vjpInput` and `vjpLeaf` are the derivative of `eval` with each `stop` held (torch's `detach`): along any
    perturbation `d` of the inputs and supplied leaves, the output paired with `dy` moves by Σ over input nodes of
    ⟪vjpInput, d.input⟫ plus Σ over supplied leaves of ⟪vjpLeaf, d.leaf⟫, wherever every `co` node is
    differentiable. -/
theorem vjp_hasDerivAt (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) (d : Dir) :
    HasDerivAt (fun s => pair env.ext (t.labelsOf t.term.root) dy (t.evalHeld env (env.shift d s)))
      (∑ n ∈ range t.term.nodes.size, t.gradPair env dy d n) 0 := by
  refine (t.vjp_hasDerivAt_nodes ht env hs hdy d).congr_deriv (sum_congr rfl fun n hn => ?_)
  have hn := mem_range.1 hn
  have hrd := (t.cotangents_inv ht env d hdy).2.1 n
  have hnd := (t.evaluable_node ht hn).2.2
  have hput : (fun c => (t.cotangents env dy).getD n (fun _ => 0) (Coord.put (fun _ => 0) (t.labelsOf n)
      ((t.labelsOf n).map c))) = (t.cotangents env dy).getD n fun _ => 0 :=
    funext fun c => hrd _ _ fun l hl => Coord.put_map _ c hnd hl
  unfold srcPair gradPair
  cases h : t.nd n <;> simp only
  case input i ls =>
    simp only [labelsOf, h, Node.labels] at hput
    simp only [t.vjpInput_eq ht env dy hn h, hput]
  case leaf ls =>
    simp only [labelsOf, h, Node.labels] at hput
    simp only [vjpLeaf, labelsOf, h, Node.labels, hput]


/-- For a term without `stop` nodes, `vjp_hasDerivAt` with `eval` itself. -/
theorem vjp_hasDerivAt_eval (ht : t.evaluable) (hst : t.StopFree) (env : Env ℝ) (hs : t.Smooth env)
    {dy : Tensor ℝ} (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) (d : Dir) :
    HasDerivAt (fun s => pair env.ext (t.labelsOf t.term.root) dy (t.eval (env.shift d s)))
      (∑ n ∈ range t.term.nodes.size, t.gradPair env dy d n) 0 := by
  simpa only [t.evalHeld_eq_eval ht hst] using t.vjp_hasDerivAt ht env hs hdy d

end Valued

/-- The perturbation of one entry `xs` of op input `i`. -/
def Dir.single (i : Nat) (xs : List Nat) : Dir :=
  ⟨fun j ys => if j = i ∧ ys = xs then 1 else 0, fun _ _ => 0⟩

/-- The perturbation of one entry `xs` of supplied leaf `n`. -/
def Dir.leafAt (n : Nat) (xs : List Nat) : Dir :=
  ⟨fun _ _ => 0, fun m ys => if m = n ∧ ys = xs then 1 else 0⟩

namespace Valued

variable (t : Valued)

/-- `vjpInput` at an in-box entry is the derivative along that one entry. -/
theorem vjpInput_hasDerivAt (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) {n i : Nat} {ls : List Nat} (hn : n < t.term.nodes.size)
    (h : t.nd n = .input i ls) {c' : Coord} (hc : ∀ l ∈ ls, c' l < env.ext l) :
    HasDerivAt (fun s => pair env.ext (t.labelsOf t.term.root) dy
      (t.evalHeld env (env.shift (Dir.single i (ls.map c')) s))) (t.vjpInput env dy i (ls.map c')) 0 := by
  refine (t.vjp_hasDerivAt ht env hs hdy _).congr_deriv ?_
  rw [sum_eq_single n]
  · have hnd := (t.evaluable_node ht hn).2.2
    simp only [labelsOf, h, Node.labels] at hnd
    simp only [gradPair, h, Dir.single, true_and, pair]
    rw [boxSum_congr env.ext ls _ (g := fun c => if ls.map c = ls.map c' then t.vjpInput env dy i (ls.map c') else 0)
      fun c _ _ => by split_ifs with hx <;> simp [hx]]
    exact boxSum_indicator env.ext hnd hc _ _
  · intro m hm hne
    unfold gradPair
    split
    · next j ls' hm' =>
      have hji : j ≠ i := fun hji => hne (t.evaluable_inputsOnce ht m (mem_range.1 hm) n hn _ _ _ (hji ▸ hm') h)
      simp [Dir.single, hji, pair_zero_right]
    · split <;> simp [Dir.single, pair_zero_right]
    · rfl
  · simp [hn]

/-- `vjpLeaf` at an in-box entry of a supplied leaf is the derivative along that one entry. -/
theorem vjpLeaf_hasDerivAt (ht : t.evaluable) (env : Env ℝ) (hs : t.Smooth env) {dy : Tensor ℝ}
    (hdy : Reads dy (· ∈ t.labelsOf t.term.root)) {n : Nat} {ls : List Nat} (hn : n < t.term.nodes.size)
    (h : t.nd n = .leaf ls) (hv : ∀ q, t.val n ≠ .lit q) {c' : Coord} (hc : ∀ l ∈ ls, c' l < env.ext l) :
    HasDerivAt (fun s => pair env.ext (t.labelsOf t.term.root) dy
      (t.evalHeld env (env.shift (Dir.leafAt n (ls.map c')) s))) (t.vjpLeaf env dy n (ls.map c')) 0 := by
  refine (t.vjp_hasDerivAt ht env hs hdy _).congr_deriv ?_
  rw [sum_eq_single n]
  · have hnd := (t.evaluable_node ht hn).2.2
    simp only [labelsOf, h, Node.labels] at hnd
    unfold gradPair
    simp only [h, Dir.leafAt, true_and, pair]
    rw [boxSum_congr env.ext ls _ (g := fun c => if ls.map c = ls.map c' then t.vjpLeaf env dy n (ls.map c') else 0)
      fun c _ _ => by split_ifs with hx <;> simp [hx]]
    exact boxSum_indicator env.ext hnd hc _ _
  · intro m _ hne
    unfold gradPair
    split
    · simp [Dir.leafAt, pair_zero_right]
    · split <;> simp [Dir.leafAt, hne, pair_zero_right]
    · rfl
  · simp [hn]

end Valued

end TensorEngine.Core.Term
