/- Soundness of the lowering (`Core/LineageLower.lean`). `ops` fixes the opcodes' real meaning once. `lower_val`: the
   lowered term of node `n` at `c` evaluates to `Valued.v` there, for every node, assignment and extent (by induction
   on the node array; max/min through the positive part, `where` through the indicator, a move through the same
   `pull`). `chain_val`: the same through a chain of ops. `site_graph`: a sum node is the sum of its blocks
   (`blocks_total`: outer labels first, `perm_split`), and `site_strict` / `cone_strict`: an accepted `request` makes
   its second moment the sum of the blocks' under a law every admissible flip preserves. `off_support`: a value reads
   only its lowered term's keys. Trusted: that the inputs, leaves and draws are bound to the model's physical entries
   (one key per entry, whatever reads it), the ports (`Stage.port`), extents and each key's `Source` (a factor or
   buffer labelled `draw` breaks only the law premise). -/
import TensorEngine.Core.LineageLower
import TensorEngine.Proofs.Core.Lineage
import TensorEngine.Proofs.Core.TermEval

noncomputable section

namespace TensorEngine.Core.Lineage.Lower

open TensorEngine.Core.Term (Valued Coord Tensor Fn boxSum boxMax prodList ofRat nonzero boxSum_cons boxSum_div
  boxSum_perm boxSum_append prodList_eq perm_split)
open TensorEngine.Ops (Scalar)
open MeasureTheory

variable {K : Type}

def oddOp : ℕ → ℝ → ℝ
  | 0 => fun x => -x
  | 1 => fun x => x⁻¹
  | 2 => Real.tanh
  | 3 => Real.sin
  | _ => id

def anyOp : ℕ → ℝ → ℝ
  | 0 => fun x => Fn.apply .sqrt [x]
  | 1 => fun x => Fn.apply .exp [x]
  | 2 => fun x => Fn.apply .relu [x]
  | 3 => fun x => Fn.apply .sigmoid [x]
  | 4 => fun x => Fn.apply .silu [x]
  | 5 => fun x => Fn.apply .cos [x]
  | 6 => fun x => Fn.apply .abs [x]
  | 7 => fun x => if nonzero x then 1 else 0
  | _ => id

def ops : Env where
  fixed k := Scalar.ofNat k
  oddFn := oddOp
  anyFn := anyOp
  oddLaw := by
    rintro (_ | _ | _ | _ | k) x
    · rfl
    · exact inv_neg
    · exact Real.tanh_neg _
    · exact Real.sin_neg _
    · rfl

variable (z : ℕ → ℝ) (w : K → ℝ)

abbrev V (p : Term K) := p.val ops z w

lemma zero_val : V z w (.fixed 0) = 0 := by
  change ((0 : ℕ) : ℝ) = 0
  exact Nat.cast_zero

lemma one_val : V z w (.fixed 1) = 1 := by
  change ((1 : ℕ) : ℝ) = 1
  exact Nat.cast_one

lemma quot_val (a b : Term K) :
    V z w (quotE a b) = V z w a / V z w b := (div_eq_mul_inv _ _).symm

lemma literal_val (q : Rat) : V z w (literal q) = ofRat q := by
  unfold literal ofRat
  dsimp only
  split
  · exact congrArg Neg.neg (quot_val z w _ _)
  · exact quot_val z w _ _

lemma sub_val (a b : Term K) :
    V z w (subE a b) = V z w a - V z w b := (sub_eq_add_neg _ _).symm

lemma max_val (a b : Term K) :
    V z w (maxE a b) = max (V z w a) (V z w b) := by
  change V z w b + max (V z w (subE a b)) 0 = _
  rw [sub_val]
  rcases le_total (V z w a) (V z w b) with h | h
  · rw [max_eq_right (sub_nonpos.mpr h), max_eq_right h, add_zero]
  · rw [max_eq_left (sub_nonneg.mpr h), max_eq_left h]
    ring

lemma min_val (a b : Term K) :
    V z w (minE a b) = min (V z w a) (V z w b) := by
  rw [minE, sub_val]
  change V z w a - max (V z w (subE a b)) 0 = _
  rw [sub_val]
  rcases le_total (V z w a) (V z w b) with h | h
  · rw [max_eq_right (sub_nonpos.mpr h), min_eq_left h, sub_zero]
  · rw [max_eq_left (sub_nonneg.mpr h), min_eq_right h]
    ring

lemma choose_val (x a b : Term K) :
    V z w (chooseE x a b) = Fn.apply .where [V z w x, V z w a, V z w b] := by
  change V z w b + (if nonzero (V z w x) then 1 else 0) * V z w (subE a b) =
    if nonzero (V z w x) then V z w a else V z w b
  rw [sub_val]
  split <;> ring

set_option maxHeartbeats 800000 in
lemma apply_val (f : Fn) (xs : List (Term K)) :
    V z w (applyE f xs) = f.apply (xs.map (V z w)) := by
  rcases xs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, ds⟩⟩⟩⟩
  all_goals cases f <;> simp only [List.map_cons, List.map_nil, applyE]
  all_goals first
    | rfl
    | exact zero_val z w
    | exact sub_val z w _ _
    | exact quot_val z w _ _
    | exact max_val z w _ _
    | exact min_val z w _ _
    | exact choose_val z w _ _ _
    | exact (one_div _).symm

lemma plus_val (xs : List (Term K)) :
    V z w (plus xs) = (xs.map (V z w)).sum := by
  induction xs with
  | nil => exact zero_val z w
  | cons a xs ih =>
    cases xs with
    | nil => simp [plus]
    | cons b bs =>
      change V z w a + V z w (plus (b :: bs)) = _
      rw [ih]
      simp

lemma times_val (xs : List (Term K)) :
    V z w (times xs) = prodList (xs.map (V z w)) := by
  rw [prodList_eq]
  induction xs with
  | nil => exact one_val z w
  | cons a xs ih =>
    cases xs with
    | nil => simp [times]
    | cons b bs =>
      change V z w a * V z w (times (b :: bs)) = _
      rw [ih]
      simp

lemma flatten_sum {A B : Type} (xs : List A) (f : A → List B) (g : B → ℝ) :
    ((xs.flatMap f).map g).sum = (xs.map fun a => ((f a).map g).sum).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.flatMap_cons, List.map_append, List.sum_append, ih,
      List.map_cons, List.sum_cons]

lemma range_sum (n : ℕ) (f : ℕ → ℝ) :
    ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]
    simp

lemma coords_sum (ext : ℕ → ℕ) (ls : List ℕ) (f : Tensor ℝ) (c : Coord) :
    ((coords ext ls c).map f).sum = boxSum ext ls f c := by
  induction ls generalizing c with
  | nil => simp [coords, boxSum]
  | cons l ls ih =>
    rw [coords, flatten_sum, range_sum, boxSum_cons]
    exact Finset.sum_congr rfl fun i _ => ih _

lemma sum_val (ext : ℕ → ℕ) (ls : List ℕ) (f : Tensor (Term K)) (c : Coord) :
    V z w (sumE ext ls f c) = boxSum ext ls (fun d => V z w (f d)) c := by
  rw [sumE, plus_val, List.map_map, coords_sum]
  rfl

lemma max_fold (xs : List (Term K)) (a : Term K) :
    V z w (xs.foldl maxE a) = (xs.map (V z w)).foldl max (V z w a) := by
  induction xs generalizing a with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons, ih, max_val, List.map_cons, List.foldl_cons]

lemma largest_val (ext : ℕ → ℕ) (ls : List ℕ) (f : Tensor (Term K)) (c : Coord) :
    V z w (largest ext ls f c) = boxMax ext ls (fun d => V z w (f d)) c := by
  induction ls generalizing c with
  | nil => rfl
  | cons l ls ih =>
    rw [largest, max_fold, List.map_map, boxMax]
    simp only [Function.comp_def, ih]

def realInputs (E : Inputs (Term K)) : Inputs ℝ where
  ext := E.ext
  input i xs := V z w (E.input i xs)
  leaf i xs := V z w (E.leaf i xs)
  draw i xs := V z w (E.draw i xs)

def onTensor (x : Tensor (Term K)) : Tensor ℝ := fun c => V z w (x c)

lemma emit_val (t : Valued) (E : Inputs (Term K)) (v : ℕ → Tensor (Term K))
    (n : ℕ) (c : Coord) :
    V z w (emit t E v n c) =
      t.step (realInputs z w E) (fun i => onTensor z w (v i)) n c := by
  cases h : t.nd n <;> simp only [emit, Valued.step, h] <;> try rfl
  case leaf ls =>
    cases t.val n <;> first | rfl | exact literal_val z w _
  case ein ls args =>
    rw [sum_val]
    simp only [times_val, List.map_map, Function.comp_def]
    rfl
  case co ls fn args =>
    cases Fn.ofName fn with
    | none => exact zero_val z w
    | some f =>
      change V z w (applyE f (args.map (v · c))) = _
      rw [apply_val, List.map_map]
      rfl
  case red ls over a b =>
    cases t.val n <;> try exact zero_val z w
    case how k =>
      cases k with
      | sum => exact sum_val z w _ _ _ _
      | max => exact largest_val z w _ _ _ _
      | mean =>
        change V z w (quotE (sumE E.ext over (v a) c) _) = _
        rw [quot_val, sum_val]
        rfl
  case pred ls test =>
    cases t.val n <;> first | exact literal_val z w _ | exact zero_val z w
  case move ls edges =>
    rcases edges with _ | ⟨⟨a,axes,act⟩, _ | ⟨b,bs⟩⟩ <;> try exact zero_val z w
    change V z w (match t.pull E.ext n a axes act c with
        | some p => v a p
        | none => .fixed 0) =
      TensorEngine.Core.Term.readAt (t.pull E.ext n a axes act) (onTensor z w (v a)) c
    unfold TensorEngine.Core.Term.readAt
    cases t.pull E.ext n a axes act c <;> first | rfl | exact zero_val z w
  all_goals exact zero_val z w

lemma map_get (a : Array (Tensor (Term K))) (i : ℕ) :
    (a.map (onTensor z w)).getD i (fun _ => 0) =
      onTensor z w (a.getD i (fun _ => .fixed 0)) := by
  simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map]
  cases a[i]? with
  | some x => rfl
  | none => exact funext fun _ => (zero_val z w).symm

lemma values_val (t : Valued) (E : Inputs (Term K)) (N : ℕ) :
    ((List.range N).foldl (fun (vs : Array (Tensor (Term K))) j =>
        vs.push (emit t E (fun i => vs.getD i fun _ => .fixed 0) j)) #[]).map (onTensor z w) =
      (List.range N).foldl (fun (vs : Array (Tensor ℝ)) j =>
        vs.push (t.step (realInputs z w E) (fun i => vs.getD i fun _ => 0) j)) #[] := by
  induction N with
  | zero => simp
  | succ k ih =>
    rw [List.range_succ, List.foldl_append, List.foldl_append, List.foldl_cons, List.foldl_cons, List.foldl_nil,
      List.foldl_nil, Array.map_push, ih]
    congr 1
    rw [← ih]
    funext c
    simp only [map_get]
    exact emit_val z w t E _ k c

theorem lower_val (t : Valued) (E : Inputs (Term K)) (n : ℕ) (c : Coord) :
    V z w (lower t E n c) = t.v (realInputs z w E) n c := by
  unfold Valued.v Valued.values Valued.valuesWith lower lowerAll
  rw [← values_val z w t E, map_get]
  rfl

def run (ss : List (Stage K)) (initial : Bank K) : Bank ℝ :=
  ss.foldl (fun b s => push s b (s.t.eval (s.inputs w b)))
    (fun i xs => w (initial i xs))

def onBank (b : Bank (Term K)) : Bank ℝ := fun i xs => V z w (b i xs)

theorem chain_val (ss : List (Stage K)) (initial : Bank K) :
    onBank z w (chain ss initial) = run w ss initial := by
  unfold chain run
  induction ss using List.reverseRecOn with
  | nil => rfl
  | append_singleton ss s ih =>
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil]
    rw [← ih]
    funext i xs
    cases i with
    | zero =>
      exact lower_val z w s.t (s.inputs Term.key _) s.t.term.root
        (TensorEngine.Core.Term.Coord.put (fun _ => 0) (s.t.labelsOf s.t.term.root) xs)
    | succ j => rfl

variable {N : ℕ}

lemma inject_inv (p : Term K) (f : K ⊕ ℕ → Term K)
    (h : ∀ a, f (.inl a) = .key a) : (inject p).bind f = p := by
  induction p <;> simp_all [inject, Term.bind]

lemma only_keys (p : Term K) (j : ℕ) :
    Sum.inr j ∉ (inject p).keys := by
  induction p <;> simp_all [inject, Term.bind, Term.keys]

lemma keys_plus (xs : List (Term K)) (k : K)
    (h : ∀ x ∈ xs, k ∉ x.keys) : k ∉ (plus xs).keys := by
  induction xs with
  | nil => simp [plus, Term.keys]
  | cons x xs ih =>
    have hx := h x (by simp)
    have ht := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
    cases xs with
    | nil => exact hx
    | cons a as =>
      change k ∉ x.keys ++ (plus (a :: as)).keys
      exact fun hk => (List.mem_append.mp hk).elim hx ht

lemma pack_get (x : Fin N → Term K) (i : Fin N) :
    (pack x).getD i.val (.fixed 0) = inject (x i) := by
  have h : i.val < (List.ofFn fun j => inject (x j)).length := by
    simpa only [List.length_ofFn] using i.isLt
  rw [pack, List.getD_eq_getElem?_getD, List.getElem?_append_left h,
    List.getElem?_eq_getElem h, Option.getD_some, List.getElem_ofFn]

lemma pack_last (x : Fin N → Term K) :
    (pack x).getD N (.fixed 0) = refs K N := by
  rw [pack, List.getD_eq_getElem?_getD, List.getElem?_append_right (by simp)]
  simp

theorem pack_valid (x : Fin N → Term K) :
    (pack x).closed = true ∧ (pack x).length = N + 1 := by
  have hlen : (pack x).length = N + 1 := by simp [pack]
  refine ⟨?_, hlen⟩
  simp only [Graph.closed, List.all_eq_true, List.mem_range, hlen]
  intro i hi k hk
  rcases k with k | j
  · rfl
  · change decide (j < i) = true
    apply decide_eq_true
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with h | h
    · have he : (pack x).getD i (.fixed 0) = inject (x ⟨i,h⟩) := pack_get x ⟨i,h⟩
      rw [he] at hk
      exact False.elim (only_keys _ _ hk)
    · subst i
      rw [pack_last, refs] at hk
      by_contra hj
      refine keys_plus _ _ ?_ hk
      intro y hy
      obtain ⟨k, rfl⟩ := List.mem_ofFn.mp hy
      have hne : j ≠ k.val := by
        intro e
        apply hj
        rw [e]
        exact k.isLt
      simp [Term.keys, hne]

theorem pack_expand (x : Fin N → Term K) (i : Fin N) :
    (pack x).expand i.val = x i := by
  rw [Graph.expand, pack_get]
  exact inject_inv _ _ (fun _ => rfl)

lemma pack_val (x : Fin N → Term K) (i : Fin N) :
    (pack x).eval ops z w i.val = V z w (x i) := by
  rw [← expand_val, pack_expand]

lemma total_val (x : Fin N → Term K) :
    (pack x).eval ops z w N = ∑ i, V z w (x i) := by
  rw [Graph.eval, pack_last, refs]
  let u : K ⊕ ℕ → ℝ := Sum.elim w fun j =>
    if _h : j < N then (pack x).eval ops z w j else ops.fixed 0
  change V z u (plus (List.ofFn fun i : Fin N => .key (.inr i.val))) = _
  rw [plus_val, List.map_ofFn, List.sum_ofFn]
  refine Finset.sum_congr rfl fun i _ => ?_
  change u (.inr i.val) = _
  simp only [u, Sum.elim_inr, i.isLt, ↓reduceDIte]
  exact pack_val z w x i

/-- The graph of an op's output at the coordinates `cs` evaluates to the op's value there. -/
theorem eval_graph (t : Valued) (E : Inputs (Term K)) (cs : Fin N → Coord) (i : Fin N) :
    (pack fun j => lower t E t.term.root (cs j)).eval ops z w i.val = t.eval (realInputs z w E) (cs i) := by
  rw [pack_val]
  exact lower_val z w t E _ _

theorem chain_graph (ss : List (Stage K)) (initial : Bank K) (p : Fin N → ℕ × List ℕ)
    (i : Fin N) :
    (pack fun j : Fin N => chain ss initial (p j).1 (p j).2).eval ops z w i.val =
      run w ss initial (p i).1 (p i).2 := by
  rw [pack_val, ← chain_val z w]
  rfl

lemma support_val (w' : K → ℝ) (p : Term K)
    (h : ∀ a ∈ p.keys, w a = w' a) : V z w p = V z w' p := by
  induction p with
  | key a => exact h a (by simp [Term.keys])
  | fixed k => rfl
  | pool k n => rfl
  | add x y hx hy =>
    exact congrArg₂ (· + ·)
      (hx fun a ha => h a (List.mem_append_left _ ha))
      (hy fun a ha => h a (List.mem_append_right _ ha))
  | mul x y hx hy =>
    exact congrArg₂ (· * ·)
      (hx fun a ha => h a (List.mem_append_left _ ha))
      (hy fun a ha => h a (List.mem_append_right _ ha))
  | oddFn k x hx => exact congrArg (ops.oddFn k) (hx h)
  | anyFn k x hx => exact congrArg (ops.anyFn k) (hx h)

theorem off_support (t : Valued) (E : Inputs (Term K)) (n : ℕ) (c : Coord)
    (w' : K → ℝ) (h : ∀ a ∈ (lower t E n c).keys, w a = w' a) :
    t.v (realInputs z w E) n c = t.v (realInputs z w' E) n c := by
  rw [← lower_val, ← lower_val]
  exact support_val z w w' _ h

theorem chain_off_support (ss : List (Stage K)) (initial : Bank K) (j : ℕ) (xs : List ℕ)
    (w' : K → ℝ) (h : ∀ a ∈ (chain ss initial j xs).keys, w a = w' a) :
    run w ss initial j xs = run w' ss initial j xs := by
  rw [← chain_val (fun _ => 0) w, ← chain_val (fun _ => 0) w']
  exact support_val (fun _ => 0) w w' _ h

def Site.realBody (s : Site) (t : Valued) (e : Inputs ℝ) (c : Coord) : ℝ :=
  let p := prodList (s.args.map fun a => t.v e a c)
  if s.mean then p / Scalar.ofNat (Valued.count e.ext s.over) else p

/-- The block at the outer coordinate `b`: the other summed labels summed. -/
def block (s : Site) (t : Valued) (e : Inputs ℝ) (outer : List ℕ) (b : Coord) : ℝ :=
  boxSum e.ext (s.rest outer) (s.realBody t e) b

lemma body_val (s : Site) (t : Valued) (E : Inputs (Term K)) (c : Coord) :
    V z w (s.body t E c) = s.realBody t (realInputs z w E) c := by
  unfold Site.body Site.realBody
  have hp : V z w (times (s.args.map fun a => lower t E a c)) =
      prodList (s.args.map fun a => t.v (realInputs z w E) a c) := by
    rw [times_val, List.map_map]
    simp only [Function.comp_def, lower_val]
  split
  · rw [quot_val, hp]
    rfl
  · exact hp

lemma blocks_val (s : Site) (t : Valued) (E : Inputs (Term K)) (outer : List ℕ) (c : Coord)
    (i : Fin (coords E.ext outer c).length) :
    V z w (blocks s t E outer c i) = block s t (realInputs z w E) outer ((coords E.ext outer c).get i) := by
  rw [blocks, sum_val]
  simp only [body_val]
  rfl

theorem block_val (s : Site) (t : Valued) (E : Inputs (Term K)) (outer : List ℕ) (c : Coord)
    (i : Fin (coords E.ext outer c).length) :
    (pack (blocks s t E outer c)).eval ops z w i.val =
      block s t (realInputs z w E) outer ((coords E.ext outer c).get i) := by
  rw [pack_val, blocks_val]

lemma site_sum (t : Valued) (e : Inputs ℝ) (n : ℕ) (s : Site) (ht : t.evaluable) (hn : n < t.term.nodes.size)
    (hs : inspect t n = some s) (c : Coord) :
    t.v e n c = boxSum e.ext s.over (s.realBody t e) c := by
  rw [t.v_fix ht e hn]
  unfold inspect at hs
  unfold Valued.step
  cases h : t.nd n <;> simp only [h, reduceCtorEq] at hs
  case ein ls args =>
    cases hs
    rfl
  case red ls over a b =>
    cases hv : t.val n <;> simp only [hv, reduceCtorEq] at hs
    case how k =>
      cases k <;> simp only [Option.some.injEq, reduceCtorEq] at hs <;> subst hs
      · exact congrArg (fun f => boxSum e.ext over f c) (funext fun _ => by simp [Site.realBody, prodList])
      · show boxSum e.ext over (t.v e a) c / Scalar.ofNat (Valued.count e.ext over) = _
        rw [← boxSum_div]
        exact congrArg (fun f => boxSum e.ext over f c) (funext fun _ => by simp [Site.realBody, prodList])

lemma sum_get {A : Type} (xs : List A) (f : A → ℝ) :
    (∑ i : Fin xs.length, f (xs.get i)) = (xs.map f).sum := by
  exact Fin.sum_univ_fun_getElem xs f

/-- The blocks add up to the sum node's value. -/
lemma blocks_total (t : Valued) (e : Inputs ℝ) (n : ℕ) (s : Site) (outer : List ℕ) (c : Coord)
    (ht : t.evaluable) (hn : n < t.term.nodes.size) (hs : inspect t n = some s)
    (ho : outer.Nodup) (hd : s.over.Nodup) (hi : ∀ l ∈ outer, l ∈ s.over) :
    (∑ i : Fin (coords e.ext outer c).length, block s t e outer ((coords e.ext outer c).get i)) = t.v e n c := by
  unfold block
  rw [sum_get (coords e.ext outer c) (boxSum e.ext (s.rest outer) (s.realBody t e)), coords_sum,
    ← boxSum_append, Site.rest, boxSum_perm e.ext (perm_split ho hd hi), site_sum t e n s ht hn hs]

theorem site_graph (t : Valued) (E : Inputs (Term K)) (n : ℕ) (s : Site) (outer : List ℕ) (c : Coord)
    (ht : t.evaluable) (hn : n < t.term.nodes.size) (hs : inspect t n = some s)
    (ho : outer.Nodup) (hd : s.over.Nodup) (hi : ∀ l ∈ outer, l ∈ s.over) :
    (pack (blocks s t E outer c)).eval ops z w (coords E.ext outer c).length = t.v (realInputs z w E) n c := by
  rw [total_val]
  refine Eq.trans ?_ (blocks_total t (realInputs z w E) n s outer c ht hn hs ho hd hi)
  exact Finset.sum_congr rfl fun i _ => blocks_val z w s t E outer c i

variable [DecidableEq K]

omit [DecidableEq K] in
lemma pack_row (x : Fin N → Term K) (src : K → Source) :
    (pack x).row src (fun i : Fin N => i.val) = { src, term := x } := by
  unfold Graph.row
  exact congrArg (fun f => ({ src, term := f } : Row K N)) (funext (pack_expand x))

/-- The stock graph check of the packed terms is their row check. -/
theorem pack_check (x : Fin N → Term K) (src : K → Source) (data : Bool) (m : ℕ) :
    (pack x).check src (fun i : Fin N => i.val) data m = ({ src, term := x } : Row K N).check data m := by
  rw [Graph.check, (pack_valid x).1, pack_row, Bool.true_and]

/-- An accepted request: the sum node's second moment is the sum of its blocks'. -/
theorem site_strict (t : Valued) (E : Inputs (Term K)) (n : ℕ) (s : Site) (outer : List ℕ) (c : Coord)
    (src : K → Source) (data : Bool) (extra : Masks K) (μ : Measure (K → ℝ)) (Z : (K → ℝ) → ℕ → ℝ)
    (hs : inspect t n = some s) (hd_ok : request t E n outer c src data extra = true)
    (hp_law : ∀ a : List K, (∀ k ∈ a, allowed data (src k) = true) → MeasurePreserving (flip a) μ μ)
    (hp_L : ∀ i : Fin (coords E.ext outer c).length,
      MemLp (fun u => block s t (realInputs (Z u) u E) outer ((coords E.ext outer c).get i)) 2 μ) :
    ∫ u, (t.v (realInputs (Z u) u E) n c)^2 ∂μ =
      ∑ i : Fin (coords E.ext outer c).length,
        ∫ u, (block s t (realInputs (Z u) u E) outer ((coords E.ext outer c).get i))^2 ∂μ := by
  rw [request, hs] at hd_ok
  change accepts s t E n outer c src data extra = true at hd_ok
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.contains_iff_mem] at hd_ok
  obtain ⟨⟨⟨⟨⟨ht, hn⟩, ho⟩, hd⟩, hi⟩, hc⟩ := hd_ok
  let r : Row K (coords E.ext outer c).length := { src, term := blocks s t E outer c, extra := fun i => extra i.val }
  have hv (i) (u : K → ℝ) :
      r.out ops Z i u = block s t (realInputs (Z u) u E) outer ((coords E.ext outer c).get i) :=
    blocks_val (Z u) u s t E outer c i
  have h := strict_sound (r := r) (μ := μ) hc hp_law ops Z fun i => by
    rw [funext (hv i)]
    exact hp_L i
  have he (u : K → ℝ) : (∑ i, r.out ops Z i u) = t.v (realInputs (Z u) u E) n c := by
    rw [← blocks_total _ (realInputs (Z u) u E) n s outer c ht hn hs ho hd hi]
    exact Finset.sum_congr rfl fun i _ => hv i u
  simp only [he] at h
  rw [h]
  exact Finset.sum_congr rfl fun i _ => congrArg (fun f : (K → ℝ) → ℝ => ∫ u, f u ^ 2 ∂μ) (funext (hv i))

omit [DecidableEq K] in
lemma chain_inputs (ss : List (Stage K)) (initial : Bank K) (a : Stage K) :
    realInputs z w (a.inputs Term.key (chain ss initial)) = a.inputs w (run w ss initial) := by
  rw [← chain_val z w]
  rfl

/-- `site_strict` at an op after a chain of ops: the sum's real value through the whole chain. -/
theorem cone_strict (ss : List (Stage K)) (initial : Bank K) (a : Stage K) (n : ℕ) (s : Site) (outer : List ℕ)
    (c : Coord) (src : K → Source) (data : Bool) (extra : Masks K) (μ : Measure (K → ℝ))
    (hs : inspect a.t n = some s) (hd_ok : coneRequest ss initial a n outer c src data extra = true)
    (hp_law : ∀ mask : List K, (∀ k ∈ mask, allowed data (src k) = true) → MeasurePreserving (flip mask) μ μ)
    (hp_L : ∀ i : Fin (coords a.ext outer c).length,
      MemLp (fun u => block s a.t (a.inputs u (run u ss initial)) outer ((coords a.ext outer c).get i)) 2 μ) :
    ∫ u, (a.t.v (a.inputs u (run u ss initial)) n c)^2 ∂μ =
      ∑ i : Fin (coords a.ext outer c).length,
        ∫ u, (block s a.t (a.inputs u (run u ss initial)) outer ((coords a.ext outer c).get i))^2 ∂μ := by
  have hE (u : K → ℝ) := chain_inputs (fun _ => 0) u ss initial a
  have hp (i : Fin (coords a.ext outer c).length) : MemLp (fun u => block s a.t
      (realInputs (fun _ => 0) u (a.inputs Term.key (chain ss initial))) outer
      ((coords a.ext outer c).get i)) 2 μ := by
    simp only [hE]
    exact hp_L i
  have h := site_strict a.t (a.inputs Term.key (chain ss initial)) n s outer c src data extra μ (fun _ _ => 0) hs
    hd_ok hp_law hp
  simp only [hE] at h
  exact h

/-! Witnesses. Through the compiler: a dot product of two inputs bound to disjoint rows passes at every width
    (`separated`), bound to one row it is refused (`tied`). On a hand-written row: a joint two-entry mask separates
    blocks sharing a carrier (`joint`). -/

namespace Witness

open TensorEngine.Core.Term (Valued Coord)
open TensorEngine.Core.Interval (Parity)

def dot : Valued where
  term := {
    labels := #[{sort := .feature, base := 0, scale := 0, extent := .unknown}]
    nodes := #[.input 0 [0], .input 1 [0], .ein [] [0,1]]
    root := 2
    masks := [] }
  vals := #[.none, .none, .none]

def d : Site := ⟨[0], [0,1], false⟩

def ports (n r : ℕ) : Inputs (Term (ℕ × ℕ)) where
  ext := fun _ => n
  input i xs := .key ((if i = 0 then 0 else r), xs.headD 0)
  leaf := fun _ _ => .fixed 0
  draw := fun _ _ => .fixed 0

def loc (n : ℕ) (c : Coord) := coords (fun _ => n) [0] c

lemma loc_eq (n : ℕ) (c : Coord) :
    loc n c = (List.range n).map (fun i => c.set 0 i) := by
  unfold loc
  rw [coords]
  generalize List.range n = xs
  induction xs with
  | nil => rfl
  | cons i xs ih =>
    rw [List.flatMap_cons, ih]
    rfl

lemma loc_pos {n : ℕ} (hn : 0 < n) (c : Coord) : 0 < (loc n c).length := by
  simpa [loc_eq] using hn

lemma loc_get (n : ℕ) (c : Coord) (i : Fin (loc n c).length) : (loc n c).get i 0 = i.val := by
  rw [List.get_eq_getElem, List.getElem_of_eq (loc_eq n c), List.getElem_map, List.getElem_range]
  simp [TensorEngine.Core.Term.Coord.set]

def x (n r : ℕ) (c : Coord) (i : Fin (loc n c).length) :=
  blocks d dot (ports n r) [0] c i

lemma x_eq (n r : ℕ) (c : Coord) (i : Fin (loc n c).length) :
    x n r c i = .mul (.key (0, i.val)) (.key (r, i.val)) := by
  change Term.mul (.key (0, (loc n c).get i 0)) (.key (r, (loc n c).get i 0)) = _
  rw [loc_get]

def test (n r : ℕ) (c : Coord) :=
  request dot (ports n r) 2 [0] c (fun _ => .draw) false (fun _ => [])

lemma test_eq (n r : ℕ) (c : Coord) :
    test n r c = (Row.mk (fun _ => .draw) (x n r c) (fun _ => [])).check false 0 := by
  have hs : inspect dot 2 = some d := by rfl
  have ht : dot.evaluable = true := by decide
  rw [test, request, hs]
  change accepts d dot (ports n r) 2 [0] c (fun _ => .draw) false (fun _ => []) = _
  rw [accepts, ht]
  rfl

theorem separated {n : ℕ} (hn : 0 < n) (c : Coord) : test n 1 c = true := by
  rw [test_eq]
  refine own_ok (fun i => (0,i.val)) (fun i => .key (1,i.val)) (loc_pos hn c)
    (Or.inl rfl) ?_ (x_eq n 1 c) (fun _ => rfl) ?_
  · intro i j h
    exact Fin.ext (congrArg Prod.snd h)
  · intro i j
    simp [Term.par]

theorem tied {n : ℕ} (hn : 0 < n) (c : Coord) : test n 0 c ≠ true := by
  rw [test_eq]
  let i : Fin (loc n c).length := ⟨0, loc_pos hn c⟩
  exact square_refused i (0,i.val) (x_eq n 0 c i) false 0

-- A two-entry row and a shared carrier. All three entries are physical.
def pairRow (n : ℕ) (i : Fin n) : Term (ℕ × ℕ) :=
  .mul (.add (.key (i.val,0)) (.key (i.val,1))) (.key (n,0))

def pairs : Masks (ℕ × ℕ) := fun i => [[(i,0), (i,1)]]

theorem joint {n : ℕ} (hn : 0 < n) :
    checked (pairRow n) (fun _ => .draw) false pairs = true := by
  unfold checked
  refine masks.mpr ⟨⟨hn, Or.inl rfl⟩, fun i => ⟨[(i.val,0), (i.val,1)], ?_, ?_⟩⟩
  · simp [Row.candidates, pairs]
  · simp only [Row.pass, Bool.and_eq_true, List.all_eq_true, List.mem_finRange,
      true_implies, decide_eq_true_eq]
    refine ⟨by simp [allowed], fun j => ?_⟩
    have hi : n ≠ i.val := (Nat.ne_of_lt i.isLt).symm
    by_cases hij : i = j
    · subst j
      simp [pairRow, Term.par, hi, Parity.add, Parity.mul]
    · have hji : j.val ≠ i.val := fun h => hij (Fin.ext h.symm)
      simp [pairRow, Term.par, hi, hij, hji, Parity.add, Parity.mul]


end Witness

end TensorEngine.Core.Lineage.Lower
end
