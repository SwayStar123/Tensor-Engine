/- Positive rescaling, with draws and the execution context fixed. The value
   semantics extends Valued.step (no derivatives). All identities hold even
   for Lean's total real operations. For ordinary evaluation use finite real
   operands/results: nonzero divisors, sqrt ≥ 0, rsqrt > 0 on their arguments,
   integral powers on negative bases and nonnegative powers at zero; mean and
   max over nonempty boxes. Other functions on their domains. Apply these
   restrictions to the evaluations being compared, not to an erased ε. -/
import TensorEngine.Core.Degree
import TensorEngine.Proofs.Core.TermEval
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Convex.Integral
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

noncomputable section

namespace TensorEngine.Core.Degree

open Term

/-- Fixed data not in TermEval: leaky slope, remaining registry functions and
    a selection function (any deterministic tie convention), all by node.
    Grouping supplies a sub-box and its inclusion. A move outside TermEval
    (e.g. concatenation) routes each entry to an operand number and coordinate. -/
structure Context where
  slope : Nat → ℝ
  scalar : Nat → List ℝ → ℝ
  select : Nat → Tensor ℝ → Tensor ℝ
  route : Nat → Coord → Option (Nat × Coord)
  -- From a coordinate of a pointwise operation or contraction to one of this operand.
  -- Unflatten runs, project singleton axes to 0, then flatten with the operand's extents.
  broadcast : Nat → Nat → Coord → Coord
  ext : Nat → Nat → Nat  -- node-local extents (a move may resize a label)
  groupSize : Nat → Nat → Nat
  groupAt : Nat → Coord → Coord → Coord

def parameter (t : Diagram) (n : Nat) : Bool :=
  match t.nd n, t.val n with
  | .leaf _, .param => true
  | _, _ => false

def factor (c : ℝ) (d : ℚ) : ℝ := c ^ (d : ℝ)

def scale (t : Diagram) (i : Slot) (c : ℝ) (e : Env ℝ) : Env ℝ :=
  { e with
    input := fun j xs => factor c (i.weight j) * e.input j xs
    leaf := fun n xs => if parameter t n then factor c i.param * e.leaf n xs else e.leaf n xs }

/-- Only additions can carry shifts. The unmodified program uses (0,0). -/
def apply (ctx : Context) (n : Nat) (c : ℝ) (s : Shift) : Function → List ℝ → ℝ
  | .basic .add, [x,y] => factor c s.1 * x + factor c s.2 * y
  | .basic f, xs => f.apply xs
  | .power, [x,y] => x ^ y
  | .inv, [x] => x⁻¹
  | .leaky, [x] => if x < 0 then ctx.slope n * x else x
  | _, xs => ctx.scalar n xs

def boxProd (ext : Nat → Nat) : List Nat → Tensor ℝ → Tensor ℝ
  | [], f => f
  | l :: ls, f => fun p => ∏ k ∈ Finset.range (ext l), boxProd ext ls f (p.set l k)

def routed (ctx : Context) (n : Nat) (args : List (Tensor ℝ)) (p : Coord) : ℝ :=
  match ctx.route n p with
  | none => 0
  | some (j,q) => (args.getD j (fun _ => 0)) q

def groupCoord (ctx : Context) (n : Nat) (over : List Nat) (p q : Coord) : Coord :=
  fun l => if l ∈ over then ctx.groupAt n p q l else q l

def broadcastAt (ctx : Context) (n : Nat) (get : Nat → Tensor ℝ) (a : Nat) : Tensor ℝ :=
  fun p => get a (ctx.broadcast n a p)

def step (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) (s : Shift)
    (get : Nat → Tensor ℝ) (n : Nat) : Tensor ℝ :=
  let localEnv := {e with ext := ctx.ext n}
  match t.nd n with
  | .co _ name args => fun p => apply ctx n c s (function name (t.val n)) (args.map (broadcastAt ctx n get · p))
  | .ein .. => t.step localEnv (broadcastAt ctx n get) n
  | .sel _ _ a => ctx.select n (get a)
  | .table ls .. | .shape ls _ => fun p => e.leaf n (ls.map p)
  | .move _ es =>
    if t.nodeOk n then t.step localEnv get n else routed ctx n (es.map fun edge => get edge.1)
  | .red _ over a _ =>
    if t.tag n == .prod then boxProd (ctx.ext n) over (get a) else fun p =>
      let grouped := t.tag n == .group
      let ext := if grouped then ctx.groupSize n else ctx.ext n
      let at_ := if grouped then groupCoord ctx n over p else id
      t.step {e with ext} (fun j q => get j (at_ q)) n p
  | _ => t.step localEnv get n

def evaluate (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) (shifts : Nat → Shift) : Tensor ℝ :=
  build (fun _ => 0) (fun get n => step t ctx e c (shifts n) get n) t.term.nodes.size t.term.root

def eval (t : Diagram) (ctx : Context) (e : Env ℝ) : Tensor ℝ :=
  evaluate t ctx e 1 (fun _ => (0,0))

/-- Topological order, with a root on the wire. -/
structure Domain (t : Diagram) : Prop where
  root : t.term.root < t.term.nodes.size
  earlier : ∀ n < t.term.nodes.size, ∀ a ∈ (t.nd n).operands, a < n

@[simp] private lemma factor_zero (c : ℝ) : factor c 0 = 1 := by simp [factor]
@[simp] private lemma factor_one (c : ℝ) : factor c 1 = c := by simp [factor]

@[simp] lemma single_param (i : Nat) : (Slot.single (some i)).param = 0 := rfl

@[simp] lemma single_weight (i j : Nat) : (Slot.single (some i)).weight j = if j = i then 1 else 0 := by
  by_cases h : j < i + 1
  · simp [Slot.single, Slot.weight, List.getD_eq_getElem?_getD, h]
  · simp [Slot.single, Slot.weight, List.getD_eq_getElem?_getD, h]
    omega

private lemma pos {c : ℝ} (hc : 0 < c) (d : ℚ) : 0 < factor c d :=
  Real.rpow_pos_of_pos hc _

private lemma add {c : ℝ} (hc : 0 < c) (x y : ℚ) :
    factor c (x + y) = factor c x * factor c y := by
  simp [factor, Real.rpow_add hc]

private lemma sub {c : ℝ} (hc : 0 < c) (x y : ℚ) :
    factor c (x - y) = factor c x / factor c y := by
  simp [factor, Real.rpow_sub hc]

private lemma mul {c : ℝ} (hc : 0 < c) (x y : ℚ) :
    factor c (x * y) = (factor c x) ^ (y : ℝ) := by
  simp [factor, Real.rpow_mul hc.le]

private lemma rpow_scale {c : ℝ} (hc : 0 < c) (x : ℝ) (q : ℝ) :
    (c * x) ^ q = c ^ q * x ^ q := by
  rcases le_or_gt 0 x with hx|hx
  · exact Real.mul_rpow hc.le hx
  rw [Real.rpow_def_of_neg (mul_neg_of_pos_of_neg hc hx), Real.rpow_def_of_neg hx,
      Real.rpow_def_of_pos hc, Real.log_mul hc.ne' hx.ne, add_mul, Real.exp_add, mul_assoc]

/-- At each node the adjusted program is evaluated on the *original* input. -/
def Valid (c : ℝ) (a : Fact) (v w : Tensor ℝ) : Prop :=
  (∀ d, a.degree = some d → ∀ p, v p = factor c d * w p) ∧
  (∀ q, a.literal = some q → ∀ p, v p = q ∧ w p = q)

private lemma unary_sound (ctx : Context) (n : Nat) {c : ℝ} (hc : 0 < c)
    (f : Function) (x d : ℚ) (u : ℝ) (hd : (unary x f).degree = some d) :
    apply ctx n 1 (0,0) f [factor c x * u] =
      factor c d * apply ctx n c (unary x f).shift f [u] := by
  have hp := pos hc x
  have neg : factor c x * u < 0 ↔ u < 0 := by
    simpa using (show factor c x * u < factor c x * 0 ↔ u < 0 from mul_lt_mul_iff_right₀ hp)
  cases f with
  | basic f =>
    cases f <;> simp only [unary, known, fixed, Option.some.injEq] at hd
    all_goals try (split at hd <;> simp at hd; subst x d; simp [apply])
    all_goals subst d
    all_goals simp only [apply, Fn.apply, Ops.relu, Ops.sqrt_real]
    case neg => rw [mul_neg]
    case sq =>
      rw [mul hc, Rat.cast_ofNat, Real.rpow_two, sq]
      ring
    case sqrt =>
      rw [mul hc, Real.sqrt_mul hp.le]
      simp [Real.sqrt_eq_rpow]
    case rsqrt =>
      rw [mul hc, Real.sqrt_mul hp.le]
      simp [Real.sqrt_eq_rpow, Real.rpow_neg hp.le, div_eq_mul_inv, mul_comm]
    case relu => rw [mul_max_of_nonneg _ _ hp.le, mul_zero]
    case abs =>
      simp only [neg]
      split <;> simp
  | inv =>
    simp [unary, known] at hd
    subst d
    simp [apply, factor, Real.rpow_neg hc.le, mul_comm]
  | leaky =>
    simp [unary, known] at hd
    subst d
    simp only [apply, neg]
    split <;> ring
  | power | other =>
    simp [unary, fixed] at hd
    split at hd <;> simp [known] at hd
    subst x d
    simp [apply]

private lemma split_sound {c : ℝ} (hc : 0 < c) (x y d : ℚ) (u v : ℝ) :
    factor c x * u + factor c y * v =
      factor c d * (factor c (x-d) * u + factor c (y-d) * v) := by
  rw [sub hc, sub hc, mul_add, ← mul_assoc, ← mul_assoc (factor c d) (_ / _)]
  rw [mul_div_cancel₀ _ (pos hc d).ne', mul_div_cancel₀ _ (pos hc d).ne']

private lemma binary_sound (ctx : Context) (n : Nat) {c : ℝ} (hc : 0 < c)
    (f : Function) (dom : Bool) (a b : Fact) (x y d : ℚ) (u v : ℝ)
    (ha : ∀ q : ℚ, a.literal = some q → factor c x * u = q ∧ u = q)
    (hb : ∀ q : ℚ, b.literal = some q → factor c y * v = q ∧ v = q)
    (hd : (binary dom a b x y f).degree = some d) :
    apply ctx n 1 (0,0) f [factor c x * u, factor c y * v] =
      factor c d * apply ctx n c (binary dom a b x y f).shift f [u,v] := by
  cases f with
  | power =>
    simp only [binary] at hd
    split at hd
    · rename_i q hq
      simp [known] at hd
      subst d
      obtain ⟨h,h'⟩ := hb q hq
      simp only [apply]
      rw [h, h', mul hc, rpow_scale (pos hc x)]
    · simp only [fixed] at hd
      split_ifs at hd; simp [known] at hd
      subst x y d
      simp [apply]
  | basic f =>
    cases f <;> simp only [binary] at hd ⊢
    case add =>
      simp only [apply, factor_zero, one_mul, plus] at hd ⊢
      split_ifs at hd ⊢ <;> simp [known, splitAtDegree, equal] at hd
      all_goals try (split at hd <;> simp at hd)
      all_goals subst d
      · rename_i h
        simp [(ha 0 h).2, known]
      · rename_i _ h
        simp [(hb 0 h).2, known]
      all_goals try exact split_sound hc _ _ _ _ _
      · subst y
        simp [known, equal, mul_add]
    case mul =>
      simp [known] at hd
      subst d
      simp only [apply, Fn.apply, add hc]
      ring
    case div =>
      simp [known] at hd
      subst d
      simp only [apply, Fn.apply, sub hc]
      exact mul_div_mul_comm _ _ _ _
    case sub | max | min =>
      unfold equal at hd
      split at hd <;> simp [known] at hd
      subst y d
      simp [apply, Fn.apply, mul_sub, mul_max_of_nonneg _ _ (pos hc x).le,
        mul_min_of_nonneg _ _ (pos hc x).le]
    all_goals simp only [fixed] at hd
    all_goals split_ifs at hd; simp [known] at hd
    all_goals subst x y d; simp [apply]
  | inv | leaky | other =>
    simp only [binary, fixed] at hd
    split_ifs at hd; simp [known] at hd
    subst x y d
    simp [apply]

private lemma plain (ctx : Context) (n : Nat) (c : ℝ) (f : Function) (xs : List ℝ) :
    apply ctx n 1 (0,0) f xs = apply ctx n c (0,0) f xs := by
  unfold apply
  split <;> simp

private lemma not_literal (dom : Bool) (f : Function) (ds : Nat → Fact) (args : List Nat) :
    (coordinate dom f ds args).literal = none := by
  have u (x : ℚ) : (unary x f).literal = none := by
    unfold unary
    split <;> simp [known, fixed]
    split <;> rfl
  have b (a b : Fact) (x y : ℚ) : (binary dom a b x y f).literal = none := by
    unfold binary
    split <;> simp [known, plus, equal, fixed]
    all_goals split <;> first | rfl | split_ifs <;> rfl
  have i (args : List Nat) : (invariant ds args).literal = none := by
    unfold invariant
    split <;> rfl
  unfold coordinate
  split
  · split <;> simp [u]
  · split <;> simp [b]
  · split
    · unfold select
      split_ifs <;> simp [known, equal]
      split <;> rfl
    · exact i _
  · exact i _

private lemma invariant_sound (ctx : Context) (n : Nat) {c : ℝ} (f : Function) (ds : Nat → Fact)
    (v w : Nat → Tensor ℝ) (args : List Nat) (ih : ∀ a ∈ args, Valid c (ds a) (v a) (w a)) {d : ℚ}
    (hd : (invariant ds args).degree = some d) (p : Coord) :
    apply ctx n 1 (0,0) f (args.map (v · p)) =
      factor c d * apply ctx n c (invariant ds args).shift f (args.map (w · p)) := by
  unfold invariant at hd ⊢
  split at hd <;> simp [known] at hd
  rename_i h
  subst d
  have same : args.map (v · p) = args.map (w · p) := by
    refine List.map_congr_left fun a ha => ?_
    simpa using (ih a ha).1 0 (beq_iff_eq.mp (List.all_eq_true.mp h a ha)) p
  simp only [same, factor_zero, one_mul, h, ite_true]
  exact plain ctx n c f _

private lemma coordinate_sound (ctx : Context) (n : Nat) {c : ℝ} (hc : 0 < c)
    (dom : Bool) (f : Function) (ds : Nat → Fact) (v w : Nat → Tensor ℝ) (args : List Nat)
    (ih : ∀ a ∈ args, Valid c (ds a) (v a) (w a)) :
    Valid c (coordinate dom f ds args)
      (fun p => apply ctx n 1 (0,0) f (args.map (v · p)))
      (fun p => apply ctx n c (coordinate dom f ds args).shift f (args.map (w · p))) := by
  refine ⟨?_, by simp [not_literal]⟩
  intro d hd p
  unfold coordinate at hd ⊢
  split at hd
  · rename_i a
    cases hx : (ds a).degree with
    | none => simp [hx] at hd
    | some x =>
      simp only [hx] at hd
      simp only [List.map, (ih a (by simp)).1 _ hx p]
      exact unary_sound ctx n hc f x d _ hd
  · rename_i a b
    cases hx : (ds a).degree with
    | none => simp [hx] at hd
    | some x =>
      cases hy : (ds b).degree with
      | none => simp [hx, hy] at hd
      | some y =>
        have ha := ih a (by simp)
        have hb := ih b (by simp)
        simp only [hx, hy] at hd
        simp only [List.map, ha.1 x hx p, hb.1 y hy p]
        refine binary_sound ctx n hc f dom _ _ _ _ d _ _ ?_ ?_ hd
        · intro q hq
          rw [← ha.1 x hx p]
          exact ha.2 q hq p
        · intro q hq
          rw [← hb.1 y hy p]
          exact hb.2 q hq p
  · rename_i k a b
    split at hd
    · rename_i x y hk hx hy
      have hK := (ih k (by simp)).1 0 hk p
      have ha := ih a (by simp)
      have hb := ih b (by simp)
      simp only [factor_zero, one_mul] at hK
      simp only [List.map, hK, ha.1 x hx p, hb.1 y hy p]
      unfold select at hd ⊢
      by_cases h1 : (ds b).literal = some 0
      · simp only [h1, ite_true, known] at hd ⊢
        obtain rfl := Option.some.inj hd
        have := (hb.2 0 h1 p)
        simp only [apply, Fn.apply, this.2]
        split_ifs <;> simp
      · by_cases h2 : (ds a).literal = some 0
        · simp only [h1, h2, ite_true, ite_false, known] at hd ⊢
          obtain rfl := Option.some.inj hd
          have := (ha.2 0 h2 p)
          simp only [apply, Fn.apply, this.2]
          split_ifs <;> simp
        · simp only [h1, h2, ite_false] at hd ⊢
          unfold equal at hd ⊢
          by_cases h3 : x = y
          · subst h3
            simp only [ite_true, known, Option.some.injEq] at hd ⊢
            subst hd
            simp only [apply, Fn.apply]
            split_ifs <;> rfl
          · simp [h3] at hd
    · exact invariant_sound ctx n _ ds v w _ ih hd p
  · exact invariant_sound ctx n _ ds v w _ ih hd p

private lemma total_sound {c : ℝ} (hc : 0 < c) (ds : Nat → Fact) (v w : Nat → Tensor ℝ)
    (args : List Nat) (ih : ∀ a ∈ args, Valid c (ds a) (v a) (w a))
    (d : ℚ) (hd : total ds args = some d) (p : Coord) :
    prodList (args.map (v · p)) = factor c d * prodList (args.map (w · p)) := by
  simp only [prodList_eq]
  induction args generalizing d with
  | nil =>
    simp [total] at hd
    simp [← hd]
  | cons a as ind =>
    cases hx : (ds a).degree with
    | none => simp [total, hx] at hd
    | some x =>
      cases hy : total ds as with
      | none => simp [total, hx, hy] at hd
      | some y =>
        simp [total, hx, hy] at hd
        subst d
        simp only [List.map, List.prod_cons, (ih a (by simp)).1 _ hx, add hc,
          ind (fun m h => ih _ (List.mem_cons_of_mem _ h)) _ hy]
        ring

private lemma sum_scale (ext : Nat → Nat) (ls : List Nat) (v w : Tensor ℝ) (k : ℝ)
    (h : ∀ p, v p = k * w p) (p : Coord) : boxSum ext ls v p = k * boxSum ext ls w p := by
  rw [funext h, boxSum_mul_left ext ls (g := fun _ => k) (Reads.const _ fun _ => False) (by simp)]

private lemma max_scale (ext : Nat → Nat) (ls : List Nat) (v w : Tensor ℝ) {k : ℝ} (hk : 0 < k)
    (h : ∀ p, v p = k * w p) (p : Coord) : boxMax ext ls v p = k * boxMax ext ls w p := by
  induction ls generalizing p with
  | nil => exact h p
  | cons l ls ih =>
    rw [boxMax_cons, boxMax_cons]
    simp only [ih]
    generalize List.range (ext l) = ks
    generalize boxMax ext ls w (p.set l 0) = m
    induction ks generalizing m with
    | nil => rfl
    | cons a as ind =>
      simp only [List.map, List.foldl_cons, ← mul_max_of_nonneg _ _ hk.le, ind]

private lemma literal_real (q : ℚ) : (Term.ofRat q : ℝ) = q := by
  simp only [Term.ofRat, Ops.ofNat_real, Rat.cast_def, Nat.cast_natAbs, Int.cast_abs]
  split_ifs with h
  · rw [abs_of_neg (by exact_mod_cast h), neg_div, neg_neg]
  · rw [abs_of_nonneg (by exact_mod_cast not_lt.1 h)]

private lemma common_degree {xs : List (Option ℚ)} {d : ℚ} (h : common xs = some d) :
    ∀ x ∈ xs, x = some d := by
  unfold common at h
  split at h
  · split at h <;> simp_all
    assumption
  · contradiction

private lemma routed_sound (ctx : Context) (n : Nat) (es : List Movement)
    (v w : Nat → Tensor ℝ) (k : ℝ)
    (h : ∀ a ∈ es.map Prod.fst, ∀ p, v a p = k * w a p) (p : Coord) :
    routed ctx n (es.map fun edge => v edge.1) p = k * routed ctx n (es.map fun edge => w edge.1) p := by
  unfold routed
  split
  · simp
  · rename_i j q _
    simp only [List.getD, List.getElem?_map]
    cases he : es[j]? with
    | none => simp
    | some edge => exact h edge.1 (List.mem_map_of_mem (List.mem_of_getElem? he)) _

private lemma transfer_sound {t : Diagram} {e : Env ℝ}
    (ctx : Context) {c : ℝ} (hc : 0 < c) (i : Slot) (dom : Bool)
    (ds : Nat → Fact) (v w : Nat → Tensor ℝ) (n : Nat)
    (ih : ∀ a ∈ (t.nd n).operands, Valid c (ds a) (v a) (w a)) :
    Valid c (transfer t i dom ds n)
      (step t ctx (scale t i c e) 1 (0,0) v n)
      (step t ctx e c (transfer t i dom ds n).shift w n) := by
  have alignedIH (a : Nat) (ha : a ∈ (t.nd n).operands) :
      Valid c (ds a) (broadcastAt ctx n v a) (broadcastAt ctx n w a) :=
    ⟨fun d hd p => (ih a ha).1 d hd (ctx.broadcast n a p),
     fun q hq p => (ih a ha).2 q hq (ctx.broadcast n a p)⟩
  cases h : t.nd n <;> simp only [h, Node.operands] at ih alignedIH
  case co =>
    simpa only [step, transfer, h] using
      coordinate_sound ctx n hc dom _ ds (broadcastAt ctx n v) (broadcastAt ctx n w) _ alignedIH
  case ein ls args =>
    simp only [Valid, transfer, h, step, Valued.step]
    exact ⟨fun d hd => sum_scale _ _ _ _ _ (total_sound hc ds _ _ args alignedIH d hd), by simp⟩
  case input j ls =>
    simp [Valid, transfer, step, Valued.step, scale, h, known]
  case leaf ls =>
    cases hv : t.val n <;>
      simp [Valid, transfer, step, Valued.step, h, hv, scale, known, literal_real, parameter]
  case pred =>
    cases hv : t.val n <;> simp [Valid, transfer, step, h, known, Valued.step, hv]
  case stop ls a =>
    simp only [Valid, transfer, step, Valued.step, h]
    exact ⟨(ih a (by simp)).1, by simp⟩
  case sel ls along a =>
    simp only [transfer, step, h]
    split
    · rename_i h0
      have hw : v a = w a := funext fun p => by
        simpa using (ih a (by simp)).1 0 (beq_iff_eq.mp h0) p
      simp [Valid, known, hw]
    · simp [Valid]
  case red ls over a b =>
    simp only [transfer, step, h]
    cases hx : (ds a).degree with
    | none => simp [Valid]
    | some x =>
      have hw := (ih a (by simp)).1 x hx
      simp only [reduction]
      split
      · by_cases hz : x = 0
        · subst x
          have same : v a = w a := funext fun p => by simpa using hw p
          simp [Valid, fixed, known, same]
        · simp [Valid, fixed, hz]
      · cases hv : t.val n <;> try simp [Valid]
        rename_i how
        cases how <;> simp [known, Valued.step, h, hv]
        · exact fun p => sum_scale _ _ _ _ _ (fun _ => hw _) _
        · intro p
          rw [← mul_div_assoc]
          exact congrArg (· / _) (sum_scale _ _ _ _ _ (fun _ => hw _) _)
        · exact fun p => max_scale _ _ _ _ (pos hc _) (fun _ => hw _) _
  case move ls edges =>
    simp only [transfer, h]
    split
    · simp only [Valid, step, h]
      refine ⟨fun d hd p => ?_, by simp⟩
      have hw : ∀ a ∈ edges.map Prod.fst, ∀ q, v a q = factor c d * w a q := by
        intro a ha
        apply (ih a ha).1 d
        apply common_degree hd
        obtain ⟨edge, hm, rfl⟩ := List.mem_map.mp ha
        exact List.mem_map_of_mem hm
      split
      · rename_i ok
        rcases edges with _ | ⟨⟨a,axes,act⟩, _ | rest⟩ <;> simp [Valued.nodeOk, h] at ok
        simp only [Valued.step, h, readAt]
        split
        · exact hw a (by simp) _
        · simp
      · exact routed_sound ctx n edges _ _ _ hw p
    · simp [Valid]
  all_goals simp [Valid, transfer, step, h, known, Valued.step, scale, parameter]

private lemma transfer_congr (t : Diagram) (i : Slot) (dom : Bool) (n : Nat)
    (f g : Nat → Fact) (h : ∀ a ∈ (t.nd n).operands, f a = g a) :
    transfer t i dom f n = transfer t i dom g n := by
  unfold transfer
  split <;> simp_all [Node.operands]
  · rename_i args _
    have inv (as : List Nat) (sub : ∀ a ∈ as, a ∈ args) : invariant f as = invariant g as := by
      have same : (as.all fun a => (f a).degree == some 0) = (as.all fun a => (g a).degree == some 0) := by
        rw [Bool.eq_iff_iff, List.all_eq_true, List.all_eq_true]
        exact forall_congr' fun a => forall_congr' fun ha => by rw [h a (sub a ha)]
      simp only [invariant, same]
    unfold coordinate
    split
    · simp_all
    · simp_all
    · rename_i k a b _
      rw [inv [k, a, b] fun x hx => hx]
      simp_all
    · exact inv _ fun x hx => hx
  · rename_i args he
    clear he
    induction args with
    | nil => rfl
    | cons a as ih => simp [total, h a (by simp), ih (fun m hm => h m (by simp [hm]))]
  · rename_i es _
    have same : es.map (fun e => (f e.1).degree) = es.map (fun e => (g e.1).degree) :=
      List.map_congr_left fun (e : Movement) he => congrArg Fact.degree (h _ e.2.1 e.2.2 he)
    simp only [same]

private lemma step_congr (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) (s : Shift)
    (n : Nat) (f g : Nat → Tensor ℝ) (h : ∀ a ∈ (t.nd n).operands, f a = g a) :
    step t ctx e c s f n = step t ctx e c s g n := by
  have hs := t.step_congr {e with ext := ctx.ext n} n h
  have ha (a : Nat) (hmem : a ∈ (t.nd n).operands) : broadcastAt ctx n f a = broadcastAt ctx n g a := by
    unfold broadcastAt
    rw [h a hmem]
  have hb := t.step_congr {e with ext := ctx.ext n} n ha
  unfold step
  split <;> simp_all [Node.operands]
  · funext p
    exact congrArg _ (List.map_congr_left fun a hm => congrFun (ha a hm) p)
  · congr 2
    exact List.map_congr_left fun e he => h _ e.2.1 e.2.2 he
  · rename_i _ _ _ _ he
    simp [Valued.step, he, h]

private lemma profile_sound {t : Diagram} {e : Env ℝ} (ht : Domain t)
    (ctx : Context) {c : ℝ} (hc : 0 < c) (i : Slot) (dom : Bool) (p : Profile)
    (hp : profile t i dom = some p) :
    eval t ctx (scale t i c e) = factor c p.degree • evaluate t ctx e c (p.shifts.getD · (0,0)) := by
  let ds := fun n => (scan t i dom).getD n {}
  let v := build (fun _ => 0) (step t ctx (scale t i c e) 1 (0,0)) t.term.nodes.size
  let w := build (fun _ => 0) (fun get n => step t ctx e c (ds n).shift get n) t.term.nodes.size
  have inv (n : Nat) (hn : n < t.term.nodes.size) : Valid c (ds n) (v n) (w n) := by
    induction n using Nat.strong_induction_on with
    | h n ih =>
      have hd : ds n = transfer t i dom ds n :=
        build_eq ({} : Fact) (transfer t i dom) _ (fun m hm f g h =>
          transfer_congr _ _ _ _ f g fun a ha => h a (ht.earlier m hm a ha)) hn
      have stepEq (e' : Env ℝ) (k : ℝ) (s : Nat → Shift) :=
        build_eq (fun _ => 0) (fun get n => step t ctx e' k (s n) get n) t.term.nodes.size
          (fun m hm f g h => step_congr _ _ _ _ _ _ f g fun a ha => h a (ht.earlier m hm a ha)) hn
      have hv : v n = step t ctx (scale t i c e) 1 (0,0) v n :=
        stepEq _ 1 (fun _ => (0,0))
      have hw : w n = step t ctx e c (ds n).shift w n := stepEq e c (fun j => (ds j).shift)
      rw [hv, hw, hd]
      exact transfer_sound (t := t) (e := e) ctx hc i dom ds v w n fun a ha =>
        ih a (ht.earlier n hn a ha) (lt_trans (ht.earlier n hn a ha) hn)
  change ((ds t.term.root).degree.bind fun x => some (Profile.mk x ((scan t i dom).map (·.shift)))) = some p at hp
  cases hd : (ds t.term.root).degree with
  | none => simp [hd] at hp
  | some d =>
    simp [hd] at hp
    subst p
    have hs : (fun n => ((scan t i dom).map (·.shift)).getD n (0,0)) = fun n => (ds n).shift := by
      funext n
      simp only [Array.getD_eq_getD_getElem?, Array.getElem?_map, ds]
      cases (scan t i dom)[n]? <;> rfl
    simp only [hs]
    exact funext ((inv _ ht.root).1 d hd)

private lemma unshifted (t : Diagram) (ctx : Context) (e : Env ℝ) (c : ℝ) :
    evaluate t ctx e c (fun _ => (0,0)) = eval t ctx e := by
  have hs : step t ctx e c (0,0) = step t ctx e 1 (0,0) := by
    funext get n
    unfold step
    split <;> try rfl
    funext p
    exact (plain ctx n c _ _).symm
  simp only [eval, evaluate, hs]

/-- On TermEval's vocabulary the extended real denotation is its eval.
    Neither new reduction (grouped or product) occurs in that vocabulary. -/
theorem eval_agrees {t : Diagram} (ht : t.evaluable)
    (htags : ∀ n < t.term.nodes.size, t.tag n ≠ .group ∧ t.tag n ≠ .prod)
    (ctx : Context) (e : Env ℝ) (grid : ctx.ext = fun _ => e.ext)
    (shared : ctx.broadcast = fun _ _ => id) : eval t ctx e = t.eval e := by
  have hs (n : Nat) (hn : n < t.term.nodes.size) (get : Nat → Tensor ℝ) :
      step t ctx e 1 (0,0) get n = t.step e get n := by
    have ok := (t.evaluable_node ht hn).1
    have halign : broadcastAt ctx n get = get := by funext a p; simp [broadcastAt, shared]
    simp only [step, grid, halign]
    split <;> try rfl
    · rename_i ls name args he
      simp only [Valued.step, he]
      cases hf : Fn.ofName name with
      | none => simp [Valued.nodeOk, he, hf] at ok
      | some f =>
        funext p
        simp only [function, hf]
        generalize args.map (get · p) = xs
        cases f <;> try rfl
        rcases xs with _ | ⟨x, _ | ⟨y, _ | ys⟩⟩ <;> simp [apply, Fn.apply]
    · rename_i he
      simp [Valued.nodeOk, he] at ok
    · rename_i he
      simp [Valued.nodeOk, he] at ok
    · rename_i he
      simp [Valued.nodeOk, he] at ok
    · rw [ite_eq_left ok]
    · have h1 : (t.tag n == .group) = false := by
        cases h : t.tag n <;> first | rfl | exact absurd h (htags n hn).1
      have h2 : (t.tag n == .prod) = false := by
        cases h : t.tag n <;> first | rfl | exact absurd h (htags n hn).2
      simp only [h1, h2, Bool.false_eq_true, ite_false, id]
  have same (ns : List Nat) (hn : ∀ n ∈ ns, n < t.term.nodes.size) (vs : Array (Tensor ℝ)) :
      ns.foldl (fun ds n => ds.push (step t ctx e 1 (0,0) (ds.getD · (fun _ => 0)) n)) vs =
      ns.foldl (fun ds n => ds.push (t.step e (ds.getD · (fun _ => 0)) n)) vs := by
    induction ns generalizing vs with
    | nil => rfl
    | cons n ns ih =>
      rw [List.foldl_cons, List.foldl_cons, hs n (hn n (by simp))]
      exact ih (fun a ha => hn a (by simp [ha])) _
  exact congrArg (fun vs => vs.getD t.term.root (fun _ => 0))
    (same (List.range _) (fun _ h => List.mem_range.mp h) #[])

/-- A free ray (`Slot`), everything it does not scale and all draws fixed. -/
theorem exact_sound {t : Diagram} {e : Env ℝ} (ht : Domain t)
    (ctx : Context) {i : Slot} {d : ℚ} (h : read t i = some (.exact d)) {c : ℝ} (hc : 0 < c) :
    eval t ctx (scale t i c e) = c ^ (d : ℝ) • eval t ctx e := by
  cases ha : profile t i false with
  | none => simp [read, ha] at h
  | some a =>
    by_cases hz : a.shifts.all (· == (0,0))
    · simp [-Array.all_eq_true, read, ha, hz] at h
      subst d
      have hs : (fun n => a.shifts.getD n (0,0)) = fun _ => (0,0) := by
        funext n
        simp only [Array.all_eq_true] at hz
        by_cases hn : n < a.shifts.size
        · simpa [Array.getD_eq_getD_getElem?, hn] using hz n hn
        · simp [Array.getD_eq_getD_getElem?, hn]
      have hp := profile_sound (e := e) ht ctx hc i false a ha
      rw [hs, unshifted] at hp
      exact hp
    · cases hb : profile t i true <;> simp [-Array.all_eq_true, read, ha, hz, hb] at h

/-- At s + ε with s of degree x, the two expressions are
    c^x (s + c^(-x) ε) and c^0 (c^x s + ε). Shifts compose through the DAG. -/
theorem floor_sound {t : Diagram} {e : Env ℝ} (ht : Domain t)
    (ctx : Context) {i : Slot} {a b : Profile} (h : read t i = some (.floor a b))
    {c : ℝ} (hc : 0 < c) :
    ∀ p ∈ [a,b], eval t ctx (scale t i c e) =
      c ^ (p.degree : ℝ) • evaluate t ctx e c (p.shifts.getD · (0,0)) := by
  cases ha : profile t i false with
  | none => simp [read, ha] at h
  | some u =>
    by_cases hz : u.shifts.all (· == (0,0))
    · simp [-Array.all_eq_true, read, ha, hz] at h
    · cases hb : profile t i true <;> simp [-Array.all_eq_true, read, ha, hz, hb] at h
      obtain ⟨rfl,rfl⟩ := h
      intro p hp
      simp at hp
      rcases hp with rfl | rfl
      · exact profile_sound (e := e) ht ctx hc i false _ ha
      · exact profile_sound (e := e) ht ctx hc i true _ hb

private lemma max_congr (ext : Nat → Nat) (ls : List Nat) (f g : Tensor ℝ) (p : Coord)
    (h : ∀ q : Coord, (∀ l, l ∉ ls → q l = p l) → f q = g q) :
    boxMax ext ls f p = boxMax ext ls g p := by
  induction ls generalizing p with
  | nil => exact h p fun _ _ => rfl
  | cons l ls ih =>
    have key (k : Nat) : boxMax ext ls f (p.set l k) = boxMax ext ls g (p.set l k) := by
      refine ih _ fun q hq => h q fun m hm => ?_
      simp only [List.mem_cons, not_or] at hm
      rw [hq m hm.2, Coord.set_ne _ _ hm.1]
    rw [boxMax_cons, boxMax_cons, key 0]
    congr 1
    exact List.map_congr_left fun k _ => key k

/-- Arbitrary changes outside the fibre of p, and division by one positive
    radius inside, preserve the value at p. Taking r to be the nonzero row
    RMS gives the restriction to the unit sphere; no bounds on it follow. -/
theorem ray_sound {t : Diagram} {e : Env ℝ} (ht : Domain t) (ctx : Context)
    {i : Nat} {keep : List Nat} (h : ray t i keep) (p : Coord) {r : ℝ} (hr : 0 < r)
    (fixed : ∀ n a q l, l ∈ keep → ctx.broadcast n a q l = q l)
    (x : List Nat → ℝ)
    (hx : ∀ q : Coord, (∀ l ∈ keep, q l = p l) →
      x ((t.nd t.term.root).labels.map q) = e.input i ((t.nd t.term.root).labels.map q) / r) :
    eval t ctx {e with input := fun j => if j = i then x else e.input j} p = eval t ctx e p := by
  simp only [ray, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨_, localNodes⟩, hd⟩ := h
  have hz : read t (.single (some i)) = some (.exact 0) := by
    split at hd <;> simp_all only [beq_iff_eq, Bool.false_eq_true]
  have he := exact_sound (e := e) ht ctx hz (inv_pos.mpr hr)
  simp only [Rat.cast_zero, Real.rpow_zero, one_smul] at he
  rw [← he]
  let u := {e with input := fun j => if j = i then x else e.input j}
  let v := scale t (.single (some i)) r⁻¹ e
  let values := fun z => build (fun _ => 0) (step t ctx z 1 (0,0)) t.term.nodes.size
  have same (n : Nat) (hn : n < t.term.nodes.size) (q : Coord) (hq : ∀ l ∈ keep, q l = p l) :
      values u n q = values v n q := by
    induction n using Nat.strong_induction_on generalizing q with
    | h n ih =>
      have ind (a : Nat) (ha : a ∈ (t.nd n).operands) :=
        ih a (ht.earlier n hn a ha) (lt_trans (ht.earlier n hn a ha) hn)
      have eqn (z : Env ℝ) : values z n = step t ctx z 1 (0,0) (values z) n :=
        build_eq (fun _ => 0) (step t ctx z 1 (0,0)) t.term.nodes.size
          (fun m hm f g h => step_congr _ _ _ _ _ _ f g fun a ha => h a (ht.earlier m hm a ha)) hn
      rw [eqn u, eqn v]
      have ok := localNodes n hn
      cases hnode : t.nd n <;> simp only [withinRow, hnode, Node.operands, Bool.false_eq_true] at ok ind
      case input j ls =>
        by_cases hij : j = i
        · subst j
          simp at ok
          simp [step, hnode, Valued.step, u, v, scale, ok, hx q hq, div_eq_inv_mul]
        · simp [step, hnode, Valued.step, u, v, scale, hij]
      case co =>
        simp only [step, hnode]
        exact congrArg _ (List.map_congr_left fun a ha =>
          ind a ha (ctx.broadcast n a q) fun l hl => (fixed n a q l hl).trans (hq l hl))
      case stop _ a => simpa only [step, hnode, Valued.step] using ind a (by simp) q hq
      case red _ over a _ =>
        simp only [Bool.and_eq_true] at ok
        have tag : (t.tag n == .prod) = false := by
          have hne : (!(t.tag n == .prod)) = true := ok.1
          simpa using hne
        let route := if t.tag n == .group then groupCoord ctx n over q else id
        let ext := if t.tag n == .group then ctx.groupSize n else ctx.ext n
        have inside (z : Coord) (hz : ∀ l, l ∉ over → z l = q l) :
            values u a (route z) = values v a (route z) := by
          refine ind a (by simp) _ fun l hl => ?_
          have hn : l ∉ over := by
            intro hm
            have := List.all_eq_true.mp ok.2 l hm
            simp [hl] at this
          have hr : route z l = z l := by
            unfold route
            split <;> simp [groupCoord, hn]
          exact hr.trans ((hz l hn).trans (hq l hl))
        have hs := boxSum_congr ext over (f := fun z => values u a (route z))
          (g := fun z => values v a (route z)) q (fun z hz _ => inside z hz)
        have hm := max_congr ext over (fun z => values u a (route z)) (fun z => values v a (route z)) q inside
        cases hv : t.val n <;> simp only [step, tag, Bool.false_eq_true, ite_false, Valued.step, hnode, hv]
        rename_i how
        cases how
        · exact hs
        · exact congrArg (· / _) hs
        · exact hm
      all_goals first | contradiction | simp [step, hnode, Valued.step, u, v, scale]
  exact same _ ht.root p fun _ _ => rfl

namespace Row

def Holds (site : Nat → Nat → Prop) (x : ℝ) (M : Nat → Nat → ℝ) (v : ℝ) : Form → Prop
  | .unknown => True
  | .input => v = x
  | .mag p => v = |x| ^ p
  | .lit q => v = q
  | .stat i p e a => (0 ≤ e ∧ site i p) ∧ v = (M i p + e) ^ (a : ℝ)
  | .ratio i p e a => (0 ≤ e ∧ site i p) ∧ v = x * (M i p + e) ^ (a : ℝ)

variable {S : Nat → Nat → Prop} {x u v : ℝ} {M : Nat → Nat → ℝ} {a b : Form}

private lemma raised (hM : ∀ i p, 0 ≤ M i p) (h : Holds S x M u a) (q : ℚ) :
    Holds S x M (u ^ (q : ℝ)) (raiseTo q a) := by
  cases a <;> simp only [Holds] at h <;> simp only [raiseTo]
  case input =>
    split_ifs with k
    · rw [h]
      nth_rw 1 [k.2]
      simp only [Holds, Rat.cast_natCast, Real.rpow_natCast, pow_mul, sq_abs]
    · trivial
  case mag =>
    split_ifs with k
    · rw [h]
      nth_rw 1 [k.2]
      simp only [Holds, Rat.cast_natCast, Real.rpow_natCast, pow_mul]
    · trivial
  case stat i p e r =>
    split_ifs <;> try trivial
    refine ⟨h.1, ?_⟩
    rw [h.2, Rat.cast_mul, Real.rpow_mul (add_nonneg (hM i p) (by exact_mod_cast h.1.1))]
  all_goals trivial

private lemma one_sound (hM : ∀ i p, 0 ≤ M i p) (h : Holds S x M u a)
    (ctx : Context) (n : Nat) (f : Function) :
    Holds S x M (apply ctx n 1 (0,0) f [u]) (one a f) := by
  cases f with
  | basic f =>
    cases f <;> try exact True.intro
    case sq => simpa [apply, one, Fn.apply, sq] using raised hM h 2
    case sqrt => simpa [apply, one, Fn.apply, Ops.sqrt_real, Real.sqrt_eq_rpow] using raised hM h (1/2)
    case rsqrt =>
      cases a <;> try exact True.intro
      case stat i p e r =>
        have he : 0 ≤ M i p + (e : ℝ) := add_nonneg (hM i p) (by exact_mod_cast h.1.1)
        have hu : 0 ≤ u := by
          rw [h.2]
          exact Real.rpow_nonneg he _
        simpa [apply, one, Fn.apply, Ops.sqrt_real, Real.sqrt_eq_rpow, Real.rpow_neg hu]
          using raised hM h (-(1/2))
      all_goals
        simp only [one, raiseTo]
        split_ifs with hk
      all_goals try trivial
      all_goals exact absurd hk.2 (ne_of_lt ((show -(1/2 : ℚ) < 0 by norm_num).trans_le (Nat.cast_nonneg _)))
    case abs =>
      cases a <;> simp [Holds, apply, one, Fn.apply] at h ⊢
      · rw [h]
        split <;> rename_i hx
        · exact (abs_of_neg hx).symm
        · exact (abs_of_nonneg (le_of_not_gt hx)).symm
      · rw [h, ite_eq_right (not_lt.mpr (pow_nonneg (abs_nonneg _) _))]
  | inv =>
    simpa [apply, one, Real.rpow_neg_one] using raised hM h (-1)
  | _ => trivial

private lemma times_sound (h : Holds S x M u a) (k : Holds S x M v b) :
    Holds S x M (u * v) (times a b) := by
  cases a <;> cases b <;> simp [times, Holds] at h k ⊢
  all_goals simp_all [pow_add, sq, mul_comm]

private lemma plus_sound (h : Holds S x M u a) (k : Holds S x M v b) :
    Holds S x M (u + v) (plus a b) := by
  cases a <;> cases b <;> simp only [plus, Holds] at h k ⊢ <;> try trivial
  all_goals split_ifs <;> simp_all [add_comm]

private lemma two_sound (hM : ∀ i p, 0 ≤ M i p) (h : Holds S x M u a) (k : Holds S x M v b)
    (ctx : Context) (n : Nat) (f : Function) :
    Holds S x M (apply ctx n 1 (0,0) f [u,v]) (two a b f) := by
  cases f with
  | basic f =>
    cases f <;> try exact True.intro
    case mul => exact times_sound h k
    case add => simpa [apply, two] using plus_sound h k
    case div =>
      cases a <;> cases b <;> simp only [two, Holds] at h k ⊢
      try trivial
      rename_i i p e r
      have he : 0 ≤ M i p + (e : ℝ) := add_nonneg (hM i p) (by exact_mod_cast k.1.1)
      exact ⟨k.1, by simp [apply, Fn.apply, h, k.2, Real.rpow_neg he, div_eq_mul_inv]⟩
  | power =>
    cases b <;> try exact True.intro
    rename_i q
    change v = (q : ℝ) at k
    rw [k]
    exact raised hM h q
  | _ => trivial

def entry (t : Diagram) (e : Env ℝ) (c : Coord) : ℝ :=
  e.input 0 ((t.nd t.term.root).labels.map c)

def mean (t : Diagram) (ctx : Context) (e : Env ℝ) (axes : List Nat) (c : Coord) (n p : Nat) : ℝ :=
  boxSum (ctx.ext n) axes (fun z => |entry t e z| ^ p) c / (Valued.count (ctx.ext n) axes : ℝ)

private lemma nonneg (t : Diagram) (ctx : Context) (e : Env ℝ) (axes : List Nat) (c : Coord) (n p : Nat) :
    0 ≤ mean t ctx e axes c n p := by
  refine div_nonneg ?_ (Nat.cast_nonneg _)
  induction axes generalizing c with
  | nil => exact pow_nonneg (abs_nonneg _) _
  | cons l axes ih =>
    rw [boxSum_cons]
    exact Finset.sum_nonneg fun _ _ => ih _

private lemma congr (t : Diagram) (axes : List Nat) (n : Nat) (f g : Nat → Form)
    (h : ∀ a ∈ (t.nd n).operands, f a = g a) : transfer t axes f n = transfer t axes g n := by
  cases hd : t.nd n <;> simp only [transfer, hd, Node.operands] at h ⊢ <;> try rfl
  case red => rw [h _ (by simp)]
  case co _ _ args =>
    match args with
    | [a] => simp [h a (by simp)]
    | [a,b] => simp [h a (by simp), h b (by simp)]
    | [] | _ :: _ :: _ :: _ => rfl

/-- Actual intermediate values before any pullback: not just a mean of the same size. -/
def Statistic (t : Diagram) (ctx : Context) (e : Env ℝ) (axes : List Nat) (site p : Nat) : Prop :=
  let v := build (fun _ => 0) (step t ctx e 1 (0,0)) t.term.nodes.size
  ∃ ls a flag, t.nd site = .red ls axes a flag ∧ t.val site = .how .mean ∧ t.tag site = .none ∧
    (∀ z, v a z = |entry t e z| ^ p) ∧ ∀ z, v site z = mean t ctx e axes z site p

/-- Each row operator uses ordinary named broadcasting: operands inherit
    the current coordinate and simply ignore the labels they lack. -/
theorem read_sound {t : Diagram} (ht : Domain t) (ctx : Context) (e : Env ℝ)
    (fixed : ∀ n a c, ctx.broadcast n a c = c)
    {axes : List Nat} {site p : Nat} {eps : ℚ} (h : read t axes = some (site,p,eps)) (c : Coord) :
    0 < p ∧ 0 ≤ eps ∧ Statistic t ctx e axes site p ∧ eval t ctx e c =
      entry t e c * (mean t ctx e axes c site p + eps) ^ (-(1/(p:ℝ))) := by
  let ds := fun n => (scan t axes).getD n .unknown
  let values := build (fun _ => 0) (step t ctx e 1 (0,0)) t.term.nodes.size
  have inv (n : Nat) (hn : n < t.term.nodes.size) (z : Coord) :
      Holds (Statistic t ctx e axes) (entry t e z) (mean t ctx e axes z) (values n z) (ds n) := by
    induction n using Nat.strong_induction_on generalizing z with
    | h n ih =>
      have hd : ds n = transfer t axes ds n :=
        build_eq Form.unknown (transfer t axes) _ (fun m hm f g eq =>
          congr _ _ _ f g fun a ha => eq a (ht.earlier m hm a ha)) hn
      have hv : values n = step t ctx e 1 (0,0) values n :=
        build_eq (fun _ => 0) (step t ctx e 1 (0,0)) _ (fun m hm f g eq =>
          step_congr _ _ _ _ _ _ f g fun a ha => eq a (ht.earlier m hm a ha)) hn
      have get (a : Nat) (ha : a ∈ (t.nd n).operands) :=
        ih a (ht.earlier n hn a ha) (lt_trans (ht.earlier n hn a ha) hn)
      rw [hd, hv]
      cases he : t.nd n <;> simp only [he, Node.operands, transfer, step] at get ⊢ <;> try trivial
      case input i ls =>
        split
        · rename_i h
          simp [Holds, Valued.step, he, h.1, h.2, entry]
        · trivial
      case leaf =>
        cases val : t.val n <;> simp [Holds, Valued.step, he, val, literal_real]
      case co _ name args =>
        match args with
        | [a] =>
          simpa [broadcastAt, fixed] using one_sound (nonneg t ctx e axes z) (get a (by simp) z)
            ctx n (function name (t.val n))
        | [a,b] =>
          simpa [broadcastAt, fixed] using two_sound (nonneg t ctx e axes z) (get a (by simp) z)
            (get b (by simp) z) ctx n (function name (t.val n))
        | [] | _ :: _ :: _ :: _ => trivial
      case red ls over a flag =>
        by_cases hc : over = axes ∧ t.tag n = .none
        · rw [ite_eq_left hc]
          rcases hc with ⟨rfl, htag⟩
          simp only [htag]
          cases hm : t.val n <;> try trivial
          case how how =>
            cases how <;> try trivial
            cases hp : ds a <;> try trivial
            rename_i k
            have ha : values a = fun y => |entry t e y| ^ k := funext fun y => by
              simpa [hp, Holds] using get a (by simp) y
            have avg (y : Coord) : values n y = mean t ctx e over y n k := by
              rw [hv]
              simp [step, htag, Valued.step, he, hm, ha, mean, Ops.ofNat_real,
                show (Extra.none == Extra.prod) = false from rfl, show (Extra.none == Extra.group) = false from rfl]
            have site : Statistic t ctx e over n k :=
              ⟨ls, a, flag, he, hm, htag, congrFun ha, avg⟩
            simp [Holds, site, Valued.step, he, hm, ha, mean, Ops.ofNat_real,
              show (Extra.none == Extra.prod) = false from rfl, show (Extra.none == Extra.group) = false from rfl]
        · rw [ite_eq_right hc]
          trivial
  have hr := inv t.term.root ht.root c
  unfold read result at h
  change Holds _ _ _ _ ((scan t axes).getD t.term.root .unknown) at hr
  split at h <;> try contradiction
  rename_i i k r q hd
  rw [hd] at hr
  split at h <;> try contradiction
  rename_i ok
  simp at h
  obtain ⟨rfl,rfl,rfl⟩ := h
  exact ⟨ok.1, hr.1.1, hr.1.2, by simpa [ok.2, eval, evaluate, values] using hr.2⟩

open MeasureTheory

variable {Ω : Type} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]

private lemma powers {i j : Nat} (hi : 0 < i) (hij : i ≤ j) {f : Ω → ℝ}
    (ui : Integrable (fun z => |f z| ^ i) μ) (uj : Integrable (fun z => |f z| ^ j) μ) :
    (∫ z, |f z| ^ i ∂μ) ^ ((j:ℝ) / i) ≤ ∫ z, |f z| ^ j ∂μ := by
  have h : (0:ℝ) < i := by exact_mod_cast hi
  have he : (1:ℝ) ≤ (j:ℝ) / i := by
    rw [le_div_iff₀ h, one_mul]
    exact_mod_cast hij
  have eq (z : Ω) : (|f z| ^ i) ^ ((j:ℝ) / i) = |f z| ^ j := by
    rw [← Real.rpow_natCast_mul (abs_nonneg _), mul_div_cancel₀ _ h.ne', Real.rpow_natCast]
  rw [← show (fun z => (|f z| ^ i) ^ ((j:ℝ) / i)) = fun z => |f z| ^ j from funext eq]
  exact (convexOn_rpow he).map_integral_le
    (continuous_id.rpow_const (fun _ => Or.inr (by positivity))).continuousOn isClosed_Ici
    (ae_of_all _ fun z => Set.mem_Ici.2 (pow_nonneg (abs_nonneg _) _)) ui
    (by simpa only [Function.comp_def, eq] using uj)

/-- For a uniformly sampled entry (row and data included), any declared
    lower/upper RMS evidence gives these sides of the actual absolute
    moment. The rational returned is the exact threshold ratio. -/
theorem bound_sound {p : Nat} {b eps r : ℚ} {lo hi lower upper : Bool}
    (reply : bound p eps b lo hi = some (lower,upper,r))
    (f : Ω → ℝ) (u : Integrable (fun z => |f z| ^ 2) μ) (v : Integrable (fun z => |f z| ^ p) μ)
    (hl : lo → (b : ℝ)^2 ≤ ∫ z, |f z| ^ 2 ∂μ)
    (hh : hi → (∫ z, |f z| ^ 2 ∂μ) ≤ (b : ℝ)^2) :
    0 < r ∧ (r : ℝ) * (b : ℝ)^p = eps ∧
    (lower → (b : ℝ)^p ≤ ∫ z, |f z| ^ p ∂μ) ∧
    (upper → (∫ z, |f z| ^ p ∂μ) ≤ (b : ℝ)^p) := by
  unfold bound at reply
  split at reply <;> try contradiction
  rename_i h
  rcases h with ⟨hp, _, he, hb⟩
  have hb' : (0:ℝ) < b := by exact_mod_cast hb
  have hp' : (0:ℝ) < p := by exact_mod_cast hp
  simp only [Option.some.injEq, Prod.mk.injEq] at reply
  obtain ⟨rfl,rfl,rfl⟩ := reply
  refine ⟨div_pos he (pow_pos hb _), ?_, ?_, ?_⟩
  · rw [Rat.cast_div, Rat.cast_pow, div_mul_cancel₀ _ (pow_pos hb' _).ne']
  · simp only [Bool.and_eq_true, decide_eq_true_eq]
    rintro ⟨l, big⟩
    have le := (Real.rpow_le_rpow (sq_nonneg _) (hl l) (show (0:ℝ) ≤ p / (↑(2:Nat):ℝ) by positivity)).trans
      (powers (by decide) big u v)
    rwa [← Real.rpow_natCast_mul hb'.le, mul_div_cancel₀ _ (by norm_num : (↑(2:Nat):ℝ) ≠ 0),
      Real.rpow_natCast] at le
  · simp only [Bool.and_eq_true, decide_eq_true_eq]
    rintro ⟨h, small⟩
    have le := (powers hp small v u).trans (hh h)
    apply (Real.rpow_le_rpow_iff (integral_nonneg fun _ => pow_nonneg (abs_nonneg _) _)
      (pow_pos hb' _).le (show 0 < (↑(2:Nat):ℝ) / p by positivity)).mp
    rwa [← Real.rpow_natCast_mul hb'.le, mul_div_cancel₀ _ hp'.ne', Real.rpow_natCast]

end Row

/-- Every joint ray is one `read` decides exact, at its degree. -/
theorem joint_exact {t : Diagram} {arity : Nat} {allowed : List Nat} {s : Slot} {d : ℚ}
    (h : (s, d) ∈ joint t arity allowed) : read t s = some (.exact d) := by
  obtain ⟨s', -, hs⟩ := List.mem_filterMap.mp h
  split at hs
  · rename_i hr
    simp only [Option.some.injEq, Prod.mk.injEq] at hs
    obtain ⟨rfl, rfl⟩ := hs
    exact hr
  · simp at hs

/-- Exact rays compose: scaling along each by its own factor multiplies the value by their powers. -/
theorem joint_sound {t : Diagram} {e : Env ℝ} (ht : Domain t) (ctx : Context)
    (rays : List (Slot × ℚ × ℝ)) (h : ∀ r ∈ rays, read t r.1 = some (.exact r.2.1) ∧ 0 < r.2.2) :
    eval t ctx (rays.foldr (fun r e => scale t r.1 r.2.2 e) e) =
      (rays.map fun r => r.2.2 ^ (r.2.1 : ℝ)).prod • eval t ctx e := by
  induction rays with
  | nil => simp
  | cons r rs ih =>
    obtain ⟨hr, hc⟩ := h r (by simp)
    simp only [List.foldr_cons, List.map_cons, List.prod_cons]
    rw [exact_sound ht ctx hr hc, ih fun r' hr' => h r' (by simp [hr']), smul_smul]

end TensorEngine.Core.Degree
