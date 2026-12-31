/- Each normal form denotes a value and a tangent, its node's inside the node's box (a broadcast reads 0 outside).
   TermEval's sweep invariant transposes tangent equality, without assuming differentiability or excluding zero
   divisors. -/
import TensorEngine.Core.Canonical
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.Term.Canonical
open TensorEngine.Ops
noncomputable section

abbrev Jet := Tensor ℝ × Tensor ℝ

def single (f : Fn) (x : Jet) : Jet :=
  (fun c => f.apply [x.1 c], fun c => f.partial 0 [x.1 c] * x.2 c)

def double (f : Fn) (x y : Jet) : Jet :=
  (fun c => f.apply [x.1 c, y.1 c], fun c =>
    f.partial 0 [x.1 c, y.1 c] * x.2 c + f.partial 1 [x.1 c, y.1 c] * y.2 c)

def opFn : Op → Fn
  | .plus => .add
  | .times => .mul
  | .lo => .min
  | .hi => .max

def literal (q : ℚ) : Jet := (fun _ => q, fun _ => 0)

def recip (x : Jet) : Jet := double .div (literal 1) x

variable (e : Env ℝ) (d : Dir)

def reduce (ls : List Nat) (x : Jet) : How → Jet
  | .sum => (boxSum e.ext ls x.1, boxSum e.ext ls x.2)
  | .mean =>
    let k : ℝ := Scalar.ofNat (Valued.count e.ext ls)
    (fun c => boxSum e.ext ls x.1 c / k, fun c => boxSum e.ext ls x.2 c / k)
  | .max =>
    let w := winners e.ext ls x.1
    (boxMax e.ext ls x.1, fun c => boxSum e.ext ls (fun p => x.2 p * w p) c / boxSum e.ext ls w c)

def denote : Form → Jet
  | .input i ls => (fun c => e.input i (ls.map c), fun c => d.input i (ls.map c))
  | .param n ls => (fun c => e.leaf n (ls.map c), fun c => d.leaf n (ls.map c))
  | .lit q => literal q
  | .unary u a _ => match u with
    | .root => single .sqrt (denote a)
    | .inv => recip (denote a)
    | .reduce h ls => reduce e ls (denote a) h
  | .binary op a b _ => double (opFn op) (denote a) (denote b)

lemma comm_ok (op : Op) (a b : Form) :
    denote e d (comm op a b) = double (opFn op) (denote e d a) (denote e d b) := by
  unfold comm
  split
  · rfl
  · cases op <;> simp [ordered, denote, double, opFn, Fn.apply, Fn.partial, add_comm, mul_comm, max_comm, min_comm]

lemma scale_ok (a : Form) (q : ℚ) :
    denote e d (scale a q) = double .mul (denote e d a) (literal q) := by
  have one : ∀ x : Jet, double .mul x (literal 1) = x := fun x => by simp [double, literal, Fn.apply, Fn.partial]
  unfold scale
  split_ifs with hq
  · rw [hq, one]
  split
  · simp [denote, double, Fn.apply, Fn.partial, literal]
  · rename_i x p _
    have two : double .mul (double .mul (denote e d x) (literal p)) (literal q) =
        double .mul (denote e d x) (literal (p * q)) := by
      simp [double, literal, Fn.apply, Fn.partial, mul_assoc, mul_comm]
    change _ = double .mul (double .mul (denote e d x) (literal p)) (literal q)
    rw [two]
    split_ifs with hpq
    · rw [hpq, one]
    · rfl
  · rfl

lemma times_ok (a b : Form) :
    denote e d (times a b) = double .mul (denote e d a) (denote e d b) := by
  unfold times
  split
  · simp [scale_ok, denote, double, Fn.apply, Fn.partial, mul_comm, literal]
  · exact scale_ok _ _ _ _
  · exact comm_ok _ _ .times _ _

lemma inverse_ok (a : Form) : denote e d (inverse a) = recip (denote e d a) := by
  unfold inverse
  split
  · simp [denote, recip, double, Fn.apply, Fn.partial, literal]
  · rfl

lemma root_inv (x : Jet) : recip (single .sqrt x) = single .rsqrt x := by
  simp [recip, double, single, Fn.apply, Fn.partial, literal, ofNat_real]
  funext c
  rcases le_or_gt (x.1 c) 0 with h|h
  · simp [Real.sqrt_eq_zero_of_nonpos h]
  · conv_rhs => rw [← Real.sq_sqrt h.le]
    rw [Real.sqrt_sq (Real.sqrt_nonneg _)]
    simp only [div_eq_mul_inv, mul_inv_rev]
    ring

lemma one_ok {f : Fn} {a z : Form} (h : one a f = some z) :
    denote e d z = single f (denote e d a) := by
  cases f <;> simp [one] at h <;> subst z
  all_goals first
    | rfl
    | exact root_inv _
    | simp [scale_ok, times_ok, literal, double, single, Fn.apply, Fn.partial, ofNat_real, two_mul, add_mul]

lemma two_ok {f : Fn} {a b z : Form} (h : two a b f = some z) :
    denote e d z = double f (denote e d a) (denote e d b) := by
  cases f <;> simp [two] at h <;> subst z
  all_goals simp [comm_ok, opFn, times_ok, scale_ok, inverse_ok, recip, literal, double, Fn.apply, Fn.partial,
    sub_eq_add_neg]
  constructor <;> funext c <;> simp only [div_eq_mul_inv]
  ring

lemma canonical_fix (t : Valued) (ht : t.evaluable) {n : Nat} (hn : n < t.term.nodes.size) :
    canonical t n = step t (canonical t) n := by
  refine build_eq none (step t) _ (fun m hm f g h => ?_) hn
  have hops := (t.evaluable_node ht hm).2.1
  unfold step
  split <;> simp_all [Node.operands]

lemma literal_real (q : ℚ) : (ofRat q : ℝ) = q := by
  simp only [ofRat, ofNat_real, Rat.cast_def, Nat.cast_natAbs, Int.cast_abs]
  split <;> rename_i h
  · rw [abs_of_neg (by exact_mod_cast h)]
    ring
  · rw [abs_of_nonneg (by exact_mod_cast not_lt.1 h)]

lemma boxMax_congr (ls : List Nat) (hpos : ∀ l ∈ ls, 0 < e.ext l) {f g : Tensor ℝ} (c : Coord)
    (h : ∀ c' : Coord, (∀ l, l ∉ ls → c' l = c l) → (∀ l ∈ ls, c' l < e.ext l) → f c' = g c') :
    boxMax e.ext ls f c = boxMax e.ext ls g c := by
  induction ls generalizing c with
  | nil => exact h c (fun _ _ => rfl) (by simp)
  | cons l ls ih =>
    have key : ∀ k < e.ext l, boxMax e.ext ls f (c.set l k) = boxMax e.ext ls g (c.set l k) := fun k hk => by
      refine ih (fun m hm => hpos m (List.mem_cons_of_mem _ hm)) _ fun c' h1 h2 =>
        h c' (fun m hm => ?_) fun m hm => ?_
      · simp only [List.mem_cons, not_or] at hm
        rw [h1 m hm.2, Coord.set_ne _ _ hm.1]
      · rcases List.mem_cons.1 hm with rfl | hm
        · by_cases hm' : m ∈ ls
          · exact h2 m hm'
          · rwa [h1 m hm', Coord.set_same]
        · exact h2 m hm
    rw [boxMax_cons, boxMax_cons, key 0 (hpos l (List.mem_cons_self ..))]
    congr 1
    exact List.map_congr_left fun k hk => key k (List.mem_range.1 hk)

/-- Equal value and tangent at every coordinate inside the box of `ls`. -/
def Agree (ls : List Nat) (x y : Jet) : Prop :=
  ∀ c : Coord, (∀ l ∈ ls, c l < e.ext l) → x.1 c = y.1 c ∧ x.2 c = y.2 c

/-- A child whose labels lie in `ls ++ over` agrees along the sum over `over`. -/
lemma Agree.along {la ls over : List Nat} {x y : Jet} (h : Agree e la x y) (hla : ∀ l ∈ la, l ∈ ls ∨ l ∈ over)
    {c c' : Coord} (hc : ∀ l ∈ ls, c l < e.ext l) (h1 : ∀ l, l ∉ over → c' l = c l)
    (h2 : ∀ l ∈ over, c' l < e.ext l) : x.1 c' = y.1 c' ∧ x.2 c' = y.2 c' := by
  refine h c' fun l hl => ?_
  by_cases ho : l ∈ over
  · exact h2 l ho
  · rw [h1 l ho]
    exact hc l ((hla l hl).resolve_right ho)

lemma reduce_agree (hpos : ∀ l, 0 < e.ext l) {la ls over : List Nat} {x y : Jet} (h : Agree e la x y)
    (hla : ∀ l ∈ la, l ∈ ls ∨ l ∈ over) (how : How) : Agree e ls (reduce e over x how) (reduce e over y how) := by
  intro c hc
  have sum : ∀ f g : Tensor ℝ,
      (∀ c', (∀ l, l ∉ over → c' l = c l) → (∀ l ∈ over, c' l < e.ext l) → f c' = g c') →
      boxSum e.ext over f c = boxSum e.ext over g c := fun _ _ => boxSum_congr e.ext over c
  have hx := fun c' h1 h2 => h.along e hla (c' := c') hc h1 h2
  cases how
  · exact ⟨sum _ _ fun c' h1 h2 => (hx c' h1 h2).1, sum _ _ fun c' h1 h2 => (hx c' h1 h2).2⟩
  · exact ⟨congrArg (· / _) (sum _ _ fun c' h1 h2 => (hx c' h1 h2).1),
      congrArg (· / _) (sum _ _ fun c' h1 h2 => (hx c' h1 h2).2)⟩
  · have hmax : ∀ c' : Coord, (∀ l ∈ ls, c' l < e.ext l) → boxMax e.ext over x.1 c' = boxMax e.ext over y.1 c' :=
      fun c' hc' => boxMax_congr e over (fun l _ => hpos l) c' fun p h1 h2 => (h.along e hla hc' h1 h2).1
    have hw : ∀ c', (∀ l, l ∉ over → c' l = c l) → (∀ l ∈ over, c' l < e.ext l) →
        winners e.ext over x.1 c' = winners e.ext over y.1 c' := fun c' h1 h2 => by
      have hc' : ∀ l ∈ ls, c' l < e.ext l := fun l hl => by
        by_cases ho : l ∈ over
        · exact h2 l ho
        · rw [h1 l ho]
          exact hc l hl
      simp only [winners, winnersAt, hmax c' hc', (hx c' h1 h2).1]
    refine ⟨hmax c hc, ?_⟩
    exact congrArg₂ (· / ·) (sum _ _ fun c' h1 h2 => by rw [(hx c' h1 h2).2, hw c' h1 h2]) (sum _ _ hw)

lemma canonical_ok (hpos : ∀ l, 0 < e.ext l) (t : Valued) (ht : t.evaluable) {n : Nat}
    (hn : n < t.term.nodes.size) {z : Form} (hz : canonical t n = some z) :
    Agree e (t.labelsOf n) (denote e d z) (t.v e n, t.tangent e d n) := by
  induction n using Nat.strong_induction_on generalizing z with
  | h n ih =>
    intro c hc
    rw [canonical_fix t ht hn] at hz
    rw [t.v_fix ht e hn, t.tangent_fix ht e d hn]
    obtain ⟨hok, hops, -⟩ := t.evaluable_node ht hn
    have child : ∀ a ∈ (t.nd n).operands, ∀ x, canonical t a = some x →
        Agree e (t.labelsOf a) (denote e d x) (t.v e a, t.tangent e d a) :=
      fun a ha x hx => ih a (hops a ha) (lt_trans (hops a ha) hn) hx
    unfold step at hz
    unfold Valued.step Valued.tstep
    split at hz <;> rename_i he <;> simp only [he, Node.operands] at child ⊢ <;>
      simp only [Valued.labelsOf, he, Node.labels] at hc
    · cases hz
      exact ⟨rfl, rfl⟩
    · split at hz <;> rename_i hv <;> simp [hv] at hz ⊢
      · subst z
        simp [denote, literal, literal_real]
      · subst z
        exact ⟨rfl, rfl⟩
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, f, hf, h⟩ := hz
      obtain ⟨g, hg, -, hla⟩ := t.co_ok hok he
      obtain ⟨h1, h2⟩ := child _ (by simp) x hx c fun l hl => hc l (hla _ (by simp) l hl)
      rw [one_ok e d h]
      simp [hf, single, List.zipIdx, h1, h2]
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, y, hy, f, hf, h⟩ := hz
      obtain ⟨g, hg, -, hla⟩ := t.co_ok hok he
      obtain ⟨h1, h2⟩ := child _ (List.mem_cons_self ..) x hx c fun l hl => hc l (hla _ (by simp) l hl)
      obtain ⟨h3, h4⟩ := child _ (List.mem_cons_of_mem _ (List.mem_cons_self ..)) y hy c
        fun l hl => hc l (hla _ (by simp) l hl)
      rw [two_ok e d h]
      simp [hf, double, List.zipIdx, h1, h2, h3, h4]
    · rename_i ls a
      obtain ⟨_, _, _, hes, -, hla⟩ := t.move_ok hok he
      cases hes
      have hb : ∀ l ∈ t.labelsOf a, c l < e.ext l := fun l hl => hc l (by simpa using hla l hl)
      have hp : t.pull e.ext n a [] .copy c = some c := by
        simp [Valued.pull, Action.index, Coord.put]
        exact fun l hl => decide_eq_true (hb l hl)
      simpa only [readAt, hp] using child a (by simp) z hz c hb
    · simp [Option.bind_eq_some_iff] at hz
      obtain ⟨x, hx, y, hy, rfl⟩ := hz
      rename_i ls a b
      have along : ∀ m ∈ [a, b], ∀ l ∈ t.labelsOf m, l ∈ ls ∨ l ∈ t.summed ls [a, b] := fun m hm l hl => by
        by_cases hls : l ∈ ls
        · exact Or.inl hls
        · exact Or.inr (t.mem_summed.2 ⟨⟨m, hm, hl⟩, hls⟩)
      have H := fun (c' : Coord) (h1 : ∀ l, l ∉ t.summed ls [a, b] → c' l = c l)
          (h2 : ∀ l ∈ t.summed ls [a, b], c' l < e.ext l) =>
        And.intro
          ((child a (List.mem_cons_self ..) x hx).along e (along a (by simp)) hc h1 h2)
          ((child b (List.mem_cons_of_mem _ (List.mem_cons_self ..)) y hy).along e (along b (by simp)) hc h1 h2)
      simp only [unary, denote, reduce, times_ok]
      constructor <;> refine boxSum_congr e.ext _ c fun c' h1 h2 => ?_
      all_goals
        obtain ⟨⟨p, q⟩, r, s⟩ := H c' h1 h2
        simp [double, Fn.apply, Fn.partial, leaveOut, prodList, p, q, r, s, mul_comm]
    · split at hz <;> rename_i hv <;> simp [hv] at hz ⊢
      obtain ⟨x, hx, rfl⟩ := hz
      rename_i ls over a _ how
      obtain ⟨_, -, -, hla⟩ := t.red_ok hok he
      have H := reduce_agree e hpos (child _ (List.mem_cons_self ..) x hx) (fun l => (hla l).1) how c hc
      simp only [unary, denote]
      cases how <;> exact H
    · contradiction

/-- Equal values (at coordinates within the extents) and VJPs at every positive-extent environment, whose parameter
    leaf, if any, is node 0 of both wires. That node 0 is the same weight in both is the caller's premise
    (`reads._wire`). -/
theorem equivalent_sound {a b : Valued} (h : equivalent a b = true)
    (ha : a.evaluable) (hb : b.evaluable) (env : Env ℝ) (hpos : ∀ l, 0 < env.ext l) :
    (∀ n, n < a.term.nodes.size → paramLeaf a n → n = 0) ∧
    (∀ n, n < b.term.nodes.size → paramLeaf b n → n = 0) ∧
    (∀ c : Coord, (∀ l ∈ a.labelsOf a.term.root, c l < env.ext l) → a.eval env c = b.eval env c) ∧
      ∀ dy, Reads dy (· ∈ a.labelsOf a.term.root) → a.vjp env dy = b.vjp env dy := by
  simp only [equivalent, Bool.and_eq_true, beq_iff_eq, compareForms, ShareCommon.shareCommon'] at h
  obtain ⟨⟨⟨pa, pb⟩, hl⟩, h⟩ := h
  have zero {t : Valued} (p : onlyParamAtZero t = true) n (hn : n < t.term.nodes.size) (hp : paramLeaf t n) :
      n = 0 := by
    have := List.all_eq_true.mp p n (List.mem_range.mpr hn)
    simp only [Bool.or_eq_true, beq_iff_eq, Bool.not_eq_true'] at this
    exact this.resolve_right (by simp [hp])
  refine ⟨zero pa, zero pb, ?_⟩
  split at h
  · rename_i x y hpair
    obtain ⟨hx, hy⟩ := Prod.mk.inj hpair
    have he : x = y := @of_decide_eq_true _ (same x y) h
    subst y
    have H (d : Dir) (c : Coord) (hc : ∀ l ∈ a.labelsOf a.term.root, c l < env.ext l) :=
      And.intro (canonical_ok env d hpos a ha (a.evaluable_root ha) hx c hc)
        (canonical_ok env d hpos b hb (b.evaluable_root hb) hy c (hl ▸ hc))
    refine ⟨fun c hc => ?_, fun dy hd => ?_⟩
    · obtain ⟨⟨p, -⟩, q, -⟩ := H (Dir.single 0 []) c hc
      exact p.symm.trans q
    · funext d
      rw [a.vjp_eq ha env hd, b.vjp_eq hb env (hl ▸ hd), ← hl]
      refine boxSum_congr env.ext _ _ fun c _ hc => ?_
      obtain ⟨⟨-, p⟩, -, q⟩ := H d c hc
      exact congrArg (dy c * ·) (p.symm.trans q)
  · contradiction

end
end TensorEngine.Core.Term.Canonical
