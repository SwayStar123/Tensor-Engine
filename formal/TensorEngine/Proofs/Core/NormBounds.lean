/- The max certificate at two arbitrary points. Absolute differences, not differentials:
   stop is transparent and a max need not have a unique winner. -/
import TensorEngine.Core.NormBounds
import TensorEngine.Proofs.Core.TermEval

namespace TensorEngine.Core.NormBounds
open Term Finset
noncomputable section

structure Jet where
  s : ℝ
  d : ℝ

def Jet.add (x y : Jet) : Jet := ⟨x.s + y.s, x.d + y.d⟩
def Jet.mul (x y : Jet) : Jet := ⟨x.s * y.s, x.d * y.s + y.d * x.s⟩
def Jet.scale (k : ℝ) (x : Jet) : Jet := ⟨k * x.s, k * x.d⟩

def Line.eval (src : Nat → Jet) (f : ℝ) (j : Nat → Jet) : Line → Jet
  | .source i k => (src i).scale k
  | .constant q => ⟨|Term.ofRat q|, 0⟩
  | .factor => ⟨|f|, 0⟩
  | .copy a => j a
  | .plus a b => (j a).add (j b)
  | .times a b k => ((j a).mul (j b)).scale k
  | .scale a k => (j a).scale k
  | .unit a b => ⟨1, (j a).d + (j b).d⟩
  | .join as => ⟨(as.map fun i => (j i).s).sum, (as.map fun i => (j i).d).sum⟩

structure Abs (j : Jet) (x y : ℝ) : Prop where
  left : |x| ≤ j.s
  right : |y| ≤ j.s
  diff : |x - y| ≤ j.d

variable {a b : Jet} {x y u v : ℝ}

lemma Abs.fixed (x : ℝ) : Abs ⟨|x|, 0⟩ x x := ⟨le_rfl, le_rfl, by simp⟩
lemma Abs.size (h : Abs a x y) : 0 ≤ a.s := (abs_nonneg _).trans h.left
lemma Abs.delta (h : Abs a x y) : 0 ≤ a.d := (abs_nonneg _).trans h.diff

lemma Abs.plus (h : Abs a x y) (k : Abs b u v) : Abs (a.add b) (x + u) (y + v) := by
  refine ⟨(abs_add_le ..).trans (add_le_add h.left k.left),
    (abs_add_le ..).trans (add_le_add h.right k.right), ?_⟩
  rw [add_sub_add_comm]
  exact (abs_add_le ..).trans (add_le_add h.diff k.diff)

lemma Abs.minus (h : Abs a x y) (k : Abs b u v) : Abs (a.add b) (x - u) (y - v) := by
  refine ⟨(abs_sub ..).trans (add_le_add h.left k.left),
    (abs_sub ..).trans (add_le_add h.right k.right), ?_⟩
  rw [sub_sub_sub_comm]
  exact (abs_sub ..).trans (add_le_add h.diff k.diff)

lemma Abs.times (h : Abs a x y) (k : Abs b u v) : Abs (a.mul b) (x * u) (y * v) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [abs_mul]
    exact mul_le_mul h.left k.left (abs_nonneg _) h.size
  · rw [abs_mul]
    exact mul_le_mul h.right k.right (abs_nonneg _) h.size
  · rw [show x * u - y * v = (x - y) * u + (u - v) * y by ring]
    apply (abs_add_le ..).trans
    rw [abs_mul, abs_mul]
    exact add_le_add (mul_le_mul h.diff k.left (abs_nonneg _) h.delta)
      (mul_le_mul k.diff h.right (abs_nonneg _) k.delta)

lemma Abs.max (h : Abs a x y) (k : Abs b u v) : Abs (a.add b) (max x u) (max y v) := by
  have ha := h.size
  have hb := k.size
  have hd := h.delta
  have he := k.delta
  have hx := abs_le.mp h.left
  have hy := abs_le.mp h.right
  have hu := abs_le.mp k.left
  have hv := abs_le.mp k.right
  have hxy := abs_le.mp h.diff
  have huv := abs_le.mp k.diff
  constructor <;> simp only [Jet.add, abs_le, max_def] <;> split_ifs <;> constructor <;> linarith

/-- Symmetric multiplicative perturbation; also allows a fixed zero regularizer. -/
structure Ratio (d x y : ℝ) : Prop where
  pos : 0 < x
  pos' : 0 < y
  le : x ≤ Real.exp d * y
  ge : y ≤ Real.exp d * x

variable {r s : ℝ}

lemma Abs.exponential (h : Abs a x y) : Ratio a.d (Real.exp x) (Real.exp y) := by
  have := abs_le.mp h.diff
  refine ⟨Real.exp_pos _, Real.exp_pos _, ?_, ?_⟩ <;>
    rw [← Real.exp_add, Real.exp_le_exp] <;> linarith

lemma Ratio.shift (h : Ratio r x y) (hr : 0 ≤ r) (hu : 0 ≤ u) :
    Ratio (r + 0) (x + u) (y + u) := by
  rw [add_zero]
  have h' := mul_le_mul_of_nonneg_right (Real.one_le_exp_iff.mpr hr) hu
  rw [one_mul] at h'
  exact ⟨by linarith [h.pos], by linarith [h.pos'], by rw [mul_add]; exact add_le_add h.le h',
    by rw [mul_add]; exact add_le_add h.ge h'⟩

lemma Ratio.nonneg (h : Ratio r x y) : 0 ≤ r := by
  by_contra! hneg
  have e := Real.exp_lt_one_iff.mpr hneg
  exact (lt_asymm (h.le.trans_lt (mul_lt_of_lt_one_left h.pos' e)))
    (h.ge.trans_lt (mul_lt_of_lt_one_left h.pos e))

lemma Ratio.div (h : Ratio r x y) (k : Ratio s u v) : Ratio (r + s) (x / u) (y / v) := by
  refine ⟨div_pos h.pos k.pos, div_pos h.pos' k.pos', ?_, ?_⟩
  · rw [Real.exp_add, ← mul_div_assoc, div_le_div_iff₀ k.pos k.pos']
    exact (mul_le_mul h.le k.ge k.pos'.le (by have := h.pos'; positivity)).trans_eq (by ring)
  · rw [Real.exp_add, ← mul_div_assoc, div_le_div_iff₀ k.pos' k.pos]
    exact (mul_le_mul h.ge k.le k.pos.le (by have := h.pos; positivity)).trans_eq (by ring)

lemma Ratio.sub (h : Ratio r x y) (hx : x ≤ 1) : x - y ≤ r := by
  have hh : Real.exp (-r) * x ≤ y := by
    rw [Real.exp_neg, inv_mul_le_iff₀ (Real.exp_pos _)]
    exact h.le
  have := mul_le_mul_of_nonneg_right (Real.add_one_le_exp (-r)) h.pos.le
  nlinarith [h.nonneg]

lemma Ratio.absolute (h : Ratio r x y) (hx : x ≤ 1) (hy : y ≤ 1) : Abs ⟨1,r⟩ x y := by
  have k : Ratio r y x := ⟨h.pos', h.pos, h.ge, h.le⟩
  exact ⟨by simpa [abs_of_pos h.pos], by simpa [abs_of_pos h.pos'],
    abs_le.mpr ⟨by linarith [k.sub hy], h.sub hx⟩⟩

abbrev Valid (e : Nat → Nat) (c : Coord) := ∀ l, c l < e l

variable {e : Nat → Nat} {c : Coord} {X Y : Tensor ℝ}

lemma valid_set (hc : Valid e c) (l i : Nat) (hi : i < e l) : Valid e (c.set l i) := by
  intro k
  by_cases hk : k = l
  · subst k
    simpa
  · simpa [Coord.set_ne _ _ hk] using hc k

lemma envelope (ls : List Nat) (hc : Valid e c) (h : ∀ z, Valid e z → |X z| ≤ r) :
    |boxSum e ls X c| ≤ Valued.count e ls * r := by
  induction ls generalizing c with
  | nil => simpa [Valued.count] using h c hc
  | cons l ls ih =>
    rw [boxSum_cons]
    apply (abs_sum_le_sum_abs ..).trans
    apply (sum_le_sum (g := fun _ => (Valued.count e ls : ℝ) * r)
      (fun i hi => ih (valid_set hc l i (mem_range.mp hi)))).trans_eq
    have count (as : List Nat) : Valued.count e as = (as.map e).prod := by
      rw [List.prod_eq_foldl]
      rfl
    simp [count, mul_assoc]

lemma sum_abs (ls : List Nat) (hc : Valid e c) (h : ∀ z, Valid e z → Abs a (X z) (Y z)) :
    Abs (a.scale (Valued.count e ls)) (boxSum e ls X c) (boxSum e ls Y c) := by
  refine ⟨envelope ls hc (fun z hz => (h z hz).left), envelope ls hc (fun z hz => (h z hz).right), ?_⟩
  have eq : boxSum e ls X c - boxSum e ls Y c = boxSum e ls (fun z => X z - Y z) c := by
    induction ls generalizing c with
    | nil => rfl
    | cons l ls ih =>
      rw [boxSum_cons, boxSum_cons, boxSum_cons, ← sum_sub_distrib]
      exact sum_congr rfl fun i hi => ih (valid_set hc l i (mem_range.mp hi))
  rw [eq]
  exact envelope ls hc (fun z hz => (h z hz).diff)

lemma sum_rel (ls : List Nat) (hc : Valid e c) (h : ∀ z, Valid e z → Ratio r (X z) (Y z)) :
    Ratio r (boxSum e ls X c) (boxSum e ls Y c) ∧ X c ≤ boxSum e ls X c ∧ Y c ≤ boxSum e ls Y c := by
  induction ls generalizing c with
  | nil => exact ⟨h c hc, le_rfl, le_rfl⟩
  | cons l ls ih =>
    rw [boxSum_cons, boxSum_cons]
    have at_i := fun i (hi : i ∈ range (e l)) => (ih (valid_set hc l i (mem_range.mp hi))).1
    have same : c.set l (c l) = c := by ext k; simp [Coord.set_apply]; intro h; rw [h]
    have hl := single_le_sum (f := fun i => boxSum e ls X (c.set l i))
      (fun i hi => (at_i i hi).pos.le) (mem_range.mpr (hc l))
    have hr := single_le_sum (f := fun i => boxSum e ls Y (c.set l i))
      (fun i hi => (at_i i hi).pos'.le) (mem_range.mpr (hc l))
    rw [same] at hl hr
    refine ⟨⟨(ih hc).1.pos.trans_le hl, (ih hc).1.pos'.trans_le hr, ?_, ?_⟩,
      (ih hc).2.1.trans hl, (ih hc).2.2.trans hr⟩
    · rw [mul_sum]
      exact sum_le_sum fun i hi => (at_i i hi).le
    · rw [mul_sum]
      exact sum_le_sum fun i hi => (at_i i hi).ge

lemma max_abs (ls : List Nat) (hc : Valid e c) (h : ∀ z, Valid e z → Abs a (X z) (Y z)) :
    Abs a (boxMax e ls X c) (boxMax e ls Y c) := by
  have pos := fun l (_ : l ∈ ls) => (Nat.zero_le _).trans_lt (hc l)
  obtain ⟨p,hp,hx⟩ := boxMax_attained e ls X c pos
  obtain ⟨q,hq,hy⟩ := boxMax_attained e ls Y c pos
  have ok : ∀ z, InBox e ls c z → Valid e z := by
    intro z hz l
    by_cases hl : l ∈ ls
    · exact hz.2 l hl
    · rw [hz.1 l hl]
      exact hc l
  have hp' := h p (ok _ hp)
  have hq' := h q (ok _ hq)
  have hx' := le_boxMax e ls X hq
  have hy' := le_boxMax e ls Y hp
  rw [hx] at hx'
  rw [hy] at hy'
  rw [hx,hy]
  exact ⟨hp'.left, hq'.right, abs_le.mpr ⟨by linarith [(abs_le.mp hq'.diff).1],
    by linarith [(abs_le.mp hp'.diff).2]⟩⟩

def Good (p q : Nat → ℝ) (j : Jet) (x y : ℝ) : Mode → Prop
  | .unknown => True
  | .absolute => Abs j x y
  | .nonneg => Abs j x y ∧ x = y ∧ 0 ≤ x ∧ j.d = 0
  | .relative => Ratio j.d x y
  | .mass i => Ratio j.d x y ∧ p i ≤ x ∧ q i ≤ y
  | .probability => Ratio j.d x y ∧ Abs j x y

variable {p q : Nat → ℝ} {m : Nat → Mode} {j : Nat → Jet} {src : Nat → Jet} {f : ℝ}

lemma Good.abs {k : Mode} (h : Good p q a x y k) (hm : k.abs) : Abs a x y := by
  cases k <;> simp [Mode.abs, Good] at * <;> tauto

lemma Good.rel {k : Mode} (h : Good p q a x y k) (hm : k.rel) : Ratio a.d x y := by
  cases k <;> simp [Mode.rel, Good] at * <;> tauto

def Holds (src : Nat → Jet) (f : ℝ) (j : Nat → Jet) (p q : Nat → ℝ) (x y : ℝ) (z : Cell) :=
  Good p q (z.line.eval src f j) x y z.mode

lemma add_sound (h : ∀ i, Good p q (j i) (p i) (q i) (m i)) (i k : Nat) :
    Holds src f j p q (p i + p k) (q i + q k) (add m i k) := by
  unfold add
  split
  next hk =>
    have hi := h i
    have hu := h k
    rw [hk.1] at hu
    obtain ⟨hb,hpq,hpos,hzero⟩ := hu
    rw [← hpq]
    have absAdd (ha : Abs (j i) (p i) (q i)) := ha.plus (show Abs (j k) (p k) (p k) by rwa [hpq] at hb ⊢)
    have relAdd (ha : Ratio (j i).d (p i) (q i)) :
        Ratio ((j i).add (j k)).d (p i + p k) (q i + p k) := by
      simp only [Jet.add, hzero]
      exact ha.shift ha.nonneg hpos
    cases he : m i <;> rw [he] at hi
    · exact (hk.2 he).elim
    · exact absAdd hi
    · exact relAdd hi
    · exact ⟨relAdd hi.1, hi.2.1.trans (le_add_of_nonneg_right hpos),
        hi.2.2.trans (le_add_of_nonneg_right hpos)⟩
    · exact relAdd hi.1
    · exact absAdd hi.1
  next =>
    split
    next ht =>
      have hh := Bool.and_eq_true_iff.mp ht
      exact ((h i).abs hh.1).plus ((h k).abs hh.2)
    exact True.intro

def applyFn (fn : Option Fn) (args : List Nat) (p : Nat → ℝ) : ℝ :=
  match fn with
  | some g => g.apply (args.map p)
  | none => 0

lemma co_sound (h : ∀ i, Good p q (j i) (p i) (q i) (m i)) (fn : Option Fn) (args : List Nat) :
    Holds src f j p q (applyFn fn args p) (applyFn fn args q) (co m fn args) := by
  unfold co
  split
  · exact add_sound h _ _
  · split
    next ht =>
      have hh := Bool.and_eq_true_iff.mp ht
      exact ((h _).abs hh.1).minus ((h _).abs hh.2)
    exact True.intro
  · split
    next ht =>
      have hh := Bool.and_eq_true_iff.mp ht
      exact ((h _).abs hh.1).max ((h _).abs hh.2)
    exact True.intro
  · split
    next ht =>
      have hh := Bool.and_eq_true_iff.mp ht
      simpa [Holds, Good, Line.eval, Jet.scale, applyFn, Fn.apply, Jet.mul] using
        ((h _).abs hh.1).times ((h _).abs hh.2)
    exact True.intro
  · split
    next ht => exact ((h _).abs ht).exponential
    exact True.intro
  · split
    next a b ht =>
      have ha := (h a).rel ht.1
      have hb := h b
      rw [ht.2] at hb
      have r := ha.div hb.1
      exact ⟨r, r.absolute ((div_le_one hb.1.pos).mpr hb.2.1) ((div_le_one hb.1.pos').mpr hb.2.2)⟩
    exact True.intro
  · exact True.intro

abbrev Values := Nat → Tensor ℝ
def atC (x : Values) (c : Coord) := fun i => x i c

variable {d : Data} {t : Valued} {P Q : Values}

def Sizes (d : Data) (e : Nat → Nat) := ∀ i, d.size i > 0 → d.size i = e i

lemma count_eq (hs : Sizes d e) (ls : List Nat) (k : d.count ls > 0) :
    d.count ls = Valued.count e ls := by
  have count (g : Nat → Nat) : Valued.count g ls = (ls.map g).prod := by
    rw [List.prod_eq_foldl]
    rfl
  unfold Data.count at *
  rw [count, count]
  rw [count] at k
  congr 1
  refine List.map_congr_left fun i hi => hs i (Nat.pos_of_ne_zero fun he => ?_)
  exact k.ne' (List.prod_eq_zero (List.mem_map.mpr ⟨i,hi,he⟩))

lemma scale_one (a : Jet) : a.scale 1 = a := by simp [Jet.scale]

lemma mean_abs (ls : List Nat) (hc : Valid e c) (h : ∀ z, Valid e z → Abs a (X z) (Y z)) :
    Abs a (boxSum e ls X c / Valued.count e ls) (boxSum e ls Y c / Valued.count e ls) := by
  have hs := sum_abs ls hc h
  by_cases hk : Valued.count e ls = 0
  · simp only [hk, Nat.cast_zero, div_zero]
    exact ⟨by simpa using (h _ hc).size, by simpa using (h _ hc).size, by simpa using (h _ hc).delta⟩
  have hp : (0 : ℝ) < Valued.count e ls := by positivity
  constructor
  · rw [abs_div, abs_of_pos hp, div_le_iff₀ hp, mul_comm]
    exact hs.left
  · rw [abs_div, abs_of_pos hp, div_le_iff₀ hp, mul_comm]
    exact hs.right
  · rw [← sub_div, abs_div, abs_of_pos hp, div_le_iff₀ hp, mul_comm]
    exact hs.diff

def redValue (e : Nat → Nat) (ls : List Nat) (X : Tensor ℝ) (c : Coord) : Val → ℝ
  | .how .sum => boxSum e ls X c
  | .how .mean => boxSum e ls X c / Valued.count e ls
  | .how .max => boxMax e ls X c
  | _ => 0

def Facts (m : Nat → Mode) (j : Nat → Jet) (e : Nat → Nat) (P Q : Values) :=
  ∀ c, Valid e c → ∀ i, Good (atC P c) (atC Q c) (j i) (P i c) (Q i c) (m i)

lemma red_sound (hs : Sizes d e) (hc : Valid e c) (h : Facts m j e P Q) (ls : List Nat) (i : Nat) (v : Val) :
    Holds src f j (atC P c) (atC Q c) (redValue e ls (P i) c v) (redValue e ls (Q i) c v)
      (reduce d m ls i v) := by
  unfold reduce
  split
  · split
    next ht => exact sum_rel ls hc (fun z hz => (h z hz i).rel ht)
    split
    next ht =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at ht
      rw [count_eq hs ls ht.2]
      exact sum_abs ls hc (fun z hz => (h z hz i).abs ht.1)
    exact True.intro
  · split
    next ht => exact mean_abs ls hc (fun z hz => (h z hz i).abs ht)
    exact True.intro
  · split
    next ht => exact max_abs ls hc (fun z hz => (h z hz i).abs ht)
    exact True.intro
  exact True.intro

/-- A fixed partial gather from any of the listed edges, including zero padding, Cat
    and arbitrary radix/axis permutations. The edge and source coordinate must agree. -/
def Gather (e : Nat → Nat) (P Q : Values) (n : Nat) (es : List Movement) :=
  ∀ c, Valid e c → (P n c = 0 ∧ Q n c = 0) ∨
    ∃ i ∈ es.map Prod.fst, ∃ z, Valid e z ∧ P n c = P i z ∧ Q n c = Q i z

lemma join_abs (is : List Nat) (h : ∀ i ∈ is, 0 ≤ (j i).s ∧ 0 ≤ (j i).d)
    (hx : (x = 0 ∧ y = 0) ∨ ∃ i ∈ is, Abs (j i) x y) :
    Abs ((Line.join is).eval src f j) x y := by
  induction is generalizing x y with
  | nil =>
    simp at hx
    obtain ⟨rfl,rfl⟩ := hx
    constructor <;> simp [Line.eval]
  | cons i is ih =>
    have zero := @ih
    have z : Abs (j i) 0 0 := by
      obtain ⟨hs,hd⟩ := h i (by simp)
      constructor <;> simpa
    have ht := fun k hk => h k (List.mem_cons_of_mem i (l := is) hk)
    have hl := zero ht (Or.inl ⟨rfl,rfl⟩)
    rcases hx with hh | ⟨k,hk,hk'⟩
    · simpa [Jet.add, Line.eval] using z.plus (zero ht (Or.inl hh))
    rcases List.mem_cons.mp hk with rfl | hk
    · simpa [Jet.add, Line.eval] using hk'.plus hl
    · simpa [Jet.add, Line.eval] using z.plus (zero ht (Or.inr ⟨k,hk,hk'⟩))

lemma move_sound (hc : Valid e c) (h : Facts m j e P Q) (n : Nat) (es : List Movement)
    (hg : Gather e P Q n es) (ha : ∀ i ∈ es.map Prod.fst, (m i).abs) :
    Abs ((Line.join (es.map Prod.fst)).eval src f j) (P n c) (Q n c) := by
  apply join_abs
  · intro i hi
    have u := (h c hc i).abs (ha i hi)
    exact ⟨u.size,u.delta⟩
  rcases hg c hc with z | ⟨i,hi,r,hr,hp,hq⟩
  · exact Or.inl z
  rw [hp,hq]
  exact Or.inr ⟨i,hi,(h r hr i).abs (ha i hi)⟩

/-- UnitBall blocks tested on a coordinate basis vector (a column for a matrix,
    a line for row/column geometry, a singleton for sign). Its output energy is
    at most the output dimension times the squared use norm; the basis has
    input RMS or l1 at most one. n is the full storage count. -/
def Block (n : Nat) (r x : ℝ) :=
  0 ≤ r ∧ ∃ (k : Nat) (i : Fin k) (v : Fin k → ℝ), k ≤ n ∧ x = v i ∧
    ∑ a, (v a)^2 ≤ k * r^2

lemma Block.entry {n : Nat} (h : Block n r x) : |x| ≤ n * r := by
  obtain ⟨hr,k,i,v,hk,rfl,hv⟩ := h
  have v2 := (single_le_sum (f := fun a => (v a)^2) (fun _ _ => sq_nonneg _) (mem_univ i)).trans hv
  have kn : (k : ℝ) ≤ (n : ℝ)^2 := by exact_mod_cast hk.trans (Nat.le_self_pow (by decide : 2 ≠ 0) n)
  have := v2.trans (mul_le_mul_of_nonneg_right kn (sq_nonneg r))
  nlinarith [sq_abs (v i), show 0 ≤ (n : ℝ) * r by positivity]

def Leaf (d : Data) (src : Nat → Jet) (f : ℝ) (obs : Extra) (x y : ℝ) : Val → Prop
  | .param => Block d.weight (src d.ports).s x ∧ Block d.weight (src d.ports).s y ∧
      Block d.weight (src d.ports).d (x-y)
  | .factor => x = f ∧ y = f
  | .lit q => x = Term.ofRat q ∧ y = Term.ofRat q
  | .buffer => ∀ q, obs = .scalar q → x = Term.ofRat q ∧ y = Term.ofRat q
  | _ => True

lemma ofRat_nonneg (q : Rat) (h : 0 ≤ q) : 0 ≤ (Term.ofRat q : ℝ) := by
  have hq := Rat.num_nonneg.mpr h
  simp only [Term.ofRat, Ops.ofNat_real, if_neg (not_lt.mpr hq)]
  positivity

lemma leaf_sound {v : Val} {obs : Extra} (h : Leaf d src f obs x y v) :
    Holds src f j p q x y (leaf d obs v) := by
  cases v <;> try exact True.intro
  case param =>
    unfold leaf
    split
    · exact ⟨h.1.entry,h.2.1.entry,h.2.2.entry⟩
    exact True.intro
  case factor =>
    obtain ⟨rfl,rfl⟩ := h
    exact Abs.fixed _
  case lit =>
    obtain ⟨rfl,rfl⟩ := h
    exact Abs.fixed _
  case buffer =>
    cases obs <;> try exact True.intro
    case scalar z =>
      obtain ⟨rfl,rfl⟩ := h z rfl
      simp only [leaf]
      split
      next hz => exact ⟨Abs.fixed _,rfl,ofRat_nonneg z hz,rfl⟩
      exact Abs.fixed _

/-- Even arbitrary tie breaking is permitted, provided the selected indices are distinct. -/
def Indicator (n k i : Nat) (x : ℝ) :=
  ∃ s : Finset Nat, s ⊆ range n ∧ s.card = k ∧ x = if i ∈ s then 1 else 0

lemma Indicator.full {k i : Nat} (h : Indicator k k i x) (hi : i < k) : x = 1 := by
  obtain ⟨s,hs,hk,rfl⟩ := h
  have he := eq_of_subset_of_card_le hs (by simp [hk])
  simp [he,hi]

def Selection (e : Nat → Nat) (l : Nat) (obs : Extra) (c : Coord) (x y : ℝ) :=
  ∀ k, obs = .select k false → Indicator (e l) k (c l) x ∧ Indicator (e l) k (c l) y

lemma select_sound {l : Nat} {obs : Extra} (hs : Sizes d e) (hc : Valid e c)
    (h : Selection e l obs c x y) : Holds src f j p q x y (select d l obs) := by
  unfold select
  split
  next k =>
    split
    next ht =>
      obtain ⟨hx,hy⟩ := h k rfl
      have hk := ht.1.trans (hs l (ht.1 ▸ ht.2))
      rw [hk] at hx hy
      rw [hx.full (hc l),hy.full (hc l)]
      simpa [Holds, Good, Line.eval, Term.ofRat, Ops.ofNat_real] using Abs.fixed 1
    exact True.intro
  exact True.intro

def Both (x y u v : ℝ) := x = u ∧ y = v

/-- Two-point execution equations over the incoming instructions. Fold executes one
    stream step (the graph consumer unrolls it). No value equation for Rec, masks,
    moving buffers or general selectors can produce a finite certificate. -/
def RunsAt (t : Valued) (d : Data) (src : Nat → Jet) (f : ℝ) (e : Nat → Nat)
    (P Q : Values) (n : Nat) (c : Coord) : Prop :=
  match t.nd n with
  | .input i _ => Abs (src i) (P n c) (Q n c)
  | .leaf _ => Leaf d src f (d.info n) (P n c) (Q n c) (t.val n)
  | .stop _ a | .fold _ a _ => Both (P n c) (Q n c) (P a c) (Q a c)
  | .move _ es => Gather e P Q n es
  | .co _ fn args => Both (P n c) (Q n c)
      (applyFn (Fn.ofName fn) args (atC P c)) (applyFn (Fn.ofName fn) args (atC Q c))
  | .ein ls args => Both (P n c) (Q n c)
      (boxSum e (t.summed ls args) (fun z => prodList (args.map (atC P z))) c)
      (boxSum e (t.summed ls args) (fun z => prodList (args.map (atC Q z))) c)
  | .red _ over a _ => Both (P n c) (Q n c)
      (redValue e over (P a) c (t.val n)) (redValue e over (Q a) c (t.val n))
  | .sel _ l _ => Selection e l (d.info n) c (P n c) (Q n c)
  | _ => True

lemma rule_sound (hs : Sizes d e) (hc : Valid e c) (h : Facts m j e P Q)
    {n : Nat} (run : RunsAt t d src f e P Q n c) :
    Holds src f j (atC P c) (atC Q c) (P n c) (Q n c) (rule t d m n) := by
  unfold rule
  unfold RunsAt at run
  split <;> rename_i hn <;> rw [hn] at run
  · split
    · simpa only [Holds, Line.eval, Good, Nat.cast_one, scale_one] using run
    exact True.intro
  · exact leaf_sound run
  · rw [run.1,run.2]
    exact h c hc _
  · rw [run.1,run.2]
    exact h c hc _
  · split
    next ht =>
      apply move_sound hc h _ _ run
      intro i hi
      obtain ⟨z,hz,rfl⟩ := List.mem_map.mp hi
      exact (Bool.and_eq_true_iff.mp (List.all_eq_true.mp ht z hz)).2
    exact True.intro
  · rw [run.1,run.2]
    exact co_sound (h c hc) _ _
  · rw [run.1,run.2]
    dsimp only
    split
    next ht =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at ht
      rw [count_eq hs _ ht.2]
      apply sum_abs _ hc
      intro z hz
      simpa [prodList,atC] using ((h z hz _).abs ht.1.1).times ((h z hz _).abs ht.1.2)
    exact True.intro
  · rw [run.1,run.2]
    exact red_sound hs hc h _ _ _
  · exact select_sound hs hc run
  exact True.intro

/-- Exact arithmetic meaning of the reply, one line per instruction. -/
def Render (p : Array Cell) (src : Nat → Jet) (f : ℝ) (j : Nat → Jet) :=
  ∀ n < p.size, j n = (p.getD n bad).line.eval src f j

lemma program_size (t : Valued) (d : Data) : (program t d).size = t.term.nodes.size := by
  unfold program
  suffices ∀ l : List Nat, (l.foldl (fun p n => p.push (step t d (p.getD · bad) n)) (#[] : Array Cell)).size =
      l.length by simpa using this (List.range t.term.nodes.size)
  intro l
  induction l using List.reverseRecOn with
  | nil => rfl
  | append_singleton => simp [List.foldl_append,*]

lemma fix (t : Valued) (d : Data) {n : Nat} (hn : n < t.term.nodes.size) :
    (program t d).getD n bad = step t d ((program t d).getD · bad) n := by
  refine build_eq bad (step t d) _ ?_ hn
  intro i _ u v h
  have same : (fun a => if a < i then (u a).mode else .unknown) =
      fun a => if a < i then (v a).mode else .unknown := by
    funext a
    split
    next ha => rw [h a ha]
    rfl
  simp only [step,same]

theorem read_sound {reply : Array Cell} (yes : read t d = some reply)
    (hs : Sizes d e) (run : ∀ n < t.term.nodes.size, ∀ z, Valid e z → RunsAt t d src f e P Q n z)
    (render : Render reply src f j) (hc : Valid e c) :
    Abs (j t.term.root) (P t.term.root c) (Q t.term.root c) := by
  unfold read at yes
  dsimp only at yes
  split at yes
  next ht =>
    cases yes
    have facts : ∀ n < t.term.nodes.size, ∀ z, Valid e z →
        Good (atC P z) (atC Q z) (j n) (P n z) (Q n z) ((program t d).getD n bad).mode := by
      intro n
      induction n using Nat.strong_induction_on with
      | h n ih =>
        intro hn z hz
        have h : Facts (fun a => if a < n then ((program t d).getD a bad).mode else .unknown) j e P Q := by
          intro w hw a
          split
          next ha => exact ih a ha (ha.trans hn) w hw
          exact True.intro
        rw [render n (by rwa [program_size]),fix t d hn]
        unfold step
        split
        · exact True.intro
        exact rule_sound hs hz h (run n hn z hz)
    exact (facts _ (by omega) _ hc).abs ht.2
  contradiction
