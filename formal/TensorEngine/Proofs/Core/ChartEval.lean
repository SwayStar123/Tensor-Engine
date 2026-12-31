import TensorEngine.Proofs.Core.ChartLeaves
import TensorEngine.Proofs.Core.Scalar
import Mathlib.Analysis.SpecialFunctions.Pow.Continuity

/-! Interpretation of the same indexed instructions in partial real arithmetic and in charts. -/
namespace TensorEngine.Core.Chart
noncomputable section
open Ops
open scoped Classical

abbrev Fn := ℝ → ℝ

def inverse (f : Fn) : Option Fn := if ∀ z, f z ≠ 0 then some (fun z => (f z)⁻¹) else none

def power (f : Fn) (q : Rat) : Option Fn :=
  if ∀ z, 0 ≤ f z then some (fun z => f z ^ (q:ℝ)) else none

def realUnary (op : Unary) (f : Fn) : Option Fn :=
  match op with
  | .sign => some (Real.sign ∘ f)
  | .neg => some fun z => -f z
  | .selfMul => some fun z => f z * f z
  | .rect b => some (rect b ∘ f)
  | .natPow n => some fun z => f z ^ n
  | .inv => inverse f
  | .power q => if q < 0 then (inverse f).bind (power · (-q)) else power f q
  | .exp => some (Real.exp ∘ f)
  | .tanh => some (Real.tanh ∘ f)
  | .sigmoid => some (Real.sigmoid ∘ f)
  | .silu => some fun z => f z * Real.sigmoid (f z)
  | .gelu => some fun z => f z * normCdf (f z)
  | .softplus => some (soft ∘ f)
  | .sin => some (Real.sin ∘ f)
  | .cos => some (Real.cos ∘ f)

def extreme (upper : Bool) (x y : ℝ) := if upper then max x y else min x y

def share (d : ℝ) : ℝ := (1 + Real.sign d) / 2

def maskMul (x y : ℝ) := if y = 0 then 0 else x * y

lemma maskMul_eq (x y : ℝ) : maskMul x y = x * y := by
  by_cases h : y = 0 <;> simp [maskMul, h]

def realBinary (op : Binary) (f g : Fn) : Option Fn :=
  match op with
  | .add => some fun z => f z + g z
  | .sub => some fun z => f z - g z
  | .mul => some fun z => f z * g z
  | .div => (inverse g).map fun h z => f z * h z
  | .extreme b => some fun z => extreme b (f z) (g z)
  | .share => some fun z => share (f z - g z)
  | .maskMul => some fun z => maskMul (f z) (g z)

def reals : Algebra Fn := ⟨id, fun q _ => q, realUnary, realBinary⟩

def arg (near neg : Bool) (t : ℝ) :=
  let z := if near then t⁻¹ else t
  if neg then -z else z

def CompactBound (f : Fn) := ∀ R : ℝ, ∃ K : ℝ, ∀ z : ℝ, |z| ≤ R → |f z| ≤ K

structure Good (x : Summary) (f : Fn) : Prop where
  bounded : CompactBound f
  cont : x.continuous → Continuous f
  sign : ∀ z, Scalar.Holds x.sign (f z)
  chart : ∀ {n b p}, x.get n b = some p → ∀ {t}, 1 ≤ t → p.Has t (f (arg n b t))

variable {x y : Summary} {f g : Fn}

lemma compact_of_cont (h : Continuous f) : CompactBound f := by
  intro R
  obtain ⟨K, hK⟩ := (isCompact_Icc (a := -R) (b := R)).exists_bound_of_continuousOn h.continuousOn
  exact ⟨K, fun z hz => by simpa using hK z (abs_le.mp hz)⟩

lemma unknown (v : ℝ) : Scalar.Holds {} v := by constructor <;> simp
lemma nonneg {v : ℝ} (h : 0 ≤ v) : Scalar.Holds nn v := by constructor <;> simp [nn, h]
lemma positive {v : ℝ} (h : 0 < v) : Scalar.Holds Scalar.positive v := by
  constructor <;> simp [Scalar.positive, h, h.le]

@[simp] lemma get_tabulate (F : Bool → Bool → Option Patch) (s c n b) :
    (tabulate F s c).get n b = F n b := by cases n <;> cases b <;> rfl

lemma Good.map (hx : Good x f) {op : Fn} {a : Patch → Option Patch} {s : Scalar.Sign}
    (hc : Continuous op)
    (hs : ∀ z, Scalar.Holds s (op (f z)))
    (ha : ∀ {p q : Patch} {t} (z : ℝ), p.Has t (f z) → 1 ≤ t → a p = some q → q.Has t (op (f z))) :
    Good (x.map a s) (op ∘ f) := by
  refine ⟨?_, fun h => hc.comp (hx.cont h), hs,?_⟩
  · intro R
    obtain ⟨M, hm⟩ := hx.bounded R
    obtain ⟨K, hk⟩ := compact_of_cont hc M
    exact ⟨K, fun z hz => hk _ (hm z hz)⟩
  intro n b q h t ht
  simp only [Summary.map, get_tabulate, Option.bind_eq_some_iff] at h
  obtain ⟨p, hp, ha'⟩ := h
  exact ha _ (hx.chart hp ht) ht ha'

lemma Good.zip (hx : Good x f) (hy : Good y g) {op : ℝ → ℝ → ℝ}
    {a : Patch → Patch → Patch} {s : Scalar.Sign}
    (hb : CompactBound fun z => op (f z) (g z))
    (hc : Continuous f → Continuous g → Continuous fun z => op (f z) (g z))
    (hs : ∀ z, Scalar.Holds s (op (f z) (g z)))
    (ha : ∀ {p q : Patch} {t u v}, p.Has t u → q.Has t v → 1 ≤ t → (a p q).Has t (op u v)) :
    Good (x.zip y a s) (fun z => op (f z) (g z)) := by
  refine ⟨hb, fun h => hc (hx.cont (Bool.and_eq_true_iff.mp h).1)
    (hy.cont (Bool.and_eq_true_iff.mp h).2), hs,?_⟩
  intro n b r h t ht
  simp only [Summary.zip, get_tabulate, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
  obtain ⟨p, hp, q, hq, rfl⟩ := h
  exact ha (hx.chart hp ht) (hy.chart hq ht) ht

lemma Good.add (hx : Good x f) (hy : Good y g) : Good (x.add y) (fun z => f z + g z) := by
  refine hx.zip hy (op := (· + ·)) ?_ Continuous.add (fun z => (hx.sign z).add (hy.sign z))
    (fun h k ht => h.add k ht)
  intro R
  obtain ⟨K, hk⟩ := hx.bounded R
  obtain ⟨L, hl⟩ := hy.bounded R
  exact ⟨K+L, fun z hz => (abs_add_le ..).trans (add_le_add (hk z hz) (hl z hz))⟩

lemma holds_times {a b : Scalar.Sign} {u v : ℝ} (h : Scalar.Holds a u) (g : Scalar.Holds b v) :
    Scalar.Holds (signTimes a b) (u * v) := by
  have m := h.mul g (r := u * v) ⟨id, id⟩
  refine ⟨m.nn, m.np, ?_, ?_⟩ <;>
    simp only [signTimes, Bool.or_eq_true, Bool.and_eq_true]
  · rintro (p | p)
    · exact mul_pos (h.pos p.1) (g.pos p.2)
    · exact mul_pos_of_neg_of_neg (h.neg p.1) (g.neg p.2)
  · rintro (p | p)
    · exact mul_neg_of_pos_of_neg (h.pos p.1) (g.neg p.2)
    · exact mul_neg_of_neg_of_pos (h.neg p.1) (g.pos p.2)

lemma Good.mul (hx : Good x f) (hy : Good y g) : Good (x.mul y) (fun z => f z * g z) := by
  refine hx.zip hy (op := (· * ·)) ?_ Continuous.mul
    (fun z => holds_times (hx.sign z) (hy.sign z)) (fun h k ht => h.mul k ht)
  intro R
  obtain ⟨K, hk⟩ := hx.bounded R
  obtain ⟨L, hl⟩ := hy.bounded R
  refine ⟨K*L, fun z hz => ?_⟩
  rw [abs_mul]
  exact mul_le_mul (hk z hz) (hl z hz) (abs_nonneg _) ((abs_nonneg _).trans (hk z hz))

lemma Good.neg (hx : Good x f) : Good x.neg (fun z => -f z) := by
  refine hx.map (op := Neg.neg) continuous_neg (fun z => (hx.sign z).flip) ?_
  rintro p q t z h ht e
  cases e
  exact h.neg ht

lemma Good.sigmoid (hx : Good x f) : Good x.sigmoid (Real.sigmoid ∘ f) := by
  refine hx.map continuous_sigmoid' (fun z => positive (Real.sigmoid_pos _)) ?_
  rintro p q t z h ht e
  cases e
  exact h.sigmoid ht

def Models (x : Option Summary) (f : Option Fn) :=
  ∀ a, x = some a → ∃ g, f = some g ∧ Good a g

lemma Good.models (hx : Good x f) : Models (some x) (some f) := by
  intro a e
  cases e
  exact ⟨_, rfl, hx⟩

lemma Models.bind {a : Option Summary} {b : Option Fn} (h : Models a b)
    {A : Summary → Option Summary} {B : Fn → Option Fn}
    (k : ∀ {x f}, Good x f → Models (A x) (B f)) : Models (a.bind A) (b.bind B) := by
  intro y e
  obtain ⟨x, hx, he⟩ := Option.bind_eq_some_iff.mp e
  obtain ⟨f, rfl, hf⟩ := h _ hx
  exact k hf y he

lemma Good.inv (hx : Good x f) : Models x.inv (inverse f) := by
  unfold Summary.inv
  split
  next ok =>
    obtain ⟨hn, hc⟩ := Bool.and_eq_true_iff.mp ok
    have hz : ∀ z, f z ≠ 0 := fun z => (hx.sign z).nonzero hn
    have hi := (hx.cont hc).inv₀ hz
    rw [inverse, ite_eq_left hz]
    apply Good.models
    refine ⟨compact_of_cont hi, fun _ => hi, ?_, ?_⟩
    · intro z
      have h := hx.sign z
      exact ⟨fun a => inv_nonneg.mpr (h.nn a), fun a => inv_nonpos.mpr (h.np a),
        fun a => inv_pos.mpr (h.pos a), fun a => inv_lt_zero.mpr (h.neg a)⟩
    intro n b p e t ht
    simp only [Summary.map, get_tabulate, Option.bind_eq_some_iff] at e
    obtain ⟨q, hq, he⟩ := e
    exact (hx.chart hq ht).inv ht he
  exact fun _ e => nomatch e

lemma Good.power (hx : Good x f) (q : Rat) : Models (x.power q) (power f q) := by
  unfold Summary.power
  split
  next h =>
    have hn : ∀ z, 0 ≤ f z := fun z => (hx.sign z).nn h.2
    have hq : (0 : ℝ) < q := by exact_mod_cast h.1
    rw [Chart.power, ite_eq_left hn]
    apply Good.models
    refine hx.map (op := fun u => u ^ (q:ℝ)) (Real.continuous_rpow_const hq.le)
      (fun z => ?_) ?_
    · split
      next hp => exact positive (Real.rpow_pos_of_pos ((hx.sign z).pos hp) _)
      exact nonneg (Real.rpow_nonneg (hn _) _)
    intro p y t z hp ht e
    exact hp.power ht (hn z) h.1 e
  exact fun _ e => nomatch e

lemma Good.unary (hx : Good x f) (op : Unary) : Models (unary op x) (realUnary op f) := by
  cases op <;> simp only [Chart.unary, realUnary]
  case sign =>
    apply Good.models
    refine ⟨fun _ => ⟨1, fun _ _ => Interval.abs_sign_le_one _⟩,
      (fun h => nomatch h), fun _ => unknown _, ?_⟩
    intro n b p h
    simp at h
  case neg => exact hx.neg.models
  case rect b =>
    apply Good.models
    refine hx.map (op := rect b) ?_ (fun z => nonneg ?_) ?_
    · cases b
      · exact continuous_id.max continuous_const
      · exact continuous_id.abs
    · cases b <;> simp [rect]
    intro p q t z h ht e
    cases e
    exact h.rectify ht b
  case inv => exact hx.inv
  case selfMul =>
    apply Good.models
    refine hx.map (op := fun u => u*u) (continuous_id.mul continuous_id) (fun z => ?_) ?_
    · split
      next k => exact positive (mul_self_pos.mpr ((hx.sign z).nonzero k))
      exact nonneg (mul_self_nonneg _)
    intro p q t z h ht e
    cases e
    simpa [pow_two] using h.pow ht 2
  case natPow n =>
    apply Good.models
    refine hx.map (op := fun u => u^n) (continuous_id.pow n) ?_ ?_
    · intro z
      have hs := hx.sign z
      split
      next h =>
        have ho : Odd n := Nat.odd_iff.mpr h
        exact ⟨fun a => pow_nonneg (hs.nn a) n, fun a => Odd.pow_nonpos ho (hs.np a),
          fun a => pow_pos (hs.pos a) n, fun a => Odd.pow_neg ho (hs.neg a)⟩
      next h =>
        have he : Even n := Nat.even_iff.mpr (by omega)
        split
        next k =>
          rcases Bool.or_eq_true_iff.mp k with k | k
          · rw [of_decide_eq_true k, pow_zero]
            exact positive one_pos
          · exact positive (he.pow_pos (hs.nonzero k))
        exact nonneg (he.pow_nonneg _)
    intro p q t z h ht e
    cases e
    exact h.pow ht n
  case power q =>
    split
    · exact hx.inv.bind (fun h => h.power _)
    · exact hx.power _
  case exp =>
    exact (hx.map Real.continuous_exp (fun _ => positive (Real.exp_pos _))
      (fun _ h ht e => h.exp ht e)).models
  case sin =>
    apply Good.models
    refine hx.map Real.continuous_sin (fun _ => unknown _) ?_
    intro p q t z h ht e
    cases e
    exact h.sin ht
  case cos =>
    apply Good.models
    refine hx.map Real.continuous_cos (fun _ => unknown _) ?_
    intro p q t z h ht e
    cases e
    exact h.cos ht
  case tanh =>
    apply Good.models
    refine hx.map continuous_tanh' (fun _ => unknown _) ?_
    intro p q t z h ht e
    cases e
    exact h.tanh ht
  case sigmoid => exact hx.sigmoid.models
  case silu => exact (hx.mul hx.sigmoid).models
  case gelu =>
    apply Good.models
    refine hx.map (op := fun u => u * normCdf u) (continuous_id.mul Gelu.continuous_normCdf)
      (fun _ => unknown _) ?_
    intro p q t z h ht e
    cases e
    exact h.gelu ht
  case softplus =>
    apply Good.models
    refine ⟨?_, (fun h => nomatch h), fun _ => nonneg (soft_nn _),?_⟩
    · intro R
      obtain ⟨M, hm⟩ := hx.bounded R
      refine ⟨M+1, fun z hz => ?_⟩
      rw [Function.comp_apply, abs_of_nonneg (soft_nn _)]
      have h := max_le (le_abs_self _ |>.trans (hm z hz)) ((abs_nonneg _).trans (hm z hz))
      linarith [(le_abs_self _).trans (soft_error (f z))]
    intro n b p e t ht
    change (x.map (some ∘ Patch.softplus) nn).get n b = some p at e
    simp only [Summary.map, get_tabulate] at e
    obtain ⟨q, hq, eq⟩ := Option.bind_eq_some_iff.mp e
    cases eq
    exact (hx.chart hq ht).softplus ht

lemma Good.extreme (hx : Good x f) (hy : Good y g) (b : Bool) :
    Good (x.extreme y b) (fun z => extreme b (f z) (g z)) := by
  obtain ⟨_, e, hd⟩ := (hx.add hy.neg).unary (.rect false) _ rfl
  cases e
  have eq (a c : ℝ) :
      Chart.extreme b a c = if b then c + rect false (a + -c) else a + -rect false (a + -c) := by
    rcases le_total a c with h|h
    · cases b <;> simp [Chart.extreme, rect, max_eq_right h, min_eq_left h,
        max_eq_right (show a + -c ≤ 0 by linarith)]
    · cases b <;> simp [Chart.extreme, rect, max_eq_left h, min_eq_right h,
        max_eq_left (show 0 ≤ a + -c by linarith)]
  simp only [eq]
  cases b
  · exact hx.add hd.neg
  · exact hy.add hd

lemma share_range (d : ℝ) : 0 ≤ share d ∧ share d ≤ 1 := by
  rcases Real.sign_apply_eq d with h|h|h <;> norm_num [share, h]

lemma Patch.Has.share {p : Patch} {t d : ℝ} (h : p.Has t d) (ht : 1 ≤ t) :
    p.share.Has t (Chart.share d) := by
  have pt (c : Rat) : Encloses t (point c).p (c : ℝ) :=
    point_has c (by simpa [Radius.At, point] using ht)
  unfold Patch.share
  split
  next hz =>
    intro r
    have hd := h r
    simp [List.isEmpty_iff.mp hz, Encloses] at hd
    simpa [hd, Chart.share] using pt (1/2)
  split
  next k hk =>
    intro r
    have hs := (h.peak ht hk r).2.sign
    split at hs
    next hp => simpa [Chart.share, hp, Real.sign_of_pos hs] using pt 1
    next hn => simpa [Chart.share, hn, Real.sign_of_neg hs] using pt 0
  intro _
  apply noise_has ht
  simpa [abs_of_nonneg (share_range d).1] using (share_range d).2

lemma Good.share (hx : Good x f) (hy : Good y g) :
    Good (x.share y) (fun z => share (f z - g z)) := by
  refine ⟨fun _ => ⟨1, fun z _ => ?_⟩, (fun h => nomatch h),
    fun z => nonneg (share_range _).1, ?_⟩
  · rw [abs_of_nonneg (share_range _).1]
    exact (share_range _).2
  intro n b p e t ht
  change ((x.add y.neg).map (some ∘ Patch.share) nn).get n b = some p at e
  simp only [Summary.map, get_tabulate, Option.bind_eq_some_iff, Function.comp_apply,
    Option.some.injEq] at e
  obtain ⟨q, hq, rfl⟩ := e
  exact ((hx.add hy.neg).chart hq ht).share ht

lemma Good.binary (hx : Good x f) (hy : Good y g) (op : Binary) :
    Models (binary op x y) (realBinary op f g) := by
  cases op <;> simp only [Chart.binary, realBinary, sub_eq_add_neg]
  · exact (hx.add hy).models
  · exact (hx.add hy.neg).models
  · exact (hx.mul hy).models
  · simp only [Option.map_eq_bind]
    exact hy.inv.bind (fun h => (hx.mul h).models)
  · exact (hx.extreme hy _).models
  · exact (hx.share hy).models
  · simp only [maskMul_eq]
    exact (hx.mul hy).models

lemma good_input : Good calculus.input id := by
  refine ⟨compact_of_cont continuous_id, fun _ => continuous_id, fun _ => unknown _,?_⟩
  intro n b p e t ht
  simp only [calculus, get_tabulate, Option.some.injEq] at e
  subst p
  intro _
  refine ⟨_, 0, ⟨if b then -1 else 1,?_, rfl⟩, rfl,?_⟩
  · cases b <;> norm_num
  · cases n <;> cases b <;> simp [arg, scale, Real.rpow_neg (by linarith : 0 ≤ t)]

lemma good_const (q : Rat) : Good (calculus.const q) (fun _ => q) := by
  refine ⟨compact_of_cont continuous_const, fun _ => continuous_const,?_,?_⟩
  · intro z
    apply Scalar.literal_sound
    simp [Scalar.Precision.halfUlp]
  intro n b p e t _
  simp only [calculus, get_tabulate, Option.some.injEq] at e
  subst p
  exact point_has q

lemma step_sound {a : Array (Option Summary)} {b : Array (Option Fn)}
    (h : ∀ i : Nat, Models a[i]?.join b[i]?.join) (c : Code) :
    Models (step calculus a c) (step reals b c) := by
  cases c with
  | input => exact good_input.models
  | const q => exact (good_const q).models
  | unary op i => exact (h i).bind fun hx => hx.unary op
  | binary op i j => exact (h i).bind fun hx => (h j).bind fun hy => hx.binary hy op

@[simp] lemma table_size {α : Type} (a : Algebra α) (cs : List Code) : (table a cs).size = cs.length := by
  induction cs using List.reverseRecOn with
  | nil => rfl
  | append_singleton cs c ih =>
    simp [table, List.foldl_append] at *
    exact ih

theorem table_sound (cs : List Code) :
    ∀ i : Nat, Models (table calculus cs)[i]?.join (table reals cs)[i]?.join := by
  induction cs using List.reverseRecOn with
  | nil => simp [table, Models]
  | append_singleton cs c ih =>
    intro i
    have push {β} (b : Algebra β) :
        table b (cs ++ [c]) = (table b cs).push (step b (table b cs) c) := by
      simp [table, List.foldl_append]
    rw [push, push, Array.getElem?_push, Array.getElem?_push, table_size, table_size]
    split
    · exact step_sound ih c
    · exact ih i

theorem eval_sound (p : List Code) : Models (eval calculus p) (eval reals p) := by
  change Models (table calculus p).back?.join (table reals p).back?.join
  rw [Array.back?_eq_getElem?, Array.back?_eq_getElem?, table_size, table_size]
  exact table_sound p _

end
end TensorEngine.Core.Chart
