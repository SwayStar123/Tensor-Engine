import TensorEngine.Proofs.Core.ChartOdd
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
  | .neg => some fun z => -f z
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
  | .erf => some fun z => ScalarErf.erf (f z)
  | .erfSlope => some (Interval.RJ.erf1 ∘ f)
  | .asinh => some (Real.arsinh ∘ f)
  | .atan => some (Real.arctan ∘ f)
  | .log => if ∀ z, 0 < f z then some (Real.log ∘ f) else none

def realBinary (op : Binary) (f g : Fn) : Option Fn :=
  match op with
  | .add => some fun z => f z + g z
  | .sub => some fun z => f z - g z
  | .mul => some fun z => f z * g z
  | .div => (inverse g).map fun h z => f z * h z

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
  floors : ∀ {l : Rat}, x.lo = some l → ∀ z, (l:ℝ) ≤ f z
  ceils : ∀ {h : Rat}, x.hi = some h → ∀ z, f z ≤ (h:ℝ)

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
  refine ⟨?_, fun h => hc.comp (hx.cont h), hs,?_, nofun, nofun⟩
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
    (hy.cont (Bool.and_eq_true_iff.mp h).2), hs,?_, nofun, nofun⟩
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

lemma Good.mul (hx : Good x f) (hy : Good y g) : Good (x.mul y) (fun z => f z * g z) := by
  refine hx.zip hy (op := (· * ·)) ?_ Continuous.mul
    (fun z => (hx.sign z).mul (hy.sign z) ⟨id, id⟩) (fun h k ht => h.mul k ht)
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

lemma Good.odd (hx : Good x f) {φ : Odd} {g g' : Fn} (hφ : φ.Real g g') :
    Good (x.map (some ∘ Patch.odd φ)) (g ∘ f) :=
  hx.map (continuous_iff_continuousAt.mpr fun z => (hφ.deriv z).continuousAt) (fun _ => unknown _)
    (fun _ h ht e => by cases e; exact h.odd hφ ht)

lemma Good.floor (hx : Good x f) {l : Rat} (h : x.floor = some l) (z : ℝ) : (l:ℝ) ≤ f z := by
  cases hl : x.lo <;> simp [Summary.floor, hl] at h
  · obtain ⟨hn, rfl⟩ := h
    simpa using (hx.sign z).nn hn
  · subst h
    exact hx.floors hl z

lemma Good.ceil (hx : Good x f) {h : Rat} (e : x.ceil = some h) (z : ℝ) : f z ≤ (h:ℝ) := by
  cases hh : x.hi <;> simp [Summary.ceil, hh] at e
  · obtain ⟨hn, rfl⟩ := e
    simpa using (hx.sign z).np hn
  · subst e
    exact hx.ceils hh z

lemma Good.magnitude (hx : Good x f) {m : Rat} (h : x.magnitude = some m) (z : ℝ) : |f z| ≤ (m:ℝ) := by
  simp only [Summary.magnitude, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
  obtain ⟨l, hl, u, hu, rfl⟩ := h
  have b := abs_le_max_abs_abs (hx.floor hl z) (hx.ceil hu z)
  simpa [Rat.cast_max, Rat.cast_abs] using b

lemma Good.bound (hx : Good x f) {b : Option Rat × Option Rat}
    (hl : ∀ l, b.1 = some l → ∀ z, (l:ℝ) ≤ f z) (hh : ∀ h, b.2 = some h → ∀ z, f z ≤ (h:ℝ)) :
    Good (x.bound b) f := by
  refine ⟨hx.bounded, hx.cont, fun z => ?_, hx.chart, fun h => hl _ h, fun h => hh _ h⟩
  have s := hx.sign z
  constructor <;> simp only [Summary.bound, Bool.or_eq_true, Option.any_eq_true, decide_eq_true_eq]
  · rintro (p | ⟨l, e, p⟩)
    · exact s.nn p
    · exact le_trans (by exact_mod_cast p) (hl l e z)
  · rintro (p | ⟨l, e, p⟩)
    · exact s.np p
    · exact le_trans (hh l e z) (by exact_mod_cast p)
  · rintro (p | ⟨l, e, p⟩)
    · exact s.pos p
    · exact lt_of_lt_of_le (by exact_mod_cast p) (hl l e z)
  · rintro (p | ⟨l, e, p⟩)
    · exact s.neg p
    · exact lt_of_le_of_lt (hh l e z) (by exact_mod_cast p)

lemma unaryBounds_sound (hx : Good x f) {op : Unary} {g : Fn} (hg : realUnary op f = some g) :
    (∀ l, (unaryBounds op x).1 = some l → ∀ z, (l:ℝ) ≤ g z) ∧
    (∀ h, (unaryBounds op x).2 = some h → ∀ z, g z ≤ (h:ℝ)) := by
  cases op <;> simp only [unaryBounds]
  all_goals try (constructor <;> intro _ e <;> cases e <;> done)
  case neg =>
    cases hg
    constructor <;> intro l e z <;> obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp e <;> push_cast
    · exact neg_le_neg (hx.ceil ha z)
    · exact neg_le_neg (hx.floor ha z)
  case tanh =>
    cases hg
    constructor <;> intro l e z <;> cases e <;> push_cast
    · exact (Real.neg_one_lt_tanh _).le
    · exact (Real.tanh_lt_one _).le
  case sin =>
    cases hg
    constructor <;> intro l e z <;> cases e <;> push_cast
    · exact Real.neg_one_le_sin _
    · exact Real.sin_le_one _
  case cos =>
    cases hg
    constructor <;> intro l e z <;> cases e <;> push_cast
    · exact Real.neg_one_le_cos _
    · exact Real.cos_le_one _
  case sigmoid =>
    cases hg
    constructor <;> intro l e z <;> cases e <;> push_cast
    · exact (Real.sigmoid_pos _).le
    · exact (Real.sigmoid_lt_one _).le
  case natPow n =>
    cases hg
    split
    · constructor <;> intro l e z <;> obtain ⟨a, ha, rfl⟩ := Option.map_eq_some_iff.mp e <;> push_cast
      · obtain ⟨ha, hp⟩ := Option.filter_eq_some_iff.mp ha
        have hp : (0:ℝ) ≤ a := by exact_mod_cast of_decide_eq_true hp
        exact pow_le_pow_left₀ hp (hx.floor ha z) n
      · exact (le_abs_self _).trans ((abs_pow _ _).le.trans
          (pow_le_pow_left₀ (abs_nonneg _) (hx.magnitude ha z) n))
    · constructor <;> intro _ e <;> cases e

lemma binaryBounds_sound (hx : Good x f) (hy : Good y g) {op : Binary} {w : Fn}
    (hw : realBinary op f g = some w) :
    (∀ l, (binaryBounds op x y).1 = some l → ∀ z, (l:ℝ) ≤ w z) ∧
    (∀ h, (binaryBounds op x y).2 = some h → ∀ z, w z ≤ (h:ℝ)) := by
  cases op <;> simp only [binaryBounds]
  case div => constructor <;> intro _ e <;> cases e
  case add =>
    cases hw
    constructor <;> intro l e z
    · obtain ⟨a, ha, b, hb, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
      push_cast
      exact add_le_add (hx.floor ha z) (hy.floor hb z)
    · obtain ⟨a, ha, b, hb, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
      push_cast
      exact add_le_add (hx.ceil ha z) (hy.ceil hb z)
  case sub =>
    cases hw
    constructor <;> intro l e z
    · obtain ⟨a, ha, b, hb, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
      push_cast
      exact sub_le_sub (hx.floor ha z) (hy.ceil hb z)
    · obtain ⟨a, ha, b, hb, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
      push_cast
      exact sub_le_sub (hx.ceil ha z) (hy.floor hb z)
  case mul =>
    cases hw
    have mag : ∀ m, (x.magnitude.bind fun a => y.magnitude.map (a * ·)) = some m → ∀ z, |f z * g z| ≤ (m:ℝ) := by
      intro m e z
      obtain ⟨a, ha, b, hb, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
      rw [abs_mul]
      push_cast
      exact mul_le_mul (hx.magnitude ha z) (hy.magnitude hb z) (abs_nonneg _)
        ((abs_nonneg _).trans (hx.magnitude ha z))
    constructor
    · intro l e z
      rcases Option.or_eq_some_iff.mp e with e | ⟨-, e⟩
      · obtain ⟨a, ⟨ha, pa⟩, b, ⟨hb, pb⟩, rfl⟩ := by simpa [Option.bind_eq_some_iff] using e
        have pa : (0:ℝ) ≤ a := by exact_mod_cast pa
        have pb : (0:ℝ) ≤ b := by exact_mod_cast pb
        push_cast
        exact mul_le_mul (hx.floor ha z) (hy.floor hb z) pb (pa.trans (hx.floor ha z))
      · obtain ⟨m, hm, rfl⟩ := Option.map_eq_some_iff.mp e
        push_cast
        exact neg_le_of_abs_le (mag m hm z)
    · exact fun m e z => le_of_abs_le (mag m e z)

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
    refine ⟨compact_of_cont hi, fun _ => hi, ?_, ?_, nofun, nofun⟩
    · intro z
      have h := hx.sign z
      exact ⟨fun a => inv_nonneg.mpr (h.nn a), fun a => inv_nonpos.mpr (h.np a),
        fun a => inv_pos.mpr (h.pos a), fun a => inv_lt_zero.mpr (h.neg a)⟩
    intro n b p e t ht
    simp only [Summary.map, get_tabulate, Option.bind_eq_some_iff] at e
    obtain ⟨q, hq, he⟩ := e
    exact (hx.chart hq ht).inv ht he
  exact fun _ e => nomatch e

lemma Good.log (hx : Good x f) : Models x.log (realUnary .log f) := by
  unfold Summary.log
  split
  next ok =>
    obtain ⟨hn, hc⟩ := Bool.and_eq_true_iff.mp ok
    have hz : ∀ z, 0 < f z := fun z => (hx.sign z).pos hn
    have hl := (hx.cont hc).log fun z => (hz z).ne'
    rw [realUnary, if_pos hz]
    apply Good.models
    refine ⟨compact_of_cont hl, fun _ => hl, fun _ => unknown _, ?_, nofun, nofun⟩
    intro n b p e t ht
    simp only [Summary.map, get_tabulate, Option.bind_eq_some_iff] at e
    obtain ⟨q, hq, he⟩ := e
    exact (hx.chart hq ht).log ht (hz _) he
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
      (fun z => ⟨fun _ => Real.rpow_nonneg (hn _) _, nofun,
        fun p => Real.rpow_pos_of_pos ((hx.sign z).pos p) _, nofun⟩) ?_
    intro p y t z hp ht e
    exact hp.power ht (hn z) h.1 e
  exact fun _ e => nomatch e

lemma Good.unary (hx : Good x f) (op : Unary) : Models (unary op x) (realUnary op f) := by
  cases op <;> simp only [Chart.unary, realUnary]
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
  case natPow n =>
    apply Good.models
    refine hx.map (op := fun u => u^n) (continuous_id.pow n) ?_ ?_
    · intro z
      split
      next h => exact nonneg ((even_iff_two_dvd.mpr (Nat.dvd_of_mod_eq_zero h)).pow_nonneg _)
      exact unknown _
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
  case erf => exact (hx.odd erf_real).models
  case asinh => exact (hx.odd asinh_real).models
  case atan => exact (hx.odd atan_real).models
  case erfSlope =>
    exact (hx.map (continuous_iff_continuousAt.mpr fun z => (Interval.hasDerivAt_erf1 z).continuousAt)
      (fun _ => positive (erfSlope_le _).2.1) (fun _ h ht e => by cases e; exact h.erfSlope ht)).models
  case log => exact hx.log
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
    refine ⟨?_, (fun h => nomatch h), fun _ => nonneg (soft_nn _),?_, nofun, nofun⟩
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

lemma Good.binary (hx : Good x f) (hy : Good y g) (op : Binary) :
    Models (binary op x y) (realBinary op f g) := by
  cases op <;> simp only [Chart.binary, realBinary, sub_eq_add_neg]
  · exact (hx.add hy).models
  · exact (hx.add hy.neg).models
  · exact (hx.mul hy).models
  · simp only [Option.map_eq_bind]
    exact hy.inv.bind (fun h => (hx.mul h).models)

lemma Good.calculusUnary (hx : Good x f) (op : Unary) :
    Models (calculus.unary op x) (realUnary op f) := by
  intro a e
  obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp e
  obtain ⟨g, hg, good⟩ := hx.unary op u hu
  exact ⟨g, hg, good.bound (unaryBounds_sound hx hg).1 (unaryBounds_sound hx hg).2⟩

lemma Good.calculusBinary (hx : Good x f) (hy : Good y g) (op : Binary) :
    Models (calculus.binary op x y) (realBinary op f g) := by
  intro a e
  obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp e
  obtain ⟨w, hw, good⟩ := hx.binary hy op u hu
  exact ⟨w, hw, good.bound (binaryBounds_sound hx hy hw).1 (binaryBounds_sound hx hy hw).2⟩

lemma good_input : Good calculus.input id := by
  refine ⟨compact_of_cont continuous_id, fun _ => continuous_id, fun _ => unknown _,?_, nofun, nofun⟩
  intro n b p e t ht
  simp only [calculus, get_tabulate, Option.some.injEq] at e
  subst p
  intro _
  refine ⟨_, 0, ⟨if b then -1 else 1,?_, rfl⟩, rfl,?_⟩
  · cases b <;> norm_num
  · cases n <;> cases b <;> simp [arg, scale, Real.rpow_neg (by linarith : 0 ≤ t)]

lemma good_const (q : Rat) : Good (calculus.const q) (fun _ => q) := by
  refine Good.bound ⟨compact_of_cont continuous_const, fun _ => continuous_const,?_,?_,
    by rintro _ ⟨⟩, by rintro _ ⟨⟩⟩
    (fun l e _ => by cases e; exact le_rfl) (fun l e _ => by cases e; exact le_rfl)
  · intro z
    apply Scalar.literal_sound
    simp [Scalar.Precision.halfUlp]
  intro n b p e t _
  simp only [get_tabulate, Option.some.injEq] at e
  subst p
  exact point_has q

lemma step_sound {a : Array (Option Summary)} {b : Array (Option Fn)}
    (h : ∀ i : Nat, Models a[i]?.join b[i]?.join) (c : Code) :
    Models (step calculus a c) (step reals b c) := by
  cases c with
  | input => exact good_input.models
  | const q => exact (good_const q).models
  | unary op i => exact (h i).bind fun hx => hx.calculusUnary op
  | binary op i j => exact (h i).bind fun hx => (h j).bind fun hy => hx.calculusBinary hy op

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
