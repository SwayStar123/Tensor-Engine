import TensorEngine.Core.Shift
import TensorEngine.Proofs.Core.Series
import TensorEngine.Proofs.Core.NestLine

open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.Core.Interval.Nest

open Series

/-- At translation δ, an accepted slot agrees with its series plus the recorded linear term. -/
def Tracks (t δ x : ℝ) (A : Option Moving) :=
  ∀ a, A = some a → Fits t a.p (x - a.slope * δ)

variable {t δ x y m v : ℝ} {a b : Option Moving} {z : Series}

lemma stationary {u : Moving} {p : Series} (ha : Tracks t δ x a) (hu : a = some u)
    (h : u.stationary = some p) : Fits t p x := by
  unfold Moving.stationary at h
  split at h
  · rename_i he
    obtain rfl := Option.some.inj h
    simpa [he] using ha u hu
  · contradiction

lemma Tracks.neg (ha : Tracks t δ x a) : Tracks t δ (-x) (a.map Moving.neg) := by
  intro u hu
  obtain ⟨c, hc, rfl⟩ := Option.map_eq_some_iff.mp hu
  simpa [Moving.neg, neg_sub, sub_eq_add_neg, add_comm] using (ha c hc).neg

lemma Tracks.product (ht : Series.unit.Mem t) (ha : Tracks t δ x a) (hb : Tracks t δ y b) :
    Tracks t δ (x * y) (Moving.product a b) := by
  intro u hu
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨A, hA, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨d, hd, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨B, hB, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  simpa using ((stationary ha hc hA).mul (stationary hb hd hB)).trim ht degree

lemma tracked {I : Ival} (h : I.Mem x) : Tracks t δ x (Moving.fixed [I]) := by
  intro u hu
  obtain rfl := Option.some.inj hu
  simpa using single (x := t) h

lemma moving_slots {ρ : ℕ → ℝ} {Y : Option Moving} {B : ℕ → Option Moving}
    {box : List Ival} {M : Ival} {X : Series} (ht : Series.unit.Mem t)
    (hy : Tracks t δ y Y) (hb : ∀ i, Tracks t δ (ρ i) (B i)) :
    Ops.Sound (Tracks t δ) (valOps ρ y) { movingOps X M box with var := Y, param := B } where
  rat q := tracked (Ival.mem_rat q)
  pi := tracked Ival.mem_pi
  param := hb
  var := hy
  add {x y A B} ha hb a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w, hw, rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [Moving.add, valOps, Int.cast_add]
    convert (ha u hu).add (hb w hw) using 1
    ring
  sub {x y A B} ha hb a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w, hw, rfl⟩ := Option.map_eq_some_iff.mp h
    simp only [Moving.add, Moving.neg, valOps, Int.cast_add, Int.cast_neg]
    convert (ha u hu).add (hb w hw).neg using 1
    ring
  neg := Tracks.neg
  mul := Tracks.product ht
  sq ha := by simpa only [valOps, movingOps, pow_two] using Tracks.product ht ha ha
  exp ha a h := by
    obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨p, hp, h⟩ := Option.bind_eq_some_iff.mp h
    obtain rfl := Option.some.inj h
    simpa [valOps] using (stationary ha hu hp).exponential ht
  inv _ h := by contradiction
  sqrt _ h := by contradiction
  log1p _ h := by contradiction
  tanh _ _ h := by contradiction
  erf _ _ h := by contradiction
  sin _ h := by contradiction
  softplus _ h := by contradiction
  abs _ h := by contradiction
  sign _ h := by contradiction

lemma moving_sound {θ : ℕ → ℝ} {box : List Ival} {M : Ival}
    (ht : Series.unit.Mem t) (hθ : InBox box θ) (hm : M.Mem m) (hz : Fits t z x) :
    Ops.Sound (Tracks t δ) (valOps (push [m + δ] θ) (x - δ)) (movingOps z M box) := by
  refine moving_slots (X := z) (M := M) (box := box) ht ?_ ?_
  · intro a h
    obtain rfl := Option.some.inj h
    simpa [valOps, sub_eq_add_neg] using hz
  · intro i
    cases i with
    | zero =>
      intro a h
      obtain rfl := Option.some.inj h
      simpa [valOps, push] using single (x := t) hm
    | succ i => exact tracked (hθ i)

lemma fixed_tracked {p : Series} (h : Fits t p x) : Tracks t 0 x (Moving.fixed p) := by
  intro u hu
  obtain rfl := Option.some.inj hu
  simpa using h

lemma moving_mem {θ : ℕ → ℝ} {box : List Ival} {M : Ival} {g : Inner}
    (ht : Series.unit.Mem t) (hθ : InBox box θ) (hm : M.Mem m) (hz : Fits t z x)
    {A : Moving} {K : Series} (h : output (movingOps z M box) g.p g.k = some (some A))
    (hK : A.stationary = some K) (δ : ℝ) :
    Fits t K (g.fn θ (m + δ) (x - δ)) := by
  obtain ⟨St, hSt, h⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (moving_sound (δ := δ) ht hθ hm hz) hSt
  simpa only [Inner.fn, denote, hs, Option.elim_some] using stationary (hr g.k) h hK

lemma line_mem {M V : Ival} {p : Series} (hm : M.Mem m) (hv : V.Mem v)
    (h : Fits v p x) : Holds (v - m) x (Series.line M V p) := by
  induction p generalizing x with
  | nil =>
    obtain rfl : x = 0 := h
    exact ⟨_, _, Ival.mem_zero, Ival.mem_zero, by ring⟩
  | cons c p ih =>
    obtain ⟨u, w, hu, hw, rfl⟩ := h
    obtain ⟨y, d, hy, hd, rfl⟩ := ih hw
    exact ⟨_, _, Ival.memAt_add hu (Ival.mem_mul hm hy), Ival.memAt_add hy (Ival.mem_mul hv hd), by ring⟩


local notation "φ" => gaussianPDFReal 0 1

variable {G : ℕ}

def point (G : ℕ) (n : ℤ) : ℝ := n / 2 ^ G

lemma point_mono {a b : ℤ} (h : a ≤ b) : point G a ≤ point G b :=
  div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)

lemma point_sub (G : ℕ) (a b : ℤ) : point G (b - a) = point G b - point G a :=
  (width_div G a b).symm

lemma tilt_mem {δ : ℝ} (hd : δ ∈ Icc (0 : ℝ) 1) :
    Fits δ Series.tilt (Real.exp (-(δ ^ 2 / 2))) := by
  refine Series.Fits.exponential ?_ (Series.mem_unit hd)
  exact ⟨_, _, Ival.mem_zero, ⟨_, _, Ival.mem_zero, Series.single (Ival.memAt_neg IJ.mem_half), rfl⟩, by ring⟩

def weighted (f : ℝ → ℝ) (δ z : ℝ) := f (z - δ) * φ z * Real.exp (δ * z)

lemma shift_eq (f : ℝ → ℝ) (δ z : ℝ) :
    f (z - δ) * φ (z - δ) = Real.exp (-(δ ^ 2 / 2)) * weighted f δ z := by
  have e : φ (z - δ) = φ z * Real.exp (-(δ ^ 2 / 2)) * Real.exp (δ * z) := by
    simp only [gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, mul_assoc, ← Real.exp_add]
    ring_nf
  rw [e, weighted]
  ring

variable {α : Type} {cellFn : ℤ → ℤ → Option α} {combine : α → α → α}

lemma walk_order {a : ℤ} {ps : List ℤ} {A B : α}
    (h : walk cellFn combine A a ps = some B) : a ≤ ps.getLastD a := by
  induction ps generalizing a A with
  | nil => simp
  | cons b ps ih =>
    simp only [walk] at h
    obtain ⟨_, hab, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    have ha : a < b := by
      by_contra hn
      simp [guard, hn] at hab
    rw [List.getLastD_cons]
    exact ha.le.trans (ih h)

lemma walk_sound {R : α → ℝ → Prop} {A B : α} {a : ℤ} {ps : List ℤ} {y : ℝ} {f : ℝ → ℝ}
    (h : walk cellFn combine A a ps = some B) (ha : R A y)
    (hadd : ∀ {u v x z}, R u x → R v z → R (combine u v) (x + z))
    (hf : ∀ {l r C}, a ≤ l → l < r → r ≤ ps.getLastD a → cellFn l r = some C →
      R C (∫ z in point G l..point G r, f z) ∧ IntervalIntegrable f volume (point G l) (point G r)) :
    R B (y + ∫ z in point G a..point G (ps.getLastD a), f z) ∧
    IntervalIntegrable f volume (point G a) (point G (ps.getLastD a)) := by
  induction ps generalizing a A y with
  | nil =>
    obtain rfl : A = B := by simpa [walk] using h
    simpa using ha
  | cons b ps ih =>
    simp only [walk] at h
    obtain ⟨_, hab, h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨L, hL, h⟩ := Option.bind_eq_some_iff.mp h
    have hlt : a < b := by
      by_contra hn
      simp [guard, hn] at hab
    simp only [List.getLastD_cons] at hf ⊢
    obtain ⟨hm, hi⟩ := hf le_rfl hlt (walk_order h) hL
    obtain ⟨hc, hj⟩ := ih h (hadd ha hm) (fun hl => hf (hlt.le.trans hl))
    rw [← intervalIntegral.integral_add_adjacent_intervals hi hj, ← add_assoc]
    exact ⟨hc, hi.trans hj⟩

lemma weighted_int {f : ℝ → ℝ} (hi : Integrable fun z => f z * φ z) (δ a b : ℝ) :
    IntervalIntegrable (weighted f δ) volume a b := by
  have he : weighted f δ = fun z => (Real.exp (-(δ ^ 2 / 2)))⁻¹ * (f (z - δ) * φ (z - δ)) := by
    funext z
    rw [shift_eq, inv_mul_cancel_left₀ (Real.exp_pos _).ne']
  have h := (hi.intervalIntegrable (a := a - δ) (b := b - δ)).comp_sub_right δ
  rw [sub_add_cancel, sub_add_cancel] at h
  rw [he]
  exact h.const_mul _

/-- A power near one, without a logarithmic singularity at u = 1. -/
theorem complement_power (u : ℝ) (hu : -1 < u) (n : ℕ) :
    Real.exp (-(n : ℝ) * Real.log (1 + u)) * (1 - u^2)^n = (1-u)^n := by
  have hp : 0 < 1 + u := by linarith
  rw [neg_mul, Real.exp_neg, Real.exp_nat_mul, Real.exp_log hp, ← inv_pow, ← mul_pow]
  congr 1
  rw [show 1 - u^2 = (1+u)*(1-u) by ring, inv_mul_cancel_left₀ hp.ne']

end TensorEngine.Core.Interval.Nest
