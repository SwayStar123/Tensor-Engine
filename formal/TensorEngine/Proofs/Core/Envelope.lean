import TensorEngine.Core.Envelope
import TensorEngine.Proofs.Core.Program

noncomputable section
namespace TensorEngine.Core.Interval.Nest

def Plane.atR (a : Plane) (v z : ℝ) : ℝ := a.c + a.v * v + a.z * z

variable {v z x y : ℝ} {a b : Bound}

@[simp] lemma at_zero : Plane.zero.atR v z = 0 := by simp [Plane.zero, Plane.atR]

@[simp] lemma at_plus (p q : Plane) : (p.plus q).atR v z = p.atR v z + q.atR v z := by
  simp [Plane.atR, Plane.plus]
  ring

@[simp] lemma at_scale (q : ℚ) (p : Plane) : (p.scale q).atR v z = q * p.atR v z := by
  simp [Plane.atR, Plane.scale]
  ring

structure Rel (v z x : ℝ) (a : Bound) : Prop where
  lo : ∀ p, a.lo = some p → p.atR v z ≤ x
  hi : ∀ p, a.hi = some p → x ≤ p.atR v z
  cap : ∀ p, a.cap = some p → |x| ≤ Real.exp (p.atR v z)
  num : ∀ q, a.num = some q → x = q
  unit : a.unit → 0 ≤ x ∧ x ≤ 1
  negUnit : a.negUnit → 0 ≤ -x ∧ -x ≤ 1

lemma unknown (v z x : ℝ) : Rel v z x {} := by constructor <;> simp

lemma affine (p : Plane) (h : x = p.atR v z) : Rel v z x (.affine p) := by
  constructor <;> simp [Bound.affine, h]

lemma bounded (h : |x| ≤ 1) : Rel v z x { cap := some .zero } := by
  constructor <;> simp [h]

lemma Rel.add (ha : Rel v z x a) (hb : Rel v z y b) : Rel v z (x + y) (a.add b) := by
  constructor <;> simp [Bound.add, Option.bind_eq_some_iff]
  · rintro p l hl m hm rfl
    rw [at_plus]
    exact add_le_add (ha.lo l hl) (hb.lo m hm)
  · rintro p l hl m hm rfl
    rw [at_plus]
    exact add_le_add (ha.hi l hl) (hb.hi m hm)

lemma Rel.neg (ha : Rel v z x a) : Rel v z (-x) a.neg := by
  constructor <;> simp [Bound.neg]
  · exact ha.hi
  · exact ha.lo
  · exact ha.cap
  · simpa using ha.negUnit
  · exact ha.unit

lemma Rel.sub (ha : Rel v z x a) (hb : Rel v z y b) : Rel v z (x - y) (a.sub b) := by
  unfold Bound.sub
  split
  · rename_i h
    obtain ⟨hu, hv⟩ := Bool.and_eq_true_iff.mp h
    obtain ⟨hx, hx'⟩ := ha.unit hu
    obtain ⟨hy, hy'⟩ := hb.unit hv
    constructor <;> simp
    · exact abs_le.mpr ⟨by linarith, by linarith⟩
    · intro he
      have h1 : x = 1 := by simpa using ha.num 1 he
      constructor <;> linarith
    · intro he
      have h1 : y = 1 := by simpa using hb.num 1 he
      constructor <;> linarith
  · exact ha.add hb.neg

lemma Rel.scale (ha : Rel v z x a) (q : ℚ) : Rel v z (q * x) (a.scale q) := by
  have hc : ∀ p, a.scaledCap q = some p → |(q : ℝ) * x| ≤ Real.exp (p.atR v z) := by
    intro p h
    obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp h
    rw [at_plus, Real.exp_add, abs_mul, mul_comm |(q : ℝ)|]
    refine mul_le_mul (ha.cap u hu) ?_ (abs_nonneg _) (Real.exp_pos _).le
    have eq : q.abs = |q| := by
      rcases le_total 0 q with h|h
      · rw [Rat.abs_of_nonneg h, abs_of_nonneg h]
      · rw [Rat.abs_of_nonpos h, abs_of_nonpos h]
    simpa [Plane.atR, eq] using Real.add_one_le_exp (|(q : ℝ)| - 1)
  unfold Bound.scale
  split
  · rename_i h
    have hq : (0 : ℝ) ≤ q := by exact_mod_cast h
    constructor <;> simp
    · intro l hl
      exact mul_le_mul_of_nonneg_left (ha.lo l hl) hq
    · intro l hl
      exact mul_le_mul_of_nonneg_left (ha.hi l hl) hq
    · simpa using hc
  · rename_i h
    have hq : (q : ℝ) ≤ 0 := by exact_mod_cast le_of_not_ge h
    constructor <;> simp
    · intro l hl
      exact mul_le_mul_of_nonpos_left (ha.hi l hl) hq
    · intro l hl
      exact mul_le_mul_of_nonpos_left (ha.lo l hl) hq
    · simpa using hc

lemma Rel.mul (ha : Rel v z x a) (hb : Rel v z y b) : Rel v z (x * y) (a.mul b) := by
  unfold Bound.mul
  cases h : a.num with
  | some q =>
    rw [ha.num q h]
    exact hb.scale q
  | none =>
    cases h' : b.num with
    | some q =>
      rw [hb.num q h', mul_comm]
      exact ha.scale q
    | none =>
      constructor <;> simp [Option.bind_eq_some_iff]
      rintro p l hl m hm rfl
      rw [at_plus, Real.exp_add]
      exact mul_le_mul (ha.cap l hl) (hb.cap m hm) (abs_nonneg _) (Real.exp_pos _).le

lemma shift_bound (q : ℚ) : (q : ℝ) ≤ Real.exp (Bound.shift q) := by
  let k := q.num.natAbs.log2 + 1
  unfold Bound.shift
  rw [min_def]
  split
  · push_cast
    set t := (q : ℝ)
    rw [show t / 2 = t / 4 + t / 4 by ring, Real.exp_add]
    nlinarith [Real.add_one_le_exp (t / 4), sq_nonneg (t / 4 - 1)]
  · have hq : (q : ℝ) = q.num / q.den := by exact_mod_cast (Rat.num_div_den q).symm
    have hd : (1 : ℝ) ≤ q.den := by exact_mod_cast q.pos
    calc
      _ ≤ (q.num.natAbs : ℝ) := by
        rw [hq]
        refine (div_le_iff₀ (by linarith : (0 : ℝ) < q.den)).mpr ?_
        rw [Nat.cast_natAbs, Int.cast_abs]
        exact (le_abs_self _).trans (le_mul_of_one_le_right (abs_nonneg _) hd)
      _ ≤ (2 : ℝ)^k := by exact_mod_cast Nat.lt_log2_self.le
      _ ≤ Real.exp 1 ^ k := pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp 1]) k
      _ = _ := by
        rw [← Real.exp_nat_mul]
        simp [k]

lemma minorant {t s : ℝ} (ht : 0 ≤ t) (he : t ≤ Real.exp s) (u : ℝ) :
    t * (u + (1 - s)) ≤ Real.exp u := by
  calc
    _ ≤ t * Real.exp (u - s) := mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (u - s)]) ht
    _ ≤ Real.exp s * Real.exp (u - s) := mul_le_mul_of_nonneg_right he (Real.exp_pos _).le
    _ = _ := by rw [← Real.exp_add, add_sub_cancel]

lemma Rel.exp (ha : Rel v z x a) (t : ℚ) : Rel v z (Real.exp x) (a.exponential t) := by
  constructor
  · intro p h
    simp only [Bound.exponential] at h
    split at h
    · rename_i ht
      obtain ⟨l, hl, rfl⟩ := Option.map_eq_some_iff.mp h
      rw [at_scale, at_plus]
      have ht' : 0 ≤ (t : ℝ) := by exact_mod_cast ht.le
      refine le_trans (mul_le_mul_of_nonneg_left (add_le_add_left (ha.lo l hl) _) ht') ?_
      simpa [Plane.atR] using minorant ht' (shift_bound t) x
    · obtain rfl := Option.some.inj h
      simpa using (Real.exp_pos x).le
  · simp [Bound.exponential]
  · intro p h
    rw [abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_exp.mpr (ha.hi p h)
  · simp [Bound.exponential]
  · simp only [Bound.exponential, decide_eq_true_eq]
    intro h
    exact ⟨(Real.exp_pos _).le, Real.exp_le_one_iff.mpr (by simpa using ha.hi _ h)⟩
  · simp [Bound.exponential]

lemma Rel.lower {l : ℚ} (ha : Rel v z x a) (h : a.constantLower = some l) : (l : ℝ) ≤ x := by
  unfold Bound.constantLower at h
  split at h
  · rename_i h1
    obtain rfl := Option.some.inj h
    exact (ha.num _ h1).symm.le
  split at h
  · rename_i hu
    obtain rfl := Option.some.inj h
    simpa using (ha.unit hu).1
  obtain ⟨p, hp, h⟩ := Option.bind_eq_some_iff.mp h
  by_cases e : p.v = 0 ∧ p.z = 0
  · obtain rfl : p.c = l := by simpa [guard, e] using h
    simpa [Plane.atR, e.1, e.2] using ha.lo p hp
  · simp [guard, e] at h

lemma Rel.logarithm {y : ℝ} {A D : Bound} (ha : Rel v z y A) (h : A.logarithm = some D) :
    0 < 1 + y ∧ Rel v z (Real.log (1 + y)) D := by
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  have hc : -1 < l := by
    by_contra hn
    simp [guard, hn] at h
  simp [guard, hc] at h
  subst D
  have hp : (-1 : ℝ) < l := by exact_mod_cast hc
  refine ⟨by linarith [ha.lower hl], ?_⟩
  split
  · rename_i h
    have h0 := (show (0 : ℝ) ≤ l by exact_mod_cast h).trans (ha.lower hl)
    constructor <;> simp [Real.log_nonneg (show 1 ≤ 1 + y by linarith)]
  · exact unknown _ _ _

lemma Rel.reciprocal {y : ℝ} {A D : Bound} (ha : Rel v z y A) (h : A.reciprocal = some D) :
    0 < y ∧ Rel v z y⁻¹ D := by
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  have hc : 0 < l := by
    by_contra hn
    simp [guard, hn] at h
  simp [guard, hc] at h
  subst D
  have hpos : (0 : ℝ) < l := by exact_mod_cast hc
  have hy := ha.lower hl
  refine ⟨hpos.trans_le hy, ?_⟩
  constructor <;> simp [Plane.atR, abs_of_pos (hpos.trans_le hy)]
  split
  · rename_i h
    simpa using inv_le_one_of_one_le₀ ((show (1 : ℝ) ≤ l by exact_mod_cast h).trans hy)
  · have hle : y⁻¹ ≤ (l : ℝ)⁻¹ := by simpa using one_div_le_one_div_of_le hpos hy
    exact hle.trans (by simpa using shift_bound l⁻¹)

lemma bounds_sound {ρ : ℕ → ℝ} {B : ℕ → Bound} (hp : ∀ i, Rel v z (ρ i) (B i)) (hx : Rel v z x a)
    (t : ℚ) (r : Bool) : Ops.Sound (Rel v z) (valOps ρ x) (bounds t r B a) where
  rat q := by
    change Rel v z (q : ℝ) (.point q)
    constructor <;> simp [Bound.point, Plane.atR]
    intro h
    simp [h]
  pi := by
    constructor <;> simp [bounds, valOps, Plane.atR]
    · exact Real.pi_gt_three.le
    · exact Real.pi_lt_four.le
  param := hp
  var := hx
  add := Rel.add
  sub := Rel.sub
  neg := Rel.neg
  mul := Rel.mul
  sq {y A} h := by
    simp only [valOps, bounds]
    split
    · rename_i hu
      obtain ⟨h0, h1⟩ := h.unit hu
      have h2 : y ^ 2 ≤ 1 := by nlinarith
      constructor <;> simp [abs_of_nonneg (sq_nonneg y), sq_nonneg, h2]
    · rw [pow_two]
      have h' := h.mul h
      exact ⟨by simp [mul_self_nonneg], h'.hi, h'.cap, h'.num, h'.unit, h'.negUnit⟩
  log1p ha h := ⟨_, rfl, (ha.logarithm h).2⟩
  inv ha h := ⟨_, rfl, (ha.reciprocal h).2⟩
  sqrt {y A D} ha h := by
    obtain rfl := Option.some.inj h
    refine ⟨_, rfl, ?_⟩
    constructor <;> simp [Real.sqrt_nonneg]
    intro p hp
    rw [abs_of_nonneg (Real.sqrt_nonneg _)]
    refine (Real.sqrt_le_sqrt ((le_abs_self y).trans (ha.cap p hp))).trans_eq ?_
    have he : Real.exp (p.atR v z) = Real.exp (2⁻¹ * p.atR v z) ^ 2 := by
      rw [sq, ← Real.exp_add]
      ring_nf
    rw [he, Real.sqrt_sq (Real.exp_pos _).le]
  exp ha := ha.exp t
  tanh _ := bounded (Real.abs_tanh_lt_one _).le
  erf _ := bounded (abs_erf_le_one _)
  sin _ h := ⟨_, rfl, Option.some.inj h ▸ bounded (Real.abs_sin_le_one _)⟩
  abs {y A D} ha h := by
    obtain rfl := Option.some.inj h
    refine ⟨_, rfl, ?_⟩
    constructor <;> simp [abs_nonneg]
    exact ha.cap
  sign _ h := ⟨_, rfl, Option.some.inj h ▸ bounded (abs_sign_le_one _)⟩
  atan _ h := by contradiction
  softplus {y A D} ha h := by
    obtain rfl := Option.some.inj h
    refine ⟨_, rfl, ?_⟩
    constructor <;> simp
    intro p h
    split at h
    · exact (ha.lo p h).trans (by
        unfold softplusR
        exact (Real.log_exp y).symm.le.trans (Real.log_le_log (Real.exp_pos _) (by linarith)))
    · obtain rfl := Option.some.inj h
      rw [at_zero]
      exact Real.log_nonneg (by linarith [Real.exp_pos y])

lemma bound_sound {ρ : ℕ → ℝ} {B : ℕ → Bound} (hp : ∀ i, Rel v z (ρ i) (B i)) (hx : Rel v z x a)
    {t : ℚ} {r : Bool} {p : List Instr} {k : ℕ} (h : output (bounds t r B a) p k = some b) :
    Rel v z (denote p k ρ x) b := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (bounds_sound hp hx t r) hSt
  simpa only [denote, hs, Option.elim_some] using hr k

end TensorEngine.Core.Interval.Nest
