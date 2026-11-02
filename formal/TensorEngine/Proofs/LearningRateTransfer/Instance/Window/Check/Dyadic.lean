import Mathlib.Analysis.Real.Pi.Bounds

/-! Dyadic intervals [lo, hi]·2^−p with outward-rounded arithmetic that reduces in the kernel (`Int`/`Nat` only), and
their soundness: each operation encloses the real operation on every pair of members. The public precision is
`P = 64`; the enclosures of `Check/Elementary.lean` work internally at `W = 128`. -/

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

/-- The public precision. -/
def P : ℕ := 64

/-- The guard precision of the transcendental enclosures (2P, so t² of a P-point is exact). -/
def W : ℕ := 128

/-- The interval [lo·2^−p, hi·2^−p], with p fixed by context (`P` unless stated). -/
structure Ival where
  lo : ℤ
  hi : ℤ

namespace Ival

/-- 2^p as an integer (GMP `Nat.pow` in the kernel). -/
def pow2 (p : ℕ) : ℤ := Int.ofNat (Nat.pow 2 p)

/-- 0 ≤ a, by one match (cheaper in the kernel than `Int.decLe`). -/
def nonneg : ℤ → Bool
  | .ofNat _ => true
  | .negSucc _ => false

/-- a ≤ b. -/
def leB (a b : ℤ) : Bool := nonneg (b - a)

/-- ⌈n / 2^p⌉. -/
def ce (p : ℕ) (n : ℤ) : ℤ := -((-n) >>> p)

/-- ⌈a / b⌉ for b > 0. -/
def cdiv (a b : ℤ) : ℤ := -((-a) / b)

/-- ⌈a / b⌉ on naturals (b > 0). -/
def ceDivN (a b : ℕ) : ℕ := (a + (b - 1)) / b

/-- ⌈a / 2^q⌉ on naturals. -/
def ceShiftN (q a : ℕ) : ℕ := (a + (Nat.pow 2 q - 1)) >>> q

/-- The point n at precision p. -/
def ofIntAt (p : ℕ) (n : ℤ) : Ival := ⟨n * pow2 p, n * pow2 p⟩

/-- The point n. -/
def ofInt (n : ℤ) : Ival := ofIntAt P n

/-- The point 0. -/
def zero : Ival := ⟨0, 0⟩

/-- The point 1. -/
def one : Ival := ofInt 1

/-- An outward enclosure of [a, b]. -/
def ofRat (a b : ℚ) : Ival := ⟨a.num * pow2 P / a.den, cdiv (b.num * pow2 P) b.den⟩

def add (I J : Ival) : Ival := ⟨I.lo + J.lo, I.hi + J.hi⟩

def neg (I : Ival) : Ival := ⟨-I.hi, -I.lo⟩

def sub (I J : Ival) : Ival := ⟨I.lo - J.hi, I.hi - J.lo⟩

/-- Exact multiplication by a natural number. -/
def mulNat (I : Ival) (n : ℕ) : Ival := ⟨I.lo * n, I.hi * n⟩

/-- Division by a positive natural number. -/
def divNat (I : Ival) (n : ℕ) : Ival := ⟨I.lo / n, cdiv I.hi n⟩

/-- Product at precision p: the extreme corner products by the signs of the endpoints, rounded outward. -/
def mulAt (p : ℕ) (I J : Ival) : Ival :=
  if nonneg I.lo then
    if nonneg J.lo then ⟨(I.lo * J.lo) >>> p, ce p (I.hi * J.hi)⟩
    else if nonneg (-J.hi) then ⟨(I.hi * J.lo) >>> p, ce p (I.lo * J.hi)⟩
    else ⟨(I.hi * J.lo) >>> p, ce p (I.hi * J.hi)⟩
  else if nonneg (-I.hi) then
    if nonneg J.lo then ⟨(I.lo * J.hi) >>> p, ce p (I.hi * J.lo)⟩
    else if nonneg (-J.hi) then ⟨(I.hi * J.hi) >>> p, ce p (I.lo * J.lo)⟩
    else ⟨(I.lo * J.hi) >>> p, ce p (I.lo * J.lo)⟩
  else if nonneg J.lo then ⟨(I.lo * J.hi) >>> p, ce p (I.hi * J.hi)⟩
  else if nonneg (-J.hi) then ⟨(I.hi * J.lo) >>> p, ce p (I.lo * J.lo)⟩
  else
    let a := I.lo * J.hi
    let b := I.hi * J.lo
    let c := I.lo * J.lo
    let d := I.hi * J.hi
    ⟨(if leB a b then a else b) >>> p, ce p (if leB c d then d else c)⟩

/-- The tight square at precision p. -/
def sqAt (p : ℕ) (I : Ival) : Ival :=
  if nonneg I.lo then ⟨(I.lo * I.lo) >>> p, ce p (I.hi * I.hi)⟩
  else if nonneg (-I.hi) then ⟨(I.hi * I.hi) >>> p, ce p (I.lo * I.lo)⟩
  else if leB (-I.lo) I.hi then ⟨0, ce p (I.hi * I.hi)⟩
  else ⟨0, ce p (I.lo * I.lo)⟩

/-- 1/x on a positive interval at precision p. -/
def invPos (p : ℕ) (I : Ival) : Ival := ⟨pow2 (2 * p) / I.hi, cdiv (pow2 (2 * p)) I.lo⟩

/-- `inv` is sound when this holds: 0 < lo or hi < 0. -/
def invOk (I : Ival) : Bool := !nonneg (-I.lo) || !nonneg I.hi

/-- 1/x at precision p (the dummy [0, 0] when `invOk` fails). -/
def invAt (p : ℕ) (I : Ival) : Ival :=
  if !nonneg (-I.lo) then invPos p I else if !nonneg I.hi then neg (invPos p (neg I)) else ⟨0, 0⟩

/-- Newton's iteration for ⌊√n⌋ from above, stopping when it stops decreasing (`bif` on `Nat.blt` reduces faster
    in the kernel than a decidable `if`). -/
def isqrtIter (n : ℕ) : ℕ → ℕ → ℕ
  | 0, r => r
  | f + 1, r => bif Nat.blt ((r + n / r) / 2) r then isqrtIter n f ((r + n / r) / 2) else r

/-- A multiple of 8 above the bit length of n < 2^512, by binary search on shifts (`Nat.log2` does not reduce fast
    in the kernel). -/
def bitLen (n : ℕ) : ℕ :=
  let a := bif Nat.beq (n >>> 256) 0 then 0 else 256
  let b := bif Nat.beq (n >>> (a + 128)) 0 then a else a + 128
  let c := bif Nat.beq (n >>> (b + 64)) 0 then b else b + 64
  let d := bif Nat.beq (n >>> (c + 32)) 0 then c else c + 32
  let e := bif Nat.beq (n >>> (d + 16)) 0 then d else d + 16
  (bif Nat.beq (n >>> (e + 8)) 0 then e else e + 8) + 8

/-- An integer near √n, by Newton from 2^⌈bitLen/2⌉ (its use is checked, so only accuracy depends on it). -/
def isqrt (n : ℕ) : ℕ := isqrtIter n 64 (Nat.pow 2 ((bitLen n + 1) / 2))

/-- A lower bound of √n. -/
def isqrtLo (n : ℕ) : ℕ := if isqrt n * isqrt n ≤ n then isqrt n else 0

/-- An upper bound of √n. -/
def isqrtHi (n : ℕ) : ℕ :=
  if n ≤ isqrt n * isqrt n then isqrt n else if n ≤ (isqrt n + 1) * (isqrt n + 1) then isqrt n + 1 else n + 1

/-- √x at precision p (Mathlib's √, 0 on negatives). -/
def sqrtAt (p : ℕ) (I : Ival) : Ival :=
  ⟨if nonneg (-I.lo) then 0 else isqrtLo (I.lo * pow2 p).toNat, isqrtHi (I.hi * pow2 p).toNat⟩

/-- From precision p + q down to precision p. -/
def roundDown (q : ℕ) (I : Ival) : Ival := ⟨I.lo >>> q, ce q I.hi⟩

def mul : Ival → Ival → Ival := mulAt P

def sq : Ival → Ival := sqAt P

def inv : Ival → Ival := invAt P

def sqrt : Ival → Ival := sqrtAt P

/-- π ∈ [3.14159265358979323846, 3.14159265358979323847] (Mathlib's `pi_gt_d20`, `pi_lt_d20`). -/
def pi : Ival := ofRat 3.14159265358979323846 3.14159265358979323847

/-- 0 < every member. -/
def pos (I : Ival) : Bool := !nonneg (-I.lo)

/-- Every member is < c. -/
def hiLt (I : Ival) (c : ℚ) : Bool := !leB (c.num * pow2 P) (I.hi * c.den)

/-- Every member is > c. -/
def loGt (I : Ival) (c : ℚ) : Bool := !leB (I.lo * c.den) (c.num * pow2 P)

/-- I ⊆ J. -/
def subset (I J : Ival) : Bool := leB J.lo I.lo && leB I.hi J.hi

/-- The largest endpoint magnitude. -/
def mag (I : Ival) : ℤ := max I.lo.natAbs I.hi.natAbs

/-! ### Soundness -/

/-- x ∈ [lo·2^−p, hi·2^−p]. -/
def MemAt (p : ℕ) (I : Ival) (x : ℝ) : Prop := (I.lo : ℝ) / 2 ^ p ≤ x ∧ x ≤ (I.hi : ℝ) / 2 ^ p

/-- x ∈ I at the public precision. -/
abbrev Mem (I : Ival) (x : ℝ) : Prop := MemAt P I x

lemma nonneg_iff (a : ℤ) : nonneg a = true ↔ 0 ≤ a := by
  cases a with
  | ofNat n => simp [nonneg]
  | negSucc n => simp [nonneg]

lemma leB_iff (a b : ℤ) : leB a b = true ↔ a ≤ b := by
  simp [leB, nonneg_iff]

lemma pow2_eq (p : ℕ) : pow2 p = 2 ^ p := by
  simp [pow2, Nat.pow_eq]

lemma two_pow_pos (p : ℕ) : (0 : ℝ) < 2 ^ p := by positivity

lemma ediv_le (a b : ℤ) (hb : 0 < b) : ((a / b : ℤ) : ℝ) ≤ a / b := by
  rw [le_div_iff₀ (by exact_mod_cast hb)]
  exact_mod_cast Int.ediv_mul_le a hb.ne'

lemma le_cdiv (a b : ℤ) (hb : 0 < b) : (a : ℝ) / b ≤ cdiv a b := by
  have h := ediv_le (-a) b hb
  simp only [cdiv, Int.cast_neg] at h ⊢
  rw [neg_div] at h
  linarith

lemma shiftRight_le (n : ℤ) (p : ℕ) : ((n >>> p : ℤ) : ℝ) ≤ n / 2 ^ p := by
  rw [Int.shiftRight_eq_div_pow]
  exact_mod_cast ediv_le n (2 ^ p) (by positivity)

lemma le_ce (n : ℤ) (p : ℕ) : (n : ℝ) / 2 ^ p ≤ ce p n := by
  have h := le_cdiv n (2 ^ p) (by positivity)
  rw [ce, Int.shiftRight_eq_div_pow]
  rw [cdiv] at h
  push_cast at h ⊢
  exact h

lemma le_ceDivN (a b : ℕ) (hb : 0 < b) : (a : ℝ) / b ≤ ceDivN a b := by
  have h := Nat.lt_div_mul_add (a := a + (b - 1)) hb
  have h' : a ≤ ceDivN a b * b := by
    simp only [ceDivN]
    omega
  rw [div_le_iff₀ (by exact_mod_cast hb)]
  exact_mod_cast h'

lemma natShift_le (a q : ℕ) : ((a >>> q : ℕ) : ℝ) ≤ a / 2 ^ q := by
  rw [Nat.shiftRight_eq_div_pow]
  exact_mod_cast Nat.cast_div_le

lemma le_ceShiftN (a q : ℕ) : (a : ℝ) / 2 ^ q ≤ ceShiftN q a := by
  have h := le_ceDivN a (2 ^ q) (by positivity)
  rw [ceDivN] at h
  rw [ceShiftN, Nat.shiftRight_eq_div_pow, Nat.pow_eq]
  exact_mod_cast h

lemma MemAt.le {p : ℕ} {I : Ival} {x : ℝ} (h : MemAt p I x) : I.lo ≤ I.hi := by
  have := h.1.trans h.2
  rw [div_le_div_iff_of_pos_right (two_pow_pos p)] at this
  exact_mod_cast this

lemma memAt_ofIntAt (p : ℕ) (n : ℤ) : MemAt p (ofIntAt p n) n := by
  have : ((n * pow2 p : ℤ) : ℝ) / 2 ^ p = n := by
    rw [pow2_eq]
    push_cast
    field_simp
  simp only [MemAt, ofIntAt, this, le_refl, and_self]

lemma mem_ofInt (n : ℤ) : Mem (ofInt n) n := memAt_ofIntAt P n

lemma mem_zero : Mem zero 0 := by simp [MemAt, zero]

lemma mem_one : Mem one 1 := by simpa [one] using mem_ofInt 1

lemma mem_ofRat {a b : ℚ} {x : ℝ} (ha : (a : ℝ) ≤ x) (hb : x ≤ b) : Mem (ofRat a b) x := by
  have hP := two_pow_pos P
  have hd : ∀ q : ℚ, (q : ℝ) = q.num / q.den := fun q => by exact_mod_cast (Rat.num_div_den q).symm
  have hden : ∀ q : ℚ, (0 : ℤ) < q.den := fun q => by exact_mod_cast q.pos
  constructor
  · refine (div_le_div_of_nonneg_right (ediv_le _ _ (hden a)) hP.le).trans ?_
    rw [pow2_eq, div_div]
    push_cast
    rw [mul_div_mul_right _ _ hP.ne', ← hd]
    exact ha
  · refine le_trans ?_ (div_le_div_of_nonneg_right (le_cdiv _ _ (hden b)) hP.le)
    rw [pow2_eq, div_div]
    push_cast
    rw [mul_div_mul_right _ _ hP.ne', ← hd]
    exact hb

lemma mem_rat (q : ℚ) : Mem (ofRat q q) q := mem_ofRat le_rfl le_rfl

lemma memAt_add {p : ℕ} {I J : Ival} {x y : ℝ} (hx : MemAt p I x) (hy : MemAt p J y) :
    MemAt p (add I J) (x + y) := by
  obtain ⟨h1, h2⟩ := hx
  obtain ⟨h3, h4⟩ := hy
  simp only [MemAt, add, Int.cast_add, add_div]
  constructor <;> linarith

lemma memAt_neg {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) : MemAt p (neg I) (-x) := by
  obtain ⟨h1, h2⟩ := hx
  simp only [MemAt, neg, Int.cast_neg, neg_div]
  constructor <;> linarith

lemma memAt_sub {p : ℕ} {I J : Ival} {x y : ℝ} (hx : MemAt p I x) (hy : MemAt p J y) :
    MemAt p (sub I J) (x - y) := by
  obtain ⟨h1, h2⟩ := hx
  obtain ⟨h3, h4⟩ := hy
  simp only [MemAt, sub, Int.cast_sub, sub_div]
  constructor <;> linarith

lemma memAt_mulNat {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) (n : ℕ) : MemAt p (mulNat I n) (x * n) := by
  obtain ⟨h1, h2⟩ := hx
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  simp only [MemAt, mulNat, Int.cast_mul, Int.cast_natCast, mul_div_right_comm]
  exact ⟨mul_le_mul_of_nonneg_right h1 hn, mul_le_mul_of_nonneg_right h2 hn⟩

lemma memAt_divNat {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) {n : ℕ} (hn : 0 < n) :
    MemAt p (divNat I n) (x / n) := by
  obtain ⟨h1, h2⟩ := hx
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hP := two_pow_pos p
  have e : ∀ u : ℝ, u / n / 2 ^ p = u / 2 ^ p / n := fun u => div_right_comm u _ _
  constructor
  · refine (div_le_div_of_nonneg_right (ediv_le I.lo n (by exact_mod_cast hn)) hP.le).trans ?_
    rw [Int.cast_natCast, e]
    exact div_le_div_of_nonneg_right h1 hn'.le
  · refine le_trans ?_ (div_le_div_of_nonneg_right (le_cdiv I.hi n (by exact_mod_cast hn)) hP.le)
    rw [Int.cast_natCast, e]
    exact div_le_div_of_nonneg_right h2 hn'.le

/-- L ≤ x y when L is below the four corner products. -/
lemma le_mul_of_corners {a b c d x y L : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d) (h1 : L ≤ a * c)
    (h2 : L ≤ a * d) (h3 : L ≤ b * c) (h4 : L ≤ b * d) : L ≤ x * y := by
  rcases le_total 0 y with hy0 | hy0
  · rcases le_total 0 a with ha | ha
    · nlinarith [mul_le_mul_of_nonneg_right hx.1 hy0, mul_le_mul_of_nonneg_left hy.1 ha]
    · nlinarith [mul_le_mul_of_nonneg_right hx.1 hy0, mul_le_mul_of_nonpos_left hy.2 ha]
  · rcases le_total 0 b with hb | hb
    · nlinarith [mul_le_mul_of_nonpos_right hx.2 hy0, mul_le_mul_of_nonneg_left hy.1 hb]
    · nlinarith [mul_le_mul_of_nonpos_right hx.2 hy0, mul_le_mul_of_nonpos_left hy.2 hb]

/-- x y ≤ U when U is above the four corner products. -/
lemma mul_le_of_corners {a b c d x y U : ℝ} (hx : a ≤ x ∧ x ≤ b) (hy : c ≤ y ∧ y ≤ d) (h1 : a * c ≤ U)
    (h2 : a * d ≤ U) (h3 : b * c ≤ U) (h4 : b * d ≤ U) : x * y ≤ U := by
  have hy' : -d ≤ -y ∧ -y ≤ -c := ⟨neg_le_neg hy.2, neg_le_neg hy.1⟩
  have h := le_mul_of_corners (L := -U) hx hy' (by linarith) (by linarith) (by linarith) (by linarith)
  linarith

/-- The corner lemma at precision p, with integer corners. -/
lemma memAt_of_corners {p : ℕ} {I J : Ival} {x y : ℝ} (hx : MemAt p I x) (hy : MemAt p J y) (L U : ℤ)
    (hL : L ≤ I.lo * J.lo ∧ L ≤ I.lo * J.hi ∧ L ≤ I.hi * J.lo ∧ L ≤ I.hi * J.hi)
    (hU : I.lo * J.lo ≤ U ∧ I.lo * J.hi ≤ U ∧ I.hi * J.lo ≤ U ∧ I.hi * J.hi ≤ U) :
    MemAt p ⟨L >>> p, ce p U⟩ (x * y) := by
  have hP := two_pow_pos p
  have e : ∀ u v : ℤ, ((u * v : ℤ) : ℝ) / 2 ^ p / 2 ^ p = (u / 2 ^ p) * (v / 2 ^ p) := fun u v => by
    push_cast
    ring
  have c : ∀ u v : ℤ, u ≤ v → (u : ℝ) / 2 ^ p / 2 ^ p ≤ v / 2 ^ p / 2 ^ p := fun u v h =>
    div_le_div_of_nonneg_right (div_le_div_of_nonneg_right (by exact_mod_cast h) hP.le) hP.le
  obtain ⟨l1, l2, l3, l4⟩ := hL
  obtain ⟨u1, u2, u3, u4⟩ := hU
  constructor
  · refine (div_le_div_of_nonneg_right (shiftRight_le L p) hP.le).trans ?_
    refine le_mul_of_corners hx hy ?_ ?_ ?_ ?_
    · simpa only [e] using c _ _ l1
    · simpa only [e] using c _ _ l2
    · simpa only [e] using c _ _ l3
    · simpa only [e] using c _ _ l4
  · refine le_trans ?_ (div_le_div_of_nonneg_right (le_ce U p) hP.le)
    refine mul_le_of_corners hx hy ?_ ?_ ?_ ?_
    · simpa only [e] using c _ _ u1
    · simpa only [e] using c _ _ u2
    · simpa only [e] using c _ _ u3
    · simpa only [e] using c _ _ u4

lemma memAt_mulAt {p : ℕ} {I J : Ival} {x y : ℝ} (hx : MemAt p I x) (hy : MemAt p J y) :
    MemAt p (mulAt p I J) (x * y) := by
  have hI := hx.le
  have hJ := hy.le
  simp only [mulAt, nonneg_iff, leB_iff]
  split_ifs <;> apply memAt_of_corners hx hy <;> refine ⟨?_, ?_, ?_, ?_⟩ <;> nlinarith

lemma memAt_sqAt {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) : MemAt p (sqAt p I) (x ^ 2) := by
  have h := memAt_of_corners (x := x) (y := x) hx hx
  have hI := hx.le
  obtain ⟨h1, h2⟩ := hx
  have hP := two_pow_pos p
  have hz : ((0 : ℤ) : ℝ) / 2 ^ p ≤ x ^ 2 := by simp [sq_nonneg]
  simp only [sqAt, nonneg_iff, leB_iff]
  split_ifs
  · rw [pow_two]
    exact h _ _ ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩
      ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩
  · rw [pow_two]
    exact h _ _ ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩
      ⟨by nlinarith, by nlinarith, by nlinarith, by nlinarith⟩
  · refine ⟨hz, ?_⟩
    rw [pow_two]
    exact (h (I.lo * I.hi) _ ⟨by nlinarith, le_rfl, by nlinarith, by nlinarith⟩
      ⟨by nlinarith, by nlinarith, by nlinarith, le_rfl⟩).2
  · refine ⟨hz, ?_⟩
    rw [pow_two]
    exact (h (I.lo * I.hi) _ ⟨by nlinarith, le_rfl, by nlinarith, by nlinarith⟩
      ⟨le_rfl, by nlinarith, by nlinarith, by nlinarith⟩).2

lemma memAt_invPos {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) (h0 : 0 < I.lo) : MemAt p (invPos p I) x⁻¹ := by
  obtain ⟨h1, h2⟩ := hx
  have hP := two_pow_pos p
  have hlo : (0 : ℝ) < I.lo := by exact_mod_cast h0
  have hhi : (0 : ℝ) < I.hi := by exact_mod_cast h0.trans_le (MemAt.le ⟨h1, h2⟩)
  have hx0 : 0 < x := lt_of_lt_of_le (div_pos hlo hP) h1
  have e : ∀ u : ℝ, 0 < u → (pow2 (2 * p) : ℝ) / u / 2 ^ p = (u / 2 ^ p)⁻¹ := fun u hu => by
    rw [pow2_eq]
    push_cast
    field_simp
    ring
  constructor
  · refine (div_le_div_of_nonneg_right (ediv_le _ _ (by exact_mod_cast hhi)) hP.le).trans ?_
    rw [e _ hhi]
    exact inv_anti₀ hx0 h2
  · refine le_trans ?_ (div_le_div_of_nonneg_right (le_cdiv _ _ h0) hP.le)
    rw [e _ hlo]
    exact inv_anti₀ (div_pos hlo hP) h1

lemma invOk_of_pos {I : Ival} (h : 0 < I.lo) : invOk I = true := by
  simp only [invOk, Bool.or_eq_true, Bool.not_eq_true', ← Bool.not_eq_true, nonneg_iff, not_le]
  left
  linarith

lemma memAt_invAt {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) (h : invOk I = true) :
    MemAt p (invAt p I) x⁻¹ := by
  simp only [invOk, Bool.or_eq_true, Bool.not_eq_true', ← Bool.not_eq_true, nonneg_iff, not_le] at h
  simp only [invAt, Bool.not_eq_true', ← Bool.not_eq_true, nonneg_iff, not_le]
  split_ifs with c1 c2
  · exact memAt_invPos hx (by linarith)
  · have h' : 0 < (neg I).lo := by
      simp only [neg]
      linarith
    have := memAt_neg (memAt_invPos (memAt_neg hx) h')
    rwa [inv_neg, neg_neg] at this
  · omega

lemma isqrtLo_sq (n : ℕ) : isqrtLo n * isqrtLo n ≤ n := by
  unfold isqrtLo
  split_ifs with h
  · exact h
  · simp

lemma le_isqrtHi_sq (n : ℕ) : n ≤ isqrtHi n * isqrtHi n := by
  unfold isqrtHi
  split_ifs with h1 h2
  · exact h1
  · exact h2
  · nlinarith

lemma memAt_sqrtAt {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) :
    MemAt p (sqrtAt p I) (Real.sqrt x) := by
  obtain ⟨h1, h2⟩ := hx
  have hP := two_pow_pos p
  constructor
  · simp only [sqrtAt]
    split_ifs with c
    · simp [Real.sqrt_nonneg]
    · simp only [nonneg_iff, not_le, Left.nonneg_neg_iff, not_le] at c
      have hn : ((I.lo * pow2 p).toNat : ℤ) = I.lo * pow2 p := by
        rw [pow2_eq]
        exact Int.toNat_of_nonneg (by positivity)
      have hr := isqrtLo_sq (I.lo * pow2 p).toNat
      set r := isqrtLo (I.lo * pow2 p).toNat
      have hr' : (r : ℝ) * r ≤ I.lo * 2 ^ p := by
        have : ((r * r : ℕ) : ℤ) ≤ I.lo * pow2 p := by
          rw [← hn]
          exact_mod_cast hr
        rw [pow2_eq] at this
        exact_mod_cast this
      apply Real.le_sqrt_of_sq_le
      rw [div_pow, Int.cast_natCast, div_le_iff₀ (by positivity)]
      have : (I.lo : ℝ) * 2 ^ p ≤ x * 2 ^ p * 2 ^ p := by
        rw [div_le_iff₀ hP] at h1
        nlinarith
      nlinarith
  · simp only [sqrtAt]
    have hn : I.hi * pow2 p ≤ ((I.hi * pow2 p).toNat : ℤ) := Int.self_le_toNat _
    have hr := le_isqrtHi_sq (I.hi * pow2 p).toNat
    set r := isqrtHi (I.hi * pow2 p).toNat
    have hr' : (I.hi : ℝ) * 2 ^ p ≤ r * r := by
      have : I.hi * pow2 p ≤ ((r * r : ℕ) : ℤ) := hn.trans (by exact_mod_cast hr)
      rw [pow2_eq] at this
      exact_mod_cast this
    rw [Int.cast_natCast]
    refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
    rw [div_pow, le_div_iff₀ (by positivity)]
    rw [le_div_iff₀ hP] at h2
    nlinarith

lemma memAt_roundDown {p q : ℕ} {I : Ival} {x : ℝ} (hx : MemAt (p + q) I x) : MemAt p (roundDown q I) x := by
  obtain ⟨h1, h2⟩ := hx
  have hP := two_pow_pos p
  have e : ∀ u : ℝ, u / 2 ^ q / 2 ^ p = u / 2 ^ (p + q) := fun u => by
    rw [div_div, pow_add, mul_comm]
  constructor
  · refine (div_le_div_of_nonneg_right (shiftRight_le I.lo q) hP.le).trans ?_
    rw [e]
    exact h1
  · refine le_trans ?_ (div_le_div_of_nonneg_right (le_ce I.hi q) hP.le)
    rw [e]
    exact h2

lemma mem_mul {I J : Ival} {x y : ℝ} (hx : Mem I x) (hy : Mem J y) : Mem (mul I J) (x * y) := memAt_mulAt hx hy

lemma mem_sq {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (sq I) (x ^ 2) := memAt_sqAt hx

lemma mem_inv {I : Ival} {x : ℝ} (hx : Mem I x) (h : invOk I = true) : Mem (inv I) x⁻¹ := memAt_invAt hx h

lemma mem_sqrt {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (sqrt I) (Real.sqrt x) := memAt_sqrtAt hx

lemma mem_pi : Mem pi Real.pi := by
  exact mem_ofRat (by exact_mod_cast Real.pi_gt_d20.le) (by exact_mod_cast Real.pi_lt_d20.le)

lemma pos_sound {p : ℕ} {I : Ival} {x : ℝ} (h : pos I = true) (hx : MemAt p I x) : 0 < x := by
  simp only [pos, Bool.not_eq_true', ← Bool.not_eq_true, nonneg_iff, not_le, Left.neg_neg_iff] at h
  exact lt_of_lt_of_le (div_pos (by exact_mod_cast h) (two_pow_pos p)) hx.1

lemma hiLt_sound {I : Ival} {c : ℚ} {x : ℝ} (h : hiLt I c = true) (hx : Mem I x) : x < c := by
  simp only [hiLt, Bool.not_eq_true', ← Bool.not_eq_true, leB_iff, not_le, pow2_eq] at h
  have hd : (0 : ℝ) < c.den := by exact_mod_cast c.pos
  have hc : (c : ℝ) = c.num / c.den := by exact_mod_cast (Rat.num_div_den c).symm
  refine lt_of_le_of_lt hx.2 ?_
  rw [hc, div_lt_div_iff₀ (two_pow_pos P) hd]
  exact_mod_cast h

lemma loGt_sound {I : Ival} {c : ℚ} {x : ℝ} (h : loGt I c = true) (hx : Mem I x) : (c : ℝ) < x := by
  simp only [loGt, Bool.not_eq_true', ← Bool.not_eq_true, leB_iff, not_le, pow2_eq] at h
  have hd : (0 : ℝ) < c.den := by exact_mod_cast c.pos
  have hc : (c : ℝ) = c.num / c.den := by exact_mod_cast (Rat.num_div_den c).symm
  refine lt_of_lt_of_le ?_ hx.1
  rw [hc, div_lt_div_iff₀ hd (two_pow_pos P)]
  exact_mod_cast h

lemma subset_sound {p : ℕ} {I J : Ival} {x : ℝ} (h : subset I J = true) (hx : MemAt p I x) : MemAt p J x := by
  simp only [subset, Bool.and_eq_true, leB_iff] at h
  have hP := two_pow_pos p
  exact ⟨(div_le_div_of_nonneg_right (by exact_mod_cast h.1) hP.le).trans hx.1,
    hx.2.trans (div_le_div_of_nonneg_right (by exact_mod_cast h.2) hP.le)⟩

lemma ne_zero_of_invOk {I : Ival} {t : ℝ} (h : I.invOk = true) (ht : I.Mem t) : t ≠ 0 := by
  rcases Bool.or_eq_true_iff.mp h with h | h
  · exact (pos_sound h ht).ne'
  · have h0 : ¬ 0 ≤ I.hi := fun h0 => by simp [(nonneg_iff _).mpr h0] at h
    have hh : (I.hi : ℝ) < 0 := by exact_mod_cast not_le.mp h0
    exact (lt_of_le_of_lt ht.2 (div_neg_of_neg_of_pos hh (by positivity))).ne

lemma abs_le_mag {I : Ival} {x : ℝ} (h : I.Mem x) : |x| ≤ (I.mag : ℝ) / 2 ^ P := by
  have hp : (0 : ℝ) < 2 ^ P := two_pow_pos P
  have hm : (I.mag : ℝ) = max |(I.lo : ℝ)| |(I.hi : ℝ)| := by
    simp [mag, Int.cast_max, Nat.cast_natAbs]
  have hx := abs_le_max_abs_abs ((div_le_iff₀ hp).mp h.1) ((le_div_iff₀ hp).mp h.2)
  rw [abs_mul, abs_of_pos hp, ← hm] at hx
  exact (le_div_iff₀ hp).mpr hx

end Ival

end TensorEngine.LearningRateTransfer.Instance.Window.Check
