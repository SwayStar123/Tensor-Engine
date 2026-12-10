import TensorEngine.Proofs.ErfBridge.Total
import TensorEngine.Proofs.Core.Dyadic
import TensorEngine.Core.Elementary

/-! Soundness of the exp, tanh, sin, cos, softplus and erf enclosures (`Core/Elementary.lean`). -/

namespace TensorEngine.Core.Interval

/-- softplus over ℝ. -/
noncomputable def softplusR (t : ℝ) : ℝ := Real.log (1 + Real.exp t)

/-- The logistic function over ℝ, softplus′. -/
noncomputable def sigmoidR (t : ℝ) : ℝ := (1 + Real.exp (-t))⁻¹

namespace Ival

/-! ### Soundness of exp and tanh -/

/-- [A.lo, B.hi] holds x when A holds some y ≤ x and B some z ≥ x. -/
lemma memAt_hull {p : ℕ} {A B : Ival} {x y z : ℝ} (hA : MemAt p A y) (hy : y ≤ x) (hB : MemAt p B z)
    (hz : x ≤ z) : MemAt p ⟨A.lo, B.hi⟩ x :=
  ⟨hA.1.trans hy, hz.trans hB.2⟩

lemma sqIter_lo_nonneg (q s l h : ℕ) : 0 ≤ (sqIter q s l h).lo := by
  induction s generalizing l h with
  | zero => exact Int.natCast_nonneg l
  | succ s ih =>
    rw [sqIter]
    exact ih _ _

lemma memAt_sqIter (q s l h : ℕ) {z : ℝ} (hz : 0 ≤ z) (hl : (l : ℝ) / 2 ^ q ≤ z)
    (hh : z ≤ (h : ℝ) / 2 ^ q) : MemAt q (sqIter q s l h) (z ^ 2 ^ s) := by
  induction s generalizing l h z with
  | zero => simpa [sqIter, MemAt] using ⟨hl, hh⟩
  | succ s ih =>
    have hW := two_pow_pos q
    rw [sqIter, pow_succ', pow_mul]
    refine ih _ _ (by positivity) ?_ ?_
    · refine (div_le_div_of_nonneg_right (natShift_le _ _) hW.le).trans ?_
      have : (l : ℝ) / 2 ^ q * (l / 2 ^ q) ≤ z * z := mul_le_mul hl hl (by positivity) hz
      push_cast
      calc (l : ℝ) * l / 2 ^ q / 2 ^ q = l / 2 ^ q * (l / 2 ^ q) := by ring
        _ ≤ z * z := this
        _ = z ^ 2 := (pow_two z).symm
    · refine le_trans ?_ (div_le_div_of_nonneg_right (le_ceShiftN _ _) hW.le)
      have : z * z ≤ (h : ℝ) / 2 ^ q * (h / 2 ^ q) := mul_le_mul hh hh hz (hz.trans hh)
      push_cast
      calc z ^ 2 = z * z := pow_two z
        _ ≤ h / 2 ^ q * (h / 2 ^ q) := this
        _ = (h : ℝ) * h / 2 ^ q / 2 ^ q := by ring

/-- m < 2^(p + s)/2^12: the reduced argument is below 2^−12. -/
lemma expShift_bound (m p : ℕ) : (m : ℝ) ≤ 2 ^ (p + expShift m p) / 2 ^ 12 := by
  have h1 := Nat.lt_div_mul_add (a := m) (Nat.two_pow_pos p)
  have h2 := Nat.lt_log2_self (n := m >>> p)
  rw [Nat.shiftRight_eq_div_pow] at h2
  have h3 : m < 2 ^ (p + ((m / 2 ^ p).log2 + 1)) := by
    rw [pow_add]
    calc m < m / 2 ^ p * 2 ^ p + 2 ^ p := h1
      _ = (m / 2 ^ p + 1) * 2 ^ p := by ring
      _ ≤ 2 ^ ((m / 2 ^ p).log2 + 1) * 2 ^ p := Nat.mul_le_mul_right _ h2
      _ = 2 ^ p * 2 ^ ((m / 2 ^ p).log2 + 1) := by ring
  have e : p + expShift m p = p + ((m / 2 ^ p).log2 + 1) + 12 := by
    simp only [expShift, Nat.shiftRight_eq_div_pow]
    ring
  rw [e, pow_add, mul_div_assoc, div_self (by positivity), mul_one]
  exact_mod_cast h3.le

lemma expTaylor_eq (y : ℝ) : ∑ i ∈ Finset.range 7, y ^ i / i.factorial =
    (720 + 720 * y + 360 * y ^ 2 + 120 * y ^ 3 + 30 * y ^ 4 + 6 * y ^ 5 + y ^ 6) / 720 := by
  simp [Finset.sum_range_succ, Nat.factorial]
  ring

lemma expEven_cast (m e : ℕ) : (expEven m e : ℝ) =
    720 * (2 ^ e) ^ 6 + 360 * m ^ 2 * (2 ^ e) ^ 4 + 30 * m ^ 4 * (2 ^ e) ^ 2 + m ^ 6 := by
  simp only [expEven, Nat.pow_eq]
  push_cast
  ring

lemma expOdd_cast (m e : ℕ) :
    (expOdd m e : ℝ) = 720 * m * (2 ^ e) ^ 5 + 120 * m ^ 3 * (2 ^ e) ^ 3 + 6 * m ^ 5 * 2 ^ e := by
  simp only [expOdd, Nat.pow_eq]
  push_cast
  ring

/-- **exp at a point**: exp(a·2^−p) ∈ `expPt a p` at precision W. -/
theorem memAt_expPt (a : ℤ) (p : ℕ) : MemAt W (expPt a p) (Real.exp (a / 2 ^ p)) := by
  set m := a.natAbs with hm
  set s := expShift m p
  set e := p + s with he
  have hE : (0 : ℝ) < 2 ^ e := by positivity
  have hW := two_pow_pos W
  -- the reduced argument y = a·2^−e
  set y : ℝ := a / 2 ^ e with hy
  have hay : (a : ℝ) / 2 ^ p = 2 ^ s * y := by
    rw [hy, he, pow_add]
    field_simp
  have hyabs : |y| = m / 2 ^ e := by
    rw [hy, abs_div, abs_of_pos hE, hm, Nat.cast_natAbs, Int.cast_abs]
  have hy1 : |y| ≤ 1 := by
    rw [hyabs, div_le_one hE]
    exact (expShift_bound m p).trans (div_le_self hE.le (by norm_num))
  have hrem := Real.exp_bound hy1 (n := 7) (by norm_num)
  rw [expTaylor_eq] at hrem
  norm_num [Nat.factorial] at hrem
  -- the polynomial as ev ± od over 720·2^{6e}
  obtain ⟨N, hNdef⟩ : ∃ N : ℝ,
      N = 720 * (2 ^ e) ^ 6 * ((720 + 720 * y + 360 * y ^ 2 + 120 * y ^ 3 + 30 * y ^ 4 + 6 * y ^ 5 + y ^ 6) / 720) :=
    ⟨_, rfl⟩
  have hN : N = if 0 ≤ a then (expEven m e : ℝ) + expOdd m e else (expEven m e : ℝ) - expOdd m e := by
    rw [expEven_cast, expOdd_cast, hNdef]
    split_ifs with h
    · have : y = m / 2 ^ e := by
        rw [hy, hm, Nat.cast_natAbs, Int.cast_abs, abs_of_nonneg (by exact_mod_cast h : (0 : ℝ) ≤ a)]
      rw [this]
      field_simp
      ring
    · have : y = -(m / 2 ^ e) := by
        rw [hy, hm, Nat.cast_natAbs, Int.cast_abs, abs_of_neg (Int.cast_lt_zero.mpr (not_le.mp h)), neg_div,
          neg_neg]
      rw [this]
      field_simp
      ring
  set Ntr : ℕ := if nonneg a then expEven m e + expOdd m e else expEven m e - expOdd m e
  have hNtr : N ≤ Ntr ∧ ((Ntr : ℝ) = N ∨ Ntr = 0) := by
    simp only [Ntr, hN, nonneg_iff]
    split_ifs with h
    · push_cast
      exact ⟨le_rfl, Or.inl rfl⟩
    · rcases le_total (expOdd m e) (expEven m e) with h' | h'
      · rw [Nat.cast_sub h']
        exact ⟨le_rfl, Or.inl rfl⟩
      · rw [Nat.sub_eq_zero_of_le h']
        have := (Nat.cast_le (α := ℝ)).mpr h'
        refine ⟨?_, Or.inr rfl⟩
        push_cast
        linarith
  set d : ℕ := 720 * Nat.pow 2 (6 * e)
  have hd : (d : ℝ) = 720 * (2 ^ e) ^ 6 := by
    simp only [d, Nat.pow_eq]
    push_cast
    ring
  have hd0 : (0 : ℝ) < d := by
    rw [hd]
    positivity
  set R : ℕ := ceDivN (m * m * m * m * m * m * m * 8 * Nat.pow 2 W) (35280 * Nat.pow 2 (7 * e))
  have hR : |y| ^ 7 * (8 / 35280) ≤ R / 2 ^ W := by
    have h := le_ceDivN (m * m * m * m * m * m * m * 8 * Nat.pow 2 W) (35280 * Nat.pow 2 (7 * e))
      (Nat.mul_pos (by norm_num) (Nat.two_pow_pos _))
    rw [le_div_iff₀ hW]
    refine le_trans (le_of_eq ?_) h
    rw [hyabs]
    simp only [Nat.pow_eq]
    push_cast
    rw [show (2 : ℝ) ^ (7 * e) = (2 ^ e) ^ 7 by rw [← pow_mul, mul_comm]]
    field_simp
  have hR0 : (0 : ℝ) ≤ R := Nat.cast_nonneg R
  have hS : (Ntr * Nat.pow 2 W : ℕ) / (d : ℝ) / 2 ^ W = Ntr / (720 * (2 ^ e) ^ 6) := by
    rw [hd, Nat.pow_eq]
    push_cast
    field_simp
  have hpoly : N / (720 * (2 ^ e) ^ 6) =
      (720 + 720 * y + 360 * y ^ 2 + 120 * y ^ 3 + 30 * y ^ 4 + 6 * y ^ 5 + y ^ 6) / 720 := by
    rw [hNdef]
    field_simp
  have hexp : Real.exp (a / 2 ^ p) = Real.exp y ^ 2 ^ s := by
    rw [hay, ← Real.exp_nat_mul]
    push_cast
    rfl
  rw [hexp]
  show MemAt W (sqIter W s (Ntr * Nat.pow 2 W / d - R) (ceDivN (Ntr * Nat.pow 2 W) d + R)) _
  refine memAt_sqIter W s _ _ (Real.exp_pos y).le ?_ ?_
  · -- lower bound: the series minus the remainder, or 0 (exp > 0)
    rcases hNtr.2 with h2 | h2
    · rcases le_total (Ntr * Nat.pow 2 W / d) R with h | h
      · rw [Nat.sub_eq_zero_of_le h]
        simp [(Real.exp_pos y).le]
      · rw [Nat.cast_sub h, sub_div]
        have h1 : ((Ntr * Nat.pow 2 W / d : ℕ) : ℝ) / 2 ^ W ≤ Ntr / (720 * (2 ^ e) ^ 6) :=
          (div_le_div_of_nonneg_right Nat.cast_div_le hW.le).trans hS.le
        rw [h2, hpoly] at h1
        have := (abs_le.mp hrem).1
        linarith
    · rw [h2]
      simp [(Real.exp_pos y).le]
  · -- upper bound
    have h1 : (Ntr : ℝ) / (720 * (2 ^ e) ^ 6) ≤ ((ceDivN (Ntr * Nat.pow 2 W) d : ℕ) : ℝ) / 2 ^ W := by
      rw [← hS]
      exact div_le_div_of_nonneg_right (le_ceDivN _ _ (by exact_mod_cast hd0)) hW.le
    have h2 : N / (720 * (2 ^ e) ^ 6) ≤ (Ntr : ℝ) / (720 * (2 ^ e) ^ 6) :=
      div_le_div_of_nonneg_right hNtr.1 (by positivity)
    rw [hpoly] at h2
    have := (abs_le.mp hrem).2
    push_cast
    rw [add_div]
    linarith

lemma W_eq : W = P + (W - P) := rfl

lemma memAt_expW {p : ℕ} {I : Ival} {x : ℝ} (hx : MemAt p I x) : MemAt W (expW p I) (Real.exp x) := by
  have hle := hx.le
  obtain ⟨h1, h2⟩ := hx
  unfold expW
  split_ifs with h
  · rw [nonneg_iff, sub_nonneg] at h
    rw [le_antisymm h hle] at h2
    rw [le_antisymm h2 h1]
    exact memAt_expPt I.lo p
  · exact memAt_hull (memAt_expPt I.lo p) (Real.exp_le_exp.mpr h1) (memAt_expPt I.hi p) (Real.exp_le_exp.mpr h2)

lemma expW_lo_nonneg (p : ℕ) (I : Ival) : 0 ≤ (expW p I).lo := by
  unfold expW expPt
  split_ifs <;> exact sqIter_lo_nonneg _ _ _ _

/-- **exp**. -/
theorem mem_exp {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (exp I) (Real.exp x) := by
  have h := memAt_expW hx
  rw [W_eq] at h
  exact memAt_roundDown h

lemma tanh_eq (x : ℝ) : Real.tanh x = (1 + Real.exp (-2 * x))⁻¹ * 2 - 1 := by
  have h2 : Real.exp (-2 * x) = Real.exp (-x) * Real.exp (-x) := by
    rw [← Real.exp_add]
    ring_nf
  have h1 : Real.exp x * Real.exp (-x) = 1 := by
    rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, h2]
  have hp := Real.exp_pos x
  have hq := Real.exp_pos (-x)
  field_simp
  nlinarith [h1]

/-- **tanh**. -/
theorem mem_tanh {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (tanh I) (Real.tanh x) := by
  have h2x : MemAt P ⟨-2 * I.hi, -2 * I.lo⟩ (-2 * x) := by
    obtain ⟨h1, h2⟩ := hx
    simp only [MemAt, Int.cast_mul, Int.cast_neg, Int.cast_ofNat, mul_div_assoc]
    constructor <;> linarith
  have hE := memAt_expW h2x
  have hone := memAt_ofIntAt W 1
  have hden := memAt_add hone hE
  have hok : invOk (add (ofIntAt W 1) (expW P ⟨-2 * I.hi, -2 * I.lo⟩)) = true := by
    refine invOk_of_pos ?_
    have := expW_lo_nonneg P ⟨-2 * I.hi, -2 * I.lo⟩
    simp only [add, ofIntAt, pow2_eq]
    have : (0 : ℤ) < 1 * 2 ^ W := by positivity
    linarith
  have h := memAt_sub (memAt_mulNat (memAt_invAt hden hok) 2) hone
  rw [W_eq] at h
  have h' := memAt_roundDown h
  rw [tanh_eq]
  push_cast at h'
  exact h'

/-! ### Soundness of erf -/

open TensorEngine.Ops TensorEngine.ErfBridge

lemma mul_sqrt_pi_le {L : ℝ} (hL : L ^ 2 * 3.14159265358979323847 ≤ 4) : L * Real.sqrt Real.pi ≤ 2 := by
  have hsq := Real.sq_sqrt Real.pi_pos.le
  have h := mul_le_mul_of_nonneg_left Real.pi_lt_d20.le (sq_nonneg L)
  have : (L * Real.sqrt Real.pi) ^ 2 ≤ 4 := by
    rw [mul_pow, hsq]
    linarith
  nlinarith

lemma le_mul_sqrt_pi {U : ℝ} (hU0 : 0 ≤ U) (hU : 4 ≤ U ^ 2 * 3.14159265358979323846) :
    2 ≤ U * Real.sqrt Real.pi := by
  have hsq := Real.sq_sqrt Real.pi_pos.le
  have h := mul_le_mul_of_nonneg_left Real.pi_gt_d20.le (sq_nonneg U)
  have : 4 ≤ (U * Real.sqrt Real.pi) ^ 2 := by
    rw [mul_pow, hsq]
    linarith
  nlinarith [mul_nonneg hU0 (Real.sqrt_nonneg Real.pi)]

lemma memAt_twoDivSqrtPi : MemAt W twoDivSqrtPi (2 / Real.sqrt Real.pi) := by
  have hs := Real.sqrt_pos.mpr Real.pi_pos
  simp only [MemAt, twoDivSqrtPi, W]
  constructor
  · rw [le_div_iff₀ hs]
    exact mul_sqrt_pi_le (by norm_num)
  · rw [div_le_iff₀ hs]
    exact le_mul_sqrt_pi (by norm_num) (by norm_num)

lemma mem_erfC : Mem erfC (2 / Real.sqrt Real.pi) := by
  have h := memAt_twoDivSqrtPi
  rw [W_eq] at h
  exact memAt_roundDown h

/-- x_{k+1} = x_k t²/(k+1) for x_k = t^{2k+1}/k!. -/
lemma xk_succ (t : ℝ) (k : ℕ) :
    t ^ (2 * (k + 1) + 1) / ((k + 1).factorial : ℝ) =
      t ^ (2 * k + 1) / k.factorial * t ^ 2 / ((k + 1 : ℕ) : ℝ) := by
  rw [Nat.factorial_succ]
  push_cast
  have : (k.factorial : ℝ) ≠ 0 := by positivity
  field_simp
  ring

/-- One more (positive) term from an even index. -/
lemma taylorPoly_even_succ (t : ℝ) (i : ℕ) :
    taylorPoly t (2 * i + 1) =
      taylorPoly t (2 * i) + t ^ (2 * (2 * i) + 1) / (2 * i).factorial / ((2 * (2 * i) + 1 : ℕ) : ℝ) := by
  rw [taylorPoly_succ]
  have e : (-1 : ℝ) ^ (2 * i) = 1 := by
    rw [pow_mul]
    norm_num
  rw [e]
  push_cast
  simp only [div_div]
  ring

/-- Two terms of T from an even index k = 2i. -/
lemma taylorPoly_two (t : ℝ) (i : ℕ) :
    taylorPoly t (2 * i + 2) = taylorPoly t (2 * i) + t ^ (2 * (2 * i) + 1) / (2 * i).factorial / (2 * (2 * i) + 1) -
      t ^ (2 * (2 * i + 1) + 1) / (2 * i + 1).factorial / (2 * (2 * i + 1) + 1) := by
  rw [show 2 * i + 2 = 2 * i + 1 + 1 by ring, taylorPoly_succ, taylorPoly_even_succ]
  have e : (-1 : ℝ) ^ (2 * i + 1) = -1 := by
    rw [pow_succ, pow_mul]
    norm_num
  rw [e]
  push_cast
  simp only [div_div]
  ring

/-- The Maclaurin loop invariant at precision q for t ≥ 0. -/
def TInv (q : ℕ) (t : ℝ) (S : TState) : Prop :=
  (∃ i, S.k = 2 * i) ∧ (S.xl : ℝ) ≤ 2 ^ q * (t ^ (2 * S.k + 1) / S.k.factorial) ∧
    2 ^ q * (t ^ (2 * S.k + 1) / S.k.factorial) ≤ S.xh ∧
    ∃ E O : ℝ, (S.pl : ℝ) ≤ 2 ^ q * E ∧ 2 ^ q * E ≤ S.ph ∧ (S.ql : ℝ) ≤ 2 ^ q * O ∧
      2 ^ q * O ≤ S.qh ∧ taylorPoly t S.k = E - O

lemma lo_step {q t2 : ℕ} {t X : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) {xl : ℕ} (h : (xl : ℝ) ≤ 2 ^ q * X)
    {j : ℕ} (hj : 0 < j) : ((((xl * t2) >>> q) / j : ℕ) : ℝ) ≤ 2 ^ q * (X * t ^ 2 / j) := by
  have hq := two_pow_pos q
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  have h1 : ((xl * t2 : ℕ) : ℝ) / 2 ^ q ≤ 2 ^ q * (X * t ^ 2) := by
    rw [Nat.cast_mul, ht2, div_le_iff₀ hq]
    nlinarith [sq_nonneg t, mul_le_mul_of_nonneg_right h (mul_nonneg (sq_nonneg t) hq.le)]
  calc ((((xl * t2) >>> q) / j : ℕ) : ℝ) ≤ (((xl * t2) >>> q : ℕ) : ℝ) / j := Nat.cast_div_le
    _ ≤ 2 ^ q * (X * t ^ 2) / j := div_le_div_of_nonneg_right ((natShift_le _ _).trans h1) hj'.le
    _ = 2 ^ q * (X * t ^ 2 / j) := by ring

lemma hi_step {q t2 : ℕ} {t X : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) {xh : ℕ} (h : 2 ^ q * X ≤ xh)
    {j : ℕ} (hj : 0 < j) : 2 ^ q * (X * t ^ 2 / j) ≤ ceDivN (ceShiftN q (xh * t2)) j := by
  have hq := two_pow_pos q
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  have h1 : 2 ^ q * (X * t ^ 2) ≤ ((xh * t2 : ℕ) : ℝ) / 2 ^ q := by
    rw [Nat.cast_mul, ht2, le_div_iff₀ hq]
    nlinarith [sq_nonneg t, mul_le_mul_of_nonneg_right h (mul_nonneg (sq_nonneg t) hq.le)]
  calc 2 ^ q * (X * t ^ 2 / j) = 2 ^ q * (X * t ^ 2) / j := by ring
    _ ≤ (ceShiftN q (xh * t2) : ℝ) / j := div_le_div_of_nonneg_right (h1.trans (le_ceShiftN _ _)) hj'.le
    _ ≤ _ := le_ceDivN _ _ hj

lemma x_lo_succ {q t2 : ℕ} {t : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) {xl : ℕ} (k : ℕ)
    (h : (xl : ℝ) ≤ 2 ^ q * (t ^ (2 * k + 1) / k.factorial)) :
    ((((xl * t2) >>> q) / (k + 1) : ℕ) : ℝ) ≤ 2 ^ q * (t ^ (2 * (k + 1) + 1) / (k + 1).factorial) := by
  rw [xk_succ]
  exact lo_step ht2 h (by omega)

lemma x_hi_succ {q t2 : ℕ} {t : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) {xh : ℕ} (k : ℕ)
    (h : 2 ^ q * (t ^ (2 * k + 1) / k.factorial) ≤ xh) :
    2 ^ q * (t ^ (2 * (k + 1) + 1) / (k + 1).factorial) ≤ ceDivN (ceShiftN q (xh * t2)) (k + 1) := by
  rw [xk_succ]
  exact hi_step ht2 h (by omega)

lemma term_lo {q xl j : ℕ} {X : ℝ} (h : (xl : ℝ) ≤ 2 ^ q * X) (hj : 0 < j) :
    ((xl / j : ℕ) : ℝ) ≤ 2 ^ q * (X / j) := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  rw [← mul_div_assoc]
  exact Nat.cast_div_le.trans (div_le_div_of_nonneg_right h hj'.le)

lemma term_hi {q xh j : ℕ} {X : ℝ} (h : 2 ^ q * X ≤ xh) (hj : 0 < j) : 2 ^ q * (X / j) ≤ ceDivN xh j := by
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  rw [← mul_div_assoc]
  exact (div_le_div_of_nonneg_right h hj'.le).trans (le_ceDivN _ _ hj)

lemma tInv_step {q t2 : ℕ} {t : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) {S : TState} (h : TInv q t S) :
    TInv q t (taylorStep q t2 S) := by
  obtain ⟨⟨i, hi⟩, hxl, hxh, E, O, hpl, hph, hql, hqh, hT⟩ := h
  have hx1l := x_lo_succ ht2 S.k hxl
  have hx1h := x_hi_succ ht2 S.k hxh
  have t0l := term_lo hxl (j := 2 * S.k + 1) (by omega)
  have t0h := term_hi hxh (j := 2 * S.k + 1) (by omega)
  have t1l := term_lo hx1l (j := 2 * S.k + 3) (by omega)
  have t1h := term_hi hx1h (j := 2 * S.k + 3) (by omega)
  have hk : (taylorStep q t2 S).k = 2 * (i + 1) := by
    simp only [taylorStep]
    omega
  refine ⟨⟨i + 1, hk⟩, x_lo_succ ht2 (S.k + 1) hx1l, x_hi_succ ht2 (S.k + 1) hx1h,
    E + t ^ (2 * S.k + 1) / S.k.factorial / ((2 * S.k + 1 : ℕ) : ℝ),
    O + t ^ (2 * (S.k + 1) + 1) / (S.k + 1).factorial / ((2 * S.k + 3 : ℕ) : ℝ), ?_, ?_, ?_, ?_, ?_⟩
  · simp only [taylorStep, Nat.cast_add] at t0l t0h t1l t1h ⊢
    linarith
  · simp only [taylorStep, Nat.cast_add] at t0l t0h t1l t1h ⊢
    linarith
  · simp only [taylorStep, Nat.cast_add] at t0l t0h t1l t1h ⊢
    linarith
  · simp only [taylorStep, Nat.cast_add] at t0l t0h t1l t1h ⊢
    linarith
  · simp only [taylorStep]
    rw [hi] at hT ⊢
    rw [taylorPoly_two, hT]
    push_cast
    simp only [div_div]
    ring

lemma tInv_loop {q t2 eps : ℕ} {t : ℝ} (ht2 : (t2 : ℝ) = t ^ 2 * 2 ^ q) (f : ℕ) {S : TState} (h : TInv q t S) :
    TInv q t (taylorLoop q t2 eps f S) := by
  induction f generalizing S with
  | zero => exact h
  | succ f ih =>
    rw [taylorLoop]
    split_ifs
    · exact h
    · exact ih (tInv_step ht2 h)

lemma two_pow_W : (2 : ℝ) ^ W = 2 ^ P * 2 ^ P := by
  rw [← pow_add]
  rfl

/-- **erf by the series** at t = a·2^−P. -/
lemma memAt_erfTaylor (a : ℕ) : MemAt W (erfTaylor a) (ScalarErf.erf ((a : ℝ) / 2 ^ P)) := by
  set t : ℝ := (a : ℝ) / 2 ^ P with htdef
  have ht : 0 ≤ t := by positivity
  have hW := two_pow_pos W
  have ht2 : ((a * a : ℕ) : ℝ) = t ^ 2 * 2 ^ W := by
    rw [htdef, two_pow_W]
    push_cast
    field_simp
  have hx : ((a * Nat.pow 2 (W - P) : ℕ) : ℝ) = 2 ^ W * (t ^ (2 * 0 + 1) / (Nat.factorial 0)) := by
    simp only [Nat.pow_eq, htdef, two_pow_W, show W - P = P from rfl, Nat.factorial_zero]
    push_cast
    field_simp
  have h0 : TInv W t ⟨0, a * Nat.pow 2 (W - P), a * Nat.pow 2 (W - P), 0, 0, 0, 0⟩ :=
    ⟨⟨0, rfl⟩, hx.le, hx.ge, 0, 0, by simp, by simp, by simp, by simp, by simp [taylorPoly]⟩
  have hS : TInv W t (taylorState a) := tInv_loop ht2 100 h0
  obtain ⟨⟨i, hi⟩, -, hxh, E, O, hpl, hph, hql, hqh, hT⟩ := hS
  have hTm : MemAt W (taylorSum (taylorState a)) (taylorPoly t (2 * i)) := by
    rw [← hi, hT]
    simp only [MemAt, taylorSum, Int.cast_sub, Int.cast_natCast]
    constructor
    · rw [div_le_iff₀ hW]
      linarith
    · rw [le_div_iff₀ hW]
      linarith
  have hterm : MemAt W ⟨0, ceDivN (taylorState a).xh (2 * (taylorState a).k + 1)⟩
      (t ^ (2 * (taylorState a).k + 1) / (taylorState a).k.factorial / ((2 * (taylorState a).k + 1 : ℕ) : ℝ)) := by
    have h1 := term_hi hxh (j := 2 * (taylorState a).k + 1) (by omega)
    have h2 : ((0 : ℤ) : ℝ) / 2 ^ W ≤ t ^ (2 * (taylorState a).k + 1) / (taylorState a).k.factorial /
        ((2 * (taylorState a).k + 1 : ℕ) : ℝ) := by
      rw [Int.cast_zero, zero_div]
      positivity
    refine ⟨h2, ?_⟩
    rw [Int.cast_natCast, le_div_iff₀ hW, mul_comm]
    exact h1
  have e : taylorPoly t (2 * i) + t ^ (2 * (taylorState a).k + 1) / (taylorState a).k.factorial /
      ((2 * (taylorState a).k + 1 : ℕ) : ℝ) = taylorPoly t (2 * i + 1) := by
    rw [hi, taylorPoly_even_succ]
  have hT1 := memAt_add hTm hterm
  rw [e] at hT1
  obtain ⟨b1, b2⟩ := erf_taylor_bounds t ht i
  have m1 := memAt_mulAt memAt_twoDivSqrtPi hTm
  have m2 := memAt_mulAt memAt_twoDivSqrtPi hT1
  show MemAt W ⟨(mulAt W twoDivSqrtPi (taylorSum (taylorState a))).lo, (mulAt W twoDivSqrtPi
    (add (taylorSum (taylorState a)) ⟨0, ceDivN (taylorState a).xh (2 * (taylorState a).k + 1)⟩)).hi⟩ _
  exact memAt_hull m1 b1 m2 b2

lemma rho_le (t : ℝ) (ht : 0 < t) (n : ℕ) : rho t n ≤ ((n : ℝ) + 1) / (2 * t) := by
  have hr := rho_rec t ht.le n
  have hp := rho_pos t ht.le (n + 1)
  have hp0 := rho_pos t ht.le n
  rw [le_div_iff₀ (by positivity)]
  nlinarith

/-- One backward step of the continued fraction at precision q, tq = 2^q t. -/
lemma cfLoop_sound {q tq : ℕ} {t : ℝ} (ht : 0 < t) (htq : (tq : ℝ) = 2 ^ q * t) (k : ℕ) {rl rh : ℕ}
    (hl : (rl : ℝ) ≤ 2 ^ q * rho t k) (hh : 2 ^ q * rho t k ≤ rh) :
    ((cfLoop q tq k rl rh).1 : ℝ) ≤ 2 ^ q * rho t 0 ∧ 2 ^ q * rho t 0 ≤ (cfLoop q tq k rl rh).2 := by
  induction k generalizing rl rh with
  | zero => exact ⟨hl, hh⟩
  | succ k ih =>
    rw [cfLoop]
    have hq := two_pow_pos q
    have hr := rho_rec t ht.le k
    have hp := rho_pos t ht.le (k + 1)
    have hN : ((Nat.pow 2 (2 * q) : ℕ) : ℝ) = 2 ^ q * 2 ^ q := by
      rw [Nat.pow_eq, ← pow_add, two_mul]
      push_cast
      rfl
    have hD : 0 < (tq : ℝ) + 2 ^ q * rho t (k + 1) := by
      rw [htq]
      positivity
    have htq0 : (0 : ℝ) < tq := by
      rw [htq]
      positivity
    have hrl := Nat.cast_nonneg (α := ℝ) rl
    have hval : 2 ^ q * rho t k =
        ((k + 1 : ℕ) : ℝ) * ((Nat.pow 2 (2 * q) : ℕ) / (2 * ((tq : ℝ) + 2 ^ q * rho t (k + 1)))) := by
      rw [hN, htq]
      have : t + rho t (k + 1) ≠ 0 := by positivity
      field_simp
      push_cast
      nlinarith [hr]
    have hk : (0 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := Nat.cast_nonneg _
    apply ih
    · rw [hval, Nat.cast_mul]
      refine mul_le_mul_of_nonneg_left (Nat.cast_div_le.trans ?_) hk
      apply div_le_div_of_nonneg_left (Nat.cast_nonneg _) (by positivity)
      push_cast
      linarith
    · rw [hval, Nat.cast_mul]
      refine mul_le_mul_of_nonneg_left (le_trans ?_ (le_ceDivN _ _ ?_)) hk
      · have hpos : (0 : ℝ) < ((2 * (tq + rl) : ℕ) : ℝ) := by
          push_cast
          linarith
        apply div_le_div_of_nonneg_left (Nat.cast_nonneg _) hpos
        push_cast
        linarith
      · have : 0 < tq := by exact_mod_cast htq0
        omega

/-- **erf by the continued fraction** at t = a·2^−P > 0. -/
lemma memAt_erfCf {a : ℕ} (ha : 0 < a) : MemAt W (erfCf a) (ScalarErf.erf ((a : ℝ) / 2 ^ P)) := by
  set t : ℝ := (a : ℝ) / 2 ^ P with htdef
  have ht : 0 < t := by positivity
  have hW := two_pow_pos W
  have htq : ((a * Nat.pow 2 (W - P) : ℕ) : ℝ) = 2 ^ W * t := by
    simp only [Nat.pow_eq, htdef, two_pow_W, show W - P = P from rfl]
    push_cast
    field_simp
  have htq0 : (0 : ℝ) < ((a * Nat.pow 2 (W - P) : ℕ) : ℝ) := by
    rw [htq]
    positivity
  have hN : ((Nat.pow 2 (2 * W) : ℕ) : ℝ) = 2 ^ W * 2 ^ W := by
    rw [Nat.pow_eq, ← pow_add, two_mul]
    push_cast
    rfl
  -- the start 0 ≤ ρ_N ≤ (N+1)/(2t)
  have h0 : ((0 : ℕ) : ℝ) ≤ 2 ^ W * rho t cfDepth := by
    have := rho_pos t ht.le cfDepth
    push_cast
    positivity
  have h1 : 2 ^ W * rho t cfDepth ≤
      ((cfDepth + 1) * ceDivN (Nat.pow 2 (2 * W)) (2 * (a * Nat.pow 2 (W - P))) : ℕ) := by
    have hle := rho_le t ht cfDepth
    have hc := le_ceDivN (Nat.pow 2 (2 * W)) (2 * (a * Nat.pow 2 (W - P))) (by
      have : 0 < a * Nat.pow 2 (W - P) := by exact_mod_cast htq0
      omega)
    rw [Nat.cast_mul]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left hc (Nat.cast_nonneg _))
    rw [hN, Nat.cast_mul, htq]
    push_cast
    calc 2 ^ W * rho t cfDepth ≤ 2 ^ W * (((cfDepth : ℝ) + 1) / (2 * t)) :=
          mul_le_mul_of_nonneg_left hle hW.le
      _ = ((cfDepth : ℝ) + 1) * (2 ^ W * 2 ^ W / (2 * (2 ^ W * t))) := by
          field_simp
  obtain ⟨r1, r2⟩ : ((cfState a).1 : ℝ) ≤ 2 ^ W * rho t 0 ∧ 2 ^ W * rho t 0 ≤ (cfState a).2 :=
    cfLoop_sound ht htq cfDepth h0 h1
  have hρ := rho_pos t ht.le 0
  have hK : MemAt W (cfInv a) (t + rho t 0)⁻¹ := by
    have e : ∀ u : ℝ, 0 < u → (Nat.pow 2 (2 * W) : ℝ) / u / 2 ^ W = 2 ^ W / u := fun u hu => by
      rw [hN]
      field_simp
    have einv : (t + rho t 0)⁻¹ = 2 ^ W / ((a * Nat.pow 2 (W - P) : ℕ) + 2 ^ W * rho t 0) := by
      rw [htq]
      field_simp
    have hD : (0 : ℝ) < (a * Nat.pow 2 (W - P) : ℕ) + 2 ^ W * rho t 0 := by positivity
    have hr1 := Nat.cast_nonneg (α := ℝ) (cfState a).1
    have hr2 := Nat.cast_nonneg (α := ℝ) (cfState a).2
    have hpos : 0 < a * Nat.pow 2 (W - P) := by exact_mod_cast htq0
    rw [einv]
    simp only [MemAt, cfInv, Int.cast_natCast]
    constructor
    · refine (div_le_div_of_nonneg_right Nat.cast_div_le hW.le).trans ?_
      rw [Nat.cast_add, e _ (by linarith)]
      exact div_le_div_of_nonneg_left (by positivity) hD (by linarith)
    · refine le_trans ?_ (div_le_div_of_nonneg_right
        (le_ceDivN _ _ (lt_of_lt_of_le hpos (Nat.le_add_right _ _))) hW.le)
      rw [Nat.cast_add, e _ (by linarith)]
      exact div_le_div_of_nonneg_left (by positivity) (by linarith) (by linarith)
  have hE := memAt_expPt (-((a * a : ℕ) : ℤ)) (2 * P)
  have et : ((-((a * a : ℕ) : ℤ) : ℤ) : ℝ) / 2 ^ (2 * P) = -t ^ 2 := by
    rw [htdef]
    push_cast
    rw [pow_mul']
    field_simp
  rw [et] at hE
  have h := memAt_sub (memAt_ofIntAt W 1) (memAt_divNat (memAt_mulAt (memAt_mulAt memAt_twoDivSqrtPi hE) hK)
    (n := 2) (by norm_num))
  have hv : ((1 : ℤ) : ℝ) - 2 / Real.sqrt Real.pi * Real.exp (-t ^ 2) * (t + rho t 0)⁻¹ / ((2 : ℕ) : ℝ) =
      ScalarErf.erf t := by
    have h1e := one_sub_erf_eq t ht.le
    have hs := Real.sqrt_pos.mpr Real.pi_pos
    have hK0 : 0 < t + rho t 0 := by positivity
    push_cast
    field_simp
    field_simp at h1e
    linarith
  rw [hv] at h
  exact h

/-- erf at a nonnegative point. -/
lemma memAt_erfPos (a : ℕ) : MemAt W (erfPos a) (ScalarErf.erf ((a : ℝ) / 2 ^ P)) := by
  unfold erfPos
  split_ifs with h
  · exact memAt_erfTaylor a
  · have : 0 < erfSplit := by norm_num [erfSplit, P]
    exact memAt_erfCf (by omega)

lemma memAt_erfPt (a : ℤ) : MemAt W (erfPt a) (ScalarErf.erf ((a : ℝ) / 2 ^ P)) := by
  unfold erfPt
  split_ifs with h
  · rw [nonneg_iff] at h
    have e : ((a.natAbs : ℕ) : ℝ) = a := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_nonneg (by exact_mod_cast h)]
    have := memAt_erfPos a.natAbs
    rwa [e] at this
  · rw [nonneg_iff, not_le] at h
    have e : ((a.natAbs : ℕ) : ℝ) = -a := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_neg (by exact_mod_cast h)]
    have := memAt_neg (memAt_erfPos a.natAbs)
    rwa [e, neg_div, erf_neg, neg_neg] at this

lemma erf_mono : Monotone fun x : ℝ => (ScalarErf.erf x : ℝ) := by
  intro x y hxy
  simp only [erf_eq]
  have := Gelu.strictMono_normCdf.monotone (mul_le_mul_of_nonneg_left hxy (Real.sqrt_nonneg 2))
  linarith

/-- **erf**. -/
theorem mem_erf {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (erf I) (ScalarErf.erf x) := by
  have h := memAt_hull (memAt_erfPt I.lo) (erf_mono hx.1) (memAt_erfPt I.hi) (erf_mono hx.2)
  rw [W_eq] at h
  exact memAt_roundDown h

/-! ### Soundness of sin, cos and softplus -/

open Complex in
/-- The degree-7 Taylor sums of sin and cos from `Complex.exp_bound` at iy. -/
lemma sinCos_taylor {y : ℝ} (hy : |y| ≤ 1) :
    |Real.sin y - (y - y ^ 3 / 6 + y ^ 5 / 120 - y ^ 7 / 5040)| ≤ |y| ^ 8 * (9 / 322560) ∧
      |Real.cos y - (1 - y ^ 2 / 2 + y ^ 4 / 24 - y ^ 6 / 720)| ≤ |y| ^ 8 * (9 / 322560) := by
  have h := Complex.exp_bound (x := (y : ℂ) * I) (by simpa using hy) (n := 8) (by norm_num)
  have e : Complex.exp ((y : ℂ) * I) - ∑ m ∈ Finset.range 8, ((y : ℂ) * I) ^ m / m.factorial =
      ((Real.cos y - (1 - y ^ 2 / 2 + y ^ 4 / 24 - y ^ 6 / 720) : ℝ) : ℂ) +
        ((Real.sin y - (y - y ^ 3 / 6 + y ^ 5 / 120 - y ^ 7 / 5040) : ℝ) : ℂ) * I := by
    rw [exp_mul_I, ← ofReal_cos, ← ofReal_sin]
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial, mul_pow, I_sq]
    have h5 : I ^ 5 = I := by rw [pow_succ, I_pow_four, one_mul]
    have h6 : I ^ 6 = -1 := by rw [pow_succ, h5, I_mul_I]
    have h7 : I ^ 7 = -I := by rw [pow_succ, h6, neg_one_mul]
    rw [I_pow_three, I_pow_four, h5, h6, h7]
    push_cast
    ring
  rw [e] at h
  generalize Real.cos y - (1 - y ^ 2 / 2 + y ^ 4 / 24 - y ^ 6 / 720) = u at h ⊢
  generalize Real.sin y - (y - y ^ 3 / 6 + y ^ 5 / 120 - y ^ 7 / 5040) = v at h ⊢
  have hn : ‖(y : ℂ) * I‖ = |y| := by simp
  rw [hn] at h
  norm_num [Nat.factorial] at h
  have hu := abs_re_le_norm ((u : ℂ) + v * I)
  have hv := abs_im_le_norm ((u : ℂ) + v * I)
  simp only [add_re, ofReal_re, mul_re, I_re, mul_zero, ofReal_im, I_im, mul_one, sub_self, add_zero, add_im,
    mul_im, zero_add] at hu hv
  constructor <;> linarith

/-- n/d ± r at precision W holds x within r·2^−W of n/d. -/
lemma memAt_ratW {n : ℤ} {d r : ℕ} (hd : 0 < d) {x : ℝ} (h : |x - n / d| ≤ r / 2 ^ W) :
    MemAt W (ratW n d r) x := by
  have hW := two_pow_pos W
  have hd' : (0 : ℤ) < d := by exact_mod_cast hd
  obtain ⟨h1, h2⟩ := abs_le.mp h
  have e : ((n * pow2 W : ℤ) : ℝ) / ((d : ℤ) : ℝ) / 2 ^ W = n / d := by
    rw [pow2_eq]
    push_cast
    field_simp
  constructor
  · have h3 := div_le_div_of_nonneg_right (ediv_le (n * pow2 W) d hd') hW.le
    rw [e] at h3
    simp only [ratW, Int.cast_sub, Int.cast_natCast, sub_div]
    linarith
  · have h3 := div_le_div_of_nonneg_right (le_cdiv (n * pow2 W) d hd') hW.le
    rw [e] at h3
    simp only [ratW, Int.cast_add, Int.cast_natCast, add_div]
    linarith

lemma memAt_dblIter (q s : ℕ) {S C : Ival} {t : ℝ} (hS : MemAt q S (Real.sin t)) (hC : MemAt q C (Real.cos t)) :
    MemAt q (dblIter q s S C).1 (Real.sin (2 ^ s * t)) ∧ MemAt q (dblIter q s S C).2 (Real.cos (2 ^ s * t)) := by
  induction s generalizing S C t with
  | zero => simpa [dblIter] using ⟨hS, hC⟩
  | succ s ih =>
    have h2 : 2 ^ (s + 1) * t = 2 ^ s * (2 * t) := by ring
    rw [dblIter, h2]
    refine ih ?_ ?_
    · rw [Real.sin_two_mul, show 2 * Real.sin t * Real.cos t = Real.sin t * Real.cos t * (2 : ℕ) by push_cast; ring]
      exact memAt_mulNat (memAt_mulAt hS hC) 2
    · rw [Real.cos_two_mul, Real.cos_sq',
        show 2 * (1 - Real.sin t ^ 2) - 1 = ((1 : ℤ) : ℝ) - Real.sin t ^ 2 * (2 : ℕ) by push_cast; ring]
      exact memAt_sub (memAt_ofIntAt q 1) (memAt_mulNat (memAt_sqAt hS) 2)

/-- **sin and cos at a point**: (sin, cos)(a·2^−p) ∈ `sinCosPt a p` at precision W. -/
theorem memAt_sinCosPt (a : ℤ) (p : ℕ) :
    MemAt W (sinCosPt a p).1 (Real.sin (a / 2 ^ p)) ∧ MemAt W (sinCosPt a p).2 (Real.cos (a / 2 ^ p)) := by
  set m := a.natAbs with hm
  set s := expShift m p
  set e := p + s with he
  have hE : (0 : ℝ) < 2 ^ e := by positivity
  have hW := two_pow_pos W
  set y : ℝ := a / 2 ^ e with hy
  have hay : (a : ℝ) / 2 ^ p = 2 ^ s * y := by
    rw [hy, he, pow_add]
    field_simp
  have hyabs : |y| = m / 2 ^ e := by
    rw [hy, abs_div, abs_of_pos hE, hm, Nat.cast_natAbs, Int.cast_abs]
  have hy1 : |y| ≤ 1 := by
    rw [hyabs, div_le_one hE]
    exact (expShift_bound m p).trans (div_le_self hE.le (by norm_num))
  obtain ⟨hs, hc⟩ := sinCos_taylor hy1
  set r : ℕ := ceDivN (m * m * m * m * m * m * m * m * 9 * Nat.pow 2 W) (322560 * Nat.pow 2 (8 * e))
  have hR : |y| ^ 8 * (9 / 322560) ≤ r / 2 ^ W := by
    have h := le_ceDivN (m * m * m * m * m * m * m * m * 9 * Nat.pow 2 W) (322560 * Nat.pow 2 (8 * e))
      (Nat.mul_pos (by norm_num) (Nat.two_pow_pos _))
    rw [le_div_iff₀ hW]
    refine le_trans (le_of_eq ?_) h
    rw [hyabs]
    simp only [Nat.pow_eq]
    push_cast
    rw [show (2 : ℝ) ^ (8 * e) = (2 ^ e) ^ 8 by rw [← pow_mul, mul_comm]]
    field_simp
  have hpe : ∀ k : ℕ, ((pow2 (k * e) : ℤ) : ℝ) = (2 ^ e) ^ k := fun k => by
    rw [pow2_eq, ← pow_mul, mul_comm]
    push_cast
    rfl
  have hS : MemAt W (ratW (sinPoly a e) (5040 * Nat.pow 2 (7 * e)) r) (Real.sin y) := by
    refine memAt_ratW (Nat.mul_pos (by norm_num) (Nat.two_pow_pos _)) ?_
    convert hs.trans hR using 3
    simp only [sinPoly, Int.cast_sub, Int.cast_add, Int.cast_mul, hpe]
    push_cast
    rw [hy, show (2 : ℝ) ^ (7 * e) = (2 ^ e) ^ 7 by rw [← pow_mul, mul_comm]]
    field_simp
    ring
  have hC : MemAt W (ratW (cosPoly a e) (720 * Nat.pow 2 (6 * e)) r) (Real.cos y) := by
    refine memAt_ratW (Nat.mul_pos (by norm_num) (Nat.two_pow_pos _)) ?_
    convert hc.trans hR using 3
    simp only [cosPoly, Int.cast_sub, Int.cast_add, Int.cast_mul, hpe]
    push_cast
    rw [hy, show (2 : ℝ) ^ (6 * e) = (2 ^ e) ^ 6 by rw [← pow_mul, mul_comm]]
    field_simp
    ring
  rw [hay]
  exact memAt_dblIter W s hS hC

/-- f 1-Lipschitz: C ∋ f at I's midpoint (precision W) gives `lipMid I C` ∋ f x for x ∈ I. -/
lemma mem_lipMid {f : ℝ → ℝ} (hf : ∀ x y, |f x - f y| ≤ |x - y|) {I C : Ival} {x : ℝ} (hx : Mem I x)
    (hC : MemAt W C (f (((I.lo + I.hi : ℤ) : ℝ) / 2 ^ (P + 1)))) : Mem (lipMid I C) (f x) := by
  obtain ⟨h1, h2⟩ := hx
  have hP := two_pow_pos P
  have hd := abs_le.mp (hf x (((I.lo + I.hi : ℤ) : ℝ) / 2 ^ (P + 1)))
  have hw : |x - ((I.lo + I.hi : ℤ) : ℝ) / 2 ^ (P + 1)| ≤ ((I.hi - I.lo : ℤ) : ℝ) / 2 ^ (P + 1) := by
    rw [le_div_iff₀ hP] at h2
    rw [div_le_iff₀ hP] at h1
    have key : x - ((I.lo + I.hi : ℤ) : ℝ) / 2 ^ (P + 1) = (x * 2 ^ P - I.lo + (x * 2 ^ P - I.hi)) / 2 ^ (P + 1) := by
      rw [pow_succ]
      push_cast
      field_simp
      ring
    rw [key, abs_le, ← neg_div]
    push_cast
    exact ⟨div_le_div_of_nonneg_right (by linarith) (by positivity),
      div_le_div_of_nonneg_right (by linarith) (by positivity)⟩
  have hr : (((I.hi - I.lo) * pow2 (W - P - 1) : ℤ) : ℝ) / 2 ^ W = ((I.hi - I.lo : ℤ) : ℝ) / 2 ^ (P + 1) := by
    rw [Int.cast_mul, pow2_eq]
    norm_num [W, P]
    ring
  have h : MemAt (P + (W - P))
      ⟨C.lo - (I.hi - I.lo) * pow2 (W - P - 1), C.hi + (I.hi - I.lo) * pow2 (W - P - 1)⟩ (f x) := by
    rw [← W_eq]
    obtain ⟨c1, c2⟩ := hC
    obtain ⟨w1, w2⟩ := abs_le.mp hw
    constructor
    · show ((C.lo - (I.hi - I.lo) * pow2 (W - P - 1) : ℤ) : ℝ) / 2 ^ W ≤ f x
      rw [Int.cast_sub, sub_div, hr]
      linarith [hd.1]
    · show f x ≤ ((C.hi + (I.hi - I.lo) * pow2 (W - P - 1) : ℤ) : ℝ) / 2 ^ W
      rw [Int.cast_add, add_div, hr]
      linarith [hd.2]
  exact memAt_roundDown h

/-- **sin**. -/
theorem mem_sin {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (sin I) (Real.sin x) :=
  mem_lipMid Real.abs_sin_sub_sin_le hx (memAt_sinCosPt _ _).1

/-- **cos**. -/
theorem mem_cos {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (cos I) (Real.cos x) :=
  mem_lipMid Real.abs_cos_sub_cos_le hx (memAt_sinCosPt _ _).2

lemma softplusR_eq (x : ℝ) : softplusR x = max x 0 + Real.log (1 + Real.exp (-|x|)) := by
  unfold softplusR
  rcases le_total 0 x with h | h
  · rw [max_eq_left h, abs_of_nonneg h, ← Real.log_exp x, ← Real.log_mul (Real.exp_pos x).ne' (by positivity),
      Real.log_exp, mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero, add_comm]
  · rw [max_eq_right h, abs_of_nonpos h, neg_neg, zero_add]

lemma sigmoidR_eq (t : ℝ) : sigmoidR t = 1 / 2 * (1 + Real.tanh (1 / 2 * t)) := by
  rw [tanh_eq, show -2 * (1 / 2 * t) = -t by ring, sigmoidR]
  ring

lemma softplusR_mono : Monotone softplusR := fun x y h =>
  Real.log_le_log (by positivity) (by linarith [Real.exp_le_exp.mpr h])

/-- 0 ≤ softplus x ≤ |x| + 1, its growth bound. -/
lemma abs_softplusR_le (x : ℝ) : |softplusR x| ≤ |x| + 1 := by
  have h0 : 0 < 1 + Real.exp (-|x|) := by positivity
  rw [abs_of_nonneg (show 0 ≤ softplusR x from Real.log_nonneg (by linarith [Real.exp_pos x])), softplusR_eq]
  linarith [Real.log_le_sub_one_of_pos h0, Real.exp_le_one_iff.mpr (neg_nonpos.mpr (abs_nonneg x)),
    max_le (le_abs_self x) (abs_nonneg x)]

/-- **softplus at a point**. -/
theorem mem_softplusPt (a : ℤ) : Mem (softplusPt a) (softplusR (a / 2 ^ P)) := by
  have hP := two_pow_pos P
  have hW := two_pow_pos W
  set x : ℝ := a / 2 ^ P with hx
  have hY : MemAt W (add (ofIntAt W 1) (expPt (-(a.natAbs : ℤ)) P)) (1 + Real.exp (-|x|)) := by
    have := memAt_add (memAt_ofIntAt W 1) (memAt_expPt (-(a.natAbs : ℤ)) P)
    have e : (((-(a.natAbs : ℤ)) : ℤ) : ℝ) / 2 ^ P = -|x| := by
      rw [hx, abs_div, abs_of_pos hP]
      push_cast
      rw [neg_div]
    rwa [e, Int.cast_one] at this
  set Y := add (ofIntAt W 1) (expPt (-(a.natAbs : ℤ)) P)
  set y := 1 + Real.exp (-|x|)
  have hy1 : 1 ≤ y := by simp only [y]; linarith [Real.exp_pos (-|x|)]
  have hy0 : 0 < y := by linarith
  set l := logNewton Y.lo 7 0
  have hlo : ((if leB (expPt (l - 2) P).hi Y.lo then l - 2 else 0 : ℤ) : ℝ) / 2 ^ P ≤ Real.log y := by
    split_ifs with h
    · rw [leB_iff] at h
      refine (Real.le_log_iff_exp_le hy0).mpr ((memAt_expPt (l - 2) P).2.trans ?_)
      exact (div_le_div_of_nonneg_right (by exact_mod_cast h) hW.le).trans hY.1
    · simpa using Real.log_nonneg hy1
  have hhi : Real.log y ≤
      ((if leB Y.hi (expPt (l + 2) P).lo then l + 2 else ce (W - P) Y.hi - pow2 P : ℤ) : ℝ) / 2 ^ P := by
    split_ifs with h
    · rw [leB_iff] at h
      refine (Real.log_le_iff_le_exp hy0).mpr (hY.2.trans ?_)
      exact (div_le_div_of_nonneg_right (by exact_mod_cast h) hW.le).trans (memAt_expPt (l + 2) P).1
    · have hc := div_le_div_of_nonneg_right (le_ce Y.hi (W - P)) hP.le
      rw [div_div, ← pow_add, add_comm, ← W_eq] at hc
      rw [Int.cast_sub, sub_div, pow2_eq]
      push_cast
      rw [div_self hP.ne']
      linarith [Real.log_le_sub_one_of_pos hy0, hY.2]
  have hm : ((max a 0 : ℤ) : ℝ) / 2 ^ P = max x 0 := by
    rw [Int.cast_max, Int.cast_zero, ← max_div_div_right hP.le, zero_div]
  rw [softplusR_eq]
  simp only [softplusPt, MemAt, Int.cast_add, add_div, hm]
  exact ⟨by linarith, by linarith⟩

/-- **softplus**. -/
theorem mem_softplus {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (softplus I) (softplusR x) :=
  ⟨(mem_softplusPt I.lo).1.trans (softplusR_mono hx.1), (softplusR_mono hx.2).trans (mem_softplusPt I.hi).2⟩

end Ival

end TensorEngine.Core.Interval
