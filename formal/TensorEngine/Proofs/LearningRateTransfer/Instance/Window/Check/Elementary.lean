import TensorEngine.Proofs.ErfBridge.Total
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Check.Dyadic

/-! Enclosures of exp, tanh and erf on dyadic intervals, computed at the guard precision `W` and rounded to `P`. The
inner loops run on nonnegative magnitudes in `ℕ`, which the kernel reduces several times faster than `ℤ`. -/

namespace TensorEngine.LearningRateTransfer.Instance.Window.Check

namespace Ival

/-- s squarings at precision q of [l, h], l ≥ 0 (loops take the precision as a parameter: their equation lemmas
    blow up for the literal `W`). -/
def sqIter (q : ℕ) : ℕ → ℕ → ℕ → Ival
  | 0, l, h => ⟨l, h⟩
  | s + 1, l, h => sqIter q s ((l * l) >>> q) (ceShiftN q (h * h))

/-- The number of squarings for exp(±m·2^−p): m·2^−(p+s) < 2^−12. -/
def expShift (m p : ℕ) : ℕ := (m >>> p).log2 + 13

/-- The even part 720 + 360y² + 30y⁴ + y⁶ of 720 Σ_{i ≤ 6} y^i/i!, scaled by 2^{6e}, at y = m·2^−e. -/
def expEven (m e : ℕ) : ℕ :=
  720 * Nat.pow 2 (6 * e) + 360 * (m * m) * Nat.pow 2 (4 * e) + 30 * (m * m * m * m) * Nat.pow 2 (2 * e) +
    m * m * m * m * m * m

/-- The odd part 720y + 120y³ + 6y⁵, scaled likewise. -/
def expOdd (m e : ℕ) : ℕ :=
  720 * m * Nat.pow 2 (5 * e) + 120 * (m * m * m) * Nat.pow 2 (3 * e) + 6 * (m * m * m * m * m) * Nat.pow 2 e

/-- exp(a·2^−p) at precision W: the degree-6 Taylor sum at y = a·2^−(p+s) ± the remainder bound
    |y|^7·8/(7!·7) (`Real.exp_bound`), in ℕ (a lower bound truncated at 0 stays one since exp > 0), squared s
    times. -/
def expPt (a : ℤ) (p : ℕ) : Ival :=
  let m := a.natAbs
  let e := p + expShift m p
  let n := (if nonneg a then expEven m e + expOdd m e else expEven m e - expOdd m e) * Nat.pow 2 W
  let d := 720 * Nat.pow 2 (6 * e)
  let r := ceDivN (m * m * m * m * m * m * m * 8 * Nat.pow 2 W) (35280 * Nat.pow 2 (7 * e))
  sqIter W (expShift m p) (n / d - r) (ceDivN n d + r)

/-- exp on an interval at input precision p, output precision W (exp is increasing). -/
def expW (p : ℕ) (I : Ival) : Ival :=
  if nonneg (I.lo - I.hi) then expPt I.lo p else ⟨(expPt I.lo p).lo, (expPt I.hi p).hi⟩

def exp (I : Ival) : Ival := roundDown (W - P) (expW P I)

/-- tanh x = 2/(1 + e^{−2x}) − 1 (tanh is increasing, so the interval formula is tight). -/
def tanh (I : Ival) : Ival :=
  roundDown (W - P) (sub (mulNat (invAt W (add (ofIntAt W 1) (expW P ⟨-2 * I.hi, -2 * I.lo⟩))) 2) (ofIntAt W 1))

/-- 2/√π at precision W (checked against `pi_gt_d20`, `pi_lt_d20`). -/
def twoDivSqrtPi : Ival := ⟨383967533763538142976709002171614043722, 383967533763538142977320105481466756863⟩

/-- 2/√π at precision P, the coefficient of erf′. -/
def erfC : Ival := roundDown (W - P) twoDivSqrtPi

/-- Below 3 the series, from 3 on the continued fraction. -/
def erfSplit : ℕ := 3 * Nat.pow 2 P

/-- Depth of the continued fraction. -/
def cfDepth : ℕ := 30

/-- The series stops once its next term is at most 2^−(P+10). -/
def taylorEps : ℕ := Nat.pow 2 (W - P - 10)

/-- The Maclaurin loop state for t ≥ 0 and k even: [xl, xh] ∋ t^{2k+1}/k!, [pl, ph] ∋ Σ_{j<k even} x_j/(2j+1),
    [ql, qh] ∋ Σ_{j<k odd} x_j/(2j+1), all scaled by 2^q (`TInv`). -/
structure TState where
  k : ℕ
  xl : ℕ
  xh : ℕ
  pl : ℕ
  ph : ℕ
  ql : ℕ
  qh : ℕ

/-- Two terms of the series (x_{k+1} = x_k t²/(k+1)), with t² = t2·2^−q at precision q. -/
def taylorStep (q t2 : ℕ) (S : TState) : TState :=
  let xl1 := ((S.xl * t2) >>> q) / (S.k + 1)
  let xh1 := ceDivN (ceShiftN q (S.xh * t2)) (S.k + 1)
  { k := S.k + 2
    xl := ((xl1 * t2) >>> q) / (S.k + 2)
    xh := ceDivN (ceShiftN q (xh1 * t2)) (S.k + 2)
    pl := S.pl + S.xl / (2 * S.k + 1)
    ph := S.ph + ceDivN S.xh (2 * S.k + 1)
    ql := S.ql + xl1 / (2 * S.k + 3)
    qh := S.qh + ceDivN xh1 (2 * S.k + 3) }

/-- Steps until the next even term is at most eps (or the fuel runs out). -/
def taylorLoop (q t2 eps : ℕ) : ℕ → TState → TState
  | 0, S => S
  | f + 1, S => if ceDivN S.xh (2 * S.k + 1) ≤ eps then S else taylorLoop q t2 eps f (taylorStep q t2 S)

/-- The final series state at t = a·2^−P. -/
def taylorState (a : ℕ) : TState :=
  taylorLoop W (a * a) taylorEps 100 ⟨0, a * Nat.pow 2 (W - P), a * Nat.pow 2 (W - P), 0, 0, 0, 0⟩

/-- T_k(t) ∈ [pl − qh, ph − ql]. -/
def taylorSum (S : TState) : Ival := ⟨(S.pl : ℤ) - S.qh, (S.ph : ℤ) - S.ql⟩

/-- erf t ∈ [(2/√π) T_{2m}(t), (2/√π) T_{2m+1}(t)] at t = a·2^−P, precision W. -/
def erfTaylor (a : ℕ) : Ival :=
  ⟨(mulAt W twoDivSqrtPi (taylorSum (taylorState a))).lo,
    (mulAt W twoDivSqrtPi
      (add (taylorSum (taylorState a)) ⟨0, ceDivN (taylorState a).xh (2 * (taylorState a).k + 1)⟩)).hi⟩

/-- The backward continued fraction ρ_k = (k+1)/(2(t + ρ_{k+1})) at precision q from [rl, rh] ∋ ρ_k to ρ_0. -/
def cfLoop (q t : ℕ) : ℕ → ℕ → ℕ → ℕ × ℕ
  | 0, rl, rh => (rl, rh)
  | k + 1, rl, rh =>
    cfLoop q t k ((k + 1) * (Nat.pow 2 (2 * q) / (2 * (t + rh)))) ((k + 1) * ceDivN (Nat.pow 2 (2 * q)) (2 * (t + rl)))

/-- [rl, rh] ∋ 2^W ρ_0 at t = a·2^−P, from 0 ≤ ρ_N ≤ (N+1)/(2t). -/
def cfState (a : ℕ) : ℕ × ℕ :=
  cfLoop W (a * Nat.pow 2 (W - P)) cfDepth 0 ((cfDepth + 1) * ceDivN (Nat.pow 2 (2 * W)) (2 * (a * Nat.pow 2 (W - P))))

/-- 1/(t + ρ_0) at precision W. -/
def cfInv (a : ℕ) : Ival :=
  ⟨((Nat.pow 2 (2 * W) / (a * Nat.pow 2 (W - P) + (cfState a).2) : ℕ) : ℤ),
    ceDivN (Nat.pow 2 (2 * W)) (a * Nat.pow 2 (W - P) + (cfState a).1)⟩

/-- erf t = 1 − e^{−t²}/(√π (t + ρ_0)) at t = a·2^−P > 0, precision W. -/
def erfCf (a : ℕ) : Ival :=
  sub (ofIntAt W 1) (divNat (mulAt W (mulAt W twoDivSqrtPi (expPt (-(a * a : ℕ)) (2 * P))) (cfInv a)) 2)

/-- erf at a nonnegative point, precision W. -/
def erfPos (a : ℕ) : Ival := if a < erfSplit then erfTaylor a else erfCf a

/-- erf at a point, precision W (erf is odd). -/
def erfPt (a : ℤ) : Ival := if nonneg a then erfPos a.natAbs else neg (erfPos a.natAbs)

/-- erf on an interval (erf is increasing). -/
def erf (I : Ival) : Ival := roundDown (W - P) ⟨(erfPt I.lo).lo, (erfPt I.hi).hi⟩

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

end Ival

end TensorEngine.LearningRateTransfer.Instance.Window.Check
