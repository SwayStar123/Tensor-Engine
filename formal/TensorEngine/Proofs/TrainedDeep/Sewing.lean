/- The deterministic dyadic sewing estimate (P137 (5), with the sup-form forcing |e_l| ≤ H / 2^r in place of P137's
   l^8 average): a path y_(l+1) = F_l(y_l) + e_l with small forcings e_l stays
   polynomially bounded, max_j |y_j| ≤ C (1 + K + H + |y_0|)^6, when the maps' displacements D_I = F_I - id over every
   dyadic interval I of the grid of 2^r steps are Hölder with constant K (P137 (7), `DyadicHolder`): no spatial
   derivative of any map is used. The proof sews the errors y_t - F_(s,t)(y_s) up the dyadic tree (`err_split`,
   `level_bound`: the corrections sum geometrically because 3/8 + (3/4)(7/8) > 1), absorbs the Hölder power of their
   maximum by Young's inequality (`young34`) and sums a prefix over at most one dyadic interval per length
   (`prefix_bound`). -/
import Mathlib.Analysis.Normed.Group.Seminorm
import Mathlib.Analysis.SpecialFunctions.Pow.Real

namespace TensorEngine.Rules.TrainedDeep.Sewing

variable {X : Type*} [AddCommGroup X]

/-- The composition F_(s+d-1) ∘ ⋯ ∘ F_s of d maps starting at s. -/
def flow (F : ℕ → X → X) (s : ℕ) : ℕ → X → X
  | 0 => fun x => x
  | d + 1 => fun x => F (s + d) (flow F s d x)

theorem flow_add (F : ℕ → X → X) (s a b : ℕ) (x : X) :
    flow F s (a + b) x = flow F (s + a) b (flow F s a x) := by
  induction b with
  | zero => rfl
  | succ b ih =>
      change F (s + (a + b)) (flow F s (a + b) x) =
        F (s + a + b) (flow F (s + a) b (flow F s a x))
      rw [Nat.add_assoc s a b, ih]

/-- The normalised length 2^s / 2^r of a level-s interval of the grid of 2^r steps. -/
noncomputable def hl (r s : ℕ) : ℝ := (2 : ℝ) ^ s / 2 ^ r

/-- P137 (7) with constant K: on every dyadic interval [k 2^s, (k + 1) 2^s) of the grid of 2^r steps, of normalised
    length h, the displacement D = flow - id has |D x| ≤ K h^(3/8) (1 + |x|)^(1/16) and
    |D x - D y| ≤ K h^(3/8) (1 + |x| + |y|)^(1/16) |x - y|^(3/4). -/
def DyadicHolder (p : AddGroupSeminorm X) (F : ℕ → X → X) (r : ℕ) (K : ℝ) : Prop :=
  ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → ∀ x y : X,
    p (flow F (k * 2 ^ s) (2 ^ s) x - x) ≤ K * hl r s ^ (3 / 8 : ℝ) * (1 + p x) ^ (1 / 16 : ℝ) ∧
    p ((flow F (k * 2 ^ s) (2 ^ s) x - x) - (flow F (k * 2 ^ s) (2 ^ s) y - y))
      ≤ K * hl r s ^ (3 / 8 : ℝ) * (1 + p x + p y) ^ (1 / 16 : ℝ) * p (x - y) ^ (3 / 4 : ℝ)

/-- The sewing error of the path y over the d steps from s. -/
def err (F : ℕ → X → X) (y : ℕ → X) (s d : ℕ) : X := y (s + d) - flow F s d (y s)

/-- The tree constant 1 / (2^(33/32) - 2) of the corrections' geometric sum. -/
noncomputable def cTh : ℝ := 1 / ((2 : ℝ) ^ (33 / 32 : ℝ) - 2)

/-- The prefix constants Σ_s 2^(-3s/8) and Σ_s 2^(-7s/8). -/
noncomputable def cBe : ℝ := 1 / (1 - (2 : ℝ) ^ (-(3 / 8) : ℝ))
noncomputable def cGa : ℝ := 1 / (1 - (2 : ℝ) ^ (-(7 / 8) : ℝ))

/-- The sewing constant. -/
noncomputable def sewC : ℝ := 10 ^ 15

/-- **The split of a parent interval's error** into its children's errors and the Hölder correction of the right
    child's displacement at the two points y_u and F_(s,u)(y_s), for any bound Yb of the path. -/
theorem err_split (p : AddGroupSeminorm X) (F : ℕ → X → X) (r : ℕ) {K Yb : ℝ} (hK : 0 ≤ K) (hYb : 0 ≤ Yb)
    (hF : DyadicHolder p F r K) (y : ℕ → X) (hY : ∀ j ≤ 2 ^ r, p (y j) ≤ Yb) (s k : ℕ)
    (hsk : (k + 1) * 2 ^ (s + 1) ≤ 2 ^ r) :
    p (err F y (k * 2 ^ (s + 1)) (2 ^ (s + 1)))
      ≤ p (err F y (2 * k * 2 ^ s) (2 ^ s)) + p (err F y ((2 * k + 1) * 2 ^ s) (2 ^ s))
        + K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ) * hl r s ^ (3 / 8 : ℝ)
          * p (err F y (2 * k * 2 ^ s) (2 ^ s)) ^ (3 / 4 : ℝ) := by
  let d : ℕ := 2 ^ s
  let l : ℕ := 2 * k * d
  let u : ℕ := (2 * k + 1) * d
  let w : X := flow F l d (y l)
  let D : X → X := fun z => flow F u d z - z
  let scale : ℝ := hl r s ^ (3 / 8 : ℝ)
  have hStart : k * 2 ^ (s + 1) = l := by
    simp only [l, d, pow_succ]
    ring
  have hLength : 2 ^ (s + 1) = d + d := by
    simp only [d, pow_succ]
    ring
  have hMid : l + d = u := by
    dsimp only [l, u]
    ring
  have hRight : (2 * k + 1 + 1) * d ≤ 2 ^ r := by
    calc
      _ = (k + 1) * 2 ^ (s + 1) := by
        simp only [d, pow_succ]
        ring
      _ ≤ _ := hsk
  have hLeft : (2 * k + 1) * d ≤ 2 ^ r :=
    le_trans (Nat.mul_le_mul_right d (by omega : 2 * k + 1 ≤ 2 * k + 1 + 1)) hRight
  have hYl : p (y l) ≤ Yb :=
    hY l (le_trans (Nat.mul_le_mul_right d (by omega : 2 * k ≤ 2 * k + 1)) hLeft)
  have hYu : p (y u) ≤ Yb := hY u hLeft
  have hd : d ≤ 2 ^ r :=
    le_trans (Nat.le_mul_of_pos_left d (by omega : 0 < 2 * k + 1)) hLeft
  have hs : s ≤ r :=
    (Nat.pow_le_pow_iff_right (by norm_num : 1 < (2 : ℕ))).1 hd
  have hh₀ : 0 ≤ hl r s := by
    unfold hl
    positivity
  have hh₁ : hl r s ≤ 1 := by
    unfold hl
    exact (div_le_one₀ (by positivity : 0 < (2 : ℝ) ^ r)).2
      (pow_le_pow_right₀ (by norm_num : 1 ≤ (2 : ℝ)) hs)
  have hScale₀ : 0 ≤ scale := Real.rpow_nonneg hh₀ (3 / 8 : ℝ)
  have hScale₁ : scale ≤ 1 := Real.rpow_le_one hh₀ hh₁ (by norm_num)
  have hw : p w ≤ Yb + K * (1 + Yb) := by
    have hBase₀ : 0 ≤ 1 + p (y l) := by
      linarith only [apply_nonneg p (y l)]
    have hSize : (1 + p (y l)) ^ (1 / 16 : ℝ) ≤ 1 + Yb := by
      calc
        _ ≤ (1 + Yb) ^ (1 / 16 : ℝ) :=
          Real.rpow_le_rpow hBase₀ (add_le_add le_rfl hYl) (by norm_num)
        _ ≤ _ := Real.rpow_le_self_of_one_le (by linarith only [hYb]) (by norm_num)
    have hDisp : p (w - y l) ≤ K * scale * (1 + p (y l)) ^ (1 / 16 : ℝ) :=
      (hF s (2 * k) hLeft (y l) (y l)).1
    calc
      p w = p (w - y l + y l) := by rw [sub_add_cancel]
      _ ≤ p (w - y l) + p (y l) := map_add_le_add p _ _
      _ ≤ K * scale * (1 + p (y l)) ^ (1 / 16 : ℝ) + Yb := add_le_add hDisp hYl
      _ ≤ K * 1 * (1 + Yb) + Yb :=
        add_le_add
          (mul_le_mul (mul_le_mul_of_nonneg_left hScale₁ hK) hSize
            (Real.rpow_nonneg hBase₀ (1 / 16 : ℝ)) (by positivity)) le_rfl
      _ = _ := by ring
  have hWeight : (1 + p (y u) + p w) ^ (1 / 16 : ℝ) ≤
      (2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ) := by
    have hBase : 1 + p (y u) + p w ≤ (2 + K) * (1 + Yb) := by
      nlinarith only [hYu, hw]
    rw [← Real.mul_rpow (by positivity : 0 ≤ 2 + K) (by positivity : 0 ≤ 1 + Yb)]
    exact Real.rpow_le_rpow
      (by linarith only [apply_nonneg p (y u), apply_nonneg p w]) hBase (by norm_num)
  have hLeftErr : y u - w = err F y l d := by
    change y u - w = y (l + d) - w
    rw [hMid]
  have hCorrection : p (D (y u) - D w) ≤
      K * scale * (1 + p (y u) + p w) ^ (1 / 16 : ℝ) *
        p (err F y l d) ^ (3 / 4 : ℝ) := by
    rw [← hLeftErr]
    exact (hF s (2 * k + 1) hRight (y u) w).2
  have hCorrectionBound : p (D (y u) - D w) ≤
      K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ) * scale *
        p (err F y l d) ^ (3 / 4 : ℝ) := by
    calc
      _ ≤ K * scale * (1 + p (y u) + p w) ^ (1 / 16 : ℝ) *
          p (err F y l d) ^ (3 / 4 : ℝ) := hCorrection
      _ ≤ K * scale * ((2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ)) *
          p (err F y l d) ^ (3 / 4 : ℝ) :=
        mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hWeight (mul_nonneg hK hScale₀))
          (Real.rpow_nonneg (apply_nonneg p (err F y l d)) (3 / 4 : ℝ))
      _ = _ := by ring
  have hSplit : err F y l (d + d) =
      err F y l d + err F y u d + (D (y u) - D w) := by
    have hFinish : l + (d + d) = u + d := by
      rw [← Nat.add_assoc l d d, hMid]
    simp only [err, hFinish, flow_add F l d d (y l), hMid, D]
    change y (u + d) - flow F u d w =
      (y u - w) + (y (u + d) - flow F u d (y u)) +
        ((flow F u d (y u) - y u) - (flow F u d w - w))
    abel
  calc
    p (err F y (k * 2 ^ (s + 1)) (2 ^ (s + 1))) =
        p (err F y l d + err F y u d + (D (y u) - D w)) := by
      rw [hStart, hLength, hSplit]
    _ ≤ p (err F y l d + err F y u d) + p (D (y u) - D w) := map_add_le_add p _ _
    _ ≤ p (err F y l d) + p (err F y u d) + p (D (y u) - D w) :=
      add_le_add (map_add_le_add p _ _) le_rfl
    _ ≤ _ := add_le_add le_rfl hCorrectionBound

private theorem sewing_rpow_pow {x a b : ℝ} (hx : 0 ≤ x) (n : ℕ)
    (hab : a * (n : ℝ) = b) : (x ^ a) ^ n = x ^ b := by
  rw [← Real.rpow_mul_natCast hx a n, hab]

/-- **Young's inequality for the 3/4 power**: M ≤ H + B M^(3/4) gives M ≤ 2 H + (2 B)^4. -/
theorem young34 {M H B : ℝ} (hM : 0 ≤ M) (hH : 0 ≤ H) (hB : 0 ≤ B)
    (h : M ≤ H + B * M ^ (3 / 4 : ℝ)) : M ≤ 2 * H + (2 * B) ^ 4 := by
  by_cases hsmall : M ≤ 2 * H
  · have hp : (0 : ℝ) ≤ (2 * B) ^ 4 := by positivity
    linarith only [hsmall, hp]
  · have hlarge : 2 * H < M := lt_of_not_ge hsmall
    have hMpos : 0 < M := by linarith only [hH, hlarge]
    have hsplit : M ^ (1 / 4 : ℝ) * M ^ (3 / 4 : ℝ) = M := by
      rw [← Real.rpow_add hMpos (1 / 4) (3 / 4),
        show ((1 / 4 : ℝ) + 3 / 4) = 1 by norm_num, Real.rpow_one]
    have hprod : M ^ (1 / 4 : ℝ) * M ^ (3 / 4 : ℝ) <
        (2 * B) * M ^ (3 / 4 : ℝ) := by
      rw [hsplit, mul_assoc]
      linarith only [h, hlarge]
    have hroot : M ^ (1 / 4 : ℝ) < 2 * B :=
      lt_of_mul_lt_mul_right hprod (Real.rpow_nonneg hM _)
    have hfour : (M ^ (1 / 4 : ℝ)) ^ (4 : ℕ) = M := by
      calc
        _ = M ^ (1 : ℝ) := sewing_rpow_pow hM 4 (by norm_num)
        _ = M := Real.rpow_one M
    calc
      M = (M ^ (1 / 4 : ℝ)) ^ (4 : ℕ) := hfour.symm
      _ ≤ (2 * B) ^ 4 := pow_le_pow_left₀ (Real.rpow_nonneg hM _) hroot.le 4
      _ ≤ 2 * H + (2 * B) ^ 4 := by linarith only [hH]

private theorem hl_pos (r s : ℕ) : 0 < hl r s := by
  unfold hl
  positivity

private theorem hl_succ (r s : ℕ) : hl r (s + 1) = 2 * hl r s := by
  unfold hl
  rw [pow_succ, mul_comm ((2 : ℝ) ^ s) 2, mul_div_assoc]

/-- **The errors up the tree**: if every leaf error is at most H / 2^r and every dyadic error at most Mb h^(7/8), then
    a level-s error is at most H h + cTh Λ Mb^(3/4) h^(33/32), Λ = K (2 + K)^(1/16) (1 + Yb)^(1/16). -/
theorem level_bound (p : AddGroupSeminorm X) (F : ℕ → X → X) (r : ℕ) {K Yb H Mb : ℝ} (hK : 0 ≤ K) (hYb : 0 ≤ Yb)
    (hH : 0 ≤ H) (hMb : 0 ≤ Mb) (hF : DyadicHolder p F r K) (y : ℕ → X) (hY : ∀ j ≤ 2 ^ r, p (y j) ≤ Yb)
    (hleaf : ∀ l < 2 ^ r, p (err F y l 1) ≤ H / 2 ^ r)
    (hM : ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → p (err F y (k * 2 ^ s) (2 ^ s)) ≤ Mb * hl r s ^ (7 / 8 : ℝ)) :
    ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r →
      p (err F y (k * 2 ^ s) (2 ^ s)) ≤ H * hl r s
        + cTh * (K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ)) * Mb ^ (3 / 4 : ℝ) * hl r s ^ (33 / 32 : ℝ) := by
  let Λ : ℝ := K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Yb) ^ (1 / 16 : ℝ)
  let B : ℕ → ℝ := fun s =>
    H * hl r s + cTh * Λ * Mb ^ (3 / 4 : ℝ) * hl r s ^ (33 / 32 : ℝ)
  have hΛ : 0 ≤ Λ := by
    dsimp only [Λ]
    positivity
  have htwo : (2 : ℝ) < (2 : ℝ) ^ (33 / 32 : ℝ) := by
    simpa only [Real.rpow_one] using
      (Real.rpow_lt_rpow_of_exponent_lt (x := 2) (y := 1) (z := 33 / 32)
        (by norm_num) (by norm_num))
  have hden : 0 < (2 : ℝ) ^ (33 / 32 : ℝ) - 2 := sub_pos.mpr htwo
  have hc : 0 ≤ cTh := (one_div_pos.mpr hden).le
  have hcoef : 2 * cTh + 1 = cTh * (2 : ℝ) ^ (33 / 32 : ℝ) := by
    have hcancel : cTh * ((2 : ℝ) ^ (33 / 32 : ℝ) - 2) = 1 :=
      one_div_mul_cancel hden.ne'
    calc
      2 * cTh + 1 = 2 * cTh + cTh * ((2 : ℝ) ^ (33 / 32 : ℝ) - 2) := by
        rw [hcancel]
      _ = _ := by ring
  change ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r →
    p (err F y (k * 2 ^ s) (2 ^ s)) ≤ B s
  intro s
  induction s with
  | zero =>
      intro k hk
      simp only [pow_zero, mul_one] at hk ⊢
      have hs := hl_pos r 0
      calc
        p (err F y k 1) ≤ H / 2 ^ r := hleaf k (by omega)
        _ = H * hl r 0 := by simp only [hl, pow_zero, div_eq_mul_inv, one_mul]
        _ ≤ B 0 := by
          dsimp only [B]
          exact le_add_of_nonneg_right (by positivity)
  | succ s ih =>
      intro k hk
      have hright : ((2 * k + 1) + 1) * 2 ^ s ≤ 2 ^ r := by
        calc
          _ = (k + 1) * 2 ^ (s + 1) := by
            rw [pow_succ]
            ring
          _ ≤ _ := hk
      have hleft : (2 * k + 1) * 2 ^ s ≤ 2 ^ r :=
        (Nat.mul_le_mul_right (2 ^ s) (by omega : 2 * k + 1 ≤ (2 * k + 1) + 1)).trans hright
      have hs := hl_pos r s
      have hpow : p (err F y (2 * k * 2 ^ s) (2 ^ s)) ^ (3 / 4 : ℝ) ≤
          Mb ^ (3 / 4 : ℝ) * hl r s ^ (21 / 32 : ℝ) := by
        calc
          _ ≤ (Mb * hl r s ^ (7 / 8 : ℝ)) ^ (3 / 4 : ℝ) :=
            Real.rpow_le_rpow (apply_nonneg p _) (hM s (2 * k) hleft) (by norm_num)
          _ = _ := by
            rw [Real.mul_rpow hMb (Real.rpow_nonneg hs.le (7 / 8 : ℝ)),
              ← Real.rpow_mul hs.le (7 / 8 : ℝ) (3 / 4 : ℝ),
              show (7 / 8 : ℝ) * (3 / 4 : ℝ) = 21 / 32 by norm_num]
      have hcorrection : Λ * hl r s ^ (3 / 8 : ℝ) *
          p (err F y (2 * k * 2 ^ s) (2 ^ s)) ^ (3 / 4 : ℝ) ≤
          Λ * Mb ^ (3 / 4 : ℝ) * hl r s ^ (33 / 32 : ℝ) := by
        calc
          _ ≤ Λ * hl r s ^ (3 / 8 : ℝ) * (Mb ^ (3 / 4 : ℝ) * hl r s ^ (21 / 32 : ℝ)) :=
            mul_le_mul_of_nonneg_left hpow (mul_nonneg hΛ (Real.rpow_nonneg hs.le _))
          _ = Λ * Mb ^ (3 / 4 : ℝ) * (hl r s ^ (3 / 8 : ℝ) * hl r s ^ (21 / 32 : ℝ)) := by
            ring
          _ = _ := by
            rw [← Real.rpow_add hs (3 / 8 : ℝ) (21 / 32 : ℝ),
              show (3 / 8 : ℝ) + (21 / 32 : ℝ) = 33 / 32 by norm_num]
      calc
        p (err F y (k * 2 ^ (s + 1)) (2 ^ (s + 1)))
            ≤ p (err F y (2 * k * 2 ^ s) (2 ^ s)) + p (err F y ((2 * k + 1) * 2 ^ s) (2 ^ s))
              + Λ * hl r s ^ (3 / 8 : ℝ) * p (err F y (2 * k * 2 ^ s) (2 ^ s)) ^ (3 / 4 : ℝ) :=
          err_split p F r hK hYb hF y hY s k hk
        _ ≤ B s + B s + Λ * Mb ^ (3 / 4 : ℝ) * hl r s ^ (33 / 32 : ℝ) :=
          add_le_add (add_le_add (ih (2 * k) hleft) (ih (2 * k + 1) hright)) hcorrection
        _ = B (s + 1) := by
          dsimp only [B]
          rw [hl_succ r s, Real.mul_rpow (by norm_num : (0 : ℝ) ≤ 2) hs.le]
          calc
            _ = H * (2 * hl r s) + (2 * cTh + 1) * Λ * Mb ^ (3 / 4 : ℝ) * hl r s ^ (33 / 32 : ℝ) := by
              ring
            _ = _ := by rw [hcoef]; ring

private theorem sum_hl_rpow_le (r : ℕ) {a : ℝ} (ha : 0 < a) :
    (∑ i ∈ Finset.range (r + 1), hl r i ^ a) ≤ 1 / (1 - (2 : ℝ) ^ (-a)) := by
  let q : ℝ := (2 : ℝ) ^ (-a)
  have hq0 : 0 ≤ q := Real.rpow_nonneg (by norm_num) _
  have hq1 : q < 1 := by
    simpa only [Real.rpow_zero] using
      (Real.rpow_lt_rpow_of_exponent_lt (x := 2) (y := -a) (z := 0)
        (by norm_num) (by linarith only [ha]))
  have hterm (i : ℕ) (hi : i ≤ r) : hl r i ^ a = q ^ (r - i) := by
    have hpow : (2 : ℝ) ^ r = (2 : ℝ) ^ i * 2 ^ (r - i) := by
      calc
        (2 : ℝ) ^ r = (2 : ℝ) ^ (i + (r - i)) :=
          congrArg (fun n : ℕ => (2 : ℝ) ^ n) (by omega)
        _ = _ := pow_add (2 : ℝ) i (r - i)
    have hlen : hl r i = ((2 : ℝ)⁻¹) ^ (r - i) := by
      unfold hl
      rw [hpow, inv_pow]
      exact div_mul_cancel_left₀ (by positivity) _
    rw [hlen, ← Real.rpow_pow_comm (by norm_num : 0 ≤ (2 : ℝ)⁻¹) a (r - i),
      ← Real.rpow_neg_eq_inv_rpow (2 : ℝ) a]
  calc
    (∑ i ∈ Finset.range (r + 1), hl r i ^ a) =
        ∑ i ∈ Finset.range (r + 1), q ^ (r + 1 - 1 - i) := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      have hir := Finset.mem_range.mp hi
      rw [show r + 1 - 1 - i = r - i by omega]
      exact hterm i (by omega)
    _ = ∑ i ∈ Finset.range (r + 1), q ^ i :=
      Finset.sum_range_reflect (fun i : ℕ => q ^ i) (r + 1)
    _ ≤ 1 / (1 - q) := by
      apply (le_div_iff₀ (sub_pos.mpr hq1)).2
      rw [geom_sum_mul_neg q (r + 1)]
      exact sub_le_self _ (pow_nonneg hq0 _)

/-- **A prefix is at most one dyadic interval per length**: |y_j - y_0| ≤ cBe K (1 + Yb)^(1/16) + cGa Mb. -/
theorem prefix_bound (p : AddGroupSeminorm X) (F : ℕ → X → X) (r : ℕ) {K Yb Mb : ℝ} (hK : 0 ≤ K) (hYb : 0 ≤ Yb)
    (hMb : 0 ≤ Mb) (hF : DyadicHolder p F r K) (y : ℕ → X) (hY : ∀ j ≤ 2 ^ r, p (y j) ≤ Yb)
    (hM : ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → p (err F y (k * 2 ^ s) (2 ^ s)) ≤ Mb * hl r s ^ (7 / 8 : ℝ)) :
    ∀ j ≤ 2 ^ r, p (y j - y 0) ≤ cBe * K * (1 + Yb) ^ (1 / 16 : ℝ) + cGa * Mb := by
  let A : ℝ := (1 + Yb) ^ (1 / 16 : ℝ)
  let w : ℕ → ℝ := fun s =>
    K * hl r s ^ (3 / 8 : ℝ) * A + Mb * hl r s ^ (7 / 8 : ℝ)
  have hA : 0 ≤ A := by
    dsimp only [A]
    positivity
  have hw (s : ℕ) : 0 ≤ w s := by
    have hs := hl_pos r s
    dsimp only [w]
    positivity
  have hpiece (s k : ℕ) (hsk : (k + 1) * 2 ^ s ≤ 2 ^ r) :
      p (y (k * 2 ^ s + 2 ^ s) - y (k * 2 ^ s)) ≤ w s := by
    let a : ℕ := k * 2 ^ s
    let x : X := y a
    let z : X := flow F a (2 ^ s) x
    have hend : a + 2 ^ s ≤ 2 ^ r := by
      simpa only [a, add_mul, one_mul] using hsk
    have hx : p x ≤ Yb := hY a (le_trans (Nat.le_add_right _ _) hend)
    have hpx : 0 ≤ p x := apply_nonneg p x
    have hsize : (1 + p x) ^ (1 / 16 : ℝ) ≤ A :=
      Real.rpow_le_rpow (by positivity) (by linarith) (by norm_num)
    have hs := hl_pos r s
    have hdisp : p (z - x) ≤ K * hl r s ^ (3 / 8 : ℝ) * A :=
      (hF s k hsk x x).1.trans (mul_le_mul_of_nonneg_left hsize (by positivity))
    change p (y (a + 2 ^ s) - x) ≤ w s
    calc
      p (y (a + 2 ^ s) - x) = p ((z - x) + (y (a + 2 ^ s) - z)) := by
        rw [add_comm (z - x), sub_add_sub_cancel]
      _ ≤ p (z - x) + p (y (a + 2 ^ s) - z) := map_add_le_add p _ _
      _ ≤ w s := add_le_add hdisp (hM s k hsk)
  let Q : ℕ → Prop := fun s =>
    ∀ k : ℕ, k * 2 ^ s ≤ 2 ^ r →
      p (y (k * 2 ^ s) - y 0) ≤ ∑ i ∈ Finset.Ico s (r + 1), w i
  have htop : Q r := by
    intro k hk
    have hk' : k * 2 ^ r ≤ 1 * 2 ^ r := by simpa only [one_mul] using hk
    have hk1 : k ≤ 1 := Nat.le_of_mul_le_mul_right hk' (by positivity)
    rw [Nat.Ico_succ_singleton, Finset.sum_singleton]
    have hcases : k = 0 ∨ k = 1 := by omega
    rcases hcases with rfl | rfl
    · simpa only [zero_mul, sub_self, map_zero] using hw r
    · simpa only [one_mul, zero_mul, zero_add] using
        hpiece r 0 (le_of_eq (one_mul _))
  have hstep (s : ℕ) (hs : s < r) (ih : Q (s + 1)) : Q s := by
    intro k hk
    let m : ℕ := k / 2
    have hdecomp : k = 2 * m ∨ k = 2 * m + 1 := by
      have hrem := Nat.mod_lt k (by norm_num : 0 < (2 : ℕ))
      have hdiv := Nat.mod_add_div k 2
      dsimp only [m]
      omega
    have hstart : m * 2 ^ (s + 1) = 2 * m * 2 ^ s := by
      rw [pow_succ]
      ring
    have hmk : 2 * m ≤ k := by
      rcases hdecomp with he | ho <;> omega
    have hm : m * 2 ^ (s + 1) ≤ 2 ^ r :=
      hstart.trans_le ((Nat.mul_le_mul_right (2 ^ s) hmk).trans hk)
    have hprev := ih m hm
    rw [Finset.sum_eq_sum_Ico_succ_bot (show s < r + 1 by omega) w]
    rcases hdecomp with he | ho
    · have hend : k * 2 ^ s = m * 2 ^ (s + 1) := by
        rw [hstart]
        exact congrArg (fun n : ℕ => n * 2 ^ s) he
      rw [hend]
      exact hprev.trans (le_add_of_nonneg_left (hw s))
    · have hvalid : (2 * m + 1) * 2 ^ s ≤ 2 ^ r := by
        calc
          _ = k * 2 ^ s := congrArg (fun n : ℕ => n * 2 ^ s) ho.symm
          _ ≤ _ := hk
      have hend : k * 2 ^ s = 2 * m * 2 ^ s + 2 ^ s := by
        calc
          _ = (2 * m + 1) * 2 ^ s := congrArg (fun n : ℕ => n * 2 ^ s) ho
          _ = _ := by rw [add_mul, one_mul]
      calc
        p (y (k * 2 ^ s) - y 0) =
            p ((y (2 * m * 2 ^ s + 2 ^ s) - y (2 * m * 2 ^ s)) +
              (y (m * 2 ^ (s + 1)) - y 0)) := by
          rw [hend, hstart, sub_add_sub_cancel]
        _ ≤ p (y (2 * m * 2 ^ s + 2 ^ s) - y (2 * m * 2 ^ s)) +
            p (y (m * 2 ^ (s + 1)) - y 0) := map_add_le_add p _ _
        _ ≤ _ := add_le_add (hpiece s (2 * m) hvalid) hprev
  have hzero : Q 0 :=
    Nat.decreasingInduction (n := r) (motive := fun s _ => Q s) hstep htop (Nat.zero_le r)
  intro j hj
  have hprefix : p (y j - y 0) ≤ ∑ i ∈ Finset.range (r + 1), w i := by
    simpa only [pow_zero, mul_one, Nat.Ico_zero_eq_range] using
      hzero j (by simpa only [pow_zero, mul_one] using hj)
  have hBe : (∑ i ∈ Finset.range (r + 1), hl r i ^ (3 / 8 : ℝ)) ≤ cBe :=
    sum_hl_rpow_le r (a := 3 / 8) (by norm_num)
  have hGa : (∑ i ∈ Finset.range (r + 1), hl r i ^ (7 / 8 : ℝ)) ≤ cGa :=
    sum_hl_rpow_le r (a := 7 / 8) (by norm_num)
  calc
    p (y j - y 0) ≤ ∑ i ∈ Finset.range (r + 1), w i := hprefix
    _ = K * (∑ i ∈ Finset.range (r + 1), hl r i ^ (3 / 8 : ℝ)) * A
        + Mb * (∑ i ∈ Finset.range (r + 1), hl r i ^ (7 / 8 : ℝ)) := by
      simp only [w, Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    _ ≤ K * cBe * A + Mb * cGa :=
      add_le_add (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hBe hK) hA)
        (mul_le_mul_of_nonneg_left hGa hMb)
    _ = _ := by
      change K * cBe * A + Mb * cGa = cBe * K * A + cGa * Mb
      ring

private theorem sewing_constant_bounds :
    cBe ≤ 5 ∧ cGa ≤ 3 ∧ 0 ≤ cTh ∧ cTh ≤ 23 := by
  have h2 : (0 : ℝ) ≤ 2 := by norm_num
  have hBe8 : ((2 : ℝ) ^ (-(3 / 8) : ℝ)) ^ (8 : ℕ) = 1 / 8 := by
    calc
      _ = (2 : ℝ) ^ (-(3 : ℝ)) := sewing_rpow_pow h2 8 (by norm_num)
      _ = _ := by
        rw [Real.rpow_neg h2, Real.rpow_ofNat (2 : ℝ) 3]
        norm_num
  have hGa8 : ((2 : ℝ) ^ (-(7 / 8) : ℝ)) ^ (8 : ℕ) = 1 / 128 := by
    calc
      _ = (2 : ℝ) ^ (-(7 : ℝ)) := sewing_rpow_pow h2 8 (by norm_num)
      _ = _ := by
        rw [Real.rpow_neg h2, Real.rpow_ofNat (2 : ℝ) 7]
        norm_num
  have hBeRoot : (2 : ℝ) ^ (-(3 / 8) : ℝ) ≤ 4 / 5 := by
    refine le_of_pow_le_pow_left₀ (n := 8) (by norm_num) (by norm_num) ?_
    rw [hBe8]
    norm_num
  have hGaRoot : (2 : ℝ) ^ (-(7 / 8) : ℝ) ≤ 2 / 3 := by
    refine le_of_pow_le_pow_left₀ (n := 8) (by norm_num) (by norm_num) ?_
    rw [hGa8]
    norm_num
  have hRoot32 : ((2 : ℝ) ^ (1 / 32 : ℝ)) ^ (32 : ℕ) = 2 := by
    calc
      _ = (2 : ℝ) ^ (1 : ℝ) := sewing_rpow_pow h2 32 (by norm_num)
      _ = 2 := Real.rpow_one 2
  have hRoot : (47 / 46 : ℝ) ≤ (2 : ℝ) ^ (1 / 32 : ℝ) := by
    refine le_of_pow_le_pow_left₀ (n := 32) (by norm_num) (Real.rpow_nonneg h2 _) ?_
    rw [hRoot32]
    norm_num
  have hSplit : (2 : ℝ) ^ (33 / 32 : ℝ) = 2 * (2 : ℝ) ^ (1 / 32 : ℝ) := by
    rw [show (33 / 32 : ℝ) = 1 + 1 / 32 by norm_num,
      Real.rpow_add (by norm_num : (0 : ℝ) < 2) 1 (1 / 32), Real.rpow_one]
  have hBeDen : 0 < 1 - (2 : ℝ) ^ (-(3 / 8) : ℝ) := by
    linarith only [hBeRoot]
  have hGaDen : 0 < 1 - (2 : ℝ) ^ (-(7 / 8) : ℝ) := by
    linarith only [hGaRoot]
  have hThDen : 0 < 2 * (2 : ℝ) ^ (1 / 32 : ℝ) - 2 := by
    linarith only [hRoot]
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold cBe
    exact (div_le_iff₀ hBeDen).2 (by linarith only [hBeRoot])
  · unfold cGa
    exact (div_le_iff₀ hGaDen).2 (by linarith only [hGaRoot])
  · rw [cTh, hSplit]
    exact div_nonneg (by norm_num) hThDen.le
  · rw [cTh, hSplit]
    exact (div_le_iff₀ hThDen).2 (by linarith only [hRoot])

private theorem sewC_cube : (14000000 : ℝ) ^ 4 * 2 ≤ sewC ^ 3 := by
  unfold sewC
  norm_num

private theorem sewC_pos : 0 < sewC := by
  unfold sewC
  norm_num

/-- **The final absorption**: Y ≤ |y_0| + cBe K (1 + Y)^(1/16) + cGa (2 H + (2 cTh K (2 + K)^(1/16) (1 + Y)^(1/16))^4)
    gives Y ≤ sewC (1 + K + H + |y_0|)^6. -/
theorem final_poly {Y K H y0 : ℝ} (hY : 0 ≤ Y) (hK : 0 ≤ K) (hH : 0 ≤ H) (hy0 : 0 ≤ y0)
    (h : Y ≤ y0 + cBe * K * (1 + Y) ^ (1 / 16 : ℝ)
      + cGa * (2 * H + (2 * (cTh * (K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Y) ^ (1 / 16 : ℝ)))) ^ 4)) :
    Y ≤ sewC * (1 + K + H + y0) ^ 6 := by
  obtain ⟨hBe, hGa, hTh0, hTh⟩ := sewing_constant_bounds
  generalize hAdef : 1 + K + H + y0 = A
  let Z : ℝ := 1 + Y
  let t : ℝ := (2 + K) ^ (1 / 16 : ℝ)
  let s : ℝ := Z ^ (1 / 16 : ℝ)
  let P : ℝ := A ^ 4 * t ^ 4 * s ^ 4
  let E : ℝ := (2 * (cTh * (K * t * s))) ^ 4
  have hA : 1 ≤ A := by rw [← hAdef]; linarith only [hK, hH, hy0]
  have hA0 : 0 ≤ A := by linarith only [hA]
  have hZ : 1 ≤ Z := by dsimp only [Z]; linarith only [hY]
  have hZ0 : 0 ≤ Z := by linarith only [hZ]
  have hKA : K ≤ A := by rw [← hAdef]; linarith only [hH, hy0]
  have ht : 1 ≤ t :=
    Real.one_le_rpow (by linarith only [hK] : (1 : ℝ) ≤ 2 + K) (by norm_num)
  have hs : 1 ≤ s := Real.one_le_rpow hZ (by norm_num)
  have ht0 : 0 ≤ t := by linarith only [ht]
  have hs0 : 0 ≤ s := by linarith only [hs]
  have hAt : A ≤ A ^ 4 * t ^ 4 := by
    calc
      A ≤ A ^ 4 := le_self_pow₀ hA (by norm_num)
      _ ≤ A ^ 4 * t ^ 4 := by
        simpa only [mul_one] using
          mul_le_mul_of_nonneg_left (one_le_pow₀ (n := 4) ht) (pow_nonneg hA0 4)
  have hAP : A ≤ P := by
    refine hAt.trans ?_
    change A ^ 4 * t ^ 4 ≤ A ^ 4 * t ^ 4 * s ^ 4
    simpa only [mul_one] using
      mul_le_mul_of_nonneg_left (one_le_pow₀ (n := 4) hs)
        (show 0 ≤ A ^ 4 * t ^ 4 by positivity)
  have hBeTerm : cBe * K * s ≤ 5 * P := by
    calc
      cBe * K * s ≤ 5 * K * s :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hBe hK) hs0
      _ = 5 * (K * s) := mul_assoc _ _ _
      _ ≤ 5 * P :=
        mul_le_mul_of_nonneg_left
          (mul_le_mul (hKA.trans hAt) (le_self_pow₀ hs (by norm_num)) hs0 (by positivity))
          (by norm_num)
  have hTree : E ≤ (46 : ℝ) ^ 4 * P := by
    change (2 * (cTh * (K * t * s))) ^ 4 ≤ (46 : ℝ) ^ 4 * P
    calc
      _ ≤ (46 * (A * t * s)) ^ 4 := by
        refine pow_le_pow_left₀ (by positivity) ?_ 4
        calc
          2 * (cTh * (K * t * s)) ≤ 2 * (23 * (K * t * s)) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_right hTh (by positivity)) (by norm_num)
          _ = 46 * (K * t * s) := by
            rw [← mul_assoc (2 : ℝ) 23 (K * t * s)]
            norm_num
          _ ≤ 46 * (A * t * s) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hKA ht0) hs0)
              (by norm_num)
      _ = _ := by simp only [P, mul_pow]
  have hE0 : 0 ≤ E := by dsimp only [E]; positivity
  have hGaTerm : cGa * (2 * H + E) ≤ 3 * (2 * H + (46 : ℝ) ^ 4 * P) := by
    calc
      _ ≤ 3 * (2 * H + E) := mul_le_mul_of_nonneg_right hGa (by positivity)
      _ ≤ _ := mul_le_mul_of_nonneg_left (add_le_add le_rfl hTree) (by norm_num)
  have hLinear : 1 + y0 + 6 * H ≤ 6 * P := by
    have hLinearA : 1 + y0 + 6 * H ≤ 6 * A := by
      rw [← hAdef]
      linarith only [hK, hy0]
    exact hLinearA.trans (mul_le_mul_of_nonneg_left hAP (by norm_num))
  have hP0 : 0 ≤ P := by dsimp only [P]; positivity
  have hCoeff : (6 + 5 + 3 * (46 : ℝ) ^ 4) * P ≤ 14000000 * P :=
    mul_le_mul_of_nonneg_right (by norm_num) hP0
  have hBound : Z ≤ 14000000 * P := by
    change Y ≤ y0 + cBe * K * s + cGa * (2 * H + E) at h
    change 1 + Y ≤ 14000000 * P
    linarith only [h, hBeTerm, hGaTerm, hLinear, hCoeff]
  have hs16 : s ^ 16 = Z := by
    calc
      s ^ 16 = Z ^ (1 : ℝ) := sewing_rpow_pow hZ0 16 (by norm_num)
      _ = Z := Real.rpow_one Z
  have ht16 : t ^ 16 = 2 + K := by
    calc
      t ^ 16 = (2 + K) ^ (1 : ℝ) := sewing_rpow_pow (by positivity) 16 (by norm_num)
      _ = 2 + K := Real.rpow_one (2 + K)
  have hs4 : (s ^ 4) ^ 4 = Z := by
    rw [← pow_mul s 4 4]
    exact hs16
  have hs4pos : 0 < s ^ 4 := pow_pos (by linarith only [hs]) 4
  have hCancel : (s ^ 4) ^ 3 ≤ (14000000 : ℝ) * A ^ 4 * t ^ 4 := by
    refine le_of_mul_le_mul_right ?_ hs4pos
    calc
      (s ^ 4) ^ 3 * s ^ 4 = (s ^ 4) ^ 4 := (pow_succ (s ^ 4) 3).symm
      _ = Z := hs4
      _ ≤ (14000000 : ℝ) * P := hBound
      _ = _ := by simp only [P, mul_assoc]
  have hWidth : 2 + K ≤ 2 * A ^ 2 := by
    have hWidthA : 2 + K ≤ 2 * A := by
      rw [← hAdef]
      linarith only [hK, hH, hy0]
    have hA2 : A ≤ A ^ 2 := le_self_pow₀ hA (by norm_num)
    linarith only [hWidthA, hA2]
  have hCube : Z ^ 3 ≤ (sewC * A ^ 6) ^ 3 := by
    calc
      Z ^ 3 = ((s ^ 4) ^ 3) ^ 4 := by
        rw [← hs4, ← pow_mul (s ^ 4) 4 3, ← pow_mul (s ^ 4) 3 4]
      _ ≤ ((14000000 : ℝ) * A ^ 4 * t ^ 4) ^ 4 :=
        pow_le_pow_left₀ (by positivity) hCancel 4
      _ = (14000000 : ℝ) ^ 4 * A ^ 16 * (2 + K) := by
        rw [mul_pow, mul_pow, ← pow_mul A 4 4, ← pow_mul t 4 4]
        change (14000000 : ℝ) ^ 4 * A ^ 16 * t ^ 16 = _
        rw [ht16]
      _ ≤ ((14000000 : ℝ) ^ 4 * 2) * A ^ 18 := by
        calc
          _ ≤ (14000000 : ℝ) ^ 4 * A ^ 16 * (2 * A ^ 2) :=
            mul_le_mul_of_nonneg_left hWidth (by positivity)
          _ = _ := by
            generalize (14000000 : ℝ) ^ 4 = c
            ring
      _ ≤ sewC ^ 3 * A ^ 18 :=
        mul_le_mul_of_nonneg_right sewC_cube (pow_nonneg hA0 18)
      _ = (sewC * A ^ 6) ^ 3 := by rw [mul_pow, ← pow_mul A 6 3]
  change Y ≤ sewC * A ^ 6
  calc
    Y ≤ Z := by dsimp only [Z]; linarith only [hY]
    _ ≤ sewC * A ^ 6 :=
      le_of_pow_le_pow_left₀ (n := 3) (by norm_num) (mul_nonneg sewC_pos.le (pow_nonneg hA0 6)) hCube

/-- **P137 (5), the dyadic sewing estimate**: a path of the maps F with forcings |e_l| ≤ H / 2^r stays at most
    sewC (1 + K + H + |y_0|)^6 on the whole grid when (7) holds with constant K. -/
theorem sewing (p : AddGroupSeminorm X) (F : ℕ → X → X) (r : ℕ) {K H : ℝ} (hK : 0 ≤ K) (hH : 0 ≤ H)
    (hF : DyadicHolder p F r K) (y e : ℕ → X) (hy : ∀ l < 2 ^ r, y (l + 1) = F l (y l) + e l)
    (he : ∀ l < 2 ^ r, p (e l) ≤ H / 2 ^ r) :
    ∀ j ≤ 2 ^ r, p (y j) ≤ sewC * (1 + K + H + p (y 0)) ^ 6 := by
  obtain ⟨-, -, hTh0, -⟩ := sewing_constant_bounds
  have hBe0 : 0 ≤ cBe := by
    unfold cBe
    have : (2 : ℝ) ^ (-(3 / 8) : ℝ) < 1 := Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by norm_num)
    exact div_nonneg zero_le_one (by linarith)
  have hGa0 : 0 ≤ cGa := by
    unfold cGa
    have : (2 : ℝ) ^ (-(7 / 8) : ℝ) < 1 := Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by norm_num)
    exact div_nonneg zero_le_one (by linarith)
  -- the path's maximum over the grid
  have hne : (Finset.range (2 ^ r + 1)).Nonempty := ⟨0, Finset.mem_range.2 (Nat.succ_pos _)⟩
  set Y : ℝ := (Finset.range (2 ^ r + 1)).sup' hne (fun j => p (y j)) with hYdef
  have hY : ∀ j ≤ 2 ^ r, p (y j) ≤ Y := fun j hj =>
    Finset.le_sup' (fun j => p (y j)) (Finset.mem_range.2 (Nat.lt_succ_of_le hj))
  have hY0 : 0 ≤ Y := (apply_nonneg p (y 0)).trans (hY 0 (Nat.zero_le _))
  -- the maximum of the dyadic errors over h^(7/8)
  set I : Finset (Σ _ : ℕ, ℕ) := (Finset.range (r + 1)).sigma fun s => Finset.range (2 ^ (r - s)) with hIdef
  have hmemI : ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → (⟨s, k⟩ : Σ _ : ℕ, ℕ) ∈ I := by
    intro s k hsk
    have hs : s ≤ r := by
      have h1 : 2 ^ s ≤ 2 ^ r := le_trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos k)) hsk
      exact (Nat.pow_le_pow_iff_right (by norm_num : 1 < (2 : ℕ))).1 h1
    have hk : k < 2 ^ (r - s) := by
      have hsplit : 2 ^ r = 2 ^ (r - s) * 2 ^ s := by rw [← pow_add, Nat.sub_add_cancel hs]
      rw [hsplit] at hsk
      have := Nat.le_of_mul_le_mul_right hsk (pow_pos (by norm_num) s)
      omega
    simp only [hIdef, Finset.mem_sigma, Finset.mem_range]
    exact ⟨Nat.lt_succ_of_le hs, hk⟩
  have hvalid : ∀ q ∈ I, (q.2 + 1) * 2 ^ q.1 ≤ 2 ^ r := by
    rintro ⟨s, k⟩ hq
    simp only [hIdef, Finset.mem_sigma, Finset.mem_range] at hq
    obtain ⟨hs, hk⟩ := hq
    have hsplit : 2 ^ r = 2 ^ (r - s) * 2 ^ s := by rw [← pow_add, Nat.sub_add_cancel (Nat.le_of_lt_succ hs)]
    rw [hsplit]
    exact Nat.mul_le_mul_right _ hk
  have hI : I.Nonempty := ⟨⟨0, 0⟩, hmemI 0 0 (by simpa using Nat.one_le_two_pow)⟩
  set g : (Σ _ : ℕ, ℕ) → ℝ := fun q => p (err F y (q.2 * 2 ^ q.1) (2 ^ q.1)) / hl r q.1 ^ (7 / 8 : ℝ) with hgdef
  set M : ℝ := I.sup' hI g with hMdef
  have hpos : ∀ s, 0 < hl r s ^ (7 / 8 : ℝ) := fun s => Real.rpow_pos_of_pos (hl_pos r s) _
  have hM : ∀ s k : ℕ, (k + 1) * 2 ^ s ≤ 2 ^ r → p (err F y (k * 2 ^ s) (2 ^ s)) ≤ M * hl r s ^ (7 / 8 : ℝ) := by
    intro s k hsk
    have h := Finset.le_sup' g (hmemI s k hsk)
    rwa [hgdef, div_le_iff₀ (hpos s)] at h
  have hM0 : 0 ≤ M :=
    (div_nonneg (apply_nonneg p _) (hpos 0).le).trans (Finset.le_sup' g (hmemI 0 0 (by simpa using Nat.one_le_two_pow)))
  have hleaf : ∀ l < 2 ^ r, p (err F y l 1) ≤ H / 2 ^ r := by
    intro l hlt
    have hleaf1 : err F y l 1 = e l := by
      show y (l + 1) - F (l + 0) (y l) = e l
      rw [hy l hlt]
      exact add_sub_cancel_left _ _
    rw [hleaf1]
    exact he l hlt
  -- every dyadic error is at most (H + cTh Λ M^(3/4)) h^(7/8)
  set Λ : ℝ := K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Y) ^ (1 / 16 : ℝ) with hΛdef
  have hΛ0 : 0 ≤ Λ := by positivity
  have hlev := level_bound p F r hK hY0 hH hM0 hF y hY hleaf hM
  have hMle : M ≤ H + cTh * Λ * M ^ (3 / 4 : ℝ) := by
    refine Finset.sup'_le hI g fun q hq => ?_
    have hq' := hvalid q hq
    have hh0 : 0 < hl r q.1 := hl_pos r q.1
    have hh1 : hl r q.1 ≤ 1 := by
      have h1 : 2 ^ q.1 ≤ 2 ^ r := le_trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) hq'
      unfold hl
      rw [div_le_one₀ (by positivity)]
      exact_mod_cast h1
    have e1 : hl r q.1 ≤ hl r q.1 ^ (7 / 8 : ℝ) := by
      calc hl r q.1 = hl r q.1 ^ (1 : ℝ) := (Real.rpow_one _).symm
        _ ≤ _ := Real.rpow_le_rpow_of_exponent_ge hh0 hh1 (by norm_num)
    have e2 : hl r q.1 ^ (33 / 32 : ℝ) ≤ hl r q.1 ^ (7 / 8 : ℝ) :=
      Real.rpow_le_rpow_of_exponent_ge hh0 hh1 (by norm_num)
    have hc : 0 ≤ cTh * Λ * M ^ (3 / 4 : ℝ) := by positivity
    rw [hgdef, div_le_iff₀ (hpos q.1)]
    calc p (err F y (q.2 * 2 ^ q.1) (2 ^ q.1))
        ≤ H * hl r q.1 + cTh * Λ * M ^ (3 / 4 : ℝ) * hl r q.1 ^ (33 / 32 : ℝ) := hlev q.1 q.2 hq'
      _ ≤ H * hl r q.1 ^ (7 / 8 : ℝ) + cTh * Λ * M ^ (3 / 4 : ℝ) * hl r q.1 ^ (7 / 8 : ℝ) :=
          add_le_add (mul_le_mul_of_nonneg_left e1 hH) (mul_le_mul_of_nonneg_left e2 hc)
      _ = _ := by ring
  have hMy := young34 hM0 hH (by positivity) hMle
  -- the prefixes, then the absorption
  have hpre := prefix_bound p F r hK hY0 hM0 hF y hY hM
  have hYle : Y ≤ p (y 0) + cBe * K * (1 + Y) ^ (1 / 16 : ℝ)
      + cGa * (2 * H + (2 * (cTh * (K * (2 + K) ^ (1 / 16 : ℝ) * (1 + Y) ^ (1 / 16 : ℝ)))) ^ 4) := by
    refine Finset.sup'_le hne _ fun j hj => ?_
    have hj' : j ≤ 2 ^ r := Nat.le_of_lt_succ (Finset.mem_range.1 hj)
    have h1 : p (y j) ≤ p (y j - y 0) + p (y 0) := by
      calc p (y j) = p (y j - y 0 + y 0) := by rw [sub_add_cancel]
        _ ≤ _ := map_add_le_add p _ _
    have h2 := mul_le_mul_of_nonneg_left hMy hGa0
    have h3 := hpre j hj'
    rw [hΛdef] at h2
    linarith
  intro j hj
  exact (hY j hj).trans (final_poly hY0 hK hH (apply_nonneg p (y 0)) hYle)

end TensorEngine.Rules.TrainedDeep.Sewing
