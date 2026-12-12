import TensorEngine.Proofs.RankFree.ThresholdReplay

open MeasureTheory Filter Topology
open scoped ENNReal Classical

noncomputable section
namespace TensorEngine.Programs.RankFree
open StableDeg (mom)

/-- Subtracting the baseline sign gate makes each innovation's gain nonnegative. -/
private lemma threshold_gain_nonneg {m π z a : ℝ} (hm : 0 ≤ m) (hπ : 0 < π) :
    0 ≤ a * ((if 0 < m*z + π*a + z^7 then (1 : ℝ) else 0) -
      (if 0 < z then (1 : ℝ) else 0)) := by
  by_cases hz : 0 < z
  · have hshift : 0 ≤ m*z + z^7 := by positivity
    by_cases H : 0 < m*z + π*a + z^7
    · simp [hz, H]
    · have hPa : π*a ≤ 0 := by linarith only [le_of_not_gt H, hshift]
      have ha : a ≤ 0 := nonpos_of_mul_nonpos_right hPa hπ
      simp [hz, H, ha]
  · have hz₀ := le_of_not_gt hz
    have hshift : m*z + z^7 ≤ 0 := add_nonpos (mul_nonpos_of_nonneg_of_nonpos hm hz₀)
      ((show Odd (7 : ℕ) by decide).pow_nonpos_iff.mpr hz₀)
    by_cases H : 0 < m*z + π*a + z^7
    · have hPa : 0 < π*a := by linarith only [H, hshift]
      have ha : 0 < a := (mul_pos_iff_of_pos_left hπ).mp hPa
      simp [hz, H, ha.le]
    · simp [hz, H]

/-- Every hit in the small-positive / negative-innovation rectangle gives a unit gain. -/
private lemma threshold_gain_lower {m π r : ℝ} (hm : 0 ≤ m) (hπ : 0 < π)
    (hsmall : m*r + r^7 ≤ π) (z a : ℝ) :
    (if 0 < z ∧ z ≤ r ∧ a ≤ -1 then (1 : ℝ) else 0) ≤
      a * ((if 0 < m*z + π*a + z^7 then (1 : ℝ) else 0) -
        (if 0 < z then (1 : ℝ) else 0)) := by
  by_cases h : 0 < z ∧ z ≤ r ∧ a ≤ -1
  · obtain ⟨hz, hz', ha⟩ := h
    have h1 := mul_le_mul_of_nonneg_left hz' hm
    have h2 := pow_le_pow_left₀ hz.le hz' 7
    have h3 := mul_le_mul_of_nonneg_left ha hπ.le
    have hv : ¬ 0 < m*z+π*a+z^7 := by linarith only [h1, h2, h3, hsmall]
    rw [if_pos ⟨hz, hz', ha⟩, if_neg hv, if_pos hz, zero_sub, mul_neg, mul_one]
    linarith only [ha]
  · rw [if_neg h]
    exact threshold_gain_nonneg hm hπ

private lemma threshold_pairing_lower {n : ℕ} {m π r : ℝ} (hm : 0 ≤ m) (hπ : 0 < π)
    (hsmall : m*r + r ^ 7 ≤ π) (z a : Row n) :
    ip a (fun i => if 0 < z i then (1 : ℝ) else 0)
      + avg (fun i => if 0 < z i ∧ z i ≤ r ∧ a i ≤ -1 then (1 : ℝ) else 0) ≤
    ip a (fun i => if 0 < m*z i + π*a i + z i ^ 7 then 1 else 0) := by
  let Y : Row n := fun i => if 0 < m*z i + π*a i + z i ^ 7 then 1 else 0
  let Q : Row n := fun i => if 0 < z i then 1 else 0
  have h := avg_le_avg (fun i => threshold_gain_lower hm hπ hsmall (z i) (a i))
  change _ ≤ avg (fun i => a i * (Y i - Q i)) at h
  change _ ≤ ip a (Y - Q) at h
  rw [show ip a (Y - Q) = ip a Y - ip a Q from (ip_sub_right a Y Q).symm] at h
  exact (le_sub_iff_add_le').mp h

private lemma threshold_avg_abs {n : ℕ} (x : Row n) : |avg x| ≤ avg (fun i => |x i|) := by
  unfold avg
  rw [abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg _)

private lemma threshold_avg_const {n : ℕ} (hn : n ≠ 0) (c : ℝ) :
    avg (fun _ : Fin n => c) = c := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  simp [avg, nsmul_eq_mul, hn']

private lemma threshold_proj_le {n : ℕ} (hn : n ≠ 0) (w ξ : Row n) (hw : ∀ i, 0 ≤ w i)
    {π T : ℝ} (hπ : 0 < π) (hT : 0 ≤ T) (hξ : ∀ i, |ξ i| ≤ T) :
    |ip (fun i => (w i - avg w) / π) ξ| ≤ T * (2 * avg w / π) := by
  let m := avg w
  have hm : 0 ≤ m := avg_nonneg hw
  change |avg (fun i => ((w i - m) / π) * ξ i)| ≤ _
  refine (threshold_avg_abs _).trans ?_
  calc
    _ ≤ avg (fun i => (T / π) * (w i + m)) := by
      apply avg_le_avg
      intro i
      rw [abs_mul, abs_div, abs_of_pos hπ]
      have ha : |w i - m| ≤ w i + m := by
        simpa only [abs_of_nonneg (hw i), abs_of_nonneg hm] using abs_sub (w i) m
      calc
        _ ≤ ((w i + m) / π) * T :=
          mul_le_mul (div_le_div_of_nonneg_right ha hπ.le) (hξ i) (abs_nonneg _)
            (div_nonneg (add_nonneg (hw i) hm) hπ.le)
        _ = _ := by ring
    _ = _ := by
      rw [avg_mul_const, avg_add, threshold_avg_const hn]
      change (T / π) * (m + m) = T * (2 * m / π)
      ring

private lemma threshold_plateau_output {n : ℕ} (hn : n ≠ 0) (w ξ : Row n)
    (hw : ∀ i, 0 ≤ w i) {π T c β b d l : ℝ}
    (hπ : 0 < π) (hT : 0 ≤ T) (hξ : ∀ i, |ξ i| ≤ T) (hβ : 0 ≤ β)
    (hc : 0 ≤ d) (hgap : d ≤ c - β * (T * (2 * avg w / π)))
    (hl : 0 ≤ l) (i : Fin n) (hi : l ≤ w i - avg w) :
    let q : Row n := fun i => (w i - avg w) / π
    d * (l / π) - (|b| + β * (2 * T)) ≤
      |b + (c - β * ip q ξ) * q i + β * (ξ i - avg ξ)| := by
  dsimp only
  let q : Row n := fun i => (w i - avg w) / π
  have hproj := threshold_proj_le hn w ξ hw hπ hT hξ
  have hd : d ≤ c - β * ip q ξ := by
    have hle := mul_le_mul_of_nonneg_left ((le_abs_self _).trans hproj) hβ
    linarith only [hgap, hle]
  have hqi : l / π ≤ q i := div_le_div_of_nonneg_right hi hπ.le
  have hprod : d * (l / π) ≤ (c - β * ip q ξ) * q i :=
    mul_le_mul hd hqi (div_nonneg hl hπ.le) (hc.trans hd)
  have hξavg : |avg ξ| ≤ T :=
    (threshold_avg_abs _).trans ((avg_le_avg hξ).trans_eq (threshold_avg_const hn T))
  have hz : |ξ i - avg ξ| ≤ 2 * T := (abs_sub _ _).trans (by linarith [hξ i, hξavg])
  have he : |β * (ξ i - avg ξ)| ≤ β * (2 * T) := by
    rw [abs_mul, abs_of_nonneg hβ]
    exact mul_le_mul_of_nonneg_left hz hβ
  have he' := (neg_le_neg he).trans (neg_abs_le _)
  have hi' := le_abs_self (b + (c - β * ip q ξ) * q i + β * (ξ i - avg ξ))
  linarith only [hprod, neg_abs_le b, he', hi']

def thresholdFraction {n : ℕ} (S : Set (Fin n)) : ℝ :=
  avg (fun i => if i ∈ S then 1 else 0)

private lemma centered_ip_eq {n : ℕ} (hn : n ≠ 0) (w : Row n) :
    ip (fun i => w i - avg w) (fun i => w i - avg w) =
      avg (fun i => (w i)^2) - (avg w)^2 := by
  let m := avg w
  change avg (fun i => (w i - m) * (w i - m)) = _
  have he (i : Fin n) : (w i - m) * (w i - m) = w i ^ 2 + ((-2*m) * w i + m^2) := by ring
  simp_rw [he, avg_add, avg_mul_const, threshold_avg_const hn]
  change avg (fun i => w i ^ 2) + ((-2*m) * m + m ^ 2) =
    avg (fun i => w i ^ 2) - m ^ 2
  ring

private lemma threshold_window {n : ℕ} (hn : n ≠ 0) (z : Row n) {a s : ℝ}
    (hs : 0 < s) (hs₁ : s ≤ 1/4) (ha₀ : s^1001 ≤ a) (ha₁ : a ≤ s^999)
    (hlo : s^1002 ≤ thresholdFraction {i | |z i| < s^1001/2})
    (hhi : thresholdFraction {i | |z i| < s^999} ≤ s^998) :
    let w := thresholdRamp a z
    let m := avg w
    let π := √(ip (fun i => w i - m) (fun i => w i - m))
    m ≤ s^1997 ∧ s^1503 ≤ π ∧ π ≤ s^1498 ∧
      ∀ i, |z i| < s^1001/2 → s^1001/4 ≤ w i - m := by
  dsimp only
  let w := thresholdRamp a z
  let m := avg w
  let π := √(ip (fun i => w i - m) (fun i => w i - m))
  let S : Set (Fin n) := {i | |z i| < s^999}
  let R : Set (Fin n) := {i | |z i| < s^1001/2}
  have hsle : s ≤ 1 := by linarith
  have hp {a b : ℕ} (h : a ≤ b) : s^b ≤ s^a := pow_le_pow_of_le_one hs.le hsle h
  have hpos (k : ℕ) : 0 < s^k := pow_pos hs _
  have hw (i : Fin n) : 0 ≤ w i := le_max_right _ _
  have hwle (i : Fin n) : w i ≤ s^999 * (if i ∈ S then 1 else 0) := by
    by_cases h : i ∈ S
    · rw [if_pos h, mul_one]
      exact max_le (by linarith [abs_nonneg (z i)]) (hpos _).le
    · rw [if_neg h, mul_zero]
      apply max_le _ le_rfl
      exact sub_nonpos.mpr (ha₁.trans (not_lt.mp h))
  have hm : 0 ≤ m := avg_nonneg hw
  have hm' : m ≤ s^1997 := by
    have h := avg_le_avg hwle
    rw [avg_mul_const] at h
    exact h.trans ((mul_le_mul_of_nonneg_left hhi (hpos _).le).trans_eq (by rw [← pow_add]))
  have hplateau (i : Fin n) (hi : i ∈ R) : s^1001/2 ≤ w i := by
    calc
      _ ≤ a - |z i| := by linarith only [ha₀, show |z i| < s^1001/2 from hi]
      _ ≤ _ := le_max_left _ _
  have hsmall (k : ℕ) (hk : 2 ≤ k) : s^k ≤ 1/16 :=
    (hp hk).trans ((pow_le_pow_left₀ hs.le hs₁ 2).trans_eq (by norm_num))
  have hπ : π^2 = avg (fun i => (w i)^2) - m^2 := by
    unfold π
    rw [Real.sq_sqrt (ip_self_nonneg _), centered_ip_eq hn]
  have hUp : avg (fun i => (w i)^2) ≤ s^2996 := by
    have h := avg_le_avg (fun i => pow_le_pow_left₀ (hw i) (hwle i) 2)
    have he (i : Fin n) : (s^999 * (if i ∈ S then (1 : ℝ) else 0))^2 =
        s^1998 * (if i ∈ S then 1 else 0) := by
      by_cases hi : i ∈ S <;> simp [hi, ← pow_mul, show 999 * 2 = 1998 by decide]
    simp only [he, avg_mul_const] at h
    exact h.trans ((mul_le_mul_of_nonneg_left hhi (hpos _).le).trans_eq (by rw [← pow_add]))
  have hLow : s^3004/4 ≤ avg (fun i => (w i)^2) := by
    have he (i : Fin n) : (s^2002/4) * (if i ∈ R then 1 else 0) ≤ (w i)^2 := by
      by_cases hi : i ∈ R
      · rw [if_pos hi, mul_one, show s^2002/4 = (s^1001/2)^2 by
          rw [show 2002 = 1001*2 by decide, pow_mul, div_pow]; norm_num]
        exact pow_le_pow_left₀ (by positivity) (hplateau i hi) 2
      · simp [hi, sq_nonneg]
    have h := avg_le_avg he
    rw [avg_mul_const] at h
    calc
      _ = (s^2002/4) * s^1002 := by rw [div_mul_eq_mul_div, ← pow_add]
      _ ≤ _ := (mul_le_mul_of_nonneg_left hlo (by positivity)).trans h
  have hs3994 : s^3994 ≤ s^3004 / 16 := by
    rw [show 3994 = 3004 + 990 by decide, pow_add, ← mul_one_div]
    exact mul_le_mul_of_nonneg_left (hsmall _ (by decide)) (hpos _).le
  have hs3006 : s^3006 ≤ s^3004 / 16 := by
    rw [show 3006 = 3004 + 2 by decide, pow_add, ← mul_one_div]
    exact mul_le_mul_of_nonneg_left (hsmall _ (by decide)) (hpos _).le
  have hmSq : m^2 ≤ s^3994 := (pow_le_pow_left₀ hm hm' 2).trans_eq (by rw [← pow_mul])
  have hπlow : s^1503 ≤ π := by
    apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (Real.sqrt_nonneg _)
    rw [hπ, ← pow_mul]
    change s^3006 ≤ avg (fun i => (w i)^2) - m^2
    linarith only [hLow, hmSq, hs3994, hs3006, (hpos 3004).le]
  have hπup : π ≤ s^1498 := by
    apply le_of_pow_le_pow_left₀ (by decide : (2 : ℕ) ≠ 0) (hpos _).le
    rw [hπ, ← pow_mul]
    exact (sub_le_self _ (sq_nonneg _)).trans hUp
  refine ⟨hm', hπlow, hπup, fun i hi => ?_⟩
  have hh : s^1997 ≤ s^1001 / 16 := by
    rw [show 1997 = 1001 + 996 by decide, pow_add, ← mul_one_div]
    exact mul_le_mul_of_nonneg_left (hsmall _ (by decide)) (hpos _).le
  linarith only [hplateau i hi, hm', hh, (hpos 1001).le]

lemma threshold_seed_bound {n : ℕ} (hn : n ≠ 0) {a s : ℝ}
    (hs : 0 < s) (hs₁ : s ≤ 1/4) (ha₀ : s^1001 ≤ a) (ha₁ : a ≤ s^999)
    (E : Fin n → Row 3)
    (hlo : s^1002 ≤ thresholdFraction {i | |E i 0| < s^1001/2})
    (hhi : thresholdFraction {i | |E i 0| < s^999} ≤ s^998)
    (hrect : s^217 ≤ thresholdFraction {i | 0 < E i 0 ∧ E i 0 ≤ s^216 ∧ E i 1 ≤ -1})
    (hbase : -(s^300) ≤ ip (fun i => E i 1) (fun i => if 0 < E i 0 then 1 else 0))
    (hz : ∀ i, |E i 0| ≤ s⁻¹) (hξ : ∀ i, |E i 2| ≤ s⁻¹) :
    (s^100)⁻¹ < mom 4 (GenX.colOf (GenX.resGen thresholdTailMat thresholdTailTr
      (fixedThresholdInput a) 3 E) 2) := by
  let z : Row n := fun i => E i 0
  let e : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w := thresholdRamp a z
  let m := avg w
  let π := √(ip (fun i => w i - m) (fun i => w i - m))
  let q : Row n := fun i => (w i - m) / π
  let Y : Row n := fun i => thresholdBit m π (z i) (e i)
  let β := √(ip Y Y)
  let out := GenX.colOf (GenX.resGen thresholdTailMat thresholdTailTr (fixedThresholdInput a) 3 E) 2
  have hsle : s ≤ 1 := by linarith
  have hpos (k : ℕ) : 0 < s^k := pow_pos hs k
  have hp {a b : ℕ} (h : a ≤ b) : s^b ≤ s^a := pow_le_pow_of_le_one hs.le hsle h
  have hquarter {k : ℕ} (hk : 1 ≤ k) : s^k ≤ 1/4 :=
    (hp hk).trans (by simpa only [pow_one] using hs₁)
  obtain ⟨hm, hπ₀, hπ₁, hplateau⟩ := threshold_window hn z hs hs₁ ha₀ ha₁ hlo hhi
  change m ≤ _ at hm
  change s^1503 ≤ π at hπ₀
  change π ≤ s^1498 at hπ₁
  have hπ : 0 < π := (hpos _).trans_le hπ₀
  have hw (i : Fin n) : 0 ≤ w i := le_max_right _ _
  have hm₀ : 0 ≤ m := avg_nonneg hw
  have hsmall : m * s^216 + (s^216)^7 ≤ π := by
    have ha := mul_le_mul_of_nonneg_right hm (hpos 216).le
    rw [← pow_add] at ha
    change m * s^216 ≤ s^2213 at ha
    rw [← pow_mul]
    change m * s^216 + s^1512 ≤ π
    have hh (k : ℕ) (hk : 1504 ≤ k) : s^k ≤ s^1503 / 4 := by
      refine (hp hk).trans ?_
      rw [show 1504 = 1503 + 1 by decide, pow_succ, ← mul_one_div]
      exact mul_le_mul_of_nonneg_left hs₁ (hpos _).le
    calc
      _ ≤ s^1503 / 4 + s^1503 / 4 :=
        add_le_add (ha.trans (hh 2213 (by decide))) (hh 1512 (by decide))
      _ ≤ s^1503 := by linarith only [hpos 1503]
      _ ≤ π := hπ₀
  have hc : s^217 - s^300 ≤ ip e Y := by
    have h := threshold_pairing_lower hm₀ hπ hsmall z e
    let S : Set (Fin n) := {i | 0 < z i ∧ z i ≤ s^216 ∧ e i ≤ -1}
    have he : thresholdFraction S =
        avg (fun i => if 0 < z i ∧ z i ≤ s^216 ∧ e i ≤ -1 then 1 else 0) := by
      unfold thresholdFraction
      congr 1
      funext i
      by_cases hi : i ∈ S
      · rw [if_pos hi, if_pos (show 0 < z i ∧ z i ≤ s^216 ∧ e i ≤ -1 from hi)]
      · rw [if_neg hi, if_neg (show ¬ (0 < z i ∧ z i ≤ s^216 ∧ e i ≤ -1) from hi)]
    rw [← he] at h
    change ip e (fun i => if 0 < z i then 1 else 0) + thresholdFraction S ≤ ip e Y at h
    change -(s^300) ≤ ip e (fun i => if 0 < z i then 1 else 0) at hbase
    change s^217 ≤ thresholdFraction S at hrect
    linarith only [h, hrect, hbase]
  have hY₀ (i : Fin n) : 0 ≤ Y i := by dsimp [Y, thresholdBit]; split_ifs <;> norm_num
  have hY₁ (i : Fin n) : Y i ≤ 1 := by dsimp [Y, thresholdBit]; split_ifs <;> norm_num
  have hβ₀ : 0 < β := by
    apply Real.sqrt_pos.2
    by_contra! h
    have hzY : Y = 0 := by
      have hip : ip Y Y = 0 := le_antisymm h (ip_self_nonneg Y)
      exact eq_zero_of_ip_self Y hip
    rw [hzY, ip_zero_right] at hc
    have hsmall : s^300 ≤ s^217 / 4 := by
      rw [show 300 = 217 + 83 by decide, pow_add, ← mul_one_div]
      exact mul_le_mul_of_nonneg_left (hquarter (k := 83) (by decide)) (hpos _).le
    linarith only [hc, hsmall, hpos 217]
  have hβ₁ : β ≤ 1 := by
    apply Real.sqrt_le_iff.2
    refine ⟨zero_le_one, ?_⟩
    have h := avg_le_avg (fun i => mul_le_mul (hY₁ i) (hY₁ i) (hY₀ i) zero_le_one)
    rw [threshold_avg_const hn] at h
    exact h.trans_eq (by norm_num)
  have hproj : β * (s⁻¹ * (2 * m / π)) ≤ 2 * s^493 := by
    have h₀ : 0 ≤ s⁻¹ * (2*m/π) := by positivity
    refine (mul_le_of_le_one_left h₀ hβ₁).trans ?_
    have h₁ : 2 * m / π ≤ 2 * s^494 := by
      apply (div_le_iff₀ hπ).2
      calc
        _ ≤ 2*s^1997 := mul_le_mul_of_nonneg_left hm (by norm_num)
        _ = (2*s^494) * s^1503 := by rw [mul_assoc, ← pow_add]
        _ ≤ _ := mul_le_mul_of_nonneg_left hπ₀ (by positivity)
    refine (mul_le_mul_of_nonneg_left h₁ (inv_nonneg.mpr hs.le)).trans_eq ?_
    rw [show 494 = 493+1 by decide, pow_succ]
    field_simp [hs.ne'] <;> ring
  have hgap : s^218 ≤ ip e Y - β * (s⁻¹ * (2*m/π)) := by
    have hn (k : ℕ) (hk : 218 ≤ k) : s^k ≤ s^217 / 4 := by
      refine (hp hk).trans ?_
      rw [show 218 = 217 + 1 by decide, pow_succ, ← mul_one_div]
      exact mul_le_mul_of_nonneg_left hs₁ (hpos _).le
    have hp' : 2 * s^493 ≤ s^217 / 4 := by
      rw [show 493 = 217 + 276 by decide, pow_add]
      have h8 : s^276 ≤ 1/8 := (hp (show 2 ≤ 276 by decide)).trans
        ((pow_le_pow_left₀ hs.le hs₁ 2).trans (by norm_num))
      nlinarith only [mul_le_mul_of_nonneg_left h8 (hpos 217).le]
    linarith only [hc, hproj, hn 218 (by decide), hn 300 (by decide), hp', hpos 217]
  have hb : |ip z Y| ≤ s⁻¹ := by
    change |avg (fun i => z i * Y i)| ≤ _
    refine (threshold_avg_abs _).trans ((avg_le_avg fun i => ?_).trans_eq (threshold_avg_const hn _))
    rw [abs_mul, abs_of_nonneg (hY₀ i)]
    exact mul_le_of_le_one_right (abs_nonneg _) (hY₁ i) |>.trans (hz i)
  have hq : (s^496)⁻¹ ≤ (s^1001/4) / π := by
    apply (le_div_iff₀ hπ).2
    refine (mul_le_mul_of_nonneg_left hπ₁ (inv_nonneg.mpr (hpos 496).le)).trans ?_
    rw [show 1498 = 496 + 1002 by decide, pow_add, ← mul_assoc, inv_mul_cancel₀ (hpos 496).ne', one_mul]
    rw [show 1002 = 1001+1 by decide, pow_succ, ← mul_one_div]
    exact mul_le_mul_of_nonneg_left hs₁ (hpos 1001).le
  have hcol : out = fun i => ip z Y + (ip e Y - β * ip q ξ) * q i +
      β * (ξ i - avg ξ) :=
    threshold_tail_replay hn a E hπ hβ₀
  have hcoord (i : Fin n) (hi : |z i| < s^1001/2) : (s^277)⁻¹ ≤ |out i| := by
    have hb' : |ip z Y| + β * (2 * s⁻¹) ≤ 3*s⁻¹ := by
      linarith only [hb, mul_le_of_le_one_left (by positivity : 0 ≤ 2*s⁻¹) hβ₁]
    have he := threshold_plateau_output hn w ξ hw (b := ip z Y) hπ (inv_nonneg.mpr hs.le) hξ
      hβ₀.le (hpos 218).le hgap (by positivity : 0 ≤ s^1001/4) i (hplateau i hi)
    change s^218 * ((s^1001/4)/π) - (|ip z Y| + β * (2*s⁻¹)) ≤ _ at he
    rw [hcol]
    refine le_trans ?_ he
    have hmain := mul_le_mul_of_nonneg_left hq (hpos 218).le
    have hpow : s^218 * (s^496)⁻¹ = (s^278)⁻¹ := by
      rw [show 496 = 218+278 by decide, pow_add, mul_inv, ← mul_assoc, mul_inv_cancel₀ (hpos 218).ne', one_mul]
    rw [hpow] at hmain
    have hl : (s^277)⁻¹ ≤ (s^278)⁻¹ - 3*s⁻¹ := by
      have h : ((s^277)⁻¹ + 3*s⁻¹) * s^278 ≤ 1 := by
        have h1 : (s^277)⁻¹ * s^278 = s := by
          calc
            _ = (s^277)⁻¹ * (s^277 * s) := congrArg ((s^277)⁻¹ * ·) (pow_succ s 277)
            _ = s := by rw [← mul_assoc, inv_mul_cancel₀ (hpos 277).ne', one_mul]
        have h2 : s⁻¹ * s^278 = s^277 := by
          rw [show 278 = 1+277 by decide, pow_add, pow_one, ← mul_assoc, inv_mul_cancel₀ hs.ne', one_mul]
        rw [add_mul, h1, mul_assoc, h2]
        linarith only [hs₁, hquarter (k := 277) (by decide)]
      have h' := (le_div_iff₀ (hpos 278)).2 h
      rw [one_div] at h'
      exact le_sub_iff_add_le.mpr h'
    linarith only [hmain, hb', hl]
  let R : Set (Fin n) := {i | |z i| < s^1001/2}
  have hmoment : (s^1108)⁻¹ * thresholdFraction R ≤ mom 4 out := by
    change _ ≤ avg (fun i => |out i| ^ (4 : ℕ))
    unfold thresholdFraction
    rw [← avg_mul_const]
    apply avg_le_avg
    intro i
    by_cases hi : i ∈ R
    · rw [if_pos hi, mul_one, show 1108 = 277*4 by decide, pow_mul, ← inv_pow]
      exact pow_le_pow_left₀ (inv_nonneg.mpr (hpos 277).le) (hcoord i hi) _
    · simp [hi]
  change s^1002 ≤ thresholdFraction R at hlo
  refine lt_of_lt_of_le ?_ ((mul_le_mul_of_nonneg_left hlo (inv_nonneg.mpr (hpos 1108).le)).trans hmoment)
  rw [show 1108 = 1002+106 by decide, pow_add, mul_inv, mul_comm ((s^1002)⁻¹),
    mul_assoc, inv_mul_cancel₀ (hpos 1002).ne', mul_one]
  apply (inv_lt_inv₀ (hpos 100) (hpos 106)).2
  exact pow_lt_pow_right_of_lt_one₀ hs (by linarith) (by decide)

end TensorEngine.Programs.RankFree
