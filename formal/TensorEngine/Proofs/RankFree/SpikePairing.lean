import TensorEngine.Proofs.RankFree.SpikeRegularity

open Filter MeasureTheory ProbabilityTheory Topology
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

def signPow (γ u : ℝ) : ℝ := Real.sign u * |u| ^ γ

lemma signPow_mul_pos (γ : ℝ) {b : ℝ} (hb : 0 < b) (u : ℝ) :
    signPow γ (b * u) = b ^ γ * signPow γ u := by
  unfold signPow
  have hs : Real.sign (b*u) = Real.sign u := by
    rcases lt_trichotomy u 0 with h | rfl | h
    · rw [Real.sign_of_neg (mul_neg_of_pos_of_neg hb h), Real.sign_of_neg h]
    · simp
    · rw [Real.sign_of_pos (mul_pos hb h), Real.sign_of_pos h]
  rw [hs, abs_mul, abs_of_pos hb, Real.mul_rpow hb.le (abs_nonneg _)]
  ring

private lemma self_mul_signPow {γ : ℝ} (hγ : 0 < γ) (u : ℝ) : u * signPow γ u = |u| ^ (γ + 1) := by
  unfold signPow
  have he : u * Real.sign u = |u| := by
    rcases lt_trichotomy u 0 with hn | rfl | hp
    · simp [Real.sign_of_neg hn, abs_of_neg hn]
    · simp
    · simp [Real.sign_of_pos hp, abs_of_pos hp]
  rw [← mul_assoc, he]
  by_cases h : u = 0
  · subst u
    simp [Real.zero_rpow (show γ + 1 ≠ 0 by linarith)]
  · rw [Real.rpow_add_one (abs_pos.mpr h).ne', mul_comm]

set_option maxHeartbeats 1200000 in
/-- The pairing with the revealed standard Gaussian column survives the small same-class drift. -/
lemma signed_pairing_lower {n : ℕ} (hn : 0 < n)
    {γ η T : ℝ} (hγ : 0 < γ) (hγ' : γ < 1) (hη : 0 ≤ η) (hT : 0 ≤ T)
    (a z : Row n) (ha : ∀ i, |a i| ≤ T) (hz : ∀ i, |z i| ≤ T) :
    (avg fun i => if 1 ≤ |a i| then (1 : ℝ) else 0) - 2 * η ^ γ * T ^ (γ + 1) ≤
      ip a (fun i => signPow γ (a i + η * z i)) := by
  let C := 2 * η ^ γ * T ^ (γ + 1)
  have hC : ∀ i, |a i * (signPow γ (a i + η * z i) - signPow γ (a i))| ≤ C := by
    intro i
    rw [abs_mul]
    have he := abs_signed_rpow_sub_le hγ hγ'.le (a i + η * z i) (a i)
    simp only [add_sub_cancel_left, abs_mul, abs_of_nonneg hη, Real.mul_rpow hη (abs_nonneg _)] at he
    change |signPow γ (a i + η * z i) - signPow γ (a i)| ≤ _ at he
    have hs := mul_le_mul_of_nonneg_left he (abs_nonneg (a i))
    refine hs.trans ?_
    have hpow := Real.rpow_le_rpow (abs_nonneg (z i)) (hz i) hγ.le
    calc
      _ ≤ T * (2 * (η ^ γ * T ^ γ)) :=
        mul_le_mul (ha i) (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hpow
          (Real.rpow_nonneg hη _)) (by norm_num))
          (by positivity) hT
      _ = _ := by
        dsimp [C]
        by_cases h : T = 0
        · subst T
          simp [Real.zero_rpow (show γ + 1 ≠ 0 by linarith)]
        · rw [Real.rpow_add_one h]
          ring
  have hbound (i : Fin n) : (if 1 ≤ |a i| then (1 : ℝ) else 0) - C ≤
      a i * signPow γ (a i + η * z i) := by
    have h₀ : (if 1 ≤ |a i| then (1 : ℝ) else 0) ≤ a i * signPow γ (a i) := by
      rw [self_mul_signPow hγ]
      split_ifs with h
      · exact Real.one_le_rpow h (by linarith)
      · exact Real.rpow_nonneg (abs_nonneg _) _
    have h₁ := (neg_le_neg (hC i)).trans (neg_abs_le _)
    linarith only [h₀, h₁]
  have h := avg_le_avg hbound
  change _ ≤ avg (fun i => a i * signPow γ (a i + η * z i))
  have he (f : Row n) : (avg fun i => f i - C) = avg f - C := by
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    unfold avg
    rw [Finset.sum_sub_distrib, sub_div]
    simp [Finset.sum_const, Fintype.card_fin, nsmul_eq_mul, mul_comm, hn']
  rw [he] at h
  exact h

set_option maxHeartbeats 1200000 in
/-- Specialize the finite replay formula at the moving cutoff and signed power. -/
lemma spike_replay_formula {n : ℕ} (hn : 0 < n) (γ : ℝ) (E : Fin n → Row 3) :
    let P := spikeProgram false γ
    let z : Row n := fun i => E i 0
    let a : Row n := fun i => E i 1
    let ξ : Row n := fun i => E i 2
    let w : Row n := fun i => movingGate (z i) (avg z)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let q : Row n := fun i => r i / π
    let Y : Row n := fun i => signPow γ (m * z i + π * a i)
    let β := √(ip Y Y)
    0 < π → 0 < β →
      GenX.colOf (GenX.resGen P.mat P.tr P.input 3 E) 2 =
        fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ) := by
  dsimp only
  let P := spikeProgram false γ
  let z : Row n := fun i => E i 0
  let a : Row n := fun i => E i 1
  let ξ : Row n := fun i => E i 2
  let w : Row n := fun i => movingGate (z i) (avg z)
  let m := avg w
  let r : Row n := fun i => w i - m
  let π := √(ip r r)
  let q : Row n := fun i => r i / π
  let Y : Row n := fun i => signPow γ (m * z i + π * a i)
  let β := √(ip Y Y)
  let F := initCol E
  let G := GenX.resGen P.mat P.tr P.input 2 F
  let c := cls P.mat P.tr
  have hx : P.input 0 (fun _ : Fin n => (Fin.elim0 : Row 0)) = fun _ => 1 := by rfl
  have h₀₁ : c 0 = c 1 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₁' : c 0 ≠ oppClass P.mat P.tr 1 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₂ : c 0 = oppClass P.mat P.tr 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₁₂ : c 1 = oppClass P.mat P.tr 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₀₂' : c 0 ≠ c 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have h₁₂' : c 1 ≠ c 2 := by simp [c, P, spikeProgram, cls, oppClass, fClass, bClass]
  have hEmp (H : Fin n → Row 1) : P.emp H 0 = avg (fun i => H i 0) := by
    have hcount : 0 < count 1 P.stage 1 := by
      change 0 < count 1 (fun _ => 1) 1
      decide
    rw [emp_eq_of_lt P H hcount]
    rfl
  have hGate : P.input 1 (fun i _ => z i) = w := by
    funext i
    change movingGate (z i) (P.emp (fun i _ => z i) 0) = w i
    rw [hEmp]
  have hpair := (replay_two_same P.mat P.tr P.input hn.ne' h₀₁ h₀₁' hx F).1
  change (let w := P.input 1 (fun i _ => z i)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    GenX.colOf G 1 = m • z + π • a) at hpair
  rw [hGate] at hpair
  have hY : P.input 2 G = Y := by
    funext i
    change signPow γ (G i 1) = Y i
    have h := congrFun hpair i
    change G i 1 = m * z i + π * a i at h
    rw [h]
  have h := replay_three_flip P.mat P.tr P.input hn.ne' h₀₁ h₀₁' h₀₂ h₁₂ h₀₂' h₁₂' hx E
  dsimp only at h
  change (let w := P.input 1 (fun i _ => z i)
    let m := avg w
    let r : Row n := fun i => w i - m
    let π := √(ip r r)
    let q : Row n := fun i => r i / π
    let Y := P.input 2 G
    let β := √(ip Y Y)
    0 < π → 0 < β → GenX.colOf (GenX.resGen P.mat P.tr P.input 3 E) 2 =
      fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)) at h
  rw [hGate, hY] at h
  exact h

/-- A bounded ramp with many saturated rows has its centered energy between a plateau
lower bound and its mean. -/
lemma plateau_variance {n : ℕ} (w : Row n)
    (hw : ∀ i, 0 ≤ w i ∧ w i ≤ 1) (hm : avg w ≤ 1 / 2) :
    let r : Row n := fun i => w i - avg w
    (avg fun i => if w i = 1 then (1 : ℝ) else 0) / 4 ≤ ip r r ∧ ip r r ≤ avg w := by
  dsimp only
  constructor
  · rw [div_eq_mul_inv, mul_comm, ← avg_mul_const]
    apply avg_le_avg
    intro i
    change 4⁻¹ * (if w i = 1 then (1 : ℝ) else 0) ≤ (w i - avg w) * (w i - avg w)
    split_ifs with hi
    · rw [hi]
      nlinarith [sq_nonneg (1/2 - avg w), show 0 ≤ 1/2 - avg w from sub_nonneg.mpr hm]
    · simp [mul_self_nonneg]
  · by_cases hn : n = 0
    · subst n
      simp [ip, avg]
    have he : ip (fun i => w i - avg w) (fun i => w i - avg w) =
        avg (fun i => w i * w i) - (avg w)^2 := by
      have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
      unfold ip avg
      let S := ∑ i, w i
      change (∑ i, (w i - S / n) * (w i - S / n)) / n = (∑ i, w i * w i) / n - (S / n)^2
      simp_rw [show ∀ i, (w i - S / n) * (w i - S / n) =
        w i * w i + (-(2 * (S / n)) * w i + (S / n)^2) by
          intro i
          ring]
      simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      change (_ + (-(2 * (S / n)) * S + ↑n * (S / n)^2)) / n = _
      field_simp
      ring
    rw [he]
    exact (sub_le_self _ (sq_nonneg _)).trans (avg_le_avg fun i => by
      simpa only [one_mul] using mul_le_mul_of_nonneg_right (hw i).2 (hw i).1)

/-- A uniform coordinate bound also bounds the normalized square norm. -/
lemma sqrt_ip_le {n : ℕ} {T : ℝ} (hT : 0 ≤ T) (v : Row n)
    (hv : ∀ i, |v i| ≤ T) : √(ip v v) ≤ T := by
  rw [Real.sqrt_le_iff]
  refine ⟨hT, ?_⟩
  change (avg fun i => v i * v i) ≤ T ^ 2
  calc
    _ ≤ avg (fun _ : Fin n => T^2) := avg_le_avg fun i => by
      have h := pow_le_pow_left₀ (abs_nonneg (v i)) (hv i) 2
      rwa [sq_abs, pow_two] at h
    _ = T^2 * avg (fun _ : Fin n => (1 : ℝ)) := by
      rw [← avg_mul_const]
      simp
    _ ≤ _ := (mul_le_mul_of_nonneg_left avg_one_le_one (sq_nonneg T)).trans_eq (mul_one _)

lemma abs_ip_le {n : ℕ} (v w : Row n) {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hv : ∀ i, |v i| ≤ A) (hw : ∀ i, |w i| ≤ B) : |ip v w| ≤ A * B := by
  unfold ip
  rw [abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
  apply (div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs _ _) (Nat.cast_nonneg n)).trans
  change avg (fun i => |v i * w i|) ≤ _
  calc
    _ ≤ avg (fun _ : Fin n => A * B) := avg_le_avg fun i => by
      rw [abs_mul]
      exact mul_le_mul (hv i) (hw i) (abs_nonneg _) hA
    _ = A * B * avg (fun _ : Fin n => (1 : ℝ)) := by
      rw [← avg_mul_const]
      simp
    _ ≤ _ := (mul_le_mul_of_nonneg_left avg_one_le_one (mul_nonneg hA hB)).trans_eq (mul_one _)

end TensorEngine.Programs.RankFree
