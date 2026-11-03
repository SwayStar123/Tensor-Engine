/- A width-independent learning-rate modulus for one executed nonlinear SGD step. -/
import TensorEngine.Proofs.Programs.General.X.MlpNet
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransferOneStep

open Programs.GenX Programs.Stab

lemma ms_mono {n : ℕ} {u v : Fin n → ℝ} (h : ∀ i, u i ^ 2 ≤ v i ^ 2) : ms u ≤ ms v := by
  exact div_le_div_of_nonneg_right (sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)

lemma ms_mul_const {n : ℕ} (c : ℝ) (u : Fin n → ℝ) :
    ms (fun i => c * u i) = c ^ 2 * ms u := by
  simp only [ms, mul_pow, ← mul_sum, mul_div_assoc]

lemma ms_le_const {n : ℕ} (hn : 0 < n) {u : Fin n → ℝ} {c : ℝ}
    (h : ∀ i, |u i| ≤ c) : ms u ≤ c ^ 2 := by
  have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  apply (div_le_iff₀ hnR).mpr
  calc
    (∑ i, u i ^ 2) ≤ (∑ _ : Fin n, c ^ 2) := by
      apply sum_le_sum
      intro i _
      have hi := h i
      nlinarith [sq_abs (u i), abs_nonneg (u i)]
    _ = c ^ 2 * n := by
      simp
      ring

lemma ms_mul_bounded {n : ℕ} (u v : Fin n → ℝ) {c : ℝ}
    (hc : 0 ≤ c) (h : ∀ i, |v i| ≤ c) :
    ms (fun i => u i * v i) ≤ c ^ 2 * ms u := by
  rw [← ms_mul_const]
  apply ms_mono
  intro i
  have hv : (v i) ^ 2 ≤ c ^ 2 := by nlinarith [h i, abs_nonneg (v i), sq_abs (v i)]
  simpa [mul_pow, mul_comm] using mul_le_mul_of_nonneg_left hv (sq_nonneg (u i))

lemma ms_lip {n : ℕ} {act : ℝ → ℝ} {κ : ℝ} (hκ : 0 ≤ κ)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (u v : Fin n → ℝ) :
    ms (fun i => act (u i) - act (v i)) ≤ κ ^ 2 * ms (u - v) := by
  rw [← ms_mul_const]
  apply ms_mono
  intro i
  have h := ha (u i) (v i)
  have h' := (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hκ (abs_nonneg _))).mpr h
  simpa [mul_pow, sq_abs] using h'

lemma ms_three {n : ℕ} (u v w : Fin n → ℝ) :
    ms (fun i => u i + v i + w i) ≤ 4 * (ms u + ms v + ms w) := by
  have h1 := ms_add_le (u + v) w
  have h2 := ms_add_le u v
  change ms ((u + v) + w) ≤ _
  linarith [ms_nonneg w]

lemma ms_op {n : ℕ} (W : Fin n → Fin n → ℝ) (u : Fin n → ℝ) {K : ℝ}
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) K) :
    ms (Ops.linear (1 / Real.sqrt n) W u) ≤ K ^ 2 * ms u := by
  have he : Ops.linear (1 / Real.sqrt n) W u =
      fun i => (∑ j, W i j * u j) * (1 / Real.sqrt n) := funext (fun i => Ops.linear_apply _ _ _ i)
  rw [he]
  simpa [Ops.linear_apply] using ms_op_sub_le false W u 0 hW

lemma ms_opT {n : ℕ} (W : Fin n → Fin n → ℝ) (u : Fin n → ℝ) {K : ℝ}
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) K) :
    ms (Ops.linearT (1 / Real.sqrt n) W u) ≤ K ^ 2 * ms u := by
  have he : Ops.linearT (1 / Real.sqrt n) W u =
      fun i => (∑ j, u j * W j i) * (1 / Real.sqrt n) := funext (fun i => Ops.linearT_apply _ _ _ i)
  rw [he]
  simpa [Ops.linearT_apply] using ms_op_sub_le true W u 0 hW

def stepOutput (act dact dl : ℝ → ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (η : ℝ) : ℝ :=
  netOut act (netStepW act dact dl η W U v ![1, 0])
    (netStepU act dact dl η W U v ![1, 0]) (netStepV act dl η W U v ![1, 0]) ![1, 0]

section Step

variable (act dact dl : ℝ → ℝ) {n : ℕ} (hn : 0 < n)
  (W : Fin n → Fin n → ℝ) (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)

include hn

lemma step_h1 (η : ℝ) (i : Fin n) :
    netH1 (netStepU act dact dl η W U v ![1, 0]) ![1, 0] i =
      netH1 U ![1, 0] i - η * netDx1 act dact dl W U v ![1, 0] i * dact (netH1 U ![1, 0] i) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp only [netH1_apply, Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one, mul_one, mul_zero, add_zero, netStepU, netGradU]
  field_simp

lemma step_v (η : ℝ) (i : Fin n) :
    netStepV act dl η W U v ![1, 0] i =
      v i - η * dl (netOut act W U v ![1, 0]) * act (netH2 act W U ![1, 0] i) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  unfold netStepV netGradV
  field_simp

lemma step_h2 (η : ℝ) (i : Fin n) :
    netH2 act (netStepW act dact dl η W U v ![1, 0])
      (netStepU act dact dl η W U v ![1, 0]) ![1, 0] i =
      Ops.linear (1 / Real.sqrt n) W
        (fun j => act (netH1 (netStepU act dact dl η W U v ![1, 0]) ![1, 0] j)) i -
      η * netDelta2 act dact dl W U v ![1, 0] i *
        ((∑ j, act (netH1 U ![1, 0] j) *
          act (netH1 (netStepU act dact dl η W U v ![1, 0]) ![1, 0] j)) / n) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : (Real.sqrt n) ^ 2 = (n : ℝ) := Real.sq_sqrt (Nat.cast_nonneg n)
  have hs0 : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)).ne'
  rw [netH2_apply, Ops.linear_apply]
  simp only [netStepW, netGradW, sub_mul, sum_sub_distrib]
  congr 1
  rw [sum_div, mul_sum, sum_mul]
  apply sum_congr rfl
  intro j _
  field_simp
  rw [hs]
  ring

end Step

def modulusSq (κ D K V b : ℝ) : ℝ :=
  let Q := D ^ 2 * κ ^ 2 * V
  let P := κ ^ 4 * K ^ 2 * Q
  let R := D ^ 2 * κ ^ 2
  let S := 2 * V + 2 * b ^ 2 * R
  let H := 4 * (K ^ 2 * P + κ ^ 4 * Q + b ^ 2 * Q * κ ^ 2 * P)
  2 * κ ^ 2 * (R + S * H)

lemma modulusSq_nonneg (κ D K V b : ℝ) (hV : 0 ≤ V) : 0 ≤ modulusSq κ D K V b := by
  unfold modulusSq
  positivity

theorem step_output_lipschitz_sq {act dact dl : ℝ → ℝ} {κ D K V b : ℝ}
    (hκ : 0 ≤ κ) (hD : 0 ≤ D) (hV : 0 ≤ V)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) K)
    (hv : ms v ≤ V) (hdl : |dl (netOut act W U v ![1, 0])| ≤ D)
    (η ζ : ℝ) (hζ : |ζ| ≤ b) :
    |stepOutput act dact dl W U v η - stepOutput act dact dl W U v ζ| ^ 2 ≤
      modulusSq κ D K V b * (η - ζ) ^ 2 := by
  let q := dl (netOut act W U v ![1, 0])
  let d := netDelta2 act dact dl W U v ![1, 0]
  let z := netDx1 act dact dl W U v ![1, 0]
  let h := fun e => netH1 (netStepU act dact dl e W U v ![1, 0]) ![1, 0]
  let A := fun e i => act (h e i)
  let A0 := fun i => act (netH1 U ![1, 0] i)
  let B0 := fun i => act (netH2 act W U ![1, 0] i)
  let w := fun e => netStepV act dl e W U v ![1, 0]
  let g := fun e => netH2 act (netStepW act dact dl e W U v ![1, 0])
    (netStepU act dact dl e W U v ![1, 0]) ![1, 0]
  let B := fun e i => act (g e i)
  let Q := D ^ 2 * κ ^ 2 * V
  let P := κ ^ 4 * K ^ 2 * Q
  let R := D ^ 2 * κ ^ 2
  let S := 2 * V + 2 * b ^ 2 * R
  let H := 4 * (K ^ 2 * P + κ ^ 4 * Q + b ^ 2 * Q * κ ^ 2 * P)
  have hQ : 0 ≤ Q := by positivity
  have hP : 0 ≤ P := by positivity
  have hR : 0 ≤ R := by positivity
  have hS : 0 ≤ S := by positivity
  have hH : 0 ≤ H := by positivity
  have hq : q ^ 2 ≤ D ^ 2 := by nlinarith [sq_abs q, abs_nonneg q]
  have hzeta : ζ ^ 2 ≤ b ^ 2 := by nlinarith [sq_abs ζ, abs_nonneg ζ]
  have hA (e : ℝ) : ms (A e) ≤ κ ^ 2 := ms_le_const hn (fun i => hab _)
  have hA0 : ms A0 ≤ κ ^ 2 := ms_le_const hn (fun i => hab _)
  have hB0 : ms B0 ≤ κ ^ 2 := ms_le_const hn (fun i => hab _)
  have hB (e : ℝ) : ms (B e) ≤ κ ^ 2 := ms_le_const hn (fun i => hab _)
  have hd : ms d ≤ Q := by
    have hmul := ms_mul_bounded v (fun i => dact (netH2 act W U ![1, 0] i)) hκ (fun i => hdb _)
    have he : d = fun i => q * (v i * dact (netH2 act W U ![1, 0] i)) := by
      funext i
      dsimp [d, q, netDelta2]
      ring
    rw [he, ms_mul_const]
    calc q ^ 2 * ms (fun i => v i * dact (netH2 act W U ![1, 0] i))
        ≤ D ^ 2 * (κ ^ 2 * V) := by
          apply mul_le_mul hq
            (hmul.trans (mul_le_mul_of_nonneg_left hv (sq_nonneg κ)))
            (ms_nonneg _) (sq_nonneg D)
      _ = Q := by
        dsimp [Q]
        ring
  have hz : ms z ≤ K ^ 2 * Q :=
    (ms_opT W d hW).trans (mul_le_mul_of_nonneg_left hd (sq_nonneg K))
  have hhd : ms (h η - h ζ) ≤ (η - ζ) ^ 2 * (κ ^ 2 * (K ^ 2 * Q)) := by
    have he : h η - h ζ = fun i => (-(η - ζ)) * (z i * dact (netH1 U ![1, 0] i)) := by
      funext i
      dsimp [h]
      rw [step_h1 act dact dl hn W U v η, step_h1 act dact dl hn W U v ζ]
      dsimp [z]
      ring
    rw [he, ms_mul_const, neg_sq]
    exact mul_le_mul_of_nonneg_left
      ((ms_mul_bounded z (fun i => dact (netH1 U ![1, 0] i)) hκ (fun i => hdb _)).trans
        (mul_le_mul_of_nonneg_left hz (sq_nonneg κ))) (sq_nonneg _)
  have hAd : ms (A η - A ζ) ≤ (η - ζ) ^ 2 * P := by
    calc ms (A η - A ζ) ≤ κ ^ 2 * ms (h η - h ζ) := ms_lip hκ ha _ _
      _ ≤ κ ^ 2 * ((η - ζ) ^ 2 * (κ ^ 2 * (K ^ 2 * Q))) :=
        mul_le_mul_of_nonneg_left hhd (sq_nonneg κ)
      _ = (η - ζ) ^ 2 * P := by
        dsimp [P]
        ring
  have hwd : ms (w η - w ζ) ≤ (η - ζ) ^ 2 * R := by
    have he : w η - w ζ = fun i => (-(η - ζ) * q) * B0 i := by
      funext i
      dsimp [w]
      rw [step_v act dl hn W U v η, step_v act dl hn W U v ζ]
      dsimp [q, B0]
      ring
    rw [he, ms_mul_const, mul_pow, neg_sq]
    calc (η - ζ) ^ 2 * q ^ 2 * ms B0 ≤ (η - ζ) ^ 2 * D ^ 2 * κ ^ 2 := by
          exact mul_le_mul (mul_le_mul_of_nonneg_left hq (sq_nonneg _)) hB0
            (ms_nonneg _) (mul_nonneg (sq_nonneg _) (sq_nonneg _))
      _ = (η - ζ) ^ 2 * R := by
        dsimp [R]
        ring
  have hw : ms (w ζ) ≤ S := by
    have he : w ζ = v + (fun i => (-ζ * q) * B0 i) := by
      funext i
      dsimp [w]
      rw [step_v act dl hn W U v ζ]
      dsimp [q, B0]
      ring
    have hzq : ζ ^ 2 * q ^ 2 * ms B0 ≤ b ^ 2 * R := by
      calc ζ ^ 2 * q ^ 2 * ms B0 ≤ b ^ 2 * D ^ 2 * κ ^ 2 :=
          mul_le_mul (mul_le_mul hzeta hq (sq_nonneg q) (sq_nonneg b)) hB0
            (ms_nonneg _) (mul_nonneg (sq_nonneg _) (sq_nonneg _))
        _ = b ^ 2 * R := by
          dsimp [R]
          ring
    rw [he]
    have hadd := ms_add_le v (fun i => (-ζ * q) * B0 i)
    rw [ms_mul_const, mul_pow, neg_sq] at hadd
    dsimp [S]
    linarith
  have hg : ms (g η - g ζ) ≤ (η - ζ) ^ 2 * H := by
    let c := fun e => (∑ j, A0 j * A e j) / n
    let cd := (∑ j, A0 j * (A η j - A ζ j)) / n
    have hc (e : ℝ) : c e ^ 2 ≤ κ ^ 4 := by
      calc c e ^ 2 ≤ ms A0 * ms (A e) := avg_mul_sq_le _ _
        _ ≤ κ ^ 2 * κ ^ 2 := mul_le_mul hA0 (hA e) (ms_nonneg _) (sq_nonneg κ)
        _ = κ ^ 4 := by ring
    have hcd : cd ^ 2 ≤ κ ^ 2 * ((η - ζ) ^ 2 * P) :=
      (avg_mul_sq_le A0 (A η - A ζ)).trans
        (mul_le_mul hA0 hAd (ms_nonneg _) (sq_nonneg κ))
    have hec : c η - c ζ = cd := by
      simp only [c, cd, mul_sub, sum_sub_distrib, sub_div]
    have he (e : ℝ) (i : Fin n) :
        g e i = Ops.linear (1 / Real.sqrt n) W (A e) i - e * d i * c e :=
      step_h2 act dact dl hn W U v e i
    have helin (i : Fin n) :
        Ops.linear (1 / Real.sqrt n) W (A η - A ζ) i =
          Ops.linear (1 / Real.sqrt n) W (A η) i - Ops.linear (1 / Real.sqrt n) W (A ζ) i := by
      simp only [Ops.linear_apply, Pi.sub_apply, mul_sub, sum_sub_distrib, sub_mul]
    have hge : g η - g ζ = fun i =>
        Ops.linear (1 / Real.sqrt n) W (A η - A ζ) i +
          (-(η - ζ) * c η) * d i + (-ζ * cd) * d i := by
      funext i
      change g η i - g ζ i = _
      rw [he, he, helin, ← hec]
      ring
    have hfirst : ms (Ops.linear (1 / Real.sqrt n) W (A η - A ζ)) ≤
        (η - ζ) ^ 2 * (K ^ 2 * P) := by
      calc _ ≤ K ^ 2 * ms (A η - A ζ) := ms_op W _ hW
        _ ≤ K ^ 2 * ((η - ζ) ^ 2 * P) := mul_le_mul_of_nonneg_left hAd (sq_nonneg K)
        _ = _ := by ring
    have hsecond : ms (fun i => (-(η - ζ) * c η) * d i) ≤
        (η - ζ) ^ 2 * (κ ^ 4 * Q) := by
      rw [ms_mul_const, mul_pow, neg_sq]
      calc _ ≤ (η - ζ) ^ 2 * κ ^ 4 * Q :=
          mul_le_mul (mul_le_mul_of_nonneg_left (hc η) (sq_nonneg _)) hd
            (ms_nonneg _) (by positivity)
        _ = _ := by ring
    have hthird : ms (fun i => (-ζ * cd) * d i) ≤
        (η - ζ) ^ 2 * (b ^ 2 * Q * κ ^ 2 * P) := by
      rw [ms_mul_const, mul_pow, neg_sq]
      calc _ ≤ (b ^ 2 * (κ ^ 2 * ((η - ζ) ^ 2 * P))) * Q :=
          mul_le_mul (mul_le_mul hzeta hcd (sq_nonneg _) (sq_nonneg _)) hd
            (ms_nonneg _) (by positivity)
        _ = _ := by ring
    rw [hge]
    have hsum := ms_three (Ops.linear (1 / Real.sqrt n) W (A η - A ζ))
      (fun i => (-(η - ζ) * c η) * d i) (fun i => (-ζ * cd) * d i)
    calc _ ≤ 4 * (ms (Ops.linear (1 / Real.sqrt n) W (A η - A ζ)) +
          ms (fun i => (-(η - ζ) * c η) * d i) + ms (fun i => (-ζ * cd) * d i)) := hsum
      _ ≤ 4 * ((η - ζ) ^ 2 * (K ^ 2 * P) + (η - ζ) ^ 2 * (κ ^ 4 * Q) +
          (η - ζ) ^ 2 * (b ^ 2 * Q * κ ^ 2 * P)) := by linarith
      _ = (η - ζ) ^ 2 * H := by
        dsimp [H]
        ring
  have hBd : ms (B η - B ζ) ≤ κ ^ 2 * ((η - ζ) ^ 2 * H) :=
    (ms_lip hκ ha (g η) (g ζ)).trans (mul_le_mul_of_nonneg_left hg (sq_nonneg κ))
  let s := (∑ i, (w η i - w ζ i) * B η i) / n
  let t := (∑ i, w ζ i * (B η i - B ζ i)) / n
  have hs : s ^ 2 ≤ (η - ζ) ^ 2 * R * κ ^ 2 :=
    (avg_mul_sq_le (w η - w ζ) (B η)).trans
      (mul_le_mul hwd (hB η) (ms_nonneg _) (by positivity))
  have ht : t ^ 2 ≤ S * (κ ^ 2 * ((η - ζ) ^ 2 * H)) :=
    (avg_mul_sq_le (w ζ) (B η - B ζ)).trans
      (mul_le_mul hw hBd (ms_nonneg _) hS)
  have hout : stepOutput act dact dl W U v η - stepOutput act dact dl W U v ζ = s + t := by
    simp only [stepOutput, netOut_apply, mul_one_div, s, t, ← add_div, ← sub_div,
      ← sum_add_distrib, ← sum_sub_distrib]
    congr 1
    apply sum_congr rfl
    intro i _
    dsimp [w, B, g]
    ring
  rw [sq_abs, hout]
  calc (s + t) ^ 2 ≤ 2 * s ^ 2 + 2 * t ^ 2 := by nlinarith [sq_nonneg (s - t)]
    _ ≤ 2 * ((η - ζ) ^ 2 * R * κ ^ 2) + 2 * (S * (κ ^ 2 * ((η - ζ) ^ 2 * H))) := by linarith
    _ = modulusSq κ D K V b * (η - ζ) ^ 2 := by
      dsimp [modulusSq, Q, P, R, S, H]
      ring

/-- The modulus depends on initial RMS and operator-norm bounds, not on width. -/
theorem step_output_lipschitz {act dact dl : ℝ → ℝ} {κ D K V b : ℝ}
    (hκ : 0 ≤ κ) (hD : 0 ≤ D) (hV : 0 ≤ V)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) K)
    (hv : ms v ≤ V) (hdl : |dl (netOut act W U v ![1, 0])| ≤ D)
    (η ζ : ℝ) (hζ : |ζ| ≤ b) :
    |stepOutput act dact dl W U v η - stepOutput act dact dl W U v ζ| ≤
      Real.sqrt (modulusSq κ D K V b) * |η - ζ| := by
  apply (sq_le_sq₀ (abs_nonneg _)
    (mul_nonneg (Real.sqrt_nonneg _) (abs_nonneg _))).mp
  rw [mul_pow, Real.sq_sqrt (modulusSq_nonneg κ D K V b hV), sq_abs]
  simpa only [sq_abs] using step_output_lipschitz_sq hκ hD hV ha hab hdb hn W U v hW hv hdl η ζ hζ

theorem initial_output_bound {act : ℝ → ℝ} {κ V : ℝ}
    (hκ : 0 ≤ κ) (hV : 0 ≤ V) (hab : ∀ x, |act x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (hv : ms v ≤ V) :
    |netOut act W U v ![1, 0]| ≤ κ * Real.sqrt V := by
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg hκ (Real.sqrt_nonneg _))).mp
  rw [sq_abs, mul_pow, Real.sq_sqrt hV, netOut_apply, mul_one_div]
  calc _ ≤ ms v * ms (fun i => act (netH2 act W U ![1, 0] i)) := avg_mul_sq_le _ _
    _ ≤ V * κ ^ 2 := mul_le_mul hv (ms_le_const hn (fun i => hab _)) (ms_nonneg _) hV
    _ = _ := by ring

/-- A Lipschitz loss derivative is bounded at initialization by the readout RMS alone. -/
theorem initial_derivative_bound {act dl : ℝ → ℝ} {κ V : ℝ}
    (hκ : 0 ≤ κ) (hV : 0 ≤ V) (hab : ∀ x, |act x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ) (hv : ms v ≤ V) :
    |dl (netOut act W U v ![1, 0])| ≤ κ * (1 + κ * Real.sqrt V) := by
  have ho := initial_output_bound hκ hV hab hn W U v hv
  have hb := hl (netOut act W U v ![1, 0]) 0
  rw [sub_zero] at hb
  have habs := abs_add_le (dl (netOut act W U v ![1, 0]) - dl 0) (dl 0)
  have hm := mul_le_mul_of_nonneg_left ho hκ
  rw [sub_add_cancel] at habs
  nlinarith

end TensorEngine.LearningRateTransferOneStep

#print axioms TensorEngine.LearningRateTransferOneStep.step_output_lipschitz_sq
#print axioms TensorEngine.LearningRateTransferOneStep.step_output_lipschitz
#print axioms TensorEngine.LearningRateTransferOneStep.initial_derivative_bound
