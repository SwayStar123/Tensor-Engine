/- Deterministic, width-independent envelopes for every executed SGD step on a bounded LR set. -/
import TensorEngine.Proofs.LearningRateTransferOneStep
import TensorEngine.Proofs.NetLaw.Lemmas
import TensorEngine.Proofs.LearningRateTransfer.Init

open Finset MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.TrainBounds

open Programs Programs.GenX Programs.Stab LearningRateTransferOneStep

def vBound (κ b : ℝ) : ℕ → ℝ
  | 0 => 2
  | t + 1 => 2 * vBound κ b t +
      2 * b ^ 2 * (κ * (1 + κ * Real.sqrt (vBound κ b t))) ^ 2 * κ ^ 2

def dBound (κ b : ℝ) (t : ℕ) : ℝ := κ * (1 + κ * Real.sqrt (vBound κ b t))

def wBound (κ b : ℝ) : ℕ → ℝ
  | 0 => 8
  | t + 1 => Real.sqrt (2 * wBound κ b t ^ 2 +
      2 * b ^ 2 * dBound κ b t ^ 2 * κ ^ 4 * vBound κ b t)

def cBound (κ b : ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => cBound κ b t + b * dBound κ b t * κ

theorem vBound_nonneg (κ b : ℝ) (t : ℕ) : 0 ≤ vBound κ b t := by
  induction t with
  | zero => norm_num [vBound]
  | succ t ih => dsimp [vBound]; positivity

theorem dBound_nonneg {κ : ℝ} (hκ : 0 ≤ κ) (b : ℝ) (t : ℕ) : 0 ≤ dBound κ b t := by
  unfold dBound
  positivity

theorem wBound_nonneg (κ b : ℝ) (t : ℕ) : 0 ≤ wBound κ b t := by
  cases t <;> simp only [wBound]
  · norm_num
  · positivity

theorem cBound_nonneg {κ b : ℝ} (hκ : 0 ≤ κ) (hb : 0 ≤ b) (t : ℕ) : 0 ≤ cBound κ b t := by
  induction t with
  | zero => rfl
  | succ t ih => exact add_nonneg ih (mul_nonneg (mul_nonneg hb (dBound_nonneg hκ b t)) hκ)

section Step

variable {act dact dl : ℝ → ℝ} {κ D V b η : ℝ}
    (hκ : 0 ≤ κ) (hD : 0 ≤ D) (hV : 0 ≤ V) (hb : 0 ≤ b)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (hv : ms v ≤ V) (hdl : |dl (netOut act W U v ![1, 0])| ≤ D) (hη : |η| ≤ b)

include hD hab hdl hη hn in
theorem step_v_increment (i : Fin n) :
    |netStepV act dl η W U v ![1, 0] i - v i| ≤ b * D * κ := by
  rw [step_v act dl hn W U v]
  have he : v i - η * dl (netOut act W U v ![1, 0]) * act (netH2 act W U ![1, 0] i) - v i =
      -(η * dl (netOut act W U v ![1, 0]) * act (netH2 act W U ![1, 0] i)) := by ring
  rw [he, abs_neg, abs_mul, abs_mul]
  exact mul_le_mul (mul_le_mul hη hdl (abs_nonneg _) (le_trans (abs_nonneg _) hη))
    (hab _) (abs_nonneg _) (mul_nonneg (le_trans (abs_nonneg _) hη) hD)

include hD hab hv hdl hη hn in
theorem step_v_ms : ms (netStepV act dl η W U v ![1, 0]) ≤
    2 * V + 2 * b ^ 2 * D ^ 2 * κ ^ 2 := by
  let z : Fin n → ℝ := fun i => netStepV act dl η W U v ![1, 0] i - v i
  have hz : ms z ≤ (b * D * κ) ^ 2 := ms_le_const hn
    (step_v_increment hD hab hn W U v hdl hη)
  have he : netStepV act dl η W U v ![1, 0] = v + z := by funext i; dsimp [z]; ring
  rw [he]
  have hsum := ms_add_le v z
  nlinarith

include hκ hD hdb hv hdl in
theorem delta2_ms : ms (netDelta2 act dact dl W U v ![1, 0]) ≤ D ^ 2 * κ ^ 2 * V := by
  have hm := ms_mul_bounded (fun i => dl (netOut act W U v ![1, 0]) * v i)
    (fun i => dact (netH2 act W U ![1, 0] i)) hκ (fun i => hdb _)
  rw [ms_mul_const] at hm
  have hd : dl (netOut act W U v ![1, 0]) ^ 2 ≤ D ^ 2 := by
    nlinarith [sq_abs (dl (netOut act W U v ![1, 0])), abs_nonneg (dl (netOut act W U v ![1, 0]))]
  change ms (netDelta2 act dact dl W U v ![1, 0]) ≤ _ at hm
  calc
    _ ≤ κ ^ 2 * (dl (netOut act W U v ![1, 0]) ^ 2 * ms v) := hm
    _ ≤ κ ^ 2 * (D ^ 2 * V) :=
      mul_le_mul_of_nonneg_left (mul_le_mul hd hv (ms_nonneg _) (sq_nonneg _)) (sq_nonneg _)
    _ = _ := by ring

end Step

/-- A normalized outer-product update preserves a deterministic operator-norm envelope. -/
theorem rank_update_opNorm {n : ℕ} (hn : 0 < n) (A : Fin n → Fin n → ℝ)
    (d a : Fin n → ℝ) {K Q κ b η : ℝ} (hQ : 0 ≤ Q)
    (hA : OpNormLe A K) (hd : ms d ≤ Q) (ha : ∀ i, |a i| ≤ κ) (hη : |η| ≤ b) :
    OpNormLe (fun i j => A i j - η * d i * a j / n)
      (Real.sqrt (2 * K ^ 2 + 2 * b ^ 2 * Q * κ ^ 2)) := by
  intro z
  have hnR : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  let c : ℝ := (∑ j, a j * z j) / n
  let az : Fin n → ℝ := fun i => ∑ j, A i j * z j
  have hc : c ^ 2 ≤ κ ^ 2 * ms z :=
    (avg_mul_sq_le a z).trans (mul_le_mul_of_nonneg_right (ms_le_const hn ha) (ms_nonneg z))
  have he (i : Fin n) : (∑ j, (A i j - η * d i * a j / n) * z j) =
      az i + (-η * c) * d i := by
    dsimp [az, c]
    simp only [sub_mul, sum_sub_distrib]
    have hh : (∑ j, η * d i * a j / n * z j) = η * d i * ((∑ j, a j * z j) / n) := by
      rw [← mul_div_assoc, mul_sum, sum_div]
      exact sum_congr rfl fun j _ => by ring
    rw [hh]
    ring
  have haz : ms az ≤ K ^ 2 * ms z := by
    unfold ms
    rw [mul_div_assoc']
    exact div_le_div_of_nonneg_right (hA z) hnR.le
  have hη2 : η ^ 2 ≤ b ^ 2 := by
    nlinarith [sq_abs η, abs_nonneg η]
  have hup : ms (fun i => (-η * c) * d i) ≤ b ^ 2 * (κ ^ 2 * ms z) * Q := by
    rw [ms_mul_const]
    have hc0 := sq_nonneg c
    calc
      _ = η ^ 2 * c ^ 2 * ms d := by ring
      _ ≤ b ^ 2 * (κ ^ 2 * ms z) * Q :=
        mul_le_mul (mul_le_mul hη2 hc hc0 (sq_nonneg _)) hd (ms_nonneg _)
          (mul_nonneg (sq_nonneg _) (mul_nonneg (sq_nonneg _) (ms_nonneg z)))
  have hms := ms_add_le az (fun i => (-η * c) * d i)
  have hr : ms (fun i => ∑ j, (A i j - η * d i * a j / n) * z j) ≤
      (2 * K ^ 2 + 2 * b ^ 2 * Q * κ ^ 2) * ms z := by
    simp only [he]
    change ms (az + (fun i => (-η * c) * d i)) ≤ _
    nlinarith
  rw [Real.sq_sqrt (by positivity)]
  apply (div_le_div_iff_of_pos_right hnR).mp
  simpa only [ms, mul_div_assoc] using hr

theorem step_w_opNorm {act dact dl : ℝ → ℝ} {κ D V K b η : ℝ}
    (hκ : 0 ≤ κ) (hD : 0 ≤ D) (hV : 0 ≤ V)
    (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    {n : ℕ} (hn : 0 < n) (W : Fin n → Fin n → ℝ)
    (U : Fin n → Fin 2 → ℝ) (v : Fin n → ℝ)
    (hW : OpNormLe (fun i j => W i j / Real.sqrt n) K)
    (hv : ms v ≤ V) (hdl : |dl (netOut act W U v ![1, 0])| ≤ D) (hη : |η| ≤ b) :
    OpNormLe (fun i j => netStepW act dact dl η W U v ![1, 0] i j / Real.sqrt n)
      (Real.sqrt (2 * K ^ 2 + 2 * b ^ 2 * D ^ 2 * κ ^ 4 * V)) := by
  have hδ := delta2_ms hκ hD hdb W U v hv hdl
  have h := rank_update_opNorm hn (fun i j => W i j / Real.sqrt n)
    (netDelta2 act dact dl W U v ![1, 0]) (fun j => act (netH1 U ![1, 0] j))
    (by positivity : 0 ≤ D ^ 2 * κ ^ 2 * V) hW hδ (fun j => hab _) hη
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs0 : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn)).ne'
  have hs := Real.sq_sqrt (Nat.cast_nonneg n)
  have he : (fun i j => netStepW act dact dl η W U v ![1, 0] i j / Real.sqrt n) =
      fun i j => W i j / Real.sqrt n - η * netDelta2 act dact dl W U v ![1, 0] i *
        act (netH1 U ![1, 0] j) / n := by
    funext i j
    simp only [netStepW, netGradW]
    field_simp
    linear_combination η * netDelta2 act dact dl W U v ![1, 0] i * act (netH1 U ![1, 0] j) * hs
  rw [he]
  convert h using 1
  congr 1
  ring

abbrev initialV {T n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) : Fin n → ℝ :=
  gaussianColumn Ws ⟨2, by unfold tK bsz; omega⟩

section Train

variable {act dact dl : ℝ → ℝ} {κ b : ℝ}
    (hκ : 0 ≤ κ) (hb : 0 ≤ b) (hab : ∀ x, |act x| ≤ κ)
    (hdb : ∀ x, |dact x| ≤ κ) (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
    (hl0 : |dl 0| ≤ κ) {T n : ℕ} (hn : 0 < n) (Ws : Idx (tK T + 1) n → ℝ)
    (hW : OpNormLe (fun i j => blk Ws 0 i j / Real.sqrt n) 8)
    (hv : ms (initialV Ws) ≤ 2) {η : ℝ} (hη : |η| ≤ b)

include hκ hab hdb hl hl0 hn hW hv hη in
/-- Every executed state obeys envelopes independent of width and learning rate.
    The coordinate bound preserves the Gaussian readout's tail control. -/
theorem tState_bounds (t : ℕ) :
    OpNormLe (fun i j => (tState act dact dl η T Ws t).2.1 i j / Real.sqrt n) (wBound κ b t) ∧
      ms (tState act dact dl η T Ws t).2.2 ≤ vBound κ b t ∧
      ∀ i, |(tState act dact dl η T Ws t).2.2 i| ≤ |initialV Ws i| + cBound κ b t := by
  induction t with
  | zero =>
      have hinit := tG_one_eq_gaussianColumn act dact dl η T n Ws
      change OpNormLe (fun i j => blk Ws 0 i j / Real.sqrt n) 8 ∧
        ms (fun i => tRw act dact dl η T Ws i 1) ≤ 2 ∧
        ∀ i, |tRw act dact dl η T Ws i 1| ≤ |initialV Ws i| + 0
      rw [hinit]
      exact ⟨hW, hv, fun i => by simpa using (congrArg abs (congrFun hinit i)).le⟩
  | succ t ih =>
      obtain ⟨hWt, hvt, hct⟩ := ih
      have hV := vBound_nonneg κ b t
      have hD := dBound_nonneg hκ b t
      have hdl : |dl (netOut act (tState act dact dl η T Ws t).2.1
          (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0])| ≤
          dBound κ b t := initial_derivative_bound hκ hV hab hl hl0 hn _ _ _ hvt
      refine ⟨?_, ?_, ?_⟩
      · simpa only [tState, wBound] using step_w_opNorm hκ hD hV hab hdb hn
          (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
          (tState act dact dl η T Ws t).2.2 hWt hvt hdl hη
      · simpa only [tState, vBound, dBound] using step_v_ms hD hab hn
          (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
          (tState act dact dl η T Ws t).2.2 hvt hdl hη
      · intro i
        have hi := step_v_increment hD hab hn (tState act dact dl η T Ws t).2.1
          (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 hdl hη i
        have ht := abs_sub_le
          (netStepV act dl η (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
            (tState act dact dl η T Ws t).2.2 ![1, 0] i)
          ((tState act dact dl η T Ws t).2.2 i) 0
        simp only [sub_zero] at ht
        change |netStepV act dl η (tState act dact dl η T Ws t).2.1
          (tState act dact dl η T Ws t).1 (tState act dact dl η T Ws t).2.2 ![1, 0] i| ≤ _
        rw [cBound]
        linarith [hct i]

include hκ hab hdb hl hl0 hn hW hv hη in
theorem tState_output_bound (t : ℕ) :
    |netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0]| ≤ κ * Real.sqrt (vBound κ b t) :=
  initial_output_bound hκ (vBound_nonneg κ b t) hab hn _ _ _
    (tState_bounds hκ hab hdb hl hl0 hn Ws hW hv hη t).2.1

include hκ hab hdb hl hl0 hn hW hv hη in
theorem tState_derivative_bound (t : ℕ) :
    |dl (netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0])| ≤ dBound κ b t :=
  initial_derivative_bound hκ (vBound_nonneg κ b t) hab hl hl0 hn _ _ _
    (tState_bounds hκ hab hdb hl hl0 hn Ws hW hv hη t).2.1

include hκ hab hdb hl hl0 hn hW hv hη in
theorem tState_delta2_ms (t : ℕ) :
    ms (netDelta2 act dact dl (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
      (tState act dact dl η T Ws t).2.2 ![1, 0]) ≤ dBound κ b t ^ 2 * κ ^ 2 * vBound κ b t :=
  delta2_ms hκ (dBound_nonneg hκ b t) hdb _ _ _
    (tState_bounds hκ hab hdb hl hl0 hn Ws hW hv hη t).2.1
    (tState_derivative_bound hκ hab hdb hl hl0 hn Ws hW hv hη t)

end Train

/-- The same Gaussian initialization event controls every learning rate and time. -/
def initialGood {T n : ℕ} (Ws : Idx (tK T + 1) n → ℝ) : Prop :=
  OpNormLe (fun i j => blk Ws 0 i j / Real.sqrt n) 8 ∧ ms (initialV Ws) ≤ 2

theorem initialGood_bad_limit (T : ℕ) :
    Tendsto (fun n => matsLaw (tK T + 1) n {Ws | ¬ initialGood Ws}) atTop (𝓝 0) := by
  have hv := gaussianColumn_ms_limit (M := tK T + 1)
    ⟨2, by unfold tK bsz; omega⟩ 1 (by norm_num)
  have hw := opNormBoundC_eight (tK T + 1) (0 : Fin (tK T + 1))
  refine tendsto_measure_zero_of_subset (fun n Ws h => ?_) hw hv
  by_cases hW : OpNormLe (fun i j => blk Ws 0 i j / Real.sqrt n) 8
  · right
    have hv : 2 < ms (initialV Ws) := lt_of_not_ge (fun hv => h ⟨hW, hv⟩)
    exact (by linarith : 1 ≤ ms (initialV Ws) - 1).trans (le_abs_self _)
  · exact Or.inl hW

end TensorEngine.LearningRateTransfer.TrainBounds

#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_bounds
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_output_bound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_derivative_bound
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.tState_delta2_ms
#print axioms TensorEngine.LearningRateTransfer.TrainBounds.initialGood_bad_limit
