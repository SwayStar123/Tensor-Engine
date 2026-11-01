/- A contractive invariant family of the executed, three-layer linear MLP. -/
import TensorEngine.Proofs.Programs.General.X.MlpTDefs
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.MeanValue
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases
import Mathlib.Tactic.Ring

open Finset

noncomputable section
namespace TensorEngine.LongTraining
open Programs.GenX

/-- A balanced rank-one network. Every trainable layer moves when its scalar coordinate moves. -/
def balancedState (n : ℕ) (w : ℝ) :
    (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun _ => ![w, 0], fun _ _ => w / Real.sqrt n, fun _ => w)

/-- The update induced by the actual three-layer gradient, for an arbitrary output loss derivative. -/
def balancedStep (dl : ℝ → ℝ) (η w : ℝ) : ℝ := w - η * dl (w ^ 3) * w ^ 2

def balancedOrbit (dl : ℝ → ℝ) (η w : ℝ) : ℕ → ℝ
  | 0 => w
  | t + 1 => balancedStep dl η (balancedOrbit dl η w t)

lemma balanced_h1 (n : ℕ) (w : ℝ) (i : Fin n) :
    netH1 (balancedState n w).1 ![1, 0] i = w := by
  simp [netH1, Ops.linear, balancedState, Fin.sum_univ_two]

lemma balanced_h2 {n : ℕ} (hn : 0 < n) (w : ℝ) (i : Fin n) :
    netH2 id (balancedState n w).2.1 (balancedState n w).1 ![1, 0] i = w ^ 2 := by
  have hs : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
  have hsq := Real.sq_sqrt (Nat.cast_nonneg n)
  simp only [netH2, Ops.linear, balanced_h1, id_eq]
  simp [balancedState]
  field_simp
  nlinarith

lemma balanced_out {n : ℕ} (hn : 0 < n) (w : ℝ) :
    netOut id (balancedState n w).2.1 (balancedState n w).1 (balancedState n w).2.2 ![1, 0] = w ^ 3 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  simp only [netOut, Ops.linear, balanced_h2 hn, id_eq]
  simp [balancedState]
  field_simp

lemma balanced_stepU {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) :
    netStepU id (fun _ => 1) dl η (balancedState n w).2.1 (balancedState n w).1
      (balancedState n w).2.2 ![1, 0] = (balancedState n (balancedStep dl η w)).1 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  have hs : Real.sqrt (n : ℝ) ≠ 0 := ne_of_gt (Real.sqrt_pos.2 (by exact_mod_cast hn))
  have hsq := Real.sq_sqrt (Nat.cast_nonneg n)
  funext i j
  fin_cases j
  · simp only [netStepU, netGradU, netDx1, Ops.linearT]
    simp only [Ops.dot, netDelta2, balanced_out hn]
    simp [balancedState, balancedStep, Ops.sumFin_eq_sum]
    field_simp
    rw [hsq]
    ring
  · simp [netStepU, netGradU, balancedState]

lemma balanced_stepW {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) :
    netStepW id (fun _ => 1) dl η (balancedState n w).2.1 (balancedState n w).1
      (balancedState n w).2.2 ![1, 0] = (balancedState n (balancedStep dl η w)).2.1 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  funext i j
  simp only [netStepW, netGradW, netDelta2, balanced_out hn, balanced_h1, id_eq]
  simp [balancedState, balancedStep]
  field_simp

lemma balanced_stepV {n : ℕ} (hn : 0 < n) (dl : ℝ → ℝ) (η w : ℝ) :
    netStepV id dl η (balancedState n w).2.1 (balancedState n w).1
      (balancedState n w).2.2 ![1, 0] = (balancedState n (balancedStep dl η w)).2.2 := by
  have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
  funext i
  simp only [netStepV, netGradV, balanced_out hn, balanced_h2 hn, id_eq]
  simp [balancedState, balancedStep]
  field_simp

/-- Derivative of the balanced dynamics for the strongly convex output loss (f−1)²/2. -/
lemma balancedStep_deriv (η w : ℝ) :
    HasDerivAt (balancedStep (fun f => f - 1) η) (1 + η * (2 * w - 5 * w ^ 4)) w := by
  have hp : balancedStep (fun f => f - 1) η = fun x => x + η * x ^ 2 - η * x ^ 5 := by
    funext x
    simp only [balancedStep]
    ring
  rw [hp]
  convert ((hasDerivAt_id w).add (((hasDerivAt_id w).pow 2).const_mul η)).sub
    (((hasDerivAt_id w).pow 5).const_mul η) using 1
  · ext x
    simp
  · simp
    ring

lemma balancedStep_deriv_bounds {η w : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Icc (9 / 10 : ℝ) 1) :
    0 ≤ 1 + η * (2 * w - 5 * w ^ 4) ∧
    1 + η * (2 * w - 5 * w ^ 4) ≤ 1 - η := by
  have hw0 : 0 ≤ w := by linarith [hw.1]
  have hpowlo : (9 / 10 : ℝ) ^ 4 ≤ w ^ 4 := pow_le_pow_left₀ (by norm_num) hw.1 4
  have hpowhi : w ^ 4 ≤ 1 := by simpa using pow_le_pow_left₀ hw0 hw.2 4
  constructor
  · have : 0 ≤ η * (2 * w + 5 * (1 - w ^ 4)) := mul_nonneg hη (by nlinarith)
    nlinarith
  · have : η * (2 * w - 5 * w ^ 4) ≤ η * (-1) :=
      mul_le_mul_of_nonneg_left (by norm_num at hpowlo; linarith [hw.2]) hη
    linarith

/-- A local contraction of the actual all-layer dynamics, derived from its polynomial gradient. -/
theorem balancedStep_contract {η u v : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hu : u ∈ Set.Icc (9 / 10 : ℝ) 1) (hv : v ∈ Set.Icc (9 / 10 : ℝ) 1) :
    |balancedStep (fun f => f - 1) η u - balancedStep (fun f => f - 1) η v|
      ≤ (1 - η) * |u - v| := by
  have hd := fun w (_ : w ∈ Set.Icc (9 / 10 : ℝ) 1) =>
    (balancedStep_deriv η w).hasDerivWithinAt (s := Set.Icc (9 / 10 : ℝ) 1)
  have hb : ∀ w ∈ Set.Icc (9 / 10 : ℝ) 1, ‖1 + η * (2 * w - 5 * w ^ 4)‖ ≤ 1 - η := by
    intro w hw
    rw [Real.norm_eq_abs, abs_of_nonneg (balancedStep_deriv_bounds hη hη5 hw).1]
    exact (balancedStep_deriv_bounds hη hη5 hw).2
  simpa only [Real.norm_eq_abs] using
    (convex_Icc (9 / 10 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le hd hb hv hu

lemma balancedStep_invariant {η w : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Icc (9 / 10 : ℝ) 1) :
    balancedStep (fun f => f - 1) η w ∈ Set.Icc (9 / 10 : ℝ) 1 := by
  have hw0 : 0 ≤ w := by linarith [hw.1]
  have hw3 : w ^ 3 ≤ 1 := by simpa using pow_le_pow_left₀ hw0 hw.2 3
  have hinc : w ≤ balancedStep (fun f => f - 1) η w := by
    unfold balancedStep
    have : η * (w ^ 3 - 1) * w ^ 2 ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos hη (by linarith)) (sq_nonneg w)
    linarith
  refine ⟨hw.1.trans hinc, ?_⟩
  have hm : MonotoneOn (balancedStep (fun f => f - 1) η) (Set.Icc (9 / 10 : ℝ) 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc _ _)
      (fun x _ => (balancedStep_deriv η x).continuousAt.continuousWithinAt)
      (fun x _ => (balancedStep_deriv η x).differentiableAt.differentiableWithinAt)
      (fun x hx => by
        rw [(balancedStep_deriv η x).deriv]
        exact (balancedStep_deriv_bounds hη hη5 (interior_subset hx)).1)
  simpa [balancedStep] using hm hw (show (1 : ℝ) ∈ Set.Icc (9 / 10 : ℝ) 1 by norm_num) hw.2

lemma balancedOrbit_invariant {η w : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Icc (9 / 10 : ℝ) 1) (t : ℕ) :
    balancedOrbit (fun f => f - 1) η w t ∈ Set.Icc (9 / 10 : ℝ) 1 := by
  induction t with
  | zero => exact hw
  | succ t ih => exact balancedStep_invariant hη hη5 ih

lemma balancedOrbit_contract {η u v : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hu : u ∈ Set.Icc (9 / 10 : ℝ) 1) (hv : v ∈ Set.Icc (9 / 10 : ℝ) 1) (t : ℕ) :
    |balancedOrbit (fun f => f - 1) η u t - balancedOrbit (fun f => f - 1) η v t|
      ≤ (1 - η) ^ t * |u - v| := by
  have hq : 0 ≤ 1 - η := by linarith
  induction t with
  | zero => simp [balancedOrbit]
  | succ t ih =>
    have hb := balancedStep_contract hη hη5 (balancedOrbit_invariant hη hη5 hu t)
      (balancedOrbit_invariant hη hη5 hv t)
    calc
      _ ≤ (1 - η) * |balancedOrbit (fun f => f - 1) η u t - balancedOrbit (fun f => f - 1) η v t| := hb
      _ ≤ (1 - η) * ((1 - η) ^ t * |u - v|) := mul_le_mul_of_nonneg_left ih hq
      _ = _ := by rw [pow_succ]; ring

lemma balancedOrbit_one (η : ℝ) (t : ℕ) :
    balancedOrbit (fun f => f - 1) η 1 t = 1 := by
  induction t with
  | zero => rfl
  | succ t ih => simp [balancedOrbit, ih, balancedStep]

lemma cube_lipschitz {u v : ℝ} (hu : u ∈ Set.Icc (9 / 10 : ℝ) 1)
    (hv : v ∈ Set.Icc (9 / 10 : ℝ) 1) : |u ^ 3 - v ^ 3| ≤ 3 * |u - v| := by
  have hu0 : 0 ≤ u := by linarith [hu.1]
  have hv0 : 0 ≤ v := by linarith [hv.1]
  have hu2 : u ^ 2 ≤ 1 := by simpa using pow_le_pow_left₀ hu0 hu.2 2
  have hv2 : v ^ 2 ≤ 1 := by simpa using pow_le_pow_left₀ hv0 hv.2 2
  have huv : u * v ≤ 1 := by nlinarith [mul_nonneg (sub_nonneg.mpr hu.2) (sub_nonneg.mpr hv.2)]
  have hsum : |u ^ 2 + u * v + v ^ 2| ≤ 3 := by
    rw [abs_of_nonneg (by positivity)]
    linarith
  calc
    _ = |u - v| * |u ^ 2 + u * v + v ^ 2| := by rw [← abs_mul]; congr 1; ring
    _ ≤ |u - v| * 3 := mul_le_mul_of_nonneg_left hsum (abs_nonneg _)
    _ = _ := mul_comm _ _

lemma balancedOrbit_target {η w : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Icc (9 / 10 : ℝ) 1) (t : ℕ) :
    |balancedOrbit (fun f => f - 1) η w t - 1| ≤ (1 - η) ^ t * |w - 1| := by
  simpa only [balancedOrbit_one] using balancedOrbit_contract hη hη5 hw
    (show (1 : ℝ) ∈ Set.Icc (9 / 10 : ℝ) 1 by norm_num) t

lemma balancedOrbit_cube_contract {η u v : ℝ} (hη : 0 ≤ η) (hη5 : η ≤ 1 / 5)
    (hu : u ∈ Set.Icc (9 / 10 : ℝ) 1) (hv : v ∈ Set.Icc (9 / 10 : ℝ) 1) (t : ℕ) :
    |balancedOrbit (fun f => f - 1) η u t ^ 3 - balancedOrbit (fun f => f - 1) η v t ^ 3|
      ≤ 3 * ((1 - η) ^ t * |u - v|) :=
  (cube_lipschitz (balancedOrbit_invariant hη hη5 hu t) (balancedOrbit_invariant hη hη5 hv t)).trans
    (mul_le_mul_of_nonneg_left (balancedOrbit_contract hη hη5 hu hv t) (by norm_num))

/-- Inside the invariant interval every finite SGD step makes strict progress in all layers. -/
lemma balancedStep_strict {η w : ℝ} (hη : 0 < η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Ico (9 / 10 : ℝ) 1) :
    w < balancedStep (fun f => f - 1) η w ∧ balancedStep (fun f => f - 1) η w < 1 := by
  have hw0 : 0 < w := by linarith [hw.1]
  have hw2 : w ^ 2 ≤ 1 := by simpa using pow_le_pow_left₀ hw0.le hw.2.le 2
  have hw3 : w ^ 3 < 1 := pow_lt_one₀ hw0.le hw.2 (by decide)
  constructor
  · unfold balancedStep
    have : 0 < η * (1 - w ^ 3) * w ^ 2 := by positivity
    nlinarith
  · have ha : w ^ 2 * (1 + w + w ^ 2) ≤ 3 := by
      calc
        _ ≤ 1 * 3 := mul_le_mul hw2 (by linarith [hw.2]) (by positivity) (by norm_num)
        _ = _ := by norm_num
    have hηa : η * (w ^ 2 * (1 + w + w ^ 2)) < 1 := by
      have := mul_le_mul_of_nonneg_left ha hη.le
      linarith
    have he : 1 - balancedStep (fun f => f - 1) η w =
        (1 - w) * (1 - η * (w ^ 2 * (1 + w + w ^ 2))) := by
      unfold balancedStep
      ring
    have : 0 < 1 - balancedStep (fun f => f - 1) η w := by rw [he]; exact mul_pos (sub_pos.mpr hw.2) (sub_pos.mpr hηa)
    linarith

lemma balancedOrbit_strict {η w : ℝ} (hη : 0 < η) (hη5 : η ≤ 1 / 5)
    (hw : w ∈ Set.Ico (9 / 10 : ℝ) 1) (t : ℕ) :
    balancedOrbit (fun f => f - 1) η w t < balancedOrbit (fun f => f - 1) η w (t + 1) := by
  have hi : ∀ k, balancedOrbit (fun f => f - 1) η w k ∈ Set.Ico (9 / 10 : ℝ) 1 := by
    intro k
    induction k with
    | zero => exact hw
    | succ k ih =>
      exact ⟨(balancedOrbit_invariant hη.le hη5 ⟨hw.1, hw.2.le⟩ (k + 1)).1,
        (balancedStep_strict hη hη5 ih).2⟩
  exact (balancedStep_strict hη hη5 (hi t)).1

#print axioms balanced_stepU
#print axioms balancedStep_contract
#print axioms balancedOrbit_cube_contract

end TensorEngine.LongTraining
