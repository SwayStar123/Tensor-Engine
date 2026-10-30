/- The program of `Defs.lean` IS T executed SGD steps of the normalised network (`NetDefs.lean`; induction on one step).

   Starting from the program's arrays as weights (U = [g0, 0], W = W_0, v = g1), after t ≤ T executed steps (`stateN`): the
   first layer is h1_t (`h1N`), the readout weights are v_t (`vN`), W_t acts as W_0 − η Σ_(s<t) δh2_s x1_sᵀ/√n, the executed
   norm output is x1_t = γ act(h1_t) s(μ_t), the second layer is h2_t, the output is the program moment f_t, and the executed
   norm backward is dA_t (`stateN_identity`). Hypothesis `hS`: the program's scale s is the norm's 1/sqrt(μ + ε) at the
   moments μ_t = ms(act(h1_t)) (true for s = (max m 0 + ε)^(-1/2) since μ_t ≥ 0). Every width, every weight value. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormLimit.NetGrad
import TensorEngine.Proofs.NormLimit.Prog2

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormNet

open TensorEngine.Programs TensorEngine.Programs.GenX

section Exec

variable (act dact dl s : ℝ → ℝ) (ε η γ : ℝ) (T : ℕ) {n : ℕ} (Ws : Idx (kN T + 1) n → ℝ)

local notation "Rw" => RwN act dact dl s η γ T Ws
local notation "Mo" => MoN act dact dl s η γ T Ws
local notation "St" => stateN act dact dl s ε η γ T Ws

/-- The scale hypothesis: s is the executed norm's 1/sqrt(μ + ε) at the moments μ_t, t ≤ T. -/
def ScaleOK : Prop := ∀ t ≤ T, s (Mo (muI T t)) = 1 / Real.sqrt (Mo (muI T t) + ε)

/-- The invariant after t executed steps. -/
def invN (t : ℕ) : Prop :=
  (∀ i, netH1 (St t).1 ![1, 0] i = h1N act dact s η γ T (Rw i) Mo t) ∧
  (∀ i, (St t).2.2 i = vN act dact dl η T (Rw i) Mo t) ∧
  (∀ (x : Fin n → ℝ) i, (∑ j, (St t).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - η * ∑ r : Fin t, ((∑ j, x1N act dact s η γ T (Rw j) Mo r * x j) / n)
            * d2N act dact dl η T (Rw i) Mo r) ∧
  (∀ (y : Fin n → ℝ) j, (∑ l, y l * (St t).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - η * ∑ r : Fin t, ((∑ l, d2N act dact dl η T (Rw l) Mo r * y l) / n)
            * x1N act dact s η γ T (Rw j) Mo r)

variable {act dact dl s ε η γ T Ws}

lemma invN_zero : invN act dact dl s ε η γ T Ws 0 := by
  refine ⟨fun i => ?_, fun i => by simp [stateN, vN], fun x i => by simp [stateN], fun y j => by simp [stateN]⟩
  rw [netH1_apply, h1N_zero]
  simp [stateN, Fin.sum_univ_two]

section Step

variable {t : ℕ} (hI : invN act dact dl s ε η γ T Ws t) (hS : ScaleOK act dact dl s ε η γ T Ws)

include hI in
lemma invN_a (j : Fin n) :
    netAN act (St t).1 ![1, 0] j = act (h1N act dact s η γ T (Rw j) Mo t) := by
  rw [netAN_apply, hI.1 j]

include hI in
lemma invN_ms (htT : t ≤ T) : Ops.meanSquare n (netAN act (St t).1 ![1, 0]) = Mo (muI T t) := by
  rw [Ops.meanSquare_eq, MoN_mu act dact dl s η γ T Ws htT]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [invN_a hI, sq]

include hI hS in
lemma invN_x1 (htT : t ≤ T) (j : Fin n) :
    netX1 act ε (fun _ => γ) (St t).1 ![1, 0] j = x1N act dact s η γ T (Rw j) Mo t := by
  rw [netX1_apply, invN_ms hI htT, hI.1 j]
  unfold x1N
  rw [hS t htT]
  ring

lemma h2N_eq (u m : ℕ → ℝ) (t : ℕ) :
    h2N act dact dl η T u m t = u (fI T t) - η * ∑ r : Fin t, m (pI T r t) * d2N act dact dl η T u m r := by
  rw [h2N]
  rfl

include hI hS in
lemma invN_h2 (htT : t ≤ T) (i : Fin n) :
    netH2N act ε (fun _ => γ) (St t).2.1 (St t).1 ![1, 0] i = h2N act dact dl η T (Rw i) Mo t := by
  rw [netH2N_apply]
  simp_rw [invN_x1 hI hS htT]
  rw [hI.2.2.1 (fun j => x1N act dact s η γ T (Rw j) Mo t) i, h2N_eq, ← GN_fI act dact dl s η γ T Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [MoN_p act dact dl s η γ T Ws r.isLt htT]

include hI hS in
lemma invN_out (htT : t ≤ T) :
    netOutN act ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] = Mo (oI T t) := by
  rw [netOutN_apply, MoN_out act dact dl s η γ T Ws htT, mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [hI.2.1 i, invN_h2 hI hS htT i]

include hI hS in
lemma invN_delta2 (htT : t ≤ T) (i : Fin n) :
    netDelta2N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i
      = d2N act dact dl η T (Rw i) Mo t := by
  unfold netDelta2N d2N
  rw [invN_out hI hS htT, hI.2.1 i, invN_h2 hI hS htT i]

include hI hS in
lemma invN_dx1 (htT : t ≤ T) (i : Fin n) :
    netDx1N act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = dxN act dact s η γ T (Rw i) Mo t := by
  rw [netDx1N_apply]
  simp_rw [invN_delta2 hI hS htT]
  rw [hI.2.2.2 (fun l => d2N act dact dl η T (Rw l) Mo t) i]
  unfold dxN
  rw [GN_bI act dact dl s η γ T Ws htT i]
  congr 2
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [MoN_q act dact dl s η γ T Ws r.isLt htT]

include hI hS in
lemma invN_dA (htT : t ≤ T) (i : Fin n) :
    netDAN act dact dl ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = dAN act dact s η γ T (Rw i) Mo t := by
  have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.2 (Fin.pos i).ne'
  rw [netDAN_apply, invN_ms hI htT]
  simp_rw [invN_a hI]
  simp_rw [invN_dx1 hI hS htT]
  have hsum : ∑ j, dxN act dact s η γ T (Rw j) Mo t * γ * act (h1N act dact s η γ T (Rw j) Mo t)
      = n * Mo (tauI T t) := by
    rw [MoN_tau act dact dl s η γ T Ws htT]
    field_simp
    exact Finset.sum_congr rfl fun j _ => by ring
  rw [hsum]
  unfold dAN
  rw [hS t htT]
  field_simp

include hI hS in
/-- One executed step preserves the invariant. -/
theorem invN_succ (htT : t < T) : invN act dact dl s ε η γ T Ws (t + 1) := by
  have hr := inv_sqrt_mul_inv_sqrt n
  refine ⟨fun i => ?_, fun i => ?_, fun x i => ?_, fun y j => ?_⟩
  · have hn := n_ne_zero_of i
    show netH1 (netStepUN act dact dl ε (fun _ => γ) η (St t).2.1 (St t).1 (St t).2.2 ![1, 0]) ![1, 0] i = _
    have h0 : netH1 (St t).1 ![1, 0] i = (St t).1 i 0 := by
      simp [netH1_apply, Fin.sum_univ_two]
    rw [h1N_succ, ← hI.1 i, ← invN_dA hI hS htT.le i]
    simp only [netH1_apply, netStepUN, netGradUN, Fin.sum_univ_two, h0]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one]
    rw [← h0]
    field_simp
    ring
  · have hn := n_ne_zero_of i
    show netStepVN act dl ε (fun _ => γ) η (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = _
    unfold netStepVN netGradVN
    rw [hI.2.1 i, invN_out hI hS htT.le, invN_h2 hI hS htT.le i]
    unfold vN
    rw [Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    field_simp
    ring
  · have hn := n_ne_zero_of i
    show (∑ j, netStepWN act dact dl ε (fun _ => γ) η (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i j * x j)
      * (1 / Real.sqrt n) = _
    unfold netStepWN netGradWN
    simp_rw [invN_delta2 hI hS htT.le i, invN_x1 hI hS htT.le]
    have hsplit : (∑ j, ((St t).2.1 i j - η * n * (1 / (n : ℝ)
          * d2N act dact dl η T (Rw i) Mo t * x1N act dact s η γ T (Rw j) Mo t * (1 / Real.sqrt n))) * x j)
        = (∑ j, (St t).2.1 i j * x j)
          - (η * n * (1 / (n : ℝ)) * d2N act dact dl η T (Rw i) Mo t * (1 / Real.sqrt n))
            * ∑ j, x1N act dact s η γ T (Rw j) Mo t * x j := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [hsplit, sub_mul, hI.2.2.1 x i, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    set S := ∑ j, x1N act dact s η γ T (Rw j) Mo t * x j
    set D := d2N act dact dl η T (Rw i) Mo t
    have hn1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
    linear_combination (-(η * D * S * (1 / Real.sqrt n * (1 / Real.sqrt n)))) * hn1 + (-(η * D * S)) * hr
  · have hn := n_ne_zero_of j
    show (∑ l, y l * netStepWN act dact dl ε (fun _ => γ) η (St t).2.1 (St t).1 (St t).2.2 ![1, 0] l j)
      * (1 / Real.sqrt n) = _
    unfold netStepWN netGradWN
    simp_rw [invN_delta2 hI hS htT.le, invN_x1 hI hS htT.le]
    have hsplit : (∑ l, y l * ((St t).2.1 l j - η * n * (1 / (n : ℝ)
          * d2N act dact dl η T (Rw l) Mo t * x1N act dact s η γ T (Rw j) Mo t * (1 / Real.sqrt n))))
        = (∑ l, y l * (St t).2.1 l j)
          - (η * n * (1 / (n : ℝ)) * x1N act dact s η γ T (Rw j) Mo t * (1 / Real.sqrt n))
            * ∑ l, d2N act dact dl η T (Rw l) Mo t * y l := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsplit, sub_mul, hI.2.2.2 y j, Fin.sum_univ_castSucc]
    simp only [Fin.coe_castSucc, Fin.val_last]
    set S := ∑ l, d2N act dact dl η T (Rw l) Mo t * y l
    set A := x1N act dact s η γ T (Rw j) Mo t
    have hn1 : (n : ℝ) * (1 / (n : ℝ)) = 1 := by field_simp
    linear_combination (-(η * A * S * (1 / Real.sqrt n * (1 / Real.sqrt n)))) * hn1 + (-(η * A * S)) * hr

end Step

variable (hS : ScaleOK act dact dl s ε η γ T Ws)

include hS in
theorem invN_all : ∀ t ≤ T, invN act dact dl s ε η γ T Ws t
  | 0, _ => invN_zero
  | t + 1, h => invN_succ (invN_all t (Nat.le_of_succ_le h)) hS (Nat.lt_of_succ_le h)

include hS in
/-- **The program is T executed SGD steps of the normalised network**: after t ≤ T steps the executed network's output on
    the training input is the program moment f_t, its first layer is h1_t, its norm output is x1_t, its second layer is
    h2_t, its readout weights are v_t, and the gradients at h2, at x1 and at the norm's input (through the executed norm
    backward) are δh2_t, δx1_t and dA_t. -/
theorem stateN_identity {t : ℕ} (htT : t ≤ T) :
    netOutN act ε (fun _ => γ) (St t).2.1 (St t).1 (St t).2.2 ![1, 0] = Mo (oI T t) ∧
    (∀ i, netH1 (St t).1 ![1, 0] i = h1N act dact s η γ T (Rw i) Mo t) ∧
    (∀ i, netX1 act ε (fun _ => γ) (St t).1 ![1, 0] i = x1N act dact s η γ T (Rw i) Mo t) ∧
    (∀ i, netH2N act ε (fun _ => γ) (St t).2.1 (St t).1 ![1, 0] i = h2N act dact dl η T (Rw i) Mo t) ∧
    (∀ i, (St t).2.2 i = vN act dact dl η T (Rw i) Mo t) ∧
    (∀ i, netDelta2N act dact dl ε (fun _ => γ)
      (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = d2N act dact dl η T (Rw i) Mo t) ∧
    (∀ i, netDx1N act dact dl ε (fun _ => γ)
      (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = dxN act dact s η γ T (Rw i) Mo t) ∧
    (∀ i, netDAN act dact dl ε (fun _ => γ)
      (St t).2.1 (St t).1 (St t).2.2 ![1, 0] i = dAN act dact s η γ T (Rw i) Mo t) ∧
    Ops.meanSquare n (netAN act (St t).1 ![1, 0]) = Mo (muI T t) := by
  have hI := invN_all hS t htT
  exact ⟨invN_out hI hS htT, hI.1, invN_x1 hI hS htT, invN_h2 hI hS htT, hI.2.1, invN_delta2 hI hS htT,
    invN_dx1 hI hS htT, invN_dA hI hS htT, invN_ms hI htT⟩

end Exec

end TensorEngine.Programs.NormNet
