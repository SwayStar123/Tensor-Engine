/- A concrete network for `MlpStep.lean` / `MlpNet.lean`: act = tanh (act' = 1 − tanh²) and the logistic loss
   ℓ(f) = log(1 + e^(−f)) (ℓ'(f) = −(1 + e^f)⁻¹), or the squared loss ℓ(f) = (f − y)²/2 with y ≠ 0. Every hypothesis of
   `mlp_step_limit` and of the gradient theorems is discharged (`tanh_logistic_hyps`), and the EXECUTED network's
   output after one μP SGD step converges in probability to its limit (`tanh_logistic_out_after_limit`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

/-- A function with a bounded derivative is Lipschitz. -/
lemma lip_of_deriv {g g' : ℝ → ℝ} (hg : ∀ x, HasDerivAt g (g' x) x) {C : ℝ} (hC : 0 ≤ C)
    (hb : ∀ x, |g' x| ≤ C) : Lip g := by
  refine ⟨C, hC, fun x y => ?_⟩
  have hd : Differentiable ℝ g := fun x => (hg x).differentiableAt
  have hl := lipschitzWith_of_nnnorm_deriv_le (C := C.toNNReal) hd fun x => by
    rw [(hg x).deriv]
    exact NNReal.coe_le_coe.1 (by rw [coe_nnnorm, Real.coe_toNNReal C hC, Real.norm_eq_abs]; exact hb x)
  have := hl.dist_le_mul x y
  rw [Real.coe_toNNReal C hC, Real.dist_eq, Real.dist_eq] at this
  exact this

/-! ### tanh -/

/-- tanh' = 1 − tanh². -/
lemma hasDerivAt_tanh (x : ℝ) : HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x := by
  have hc : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hc
  have hf : (Real.sinh / Real.cosh) = Real.tanh := funext fun y => by
    rw [Pi.div_apply, Real.tanh_eq_sinh_div_cosh]
  rw [hf] at h
  convert h using 1
  rw [Real.tanh_eq_sinh_div_cosh, div_pow]
  field_simp

lemma tanh_sq_le_one (x : ℝ) : Real.tanh x ^ 2 ≤ 1 := by
  have := Real.abs_tanh_lt_one x
  nlinarith [abs_nonneg (Real.tanh x), sq_abs (Real.tanh x)]

lemma abs_dtanh_le_one (x : ℝ) : |1 - Real.tanh x ^ 2| ≤ 1 := by
  have h1 := tanh_sq_le_one x
  have h2 : 0 ≤ Real.tanh x ^ 2 := sq_nonneg _
  rw [abs_le]
  constructor <;> linarith

/-- (1 − tanh²)' = −2 tanh (1 − tanh²). -/
lemma hasDerivAt_dtanh (x : ℝ) :
    HasDerivAt (fun y => 1 - Real.tanh y ^ 2) (-(2 * Real.tanh x * (1 - Real.tanh x ^ 2))) x := by
  have h := ((hasDerivAt_tanh x).pow 2).const_sub 1
  convert h using 1
  push_cast
  ring

lemma lip_tanh : Lip Real.tanh :=
  lip_of_deriv hasDerivAt_tanh zero_le_one abs_dtanh_le_one

lemma lip_dtanh : Lip fun y => 1 - Real.tanh y ^ 2 :=
  lip_of_deriv hasDerivAt_dtanh zero_le_two fun x => by
    have h1 : |Real.tanh x| ≤ 1 := (Real.abs_tanh_lt_one x).le
    have h2 := abs_dtanh_le_one x
    rw [abs_neg, abs_mul, abs_mul, abs_two]
    nlinarith [abs_nonneg (Real.tanh x), abs_nonneg (1 - Real.tanh x ^ 2)]

lemma tanh_ne_zero_somewhere : ∃ x, Real.tanh x ≠ 0 :=
  ⟨1, fun h => one_ne_zero (Real.tanh_injective (h.trans Real.tanh_zero.symm))⟩

lemma dtanh_ne_zero_somewhere : ∃ y, 1 - Real.tanh y ^ 2 ≠ 0 := ⟨0, by simp⟩

/-! ### The logistic loss -/

lemma hasDerivAt_logistic (f : ℝ) : HasDerivAt logistic (dlogistic f) f := by
  have hpos : 0 < 1 + Real.exp (-f) := by positivity
  have h := (((Real.hasDerivAt_exp (-f)).comp f (hasDerivAt_neg f)).const_add 1).log hpos.ne'
  simp only [Function.comp_def] at h
  unfold logistic dlogistic
  convert h using 1
  have h1 : 0 < 1 + Real.exp f := by positivity
  have h2 : 0 < Real.exp f := Real.exp_pos f
  rw [Real.exp_neg]
  field_simp
  ring

lemma hasDerivAt_dlogistic (f : ℝ) :
    HasDerivAt dlogistic (Real.exp f / (1 + Real.exp f) ^ 2) f := by
  have hpos : 0 < 1 + Real.exp f := by positivity
  have h := (((Real.hasDerivAt_exp f).const_add 1).inv hpos.ne').neg
  unfold dlogistic
  convert h using 1
  ring

lemma lip_dlogistic : Lip dlogistic :=
  lip_of_deriv hasDerivAt_dlogistic zero_le_one fun f => by
    have he := Real.exp_pos f
    rw [abs_of_nonneg (by positivity), div_le_one (by positivity)]
    nlinarith

lemma dlogistic_zero : dlogistic 0 ≠ 0 := by
  unfold dlogistic
  norm_num

lemma dlogistic_ne_zero (f : ℝ) : dlogistic f ≠ 0 := by
  unfold dlogistic
  have : 0 < 1 + Real.exp f := by positivity
  exact neg_ne_zero.2 (inv_ne_zero this.ne')

/-- The squared loss with target y: ℓ'(f) = f − y is Lipschitz, and ℓ'(0) ≠ 0 iff y ≠ 0. -/
lemma squared_loss_hyps (y : ℝ) (hy : y ≠ 0) :
    (∀ f, HasDerivAt (fun f => (f - y) ^ 2 / 2) (f - y) f) ∧ Lip (fun f => f - y) ∧ (fun f => f - y) 0 ≠ 0 := by
  refine ⟨fun f => ?_, ⟨1, zero_le_one, fun a b => by simp⟩, by simpa using hy⟩
  have e : (fun f => (f - y) ^ 2 / 2) = fun x => (x - y) * (x - y) / 2 := funext fun x => by ring
  rw [e]
  have h := (((hasDerivAt_id' f).sub_const y).mul ((hasDerivAt_id' f).sub_const y)).div_const 2
  convert h using 1
  ring

/-! ### The hypotheses are satisfiable, and the executed network converges -/

/-- tanh with the logistic loss satisfies every hypothesis of `mlp_step_limit` and of the gradient theorems. -/
theorem tanh_logistic_hyps :
    (∀ x, HasDerivAt Real.tanh (1 - Real.tanh x ^ 2) x) ∧ (∀ f, HasDerivAt logistic (dlogistic f) f) ∧
    Lip Real.tanh ∧ Lip (fun y => 1 - Real.tanh y ^ 2) ∧ Lip dlogistic ∧ (∃ x, Real.tanh x ≠ 0) ∧
    (∃ y, 1 - Real.tanh y ^ 2 ≠ 0) ∧ dlogistic 0 ≠ 0 :=
  ⟨hasDerivAt_tanh, hasDerivAt_logistic, lip_tanh, lip_dtanh, lip_dlogistic, tanh_ne_zero_somewhere,
    dtanh_ne_zero_somewhere, dlogistic_zero⟩

section

variable {act dact dl : ℝ → ℝ} (ρ s η : ℝ)

/-- **One μP SGD step of an MLP with an n x n hidden matrix, in the limit.** For act, act', ℓ' Lipschitz with
    act ≢ 0, act' ≢ 0 and ℓ'(0) ≠ 0 (tanh, gelu, silu; logistic loss, squared loss with target y ≠ 0; the limit output
    at initialisation is 0, `mlp_m4_zero`), the program is nondegenerate, so every
    pseudo-Lipschitz average of its seven G-vars (e.g. the first-layer feature change on ξ̄,
    h̄1' − h̄1 = −η ρ g5 act'(g0)) and each of its moments (f, ms(δh2), ⟨act(h1), act(h̄1')⟩_n, and the output after
    the step f') converge in probability to their limits. -/
theorem mlp_step_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    NonDegenerateG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 ∧
    (∀ (f : (Fin 7 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |(∑ i, f (gvarsT mlpMat mlpTr
          (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws i)) / n
        - ∫ ξ, f (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ)
          ∂(stdPi 7)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ 7, ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |momF (mlpPsi act dact dl ρ s η)
        (gvarsT mlpMat mlpTr (xM (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η)) n 7 Ws) b
        - ∫ ξ, mlpPsi act dact dl ρ s η b
            (fun c : Fin b => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η)
              (mlpPsi act dact dl ρ s η) 7 b) 4 c c)
            (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) b
              (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 b) ξ)
          ∂(stdPi b)|}) atTop (𝓝 0)) := by
  have hφ := jointPL_mlpPhi ρ s η ha hd hl
  have hψ := jointPL_mlpPsi ρ s η ha hd hl
  have hND := mlp_nonDegenerate ρ s η ha hd hl hact hdact hdl
  exact ⟨hND, netsorGenM_master mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND,
    fun b hb => netsorGenM_moments mlpMat mlpTr (fun _ => 1) hφ hψ 7 hND hb⟩

end

section Exec

variable {act dact dl : ℝ → ℝ} (ρ s η : ℝ)

/-- **The executed network's output after one μP SGD step converges in probability** to the limit moment m*_7
    (weights: U = [A1/√n, B1/√n], W, v = C1/√n from the iid N(0, 1) matrices; any act, act', ℓ' satisfying the
    hypotheses of `mlp_step_limit`). -/
theorem out_after_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |netOut act
        (netStepW act dact dl η (blk Ws 3) (mlpNetU (mlpG act dact dl ρ s η Ws))
          (mlpNetV (mlpG act dact dl ρ s η Ws)) ![1, 0])
        (netStepU act dact dl η (blk Ws 3) (mlpNetU (mlpG act dact dl ρ s η Ws))
          (mlpNetV (mlpG act dact dl ρ s η Ws)) ![1, 0])
        (netStepV act dl η (blk Ws 3) (mlpNetU (mlpG act dact dl ρ s η Ws))
          (mlpNetV (mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s]
      - ∫ ξ, mlpPsi act dact dl ρ s η 7
          (fun c : Fin 7 => pg (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η)
            (mlpPsi act dact dl ρ s η) 7 7) 4 c c)
          (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ)
        ∂(stdPi 7)|}) atTop (𝓝 0) := by
  intro ε hε
  have h := (mlp_step_limit ρ s η ha hd hl hact hdact hdl).2.2 7 le_rfl ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  rw [net_out_after]
  rfl

/-- The first-layer feature change on x̄ after the step, h̄1' − h̄1 = −η ρ g5 act'(g0): its mean square converges in
    probability to E (η ρ Z5 act'(Z0))². -/
theorem feature_change_limit (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hact : ∃ x, act x ≠ 0)
    (hdact : ∃ y, dact y ≠ 0) (hdl : dl 0 ≠ 0) :
    ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |(∑ i, (netH1 (netStepU act dact dl η (blk Ws 3)
          (mlpNetU (mlpG act dact dl ρ s η Ws)) (mlpNetV (mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s] i
        - netH1 (mlpNetU (mlpG act dact dl ρ s η Ws)) ![ρ, s] i) ^ 2) / n
      - ∫ ξ, (η * ρ * zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ 5
          * dact (zG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi act dact dl ρ s η) (mlpPsi act dact dl ρ s η) 7 7) ξ 0)) ^ 2
        ∂(stdPi 7)|}) atTop (𝓝 0) := by
  intro ε hε
  have hF : Plx fun u : Fin 7 → ℝ => (η * ρ * u 5 * dact (u 0)) ^ 2 := by
    have h1 := (((plx_const η).mul (plx_const ρ)).mul (plx_coord (5 : Fin 7))).mul ((plx_coord (0 : Fin 7)).comp hd)
    simpa only [sq] using h1.mul h1
  obtain ⟨L, p, hpl⟩ := hF.pl
  have h := (mlp_step_limit ρ s η ha hd hl hact hdact hdl).2.1 _ L p hpl ε hε
  refine h.congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq]
  have hstep := net_step_eq_program act dact dl ρ s η Ws
  have hsq : ∀ i, (hbarNew dact ρ s η (mlpG act dact dl ρ s η Ws i 0) (mlpG act dact dl ρ s η Ws i 1)
        (mlpG act dact dl ρ s η Ws i 5)
      - (ρ * mlpG act dact dl ρ s η Ws i 0 + s * mlpG act dact dl ρ s η Ws i 1)) ^ 2
      = (η * ρ * mlpG act dact dl ρ s η Ws i 5 * dact (mlpG act dact dl ρ s η Ws i 0)) ^ 2 := fun i => by
    unfold hbarNew
    ring
  have hsum : (∑ i, (netH1 (netStepU act dact dl η (blk Ws 3)
          (mlpNetU (mlpG act dact dl ρ s η Ws)) (mlpNetV (mlpG act dact dl ρ s η Ws)) ![1, 0]) ![ρ, s] i
        - netH1 (mlpNetU (mlpG act dact dl ρ s η Ws)) ![ρ, s] i) ^ 2)
      = ∑ i, (η * ρ * mlpG act dact dl ρ s η Ws i 5 * dact (mlpG act dact dl ρ s η Ws i 0)) ^ 2 :=
    Finset.sum_congr rfl fun i _ => by rw [hstep.2.2.2.2.2.1 i, hstep.2.1 i, hsq i]
  rw [hsum]
  rfl

end Exec

/-- The concrete network (tanh, logistic loss): the executed output after one μP SGD step converges. -/
theorem tanh_logistic_out_after_limit (ρ s η : ℝ) :
    ∀ ε > 0, Tendsto (fun n => matsLaw 5 n {Ws | ε ≤ |netOut Real.tanh
        (netStepW Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η (blk Ws 3)
          (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
          (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0])
        (netStepU Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic η (blk Ws 3)
          (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
          (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0])
        (netStepV Real.tanh dlogistic η (blk Ws 3)
          (mlpNetU (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws))
          (mlpNetV (mlpG Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η Ws)) ![1, 0]) ![ρ, s]
      - ∫ ξ, mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η 7
          (fun c : Fin 7 => pg (thetaStarG mlpMat mlpTr (fun _ => 1)
            (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η)
            (mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η) 7 7) 4 c c)
          (zG mlpMat mlpTr (fun _ => 1) (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η) 7
            (thetaStarG mlpMat mlpTr (fun _ => 1) (mlpPhi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η)
              (mlpPsi Real.tanh (fun y => 1 - Real.tanh y ^ 2) dlogistic ρ s η) 7 7) ξ)
        ∂(stdPi 7)|}) atTop (𝓝 0) :=
  out_after_limit ρ s η lip_tanh lip_dtanh lip_dlogistic tanh_ne_zero_somewhere dtanh_ne_zero_somewhere
    dlogistic_zero

end TensorEngine.Programs.GenX
