/- The canonical SP net of `Net.lean` is the executed GenX network (the engine's graph) in raw coordinates. -/
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Net
import TensorEngine.Proofs.LearningRateTransfer.SPNet.Regular
import TensorEngine.Proofs.LearningRateTransferSP

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SPNet

variable {φ d : ℝ → ℝ}

open Programs Programs.GenX

variable {n : ℕ}

/-- GenX state (W, U, w). -/
abbrev GState (n : ℕ) := (Fin n → Fin n → ℝ) × (Fin n → Fin 2 → ℝ) × (Fin n → ℝ)

/-- One executed GenX SGD step with the SP rates η/n, η, η·n on U, W, w (lr η on u, A, v). -/
def genxStep (φ d : ℝ → ℝ) (y η : ℝ) (s : GState n) : GState n :=
  (netStepW φ d (fun f => f - y) η s.1 s.2.1 s.2.2 ![1, 0],
   netStepU φ d (fun f => f - y) (η / n) s.1 s.2.1 s.2.2 ![1, 0],
   netStepV φ (fun f => f - y) (η * n) s.1 s.2.1 s.2.2 ![1, 0])

/-- The canonical parameters in GenX's raw gauge. -/
def raw (θ : Par n) : GState n := (SP.rawW θ.A, SP.inputWeights θ.u, SP.rawV θ.v)

/-- Squared loss after T executed SP steps from the Gaussian initialisation. -/
def genxLoss (φ d : ℝ → ℝ) (y : ℝ) (T n : ℕ) (Ws : Idx 3 n → ℝ) (η : ℝ) : ℝ :=
  let s := (genxStep φ d y η)^[T] (raw (init Ws))
  (netOut φ s.1 s.2.1 s.2.2 ![1, 0] - y) ^ 2 / 2

private lemma cast_ne_zero (hn : 0 < n) : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'

private lemma sqrt_ne_zero (hn : 0 < n) : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'

section Forward

variable (hn : 0 < n) (θ : Par n)
include hn

lemma netH2_raw (i : Fin n) :
    netH2 φ (SP.rawW θ.A) (SP.inputWeights θ.u) ![1, 0] i = pre φ θ i := by
  have hs := sqrt_ne_zero hn
  simp only [netH2_apply, SP.inputWeights_h1, SP.rawW, pre, feat]
  simp_rw [mul_assoc]
  rw [← Finset.mul_sum]
  field_simp

lemma netOut_rawW :
    netOut φ (SP.rawW θ.A) (SP.inputWeights θ.u) (SP.rawV θ.v) ![1, 0] = out φ θ := by
  have hn0 := cast_ne_zero hn
  simp only [netOut_apply, netH2_raw hn, SP.rawV, out]
  simp_rw [mul_assoc]
  rw [← Finset.mul_sum]
  field_simp

theorem netOut_raw : netOut φ (raw θ).1 (raw θ).2.1 (raw θ).2.2 ![1, 0] = out φ θ :=
  netOut_rawW hn θ

lemma delta_raw (y : ℝ) (i : Fin n) :
    netDelta2 φ d (fun f => f - y) (SP.rawW θ.A) (SP.inputWeights θ.u) (SP.rawV θ.v) ![1, 0] i
      = n * ((out φ θ - y) * bpre φ d θ i) := by
  simp only [netDelta2, netOut_rawW hn, netH2_raw hn, SP.rawV, bpre]
  ring

end Forward

section Step

variable (hn : 0 < n) (y η : ℝ) (θ : Par n)
include hn

lemma stepW_raw :
    netStepW φ d (fun f => f - y) η (raw θ).1 (raw θ).2.1 (raw θ).2.2 ![1, 0]
      = (raw (step φ d y η θ)).1 := by
  have hn0 := cast_ne_zero hn
  have hs := sqrt_ne_zero hn
  have hs2 := Real.sq_sqrt (Nat.cast_nonneg n)
  funext i j
  simp only [netStepW, netGradW, delta_raw hn θ y, SP.inputWeights_h1, raw, SP.rawW, step, disp, feat]
  field_simp
  rw [hs2]
  ring

lemma stepU_raw :
    netStepU φ d (fun f => f - y) (η / n) (raw θ).1 (raw θ).2.1 (raw θ).2.2 ![1, 0]
      = (raw (step φ d y η θ)).2.1 := by
  have hn0 := cast_ne_zero hn
  have hs := sqrt_ne_zero hn
  funext i j
  simp only [netStepU, netGradU, netDx1_apply, delta_raw hn θ y, SP.inputWeights_h1, raw, SP.rawW, step, disp,
    SP.inputWeights, bin, bpre]
  fin_cases j
  · simp only [Fin.zero_eta, Matrix.cons_val_zero, mul_one]
    have hsum : (∑ l, ↑n * ((out φ θ - y) * (θ.v l * d (pre φ θ l))) * (Real.sqrt n * θ.A l i))
        = (n * Real.sqrt n * (out φ θ - y)) * ∑ l, θ.A l i * (θ.v l * d (pre φ θ l)) := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [hsum]
    field_simp
  · simp

lemma stepV_raw :
    netStepV φ (fun f => f - y) (η * n) (raw θ).1 (raw θ).2.1 (raw θ).2.2 ![1, 0]
      = (raw (step φ d y η θ)).2.2 := by
  have hn0 := cast_ne_zero hn
  funext i
  simp only [netStepV, netGradV, netOut_rawW hn, netH2_raw hn, raw, SP.rawV, step, disp]
  field_simp

theorem genxStep_raw : genxStep φ d y η (raw θ) = raw (step φ d y η θ) := by
  simp only [genxStep, stepW_raw hn, stepU_raw hn, stepV_raw (d := d) hn]

end Step

theorem genxLoss_eq (hn : 0 < n) (y : ℝ) (T : ℕ) (Ws : Idx 3 n → ℝ) (η : ℝ) :
    genxLoss φ d y T n Ws η = resid φ d y η T (init Ws) ^ 2 / 2 := by
  have hit : ∀ k (θ : Par n), (genxStep φ d y η)^[k] (raw θ) = raw ((step φ d y η)^[k] θ) := by
    intro k
    induction k with
    | zero => intro θ; rfl
    | succ k ih =>
      intro θ
      rw [Function.iterate_succ_apply, Function.iterate_succ_apply, genxStep_raw hn, ih]
  simp only [genxLoss, hit, netOut_raw hn, resid]

/-- Coordinates of a parameter family, all continuous. -/
private def CtsPar {P : Type*} [TopologicalSpace P] (θ : P → Par n) : Prop :=
  (∀ j, Continuous fun p => (θ p).u j) ∧ (∀ i j, Continuous fun p => (θ p).A i j) ∧
    ∀ i, Continuous fun p => (θ p).v i

section Continuity

variable {P : Type*} [TopologicalSpace P] {θ : P → Par n}

private lemma ctsPre (hφ : Regular φ d) (h : CtsPar θ) (i : Fin n) : Continuous fun p => pre φ (θ p) i := by
  have hact := hφ.continuous
  obtain ⟨hu, hA, -⟩ := h
  simp only [SPNet.pre, feat]
  fun_prop

private lemma ctsOut (hφ : Regular φ d) (h : CtsPar θ) : Continuous fun p => out φ (θ p) := by
  have hact := hφ.continuous
  have hv := h.2.2
  have hp := ctsPre hφ h
  simp only [SPNet.out]
  fun_prop

private lemma ctsStep (hφ : Regular φ d) (y : ℝ) {η : P → ℝ} (hη : Continuous η) (h : CtsPar θ) :
    CtsPar fun p => step φ d y (η p) (θ p) := by
  have hact := hφ.continuous
  have hd := hφ.continuous_d
  have hp := ctsPre hφ h
  have ho := ctsOut hφ h
  obtain ⟨hu, hA, hv⟩ := h
  refine ⟨fun j => ?_, fun i j => ?_, fun i => ?_⟩
  · simp only [SPNet.step, disp, bin, bpre, feat]
    fun_prop
  · simp only [SPNet.step, disp, bpre, feat]
    fun_prop
  · simp only [SPNet.step, disp]
    fun_prop

private lemma ctsIterate (hφ : Regular φ d) (y : ℝ) {η : P → ℝ} (hη : Continuous η) (h : CtsPar θ) (T : ℕ) :
    CtsPar fun p => (SPNet.step φ d y (η p))^[T] (θ p) := by
  induction T with
  | zero => exact h
  | succ T ih => simpa only [Function.iterate_succ_apply'] using ctsStep hφ y hη ih

private lemma ctsResid (hφ : Regular φ d) (y : ℝ) {η : P → ℝ} (hη : Continuous η) (h : CtsPar θ) (T : ℕ) :
    Continuous fun p => SPNet.resid φ d y (η p) T (θ p) :=
  (ctsOut hφ (ctsIterate hφ y hη h T)).sub continuous_const

end Continuity

theorem continuous_resid (hφ : Regular φ d) (y : ℝ) (T : ℕ) (θ : Par n) : Continuous fun η => resid φ d y η T θ :=
  ctsResid hφ (θ := fun _ => θ) y continuous_id ⟨fun _ => continuous_const,
    fun _ _ => continuous_const, fun _ => continuous_const⟩ T

theorem continuous_genxLoss (hφ : Regular φ d) (y : ℝ) (T n : ℕ) :
    Continuous fun p : (Idx 3 n → ℝ) × ℝ => genxLoss φ d y T n p.1 p.2 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : ∀ p : (Idx 3 0 → ℝ) × ℝ, genxLoss φ d y T 0 p.1 p.2 = y ^ 2 / 2 := by
      intro p
      simp [genxLoss, netOut_apply]
    simp only [this]
    exact continuous_const
  · simp only [genxLoss_eq hn]
    refine (ctsResid hφ (θ := fun p : (Idx 3 n → ℝ) × ℝ => init p.1) y continuous_snd ?_ T).pow 2
      |>.div_const 2
    refine ⟨fun j => ?_, fun i j => ?_, fun i => ?_⟩ <;>
      simp only [init, gaussianColumn, Ops.linear_apply, blk] <;> fun_prop

end TensorEngine.LearningRateTransfer.SPNet

#print axioms TensorEngine.LearningRateTransfer.SPNet.genxLoss_eq
#print axioms TensorEngine.LearningRateTransfer.SPNet.continuous_genxLoss
