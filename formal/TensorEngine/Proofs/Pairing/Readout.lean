/- Readout pairing (claim `readout_pairing`): for a loss reached from the upstream parameters only through one
   readout `Ops.linear k W`, the readout cotangents' pairing with the first-order feature change is the upstream
   parameters' own loss pairing. -/
import Mathlib.Analysis.Calculus.FDeriv.Pow
import Mathlib.Analysis.InnerProductSpace.Basic
import TensorEngine.OpsReal

namespace TensorEngine.Pairing

open Finset

/-- `Ops.linear k W` as a continuous linear map. -/
noncomputable def linearCLM {n o : ℕ} (k : ℝ) (W : Fin o → Fin n → ℝ) : (Fin n → ℝ) →L[ℝ] (Fin o → ℝ) :=
  ContinuousLinearMap.pi fun i => ∑ j, (k * W i j) • (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ)

theorem linearCLM_apply {n o : ℕ} (k : ℝ) (W : Fin o → Fin n → ℝ) (y : Fin n → ℝ) :
    linearCLM k W y = Ops.linear k W y := by
  ext i
  simp only [linearCLM, ContinuousLinearMap.pi_apply, _root_.sum_apply, smul_apply,
    ContinuousLinearMap.proj_apply, smul_eq_mul, Ops.linear_apply, sum_mul]
  exact sum_congr rfl fun j _ => by ring

variable {ι : Type*} [Fintype ι] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Every path from the parameters `V` to the loss runs through the readout: its cotangents pair with the features'
first-order change as the loss gradient `G` pairs with the parameters' change. -/
theorem readout_pairing_direction {B n o : ℕ} (k : ℝ) (W : Fin o → Fin n → ℝ)
    (x : Fin B → (ι → E) → Fin n → ℝ) (Dx : Fin B → (ι → E) →L[ℝ] (Fin n → ℝ))
    (ℓ : Fin B → (Fin o → ℝ) → ℝ) (ℓ' : Fin B → (Fin o → ℝ) →L[ℝ] ℝ) (g : Fin B → Fin o → ℝ)
    (V G : ι → E) (L' : (ι → E) →L[ℝ] ℝ)
    (hx : ∀ b, HasFDerivAt (x b) (Dx b) V)
    (hℓ : ∀ b, HasFDerivAt (ℓ b) (ℓ' b) (Ops.linear k W (x b V)))
    (hg : ∀ b h, ℓ' b h = ∑ i, g b i * h i)
    (hL : HasFDerivAt (fun V' => ∑ b, ℓ b (Ops.linear k W (x b V'))) L' V)
    (hG : ∀ dV, L' dV = ∑ v, inner ℝ (G v) (dV v)) (dV : ι → E) :
    ∑ b, ∑ i, g b i * Ops.linear k W (Dx b dV) i = ∑ v, inner ℝ (G v) (dV v) := by
  have hcomp : ∀ b, HasFDerivAt (fun V' => ℓ b (Ops.linear k W (x b V')))
      ((ℓ' b).comp ((linearCLM k W).comp (Dx b))) V := by
    intro b
    have h1 : HasFDerivAt (fun V' => linearCLM k W (x b V')) ((linearCLM k W).comp (Dx b)) V :=
      (linearCLM k W).hasFDerivAt.comp V (hx b)
    have h2 : HasFDerivAt (ℓ b) (ℓ' b) (linearCLM k W (x b V)) := by rw [linearCLM_apply]; exact hℓ b
    have h3 := h2.comp V h1
    simpa only [Function.comp_def, linearCLM_apply] using h3
  have hsum := HasFDerivAt.fun_sum (u := univ) fun b _ => hcomp b
  have huniq := hL.unique hsum
  rw [← hG dV, huniq]
  simp only [_root_.sum_apply, ContinuousLinearMap.comp_apply, hg, linearCLM_apply]

/-- The step `dV = -η T(G)`: the pairing is minus the upstream descent pairing, hence at most minus any lower bound
of it. -/
theorem readout_pairing_step {B n o : ℕ} (k : ℝ) (W : Fin o → Fin n → ℝ)
    (x : Fin B → (ι → E) → Fin n → ℝ) (Dx : Fin B → (ι → E) →L[ℝ] (Fin n → ℝ))
    (ℓ : Fin B → (Fin o → ℝ) → ℝ) (ℓ' : Fin B → (Fin o → ℝ) →L[ℝ] ℝ) (g : Fin B → Fin o → ℝ)
    (V G : ι → E) (L' : (ι → E) →L[ℝ] ℝ)
    (hx : ∀ b, HasFDerivAt (x b) (Dx b) V)
    (hℓ : ∀ b, HasFDerivAt (ℓ b) (ℓ' b) (Ops.linear k W (x b V)))
    (hg : ∀ b h, ℓ' b h = ∑ i, g b i * h i)
    (hL : HasFDerivAt (fun V' => ∑ b, ℓ b (Ops.linear k W (x b V'))) L' V)
    (hG : ∀ dV, L' dV = ∑ v, inner ℝ (G v) (dV v)) (η : ι → ℝ) (T : ι → E → E) :
    ∑ b, ∑ i, g b i * Ops.linear k W (Dx b (fun v => -(η v • T v (G v)))) i
        = -∑ v, η v * inner ℝ (G v) (T v (G v)) ∧
      ∀ p : ι → ℝ, (∀ v, p v ≤ η v * inner ℝ (G v) (T v (G v))) →
        ∑ v, p v ≤ -∑ b, ∑ i, g b i * Ops.linear k W (Dx b (fun v => -(η v • T v (G v)))) i := by
  have h := readout_pairing_direction k W x Dx ℓ ℓ' g V G L' hx hℓ hg hL hG fun v => -(η v • T v (G v))
  have h' : ∑ b, ∑ i, g b i * Ops.linear k W (Dx b (fun v => -(η v • T v (G v)))) i
      = -∑ v, η v * inner ℝ (G v) (T v (G v)) := by
    rw [h, ← sum_neg_distrib]
    exact sum_congr rfl fun v _ => by rw [inner_neg_right, inner_smul_right]
  refine ⟨h', fun p hp => ?_⟩
  rw [h', neg_neg]
  exact sum_le_sum fun v _ => hp v

/-- Non-vacuity on a nonlinear feature: one parameter `V`, feature `V²`, readout weight 1, loss `f`, SGD at `V = 1`:
the gradient is 2 and the pairing of the unit-lr step is -4. -/
theorem readout_pairing_witness :
    ∃ (x : Fin 1 → (Fin 1 → ℝ) → Fin 1 → ℝ) (Dx : Fin 1 → (Fin 1 → ℝ) →L[ℝ] (Fin 1 → ℝ))
      (ℓ : Fin 1 → (Fin 1 → ℝ) → ℝ) (ℓ' : Fin 1 → (Fin 1 → ℝ) →L[ℝ] ℝ) (g : Fin 1 → Fin 1 → ℝ)
      (V G : Fin 1 → ℝ) (L' : (Fin 1 → ℝ) →L[ℝ] ℝ),
      (∀ b, HasFDerivAt (x b) (Dx b) V) ∧
      (∀ b, HasFDerivAt (ℓ b) (ℓ' b) (Ops.linear 1 (fun _ _ => (1 : ℝ)) (x b V))) ∧
      (∀ b h, ℓ' b h = ∑ i, g b i * h i) ∧
      HasFDerivAt (fun V' => ∑ b, ℓ b (Ops.linear 1 (fun _ _ => (1 : ℝ)) (x b V'))) L' V ∧
      (∀ dV, L' dV = ∑ v, inner ℝ (G v) (dV v)) ∧
      ∑ b, ∑ i, g b i * Ops.linear 1 (fun _ _ => (1 : ℝ)) (Dx b (fun v => -((1 : ℝ) • G v))) i = -4 := by
  have hsq : HasFDerivAt (fun V' : Fin 1 → ℝ => V' 0 ^ 2)
      ((2 : ℝ) • (ContinuousLinearMap.proj 0 : (Fin 1 → ℝ) →L[ℝ] ℝ)) (fun _ => 1) := by
    have h := (hasFDerivAt_apply (𝕜 := ℝ) (0 : Fin 1) (fun _ : Fin 1 => (1 : ℝ))).pow 2
    convert h using 1
    ext dV
    simp
  refine ⟨fun _ V' _ => V' 0 ^ 2, fun _ => ContinuousLinearMap.pi fun _ => (2 : ℝ) • ContinuousLinearMap.proj 0,
    fun _ f => f 0, fun _ => ContinuousLinearMap.proj 0, fun _ _ => 1, fun _ => 1, fun _ => 2,
    (2 : ℝ) • ContinuousLinearMap.proj 0, fun _ => hasFDerivAt_pi.mpr fun _ => hsq,
    fun _ => hasFDerivAt_apply 0 _, fun b h => by simp, ?_, fun dV => by simp [mul_comm], by simp; norm_num⟩
  simpa using hsq

end TensorEngine.Pairing
