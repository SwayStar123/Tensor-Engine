/- The backward recursion is the Fréchet gradient of the executed forward pass. The loss as a function of the stream with
   k blocks remaining, `tailF k` (tailF 0 x = ℓ(⟨v, x⟩/n), tailF (k+1) x = tailF k (blockMap W_(L-k-1) x)), has Fréchet
   gradient `tailG k x` (scaled by n), and along the forward trajectory tailG k (x_(L-k)) = δ_(L-k)/n. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.FDeriv.Mul
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Topology.Algebra.Module.ModuleTopology
import TensorEngine.OpsReal
import TensorEngine.Proofs.ResidualLimit.Net

open Finset

noncomputable section

namespace TensorEngine.Programs.ResNet

/-- h ↦ Σ_i g_i h_i as a continuous linear map. -/
def dotL {n : ℕ} (g : Fin n → ℝ) : (Fin n → ℝ) →L[ℝ] ℝ :=
  ∑ i, g i • (ContinuousLinearMap.proj i : (Fin n → ℝ) →L[ℝ] ℝ)

lemma dotL_apply {n : ℕ} (g h : Fin n → ℝ) : dotL g h = ∑ i, g i * h i := by
  simp [dotL]

/-- The derivative of one executed block at x. -/
def blockD (dact : ℝ → ℝ) (c : ℝ) {n : ℕ} (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    (Fin n → ℝ) →L[ℝ] (Fin n → ℝ) :=
  ContinuousLinearMap.pi fun i => (ContinuousLinearMap.proj i : (Fin n → ℝ) →L[ℝ] ℝ)
    + (c * (1 / Real.sqrt n)) • ∑ j, (W i j * dact (x j)) • (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ)

theorem blockMap_hasFDerivAt {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) (c : ℝ) {n : ℕ}
    (W : Fin n → Fin n → ℝ) (x : Fin n → ℝ) :
    HasFDerivAt (blockMap act c W) (blockD dact c W x) x := by
  unfold blockD
  rw [hasFDerivAt_pi]
  intro i
  have hj : ∀ j, HasFDerivAt (fun x : Fin n → ℝ => act (x j))
      (dact (x j) • (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ)) x :=
    fun j => (hact (x j)).comp_hasFDerivAt x (hasFDerivAt_apply j x)
  have hs : HasFDerivAt (fun x : Fin n → ℝ => ∑ j, W i j * act (x j))
      (∑ j, W i j • (dact (x j) • (ContinuousLinearMap.proj j : (Fin n → ℝ) →L[ℝ] ℝ))) x :=
    HasFDerivAt.fun_sum fun j _ => (hj j).const_mul (W i j)
  have h := (hasFDerivAt_apply i x).add ((hs.mul_const (1 / Real.sqrt n)).const_mul c)
  have hf : (fun x : Fin n → ℝ => blockMap act c W x i)
      = fun x => x i + c * ((∑ j, W i j * act (x j)) * (1 / Real.sqrt n)) := by
    funext x
    simp [blockMap, Ops.residualAdd]
  rw [hf]
  refine h.congr_fderiv ?_
  ext h'
  simp [Finset.mul_sum, Finset.sum_mul, smul_smul, mul_assoc, mul_comm, mul_left_comm]

/-- The loss as a function of the stream with k blocks remaining. -/
def tailF (act : ℝ → ℝ) (c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ℕ → (Fin n → ℝ) → ℝ
  | 0 => fun x => ℓ (Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0)
  | k + 1 => fun x => tailF act c L ℓ W v k (blockMap act c (W (L - (k + 1))) x)

/-- Its gradient (scaled so that the Fréchet derivative is `dotL`). -/
def tailG (act dact dl : ℝ → ℝ) (c : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ℕ → (Fin n → ℝ) → Fin n → ℝ
  | 0 => fun x i => 1 / (n : ℝ) * (dl (Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0) * v i)
  | k + 1 => fun x i => tailG act dact dl c L W v k (blockMap act c (W (L - (k + 1))) x) i
      + c * dact (x i) * Ops.linearT (1 / Real.sqrt n) (W (L - (k + 1)))
          (tailG act dact dl c L W v k (blockMap act c (W (L - (k + 1))) x)) i

theorem tail_hasFDerivAt {act dact dl ℓ : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x)
    (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) (c : ℝ) (L : ℕ) {n : ℕ} (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ∀ (k : ℕ) (x : Fin n → ℝ), HasFDerivAt (tailF act c L ℓ W v k) (dotL (tailG act dact dl c L W v k x)) x
  | 0, x => by
      have hlin : HasFDerivAt (fun x : Fin n → ℝ => Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0)
          (dotL (fun i => v i * (1 / (n : ℝ)))) x := by
        have : (fun x : Fin n → ℝ => Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0)
            = fun x => dotL (fun i => v i * (1 / (n : ℝ))) x := by
          funext x; simp [dotL_apply, Ops.linear_apply]
          rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by ring
        rw [this]
        exact (dotL _).hasFDerivAt
      have h := (hℓ _).comp_hasFDerivAt x hlin
      refine h.congr_fderiv ?_
      ext h'
      simp [dotL_apply, tailG, mul_assoc, Finset.mul_sum, mul_left_comm]
  | k + 1, x => by
      have h1 := tail_hasFDerivAt hact hℓ c L W v k (blockMap act c (W (L - (k + 1))) x)
      have h2 := blockMap_hasFDerivAt hact c (W (L - (k + 1))) x
      have h := HasFDerivAt.comp x h1 h2
      refine h.congr_fderiv ?_
      ext h'
      simp only [ContinuousLinearMap.comp_apply, dotL_apply, blockD, ContinuousLinearMap.pi_apply,
        ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply, ContinuousLinearMap.coe_sum',
        Finset.sum_apply, ContinuousLinearMap.proj_apply, smul_eq_mul, tailG, Ops.linearT_apply]
      simp only [mul_add, add_mul, Finset.sum_add_distrib]
      congr 1
      simp only [Finset.mul_sum, Finset.sum_mul]
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => by ring

end TensorEngine.Programs.ResNet
