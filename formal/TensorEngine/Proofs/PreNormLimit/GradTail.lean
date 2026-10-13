/- The backward recursion of the executed PRE-NORM residual network is the gradient of the loss: the tail loss.

   The loss as a function of the stream with k blocks remaining, `tailF k` (tailF 0 x = ℓ(⟨v, x⟩/n),
   tailF (k+1) x = tailF k (blockMap W_(L-k-1) x), the block containing the executed RMSNorm in its branch), has gradient
   `tailG k x` (scaled by n): in the PATH form `tail_hasDerivAt`, along every path p with coordinatewise derivative w at 0,
   d/dt tailF k (p t) = Σ_j tailG k (p 0) j · w_j. (A path version avoids building a Fréchet derivative of the norm; its
   Jacobian along a path is `NormNet.hasDerivAt_rmsGain_path`.) Along the forward trajectory tailG k (x_(L-k)) = δ_(L-k)/n
   (`Grad.lean`). All results need 0 < ε (so ms + ε > 0). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.PreNormLimit.Net
import TensorEngine.Proofs.NormLimit.NetGrad

open Finset

noncomputable section

namespace TensorEngine.Programs.PreNorm

variable {n : ℕ}

/-- The loss as a function of the stream with k blocks remaining. -/
def tailF (act : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (ℓ : ℝ → ℝ) (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ℕ → (Fin n → ℝ) → ℝ
  | 0 => fun x => ℓ (Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0)
  | k + 1 => fun x => tailF act ε γ c L ℓ W v k (blockMap act ε γ c (W (L - (k + 1))) x)

/-- Its gradient (scaled by n): the previous gradient at the next stream, plus the executed norm backward of the
    branch gradient. -/
def tailG (act dact dl : ℝ → ℝ) (ε γ c : ℝ) (L : ℕ) (W : ℕ → Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ℕ → (Fin n → ℝ) → Fin n → ℝ
  | 0 => fun x i => 1 / (n : ℝ) * (dl (Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) x 0) * v i)
  | k + 1 => fun x i =>
      tailG act dact dl ε γ c L W v k (blockMap act ε γ c (W (L - (k + 1))) x) i
        + Ops.rmsnormGainVjp ε (fun _ => γ)
            (branchGrad dact ε γ c (W (L - (k + 1))) x
              (tailG act dact dl ε γ c L W v k (blockMap act ε γ c (W (L - (k + 1))) x))) x i

/-- The derivative of the executed norm `nz` at x in direction w (the Jacobian of `Ops.rmsnormGain`):
    γ (w_j / r − x_j (Σ x w) / (n r³)), r = sqrt(ms(x) + ε). -/
def nzD (ε γ : ℝ) (x w : Fin n → ℝ) (j : Fin n) : ℝ :=
  γ * (w j / Real.sqrt (Ops.meanSquare n x + ε)
    - x j * (∑ k, x k * w k) / (n * Real.sqrt (Ops.meanSquare n x + ε) ^ 3))

/-- The Jacobian of the norm is the transpose of the executed norm backward: Σ_j b_j (J w)_j = Σ_j w_j (Jᵀ b)_j, with
    Jᵀ b = `Ops.rmsnormGainVjp ε γ b x`. -/
lemma nzD_adjoint (ε γ : ℝ) (b w x : Fin n → ℝ) :
    ∑ j, b j * nzD ε γ x w j = ∑ j, w j * Ops.rmsnormGainVjp ε (fun _ => γ) b x j := by
  set r := Real.sqrt (Ops.meanSquare n x + ε) with hr
  have hL : ∑ j, b j * nzD ε γ x w j
      = γ / r * (∑ j, b j * w j) - γ * (∑ k, x k * w k) * (∑ j, b j * x j) / (n * r ^ 3) := by
    simp only [nzD, mul_sub, Finset.sum_sub_distrib]
    congr 1
    · rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    · rw [Finset.mul_sum, Finset.sum_div]
      exact Finset.sum_congr rfl fun j _ => by ring
  have hR : ∑ j, w j * Ops.rmsnormGainVjp ε (fun _ => γ) b x j
      = γ / r * (∑ j, b j * w j) - γ * (∑ k, x k * w k) * (∑ j, b j * x j) / (n * r ^ 3) := by
    simp only [Ops.rmsnormGainVjp, Ops.rmsnormVjp_apply, mul_sub, Finset.sum_sub_distrib]
    have e1 : ∑ j, w j * (b j * γ / r) = γ / r * ∑ j, b j * w j := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    have e2 : ∑ j, w j * (x j * (∑ k, b k * γ * x k) / (n * r ^ 3))
        = γ * (∑ k, x k * w k) * (∑ j, b j * x j) / (n * r ^ 3) := by
      have h1 : ∑ k, b k * γ * x k = γ * ∑ j, b j * x j := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [h1]
      have h2 : ∑ j, w j * (x j * (γ * ∑ j, b j * x j) / (n * r ^ 3))
          = (∑ k, x k * w k) * (γ * ∑ j, b j * x j) / (n * r ^ 3) := by
        rw [Finset.sum_mul, Finset.sum_div]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [h2]
      ring
    rw [e1, e2]
  rw [hL, hR]

/-- One executed block along a path: coordinate i of `blockMap (p t)` has derivative
    w_i + c (Σ_j W_ij act'(nz(p 0)_j) (J w)_j)/√n at 0, for 0 < ε. -/
lemma blockMap_hasDerivAt_path {act dact : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x) {ε : ℝ} (hε : 0 < ε)
    (γ c : ℝ) (W : Fin n → Fin n → ℝ) (p : ℝ → Fin n → ℝ) (w : Fin n → ℝ)
    (hp : ∀ j, HasDerivAt (fun t => p t j) (w j) 0) (i : Fin n) :
    HasDerivAt (fun t => blockMap act ε γ c W (p t) i)
      (w i + c * ((∑ j, W i j * (dact (nz ε γ (p 0) j) * nzD ε γ (p 0) w j)) * (1 / Real.sqrt n))) 0 := by
  have hn : 0 < n := Fin.pos i
  have hpos : 0 < Ops.meanSquare n (p 0) + ε := by
    have := Ops.meanSquare_nonneg n (p 0)
    linarith
  have hj : ∀ j, HasDerivAt (fun t => act (nz ε γ (p t) j)) (dact (nz ε γ (p 0) j) * nzD ε γ (p 0) w j) 0 := by
    intro j
    have h1 : HasDerivAt (fun t => nz ε γ (p t) j) (nzD ε γ (p 0) w j) 0 :=
      NormNet.hasDerivAt_rmsGain_path hn ε γ p w hp hpos j
    exact (hact (nz ε γ (p 0) j)).comp_of_eq 0 h1 rfl
  have hs : HasDerivAt (fun t => ∑ j, W i j * act (nz ε γ (p t) j))
      (∑ j, W i j * (dact (nz ε γ (p 0) j) * nzD ε γ (p 0) w j)) 0 :=
    HasDerivAt.fun_sum fun j _ => (hj j).const_mul (W i j)
  have h := (hp i).add ((hs.mul_const (1 / Real.sqrt n)).const_mul c)
  have hf : (fun t => blockMap act ε γ c W (p t) i)
      = fun t => p t i + c * ((∑ j, W i j * act (nz ε γ (p t) j)) * (1 / Real.sqrt n)) := by
    funext t
    simp [blockMap, Ops.residualAdd, Ops.linear_apply]
  rw [hf]
  exact h

/-- The tail loss along a path: d/dt tailF k (p t) = Σ_j tailG k (p 0) j · w_j, for 0 < ε, act differentiable with
    derivative dact, ℓ differentiable with derivative dl. -/
theorem tail_hasDerivAt {act dact dl ℓ : ℝ → ℝ} (hact : ∀ x, HasDerivAt act (dact x) x)
    (hℓ : ∀ f, HasDerivAt ℓ (dl f) f) {ε : ℝ} (hε : 0 < ε) (γ c : ℝ) (L : ℕ) (W : ℕ → Fin n → Fin n → ℝ)
    (v : Fin n → ℝ) :
    ∀ (k : ℕ) (p : ℝ → Fin n → ℝ) (w : Fin n → ℝ), (∀ j, HasDerivAt (fun t => p t j) (w j) 0) →
      HasDerivAt (fun t => tailF act ε γ c L ℓ W v k (p t))
        (∑ j, tailG act dact dl ε γ c L W v k (p 0) j * w j) 0
  | 0, p, w, hp => by
      have hlin : HasDerivAt (fun t => Ops.linear (1 / (n : ℝ)) (fun _ : Fin 1 => v) (p t) 0)
          ((∑ j, v j * w j) * (1 / (n : ℝ))) 0 := by
        simp only [Ops.linear_apply]
        exact (HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hp j).const_mul (v j)).mul_const _
      have h := (hℓ _).comp_of_eq 0 hlin rfl
      refine h.congr_deriv ?_
      simp only [tailG, Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by ring
  | k + 1, p, w, hp => by
      set m := L - (k + 1) with hm
      set x := p 0 with hx
      set q : ℝ → Fin n → ℝ := fun t => blockMap act ε γ c (W m) (p t) with hq
      set w' : Fin n → ℝ := fun i =>
        w i + c * ((∑ j, W m i j * (dact (nz ε γ x j) * nzD ε γ x w j)) * (1 / Real.sqrt n)) with hw'
      have hqd : ∀ i, HasDerivAt (fun t => q t i) (w' i) 0 := fun i =>
        blockMap_hasDerivAt_path hact hε γ c (W m) p w hp i
      have h := tail_hasDerivAt hact hℓ hε γ c L W v k q w' hqd
      refine h.congr_deriv ?_
      -- g = tailG k (q 0), the gradient arriving at the block output
      set g := tailG act dact dl ε γ c L W v k (q 0) with hg
      have hq0 : q 0 = blockMap act ε γ c (W m) x := rfl
      -- Σ_i g_i w'_i = Σ_i g_i w_i + Σ_j b_j (J w)_j with b = branchGrad
      have hb : ∑ i, g i * (c * ((∑ j, W m i j * (dact (nz ε γ x j) * nzD ε γ x w j)) * (1 / Real.sqrt n)))
          = ∑ j, branchGrad dact ε γ c (W m) x g j * nzD ε γ x w j := by
        simp only [branchGrad, Ops.linearT_apply, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by ring
      have hsum : ∑ i, g i * w' i = ∑ i, g i * w i + ∑ j, branchGrad dact ε γ c (W m) x g j * nzD ε γ x w j := by
        rw [← hb, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl fun i _ => by simp only [hw']; ring
      have hnew : ∑ j, tailG act dact dl ε γ c L W v (k + 1) x j * w j
          = ∑ i, g i * w i + ∑ j, w j * Ops.rmsnormGainVjp ε (fun _ => γ)
              (branchGrad dact ε γ c (W m) x g) x j := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun j _ => ?_
        simp only [tailG, hg, hq0]
        ring
      rw [hnew, ← nzD_adjoint, ← hsum]

end TensorEngine.Programs.PreNorm
