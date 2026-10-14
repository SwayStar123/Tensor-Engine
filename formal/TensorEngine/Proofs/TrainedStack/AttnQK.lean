/- The attention sublayer's two score feature maps and their constants (`FeatG`, `FeatS`): the identity (plain attention,
   ρ = 1, μ = 0) and QK-norm (`qkNorm`: the shipped `rmsnormGain` on every head's D coordinates, with one gain vector over
   the head dimension shared by the heads, as `deep_transformer`'s `q_norm` / `k_norm`). With ε > 0 and the gain at most Γ
   QK-norm has ρ = Γ/√ε (RMSNorm is 1/√ε-Lipschitz and maps 0 to 0), and a gain step of entries at most δ has μ = δ/√ε. -/
import TensorEngine.Proofs.TrainedStack.AttnSub

open Finset

namespace TensorEngine.Rules.TrainedDeep

open Ops

variable {n H D : ℕ}

theorem featG_id : FeatG n id 1 :=
  ⟨fun x => by simp, fun x y => by simp⟩

theorem featS_id : FeatS n id id 0 :=
  fun x => by simp [ms_zero']

/-- QK-norm: every head's D coordinates through `rmsnormGain eps γ`. -/
noncomputable def qkNorm (e : Fin n ≃ Fin H × Fin D) (eps : ℝ) (γ : Fin D → ℝ) (x : Fin n → ℝ) : Fin n → ℝ :=
  fun a => rmsnormGain eps γ (slice e x (e a).1) (e a).2

theorem slice_qkNorm (e : Fin n ≃ Fin H × Fin D) (eps : ℝ) (γ : Fin D → ℝ) (x : Fin n → ℝ) (h : Fin H) :
    slice e (qkNorm e eps γ x) h = rmsnormGain eps γ (slice e x h) := by
  funext o; simp [slice, qkNorm]

/-- Per-head bounds give the mean-square bound: if Σ_o (u_h)_o² ≤ C Σ_o (v_h)_o² for every head h, ms u ≤ C ms v. -/
theorem ms_le_of_heads (e : Fin n ≃ Fin H × Fin D) (u v : Fin n → ℝ) (C : ℝ)
    (hh : ∀ h, ∑ o, slice e u h o ^ 2 ≤ C * ∑ o, slice e v h o ^ 2) : ms n u ≤ C * ms n v := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [ms, meanSquare_eq]
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : (n : ℝ) * ms n u ≤ n * (C * ms n v) := by
    rw [← sum_sq_eq, mul_left_comm, ← sum_sq_eq, sum_heads e, sum_heads e (fun a => v a ^ 2), Finset.mul_sum]
    exact Finset.sum_le_sum fun h _ => (by simpa [slice] using hh h)
  exact le_of_mul_le_mul_left hs hnR

theorem rmsnormGain_zero (eps : ℝ) (γ : Fin D → ℝ) : rmsnormGain eps γ (fun _ => 0) = fun _ => 0 := by
  funext o; simp [rmsnormGain, rmsnorm]

/-- **QK-norm's feature constant**: ε > 0 and |γ| ≤ Γ give ρ = Γ/√ε. -/
theorem featG_qkNorm (e : Fin n ≃ Fin H × Fin D) {eps : ℝ} (heps : 0 < eps) {γ : Fin D → ℝ} {Γ : ℝ}
    (hγ : ∀ o, |γ o| ≤ Γ) : FeatG n (qkNorm e eps γ) (Γ / Real.sqrt eps) := by
  have hρ : (Γ / Real.sqrt eps) ^ 2 = Γ ^ 2 / eps := by rw [div_pow, Real.sq_sqrt heps.le]
  have lip : ∀ x y : Fin n → ℝ, ms n (fun a => qkNorm e eps γ x a - qkNorm e eps γ y a)
      ≤ (Γ / Real.sqrt eps) ^ 2 * ms n (fun a => x a - y a) := fun x y => by
    rw [hρ]
    refine ms_le_of_heads e _ _ _ fun h => ?_
    have hx := slice_qkNorm e eps γ x h
    have hy := slice_qkNorm e eps γ y h
    simp only [← slice_sub, hx, hy]
    rw [sum_sq_eq, sum_sq_eq, ← mul_assoc, mul_comm (Γ ^ 2 / eps), mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
    exact ms_rmsnormGain_lip D eps heps γ _ _ Γ hγ
  refine ⟨fun x => ?_, lip⟩
  have h := lip x (fun _ => 0)
  have e0 : qkNorm e eps γ (fun _ => 0) = fun _ => 0 := by
    funext a; simp [qkNorm, slice, rmsnormGain, rmsnorm]
  simpa [e0] using h

/-- **QK-norm's step**: a gain step of entries at most δ moves the feature by μ = δ/√ε. -/
theorem featS_qkNorm (e : Fin n ≃ Fin H × Fin D) {eps : ℝ} (heps : 0 < eps) {γ γ' : Fin D → ℝ} {δ : ℝ}
    (hδ : ∀ o, |γ' o - γ o| ≤ δ) : FeatS n (qkNorm e eps γ) (qkNorm e eps γ') (δ / Real.sqrt eps) := by
  intro x
  rw [div_pow, Real.sq_sqrt heps.le]
  refine ms_le_of_heads e _ _ _ fun h => ?_
  simp only [← slice_sub, slice_qkNorm]
  rw [sum_sq_eq, sum_sq_eq, ← mul_assoc, mul_comm (δ ^ 2 / eps), mul_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  have e1 : (fun o => rmsnormGain eps γ' (slice e x h) o - rmsnormGain eps γ (slice e x h) o)
      = fun o => rmsnorm eps (slice e x h) o * (γ' o - γ o) := by
    funext o; simp only [rmsnormGain]; ring
  rw [e1]
  have h1 := TrainedAttn.ms_mul_le D (rmsnorm eps (slice e x h)) (fun o => γ' o - γ o) δ hδ
  have h2 := ms_rmsnorm_lip D eps heps (slice e x h) (fun _ => 0)
  have e0 : rmsnorm eps (fun _ : Fin D => (0 : ℝ)) = fun _ => 0 := by funext o; simp [rmsnorm]
  simp only [e0, sub_zero] at h2
  calc _ ≤ δ ^ 2 * ms D (rmsnorm eps (slice e x h)) := h1
    _ ≤ δ ^ 2 * (ms D (slice e x h) / eps) := mul_le_mul_of_nonneg_left (by simpa using h2) (sq_nonneg δ)
    _ = _ := by ring

end TensorEngine.Rules.TrainedDeep
