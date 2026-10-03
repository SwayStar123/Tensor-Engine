/- The pre-norm stream's forward scale as a function of the depth, for the imposed multiplier c = c0 L^-α, α ∈ [1/2, 1]:
   the limit recursion q_(l+1) = q_l + c² F_ε(q_l) (`preQ`) has, over the whole depth, an increment q_L - s0² that is
   Θ(L^(1-2α)) with explicit constants (the sandwich of `preQ_sandwich` at l = L), so
     α = 1/2 : the increment is Θ(1) (exactly c0² γ²/2 for relu at ε = 0): the stream's scale changes by an O(1) amount;
     α > 1/2 : the increment is O(L^(1-2α)) → 0: the stream keeps its embedding scale, q_L → s0².
   Together with `preQ_bounded` this says the stream is Θ(1) at every α ≥ 1/2, and the L^(1-2α) is the engine's exponent
   (c² L). -/
import TensorEngine.Proofs.PreNormLimit.Depth

open Filter Topology

noncomputable section

namespace TensorEngine.Programs.PreNorm

open TensorEngine.Programs.ResNet (Fsq Fsq_nonneg len_mul_gamma)

section Theta

variable {act : ℝ → ℝ} {ε γ s0 C' C : ℝ}

/-- L (L^-α)² = L^(1-2α). -/
lemma len_sq_eq {L : ℕ} (hL : 1 ≤ L) (α : ℝ) : (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 = (L : ℝ) ^ (1 - 2 * α) := by
  have := len_mul_gamma hL α 1
  linarith

/-- **The increment of the pre-norm stream's mean square over the whole depth is Θ(L^(1-2α))**, with constants:
    c0² C' γ² (s0²/(s0² + ε)) L^(1-2α) ≤ q_L - s0² ≤ c0² C γ² L^(1-2α), for every real α, every L ≥ 1, ε ≥ 0. -/
theorem preQ_increment_theta (hε : 0 ≤ ε) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q)
    (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (hC' : 0 ≤ C') (c0 α : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) * (L : ℝ) ^ (1 - 2 * α)
        ≤ preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2 ∧
      preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2 ≤ c0 ^ 2 * (C * γ ^ 2) * (L : ℝ) ^ (1 - 2 * α) := by
  obtain ⟨h1, h2⟩ := preQ_sandwich (γ := γ) (s0 := s0) hε hlow hup hC' c0 α hL (le_refl L)
  have e := len_sq_eq hL α
  have k1 : c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε))) * (L : ℝ) ^ (1 - 2 * α)
      = (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε)))) := by
    rw [← e]; ring
  have k2 : c0 ^ 2 * (C * γ ^ 2) * (L : ℝ) ^ (1 - 2 * α)
      = (L : ℝ) * ((L : ℝ) ^ (-α)) ^ 2 * (c0 ^ 2 * (C * γ ^ 2)) := by
    rw [← e]; ring
  rw [k1, k2]
  constructor <;> linarith

/-- **α = 1/2: the increment is Θ(1)**, independent of the depth: between c0² C' γ² s0²/(s0² + ε) and c0² C γ². -/
theorem preQ_increment_half (hε : 0 ≤ ε) (hlow : ∀ q, 0 ≤ q → C' * q ≤ Fsq act q)
    (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (hC' : 0 ≤ C') (c0 : ℝ) {L : ℕ} (hL : 1 ≤ L) :
    c0 ^ 2 * (C' * γ ^ 2 * (s0 ^ 2 / (s0 ^ 2 + ε)))
        ≤ preQ act ε γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L - s0 ^ 2 ∧
      preQ act ε γ s0 (c0 * (L : ℝ) ^ (-(1 / 2 : ℝ))) L - s0 ^ 2 ≤ c0 ^ 2 * (C * γ ^ 2) := by
  have h := preQ_increment_theta (γ := γ) (s0 := s0) hε hlow hup hC' c0 (1 / 2) hL
  have e : (1 : ℝ) - 2 * (1 / 2) = 0 := by norm_num
  rw [e, Real.rpow_zero, mul_one, mul_one] at h
  exact h

/-- **α > 1/2: the stream keeps its embedding scale**: q_L → s0² as the depth grows (the increment is
    at most c0² C γ² L^(1-2α) → 0 and q_L ≥ s0²). -/
theorem preQ_tendsto_embedding (hε : 0 ≤ ε) (hup : ∀ q, 0 ≤ q → Fsq act q ≤ C * q) (c0 : ℝ) {α : ℝ}
    (hα : 1 / 2 < α) :
    Tendsto (fun L : ℕ => preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L) atTop (𝓝 (s0 ^ 2)) := by
  have hexp : Tendsto (fun L : ℕ => (L : ℝ) ^ (1 - 2 * α)) atTop (𝓝 0) := by
    have h := (tendsto_rpow_neg_atTop (show 0 < 2 * α - 1 by linarith)).comp tendsto_natCast_atTop_atTop
    refine h.congr fun L => ?_
    simp only [Function.comp]
    congr 1
    ring
  have hupper : Tendsto (fun L : ℕ => s0 ^ 2 + c0 ^ 2 * (C * γ ^ 2) * (L : ℝ) ^ (1 - 2 * α)) atTop
      (𝓝 (s0 ^ 2)) := by
    simpa using (hexp.const_mul (c0 ^ 2 * (C * γ ^ 2))).const_add (s0 ^ 2)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hupper ?_ ?_
  · exact Eventually.of_forall fun L => sq_le_preQ act ε γ s0 _ L
  · filter_upwards [eventually_ge_atTop 1] with L hL
    have h := preQ_upper_fixed (γ := γ) (s0 := s0) hε hup (c0 * (L : ℝ) ^ (-α)) L
    have e := len_sq_eq hL α
    calc preQ act ε γ s0 (c0 * (L : ℝ) ^ (-α)) L
        ≤ s0 ^ 2 + (L : ℝ) * (c0 * (L : ℝ) ^ (-α)) ^ 2 * (C * γ ^ 2) := h
      _ = s0 ^ 2 + c0 ^ 2 * (C * γ ^ 2) * (L : ℝ) ^ (1 - 2 * α) := by
          rw [← e]; ring

/-- relu at ε = 0: q_L - s0² = (c0² γ²/2) L^(1-2α) EXACTLY (s0 ≠ 0), for every depth and every α. -/
theorem preQ_relu_increment (γ s0 c0 α : ℝ) (hs0 : s0 ≠ 0) {L : ℕ} (hL : 1 ≤ L) :
    preQ Ops.relu 0 γ s0 (c0 * (L : ℝ) ^ (-α)) L - s0 ^ 2 = c0 ^ 2 * γ ^ 2 / 2 * (L : ℝ) ^ (1 - 2 * α) := by
  rw [preQ_relu_eps0 γ s0 _ hs0 L]
  have e := len_sq_eq hL α
  rw [← e]
  ring

end Theta

end TensorEngine.Programs.PreNorm
