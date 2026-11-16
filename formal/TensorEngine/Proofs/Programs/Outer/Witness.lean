/- A nondegenerate NE⊗OR⊤ witness: one matrix W used forward twice, g⁰ = W 1 / √n and g¹ = W h¹ / √n with the outer
   register h¹_α = n⁻¹ Σ_β tanh(g⁰_α g⁰_β), which couples every pair of rows (no function of finitely many moments).
   Its kernels are pseudo-Lipschitz (`kernW_pl`), so `master_oneOrientation` applies to it. -/
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Programs.Outer.Embed
import TensorEngine.Proofs.Programs.Outer.Limit

open Finset

noncomputable section

namespace TensorEngine.Programs.Outer

/-- Orders of the witness: line 1 has one summed row. -/
def ordW (b : ℕ) : ℕ := if b = 1 then 1 else 0

/-- Kernels of the witness: h⁰ = 1, h¹_α = n⁻¹ Σ_β tanh(g⁰_α g⁰_β), 0 beyond. -/
def kernW : Kern ordW := fun b u v =>
  if b = 0 then 1 else if h : 0 < ordW b then Real.tanh (rd u 0 * rd (v ⟨0, h⟩) 0) else 0

lemma abs_rd_le {m : ℕ} (u : Fin m → ℝ) (i : ℕ) : |rd u i| ≤ ‖u‖ := by
  unfold rd
  split_ifs with h
  · exact (Real.norm_eq_abs _).symm.le.trans (norm_le_pi_norm u _)
  · simpa using norm_nonneg u

lemma rd_sub {m : ℕ} (u u' : Fin m → ℝ) (i : ℕ) : rd u i - rd u' i = rd (u - u') i := by
  unfold rd
  split_ifs <;> simp

lemma kernW_pl : KernPL ordW kernW := fun b => by
  by_cases h0 : b = 0
  · exact ⟨0, 0, fun x y => by simp [kernW, h0]⟩
  by_cases h1 : 0 < ordW b
  · refine ⟨1, 1, fun x y => ?_⟩
    simp only [kernW, h0, if_false, dif_pos h1]
    set a := rd x.1 0
    set c := rd (x.2 ⟨0, h1⟩) 0
    set a' := rd y.1 0
    set c' := rd (y.2 ⟨0, h1⟩) 0
    have ha : |a| ≤ ‖x‖ := (abs_rd_le _ _).trans (norm_fst_le x)
    have hc' : |c'| ≤ ‖y‖ := (abs_rd_le _ _).trans ((norm_le_pi_norm y.2 _).trans (norm_snd_le y))
    have hda : |a - a'| ≤ ‖x - y‖ := by
      rw [rd_sub]
      exact (abs_rd_le _ _).trans (norm_fst_le (x - y))
    have hdc : |c - c'| ≤ ‖x - y‖ := by
      rw [rd_sub]
      exact (abs_rd_le _ _).trans ((norm_le_pi_norm (x - y).2 _).trans (norm_snd_le (x - y)))
    have htanh := abs_tanh_sub_le (a * c) (a' * c')
    have : |a * c - a' * c'| ≤ (1 + ‖x‖ + ‖y‖) * ‖x - y‖ := by
      rw [show a * c - a' * c' = a * (c - c') + c' * (a - a') by ring]
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul]
      have := norm_nonneg (x - y)
      nlinarith [abs_nonneg a, abs_nonneg c', abs_nonneg (c - c'), abs_nonneg (a - a')]
    simpa [pow_one, one_mul] using htanh.trans this
  · exact ⟨0, 0, fun x y => by simp [kernW, h0, h1]⟩

/-- Register 1 of the witness is the outer nonlinearity n⁻¹ Σ_β tanh(g⁰_α g⁰_β). -/
lemma reg_kernW_one {n a : ℕ} (G : Fin n → Fin a → ℝ) (ha : 1 ≤ a) (α : Fin n) :
    reg ordW kernW G 1 α = (∑ β, Real.tanh (rd (G α) 0 * rd (G β) 0)) / n := by
  have ho : ordW 1 = 1 := if_pos rfl
  have hr : ∀ γ, rd (row ordW kernW G 1 ha γ) 0 = rd (G γ) 0 := fun γ => by
    rw [rd_of_lt _ (by omega), rd_of_lt _ (by omega)]
    exact Fin.append_left _ _ (0 : Fin 1)
  have e : ∀ β : Fin (ordW 1) → Fin n, kernW 1 (row ordW kernW G 1 ha α) (fun l => row ordW kernW G 1 ha (β l))
      = Real.tanh (rd (G α) 0 * rd (G (β ⟨0, by omega⟩)) 0) := fun β => by
    rw [kernW, if_neg one_ne_zero, dif_pos (by omega), hr, hr]
  rw [reg_of_le ordW kernW G ha α, sum_congr rfl fun β _ => e β,
    sum_fin_one ho (fun γ => Real.tanh (rd (G α) 0 * rd (G γ) 0)), ho, pow_one]

end TensorEngine.Programs.Outer
