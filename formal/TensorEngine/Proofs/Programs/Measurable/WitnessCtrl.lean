/- A program covered by `netsor_controlled_master_rate` and not polynomially bounded.

   φ_0 = 1 and φ_k(u) = e^{|u_0|} (k ≥ 1), test ψ(u) = e^{|u_1|}: Borel and controlled (β = 1), φ_1 and ψ are not
   polynomially bounded (`witnessCtrl_hyps`). With one matrix used forward twice (g⁰ = W1/√n, g¹ = We^{|g⁰|}/√n),
   `netsor_controlled_master_rate` gives the rate n⁻ˢ for every s (`witnessCtrl_rate`). -/
import TensorEngine.Proofs.Programs.Measurable.Master

open MeasureTheory Real Filter

noncomputable section

namespace TensorEngine.Programs.Measurable

/-- φ_0 = 1, φ_k(u) = e^{|u_0|} for k ≥ 1. -/
def phiE (k : ℕ) (u : Fin k → ℝ) : ℝ := if h : 0 < k then exp |u ⟨0, h⟩| else 1

/-- ψ(u) = e^{|u_1|}. -/
def psiE (u : Fin 2 → ℝ) : ℝ := exp |u 1|

/-- u ↦ e^{|u_i|} is not polynomially bounded. -/
lemma not_polyBounded_exp_abs {k : ℕ} (i : Fin k) : ¬ PolyBounded fun u : Fin k → ℝ => exp |u i| := by
  rintro ⟨A, p, h⟩
  have : Nonempty (Fin k) := ⟨i⟩
  have hu : ∀ t : ℝ, 0 ≤ t → exp t ≤ A * (1 + t) ^ p := fun t ht => by
    simpa [abs_of_nonneg ht] using h fun _ => t
  have hA : 0 ≤ A := by
    have h0 := hu 0 le_rfl
    simp only [exp_zero, add_zero, one_pow, mul_one] at h0
    linarith
  obtain ⟨t, ht, ht1⟩ := ((tendsto_exp_div_pow_atTop p).eventually_gt_atTop (2 ^ p * A)).and
    (eventually_ge_atTop 1) |>.exists
  rw [lt_div_iff₀ (pow_pos (by linarith) p)] at ht
  have h2 : (1 + t) ^ p ≤ 2 ^ p * t ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith) (by linarith) p
  nlinarith [hu t (by linarith), mul_le_mul_of_nonneg_left h2 hA]

lemma controlled_exp_abs {k : ℕ} (i : Fin k) : Controlled fun u : Fin k → ℝ => exp |u i| :=
  (controlled_exp (k := k) 1 one_pos one_lt_two).of_abs_le fun u => by
    rw [abs_of_pos (exp_pos _), abs_of_pos (exp_pos _), rpow_one, one_mul, exp_le_exp]
    exact norm_le_pi_norm u i

lemma measurable_exp_abs {k : ℕ} (i : Fin k) : Measurable fun u : Fin k → ℝ => exp |u i| :=
  (continuous_exp.comp (continuous_abs.comp (continuous_apply i))).measurable

/-- **The witness meets the hypotheses of `netsor_controlled_master_rate` and lies outside the polynomially bounded
class.** -/
theorem witnessCtrl_hyps : (∀ k, Measurable (phiE k)) ∧ (∀ k, Controlled (phiE k)) ∧ Measurable psiE ∧
    Controlled psiE ∧ ¬ PolyBounded (phiE 1) ∧ ¬ PolyBounded psiE := by
  have hphi : ∀ k, phiE k = if h : 0 < k then fun u => exp |u ⟨0, h⟩| else fun _ => 1 := fun k => by
    unfold phiE
    split_ifs <;> rfl
  refine ⟨fun k => ?_, fun k => ?_, measurable_exp_abs 1, controlled_exp_abs 1, not_polyBounded_exp_abs (k := 1) 0,
    not_polyBounded_exp_abs 1⟩
  · rw [hphi]
    split_ifs
    exacts [measurable_exp_abs _, measurable_const]
  · rw [hphi]
    split_ifs
    exacts [controlled_exp_abs _, controlled_const 1]

/-- **`netsor_controlled_master_rate` on the witness**: one matrix, used forward twice (g⁰ then g¹). -/
theorem witnessCtrl_rate {ε : ℝ} (hε : 0 < ε) :
    Rate.FastRate fun n => matsLaw 1 n {Ws | ε ≤ |(∑ i, psiE (gvarsT (fun _ : ℕ => (0 : Fin 1)) (fun _ => false)
      (fun _ => 1) phiE n 2 Ws i)) / n - ∫ u, psiE u ∂(limLaw (fun _ : ℕ => (0 : Fin 1)) (fun _ => false) (fun _ => 1)
        phiE 1 2)|} :=
  netsor_controlled_master_rate (fun _ _ _ => rfl) witnessCtrl_hyps.1 witnessCtrl_hyps.2.1 witnessCtrl_hyps.2.2.1
    witnessCtrl_hyps.2.2.2.1 hε

end TensorEngine.Programs.Measurable
