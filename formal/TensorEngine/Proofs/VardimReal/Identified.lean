/- Variable-dimension master theorem at real width ratios with an identified limit: the real-ratio limit of
   `real_ratio_limit_exists` is E ψ(Z_ρ) under the real-ratio Z_VarDim recursion. Each commensurate limit is the
   recursion at its rational profile (`RealBridge`) and ρ ↦ E ψ(Z_ρ) is continuous (`RealContinuity`). -/
import TensorEngine.Proofs.VardimReal.RealBridge
import TensorEngine.Proofs.VardimReal.RealContinuity
import TensorEngine.Proofs.VardimReal.RealWitness

open Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] (S : Spec C)

/-- **Variable-dimension master theorem at real ratios (Lipschitz).** For a program whose first T inputs ignore the
    moments with σ_k φ_k(0, ·) ℓ¹-Lipschitz, an ℓ¹-Lipschitz test ψ and widths n_c(m) / m → ρ_c > 0, the class
    average of ψ over the executed histories converges in probability to E ψ(Z_ρ). -/
theorem netsor_master_vardim_real_lipschitz [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      (S.realLimit ρ c ψ) := by
  obtain ⟨F, hF, hall⟩ := real_ratio_limit_exists S ρ hρ P hLψ c ψ hψ
  have hreal : Tendsto (S.profileLimit P ρ c ψ) atTop (𝓝 (S.realLimit ρ c ψ)) := by
    simp only [funext (S.profileLimit_eq_realLimit ρ hρ P hLψ c ψ hψ)]
    exact (S.realLimit_continuousAt P hLψ c ψ hψ ρ hρ).tendsto.comp (profileRatio_tendsto hρ)
  rw [← tendsto_nhds_unique hF hreal]
  exact hall n hn

/-- A nondegenerate instance: at ratios (√2, 1) the transposed output averaged by ψ = Σu converges to
    E[H tanh(1 + H)] / (√2 tanh 1) with H ~ N(0, tanh² 1), which is positive and ratio-dependent
    (`tanh_real_ratio_limit`). -/
theorem tanh_real_ratio_instance (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law tanhSpec (n m))
      (fun m W => empiricalAverage tanhSpec (n m) (execute tanhSpec (n m) W 2) false fun u => ∑ j, u j)
      (tanhCross / (Real.sqrt 2 * Real.tanh 1)) := by
  rw [← tanh_real_ratio_limit.1]
  refine netsor_master_vardim_real_lipschitz tanhSpec tanhRatio (fun c => ?_) tanh_lipschitzProgram zero_le_one
    false _ (fun u v => ?_) n hn
  · cases c <;> simp [tanhRatio]
  · rw [one_mul, ← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _

#print axioms netsor_master_vardim_real_lipschitz
#print axioms tanh_real_ratio_instance

end TensorEngine.VardimReal
