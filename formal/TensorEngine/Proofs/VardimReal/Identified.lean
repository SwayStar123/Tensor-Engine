/- Variable-dimension master theorem at real width ratios with an identified limit: the real-ratio limit of
   `real_ratio_limit_exists` is E ψ(Z_ρ) under the real-ratio Z_VarDim recursion. Each commensurate limit is the
   recursion at its rational profile (`RealBridge`) and ρ ↦ E ψ(Z_ρ) is continuous (`RealContinuity`). -/
import TensorEngine.Proofs.VardimReal.Master
import TensorEngine.Proofs.VardimReal.RealBridge
import TensorEngine.Proofs.VardimReal.RealContinuity
import TensorEngine.Proofs.VardimReal.RealWitness

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type}

section Profile

variable [Fintype C]

/-- The class ratios s_j / D_j of the chosen rational profile j of ρ. -/
def profileRatio (ρ : C → ℝ) (j : ℕ) (c : C) : ℝ :=
  ((rationalApproximant ρ (profileGap j)).2 c : ℝ) / (rationalApproximant ρ (profileGap j)).1

theorem profileRatio_tendsto {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) : Tendsto (profileRatio ρ) atTop (𝓝 ρ) := by
  refine tendsto_pi_nhds.2 fun c => ?_
  have hup : Tendsto (fun j => ρ c + profileGap j) atTop (𝓝 (ρ c)) := by
    simpa using tendsto_const_nhds.add profileGap_tendsto
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hup (fun j => ?_) fun j => ?_
  · exact ((rationalApproximant_spec ρ hρ (profileGap_pos j)).2.2.1 c).1.le
  · exact ((rationalApproximant_spec ρ hρ (profileGap_pos j)).2.2.1 c).2.le

variable [DecidableEq C] (S : Spec C)

/-- **Profile limits are real-recursion limits.** The commensurate limit at the chosen rational profile j of ρ
    is E ψ(Z) of the real-ratio recursion at that profile's ratios. -/
theorem Spec.profileLimit_eq_realLimit (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L Lψ : ℝ}
    (P : LipschitzProgram S T L) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ 1) (j : ℕ) :
    S.profileLimit P ρ c ψ j = S.realLimit (profileRatio ρ j) c ψ := by
  have hD : ((rationalApproximant ρ (profileGap j)).1 : ℝ) ≠ 0 :=
    Nat.cast_ne_zero.2 (rationalApproximant_spec ρ hρ (profileGap_pos j)).1.ne'
  have hr : profileRatio ρ j = fun c => ((rationalApproximant ρ (profileGap j)).1 : ℝ)⁻¹ *
      ((rationalApproximant ρ (profileGap j)).2 c : ℝ) := funext fun c => div_eq_inv_mul _ _
  rw [hr, S.realLimit_smul _ (inv_ne_zero hD)]
  exact integral_canonicalClassRow_eq_realLimit P _ c hψ.continuous.measurable

end Profile

variable [DecidableEq C] (S : Spec C)

/-- **Variable-dimension master theorem at real ratios.** For widths n_c(m) / m → ρ_c > 0 the class average of a
    degree-1 pseudo-Lipschitz test converges in probability to E ψ(Z_ρ), continuous in ρ (`realLimit_continuousAt`). -/
theorem netsor_master_vardim_real_deg1_test [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L Lψ : ℝ}
    (P : LipschitzProgram S T L) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ 1)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      (S.realLimit ρ c ψ) := by
  obtain ⟨F, hF, hall⟩ := real_ratio_limit_exists S ρ hρ P c ψ hψ
  have hreal : Tendsto (S.profileLimit P ρ c ψ) atTop (𝓝 (S.realLimit ρ c ψ)) :=
    ((S.realLimit_continuousAt P c ψ hψ ρ hρ).tendsto.comp (profileRatio_tendsto hρ)).congr fun j =>
      (S.profileLimit_eq_realLimit ρ hρ P c ψ hψ j).symm
  rw [← tendsto_nhds_unique hF hreal]
  exact hall n hn

/-- The product of two coordinates is pseudo-Lipschitz of degree 1. -/
theorem pseudoLipschitz_mul_coord {T : ℕ} (j l : Fin T) :
    Limits.PseudoLipschitz (fun u : Fin T → ℝ => u j * u l) 1 1 := fun u v => by
  have hj := norm_le_pi_norm u j
  have hl := norm_le_pi_norm v l
  have hdj := norm_le_pi_norm (u - v) j
  have hdl := norm_le_pi_norm (u - v) l
  simp only [Real.norm_eq_abs, Pi.sub_apply] at hj hl hdj hdl
  calc |u j * u l - v j * v l| = |u j * (u l - v l) + (u j - v j) * v l| := by ring_nf
    _ ≤ |u j| * |u l - v l| + |u j - v j| * |v l| := by
      rw [← abs_mul, ← abs_mul]
      exact abs_add_le _ _
    _ ≤ (1 + ‖u‖ + ‖v‖) * ‖u - v‖ := by nlinarith [abs_nonneg (u j), abs_nonneg (v l), norm_nonneg (u - v)]
    _ = _ := by ring

/-- The class average of the cross moment u_j u_l converges to E[Z_j Z_l] at real ratios. -/
theorem netsor_master_vardim_real_cross [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L : ℝ}
    (P : LipschitzProgram S T L) (c : C) (j l : Fin T) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c fun u => u j * u l)
      (S.realLimit ρ c fun u => u j * u l) :=
  netsor_master_vardim_real_deg1_test S ρ hρ P c _ (pseudoLipschitz_mul_coord j l) n hn

/-- The class energy u_j² converges to E[Z_j²] at real ratios. -/
theorem netsor_master_vardim_real_energy [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) {T : ℕ} {L : ℝ}
    (P : LipschitzProgram S T L) (c : C) (j : Fin T) (n : ℕ → C → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c fun u => u j ^ 2)
      (S.realLimit ρ c fun u => u j ^ 2) := by
  simp_rw [sq]
  exact netsor_master_vardim_real_cross S ρ hρ P c j j n hn

/-- A nondegenerate instance: at ratios (√2, 1) the transposed output averaged by ψ = Σu converges to
    E[H tanh(1 + H)] / (√2 tanh 1) with H ~ N(0, tanh² 1), which is positive and ratio-dependent
    (`tanh_real_ratio_limit`). -/
theorem tanh_real_ratio_instance (n : ℕ → Bool → ℕ)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (tanhRatio c))) :
    CvP (fun m => law tanhSpec (n m))
      (fun m W => empiricalAverage tanhSpec (n m) (execute tanhSpec (n m) W 2) false fun u => ∑ j, u j)
      (tanhCross / (Real.sqrt 2 * Real.tanh 1)) := by
  rw [← tanh_real_ratio_limit.1]
  refine netsor_master_vardim_real_deg1_test tanhSpec tanhRatio (fun c => ?_) tanh_lipschitzProgram false _
    (pl1_of_lipschitz zero_le_one fun u v => ?_) n hn
  · cases c <;> simp [tanhRatio]
  · rw [one_mul, ← Finset.sum_sub_distrib]
    exact Finset.abs_sum_le_sum_abs _ _

#print axioms Spec.profileLimit_eq_realLimit
#print axioms netsor_master_vardim_real_deg1_test
#print axioms pseudoLipschitz_mul_coord
#print axioms netsor_master_vardim_real_cross
#print axioms netsor_master_vardim_real_energy
#print axioms tanh_real_ratio_instance

end TensorEngine.VardimReal
