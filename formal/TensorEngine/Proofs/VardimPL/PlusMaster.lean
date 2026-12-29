/- Real-ratio convergence of feedback programs on the shipped evaluator: for a program whose inputs and moment maps are
   jointly pseudo-Lipschitz of any degree in (moments, history row), along widths n_c(m) / m → ρ_c > 0, every
   pseudo-Lipschitz class average converges to its limit under the program frozen at the limit scalars α, and every
   scalar μ_b → α_b, in probability and in every Lʳ; no rank hypothesis. The executed–frozen gap vanishes
   (`executed_frozen_gap_tendsto`, with the transfer `rowGap_sq_le`); the frozen program is moment free, so the
   moment-free real-ratio master theorem gives its limit; Lʳ from the uniform moments (`uniform_moments_feedback`). -/
import TensorEngine.Proofs.VardimPL.FrozenGap

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] [Fintype C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- **Real-ratio convergence.** For a program whose inputs `σ_k φ_k` and moment maps `ψ_b` are jointly
    pseudo-Lipschitz of degree `p` in (moments, history row), a test `ψ` pseudo-Lipschitz of any degree and widths
    `n_c(m) / m → ρ_c > 0`: the class-`c` average of `ψ` converges to `E ψ(Z_ρ)` of the program frozen at the limit
    scalars α (`Spec.alpha`), and every scalar `μ_b → α_b`, in probability and in every `Lʳ`, `r ∈ ℕ≥1`. No rank
    hypothesis. -/
theorem netsor_plus_master_vardim_real_feedback_pl (P : FeedbackPLProgram S T L p) (ρ : C → ℝ)
    (hρ : ∀ c, 0 < ρ c) (c : C) (ψ : (Fin T → ℝ) → ℝ) {Lψ : ℝ} {pψ : ℕ} (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (n : ℕ → C → ℕ) (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (𝓝 (ρ c))) :
    CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ)
      ((S.freeze (S.alpha ρ)).realLimit ρ c ψ) ∧
    (∀ b < T, CvP (fun m => law S (n m)) (fun m W => outMoment S (n m) W b) (S.alpha ρ b)) ∧
    ∀ r : ℕ, 1 ≤ r →
      ((∀ᶠ m in atTop, Integrable (fun W => |empiricalAverage S (n m) (execute S (n m) W T) c ψ -
          (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r) (law S (n m))) ∧
        Tendsto (fun m => ∫ W, |empiricalAverage S (n m) (execute S (n m) W T) c ψ -
          (S.freeze (S.alpha ρ)).realLimit ρ c ψ| ^ r ∂law S (n m)) atTop (𝓝 0)) ∧
      ∀ b < T, (∀ᶠ m in atTop, Integrable (fun W => |outMoment S (n m) W b - S.alpha ρ b| ^ r) (law S (n m))) ∧
        Tendsto (fun m => ∫ W, |outMoment S (n m) W b - S.alpha ρ b| ^ r ∂law S (n m)) atTop (𝓝 0) := by
  set α := S.alpha ρ
  set ℓ := (S.freeze α).realLimit ρ c ψ
  obtain ⟨hgap, hmom⟩ := executed_frozen_gap_tendsto P ρ hρ hn
  -- the executed and frozen class averages agree asymptotically (the transfer `rowGap_sq_le` with the moments unread)
  have hd : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ -
      empiricalAverage S (n m) (execute (S.freeze α) (n m) W T) c ψ) 0 := by
    have hZ := rowGap_cvp P ρ hρ hn le_rfl hgap hmom (f := fun _ u => ψ u)
      (pseudoLipschitz_comp_natAdd hψ.abs_const (abs_nonneg _)) c le_rfl
    refine cvp_zero_of_le_on (G := fun _ => Set.univ) hZ (by simp)
      (Eventually.of_forall fun m W _ => (abs_avg_sub_le (fun _ => le_rfl)).trans_eq ?_)
    simp only [rowGap, pow_one]
    rfl
  have hF := (netsor_master_vardim_real_pl (S.freeze α) (P.freeze_pl α) c ψ hψ ρ hρ n hn).1
  have hcvp : CvP (fun m => law S (n m)) (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) ℓ :=
    ((hd.add hF).congr fun m W => sub_add_cancel _ _).congr_lim (zero_add _)
  refine ⟨hcvp, hmom, fun r hr => ⟨empiricalAverage_lr S hψ hρ hn hcvp
    (fun N => P.continuous_empiricalAverage N hψ.continuous c) (fun R => uniform_moments_feedback (R := R) S P) hr,
    fun b hb => ?_⟩⟩
  -- Lʳ of a scalar: `|μ_b - α_b|^{2r} ≤ 2^{2r-1} (|μ_b|^{2r} + |α_b|^{2r})`
  obtain ⟨R, hR⟩ := eventually_balanced hρ hn
  obtain ⟨M, hM⟩ := uniform_scalar_moments_feedback (R := R) S P
  have hc : ∀ N, Continuous fun W : WIdx S N → ℝ => outMoment S N W b := fun N =>
    continuous_outMoment_of N (fun _ hj => P.continuous_input hj) (fun _ hb => P.continuous_moment hb) hb
  refine tendsto_integral_pow_of_cvp (hmom b hb) (fun m => (hc (n m)).measurable) hr
    (Mb := 2 ^ (2 * r - 1) * (M b (2 * r) + |α b| ^ (2 * r))) ?_
  filter_upwards [hR] with m ⟨ν, hBm⟩
  obtain ⟨hI, hle⟩ := hM (n m) ν hBm b hb (2 * r)
  have hpt (W : WIdx S (n m) → ℝ) : |outMoment S (n m) W b - α b| ^ (2 * r) ≤
      2 ^ (2 * r - 1) * (|outMoment S (n m) W b| ^ (2 * r) + |α b| ^ (2 * r)) :=
    (pow_le_pow_left₀ (abs_nonneg _) (abs_sub _ _) _).trans (add_pow_le (abs_nonneg _) (abs_nonneg _) _)
  have hJ : Integrable (fun W => 2 ^ (2 * r - 1) * (|outMoment S (n m) W b| ^ (2 * r) + |α b| ^ (2 * r)))
      (law S (n m)) := (hI.add (integrable_const _)).const_mul _
  have hi : Integrable (fun W => |outMoment S (n m) W b - α b| ^ (2 * r)) (law S (n m)) :=
    hJ.mono' (((hc (n m)).sub continuous_const).abs.pow _).aestronglyMeasurable (ae_of_all _ fun W => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hpt W)
  refine ⟨hi, (integral_mono hi hJ hpt).trans ?_⟩
  rw [integral_const_mul, integral_add hI (integrable_const _), integral_const, probReal_univ, one_smul]
  gcongr

#print axioms netsor_plus_master_vardim_real_feedback_pl

end TensorEngine.VardimReal
