/- The limit row law of Theorem A is the PL theory's limit for pseudo-Lipschitz programs (gap G5a).

   For pseudo-Lipschitz φ both `netsor_measurable_master_rate` and `netsor_general_master_as` give the O(n⁻²) rate
   for the same averages of a pseudo-Lipschitz test, so the two limits agree (`eq_of_invSqRate`):
   E_μ_K ψ = E ψ(Z) with Z = `zG K θ*` ξ (`integral_limLaw_eq_zG`). Thickened indicators of closed sets are
   Lipschitz, so the laws agree: μ_K = law of `zG K θ*` ξ (`limLaw_eq_map_zG`). -/
import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.ProgramsAS.Cor
import TensorEngine.Proofs.Programs.General.RowCvp
import Mathlib.MeasureTheory.Measure.HasOuterApproxClosed

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- Limits in the n⁻² rate are unique. -/
lemma eq_of_invSqRate {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    [∀ n, IsProbabilityMeasure (μ n)] (X : ∀ n, Ω n → ℝ) {c d : ℝ}
    (hc : ∀ ε, 0 < ε → Rate.InvSqRate fun n => μ n {x | ε ≤ |X n x - c|})
    (hd : ∀ ε, 0 < ε → Rate.InvSqRate fun n => μ n {x | ε ≤ |X n x - d|}) : c = d := by
  by_contra h
  have hε : 0 < |c - d| / 2 := by
    have := abs_pos.2 (sub_ne_zero.2 h)
    positivity
  have hlim := Rate.rateIdeal_invSqRate.null (Rate.rateIdeal_invSqRate.add (hc _ hε) (hd _ hε))
  have hle : ∀ n, (1 : ℝ≥0∞) ≤ μ n {x | |c - d| / 2 ≤ |X n x - c|} + μ n {x | |c - d| / 2 ≤ |X n x - d|} :=
      fun n => by
    refine (measure_univ (μ := μ n)).symm.le.trans ((measure_mono fun x _ => ?_).trans (measure_union_le _ _))
    by_contra hx
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hx
    linarith [hx.1, hx.2, abs_sub_le c (X n x) d, abs_sub_comm c (X n x)]
  exact absurd (ge_of_tendsto' hlim hle) (by simp)

/-- A pseudo-Lipschitz function is polynomially bounded. -/
lemma PolyBounded.of_pseudoLipschitz {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) : PolyBounded f := by
  refine ⟨|f 0| + |L|, p + 1, fun u => ?_⟩
  have h := hf u 0
  simp only [norm_zero, add_zero, sub_zero] at h
  have h1 : (1 : ℝ) ≤ (1 + ‖u‖) ^ (p + 1) := one_le_pow₀ (by linarith [norm_nonneg u])
  have h2 : L * (1 + ‖u‖) ^ p * ‖u‖ ≤ |L| * (1 + ‖u‖) ^ (p + 1) := by
    rw [pow_succ, ← mul_assoc]
    exact mul_le_mul (mul_le_mul_of_nonneg_right (le_abs_self L) (by positivity)) (by linarith) (norm_nonneg u)
      (by positivity)
  calc |f u| ≤ |f 0| + |f u - f 0| := by linarith [abs_sub_abs_le_abs_sub (f u) (f 0)]
    _ ≤ |f 0| * (1 + ‖u‖) ^ (p + 1) + |L| * (1 + ‖u‖) ^ (p + 1) := by
        nlinarith [abs_nonneg (f 0)]
    _ = _ := by ring

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **E_μ_K ψ = E ψ(Z)** for pseudo-Lipschitz φ and ψ: Theorem A's limit is the PL theory's. -/
theorem integral_limLaw_eq_zG (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) {K : ℕ}
    {ψ : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : Limits.PseudoLipschitz ψ L p) :
    ∫ u, ψ u ∂(limLaw mat tr σ φ K) = ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K) := by
  have hφm : ∀ k, Measurable (φ k) := fun k =>
    (Exists.choose_spec (Exists.choose_spec (hφ k))).continuous.measurable
  have hφb : ∀ k, PolyBounded (φ k) := fun k =>
    PolyBounded.of_pseudoLipschitz (Exists.choose_spec (Exists.choose_spec (hφ k)))
  exact eq_of_invSqRate (fun n => matsLaw M n) (fun n Ws => (∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n)
    (fun ε hε => netsor_measurable_master_rate hφm hφb hψ.continuous.measurable
      (PolyBounded.of_pseudoLipschitz hψ) hε)
    (fun ε hε => (ProgramsAS.netsor_general_master_as.{0} mat tr σ φ hφ K ψ L p hψ).1 ε hε)

/-- **μ_K is the law of Z = `zG K θ*` ξ** for pseudo-Lipschitz φ. -/
theorem limLaw_eq_map_zG (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (K : ℕ) :
    limLaw mat tr σ φ K = (stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)) := by
  have hφm : ∀ k, Measurable (φ k) := fun k =>
    (Exists.choose_spec (Exists.choose_spec (hφ k))).continuous.measurable
  have := isProbabilityMeasure_limLaw (mat := mat) (tr := tr) (σ := σ) hφm K
  have hz := (continuous_zG mat tr σ φ hφ (thetaStarG mat tr σ φ K K)).measurable
  have : IsProbabilityMeasure ((stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K))) :=
    (Measure.isProbabilityMeasure_map_iff hz.aemeasurable).2 inferInstance
  -- the two laws agree on closed sets: thickened indicators are Lipschitz tests
  have hclosed : ∀ F : Set (Fin K → ℝ), IsClosed F →
      limLaw mat tr σ φ K F = (stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)) F := by
    intro F hF
    have hδ : ∀ m : ℕ, 0 < 1 / ((m : ℝ) + 1) := fun m => Nat.one_div_pos_of_nat
    have hlim : Tendsto (fun m : ℕ => 1 / ((m : ℝ) + 1)) atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
    have heq : ∀ m : ℕ, ∫ u, (thickenedIndicator (hδ m) F u : ℝ) ∂(limLaw mat tr σ φ K)
        = ∫ u, (thickenedIndicator (hδ m) F u : ℝ)
          ∂((stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K))) := fun m => by
      have hL := lipschitzWith_thickenedIndicator (hδ m) F
      have hPL : Limits.PseudoLipschitz (fun u => (thickenedIndicator (hδ m) F u : ℝ)) (1 / ((m : ℝ) + 1))⁻¹ 0 :=
        fun u u' => by
          have h := hL.dist_le_mul u u'
          rw [NNReal.dist_eq, NNReal.coe_inv, Real.coe_toNNReal _ (hδ m).le, dist_eq_norm] at h
          simpa only [pow_zero, mul_one] using h
      rw [integral_limLaw_eq_zG hφ hPL, integral_map hz.aemeasurable (by fun_prop)]
    have h1 := tendsto_integral_thickenedIndicator_of_isClosed (limLaw mat tr σ φ K) hF hδ hlim
    have h2 := tendsto_integral_thickenedIndicator_of_isClosed
      ((stdPi K).map (zG mat tr σ φ K (thetaStarG mat tr σ φ K K))) hF hδ hlim
    simp_rw [heq] at h1
    exact (ENNReal.toReal_eq_toReal_iff' (measure_ne_top _ _) (measure_ne_top _ _)).1 (tendsto_nhds_unique h1 h2)
  refine ext_of_generate_finite _ (BorelSpace.measurable_eq.trans borel_eq_generateFrom_isClosed)
    isPiSystem_isClosed (fun F hF => hclosed F hF) (hclosed _ isClosed_univ)

end TensorEngine.Programs.Measurable
