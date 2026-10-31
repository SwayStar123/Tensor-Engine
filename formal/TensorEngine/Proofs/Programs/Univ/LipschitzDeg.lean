/- Universality for Lipschitz nonlinearities, every test degree (task 41, a3). `netsor_general_master_univ_lip` gives the
   degree-1 conclusion for iid sub-Gaussian standardised entries. The cavity coordinate moments
   (`moment_gvarsT`) bound every empirical moment (1/n) Σ_i ‖G_i‖^m of the program's rows in expectation, hence in
   probability (Markov), so the (p+1)-th powers of the rows are weakly empirically uniformly integrable
   (`weakTailUI_of_bdd_moment`), and `convDeg_of_weakTailUI` lifts degree 1 to degree p. -/
import TensorEngine.Proofs.Programs.Univ.Lipschitz
import TensorEngine.Proofs.Programs.Univ.Cavity.Moment
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {L : ℕ → ℝ}
  {μ : Measure ℝ} {c : NNReal}

/-- Every empirical row moment of the program is bounded in probability (Markov from the coordinate moments). -/
theorem bddInProb_rowMoment [IsProbabilityMeasure μ] (hc : HasSubgaussianMGF id c μ) (hφ : ∀ k, Measurable (φ k))
    (hL : ∀ k u v, |φ k u - φ k v| ≤ L k * ‖u - v‖) (K : ℕ) {m : ℕ} (hm : m ≠ 0) :
    Stab.BddInProb (fun n (W : Idx M n → ℝ) => (∑ i, ‖gvarsT mat tr σ φ n K W i‖ ^ m) / n) (iidLaw μ M) := by
  obtain ⟨B, hB⟩ := moment_gvarsT (mat := mat) (tr := tr) (σ := σ) hc hφ hL K m
  set Bm : ℝ := K * |B| with hBm
  have hBm0 : 0 ≤ Bm := by positivity
  have hrow : ∀ (n : ℕ) (i : Fin n), Integrable (fun W : Idx M n → ℝ => ‖gvarsT mat tr σ φ n K W i‖ ^ m)
      (iidLaw μ M n) ∧ ∫ W, ‖gvarsT mat tr σ φ n K W i‖ ^ m ∂iidLaw μ M n ≤ Bm := by
    intro n i
    have hint : Integrable (fun W : Idx M n → ℝ => ∑ k, |gvarsT mat tr σ φ n K W i k| ^ m) (iidLaw μ M n) :=
      integrable_finsetSum _ fun k _ => (hB n i k).1
    have hmeas : Measurable fun W : Idx M n → ℝ => ‖gvarsT mat tr σ φ n K W i‖ ^ m :=
      (measurable_norm.comp ((measurable_pi_apply i).comp (measurable_gvarsT hφ K))).pow_const m
    have hle : ∀ W : Idx M n → ℝ, ‖gvarsT mat tr σ φ n K W i‖ ^ m ≤ ∑ k, |gvarsT mat tr σ φ n K W i k| ^ m :=
      fun W => Stab.norm_pow_le_sum _ hm
    refine ⟨hint.mono' hmeas.aestronglyMeasurable (Eventually.of_forall fun W => ?_), ?_⟩
    · rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact hle W
    · refine (integral_mono_of_nonneg (Eventually.of_forall fun W => by positivity) hint
        (Eventually.of_forall hle)).trans ?_
      rw [integral_finsetSum _ fun k _ => (hB n i k).1]
      calc ∑ k, ∫ W, |gvarsT mat tr σ φ n K W i k| ^ m ∂iidLaw μ M n ≤ ∑ _k : Fin K, |B| :=
            sum_le_sum fun k _ => (hB n i k).2.trans (le_abs_self B)
        _ = Bm := by simp [hBm]
  have hY : ∀ n : ℕ, Integrable (fun W : Idx M n → ℝ => (∑ i, ‖gvarsT mat tr σ φ n K W i‖ ^ m) / n)
      (iidLaw μ M n) ∧ ∫ W, (∑ i, ‖gvarsT mat tr σ φ n K W i‖ ^ m) / n ∂iidLaw μ M n ≤ Bm := by
    intro n
    have hint : Integrable (fun W : Idx M n → ℝ => ∑ i, ‖gvarsT mat tr σ φ n K W i‖ ^ m) (iidLaw μ M n) :=
      integrable_finsetSum _ fun i _ => (hrow n i).1
    refine ⟨hint.div_const _, ?_⟩
    rw [integral_div, integral_finsetSum _ fun i _ => (hrow n i).1]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simpa using hBm0
    · rw [div_le_iff₀ (Nat.cast_pos.2 hn)]
      calc ∑ i, ∫ W, ‖gvarsT mat tr σ φ n K W i‖ ^ m ∂iidLaw μ M n ≤ ∑ _i : Fin n, Bm :=
            sum_le_sum fun i _ => (hrow n i).2
        _ = Bm * n := by simp [mul_comm]
  intro δ hδ
  obtain ⟨r, -, hr, hrδ⟩ := ENNReal.lt_iff_exists_real_btwn.1 hδ
  have hr0 : 0 < r := ENNReal.ofReal_pos.1 hr
  refine ⟨Bm / r + 1, Eventually.of_forall fun n => ?_⟩
  have hB0 : 0 < Bm / r + 1 := by positivity
  refine le_trans (measure_mono fun W (hW : Bm / r + 1 < _) => (show Bm / r + 1 ≤ _ from hW.le)) ?_
  refine (meas_ge_le_ofReal_integral (hY n).1 (fun W => by positivity) hB0).trans (hrδ.le.trans' ?_)
  refine ENNReal.ofReal_le_ofReal ?_
  rw [div_le_iff₀ hB0]
  have : Bm ≤ r * (Bm / r + 1) := by
    rw [mul_add, mul_div_cancel₀ _ hr0.ne']
    linarith
  linarith [(hY n).2]

/-- **The general NETSOR⊤ master theorem for Lipschitz nonlinearities, every test degree.** Every program with
    Lipschitz φ_k (transposes, reuse), iid sub-Gaussian standardised entries, and every pseudo-Lipschitz test function
    ψ of any degree p: the test average converges in probability to the Gaussian limit. -/
theorem netsor_general_master_univ_lip_deg (hμ : Std μ) (hs : SubG μ)
    (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (hφ : ∀ k, ∃ L : ℝ, ∀ u v, |φ k u - φ k v| ≤ L * ‖u - v‖) (K : ℕ) (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ)
    (hψ : PseudoLipschitz ψ L p) : MasterConcl (iidLaw μ M) mat tr σ φ K ψ := by
  have := hμ.prob
  obtain ⟨c, hc⟩ := hs
  choose Lφ hLφ using hφ
  have hPL : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p := fun k =>
    ⟨Lφ k, 0, fun u v => by simpa using hLφ k u v⟩
  have h1 : StableDeg.ConvDeg 1 (fun n (W : Idx M n → ℝ) => gvarsT mat tr σ φ n K W)
      (zG mat tr σ φ K (thetaStarG mat tr σ φ K K)) (iidLaw μ M) := fun f L' hf ε hε =>
    netsor_general_master_univ_lip hμ ⟨c, hc⟩ mat tr σ φ (fun k => ⟨Lφ k, hLφ k⟩) K f L' hf ε hε
  have hZ : ∀ j, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz
      (fun ξ => zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ j) L p := fun j => by
    have hφ' := jointPL_phiMF φ hPL
    obtain ⟨L, p, h⟩ := (GenX.locPL_stGM mat tr σ (phiMF φ) hφ' K
      (GenX.thetaStarG mat tr σ (phiMF φ) psi0 K K) j 0).pl_at
    rw [zG_eq_genX mat tr σ φ K]
    exact ⟨L, p, h⟩
  have hUI : StableDeg.WeakTailUI (p + 1) (fun n (W : Idx M n → ℝ) => gvarsT mat tr σ φ n K W) (iidLaw μ M) :=
    StableDeg.weakTailUI_of_bdd_moment
      (bddInProb_rowMoment hc (measurable_nonlin hPL) hLφ K (m := 2 * (p + 1)) (by omega))
  intro ε hε
  exact StableDeg.convDeg_of_weakTailUI hZ h1 p hUI ψ L hψ ε hε

end TensorEngine.Programs.Univ
