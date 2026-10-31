/- Identifying the limit for smooth test functions (task 41, G12). `master_of_comparison`: if the expectation of every
   C^∞ function h with bounded derivatives of order ≤ 3 at the test average c_n differs by o(1) between the entry law
   μ and the Gaussian law (the Lindeberg comparison), then for PolySmooth ψ the test average converges in probability
   under μ to the Gaussian limit. Proof: bump h = 1 - ρ around the limit, the Gaussian master theorem, Markov. -/
import TensorEngine.Proofs.Programs.Degenerate.Bridge
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw
import TensorEngine.Proofs.Programs.Univ.PolySmooth
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Approx

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ContDiff ENNReal

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

/-- The test average c_n(W) = n⁻¹ Σ_i ψ(G^K_i(W)). -/
abbrev testAvg {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ)
    (ψ : (Fin K → ℝ) → ℝ) (n : ℕ) (W : Idx M n → ℝ) : ℝ :=
  (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K : ℕ}

instance isProbabilityMeasure_iidLaw (μ : Measure ℝ) [IsProbabilityMeasure μ] (M n : ℕ) :
    IsProbabilityMeasure (iidLaw μ M n) := by
  unfold iidLaw
  infer_instance

lemma measurable_nonlin (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) (k : ℕ) : Measurable (φ k) := by
  obtain ⟨L, p, h⟩ := hφ k
  exact (pl_continuous h).measurable

lemma measurable_testAvg (hφ : ∀ k, Measurable (φ k)) {ψ : (Fin K → ℝ) → ℝ} (hψ : Continuous ψ) (n : ℕ) :
    Measurable (testAvg mat tr σ φ K ψ n) :=
  (Finset.measurable_sum _ fun i _ =>
    hψ.measurable.comp ((measurable_pi_apply i).comp (measurable_gvarsT hφ K))).div_const _

/-- Markov's inequality in `ℝ≥0∞`. -/
theorem meas_ge_le_ofReal_integral {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsFiniteMeasure P]
    {f : Ω → ℝ} (hf : Integrable f P) (h0 : ∀ x, 0 ≤ f x) {t : ℝ} (ht : 0 < t) :
    P {x | t ≤ f x} ≤ ENNReal.ofReal ((∫ x, f x ∂P) / t) := by
  rw [← ofReal_measureReal]
  refine ENNReal.ofReal_le_ofReal ?_
  rw [le_div_iff₀ ht, mul_comm]
  exact mul_meas_ge_le_integral_of_nonneg (Eventually.of_forall h0) hf t

/-- A bound `C/√n` gives convergence to 0. -/
theorem tendsto_zero_of_le_div_sqrt {a : ℕ → ℝ} {C : ℝ} (h : ∀ n, 1 ≤ n → |a n| ≤ C / Real.sqrt n) :
    Tendsto a atTop (𝓝 0) := by
  have hC : Tendsto (fun n : ℕ => C / Real.sqrt n) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  exact squeeze_zero_norm' ((eventually_ge_atTop 1).mono fun n hn => by simpa using h n hn) hC

/-- The derivatives of order ≤ 3 of 1 - ρ are bounded for a bump ρ. -/
lemma exists_bump_deriv_bound {c : ℝ} (ρ : ContDiffBump c) :
    ∃ Ch : ℝ, ∀ j, j ≤ 3 → ∀ x, |iteratedDeriv j (fun x => 1 - ρ x) x| ≤ Ch := by
  have key : ∀ j, ∃ C : ℝ, ∀ x, |iteratedDeriv j (fun x => 1 - ρ x) x| ≤ C := by
    intro j
    cases j with
    | zero =>
      refine ⟨1, fun x => ?_⟩
      rw [iteratedDeriv_zero, abs_le]
      constructor <;> linarith [ρ.nonneg' x, ρ.le_one (x := x)]
    | succ j =>
      obtain ⟨C, hC⟩ := (ρ.contDiff.continuous_iteratedFDeriv (m := j + 1) (n := ∞) (by simp)).norm.bounded_above_of_compact_support
        (ρ.hasCompactSupport.iteratedFDeriv (j + 1)).norm
      refine ⟨C, fun x => ?_⟩
      rw [iteratedDeriv_const_sub (Nat.succ_pos j), iteratedDeriv_neg, abs_neg,
        iteratedDeriv_eq_iteratedFDeriv]
      calc |iteratedFDeriv ℝ (j + 1) ρ x fun _ => 1|
          = ‖iteratedFDeriv ℝ (j + 1) ρ x fun _ => (1 : ℝ)‖ := (Real.norm_eq_abs _).symm
        _ ≤ ‖iteratedFDeriv ℝ (j + 1) ρ x‖ * ∏ _ : Fin (j + 1), ‖(1 : ℝ)‖ := ContinuousMultilinearMap.le_opNorm _ _
        _ ≤ C := by simpa using hC x
  choose C hC using key
  refine ⟨∑ j ∈ Finset.range 4, |C j|, fun j hj x => (hC j x).trans ?_⟩
  exact (le_abs_self (C j)).trans
    (Finset.single_le_sum (f := fun j => |C j|) (fun _ _ => abs_nonneg _) (Finset.mem_range.2 (by omega)))

theorem master_of_comparison {μ : Measure ℝ} [IsProbabilityMeasure μ]
    (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ k) L p) {ψ : (Fin K → ℝ) → ℝ} (hψ : PolySmooth ψ)
    (hcmp : ∀ h : ℝ → ℝ, ContDiff ℝ ∞ h → ∀ Ch : ℝ, (∀ j, j ≤ 3 → ∀ x, |iteratedDeriv j h x| ≤ Ch) →
      Tendsto (fun n : ℕ => |∫ W, h (testAvg mat tr σ φ K ψ n W) ∂iidLaw μ M n
        - ∫ W, h (testAvg mat tr σ φ K ψ n W) ∂matsLaw M n|) atTop (𝓝 0)) :
    MasterConcl (iidLaw μ M) mat tr σ φ K ψ := by
  intro ε hε
  obtain ⟨L, p, hPL⟩ := polySmooth_pseudoLipschitz hψ
  have hcm := measurable_testAvg (mat := mat) (tr := tr) (σ := σ) (measurable_nonlin hφ) hψ.1.continuous (K := K)
  set c₀ := ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K) with hc₀
  let ρ : ContDiffBump c₀ := ⟨ε / 2, ε, half_pos hε, half_lt_self hε⟩
  obtain ⟨Ch, hCh⟩ := exists_bump_deriv_bound ρ
  have hh : ContDiff ℝ ∞ fun x => 1 - ρ x := contDiff_const.sub ρ.contDiff
  have hcmp' := hcmp _ hh Ch hCh
  have hG := netsorGen_master_free mat tr σ φ hφ K ψ L p hPL (ε / 2) (half_pos hε)
  have hbd : ∀ x, 0 ≤ 1 - ρ x ∧ 1 - ρ x ≤ 1 := fun x =>
    ⟨by linarith [ρ.le_one (x := x)], by linarith [ρ.nonneg' x]⟩
  have hint : ∀ (n : ℕ) (P : Measure (Idx M n → ℝ)) [IsProbabilityMeasure P],
      Integrable (fun W => 1 - ρ (testAvg mat tr σ φ K ψ n W)) P := fun n P _ =>
    Integrable.of_bound (hh.continuous.measurable.comp (hcm n)).aestronglyMeasurable 1
      (Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (hbd _).1]
        exact (hbd _).2)
  have key : ∀ n, iidLaw μ M n {W | ε ≤ |testAvg mat tr σ φ K ψ n W - c₀|}
      ≤ matsLaw M n {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|}
        + ENNReal.ofReal |∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂iidLaw μ M n
          - ∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂matsLaw M n| := by
    intro n
    have hS : MeasurableSet {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|} :=
      measurableSet_le measurable_const ((hcm n).sub_const c₀).abs
    calc iidLaw μ M n {W | ε ≤ |testAvg mat tr σ φ K ψ n W - c₀|}
        ≤ iidLaw μ M n {W | 1 ≤ 1 - ρ (testAvg mat tr σ φ K ψ n W)} := by
          refine measure_mono fun W hW => ?_
          have : ρ.rOut ≤ dist (testAvg mat tr σ φ K ψ n W) c₀ := by simpa [Real.dist_eq] using hW
          simp [ρ.zero_of_le_dist this]
      _ ≤ ENNReal.ofReal ((∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂iidLaw μ M n) / 1) :=
          meas_ge_le_ofReal_integral (hint n _) (fun x => (hbd _).1) one_pos
      _ ≤ ENNReal.ofReal ((matsLaw M n).real {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|}
          + |∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂iidLaw μ M n
            - ∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂matsLaw M n|) := by
          refine ENNReal.ofReal_le_ofReal ?_
          rw [div_one]
          have h1 : ∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂matsLaw M n
              ≤ (matsLaw M n).real {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|} := by
            rw [← integral_indicator_one hS]
            refine integral_mono (hint n _) ((integrable_const (1 : ℝ)).indicator hS) fun W => ?_
            by_cases hW : ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|
            · simp only [Set.indicator_of_mem (show W ∈ {W | ε / 2 ≤ |testAvg mat tr σ φ K ψ n W - c₀|} from hW)]
              exact (hbd _).2
            · have : ρ (testAvg mat tr σ φ K ψ n W) = 1 :=
                ρ.one_of_mem_closedBall (by simpa [Real.dist_eq] using (not_le.1 hW).le)
              simp [this, hW]
          linarith [le_abs_self (∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂iidLaw μ M n
            - ∫ W, 1 - ρ (testAvg mat tr σ φ K ψ n W) ∂matsLaw M n)]
      _ ≤ _ := by
          refine ENNReal.ofReal_add_le.trans (le_of_eq ?_)
          rw [ofReal_measureReal]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds ?_ (fun _ => zero_le) key
  simpa using hG.add (ENNReal.tendsto_ofReal hcmp')

end TensorEngine.Programs.Univ
