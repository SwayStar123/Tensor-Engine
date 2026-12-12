import TensorEngine.Proofs.Programs.GaussianGrowth
import TensorEngine.Proofs.Programs.NonSmooth.Reg
import TensorEngine.Proofs.Programs.Rate.Envelope
import TensorEngine.Proofs.Programs.Rate.Fast
import TensorEngine.Proofs.Programs.Rate.IID

open MeasureTheory Finset Filter Topology
open scoped ENNReal

namespace TensorEngine.Rate

open Programs (stdPi tendsto_integral_stdPi_of_growth memLp_stdPi_of_growth)
open Programs.GenX.NonSmooth (LocReg)

/-- Averages of a Borel polynomially bounded function of iid Gaussian rows concentrate at every polynomial rate. -/
theorem avg_tail_pow {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) {ε : ℝ} (hε : 0 < ε) :
    FastRate fun n => Limits.weightLaw n k {E | ε ≤ |(∑ i, f (E i)) / n - ∫ ξ, f ξ ∂(stdPi k)|} := by
  intro s
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, ENNReal.one_ne_top, fun n _ => ?_⟩
    rw [pow_zero, div_one]
    exact prob_le_one
  have hL : MemLp f (2 * (s : ℝ≥0∞)) (stdPi k) := by
    simpa only [Nat.cast_mul, Nat.cast_ofNat] using memLp_stdPi_of_growth (by positivity : 0 < 2 * s) hf h
  refine ⟨ENNReal.ofReal ((4 * (s : ℝ)) ^ (2 * s) * (∫ y, |f y| ^ (2 * s) ∂stdPi k) / ε ^ (2 * s)),
    ENNReal.ofReal_ne_top, fun n hn => ?_⟩
  rw [← ofReal_div_pow _ (by omega), div_div]
  exact iid_average_tail_even (stdPi k) f hs hL hε hn

/-- One radius works for every polynomial order, parameter sequence and exceptional event. -/
theorem lln_param_reg_tail {Θ : Type*} [SeminormedAddCommGroup Θ] {k : ℕ} {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ}
    (hF : LocReg F θ₀) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∀ s : ℕ, ∃ D : ℝ≥0∞, D ≠ ∞ ∧
      ∀ (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ) (R : ∀ n, Set (Fin n → Fin k → ℝ)), ∀ n ≥ 1,
      Limits.weightLaw n k ({E | ε ≤ |(∑ i, F (θ n E) (E i)) / n - ∫ ξ, F θ₀ ξ ∂(stdPi k)|} \ R n) ≤
        Limits.weightLaw n k ({E | δ ≤ ‖θ n E - θ₀‖} \ R n) + D / (n : ℝ≥0∞) ^ s := by
  obtain ⟨hm, C, p, D, -, hgr, hDm, hDb, hD, hlim⟩ := hF
  have ht : 0 < ε / 3 := by positivity
  have hint := tendsto_integral_stdPi_of_growth hDm hDb hlim
  obtain ⟨j, hj⟩ := (hint.eventually (gt_mem_nhds ht)).exists
  have hδ : (0 : ℝ) < 1 / ((j : ℝ) + 1) := by positivity
  refine ⟨_, hδ, fun s => ?_⟩
  obtain ⟨A, hA, ha⟩ := avg_tail_pow (hDm j) (hDb j) ht s
  obtain ⟨B, hB, hb⟩ := avg_tail_pow hm (C := C) (p := p) (fun e => hgr θ₀ e (by simp)) ht s
  refine ⟨A + B, ENNReal.add_ne_top.2 ⟨hA, hB⟩, fun θ R n hn => ?_⟩
  rw [ENNReal.add_div]
  refine le_trans ?_ (add_le_add le_rfl (add_le_add (ha n hn) (hb n hn)))
  refine (measure_mono ?_).trans ((measure_union_le _ _).trans
    (add_le_add le_rfl (measure_union_le _ _)))
  rintro E ⟨hE, hR⟩
  exact (envelope_bad_subset (hD j) (le_of_lt hj) id (θ n) hE).imp_left fun h => ⟨h, hR⟩

/-- Gaussian row averages converge in every rate ideal. -/
lemma avg_cvI_of_growth {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s)
    {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) {C : ℝ} {p : ℕ}
    (h : ∀ e, |f e| ≤ C * (1 + ‖e‖) ^ p) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, f (E i)) / n) (∫ ξ, f ξ ∂stdPi k) := by
  intro ε hε
  obtain ⟨D, hD, htail⟩ := avg_tail_pow hf h hε s
  exact hI.of_le_div_pow (fun _ => prob_le_one) hD htail

/-- **LLN with a random parameter** for locally regular functions, bad events in any rate ideal of any order. -/
theorem lln_param_reg_I {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) {Θ : Type*} [SeminormedAddCommGroup Θ]
    {k : ℕ} {F : Θ → (Fin k → ℝ) → ℝ} {θ₀ : Θ} (hF : LocReg F θ₀) (θ : ∀ n, (Fin n → Fin k → ℝ) → Θ)
    (hθ : ∀ δ > 0, I fun n => Limits.weightLaw n k {E | δ ≤ ‖θ n E - θ₀‖}) :
    CvI I (fun n => Limits.weightLaw n k) (fun n E => (∑ i, F (θ n E) (E i)) / n) (∫ ξ, F θ₀ ξ ∂(stdPi k)) := by
  obtain ⟨hm, C, p, D, -, hgr, hDm, hDb, hD, hlim⟩ := hF
  exact lln_envelope hI (μ := fun n => Limits.weightLaw n k) hD
    (tendsto_integral_stdPi_of_growth hDm hDb hlim) (fun _ E => E) θ
    (avg_cvI_of_growth hI hm (C := C) (p := p) fun e => hgr θ₀ e (by simp))
    (fun j => avg_cvI_of_growth hI (hDm j) (hDb j)) hθ

end TensorEngine.Rate
