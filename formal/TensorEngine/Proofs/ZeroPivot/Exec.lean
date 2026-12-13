import TensorEngine.Proofs.ZeroPivot.ExecTransfer
import TensorEngine.Proofs.ZeroPivot.ExecRates
import TensorEngine.Proofs.ZeroPivot.ExecSufficiency

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate rateClosed_fastRate)

variable {M L K : ℕ} {P : Program M L}

/-- Inexact executed inputs are a finite union of first failures, one per zero pivot. -/
lemma badRate_execExact (h : Standing P K)
    (hT : ∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => Set.univ) F) :
    P.badRate K fun _ => {G | ¬ P.execExact G} := by
  classical
  let F : ℕ → ∀ n, Set (Fin n → Row K) := fun k n =>
    {G | P.pivot k = 0 ∧ ¬ P.ExactAt G k ∧ ∀ r < k, P.pivot r = 0 → P.ExactAt G r}
  have hF (k : ℕ) (hk : k < K) : FastRate fun n => matsLaw M n (P.run n K ⁻¹' F k n) := by
    by_cases hz : P.pivot k = 0
    · refine FastRate.mono (fun n _ => measure_mono ?_) (failRate h hT hk hz)
      exact fun W hW => ⟨hW.2.1, hW.2.2⟩
    · refine FastRate.mono (fun n _ => ?_) rateClosed_fastRate.zero
      rw [show P.run n K ⁻¹' F k n = ∅ from Set.eq_empty_of_forall_notMem fun W hW => hz hW.1]
      simp
  refine FastRate.mono (fun n _ => ?_) (rateClosed_fastRate.finset_sum (range K) fun k hk => hF k (mem_range.1 hk))
  refine (measure_mono ?_).trans (measure_biUnion_finset_le (range K) fun k => P.run n K ⁻¹' F k n)
  intro W hW
  have hex : ∃ k, k < K ∧ P.pivot k = 0 ∧ ¬ P.ExactAt (P.run n K W) k := by
    by_contra hall
    exact hW fun k hk hz => by_contra fun hne => hall ⟨k, hk, hz, hne⟩
  let k := Nat.find hex
  obtain ⟨hkK, hkz, hkn⟩ := Nat.find_spec hex
  refine Set.mem_iUnion₂.2 ⟨k, mem_range.2 hkK, hkz, hkn, fun r hr hrz => ?_⟩
  by_contra hrn
  exact Nat.find_min hex hr ⟨hr.trans hkK, hrz, hrn⟩

lemma polyBounded_pick {g : Row (Fintype.card ↑(P.pos K)) → ℝ} (hp : PolyBounded g) :
    PolyBounded fun u : Row K => g (pick (P.pos K) u) := by
  obtain ⟨A, p, hA⟩ := hp
  refine ⟨|A|, p, fun u => (hA _).trans ?_⟩
  exact mul_le_mul (le_abs_self A)
    (pow_le_pow_left₀ (by positivity) (by linarith [norm_pick_le_reduced (P.pos K) u]) p)
    (by positivity) (abs_nonneg _)

/-- The coordinate maps t ↦ t j are (H1) tests, with envelope r. -/
lemma h1_coordinate (ν : Measure (Row K)) [IsProbabilityMeasure ν] (θ : Row L) (j : Fin L) :
    H1 ν θ (fun x : Row K × Row L => x.2 j) := by
  have hcoord (t : Row L) : |t j - θ j| ≤ ‖t - θ‖ := by
    simpa using norm_le_pi_norm (t - θ) j
  refine ⟨⟨measurable_snd.eval, 1, one_pos, |θ j| + 1, 0, fun u t ht => ?_⟩, 1,
    fun r _ => r, ⟨one_pos, ⟨1, 0, fun r hr hrr => ⟨measurable_const, fun u => ⟨hr.le, by simpa using hrr⟩⟩⟩,
      fun r _ _ => integrable_const _, ?_⟩, ∅, MeasurableSet.empty, measure_empty, fun r _ _ u _ t ht => ?_⟩
  · have := hcoord t
    calc |t j| ≤ |t j - θ j| + |θ j| := by simpa using abs_add_le (t j - θ j) (θ j)
      _ ≤ _ := by simp only [pow_zero, mul_one]; linarith
  · have hu : ν.real Set.univ = 1 := by simp
    simp only [integral_const, smul_eq_mul, hu, one_mul]
    exact (continuous_id.tendsto 0).mono_left nhdsWithin_le_nhds
  · exact (hcoord t).trans ht

/-- Rate for every (H1) test gives the scalar rate, by the coordinate tests. -/
lemma scalarRate_of_testRate (h : Standing P K)
    (hT : ∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => Set.univ) F) :
    ScalarRate (k := K) P fun _ => Set.univ := by
  classical
  have := (probability_moments_pop h K le_rfl).1
  intro ε hε
  let E : Fin L → ∀ n, Set (Idx M n → ℝ) := fun j n => P.run n K ⁻¹'
    (Set.univ ∩ {G | ε ≤ |P.stat (fun x : Row K × Row L => x.2 j) G - P.center (fun x : Row K × Row L => x.2 j)|})
  have hj : ∀ j ∈ (univ : Finset (Fin L)), FastRate fun n => matsLaw M n (E j n) :=
    fun j _ => hT _ (h1_coordinate (P.pop K).law (P.pop K).θ j) ε hε
  refine FastRate.mono (fun n hn => ?_) (rateClosed_fastRate.finset_sum univ hj)
  refine (measure_mono fun W hW => ?_).trans (measure_iUnion_fintype_le _ fun j => E j n)
  obtain ⟨-, hW⟩ := hW
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast Nat.one_le_iff_ne_zero.1 hn
  by_contra hnot
  have hlt (j : Fin L) : |P.evalScalars (P.run n K W) j - (P.pop K).θ j| < ε := by
    have h1 : ¬ (ε ≤ |P.stat (fun x : Row K × Row L => x.2 j) (P.run n K W) -
        P.center (fun x : Row K × Row L => x.2 j)|) := fun hle => hnot (Set.mem_iUnion.2 ⟨j, trivial, hle⟩)
    have h2 : P.stat (fun x : Row K × Row L => x.2 j) (P.run n K W) = P.evalScalars (P.run n K W) j := by
      simp only [Program.stat, avg, Programs.Measurable.winAvg_self, sum_const, card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp
    have h3 : P.center (fun x : Row K × Row L => x.2 j) = (P.pop K).θ j := by simp [Program.center]
    rw [h2, h3] at h1
    exact not_le.1 h1
  have hnorm : ‖P.evalScalars (P.run n K W) - (P.pop K).θ‖ < ε :=
    (pi_norm_lt_iff hε).2 fun j => by simpa only [Pi.sub_apply, Real.norm_eq_abs] using hlt j
  exact absurd hW (not_le.2 hnorm)

/-- Every (H1) test converges at rate iff zero-pivot inputs are fast-exact, positive pivots concentrate and scalars do. -/
theorem borel_feedback_exec_iff (h : Standing P K) :
    (∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => Set.univ) F) ↔
    (P.badRate K (fun _ => {G | ¬ P.execExact G}) ∧ P.PRate K ∧
      ScalarRate (k := K) P (fun _ => Set.univ)) :=
  ⟨fun hT => ⟨badRate_execExact h hT,
    fun _ hg hp => hT _ (h1_parameterFree (hg.comp (measurable_pick _)) (polyBounded_pick hp) _ _),
    scalarRate_of_testRate h hT⟩,
   fun ⟨hex, hP, hS⟩ _ hF => testRate_of_exec_exact h hex hP hS hF⟩

end TensorEngine.BorelFeedback
