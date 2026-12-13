import TensorEngine.Proofs.ZeroPivot.ExecRates

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded)
open TensorEngine.Rate (FastRate)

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
    · refine FastRate.mono (fun n _ => ?_) FastRate.zero
      rw [show P.run n K ⁻¹' F k n = ∅ from Set.eq_empty_of_forall_notMem fun W hW => hz hW.1]
      simp
  refine FastRate.mono (fun n _ => ?_) (FastRate.finset_sum (range K) fun k hk => hF k (mem_range.1 hk))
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

/-- Execution-level characterisation: every (H1) test and every scalar converge at rate exactly when the
executed inputs are exact with the limit coefficients at every zero pivot except on a fast-rate event,
the positive-pivot coordinates concentrate at rate, and the scalars converge at rate. -/
theorem borel_feedback_exec_iff (h : Standing P K) :
    ((∀ F : Row K × Row L → ℝ, H1 (P.pop K).law (P.pop K).θ F → TestRate P (fun _ => Set.univ) F) ∧
      ScalarRate (k := K) P (fun _ => Set.univ)) ↔
    (P.badRate K (fun _ => {G | ¬ P.execExact G}) ∧ P.PRate K ∧
      ScalarRate (k := K) P (fun _ => Set.univ)) :=
  ⟨fun ⟨hT, hS⟩ => ⟨badRate_execExact h hT,
    fun _ hg hp => hT _ (h1_parameterFree (hg.comp (measurable_pick _)) (polyBounded_pick hp) _ _), hS⟩,
   fun ⟨hex, hP, hS⟩ => ⟨fun _ hF => testRate_of_exec_exact h hex hP hS hF, hS⟩⟩

end TensorEngine.BorelFeedback
