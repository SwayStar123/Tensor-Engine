/- Under the same full-training Gaussian SP law, small interpolation roots exist
   with probability tending to one. -/
import TensorEngine.Proofs.LearningRateTransferSPInitMoments
import TensorEngine.Proofs.LearningRateTransferSPSmallRoot
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs

/-- A zero-loss global minimizer at most the reciprocal width. -/
def smallArgminEvent (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | ∃ η ∈ Set.Icc 0 (1 / (n : ℝ)),
    loss (-1) η (initA Ws) (initU Ws) (initV Ws) = 0 ∧
      ∀ η', loss (-1) η (initA Ws) (initU Ws) (initV Ws) ≤
        loss (-1) η' (initA Ws) (initU Ws) (initV Ws)}

private def smallBadU (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (initU Ws) / n - 1|}

private def smallBadV (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (initV Ws) - 1|}

private def smallBadA (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (forward (initA Ws) (initU Ws)) / n - 1|}

private def smallBadOp (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | ¬ Stab.OpNormLe (initA Ws) 8}

private def smallBadF (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |output (initA Ws) (initU Ws) (initV Ws) ^ 2 / n - 0|}

private def smallBadMass (n : ℕ) : ENNReal :=
  matsLaw 13 n (smallBadU n) + matsLaw 13 n (smallBadV n) +
    matsLaw 13 n (smallBadA n) + matsLaw 13 n (smallBadOp n) +
      matsLaw 13 n (smallBadF n)

private lemma small_norm_bounds {n : ℕ} (hn : 0 < n) {x : ℝ}
    (hx : ¬ (1 / 100 : ℝ) ≤ |x / n - 1|) :
    x ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨hlo, hhi⟩ := abs_lt.1 (lt_of_not_ge hx)
  constructor
  · apply (le_div_iff₀ hnR).1
    linarith
  · apply (div_le_iff₀ hnR).1
    linarith

private theorem smallBadMass_tendsto : Tendsto smallBadMass atTop (𝓝 0) := by
  have hu := initU_norm_cvp (1 / 100) (by norm_num)
  have hv := initV_norm_cvp (1 / 100) (by norm_num)
  have ha := initA_norm_cvp (1 / 100) (by norm_num)
  have hop := Stab.opNormBoundC_eight 13 (0 : Fin 13)
  change Tendsto (fun n => matsLaw 13 n (smallBadOp n)) atTop (𝓝 0) at hop
  have hf := initOutput_sq_cvp (1 / 100) (by norm_num)
  unfold smallBadMass smallBadU smallBadV smallBadA smallBadOp smallBadF
  simpa only [smallBadOp, add_zero] using (((hu.add hv).add ha).add hop).add hf

private lemma small_failure_subset {n : ℕ} (hn : 1000000 ≤ n) :
    (smallArgminEvent n)ᶜ ⊆ smallBadU n ∪ (smallBadV n ∪
      (smallBadA n ∪ (smallBadOp n ∪ smallBadF n))) := by
  intro Ws hWs
  by_contra h
  simp only [Set.mem_union, not_or] at h
  obtain ⟨hu, hv, ha, hop, hf⟩ := h
  have hu' := small_norm_bounds (by omega : 0 < n) hu
  have ha' := small_norm_bounds (by omega : 0 < n) ha
  have hv' : normSq (initV Ws) ∈ Set.Icc (99 / 100 : ℝ) (101 / 100 : ℝ) := by
    change ¬ (1 / 100 : ℝ) ≤ |normSq (initV Ws) - 1| at hv
    have h := abs_lt.1 (lt_of_not_ge hv)
    constructor <;> linarith [h.1, h.2]
  have hop' : Stab.OpNormLe (initA Ws) 8 := by
    simpa only [smallBadOp, Set.mem_ofPred_eq, not_not] using hop
  have hf' : output (initA Ws) (initU Ws) (initV Ws) ^ 2 ≤ (n : ℝ) / 100 := by
    change ¬ (1 / 100 : ℝ) ≤ |output (initA Ws) (initU Ws) (initV Ws) ^ 2 / n - 0| at hf
    have hnR : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
    have habs := (abs_lt.1 (lt_of_not_ge hf)).2
    have hdiv : output (initA Ws) (initU Ws) (initV Ws) ^ 2 / n ≤ (1 / 100 : ℝ) := by
      linarith
    have hmul := (div_le_iff₀ hnR).1 hdiv
    linarith
  apply hWs
  exact exists_small_argmin hn (initA Ws) (initU Ws) (initV Ws) hop' hu' hv' ha' hf'

/-- Small global SP argmins exist with probability tending to one under the
    actual Gaussian initialization; no coefficient or convergence hypotheses remain. -/
theorem gaussian_small_argmin_probability :
    Tendsto (fun n => matsLaw 13 n (smallArgminEvent n)ᶜ) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    smallBadMass_tendsto (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_ge_atTop 1000000] with n hn
  have h : matsLaw 13 n (smallArgminEvent n)ᶜ ≤
      matsLaw 13 n (smallBadU n) + (matsLaw 13 n (smallBadV n) +
        (matsLaw 13 n (smallBadA n) + (matsLaw 13 n (smallBadOp n) +
          matsLaw 13 n (smallBadF n)))) := by
    apply (measure_mono (small_failure_subset hn)).trans
    apply (measure_union_le _ _).trans
    apply add_le_add le_rfl
    apply (measure_union_le _ _).trans
    apply add_le_add le_rfl
    apply (measure_union_le _ _).trans
    apply add_le_add le_rfl
    exact measure_union_le _ _
  simpa only [smallBadMass, add_assoc] using h

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_small_argmin_probability
