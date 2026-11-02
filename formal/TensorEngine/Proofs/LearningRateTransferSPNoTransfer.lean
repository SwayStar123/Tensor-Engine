/- With Gaussian initialization and all groups trained, the linear SP network has
   zero-loss argmins bounded away from zero on an event of nonvanishing probability. -/
import TensorEngine.Proofs.LearningRateTransferSPInitMoments
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

open Programs

/-- A zero-loss global minimizer in a fixed positive LR interval. -/
def largeArgminEvent (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | ∃ η ∈ Set.Icc (1 / 100 : ℝ) 2,
    loss (-1) η (initA Ws) (initU Ws) (initV Ws) = 0 ∧
      ∀ η', loss (-1) η (initA Ws) (initU Ws) (initV Ws) ≤
        loss (-1) η' (initA Ws) (initU Ws) (initV Ws)}

private def badU (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (initU Ws) / n - 1|}

private def badV (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (initV Ws) - 1|}

private def badA (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | (1 / 100 : ℝ) ≤ |normSq (forward (initA Ws) (initU Ws)) / n - 1|}

private def badOp (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | ¬ Stab.OpNormLe (initA Ws) 8}

private def favorable (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | output (initA Ws) (initU Ws) (initV Ws) ∈ Set.Icc (1 : ℝ) 3}

private def normGood (n : ℕ) : Set (Idx 13 n → ℝ) :=
  {Ws | normSq (forward (initA Ws) (initU Ws)) / n ∈ Set.Icc (1 / 2 : ℝ) 2}

private lemma norm_bounds {n : ℕ} (hn : 0 < n) {x : ℝ}
    (hx : ¬ (1 / 100 : ℝ) ≤ |x / n - 1|) :
    x ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n) := by
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  obtain ⟨hlo, hhi⟩ := abs_lt.1 (lt_of_not_ge hx)
  constructor
  · apply (le_div_iff₀ hnR).1
    linarith
  · apply (div_le_iff₀ hnR).1
    linarith

private lemma favorable_subset {n : ℕ} (hn : 1000000 ≤ n) :
    favorable n ⊆ largeArgminEvent n ∪ (badU n ∪ (badV n ∪ (badA n ∪ badOp n))) := by
  intro Ws hf
  by_cases hu : Ws ∈ badU n
  · exact Or.inr (Or.inl hu)
  by_cases hv : Ws ∈ badV n
  · exact Or.inr (Or.inr (Or.inl hv))
  by_cases ha : Ws ∈ badA n
  · exact Or.inr (Or.inr (Or.inr (Or.inl ha)))
  by_cases hop : Ws ∈ badOp n
  · exact Or.inr (Or.inr (Or.inr (Or.inr hop)))
  have hu' := norm_bounds (by omega : 0 < n) hu
  have ha' := norm_bounds (by omega : 0 < n) ha
  have hv' : normSq (initV Ws) ∈ Set.Icc (99 / 100 : ℝ) (101 / 100 : ℝ) := by
    change ¬ (1 / 100 : ℝ) ≤ |normSq (initV Ws) - 1| at hv
    have h := abs_lt.1 (lt_of_not_ge hv)
    constructor <;> linarith [h.1, h.2]
  have hop' : Stab.OpNormLe (initA Ws) 8 := by simpa only [badOp, Set.mem_ofPred_eq, not_not] using hop
  have hb := coefficient_bounds hn (initA Ws) (initU Ws) (initV Ws) hop' hf hu' hv' ha'
  exact Or.inl (exists_large_argmin (by omega) (initA Ws) (initU Ws) (initV Ws) hf hb.1 hb.2)

private lemma favorable_mass_le {n : ℕ} (hn : 0 < n) :
    favorableMass ≤ matsLaw 13 n (favorable n) + matsLaw 13 n (badA n) := by
  have hcover : Set.univ ⊆ normGood n ∪ badA n := by
    intro Ws _
    by_cases h : Ws ∈ badA n
    · exact Or.inr h
    · change ¬ (1 / 100 : ℝ) ≤ |normSq (forward (initA Ws) (initU Ws)) / n - 1| at h
      have ha := abs_lt.1 (lt_of_not_ge h)
      exact Or.inl ⟨by linarith [ha.1], by linarith [ha.2]⟩
  have hc : (1 : ENNReal) ≤ matsLaw 13 n (normGood n) + matsLaw 13 n (badA n) := by
    calc (1 : ENNReal) = matsLaw 13 n Set.univ := measure_univ.symm
      _ ≤ matsLaw 13 n (normGood n ∪ badA n) := measure_mono hcover
      _ ≤ _ := measure_union_le _ _
  have hg := matsLaw_gaussian_favorable (0 : Fin 13) 1 2 (by decide) (by decide) (by decide) hn
  have hg' : favorableMass * matsLaw 13 n (normGood n) ≤ matsLaw 13 n (favorable n) := by
    simpa only [normGood, favorable, init_norm_eq_meanSquare, init_output_eq] using hg
  have hp : favorableMass ≤ 1 := by
    calc favorableMass ≤ gaussianReal 0 1 Set.univ := measure_mono (Set.subset_univ _)
      _ = 1 := measure_univ
  calc favorableMass = favorableMass * 1 := (mul_one _).symm
    _ ≤ favorableMass * (matsLaw 13 n (normGood n) + matsLaw 13 n (badA n)) := by gcongr
    _ = favorableMass * matsLaw 13 n (normGood n) + favorableMass * matsLaw 13 n (badA n) := mul_add _ _ _
    _ ≤ matsLaw 13 n (favorable n) + matsLaw 13 n (badA n) :=
      add_le_add hg' (by simpa using mul_le_mul hp (le_refl (matsLaw 13 n (badA n))))

private def badMass (n : ℕ) : ENNReal :=
  matsLaw 13 n (badU n) + matsLaw 13 n (badV n) + matsLaw 13 n (badA n) +
    matsLaw 13 n (badOp n) + matsLaw 13 n (badA n)

private theorem badMass_tendsto : Tendsto badMass atTop (𝓝 0) := by
  have hu := initU_norm_cvp (1 / 100) (by norm_num)
  have hv := initV_norm_cvp (1 / 100) (by norm_num)
  have ha := initA_norm_cvp (1 / 100) (by norm_num)
  have hop := Stab.opNormBoundC_eight 13 (0 : Fin 13)
  change Tendsto (fun n => matsLaw 13 n (badOp n)) atTop (𝓝 0) at hop
  unfold badMass badU badV badA badOp
  simpa only [badOp, add_zero] using
    (((hu.add hv).add ha).add hop).add ha

/-- Gaussian full-training SP admits global argmins in [1/100,2] with probability bounded below.
    There are no convergence or coefficient hypotheses in this statement. -/
theorem gaussian_large_argmin_probability :
    0 < favorableMass / 2 ∧
      ∀ᶠ n in atTop, favorableMass / 2 ≤ matsLaw 13 n (largeArgminEvent n) := by
  have hp : 0 < favorableMass / 2 := ENNReal.half_pos favorableMass_pos.ne'
  refine ⟨hp, ?_⟩
  have hsmall : ∀ᶠ n in atTop, badMass n < favorableMass / 2 :=
    (tendsto_order.1 badMass_tendsto).2 _ hp
  filter_upwards [eventually_ge_atTop 1000000, hsmall] with n hn hsmall
  have hf : matsLaw 13 n (favorable n) ≤ matsLaw 13 n (largeArgminEvent n) +
      (matsLaw 13 n (badU n) + (matsLaw 13 n (badV n) +
        (matsLaw 13 n (badA n) + matsLaw 13 n (badOp n)))) := by
    calc matsLaw 13 n (favorable n)
        ≤ matsLaw 13 n (largeArgminEvent n ∪ (badU n ∪ (badV n ∪ (badA n ∪ badOp n)))) :=
          measure_mono (favorable_subset hn)
      _ ≤ _ := by
        apply (measure_union_le _ _).trans
        apply add_le_add le_rfl
        apply (measure_union_le _ _).trans
        apply add_le_add le_rfl
        apply (measure_union_le _ _).trans
        apply add_le_add le_rfl
        exact measure_union_le _ _
  have hpbound : favorableMass ≤ matsLaw 13 n (largeArgminEvent n) + badMass n := by
    have h := (favorable_mass_le (by omega : 0 < n)).trans (add_le_add hf le_rfl)
    simpa only [badMass, add_assoc] using h
  have hfin : favorableMass / 2 ≠ ⊤ :=
    ENNReal.div_ne_top (measure_ne_top _ _) (by norm_num)
  apply ENNReal.le_of_add_le_add_right hfin
  calc favorableMass / 2 + favorableMass / 2 = favorableMass := ENNReal.add_halves _
    _ ≤ matsLaw 13 n (largeArgminEvent n) + badMass n := hpbound
    _ ≤ matsLaw 13 n (largeArgminEvent n) + favorableMass / 2 := add_le_add le_rfl hsmall.le

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.gaussian_large_argmin_probability
