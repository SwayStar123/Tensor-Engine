-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.PositiveEvent
import TensorEngine.Proofs.BorelFeedback.PrefixEventTransport
import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.BorelFeedback.ConditionalRowBound
import TensorEngine.Proofs.BorelFeedback.ConditionalParameterBound
import TensorEngine.Proofs.BorelFeedback.ReducedRowGeometry
import TensorEngine.Proofs.BorelFeedback.FeedbackInputGrowth
import TensorEngine.Proofs.BorelFeedback.HybridBudget
import TensorEngine.Proofs.BorelFeedback.RestrictedBudget
import TensorEngine.Proofs.BorelFeedback.FeedbackBudget
import TensorEngine.Proofs.BorelFeedback.FiniteLocalGrowth
import TensorEngine.Proofs.BorelFeedback.FeedbackRegression
import TensorEngine.Proofs.BorelFeedback.SeedCutoffs
import TensorEngine.Proofs.BorelFeedback.RegressionCutoff
import TensorEngine.Proofs.BorelFeedback.FrozenSmoothing
import TensorEngine.Proofs.BorelFeedback.MeanComparison
import TensorEngine.Proofs.BorelFeedback.ScaleComparison
import TensorEngine.Proofs.BorelFeedback.ReducedPositive
import TensorEngine.Proofs.BorelFeedback.ProgramResampling

open Finset MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable (PolyBounded RestrictedAC retained)

variable {M L K k : ℕ} {P : Program M L} {q : StagePolicy L}

open TensorEngine.Programs.Measurable (GoodPrefix projU condF condK)

/-- The complete conditional magnitude has bounded empirical polynomial moments
    outside a superpolynomially rare part of the structural event. -/
lemma positive_magnitude_cutoff (h : q.Valid P K) (hk : k < K) (hp : 0 < P.pivot k)
    (hs : q.Invariant P k) (hseed : SeedRates P q k) (T : PositivePrefix P q k)
    (hT : ∀ n, T.event n ⊆ P.resampled ⁻¹' q.event P) (m : ℕ) :
    ∃ M₀ : ℝ, ∃ U : ∀ n, Set (Fin n → Row k),
      (∀ n, MeasurableSet (U n) ∧ U n ⊆ T.event n) ∧
      resRate (k := k) (fun n => Set.diff (T.event n) (U n)) ∧
      ∀ n E, E ∈ U n → avg (fun i => (positiveConditionalMagnitude P E i)^m) ≤ M₀ := by
  classical
  have hP : Standing P K := by
    cases q with
    | restricted => exact h.1
    | hybrid dead c => exact h.standing
  obtain ⟨s₀,hRec⟩ := hs.1
  obtain ⟨r,hr,C,hC,p,hGrow⟩ := prefixBudget_controls_inputs h hk hRec
  obtain ⟨R,hR,hRgood,hReg⟩ := feedback_regression_cutoff hP hk hseed 1 one_pos
  let ν := (P.pop k).law
  let Γ₀ := Programs.Measurable.popGram 1 P.freeze ν
  let a₀ := Programs.Measurable.coefF P.mat P.tr 1 P.freeze ν Γ₀
    (Programs.Measurable.crossGram 1 P.freeze ν)
  let B := ‖a₀‖+1
  let S := 1+∑ j ∈ insert k (P.same k), |Γ₀ j k|
  let D := 1+S*(1+(P.same k).card*B)
  let L₀ := 2+D+(P.same k).card*B+(P.opposite k).card*B*C
  have hB : 0 ≤ B := by dsimp [B]; positivity
  have hS : 0 ≤ S := by dsimp [S]; positivity
  have hD : 0 ≤ D := by dsimp [D]; positivity
  have hL₀ : 0 ≤ L₀ := by dsimp [L₀]; positivity
  let b := (p+1)*m
  obtain ⟨M₀,hM₀⟩ := prefixBudget_rate hs b
  let Q (n : ℕ) : Set (Fin n → Row k) := P.resampled ⁻¹' q.event P
  let θ (n : ℕ) (E : Fin n → Row k) := ‖P.evalScalars (P.resampled E)-(P.pop k).θ‖
  let W (n : ℕ) (E : Fin n → Row k) := avg (fun i => (prefixBudget q P E i)^b)
  let U (n : ℕ) := ((((T.event n ∩ s₀.good n) ∩ R n) ∩ {E | θ n E < r}) ∩ {E | W n E < M₀})
  refine ⟨M₀*L₀^m,U,?_ ,?_ ,?_⟩
  · intro n
    have hθ : Measurable (θ n) := by
      exact (((measurable_evalScalars hP n k).comp
        (measurable_resampled_before hP n k hk.le)).sub_const _).norm
    have hW : Measurable (W n) := Programs.Measurable.measurable_winAvg n
      fun i => (measurable_prefixBudget hP hk.le i).pow_const _
    exact ⟨((((T.measurable n).inter (s₀.borel n)).inter (hR n).1).inter
      (measurableSet_lt hθ measurable_const)).inter (measurableSet_lt hW measurable_const),
      fun E hE => hE.1.1.1.1⟩
  · have hθ : resRate (fun n => Q n ∩ {E | r ≤ θ n E}) := hs.2.2 r hr
    apply Rate.FastRate.mono _ (((s₀.high.add hRgood).add hθ).add hM₀)
    intro n _
    refine (measure_mono (t := (((Set.diff (Q n) (s₀.good n)) ∪ Set.diff (Q n) (R n)) ∪
      (Q n ∩ {E | r ≤ θ n E})) ∪ (Q n ∩ {E | M₀ ≤ W n E})) ?_).trans
      ((measure_union_le _ _).trans (add_le_add ((measure_union_le _ _).trans
        (add_le_add (measure_union_le _ _) le_rfl)) le_rfl))
    intro E hE
    by_contra H
    have hQ : E ∈ Q n := hT n hE.1
    have hsE : E ∈ s₀.good n := not_not.1 fun h => H (Or.inl (Or.inl (Or.inl ⟨hQ,h⟩)))
    have hRE : E ∈ R n := not_not.1 fun h => H (Or.inl (Or.inl (Or.inr ⟨hQ,h⟩)))
    have hθE : θ n E < r := lt_of_not_ge fun h => H (Or.inl (Or.inr ⟨hQ,h⟩))
    have hWE : W n E < M₀ := lt_of_not_ge fun h => H (Or.inr ⟨hQ,h⟩)
    exact hE.2 ⟨⟨⟨⟨hE.1,hsE⟩,hRE⟩,hθE⟩,hWE⟩
  · intro n E hE
    obtain ⟨⟨⟨⟨hT₀,hsE⟩,hRE⟩,hθE⟩,hWE⟩ := hE
    obtain ⟨hReg₀,hΓ⟩ := hReg n E hRE
    let a := Programs.Measurable.regCoefN P.mat P.tr 1 P.freeze ν P.X 1 E
    have ha : ‖a‖ ≤ B := by
      have hr : ‖a-a₀‖ < 1 := by simpa only [dist_eq_norm] using hReg₀
      have h := norm_add_le (a-a₀) a₀
      rw [sub_add_cancel] at h
      dsimp [B]
      linarith
    let x := GenX.xin P.X (P.resampled E)
    have hΓ' (j : ℕ) (hj : j ∈ insert k (P.same k)) : |ip (x j) (x k)| ≤ S := by
      have h := (hΓ j k (Or.inl ⟨hj,Finset.mem_insert_self _ _⟩)).le
      have h₁ := Finset.single_le_sum (f := fun i => |Γ₀ i k|) (fun i _ => abs_nonneg _) hj
      calc
        _ = |(ip (x j) (x k)-Γ₀ j k)+Γ₀ j k| := by rw [sub_add_cancel]
        _ ≤ |ip (x j) (x k)-Γ₀ j k|+|Γ₀ j k| := abs_add_le _ _
        _ ≤ S := add_le_add h h₁
    obtain ⟨hc,hd,hσ⟩ := conditional_parameter_bounds E (T.basis n E hT₀) ha hS hΓ'
    have hi (i : Fin n) :
        positiveConditionalMagnitude P E i ≤ L₀ * (prefixBudget q P E i)^(p+1) :=
      positiveConditionalMagnitude_le E i (one_le_prefixBudget E i) hB hC hD p
        (norm_pick_le_prefixBudget E i)
        (fun j hj => retained_output_le_prefixBudget hP hk E i j hj)
        (fun j hj => hGrow n E hsE hθE.le j (Programs.Measurable.mem_retained_iff.1 hj).1.le i)
        hc hd (hσ i)
    calc
      _ ≤ avg (fun i => (prefixBudget q P E i)^b * L₀^m) := by
        apply Programs.Measurable.winAvg_mono
        intro i _
        have hn := conditionalMagnitude_nonneg (pick (P.pos k) (P.resampled E i))
          (Programs.Measurable.condMean P.mat P.tr P.X (P.same k) (P.opposite k) E i)
          (Programs.Measurable.condScale P.mat P.tr P.X (P.opposite k) E i)
        have hpow := pow_le_pow_left₀ hn (hi i) m
        simpa only [positiveConditionalMagnitude, mul_pow, ← pow_mul, b, mul_comm] using hpow
      _ = W n E * L₀^m := Programs.Measurable.winAvg_mul_const _ _ _
      _ ≤ M₀*L₀^m := mul_le_mul_of_nonneg_right hWE.le (pow_nonneg hL₀ _)

end TensorEngine.BorelFeedback
