/- Mean-square closeness through a unit step (relu').

   The step heav = 1[· > 0] is discontinuous, so `Close X X'` does not give `Close (heav ∘ X) (heav ∘ X')` by a
   Lipschitz bound. It does when the second vector keeps few coordinates near the kink: with the tent
   `tent δ` (1 on [−δ, δ], 0 outside [−2δ, 2δ], Lipschitz 1/δ),
     (heav a − heav b)² ≤ tent δ b + (a − b)²/δ²        (`heav_sq_le`),
   so ms(heav X − heav X') ≤ (1/n) Σ_i tent δ (X'_i) + ms(X − X')/δ² (`ms_heav_le`). If the tent averages of X'
   converge to constants that are small for small δ (`close_heav`: the limit law of X' has no atom at 0,
   `exists_tent_small`), the step vectors are close in mean square. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.X.MlpDefs
import TensorEngine.Proofs.Programs.InProb.Vec
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.AdamRelu

open Stab InProb GenX.NonSmooth

/-- The tent: 1 on [−δ, δ], 0 outside [−2δ, 2δ], piecewise linear. -/
def tent (δ x : ℝ) : ℝ := max 0 (min 1 (2 - |x| / δ))

lemma tent_nonneg (δ x : ℝ) : 0 ≤ tent δ x := le_max_left _ _

lemma tent_le_one (δ x : ℝ) : tent δ x ≤ 1 := max_le zero_le_one (min_le_left _ _)

lemma tent_eq_one {δ x : ℝ} (hδ : 0 < δ) (hx : |x| ≤ δ) : tent δ x = 1 := by
  unfold tent
  have h1 : |x| / δ ≤ 1 := (div_le_one hδ).2 hx
  rw [min_eq_left (by linarith), max_eq_right zero_le_one]

lemma tent_lip {δ : ℝ} (hδ : 0 < δ) (x y : ℝ) : |tent δ x - tent δ y| ≤ (1 / δ) * |x - y| := by
  unfold tent
  set u := 2 - |x| / δ
  set v := 2 - |y| / δ
  have hu : |u - v| ≤ (1 / δ) * |x - y| := by
    have : u - v = (|y| - |x|) / δ := by simp only [u, v]; ring
    rw [this, abs_div, abs_of_pos hδ, one_div_mul_eq_div, div_le_div_iff_of_pos_right hδ]
    have h := abs_abs_sub_abs_le_abs_sub y x
    rw [abs_sub_comm y x] at h
    exact h
  have h1 : |min 1 u - min 1 v| ≤ |u - v| := by
    have := abs_min_sub_min_le_max 1 u 1 v
    simpa using this
  have h2 : |max 0 (min 1 u) - max 0 (min 1 v)| ≤ |min 1 u - min 1 v| := by
    have := abs_max_sub_max_le_abs (min 1 u) (min 1 v) 0
    simpa [max_comm] using this
  exact h2.trans (h1.trans hu)

lemma lip_tent {δ : ℝ} (hδ : 0 < δ) : GenX.Lip (tent δ) :=
  ⟨1 / δ, by positivity, tent_lip hδ⟩

lemma heav_sq_le {δ : ℝ} (hδ : 0 < δ) (a b : ℝ) : (heav a - heav b) ^ 2 ≤ tent δ b + (a - b) ^ 2 / δ ^ 2 := by
  have hd : 0 ≤ (a - b) ^ 2 / δ ^ 2 := by positivity
  have ht := tent_nonneg δ b
  have h1 : (heav a - heav b) ^ 2 ≤ 1 := by
    have := abs_heav_sub_le a b
    nlinarith [abs_nonneg (heav a - heav b), sq_abs (heav a - heav b)]
  by_cases heq : heav a = heav b
  · rw [heq, sub_self, zero_pow two_ne_zero]
    linarith
  by_cases hb : |b| ≤ δ
  · rw [tent_eq_one hδ hb]
    linarith
  · have hab : δ < |a - b| := by
      by_contra hcon
      exact heq (heav_eq_of_lt (lt_of_le_of_lt (not_lt.1 hcon) (not_le.1 hb)))
    have : 1 < (a - b) ^ 2 / δ ^ 2 := by
      rw [lt_div_iff₀ (by positivity), one_mul]
      calc δ ^ 2 < |a - b| ^ 2 := by gcongr
        _ = (a - b) ^ 2 := sq_abs _
    linarith

lemma ms_heav_le {n : ℕ} {δ : ℝ} (hδ : 0 < δ) (a b : Fin n → ℝ) :
    ms (fun i => heav (a i) - heav (b i))
      ≤ (∑ i, tent δ (b i)) / n + ms (fun i => a i - b i) / δ ^ 2 := by
  unfold ms
  have h : ∑ i, (heav (a i) - heav (b i)) ^ 2 ≤ ∑ i, (tent δ (b i) + (a i - b i) ^ 2 / δ ^ 2) :=
    sum_le_sum fun i _ => heav_sq_le hδ _ _
  rw [sum_add_distrib, ← sum_div] at h
  have := div_le_div_of_nonneg_right h (Nat.cast_nonneg n)
  rw [add_div, div_right_comm] at this
  exact this

variable {M : ℕ}

/-- **Closeness through a step**: if X, X' are close in mean square and the tent averages of X' converge to
    constants that are small for small δ, then heav ∘ X and heav ∘ X' are close in mean square. -/
lemma close_heav {X X' : RVec M} (hc : Close X X')
    (hT : ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧ ∃ cδ : ℝ, cδ ≤ ε ∧
      ToConst (M := M) (fun n Ws => (∑ i, tent δ (X' n Ws i)) / n) cδ) :
    Close (fun n Ws i => heav (X n Ws i)) (fun n Ws i => heav (X' n Ws i)) := by
  rw [Close, msToZero_iff]
  intro ε hε
  obtain ⟨δ, hδ, cδ, hcδ, hTc⟩ := hT (ε / 4) (by positivity)
  have hA := hTc (ε / 4) (by positivity)
  have hB := (msToZero_iff.1 hc) (ε * δ ^ 2 / 2) (by positivity)
  refine tendsto_measure_zero_of_subset (fun n Ws hW => ?_) hA hB
  by_contra hcon
  simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hcon
  obtain ⟨h1, h2⟩ := hcon
  have hW' : ε ≤ ms (fun i => heav (X n Ws i) - heav (X' n Ws i)) := by
    have := hW
    simp only [Set.mem_setOf_eq] at this
    rwa [abs_of_nonneg (ms_nonneg _)] at this
  have hk := ms_heav_le (n := n) hδ (X n Ws) (X' n Ws)
  have h3 : (∑ i, tent δ (X' n Ws i)) / n < ε / 4 + cδ := by
    have := (abs_lt.1 h1).2
    linarith
  have h4 : ms (fun i => X n Ws i - X' n Ws i) / δ ^ 2 < ε / 2 := by
    rw [div_lt_iff₀ (by positivity)]
    rw [abs_of_nonneg (ms_nonneg _)] at h2
    linarith
  linarith

/-- A measurable function with no atom at 0 under a probability measure has small tent integrals for small
    δ. -/
lemma exists_tent_small {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {g : Ω → ℝ} (hg : Measurable g) (h0 : μ {ω | g ω = 0} = 0) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ : ℝ, 0 < δ ∧ ∫ ω, tent δ (g ω) ∂μ ≤ ε := by
  have hcont : ∀ δ : ℝ, Continuous (tent δ) := fun δ => by
    unfold tent
    fun_prop
  have hlim : Tendsto (fun j : ℕ => ∫ ω, tent (1 / ((j : ℝ) + 1)) (g ω) ∂μ) atTop (𝓝 (∫ _ω, (0 : ℝ) ∂μ)) := by
    refine tendsto_integral_of_dominated_convergence (fun _ => 1) (fun j => ?_) (integrable_const _)
      (fun j => Eventually.of_forall fun ω => ?_) ?_
    · exact ((hcont _).measurable.comp hg).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_of_nonneg (tent_nonneg _ _)]
      exact tent_le_one _ _
    · have hne : ∀ᵐ ω ∂μ, g ω ≠ 0 := by
        rw [ae_iff]
        simpa using h0
      filter_upwards [hne] with ω hω
      have hpos : 0 < |g ω| := abs_pos.2 hω
      obtain ⟨J, hJ⟩ := exists_nat_gt (2 / |g ω|)
      refine tendsto_const_nhds.congr' (Filter.eventually_atTop.2 ⟨J, fun j hj => ?_⟩)
      show (0 : ℝ) = tent (1 / ((j : ℝ) + 1)) (g ω)
      have hj' : (J : ℝ) ≤ j := Nat.cast_le.2 hj
      have h1 : 2 < |g ω| * ((j : ℝ) + 1) := by
        have := (div_lt_iff₀ hpos).1 hJ
        nlinarith
      have hu : 2 - |g ω| / (1 / ((j : ℝ) + 1)) < 0 := by
        have : |g ω| / (1 / ((j : ℝ) + 1)) = |g ω| * ((j : ℝ) + 1) := by field_simp
        rw [this]
        linarith
      unfold tent
      rw [min_eq_right (by linarith), max_eq_left hu.le]
  simp only [integral_zero] at hlim
  obtain ⟨j, hj⟩ := (hlim.eventually (gt_mem_nhds hε)).exists
  exact ⟨1 / ((j : ℝ) + 1), by positivity, hj.le⟩

end TensorEngine.Programs.AdamRelu
