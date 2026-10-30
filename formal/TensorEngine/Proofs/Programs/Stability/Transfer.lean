/- Stability of programs (round 3): averages (1/n) Σ_i f(G_i) of a pseudo-Lipschitz test function transfer
   between two width-indexed random arrays whose columns are close in mean square (`avg_transfer`,
   `avg_limit_transfer`). Statement list: `Stability/Perturb.lean`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Limits.Defs
import TensorEngine.Proofs.Programs.Stability.Basic

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ}

/-- ‖·‖² is pseudo-Lipschitz of degree 1 with constant 1 (sup norm). -/
lemma pseudoLipschitz_normSq {K : ℕ} : Limits.PseudoLipschitz (fun u : Fin K → ℝ => ‖u‖ ^ 2) 1 1 := by
  intro u u'
  have h1 : |‖u‖ - ‖u'‖| ≤ ‖u - u'‖ := abs_norm_sub_norm_le u u'
  have he : ‖u‖ ^ 2 - ‖u'‖ ^ 2 = (‖u‖ - ‖u'‖) * (‖u‖ + ‖u'‖) := by ring
  have hu := norm_nonneg u
  have hu' := norm_nonneg u'
  have hd := norm_nonneg (u - u')
  simp only [he, abs_mul, pow_one, one_mul, abs_of_nonneg (add_nonneg hu hu')]
  have h2 : |‖u‖ - ‖u'‖| * (‖u‖ + ‖u'‖) ≤ ‖u - u'‖ * (‖u‖ + ‖u'‖) :=
    mul_le_mul_of_nonneg_right h1 (add_nonneg hu hu')
  nlinarith

/-- Convergence in probability to a constant implies boundedness in probability. -/
lemma bddInProb_of_tendsto {Y : (n : ℕ) → (Idx M n → ℝ) → ℝ} (c : ℝ)
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n {Ws | ε ≤ |Y n Ws - c|}) atTop (nhds 0)) :
    BddInProb Y := by
  intro δ hδ
  refine ⟨c + 1, ?_⟩
  filter_upwards [ENNReal.tendsto_nhds_zero.1 (h 1 one_pos) δ hδ] with n hn
  refine (measure_mono fun Ws (hw : c + 1 < Y n Ws) => ?_).trans hn
  show 1 ≤ |Y n Ws - c|
  rw [le_abs]
  left
  linarith

/-- The m-th power of the sup norm is at most the sum of the m-th powers of the coordinates. -/
lemma norm_pow_le_sum {K : ℕ} (v : Fin K → ℝ) {m : ℕ} (hm : m ≠ 0) : ‖v‖ ^ m ≤ ∑ s, |v s| ^ m := by
  rcases isEmpty_or_nonempty (Fin K) with h | h
  · have : v = 0 := Subsingleton.elim _ _
    subst this
    simp [hm]
  obtain ⟨s0, -, hs0⟩ := exists_max_image univ (fun s => |v s|) univ_nonempty
  have h1 : ‖v‖ ≤ |v s0| := (pi_norm_le_iff_of_nonneg (abs_nonneg _)).2 fun s => by
    rw [Real.norm_eq_abs]
    exact hs0 s (mem_univ s)
  exact (pow_le_pow_left₀ (norm_nonneg _) h1 m).trans
    (single_le_sum (f := fun s => |v s| ^ m) (fun s _ => by positivity) (mem_univ s0))

/-- The squared sup norm is at most the sum of squares. -/
lemma norm_sq_le_sum_sq {K : ℕ} (v : Fin K → ℝ) : ‖v‖ ^ 2 ≤ ∑ s, v s ^ 2 := by
  simpa only [sq_abs] using norm_pow_le_sum v two_ne_zero

/-- The deterministic estimate behind `avg_transfer`: with S = (1/n) Σ ‖g_i‖² and Δ = Σ_s ms(g_s − g'_s),
    ((1/n) Σ f(g'_i) − (1/n) Σ f(g_i))² ≤ L² · 3 (1 + 4 S + Δ) · Δ. -/
lemma avg_diff_sq_le {n K : ℕ} (g g' : Fin n → Fin K → ℝ) {f : (Fin K → ℝ) → ℝ} {L : ℝ}
    (hf : Limits.PseudoLipschitz f L 1) :
    ((∑ i, f (g' i)) / n - (∑ i, f (g i)) / n) ^ 2
      ≤ L ^ 2 * (3 * (1 + 4 * ((∑ i, ‖g i‖ ^ 2) / n) + ∑ s, ms (fun i => g i s - g' i s)))
          * ∑ s, ms (fun i => g i s - g' i s) := by
  set Δ := ∑ s, ms (fun i => g i s - g' i s) with hΔ
  have hΔ0 : 0 ≤ Δ := sum_nonneg fun s _ => ms_nonneg _
  have hT0 : 0 ≤ (∑ i, ‖g i‖ ^ 2) / n := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    have h0 : ((∑ i, f (g' i)) / ((0 : ℕ) : ℝ) - (∑ i, f (g i)) / ((0 : ℕ) : ℝ)) = 0 := by
      rw [Nat.cast_zero, div_zero, div_zero, sub_self]
    rw [h0, zero_pow two_ne_zero]
    have h3 : 0 ≤ 3 * (1 + 4 * ((∑ i, ‖g i‖ ^ 2) / ((0 : ℕ) : ℝ)) + Δ) := by linarith
    exact mul_nonneg (mul_nonneg (sq_nonneg L) h3) hΔ0
  set N : ℝ := (n : ℝ) with hN
  have hN0 : 0 < N := Nat.cast_pos.2 hn
  set a : Fin n → ℝ := fun i => 1 + ‖g i‖ + ‖g' i‖ with ha
  set b : Fin n → ℝ := fun i => ‖g i - g' i‖ with hb
  set P := ∑ i, a i * b i with hP
  set A := ∑ i, a i ^ 2 with hA
  set B := ∑ i, b i ^ 2 with hB
  set T := ∑ i, ‖g i‖ ^ 2 with hT
  -- |Σ f(g') − Σ f(g)| ≤ |L| P
  have hD : |(∑ i, f (g' i)) - ∑ i, f (g i)| ≤ |L| * P := by
    rw [← sum_sub_distrib, hP, mul_sum]
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    have h := hf (g' i) (g i)
    rw [pow_one, norm_sub_rev] at h
    have hab : 0 ≤ (1 + ‖g' i‖ + ‖g i‖) * ‖g i - g' i‖ := by positivity
    calc |f (g' i) - f (g i)| ≤ L * (1 + ‖g' i‖ + ‖g i‖) * ‖g i - g' i‖ := h
      _ = L * ((1 + ‖g' i‖ + ‖g i‖) * ‖g i - g' i‖) := by ring
      _ ≤ |L| * ((1 + ‖g' i‖ + ‖g i‖) * ‖g i - g' i‖) := mul_le_mul_of_nonneg_right (le_abs_self L) hab
      _ = |L| * (a i * b i) := by simp only [ha, hb]; ring
  have hP0 : 0 ≤ P := sum_nonneg fun i _ => by simp only [ha, hb]; positivity
  have hcs : P ^ 2 ≤ A * B := sum_mul_sq_le_sq_mul_sq univ a b
  -- A ≤ 3 (N + 4 T + B)
  have hA3 : A ≤ 3 * (N + 4 * T + B) := by
    have : ∀ i, a i ^ 2 ≤ 3 * (1 + 4 * ‖g i‖ ^ 2 + b i ^ 2) := by
      intro i
      have h1 : ‖g' i‖ ≤ ‖g i‖ + b i := by
        have := norm_sub_norm_le (g' i) (g i)
        simp only [hb]
        rw [norm_sub_rev] at this
        linarith
      have h0 : 0 ≤ a i := by simp only [ha]; positivity
      have hle : a i ≤ 1 + 2 * ‖g i‖ + b i := by simp only [ha]; linarith
      have hb0 : 0 ≤ b i := norm_nonneg _
      have hg0 := norm_nonneg (g i)
      nlinarith [sq_nonneg (1 - 2 * ‖g i‖), sq_nonneg (1 - b i), sq_nonneg (2 * ‖g i‖ - b i)]
    calc A ≤ ∑ i, 3 * (1 + 4 * ‖g i‖ ^ 2 + b i ^ 2) := sum_le_sum fun i _ => this i
      _ = 3 * (N + 4 * T + B) := by
        simp only [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul,
          mul_one, hN, hT, hB]
  -- B ≤ N Δ
  have hBΔ : B / N ≤ Δ := by
    have : B ≤ ∑ i, ∑ s, (g i s - g' i s) ^ 2 :=
      sum_le_sum fun i _ => norm_sq_le_sum_sq (g i - g' i)
    rw [hΔ]
    simp only [ms]
    rw [← sum_div, sum_comm]
    exact div_le_div_of_nonneg_right this hN0.le
  have hB0 : 0 ≤ B := sum_nonneg fun _ _ => sq_nonneg _
  have hAN : A / N ≤ 3 * (1 + 4 * (T / N) + Δ) := by
    rw [div_le_iff₀ hN0]
    have : B ≤ Δ * N := by rwa [div_le_iff₀ hN0] at hBΔ
    nlinarith [div_mul_cancel₀ T hN0.ne']
  have hPN : (P / N) ^ 2 ≤ (A / N) * (B / N) := by
    rw [div_pow, div_mul_div_comm, ← sq]
    exact div_le_div_of_nonneg_right hcs (by positivity)
  have hDN : |(∑ i, f (g' i)) / N - (∑ i, f (g i)) / N| ≤ |L| * (P / N) := by
    rw [← sub_div, abs_div, abs_of_pos hN0, mul_div_assoc']
    exact div_le_div_of_nonneg_right hD hN0.le
  calc ((∑ i, f (g' i)) / N - (∑ i, f (g i)) / N) ^ 2
      = |(∑ i, f (g' i)) / N - (∑ i, f (g i)) / N| ^ 2 := (sq_abs _).symm
    _ ≤ (|L| * (P / N)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) hDN 2
    _ = L ^ 2 * (P / N) ^ 2 := by rw [mul_pow, sq_abs]
    _ ≤ L ^ 2 * ((A / N) * (B / N)) := mul_le_mul_of_nonneg_left hPN (sq_nonneg L)
    _ ≤ L ^ 2 * (3 * (1 + 4 * (T / N) + Δ) * Δ) := by
        refine mul_le_mul_of_nonneg_left ?_ (sq_nonneg L)
        exact mul_le_mul hAN hBΔ (div_nonneg hB0 hN0.le) (by positivity)
    _ = _ := by ring

/-- A finite sum of mean squares that each → 0 in probability → 0 in probability. -/
lemma sum_msToZero {K : ℕ} {V : Fin K → (n : ℕ) → (Idx M n → ℝ) → Fin n → ℝ} (h : ∀ s, MsToZero (V s)) :
    ∀ τ : ℝ, 0 < τ → Tendsto (fun n => matsLaw M n {Ws | τ ≤ ∑ s, ms (V s n Ws)}) atTop (nhds 0) := by
  intro τ hτ
  rcases Nat.eq_zero_or_pos K with hK | hK
  · subst hK
    refine tendsto_measure_zero_of_subset' (A := fun _ => ∅) (fun n Ws (hw : τ ≤ _) => ?_) (by simp)
    simp at hw
    linarith
  have hsub : ∀ n, {Ws | τ ≤ ∑ s, ms (V s n Ws)} ⊆ ⋃ s, {Ws | τ / K ≤ ms (V s n Ws)} := by
    intro n Ws hw
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_ofPred_eq, not_exists, not_le] at hc
    have hw' : τ ≤ ∑ s, ms (V s n Ws) := hw
    have hlt : ∑ s, ms (V s n Ws) < ∑ _s : Fin K, τ / K :=
      sum_lt_sum_of_nonempty (univ_nonempty_iff.2 ⟨⟨0, hK⟩⟩) fun s _ => hc s
    have hKr : (K : ℝ) ≠ 0 := by positivity
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_div_cancel₀ _ hKr] at hlt
    linarith
  have hsum : Tendsto (fun n => ∑ s : Fin K, matsLaw M n {Ws | τ / K ≤ ms (V s n Ws)}) atTop (nhds 0) := by
    simpa using tendsto_finsetSum univ fun s _ => h s (τ / K) (by positivity)
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
    fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _)

/-- Averages of a pseudo-Lipschitz (degree 1) test function transfer between two arrays whose columns are
    close in mean square, when the first array's mean squared norm is bounded in probability. -/
theorem avg_transfer {K : ℕ} (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hd : ∀ s : Fin K, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
    (hb : BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ 2) / n))
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} (hf : Limits.PseudoLipschitz f L 1) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n|}) atTop (nhds 0) := by
  intro ε hε
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := hb (δ / 2) (ENNReal.half_pos hδ.ne')
  set c : ℝ := 3 * L ^ 2 * (2 + 4 * |B|) with hc
  have hc0 : 0 ≤ c := by positivity
  set τ : ℝ := min 1 (ε ^ 2 / (c + 1)) with hτ
  have hτ0 : 0 < τ := lt_min one_pos (by positivity)
  have hΔ := sum_msToZero (V := fun s n Ws i => G n Ws i s - G' n Ws i s) hd τ hτ0
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 hΔ (δ / 2) (ENNReal.half_pos hδ.ne')] with n h1 h2
  refine (measure_mono (t := {Ws | B < (∑ i, ‖G n Ws i‖ ^ 2) / n} ∪
      {Ws | τ ≤ ∑ s, ms (fun i => G n Ws i s - G' n Ws i s)}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add h1 h2).trans (ENNReal.add_halves δ).le))
  intro Ws hw
  have hw' : ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n| := hw
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_lt, not_le] at hcon
  obtain ⟨hS, hΔτ⟩ := hcon
  have hle := avg_diff_sq_le (G n Ws) (G' n Ws) hf
  set S := (∑ i, ‖G n Ws i‖ ^ 2) / n
  set Δ := ∑ s, ms (fun i => G n Ws i s - G' n Ws i s)
  have hS0 : 0 ≤ S := div_nonneg (sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg n)
  have hΔ0 : 0 ≤ Δ := sum_nonneg fun s _ => ms_nonneg _
  have hτ1 : τ ≤ 1 := min_le_left _ _
  have hτ2 : τ ≤ ε ^ 2 / (c + 1) := min_le_right _ _
  have hSB : S ≤ |B| := hS.trans (le_abs_self B)
  have h3 : 3 * (1 + 4 * S + Δ) ≤ 3 * (2 + 4 * |B|) := by linarith
  have h4 : L ^ 2 * (3 * (1 + 4 * S + Δ)) * Δ ≤ c * τ := by
    have h5 : L ^ 2 * (3 * (1 + 4 * S + Δ)) ≤ L ^ 2 * (3 * (2 + 4 * |B|)) :=
      mul_le_mul_of_nonneg_left h3 (sq_nonneg L)
    have h6 : L ^ 2 * (3 * (1 + 4 * S + Δ)) * Δ ≤ L ^ 2 * (3 * (2 + 4 * |B|)) * τ :=
      mul_le_mul h5 hΔτ.le hΔ0 (by positivity)
    rw [hc]
    linarith
  have h6 : c * τ ≤ c * (ε ^ 2 / (c + 1)) := mul_le_mul_of_nonneg_left hτ2 hc0
  have h7 : c * (ε ^ 2 / (c + 1)) < ε ^ 2 := by
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith [pow_pos hε 2]
  have h8 : ε ^ 2 ≤ ((∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n) ^ 2 := by
    rw [← sq_abs (_ - _)]
    exact pow_le_pow_left₀ hε.le hw' 2
  linarith

/-- The limit in probability of the first array's averages transfers to the second array (the first array's
    mean squared norm converging in probability to some c2 makes it bounded in probability). -/
theorem avg_limit_transfer {K : ℕ} (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hd : ∀ s : Fin K, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s)) (c2 : ℝ)
    (h2 : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, ‖G n Ws i‖ ^ 2) / n - c2|}) atTop (nhds 0))
    {f : (Fin K → ℝ) → ℝ} {L : ℝ} (hf : Limits.PseudoLipschitz f L 1) (c : ℝ)
    (hc : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G n Ws i)) / n - c|}) atTop (nhds 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw M n
      {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - c|}) atTop (nhds 0) := by
  intro ε hε
  have ht := avg_transfer G G' hd (bddInProb_of_tendsto c2 h2) hf (ε / 2) (by linarith)
  refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_) ht (hc (ε / 2) (by linarith))
  have hw' : ε ≤ |(∑ i, f (G' n Ws i)) / n - c| := hw
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hcon
  have := abs_sub_le ((∑ i, f (G' n Ws i)) / n) ((∑ i, f (G n Ws i)) / n) c
  linarith [hcon.1, hcon.2]

end TensorEngine.Programs.Stab
