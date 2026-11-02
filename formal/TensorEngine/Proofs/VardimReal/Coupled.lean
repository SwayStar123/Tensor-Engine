import TensorEngine.Proofs.VardimReal.Exchange
import TensorEngine.Proofs.VardimReal.Reduction
import TensorEngine.Proofs.Limits.Defs

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal

/-! Qualitative real-profile transfer for engine executions; constants grow exponentially in the horizon. -/

noncomputable section

attribute [local instance] Classical.propDecidable

namespace TensorEngine.VardimReal

private theorem abs_sum_le_norm {d : ℕ} (v : Vec d) :
    |∑ i, v i| ≤ Real.sqrt d * ‖v‖ := by
  have hh := sum_mul_sq_le_sq_mul_sq (univ : Finset (Fin d)) (fun _ => (1 : ℝ)) (fun i => v i)
  simp only [one_mul, one_pow, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one] at hh
  rw [← EuclideanSpace.real_norm_sq_eq] at hh
  apply (sq_le_sq₀ (abs_nonneg _) (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))).1
  simpa only [sq_abs, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)] using hh

/-- An ℓ¹-Lipschitz test is pseudo-Lipschitz of degree 1 (sup norm). -/
theorem pl1_of_lipschitz {k : ℕ} {Lψ : ℝ} {ψ : (Fin k → ℝ) → ℝ} (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) : Limits.PseudoLipschitz ψ (Lψ * k) 1 := by
  intro u v
  have hs : ∑ j, |u j - v j| ≤ k * ‖u - v‖ := by
    calc ∑ j, |u j - v j| ≤ ∑ _j : Fin k, ‖u - v‖ :=
          sum_le_sum fun j _ => by simpa [Real.norm_eq_abs] using norm_le_pi_norm (u - v) j
      _ = k * ‖u - v‖ := by simp
  have h1 : (1 : ℝ) ≤ (1 + ‖u‖ + ‖v‖) ^ 1 := by
    rw [pow_one]
    linarith [norm_nonneg u, norm_nonneg v]
  calc |ψ u - ψ v| ≤ Lψ * (k * ‖u - v‖) := (hψ u v).trans (mul_le_mul_of_nonneg_left hs hLψ)
    _ = Lψ * k * 1 * ‖u - v‖ := by ring
    _ ≤ _ := by gcongr

/-- Centering cancels ψ(0); the two terms control coordinate errors and the denominator change. -/
theorem vector_average_comparison {a A T : ℕ} (h : a ≤ A) (ha : 0 < a) (hA : 0 < A)
    (x : Fin T → Vec a) (y : Fin T → Vec A) (ψ : (Fin T → ℝ) → ℝ)
    {L : ℝ} (hL : 0 ≤ L) (hψ : ∀ u v, |ψ u - ψ v| ≤ L * ∑ j, |u j - v j|) :
    |(∑ i : Fin a, ψ (fun j => x j i)) / a - (∑ i : Fin A, ψ (fun j => y j i)) / A| ≤
      ((A : ℝ) / a) * L * ∑ j, ‖pad (x j) - y j‖ / Real.sqrt A +
      ((A : ℝ) / a - 1) * L * ∑ j, ‖y j‖ / Real.sqrt A := by
  let z : Vec a := WithLp.toLp 2 fun i => ψ (fun j => x j i) - ψ 0
  let w : Vec A := WithLp.toLp 2 fun i => ψ (fun j => y j i) - ψ 0
  have he : ‖pad z - w‖ ≤ L * ∑ j, ‖pad (x j) - y j‖ := by
    apply norm_le_sum _ (fun j => pad (x j) - y j) hL
    intro i
    by_cases hi : i.val < a
    · simpa [z, w, pad, hi] using hψ (fun j => x j ⟨i, hi⟩) (fun j => y j i)
    · simpa [z, w, pad, hi] using hψ 0 (fun j => y j i)
  have hw : ‖w‖ ≤ L * ∑ j, ‖y j‖ := by
    apply norm_le_sum _ y hL
    intro i
    simpa [w] using hψ (fun j => y j i) 0
  have hp : (∑ i : Fin A, pad z i) = ∑ i : Fin a, z i := by
    have hh := sum_pad h (fun i => pad z i)
    convert hh using 1
    · apply sum_congr rfl
      intro i _
      by_cases hi : i.val < a
      all_goals simp [pad, hi]
    · simp [pad]
  have hs : |(∑ i : Fin a, z i) - ∑ i : Fin A, w i| ≤
      Real.sqrt A * (L * ∑ j, ‖pad (x j) - y j‖) := by
    rw [← hp, ← sum_sub_distrib]
    exact (abs_sum_le_norm (pad z - w)).trans
      (mul_le_mul_of_nonneg_left he (Real.sqrt_nonneg _))
  have ht : |∑ i, w i| ≤ Real.sqrt A * (L * ∑ j, ‖y j‖) :=
    (abs_sum_le_norm w).trans (mul_le_mul_of_nonneg_left hw (Real.sqrt_nonneg _))
  have ha' : (0 : ℝ) < a := by exact_mod_cast ha
  have hA' : (0 : ℝ) < A := by exact_mod_cast hA
  have hd : 0 ≤ 1 / (a : ℝ) - 1 / (A : ℝ) := by
    exact sub_nonneg.2 (one_div_le_one_div_of_le ha' (by exact_mod_cast h))
  have hc : (∑ i : Fin a, ψ (fun j => x j i)) / a -
      (∑ i : Fin A, ψ (fun j => y j i)) / A =
      ((∑ i : Fin a, z i) - ∑ i : Fin A, w i) / a +
        (1 / (a : ℝ) - 1 / (A : ℝ)) * ∑ i : Fin A, w i := by
    simp only [z, w, sum_sub_distrib, sum_const, card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    field_simp
    ring
  rw [hc]
  calc
    _ ≤ |((∑ i : Fin a, z i) - ∑ i : Fin A, w i) / a| +
        |(1 / (a : ℝ) - 1 / (A : ℝ)) * ∑ i : Fin A, w i| := abs_add_le _ _
    _ = |(∑ i : Fin a, z i) - ∑ i : Fin A, w i| / a +
        (1 / (a : ℝ) - 1 / (A : ℝ)) * |∑ i : Fin A, w i| := by
      rw [abs_div, abs_of_pos ha', abs_mul, abs_of_nonneg hd]
    _ ≤ (Real.sqrt A * (L * ∑ j, ‖pad (x j) - y j‖)) / a +
        (1 / (a : ℝ) - 1 / (A : ℝ)) * (Real.sqrt A * (L * ∑ j, ‖y j‖)) :=
      add_le_add (div_le_div_of_nonneg_right hs ha'.le) (mul_le_mul_of_nonneg_left ht hd)
    _ = _ := by
      simp_rw [← sum_div]
      have hsq := Real.sq_sqrt hA'.le
      have hroot := (Real.sqrt_pos.2 hA').ne'
      field_simp
      rw [hsq]
      ring

variable {C : Type} [DecidableEq C] (S : Spec C) {n N : C → ℕ}

/-- The empirical Lipschitz test on one class of the actual engine execution. -/
def empiricalAverage (N : C → ℕ) {T : ℕ} (H : Fin T → ℕ → ℝ) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  (∑ i : Fin (N c), ψ (history S c H i)) / N c

private theorem history_error_le {T : ℕ}
    (G H : Fin T → ℕ → ℝ) (c : C) (j : Fin T) :
    ‖pad (WithLp.toLp 2 fun i : Fin (n c) => history S c G i j) -
        (WithLp.toLp 2 fun i : Fin (N c) => history S c H i j)‖ / Real.sqrt (N c) ≤
      error S n N G H j := by
  by_cases hc : S.outputClass j = c
  · simp only [history, hc, ite_true]
    unfold error
    rw [hc]
    rfl
  · have hz : ∀ (d : ℕ) (H : Fin T → ℕ → ℝ),
        (WithLp.toLp 2 fun i : Fin d => history S c H i j) = 0 := by
      intro d H
      ext i
      simp [history, hc]
    rw [hz, hz]
    have hp : pad (0 : Vec (n c)) = (0 : Vec (N c)) := by
      ext i
      simp [pad]
    rw [hp, sub_self, norm_zero, zero_div]
    exact div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)

private theorem history_size_le {T : ℕ} (H : Fin T → ℕ → ℝ) (c : C) (j : Fin T) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) => history S c H i j)‖ / Real.sqrt (N c) ≤
      historySize S N H j := by
  by_cases hc : S.outputClass j = c
  · simp only [history, hc, ite_true, historySize]
    rw [hc]
  · have hz : (WithLp.toLp 2 fun i : Fin (N c) => history S c H i j) = 0 := by
      ext i
      simp [history, hc]
    rw [hz, norm_zero, zero_div]
    exact div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)

/-- The centered comparison includes deleted coordinates in the padded error and controls the denominator. -/
theorem empirical_comparison (h : ∀ c, n c ≤ N c) (hn : ∀ c, 0 < n c) (hN : ∀ c, 0 < N c)
    {T : ℕ} (G H : Fin T → ℕ → ℝ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    {Lψ δ : ℝ} (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|)
    (hloss : 1 - (n c : ℝ) / N c ≤ δ) (hhalf : δ ≤ 1 / 2) :
    |empiricalAverage S n G c ψ - empiricalAverage S N H c ψ| ≤
      2 * Lψ * ∑ j, error S n N G H j + 2 * δ * Lψ * ∑ j, historySize S N H j := by
  have hn' : (0 : ℝ) < n c := by exact_mod_cast hn c
  have hN' : (0 : ℝ) < N c := by exact_mod_cast hN c
  have hle : (n c : ℝ) ≤ N c := by exact_mod_cast h c
  have hδ : 0 ≤ δ := (sub_nonneg.2 ((div_le_one hN').2 hle)).trans hloss
  have hraw : (N c : ℝ) - n c ≤ δ * N c := by
    have hh := (div_le_iff₀ hN').1 (show ((N c : ℝ) - n c) / N c ≤ δ by
      convert hloss using 1
      field_simp)
    exact hh
  have hratio : (N c : ℝ) / n c ≤ 2 := by
    apply (div_le_iff₀ hn').2
    nlinarith
  have hden : (N c : ℝ) / n c - 1 ≤ 2 * δ := by
    apply (sub_le_iff_le_add).2
    apply (div_le_iff₀ hn').2
    nlinarith [mul_le_mul_of_nonneg_left ((div_le_iff₀ hn').1 hratio) hδ]
  have hden0 : 0 ≤ (N c : ℝ) / n c - 1 := sub_nonneg.2 ((one_le_div hn').2 hle)
  have he := vector_average_comparison (h c) (hn c) (hN c)
    (fun j => WithLp.toLp 2 fun i => history S c G i j)
    (fun j => WithLp.toLp 2 fun i => history S c H i j) ψ hLψ hψ
  change |empiricalAverage S n G c ψ - empiricalAverage S N H c ψ| ≤ _ at he
  calc
    _ ≤ _ := he
    _ ≤ ((N c : ℝ) / n c) * Lψ * ∑ j, error S n N G H j +
        ((N c : ℝ) / n c - 1) * Lψ * ∑ j, historySize S N H j := by
      gcongr with j _ j _
      · exact history_error_le S G H c j
      · exact history_size_le S H c j
    _ ≤ _ := by
      apply add_le_add
      · exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hratio hLψ)
          (sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))
      · exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hden hLψ)
          (sum_nonneg fun j _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _))

private theorem continuous_test {T : ℕ} {ψ : (Fin T → ℝ) → ℝ} {Lψ : ℝ} (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) : Continuous ψ := by
  apply LipschitzWith.continuous (K := ⟨Lψ * T, by positivity⟩)
  apply LipschitzWith.of_dist_le_mul
  intro u v
  have hh : ∑ j, |u j - v j| ≤ (T : ℝ) * dist u v := by
    calc
      _ ≤ ∑ _j : Fin T, dist u v := sum_le_sum fun j _ => by
        simpa only [Real.dist_eq] using dist_le_pi_dist u v j
      _ = _ := by simp
  exact (hψ u v).trans (by
    change Lψ * ∑ j, |u j - v j| ≤ (Lψ * (T : ℝ)) * dist u v
    nlinarith [mul_le_mul_of_nonneg_left hh hLψ])

private theorem continuous_average (N : C → ℕ) {T : ℕ} {L : ℝ}
    (P : LipschitzProgram S T L)
    (c : C) {ψ : (Fin T → ℝ) → ℝ} (hψ : Continuous ψ) :
    Continuous (fun W : WIdx S N → ℝ => empiricalAverage S N (execute S N W T) c ψ) := by
  apply Continuous.div_const
  apply continuous_finsetSum
  intro i _
  apply hψ.comp
  apply continuous_pi
  intro j
  unfold history
  split_ifs
  · exact continuous_execute S N P T le_rfl j i
  · exact continuous_const

/-- The empirical average of a Lipschitz test of the engine execution is measurable. -/
theorem measurable_empiricalAverage (N : C → ℕ) {T : ℕ} {L Lψ : ℝ}
    (P : LipschitzProgram S T L) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) :
    Measurable (fun W : WIdx S N → ℝ => empiricalAverage S N (execute S N W T) c ψ) :=
  (continuous_average S N P c (continuous_test hLψ hψ)).measurable

private theorem measurable_error (h : ∀ c, n c ≤ N c) {T : ℕ} {L : ℝ}
    (P : LipschitzProgram S T L)
    (j : Fin T) : Measurable (fun W => error S n N
      (execute S n (crop S h W) T) (execute S N W T) j) := by
  have hc : Continuous (crop S h) := continuous_pi fun _ => continuous_apply _
  have hs : Continuous (fun W => pad (WithLp.toLp 2 fun i : Fin (n (S.outputClass j)) =>
      execute S n (crop S h W) T j i) : (WIdx S N → ℝ) → Vec (N (S.outputClass j))) := by
    apply (PiLp.continuous_toLp 2 _).comp
    apply continuous_pi
    intro i
    split_ifs
    · exact (continuous_execute S n P T le_rfl j _).comp hc
    · exact continuous_const
  have hl := (PiLp.continuous_toLp 2 _).comp
    (continuous_pi fun i : Fin (N (S.outputClass j)) => continuous_execute S N P T le_rfl j i)
  exact ((hs.sub hl).norm.div_const _).measurable

/-- The centered test coefficient needs only its Lipschitz constant; ψ(0) cancels exactly. -/
def testBudget (T : ℕ) (K L R Lψ : ℝ) : ℝ :=
  2 * Lψ * (∑ j : Fin T, errorBudget S T K L R j) +
    2 * Lψ * ∑ j : Fin T, normBudget S T K L R j

/-- Expected absolute empirical discrepancy on the good event is explicitly O(√δ). -/
theorem empirical_expectation {T : ℕ} {K L R δ Lψ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    (h : ∀ c, n c ≤ N c) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) :
    (∫⁻ W, if W ∈ G then ENNReal.ofReal
        |empiricalAverage S n (execute S n (crop S h W) T) c ψ -
          empiricalAverage S N (execute S N W T) c ψ| else 0 ∂law S N) ≤
      ENNReal.ofReal (testBudget S T K L R Lψ * Real.sqrt δ) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    have hδ : 0 ≤ δ := P₀.loss_nonneg
    have hδs : δ ≤ Real.sqrt δ := Real.le_sqrt_self_iff.2 (by linarith [P₀.half])
    by_cases hT : T = 0
    · subst T
      have hz : ∀ (H : Fin 0 → ℕ → ℝ) i, history S c H i = (0 : Fin 0 → ℝ) :=
        fun _ _ => Subsingleton.elim _ _
      have hn0 : (n c : ℝ) ≠ 0 := by exact_mod_cast (P₀.small_pos c).ne'
      have hN0 : (N c : ℝ) ≠ 0 := by exact_mod_cast (P₀.large_pos c).ne'
      simp [empiricalAverage, hz, hn0, hN0]
    have hR := P₀.R_nonneg (Nat.pos_of_ne_zero hT)
    have hK := P₀.K_nonneg
    have hL := P₀.L_nonneg
    have hU : ∀ j : Fin T, 0 ≤ normBudget S T K L R j := by
      intro j
      unfold normBudget biasBudget
      positivity
    have hE : ∀ j : Fin T, 0 ≤ errorBudget S T K L R j := by
      intro j
      unfold errorBudget forcingBudget inputBudget normBudget biasBudget
      positivity
    have hUs : 0 ≤ ∑ j : Fin T, normBudget S T K L R j := sum_nonneg fun j _ => hU j
    have herr : ∀ W (j : Fin T), 0 ≤ error S n N
        (execute S n (crop S h W) T) (execute S N W T) j :=
      fun _ _ => div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
    let f := fun j : Fin T => fun W => if W ∈ G then ENNReal.ofReal (error S n N
      (execute S n (crop S h W) T) (execute S N W T) j) else 0
    have hm : ∀ j, Measurable (f j) := fun j => Measurable.ite hG
      (ENNReal.measurable_ofReal.comp (measurable_error S h P₀.toLipschitzProgram j))
      measurable_const
    calc
      _ ≤ ∫⁻ W, ENNReal.ofReal (2 * Lψ) * ∑ j, f j W +
          ENNReal.ofReal (2 * δ * Lψ * ∑ j : Fin T, normBudget S T K L R j) ∂law S N := by
        apply lintegral_mono
        intro W
        by_cases hW : W ∈ G
        · simp only [f, hW, ite_true]
          rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => herr W j),
            ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add
              (mul_nonneg (by positivity) (sum_nonneg fun j _ => herr W j)) (by positivity)]
          apply ENNReal.ofReal_le_ofReal
          have he := empirical_comparison S h (P W hW).small_pos (P W hW).large_pos
            (execute S n (crop S h W) T) (execute S N W T) c ψ hLψ hψ ((P W hW).loss c) (P W hW).half
          apply he.trans
          gcongr with j _
          simpa only [historySize, execute_at, nextE] using execution_norm_bound S (P W hW) j.isLt
        · simp [hW]
      _ = ENNReal.ofReal (2 * Lψ) * ∑ j, ∫⁻ W, f j W ∂law S N +
          ENNReal.ofReal (2 * δ * Lψ * ∑ j : Fin T, normBudget S T K L R j) := by
        rw [lintegral_add_left (f := fun W => ENNReal.ofReal (2 * Lψ) * ∑ j, f j W)
          (measurable_const.mul (Finset.measurable_sum _ fun j _ => hm j)),
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_finsetSum _ (fun j _ => hm j)]
        simp
      _ ≤ ENNReal.ofReal (2 * Lψ) * ∑ j : Fin T,
          ENNReal.ofReal (errorBudget S T K L R j * Real.sqrt δ) +
          ENNReal.ofReal (2 * δ * Lψ * ∑ j : Fin T, normBudget S T K L R j) := by
        gcongr with j
        exact execution_error_expectation S G hG hInv P j.isLt h
      _ ≤ _ := by
        rw [← ENNReal.ofReal_sum_of_nonneg (fun j _ => mul_nonneg (hE j) (Real.sqrt_nonneg _)),
          ← ENNReal.ofReal_mul (by positivity), ← ENNReal.ofReal_add
            (mul_nonneg (by positivity) (sum_nonneg fun j _ => mul_nonneg (hE j) (Real.sqrt_nonneg _)))
            (by positivity)]
        apply ENNReal.ofReal_le_ofReal
        simp only [← sum_mul, testBudget]
        nlinarith [mul_le_mul_of_nonneg_right hδs
          (mul_nonneg (by positivity : 0 ≤ 2 * Lψ) hUs)]
  · have he : G = ∅ := Set.not_nonempty_iff_eq_empty.1 hne
    simp [he]

/-- Markov on the good-event discrepancy gives the closed-event bound required by two_limit. -/
theorem empirical_probability {T : ℕ} {K L R δ Lψ : ℝ}
    (G : Set (WIdx S N → ℝ)) (hG : MeasurableSet G)
    (hInv : ∀ π : CoordinatePerm N, ∀ W, permuteWeights S π W ∈ G ↔ W ∈ G)
    (P : ∀ W ∈ G, PropagationAssumptions S n N W T K L R δ)
    (h : ∀ c, n c ≤ N c) (c : C) (ψ : (Fin T → ℝ) → ℝ) (hLψ : 0 ≤ Lψ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|) {t : ℝ} (ht : 0 < t) :
    law S N {W | t ≤ |empiricalAverage S n (execute S n (crop S h W) T) c ψ -
        empiricalAverage S N (execute S N W T) c ψ|} ≤
      law S N Gᶜ + ENNReal.ofReal (testBudget S T K L R Lψ * Real.sqrt δ / t) := by
  by_cases hne : G.Nonempty
  · obtain ⟨W₀, hW₀⟩ := hne
    let P₀ := P W₀ hW₀
    let X := fun W => empiricalAverage S n (execute S n (crop S h W) T) c ψ -
      empiricalAverage S N (execute S N W T) c ψ
    let f := fun W => if W ∈ G then ENNReal.ofReal |X W| else 0
    have hc : Continuous (crop S h) := continuous_pi fun _ => continuous_apply _
    have hψc := continuous_test hLψ hψ
    have hmX : Measurable X := ((continuous_average S n P₀.toLipschitzProgram c hψc).comp
      hc |>.sub (continuous_average S N P₀.toLipschitzProgram c hψc)).measurable
    have hm : Measurable f := Measurable.ite hG
      (ENNReal.measurable_ofReal.comp (continuous_abs.measurable.comp hmX)) measurable_const
    have hs : {W | t ≤ |X W|} ⊆ Gᶜ ∪ {W | ENNReal.ofReal t ≤ f W} := by
      intro W hW
      by_cases hg : W ∈ G
      · exact Or.inr (by simpa only [Set.mem_ofPred_eq, f, hg, ite_true] using ENNReal.ofReal_le_ofReal hW)
      · exact Or.inl hg
    calc
      _ ≤ law S N Gᶜ + law S N {W | ENNReal.ofReal t ≤ f W} :=
        (measure_mono hs).trans (measure_union_le _ _)
      _ ≤ law S N Gᶜ + (∫⁻ W, f W ∂law S N) / ENNReal.ofReal t :=
        add_le_add le_rfl (meas_ge_le_lintegral_div hm.aemeasurable
          (ENNReal.ofReal_pos.2 ht).ne' (by simp))
      _ ≤ law S N Gᶜ + ENNReal.ofReal (testBudget S T K L R Lψ * Real.sqrt δ) / ENNReal.ofReal t := by
        gcongr
        exact empirical_expectation S G hG hInv P h c ψ hLψ hψ
      _ = _ := by rw [ENNReal.ofReal_div_of_pos ht]
  · have hs : {W | t ≤ |empiricalAverage S n (execute S n (crop S h W) T) c ψ -
        empiricalAverage S N (execute S N W T) c ψ|} ⊆ Gᶜ := by
      simp [Set.not_nonempty_iff_eq_empty.1 hne]
    exact (measure_mono hs).trans (le_add_right le_rfl)

/-- Total extension of top-left cropping for the finitely many widths before profile domination. -/
def cropSeed (n N : C → ℕ) (W : WIdx S N → ℝ) : WIdx S n → ℝ :=
  if h : ∀ c, n c ≤ N c then crop S h W else 0

omit [DecidableEq C] in
private theorem cropSeed_eq (h : ∀ c, n c ≤ N c) (W : WIdx S N → ℝ) :
    cropSeed S n N W = crop S h W := by simp [cropSeed, h]

omit [DecidableEq C] in
/-- Eventual domination makes the total crop preserve the small Gaussian law. -/
theorem cropSeed_measurePreserving (n N : ℕ → C → ℕ)
    (h : ∀ᶠ m in atTop, ∀ c, n m c ≤ N m c) :
    ∀ᶠ m in atTop, MeasurePreserving (cropSeed S (n m) (N m)) (law S (N m)) (law S (n m)) := by
  filter_upwards [h] with m hm
  have he : cropSeed S (n m) (N m) = crop S hm := funext (cropSeed_eq S hm)
  rw [he]
  exact crop_measurePreserving S hm

/-- Explicit vanishing comparison rate used for the two-limit coupling hypothesis. -/
def couplingRate (T : ℕ) (K L R Lψ : ℝ) (η : ℕ → ℝ) (j : ℕ) (t : ℝ) : ℝ≥0∞ :=
  ENNReal.ofReal ((1 + testBudget S T K L R Lψ / t) * Real.sqrt (η j))

/-- Structural profiles give the vanishing rate and closed-event bound he and hc consumed by two_limit. -/
theorem coupling_two_limit_hc (n : ℕ → C → ℕ) (N : ℕ → ℕ → C → ℕ)
    {T : ℕ} {Q L R Lψ : ℝ} (hR : 0 ≤ R) (hLψ : 0 ≤ Lψ)
    (P : LipschitzProgram S T L)
    (η : ℕ → ℝ) (hη : ∀ j, 0 < η j) (hhalf : ∀ j, η j ≤ 1 / 2)
    (hηlim : Tendsto η atTop (nhds 0))
    (hN : ∀ j, ∀ᶠ m in atTop, ∀ c, 0 < N j m c)
    (hle : ∀ j, ∀ᶠ m in atTop, ∀ c, n m c ≤ N j m c)
    (hloss : ∀ j, ∀ᶠ m in atTop, ∀ c, 1 - (n m c : ℝ) / N j m c ≤ η j)
    (hQ : ∀ j, ∀ᶠ m in atTop, ∀ w, (N j m (S.target w) : ℝ) / N j m (S.source w) ≤ Q)
    (haspect : ∀ j, ∀ᶠ m in atTop, ∀ k < T,
      Real.sqrt (N j m (S.inputClass k)) ≤ R * Real.sqrt (N j m (S.outputClass k)))
    (hgrowth : ∀ j w, Tendsto (fun m => N j m (S.source w) + N j m (S.target w)) atTop atTop)
    (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ l, |u l - v l|) :
    (∀ t > 0, Tendsto (fun j => couplingRate S T (8 * Real.sqrt (1 + Q)) L R Lψ η j t)
      atTop (nhds 0)) ∧
    ∀ j t, 0 < t → ∀ᶠ m in atTop,
      law S (N j m) {W | t ≤ |empiricalAverage S (n m)
          (execute S (n m) (cropSeed S (n m) (N j m) W) T) c ψ -
        empiricalAverage S (N j m) (execute S (N j m) W T) c ψ|} ≤
        couplingRate S T (8 * Real.sqrt (1 + Q)) L R Lψ η j t := by
  let K := 8 * Real.sqrt (1 + Q)
  have hK : 0 ≤ K := by
    dsimp [K]
    positivity
  have hC : 0 ≤ testBudget S T K L R Lψ := by
    have hL := P.L_nonneg
    unfold testBudget errorBudget forcingBudget inputBudget normBudget biasBudget
    positivity
  constructor
  · intro t _
    have hh := (tendsto_const_nhds (x := 1 + testBudget S T K L R Lψ / t)).mul
      (Real.continuous_sqrt.continuousAt.tendsto.comp hηlim)
    simpa only [Real.sqrt_zero, mul_zero, ENNReal.ofReal_zero, couplingRate, K, Function.comp_def] using
      ENNReal.continuous_ofReal.continuousAt.tendsto.comp hh
  · intro j t ht
    have hop := operator_event_probability S (N j) (hN j) (hQ j) (hgrowth j)
    have heps : (0 : ℝ≥0∞) < ENNReal.ofReal (Real.sqrt (η j)) :=
      ENNReal.ofReal_pos.2 (Real.sqrt_pos.2 (hη j))
    have hevent := hop.eventually (gt_mem_nhds heps)
    filter_upwards [hN j, hle j, hloss j, haspect j, hevent] with m hmN hmle hmloss hmaspect hmevent
    let G := operatorEvent S (N j m) K
    have P : ∀ W ∈ G, PropagationAssumptions S (n m) (N j m) W T K L R (η j) := by
      intro W hW
      exact ⟨P, hmle, hmN, hmloss, hhalf j, hmaspect, hW⟩
    have hh := empirical_probability S G (measurableSet_operatorEvent S (N j m) K)
      (fun π W => operatorEvent_permute_iff S π W K) P hmle c ψ hLψ hψ ht
    simp_rw [cropSeed_eq S hmle]
    calc
      _ ≤ law S (N j m) Gᶜ + ENNReal.ofReal (testBudget S T K L R Lψ * Real.sqrt (η j) / t) := hh
      _ ≤ ENNReal.ofReal (Real.sqrt (η j)) +
          ENNReal.ofReal (testBudget S T K L R Lψ * Real.sqrt (η j) / t) :=
        add_le_add hmevent.le le_rfl
      _ = _ := by
        rw [← ENNReal.ofReal_add (Real.sqrt_nonneg _) (by positivity)]
        congr 1
        dsimp [couplingRate, K]
        ring

/-- A dimension-independent aspect budget for all rational upper approximants of a finite profile. -/
def profileRatioBudget [Fintype C] (ρ : C → ℝ) : ℝ :=
  (1 + ∑ c, ρ c) * (1 + ∑ c, 1 / ρ c)

omit [DecidableEq C] in
private theorem rational_ratio_bound [Fintype C] (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    {D : ℕ} (hD : 0 < D) (s : C → ℕ) {η : ℝ} (hη : η ≤ 1)
    (hq : ∀ c, ρ c < (s c : ℝ) / D ∧ (s c : ℝ) / D < ρ c + η) (c d : C) :
    (s c : ℝ) / s d ≤ profileRatioBudget ρ := by
  let B := 1 + ∑ c, ρ c
  have hB : 0 ≤ B := add_nonneg zero_le_one (sum_nonneg fun c _ => (hρ c).le)
  have hupper : (s c : ℝ) / D ≤ B := by
    have hh : ρ c ≤ ∑ d, ρ d := single_le_sum (fun d _ => (hρ d).le) (mem_univ c)
    dsimp [B]
    linarith [(hq c).2]
  have hinv : 1 / ρ d ≤ 1 + ∑ c, 1 / ρ c := by
    have hh : 1 / ρ d ≤ ∑ c, 1 / ρ c :=
      single_le_sum (fun c _ => (one_div_pos.2 (hρ c)).le) (mem_univ d)
    linarith
  have hden : (0 : ℝ) < (s d : ℝ) / D := (hρ d).trans (hq d).1
  calc
    _ = ((s c : ℝ) / D) / ((s d : ℝ) / D) := by
      field_simp
    _ ≤ B / ((s d : ℝ) / D) := div_le_div_of_nonneg_right hupper hden.le
    _ ≤ B / ρ d := div_le_div_of_nonneg_left hB (hρ d) (hq d).1.le
    _ ≤ _ := by
      simpa only [profileRatioBudget, B, div_eq_mul_inv, one_mul] using
        mul_le_mul_of_nonneg_left hinv hB

/-- Rational upper approximation supplies all profile hypotheses of the Lipschitz-test coupling bound. -/
theorem rational_profiles_coupling [Fintype C] (ρ : C → ℝ) (n : ℕ → C → ℕ)
    (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (nhds (ρ c)))
    {T : ℕ} {L Lψ : ℝ} (hLψ : 0 ≤ Lψ)
    (P : LipschitzProgram S T L)
    (η : ℕ → ℝ) (hη : ∀ j, 0 < η j) (hhalf : ∀ j, η j ≤ 1 / 2)
    (hηlim : Tendsto η atTop (nhds 0)) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ l, |u l - v l|) :
    let D := fun j => (rationalApproximant ρ (η j)).1
    let s := fun j => (rationalApproximant ρ (η j)).2
    (∀ j, 0 < D j) ∧ (∀ j c, 0 < s j c) ∧
      (∀ j c, ρ c < (s j c : ℝ) / D j ∧ (s j c : ℝ) / D j < ρ c + η j) ∧
      (∀ t > 0, Tendsto (fun j => couplingRate S T (8 * Real.sqrt (1 + profileRatioBudget ρ))
        L (Real.sqrt (profileRatioBudget ρ)) Lψ η j t) atTop (nhds 0)) ∧
      ∀ j t, 0 < t → ∀ᶠ m in atTop,
        law S (fun c => base (D j) m * s j c) {W | t ≤
          |empiricalAverage S (n m)
              (execute S (n m) (cropSeed S (n m) (fun c => base (D j) m * s j c) W) T) c ψ -
            empiricalAverage S (fun c => base (D j) m * s j c)
              (execute S (fun c => base (D j) m * s j c) W T) c ψ|} ≤
          couplingRate S T (8 * Real.sqrt (1 + profileRatioBudget ρ))
            L (Real.sqrt (profileRatioBudget ρ)) Lψ η j t := by
  let D := fun j => (rationalApproximant ρ (η j)).1
  let s := fun j => (rationalApproximant ρ (η j)).2
  have hp := fun j => rationalApproximant_spec ρ hρ (hη j)
  have hD := fun j => (hp j).1
  have hs := fun j => (hp j).2.1
  have hq := fun j => (hp j).2.2.1
  have hbase := fun j => (hp j).2.2.2.1
  have hle := fun j => ((hp j).2.2.2.2 (fun c m => n m c) hn).1
  have hloss := fun j => ((hp j).2.2.2.2 (fun c m => n m c) hn).2.2
  let N := fun j m c => base (D j) m * s j c
  have hb : ∀ j, ∀ᶠ m in atTop, 0 < base (D j) m :=
    fun j => (hbase j).eventually (eventually_gt_atTop 0)
  have hN : ∀ j, ∀ᶠ m in atTop, ∀ c, 0 < N j m c := by
    intro j
    filter_upwards [hb j] with m hm c
    exact Nat.mul_pos hm (hs j c)
  have hpairs : ∀ j, ∀ᶠ m in atTop, ∀ c d, (N j m c : ℝ) / N j m d ≤ profileRatioBudget ρ := by
    intro j
    filter_upwards [hb j] with m hm c d
    dsimp [N]
    rw [Nat.cast_mul, Nat.cast_mul, mul_div_mul_left _ _ (by exact_mod_cast hm.ne')]
    exact rational_ratio_bound ρ hρ (hD j) (s j) (by linarith [hhalf j]) (hq j) c d
  have hQ : ∀ j, ∀ᶠ m in atTop, ∀ w,
      (N j m (S.target w) : ℝ) / N j m (S.source w) ≤ profileRatioBudget ρ := by
    intro j
    filter_upwards [hpairs j] with m hm w
    exact hm _ _
  have haspect : ∀ j, ∀ᶠ m in atTop, ∀ k < T,
      Real.sqrt (N j m (S.inputClass k)) ≤
        Real.sqrt (profileRatioBudget ρ) * Real.sqrt (N j m (S.outputClass k)) := by
    intro j
    filter_upwards [hpairs j, hN j] with m hm hmN k _
    have hd : (0 : ℝ) < N j m (S.outputClass k) := by exact_mod_cast hmN _
    apply (div_le_iff₀ (Real.sqrt_pos.2 hd)).1
    rw [← Real.sqrt_div (Nat.cast_nonneg _)]
    exact Real.sqrt_le_sqrt (hm _ _)
  have hgrowth : ∀ j w, Tendsto (fun m => N j m (S.source w) + N j m (S.target w)) atTop atTop := by
    intro j w
    apply tendsto_atTop_mono _ (hbase j)
    intro m
    exact (Nat.le_mul_of_pos_right _ (hs j (S.source w))).trans (Nat.le_add_right _ _)
  have hh := coupling_two_limit_hc S n N (Real.sqrt_nonneg _) hLψ P η hη hhalf hηlim
    hN hle hloss hQ haspect hgrowth c ψ hψ
  exact ⟨hD, hs, hq, hh⟩

/-- Real-ratio convergence from large-program convergence `hcv` at the rational profiles (discharged in
    `VardimReal.Master`). -/
theorem rational_profiles_cvp [Fintype C] (ρ : C → ℝ) (n : ℕ → C → ℕ)
    (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (nhds (ρ c)))
    {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ)
    (η : ℕ → ℝ) (hη : ∀ j, 0 < η j) (hhalf : ∀ j, η j ≤ 1 / 2)
    (hηlim : Tendsto η atTop (nhds 0)) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|)
    (F' : ℕ → ℝ)
    (hcv : ∀ j, Programs.CvP (fun m => law S (rationalProfile ρ η j m))
      (fun m W => empiricalAverage S (rationalProfile ρ η j m)
        (execute S (rationalProfile ρ η j m) W T) c ψ) (F' j))
    (F : ℝ) (hF : Tendsto F' atTop (nhds F)) :
    Programs.CvP (fun m => law S (n m))
      (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) F := by
  obtain ⟨_, _, _, he, hc⟩ :=
    rational_profiles_coupling S ρ n hρ hn hLψ P η hη hhalf hηlim c ψ hψ
  have hπ := fun j => cropSeed_measurePreserving S n (rationalProfile ρ η j)
    (rationalProfile_domination ρ hρ η hη n hn j)
  have hA : ∀ᶠ m in atTop,
      Measurable (fun W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) :=
    Eventually.of_forall fun m => measurable_empiricalAverage S (n m) P c ψ hLψ hψ
  exact two_limit (fun m => law S (n m))
    (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) hA
    (fun j m => law S (rationalProfile ρ η j m))
    (fun j m => cropSeed S (n m) (rationalProfile ρ η j m)) hπ
    (fun j m W => empiricalAverage S (rationalProfile ρ η j m)
      (execute S (rationalProfile ρ η j m) W T) c ψ) F' F hcv hF _ he hc

/-- Given the per-profile limits `hcv`, the real-profile average converges to a unique deterministic limit;
    no continuity of the limit law in ρ is used. -/
theorem rational_profiles_cvp_cauchy [Fintype C] (ρ : C → ℝ) (n : ℕ → C → ℕ)
    (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (nhds (ρ c)))
    {T : ℕ} {L Lψ : ℝ} (P : LipschitzProgram S T L) (hLψ : 0 ≤ Lψ)
    (η : ℕ → ℝ) (hη : ∀ j, 0 < η j) (hhalf : ∀ j, η j ≤ 1 / 2)
    (hηlim : Tendsto η atTop (nhds 0)) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (hψ : ∀ u v, |ψ u - ψ v| ≤ Lψ * ∑ j, |u j - v j|)
    (F' : ℕ → ℝ)
    (hcv : ∀ j, Programs.CvP (fun m => law S (rationalProfile ρ η j m))
      (fun m W => empiricalAverage S (rationalProfile ρ η j m)
        (execute S (rationalProfile ρ η j m) W T) c ψ) (F' j)) :
    ∃ F, Tendsto F' atTop (nhds F) ∧
      Programs.CvP (fun m => law S (n m))
        (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) F ∧
      (∀ G, Programs.CvP (fun m => law S (n m))
        (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) G → G = F) ∧
      ∀ (n' : ℕ → C → ℕ),
        (∀ c, Tendsto (fun m => (n' m c : ℝ) / m) atTop (nhds (ρ c))) →
        Programs.CvP (fun m => law S (n' m))
          (fun m W => empiricalAverage S (n' m) (execute S (n' m) W T) c ψ) F := by
  obtain ⟨_, _, _, he, hc⟩ :=
    rational_profiles_coupling S ρ n hρ hn hLψ P η hη hhalf hηlim c ψ hψ
  have hπ := fun j => cropSeed_measurePreserving S n (rationalProfile ρ η j)
    (rationalProfile_domination ρ hρ η hη n hn j)
  have hA : ∀ᶠ m in atTop,
      Measurable (fun W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) :=
    Eventually.of_forall fun m => measurable_empiricalAverage S (n m) P c ψ hLψ hψ
  obtain ⟨F, hF, hreal⟩ := two_limit_cauchy (fun m => law S (n m))
    (fun m W => empiricalAverage S (n m) (execute S (n m) W T) c ψ) hA
    (fun j m => law S (rationalProfile ρ η j m))
    (fun j m => cropSeed S (n m) (rationalProfile ρ η j m)) hπ
    (fun j m W => empiricalAverage S (rationalProfile ρ η j m)
      (execute S (rationalProfile ρ η j m) W T) c ψ) F' hcv _ he hc
  refine ⟨F, hF, hreal, ?_, ?_⟩
  · intro G hG
    exact cvp_limit_unique _ _ hG hreal
  · intro n' hn'
    exact rational_profiles_cvp S ρ n' hρ hn' P hLψ η hη hhalf hηlim c ψ hψ F' hcv F hF

/-- The witness uses a rectangular irrational profile and the nonzero sum test. -/
theorem tanh_coupling_witness :
    let η := fun j : ℕ => 1 / ((j : ℝ) + 2)
    let ρ := fun c : Bool => if c then Real.sqrt 2 else 1
    let n := fun (m : ℕ) (c : Bool) => if c then ⌊Real.sqrt 2 * m⌋₊ else m
    let ψ := fun u : Fin 2 → ℝ => ∑ j, u j
    Irrational (ρ true) ∧ ψ (fun _ => 1) ≠ 0 ∧
      (∀ t > 0, Tendsto (fun j => couplingRate tanhSpec 2
        (8 * Real.sqrt (1 + profileRatioBudget ρ)) 1 (Real.sqrt (profileRatioBudget ρ)) 1 η j t)
        atTop (nhds 0)) ∧
      ∀ j t, 0 < t → ∀ᶠ m in atTop,
        law tanhSpec (rationalProfile ρ η j m) {W | t ≤
          |empiricalAverage tanhSpec (n m)
            (execute tanhSpec (n m) (cropSeed tanhSpec (n m) (rationalProfile ρ η j m) W) 2) false ψ -
          empiricalAverage tanhSpec (rationalProfile ρ η j m)
            (execute tanhSpec (rationalProfile ρ η j m) W 2) false ψ|} ≤
          couplingRate tanhSpec 2 (8 * Real.sqrt (1 + profileRatioBudget ρ))
            1 (Real.sqrt (profileRatioBudget ρ)) 1 η j t := by
  let η := fun j : ℕ => 1 / ((j : ℝ) + 2)
  have hη : ∀ j, 0 < η j := by
    intro j
    dsimp [η]
    positivity
  have hhalf : ∀ j, η j ≤ 1 / 2 := by
    intro j
    dsimp [η]
    apply (div_le_iff₀ (by positivity : (0 : ℝ) < (j : ℝ) + 2)).2
    linarith [Nat.cast_nonneg (α := ℝ) j]
  have hηlim : Tendsto η atTop (nhds 0) := by
    have ht : Tendsto (fun j : ℕ => (j : ℝ) + 2) atTop atTop :=
      tendsto_atTop_mono (fun j => by linarith : ∀ j : ℕ, (j : ℝ) ≤ (j : ℝ) + 2)
        tendsto_natCast_atTop_atTop
    simpa only [η, one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp ht
  let ρ := fun c : Bool => if c then Real.sqrt 2 else 1
  let n := fun (m : ℕ) (c : Bool) => if c then ⌊Real.sqrt 2 * m⌋₊ else m
  have hρ : ∀ c, 0 < ρ c := by
    intro c
    cases c <;> simp [ρ, Real.sqrt_pos.2 (by norm_num : (0 : ℝ) < 2)]
  have hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / m) atTop (nhds (ρ c)) := by
    intro c
    cases c
    · have he : (fun m : ℕ => (n m false : ℝ) / m) =ᶠ[atTop] fun _ => 1 := by
        filter_upwards [eventually_gt_atTop 0] with m hm
        simp [n, (by exact_mod_cast hm.ne' : (m : ℝ) ≠ 0)]
      exact tendsto_const_nhds.congr' he.symm
    · simpa only [n, ρ, ite_true] using irrational_ratio_witness.2.1
  obtain ⟨_, _, _, _, _, _, P, _, _⟩ := tanh_propagation_witness
  have hψ : ∀ u v : Fin 2 → ℝ, |(∑ j, u j) - ∑ j, v j| ≤ 1 * ∑ j, |u j - v j| := by
    intro u v
    rw [← sum_sub_distrib, one_mul]
    exact abs_sum_le_sum_abs _ _
  obtain ⟨_, _, _, he, hc⟩ := rational_profiles_coupling tanhSpec ρ n hρ hn
    (by norm_num : (0 : ℝ) ≤ 1) P.toLipschitzProgram η hη hhalf hηlim false (fun u => ∑ j, u j) hψ
  exact ⟨irrational_sqrt_two, by norm_num, he, hc⟩

#print axioms pl1_of_lipschitz
#print axioms measurable_empiricalAverage
#print axioms cropSeed_measurePreserving
#print axioms vector_average_comparison
#print axioms empirical_comparison
#print axioms empirical_expectation
#print axioms empirical_probability
#print axioms coupling_two_limit_hc
#print axioms rational_profiles_coupling
#print axioms rational_profiles_cvp
#print axioms rational_profiles_cvp_cauchy
#print axioms tanh_coupling_witness

end TensorEngine.VardimReal
