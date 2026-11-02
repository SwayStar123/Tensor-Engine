import TensorEngine.Proofs.VardimReal.Exchange

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {N : C → ℕ}

/-- Mean of a statistic over the operator event under the seed law. -/
def eventMean (N : C → ℕ) (K : ℝ) (f : (WIdx S N → ℝ) → ℝ) : ℝ :=
  (∫ W in operatorEvent S N K, f W ∂law S N) / (law S N (operatorEvent S N K)).toReal

/-- The first `N c` natural coordinates of an array, as a Euclidean vector. -/
def rowVec (N : C → ℕ) (c : C) (x : ℕ → ℝ) : Vec (N c) := WithLp.toLp 2 fun i => x i

/-- Unnormalised Euclidean norm of an array in class `c`. -/
def rowNorm (N : C → ℕ) (c : C) (x : ℕ → ℝ) : ℝ := ‖rowVec N c x‖

/-- Normalised Euclidean norm `‖x‖_{2,n}` of an array in class `c`. -/
def rowSize (N : C → ℕ) (c : C) (x : ℕ → ℝ) : ℝ := rowNorm N c x / Real.sqrt (N c)

/-- Natural-coordinate relabelling of class `c`, fixing the padding. -/
def relabel (π : CoordinatePerm N) (c : C) (i : ℕ) : ℕ :=
  if hi : i < N c then π c ⟨i, hi⟩ else i

/-- Initial arrays are relabelled within their own class, as `permuteHistory` does for executed ones. -/
def permuteInit {a : ℕ} (cls : Fin a → C) (π : CoordinatePerm N) (ξ : Fin a → ℕ → ℝ) :
    Fin a → ℕ → ℝ :=
  fun r i => ξ r (relabel π (cls r) i)

/-- The transposition of coordinates `i` and `j` in class `c`, trivial in every other class. -/
def swapPerm (c : C) (i j : Fin (N c)) : CoordinatePerm N := fun d =>
  if hd : d = c then hd.symm ▸ Equiv.swap i j else Equiv.refl _

theorem swapPerm_self (c : C) (i j : Fin (N c)) : swapPerm c i j c = Equiv.swap i j := by
  simp [swapPerm]

theorem swapPerm_of_ne {c d : C} (hd : d ≠ c) (i j : Fin (N c)) :
    swapPerm c i j d = Equiv.refl _ := by
  simp [swapPerm, hd]

/-- Program equivariance of coordinate `i` of a class-`c` statistic `h W ξ`. -/
def Equivariant {a : ℕ} (cls : Fin a → C) (c : C)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ (π : CoordinatePerm N) W ξ (i : Fin (N c)),
    h (permuteWeights S π W) (permuteInit cls π ξ) i = h W ξ (π c i)

/-- The `ξ`-Lipschitz bound (3.9) on the operator event, in un-normalised Euclidean norms. -/
def XiLipschitz {a : ℕ} (cls : Fin a → C) (c : C) (K H : ℝ)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) : Prop :=
  ∀ W ∈ operatorEvent S N K, ∀ ξ ξ' (i : Fin (N c)),
    |h W ξ i - h W ξ' i| ≤ H * ∑ r, rowNorm N (cls r) (fun k => ξ r k - ξ' r k)

omit [DecidableEq C] in
/-- Relabelling the seed does not change the integral over the operator event. -/
theorem setIntegral_permute (π : CoordinatePerm N) (K : ℝ) {f : (WIdx S N → ℝ) → ℝ}
    (hf : Measurable f) :
    ∫ W in operatorEvent S N K, f (permuteWeights S π W) ∂law S N =
      ∫ W in operatorEvent S N K, f W ∂law S N := by
  classical
  have hp := permuteWeights_measurePreserving S π
  have hS := measurableSet_operatorEvent S N K
  have hg : Measurable ((operatorEvent S N K).indicator f) := hf.indicator hS
  have hg' : AEStronglyMeasurable ((operatorEvent S N K).indicator f)
      (Measure.map (permuteWeights S π) (law S N)) := by
    rw [hp.map_eq]
    exact hg.aestronglyMeasurable
  have hm := integral_map hp.measurable.aemeasurable hg'
  rw [hp.map_eq] at hm
  rw [← integral_indicator hS, ← integral_indicator hS, hm]
  congr 1
  funext W
  by_cases hW : W ∈ operatorEvent S N K
  · simp [Set.indicator_of_mem, hW, (operatorEvent_permute_iff S π W K).2 hW]
  · simp [Set.indicator_of_notMem, hW, mt (operatorEvent_permute_iff S π W K).1 hW]

/-- Equation (3.12), `μ_i(P_ij ξ) = μ_j(ξ)`: Gaussian permutation invariance, invariance of the event
and equivariance of the program. It feeds the swap mean bound in round C of the VarDim moment theorem. -/
theorem eventMean_swap {a : ℕ} (cls : Fin a → C) (c : C)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) (K : ℝ)
    (hE : Equivariant S cls c h) (hM : ∀ ξ i, Measurable fun W => h W ξ i)
    (ξ : Fin a → ℕ → ℝ) (i j : Fin (N c)) :
    eventMean S N K (fun W => h W (permuteInit cls (swapPerm c i j) ξ) i) =
      eventMean S N K (fun W => h W ξ j) := by
  unfold eventMean
  congr 1
  have hs := setIntegral_permute S (swapPerm c i j) K (hM (permuteInit cls (swapPerm c i j) ξ) i)
  rw [← hs]
  congr 1
  funext W
  rw [hE, swapPerm_self, Equiv.swap_apply_left]

/-- The swapped array differs from the original by `√2 |ξ_i - ξ_j|` in class `c`, and not at all elsewhere. -/
theorem rowNorm_swap (d c : C) (i j : Fin (N c)) (x : ℕ → ℝ) :
    rowNorm N d (fun k => x k - x (relabel (swapPerm c i j) d k)) =
      if d = c then Real.sqrt 2 * |x i - x j| else 0 := by
  by_cases hd : d = c
  · subst hd
    simp only [ite_true]
    have hsum : ∑ k : Fin (N d), (x k - x (relabel (swapPerm d i j) d k)) ^ 2 =
        2 * (x i - x j) ^ 2 := by
      have hr : ∀ k : Fin (N d), relabel (swapPerm d i j) d k = (Equiv.swap i j k : ℕ) := by
        intro k
        simp [relabel, swapPerm_self]
      simp_rw [hr]
      by_cases hij : i = j
      · subst hij
        simp
      · rw [← Finset.sum_subset (Finset.subset_univ {i, j}) ?_, Finset.sum_pair hij]
        · simp
          ring
        · intro k _ hk
          simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hk
          rw [Equiv.swap_apply_of_ne_of_ne hk.1 hk.2]
          simp
    rw [rowNorm, rowVec, EuclideanSpace.norm_eq]
    simp only [Real.norm_eq_abs, sq_abs]
    rw [hsum, Real.sqrt_mul (by norm_num), Real.sqrt_sq_eq_abs]
  · simp only [hd, ite_false]
    have hr : ∀ k : ℕ, relabel (swapPerm c i j) d k = k := by
      intro k
      simp [relabel, swapPerm_of_ne hd]
    have hz : rowVec N d (fun k => x k - x (relabel (swapPerm c i j) d k)) = 0 := by
      ext k
      simp [rowVec, hr]
    rw [rowNorm, hz, norm_zero]

omit [DecidableEq C] in
private theorem integrableOn_of_bounded {f : (WIdx S N → ℝ) → ℝ} (hf : Measurable f) (K : ℝ)
    {B : ℝ} (hB : ∀ W ∈ operatorEvent S N K, |f W| ≤ B) :
    IntegrableOn f (operatorEvent S N K) (law S N) :=
  Measure.integrableOn_of_bounded (measure_ne_top _ _) hf.aestronglyMeasurable
    ((ae_restrict_iff' (measurableSet_operatorEvent S N K)).2 (Filter.Eventually.of_forall hB))

/-- Equation (3.13), the swap mean bound `|μ_i(ξ) - μ_j(ξ)| ≤ √2 H Σ |ξ_i - ξ_j|`, for the next
round's averaging step (3.14) of the VarDim moment theorem. -/
theorem eventMean_swap_bound {a : ℕ} (cls : Fin a → C) (c : C)
    (h : (WIdx S N → ℝ) → (Fin a → ℕ → ℝ) → ℕ → ℝ) {K H : ℝ}
    (hE : Equivariant S cls c h) (hL : XiLipschitz S cls c K H h)
    (hM : ∀ ξ i, Measurable fun W => h W ξ i)
    (hB : ∀ ξ i, ∃ B, ∀ W ∈ operatorEvent S N K, |h W ξ i| ≤ B)
    (hP : 0 < law S N (operatorEvent S N K)) (ξ : Fin a → ℕ → ℝ) (i j : Fin (N c)) :
    |eventMean S N K (fun W => h W ξ i) - eventMean S N K (fun W => h W ξ j)| ≤
      Real.sqrt 2 * H * ∑ r ∈ univ.filter (fun r => cls r = c), |ξ r i - ξ r j| := by
  let P := permuteInit cls (swapPerm c i j) ξ
  have hpos : 0 < (law S N (operatorEvent S N K)).toReal :=
    ENNReal.toReal_pos hP.ne' (measure_ne_top _ _)
  have hint : ∀ ξ i, IntegrableOn (fun W => h W ξ i) (operatorEvent S N K) (law S N) := by
    intro ξ i
    obtain ⟨B, hB⟩ := hB ξ i
    exact integrableOn_of_bounded S (hM ξ i) K hB
  have hdist : ∀ W ∈ operatorEvent S N K, ‖h W ξ i - h W P i‖ ≤
      Real.sqrt 2 * H * ∑ r ∈ univ.filter (fun r => cls r = c), |ξ r i - ξ r j| := by
    intro W hW
    rw [Real.norm_eq_abs]
    refine (hL W hW ξ P i).trans ?_
    have hsum : ∑ r, rowNorm N (cls r) (fun k => ξ r k - P r k) =
        ∑ r ∈ univ.filter (fun r => cls r = c), Real.sqrt 2 * |ξ r i - ξ r j| := by
      rw [Finset.sum_filter]
      refine Finset.sum_congr rfl fun r _ => ?_
      exact rowNorm_swap (cls r) c i j (ξ r)
    rw [hsum, ← Finset.mul_sum]
    exact le_of_eq (by ring)
  have hb := norm_setIntegral_le_of_norm_le_const (μ := law S N)
    (s := operatorEvent S N K) (f := fun W => h W ξ i - h W P i) (measure_lt_top _ _) hdist
  rw [integral_sub (hint ξ i) (hint P i)] at hb
  rw [← eventMean_swap S cls c h K hE hM ξ i j]
  unfold eventMean
  rw [← sub_div, abs_div, abs_of_pos hpos, div_le_iff₀ hpos]
  simpa [Measure.real] using hb

omit [DecidableEq C] in
/-- Positive event mass (the `P(S) > 0` of p7c (2.3)) once the failure sum of `gaussian_operator_event` is below one. -/
theorem operatorEvent_pos (N : C → ℕ) (hN : ∀ c, 0 < N c) {Q : ℝ}
    (hQ : ∀ w, (N (S.target w) : ℝ) / N (S.source w) ≤ Q)
    (hlt : ∑ w : Fin S.M, ENNReal.ofReal ((9 * Real.exp (-8)) ^ (N (S.source w) + N (S.target w))) < 1) :
    0 < law S N (operatorEvent S N (8 * Real.sqrt (1 + Q))) := by
  by_contra h
  have h0 : law S N (operatorEvent S N (8 * Real.sqrt (1 + Q))) = 0 := nonpos_iff_eq_zero.1 (not_lt.1 h)
  have hc := prob_compl_eq_one_sub (μ := law S N) (measurableSet_operatorEvent S N (8 * Real.sqrt (1 + Q)))
  rw [h0, tsub_zero] at hc
  have := gaussian_operator_event S N hN hQ
  rw [hc] at this
  exact absurd hlt (not_lt.2 this)

#print axioms setIntegral_permute
#print axioms eventMean_swap
#print axioms eventMean_swap_bound
#print axioms operatorEvent_pos

end TensorEngine.VardimReal
