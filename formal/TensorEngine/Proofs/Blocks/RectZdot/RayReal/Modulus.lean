import TensorEngine.Proofs.Blocks.RectZdot.RayReal.Quant

/-! Two approximate limits in probability are close (`gap_le`) and the modulus Ψ (`stabPsi`). -/

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

section Gap

/-- If a random variable is within radius ra of la and within rb of lb with probability → 1 (for every slack),
    then |la - lb| ≤ ra + rb. -/
lemma gap_le {Ω : ℕ → Type*} [∀ N, MeasurableSpace (Ω N)] (μ : ∀ N, Measure (Ω N))
    [∀ N, IsProbabilityMeasure (μ N)] (A : ∀ N, Ω N → ℝ) {la lb ra rb : ℝ}
    (ha : ∀ ε > 0, Tendsto (fun N => μ N {ω | ra + ε ≤ |A N ω - la|}) atTop (𝓝 0))
    (hb : ∀ ε > 0, Tendsto (fun N => μ N {ω | rb + ε ≤ |A N ω - lb|}) atTop (𝓝 0)) :
    |la - lb| ≤ ra + rb := by
  by_contra hne
  rw [not_le] at hne
  set ε := (|la - lb| - ra - rb) / 3 with hε
  have hpos : 0 < ε := by rw [hε]; linarith
  have hlt : ∀ᶠ m in atTop, μ m {ω | ra + ε ≤ |A m ω - la|} < 1 / 2 :=
    (ha ε hpos).eventually (gt_mem_nhds (by norm_num))
  have hlt' : ∀ᶠ m in atTop, μ m {ω | rb + ε ≤ |A m ω - lb|} < 1 / 2 :=
    (hb ε hpos).eventually (gt_mem_nhds (by norm_num))
  obtain ⟨m, hm1, hm2⟩ := (hlt.and hlt').exists
  have hcover : (Set.univ : Set (Ω m)) ⊆ {ω | ra + ε ≤ |A m ω - la|} ∪ {ω | rb + ε ≤ |A m ω - lb|} := by
    intro ω _
    by_contra hω
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le] at hω
    have : |la - lb| < ra + rb + 2 * ε := by
      calc |la - lb| = |(A m ω - lb) - (A m ω - la)| := by ring_nf
        _ ≤ |A m ω - lb| + |A m ω - la| := abs_sub _ _
        _ < (rb + ε) + (ra + ε) := add_lt_add hω.2 hω.1
        _ = ra + rb + 2 * ε := by ring
    rw [hε] at this
    linarith
  have h1 : (1 : ENNReal) ≤ μ m {ω | ra + ε ≤ |A m ω - la|} + μ m {ω | rb + ε ≤ |A m ω - lb|} := by
    calc (1 : ENNReal) = μ m Set.univ := (measure_univ).symm
      _ ≤ μ m ({ω | ra + ε ≤ |A m ω - la|} ∪ {ω | rb + ε ≤ |A m ω - lb|}) := measure_mono hcover
      _ ≤ _ := measure_union_le _ _
  have h2 := ENNReal.add_lt_add hm1 hm2
  rw [ENNReal.add_halves 1] at h2
  exact absurd h1 (not_le.2 h2)

end Gap

section Modulus

variable (P : CSpec)

lemma Upre_nonneg (A E : ℕ → ℝ) (hA : ∀ k, 0 ≤ A k) (hE : ∀ k, 0 ≤ E k) (k : ℕ) : 0 ≤ Upre A E k := by
  induction k with
  | zero => simp [Upre]
  | succ k ih => simp only [Upre]; have := hA k; have := hE k; positivity

lemma Tco_nonneg (L : ℕ → NNReal) (B : ℕ → ℝ) {κ : ℝ} (hκ : 0 < κ) (k : ℕ) : 0 ≤ Tco P L B κ k := by
  have hA : ∀ k, 0 ≤ Aco P L κ k := fun k => div_nonneg (by positivity) hκ.le
  have hE : ∀ k, 0 ≤ Eco P B κ k := fun k => by unfold Eco; positivity
  unfold Tco
  have := Upre_nonneg (Aco P L κ) (Eco P B κ) hA hE k
  have := hA k
  have := hE k
  positivity

/-- The radius Θ(η) of `avg_prob`. -/
def stabPsi (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) (η : ℝ) : ℝ :=
  3 * Bf * η / κ + Lf * Real.sqrt ((∑ s : Fin K, 64 * (η * Tco P L B κ s)) / κ)

lemma stabPsi_zero (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) :
    stabPsi P L B κ Bf Lf K 0 = 0 := by
  simp [stabPsi]

lemma stabPsi_continuous (L : ℕ → NNReal) (B : ℕ → ℝ) (κ Bf : ℝ) (Lf : NNReal) (K : ℕ) :
    Continuous (stabPsi P L B κ Bf Lf K) := by
  unfold stabPsi
  fun_prop

lemma stabPsi_mono (L : ℕ → NNReal) (B : ℕ → ℝ) {κ Bf : ℝ} (hκ : 0 < κ) (hBf : 0 ≤ Bf) (Lf : NNReal) (K : ℕ)
    {η η' : ℝ} (hη : η ≤ η') : stabPsi P L B κ Bf Lf K η ≤ stabPsi P L B κ Bf Lf K η' := by
  unfold stabPsi
  refine add_le_add (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hη (by positivity)) hκ.le) ?_
  refine mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (div_le_div_of_nonneg_right ?_ hκ.le)) Lf.2
  exact Finset.sum_le_sum fun s _ => mul_le_mul_of_nonneg_left
    (mul_le_mul_of_nonneg_right hη (Tco_nonneg P L B hκ s)) (by norm_num)

end Modulus

end TensorEngine.Blocks
