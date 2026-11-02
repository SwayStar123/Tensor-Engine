/- Global stochastic equicontinuity upgrades pointwise limits on compact parameter sets. -/
import TensorEngine.Proofs.LearningRateTransfer.Equicontinuity
import TensorEngine.Proofs.LearningRateTransfer.EquicontinuityProductBound
import TensorEngine.Proofs.Programs.InProb.Vec

open MeasureTheory Set Filter Topology

noncomputable section

namespace TensorEngine.LearningRateTransfer

open Programs

/-- A common scalar modulus outside events whose probability tends to zero. -/
def ProbEquicont {M : ℕ} (I : Set ℝ) (F : ∀ n, (Idx M n → ℝ) → ℝ → ℝ) : Prop :=
  ∀ ε : ℝ, 0 < ε → ∃ δ : ℝ, 0 < δ ∧
    Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
      |η - ζ| ≤ δ ∧ ε ≤ |F n Ws η - F n Ws ζ|}) atTop (𝓝 0)

theorem probEquicont_of_msEquicont_const {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → ℝ}
    (hF : MsEquicont I (fun n Ws η _ => F n Ws η)) : ProbEquicont I F := by
  intro ε hε
  obtain ⟨δ, hδ, hlim⟩ := hF (ε ^ 2) (sq_pos_of_pos hε)
  refine ⟨δ, hδ, tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim
    (Eventually.of_forall fun _ => zero_le) ?_⟩
  filter_upwards [eventually_ge_atTop 1] with n hn
  apply measure_mono
  rintro Ws ⟨η, hη, ζ, hζ, hdist, hbad⟩
  refine ⟨η, hη, ζ, hζ, hdist, ?_⟩
  rw [ms_const_eq_square (by omega)]
  simpa only [sq_abs] using (sq_le_sq₀ hε.le (abs_nonneg _)).mpr hbad

theorem probEquicont_avg {M : ℕ} {I : Set ℝ}
    {F : ∀ n, (Idx M n → ℝ) → ℝ → Fin n → ℝ} (hF : MsEquicont I F) :
    ProbEquicont I (fun n Ws η => (∑ i, F n Ws η i) / n) := by
  intro ε hε
  obtain ⟨δ, hδ, hlim⟩ := hF (ε ^ 2) (sq_pos_of_pos hε)
  refine ⟨δ, hδ, tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim
    (fun _ => zero_le) (fun n => measure_mono ?_)⟩
  rintro Ws ⟨η, hη, ζ, hζ, hdist, hbad⟩
  refine ⟨η, hη, ζ, hζ, hdist, ?_⟩
  have hs := (sq_le_sq₀ hε.le (abs_nonneg _)).mpr hbad
  rw [sq_abs] at hs
  have he : (∑ i, F n Ws η i) / n - (∑ i, F n Ws ζ i) / n =
      (∑ i, (F n Ws η i - F n Ws ζ i)) / n := by rw [Finset.sum_sub_distrib, sub_div]
  rw [he] at hs
  exact hs.trans (InProb.avg_sq_le _)

section Limit

variable {M : ℕ} {I : Set ℝ} {F : ∀ n, (Idx M n → ℝ) → ℝ → ℝ} {f : ℝ → ℝ}
variable (hpt : ∀ η ∈ I, ∀ ε > 0,
  Tendsto (fun n => matsLaw M n {Ws | ε ≤ |F n Ws η - f η|}) atTop (𝓝 0))

private lemma triangle_three (a b c d : ℝ) : |a - d| ≤ |b - a| + |b - c| + |c - d| := by
  calc
    |a - d| ≤ |a - b| + |b - d| := abs_sub_le _ _ _
    _ ≤ |a - b| + (|b - c| + |c - d|) := add_le_add_right (abs_sub_le _ _ _) _
    _ = _ := by rw [abs_sub_comm a b]; ring

include hpt

/-- A global probabilistic modulus passes to a deterministic pointwise limit. -/
theorem limit_modulus_of_probEquicont {δ ε : ℝ}
    (heq : Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
      |η - ζ| ≤ δ ∧ ε ≤ |F n Ws η - F n Ws ζ|}) atTop (𝓝 0)) :
    ∀ η ∈ I, ∀ ζ ∈ I, |η - ζ| ≤ δ → |f η - f ζ| ≤ ε := by
  intro η hη ζ hζ hdist
  by_contra h
  let r := (|f η - f ζ| - ε) / 3
  have hr : 0 < r := by dsimp [r]; linarith [lt_of_not_ge h]
  have hsum : Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
        |η - ζ| ≤ δ ∧ ε ≤ |F n Ws η - F n Ws ζ|} +
      (matsLaw M n {Ws | r ≤ |F n Ws η - f η|} +
       matsLaw M n {Ws | r ≤ |F n Ws ζ - f ζ|})) atTop (𝓝 0) := by
    simpa using heq.add ((hpt η hη r hr).add (hpt ζ hζ r hr))
  have hone : (1 : ENNReal) ≤ 0 := ge_of_tendsto hsum (Eventually.of_forall fun n => by
    have hcover : (univ : Set (Idx M n → ℝ)) ⊆
        {Ws | ∃ η ∈ I, ∃ ζ ∈ I, |η - ζ| ≤ δ ∧ ε ≤ |F n Ws η - F n Ws ζ|} ∪
        ({Ws | r ≤ |F n Ws η - f η|} ∪ {Ws | r ≤ |F n Ws ζ - f ζ|}) := by
      intro Ws _
      by_cases hηbad : r ≤ |F n Ws η - f η|
      · exact Or.inr (Or.inl hηbad)
      by_cases hζbad : r ≤ |F n Ws ζ - f ζ|
      · exact Or.inr (Or.inr hζbad)
      left
      refine ⟨η, hη, ζ, hζ, hdist, ?_⟩
      have ht := triangle_three (f η) (F n Ws η) (F n Ws ζ) (f ζ)
      dsimp [r] at hηbad hζbad
      linarith [lt_of_not_ge hηbad, lt_of_not_ge hζbad]
    calc
      (1 : ENNReal) = matsLaw M n univ := measure_univ.symm
      _ ≤ _ := measure_mono hcover
      _ ≤ _ := (measure_union_le _ _).trans (add_le_add le_rfl (measure_union_le _ _)))
  exact (by norm_num : ¬ (1 : ENNReal) ≤ 0) hone

theorem limit_continuousOn_of_probEquicont (heq : ProbEquicont I F) : ContinuousOn f I := by
  apply Metric.continuousOn_iff.mpr
  intro η hη ε hε
  obtain ⟨δ, hδ, hlim⟩ := heq (ε / 2) (by positivity)
  refine ⟨δ, hδ, fun ζ hζ hdist => ?_⟩
  rw [Real.dist_eq]
  exact (limit_modulus_of_probEquicont hpt hlim ζ hζ η hη
    (by simpa [Real.dist_eq] using hdist.le)).trans_lt (half_lt_self hε)

/-- Unlike stability at a fixed reference parameter, a global modulus suffices for compact uniform convergence. -/
theorem uniform_of_probEquicont (hI : IsCompact I) (heq : ProbEquicont I F) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I,
      ε ≤ |F n Ws η - f η|}) atTop (𝓝 0) := by
  classical
  intro ε hε
  obtain ⟨δ, hδ, hlim⟩ := heq (ε / 3) (by positivity)
  have hf := limit_modulus_of_probEquicont hpt hlim
  obtain ⟨S, hSI, hS, hcover⟩ := hI.finite_cover_balls hδ
  let N := hS.toFinset
  have hN : ∀ η ∈ N, η ∈ I := fun η hη => hSI (hS.mem_toFinset.mp hη)
  have hnet : ∀ η ∈ I, ∃ ζ ∈ N, |η - ζ| ≤ δ := by
    intro η hη
    obtain ⟨ζ, hζ, hdist⟩ := mem_iUnion₂.mp (hcover hη)
    exact ⟨ζ, hS.mem_toFinset.mpr hζ, by simpa [Metric.mem_ball, Real.dist_eq] using hdist.le⟩
  have hsum : Tendsto (fun n => matsLaw M n {Ws | ∃ η ∈ I, ∃ ζ ∈ I,
        |η - ζ| ≤ δ ∧ ε / 3 ≤ |F n Ws η - F n Ws ζ|} +
      ∑ η ∈ N, matsLaw M n {Ws | ε / 3 ≤ |F n Ws η - f η|}) atTop (𝓝 0) := by
    simpa using hlim.add (tendsto_finsetSum N fun η hη => hpt η (hN η hη) (ε / 3) (by positivity))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun _ => zero_le)
  intro n
  have hsub : {Ws : Idx M n → ℝ | ∃ η ∈ I, ε ≤ |F n Ws η - f η|} ⊆
      {Ws | ∃ η ∈ I, ∃ ζ ∈ I, |η - ζ| ≤ δ ∧ ε / 3 ≤ |F n Ws η - F n Ws ζ|} ∪
      ⋃ ζ ∈ N, {Ws | ε / 3 ≤ |F n Ws ζ - f ζ|} := by
    rintro Ws ⟨η, hη, hbad⟩
    obtain ⟨ζ, hζ, hdist⟩ := hnet η hη
    by_cases hcross : ε / 3 ≤ |F n Ws η - F n Ws ζ|
    · exact Or.inl ⟨η, hη, ζ, hN ζ hζ, hdist, hcross⟩
    right
    apply mem_iUnion₂.mpr
    refine ⟨ζ, hζ, ?_⟩
    by_contra hgrid
    have ht : |F n Ws η - f η| ≤ |F n Ws η - F n Ws ζ| +
        |F n Ws ζ - f ζ| + |f ζ - f η| := by
      calc
        _ ≤ |F n Ws η - F n Ws ζ| + |F n Ws ζ - f η| := abs_sub_le _ _ _
        _ ≤ _ := by linarith [abs_sub_le (F n Ws ζ) (f ζ) (f η)]
    have hflim := hf η hη ζ (hN ζ hζ) hdist
    rw [abs_sub_comm (f η) (f ζ)] at hflim
    have hgrid' : |F n Ws ζ - f ζ| < ε / 3 := lt_of_not_ge hgrid
    linarith [lt_of_not_ge hcross]
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add le_rfl (measure_biUnion_finset_le _ _)))

end Limit

end TensorEngine.LearningRateTransfer

#print axioms TensorEngine.LearningRateTransfer.uniform_of_probEquicont
