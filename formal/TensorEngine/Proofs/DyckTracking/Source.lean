/- The literal source-normalised executedAverage is not the Convention II observable in P479. -/
import TensorEngine.Proofs.DyckTracking.Regression
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.VardimRate.BorelWitness

open MeasureTheory ProbabilityTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

/-- Injectivity on the infinite padding, unlike finite-prefix simplicity, would make any rate vacuous. -/
theorem no_global_simple {C : Type} {M : ℕ} (U : Usage C M) : ¬ U.Simple := by
  intro h
  apply not_injective_infinite_finite (cls U.skeleton.mat U.skeleton.tr)
  intro i j hij
  exact (cls_eq_iff _ _).mp hij |>.elim (h i j)

/-- Single transpose of a rectangular matrix applied to the all-ones vector. -/
abbrev oneTranspose : Spec Bool := { transposeSpec with
  M := 1, source := fun _ => false, target := fun _ => true, tr := fun _ => true }

def oneUsage : Usage Bool oneTranspose.M where
  skeleton := {
    toProgram := rowProgram oneTranspose.mat oneTranspose.tr 1 (rowGate oneTranspose 1)
    source := oneTranspose.source
    target := oneTranspose.target
    momentClass := Fin.elim0 }
  reads _ := ∅
  causal := by simp

def firstRead (u : Fin 1 → ℝ) : ℝ := u 0

def wideTarget (j : ℕ) : PosProfile Bool := ⟨stepProfile j, stepProfile_pos j⟩

private lemma one_usage_admissible : Admissible oneUsage 1 := by
  have he (k : ℕ) (hk : k < 1) (u : BorelFeedback.Row k) : oneUsage.skeleton.gate k u 0 = 1 := by
    obtain rfl : k = 0 := by omega
    change 1 * rowGate oneTranspose 1 0 _ = 1
    simp [rowGate, Spec.rowInput, transposeSpec, stepGate]
  refine ⟨?_,⟨fun k hk => ?_,fun k hk => ?_⟩,fun k hk u v _ => (he k hk u).trans (he k hk v).symm⟩
  · intro j hj k hk _
    change j < 1 at hj
    change k < 1 at hk
    omega
  · simp_rw [he k hk]
    exact measurable_const
  · simp_rw [he k hk]
    exact PolyBounded.const _

private lemma source_average (j : ℕ) (W : WIdx oneTranspose (stepProfile j) → ℝ) :
    executedAverage oneTranspose (stepProfile j) false firstRead W =
      ∑ i, W i * (1 / √(j + 1 : ℝ) / (j+1 : ℝ)) := by
  have he (i : Fin (stepProfile j false)) :
      firstRead (history oneTranspose false (execute oneTranspose (stepProfile j) W 1) i) =
      (∑ a : Fin (stepProfile j true), W ⟨0,a,i⟩) * (1 / √(j + 1 : ℝ)) := by
    change (Fin.snoc (α := fun _ => ℕ → ℝ) (execute oneTranspose (stepProfile j) W 0)
      (VardimReal.next oneTranspose (stepProfile j) W (execute oneTranspose (stepProfile j) W 0))
      (Fin.last 0)) i = _
    rw [Fin.snoc_last]
    change eg (Ops.linearT (factor oneTranspose (stepProfile j) 0) (matrix oneTranspose W 0)
      (fun a => input oneTranspose (stepProfile j) (execute oneTranspose (stepProfile j) W 0) a)) i = _
    erw [eg_of_lt _ i]
    simp [Ops.linearT, Ops.dot_eq, factor, matrix, input, oneTranspose, transposeSpec, stepGate, stepProfile]
    exact Or.inl rfl
  unfold executedAverage empiricalAverage
  simp_rw [he]
  rw [Fintype.sum_sigma, (Fintype.sum_unique (ι := Fin oneTranspose.M)), Fintype.sum_prod_type, sum_comm]
  simp [stepProfile,sum_div,sum_mul,mul_div_assoc]

/-- At input width m² and output width m the *average itself* has law N(0,1). -/
theorem source_average_law (j : ℕ) :
    (law oneTranspose (stepProfile j)).map (executedAverage oneTranspose (stepProfile j) false firstRead) =
      gaussianReal 0 1 := by
  let c : WIdx oneTranspose (stepProfile j) → ℝ := fun _ => 1 / √(j + 1 : ℝ) / (j+1 : ℝ)
  have hc : ∑ i, c i ^ 2 = 1 := by
    rw [Fintype.sum_sigma, (Fintype.sum_unique (ι := Fin oneTranspose.M)), Fintype.sum_prod_type]
    simp only [c, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    change (((j+1)^2 : ℕ) : ℝ) * (((j+1 : ℕ) : ℝ) * (1 / √(j+1 : ℝ) / (j+1 : ℝ))^2) = 1
    push_cast
    rw [div_pow, div_pow, sq_sqrt (by positivity)]
    field_simp
  rw [funext (source_average j)]
  exact (Stab.map_sum_gaussian c).trans (by rw [hc, toNNReal_one])

private lemma source_deviation (j : ℕ) (a : ℝ) :
    min (gaussianReal 0 1 (Set.Iio (-1))) (gaussianReal 0 1 (Set.Ioi 1)) ≤
      law oneTranspose (stepProfile j)
        {W | 1 ≤ |executedAverage oneTranspose (stepProfile j) false firstRead W - a|} := by
  let B := {x : ℝ | 1 ≤ |x-a|}
  have hm : MeasurableSet B := measurableSet_le measurable_const (measurable_id.sub_const _).abs
  have he : Measurable (executedAverage oneTranspose (stepProfile j) false firstRead) := by
    rw [funext (source_average j)]
    fun_prop
  change _ ≤ law _ _ (_ ⁻¹' B)
  rw [← Measure.map_apply he hm, source_average_law]
  rcases le_total 0 a with ha | ha
  · refine (min_le_left _ _).trans (measure_mono fun x hx => ?_)
    change 1 ≤ |x-a|
    exact le_abs.mpr (.inr (by linarith [show x < -1 from hx]))
  · refine (min_le_right _ _).trans (measure_mono fun x hx => ?_)
    change 1 ≤ |x-a|
    exact le_abs.mpr (.inl (by linarith [show 1 < x from hx]))

/-- The order-one source-normalised rate fails even though the graph has no return. -/
theorem source_obstruction :
    Admissible oneUsage 1 ∧ MeasProgram oneTranspose 1 ∧
    (∀ k < 1, PolyBounded fun u => oneTranspose.σ k * oneTranspose.φ k 0 u) ∧
    Measurable firstRead ∧ PolyBounded firstRead ∧
    (∀ j, wideTarget j ∈ DyckRegion oneUsage 1 1 ∧ minDim (stepProfile j) = j+1 ∧
      (law oneTranspose (stepProfile j)).map (executedAverage oneTranspose (stepProfile j) false firstRead) =
        gaussianReal 0 1) ∧
    ¬ ∃ B : ℝ, ∀ n ∈ DyckRegion oneUsage 1 1, law oneTranspose n.val
      {W | 1 ≤ |executedAverage oneTranspose n.val false firstRead W -
        oneTranspose.realLimit (minimumRatios n.val) false firstRead|} ≤ ENNReal.ofReal (B / minDim n.val) := by
  refine ⟨one_usage_admissible, ⟨fun _ _ _ _ _ => rfl, ?_⟩, ?_, measurable_pi_apply _, ?_, ?_, ?_⟩
  · intro k hk
    obtain rfl : k = 0 := by omega
    simp [transposeSpec, stepGate]
  · intro k hk
    obtain rfl : k = 0 := by omega
    simpa [oneTranspose, transposeSpec, stepGate] using PolyBounded.const (k := 0) 1
  · refine ⟨1,1,fun u => ?_⟩
    simp only [one_mul, pow_one]
    exact (norm_eq_abs _).symm.trans_le ((norm_le_pi_norm u 0).trans (le_add_of_nonneg_left zero_le_one))
  · intro j
    refine ⟨?_,minDim_stepProfile j,source_average_law j⟩
    intro k hk t T
    exact absurd T.root.1 (by omega)
  · rintro ⟨B,hB⟩
    let δ := min (gaussianReal 0 1 (Set.Iio (-1))) (gaussianReal 0 1 (Set.Ioi 1))
    have hδ : 0 < δ := lt_min (gaussianReal_pos_of_volume (by simp)) (gaussianReal_pos_of_volume (by simp))
    have hδ' : 0 < δ.toReal := ENNReal.toReal_pos hδ.ne'
      (ne_top_of_le_ne_top (measure_ne_top _ _) (min_le_left _ _))
    obtain ⟨j,hj⟩ := exists_nat_gt (B / δ.toReal)
    have hmem : wideTarget j ∈ DyckRegion oneUsage 1 1 := fun k hk t T => absurd T.root.1 (by omega)
    have H := (source_deviation j _).trans (hB _ hmem)
    have HH := ENNReal.toReal_mono ENNReal.ofReal_ne_top H
    change δ.toReal ≤ (ENNReal.ofReal (B / minDim (stepProfile j))).toReal at HH
    rw [minDim_stepProfile, ENNReal.toReal_ofReal'] at HH
    push_cast at HH
    apply (not_lt_of_ge HH)
    exact max_lt ((div_lt_iff₀ (by positivity)).mpr (by
      rw [div_lt_iff₀ hδ'] at hj
      nlinarith)) hδ'

end TensorEngine.DyckTracking
