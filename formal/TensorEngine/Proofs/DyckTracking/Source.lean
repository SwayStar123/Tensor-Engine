/- Source normalization (Convention I), not the input-normalized theorem of P479. -/
import TensorEngine.Proofs.DyckTracking.Regression
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.VardimRate.BorelWitness

open MeasureTheory ProbabilityTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback (Row)
open BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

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

def firstRead (x : Row 1 × Row 0) : ℝ := x.1 0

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

private lemma gate_zero (u : Row 0) (t : Row 0) : oneUsage.skeleton.gate 0 u t = 1 := by
  change 1 * rowGate oneTranspose 1 0 _ = 1
  simp [rowGate, Spec.rowInput, transposeSpec, stepGate]

/-- The coefficient of each active matrix entry in the source-normalised average. -/
private def coeff (j : ℕ) : ℝ := ((j + 1 : ℕ) : ℝ)⁻¹ * √(((j + 1 : ℕ) : ℝ)⁻¹)

private def support (j : ℕ) : Finset (Idx 1 (Width (wideTarget j))) :=
  univ.image fun p : Fin ((wideTarget j).1 (oneUsage.skeleton.outputClass 0)) ×
      Fin ((wideTarget j).1 (oneUsage.skeleton.inputClass 0)) =>
    activeMatrixIndex oneUsage.skeleton (wideTarget j) 0 p.1 p.2

private lemma source_average (j : ℕ) (W : Draw 1 (wideTarget j)) :
    oneUsage.skeleton.average .source (wideTarget j) false firstRead W =
      ∑ idx, W idx * if idx ∈ support j then coeff j else 0 := by
  have h1 (i : Fin ((wideTarget j).1 (oneUsage.skeleton.outputClass 0))) :
      oneUsage.skeleton.run .source (wideTarget j) 1 W
          (Fin.castLE (le_outerWidth (wideTarget j).1 (oneUsage.skeleton.outputClass 0)) i) 0 =
        √(((j+1 : ℕ) : ℝ)⁻¹) * ∑ a, activeMatrix oneUsage.skeleton (wideTarget j) 0 W i a := by
    have h := window_run_active_last oneUsage.skeleton .source (wideTarget j) 0 W i
    simp only [gate_zero, mul_one] at h
    exact h
  have hav : oneUsage.skeleton.average .source (wideTarget j) false firstRead W =
      ((j+1 : ℕ) : ℝ)⁻¹ * ∑ i : Fin ((wideTarget j).1 (oneUsage.skeleton.outputClass 0)),
        √(((j+1 : ℕ) : ℝ)⁻¹) * ∑ a, activeMatrix oneUsage.skeleton (wideTarget j) 0 W i a := by
    dsimp only [BorelFeedback.VarDim.Program.average]
    rw [winAvg_eq (le_outerWidth (wideTarget j).1 false)]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    have hm : oneUsage.skeleton.outputClass 0 = false := rfl
    change (if oneUsage.skeleton.outputClass 0 = false then _ else 0) = _
    rw [if_pos hm]
    exact h1 i
  have hinj := activeMatrixIndex_injective oneUsage.skeleton (wideTarget j) 0
  have hsum : ∑ idx, W idx * (if idx ∈ support j then coeff j else 0) =
      ∑ p : Fin ((wideTarget j).1 (oneUsage.skeleton.outputClass 0)) ×
        Fin ((wideTarget j).1 (oneUsage.skeleton.inputClass 0)),
          W (activeMatrixIndex oneUsage.skeleton (wideTarget j) 0 p.1 p.2) * coeff j := by
    simp_rw [mul_ite, mul_zero]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
    exact Finset.sum_image fun p _ q _ h => hinj h
  rw [hav, hsum, Fintype.sum_prod_type]
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => ?_
  simp only [activeMatrix, coeff]
  ring

private lemma sum_coeff (j : ℕ) : ∑ idx, (if idx ∈ support j then coeff j else 0) ^ 2 = 1 := by
  have hcard : (support j).card = (j+1) * (j+1)^2 := by
    unfold support
    rw [Finset.card_image_of_injective _ (activeMatrixIndex_injective _ _ _), Finset.card_univ,
      Fintype.card_prod, Fintype.card_fin, Fintype.card_fin]
    rfl
  simp_rw [apply_ite (· ^ 2), zero_pow two_ne_zero]
  rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, hcard]
  have hm : (0 : ℝ) < (j : ℝ) + 1 := by positivity
  simp only [nsmul_eq_mul, coeff]
  push_cast
  rw [mul_pow, sq_sqrt (inv_nonneg.2 hm.le)]
  field_simp

/-- At input width m² and output width m the *average itself* has law N(0,1). -/
theorem source_average_law (j : ℕ) :
    (matsLaw 1 (Width (wideTarget j))).map (oneUsage.skeleton.average .source (wideTarget j) false firstRead) =
      gaussianReal 0 1 := by
  rw [funext (source_average j)]
  exact (Stab.map_sum_gaussian _).trans (by rw [sum_coeff, toNNReal_one])

private lemma source_deviation (j : ℕ) (a : ℝ) :
    min (gaussianReal 0 1 (Set.Iio (-1))) (gaussianReal 0 1 (Set.Ioi 1)) ≤
      matsLaw 1 (Width (wideTarget j))
        {W | 1 ≤ |oneUsage.skeleton.average .source (wideTarget j) false firstRead W - a|} := by
  let B := {x : ℝ | 1 ≤ |x-a|}
  have hm : MeasurableSet B := measurableSet_le measurable_const (measurable_id.sub_const _).abs
  have he : Measurable (oneUsage.skeleton.average .source (wideTarget j) false firstRead) := by
    rw [funext (source_average j)]
    fun_prop
  change _ ≤ matsLaw _ _ (_ ⁻¹' B)
  rw [← Measure.map_apply he hm, source_average_law]
  rcases le_total 0 a with ha | ha
  · refine (min_le_left _ _).trans (measure_mono fun x hx => ?_)
    change 1 ≤ |x-a|
    exact le_abs.mpr (.inr (by linarith [show x < -1 from hx]))
  · refine (min_le_right _ _).trans (measure_mono fun x hx => ?_)
    change 1 ≤ |x-a|
    exact le_abs.mpr (.inl (by linarith [show 1 < x from hx]))

/-- Convention I (source normalization), not P479 Theorem 1: even order one can fail with no return. -/
theorem source_obstruction :
    Admissible oneUsage 1 ∧ (Measurable fun u => firstRead (u,0)) ∧ (PolyBounded fun u => firstRead (u,0)) ∧
    (∀ j, wideTarget j ∈ DyckRegion oneUsage 1 1 ∧ minDim (stepProfile j) = j+1 ∧
      (matsLaw 1 (Width (wideTarget j))).map
        (oneUsage.skeleton.average .source (wideTarget j) false firstRead) = gaussianReal 0 1) ∧
    ∀ a : PosProfile Bool → ℝ, ¬ ∃ B : ℝ, ∀ n ∈ DyckRegion oneUsage 1 1, matsLaw 1 (Width n)
      {W | 1 ≤ |oneUsage.skeleton.average .source n false firstRead W - a n|} ≤
        ENNReal.ofReal (B / minDim n.val) := by
  refine ⟨one_usage_admissible, measurable_pi_apply _, ?_, ?_, ?_⟩
  · refine ⟨1,1,fun u => ?_⟩
    simp only [one_mul, pow_one]
    exact (norm_eq_abs _).symm.trans_le ((norm_le_pi_norm u 0).trans (le_add_of_nonneg_left zero_le_one))
  · intro j
    refine ⟨?_,minDim_stepProfile j,source_average_law j⟩
    intro k hk t T
    exact absurd T.root.1 (by omega)
  · intro a
    rintro ⟨B,hB⟩
    let δ := min (gaussianReal 0 1 (Set.Iio (-1))) (gaussianReal 0 1 (Set.Ioi 1))
    have hδ : 0 < δ := lt_min (gaussianReal_pos_of_volume (by simp)) (gaussianReal_pos_of_volume (by simp))
    have hδ' : 0 < δ.toReal := ENNReal.toReal_pos hδ.ne'
      (ne_top_of_le_ne_top (measure_ne_top _ _) (min_le_left _ _))
    obtain ⟨j,hj⟩ := exists_nat_gt (B / δ.toReal)
    have hmem : wideTarget j ∈ DyckRegion oneUsage 1 1 := fun k hk t T => absurd T.root.1 (by omega)
    have H := (source_deviation j (a (wideTarget j))).trans (hB _ hmem)
    have HH := ENNReal.toReal_mono ENNReal.ofReal_ne_top H
    change δ.toReal ≤ (ENNReal.ofReal (B / minDim (stepProfile j))).toReal at HH
    rw [minDim_stepProfile, ENNReal.toReal_ofReal'] at HH
    push_cast at HH
    apply (not_lt_of_ge HH)
    exact max_lt ((div_lt_iff₀ (by positivity)).mpr (by
      rw [div_lt_iff₀ hδ'] at hj
      nlinarith)) hδ'

end TensorEngine.DyckTracking
