import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Proofs.Programs.Stability.Tail

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Programs.OuterRate

/-- TP4b's Avg of one initial vector, at horizon zero with no original matrices or scalars. -/
def avgInputProgram : VectorProgram 0 1 0 where
  mat := fun _ => none
  tr := fun _ => false
  σ := fun _ => 0
  order := fun _ => 0
  kernel := fun _ _ _ _ => 0
  kernel_pl := fun _ => ⟨0, 0, fun _ _ => by simp⟩

private def firstColumn (q : (Fin 0 → ℝ) × (Fin 1 → ℝ)) : ℝ := q.2 0

private theorem firstColumn_pl : Limits.PLn firstColumn 1 0 := by
  intro x y
  simpa [firstColumn, Real.norm_eq_abs] using
    (norm_le_pi_norm (x.2 - y.2) 0).trans (norm_snd_le (x - y))

abbrev gaussianMeanLaw (n : ℕ) : Measure (Input 2 0 n) :=
  (matsLaw 2 n).prod (Measure.dirac 0)

def gaussianMean (n : ℕ) : Input 2 0 n → ℝ :=
  avgInputProgram.encoded.scalarReadout 1 (VectorProgram.projectTest (v := 1) (k := 0) firstColumn) n

/-- Only the first Gaussian matrix occurs in the executed mean. -/
theorem gaussianMean_eq (n : ℕ) (x : Input 2 0 n) :
    gaussianMean n x = (∑ i : Fin n, Ops.linear (1 / Real.sqrt n) (blk x.1 0) (fun _ => 1) i) / n :=
  avgInputProgram.project_scalarReadout 0 n firstColumn x

/-- The normalized readout is a linear functional with squared coefficient norm one. -/
theorem gaussianMean_scaled_sum {n : ℕ} (hn : 0 < n) (x : Input 2 0 n) :
    Real.sqrt n * gaussianMean n x = ∑ k : Idx 2 n, x.1 k * (if k.1 = 0 then (1 : ℝ) / n else 0) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.mpr hn)).ne'
  let S := ∑ i : Fin n, ∑ j : Fin n, x.1 (0, i, j)
  -- Only block zero contributes to the linear functional.
  have hsum : (∑ k : Idx 2 n, x.1 k * (if k.1 = 0 then (1 : ℝ) / n else 0)) = S * (1 / n) := by
    simp [S, Fintype.sum_prod_type, Fin.sum_univ_two, Finset.sum_mul]
  -- Factor the common matrix normalization out of the sum of executed rows.
  have hrows : (∑ i : Fin n, Ops.linear (1 / Real.sqrt n) (blk x.1 0) (fun _ => 1) i) =
      S * (1 / Real.sqrt n) := by
    simp only [Ops.linear_apply, blk, mul_one]
    exact (Finset.sum_mul Finset.univ (fun i : Fin n => ∑ j : Fin n, x.1 (0, i, j)) (1 / Real.sqrt n)).symm
  rw [gaussianMean_eq, hrows, hsum]
  field_simp [hs, hnR] <;> ring

theorem gaussianMean_scaled_law {n : ℕ} (hn : 0 < n) :
    (gaussianMeanLaw n).map (fun x => Real.sqrt n * gaussianMean n x) = gaussianReal 0 1 := by
  let c := fun k : Idx 2 n => if k.1 = 0 then (1 : ℝ) / n else 0
  let F := fun W : Idx 2 n → ℝ => ∑ k, W k * c k
  have hm : Measurable F := by
    refine Finset.measurable_sum (f := fun k (W : Idx 2 n → ℝ) => W k * c k) Finset.univ ?_
    intro k _
    -- The coordinate projection is real-valued before weighting by c k.
    have hcoord : Measurable (fun W : Idx 2 n → ℝ => W k) :=
      measurable_pi_apply (X := fun _ : Idx 2 n => ℝ) k
    exact hcoord.mul_const (c k)
  have hF : (fun x : Input 2 0 n => Real.sqrt n * gaussianMean n x) = F ∘ Prod.fst :=
    funext (gaussianMean_scaled_sum hn)
  -- Each of the n² entries in the first block has coefficient 1/n.
  have hc : ∑ k, c k ^ 2 = 1 := by
    have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    simp [c, Fintype.sum_prod_type, Fin.sum_univ_two, div_pow, pow_two]
    <;> field_simp [hnR] <;> ring
  rw [hF, ← Measure.map_map hm measurable_fst, gaussianMeanLaw, Measure.map_fst_prod,
    measure_univ, one_smul]
  exact (Stab.map_sum_gaussian c).trans (by rw [hc, Real.toNNReal_one])

/-- P74 §8 sharpness, with the complete rate instantiated on the very same executed Gaussian mean. -/
theorem nexort_scalar_rate_witness :
    RootRate gaussianMeanLaw gaussianMean ∧ ∀ n : ℕ, 0 < n →
      (gaussianMeanLaw n).map (fun x => Real.sqrt n * gaussianMean n x) = gaussianReal 0 1 := by
  have hG : GaussianInputs gaussianMeanLaw := fun n => by
    rw [gaussianMeanLaw, Measure.map_fst_prod, measure_univ, one_smul]
  have hi : RootRate gaussianMeanLaw (fun _ x => ‖x.2‖) := by
    have h0 (n : ℕ) (x : Input 2 0 n) : ‖x.2‖ = 0 := by
      rw [show x.2 = 0 from Subsingleton.elim _ _, norm_zero]
    simpa only [h0] using (rootRate_zero gaussianMeanLaw)
  let f := VectorProgram.projectTest (v := 1) (k := 0) firstColumn
  have hk (ξ : Fin 1 → ℝ) : f (0, avgInputProgram.encoded.ketRow 1 1 ξ) = ξ 0 := by
    change (VectorProgram.projectRow 1 0 (avgInputProgram.encoded.ketRow 1 1 ξ)) 0 = ξ 0
    rw [avgInputProgram.project_ketRow 0 ξ, avgInputProgram.ketRow_zero]
  have h := nexort_scalar_rate avgInputProgram.encoded hG hi 1
    (VectorProgram.projectTest_pl (v := 1) (k := 0) firstColumn_pl)
  refine ⟨?_, fun _ hn => gaussianMean_scaled_law hn⟩
  change RootRate gaussianMeanLaw (fun n x => gaussianMean n x -
    ∫ ξ, f (0, avgInputProgram.encoded.ketRow 1 1 ξ) ∂(stdPi 1)) at h
  simpa only [hk, integral_coord, sub_zero] using h

end TensorEngine.Programs.OuterRate
