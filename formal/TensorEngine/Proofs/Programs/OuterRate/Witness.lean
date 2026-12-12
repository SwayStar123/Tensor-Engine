import TensorEngine.Proofs.Programs.OuterRate.Master
import TensorEngine.Proofs.Programs.OuterRate.Projection

open MeasureTheory ProbabilityTheory

open TensorEngine.Programs.GenX.NonSmooth (psi0)

noncomputable section

namespace TensorEngine.Programs.OuterRate

open OuterAS
open Filter Topology

/-- A single Gaussian input line, observed by Avg at prefix one. -/
def avgInputProgram : PrimitiveProgram 0 1 0 where
  step := fun _ => .input 0
  order := fun _ => 0
  kernel := fun _ _ _ _ => 1
  regular := fun _ => ⟨0, 0, fun _ _ => by simp⟩

private abbrev firstColumn (u : Fin (1 + 1) → ℝ) := u (Fin.castAdd 1 (0 : Fin 1))

abbrev gaussianMeanLaw (n : ℕ) : Measure (Input 2 0 n) :=
  (matsLaw 2 n).prod (Measure.dirac 0)

def gaussianMean (n : ℕ) : Input 2 0 n → ℝ :=
  fun x => avgInputProgram.avg (K := 1) firstColumn x.2 (decodeVectorInput x).1

/-- The fresh vector block follows the dummy register-only matrix. -/
theorem gaussianMean_eq (n : ℕ) (x : Input 2 0 n) :
    gaussianMean n x = (∑ i : Fin n, Ops.linear (1 / Real.sqrt n) (blk x.1 1) (fun _ => 1) i) / n := by
  unfold gaussianMean PrimitiveProgram.avg
  refine congrArg (fun s : ℝ => s / n) (Finset.sum_congr rfl fun i _ => ?_)
  -- The first G-variable reads the vector decoded from the fresh matrix block.
  simp only [firstColumn, PrimitiveProgram.rows, Outer.row, Fin.append_left] <;> rfl

/-- The normalized readout is a linear functional with squared coefficient norm one. -/
theorem gaussianMean_scaled_sum {n : ℕ} (hn : 0 < n) (x : Input 2 0 n) :
    Real.sqrt n * gaussianMean n x = ∑ k : Idx 2 n, x.1 k * (if k.1 = 1 then (1 : ℝ) / n else 0) := by
  have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : Real.sqrt (n : ℝ) ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.mpr hn)).ne'
  let S := ∑ i : Fin n, ∑ j : Fin n, x.1 (1, i, j)
  -- Only the fresh vector block contributes to the linear functional.
  have hsum : (∑ k : Idx 2 n, x.1 k * (if k.1 = 1 then (1 : ℝ) / n else 0)) = S * (1 / n) := by
    simp [S, Fintype.sum_prod_type, Fin.sum_univ_two, Finset.sum_mul]
  -- Factor the common matrix normalization out of the sum of executed rows.
  have hrows : (∑ i : Fin n, Ops.linear (1 / Real.sqrt n) (blk x.1 1) (fun _ => 1) i) =
      S * (1 / Real.sqrt n) := by
    simp only [Ops.linear_apply, blk, mul_one]
    exact (Finset.sum_mul Finset.univ (fun i : Fin n => ∑ j : Fin n, x.1 (1, i, j)) (1 / Real.sqrt n)).symm
  rw [gaussianMean_eq, hrows, hsum]
  field_simp [hs, hnR] <;> ring

theorem gaussianMean_scaled_law {n : ℕ} (hn : 0 < n) :
    (gaussianMeanLaw n).map (fun x => Real.sqrt n * gaussianMean n x) = gaussianReal 0 1 := by
  let c := fun k : Idx 2 n => if k.1 = 1 then (1 : ℝ) / n else 0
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
  -- Each of the n² entries in the fresh vector block has coefficient 1/n.
  have hc : ∑ k, c k ^ 2 = 1 := by
    have hnR : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
    simp [c, Fintype.sum_prod_type, Fin.sum_univ_two, div_pow, pow_two]
    <;> field_simp [hnR] <;> ring
  rw [hF, ← Measure.map_map hm measurable_fst, gaussianMeanLaw, Measure.map_fst_prod,
    measure_univ, one_smul]
  exact (Stab.map_sum_gaussian c).trans (by rw [hc, Real.toNNReal_one])

private lemma gaussianMean_center : avgInputProgram.encoded.ketAvg (K := 1) firstColumn 0 = 0 := by
  let P := avgInputProgram.encoded
  let φ := phiMF (Outer.frz P.mat P.tr P.scale P.order (P.kernel 0) 1)
  let θ := GenX.thetaStarG P.mat P.tr P.scale φ psi0 1 1
  have hz (ξ : Fin 1 → ℝ) : firstColumn (P.ketRow 0 1 1 ξ) = GenX.pg θ 0 0 0 * ξ 0 := by
    unfold firstColumn ScalarProgram.ketRow Outer.ket Outer.rowF
    rw [Fin.append_left]
    exact GenX.zG_first_use P.mat P.tr P.scale φ (k := 0)
      (fun s hs => absurd hs (Nat.not_lt_zero s)) 1 le_rfl θ ξ
  change (∫ ξ, firstColumn (P.ketRow 0 1 1 ξ) ∂stdPi 1) = 0
  simp only [hz, integral_const_mul, integral_coord, mul_zero]

private lemma gaussianMean_sharp {η : ℝ} (hη : 0 < η) :
    ¬ CompleteOrder .summable gaussianMeanLaw (-(1 / 2 : ℝ) - η) gaussianMean := by
  intro h
  have hs := h η hη 1 zero_lt_one
  simp only [sub_add_cancel, one_mul] at hs
  let γ := gaussianReal 0 1
  haveI : γ.IsOpenPosMeasure :=
    (gaussianReal_absolutelyContinuous' 0 (by norm_num : (1 : NNReal) ≠ 0)).isOpenPosMeasure
  have hp : 0 < γ (Set.Ioi 1) := isOpen_Ioi.measure_pos γ Set.nonempty_Ioi
  have lower (m : ℕ) : γ (Set.Ioi 1) ≤ gaussianMeanLaw (m + 1)
      {x | ((m + 1 : ℕ) : ℝ) ^ (-(1 / 2 : ℝ)) ≤ |gaussianMean (m + 1) x|} := by
    let n := m + 1
    have hn : (0 : ℝ) < n := by exact_mod_cast Nat.succ_pos m
    let g := fun x : Input 2 0 n => Real.sqrt n * gaussianMean n x
    have hm : Measurable g := by
      simp only [g, gaussianMean_scaled_sum (n := n) (Nat.succ_pos m)]
      fun_prop
    change (gaussianReal 0 1) (Set.Ioi 1) ≤ _
    rw [← gaussianMean_scaled_law (Nat.succ_pos m), Measure.map_apply hm measurableSet_Ioi]
    apply measure_mono
    intro x hx
    change 1 < Real.sqrt n * gaussianMean n x at hx
    change (n : ℝ) ^ (-(1 / 2 : ℝ)) ≤ |gaussianMean n x|
    rw [Real.rpow_neg hn.le, ← Real.sqrt_eq_rpow, ← one_div]
    -- Divide the scaled tail bound by the positive square root of the width.
    exact ((div_le_iff₀' (Real.sqrt_pos.2 hn)).2 hx.le).trans (le_abs_self _)
  have hz := Rate.rateIdeal_summableRate.null hs
  exact (not_lt_of_ge (le_of_tendsto_of_tendsto' tendsto_const_nhds hz lower)) hp

set_option maxHeartbeats 800000 in
/-- P74 §8: allowing ε = η leaves a fixed positive Gaussian tail at every improved order. -/
theorem nexort_scalar_rate_witness :
    RootRate .summable gaussianMeanLaw gaussianMean ∧
    (∀ n : ℕ, 0 < n →
      (gaussianMeanLaw n).map (fun x => Real.sqrt n * gaussianMean n x) = gaussianReal 0 1) ∧
    ∀ η : ℝ, 0 < η → ¬ CompleteOrder .summable gaussianMeanLaw (-(1 / 2 : ℝ) - η) gaussianMean := by
  refine ⟨?_, fun _ hn => gaussianMean_scaled_law hn, fun _ hη => gaussianMean_sharp hη⟩
  -- The first marginal of the product law is the Gaussian matrix law at each width.
  have hG : GaussianInputs (M := 2) (d := 0) gaussianMeanLaw := fun n =>
    (measurePreserving_fst (μ := matsLaw 2 n) (ν := Measure.dirac (0 : Fin 0 → ℝ))).map_eq
  letI : ∀ n : ℕ, IsProbabilityMeasure (gaussianMeanLaw n) := fun n =>
    inferInstanceAs (IsProbabilityMeasure ((matsLaw 2 n).prod (Measure.dirac (0 : Fin 0 → ℝ))))
  -- With no scalar coordinates the input norm is the zero process.
  have hi : RootRate .summable gaussianMeanLaw (fun _ x => ‖x.2‖) := by
    have h0 : (fun (n : ℕ) (x : Input 2 0 n) => ‖x.2‖) = (fun _ _ => (0 : ℝ)) := by
      funext n x
      rw [show x.2 = 0 from Subsingleton.elim _ _, norm_zero]
    exact (congrArg (RootRate .summable gaussianMeanLaw) h0).mpr (rootRate_zero .summable gaussianMeanLaw)
  let f := fun q : (Fin 0 → ℝ) × (Fin (1 + 1) → ℝ) => firstColumn q.2
  -- The coordinate difference is bounded first by the row norm, then by the product norm.
  have hf : Limits.PLn f 1 0 := fun x y => by
    simp only [pow_zero, one_mul]
    calc
      |f x - f y| = ‖(x.2 - y.2) (Fin.castAdd 1 (0 : Fin 1))‖ := (Real.norm_eq_abs _).symm
      _ ≤ ‖x.2 - y.2‖ := norm_le_pi_norm (x.2 - y.2) (Fin.castAdd 1 (0 : Fin 1))
      _ ≤ ‖x - y‖ := norm_snd_le (x - y)
  -- Specialize the encoded rate to the first column at prefix one.
  let e (n : ℕ) (x : Input 2 0 n) : ℝ :=
    avgInputProgram.encoded.avg (K := 1) firstColumn x.2 n x.1 -
      avgInputProgram.encoded.ketAvg (K := 1) firstColumn 0
  have hr : RootRate .summable gaussianMeanLaw e :=
    encoded_scalar_rate (μ := gaussianMeanLaw) avgInputProgram.encoded hG hi 1 (f := f) hf
  -- Decoding preserves the executed average, and its ket center is zero.
  have he : e = gaussianMean := by
    funext n x
    have havg : avgInputProgram.encoded.avg (K := 1) firstColumn x.2 n x.1 = gaussianMean n x :=
      avg_of_completion avgInputProgram (W := x.1) (x := (decodeVectorInput (M := 0) (V := 1) x).1)
        ⟨fun _ => rfl, rfl⟩ (K := 1) firstColumn x.2
    exact (congrArg₂ (fun a b : ℝ => a - b) havg gaussianMean_center).trans (sub_zero _)
  exact (congrArg (RootRate .summable gaussianMeanLaw) he).mp hr

end TensorEngine.Programs.OuterRate
