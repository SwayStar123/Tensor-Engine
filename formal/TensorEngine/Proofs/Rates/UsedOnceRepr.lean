import TensorEngine.Proofs.Rates.UsedOnceDefs

/-! The ξ-representation of a used-once program: given the past, the new G-var is √v̂ times a fresh standard vector,
v̂ = σ_k² ms(x^k), so `gvars` under `progLaw` has the law of the ξ-process `gHat` under `xiLaw`. -/

open MeasureTheory ProbabilityTheory ENNReal

noncomputable section

namespace TensorEngine.Rates

open Limits

variable (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (n : ℕ)

/-- The ξ-process: G-var k is `|σ_k| rms(x^k)` times the fresh standard vector Ξ_k, x^k_i = φ_k(row i so far). -/
def gHat : (k : ℕ) → XSpace n k → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun Ξ i => Fin.snoc (α := fun _ => ℝ) (gHat k Ξ.1 i)
      (|σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (gHat k Ξ.1 j))) * Ξ.2 i)

/-- r̂_k = |σ_k| rms(x^k): the root-scale of G-var k, a function of the first k columns. -/
def rHat (k : ℕ) (Ξ : XSpace n k) : ℝ :=
  |σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (gHat σ φ n k Ξ j)))

theorem gHat_succ (k : ℕ) (Ξ : XSpace n (k + 1)) (i : Fin n) :
    gHat σ φ n (k + 1) Ξ i = Fin.snoc (α := fun _ => ℝ) (gHat σ φ n k Ξ.1 i) (rHat σ φ n k Ξ.1 * Ξ.2 i) := rfl

theorem gHat_succ_last (k : ℕ) (Ξ : XSpace n (k + 1)) (i : Fin n) :
    gHat σ φ n (k + 1) Ξ i (Fin.last k) = rHat σ φ n k Ξ.1 * Ξ.2 i := by
  simp [gHat_succ]

theorem gHat_succ_castSucc (k : ℕ) (Ξ : XSpace n (k + 1)) (i : Fin n) (j : Fin k) :
    gHat σ φ n (k + 1) Ξ i j.castSucc = gHat σ φ n k Ξ.1 i j := by
  simp [gHat_succ]

theorem measurable_gHat (hφ : ∀ k, Continuous (φ k)) : ∀ k, Measurable (gHat σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gHat hφ k
      rw [measurable_pi_iff]
      intro i
      show Measurable fun Ξ : XSpace n k × (Fin n → ℝ) =>
        (Fin.snoc (α := fun _ => ℝ) (gHat σ φ n k Ξ.1 i)
          (|σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (gHat σ φ n k Ξ.1 j))) * Ξ.2 i) : Fin (k + 1) → ℝ)
      rw [measurable_pi_iff]
      intro j
      induction j using Fin.lastCases with
      | last =>
        simp only [Fin.snoc_last]
        refine Measurable.mul (Measurable.const_mul (Measurable.sqrt ?_) _)
          ((measurable_pi_apply i).comp measurable_snd)
        simp only [Ops.meanSquare_eq]
        exact (Finset.measurable_sum _ fun j _ => (((hφ k).measurable.comp
          (((measurable_pi_apply _).comp ((ih.comp measurable_fst)))) ).pow_const 2)).div_const _
      | cast j =>
        simp only [Fin.snoc_castSucc]
        exact (measurable_pi_apply j).comp ((measurable_pi_apply i).comp (ih.comp measurable_fst))


/-- One instruction: given the past rows G, the new column `Ops.linear` of a fresh matrix has the law of
    `|σ| rms(x)` times a standard vector. -/
theorem lintegral_step {k : ℕ} (s : ℝ) (G : Fin n → Fin k → ℝ) (x : Fin n → ℝ)
    {F : (Fin n → Fin (k + 1) → ℝ) → ℝ≥0∞} (hF : Measurable F) :
    ∫⁻ W, F (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (Ops.linear (s / Real.sqrt n) W x i)) ∂weightLaw n n
      = ∫⁻ z, F (fun i => Fin.snoc (α := fun _ => ℝ) (G i)
          (|s| * Real.sqrt (Ops.meanSquare n x) * z i)) ∂Programs.stdPi n := by
  set T : (Fin n → ℝ) → Fin n → Fin (k + 1) → ℝ := fun y i => Fin.snoc (α := fun _ => ℝ) (G i) (y i) with hT
  have hTm : Measurable T := by
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_
    induction j using Fin.lastCases with
    | last => simpa [hT] using measurable_pi_apply i
    | cast j => simp [hT]
  have hlin : Measurable fun W : Fin n → Fin n → ℝ => Ops.linear (s / Real.sqrt n) W x := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    exact Measurable.mul_const (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _) _
  have hlaw := map_linear_gaussian (m := n) (s / Real.sqrt n) x
  rw [factor_sq_sum] at hlaw
  have hc : ∀ v : NNReal, (Measure.pi fun _ : Fin n => gaussianReal 0 v)
      = (Programs.stdPi n).map fun z i => (NNReal.sqrt v : ℝ) * z i := by
    intro v
    rw [Programs.stdPi, Measure.pi_map_pi (fun a => (measurable_const_mul _).aemeasurable)]
    congr 1
    funext a
    exact gaussianReal_eq_map_sqrt v
  have hms : 0 ≤ Ops.meanSquare n x := by
    rw [Ops.meanSquare_eq]
    positivity
  have hsq : (NNReal.sqrt (s ^ 2 * Ops.meanSquare n x).toNNReal : ℝ) = |s| * Real.sqrt (Ops.meanSquare n x) := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (by positivity), Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq_eq_abs]
  have hz : Measurable fun z : Fin n → ℝ => fun i => (NNReal.sqrt (s ^ 2 * Ops.meanSquare n x).toNNReal : ℝ) * z i :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply i).const_mul _
  calc ∫⁻ W, F (T (Ops.linear (s / Real.sqrt n) W x)) ∂weightLaw n n
      = ∫⁻ y, F (T y) ∂((weightLaw n n).map fun W => Ops.linear (s / Real.sqrt n) W x) :=
        (lintegral_map (hF.comp hTm) hlin).symm
    _ = ∫⁻ z, F (T fun i => (NNReal.sqrt (s ^ 2 * Ops.meanSquare n x).toNNReal : ℝ) * z i) ∂Programs.stdPi n := by
        rw [hlaw, hc]
        exact lintegral_map (f := fun y => F (T y)) (hF.comp hTm) hz
    _ = _ := by simp only [hsq, hT]

private theorem xiLaw_prob (n : ℕ) : ∀ k, IsProbabilityMeasure (xiLaw n k)
  | 0 => by
    show IsProbabilityMeasure (Measure.dirac ())
    infer_instance
  | k + 1 => by
    have := xiLaw_prob n k
    have : IsProbabilityMeasure (Programs.stdPi n) := by unfold Programs.stdPi; infer_instance
    show IsProbabilityMeasure ((xiLaw n k).prod (Programs.stdPi n))
    infer_instance

/-- The G-vars of a used-once program under `progLaw` and the ξ-process under `xiLaw` have the same lower
    integral of every measurable F. -/
theorem lintegral_gvars_eq (hφ : ∀ k, Continuous (φ k)) (k : ℕ) {F : (Fin n → Fin k → ℝ) → ℝ≥0∞}
    (hF : Measurable F) :
    ∫⁻ ω, F (gvars σ φ n k ω) ∂progLaw n k = ∫⁻ Ξ, F (gHat σ φ n k Ξ) ∂xiLaw n k := by
  induction k with
  | zero =>
    show ∫⁻ ω, F (gvars σ φ n 0 ω) ∂Measure.dirac () = ∫⁻ Ξ, F (gHat σ φ n 0 Ξ) ∂Measure.dirac ()
    rw [lintegral_dirac, lintegral_dirac]
    rfl
  | succ k ih =>
    have := xiLaw_prob n k
    have : IsProbabilityMeasure (Programs.stdPi n) := by unfold Programs.stdPi; infer_instance
    set H : (Fin n → Fin k → ℝ) → ℝ≥0∞ := fun G => ∫⁻ z, F (fun i => Fin.snoc (α := fun _ => ℝ) (G i)
      (|σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (G j))) * z i)) ∂Programs.stdPi n with hH
    have hstep : Measurable fun p : (Fin n → Fin k → ℝ) × (Fin n → ℝ) => F (fun i => Fin.snoc (α := fun _ => ℝ)
        (p.1 i) (|σ k| * Real.sqrt (Ops.meanSquare n (fun j => φ k (p.1 j))) * p.2 i)) := by
      refine hF.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => ?_)
      induction j using Fin.lastCases with
      | last =>
        simp only [Fin.snoc_last]
        refine Measurable.mul (Measurable.const_mul (Measurable.sqrt ?_) _)
          ((measurable_pi_apply i).comp measurable_snd)
        simp only [Ops.meanSquare_eq]
        exact (Finset.measurable_sum _ fun j _ => (((hφ k).measurable.comp
          ((measurable_pi_apply j).comp measurable_fst)).pow_const 2)).div_const _
      | cast j =>
        simp only [Fin.snoc_castSucc]
        exact (measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_fst)
    have hHm : Measurable H := hstep.lintegral_prod_right'
    show ∫⁻ ω, F (gvars σ φ n (k + 1) ω) ∂(progLaw n k).prod (weightLaw n n)
      = ∫⁻ Ξ, F (gHat σ φ n (k + 1) Ξ) ∂(xiLaw n k).prod (Programs.stdPi n)
    rw [lintegral_prod (f := fun z : PSpace n k × (Fin n → Fin n → ℝ) => F (gvars σ φ n (k + 1) z))
        ((hF.comp (measurable_gvars σ hφ n (k + 1))).aemeasurable),
      lintegral_prod (f := fun z : XSpace n k × (Fin n → ℝ) => F (gHat σ φ n (k + 1) z))
        ((hF.comp (measurable_gHat σ φ n hφ (k + 1))).aemeasurable)]
    have hL : ∀ ω : PSpace n k, ∫⁻ W, F (gvars σ φ n (k + 1) (ω, W)) ∂weightLaw n n = H (gvars σ φ n k ω) :=
      fun ω => lintegral_step n (σ k) (gvars σ φ n k ω) (fun j => φ k (gvars σ φ n k ω j)) hF
    simp only [hL]
    exact (ih hHm)

end TensorEngine.Rates
