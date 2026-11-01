/- Finite deterministic row types: a parameter LLN with converging type proportions.
   This is the probability input for dimension classes with arbitrary limiting ratios. -/
import TensorEngine.Proofs.Programs.General.RowLoc

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.FiniteTypes

open Limits (PseudoLipschitz)

/-- Deterministic weights in [0,1] preserve the O(1/n) variance bound of a row average. -/
lemma weighted_lln_bound {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν]
    {f : X → ℝ} (hf : MemLp f 2 ν) {n : ℕ} (hn : 0 < n)
    (a : Fin n → ℝ) (ha : ∀ i, 0 ≤ a i ∧ a i ≤ 1) {ε : ℝ} (hε : 0 < ε) :
    (Measure.pi fun _ : Fin n => ν) {x | ε ≤ |(∑ i, a i * f (x i)) / n
      - ((∑ i, a i) / n) * ∫ y, f y ∂ν|} ≤ ENNReal.ofReal (Var[f; ν] / (n * ε ^ 2)) := by
  let P := Measure.pi fun _ : Fin n => ν
  let g : Fin n → X → ℝ := fun i x => (a i / n) * f x
  let Y : (Fin n → X) → ℝ := ∑ i, fun x => g i (x i)
  have hmem : ∀ i, MemLp (g i) 2 ν := fun i => hf.const_mul _
  have hcomp : ∀ i, MemLp (fun x : Fin n → X => g i (x i)) 2 P :=
    fun i => (hmem i).comp_measurePreserving (measurePreserving_eval _ i)
  have hYmem : MemLp Y 2 P := memLp_finsetSum' _ fun i _ => hcomp i
  have hYe : ∀ x, Y x = (∑ i, a i * f (x i)) / n := by
    intro x
    simp only [Y, Finset.sum_apply, g, Finset.sum_div]
    apply sum_congr rfl
    intro i _
    ring
  have hmean : ∫ x, Y x ∂P = ((∑ i, a i) / n) * ∫ y, f y ∂ν := by
    have hint : ∀ i, ∫ x, g i (x i) ∂P = (a i / n) * ∫ y, f y ∂ν := by
      intro i
      have h := integral_map (μ := P) (φ := fun x : Fin n → X => x i) (f := g i)
        (measurable_pi_apply i).aemeasurable
        (by rw [(measurePreserving_eval _ i).map_eq]; exact (hmem i).aestronglyMeasurable)
      rw [(measurePreserving_eval _ i).map_eq] at h
      rw [← h, integral_const_mul]
    simp only [Y, Finset.sum_apply]
    rw [integral_finsetSum _ fun i _ => (hcomp i).integrable one_le_two]
    simp_rw [hint]
    rw [← sum_mul, ← sum_div]
  have hvar : Var[Y; P] ≤ Var[f; ν] / n := by
    rw [show Var[Y; P] = ∑ i, Var[g i; ν] from variance_sum_pi hmem]
    simp only [g, variance_const_mul]
    have hnn : 0 < (n : ℝ) := Nat.cast_pos.2 hn
    calc ∑ i, (a i / n) ^ 2 * Var[f; ν] ≤ ∑ _i : Fin n, (1 / n : ℝ) ^ 2 * Var[f; ν] := by
          apply sum_le_sum
          intro i _
          apply mul_le_mul_of_nonneg_right _ (variance_nonneg _ _)
          exact pow_le_pow_left₀ (div_nonneg (ha i).1 hnn.le)
            (div_le_div_of_nonneg_right (ha i).2 hnn.le) 2
      _ = Var[f; ν] / n := by simp; field_simp
  have h := meas_ge_le_variance_div_sq hYmem hε
  simp_rw [hmean, hYe] at h
  refine h.trans (ENNReal.ofReal_le_ofReal ?_)
  calc Var[Y; P] / ε ^ 2 ≤ (Var[f; ν] / n) / ε ^ 2 :=
        div_le_div_of_nonneg_right hvar (sq_nonneg ε)
    _ = _ := by ring

lemma weighted_centered_cvp {X : Type*} [MeasurableSpace X] (ν : Measure X) [IsProbabilityMeasure ν]
    {f : X → ℝ} (hf : MemLp f 2 ν) (a : ∀ n, Fin n → ℝ)
    (ha : ∀ n i, 0 ≤ a n i ∧ a n i ≤ 1) :
    CvP (fun n => Measure.pi fun _ : Fin n => ν)
      (fun n x => (∑ i, a n i * f (x i)) / n - ((∑ i, a n i) / n) * ∫ y, f y ∂ν) 0 := by
  apply CvP.of_le (fun ε n => ENNReal.ofReal (Var[f; ν] / (n * ε ^ 2)))
  · intro ε hε
    have h := tendsto_const_div_atTop_nhds_zero_nat (Var[f; ν] / ε ^ 2)
    have he : ∀ n : ℕ, Var[f; ν] / ε ^ 2 / n = Var[f; ν] / (n * ε ^ 2) := fun n => by ring
    simpa only [he, ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal h
  · intro ε hε
    filter_upwards [eventually_gt_atTop 0] with n hn
    simpa only [sub_zero] using weighted_lln_bound ν hf hn (a n) (ha n) hε

lemma cvp_deterministic {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] (μ : ∀ n, Measure (Ω n))
    {a : ℕ → ℝ} {b : ℝ} (h : Tendsto a atTop (𝓝 b)) : CvP μ (fun n _ => a n) b := by
  intro ε hε
  apply tendsto_const_nhds.congr'
  filter_upwards [h.eventually (Metric.ball_mem_nhds b hε)] with n hn
  have hn' : |a n - b| < ε := hn
  simp [not_le.mpr hn']

/-- The proportion of rows of a given deterministic type. -/
def typeFraction {T : Type*} [DecidableEq T] (lab : ∀ n, Fin n → T) (n : ℕ) (t : T) : ℝ :=
  ((univ.filter (fun i => lab n i = t)).card : ℝ) / n

/-- A finite collection of square-integrable row tests with converging deterministic type proportions. -/
theorem lln_types {X T : Type*} [MeasurableSpace X] [Fintype T] [DecidableEq T]
    (ν : Measure X) [IsProbabilityMeasure ν] (lab : ∀ n, Fin n → T)
    (w : T → ℝ) (hw : ∀ t, Tendsto (fun n => typeFraction lab n t) atTop (𝓝 (w t)))
    (f : T → X → ℝ) (hf : ∀ t, MemLp (f t) 2 ν) :
    CvP (fun n => Measure.pi fun _ : Fin n => ν)
      (fun n x => (∑ i, f (lab n i) (x i)) / n) (∑ t, w t * ∫ y, f t y ∂ν) := by
  have ht : ∀ t, CvP (fun n => Measure.pi fun _ : Fin n => ν)
      (fun n x => (∑ i, if lab n i = t then f t (x i) else 0) / n)
      (w t * ∫ y, f t y ∂ν) := by
    intro t
    have hd := weighted_centered_cvp ν (hf t) (fun n i => if lab n i = t then 1 else 0)
      (fun n i => by split_ifs <;> norm_num)
    have hc := (cvp_deterministic (fun n => Measure.pi fun _ : Fin n => ν) (hw t)).mul
      (CvP.const (∫ y, f t y ∂ν))
    have he : ∀ n, (∑ i : Fin n, if lab n i = t then (1 : ℝ) else 0) / n = typeFraction lab n t := by
      intro n
      simp [typeFraction]
    simp only [ite_mul, one_mul, zero_mul, he] at hd
    simpa only [sub_add_cancel, zero_add] using hd.add hc
  have h := CvP.finset_sum univ (fun t _ => ht t)
  apply CvP.congr _ h
  intro n x
  rw [← sum_div, sum_comm]
  congr 1
  apply sum_congr rfl
  intro i _
  simp

/-- **Finite-type parameter LLN.** The type proportions may be arbitrary real limits; parameters may
    depend on the whole Gaussian array. No independence of the parameter and the rows is assumed. -/
theorem lln_param_types {T Θ : Type*} [Fintype T] [DecidableEq T] [SeminormedAddCommGroup Θ]
    {K : ℕ} (lab : ∀ n, Fin n → T) (w : T → ℝ)
    (hw : ∀ t, Tendsto (fun n => typeFraction lab n t) atTop (𝓝 (w t)))
    (F : T → Θ → (Fin K → ℝ) → ℝ) {θ₀ : Θ} (hF : ∀ t, LocPL (F t) θ₀)
    (θ : ∀ n, (Fin n → Fin K → ℝ) → Θ)
    (hθ : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n K {E | δ ≤ ‖θ n E - θ₀‖}) atTop (𝓝 0)) :
    CvP (fun n => Limits.weightLaw n K)
      (fun n E => (∑ i, F (lab n i) (θ n E) (E i)) / n)
      (∑ t, w t * ∫ ξ, F t θ₀ ξ ∂(stdPi K)) := by
  have hfreeze : CvP (fun n => Limits.weightLaw n K)
      (fun n E => (∑ i, F (lab n i) θ₀ (E i)) / n)
      (∑ t, w t * ∫ ξ, F t θ₀ ξ ∂(stdPi K)) :=
    lln_types (stdPi K) lab w hw (fun t => F t θ₀) (fun t => by
      obtain ⟨L, p, h⟩ := (hF t).pl_at
      exact memLp_two_of_pl h)
  have hdev : ∀ t, CvP (fun n => Limits.weightLaw n K)
      (fun n E => (∑ i, |F t (θ n E) (E i) - F t θ₀ (E i)|) / n) 0 := by
    intro t
    obtain ⟨L0, p0, hf0⟩ := (hF t).pl_at
    obtain ⟨L, p, h⟩ := (hF t).sub (LocPL.of_pl hf0)
    have hloc : LocPL (fun θ e => |F t θ e - F t θ₀ e|) θ₀ := by
      refine ⟨L, p, fun θ θ' e e' hθ hθ' => ?_⟩
      exact (abs_abs_sub_abs_le_abs_sub _ _).trans (h θ θ' e e' hθ hθ')
    simpa only [sub_self, abs_zero, integral_zero] using lln_param hloc θ hθ
  have hsum : CvP (fun n => Limits.weightLaw n K)
      (fun n E => ∑ t, (∑ i, |F t (θ n E) (E i) - F t θ₀ (E i)|) / n) 0 := by
    simpa only [sum_const_zero] using CvP.finset_sum univ (fun t _ => hdev t)
  have hd : CvP (fun n => Limits.weightLaw n K)
      (fun n E => (∑ i, F (lab n i) (θ n E) (E i)) / n
        - (∑ i, F (lab n i) θ₀ (E i)) / n) 0 := by
    apply CvP.of_le (fun ε n => Limits.weightLaw n K
      {E | ε ≤ |∑ t, (∑ i, |F t (θ n E) (E i) - F t θ₀ (E i)|) / n|})
    · intro ε hε
      simpa only [sub_zero] using hsum ε hε
    · intro ε hε
      exact Eventually.of_forall fun n => measure_mono fun E hE => by
        simp only [Set.mem_ofPred_eq, sub_zero] at hE ⊢
        apply hE.trans
        apply le_trans _ (le_abs_self _)
        rw [← sub_div, abs_div, Nat.abs_cast, ← sum_sub_distrib, ← sum_div, sum_comm]
        apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
        apply (abs_sum_le_sum_abs _ _).trans
        apply sum_le_sum
        intro i _
        exact single_le_sum (f := fun t => |F t (θ n E) (E i) - F t θ₀ (E i)|)
          (fun t _ => abs_nonneg _) (mem_univ (lab n i))
  simpa only [sub_add_cancel, zero_add] using hd.add hfreeze

#print axioms weighted_centered_cvp
#print axioms lln_types
#print axioms lln_param_types

end TensorEngine.Programs.FiniteTypes
