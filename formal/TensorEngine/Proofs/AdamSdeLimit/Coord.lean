/- Gaussian integration by parts in one coordinate for the Adam step's line derivative (`claims/adam_sde_limit.py`,
   D4 lower bound): |E[ξ_k D(ξ + s𝟙)]| ≤ E slopeB(ξ + s𝟙), every e > 0. Fubini out coordinate k; on almost every
   fiber (Σ_{l ≠ k} c_l (y_l + s)² > 0 once some c_l > 0, l ≠ k) D is differentiable in ξ_k with slope bounded by
   the polynomially growing slopeB, so the one-dimensional Stein identity applies. Only scalar shifts s𝟙 enter. -/
import TensorEngine.Proofs.AdamSdeLimit.Slope
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.AdamSdeLimit

open AdamSde

variable {n : ℕ}

/-- y ↦ ∫ g(insertNth j t y) dN(t) is integrable when g is. -/
lemma integrable_insertNth_integral {m : ℕ} (j : Fin (m + 1)) {g : (Fin (m + 1) → ℝ) → ℝ}
    (hg : Integrable g (Programs.stdPi (m + 1))) :
    Integrable (fun y => ∫ t, g (Fin.insertNth (α := fun _ => ℝ) j t y) ∂(gaussianReal 0 1))
      (Programs.stdPi m) := by
  have hmp := (measurePreserving_piFinSuccAbove (α := fun _ => ℝ) (fun _ => gaussianReal 0 1) j).symm
  have hsymm : ∀ z : ℝ × (Fin m → ℝ),
      (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z = Fin.insertNth (α := fun _ => ℝ) j z.1 z.2 := by
    intro z
    simp [MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
  have hint : Integrable (fun z => g ((MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) j).symm z))
      ((gaussianReal 0 1).prod (Measure.pi fun _ : Fin m => gaussianReal 0 1)) :=
    (hmp.integrable_comp_emb (MeasurableEquiv.measurableEmbedding _)).mpr hg
  unfold Programs.stdPi
  simpa only [hsymm] using hint.integral_prod_right

/-- |E[ξ_k D(ξ + s𝟙)]| ≤ E slopeB(ξ + s𝟙) when some c_l > 0, l ≠ k, and slopeB(ξ + s𝟙) is integrable. -/
lemma abs_integral_coord_mul_stepD_le {a c : Fin n → ℝ} (ha0 : ∀ l, 0 ≤ a l) (ha : ∑ l, a l = 1)
    (hc0 : ∀ l, 0 ≤ c l) (hc : ∑ l, c l = 1) (hac : ∀ l, c l = 0 → a l = 0) {e : ℝ} (he : 0 < e) {k : Fin n}
    (hl : ∃ l, l ≠ k ∧ 0 < c l) (s : ℝ)
    (hi : Integrable (fun x : Fin n → ℝ => slopeB a c k (fun l => x l + s)) (γ n)) :
    |∫ x, x k * stepD a c e (fun l => x l + s) ∂γ n| ≤ ∫ x, slopeB a c k (fun l => x l + s) ∂γ n := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by have := k.pos; omega⟩
  have hγ : γ (m + 1) = Programs.stdPi (m + 1) := rfl
  set B := (1 + Real.sqrt (∑ l, a l ^ 2 / c l)) / e
  have hB : 0 ≤ B := by positivity
  have hDb : ∀ x : Fin (m + 1) → ℝ, |stepD a c e x| ≤ B := abs_stepD_le he hc0 hac ha hc
  have h1 : Integrable (fun y : ℝ => y) N1 := by simpa using integrable_pow_gauss 1
  have hg1 : Integrable (fun x : Fin (m + 1) → ℝ => x k * stepD a c e (fun l => x l + s)) (γ (m + 1)) :=
    ((integrable_coord_abs h1 k).mul_const B).mono'
      ((measurable_pi_apply k).mul ((measurable_stepD a c e).comp (by fun_prop))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun x => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul_of_nonneg_left (hDb _) (abs_nonneg _))
  rw [hγ] at hg1 hi ⊢
  rw [Programs.integral_stdPi_insertNth k hg1, Programs.integral_stdPi_insertNth k hi]
  -- the fibre base point y₀ = insertNth k 0 y + s𝟙 and its leave-k-out weight A(y)
  set y0 : (Fin m → ℝ) → Fin (m + 1) → ℝ := fun y l => Fin.insertNth (α := fun _ => ℝ) k 0 y l + s
  have hins : ∀ (y : Fin m → ℝ) (t : ℝ) (l : Fin (m + 1)),
      Fin.insertNth (α := fun _ => ℝ) k t y l + s = y0 y l + t * ek k l := fun y t l => by
    have := congrFun (Programs.insertNth_eq_add k t y) l
    simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at this
    simp only [y0, this, ek]
    ring
  obtain ⟨l, hlk, hcl⟩ := hl
  obtain ⟨l', rfl⟩ := Fin.exists_succAbove_eq hlk
  have hnull : ∀ᵐ y ∂(Programs.stdPi m), y l' ≠ -s := by
    have := nullSingletonClass_gaussianReal (μ := 0) (v := 1) one_ne_zero
    rw [ae_iff]
    simp only [ne_eq, not_not]
    exact Measure.pi_eval_preimage_null (μ := fun _ : Fin m => gaussianReal 0 1) (i := l') (s := {-s})
      (measure_singleton (-s))
  have hA : ∀ y : Fin m → ℝ, y l' ≠ -s →
      0 < ∑ j, c j * y0 y j ^ 2 - c k * y0 y k ^ 2 := fun y hy => by
    have hsplit : ∑ j, c j * y0 y j ^ 2 - c k * y0 y k ^ 2 =
        ∑ j ∈ Finset.univ.erase k, c j * y0 y j ^ 2 := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
      ring
    rw [hsplit]
    have hmem : k.succAbove l' ∈ Finset.univ.erase k := Finset.mem_erase.2 ⟨hlk, Finset.mem_univ _⟩
    have hle := Finset.single_le_sum (f := fun j => c j * y0 y j ^ 2)
      (fun j _ => mul_nonneg (hc0 j) (sq_nonneg _)) hmem
    have hval : y0 y (k.succAbove l') = y l' + s := by simp [y0]
    have hpos : 0 < c (k.succAbove l') * y0 y (k.succAbove l') ^ 2 := by
      rw [hval]
      have h0 : y l' + s ≠ 0 := fun h0 => hy (by linarith)
      have : 0 < (y l' + s) ^ 2 := by positivity
      exact mul_pos hcl this
    exact lt_of_lt_of_le hpos hle
  refine abs_integral_le_integral_abs.trans (integral_mono_of_nonneg
    (Filter.Eventually.of_forall fun y => abs_nonneg _) (integrable_insertNth_integral k hi) ?_)
  filter_upwards [hnull] with y hy
  have hAy := hA y hy
  have hF : (fun t => Fin.insertNth (α := fun _ => ℝ) k t y k *
      stepD a c e (fun l => Fin.insertNth (α := fun _ => ℝ) k t y l + s)) =
      fun t => t * stepD a c e (fun l => y0 y l + t * ek k l) := funext fun t => by
    rw [Fin.insertNth_apply_same]
    congr 2
    funext l
    exact hins y t l
  have hS : (fun t => slopeB a c k (fun l => Fin.insertNth (α := fun _ => ℝ) k t y l + s)) =
      fun t => slopeB a c k (fun l => y0 y l + t * ek k l) := funext fun t => by
    congr 1
    funext l
    exact hins y t l
  simp only [hF, hS]
  set A := ∑ j, c j * y0 y j ^ 2 - c k * y0 y k ^ 2
  set G0 := a k / A + c k * (12 * (1 + ∑ l, |y0 y l|) ^ 6 + 9 / 8 / A ^ 3)
  have hG0 : 0 ≤ G0 := by
    have := ha0 k
    have := hc0 k
    positivity
  have hT : ∀ t : ℝ, 1 ≤ (1 + |t|) ^ 6 := fun t => one_le_pow₀ (by linarith [abs_nonneg t])
  have hgrow : ∀ t, slopeB a c k (fun l => y0 y l + t * ek k l) ≤ G0 * (1 + |t|) ^ 6 :=
    slopeB_growth ha0 ha hc0 (y0 y) k hAy
  have hstein := Programs.stein_gaussianReal 1 (f := fun t => stepD a c e (fun l => y0 y l + t * ek k l))
    (f' := kslope a c e (y0 y) k) (fun t => hasDerivAt_stepD_ek hc0 he (y0 y) k hAy t) (C := B + G0) (q := 6)
    (fun t => (hDb _).trans (by nlinarith [hT t])) (fun t =>
      (abs_kslope_le ha0 ha hc0 hc he (y0 y) k hAy t).trans ((hgrow t).trans (by nlinarith [hT t])))
  rw [hstein, NNReal.coe_one, one_mul]
  have hfib : Integrable (fun t => slopeB a c k (fun l => y0 y l + t * ek k l)) N1 :=
    ((Limits.integrable_one_add_abs_pow 6 1).const_mul G0).mono'
      ((measurable_slopeB a c k).comp (by fun_prop)).aestronglyMeasurable
      (Filter.Eventually.of_forall fun t => by
        rw [Real.norm_eq_abs, abs_of_nonneg (slopeB_nonneg ha0 hc0 k _)]
        exact hgrow t)
  exact abs_integral_le_integral_abs.trans (integral_mono_of_nonneg
    (Filter.Eventually.of_forall fun t => abs_nonneg _) hfib
    (Filter.Eventually.of_forall fun t => abs_kslope_le ha0 ha hc0 hc he (y0 y) k hAy t))

end TensorEngine.AdamSdeLimit
