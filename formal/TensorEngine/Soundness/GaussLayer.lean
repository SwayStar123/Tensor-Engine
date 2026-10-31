/- Gaussian conditioning for one matrix layer, without any MLP: given the past, `(1/√n) W v` has the law
   `rms v · ζ` (`gaussLayer`), and a vector built from the past, `g = W u` and `Wᵀ Y(g)` has the rank-one
   conditioned law (`gaussLayerT`). -/
import TensorEngine.Soundness.Defs
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG coefOf indepFun_linear map_linear_orthonormal map_prod_congr)

noncomputable section

namespace TensorEngine.Soundness

variable {n : ℕ}

/-! ### Linear maps of the matrix entries `W (i, j)` (row `i`, column `j`) -/

/-- `W ↦ W c`: row `i` is `∑ j, W (i, j) c j`. -/
def rowLin (c : Fin n → ℝ) : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W i := ∑ j, W (i, j) * c j
  map_add' W W' := by
    funext i
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' r W := by
    funext i
    simp [Finset.mul_sum, mul_assoc]

/-- `W ↦ Wᵀ c`: entry `j` is `∑ i, W (i, j) c i`. -/
def colLin (c : Fin n → ℝ) : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W j := ∑ i, W (i, j) * c i
  map_add' W W' := by
    funext j
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' r W := by
    funext j
    simp [Finset.mul_sum, mul_assoc]

/-- `W ↦ W (I − u uᵀ)`, as a matrix. -/
def restLin (u : Fin n → ℝ) : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Fin n × Fin n → ℝ) where
  toFun W c := ∑ j, W (c.1, j) * ((if j = c.2 then 1 else 0) - u j * u c.2)
  map_add' W W' := by
    funext c
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' r W := by
    funext c
    simp [Finset.mul_sum, mul_assoc]

lemma coefOf_rowLin (c : Fin n → ℝ) (i : Fin n) (a : Fin n × Fin n) :
    coefOf (rowLin c) i a = if a.1 = i then c a.2 else 0 := by
  obtain ⟨i', j'⟩ := a
  simp only [coefOf, rowLin, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply, Prod.mk.injEq]
  by_cases h : i' = i
  · subst h
    simp
  · simp [h, Ne.symm h]

lemma coefOf_colLin (c : Fin n → ℝ) (j : Fin n) (a : Fin n × Fin n) :
    coefOf (colLin c) j a = if a.2 = j then c a.1 else 0 := by
  obtain ⟨i', j'⟩ := a
  simp only [coefOf, colLin, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply, Prod.mk.injEq]
  by_cases h : j' = j
  · subst h
    simp
  · simp [h, Ne.symm h]

lemma coefOf_restLin (u : Fin n → ℝ) (c a : Fin n × Fin n) :
    coefOf (restLin u) c a = if a.1 = c.1 then (if a.2 = c.2 then 1 else 0) - u a.2 * u c.2 else 0 := by
  obtain ⟨i', j'⟩ := a
  simp only [coefOf, restLin, LinearMap.coe_mk, AddHom.coe_mk, Pi.single_apply, Prod.mk.injEq]
  by_cases h : i' = c.1
  · subst h
    simp
  · simp [h, Ne.symm h]

/-- A unit vector `c` makes `W c` standard Gaussian. -/
lemma map_rowLin (c : Fin n → ℝ) (hc : ∑ j, c j ^ 2 = 1) :
    (stdG (Fin n × Fin n)).map (rowLin c) = stdG (Fin n) := by
  refine map_linear_orthonormal _ fun i i' => ?_
  simp_rw [coefOf_rowLin, Fintype.sum_prod_type]
  by_cases h : i = i'
  · subst h
    simpa [sq] using hc
  · simp [h, Ne.symm h]

/-- A unit vector `c` makes `Wᵀ c` standard Gaussian. -/
lemma map_colLin (c : Fin n → ℝ) (hc : ∑ j, c j ^ 2 = 1) :
    (stdG (Fin n × Fin n)).map (colLin c) = stdG (Fin n) := by
  refine map_linear_orthonormal _ fun j j' => ?_
  simp_rw [coefOf_colLin, Fintype.sum_prod_type]
  by_cases h : j = j'
  · subst h
    simpa [sq] using hc
  · simp [h, Ne.symm h]

/-! ### `gaussLayer` -/

/-- Fibre of `gaussLayer`: for a fixed vector, `(1/√n) W c` has the law `rms c · ζ`. -/
lemma map_rowLin_rms (c : Fin n → ℝ) :
    (stdG (Fin n × Fin n)).map (fun W i => (∑ j, W (i, j) * c j) / Real.sqrt n)
      = (stdG (Fin n)).map (fun ζ i => rms c * ζ i) := by
  by_cases h : ∑ j, c j ^ 2 = 0
  · have hc : ∀ j, c j = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (c j)).1 h j (Finset.mem_univ j)
      simpa using this
    have hr : rms c = 0 := by simp [rms, h]
    simp [hc, hr, Measure.map_const]
  · have hs : 0 < Real.sqrt (∑ j, c j ^ 2) :=
      Real.sqrt_pos.2 (lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg (c j)) (Ne.symm h))
    set s := Real.sqrt (∑ j, c j ^ 2) with hsdef
    have he : ∑ j, (c j / s) ^ 2 = 1 := by
      simp_rw [div_pow, ← Finset.sum_div, hsdef, Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (c j))]
      exact div_self h
    have hrms : rms c = s / Real.sqrt n := by
      rw [rms, hsdef, Real.sqrt_div (Finset.sum_nonneg fun j _ => sq_nonneg (c j))]
    have hf : (fun W : Fin n × Fin n → ℝ => fun i => (∑ j, W (i, j) * c j) / Real.sqrt n)
        = (fun x : Fin n → ℝ => fun i => rms c * x i) ∘ rowLin (fun j => c j / s) := by
      funext W i
      simp only [Function.comp_apply, rowLin, LinearMap.coe_mk, AddHom.coe_mk, hrms]
      have : ∑ x, W (i, x) * (c x / s) = (∑ j, W (i, j) * c j) / s := by
        rw [Finset.sum_div]
        exact Finset.sum_congr rfl fun x _ => by ring
      rw [this]
      field_simp
    have hm : Measurable (fun x : Fin n → ℝ => fun i => rms c * x i) := by fun_prop
    rw [hf, ← Measure.map_map hm (LinearMap.continuous_of_finiteDimensional _).measurable, map_rowLin _ he]

/-- A Gaussian matrix applied to an independent vector: given the past, (1/√n) W v has law rms(v)·ζ. -/
theorem gaussLayer {Ω' : Type*} [MeasurableSpace Ω'] (μ : Measure Ω') [SFinite μ] {n : ℕ}
    (v : Ω' → Fin n → ℝ) (hv : Measurable v) :
    (μ.prod (stdG (Fin n × Fin n))).map (fun p => (p.1, fun i => (∑ j, p.2 (i, j) * v p.1 j) / Real.sqrt n))
      = (μ.prod (stdG (Fin n))).map (fun p => (p.1, fun i => rms (v p.1) * p.2 i)) := by
  have hm : ∀ j, Measurable fun ω => v ω j := fun j => (measurable_pi_apply j).comp hv
  refine map_prod_congr μ _ _ ?_ ?_ fun ω => ?_
  · refine measurable_fst.prodMk (measurable_pi_iff.2 fun i => ?_)
    exact (Finset.measurable_sum _ fun j _ => (((measurable_pi_apply (i, j)).comp measurable_snd).mul
      ((hm j).comp measurable_fst))).div_const _
  · refine measurable_fst.prodMk (measurable_pi_iff.2 fun i => ?_)
    refine Measurable.mul ?_ ((measurable_pi_apply i).comp measurable_snd)
    exact (((Finset.measurable_sum _ fun j _ => ((hm j).pow_const 2)).div_const _).sqrt).comp measurable_fst
  · have h := congrArg (Measure.map (Prod.mk ω)) (map_rowLin_rms (v ω))
    rwa [Measure.map_map measurable_prodMk_left (by fun_prop),
      Measure.map_map measurable_prodMk_left (by fun_prop)] at h

/-! ### `gaussLayerT` -/

lemma restLin_apply (u : Fin n → ℝ) (W : Fin n × Fin n → ℝ) (c : Fin n × Fin n) :
    restLin u W c = W c - u c.2 * ∑ l, W (c.1, l) * u l := by
  simp only [restLin, LinearMap.coe_mk, AddHom.coe_mk, mul_sub, mul_ite, mul_one, mul_zero,
    Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true, Finset.mul_sum]
  congr 1
  refine Finset.sum_congr rfl fun l _ => by ring

/-- `Wᵀ y` is `u (uᵀ Wᵀ y)` plus the `Wᵀ y` of the part `W (I − u uᵀ)` of `W`. -/
lemma colSum_split (u y : Fin n → ℝ) (W : Fin n × Fin n → ℝ) (j : Fin n) :
    ∑ i, W (i, j) * y i
      = u j * ∑ i, (∑ l, W (i, l) * u l) * y i + ∑ i, restLin u W (i, j) * y i := by
  simp only [restLin_apply, sub_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
  have h : ∀ x i, u j * (W (x, i) * u i) * y x = u j * (W (x, i) * u i * y x) := fun _ _ => by ring
  simp_rw [h]
  ring

/-- Rank-one conditioning for a unit `u`: `W u` is standard Gaussian, independent of `W (I − u uᵀ)`. -/
lemma map_row_rest (u : Fin n → ℝ) (hu : ∑ j, u j ^ 2 = 1) :
    (stdG (Fin n × Fin n)).map (fun W => (rowLin u W, restLin u W))
      = (stdG (Fin n)).prod ((stdG (Fin n × Fin n)).map (restLin u)) := by
  have hind : IndepFun (rowLin u) (restLin u) (stdG (Fin n × Fin n)) := by
    refine indepFun_linear _ _ fun i c => ?_
    simp_rw [coefOf_rowLin, coefOf_restLin, Fintype.sum_prod_type]
    rw [Finset.sum_eq_single i]
    · by_cases hic : i = c.1
      · simp only [hic, ite_true]
        simp_rw [mul_sub, mul_ite, mul_one, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_eq',
          Finset.mem_univ, ite_true]
        rw [show ∑ x, u x * (u x * u c.2) = (∑ x, u x ^ 2) * u c.2 by
          rw [Finset.sum_mul]
          exact Finset.sum_congr rfl fun x _ => by ring, hu]
        ring
      · simp [hic]
    · intro b _ hb
      refine Finset.sum_eq_zero fun l _ => ?_
      simp [hb]
    · simp
  have hm1 : Measurable (rowLin u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hm2 : Measurable (restLin u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rw [(indepFun_iff_map_prod_eq_prod_map_map hm1.aemeasurable hm2.aemeasurable).1 hind, map_rowLin u hu]

/-- The `Wᵀ y` of the rank-one-conditioned part of `W` has the law `|y| (I − u uᵀ) ζ`. -/
lemma map_restLin_col (u y : Fin n → ℝ) :
    (stdG (Fin n × Fin n)).map (fun W j => ∑ i, restLin u W (i, j) * y i)
      = (stdG (Fin n)).map
        (fun ζ j => Real.sqrt (∑ i, y i ^ 2) * (ζ j - u j * ∑ l, u l * ζ l)) := by
  by_cases h : ∑ i, y i ^ 2 = 0
  · have hy : ∀ i, y i = 0 := fun i => by
      have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (y j)).1 h i (Finset.mem_univ i)
      simpa using this
    simp [hy, Measure.map_const]
  · have hr : 0 < Real.sqrt (∑ i, y i ^ 2) :=
      Real.sqrt_pos.2 (lt_of_le_of_ne (Finset.sum_nonneg fun j _ => sq_nonneg (y j)) (Ne.symm h))
    set r := Real.sqrt (∑ i, y i ^ 2) with hrdef
    have he : ∑ i, (y i / r) ^ 2 = 1 := by
      simp_rw [div_pow, ← Finset.sum_div, hrdef, Real.sq_sqrt (Finset.sum_nonneg fun j _ => sq_nonneg (y j))]
      exact div_self h
    have hf : (fun W : Fin n × Fin n → ℝ => fun j => ∑ i, restLin u W (i, j) * y i)
        = (fun x : Fin n → ℝ => fun j => r * (x j - u j * ∑ l, u l * x l)) ∘ colLin (fun i => y i / r) := by
      funext W j
      have hS : ∀ l, colLin (fun i => y i / r) W l = (∑ i, W (i, l) * y i) / r := fun l => by
        simp only [colLin, LinearMap.coe_mk, AddHom.coe_mk, Finset.sum_div]
        exact Finset.sum_congr rfl fun i _ => by ring
      have hg : ∑ i, (∑ l, W (i, l) * u l) * y i = ∑ l, u l * ∑ i, W (i, l) * y i := by
        simp_rw [Finset.sum_mul, Finset.mul_sum]
        rw [Finset.sum_comm]
        exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
      have hsplit := colSum_split u y W j
      rw [hg] at hsplit
      have hu' : ∑ l, u l * ((∑ i, W (i, l) * y i) / r) = (∑ l, u l * ∑ i, W (i, l) * y i) / r := by
        rw [Finset.sum_div]
        exact Finset.sum_congr rfl fun l _ => by ring
      simp only [Function.comp_apply, hS, hu']
      field_simp
      linarith
    have hm : Measurable (fun x : Fin n → ℝ => fun j => r * (x j - u j * ∑ l, u l * x l)) := by fun_prop
    rw [hf, ← Measure.map_map hm (LinearMap.continuous_of_finiteDimensional _).measurable, map_colLin _ he]

/-- The transposed use on a vector that depends on W only through g = W u (|u| = 1): rank-one conditioning. -/
theorem gaussLayerT {Ω' : Type*} [MeasurableSpace Ω'] (μ : Measure Ω') [IsProbabilityMeasure μ] {n : ℕ}
    (u : Ω' → Fin n → ℝ) (hu : Measurable u) (hu1 : ∀ ω, ∑ j, u ω j ^ 2 = 1)
    (Y : Ω' × (Fin n → ℝ) → Fin n → ℝ) (hY : Measurable Y) :
    (μ.prod (stdG (Fin n × Fin n))).map (fun p =>
        let g := fun i => ∑ j, p.2 (i, j) * u p.1 j
        ((p.1, g), fun j => ∑ i, p.2 (i, j) * Y (p.1, g) i))
      = ((μ.prod (stdG (Fin n))).prod (stdG (Fin n))).map (fun q =>
        let y := Y q.1
        (q.1, fun j => u q.1.1 j * ∑ i, q.1.2 i * y i
          + Real.sqrt (∑ i, y i ^ 2) * (q.2 j - u q.1.1 j * ∑ l, u q.1.1 l * q.2 l))) := by
  have hum : ∀ j, Measurable fun ω => u ω j := fun j => (measurable_pi_apply j).comp hu
  have hg : Measurable fun p : Ω' × (Fin n × Fin n → ℝ) => fun i => ∑ j, p.2 (i, j) * u p.1 j :=
    measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply (i, j)).comp measurable_snd).mul ((hum j).comp measurable_fst)
  have hpg : Measurable fun p : Ω' × (Fin n × Fin n → ℝ) => (p.1, fun i => ∑ j, p.2 (i, j) * u p.1 j) :=
    measurable_fst.prodMk hg
  have hF : Measurable (fun p : Ω' × (Fin n × Fin n → ℝ) =>
      ((p.1, fun i => ∑ j, p.2 (i, j) * u p.1 j),
        fun j => ∑ i, p.2 (i, j) * Y (p.1, fun i => ∑ j, p.2 (i, j) * u p.1 j) i)) :=
    hpg.prodMk (measurable_pi_iff.2 fun j => Finset.measurable_sum _ fun i _ =>
      ((measurable_pi_apply (i, j)).comp measurable_snd).mul ((measurable_pi_apply i).comp (hY.comp hpg)))
  have hgg : Measurable fun q : Ω' × ((Fin n → ℝ) × (Fin n → ℝ)) => (q.1, q.2.1) :=
    measurable_fst.prodMk (measurable_fst.comp measurable_snd)
  have hz : ∀ j, Measurable fun q : Ω' × ((Fin n → ℝ) × (Fin n → ℝ)) => q.2.2 j := fun j =>
    (measurable_pi_apply j).comp (measurable_snd.comp measurable_snd)
  have hF'' : Measurable (fun q : Ω' × ((Fin n → ℝ) × (Fin n → ℝ)) =>
      ((q.1, q.2.1), fun j => u q.1 j * ∑ i, q.2.1 i * Y (q.1, q.2.1) i
        + Real.sqrt (∑ i, Y (q.1, q.2.1) i ^ 2) * (q.2.2 j - u q.1 j * ∑ l, u q.1 l * q.2.2 l))) := by
    have hy : ∀ i, Measurable fun q : Ω' × ((Fin n → ℝ) × (Fin n → ℝ)) => Y (q.1, q.2.1) i := fun i =>
      (measurable_pi_apply i).comp (hY.comp hgg)
    refine hgg.prodMk (measurable_pi_iff.2 fun j => ?_)
    refine Measurable.add (((hum j).comp measurable_fst).mul (Finset.measurable_sum _ fun i _ => ?_)) ?_
    · exact (((measurable_pi_apply i).comp (measurable_fst.comp measurable_snd))).mul (hy i)
    · refine Measurable.mul (Measurable.sqrt (Finset.measurable_sum _ fun i _ => (hy i).pow_const 2)) ?_
      refine (hz j).sub (((hum j).comp measurable_fst).mul (Finset.measurable_sum _ fun l _ => ?_))
      exact ((hum l).comp measurable_fst).mul (hz l)
  have main : (μ.prod (stdG (Fin n × Fin n))).map (fun p : Ω' × (Fin n × Fin n → ℝ) =>
      ((p.1, fun i => ∑ j, p.2 (i, j) * u p.1 j),
        fun j => ∑ i, p.2 (i, j) * Y (p.1, fun i => ∑ j, p.2 (i, j) * u p.1 j) i))
      = (μ.prod ((stdG (Fin n)).prod (stdG (Fin n)))).map (fun q : Ω' × ((Fin n → ℝ) × (Fin n → ℝ)) =>
      ((q.1, q.2.1), fun j => u q.1 j * ∑ i, q.2.1 i * Y (q.1, q.2.1) i
        + Real.sqrt (∑ i, Y (q.1, q.2.1) i ^ 2) * (q.2.2 j - u q.1 j * ∑ l, u q.1 l * q.2.2 l))) := by
    refine map_prod_congr μ _ _ hF hF'' fun ω => ?_
    have hD : Measurable fun W : Fin n × Fin n → ℝ => (rowLin (u ω) W, restLin (u ω) W) :=
      (LinearMap.continuous_of_finiteDimensional _).measurable.prodMk
        (LinearMap.continuous_of_finiteDimensional _).measurable
    have hy : ∀ i, Measurable fun x : (Fin n → ℝ) × (Fin n × Fin n → ℝ) => Y (ω, x.1) i := fun i =>
      (measurable_pi_apply i).comp (hY.comp (measurable_const.prodMk measurable_fst))
    have hK : Measurable fun x : (Fin n → ℝ) × (Fin n × Fin n → ℝ) =>
        ((ω, x.1), fun j => u ω j * ∑ i, x.1 i * Y (ω, x.1) i + ∑ i, x.2 (i, j) * Y (ω, x.1) i) := by
      refine (measurable_const.prodMk measurable_fst).prodMk (measurable_pi_iff.2 fun j => ?_)
      refine Measurable.add (measurable_const.mul (Finset.measurable_sum _ fun i _ => ?_))
        (Finset.measurable_sum _ fun i _ => ?_)
      · exact ((measurable_pi_apply i).comp measurable_fst).mul (hy i)
      · exact ((measurable_pi_apply (i, j)).comp measurable_snd).mul (hy i)
    have e1 : (fun W : Fin n × Fin n → ℝ => ((ω, fun i => ∑ j, W (i, j) * u ω j),
          fun j => ∑ i, W (i, j) * Y (ω, fun i => ∑ j, W (i, j) * u ω j) i))
        = (fun x : (Fin n → ℝ) × (Fin n × Fin n → ℝ) =>
          ((ω, x.1), fun j => u ω j * ∑ i, x.1 i * Y (ω, x.1) i + ∑ i, x.2 (i, j) * Y (ω, x.1) i))
          ∘ fun W => (rowLin (u ω) W, restLin (u ω) W) := by
      funext W
      exact Prod.ext rfl (funext fun j => colSum_split _ _ _ j)
    show (stdG (Fin n × Fin n)).map (fun W => _) = _
    rw [e1, ← Measure.map_map hK hD, map_row_rest _ (hu1 ω)]
    refine map_prod_congr _ _ _ hK (hF''.comp (measurable_const.prodMk measurable_id)) fun g => ?_
    have hT : Measurable fun v : Fin n → ℝ =>
        ((ω, g), fun j => u ω j * ∑ i, g i * Y (ω, g) i + v j) :=
      measurable_const.prodMk (measurable_pi_iff.2 fun j => measurable_const.add (measurable_pi_apply j))
    have hkey := congrArg (Measure.map fun v : Fin n → ℝ =>
        ((ω, g), fun j => u ω j * ∑ i, g i * Y (ω, g) i + v j))
      (map_restLin_col (u ω) (Y (ω, g)))
    rw [Measure.map_map hT (by fun_prop), Measure.map_map hT (by fun_prop)] at hkey
    exact (Measure.map_map (hK.comp measurable_prodMk_left)
      (LinearMap.continuous_of_finiteDimensional _).measurable).trans hkey
  rw [← Measure.prodAssoc_prod, Measure.map_map hF'' MeasurableEquiv.prodAssoc.measurable] at main
  exact main

end TensorEngine.Soundness
