/- Gaussian splitting along a row or column direction. -/
import TensorEngine.Proofs.Programs.Gauss

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

lemma restMap_zero {M n : ℕ} (w0 : Fin M) (W : Idx M n → ℝ) : restMap w0 (0 : Fin n → ℝ) W = W := by
  funext c
  obtain ⟨w, i, j⟩ := c
  simp only [restMap, LinearMap.coe_mk, AddHom.coe_mk, projPerp, Pi.zero_apply, mul_zero, sub_zero]
  split_ifs with h
  · subst h
    simp [mul_ite]
  · rfl

/-- Rank-one splitting of a push-forward through (W_w0 v, W with W_w0 ↦ W_w0 (I − v vᵀ)): for a unit v the
    first component can be replaced by an independent standard Gaussian; for v = 0 it is not used. -/
theorem map_rowSplit {β : Type*} [MeasurableSpace β] {M n : ℕ} (w0 : Fin M) (v : Fin n → ℝ)
    (H : (Fin n → ℝ) × (Idx M n → ℝ) → β) (hH : Measurable H)
    (h : (∑ j, v j ^ 2 = 1) ∨ (v = 0 ∧ ∀ a b, H (a, b) = H (0, b))) :
    (matsLaw M n).map (H ∘ fun W => (rowMap w0 v W, restMap w0 v W))
      = ((stdPi n).prod (matsLaw M n)).map (H ∘ Prod.map id (restMap w0 v)) := by
  have hrow : Measurable (rowMap (M := M) w0 v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hrest : Measurable (restMap (M := M) w0 v) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rcases h with hv | ⟨hv0, hHa⟩
  · rw [← Measure.map_map hH (hrow.prodMk hrest), ← Measure.map_map hH (measurable_id.prodMap hrest),
      rank_one w0 v hv, ← Measure.map_prod_map (stdPi n) (matsLaw M n) measurable_id hrest, Measure.map_id]
  · subst hv0
    have hH0 : Measurable fun W => H (0, W) := hH.comp (measurable_const.prodMk measurable_id)
    have e1 : H ∘ (fun W => (rowMap w0 (0 : Fin n → ℝ) W, restMap w0 (0 : Fin n → ℝ) W))
        = fun W => H (0, W) := by
      funext W
      simp only [Function.comp_apply, restMap_zero]
      exact hHa _ _
    have e2 : H ∘ Prod.map id (restMap (M := M) w0 (0 : Fin n → ℝ)) = (fun W => H (0, W)) ∘ Prod.snd := by
      funext q
      simp only [Function.comp_apply, Prod.map, restMap_zero, id]
      exact hHa _ _
    rw [e1, e2, ← Measure.map_map hH0 measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]

/-- x ↦ W_w0ᵀ u (column j: Σ_i W(w0, i, j) u_i), as a linear map. -/
def colMap {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) : (Idx M n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W j := ∑ i, W (w0, i, j) * u i
  map_add' W W' := by
    funext j
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' c W := by
    funext j
    simp [Finset.mul_sum, mul_assoc]

lemma coefOf_colMap {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) (j : Fin n) (a : Idx M n) :
    coefOf (colMap w0 u) j a = if a.1 = w0 ∧ a.2.2 = j then u a.2.1 else 0 := by
  obtain ⟨w, i, l⟩ := a
  simp only [coefOf, colMap, LinearMap.coe_mk, AddHom.coe_mk]
  by_cases hc : w = w0 ∧ l = j
  · obtain ⟨rfl, rfl⟩ := hc
    simp only [and_self, ite_true]
    rw [Finset.sum_eq_single i]
    · simp
    · intro m _ hm
      simp [Pi.single_apply, Prod.ext_iff, hm]
    · simp
  · rw [if_neg hc]
    refine Finset.sum_eq_zero fun m _ => ?_
    have : ((w0, m, j) : Idx M n) ≠ (w, i, l) := by
      intro he
      simp only [Prod.mk.injEq] at he
      exact hc ⟨he.1.symm, he.2.2.symm⟩
    simp [Pi.single_apply, this]

/-- x ↦ the family with matrix w0 replaced by (I − u uᵀ) W_w0, as a linear map. -/
def restMapT {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) : (Idx M n → ℝ) →ₗ[ℝ] (Idx M n → ℝ) where
  toFun W c := if c.1 = w0 then ∑ l, projPerp u c.2.1 l * W (w0, l, c.2.2) else W c
  map_add' W W' := by
    funext c
    split_ifs <;> simp [*, mul_add, Finset.sum_add_distrib]
  map_smul' c' W := by
    funext c
    split_ifs <;> simp [*, Finset.mul_sum, mul_left_comm]

lemma coefOf_restMapT {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) (c a : Idx M n) :
    coefOf (restMapT w0 u) c a = if c.1 = w0 then (if a.1 = w0 ∧ a.2.2 = c.2.2 then projPerp u c.2.1 a.2.1
      else 0) else (if a = c then 1 else 0) := by
  obtain ⟨w, i', l⟩ := a
  obtain ⟨wc, ic, jc⟩ := c
  simp only [coefOf, restMapT, LinearMap.coe_mk, AddHom.coe_mk]
  by_cases hw : wc = w0
  · simp only [hw, ite_true]
    by_cases hc : w = w0 ∧ l = jc
    · obtain ⟨rfl, rfl⟩ := hc
      simp only [and_self, ite_true]
      rw [Finset.sum_eq_single i']
      · simp
      · intro j _ hj
        simp [Pi.single_apply, Prod.ext_iff, hj]
      · simp
    · rw [if_neg hc]
      refine Finset.sum_eq_zero fun j _ => ?_
      have : ((w0, j, jc) : Idx M n) ≠ (w, i', l) := by
        intro he
        simp only [Prod.mk.injEq] at he
        exact hc ⟨he.1.symm, he.2.2.symm⟩
      simp [Pi.single_apply, this]
  · simp only [hw, ite_false]
    simp [Pi.single_apply, eq_comm]

lemma map_colMap {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) :
    (matsLaw M n).map (colMap w0 u) = stdPi n := by
  rw [← stdG_idx, ← stdG_fin]
  refine map_linear_orthonormal _ fun j j' => ?_
  simp_rw [coefOf_colMap]
  rw [Fintype.sum_prod_type, Finset.sum_eq_single w0]
  · rw [Fintype.sum_prod_type, Finset.sum_comm]
    rw [Finset.sum_eq_single j]
    · by_cases hj : j = j'
      · subst hj
        simpa [sq] using hu
      · simp [hj, Ne.symm hj]
    · intro b _ hb
      refine Finset.sum_eq_zero fun l _ => ?_
      simp [hb]
    · simp
  · intro b _ hb
    refine Finset.sum_eq_zero fun x _ => ?_
    simp [hb]
  · simp

/-- For a unit vector u, W_w0ᵀ u is a standard Gaussian vector independent of the family with W_w0 replaced by
    (I − u uᵀ) W_w0. -/
theorem col_rest {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) :
    (matsLaw M n).map (fun W => (colMap w0 u W, restMapT w0 u W))
      = (stdPi n).prod ((matsLaw M n).map (restMapT w0 u)) := by
  have hind : IndepFun (colMap w0 u) (restMapT w0 u) (stdG (Idx M n)) := by
    refine indepFun_linear _ _ fun j c => ?_
    simp_rw [coefOf_colMap, coefOf_restMapT]
    obtain ⟨wc, ic, jc⟩ := c
    by_cases hw : wc = w0
    · subst hw
      simp only [ite_true]
      rw [Fintype.sum_prod_type, Finset.sum_eq_single wc]
      · rw [Fintype.sum_prod_type, Finset.sum_comm, Finset.sum_eq_single j]
        · by_cases hj : j = jc
          · subst hj
            simp only [and_self, ite_true, projPerp]
            simp_rw [mul_sub, mul_ite, mul_one, mul_zero, Finset.sum_sub_distrib, Finset.sum_ite_eq,
              Finset.mem_univ, ite_true]
            rw [show ∑ x, u x * (u ic * u x) = (∑ x, u x ^ 2) * u ic by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun x _ => by ring, hu]
            ring
          · simp [hj]
        · intro b _ hb
          refine Finset.sum_eq_zero fun l _ => ?_
          simp [hb]
        · simp
      · intro b _ hb
        refine Finset.sum_eq_zero fun x _ => ?_
        simp [hb]
      · simp
    · refine Finset.sum_eq_zero fun a _ => ?_
      by_cases ha : a = (wc, ic, jc)
      · subst ha
        simp [hw]
      · simp [hw, ha]
  have hm1 : Measurable (colMap (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hm2 : Measurable (restMapT (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rw [← stdG_idx, (indepFun_iff_map_prod_eq_prod_map_map hm1.aemeasurable hm2.aemeasurable).1 hind]
  rw [stdG_idx, map_colMap w0 u hu]

lemma restMapT_zero {M n : ℕ} (w0 : Fin M) (W : Idx M n → ℝ) : restMapT w0 (0 : Fin n → ℝ) W = W := by
  funext c
  obtain ⟨w, i, j⟩ := c
  simp only [restMapT, LinearMap.coe_mk, AddHom.coe_mk, projPerp, Pi.zero_apply, mul_zero, sub_zero]
  split_ifs with h
  · subst h
    simp [ite_mul]
  · rfl

/-- Column splitting of a push-forward through (W_w0ᵀ u, (I − u uᵀ) W_w0): for a unit u the first component can
    be replaced by an independent standard Gaussian; for u = 0 it is not used. -/
theorem map_colSplitT {β : Type*} [MeasurableSpace β] {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ)
    (H : (Fin n → ℝ) × (Idx M n → ℝ) → β) (hH : Measurable H)
    (h : (∑ i, u i ^ 2 = 1) ∨ (u = 0 ∧ ∀ a b, H (a, b) = H (0, b))) :
    (matsLaw M n).map (H ∘ fun W => (colMap w0 u W, restMapT w0 u W))
      = ((stdPi n).prod (matsLaw M n)).map (H ∘ Prod.map id (restMapT w0 u)) := by
  have hcol : Measurable (colMap (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hrest : Measurable (restMapT (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rcases h with hu | ⟨hu0, hHa⟩
  · rw [← Measure.map_map hH (hcol.prodMk hrest), ← Measure.map_map hH (measurable_id.prodMap hrest),
      col_rest w0 u hu, ← Measure.map_prod_map (stdPi n) (matsLaw M n) measurable_id hrest, Measure.map_id]
  · subst hu0
    have hH0 : Measurable fun W => H (0, W) := hH.comp (measurable_const.prodMk measurable_id)
    have e1 : H ∘ (fun W => (colMap w0 (0 : Fin n → ℝ) W, restMapT w0 (0 : Fin n → ℝ) W))
        = fun W => H (0, W) := by
      funext W
      simp only [Function.comp_apply, restMapT_zero]
      exact hHa _ _
    have e2 : H ∘ Prod.map id (restMapT (M := M) w0 (0 : Fin n → ℝ)) = (fun W => H (0, W)) ∘ Prod.snd := by
      funext q
      simp only [Function.comp_apply, Prod.map, restMapT_zero, id]
      exact hHa _ _
    rw [e1, e2, ← Measure.map_map hH0 measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]

end TensorEngine.Programs
