/- Part (I) for programs with transposes (the class `FwdThenBwd`): exact resampling, the algebra and the
   Gaussian splitting lemmas.

   Invariant: (G-vars, matrices not yet finished) =d (resampled G-vars, reconstructed matrices), where a matrix is
   finished once it has been used transposed (it is never used again) and is then masked out. A forward use is
   the stage-2 rank-one step; a transposed use of the matrix W (reconstructed as e^s q_sᵀ + W'' (I − q_s q_sᵀ)
   if it was used forward at s, else W'') reads Wᵀ x̃^k / √n = q_s ⟨e^s, x̃^k⟩/√n + â_k (I − q_s q_sᵀ) f with
   f = W''ᵀ x̃^k / (√n â_k) ~ N(0, I) independent of everything that is not finished (`map_colSplit`). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Transpose.Defs
import TensorEngine.Proofs.Programs.ResampleLaw

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

/-! ### Gaussian splitting lemmas -/

/-- x ↦ W_w0ᵀ u (column j: Σ_i W(w0, i, j) u_i), as a linear map. -/
def colMap {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) : (Idx M n → ℝ) →ₗ[ℝ] (Fin n → ℝ) where
  toFun W j := ∑ i, W (w0, i, j) * u i
  map_add' W W' := by
    funext j
    simp [add_mul, Finset.sum_add_distrib]
  map_smul' c W := by
    funext j
    simp [Finset.mul_sum, mul_assoc]

/-- x ↦ the family with matrix w0 set to 0, as a linear map. -/
def killMap {M n : ℕ} (w0 : Fin M) : (Idx M n → ℝ) →ₗ[ℝ] (Idx M n → ℝ) where
  toFun W c := if c.1 = w0 then 0 else W c
  map_add' W W' := by
    funext c
    split_ifs <;> simp [*]
  map_smul' c' W := by
    funext c
    split_ifs <;> simp [*]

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

lemma coefOf_killMap {M n : ℕ} (w0 : Fin M) (c a : Idx M n) :
    coefOf (killMap w0) c a = if c.1 = w0 then 0 else (if a = c then 1 else 0) := by
  simp only [coefOf, killMap, LinearMap.coe_mk, AddHom.coe_mk]
  split_ifs with h1 h2 h2 <;> simp_all [Pi.single_apply]

/-- For a unit vector u, W_w0ᵀ u is a standard Gaussian vector independent of the other matrices. -/
theorem col_kill {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ) (hu : ∑ i, u i ^ 2 = 1) :
    (matsLaw M n).map (fun W => (colMap w0 u W, killMap w0 W))
      = (stdPi n).prod ((matsLaw M n).map (killMap w0)) := by
  rw [← stdG_idx, ← stdG_fin]
  have hind : IndepFun (colMap w0 u) (killMap w0) (stdG (Idx M n)) := by
    refine indepFun_linear _ _ fun j c => ?_
    simp_rw [coefOf_colMap, coefOf_killMap]
    by_cases hc : c.1 = w0
    · simp [hc]
    · refine Finset.sum_eq_zero fun a _ => ?_
      by_cases ha : a = c
      · subst ha
        simp [hc]
      · simp [hc, ha]
  have hcol : (stdG (Idx M n)).map (colMap w0 u) = stdG (Fin n) := by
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
  have hm1 : Measurable (colMap (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hm2 : Measurable (killMap (M := M) (n := n) w0) := (LinearMap.continuous_of_finiteDimensional _).measurable
  rw [(indepFun_iff_map_prod_eq_prod_map_map hm1.aemeasurable hm2.aemeasurable).1 hind, hcol]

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

/-- Column splitting: through (W_w0ᵀ u, W with W_w0 ↦ 0), for a unit u the first component can be replaced
    by an independent standard Gaussian; if H ignores it, it is not used. -/
theorem map_colSplit {β : Type*} [MeasurableSpace β] {M n : ℕ} (w0 : Fin M) (u : Fin n → ℝ)
    (H : (Fin n → ℝ) × (Idx M n → ℝ) → β) (hH : Measurable H)
    (h : (∑ i, u i ^ 2 = 1) ∨ (∀ a b, H (a, b) = H (0, b))) :
    (matsLaw M n).map (H ∘ fun W => (colMap w0 u W, killMap w0 W))
      = ((stdPi n).prod (matsLaw M n)).map (H ∘ Prod.map id (killMap w0)) := by
  have hcol : Measurable (colMap (M := M) w0 u) := (LinearMap.continuous_of_finiteDimensional _).measurable
  have hkill : Measurable (killMap (M := M) (n := n) w0) :=
    (LinearMap.continuous_of_finiteDimensional _).measurable
  rcases h with hu | hHa
  · rw [← Measure.map_map hH (hcol.prodMk hkill), ← Measure.map_map hH (measurable_id.prodMap hkill),
      col_kill w0 u hu, ← Measure.map_prod_map (stdPi n) (matsLaw M n) measurable_id hkill, Measure.map_id]
  · have hH0 : Measurable fun W => H (0, killMap w0 W) := hH.comp (measurable_const.prodMk hkill)
    have e1 : H ∘ (fun W => (colMap w0 u W, killMap w0 W)) = fun W => H (0, killMap w0 W) := by
      funext W
      exact hHa _ _
    have e2 : H ∘ Prod.map id (killMap (M := M) (n := n) w0)
        = (fun W => H (0, killMap w0 W)) ∘ Prod.snd := by
      funext q
      exact hHa _ _
    rw [e1, e2, ← Measure.map_map hH0 measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]

/-! ### Masks -/

section Mask

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- Matrix w has been used transposed before instruction t (it is never used again). -/
def finished (t : ℕ) (w : Fin M) : Prop := ∃ s < t, mat s = w ∧ tr s = true

open Classical in
/-- The matrices that are not finished at stage t (finished ones set to 0). -/
def mask {n : ℕ} (t : ℕ) (W : Idx M n → ℝ) : Idx M n → ℝ := fun c => if finished mat tr t c.1 then 0 else W c

lemma finished_succ_of_false {t : ℕ} (ht : tr t = false) (w : Fin M) :
    finished mat tr (t + 1) w ↔ finished mat tr t w := by
  constructor
  · rintro ⟨s, hs, hm, htr⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
    · exact ⟨s, hs', hm, htr⟩
    · rw [ht] at htr
      exact absurd htr (by simp)
  · rintro ⟨s, hs, hm, htr⟩
    exact ⟨s, hs.trans (Nat.lt_succ_self t), hm, htr⟩

lemma finished_succ_of_ne {t : ℕ} (w : Fin M) (hw : w ≠ mat t) :
    finished mat tr (t + 1) w ↔ finished mat tr t w := by
  constructor
  · rintro ⟨s, hs, hm, htr⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
    · exact ⟨s, hs', hm, htr⟩
    · exact absurd hm.symm hw
  · rintro ⟨s, hs, hm, htr⟩
    exact ⟨s, hs.trans (Nat.lt_succ_self t), hm, htr⟩

lemma finished_mono {t : ℕ} {w : Fin M} (h : finished mat tr t w) : finished mat tr (t + 1) w := by
  obtain ⟨s, hs, hm, htr⟩ := h
  exact ⟨s, hs.trans (Nat.lt_succ_self t), hm, htr⟩

lemma not_finished_self {t : ℕ} (hFB : FwdThenBwd mat tr (t + 1)) : ¬ finished mat tr t (mat t) := by
  rintro ⟨s, hs, hm, htr⟩
  have := (hFB s t hs (by omega) hm).1
  rw [this] at htr
  exact absurd htr (by simp)

lemma mask_zero {n : ℕ} (W : Idx M n → ℝ) : mask mat tr 0 W = W := by
  funext c
  simp [mask, finished]

lemma mask_mask {n : ℕ} (t : ℕ) (W : Idx M n → ℝ) : mask mat tr (t + 1) (mask mat tr t W) = mask mat tr (t + 1) W := by
  funext c
  simp only [mask]
  by_cases h1 : finished mat tr (t + 1) c.1
  · simp [h1]
  · have h2 : ¬ finished mat tr t c.1 := fun h => h1 (finished_mono mat tr h)
    simp [h1, h2]

lemma blk_mask {t : ℕ} (hFB : FwdThenBwd mat tr (t + 1)) {n : ℕ} (W : Idx M n → ℝ) :
    blk (mask mat tr t W) (mat t) = blk W (mat t) := by
  funext i j
  simp [blk, mask, not_finished_self mat tr hFB]

lemma mask_succ_false {n : ℕ} {t : ℕ} (ht : tr t = false) (W : Idx M n → ℝ) :
    mask mat tr (t + 1) W = mask mat tr t W := by
  funext c
  have hiff := finished_succ_of_false mat tr ht c.1
  by_cases h : finished mat tr t c.1
  · simp [mask, h, hiff.2 h]
  · have h2 : ¬ finished mat tr (t + 1) c.1 := fun h' => h (hiff.1 h')
    simp only [mask, if_neg h, if_neg h2]

lemma mask_succ_true_kill {n : ℕ} {t : ℕ} (ht : tr t = true) (W : Idx M n → ℝ) :
    mask mat tr (t + 1) (killMap (mat t) W) = mask mat tr (t + 1) W := by
  funext c
  simp only [mask, killMap, LinearMap.coe_mk, AddHom.coe_mk]
  by_cases hc : c.1 = mat t
  · have : finished mat tr (t + 1) c.1 := ⟨t, Nat.lt_succ_self t, hc.symm, ht⟩
    simp [this]
  · simp [hc]

lemma measurable_mask {n : ℕ} (t : ℕ) : Measurable (mask mat tr (n := n) t) := by
  rw [measurable_pi_iff]
  intro c
  simp only [mask]
  split_ifs
  · exact measurable_const
  · exact measurable_pi_apply c

end Mask

end TensorEngine.Programs
