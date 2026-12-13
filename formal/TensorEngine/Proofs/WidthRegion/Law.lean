import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory
open TensorEngine.Programs (stdG stdPi coefOf indepFun_linear map_linear_orthonormal map_prod_congr)

noncomputable section

namespace TensorEngine.WidthRegion

variable {a b : ℕ}

/-- First use of the two-use program: the class-a vector g = A 1 / √b. -/
def firstUse (b : ℕ) (ω : Fin a × Fin b → ℝ) : Fin a → ℝ := fun i => (∑ j, ω (i, j)) / √(b : ℝ)

/-- Second use: the class-b vector y = Aᵀ h(g) / √a. -/
def secondUse (h : ℝ → ℝ) (ω : Fin a × Fin b → ℝ) : Fin b → ℝ :=
  fun j => (∑ i, ω (i, j) * h (firstUse b ω i)) / √(a : ℝ)

/-- D = E_a[g h(g)], the empirical mean coefficient. -/
def meanProd (h : ℝ → ℝ) (g : Fin a → ℝ) : ℝ := (∑ i, g i * h (g i)) / a

/-- V = E_a[h(g)²], the empirical variance. -/
def meanSq (h : ℝ → ℝ) (g : Fin a → ℝ) : ℝ := (∑ i, h (g i) ^ 2) / a

/-- Exact conditional form of y given g: γ D · 1 + √V (z - mean z), z fresh iid. -/
def mixture (h : ℝ → ℝ) (g : Fin a → ℝ) (z : Fin b → ℝ) : Fin b → ℝ :=
  fun j => √((a : ℝ) / b) * meanProd h g + √(meanSq h g) * (z j - (∑ k, z k) / b)

/-- The part of the matrix orthogonal to the constant direction in each row. -/
def rowPerp (b : ℕ) (ω : Fin a × Fin b → ℝ) : Fin a × Fin b → ℝ :=
  fun p => ω p - (∑ k, ω (p.1, k)) / b

private def rowSumMat (a b : ℕ) : Matrix (Fin a) (Fin a × Fin b) ℝ :=
  Matrix.of fun i p => if p.1 = i then 1 / √(b : ℝ) else 0

private def rowPerpMat (a b : ℕ) : Matrix (Fin a × Fin b) (Fin a × Fin b) ℝ :=
  Matrix.of fun q p => (if p = q then 1 else 0) - (if p.1 = q.1 then 1 / (b : ℝ) else 0)

private lemma coefOf_mulVecLin {A ι : Type*} [Fintype A] [DecidableEq A] (M : Matrix ι A ℝ) (i : ι) (x : A) :
    coefOf M.mulVecLin i x = M i x := by
  simp [coefOf, Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite]

private lemma rowSumMat_apply (ω : Fin a × Fin b → ℝ) :
    (rowSumMat a b).mulVecLin ω = firstUse b ω := by
  funext i
  simp only [rowSumMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply,
    firstUse, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single i]
  · simp only [if_true, one_div, div_eq_mul_inv, Finset.sum_mul, mul_comm, ite_mul, one_mul, zero_mul]
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun x _ => mul_comm _ _
  · intro k _ hk
    simp [hk]
  · simp

private lemma rowPerpMat_apply (ω : Fin a × Fin b → ℝ) :
    (rowPerpMat a b).mulVecLin ω = rowPerp b ω := by
  funext q
  simp only [rowPerpMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply, rowPerp,
    sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul]
  rw [Finset.sum_ite_eq' Finset.univ q, if_pos (Finset.mem_univ _)]
  congr 1
  rw [Fintype.sum_prod_type, Finset.sum_eq_single q.1]
  · simp [Finset.sum_div, div_eq_mul_inv, Finset.mul_sum, mul_comm]
  · intro k _ hk
    simp [hk]
  · simp


lemma measurable_firstUse : Measurable (firstUse (a := a) b) := by
  unfold firstUse
  fun_prop

lemma measurable_rowPerp : Measurable (rowPerp (a := a) b) := by
  unfold rowPerp
  fun_prop

lemma measurable_secondUse {h : ℝ → ℝ} (hh : Measurable h) : Measurable (secondUse (a := a) (b := b) h) := by
  have := measurable_firstUse (a := a) (b := b)
  unfold secondUse
  fun_prop

/-- The class-a vector g is standard Gaussian. -/
lemma firstUse_law (hb : 0 < b) : (stdG (Fin a × Fin b)).map (firstUse b) = stdPi a := by
  have hs : (√(b : ℝ)) ^ 2 = b := Real.sq_sqrt (Nat.cast_nonneg b)
  have h := map_linear_orthonormal (rowSumMat a b).mulVecLin fun i j => by
    simp only [coefOf_mulVecLin, rowSumMat, Matrix.of_apply]
    rw [Fintype.sum_prod_type]
    by_cases hij : i = j
    · subst hij
      simp [Finset.sum_ite_eq, ← sq, hs, hb.ne']
    · simp [hij, Finset.sum_ite_eq, ite_mul, mul_ite]
      exact fun h => absurd h.symm hij
  rw [funext rowSumMat_apply] at h
  exact h


private lemma indep_first_perp (hb : 0 < b) :
    IndepFun (firstUse (a := a) b) (rowPerp b) (stdG (Fin a × Fin b)) := by
  have hs : (√(b : ℝ)) ^ 2 = b := Real.sq_sqrt (Nat.cast_nonneg b)
  have h := indepFun_linear (rowSumMat a b).mulVecLin (rowPerpMat a b).mulVecLin fun i q => by
    simp only [coefOf_mulVecLin, rowSumMat, rowPerpMat, Matrix.of_apply]
    rw [Fintype.sum_prod_type, Finset.sum_eq_single i (fun k _ hk => by simp [hk]) (by simp)]
    by_cases hi : i = q.1
    · simp [hi, Prod.ext_iff, Finset.sum_sub_distrib, ← Finset.mul_sum, hb.ne']
    · simp [hi, Prod.ext_iff]
  rw [funext rowSumMat_apply, funext rowPerpMat_apply] at h
  exact h


private def colMat (a b : ℕ) (c : Fin a → ℝ) : Matrix (Fin b) (Fin a × Fin b) ℝ :=
  Matrix.of fun j p => if p.2 = j then c p.1 else 0

private lemma colMat_apply (c : Fin a → ℝ) (ω : Fin a × Fin b → ℝ) :
    (colMat a b c).mulVecLin ω = fun j => ∑ i, c i * ω (i, j) := by
  funext j
  simp only [colMat, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, Matrix.of_apply,
    Fintype.sum_prod_type, ite_mul, zero_mul]
  exact Finset.sum_congr rfl fun i _ => by simp

private lemma perp_sum (c : Fin a → ℝ) (ω : Fin a × Fin b → ℝ) (j : Fin b) :
    ∑ i, c i * rowPerp b ω (i, j) =
      ∑ i, c i * ω (i, j) - (∑ k, ∑ i, c i * ω (i, k)) / b := by
  simp only [rowPerp, mul_sub, Finset.sum_sub_distrib]
  congr 1
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Finset.sum_div, Finset.mul_sum, Finset.sum_div]
  exact Finset.sum_congr rfl fun x _ => by ring


/-- Given g, the fibre of the class-b vector: √(|c|²/a) · (z - mean z) with z iid standard. -/
lemma perp_fiber_law (hb : 0 < b) (ha : 0 < a) (c : Fin a → ℝ) :
    (stdG (Fin a × Fin b)).map (fun ω j => (∑ i, c i * rowPerp b ω (i, j)) / √(a : ℝ)) =
      (stdPi b).map (fun z j => √((∑ i, c i ^ 2) / a) * (z j - (∑ k, z k) / b)) := by
  by_cases hc : ∑ i, c i ^ 2 = 0
  · have hc0 : ∀ i, c i = 0 := fun i => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg (c i))).1 hc i (Finset.mem_univ i)
      exact pow_eq_zero_iff (two_ne_zero) |>.1 this
    have hR : (fun (z : Fin b → ℝ) (j : Fin b) =>
        √((∑ i, c i ^ 2) / a) * (z j - (∑ k, z k) / b)) = fun _ _ => 0 := by
      funext z j
      simp [hc]
    have hLf : (fun (ω : Fin a × Fin b → ℝ) (j : Fin b) =>
        (∑ i, c i * rowPerp b ω (i, j)) / √(a : ℝ)) = fun _ _ => 0 := by
      funext ω j
      simp [hc0]
    rw [hR, hLf, Measure.map_const, Measure.map_const]
    simp
  · have hpos : 0 < ∑ i, c i ^ 2 := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => sq_nonneg (c i)) (Ne.symm hc)
    set s := ∑ i, c i ^ 2 with hs
    have hsq : 0 < √s := Real.sqrt_pos.2 hpos
    have hn : ∑ i, (c i / √s) ^ 2 = 1 := by
      simp_rw [div_pow, Real.sq_sqrt hpos.le, ← Finset.sum_div]
      exact div_self hpos.ne'
    have hL := map_linear_orthonormal (colMat a b fun i => c i / √s).mulVecLin fun j k => by
      simp only [coefOf_mulVecLin, colMat, Matrix.of_apply]
      rw [Fintype.sum_prod_type]
      by_cases hjk : j = k
      · subst hjk
        simp [Finset.sum_ite_eq, ← sq]
        exact hn
      · simp [ite_mul, mul_ite, hjk, Finset.sum_ite_eq]
        exact fun h => absurd h.symm hjk
    have hfun : (fun (ω : Fin a × Fin b → ℝ) (j : Fin b) => (∑ i, c i * rowPerp b ω (i, j)) / √(a : ℝ)) =
        (fun (z : Fin b → ℝ) (j : Fin b) => √(s / a) * (z j - (∑ k, z k) / b)) ∘
          (colMat a b fun i => c i / √s).mulVecLin := by
      funext ω j
      simp only [Function.comp, colMat_apply, perp_sum]
      have hz (j : Fin b) : ∑ i, c i / √s * ω (i, j) = (∑ i, c i * ω (i, j)) / √s := by
        simp [div_mul_eq_mul_div, Finset.sum_div]
      simp_rw [hz]
      rw [← Finset.sum_div, Real.sqrt_div hpos.le]
      field_simp
    have hmeas1 : Measurable (colMat a b fun i => c i / √s).mulVecLin :=
      (LinearMap.continuous_of_finiteDimensional _).measurable
    have hmeas2 : Measurable (fun (z : Fin b → ℝ) (j : Fin b) => √(s / a) * (z j - (∑ k, z k) / b)) := by
      fun_prop
    rw [hfun, ← Measure.map_map hmeas2 hmeas1, hL]
    rfl


/-- y splits into the constant-direction part γ D and the orthogonal part of the matrix. -/
lemma secondUse_eq (ha : 0 < a) (hb : 0 < b) (h : ℝ → ℝ) (ω : Fin a × Fin b → ℝ) (j : Fin b) :
    secondUse h ω j = √((a : ℝ) / b) * meanProd h (firstUse b ω) +
      (∑ i, h (firstUse b ω i) * rowPerp b ω (i, j)) / √(a : ℝ) := by
  have hsb : (0 : ℝ) < √(b : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 hb)
  have hsa : (0 : ℝ) < √(a : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 ha)
  have hrow (i : Fin a) : (∑ k, ω (i, k)) / b = firstUse b ω i / √(b : ℝ) := by
    unfold firstUse
    rw [div_div, Real.mul_self_sqrt (Nat.cast_nonneg b)]
  have hw (i : Fin a) : ω (i, j) = rowPerp b ω (i, j) + firstUse b ω i / √(b : ℝ) := by
    rw [← hrow i]
    simp [rowPerp]
  have hD : ∑ i, firstUse b ω i * h (firstUse b ω i) = a * meanProd h (firstUse b ω) := by
    unfold meanProd
    field_simp
  have hsum : ∑ i, ω (i, j) * h (firstUse b ω i) =
      ∑ i, h (firstUse b ω i) * rowPerp b ω (i, j) +
        (∑ i, firstUse b ω i * h (firstUse b ω i)) / √(b : ℝ) := by
    rw [Finset.sum_div, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hw i]
    ring
  unfold secondUse
  rw [hsum, add_div, add_comm]
  congr 1
  rw [hD, Real.sqrt_div (Nat.cast_nonneg a)]
  have hsa2 : √(a : ℝ) * √(a : ℝ) = a := Real.mul_self_sqrt (Nat.cast_nonneg a)
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg a)]
  ring


/-- The exact two-use law: g is standard, and given g the vector y is γ D(g) 1 + √V(g) (z - mean z), z fresh. -/
theorem two_use_law (ha : 0 < a) (hb : 0 < b) {h : ℝ → ℝ} (hh : Measurable h) :
    (stdG (Fin a × Fin b)).map (fun ω => (firstUse b ω, secondUse h ω)) =
      ((stdPi a).prod (stdPi b)).map (fun p => (p.1, mixture h p.1 p.2)) := by
  let F : (Fin a → ℝ) × (Fin a × Fin b → ℝ) → (Fin a → ℝ) × (Fin b → ℝ) := fun p =>
    (p.1, fun j => √((a : ℝ) / b) * meanProd h p.1 + (∑ i, h (p.1 i) * p.2 (i, j)) / √(a : ℝ))
  have hF : Measurable F := by
    unfold F meanProd
    fun_prop
  have hsplit : (fun ω => (firstUse b ω, secondUse h ω)) =
      F ∘ fun ω => (firstUse b ω, rowPerp b ω) := by
    funext ω
    exact Prod.ext rfl (funext fun j => secondUse_eq ha hb h ω j)
  have hΦ : (stdG (Fin a × Fin b)).map (fun ω => (firstUse b ω, rowPerp b ω)) =
      (stdPi a).prod ((stdG (Fin a × Fin b)).map (rowPerp b)) := by
    rw [← firstUse_law hb]
    exact (indep_first_perp hb).map_prod_eq_prod_map_map measurable_firstUse.aemeasurable
      measurable_rowPerp.aemeasurable
  rw [hsplit, ← Measure.map_map hF (measurable_firstUse.prodMk measurable_rowPerp), hΦ]
  have hF' : Measurable (fun p : (Fin a → ℝ) × (Fin b → ℝ) => (p.1, mixture h p.1 p.2)) := by
    unfold mixture meanProd meanSq
    fun_prop
  refine map_prod_congr (stdPi a) _ _ hF hF' fun g => ?_
  let T : (Fin b → ℝ) → (Fin a → ℝ) × (Fin b → ℝ) := fun x =>
    (g, fun j => √((a : ℝ) / b) * meanProd h g + x j)
  let X : (Fin a × Fin b → ℝ) → Fin b → ℝ := fun ω j => (∑ i, h (g i) * rowPerp b ω (i, j)) / √(a : ℝ)
  let Y : (Fin b → ℝ) → Fin b → ℝ := fun z j => √((∑ i, h (g i) ^ 2) / a) * (z j - (∑ k, z k) / b)
  have hT : Measurable T := by
    unfold T
    fun_prop
  have hXm : Measurable X := by
    unfold X rowPerp
    fun_prop
  have hY : Measurable Y := by
    unfold Y
    fun_prop
  have hfib := perp_fiber_law hb ha fun i => h (g i)
  calc (Measure.map (rowPerp b) (stdG (Fin a × Fin b))).map (fun B => F (g, B))
      = ((stdG (Fin a × Fin b)).map X).map T := by
        have hFg : Measurable fun B => F (g, B) := hF.comp measurable_prodMk_left
        rw [Measure.map_map hT hXm, Measure.map_map hFg measurable_rowPerp]
        rfl
    _ = ((stdPi b).map Y).map T := by rw [hfib]
    _ = (stdPi b).map (fun z => (g, mixture h g z)) := by
        rw [Measure.map_map hT hY]
        rfl

end TensorEngine.WidthRegion
