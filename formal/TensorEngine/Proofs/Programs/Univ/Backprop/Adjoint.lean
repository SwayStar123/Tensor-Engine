/- The adjoint identity of Golikov–Yang K.2 for the program average `c = (1/n) Σ_i ψ(g^K_i)`: the scaled partial
   `dir κ c` in the matrix entry κ is `n⁻¹ Σ_s σ_s ū^s x^s` over the uses of κ's matrix (`dir_avg`). It follows from
   the tangent recursion of the program (`dir_gvars`) and the finite algebra of the backprogram (`adjoint_algebra`),
   whose inputs are the identities of `Backprop/Defs.lean`. -/
import TensorEngine.Proofs.Programs.Univ.Apriori.Deriv
import TensorEngine.Proofs.Programs.Univ.Backprop.Defs

open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.Univ

/-- Finite algebra of the adjoint: if `D` solves the tangent recursion (`b` forcing, `p` the chain-rule
    weights, `w` the matrix entries) and `v`, `u` the backward one, then `Σ q D = Σ u b`. -/
theorem adjoint_algebra {ι : Type*} [Fintype ι] {K : ℕ} (u D b v q : Fin K → ι → ℝ)
    (p : Fin K → Fin K → ι → ℝ) (w : Fin K → ι → ι → ℝ)
    (hD : ∀ s i, D s i = b s i + ∑ j, w s i j * ∑ r, p s r j * D r j)
    (hv : ∀ s j, v s j = ∑ i, w s i j * u s i) (hu : ∀ r j, u r j = q r j + ∑ s, p s r j * v s j) :
    ∑ r, ∑ j, q r j * D r j = ∑ s, ∑ i, u s i * b s i := by
  have h1 : ∀ s, ∑ i, u s i * D s i = ∑ i, u s i * b s i + ∑ j, v s j * ∑ r, p s r j * D r j := fun s => by
    have : ∀ i, u s i * D s i = u s i * b s i + ∑ j, (u s i * w s i j) * ∑ r, p s r j * D r j := fun i => by
      rw [hD s i, mul_add, Finset.mul_sum]
      exact congrArg _ (Finset.sum_congr rfl fun j _ => by ring)
    simp_rw [this, Finset.sum_add_distrib]
    refine congrArg _ ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hv s j, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  have h2 : ∑ s, ∑ j, v s j * ∑ r, p s r j * D r j = ∑ r, ∑ j, D r j * (u r j - q r j) := by
    have : ∀ r j, D r j * (u r j - q r j) = ∑ s, D r j * (p s r j * v s j) := fun r j => by
      rw [hu r j, add_sub_cancel_left, Finset.mul_sum]
    simp_rw [this, Finset.mul_sum]
    calc ∑ s, ∑ j, ∑ r, v s j * (p s r j * D r j) = ∑ s, ∑ r, ∑ j, v s j * (p s r j * D r j) :=
          Finset.sum_congr rfl fun s _ => Finset.sum_comm
      _ = ∑ r, ∑ s, ∑ j, v s j * (p s r j * D r j) := Finset.sum_comm
      _ = ∑ r, ∑ j, ∑ s, v s j * (p s r j * D r j) :=
          Finset.sum_congr rfl fun r _ => Finset.sum_comm
      _ = _ := Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun j _ =>
          Finset.sum_congr rfl fun s _ => by ring
  have h3 : ∑ s, ∑ i, u s i * D s i = ∑ r, ∑ j, D r j * u r j :=
    Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun i _ => mul_comm _ _
  have h4 : ∑ r, ∑ j, D r j * (u r j - q r j) = ∑ r, ∑ j, D r j * u r j - ∑ r, ∑ j, q r j * D r j := by
    simp_rw [mul_sub, Finset.sum_sub_distrib, mul_comm (D _ _)]
  simp_rw [h1, Finset.sum_add_distrib, h2] at h3
  linarith

variable {M K n : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {ψ : (Fin K → ℝ) → ℝ}

theorem gvarsT_coord (s : Fin K) (W : Idx M n → ℝ) (i : Fin n) :
    gvarsT mat tr σ φ n K W i s
      = σ s / Real.sqrt n * ∑ j, W (entryT mat tr s i j) * φ s (gvarsT mat tr σ φ n s W j) := by
  have h := gvarsT_castLE (mat := mat) (tr := tr) (σ := σ) (φ := φ) (Nat.succ_le_of_lt s.2) W i (Fin.last s)
  rw [gvarsT_last] at h
  exact (congrArg _ (Fin.ext rfl : s = Fin.castLE (Nat.succ_le_of_lt s.2) (Fin.last s))).trans h

/-- F3: the tangent recursion of the program. -/
theorem dir_gvars (hφ : ∀ k, ContDiff ℝ ∞ (φ k)) (κ : Idx M n) (s : Fin K) (i : Fin n) :
    dir κ (fun W => gvarsT mat tr σ φ n K W i s) = fun W =>
      σ s * ∑ j, (if κ = entryT mat tr s i j then φ s (gvarsT mat tr σ φ n s W j) else 0)
      + σ s / Real.sqrt n * ∑ j, W (entryT mat tr s i j) * ∑ r : Fin K,
        if h : r.val < s.val then pdv (φ s) ⟨r, h⟩ (gvarsT mat tr σ φ n s W j)
          * dir κ (fun W => gvarsT mat tr σ φ n K W j r) W else 0 := by
  have hu : ∀ j (a : Fin s), ContDiff ℝ ∞ fun W : Idx M n → ℝ => gvarsT mat tr σ φ n s W j a :=
    fun j a => contDiff_gvarsT hφ s j a
  have hX : ∀ j, ContDiff ℝ ∞ fun W : Idx M n → ℝ => φ s (gvarsT mat tr σ φ n s W j) :=
    fun j => (hφ s).comp (contDiff_pi.2 (hu j))
  have hT : ∀ j, ContDiff ℝ ∞ fun W : Idx M n → ℝ =>
      W (entryT mat tr s i j) * φ s (gvarsT mat tr σ φ n s W j) :=
    fun j => (contDiff_apply ℝ ℝ _).mul (hX j)
  have hdX : ∀ j W, dir κ (fun W => φ s (gvarsT mat tr σ φ n s W j)) W = ∑ r : Fin K,
      if h : r.val < s.val then pdv (φ s) ⟨r, h⟩ (gvarsT mat tr σ φ n s W j)
        * dir κ (fun W => gvarsT mat tr σ φ n K W j r) W else 0 := fun j W => by
    have h1 := congrFun (dir_comp (hφ s) (hu j) κ) W
    refine h1.trans ?_
    refine Fintype.sum_of_injective (Fin.castLE s.2.le) (Fin.castLE_injective _) _ _
      (fun r hr => ?_) fun a => ?_
    · have : ¬ r.val < s.val := fun h => hr ⟨⟨r, h⟩, Fin.ext rfl⟩
      simp [this]
    · simp only [Fin.val_castLE, a.2, dite_true]
      congr 2
      funext W
      exact (gvarsT_castLE _ W j a).symm
  have hj : ∀ j W, dir κ (fun W => W (entryT mat tr s i j) * φ s (gvarsT mat tr σ φ n s W j)) W
      = (if κ = entryT mat tr s i j then Real.sqrt n * φ s (gvarsT mat tr σ φ n s W j) else 0)
        + W (entryT mat tr s i j) * dir κ (fun W => φ s (gvarsT mat tr σ φ n s W j)) W := fun j W => by
    rw [congrFun (dir_mul (contDiff_apply ℝ ℝ _) (hX j) κ) W, dir_coord]
    by_cases h : κ = entryT mat tr s i j <;> simp [h]
  rw [show (fun W => gvarsT mat tr σ φ n K W i s) = fun W => σ s / Real.sqrt n
      * ∑ j, W (entryT mat tr s i j) * φ s (gvarsT mat tr σ φ n s W j) from funext (gvarsT_coord s · i),
    dir_const_mul _ (ContDiff.sum fun j _ => hT j), dir_sum _ (fun j _ => hT j) κ]
  have hs : Real.sqrt n ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
  funext W
  simp only [hj, hdX, Finset.sum_add_distrib, mul_add, Finset.mul_sum]
  refine congrArg (· + _) (Finset.sum_congr rfl fun j _ => ?_)
  by_cases h : κ = entryT mat tr s i j
  · simp only [h, ↓reduceIte]
    field_simp
  · simp [h]

/-- Only the entry κ itself contributes to the forcing term. -/
theorem sum_use {n : ℕ} (m : Fin M) (t : Bool) (c : ℝ) (U X : Fin n → ℝ) (κ : Idx M n) :
    ∑ i, U i * (c * ∑ j, if κ = (if t then (m, j, i) else (m, i, j)) then X j else 0)
      = if m = κ.1 then c * (if t then U κ.2.2 * X κ.2.1 else U κ.2.1 * X κ.2.2) else 0 := by
  obtain ⟨a, b, d⟩ := κ
  by_cases ha : m = a
  · subst ha
    cases t <;> simp [Prod.ext_iff, ite_and, mul_ite, Finset.sum_ite_eq, mul_left_comm]
  · cases t <;> simp [Prod.ext_iff, ha, Ne.symm ha]

theorem dir_avg (_hn : 1 ≤ n) (hφ : ∀ k, ContDiff ℝ ∞ (φ k)) (hψ : ContDiff ℝ ∞ ψ) (κ : Idx M n) :
    dir κ (fun W => (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n) = fun W => (n : ℝ)⁻¹ * ∑ s : Fin K,
      if mat s = κ.1 then σ s * (if tr s then uBar K mat tr σ φ ψ n s W κ.2.2
          * φ s (gvarsT mat tr σ φ n s W κ.2.1)
        else uBar K mat tr σ φ ψ n s W κ.2.1 * φ s (gvarsT mat tr σ φ n s W κ.2.2)) else 0 := by
  have hu : ∀ i (a : Fin K), ContDiff ℝ ∞ fun W : Idx M n → ℝ => gvarsT mat tr σ φ n K W i a :=
    fun i a => contDiff_gvarsT hφ K i a
  have hc : (fun W : Idx M n → ℝ => (∑ i, ψ (gvarsT mat tr σ φ n K W i)) / n)
      = fun W => (n : ℝ)⁻¹ * ∑ i, ψ (gvarsT mat tr σ φ n K W i) := funext fun W => by
    rw [div_eq_inv_mul]
  have hψi : ∀ i, ContDiff ℝ ∞ fun W : Idx M n → ℝ => ψ (gvarsT mat tr σ φ n K W i) :=
    fun i => hψ.comp (contDiff_pi.2 (hu i))
  rw [hc, dir_const_mul _ (ContDiff.sum fun i _ => hψi i), dir_sum _ (fun i _ => hψi i) κ]
  funext W
  refine congrArg _ ?_
  have key := adjoint_algebra (K := K) (ι := Fin n) (fun s i => uBar K mat tr σ φ ψ n s W i)
    (fun s i => dir κ (fun W => gvarsT mat tr σ φ n K W i s) W)
    (fun s i => σ s * ∑ j, if κ = entryT mat tr s i j then φ s (gvarsT mat tr σ φ n s W j) else 0)
    (fun s i => vB K mat tr σ φ ψ n s W i) (fun r j => pdv ψ r (gvarsT mat tr σ φ n K W j))
    (fun s r j => if h : r.val < s.val then pdv (φ s) ⟨r, h⟩ (gvarsT mat tr σ φ n s W j) else 0)
    (fun s i j => σ s / Real.sqrt n * W (entryT mat tr s i j)) (fun s i => ?_) (fun s j => ?_) fun r j => ?_
  · rw [Finset.sum_comm] at key
    have e : ∀ i, dir κ (fun W => ψ (gvarsT mat tr σ φ n K W i)) W
        = ∑ a, pdv ψ a (gvarsT mat tr σ φ n K W i) * dir κ (fun W => gvarsT mat tr σ φ n K W i a) W :=
      fun i => congrFun (dir_comp hψ (hu i) κ) W
    show ∑ i, dir κ (fun W => ψ (gvarsT mat tr σ φ n K W i)) W = _
    simp only [e]
    rw [key]
    exact Finset.sum_congr rfl fun s _ =>
      sum_use (mat s) (tr s) (σ s) (fun i => uBar K mat tr σ φ ψ n s W i)
        (fun j => φ s (gvarsT mat tr σ φ n s W j)) κ
  · rw [congrFun (dir_gvars hφ κ s i) W]
    refine congrArg _ ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [mul_assoc]
    refine congrArg _ (congrArg _ (Finset.sum_congr rfl fun r _ => ?_))
    by_cases h : r.val < s.val <;> simp [h]
  · rw [vB_eq, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · rw [uBar_eq r W j]
    refine congrArg _ (Finset.sum_congr rfl fun s _ => ?_)
    by_cases h : r.val < s.val <;> simp [h]

end TensorEngine.Programs.Univ
