/- General NETSOR⊤: one use of a matrix, seen on its unrevealed part U = Π_Y W Π_X. The answer is U q_k
   (forward) or Uᵀ q_k (transposed) (`ansStep_eq_ansU`), and afterwards the unrevealed part is U (I − q qᵀ) or
   (I − q qᵀ) U (`Umat_snoc`), which as a function of W is the unrevealed part of W (I − q qᵀ) or (I − q qᵀ) W
   (`Ustep_Umat_fwd`, `Ustep_Umat_bwd`). -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Answers
import TensorEngine.Proofs.Programs.General.Split

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-- The answer of instruction k read from the unrevealed part U. -/
def ansU {k : ℕ} (G : Fin n → Fin k → ℝ) (U : Idx M n → ℝ) : Fin n → ℝ :=
  if tr k then fun j => ∑ i, U (mat k, i, j) * qd (cls mat tr) σ φ G k i
  else fun i => ∑ j, U (mat k, i, j) * qd (cls mat tr) σ φ G k j

/-- The unrevealed part after instruction k: U (I − q qᵀ) (forward) or (I − q qᵀ) U (transposed) on its matrix. -/
def Ustep {k : ℕ} (G : Fin n → Fin k → ℝ) (U : Idx M n → ℝ) : Idx M n → ℝ := fun c =>
  if c.1 = mat k then
    (if tr k then U c - qd (cls mat tr) σ φ G k c.2.1 * ∑ l, qd (cls mat tr) σ φ G k l * U (mat k, l, c.2.2)
      else U c - (∑ l, U (mat k, c.2.1, l) * qd (cls mat tr) σ φ G k l) * qd (cls mat tr) σ φ G k c.2.2)
  else U c

section Fixed

variable {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ)

local notation "q" => qd (cls mat tr) σ φ G k
local notation "PX" w => piPerp (cls mat tr) σ φ G (fClass w)
local notation "PY" w => piPerp (cls mat tr) σ φ G (bClass w)

lemma Umat_apply (w : Fin M) (i j : Fin n) :
    Umat mat tr σ φ G W (w, i, j) = ∑ l, ∑ m, (PY w) i l * W (w, l, m) * (PX w) m j := rfl

/-- U q = Π_Y W q for a forward use. -/
lemma Umat_mul_q_fwd (hk : tr k = false) (i : Fin n) :
    ∑ j, Umat mat tr σ φ G W (mat k, i, j) * q j = ∑ l, (PY (mat k)) i l * ∑ m, W (mat k, l, m) * q m := by
  have hself := piPerp_qd_self mat tr σ φ G
  rw [cls_fwd mat tr hk] at hself
  simp_rw [Umat_apply, sum_mul]
  rw [sum_comm]
  refine sum_congr rfl fun l _ => ?_
  rw [sum_comm, mul_sum]
  refine sum_congr rfl fun m _ => ?_
  rw [← hself m, mul_sum, mul_sum]
  exact sum_congr rfl fun j _ => by ring

/-- qᵀ U = (Wᵀ q)ᵀ Π_X for a transposed use. -/
lemma Umat_mul_q_bwd (hk : tr k = true) (j : Fin n) :
    ∑ i, Umat mat tr σ φ G W (mat k, i, j) * q i = ∑ m, (∑ l, W (mat k, l, m) * q l) * (PX (mat k)) m j := by
  have hself : ∀ l, ∑ i, q i * (PY (mat k)) i l = q l := by
    intro l
    have := qd_piPerp (cls mat tr) σ φ G l
    rwa [cls_bwd mat tr hk] at this
  simp_rw [Umat_apply, sum_mul]
  calc ∑ i, ∑ l, ∑ m, (PY (mat k)) i l * W (mat k, l, m) * (PX (mat k)) m j * q i
      = ∑ l, ∑ i, ∑ m, (PY (mat k)) i l * W (mat k, l, m) * (PX (mat k)) m j * q i := sum_comm
    _ = ∑ l, ∑ m, ∑ i, (PY (mat k)) i l * W (mat k, l, m) * (PX (mat k)) m j * q i :=
        sum_congr rfl fun l _ => sum_comm
    _ = ∑ m, ∑ l, ∑ i, (PY (mat k)) i l * W (mat k, l, m) * (PX (mat k)) m j * q i := sum_comm
    _ = ∑ m, ∑ l, W (mat k, l, m) * q l * (PX (mat k)) m j := by
        refine sum_congr rfl fun m _ => sum_congr rfl fun l _ => ?_
        rw [← hself l, mul_sum, sum_mul]
        exact sum_congr rfl fun i _ => by ring

lemma ansStep_eq_ansU : ansStep mat tr σ φ G W = ansU mat tr σ φ G (Umat mat tr σ φ G W) := by
  funext x
  unfold ansStep ansU
  cases hk : tr k
  · simp only [hk, Bool.false_eq_true, if_false]
    rw [Umat_mul_q_fwd mat tr σ φ G W hk, oppClass, hk, projOut_eq_piPerp]
    rfl
  · simp only [hk, if_true]
    rw [Umat_mul_q_bwd mat tr σ φ G W hk, oppClass, hk, projOut_eq_piPerp]
    simp only [if_true]
    exact sum_congr rfl fun m _ => by rw [piPerp_symm, mul_comm]

/-- The unrevealed part after one more use. -/
lemma Umat_snoc (z : Fin n → ℝ) :
    Umat mat tr σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) W
      = Ustep mat tr σ φ G (Umat mat tr σ φ G W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  rw [Umat_apply]
  simp only [piPerp_snoc (cls mat tr) σ φ G z]
  by_cases hw : w = mat k
  · subst hw
    cases hk : tr k
    · simp only [Ustep, if_true, hk, Bool.false_eq_true, if_false, cls_fwd mat tr hk,
        if_neg (fClass_ne_bClass (mat k) (mat k)), sub_zero]
      rw [Umat_mul_q_fwd mat tr σ φ G W hk, Umat_apply]
      simp only [mul_sub, sum_sub_distrib]
      congr 1
      rw [sum_mul]
      refine sum_congr rfl fun l _ => ?_
      rw [mul_sum, sum_mul]
      exact sum_congr rfl fun m _ => by ring
    · simp only [Ustep, if_true, hk, cls_bwd mat tr hk, if_neg (Ne.symm (fClass_ne_bClass (mat k) (mat k))),
        sub_zero]
      have hb := Umat_mul_q_bwd mat tr σ φ G W hk j
      have hb' : ∑ l, q l * Umat mat tr σ φ G W (mat k, l, j)
          = ∑ m, (∑ l, W (mat k, l, m) * q l) * (PX (mat k)) m j := by
        rw [← hb]
        exact sum_congr rfl fun l _ => mul_comm _ _
      rw [hb', Umat_apply]
      simp only [sub_mul, sum_sub_distrib]
      congr 1
      rw [sum_comm, mul_sum]
      refine sum_congr rfl fun m _ => ?_
      rw [sum_mul, mul_sum]
      exact sum_congr rfl fun l _ => by ring
  · have h1 : cls mat tr k ≠ fClass w := by
      intro h
      cases hk : tr k
      · rw [cls_fwd mat tr hk] at h
        exact hw (fClass_inj h).symm
      · rw [cls_bwd mat tr hk] at h
        exact fClass_ne_bClass _ _ h.symm
    have h2 : cls mat tr k ≠ bClass w := by
      intro h
      cases hk : tr k
      · rw [cls_fwd mat tr hk] at h
        exact fClass_ne_bClass _ _ h
      · rw [cls_bwd mat tr hk] at h
        exact hw (bClass_inj h).symm
    simp only [h1, h2, if_false, sub_zero, Ustep, hw]
    rfl

lemma restMap_apply_self (w0 : Fin M) (v : Fin n → ℝ) (W' : Idx M n → ℝ) (l m : Fin n) :
    restMap w0 v W' (w0, l, m) = W' (w0, l, m) - (∑ p, W' (w0, l, p) * v p) * v m := by
  simp only [restMap, LinearMap.coe_mk, AddHom.coe_mk, if_true, projPerp, mul_sub, mul_ite, mul_one, mul_zero,
    sum_sub_distrib, sum_ite_eq', mem_univ, sum_mul]
  congr 1
  exact sum_congr rfl fun p _ => by ring

lemma restMapT_apply_self (w0 : Fin M) (v : Fin n → ℝ) (W' : Idx M n → ℝ) (l m : Fin n) :
    restMapT w0 v W' (w0, l, m) = W' (w0, l, m) - v l * ∑ p, W' (w0, p, m) * v p := by
  simp only [restMapT, LinearMap.coe_mk, AddHom.coe_mk, if_true, projPerp, sub_mul, ite_mul, one_mul, zero_mul,
    sum_sub_distrib, sum_ite_eq, mem_univ, mul_sum]
  congr 1
  exact sum_congr rfl fun p _ => by ring

/-- After a forward use, the unrevealed part is that of W (I − q qᵀ) (on the used matrix). -/
lemma Ustep_Umat_fwd (hk : tr k = false) :
    Ustep mat tr σ φ G (Umat mat tr σ φ G W) = Umat mat tr σ φ G (restMap (mat k) q W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · subst hw
    have hself : ∀ m, ∑ l, q l * (PX (mat k)) l m = q m := by
      intro m
      have := qd_piPerp (cls mat tr) σ φ G m
      rwa [cls_fwd mat tr hk] at this
    simp only [Ustep, if_true, hk, Bool.false_eq_true, if_false]
    rw [Umat_mul_q_fwd mat tr σ φ G W hk, Umat_apply, Umat_apply]
    simp only [restMap_apply_self, mul_sub, sub_mul, sum_sub_distrib]
    congr 1
    rw [sum_mul]
    refine sum_congr rfl fun l _ => ?_
    rw [← hself j, mul_sum, mul_sum]
    exact sum_congr rfl fun m _ => by simp only [sum_mul, mul_sum]; exact sum_congr rfl fun _ _ => by ring
  · simp only [Ustep, hw, if_false, Umat_apply]
    refine sum_congr rfl fun l _ => sum_congr rfl fun m _ => ?_
    simp [restMap, hw]

/-- After a transposed use, the unrevealed part is that of (I − q qᵀ) W (on the used matrix). -/
lemma Ustep_Umat_bwd (hk : tr k = true) :
    Ustep mat tr σ φ G (Umat mat tr σ φ G W) = Umat mat tr σ φ G (restMapT (mat k) q W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · subst hw
    have hself' : ∀ l, ∑ p, (PY (mat k)) l p * q p = q l := by
      intro l
      have := qd_piPerp (cls mat tr) σ φ G l
      rw [cls_bwd mat tr hk] at this
      rw [← this]
      exact sum_congr rfl fun p _ => by rw [piPerp_symm, mul_comm]
    simp only [Ustep, if_true, hk]
    have hb := Umat_mul_q_bwd mat tr σ φ G W hk j
    have hb' : ∑ l, q l * Umat mat tr σ φ G W (mat k, l, j)
        = ∑ m, (∑ l, W (mat k, l, m) * q l) * (PX (mat k)) m j := by
      rw [← hb]
      exact sum_congr rfl fun l _ => mul_comm _ _
    rw [hb', Umat_apply, Umat_apply]
    simp only [restMapT_apply_self, mul_sub, sub_mul, sum_sub_distrib]
    congr 1
    rw [sum_comm, mul_sum]
    refine sum_congr rfl fun m _ => ?_
    rw [← hself' i, sum_mul, sum_mul]
    exact sum_congr rfl fun l _ => by simp only [sum_mul, mul_sum]; exact sum_congr rfl fun _ _ => by ring
  · simp only [Ustep, hw, if_false, Umat_apply]
    refine sum_congr rfl fun l _ => sum_congr rfl fun m _ => ?_
    simp [restMapT, hw]

end Fixed

end TensorEngine.Programs
