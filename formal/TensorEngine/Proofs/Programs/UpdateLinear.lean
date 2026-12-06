/- Time-dependent linear filters of the coherent gradient history. -/
import TensorEngine.Proofs.Programs.UpdateMap
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Topology.Algebra.Ring.Basic

noncomputable section

namespace TensorEngine.Programs

/-- Scalar retention and history coefficients, shared by entry and matrix updates. -/
structure HistoryLinear where
  c : ℕ → ℝ
  k : (t : ℕ) → Fin (t + 1) → ℝ

def HistoryLinear.entry (L : HistoryLinear) : EntMap :=
  fun t w g => L.c t * w + ∑ s, L.k t s * g s

def HistoryLinear.matrix (L : HistoryLinear) : MatMap :=
  fun n t W G i j => L.c t * W i j + (∑ s, L.k t s * G s i j) / Real.sqrt n

/-- The diagonal, moment-independent subfamily of the matrix span form. -/
def HistoryLinear.spanForm (L : HistoryLinear) (t : ℕ) : L.matrix.SpanForm 1 t where
  c := L.c t
  K p q _ := if p = q then L.k t p.1 else 0
  eq n W d h := by
    funext i j
    simp [matrix, outerHist, ite_mul, ← mul_assoc, Fintype.sum_prod_type]

/-- Retention after composing the first t steps. -/
def HistoryLinear.retention (L : HistoryLinear) : ℕ → ℝ
  | 0 => 1
  | t + 1 => L.c t * L.retention t

/-- The coefficient of each past gradient after composing the first t steps. -/
def HistoryLinear.weight (L : HistoryLinear) : (t : ℕ) → Fin t → ℝ
  | 0 => Fin.elim0
  | t + 1 => fun s => L.k t s + Fin.lastCases 0 (fun r => L.c t * L.weight t r) s

@[simp] theorem HistoryLinear.weight_castSucc (L : HistoryLinear) (t : ℕ) (s : Fin t) :
    L.weight (t + 1) s.castSucc = L.k t s.castSucc + L.c t * L.weight t s := by
  simp [weight]

@[simp] theorem HistoryLinear.weight_last (L : HistoryLinear) (t : ℕ) :
    L.weight (t + 1) (Fin.last t) = L.k t (Fin.last t) := by
  simp [weight]

theorem HistoryLinear.entry_composed (L : HistoryLinear) (t : ℕ) (w : ℝ)
    (g : Fin (t + 1) → ℝ) :
    L.entry t (L.retention t * w + ∑ s : Fin t, L.weight t s * g s.castSucc) g =
      L.retention (t + 1) * w + ∑ s, L.weight (t + 1) s * g s := by
  rw [entry, retention]
  simp only [Fin.sum_univ_castSucc, weight_castSucc, weight_last, add_mul, Finset.sum_add_distrib,
    mul_assoc]
  rw [mul_add, Finset.mul_sum]
  ring

theorem HistoryLinear.matrix_composed (L : HistoryLinear) (t : ℕ) {n : ℕ}
    (A : Fin n → Fin n → ℝ) (g : Fin (t + 1) → Fin n → Fin n → ℝ) (i j : Fin n) :
    L.matrix n t (fun i j => L.retention t * A i j +
      (∑ s : Fin t, L.weight t s * g s.castSucc i j) / Real.sqrt n) g i j =
      L.retention (t + 1) * A i j + (∑ s : Fin (t + 1), L.weight (t + 1) s * g s i j) / Real.sqrt n := by
  simpa only [entry, matrix, div_eq_mul_inv, mul_assoc, Finset.sum_mul] using
    L.entry_composed t (A i j) (fun s => g s i j / Real.sqrt n)

/-- The step coefficients are continuous as functions of the external parameter. -/
structure HistoryLinear.ContinuousAt {P : Type*} [TopologicalSpace P]
    (F : P → HistoryLinear) (p : P) : Prop where
  c : ∀ t, _root_.ContinuousAt (fun x => (F x).c t) p
  k : ∀ t s, _root_.ContinuousAt (fun x => (F x).k t s) p

theorem HistoryLinear.ContinuousAt.retention {P : Type*} [TopologicalSpace P]
    {F : P → HistoryLinear} {p : P} (h : HistoryLinear.ContinuousAt F p) :
    ∀ t, _root_.ContinuousAt (fun x => (F x).retention t) p
  | 0 => continuousAt_const
  | t + 1 => (h.c t).mul (h.retention t)

theorem HistoryLinear.ContinuousAt.weight {P : Type*} [TopologicalSpace P]
    {F : P → HistoryLinear} {p : P} (h : HistoryLinear.ContinuousAt F p) :
    ∀ t s, _root_.ContinuousAt (fun x => (F x).weight t s) p
  | 0, s => Fin.elim0 s
  | t + 1, s => Fin.lastCases (by simpa only [weight_last] using h.k t (Fin.last t))
      (fun r => by
        simp only [weight_castSucc]
        exact (h.k t r.castSucc).add ((h.c t).mul (h.weight t r))) s

theorem HistoryLinear.continuousAt_const {P : Type*} [TopologicalSpace P]
    (L : HistoryLinear) (p : P) : HistoryLinear.ContinuousAt (fun _ => L) p :=
  ⟨fun _ => _root_.continuousAt_const, fun _ _ => _root_.continuousAt_const⟩

def heavyBallLinear (η β wd : ℝ) : HistoryLinear where
  c _ := 1 - η * wd
  k t s := -η * β ^ (t - (s : ℕ))

@[simp] theorem heavyBallLinear_entry (η β wd : ℝ) :
    (heavyBallLinear η β wd).entry = heavyBallEnt η β wd := by
  funext t w g
  simp only [heavyBallLinear, HistoryLinear.entry, heavyBallEnt, mul_assoc, ← Finset.mul_sum]
  ring

@[simp] theorem heavyBallLinear_matrix (η β wd : ℝ) :
    (heavyBallLinear η β wd).matrix = heavyBallMat η β wd := by
  funext n t W G i j
  simp only [heavyBallLinear, HistoryLinear.matrix, heavyBallMat, mul_assoc, ← Finset.mul_sum]
  ring

def sgdLinear (η : ℝ) : HistoryLinear where
  c _ := 1
  k t s := if s = Fin.last t then -η else 0

@[simp] theorem sgdLinear_entry (η : ℝ) : (sgdLinear η).entry = sgdEnt η := by
  funext t w g
  simp [HistoryLinear.entry, sgdLinear, sgdEnt, ite_mul, sub_eq_add_neg]

@[simp] theorem sgdLinear_matrix (η : ℝ) : (sgdLinear η).matrix = sgdMat η := by
  funext n t W G i j
  simp [HistoryLinear.matrix, sgdLinear, sgdMat, ite_mul, sub_eq_add_neg, div_mul_eq_mul_div, neg_div]

@[simp] theorem sgdLinear_retention (η : ℝ) (t : ℕ) : (sgdLinear η).retention t = 1 := by
  induction t with
  | zero => rfl
  | succ t ih => rw [HistoryLinear.retention, ih]; simp [sgdLinear]

@[simp] theorem sgdLinear_weight (η : ℝ) (t : ℕ) (s : Fin t) :
    (sgdLinear η).weight t s = -η := by
  induction t with
  | zero => exact Fin.elim0 s
  | succ t ih =>
    refine Fin.lastCases ?_ (fun r => ?_) s
    · simp [sgdLinear]
    · rw [HistoryLinear.weight_castSucc, ih]; simp [sgdLinear, Fin.castSucc_ne_last]

theorem sgdLinear_continuousAt (η : ℝ) : HistoryLinear.ContinuousAt sgdLinear η := by
  refine ⟨fun _ => continuousAt_const, fun t s => ?_⟩
  by_cases h : s = Fin.last t
  · simpa only [sgdLinear, if_pos h] using (continuous_neg.continuousAt (x := η))
  · simp only [sgdLinear, if_neg h]
    exact continuousAt_const

theorem heavyBallLinear_continuousAt (β wd η : ℝ) :
    HistoryLinear.ContinuousAt (fun r => heavyBallLinear r β wd) η :=
  ⟨fun _ => (continuous_const.sub (continuous_id.mul continuous_const)).continuousAt,
    fun _ _ => (continuous_neg.mul continuous_const).continuousAt⟩

end TensorEngine.Programs
