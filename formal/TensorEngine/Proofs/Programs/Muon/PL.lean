/- The Muon program is jointly pseudo-Lipschitz (`JointPL` of its inputs and moments) when act, act', ℓ' and the
   normalisation map nz are Lipschitz: the core R_w is a polynomial (`nsCore`, iterated) in the moments and
   nz(τ) C, τ = tr(Cᵀ P̂ C Q̂) a polynomial in the moments. The executed nz(τ) = 1/(√τ + ε0) is NOT Lipschitz in τ
   near 0 (√ is not); a clipped nz, e.g. τ ↦ 1/(√(max τ κ) + ε0) with κ > 0, ε0 ≥ 0, is (`lip_nzClip`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Muon.Rows

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

/-- Every entry of a matrix-valued function is pseudo-Lipschitz. -/
def PlxM {m K : ℕ} (F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ) : Prop := ∀ i j, Plx fun v => F v i j

section PlxM

variable {m K : ℕ}

lemma PlxM.const (C : Matrix (Fin K) (Fin K) ℝ) : PlxM (m := m) fun _ => C := fun _ _ => plx_const _

lemma PlxM.add {F G : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) (hG : PlxM G) :
    PlxM fun v => F v + G v := fun i j => by
  simp only [Matrix.add_apply]
  exact (hF i j).add (hG i j)

lemma PlxM.mul {F G : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) (hG : PlxM G) :
    PlxM fun v => F v * G v := fun i j => by
  simp only [Matrix.mul_apply]
  exact plx_sum _ fun l => (hF i l).mul (hG l j)

lemma PlxM.transpose {F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) : PlxM fun v => (F v)ᵀ :=
  fun i j => by
    simp only [Matrix.transpose_apply]
    exact hF j i

lemma PlxM.smul {s : (Fin m → ℝ) → ℝ} {F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hs : Plx s) (hF : PlxM F) :
    PlxM fun v => s v • F v := fun i j => by
  simp only [Matrix.smul_apply, smul_eq_mul]
  exact hs.mul (hF i j)

lemma PlxM.smul_const (c : ℝ) {F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) :
    PlxM fun v => c • F v := PlxM.smul (plx_const c) hF

lemma plx_trace {F : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hF : PlxM F) : Plx fun v => (F v).trace := by
  simp only [Matrix.trace, Matrix.diag]
  exact plx_sum _ fun i => hF i i

lemma PlxM.nsCore (a b c : ℝ) {P Q R : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hP : PlxM P) (hQ : PlxM Q)
    (hR : PlxM R) : PlxM fun v => Muon.nsCore a b c (P v) (Q v) (R v) := by
  unfold Muon.nsCore
  have hS : PlxM fun v => R v * Q v * (R v)ᵀ * P v := ((hR.mul hQ).mul hR.transpose).mul hP
  exact (hR.smul_const a).add (((hS.smul_const b).add ((hS.smul_const c).mul hS)).mul hR)

lemma PlxM.nsIter (a b c : ℝ) {P Q : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ} (hP : PlxM P) (hQ : PlxM Q) (k : ℕ) :
    ∀ {R : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ}, PlxM R →
      PlxM fun v => (Muon.nsCore a b c (P v) (Q v))^[k] (R v) := by
  induction k with
  | zero => intro R hR; exact hR
  | succ k ih =>
      intro R hR
      simp only [Function.iterate_succ_apply]
      exact ih (PlxM.nsCore a b c hP hQ hR)

lemma PlxM.coreIter (ks : ℕ) {nz : ℝ → ℝ} (hnz : Lip nz) {P Q : (Fin m → ℝ) → Matrix (Fin K) (Fin K) ℝ}
    (hP : PlxM P) (hQ : PlxM Q) (C : Matrix (Fin K) (Fin K) ℝ) :
    PlxM fun v => Muon.coreIter ks nz (P v) (Q v) C := by
  unfold Muon.coreIter
  have hτ : Plx fun v => gramTr (P v) (Q v) C := by
    unfold gramTr
    exact plx_trace (((((PlxM.const Cᵀ).mul hP).mul (PlxM.const C)).mul hQ))
  exact PlxM.nsIter _ _ _ hP hQ ks (PlxM.smul (hτ.comp hnz) (PlxM.const C))

end PlxM

section PL

variable {T : ℕ} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact dl : ℝ → ℝ} {η lam : ℝ}

/-- The core of step w, as a function of the moment half of the joint vector. -/
lemma plxM_core (hnz : Lip nz) {a : ℕ} (w : ℕ) :
    PlxM fun v : Fin (a + a) → ℝ => core T μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w := by
  unfold core
  refine PlxM.coreIter ks hnz (fun r s => ?_) (fun r s => ?_) _
  · simp only [gd, Matrix.of_apply]
    exact plx_eg_left _
  · simp only [gx, Matrix.of_apply]
    exact plx_eg_left _

variable (ha : Lip act) (hd : Lip dact) (hl : Lip dl) (hnz : Lip nz)
include ha hd hnz

lemma plx_h1M {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h1M T μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c)) (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  cases t with
  | zero =>
      simp only [h1M_zero]
      exact plx_eg_right 0
  | succ t =>
      simp only [h1M_succ]
      have hsum := plx_sum (fun (w : Fin t) (v : Fin (a + a) → ℝ) => ∑ r : Fin (w + 1),
          (∑ s : Fin (w + 1), core T μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w s r
              * (eg fun b : Fin a => v (Fin.castAdd a b)) (qIdx T s t))
            * act (h1M T μ ks nz act dact η lam (eg fun c : Fin a => v (Fin.natAdd a c))
              (eg fun b : Fin a => v (Fin.castAdd a b)) r))
        fun w => plx_sum _ fun r => (plx_sum _ fun s => (plxM_core hnz w s r).mul (plx_eg_left _)).mul
          ((ih r (by have := r.isLt; have := w.isLt; omega)).comp ha)
      exact (ih t (Nat.lt_succ_self t)).sub (((plx_const η).mul ((plx_eg_right _).sub
        ((plx_const lam).mul hsum))).mul ((ih t (Nat.lt_succ_self t)).comp hd))

include hl in
lemma plx_h2M {a : ℕ} : ∀ t, Plx fun v : Fin (a + a) → ℝ =>
    h2M T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  have he : (fun v : Fin (a + a) → ℝ => h2M T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t)
      = fun v => (eg fun c : Fin a => v (Fin.natAdd a c)) (fIdx T t) - lam * ∑ w : Fin t, ∑ s : Fin (w + 1),
          (∑ r : Fin (w + 1), core T μ ks nz (eg fun b : Fin a => v (Fin.castAdd a b)) w s r
              * (eg fun b : Fin a => v (Fin.castAdd a b)) (pIdx T r t))
            * (dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (outIdx T s))
              * ((eg fun c : Fin a => v (Fin.natAdd a c)) 1 - η * ∑ q : Fin s,
                  dl ((eg fun b : Fin a => v (Fin.castAdd a b)) (outIdx T q))
                    * act (h2M T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
                      (eg fun b : Fin a => v (Fin.castAdd a b)) q))
              * dact (h2M T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
                (eg fun b : Fin a => v (Fin.castAdd a b)) s)) :=
    funext fun v => by rw [h2M]
  rw [he]
  refine (plx_eg_right _).sub ((plx_const lam).mul (plx_sum _ fun w => plx_sum _ fun s => ?_))
  have hs : (s : ℕ) < t := by have := s.isLt; have := w.isLt; omega
  exact (plx_sum _ fun r => (plxM_core hnz w s r).mul (plx_eg_left _)).mul
    ((((plx_eg_left _).comp hl).mul ((plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun q =>
      ((plx_eg_left _).comp hl).mul ((ih q (by have := q.isLt; omega)).comp ha))))).mul
        ((ih s hs).comp hd))

include hl in
lemma plx_vM {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    vM T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold vM
  exact (plx_eg_right 1).sub ((plx_const η).mul (plx_sum _ fun s =>
    ((plx_eg_left _).comp hl).mul ((plx_h2M ha hd hl hnz s).comp ha)))

include hl in
lemma plx_d2M {a : ℕ} (t : ℕ) : Plx fun v : Fin (a + a) → ℝ =>
    d2M T μ ks nz act dact dl η lam (eg fun c : Fin a => v (Fin.natAdd a c))
      (eg fun b : Fin a => v (Fin.castAdd a b)) t := by
  unfold d2M
  exact (((plx_eg_left _).comp hl).mul (plx_vM ha hd hl hnz t)).mul ((plx_h2M ha hd hl hnz t).comp hd)

include hl

lemma jointPL_muPhi : JointPL (muPhi T μ ks nz act dact dl η lam) := by
  intro a
  apply Plx.pl
  unfold muPhi
  by_cases h1 : 2 ≤ a ∧ posOf T a = T
  · simp only [if_pos h1]
    exact (plx_h1M ha hd hnz _).comp ha
  · by_cases h2 : 2 ≤ a ∧ posOf T a = 2 * T + 2 ∧ stepOf T a < T
    · simp only [if_neg h1, if_pos h2]
      exact plx_d2M ha hd hl hnz _
    · simp only [if_neg h1, if_neg h2]
      exact plx_const 1

lemma jointPL_muPsi : JointPL (muPsi T μ ks nz act dact dl η lam) := by
  intro a
  apply Plx.pl
  unfold muPsi
  by_cases h1 : 2 ≤ a ∧ posOf T a < T ∧ posOf T a ≤ stepOf T a
  · simp only [if_pos h1]
    exact ((plx_h1M ha hd hnz _).comp ha).mul ((plx_h1M ha hd hnz _).comp ha)
  · by_cases h2 : 2 ≤ a ∧ posOf T a = T + 1
    · simp only [if_neg h1, if_pos h2]
      exact (plx_vM ha hd hl hnz _).mul ((plx_h2M ha hd hl hnz _).comp ha)
    · by_cases h3 : 2 ≤ a ∧ T + 2 ≤ posOf T a ∧ posOf T a < 2 * T + 2 ∧ posOf T a - (T + 2) ≤ stepOf T a
      · simp only [if_neg h1, if_neg h2, if_pos h3]
        exact (plx_d2M ha hd hl hnz _).mul (plx_d2M ha hd hl hnz _)
      · simp only [if_neg h1, if_neg h2, if_neg h3]
        exact plx_const 0

end PL

/-! ### The clipped normalisation is Lipschitz -/

lemma nzClip_eq {κ ε0 τ : ℝ} (h : κ ≤ τ) : nzClip κ ε0 τ = nzExec ε0 τ := by
  unfold nzClip nzExec
  rw [max_eq_left h]

lemma lip_nzClip {κ ε0 : ℝ} (hκ : 0 < κ) (hε : 0 ≤ ε0) : Lip (nzClip κ ε0) := by
  have hsκ : 0 < Real.sqrt κ := Real.sqrt_pos.mpr hκ
  refine ⟨1 / (2 * Real.sqrt κ) / (Real.sqrt κ) ^ 2, by positivity, fun x y => ?_⟩
  set a := Real.sqrt (max x κ)
  set b := Real.sqrt (max y κ)
  have ha : Real.sqrt κ ≤ a := Real.sqrt_le_sqrt (le_max_right _ _)
  have hb : Real.sqrt κ ≤ b := Real.sqrt_le_sqrt (le_max_right _ _)
  have ha0 : 0 < a + ε0 := by linarith
  have hb0 : 0 < b + ε0 := by linarith
  -- |√u − √v| ≤ |u − v| / (2√κ) for u, v ≥ κ
  have hsq : |a - b| ≤ |max x κ - max y κ| / (2 * Real.sqrt κ) := by
    have hab : 0 < a + b := by linarith
    have hprod : (a - b) * (a + b) = max x κ - max y κ := by
      have h1 : a ^ 2 = max x κ := Real.sq_sqrt (le_trans hκ.le (le_max_right _ _))
      have h2 : b ^ 2 = max y κ := Real.sq_sqrt (le_trans hκ.le (le_max_right _ _))
      nlinarith [h1, h2]
    rw [le_div_iff₀ (by positivity), ← hprod, abs_mul, abs_of_pos hab]
    exact mul_le_mul_of_nonneg_left (by linarith) (abs_nonneg _)
  have hmax : |max x κ - max y κ| ≤ |x - y| := abs_max_sub_max_le_max x κ y κ |>.trans (by simp)
  unfold nzClip
  rw [inv_sub_inv ha0.ne' hb0.ne', abs_div, abs_of_pos (mul_pos ha0 hb0)]
  have hden : Real.sqrt κ ^ 2 ≤ (a + ε0) * (b + ε0) := by nlinarith
  rw [div_le_iff₀ (mul_pos ha0 hb0)]
  have h1 : |b + ε0 - (a + ε0)| = |a - b| := by rw [abs_sub_comm]; ring_nf
  rw [h1]
  calc |a - b| ≤ |x - y| / (2 * Real.sqrt κ) := hsq.trans (div_le_div_of_nonneg_right hmax (by positivity))
    _ = 1 / (2 * Real.sqrt κ) / Real.sqrt κ ^ 2 * |x - y| * Real.sqrt κ ^ 2 := by field_simp
    _ ≤ 1 / (2 * Real.sqrt κ) / Real.sqrt κ ^ 2 * |x - y| * ((a + ε0) * (b + ε0)) :=
        mul_le_mul_of_nonneg_left hden (by positivity)

end TensorEngine.Programs.GenX.Muon
