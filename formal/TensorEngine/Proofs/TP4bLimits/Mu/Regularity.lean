import TensorEngine.Proofs.TP4bLimits.Mu.Training
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.Master
import Mathlib.Analysis.Normed.Lp.PiLp

noncomputable section

namespace TensorEngine.Programs.Mu

open Limits (PLn PseudoLipschitz)

variable {M V S B : ℕ}

def PairKernel.Regular (p : PairKernel (Row M V S)) : Prop :=
  (∀ j, (p.rows j).kernels KernelPL) ∧
  ∃ L d, PLn (fun z : (Fin p.arity → ℝ) × (Fin p.arity → ℝ) => p.value z.1 z.2) L d

def Fields.Regular (A : Fields M V S) : Prop :=
  (∀ m, (A.matrix m).Regular) ∧ (∀ v, (A.vector v).kernels KernelPL) ∧
  (∀ s, (A.scalar s).kernels KernelPL)

/-- A PL derivative has polynomial growth, giving the PL kernel required by Setup 2.6.3. -/
theorem smooth_kernel_pl {r k : ℕ} {f : (Fin (r+1) → Fin k → ℝ) → ℝ}
    (hf : SmoothKernel f) : KernelPL f := by
  sorry

theorem pair_point_regular {k : ℕ} (f : (Fin k → ℝ) → ℝ) (hf : ∃ L p, PseudoLipschitz f L p)
    (xs : Fin k → PairKernel (Row M V S)) (hx : ∀ j, (xs j).Regular) :
    (PairKernel.point f xs).Regular := by
  sorry

theorem matVec_regular {A : Fields M V S} (ha : A.Regular) (m : Fin M) (tr : Bool)
    (e : Row M V S) (he : e.kernels KernelPL) : (A.matVec m tr e).kernels KernelPL := by
  sorry

theorem subst_regular {A : Fields M V S} (ha : A.Regular) (e : Row M V S) (he : e.kernels KernelPL) :
    (A.subst e).kernels KernelPL := by
  sorry

theorem pull_regular {A : Fields M V S} (ha : A.Regular) (e bar : Row M V S)
    (he : e.kernels SmoothKernel) (hb : bar.kernels KernelPL) : (pull A e bar).Regular := by
  sorry

/-- Assumptions 2.3.2 and 2.9.17 suffice at each finite horizon, with time-dependent degrees. -/
theorem assignments_regular (u : Routine M V S B) (hu : u.Regular) (o : Outputs M V S B)
    (ho : ∀ b, (o b).kernels SmoothKernel) (t : ℕ) :
    (assignments u o t).1.Regular ∧ ∀ j, ((assignments u o t).2 j).Regular := by
  sorry

/-- The two damping positions share the bias-corrected EMA history [eqn:Adam, TP4b:478-493]. -/
def dampedAdam (β₁ β₂ inside outside : ℝ) : HistoryMap := fun t g =>
  let m := AdamMlp.ema β₁ g / (1 - β₁^(t+1))
  let v := AdamMlp.ema β₂ (fun j => g j * g j) / (1 - β₂^(t+1))
  m / (Real.sqrt (v + inside^2) + outside)

/-- Reverse triangle inequality for the padded history norm, allowing zero weights. -/
private theorem weighted_history_norm_lip {k : ℕ} (d : Fin k → ℝ) (hd : ∀ j, 0 ≤ d j)
    (a : ℝ) (x y : Fin k → ℝ) :
    |Real.sqrt ((∑ j, d j * x j ^ 2) + a ^ 2) - Real.sqrt ((∑ j, d j * y j ^ 2) + a ^ 2)| ≤
      Real.sqrt (∑ j, d j) * ‖x - y‖ := by
  let z (g : Fin k → ℝ) : PiLp 2 (fun _ : Fin (k + 1) => ℝ) :=
    WithLp.toLp 2 (Fin.cons a (fun j => Real.sqrt (d j) * g j))
  have hsqrt (j : Fin k) : Real.sqrt (d j) ^ 2 = d j := Real.sq_sqrt (hd j)
  have hz (g : Fin k → ℝ) : ‖z g‖ = Real.sqrt ((∑ j, d j * g j ^ 2) + a ^ 2) := by
    simp only [z, PiLp.norm_eq_of_L2, Fin.sum_univ_succ, PiLp.toLp_apply, Fin.cons_zero,
      Fin.cons_succ, Real.norm_eq_abs, sq_abs, mul_pow, hsqrt]
    rw [add_comm (a ^ 2)]
  rw [← hz x, ← hz y]
  refine (abs_norm_sub_norm_le (z x) (z y)).trans ?_
  simp only [z, PiLp.norm_eq_of_L2, Fin.sum_univ_succ, PiLp.sub_apply, PiLp.toLp_apply,
    Fin.cons_zero, Fin.cons_succ, sub_self, norm_zero, zero_pow two_ne_zero, zero_add,
    Real.norm_eq_abs, abs_zero, sq_abs, ← mul_sub, mul_pow, hsqrt]
  calc
    Real.sqrt (∑ j, d j * (x j - y j) ^ 2) ≤ Real.sqrt (∑ j, d j * ‖x - y‖ ^ 2) := by
      apply Real.sqrt_le_sqrt
      refine Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left ?_ (hd j)
      have hcoord : |x j - y j| ≤ ‖x - y‖ := by
        rw [← Real.norm_eq_abs, ← Pi.sub_apply]
        exact norm_le_pi_norm (x - y) j
      rw [← sq_abs (x j - y j)]
      exact pow_le_pow_left₀ (abs_nonneg _) hcoord 2
    _ = Real.sqrt (∑ j, d j) * ‖x - y‖ := by
      rw [← Finset.sum_mul, Real.sqrt_mul (Finset.sum_nonneg fun j _ => hd j),
        Real.sqrt_sq (norm_nonneg _)]

/-- The denominator stays positive even when some history weights vanish at β₂ = 0. -/
theorem damped_adam_regular {β₁ β₂ a b : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (ha : 0 ≤ a) (hb : 0 ≤ b) (h : 0 < a + b) : RegularQ (dampedAdam β₁ β₂ a b) := by
  -- The TP4b footnote [TP4b:480] says “However, \cref{eqn:Qexample} is differentiable at
  -- $v = 0$, satisfying our smoothness assumption \cref{assm:MLPsmooth} while the alternative is not.”
  -- Assumption 2.3.2 asks for a PL history map, including the outside-root case proved with a = 0.
  intro t
  let w (β : ℝ) (j : Fin (t + 1)) : ℝ :=
    (1 - β) * β ^ (t + 1 - 1 - (j : ℕ)) / (1 - β ^ (t + 1))
  have hema (β : ℝ) (g : Fin (t + 1) → ℝ) :
      AdamMlp.ema β g / (1 - β ^ (t + 1)) = ∑ j, w β j * g j := by
    rw [AdamMlp.ema, Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by
      dsimp [w]
      ring
  have hw (j : Fin (t + 1)) : 0 ≤ w β₂ j :=
    div_nonneg (mul_nonneg (sub_nonneg.mpr h₂'.le) (pow_nonneg h₂ _))
      (sub_nonneg.mpr (pow_lt_one₀ h₂ h₂' (Nat.succ_ne_zero t)).le)
  let m (g : Fin (t + 1) → ℝ) : ℝ := ∑ j, w β₁ j * g j
  let D (g : Fin (t + 1) → ℝ) : ℝ := Real.sqrt ((∑ j, w β₂ j * g j ^ 2) + a ^ 2) + b
  have hm : PseudoLipschitz m (∑ j, |w β₁ j|) 0 := by
    intro x y
    simp only [m, pow_zero, mul_one]
    rw [← Finset.sum_sub_distrib, Finset.sum_mul]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [← mul_sub, abs_mul]
    refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    rw [← Real.norm_eq_abs, ← Pi.sub_apply]
    exact norm_le_pi_norm (x - y) j
  have hfloor (g : Fin (t + 1) → ℝ) : a + b ≤ D g := by
    have hs : a ≤ Real.sqrt ((∑ j, w β₂ j * g j ^ 2) + a ^ 2) := by
      calc
        a = Real.sqrt (a ^ 2) := (Real.sqrt_sq ha).symm
        _ ≤ _ := Real.sqrt_le_sqrt (le_add_of_nonneg_left
          (Finset.sum_nonneg fun j _ => mul_nonneg (hw j) (sq_nonneg _)))
    exact add_le_add_right hs b
  have hinv : PseudoLipschitz (fun g => (D g)⁻¹) (Real.sqrt (∑ j, w β₂ j) / (a + b) ^ 2) 0 := by
    intro x y
    have hx : 0 < D x := h.trans_le (hfloor x)
    have hy : 0 < D y := h.trans_le (hfloor y)
    have hcancel (u v : ℝ) : (u + b) - (v + b) = u - v := by ring
    have hD : |D x - D y| ≤ Real.sqrt (∑ j, w β₂ j) * ‖x - y‖ := by
      simpa only [D, hcancel] using weighted_history_norm_lip (w β₂) hw a x y
    have hprod : (a + b) ^ 2 ≤ D x * D y := by
      rw [pow_two]
      exact mul_le_mul (hfloor x) (hfloor y) h.le (add_nonneg (Real.sqrt_nonneg _) hb)
    change |(D x)⁻¹ - (D y)⁻¹| ≤ _
    rw [inv_sub_inv hx.ne' hy.ne', abs_div, abs_of_pos (mul_pos hx hy), abs_sub_comm (D y) (D x),
      pow_zero, mul_one]
    calc
      |D x - D y| / (D x * D y) ≤ (Real.sqrt (∑ j, w β₂ j) * ‖x - y‖) / (a + b) ^ 2 :=
        div_le_div₀ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) hD (pow_pos h 2) hprod
      _ = _ := by ring
  have hAdam : dampedAdam β₁ β₂ a b t = fun g => m g * (D g)⁻¹ := by
    funext g
    have hquot : dampedAdam β₁ β₂ a b t g = m g / D g := by
      simp only [dampedAdam, hema, m, D, pow_two]
    rw [hquot, div_eq_mul_inv]
  rw [hAdam]
  exact ⟨_, 1, TensorEngine.Programs.PseudoLipschitz.mul' hm hinv⟩

/-- The paper puts the positive damping inside the root [eqn:Adam]. -/
def paperAdam (β₁ β₂ ε : ℝ) : HistoryMap := dampedAdam β₁ β₂ ε 0

theorem paper_adam_regular {β₁ β₂ ε : ℝ} (h₂ : 0 ≤ β₂) (h₂' : β₂ < 1)
    (hε : 0 < ε) : RegularQ (paperAdam β₁ β₂ ε) :=
  damped_adam_regular h₂ h₂' hε.le le_rfl (by simpa using hε)

/-- Positive outside-root damping suffices for the executed update at each finite horizon. -/
theorem shipped_adam_regular (c : AdamMlp.Cfg) (h₂ : 0 ≤ c.β₂) (h₂' : c.β₂ < 1) (hε : 0 < c.ε) :
    RegularQ (fun _ g => AdamMlp.adS c g) := by
  have h := damped_adam_regular (β₁ := c.β₁) h₂ h₂' (a := 0) le_rfl hε.le (by simpa using hε)
  unfold dampedAdam at h
  simpa only [AdamMlp.adS, Training.adamUpd, zero_pow two_ne_zero, add_zero] using h

end TensorEngine.Programs.Mu
