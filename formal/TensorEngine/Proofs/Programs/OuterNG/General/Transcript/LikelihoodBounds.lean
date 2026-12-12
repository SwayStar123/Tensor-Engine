import Mathlib.Tactic.IntervalCases
import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.IteratedDeriv.Lemmas
import Mathlib.Analysis.SpecialFunctions.ExpDeriv

/-! Single-coordinate likelihood derivatives and their score envelope. -/

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

def likelihood (b z l v : ℝ) : ℝ := Real.exp (v * z / b - v ^ 2 * l / (2 * b ^ 2))

def scoreSlope (b z l v : ℝ) : ℝ := z / b - v*l/b^2

lemma hasDerivAt_likelihood (b z l v : ℝ) :
    HasDerivAt (likelihood b z l) (likelihood b z l v * scoreSlope b z l v) v := by
  have h := (((hasDerivAt_id v).mul_const z).div_const b).sub
    ((((hasDerivAt_id v).pow 2).mul_const l).div_const (2*b^2))
  have h' : HasDerivAt (fun w : ℝ => w*z/b - w^2*l/(2*b^2)) (scoreSlope b z l v) v := by
    convert h using 1
    · rfl
    · simp only [scoreSlope,id,pow_one,Nat.cast_ofNat]
      norm_num
      ring
  exact h'.exp


lemma hasDerivAt_scoreSlope (b z l v : ℝ) :
    HasDerivAt (scoreSlope b z l) (-l/b^2) v := by
  convert ((((hasDerivAt_id v).mul_const l).div_const (b^2)).const_sub (z/b)) using 1
  · rfl
  · ring

lemma likelihood_second (b z l v : ℝ) :
    iteratedDeriv 2 (likelihood b z l) v =
      likelihood b z l v * ((scoreSlope b z l v)^2 - l/b^2) := by
  rw [show (2 : ℕ) = 1+1 from rfl, iteratedDeriv_succ, iteratedDeriv_one]
  have h : deriv (likelihood b z l) = fun v => likelihood b z l v * scoreSlope b z l v :=
    funext fun t => (hasDerivAt_likelihood b z l t).deriv
  rw [h]
  convert ((hasDerivAt_likelihood b z l v).mul (hasDerivAt_scoreSlope b z l v)).deriv using 1
  ring

lemma likelihood_derivative_bound {b L B : ℝ} (hb : 0 < b) (hL : 0 < L) (hB : 0 ≤ B)
    {z l v : ℝ} (hl : 0 ≤ l) (hlL : l ≤ L) (hv : |v| * (Real.sqrt L / b) ≤ B)
    (j : ℕ) (hj : j ≤ 2) :
    |iteratedDeriv j (likelihood b z l) v| ≤
      ((B+1)^2+1) * (Real.sqrt L/b)^j * Real.exp ((B+2)*(|z|/Real.sqrt L)) := by
  let a := Real.sqrt L / b
  let u := |z| / Real.sqrt L
  have hs : 0 < Real.sqrt L := Real.sqrt_pos.2 hL
  have ha : 0 < a := div_pos hs hb
  have hu : 0 ≤ u := by dsimp [u]; positivity
  have ha2 : a^2 = L / b^2 := by
    rw [show a = _ from rfl, div_pow, Real.sq_sqrt hL.le]
  have huu : |z|/b = a*u := by dsimp [a,u]; field_simp
  have hvs : |v| * a^2 ≤ B*a := by
    rw [pow_two,←mul_assoc]
    exact mul_le_mul_of_nonneg_right hv ha.le
  have hg : |scoreSlope b z l v| ≤ a*(u+B) := by
    have hslope : |v*l/b^2| ≤ B*a := by
      rw [abs_div, abs_mul, abs_of_nonneg hl, abs_of_nonneg (sq_nonneg b)]
      calc
        _ ≤ |v| * (L/b^2) := by rw [←mul_div_assoc]; gcongr
        _ ≤ _ := by rw [←ha2]; exact hvs
    unfold scoreSlope
    refine (abs_sub _ _).trans ?_
    rw [abs_div,abs_of_pos hb,huu, mul_add]
    exact add_le_add le_rfl (hslope.trans_eq (mul_comm _ _))
  have hκ : likelihood b z l v ≤ Real.exp (B*u) := by
    unfold likelihood
    apply Real.exp_le_exp.2
    calc
      _ ≤ v*z/b := sub_le_self _ (by positivity)
      _ ≤ |v*z/b| := le_abs_self _
      _ = (|v| *a)*u := by rw [abs_div,abs_mul,abs_of_pos hb,mul_div_assoc,huu,←mul_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_right hv hu
  have hex : u+B ≤ (B+1)*Real.exp u := by
    have := Real.add_one_le_exp u
    nlinarith [mul_nonneg hB hu, mul_nonneg hB (show 0 ≤ Real.exp u - (u+1) by linarith)]
  have hC : 0 ≤ (B+1)^2+1 := by positivity
  have hcap0 : 1 ≤ (B+1)^2+1 := by nlinarith [sq_nonneg (B+1)]
  have hcap1 : B+1 ≤ (B+1)^2+1 := by nlinarith
  have hE : Real.exp (B*u) * Real.exp u * Real.exp u = Real.exp ((B+2)*u) := by
    rw [← Real.exp_add, ← Real.exp_add]
    congr 1
    ring
  have hE1 : 1 ≤ Real.exp u := Real.one_le_exp hu
  have hL0 : 0 ≤ likelihood b z l v := Real.exp_nonneg _
  interval_cases j
  · rw [iteratedDeriv_zero,abs_of_nonneg hL0,pow_zero,mul_one]
    exact hκ.trans ((by gcongr; nlinarith : Real.exp (B*u) ≤ Real.exp ((B+2)*u)).trans
      (le_mul_of_one_le_left (Real.exp_nonneg _) hcap0))
  · rw [iteratedDeriv_one,(hasDerivAt_likelihood b z l v).deriv,abs_mul,abs_of_nonneg hL0,pow_one]
    calc
      _ ≤ Real.exp (B*u) * (a*((B+1)*Real.exp u)) :=
        mul_le_mul hκ (hg.trans (mul_le_mul_of_nonneg_left hex ha.le))
          (abs_nonneg _) (Real.exp_nonneg _)
      _ ≤ Real.exp (B*u) * (a*((B+1)*Real.exp u)) * Real.exp u :=
        le_mul_of_one_le_right (by positivity) hE1
      _ = (B+1)*a*Real.exp ((B+2)*u) := by rw [←hE]; ring
      _ ≤ _ := by gcongr
  · rw [likelihood_second,abs_mul,abs_of_nonneg hL0]
    have hSlope : |scoreSlope b z l v| ≤ a*((B+1)*Real.exp u) :=
      hg.trans (mul_le_mul_of_nonneg_left hex ha.le)
    have hC' : |(scoreSlope b z l v)^2 - l/b^2| ≤ ((B+1)^2+1)*a^2*(Real.exp u)^2 := by
      refine (abs_sub _ _).trans ?_
      rw [abs_of_nonneg (sq_nonneg _),abs_of_nonneg (by positivity : 0 ≤ l/b^2)]
      have hterm : scoreSlope b z l v ^2 ≤ (a*((B+1)*Real.exp u))^2 := by
        rw [← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) hSlope _
      have hterm' : l/b^2 ≤ a^2 := by rw [ha2]; gcongr
      have hterm'' : a^2 ≤ a^2 * (Real.exp u)^2 :=
        le_mul_of_one_le_right (sq_nonneg _) (one_le_pow₀ hE1)
      calc
        _ ≤ (a*((B+1)*Real.exp u))^2 + a^2*(Real.exp u)^2 :=
          add_le_add hterm (hterm'.trans hterm'')
        _ = _ := by ring
    calc
      _ ≤ Real.exp (B*u) * (((B+1)^2+1)*a^2*(Real.exp u)^2) :=
        mul_le_mul hκ hC' (abs_nonneg _) (Real.exp_nonneg _)
      _ = _ := by rw [←hE]; ring


end TensorEngine.Programs.OuterNG.Transcript
