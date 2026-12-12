import TensorEngine.Proofs.VardimRate.BetaStar.Degrees
import TensorEngine.Proofs.VardimRate.BetaStar.InputFitCoordinates
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableDegrees

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The error-only product gains one extra spike power but pays the source square-root width. -/
theorem weighted_power_budget (ν Y β : ℝ) (e p : ℕ) (hν : 1 ≤ ν) (hY : 1 ≤ Y)
    (hβ : 0 ≤ β) (hYb : Y ≤ ν^β) (hβp : β*(1+(p:ℝ)*e) ≤ 1) :
    (Real.sqrt Y * (Y^((e:ℝ)/2))^(p+1))/Real.sqrt ν ≤ Y^((e:ℝ)/2) := by
  have hy : 0 < Y := zero_lt_one.trans_le hY
  have hv : 0 < ν := zero_lt_one.trans_le hν
  have hp : 0 ≤ 1+(p:ℝ)*e := by positivity
  have h : Y^(1+(p:ℝ)*e) ≤ ν := by
    refine (Real.rpow_le_rpow hy.le hYb hp).trans ?_
    rw [← Real.rpow_mul hv.le]
    simpa only [Real.rpow_one] using Real.rpow_le_rpow_of_exponent_le hν hβp
  have hh : Y^((1+(p:ℝ)*e)/2) ≤ Real.sqrt ν := by
    have hh := Real.sqrt_le_sqrt h
    rw [Real.sqrt_eq_rpow,← Real.rpow_mul hy.le] at hh
    convert hh using 2
    all_goals ring
  rw [Real.sqrt_eq_rpow Y,← Real.rpow_mul_natCast hy.le,← Real.rpow_add hy]
  have he : (1/2:ℝ)+((e:ℝ)/2)*(↑(p+1):ℝ) = (e:ℝ)/2+(1+(p:ℝ)*e)/2 := by push_cast; ring
  rw [he,Real.rpow_add hy,mul_div_assoc]
  exact mul_le_of_le_one_right (Real.rpow_nonneg hy.le _) ((div_le_one (Real.sqrt_pos.2 hv)).2 hh)

/-- Multiplying the width scale by a fixed small constant bounds each normalized error uniformly. -/
theorem normalized_error_budget (ν n Y β γ B ε : ℝ) (e : ℕ) (r : ℝ)
    (hν : 1 ≤ ν) (hn : ν ≤ n) (hY : 1 ≤ Y) (hYb : Y ≤ γ*ν^β)
    (hγ : 0 < γ) (hγ₁ : γ ≤ 1) (hB : 0 ≤ B) (he : 1 ≤ e) (hr : 0 < r)
    (hβ : β*((e:ℝ)/2) ≤ 1/r) (hε : B*Real.sqrt γ ≤ ε) :
    n^(-(1/r))*(B*Y^((e:ℝ)/2)) ≤ ε := by
  have hν₀ := zero_lt_one.trans_le hν
  have he₀ : (1/2:ℝ) ≤ (e:ℝ)/2 := by linarith only [show (1:ℝ) ≤ e by exact_mod_cast he]
  have hE : 0 ≤ (e:ℝ)/2 := (by norm_num : (0:ℝ) ≤ 1/2).trans he₀
  calc
    _ ≤ ν^(-(1/r))*(B*(γ*ν^β)^((e:ℝ)/2)) := by
      apply mul_le_mul
      · exact Real.rpow_le_rpow_of_nonpos hν₀ hn (neg_nonpos.mpr (one_div_nonneg.mpr hr.le))
      · exact mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (zero_le_one.trans hY) hYb hE) hB
      · positivity
      · positivity
    _ = (B*γ^((e:ℝ)/2))*ν^(β*((e:ℝ)/2)-1/r) := by
      rw [Real.mul_rpow hγ.le (Real.rpow_nonneg hν₀.le _),
        ← Real.rpow_mul hν₀.le,sub_eq_add_neg,Real.rpow_add hν₀]
      ring
    _ ≤ (B*γ^(1/2:ℝ))*1 := mul_le_mul
      (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow_of_exponent_ge hγ hγ₁ he₀) hB)
      (Real.rpow_le_one_of_one_le_of_nonpos hν (sub_nonpos.mpr hβ))
      (Real.rpow_nonneg hν₀.le _) (by positivity)
    _ ≤ _ := by simpa only [mul_one,← Real.sqrt_eq_rpow] using hε

namespace Program
variable {C : Type} [DecidableEq C] (P : Program C)

/-- Incoming vector errors share the largest allowed prior degree at the current query. -/
def incomingDegree (p : ℕ) (t : Fin P.T) : ℕ :=
  (p+1)^((P.rank t-1)/2)

theorem incoming_degree_le (p q : ℕ) (hp : P.Valid p q)
    (t : Fin P.T) (j : Fin t.val) (hj : j.val ∈ (P.inputReads t).vec) :
    (p+1)^(P.rank j.val/2) ≤ P.incomingDegree p t := by
  have hr := P.rank_lt j t (hp.input_vec t t.isLt j hj).1 j.isLt
  exact Nat.pow_le_pow_right (Nat.succ_pos _) (by omega)

theorem incoming_degree_g_le (p : ℕ) (t : Fin P.T) :
    P.incomingDegree p t ≤ (p+1)^(P.rank t/2) :=
  Nat.pow_le_pow_right (Nat.succ_pos _) (by omega)

theorem incoming_degree_h_le (p : ℕ) (t : Fin P.T) (ht : 0 < P.rank t) :
    (p+1)*P.incomingDegree p t ≤ (p+1)^((P.rank t+1)/2) :=
  (remainder_degree_slack p (P.rank t) (P.rank t-1) (by omega)).1

end Program
end TensorEngine.VardimReal.BetaStar
