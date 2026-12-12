import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Deterministic gain from the one-half reflection at each round trip. -/
def amplificationGain (p : ℕ) (j : ℕ) : ℝ :=
  Nat.rec 1 (fun _ v => v^(p+1)/2) j

theorem amplificationGain_pos (p j : ℕ) : 0 < amplificationGain p j := by
  induction j with
  | zero => exact zero_lt_one
  | succ j ih => exact half_pos (pow_pos ih _)

/-- Chaining powered one-step reflections multiplies the Gaussian tail exponent by the inverse gate powers. -/
theorem roundtrip_tail {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    (X : ℕ → Ω → ℝ) (p k : ℕ) {B b c : ℝ} (hB : 0 < B) (hb : 0 < b) (hc : 0 < c)
    (hinit : ∀ v ≥ 0, ENNReal.ofReal (B*Real.exp (-(b*v^2))) ≤ μ {x | v ≤ X 0 x})
    (hstep : ∀ j < k, ∀ v ≥ 0, ENNReal.ofReal c * μ {x | v ≤ X j x} ≤
      μ {x | v^(p+1)/2 ≤ X (j+1) x}) :
    ∀ u ≥ 0, ENNReal.ofReal (B*c^k*Real.exp (-(
      (b*(amplificationGain p k)^(-(2/((p:ℝ)+1)^k)))*u^(2/((p:ℝ)+1)^k)))) ≤ μ {x | u ≤ X k x} := by
  let a := amplificationGain p
  have ha (j : ℕ) : 0 < a j := amplificationGain_pos p j
  have aux (j : ℕ) (hj : j ≤ k) (v : ℝ) (hv : 0 ≤ v) :
      ENNReal.ofReal (B*c^j*Real.exp (-(b*v^2))) ≤
        μ {x | a j*v^((p+1)^j) ≤ X j x} := by
    induction j with
    | zero =>
      change ENNReal.ofReal (B*c^0*Real.exp (-(b*v^2))) ≤ μ {x | (1:ℝ)*v^1 ≤ X 0 x}
      simpa only [pow_zero,pow_one,one_mul,mul_one] using hinit v hv
    | succ j ih =>
      let w := a j*v^((p+1)^j)
      have hw : 0 ≤ w := by
        unfold w
        positivity [ha j]
      have hii := ih (Nat.le_of_succ_le hj)
      have hsub := (mul_le_mul' (le_refl (ENNReal.ofReal c)) hii).trans (hstep j hj w hw)
      rw [← ENNReal.ofReal_mul hc.le] at hsub
      convert hsub using 2
      · rw [pow_succ]
        ring
      · unfold w
        rw [mul_pow,← pow_mul,show a (j+1) = (a j)^(p+1)/2 from rfl,pow_succ]
        ring
  let e := (p+1)^k
  have he : e ≠ 0 := pow_ne_zero _ (Nat.succ_ne_zero p)
  have he₀ : (0:ℝ) < e := by exact_mod_cast (Nat.pos_of_ne_zero he)
  let b' := b*(a k) ^ (-(2/(e:ℝ)))
  intro u hu
  have he' : (e:ℝ) = ((p:ℝ)+1)^k := by
    unfold e
    push_cast
    rfl
  rw [← he']
  change ENNReal.ofReal (B*c^k*Real.exp (-(b' * u^(2/(e:ℝ))))) ≤ _
  let v := (u/(a k))^(1/(e:ℝ))
  have hv : 0 ≤ v := Real.rpow_nonneg (div_nonneg hu (ha k).le) _
  have hthreshold : a k*v^e = u := by
    unfold v
    rw [one_div,Real.rpow_inv_natCast_pow (div_nonneg hu (ha k).le) he]
    field_simp [(ha k).ne']
  have hcost : b*v^2 = b'*u^(2/(e:ℝ)) := by
    unfold v b'
    rw [← Real.rpow_natCast, ← Real.rpow_mul (div_nonneg hu (ha k).le),
      show 1/(e:ℝ)*(2:ℕ) = 2/(e:ℝ) by
        push_cast
        ring,
      Real.div_rpow hu (ha k).le, Real.rpow_neg (ha k).le]
    ring
  simpa only [e, hthreshold, hcost] using aux k le_rfl v hv

end TensorEngine.VardimReal.BetaStar
