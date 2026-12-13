import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRoot
import TensorEngine.Proofs.VardimRate.BetaStar.NetBound

open Filter

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A positive stretched width scale eventually exceeds any fixed logarithmic overhead. -/
private theorem root_window_log {β c₀ : ℝ} (hβ : 0 < β) (hc₀ : 0 < c₀)
    (R a b : ℝ) (hR : 1 ≤ R) (ha : 0 < a) :
    ∀ᶠ ν : ℕ in atTop, a*Real.log (R*(ν:ℝ))+b ≤ c₀*(ν:ℝ)^β := by
  have hp : Tendsto (fun n : ℕ => (n:ℝ)^β) atTop atTop :=
    (tendsto_rpow_atTop hβ).comp tendsto_natCast_atTop_atTop
  have hl := (isLittleO_log_rpow_atTop hβ).def (show 0 < c₀/(2*a) by positivity)
  have hl' := tendsto_natCast_atTop_atTop.eventually hl
  filter_upwards [hl',hp.eventually (eventually_ge_atTop ((a*Real.log R+b)/(c₀/2))),
    eventually_ge_atTop (1:ℕ)] with ν hlog hpow hν
  have hν₁ : (1:ℝ) ≤ ν := by exact_mod_cast hν
  have hν₀ := zero_lt_one.trans_le hν₁
  rw [Real.log_mul (zero_lt_one.trans_le hR).ne' hν₀.ne']
  have hL : a*Real.log (ν:ℝ) ≤ (c₀/2)*(ν:ℝ)^β := by
    simp only [Real.norm_eq_abs,abs_of_nonneg (Real.log_nonneg hν₁),
      abs_of_nonneg (Real.rpow_nonneg hν₀.le β)] at hlog
    have hn := mul_le_mul_of_nonneg_left hlog ha.le
    convert hn using 1
    field_simp
  have hC := (div_le_iff₀ (half_pos hc₀)).1 hpow
  nlinarith only [hL,hC]

/-- Parameter nets also control the root-width fluctuations, with polynomial covering overhead. -/
theorem uniformRoot_rate (p q : ℕ) (hp : P.Valid p q) {R β K : ℝ} (hR : 1 ≤ R)
    (hK : 0 ≤ K) (hβ₀ : 0 < β) (c : C) (r : ℕ) (hr : 2 ≤ r)
    (hβ : β ≤ 1/((r:ℝ)-1))
    (F : P.Params → (Fin P.T → ℝ) → ℝ) (H : P.ObservableControl K r F) :
    ∃ M₀ > (0 : ℝ), ∀ c₀ > (0 : ℝ), c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ∃ θ : P.Params, θ.Bounded K ∧
        M₀*Real.sqrt (c₀*(minDim n:ℝ)^β) <
          |Real.sqrt (n c)*(P.rowAverage n x c (F θ)-P.rowMean c (F θ))|}) := by
  have hr₀ : (1:ℝ) < r := by exact_mod_cast (show 1 < r by omega)
  have hβ' : β ≤ min 1 (2/(r:ℝ)) := by
    refine hβ.trans (le_min ?_ ?_)
    · rw [div_le_iff₀ (sub_pos.mpr hr₀),one_mul]
      have : (2:ℝ) ≤ r := by exact_mod_cast hr
      linarith
    · have : (2:ℝ) ≤ r := by exact_mod_cast hr
      apply (div_le_iff₀ (sub_pos.mpr hr₀)).2
      rw [div_mul_eq_mul_div,le_div_iff₀ (zero_lt_one.trans hr₀)]
      linarith
  obtain ⟨L₀,hL₀,C₀,hC₀,hroot⟩ := gaussian_root_fluctuation P.T r hr H.growth
  refine ⟨L₀+1,by positivity,?_⟩
  intro c₀ hc₀ hc₁
  refine P.uniform_scaled_rate p q hp hK c (r := r) (by omega) hβ' H (fun n => Real.sqrt (n c))
    (fun n => (L₀+1)*Real.sqrt (c₀*(minDim n:ℝ)^β)) ?_
  intro L hL
  let d := 2*P.T^2+P.T
  let Z := 2*K*L+2
  have hZ : 0 < Z := by
    unfold Z
    positivity
  have hEV : ∀ᶠ ν : ℕ in atTop, (8*((d:ℝ)+1))*Real.log (R*(ν:ℝ))+(C₀+1) ≤ c₀*(ν:ℝ)^β :=
    root_window_log hβ₀ hc₀ R (8*((d:ℝ)+1)) (C₀+1) hR (by positivity)
  obtain ⟨N,hN⟩ := eventually_atTop.mp hEV
  refine ⟨Z^d*C₀,by positivity,c₀/4,by positivity,max 16 N,?_⟩
  intro n hn hnN
  let ν := minDim n
  let m := n c
  let Y := c₀*(ν:ℝ)^β
  have hv : (1:ℝ) ≤ ν := hn.one_le
  have hm1 : (1:ℝ) ≤ m := hv.trans (hn.lower c)
  have hm : (0:ℝ) < m := zero_lt_one.trans_le hm1
  have hlog : Real.log (m:ℝ) ≤ Real.log (R*(ν:ℝ)) := Real.log_le_log hm (hn.upper c)
  have hlog₀ : 0 ≤ Real.log (m:ℝ) := Real.log_nonneg hm1
  have hlog₁ : 0 ≤ Real.log (R*(ν:ℝ)) := hlog₀.trans hlog
  have hY₀ := hN ν ((le_max_right _ _).trans hnN)
  have hYm : 4*Real.log (m:ℝ)+C₀ ≤ Y := by
    change _ ≤ c₀*(ν:ℝ)^β
    have h := mul_le_mul_of_nonneg_right (show (4:ℝ) ≤ 8*((d:ℝ)+1) by
      linarith only [Nat.cast_nonneg (α := ℝ) d]) hlog₁
    linarith only [h,hlog,hY₀]
  have hY₁ : 1 ≤ Y := by
    have h := mul_nonneg (show 0 ≤ 8*((d:ℝ)+1) by positivity) hlog₁
    change 1 ≤ c₀*(ν:ℝ)^β
    linarith only [h,hC₀,hY₀]
  have hYh : Y ≤ (m:ℝ)^(1/((r:ℝ)-1)) := by
    refine (mul_le_of_le_one_left (Real.rpow_nonneg (by positivity) β) hc₁).trans ?_
    exact (Real.rpow_le_rpow_of_exponent_le hv hβ).trans
      (Real.rpow_le_rpow (by positivity) (hn.lower c) (by positivity))
  have hNn : 16 ≤ m := (le_max_left _ _).trans (hnN.trans (Nat.cast_le.mp (hn.lower c)))
  let ε := 1 / (Real.sqrt m * L)
  have hε : 0 < ε := by
    unfold ε
    positivity
  have hcard : (2*K/ε+2)^d ≤ (Z*m)^d := by
    apply pow_le_pow_left₀ (by positivity)
    have hle : Real.sqrt m ≤ m := Real.sqrt_le_self_iff.mpr (.inr hm1)
    unfold ε Z
    rw [one_div, div_inv_eq_mul, add_mul, mul_comm (Real.sqrt m), ← mul_assoc]
    exact add_le_add (mul_le_mul_of_nonneg_left hle (by positivity))
      (le_mul_of_one_le_right (by positivity) hm1)
  have hePow : (m:ℝ)^d * Real.exp (-Y/2) ≤ Real.exp (-Y/4) := by
    have h := mul_le_mul_of_nonneg_right (show (8:ℝ)*d ≤ 8*((d:ℝ)+1) by linarith) hlog₁
    have hh := mul_le_mul_of_nonneg_left hlog (by positivity : (0:ℝ) ≤ 8*d)
    rw [← Real.exp_log hm,← Real.exp_nat_mul,← Real.exp_add]
    apply Real.exp_le_exp.mpr
    change ((d:ℝ)*Real.log (m:ℝ) + -Y/2) ≤ -Y/4
    nlinarith only [h,hh,hY₀,hC₀,hY₁]
  refine ⟨ε,hε,L₀*Real.sqrt Y,C₀*Real.exp (-Y/2),Real.sqrt_nonneg _,?_,by positivity,?_,?_⟩
  · have hy := Real.sqrt_le_sqrt hY₁
    rw [Real.sqrt_one] at hy
    change Real.sqrt m*L*ε+L₀*Real.sqrt Y ≤ (L₀+1)*Real.sqrt Y
    unfold ε
    rw [mul_one_div_cancel (by positivity)]
    linarith only [hy]
  · calc
      _ ≤ (Z*m)^d*(C₀*Real.exp (-Y/2)) := mul_le_mul_of_nonneg_right hcard (by positivity)
      _ = (Z^d*C₀)*((m:ℝ)^d*Real.exp (-Y/2)) := by
        rw [mul_pow]
        ring
      _ ≤ (Z^d*C₀)*Real.exp (-Y/4) := mul_le_mul_of_nonneg_left hePow (by positivity)
      _ = _ := by
        unfold Y
        ring_nf
  · have he (x : ℝ) : Real.sqrt m * (x / m) = x / Real.sqrt m := by
      rw [← mul_div_assoc, mul_comm, mul_div_assoc, Real.sqrt_div_self, ← div_eq_mul_inv]
    intro f hf hdom
    simp only [he]
    simpa only [neg_div] using hroot m hNn Y hYm hYh f hf hdom

end TensorEngine.VardimReal.BetaStar.Program
