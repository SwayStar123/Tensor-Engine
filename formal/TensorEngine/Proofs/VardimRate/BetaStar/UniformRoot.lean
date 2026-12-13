import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRoot
import TensorEngine.Proofs.VardimRate.BetaStar.GaussianRows
import TensorEngine.Proofs.VardimRate.BetaStar.NetBound
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableControl
import TensorEngine.Proofs.VardimRate.BetaStar.ParameterNet

open MeasureTheory ProbabilityTheory Finset Filter Set
open scoped ENNReal Topology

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
  let I := ∫ z : Fin P.T → ℝ, (1+‖z‖^r) ∂Programs.stdPi P.T
  let M := I+1
  let L := 1+H.lip*(M+I)
  let d := 2*P.T^2+P.T
  let Z := 2*K*L+2
  have hI : 0 ≤ I := integral_nonneg (fun _ => by positivity)
  have hL : 0 < L := by
    unfold L M
    positivity [H.lip_nonneg]
  have hZ : 0 < Z := by
    unfold Z
    positivity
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
  obtain ⟨A,hA,b,hb,N₀,havg⟩ := gaussian_average P.T r (by omega) 1 1 zero_lt_one le_rfl
  refine ⟨L₀+1,by positivity,?_⟩
  intro c₀ hc₀ hc₁
  let a := min b (c₀/4)
  have ha : 0 < a := lt_min hb (by positivity)
  have hEV : ∀ᶠ ν : ℕ in atTop, (8*((d:ℝ)+1))*Real.log (R*(ν:ℝ))+(C₀+1) ≤ c₀*(ν:ℝ)^β :=
    root_window_log hβ₀ hc₀ R (8*((d:ℝ)+1)) (C₀+1) hR (by positivity)
  obtain ⟨N,hN⟩ := eventually_atTop.mp hEV
  refine ⟨A+Z^d*C₀,by positivity,a,ha,max 16 (max N N₀),?_⟩
  intro n hn hnN
  let ν := minDim n
  let m := n c
  let Y := c₀*(ν:ℝ)^β
  let μ := P.sampleLaw n
  let Q := Measure.pi fun _ : Fin m => Programs.stdPi P.T
  have hv : (1:ℝ) ≤ ν := by exact_mod_cast hn.one_le
  have hm1 : (1:ℝ) ≤ m := hv.trans (hn.lower c)
  have hm : (0:ℝ) < m := zero_lt_one.trans_le hm1
  have hlog : Real.log (m:ℝ) ≤ Real.log (R*(ν:ℝ)) := Real.log_le_log hm (hn.upper c)
  have hlog₀ : 0 ≤ Real.log (m:ℝ) := Real.log_nonneg hm1
  have hlog₁ : 0 ≤ Real.log (R*(ν:ℝ)) := hlog₀.trans hlog
  have hY₀ := hN ν (((le_max_left N N₀).trans (le_max_right _ _)).trans hnN)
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
  have hNn : max 16 (max N N₀) ≤ m := hnN.trans (by exact_mod_cast hn.lower c)
  let eps : ℝ := 1/(L*m)
  have heps : 0 < eps := by
    unfold eps
    positivity
  obtain ⟨S,hS,hSb,hcov⟩ := P.params_grid K eps hK heps
  have hcard : (S.card:ℝ) ≤ (Z*m)^d := by
    have hc : ((⌈2*K/eps⌉₊+1:ℕ):ℝ) ≤ Z*m := by
      rw [Nat.cast_add,Nat.cast_one]
      have h := (Nat.ceil_lt_add_one (show 0 ≤ 2*K/eps by positivity)).le
      have hh : 2*K/eps = 2*K*L*m := by
        unfold eps
        field_simp
      rw [hh] at h ⊢
      unfold Z
      nlinarith only [h,hm1]
    have hcast : (S.card:ℝ) ≤ (((⌈2*K/eps⌉₊+1:ℕ):ℝ))^d := by exact_mod_cast hS
    exact hcast.trans (pow_le_pow_left₀ (by positivity) hc d)
  have hePow : (m:ℝ)^d * Real.exp (-Y/2) ≤ Real.exp (-Y/4) := by
    have h := mul_le_mul_of_nonneg_right (show (8:ℝ)*d ≤ 8*((d:ℝ)+1) by linarith) hlog₁
    have hh := mul_le_mul_of_nonneg_left hlog (by positivity : (0:ℝ) ≤ 8*d)
    rw [← Real.exp_log hm,← Real.exp_nat_mul,← Real.exp_add]
    apply Real.exp_le_exp.mpr
    change ((d:ℝ)*Real.log (m:ℝ) + -Y/2) ≤ -Y/4
    nlinarith only [h,hh,hY₀,hC₀,hY₁]
  let U (z : Fin m → Fin P.T → ℝ) := (∑ i, (1+‖z i‖^r))/m
  let Amean (z : Fin m → Fin P.T → ℝ) (θ : P.Params) :=
    Real.sqrt m*((∑ i, F θ (z i))/m-P.rowMean c (F θ))
  let E := (fun x => P.gaussianRow n x c) ⁻¹' {z | M < U z}
  let D (x : P.Sample n) (θ : P.Params) := Amean (P.gaussianRow n x c) θ
  have hLip (x : P.Sample n) (hx : x ∉ E) (θ ψ : P.Params) (hθ : θ.Bounded K) (hψ : ψ.Bounded K) :
      |D x θ-D x ψ| ≤ Real.sqrt m*L*θ.gap ψ := by
    have hx' : U (P.gaussianRow n x c) ≤ M := le_of_not_gt hx
    let z := P.gaussianRow n x c
    have hgap : 0 ≤ θ.gap ψ := le_trans (norm_nonneg _) (le_max_left _ _)
    have hs : |(∑ i, F θ (z i))/m-(∑ i, F ψ (z i))/m| ≤ H.lip*θ.gap ψ*M := by
      refine (abs_avg_sub_le (fun _ => le_rfl)).trans ?_
      refine (div_le_div_of_nonneg_right (sum_le_sum fun i _ => H.difference θ ψ hθ hψ (z i)) hm.le).trans ?_
      rw [← mul_sum,mul_div_assoc]
      exact mul_le_mul_of_nonneg_left hx' (mul_nonneg H.lip_nonneg hgap)
    change |Real.sqrt m*((∑ i, F θ (z i))/m-P.rowMean c (F θ))-
      Real.sqrt m*((∑ i, F ψ (z i))/m-P.rowMean c (F ψ))| ≤ _
    rw [← mul_sub,abs_mul,abs_of_nonneg (Real.sqrt_nonneg _),mul_assoc,sub_sub_sub_comm]
    apply mul_le_mul_of_nonneg_left _ (Real.sqrt_nonneg _)
    have hmean : |P.rowMean c (F θ)-P.rowMean c (F ψ)| ≤ H.lip*I*θ.gap ψ :=
      P.observable_mean_lip (H.masked P c) θ ψ hθ hψ
    exact ((abs_sub _ _).trans (add_le_add hs hmean)).trans
      (by
        unfold L
        nlinarith only [hgap])
  have hbudget : Real.sqrt m*L*eps+L₀*Real.sqrt Y ≤ (L₀+1)*Real.sqrt Y := by
    have hle : Real.sqrt m ≤ m := by
      have := Real.sqrt_le_sqrt (show (m:ℝ) ≤ (m:ℝ)^2 by nlinarith)
      rwa [Real.sqrt_sq hm.le] at this
    have h : Real.sqrt m*L*eps ≤ 1 := by
      calc
        _ = Real.sqrt m / m := by
          unfold eps
          field_simp [hL.ne', hm.ne']
        _ ≤ _ := (div_le_one hm).2 hle
    have hy := Real.sqrt_le_sqrt hY₁
    rw [Real.sqrt_one] at hy
    linarith only [h,hy]
  have htail (θ : P.Params) (hθ : θ ∈ S) :
      μ {x | L₀*Real.sqrt Y ≤ |D x θ|} ≤ ENNReal.ofReal (C₀*Real.exp (-Y/2)) := by
    let F' := fun z => F θ (P.mask c z)
    have hAmeas : Measurable fun z => Amean z θ := by
      exact (((measurable_sum _ (fun i _ => (H.measurable θ (hSb θ hθ)).comp
        (measurable_pi_apply i))).div_const _).sub_const _).const_mul _
    change μ ((fun x => P.gaussianRow n x c) ⁻¹' {z | L₀*Real.sqrt Y ≤ |Amean z θ|}) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_le measurable_const hAmeas.abs)]
    have he (z : Fin m → Fin P.T → ℝ) :
        Amean (fun i => P.mask c (z i)) θ =
        (∑ i, (F' (z i)-∫ v, F' v ∂Programs.stdPi P.T))/Real.sqrt m := by
      unfold Amean F' rowMean
      rw [sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul]
      have hs := Real.sq_sqrt hm.le
      field_simp [(Real.sqrt_pos.2 hm).ne',hm.ne']
      rw [hs] <;> ring
    change Q {z | L₀*Real.sqrt Y ≤ |Amean (fun i => P.mask c (z i)) θ|} ≤ _
    simp only [he]
    simpa only [neg_div] using hroot m ((le_max_left _ _).trans hNn) Y hYm hYh F'
      ((H.masked P c).measurable θ (hSb θ hθ)) ((H.masked P c).envelope θ (hSb θ hθ))
  have hE : μ E ≤ ENNReal.ofReal (A*Real.exp (-(a*(ν:ℝ)^β))) := by
    let W (z : Fin P.T → ℝ) := 1+‖z‖^r
    have hU : Measurable U := (measurable_sum _ fun i _ =>
      (((measurable_pi_apply i).norm.pow_const r).const_add 1)).div_const _
    change μ ((fun x => P.gaussianRow n x c) ⁻¹' {z | M < U z}) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_lt measurable_const hU)]
    have hsub : (fun (z : Fin m → Fin P.T → ℝ) i => P.mask c (z i)) ⁻¹' {z | M < U z} ⊆
        {z | 1 ≤ |(∑ i, (W (z i)-I))/m|} := by
      intro z hz
      change M < U (fun i => P.mask c (z i)) at hz
      have hx : U (fun i => P.mask c (z i)) ≤ U z :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => add_le_add_right
          (pow_le_pow_left₀ (norm_nonneg _) (P.norm_mask_le c (z i)) _) _) hm.le
      rw [Set.mem_setOf_eq,sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,
        sub_div,mul_div_cancel_left₀ _ hm.ne']
      exact (show 1 ≤ U z-I by
        unfold M at hz
        linarith only [hz,hx]).trans (le_abs_self _)
    refine (measure_mono hsub).trans ((havg m (by omega) W (by fun_prop)
      (fun z => by
        unfold W
        rw [abs_of_nonneg (by positivity),one_mul])).trans ?_)
    apply ENNReal.ofReal_le_ofReal
    apply mul_le_mul_of_nonneg_left _ hA.le
    apply Real.exp_le_exp.mpr
    apply neg_le_neg
    have hpw : (ν:ℝ)^β ≤ (m:ℝ)^(min 1 (2/(r:ℝ))) :=
      (Real.rpow_le_rpow_of_exponent_le hv hβ').trans
        (Real.rpow_le_rpow (by positivity) (hn.lower c) (le_min zero_le_one (by positivity)))
    exact mul_le_mul (min_le_left _ _) hpw (by positivity) hb.le
  refine (P.measure_uniform_of_net μ D E S (by positivity) hbudget hSb hcov hLip _ htail).trans ?_
  have hcardrate : (S.card:ℝ)*(C₀*Real.exp (-Y/2)) ≤ Z^d*C₀*Real.exp (-(a*(ν:ℝ)^β)) := by
    calc
      _ ≤ (Z*m)^d*(C₀*Real.exp (-Y/2)) := mul_le_mul_of_nonneg_right hcard (by positivity)
      _ = (Z^d*C₀)*((m:ℝ)^d*Real.exp (-Y/2)) := by
        rw [mul_pow]
        ring
      _ ≤ (Z^d*C₀)*Real.exp (-Y/4) := mul_le_mul_of_nonneg_left hePow (by positivity)
      _ ≤ _ := by
        apply mul_le_mul_of_nonneg_left _ (by positivity)
        apply Real.exp_le_exp.mpr
        have he := mul_le_mul_of_nonneg_right (min_le_right b (c₀/4))
          (Real.rpow_nonneg (Nat.cast_nonneg (α := ℝ) ν) β)
        unfold Y
        linarith only [he]
  have hnet : (S.card:ℝ≥0∞)*ENNReal.ofReal (C₀*Real.exp (-Y/2)) ≤
      ENNReal.ofReal (Z^d*C₀*Real.exp (-(a*(ν:ℝ)^β))) := by
    rw [← ENNReal.ofReal_natCast,← ENNReal.ofReal_mul (Nat.cast_nonneg S.card)]
    exact ENNReal.ofReal_le_ofReal hcardrate
  refine (add_le_add hE hnet).trans_eq ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  congr 1
  ring

end TensorEngine.VardimReal.BetaStar.Program
