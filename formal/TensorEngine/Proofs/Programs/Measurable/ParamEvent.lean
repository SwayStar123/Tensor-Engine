/- The test-specific event of the error split and its parameter error (P76 (5.30)–(5.34); gap G5a).

   For a Borel polynomially bounded test F at k + 1 and η > 0, with q_* > 0: on the structural event intersected with
   the Gram and cross-Gram seeds at the tolerance of `exists_param_tol`, {P L_F ≤ μL_F + 1}, {P H_F ≤ μH_F + 1} and
   {n ≥ N_F} ((5.30)), the scales σ_i = s_n√(1 − ℓ_i) lie in [s_*/2, 2s_*] and ‖a_n − a_*‖ + |σ_i − s_*| ≤ η/L̄ ((5.32)–
   (5.33)), so (1/n)Σ_i |K_i − F_*(u_i)| ≤ η by (4.14) ((5.34)); the new-coordinate tests are in L¹² with average
   twelfth moment ≤ H̄ (4.13). This event has rate n⁻² ((5.31), `exists_param_event`). -/
import TensorEngine.Proofs.Programs.Measurable.ParamError
import TensorEngine.Proofs.Programs.Measurable.EventSucc

open Finset MeasureTheory ProbabilityTheory Filter
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- A Borel g with |g(x)| ≤ C(1 + |x|)^p is in L¹²(N(0, 1)). -/
lemma memLp_twelve_of_le {g : ℝ → ℝ} (hg : Measurable g) {C : ℝ} {p : ℕ} (h : ∀ x, |g x| ≤ C * (1 + |x|) ^ p) :
    MemLp g 12 (gaussianReal 0 1) := by
  have hm : MemLp (fun x : ℝ => (1 + |x|) ^ p) 12 (gaussianReal 0 1) := by
    refine (integrable_norm_rpow_iff (by fun_prop) (by norm_num) (by norm_num)).1 ?_
    refine (Limits.integrable_one_add_abs_pow (12 * p) 1).congr (Eventually.of_forall fun x => ?_)
    have h12 : (12 : ℝ≥0∞).toReal = ((12 : ℕ) : ℝ) := by norm_num
    show (1 + |x|) ^ (12 * p) = ‖(1 + |x|) ^ p‖ ^ (12 : ℝ≥0∞).toReal
    rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + |x|) p), h12, Real.rpow_natCast, ← pow_mul, mul_comm]
  exact (hm.const_mul C).of_le hg.aestronglyMeasurable (Eventually.of_forall fun x => by
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact (h x).trans (le_abs_self _))

/-- |s√(1 − ℓ) − s₀| ≤ |s − s₀| + sℓ for s ≥ 0 and ℓ ∈ [0, 1] (1 − √(1 − ℓ) ≤ ℓ). -/
lemma abs_mul_sqrt_sub_le {s s₀ ℓ : ℝ} (hs : 0 ≤ s) (hℓ0 : 0 ≤ ℓ) (hℓ1 : ℓ ≤ 1) :
    |s * √(1 - ℓ) - s₀| ≤ |s - s₀| + s * ℓ := by
  have h1 : 1 - ℓ ≤ √(1 - ℓ) :=
    (Real.sqrt_sq (by linarith : 0 ≤ 1 - ℓ)).symm.le.trans (Real.sqrt_le_sqrt (by nlinarith))
  have h2 : √(1 - ℓ) ≤ 1 := (Real.sqrt_le_sqrt (by linarith : 1 - ℓ ≤ 1)).trans_eq Real.sqrt_one
  have h3 : |s * √(1 - ℓ) - s| ≤ s * ℓ := abs_le.2 ⟨by nlinarith [mul_le_mul_of_nonneg_left h1 hs],
    by nlinarith [mul_le_mul_of_nonneg_left h2 hs, mul_nonneg hs hℓ0]⟩
  linarith [abs_sub_le (s * √(1 - ℓ)) s s₀]

/-- c(1 + ‖u‖)^m is Borel and polynomially bounded. -/
lemma measurable_polyBounded_pow {k : ℕ} (c : ℝ) (m : ℕ) :
    Measurable (fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m) ∧ PolyBounded fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m :=
  ⟨measurable_const.mul ((measurable_const.add continuous_norm.measurable).pow_const m),
    |c|, m, fun u => by rw [abs_mul, abs_of_nonneg (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) m)]⟩

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a))
include hφm hφ

/-- **The test-specific event** (P76 (5.30)–(5.34)): for q_* > 0, a Borel polynomially bounded F and η > 0, prefix
    events of rate n⁻² on which the prefix is good with leverages ≤ ½, the new-coordinate tests are in L¹² with
    average twelfth moment ≤ H̄, and the parameter error (1/n)Σ_i |K_i − F_*(u_i)| is ≤ η. -/
theorem exists_param_event {k : ℕ} (hI : PrefixInvariant mat tr σ φ k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k)) {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F)
    (hFb : PolyBounded F) {η : ℝ} (hη : 0 < η) :
    ∃ (S : ∀ n, Set (Fin n → Fin k → ℝ)) (Hb : ℝ), RateEvent k S ∧ ∀ n, ∀ g ∈ S n,
      GoodPrefix mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) g ∧
      (∀ i, projU (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k g))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) i i ≤ 1 / 2) ∧
      (∀ i, MemLp (condF mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i) 12 (gaussianReal 0 1)) ∧
      (n : ℝ)⁻¹ * ∑ i, ∫ z, |condF mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i z| ^ 12 ∂gaussianReal 0 1 ≤ Hb ∧
      (n : ℝ)⁻¹ * ∑ i, |condK mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i
          - smoothStar mat tr σ φ (limLaw mat tr σ φ k) F (GenX.resGen mat tr (rowX σ φ) k g i)| ≤ η := by
  set ν := limLaw mat tr σ φ k
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨S, J₀, hSr, -, hgood⟩ := exists_struct_event hφm hφ hI hq
  obtain ⟨A, hA, p, hp⟩ := hFb.exists_nonneg
  have hf' := abs_comp_snoc_le hA hp
  have hfm : ∀ u : Fin k → ℝ, Measurable fun y => F (Fin.snoc (α := fun _ => ℝ) u y) := fun u =>
    hF.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
  obtain ⟨V, hV, d, hd, hv⟩ := exists_regVec_bound (mat := mat) (tr := tr) (ν := ν) hφ
  set a₀ := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ ν)
  set s₀ := √(qStar mat tr σ φ ν)
  have hs₀ : 0 < s₀ := Real.sqrt_pos.2 hq
  set B := ‖a₀‖ + 1
  set R := 1 + B * V + 2 * s₀
  have hR : 0 ≤ R := by positivity
  set Lc := A * R ^ p * (V + 1) * gaussAbsMoment (p + 2) / (s₀ / 2)
  set Hc := A ^ 12 * R ^ (12 * p) * gaussAbsMoment (12 * p)
  have hLc : 0 ≤ Lc := div_nonneg (mul_nonneg (by positivity) (integral_nonneg fun x => by positivity)) (by positivity)
  set Lf : (Fin k → ℝ) → ℝ := fun u => Lc * (1 + ‖u‖) ^ (d * (p + 1))
  set Hf : (Fin k → ℝ) → ℝ := fun u => Hc * (1 + ‖u‖) ^ (12 * d * p)
  set Lb := ∫ u, Lf u ∂ν + 1
  have hLb : 0 < Lb := by
    have : 0 ≤ ∫ u, Lf u ∂ν := integral_nonneg fun u => mul_nonneg hLc (by positivity)
    linarith
  set Hb := ∫ u, Hf u ∂ν + 1
  set ε' := min (min 1 (s₀ / 4)) (η / (3 * Lb))
  have hε' : 0 < ε' := lt_min (lt_min one_pos (by positivity)) (by positivity)
  obtain ⟨δ, hδ, hpar⟩ := exists_param_tol hφm hφ k hε'
  set N := max 1 ⌈((s₀ + 1) * J₀ / ε') ^ 2⌉₊
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set hx : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => eg u p.1 * inp σ φ k p.2 u
  set Q := range (k + 1) ×ˢ range (k + 1)
  refine ⟨fun n => S n ∩ (⋂ p ∈ Q, (devEvent mat tr σ φ k n (h2 p) δ)ᶜ) ∩
    (⋂ p ∈ Q, (devEvent mat tr σ φ k n (hx p) δ)ᶜ) ∩ (devEvent mat tr σ φ k n Lf 1)ᶜ ∩
    (devEvent mat tr σ φ k n Hf 1)ᶜ ∩ {_g | N ≤ n}, Hb,
    ((((hSr.inter (RateEvent.biInter Q fun p _ => hI.rateEvent hφm
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      ((polyBounded_inp hφ p.1).mul (polyBounded_inp hφ p.2)) hδ)).inter
      (RateEvent.biInter Q fun p _ => hI.rateEvent hφm ((measurable_eg k p.1).mul (measurable_inp hφm k p.2))
        ((polyBounded_eg p.1).mul (polyBounded_inp hφ p.2)) hδ)).inter
      (hI.rateEvent hφm (measurable_polyBounded_pow _ _).1 (measurable_polyBounded_pow _ _).2 one_pos)).inter
      (hI.rateEvent hφm (measurable_polyBounded_pow _ _).1 (measurable_polyBounded_pow _ _).2 one_pos)).inter
      (rateEvent_ge N), fun n g hg => ?_⟩
  obtain ⟨⟨⟨⟨⟨hgS, hΓ⟩, hΞ⟩, hL⟩, hH⟩, hN⟩ := hg
  obtain ⟨hgd, hlev⟩ := hgood n g hgS
  obtain ⟨hspanX, -, hC, hD, -, -⟩ := hgd
  have hn : 0 < n := Nat.lt_of_lt_of_le one_pos (le_of_max_le_left hN)
  have hsn0 : 0 < √(n : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  set G := GenX.resGen mat tr (rowX σ φ) k g
  set x := GenX.xin (rowX σ φ) G
  have hxe : ∀ a i, x a i = inp σ φ k a (G i) := fun a i => congrFun (xin_rowX G a) i
  have hcol : ∀ t i, GenX.colOf G t i = eg (G i) t := fun _ _ => rfl
  -- (5.33): the seeds give the coefficients and the innovation scale
  obtain ⟨ha, hsq⟩ := hpar (fun a b => ip (x a) (x b)) (fun t a => ip (GenX.colOf G t) (x a)) fun a ha b hb => by
    have hab : (a, b) ∈ Q := mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩
    have h1 := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hΓ (a, b) hab)
    have h2' := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hΞ (a, b) hab)
    exact ⟨by simpa only [ip, hxe, div_eq_inv_mul, h2, popGram] using h1,
      by simpa only [ip, hxe, hcol, div_eq_inv_mul, hx, crossGram] using h2'⟩
  rw [← regCoefN_eq_coefF] at ha
  have hsn : gsNrm (cls mat tr) x k = √(qF SX k fun a b => ip (x a) (x b)) := by
    have h0 : 0 ≤ gsNrm (cls mat tr) x k := Real.sqrt_nonneg _
    rw [← gsNrm_sq_eq_qF (cls mat tr) x (fun j hj => mem_retained hj) hspanX hC, Real.sqrt_sq h0]
  have hε1 : ε' ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hε2 : ε' ≤ s₀ / 4 := (min_le_left _ _).trans (min_le_right _ _)
  have hε3 : ε' ≤ η / (3 * Lb) := min_le_right _ _
  have hX : (s₀ + 1) * J₀ / ε' ≤ √(n : ℝ) := by
    refine (le_abs_self _).trans ?_
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt ((Nat.le_ceil _).trans (by exact_mod_cast le_of_max_le_right hN))
  have hJ : (s₀ + 1) * (J₀ / √(n : ℝ)) ≤ ε' := by
    rw [← mul_div_assoc, div_le_iff₀ hsn0]
    rw [div_le_iff₀ hε'] at hX
    linarith
  set an := regCoefN mat tr σ φ ν g
  have han : ‖an‖ ≤ B := by
    have := norm_le_norm_add_norm_sub' an a₀
    linarith
  have hsc : ∀ i, s₀ / 2 ≤ condScale mat tr (rowX σ φ) SU g i ∧ condScale mat tr (rowX σ φ) SU g i ≤ 2 * s₀ ∧
      ‖an - a₀‖ + |condScale mat tr (rowX σ φ) SU g i - s₀| ≤ η / Lb := fun i => by
    have hℓ0 := projU_diag_nonneg hD i
    have hℓ := (hlev i).1
    have hℓ1 := (hlev i).2
    have hsn' : |gsNrm (cls mat tr) x k - s₀| < ε' := by rwa [hsn]
    have hs0 : 0 ≤ gsNrm (cls mat tr) x k := by
      rw [hsn]
      exact Real.sqrt_nonneg _
    have hdev := abs_mul_sqrt_sub_le (s₀ := s₀) hs0 hℓ0 (by linarith)
    have hsl : gsNrm (cls mat tr) x k * projU x SU i i ≤ ε' := by
      have hsup : gsNrm (cls mat tr) x k ≤ s₀ + 1 := by linarith [le_abs_self (gsNrm (cls mat tr) x k - s₀)]
      calc _ ≤ (s₀ + 1) * projU x SU i i := mul_le_mul_of_nonneg_right hsup hℓ0
        _ ≤ (s₀ + 1) * (J₀ / √(n : ℝ)) := mul_le_mul_of_nonneg_left hℓ (by positivity)
        _ ≤ ε' := hJ
    have hcs : |condScale mat tr (rowX σ φ) SU g i - s₀| ≤ 2 * ε' := by
      change |gsNrm (cls mat tr) x k * √(1 - projU x SU i i) - s₀| ≤ _
      linarith
    have h3 : 3 * ε' * Lb ≤ η := by
      rw [le_div_iff₀ (by positivity)] at hε3
      linarith
    refine ⟨by linarith [neg_abs_le (condScale mat tr (rowX σ φ) SU g i - s₀)],
      by linarith [le_abs_self (condScale mat tr (rowX σ φ) SU g i - s₀)], ?_⟩
    rw [le_div_iff₀ hLb]
    have : ‖an - a₀‖ < ε' := ha
    nlinarith
  have hcondF : ∀ i z, condF mat tr (rowX σ φ) SX SU F g i z
      = F (Fin.snoc (α := fun _ => ℝ) (G i) (⟪an, regVec mat tr σ φ ν (G i)⟫
        + condScale mat tr (rowX σ φ) SU g i * z)) := fun i z => by
    simp only [condF]
    rw [condMean_eq_inner]
  have hHavg : (n : ℝ)⁻¹ * ∑ i, Hf (G i) ≤ Hb := by
    have h := lt_of_not_mem_devEvent hH
    linarith [le_abs_self ((n : ℝ)⁻¹ * ∑ i, Hf (G i) - ∫ u, Hf u ∂ν)]
  have hLavg : (n : ℝ)⁻¹ * ∑ i, Lf (G i) ≤ Lb := by
    have h := lt_of_not_mem_devEvent hL
    linarith [le_abs_self ((n : ℝ)⁻¹ * ∑ i, Lf (G i) - ∫ u, Lf u ∂ν)]
  refine ⟨hgood n g hgS |>.1, fun i => (hlev i).2, fun i => ?_, ?_, ?_⟩
  · obtain ⟨hlo, hhi, -⟩ := hsc i
    refine memLp_twelve_of_le (C := A * R ^ p * (1 + ‖G i‖) ^ (d * p)) (p := p)
      (measurable_condF_left hF g i) fun z => ?_
    rw [hcondF]
    exact abs_smoothing_integrand_le hf' hd hV hv han (by linarith) hhi (G i) z
  · refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) (by positivity)) hHavg
    obtain ⟨hlo, hhi, -⟩ := hsc i
    simp only [hcondF]
    exact smoothing_moment_le hf' hd hV hv han (by linarith) hhi (G i)
  · refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) (by positivity))
      (b := (n : ℝ)⁻¹ * ∑ i, Lf (G i) * (η / Lb)) ?_
    · obtain ⟨hlo, hhi, hsum⟩ := hsc i
      rw [condK_eq_smoothK]
      refine (abs_smoothK_sub_le hf' hfm hd hV hv han (by linarith : ‖a₀‖ ≤ B) (by positivity : 0 < s₀ / 2) hlo hhi
        (by linarith) (by linarith) (G i)).trans ?_
      refine le_of_eq_of_le (by simp only [Lf, Lc]; ring) (mul_le_mul_of_nonneg_left hsum (mul_nonneg hLc (by positivity)))
    · rw [← sum_mul, ← mul_assoc]
      calc _ ≤ Lb * (η / Lb) := mul_le_mul_of_nonneg_right hLavg (by positivity)
        _ = η := by field_simp

end TensorEngine.Programs.Measurable
