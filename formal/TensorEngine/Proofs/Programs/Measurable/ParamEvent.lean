/- The test-specific event of the error split and its parameter error (P76 (5.30)–(5.34); gap G5a).

   For a Borel test F of the class at k + 1 and η > 0, with q_* > 0: on the structural event intersected with
   the Gram and cross-Gram seeds at the tolerance of `exists_param_tol`, {P L_F ≤ μL_F + 1}, {P H_F ≤ μH_F + 1} and
   {n ≥ N_F} ((5.30)), the scales σ_i = s_n√(1 − ℓ_i) lie in [s_*/2, 2s_*] and ‖a_n − a_*‖ + |σ_i − s_*| ≤ η/L̄ ((5.32)–
   (5.33)), so (1/n)Σ_i |K_i − F_*(u_i)| ≤ η by (4.14) ((5.34)); for a given order s the new-coordinate tests are in
   L^(4s+4) with average moment of that order ≤ H̄ (4.13). This is a rate event ((5.31), `exists_param_event`). -/
import TensorEngine.Proofs.Programs.Measurable.EventSucc
import TensorEngine.Proofs.Programs.Measurable.ParamError

open Finset MeasureTheory ProbabilityTheory Filter
open scoped ENNReal RealInnerProductSpace

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- |s√(1 − ℓ) − s₀| ≤ |s − s₀| + sℓ for s ≥ 0 and ℓ ∈ [0, 1] (1 − √(1 − ℓ) ≤ ℓ). -/
lemma abs_mul_sqrt_sub_le {s s₀ ℓ : ℝ} (hs : 0 ≤ s) (hℓ0 : 0 ≤ ℓ) (hℓ1 : ℓ ≤ 1) :
    |s * √(1 - ℓ) - s₀| ≤ |s - s₀| + s * ℓ := by
  have h1 : 1 - ℓ ≤ √(1 - ℓ) :=
    (Real.sqrt_sq (by linarith : 0 ≤ 1 - ℓ)).symm.le.trans (Real.sqrt_le_sqrt (by nlinarith))
  have h2 : √(1 - ℓ) ≤ 1 := (Real.sqrt_le_sqrt (by linarith : 1 - ℓ ≤ 1)).trans_eq Real.sqrt_one
  have h3 : |s * √(1 - ℓ) - s| ≤ s * ℓ := abs_le.2 ⟨by nlinarith [mul_le_mul_of_nonneg_left h1 hs],
    by nlinarith [mul_le_mul_of_nonneg_left h2 hs, mul_nonneg hs hℓ0]⟩
  linarith [abs_sub_le (s * √(1 - ℓ)) s s₀]

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
  {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a)) (hT : TestClass mat tr σ φ T)
include hφm hT

/-- **The test-specific event** (P76 (5.30)–(5.34)): for q_* > 0, a Borel test F of the class, an order s and η > 0,
    rate events on which the prefix is good with leverages ≤ ½, the new-coordinate tests are in L^(4s+4) with
    average moment of that order ≤ H̄, and the parameter error (1/n)Σ_i |K_i − F_*(u_i)| is ≤ η. -/
theorem exists_param_event {k : ℕ} (hI : PrefixInvariant mat tr σ φ T k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ k)) {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F)
    (hFT : T (k + 1) F) (s : ℕ) {η : ℝ} (hη : 0 < η) :
    ∃ (S : ∀ n, Set (Fin n → Fin k → ℝ)) (Hb : ℝ), RateEvent k S ∧ ∀ n, ∀ g ∈ S n,
      GoodPrefix mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) g ∧
      (∀ i, projU (GenX.xin (rowX σ φ) (GenX.resGen mat tr (rowX σ φ) k g))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) i i ≤ 1 / 2) ∧
      (∀ i, MemLp (condF mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i) (4 * s + 4 : ℕ) (gaussianReal 0 1)) ∧
      (n : ℝ)⁻¹ * ∑ i, ∫ z, |condF mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i z| ^ (4 * s + 4) ∂gaussianReal 0 1 ≤ Hb ∧
      (n : ℝ)⁻¹ * ∑ i, |condK mat tr (rowX σ φ) (retained mat tr σ φ (limLaw mat tr σ φ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ k) (oppClass mat tr k)) F g i
          - smoothStar mat tr σ φ (limLaw mat tr σ φ k) F (GenX.resGen mat tr (rowX σ φ) k g i)| ≤ η := by
  set ν := limLaw mat tr σ φ k
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  obtain ⟨S, J₀, hSr, -, hgood⟩ := exists_struct_event hφm hT hI hq
  set a₀ := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ ν)
  set s₀ := √(qStar mat tr σ φ ν)
  have hs₀ : 0 < s₀ := Real.sqrt_pos.2 hq
  set B := ‖a₀‖ + 1
  obtain ⟨Hf, Lf, hHm, hHT, hLm, hLT, hL0, henv⟩ := hT.envelope hF hFT (4 * s + 4) B (s₀ / 2) (2 * s₀) (by positivity)
  set Lb := ∫ u, Lf u ∂ν + 1
  have hLb : 0 < Lb := by
    have : 0 ≤ ∫ u, Lf u ∂ν := integral_nonneg hL0
    linarith
  set Hb := ∫ u, Hf u ∂ν + 1
  set ε' := min (min 1 (s₀ / 4)) (η / (3 * Lb))
  have hε' : 0 < ε' := lt_min (lt_min one_pos (by positivity)) (by positivity)
  obtain ⟨δ, hδ, hpar⟩ := exists_param_tol hφm hT k hε'
  set N := max 1 ⌈((s₀ + 1) * J₀ / ε') ^ 2⌉₊
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set hx : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => eg u p.1 * inp σ φ k p.2 u
  set Q := range (k + 1) ×ˢ range (k + 1)
  refine ⟨fun n => S n ∩ (⋂ p ∈ Q, (devEvent mat tr σ φ k n (h2 p) δ)ᶜ) ∩
    (⋂ p ∈ Q, (devEvent mat tr σ φ k n (hx p) δ)ᶜ) ∩ (devEvent mat tr σ φ k n Lf 1)ᶜ ∩
    (devEvent mat tr σ φ k n Hf 1)ᶜ ∩ {_g | N ≤ n}, Hb,
    ((((hSr.inter (RateEvent.biInter Q fun p _ => hI.rateEvent hφm
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      (hT.mul_mem (hT.inp_mem p.1) (hT.inp_mem p.2)) hδ)).inter
      (RateEvent.biInter Q fun p _ => hI.rateEvent hφm ((measurable_eg k p.1).mul (measurable_inp hφm k p.2))
        (hT.mul_mem (hT.eg_mem p.1) (hT.inp_mem p.2)) hδ)).inter
      (hI.rateEvent hφm hLm hLT one_pos)).inter (hI.rateEvent hφm hHm hHT one_pos)).inter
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
    rw [← gsNrm_sq_eq_qF (cls mat tr) x (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspanX hC,
      Real.sqrt_sq h0]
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
  have henv' := fun i => henv (G i) an _ han (hsc i).1 (hsc i).2.1
  refine ⟨hgood n g hgS |>.1, fun i => (hlev i).2, fun i => ?_, ?_, ?_⟩
  · rw [funext (hcondF i)]
    exact (henv' i).1
  · refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) (by positivity)) hHavg
    simp only [hcondF]
    exact (henv' i).2.1
  · refine le_trans (mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => ?_) (by positivity))
      (b := (n : ℝ)⁻¹ * ∑ i, Lf (G i) * (η / Lb)) ?_
    · rw [condK_eq_smoothK]
      refine ((henv' i).2.2 a₀ s₀ (by linarith) (by linarith) (by linarith)).trans ?_
      exact mul_le_mul_of_nonneg_left (hsc i).2.2 (hL0 _)
    · rw [← sum_mul, ← mul_assoc]
      calc _ ≤ Lb * (η / Lb) := mul_le_mul_of_nonneg_right hLavg (by positivity)
        _ = η := by field_simp

end TensorEngine.Programs.Measurable
