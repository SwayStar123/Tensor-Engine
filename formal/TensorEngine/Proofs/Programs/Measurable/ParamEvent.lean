/- The test-specific event of the error split and its parameter error (P76 (5.30)–(5.34); gap G5a).

   For a Borel test F of the class at k + 1 reading only the window o of k's output, and η > 0, with q_* > 0: on the
   structural event intersected with the same-class Gram seeds (class windows) and the (opposite class of k) × (class
   of k) cross seeds G_t x̃_a (k's input window, which is the output window of t) at the tolerance of
   `exists_param_tol`, {P L_F ≤ μL_F + 1}, {P H_F ≤ μH_F + 1} over o, {m ≥ N_F} ((5.30)), and the weights near their
   limits (κ_a → 1, ω_k ω_U r_k / N → θ_k; eventually along the filter), the scales σ_i = s_n√(1 − ℓ_i) lie in
   [s_*/2, 2s_*] and ‖a_n − a_*‖ + |σ_i − s_*| ≤ η/L̄ ((5.32)–(5.33)), so the window average of |K_i − F_*(u_i)| is
   ≤ η by (4.14) ((5.34)); for a given order s the new-coordinate tests of the window rows are in L^(4s+4) with
   window-average moment of that order ≤ H̄ (4.13). The envelopes are taken at the window-o part of the prefix
   (`Design.mask`), so they read window o only, as the invariant requires (M1). On the window rows every opposite-class
   input is ω_U times its row-wise value, so the conditional mean is ⟪a_n, v(u_i)⟫ with a_n = (c_n, ω_U d_n). This is a
   rate event ((5.31), `exists_param_event`). The regressors and the smoothed test read window o only
   (`regVec_congr`, `Design.Adm.smoothStar`). -/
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

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}
  {D : Design mat tr σ φ θ}

variable (D) in
/-- The regressors (Y, U) of instruction k read only the window of k's output. -/
lemma regVec_congr {k : ℕ} (ν : Measure (Fin k → ℝ)) {u v : Fin k → ℝ}
    (h : ∀ j : Fin k, D.oOut j = D.oOut k → u j = v j) : regVec mat tr σ φ ν u = regVec mat tr σ φ ν v := by
  unfold regVec
  congr 1
  funext i
  cases i with
  | inl j =>
    exact D.adm_eg k j u v fun l hl => h l (hl.trans (D.oOut_eq (mem_retained_iff.1 j.2).2.1))
  | inr t =>
    exact D.adm_inp k t u v fun l hl => h l (hl.trans (D.oIn_opp (mem_retained_iff.1 t.2).2.1))

/-- A test at k + 1 reading the window of k's output reads the prefix through that window. -/
lemma Design.Adm.snoc_congr {k : ℕ} {f : (Fin (k + 1) → ℝ) → ℝ} (hf : D.Adm (D.oOut k) f) {u v : Fin k → ℝ}
    (h : ∀ j : Fin k, D.oOut j = D.oOut k → u j = v j) (y : ℝ) :
    f (Fin.snoc (α := fun _ => ℝ) u y) = f (Fin.snoc (α := fun _ => ℝ) v y) :=
  hf _ _ fun j hj => by
    cases j using Fin.lastCases with
    | last => simp
    | cast l =>
      simp only [Fin.snoc_castSucc]
      exact h l (by simpa using hj)

/-- F_* of a test reading the window of k's output reads that window. -/
lemma Design.Adm.smoothStar {k : ℕ} {f : (Fin (k + 1) → ℝ) → ℝ} (hf : D.Adm (D.oOut k) f)
    (ν : Measure (Fin k → ℝ)) : D.Adm (D.oOut k) (smoothStar mat tr σ φ θ ν f) := fun u v h => by
  simp only [Programs.Measurable.smoothStar, smoothK, regVec_congr D ν h, hf.snoc_congr h]

variable {T : (k : ℕ) → ((Fin k → ℝ) → ℝ) → Prop} (hφm : ∀ a, Measurable (φ a)) (hT : TestClass mat tr σ φ θ T)
include hφm hT

/-- **The test-specific event** (P76 (5.30)–(5.34)): for q_* > 0, a Borel test F of the class reading the window o
    of k's output, an order s and η > 0, rate events on which the prefix is good with leverages ≤ ½, the
    new-coordinate tests of the window rows are in L^(4s+4) with window-average moment of that order ≤ H̄, and the
    parameter error winAvg_(r(o)) |K_i − F_*(u_i)| is ≤ η. -/
theorem exists_param_event {k : ℕ} (hI : PrefixInvariant D T k)
    (hq : 0 < qStar mat tr σ φ (limLaw mat tr σ φ θ k)) {F : (Fin (k + 1) → ℝ) → ℝ} (hF : Measurable F)
    (hFT : T (k + 1) F) (hFa : D.Adm (D.oOut k) F) (s : ℕ) {η : ℝ} (hη : 0 < η) :
    ∃ (S : ∀ z, Set (Fin (D.N z) → Fin k → ℝ)) (Hb : ℝ), RateEvent D k S ∧ ∀ z, ∀ g ∈ S z,
      GoodPrefix mat tr (D.X z) (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) g ∧
      (∀ i, projU (GenX.xin (D.X z) (GenX.resGen mat tr (D.X z) k g))
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) i i ≤ 1 / 2) ∧
      (∀ i : Fin (D.N z), (i : ℕ) < D.r z (D.oOut k) →
        MemLp (condF mat tr (D.X z) (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
          (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) F g i) (4 * s + 4 : ℕ)
          (gaussianReal 0 1)) ∧
      winAvg (D.r z (D.oOut k)) (fun i => ∫ y, |condF mat tr (D.X z)
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) F g i y| ^ (4 * s + 4)
          ∂gaussianReal 0 1) ≤ Hb ∧
      winAvg (D.r z (D.oOut k)) (fun i => |condK mat tr (D.X z)
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (cls mat tr k))
        (retained mat tr σ φ (limLaw mat tr σ φ θ k) (oppClass mat tr k)) F g i
          - smoothStar mat tr σ φ θ (limLaw mat tr σ φ θ k) F (GenX.resGen mat tr (D.X z) k g i)|) ≤ η := by
  set ν := limLaw mat tr σ φ θ k
  set o := D.oOut k
  set SX := retained mat tr σ φ ν (cls mat tr k)
  set SU := retained mat tr σ φ ν (oppClass mat tr k)
  have hSU : ∀ t ∈ SU, cls mat tr t = oppClass mat tr k := fun t ht => (mem_retained_iff.1 ht).2.1
  obtain ⟨S, J₀, hSr, -, hgood⟩ := exists_struct_event hφm hT hI hq
  set a₀ := regCoef mat tr σ φ ν (cStar mat tr σ φ ν) (dStar mat tr σ φ θ ν)
  set s₀ := √(qStar mat tr σ φ ν)
  have hs₀ : 0 < s₀ := Real.sqrt_pos.2 hq
  set B := ‖a₀‖ + 1
  obtain ⟨Hf, Lf, hHm, hHT, hLm, hLT, hL0, henv⟩ := hT.envelope hF hFT (4 * s + 4) B (s₀ / 2) (2 * s₀) (by positivity)
  -- the envelopes at the window-o part of the prefix
  have hmask : ∀ u : Fin k → ℝ, ∀ j : Fin k, D.oOut j = o → D.mask o u j = u j := fun u j hj => by
    simp [Design.mask, hj]
  have henvm := henv.comp (D.mask o) (fun u y => hFa.snoc_congr (hmask u) y) fun u => regVec_congr D ν (hmask u)
  set Hm : (Fin k → ℝ) → ℝ := fun u => Hf (D.mask o u)
  set Lm : (Fin k → ℝ) → ℝ := fun u => Lf (D.mask o u)
  set Lb := ∫ u, Lm u ∂ν + 1
  have hLb : 0 < Lb := by
    have : 0 ≤ ∫ u, Lm u ∂ν := integral_nonneg fun u => hL0 _
    linarith
  set Hb := ∫ u, Hm u ∂ν + 1
  set ε' := min (min 1 (s₀ / 4)) (η / (3 * Lb))
  have hε' : 0 < ε' := lt_min (lt_min one_pos (by positivity)) (by positivity)
  obtain ⟨δ, hδ, hpar⟩ := exists_param_tol hφm hT k hε'
  -- the seed tolerance η₀: weights within η₀ of their limits and seeds within η₀ give Grams within δ
  set P := ∑ p ∈ range (k + 1) ×ˢ range (k + 1), (|popGram σ φ ν p.1 p.2| + |crossGram σ φ ν p.1 p.2|)
  have hP : ∀ a < k + 1, ∀ b < k + 1, |popGram σ φ ν a b| ≤ P ∧ |crossGram σ φ ν a b| ≤ P := fun a ha b hb => by
    have h := single_le_sum (f := fun p : ℕ × ℕ => |popGram σ φ ν p.1 p.2| + |crossGram σ φ ν p.1 p.2|)
      (fun _ _ => by positivity)
      (mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩ : (a, b) ∈ range (k + 1) ×ˢ range (k + 1))
    exact ⟨by linarith [abs_nonneg (crossGram σ φ ν a b)], by linarith [abs_nonneg (popGram σ φ ν a b)]⟩
  have hP0 : 0 ≤ P := sum_nonneg fun _ _ => by positivity
  set η₀ := min 1 (δ / (P + |θ k| + 2))
  have hη₀ : 0 < η₀ := lt_min one_pos (by positivity)
  have hη₀δ : η₀ * (P + |θ k| + 2) ≤ δ := by
    rw [← le_div_iff₀ (by positivity)]
    exact min_le_right _ _
  have hdsc : ∀ᶠ z in D.F, (∃ j < k, cls mat tr j = oppClass mat tr k) →
      |D.ω z (cls mat tr k) * D.ω z (oppClass mat tr k) * D.r z (D.oIn k) / D.N z - θ k| < η₀ := by
    by_cases hex : ∃ j < k, cls mat tr j = oppClass mat tr k
    · exact ((D.dscale k hex).eventually (Metric.ball_mem_nhds _ hη₀)).mono fun z hz _ => by
        simpa [Real.dist_eq, Design.oIn] using hz
    · exact Filter.Eventually.of_forall fun z h => absurd h hex
  set N := max 1 ⌈((s₀ + 1) * J₀ / ε') ^ 2⌉₊
  set h2 : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => inp σ φ k p.1 u * inp σ φ k p.2 u
  set hx : ℕ × ℕ → (Fin k → ℝ) → ℝ := fun p u => eg u p.1 * inp σ φ k p.2 u
  set Q := (range (k + 1) ×ˢ range (k + 1)).filter fun p => cls mat tr p.1 = cls mat tr p.2
  set Q' := (range (k + 1) ×ˢ range (k + 1)).filter fun p =>
    cls mat tr p.1 = oppClass mat tr k ∧ cls mat tr p.2 = cls mat tr k
  refine ⟨fun z => S z ∩ (⋂ p ∈ Q, (devEvent D k z (D.oIn p.1) (h2 p) η₀)ᶜ) ∩
    (⋂ p ∈ Q', (devEvent D k z (D.oIn k) (hx p) η₀)ᶜ) ∩ (devEvent D k z o Lm 1)ᶜ ∩
    (devEvent D k z o Hm 1)ᶜ ∩ {_g | N ≤ D.m z} ∩ {_g | (∀ a ∈ range (k + 1), |D.κ z a - 1| < η₀) ∧
      ((∃ j < k, cls mat tr j = oppClass mat tr k) →
        |D.ω z (cls mat tr k) * D.ω z (oppClass mat tr k) * D.r z (D.oIn k) / D.N z - θ k| < η₀)}, Hb,
    (((((hSr.inter (RateEvent.biInter Q fun p hp => hI.rateEvent (D.oIn p.1)
      ((measurable_inp hφm k p.1).mul (measurable_inp hφm k p.2))
      (hT.mul_mem (hT.inp_mem p.1) (hT.inp_mem p.2))
      ((D.adm_inp k p.1).mul (D.oIn_eq (mem_filter.1 hp).2 ▸ D.adm_inp k p.2)) hη₀)).inter
      (RateEvent.biInter Q' fun p hp => hI.rateEvent (D.oIn k) ((measurable_eg k p.1).mul (measurable_inp hφm k p.2))
        (hT.mul_mem (hT.eg_mem p.1) (hT.inp_mem p.2))
        ((D.oOut_opp (mem_filter.1 hp).2.1 ▸ D.adm_eg k p.1).mul (D.oIn_eq (mem_filter.1 hp).2.2 ▸ D.adm_inp k p.2))
        hη₀)).inter
      (hI.rateEvent o (hLm.comp (D.measurable_mask o)) (hT.comp_mem hLT _ (D.norm_mask_le o)) (D.adm_mask o Lf)
        one_pos)).inter
      (hI.rateEvent o (hHm.comp (D.measurable_mask o)) (hT.comp_mem hHT _ (D.norm_mask_le o)) (D.adm_mask o Hf)
        one_pos)).inter (rateEvent_ge D k N)).inter
      (rateEvent_of_eventually D k ((D.eventually_κ (k + 1) hη₀).and hdsc)), fun z g hg => ?_⟩
  obtain ⟨⟨⟨⟨⟨⟨hgS, hΓ⟩, hΞ⟩, hL⟩, hH⟩, hN⟩, hκ, hdz⟩ := hg
  obtain ⟨hgd, hlev⟩ := hgood z g hgS
  obtain ⟨hspanX, -, hC, hD, -, -⟩ := hgd
  have hNm : N ≤ D.N z := hN.trans ((D.m_le z o).trans (D.r_le z o))
  have hn : 0 < D.N z := D.N_pos z
  have hsn0 : 0 < √(D.N z : ℝ) := Real.sqrt_pos.2 (Nat.cast_pos.2 hn)
  set G := GenX.resGen mat tr (D.X z) k g
  set x := GenX.xin (D.X z) G
  set ωU := D.ω z (oppClass mat tr k)
  have hxU : ∀ i : Fin (D.N z), (i : ℕ) < D.r z o → ∀ t ∈ SU, x t i = ωU * inp σ φ k t (G i) :=
    fun i hi t ht => by simp [x, xin_opp z G (hSU t ht), hi, o, ωU]
  -- (5.33): the same-class Gram seeds and the cross seeds give the coefficients and the scale
  have hΓ' : ∀ a < k + 1, ∀ b < k + 1, cls mat tr a = cls mat tr b →
      |winAvg (D.r z (D.oIn a)) (fun i => h2 (a, b) (G i)) - ∫ u, h2 (a, b) u ∂ν| < η₀ := fun a ha b hb hc =>
    lt_of_not_mem_devEvent
      (Set.mem_iInter₂.1 hΓ (a, b) (mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 ha, mem_range.2 hb⟩, hc⟩))
  obtain ⟨ha, hsq⟩ := hpar (fun a b => ip (x a) (x b)) (fun t a => ωU * ip (GenX.colOf G t) (x a))
    (fun a ha b hb hc => ip_xin_close G hc (hP a ha b hb).1 (min_le_left _ _)
      (hη₀δ.trans' (mul_le_mul_of_nonneg_left (by linarith [abs_nonneg (θ k)]) hη₀.le))
      (hκ a (mem_range.2 ha)) (hΓ' a ha b hb hc))
    fun t ht a ha hct hca => by
      have hex : ∃ j < k, cls mat tr j = oppClass mat tr k := ⟨t, lt_of_le_of_ne (Nat.lt_succ_iff.1 ht)
        fun h => ((GenX.cls_eq_opp_iff mat tr).1 (h ▸ hct)).2 rfl, hct⟩
      have hw := lt_of_not_mem_devEvent (Set.mem_iInter₂.1 hΞ (t, a)
        (mem_filter.2 ⟨mem_product.2 ⟨mem_range.2 ht, mem_range.2 ha⟩, hct, hca⟩))
      rw [D.ip_colOf z G t a, D.oIn_eq hca, hca, show ∀ c d e : ℝ, ωU * (c * d / D.N z * e)
        = c * ωU * d / D.N z * e from fun c d e => by ring]
      exact abs_mul_sub_mul_lt le_rfl (hP t ht a ha).2 (min_le_left _ _)
        (hη₀δ.trans' (mul_le_mul_of_nonneg_left (by linarith) hη₀.le)) (hdz hex)
        (by simpa only [hx, crossGram] using hw)
  rw [← regCoefN_eq_coefF] at ha
  have hsn : gsNrm (cls mat tr) x k = √(qF SX k fun a b => ip (x a) (x b)) := by
    have h0 : 0 ≤ gsNrm (cls mat tr) x k := Real.sqrt_nonneg _
    rw [← gsNrm_sq_eq_qF (cls mat tr) x (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspanX hC,
      Real.sqrt_sq h0]
  have hε1 : ε' ≤ 1 := (min_le_left _ _).trans (min_le_left _ _)
  have hε2 : ε' ≤ s₀ / 4 := (min_le_left _ _).trans (min_le_right _ _)
  have hε3 : ε' ≤ η / (3 * Lb) := min_le_right _ _
  have hX : (s₀ + 1) * J₀ / ε' ≤ √(D.N z : ℝ) := by
    refine (le_abs_self _).trans ?_
    rw [← Real.sqrt_sq_eq_abs]
    exact Real.sqrt_le_sqrt ((Nat.le_ceil _).trans (by exact_mod_cast le_of_max_le_right hNm))
  have hJ : (s₀ + 1) * (J₀ / √(D.N z : ℝ)) ≤ ε' := by
    rw [← mul_div_assoc, div_le_iff₀ hsn0]
    rw [div_le_iff₀ hε'] at hX
    linarith
  set an := regCoefN mat tr σ φ ν (D.X z) ωU g
  have han : ‖an‖ ≤ B := by
    have := norm_le_norm_add_norm_sub' an a₀
    linarith
  have hsc : ∀ i, s₀ / 2 ≤ condScale mat tr (D.X z) SU g i ∧ condScale mat tr (D.X z) SU g i ≤ 2 * s₀ ∧
      ‖an - a₀‖ + |condScale mat tr (D.X z) SU g i - s₀| ≤ η / Lb := fun i => by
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
        _ ≤ (s₀ + 1) * (J₀ / √(D.N z : ℝ)) := mul_le_mul_of_nonneg_left hℓ (by positivity)
        _ ≤ ε' := hJ
    have hcs : |condScale mat tr (D.X z) SU g i - s₀| ≤ 2 * ε' := by
      change |gsNrm (cls mat tr) x k * √(1 - projU x SU i i) - s₀| ≤ _
      linarith
    have h3 : 3 * ε' * Lb ≤ η := by
      rw [le_div_iff₀ (by positivity)] at hε3
      linarith
    refine ⟨by linarith [neg_abs_le (condScale mat tr (D.X z) SU g i - s₀)],
      by linarith [le_abs_self (condScale mat tr (D.X z) SU g i - s₀)], ?_⟩
    rw [le_div_iff₀ hLb]
    have : ‖an - a₀‖ < ε' := ha
    nlinarith
  have hcondF : ∀ i : Fin (D.N z), (i : ℕ) < D.r z o → ∀ y, condF mat tr (D.X z) SX SU F g i y
      = F (Fin.snoc (α := fun _ => ℝ) (G i) (⟪an, regVec mat tr σ φ ν (G i)⟫
        + condScale mat tr (D.X z) SU g i * y)) := fun i hi y => by
    simp only [condF]
    rw [condMean_eq_inner (hxU i hi)]
  have hHavg : winAvg (D.r z o) (fun i => Hm (G i)) ≤ Hb := by
    have h := lt_of_not_mem_devEvent hH
    linarith [le_abs_self (winAvg (D.r z o) (fun i => Hm (G i)) - ∫ u, Hm u ∂ν)]
  have hLavg : winAvg (D.r z o) (fun i => Lm (G i)) ≤ Lb := by
    have h := lt_of_not_mem_devEvent hL
    linarith [le_abs_self (winAvg (D.r z o) (fun i => Lm (G i)) - ∫ u, Lm u ∂ν)]
  have henv' := fun i => henvm (G i) an _ han (hsc i).1 (hsc i).2.1
  refine ⟨hgood z g hgS |>.1, fun i => (hlev i).2, fun i hi => ?_, ?_, ?_⟩
  · rw [funext (hcondF i hi)]
    exact (henv' i).1
  · refine le_trans (winAvg_mono _ fun i hi => ?_) hHavg
    simp only [hcondF i hi]
    exact (henv' i).2.1
  · refine le_trans (winAvg_mono _ fun i hi => ?_) (b := winAvg (D.r z o) fun i => Lm (G i) * (η / Lb)) ?_
    · rw [condK_eq_smoothK _ (hxU i hi)]
      refine ((henv' i).2.2 a₀ s₀ (by linarith) (by linarith) (by linarith)).trans ?_
      exact mul_le_mul_of_nonneg_left (hsc i).2.2 (hL0 _)
    · rw [winAvg_mul_const]
      calc _ ≤ Lb * (η / Lb) := mul_le_mul_of_nonneg_right hLavg (by positivity)
        _ = η := by field_simp

end TensorEngine.Programs.Measurable
