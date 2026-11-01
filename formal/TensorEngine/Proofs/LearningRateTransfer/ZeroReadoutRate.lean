/- Quantitative transfer for the Gaussian-hidden zero-readout nonlinear witness. -/
import TensorEngine.Proofs.LearningRateTransfer
import TensorEngine.Proofs.LearningRateTransfer.ZeroReadoutGaussian
import TensorEngine.Proofs.RatesGeneral.Master
import TensorEngine.Proofs.RatesGeneral.TrainPL

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.ZeroReadout

open Programs Programs.GenX RatesGen

private lemma init_regular (Θ : ℝ) : ∃ cφ cψ : ℕ → QC,
    PhiReg initPhi cφ Θ 7 ∧ PhiReg initPsi cψ Θ 7 := by
  obtain ⟨La, hLa, ha⟩ := lip_tanh
  obtain ⟨Ld, hLd, hd⟩ := lip_dtanh
  let κa := max 1 La
  let κd := max 1 Ld
  have ha' : ∀ x y, |Real.tanh x - Real.tanh y| ≤ κa * |x - y| := fun x y =>
    (ha x y).trans (mul_le_mul_of_nonneg_right (le_max_right _ _) (abs_nonneg _))
  have hd' : ∀ x y, |tanhDerivative x - tanhDerivative y| ≤ κd * |x - y| := fun x y =>
    (hd x y).trans (mul_le_mul_of_nonneg_right (le_max_right _ _) (abs_nonneg _))
  have ha0 : |Real.tanh 0| ≤ κa := by simpa using (show (0 : ℝ) ≤ κa from le_trans zero_le_one (le_max_left _ _))
  have hd0 : |tanhDerivative 0| ≤ κd := by simp [tanhDerivative, κd]
  have hl : ∀ x y : ℝ, |(x - 1) - (y - 1)| ≤ 1 * |x - y| := by intro x y; simp
  have hl0 : |(0 : ℝ) - 1| ≤ 1 := by norm_num
  let ca := qLip κa qCoord
  let cd := qLip κd qCoord
  let cl := qLip 1 (qPar Θ)
  let delta := qMul (qMul cl qCoord) cd
  let hnew := qLip κa (qAdd qCoord (qMul qCoord cd))
  let vnew := qAdd qCoord (qMul cl ca)
  let wnew := qAdd qCoord (qMul (qMul (qMul (qPar Θ) cl) qCoord) cd)
  have hp : ∀ a, ∃ c : QC, ∀ m₀ : Fin a → ℝ, ‖m₀‖ ≤ Θ → QPL (fun m u => initPhi a m u) m₀ c := by
    intro a
    by_cases h3 : a = 3
    · refine ⟨qLip κa qCoord, fun m₀ hm => ?_⟩
      simpa [initPhi, mlpPhi, h3] using (QPL.eg (θ₀ := m₀) 0).comp_lip1 ha' ha0
    by_cases h5 : a = 5
    · refine ⟨delta, fun m₀ hm => ?_⟩
      simpa [initPhi, mlpPhi, h3, h5] using
        (((qpl_read 4 hm).comp_lip1 hl hl0).mul (QPL.eg 2)).mul ((QPL.eg 3).comp_lip1 hd' hd0)
    by_cases h6 : a = 6
    · refine ⟨hnew, fun m₀ hm => ?_⟩
      simpa [initPhi, mlpPhi, h3, h5, h6, hbarNew] using
        ((QPL.eg (θ₀ := m₀) 0).sub ((QPL.eg 5).mul ((QPL.eg 0).comp_lip1 hd' hd0))).comp_lip1 ha' ha0
    · refine ⟨⟨1, 0, 0⟩, fun m₀ hm => ?_⟩
      simpa [initPhi, mlpPhi, h3, h5, h6] using (QPL.const (θ₀ := m₀) (by norm_num : |(1 : ℝ)| ≤ 1) 0 0)
  have hq : ∀ a, ∃ c : QC, ∀ m₀ : Fin a → ℝ, ‖m₀‖ ≤ Θ → QPL (fun m u => initPsi a m u) m₀ c := by
    intro a
    by_cases h4 : a = 4
    · refine ⟨qMul qCoord ca, fun m₀ hm => ?_⟩
      simpa [initPsi, mlpPsi, h4] using (QPL.eg (θ₀ := m₀) 2).mul ((QPL.eg 3).comp_lip1 ha' ha0)
    by_cases h5 : a = 5
    · refine ⟨qMul delta delta, fun m₀ hm => ?_⟩
      have hh := (((qpl_read 4 hm).comp_lip1 hl hl0).mul (QPL.eg 2)).mul ((QPL.eg 3).comp_lip1 hd' hd0)
      simpa [initPsi, mlpPsi, h4, h5] using hh.mul hh
    by_cases h6 : a = 6
    · refine ⟨qMul ca hnew, fun m₀ hm => ?_⟩
      simpa [initPsi, mlpPsi, h4, h5, h6, hbarNew] using
        ((QPL.eg (θ₀ := m₀) 0).comp_lip1 ha' ha0).mul
          (((QPL.eg 0).sub ((QPL.eg 5).mul ((QPL.eg 0).comp_lip1 hd' hd0))).comp_lip1 ha' ha0)
    by_cases h7 : a = 7
    · refine ⟨qMul vnew (qLip κa wnew), fun m₀ hm => ?_⟩
      simpa [initPsi, mlpPsi, h4, h5, h6, h7] using
        ((QPL.eg (θ₀ := m₀) 2).sub (((qpl_read 4 hm).comp_lip1 hl hl0).mul ((QPL.eg 3).comp_lip1 ha' ha0))).mul
          (((QPL.eg 6).sub ((((qpl_read 6 hm).mul ((qpl_read 4 hm).comp_lip1 hl hl0)).mul (QPL.eg 2)).mul
            ((QPL.eg 3).comp_lip1 hd' hd0))).comp_lip1 ha' ha0)
    · refine ⟨⟨0, 0, 0⟩, fun m₀ hm => ?_⟩
      simpa [initPsi, mlpPsi, h4, h5, h6, h7] using (QPL.const (θ₀ := m₀) (by norm_num : |(0 : ℝ)| ≤ 0) 0 0)
  choose cφ hcφ using hp
  choose cψ hcψ using hq
  exact ⟨cφ, cψ, fun a _ m₀ hm => hcφ a m₀ hm, fun a _ m₀ hm => hcψ a m₀ hm⟩

private lemma init_pivot_bound : ∃ lam : ℝ, 0 < lam ∧ ∀ u < 7,
    PivotOK lam (cholRec (cls mlpMat mlpTr)
      (gramG mlpMat mlpTr (fun _ => 1) initPhi u
        (thetaStarG mlpMat mlpTr (fun _ => 1) initPhi initPsi 7 u)) u u) (usedLater mlpMat 7 u) := by
  classical
  let p : Fin 7 → ℝ := fun i => cholRec (cls mlpMat mlpTr)
    (gramG mlpMat mlpTr (fun _ => 1) initPhi i
      (thetaStarG mlpMat mlpTr (fun _ => 1) initPhi initPsi 7 i)) i i
  have hp : ∀ i, 0 ≤ p i := by intro i; unfold p; rw [cholRec_diag]; exact Real.sqrt_nonneg _
  let f : Fin 7 → ℝ := fun i => if p i = 0 then 1 else p i
  have hf : ∀ i, 0 < f i := by
    intro i
    by_cases hi : p i = 0
    · simp [f, hi]
    · simpa [f, hi] using lt_of_le_of_ne (hp i) (Ne.symm hi)
  refine ⟨univ.inf' univ_nonempty f, (Finset.lt_inf'_iff univ_nonempty).mpr (fun i _ => hf i), ?_⟩
  intro u hu
  let i : Fin 7 := ⟨u, hu⟩
  have hb := Finset.inf'_le f (mem_univ i)
  change PivotOK _ (p i) _
  constructor
  · rintro ⟨j, hj, hmat⟩
    have hne : p i ≠ 0 := init_nondegenerate u j (mem_Ioo.mp hj).1 (mem_Ioo.mp hj).2 hmat.symm
    simpa only [f, ite_eq_right hne] using hb
  · by_cases hi : p i = 0
    · exact Or.inl hi
    · exact Or.inr (by simpa only [f, ite_eq_right hi] using hb)

/-- An unconditional finite-width tail bound for the executed tanh hidden-feature moment. -/
theorem gaussianMoment_rate : ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
    ∀ n : ℕ, 1 ≤ n → ∀ ε : ℝ, 0 < ε →
      matsLaw 5 n {Ws | ε ≤ |gaussianMoment n Ws - limitMoment|} ≤
        ENNReal.ofReal (A / (n * ε ^ 2) + B / n) := by
  obtain ⟨lam, hlam, hpiv⟩ := init_pivot_bound
  let Θ := ‖initTheta‖
  obtain ⟨cφ, cψ, hφ, hψ⟩ := init_regular Θ
  have hΘ : ∀ s t q, |initTheta s t q| ≤ Θ := fun s t q => by
    exact (norm_le_pi_norm (initTheta s t) q).trans
      ((norm_le_pi_norm (initTheta s) t).trans (norm_le_pi_norm initTheta s))
  obtain ⟨L, p, hpl⟩ := ((plx_coord (3 : Fin 7)).comp lip_tanh).pl
  let Lf := 2 * (|(fun u : Fin 7 → ℝ => Real.tanh (u 3)) 0| + |L|) * |L|
  let pf := 2 * p + 1
  have h0 : |(fun u : Fin 7 → ℝ => Real.tanh (u 3) ^ 2) 0| ≤ Lf := by
    simp only [Pi.zero_apply, Real.tanh_zero, zero_pow (by decide : 2 ≠ 0), abs_zero]
    unfold Lf
    positivity
  let R := rTest (fun _ => 1) cφ cψ lam Θ (cMax (cls mlpMat mlpTr) 7) 7 Lf pf
  have hm := (netsor_master_rate mlpMat mlpTr (fun _ => 1) initPhi initPsi 7 cφ cψ lam Θ
    hφ hψ hlam hpiv hΘ).1 (fun u => Real.tanh (u 3) ^ 2) Lf pf hpl.sq h0
  refine ⟨|R.A|, |R.B|, abs_nonneg _, abs_nonneg _, ?_⟩
  intro n hn ε hε
  have hh : matsLaw 5 n {Ws | ε ≤ |gaussianMoment n Ws - limitMoment|} ≤
      ENNReal.ofReal (R.A / (n * ε ^ 2) + R.B / n) := by
    simp only [gaussianMoment, featureMoment, gaussianU, net_h2, limitMoment]
    simpa only [mlpG, init_row3] using hm n hn ε hε
  apply hh.trans
  apply ENNReal.ofReal_le_ofReal
  gcongr
  · exact le_abs_self _
  · exact le_abs_self _

/-- Uniform `n⁻¹/²` loss tails on every bounded base-LR set, with arbitrary hidden-group rates. -/
theorem gaussianLoss_uniform_rate (rateU rateW : ℕ → ℝ → ℝ) {H : ℝ} (hH : 0 ≤ H) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ ∀ n : ℕ, 1 ≤ n → ∀ ε : ℝ, 0 < ε →
      matsLaw 5 n {Ws | ∃ η : ℝ, |η| ≤ H ∧
        ε ≤ |gaussianLoss rateU rateW n Ws η - (η * limitMoment - 1) ^ 2 / 2|} ≤
          ENNReal.ofReal (A / (n * ε ^ 2) + B / n) := by
  obtain ⟨A, B, hA, hB, hrate⟩ := gaussianMoment_rate
  let C := H * (H + 1) + 1
  have hC : 0 < C := by dsimp [C]; positivity
  refine ⟨A * C ^ 2, B, by positivity, hB, ?_⟩
  intro n hn ε hε
  have hsub : {Ws | ∃ η : ℝ, |η| ≤ H ∧
      ε ≤ |gaussianLoss rateU rateW n Ws η - (η * limitMoment - 1) ^ 2 / 2|} ⊆
      {Ws | ε / C ≤ |gaussianMoment n Ws - limitMoment|} := by
    rintro Ws ⟨η, hη, herr⟩
    apply (div_le_iff₀ hC).mpr
    have hb := gaussianLoss_error_bound rateU rateW n Ws hH hη
    dsimp [C]
    nlinarith [abs_nonneg (gaussianMoment n Ws - limitMoment)]
  refine (measure_mono hsub).trans ((hrate n hn (ε / C) (by positivity)).trans_eq ?_)
  congr 1
  field_simp

/-- Every global argmin has `n⁻¹/²` tails. The constants depend on the Gaussian feature law only. -/
theorem gaussian_any_argmin_rate : ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
    ∀ (rateU rateW : ℕ → ℝ → ℝ) (η : Programs.InProb.RV 5),
      (∀ n Ws a, gaussianLoss rateU rateW n Ws (η n Ws) ≤ gaussianLoss rateU rateW n Ws a) →
      ∀ n : ℕ, 1 ≤ n → ∀ ε : ℝ, 0 < ε →
        matsLaw 5 n {Ws | ε ≤ |η n Ws - limitMoment⁻¹|} ≤
          ENNReal.ofReal (A / (n * ε ^ 2) + B / n) := by
  obtain ⟨A, B, hA, hB, hrate⟩ := gaussianMoment_rate
  have hq := limitMoment_pos
  refine ⟨4 * A / limitMoment ^ 4, 4 * A / limitMoment ^ 2 + 2 * B,
    by positivity, by positivity, ?_⟩
  intro rateU rateW η harg n hn ε hε
  let E1 : Set (Idx 5 n → ℝ) := {Ws | limitMoment / 2 ≤ |gaussianMoment n Ws - limitMoment|}
  let E2 : Set (Idx 5 n → ℝ) := {Ws | ε * limitMoment ^ 2 / 2 ≤ |gaussianMoment n Ws - limitMoment|}
  have hsub : {Ws | ε ≤ |η n Ws - limitMoment⁻¹|} ⊆ E1 ∪ E2 := by
    intro Ws hbad
    by_contra h
    have hh : ¬ Ws ∈ E1 ∧ ¬ Ws ∈ E2 := by simpa only [Set.mem_union, not_or] using h
    have hs : |gaussianMoment n Ws - limitMoment| < limitMoment / 2 := lt_of_not_ge hh.1
    have hs' : |gaussianMoment n Ws - limitMoment| < ε * limitMoment ^ 2 / 2 := lt_of_not_ge hh.2
    have hpos : 0 < gaussianMoment n Ws := by linarith [(abs_lt.mp hs).1]
    change ε ≤ |η n Ws - limitMoment⁻¹| at hbad
    rw [gaussian_argmin_eq rateU rateW n Ws (η n Ws) hpos (harg n Ws)] at hbad
    have hb := inv_bad_subset hq hε hbad
    exact (not_le_of_gt (lt_min hs hs')) hb
  calc
    _ ≤ matsLaw 5 n (E1 ∪ E2) := measure_mono hsub
    _ ≤ matsLaw 5 n E1 + matsLaw 5 n E2 := measure_union_le _ _
    _ ≤ ENNReal.ofReal (A / (n * (limitMoment / 2) ^ 2) + B / n) +
        ENNReal.ofReal (A / (n * (ε * limitMoment ^ 2 / 2) ^ 2) + B / n) :=
      add_le_add (hrate n hn _ (by positivity)) (hrate n hn _ (by positivity))
    _ = _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      congr 1
      field_simp
      ring

/-- Every compact minimizer also has `n⁻¹/²` tails when the limiting minimizer lies in the interval. -/
theorem gaussian_compact_argmin_rate : ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧
    ∀ (rateU rateW : ℕ → ℝ → ℝ) {a b : ℝ}, limitMoment⁻¹ ∈ Set.Icc a b →
      ∀ (η : Programs.InProb.RV 5),
        (∀ n Ws, IsArgminOn (gaussianLoss rateU rateW n Ws) a b (η n Ws)) →
      ∀ n : ℕ, 1 ≤ n → ∀ ε : ℝ, 0 < ε →
        matsLaw 5 n {Ws | ε ≤ |η n Ws - limitMoment⁻¹|} ≤
          ENNReal.ofReal (A / (n * ε ^ 2) + B / n) := by
  obtain ⟨A, B, hA, hB, hrate⟩ := gaussianMoment_rate
  have hq := limitMoment_pos
  refine ⟨16 * A / limitMoment ^ 4, 4 * A / limitMoment ^ 2 + 2 * B,
    by positivity, by positivity, ?_⟩
  intro rateU rateW a b hab η harg n hn ε hε
  let E1 : Set (Idx 5 n → ℝ) := {Ws | limitMoment / 2 ≤ |gaussianMoment n Ws - limitMoment|}
  let E2 : Set (Idx 5 n → ℝ) := {Ws | ε * limitMoment ^ 2 / 4 ≤ |gaussianMoment n Ws - limitMoment|}
  have hsub : {Ws | ε ≤ |η n Ws - limitMoment⁻¹|} ⊆ E1 ∪ E2 := by
    intro Ws hbad
    by_contra h
    have hh : ¬ Ws ∈ E1 ∧ ¬ Ws ∈ E2 := by simpa only [Set.mem_union, not_or] using h
    have hs : |gaussianMoment n Ws - limitMoment| < limitMoment / 2 := lt_of_not_ge hh.1
    have hs' : |gaussianMoment n Ws - limitMoment| < ε * limitMoment ^ 2 / 4 := lt_of_not_ge hh.2
    have hpos : limitMoment / 2 < gaussianMoment n Ws := by linarith [(abs_lt.mp hs).1]
    have hnpos : 0 < gaussianMoment n Ws := by linarith
    change ε ≤ |η n Ws - limitMoment⁻¹| at hbad
    have hmin := (harg n Ws).2 limitMoment⁻¹ hab
    simp only [gaussianLoss_eq] at hmin
    have ha : |η n Ws * gaussianMoment n Ws - 1| ≤
        |limitMoment⁻¹ * gaussianMoment n Ws - 1| := by
      nlinarith [sq_abs (η n Ws * gaussianMoment n Ws - 1),
        sq_abs (limitMoment⁻¹ * gaussianMoment n Ws - 1),
        abs_nonneg (η n Ws * gaussianMoment n Ws - 1),
        abs_nonneg (limitMoment⁻¹ * gaussianMoment n Ws - 1)]
    have ht : |η n Ws - limitMoment⁻¹| * gaussianMoment n Ws ≤
        2 * |limitMoment⁻¹ * gaussianMoment n Ws - 1| := by
      have htri := abs_sub_le (η n Ws * gaussianMoment n Ws - 1) 0
        (limitMoment⁻¹ * gaussianMoment n Ws - 1)
      have he : (η n Ws * gaussianMoment n Ws - 1) -
          (limitMoment⁻¹ * gaussianMoment n Ws - 1) =
          (η n Ws - limitMoment⁻¹) * gaussianMoment n Ws := by ring
      rw [he, abs_mul, abs_of_pos hnpos] at htri
      simp only [sub_zero, zero_sub, abs_neg] at htri
      linarith
    have he : limitMoment * |limitMoment⁻¹ * gaussianMoment n Ws - 1| =
        |gaussianMoment n Ws - limitMoment| := by
      calc
        _ = |limitMoment * (limitMoment⁻¹ * gaussianMoment n Ws - 1)| := by
          rw [abs_mul, abs_of_pos hq]
        _ = _ := by congr 1; field_simp
    have ht' := mul_le_mul_of_nonneg_left ht hq.le
    rw [show limitMoment * (2 * |limitMoment⁻¹ * gaussianMoment n Ws - 1|) =
      2 * (limitMoment * |limitMoment⁻¹ * gaussianMoment n Ws - 1|) by ring, he] at ht'
    have hlo : ε * (limitMoment / 2) < |η n Ws - limitMoment⁻¹| * gaussianMoment n Ws :=
      (mul_lt_mul_of_pos_left hpos hε).trans_le (mul_le_mul_of_nonneg_right hbad hnpos.le)
    have hlo' := mul_lt_mul_of_pos_left hlo hq
    nlinarith
  calc
    _ ≤ matsLaw 5 n (E1 ∪ E2) := measure_mono hsub
    _ ≤ matsLaw 5 n E1 + matsLaw 5 n E2 := measure_union_le _ _
    _ ≤ ENNReal.ofReal (A / (n * (limitMoment / 2) ^ 2) + B / n) +
        ENNReal.ofReal (A / (n * (ε * limitMoment ^ 2 / 4) ^ 2) + B / n) :=
      add_le_add (hrate n hn _ (by positivity)) (hrate n hn _ (by positivity))
    _ = _ := by
      rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
      congr 1
      field_simp
      ring

/-- The explicit measurable constrained optimizer. -/
def gaussianCompactOptimal (a b : ℝ) (n : ℕ) (Ws : Idx 5 n → ℝ) : ℝ :=
  max a (min b (gaussianOptimal n Ws))

/-- All compact-argmin hypotheses have a measurable witness, including at zero-feature samples. -/
theorem gaussianCompactOptimal_spec (rateU rateW : ℕ → ℝ → ℝ) {a b : ℝ} (hab : a ≤ b) :
    (∀ n, Measurable (gaussianCompactOptimal a b n)) ∧
    (∀ n Ws, IsArgminOn (gaussianLoss rateU rateW n Ws) a b (gaussianCompactOptimal a b n Ws)) := by
  constructor
  · intro n
    exact measurable_const.max (measurable_const.min (gaussian_witness.1 n))
  · intro n Ws
    refine ⟨⟨le_max_left _ _, max_le hab (min_le_left _ _)⟩, ?_⟩
    intro x hx
    simp only [gaussianLoss_eq, gaussianCompactOptimal, gaussianOptimal]
    let q := gaussianMoment n Ws
    by_cases hq : q = 0
    · change (max a (min b q⁻¹) * q - 1) ^ 2 / 2 ≤ (x * q - 1) ^ 2 / 2
      simp [hq]
    have he (z : ℝ) : (z * q - 1) ^ 2 / 2 = (q ^ 2 / 2) * (z - q⁻¹) ^ 2 := by
      field_simp
    change (max a (min b q⁻¹) * q - 1) ^ 2 / 2 ≤ (x * q - 1) ^ 2 / 2
    rw [he, he]
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    by_cases ha : q⁻¹ ≤ a
    · rw [min_eq_right (ha.trans hab), max_eq_left ha]
      exact pow_le_pow_left₀ (sub_nonneg.mpr ha) (sub_le_sub_right hx.1 _) 2
    by_cases hb : b ≤ q⁻¹
    · rw [min_eq_left hb, max_eq_right hab, sub_sq_comm b, sub_sq_comm x]
      exact pow_le_pow_left₀ (sub_nonneg.mpr hb) (sub_le_sub_left hx.2 _) 2
    · rw [min_eq_right (le_of_not_ge hb), max_eq_right (le_of_not_ge ha), sub_self, zero_pow (by decide : 2 ≠ 0)]
      exact sq_nonneg _

/-- The requested fourth-root argmin bound, instantiated on the executed nonlinear loss with no
    `UniformError` assumption. The interval contains the positive limiting minimizer. -/
theorem gaussian_compact_argmin_fourth_root (rateU rateW : ℕ → ℝ → ℝ) {a b : ℝ}
    (hab : limitMoment⁻¹ ∈ Set.Icc a b) (η : Programs.InProb.RV 5)
    (harg : ∀ n Ws, IsArgminOn (gaussianLoss rateU rateW n Ws) a b (η n Ws)) :
    ∃ A B : ℝ, 0 ≤ A ∧ 0 ≤ B ∧ ∀ n : ℕ, 1 ≤ n → ∀ C : ℝ, 0 < C →
      matsLaw 5 n {Ws | Real.sqrt (4 * C / limitMoment ^ 2) / (n : ℝ) ^ (1 / 4 : ℝ) <
        |η n Ws - limitMoment⁻¹|} ≤ ENNReal.ofReal (A / C ^ 2 + B / n) := by
  let H := |a| + |b|
  have hH : 0 ≤ H := add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hxH : ∀ x ∈ Set.Icc a b, |x| ≤ H := by
    intro x hx
    apply abs_le.mpr
    constructor
    · dsimp [H]
      linarith [neg_abs_le a, abs_nonneg b, hx.1]
    · dsimp [H]
      linarith [le_abs_self b, abs_nonneg a, hx.2]
  obtain ⟨A, B, hA, hB, hrate⟩ := gaussianLoss_uniform_rate rateU rateW hH
  refine ⟨A, B, hA, hB, ?_⟩
  intro n hn C hC
  have hnpos : 0 < (n : ℝ) := by exact_mod_cast hn
  have hsqrt : 0 < Real.sqrt n := Real.sqrt_pos.mpr hnpos
  have hq := limitMoment_pos
  have hgrowth : ∀ x ∈ Set.Icc a b, (limitMoment ^ 2 / 2) * |x - limitMoment⁻¹| ^ 2 ≤
      (x * limitMoment - 1) ^ 2 / 2 - (limitMoment⁻¹ * limitMoment - 1) ^ 2 / 2 := by
    intro x _
    rw [inv_mul_cancel₀ hq.ne']
    simpa using (gaussian_witness.2.2.1 x).ge
  have hsub : {Ws | Real.sqrt (4 * C / limitMoment ^ 2) / (n : ℝ) ^ (1 / 4 : ℝ) <
      |η n Ws - limitMoment⁻¹|} ⊆ {Ws | ∃ x : ℝ, |x| ≤ H ∧
      C / Real.sqrt n ≤ |gaussianLoss rateU rateW n Ws x - (x * limitMoment - 1) ^ 2 / 2|} := by
    intro Ws hbad
    by_contra h
    have herr : UniformError (gaussianLoss rateU rateW n Ws)
        (fun x => (x * limitMoment - 1) ^ 2 / 2) a b (C / Real.sqrt n) := by
      intro x hx
      by_contra he
      apply h
      exact ⟨x, hxH x hx, (lt_of_not_ge he).le⟩
    have hh := argmin_fourth_root_rate (gaussianLoss rateU rateW n Ws)
      (fun x => (x * limitMoment - 1) ^ 2 / 2) a b limitMoment⁻¹ (η n Ws) C
      (limitMoment ^ 2 / 2) n hnpos (by positivity) hC.le hab (harg n Ws) hgrowth herr
    have he : 2 * C / (limitMoment ^ 2 / 2) = 4 * C / limitMoment ^ 2 := by ring
    rw [he] at hh
    exact not_lt_of_ge hh hbad
  refine (measure_mono hsub).trans ((hrate n hn (C / Real.sqrt n) (by positivity)).trans_eq ?_)
  congr 1
  have hs := Real.sq_sqrt hnpos.le
  field_simp
  nlinarith

end TensorEngine.LearningRateTransfer.ZeroReadout

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianMoment_rate

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianLoss_uniform_rate
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussian_any_argmin_rate

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussian_compact_argmin_fourth_root

#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussianCompactOptimal_spec
#print axioms TensorEngine.LearningRateTransfer.ZeroReadout.gaussian_compact_argmin_rate
