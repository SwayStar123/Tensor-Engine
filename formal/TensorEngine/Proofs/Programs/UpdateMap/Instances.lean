/- Regularity and forms of the standard update maps at the μP rates. -/
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt
import TensorEngine.OpsReal.Updates
import TensorEngine.Proofs.AdamSde.Tie
import TensorEngine.Proofs.Programs.Adam.AdamMap
import TensorEngine.Proofs.Programs.Adam.Defs
import TensorEngine.Proofs.Programs.Training.Defs
import TensorEngine.Proofs.Programs.UpdateMap

noncomputable section

open Asymptotics Filter Topology

namespace TensorEngine.Programs

/-- A linear filter of the gradient history uses only diagonal factor pairs. -/
private def linearMat_spanForm (t B : ℕ) (c η : ℝ) (a : (s : ℕ) → Fin (s + 1) → ℝ) :
    MatMap.SpanForm (fun n t' W G i j => c * W i j - η / Real.sqrt n *
      ∑ s, a t' s * G s i j) B t where
  c := c
  K p q _ := if q = p then -η * a t p.1 else 0
  eq n W d h := by
    funext i j
    have hsum : (∑ p : Factor t B, ∑ q : Factor t B,
        (if q = p then -η * a t p.1 else 0) * d p i * h q j) =
        -η * (∑ s, a t s * ∑ b, d (s, b) i * h (s, b) j) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      rw [Fintype.sum_prod_type, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro s _
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro b _
      ring
    simp only [outerHist, hsum]
    ring

/-- SGD's constant-coefficient span form. -/
def sgdMat_spanForm (η : ℝ) (B t : ℕ) : (sgdMat η).SpanForm B t where
  c := 1
  K := (linearMat_spanForm t B 1 η (fun u s => if s = Fin.last u then 1 else 0)).K
  eq n W d h := by
    unfold sgdMat
    simpa [linearMat_spanForm, ite_mul] using
      (linearMat_spanForm t B 1 η (fun u s => if s = Fin.last u then 1 else 0)).eq n W d h

/-- Heavy ball with decoupled decay has a constant-coefficient span form. -/
def heavyBallMat_spanForm (η β wd : ℝ) (B t : ℕ) : (heavyBallMat η β wd).SpanForm B t where
  c := 1 - η * wd
  K := (linearMat_spanForm t B (1 - η * wd) η (fun u s => β ^ (u - (s : ℕ)))).K
  eq n W d h := by
    exact (linearMat_spanForm t B (1 - η * wd) η (fun u s => β ^ (u - (s : ℕ)))).eq n W d h

theorem sgdMat_spanForm_continuous (η : ℝ) (B t : ℕ) (p q : Factor t B) :
    Continuous ((sgdMat_spanForm η B t).K p q) :=
  continuous_const

theorem heavyBallMat_spanForm_continuous (η β wd : ℝ) (B t : ℕ) (p q : Factor t B) :
    Continuous ((heavyBallMat_spanForm η β wd B t).K p q) :=
  continuous_const

private lemma adamHist_eq (β1 β2 ε : ℝ) (t : ℕ) (g : Fin (t + 1) → ℝ) :
    adamHist β1 β2 ε t g =
      (∑ i, Ops.emaWeights β1 (t + 1) i * g i) /
        (Real.sqrt (∑ i, Ops.emaWeights β2 (t + 1) i * g i ^ 2) + ε) := by
  have hg (i : Fin (t + 1)) : (i : ℕ) ≤ t := Nat.le_of_lt_succ i.isLt
  simp [adamHist, Ops.adamUpdate_eq, hg]

/-- The two history presentations evaluate the same bias-corrected update. -/
theorem adamHist_eq_adS (c : AdamMlp.Cfg) (t : ℕ) (g : Fin (t + 1) → ℝ) :
    adamHist c.β₁ c.β₂ c.ε t g = AdamMlp.adS c g := by
  have hw (β : ℝ) (f : Fin (t + 1) → ℝ) :
      (∑ i, Ops.emaWeights β (t + 1) i * f i) = AdamMlp.ema β f / (1 - β ^ (t + 1)) := by
    rw [AdamMlp.ema, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Ops.emaWeights, Ops.emaWeight, Nat.succ_sub_succ_eq_sub, Nat.sub_zero]
    ring
  rw [adamHist_eq, hw c.β₁ g, hw c.β₂ (fun i => g i ^ 2)]
  simp only [AdamMlp.adS, Training.adamUpd, pow_two]

/-- Stabilized entrywise Adam has a bounded Lipschitz history map. -/
theorem adamMat_entryForm_bddLip (η β1 : ℝ) {β2 ε : ℝ}
    (hε : 0 < ε) (hb0 : 0 < β2) (hb1 : β2 < 1) :
    BddLip (adamMat_entryForm η β1 β2 ε).U := by
  let c : AdamMlp.Cfg := ⟨0, 0, 0, η, β1, β2, ε⟩
  intro t
  obtain ⟨C, _, hC⟩ := AdamMlp.adS_bound (c := c) hb0 hb1 hε (t + 1)
  obtain ⟨L, _, hL⟩ := AdamMlp.adS_lip (c := c) hb0 hb1 hε (t + 1)
  have he (g : Fin (t + 1) → ℝ) :
      (adamMat_entryForm η β1 β2 ε).U t g = -η * AdamMlp.adS c g := by
    change -η * adamHist c.β₁ c.β₂ c.ε t g = _
    rw [adamHist_eq_adS]
  refine ⟨|η| * C, |η| * L, fun g => ?_, fun g g' => ?_⟩
  · rw [he, abs_mul, abs_neg]
    exact mul_le_mul_of_nonneg_left (hC g) (abs_nonneg η)
  · rw [he, he, ← mul_sub, abs_mul, abs_neg, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL g g') (abs_nonneg η)

/-! ### Regularity for the fluctuation CLT -/

section Radial

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

private def radialInv (ε : ℝ) (x : E) : ℝ := (‖x‖ + ε)⁻¹

/-- At the origin only continuity of the inverse denominator is needed. -/
private lemma hasFDerivAt_radial_zero (A : E →L[ℝ] ℝ) {ε : ℝ} (hε : 0 < ε) :
    HasFDerivAt (fun x => A x / (‖x‖ + ε)) (ε⁻¹ • A) 0 := by
  have hc : ContinuousAt (radialInv ε : E → ℝ) 0 :=
    (continuous_norm.add continuous_const).continuousAt.inv₀ (by simpa using hε.ne')
  have hsmall : (fun x : E => radialInv ε x - ε⁻¹) =o[𝓝 0] (fun _ => (1 : ℝ)) :=
    (isLittleO_one_iff ℝ).2 (by simpa [radialInv] using hc.tendsto.sub_const (radialInv ε (0 : E)))
  rw [hasFDerivAt_iff_isLittleO_nhds_zero]
  have h := hsmall.smul_isBigO (A.isBigO_id (𝓝 0))
  simp only [one_smul] at h
  refine h.congr_left fun x => ?_
  simp [radialInv, div_eq_inv_mul, sub_mul]

omit [NormedSpace ℝ E] in
private lemma radialInv_le {ε : ℝ} (hε : 0 < ε) (x : E) : |radialInv ε x| ≤ ε⁻¹ := by
  rw [radialInv, abs_of_nonneg (by positivity)]
  exact inv_anti₀ hε (le_add_of_nonneg_left (norm_nonneg _))

omit [NormedSpace ℝ E] in
/-- Radial division preserves Lipschitz bounds for maps with at most linear growth. -/
private lemma radial_smul_bound {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    {F : E → V} {ε L M : ℝ} (hε : 0 < ε) (hM : 0 ≤ M)
    (hF : ∀ x y, ‖F x - F y‖ ≤ L * ‖x - y‖)
    (hg : ∀ x, ‖F x‖ ≤ M * (‖x‖ + ε)) (x y : E) :
    ‖radialInv ε x • F x - radialInv ε y • F y‖ ≤ (ε⁻¹ * (L + M)) * ‖x - y‖ := by
  have hx : 0 < ‖x‖ + ε := by positivity
  have hy : 0 < ‖y‖ + ε := by positivity
  have hd : |radialInv ε x - radialInv ε y| * (‖y‖ + ε) ≤ ε⁻¹ * ‖x - y‖ := by
    calc
      _ = |radialInv ε x| * |‖y‖ - ‖x‖| := by
        rw [← abs_of_pos hy, ← abs_mul, ← abs_mul]
        congr 1
        unfold radialInv
        field_simp
        ring
      _ ≤ _ := mul_le_mul (radialInv_le hε x) (by
        rw [abs_sub_comm]
        exact abs_norm_sub_norm_le _ _) (abs_nonneg _) (by positivity)
  have he : radialInv ε x • F x - radialInv ε y • F y =
      radialInv ε x • (F x - F y) + (radialInv ε x - radialInv ε y) • F y := by
    rw [smul_sub, sub_smul, sub_add_sub_cancel]
  rw [he]
  calc
    _ ≤ |radialInv ε x| * ‖F x - F y‖ + |radialInv ε x - radialInv ε y| * ‖F y‖ := by
      simpa only [norm_smul, Real.norm_eq_abs] using norm_add_le (radialInv ε x • (F x - F y)) ((radialInv ε x - radialInv ε y) • F y)
    _ ≤ ε⁻¹ * (L * ‖x - y‖) + |radialInv ε x - radialInv ε y| * (M * (‖y‖ + ε)) :=
      add_le_add (mul_le_mul (radialInv_le hε x) (hF x y) (norm_nonneg _) (by positivity))
        (mul_le_mul_of_nonneg_left (hg y) (abs_nonneg _))
    _ = ε⁻¹ * (L * ‖x - y‖) + M * (|radialInv ε x - radialInv ε y| * (‖y‖ + ε)) := by ring
    _ ≤ ε⁻¹ * (L * ‖x - y‖) + M * (ε⁻¹ * ‖x - y‖) :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left hd hM)
    _ = _ := by ring

end Radial

section InnerProduct

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

private def unitDir (x : E) : E := ‖x‖⁻¹ • x

private lemma norm_unitDir_le (x : E) : ‖unitDir x‖ ≤ 1 := by
  rw [unitDir, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  by_cases hx : x = 0
  · simp [hx]
  · rw [inv_mul_cancel₀ (norm_ne_zero_iff.mpr hx)]

private lemma norm_smul_unitDir (x : E) : ‖x‖ • unitDir x = x := by
  by_cases hx : x = 0
  · simp [hx]
  · rw [unitDir, smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.mpr hx), one_smul]

/-- The factor ‖y‖ absorbs the singularity of the unit direction at zero. -/
private lemma unitDir_sub_bound (x y : E) : ‖y‖ * ‖unitDir x - unitDir y‖ ≤ 2 * ‖x - y‖ := by
  have he : ‖y‖ • (unitDir x - unitDir y) = (‖y‖ - ‖x‖) • unitDir x + (x - y) := by
    rw [smul_sub, sub_smul, norm_smul_unitDir, norm_smul_unitDir, sub_add_sub_cancel]
  rw [← abs_of_nonneg (norm_nonneg y), ← Real.norm_eq_abs, ← norm_smul, he]
  calc
    _ ≤ |‖y‖ - ‖x‖| * ‖unitDir x‖ + ‖x - y‖ := by
      simpa only [norm_smul, Real.norm_eq_abs] using norm_add_le ((‖y‖ - ‖x‖) • unitDir x) (x - y)
    _ ≤ ‖x - y‖ * 1 + ‖x - y‖ := by
      gcongr
      · rw [abs_sub_comm]
        exact abs_norm_sub_norm_le _ _
      · exact norm_unitDir_le x
    _ = _ := by ring

private def radialTerm (A : E →L[ℝ] ℝ) (x : E) : E →L[ℝ] ℝ :=
  A x • innerSL ℝ (unitDir x)

private lemma radialTerm_growth (A : E →L[ℝ] ℝ) (x : E) :
    ‖radialTerm A x‖ ≤ ‖A‖ * ‖x‖ := by
  rw [radialTerm, norm_smul, innerSL_apply_norm]
  calc
    _ ≤ (‖A‖ * ‖x‖) * 1 :=
      mul_le_mul (A.le_opNorm x) (norm_unitDir_le x) (norm_nonneg _) (by positivity)
    _ = _ := mul_one _

private lemma radialTerm_bound (A : E →L[ℝ] ℝ) (x y : E) :
    ‖radialTerm A x - radialTerm A y‖ ≤ (3 * ‖A‖) * ‖x - y‖ := by
  have he : radialTerm A x - radialTerm A y =
      A (x - y) • innerSL ℝ (unitDir x) + A y • innerSL ℝ (unitDir x - unitDir y) := by
    simp only [radialTerm, map_sub, sub_smul, smul_sub]
    abel
  rw [he]
  calc
    _ ≤ ‖A (x - y)‖ * ‖unitDir x‖ + ‖A y‖ * ‖unitDir x - unitDir y‖ := by
      simpa only [norm_smul, innerSL_apply_norm] using
        norm_add_le (A (x - y) • innerSL ℝ (unitDir x)) (A y • innerSL ℝ (unitDir x - unitDir y))
    _ ≤ (‖A‖ * ‖x - y‖) * 1 + (‖A‖ * ‖y‖) * ‖unitDir x - unitDir y‖ :=
      add_le_add (mul_le_mul (A.le_opNorm _) (norm_unitDir_le _) (norm_nonneg _) (by positivity))
        (mul_le_mul_of_nonneg_right (A.le_opNorm _) (norm_nonneg _))
    _ = ‖A‖ * ‖x - y‖ + ‖A‖ * (‖y‖ * ‖unitDir x - unitDir y‖) := by ring
    _ ≤ ‖A‖ * ‖x - y‖ + ‖A‖ * (2 * ‖x - y‖) :=
      add_le_add le_rfl (mul_le_mul_of_nonneg_left (unitDir_sub_bound x y) (norm_nonneg A))
    _ = _ := by ring

private lemma hasFDerivAt_radial (A : E →L[ℝ] ℝ) {ε : ℝ} (hε : 0 < ε) (x : E) :
    HasFDerivAt (fun z => A z / (‖z‖ + ε))
      (radialInv ε x • A - radialInv ε x • (radialInv ε x • radialTerm A x)) x := by
  by_cases hx : x = 0
  · subst x
    simpa [radialInv, radialTerm] using hasFDerivAt_radial_zero A hε
  have hn : 0 < ‖x‖ := norm_pos_iff.mpr hx
  have hr : HasFDerivAt (fun z : E => ‖z‖) (innerSL ℝ (unitDir x)) x := by
    convert (hasStrictFDerivAt_norm_sq x).hasFDerivAt.sqrt (pow_ne_zero 2 hn.ne') using 1
    · ext z
      exact (Real.sqrt_sq (norm_nonneg z)).symm
    · ext z
      simp [unitDir, Real.sqrt_sq hn.le]
      field_simp
  have hi := (hasDerivAt_inv (by positivity : ‖x‖ + ε ≠ 0)).hasFDerivAt.comp x (hr.add_const ε)
  convert A.hasFDerivAt.mul hi using 1
  · ext z
    simp [div_eq_mul_inv]
  · ext z
    simp [radialTerm, radialInv]
    field_simp
    ring

/-- A linear functional divided by a stabilized Hilbert norm has globally Lipschitz derivative. -/
private lemma radial_c11 (A : E →L[ℝ] ℝ) {ε : ℝ} (hε : 0 < ε) :
    Differentiable ℝ (fun x => A x / (‖x‖ + ε)) ∧
      ∃ L, ∀ x y, ‖fderiv ℝ (fun x => A x / (‖x‖ + ε)) x -
        fderiv ℝ (fun x => A x / (‖x‖ + ε)) y‖ ≤ L * ‖x - y‖ := by
  refine ⟨fun x => (hasFDerivAt_radial A hε x).differentiableAt, ?_⟩
  let G := fun x => radialInv ε x • radialTerm A x
  have hG : ∀ x y, ‖G x - G y‖ ≤ (ε⁻¹ * (3 * ‖A‖ + ‖A‖)) * ‖x - y‖ :=
    radial_smul_bound hε (norm_nonneg _) (radialTerm_bound A) fun x =>
      (radialTerm_growth A x).trans (by
        gcongr
        exact le_add_of_nonneg_right hε.le)
  have hg (x : E) : ‖G x‖ ≤ (ε⁻¹ * ‖A‖) * (‖x‖ + ε) := by
    dsimp only [G]
    rw [norm_smul, Real.norm_eq_abs, mul_assoc]
    exact mul_le_mul (radialInv_le hε x)
      ((radialTerm_growth A x).trans (by
        gcongr
        exact le_add_of_nonneg_right hε.le))
      (norm_nonneg _) (by positivity)
  have h1 := radial_smul_bound (F := fun _ : E => A) (L := 0) (M := ε⁻¹ * ‖A‖) hε
    (by positivity) (fun _ _ => by simp) fun x => by
      have hh : ε ≤ ‖x‖ + ε := le_add_of_nonneg_left (norm_nonneg _)
      calc
        ‖A‖ = (ε⁻¹ * ‖A‖) * ε := by field_simp
        _ ≤ _ := by gcongr
  have h2 := radial_smul_bound hε (by positivity : 0 ≤ ε⁻¹ * ‖A‖) hG hg
  refine ⟨6 * ε⁻¹ ^ 2 * ‖A‖, fun x y => ?_⟩
  rw [(hasFDerivAt_radial A hε x).fderiv, (hasFDerivAt_radial A hε y).fderiv]
  change ‖radialInv ε x • A - radialInv ε x • G x -
    (radialInv ε y • A - radialInv ε y • G y)‖ ≤ _
  rw [sub_sub_sub_comm]
  exact (norm_sub_le _ _).trans ((add_le_add (h1 x y) (h2 x y)).trans_eq (by ring))

end InnerProduct

private lemma c11_comp_linear {E V : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    [NormedAddCommGroup V] [NormedSpace ℝ V] {F : V → ℝ} (P : E →L[ℝ] V)
    (hF : Differentiable ℝ F ∧ ∃ L, ∀ x y, ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ L * ‖x - y‖) :
    Differentiable ℝ (fun x => F (P x)) ∧
      ∃ L, ∀ x y, ‖fderiv ℝ (fun z => F (P z)) x - fderiv ℝ (fun z => F (P z)) y‖ ≤ L * ‖x - y‖ := by
  obtain ⟨hd, L, hL⟩ := hF
  refine ⟨hd.comp P.differentiable, |L| * ‖P‖ ^ 2, fun x y => ?_⟩
  have he (z : E) : fderiv ℝ (fun x => F (P x)) z = (fderiv ℝ F (P z)).comp P :=
    ((hd (P z)).hasFDerivAt.comp z P.hasFDerivAt).fderiv
  rw [he x, he y, ← ContinuousLinearMap.sub_comp]
  calc
    _ ≤ ‖fderiv ℝ F (P x) - fderiv ℝ F (P y)‖ * ‖P‖ := ContinuousLinearMap.opNorm_comp_le _ _
    _ ≤ (|L| * (‖P‖ * ‖x - y‖)) * ‖P‖ := by
      have hh := (hL (P x) (P y)).trans (mul_le_mul_of_nonneg_right (le_abs_self L) (norm_nonneg _))
      rw [← map_sub] at hh
      exact mul_le_mul_of_nonneg_right (hh.trans (mul_le_mul_of_nonneg_left (P.le_opNorm _) (abs_nonneg _)))
        (norm_nonneg _)
    _ = _ := by ring

/-- Absorb each positive square-root weight into the Euclidean coordinates. -/
private lemma adam_window_c11 {m : ℕ} (a c : Fin m → ℝ) (hc : ∀ i, 0 < c i)
    {ε : ℝ} (hε : 0 < ε) :
    let F := fun g : Fin m → ℝ => (∑ i, a i * g i) / (Real.sqrt (∑ i, c i * g i ^ 2) + ε)
    Differentiable ℝ F ∧ ∃ L, ∀ x y, ‖fderiv ℝ F x - fderiv ℝ F y‖ ≤ L * ‖x - y‖ := by
  let P : (Fin m → ℝ) →L[ℝ] EuclideanSpace ℝ (Fin m) :=
    (EuclideanSpace.equiv (Fin m) ℝ).symm.toContinuousLinearMap.comp
      (ContinuousLinearMap.pi fun i => Real.sqrt (c i) • ContinuousLinearMap.proj i)
  let A : EuclideanSpace ℝ (Fin m) →L[ℝ] ℝ :=
    ∑ i, (a i / Real.sqrt (c i)) • EuclideanSpace.proj i
  have hP (x : Fin m → ℝ) (i : Fin m) : P x i = Real.sqrt (c i) * x i := rfl
  have hA (x : Fin m → ℝ) : A (P x) = ∑ i, a i * x i := by
    simp only [A, sum_apply, smul_apply, smul_eq_mul]
    apply Finset.sum_congr rfl
    intro i _
    change a i / Real.sqrt (c i) * P x i = _
    rw [hP]
    field_simp [(Real.sqrt_pos.2 (hc i)).ne']
  have hn (x : Fin m → ℝ) : ‖P x‖ = Real.sqrt (∑ i, c i * x i ^ 2) := by
    rw [EuclideanSpace.norm_eq]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    rw [hP, Real.norm_eq_abs, sq_abs, mul_pow, Real.sq_sqrt (hc i).le]
  simpa only [hA, hn] using c11_comp_linear P (radial_c11 A hε)

private lemma clm_c11 {m : ℕ} (A : (Fin m → ℝ) →L[ℝ] ℝ) : C11Wn A :=
  ⟨A.differentiable, 0, 0, fun x y => by simp [A.fderiv]⟩

private lemma const_locC11 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (a : ℝ) :
    LocC11 (fun _ : E => a) :=
  ⟨differentiable_const _, fun _ => ⟨1, zero_lt_one, 0, fun _ _ _ _ => by simp⟩⟩

theorem sgdEnt_regular (η : ℝ) : (sgdEnt η).Regular := by
  intro t
  let A : (Fin (t + 2) → ℝ) →L[ℝ] ℝ :=
    ContinuousLinearMap.proj 0 - η • ContinuousLinearMap.proj (Fin.last t).succ
  exact clm_c11 A

theorem heavyBallEnt_regular (η β wd : ℝ) : (heavyBallEnt η β wd).Regular := by
  intro t
  let A : (Fin (t + 2) → ℝ) →L[ℝ] ℝ :=
    (1 - η * wd) • ContinuousLinearMap.proj 0 -
      η • ∑ s : Fin (t + 1), β ^ (t - (s : ℕ)) • ContinuousLinearMap.proj s.succ
  have he : (A : (Fin (t + 2) → ℝ) → ℝ) =
      fun x => heavyBallEnt η β wd t (x 0) (fun s => x s.succ) := by
    funext x
    simp [A, heavyBallEnt, sum_apply, smul_eq_mul]
  change C11Wn _
  rw [← he]
  exact clm_c11 A

theorem sgdMat_regular (η : ℝ) (B : ℕ) : (sgdMat η).Regular B :=
  fun t => ⟨sgdMat_spanForm η B t, fun _ _ => const_locC11 _⟩

theorem heavyBallMat_regular (η β wd : ℝ) (B : ℕ) : (heavyBallMat η β wd).Regular B :=
  fun t => ⟨heavyBallMat_spanForm η β wd B t, fun _ _ => const_locC11 _⟩

/-- Stabilized Adam is weighted C¹,¹ jointly in the entry and its history. -/
theorem adamEnt_regular (η β1 : ℝ) {β2 ε : ℝ} (hε : 0 < ε) (hb0 : 0 < β2) (hb1 : β2 < 1) :
    (adamEnt η β1 β2 ε).Regular := by
  intro t
  let P : (Fin (t + 2) → ℝ) →L[ℝ] (Fin (t + 1) → ℝ) :=
    ContinuousLinearMap.pi fun s => ContinuousLinearMap.proj s.succ
  let A : (Fin (t + 2) → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj 0
  let F := fun g : Fin (t + 1) → ℝ =>
    (∑ i, Ops.emaWeights β1 (t + 1) i * g i) /
      (Real.sqrt (∑ i, Ops.emaWeights β2 (t + 1) i * g i ^ 2) + ε)
  have hc : ∀ i : Fin (t + 1), 0 < Ops.emaWeights β2 (t + 1) i :=
    fun i => AdamSde.emaWeight_pos hb0 hb1 _ _ (by omega)
  obtain ⟨hd, L, hL⟩ := c11_comp_linear (F := F) P (adam_window_c11 _ _ hc hε)
  have he : (fun x : Fin (t + 2) → ℝ => adamEnt η β1 β2 ε t (x 0)
      (fun s => x s.succ)) = fun x => A x - η * F (P x) := by
    funext x
    simp [adamEnt, adamHist_eq, F, A, P]
  rw [he]
  refine ⟨A.differentiable.sub (hd.const_mul η), |η| * L, 0, fun x y => ?_⟩
  have hf (z : Fin (t + 2) → ℝ) :
      fderiv ℝ (fun x => A x - η * F (P x)) z = A - η • fderiv ℝ (fun x => F (P x)) z :=
    (A.hasFDerivAt.sub ((hd z).hasFDerivAt.const_mul η)).fderiv
  rw [hf x, hf y, sub_sub_sub_cancel_left,
    ← smul_sub η (fderiv ℝ (fun x => F (P x)) y) (fderiv ℝ (fun x => F (P x)) x),
    norm_smul, Real.norm_eq_abs, pow_zero, mul_one, mul_assoc]
  simpa only [norm_sub_rev y x] using mul_le_mul_of_nonneg_left (hL y x) (abs_nonneg η)

private lemma adam_first_step (β1 β2 ε : ℝ) (hb1 : β1 ≠ 1) (hb2 : β2 ≠ 1) (g : ℕ → ℝ) :
    Ops.adamUpdate β1 β2 ε g 1 = g 1 / (|g 1| + ε) := by
  have h (b : ℝ) (hb : b ≠ 1) : Ops.emaWeights b 1 0 = 1 := by
    simp [Ops.emaWeights, Ops.emaWeight, sub_ne_zero.mpr (Ne.symm hb)]
  rw [Ops.adamUpdate_eq]
  simp [h _ hb1, h _ hb2, Real.sqrt_sq_eq_abs]

private lemma hasDerivAt_first_radial {ε : ℝ} (hε : 0 < ε) (x : ℝ) :
    HasDerivAt (fun x => x / (|x| + ε)) (ε / (|x| + ε) ^ 2) x := by
  by_cases hx : x = 0
  · subst x
    have h := (hasFDerivAt_radial_zero (ContinuousLinearMap.id ℝ ℝ) hε).hasDerivAt
    convert h using 1
    · simp [Real.norm_eq_abs]
    · simp [pow_two]
  · have h := (hasDerivAt_id x).fun_div ((hasDerivAt_abs hx).add_const ε) (by positivity)
    simpa [id, self_mul_sign] using h

theorem adam_first_derivs {β1 β2 ε : ℝ} (hε : 0 < ε) (hb1 : β1 ≠ 1) (hb2 : β2 ≠ 1) :
    deriv (fun x => Ops.adamUpdate β1 β2 ε (fun _ => x) 1) 0 = 1 / ε ∧
    deriv (fun x => Ops.adamUpdate β1 β2 ε (fun _ => x) 1) ε = 1 / (4 * ε) := by
  simp only [adam_first_step _ _ _ hb1 hb2]
  rw [(hasDerivAt_first_radial hε 0).deriv, (hasDerivAt_first_radial hε ε).deriv,
    abs_zero, zero_add, abs_of_pos hε]
  constructor
  · field_simp
  · field_simp
    ring

/-- A single rank-one history already takes entrywise matrix Adam outside the factor span. -/
theorem adamMat_not_regular {B : ℕ} {η β1 β2 ε : ℝ}
    (hB : 1 ≤ B) (hη : η ≠ 0) (hε : 0 < ε) (hb1 : β1 ≠ 1) (hb2 : β2 ≠ 1) :
    ¬ (adamMat η β1 β2 ε).Regular B := by
  intro hreg
  obtain ⟨⟨c, K, hK⟩, _⟩ := hreg 0
  let b₀ : Fin B := ⟨0, hB⟩
  let v (i : Fin 2) : ℝ := (i : ℕ) + 1
  let a (p : Factor 0 B) : ℝ := if p.2 = b₀ then 1 else 0
  let d (p : Factor 0 B) (i : Fin 2) := a p * v i
  let C := (∑ p, ∑ q, K p q (factorGram d d) * a p * a q) / Real.sqrt 2
  have hG (s : Fin 1) (i j : Fin 2) : (∑ b, d (s, b) i * d (s, b) j) = v i * v j := by
    simp [d, a, ite_mul, mul_ite]
  have hspan (i j : Fin 2) :
      (∑ p, ∑ q, K p q (factorGram d d) * d p i * d q j) / Real.sqrt 2 = C * v i * v j := by
    simp only [C, div_mul_eq_mul_div, Finset.sum_mul]
    congr 1
    apply Finset.sum_congr rfl
    intro p _
    apply Finset.sum_congr rfl
    intro q _
    dsimp [d]
    ring
  have hentry (i j : Fin 2) :
      -(η / Real.sqrt 2 * (v i * v j / (|v i * v j| + ε))) = C * v i * v j := by
    have hh := congrFun (congrFun (hK 2 0 d d) i) j
    simpa [adamMat, adamHist, outerHist, adam_first_step _ _ _ hb1 hb2, hG, hspan] using hh
  have h00 := hentry 0 0
  have h01 := hentry 0 1
  norm_num [v, Fin.val_zero, Fin.val_one] at h00 h01
  -- Dividing by the corresponding gradient entry gives incompatible coefficients.
  have he : η / Real.sqrt 2 * (1 / (1 + ε)) = η / Real.sqrt 2 * (1 / (2 + ε)) := by
    linear_combination -h00 + (1 / 2 : ℝ) * h01
  have hs : η / Real.sqrt 2 ≠ 0 := div_ne_zero hη (by positivity)
  have he' := mul_left_cancel₀ hs he
  have h1 : (1 + ε) ≠ 0 := by positivity
  have h2 : (2 + ε) ≠ 0 := by positivity
  field_simp [h1, h2] at he'
  linarith

end TensorEngine.Programs
