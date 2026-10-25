/- One μP Adam step of the one-hidden-layer network (Tensor Programs IVb in its simplest case), in probability.

   Adam's first step is entrywise sign-like: u = g / (|g| + ε) (`adamFirst_eq`, the shipped formula of
   `calculus.Elementwise.execute` at t = 1). μP in the gauge of `Training/Defs.lean` (readout multiplier 1/n): learning
   rate η and epsilon ε/n on both U and v (the gradients are O(1/n) per entry, so ε must scale like them for
   the limit to stay sign-like but smooth). Then every updated quantity is a row function of the row and χ:
   * `adamU_hid`, `adam_out_eq`: exactly, h̄'_i = h̄_i + adamFeat(χ, row i) and f' = (1/n) Σ_i adamMap(χ, row i);
   * `adam_out_limit`: f' → E adamMap(χ̊, Z), χ̊ = ℓ'(0); `adam_feature_limit`: ms(h̄' − h̄) → E adamFeat(χ̊, Z)².
   Unlike SGD the limit depends on the coordinates ξ_j of the input, not only on the Gram ⟨ξ, ξ̄⟩ (Adam is not
   rotation invariant). Hypotheses: φ Lipschitz, φ' measurable and bounded (relu included), ε > 0 fixed
   (ε → 0, pure sign, is discontinuous and excluded), β₁, β₂ ≠ 1, ℓ' continuous at 0. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Kernel
import TensorEngine.Proofs.Programs.Training.Multi

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Training

variable {d : ℕ}

lemma adamFirst_eq {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (ε g : ℝ) : adamFirst β₁ β₂ ε g = adamDir ε g := by
  unfold adamFirst adamDir
  rw [mul_div_cancel_left₀ g (sub_ne_zero.2 (Ne.symm hβ₁)),
    mul_div_cancel_left₀ _ (sub_ne_zero.2 (Ne.symm hβ₂)), Real.sqrt_mul_self_eq_abs]

lemma adamDir_scale (ε x : ℝ) {c : ℝ} (hc : 0 < c) : adamDir (ε / c) (x / c) = adamDir ε x := by
  unfold adamDir
  rw [abs_div, abs_of_pos hc, ← add_div, div_div_div_cancel_right₀ hc.ne']

lemma adamDir_key (ε x y : ℝ) (hε : 0 < ε) :
    ε * |x * (|y| + ε) - (|x| + ε) * y| ≤ |x - y| * ((|x| + ε) * (|y| + ε)) := by
  rcases abs_cases x with ⟨ha, hx⟩ | ⟨ha, hx⟩ <;> rcases abs_cases y with ⟨hb, hy⟩ | ⟨hb, hy⟩ <;>
    rw [ha, hb] <;>
    rcases abs_cases (x - y) with ⟨hc, _⟩ | ⟨hc, _⟩ <;> rw [hc] <;>
    [rcases abs_cases (x * (y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩;
     rcases abs_cases (x * (-y + ε) - (-x + ε) * y) with ⟨hd, _⟩ | ⟨hd, _⟩] <;>
    rw [hd] <;> nlinarith [mul_nonneg (mul_nonneg hε.le hε.le) hε.le, mul_pos hε hε, sq_nonneg (x - y),
      sq_nonneg (x + y), mul_self_nonneg x, mul_self_nonneg y]

/-- x ↦ x / (|x| + ε) is (1/ε)-Lipschitz. -/
lemma adamDir_lip {ε : ℝ} (hε : 0 < ε) (x y : ℝ) : |adamDir ε x - adamDir ε y| ≤ 1 / ε * |x - y| := by
  have ha : 0 < |x| + ε := by positivity
  have hb : 0 < |y| + ε := by positivity
  unfold adamDir
  rw [div_sub_div _ _ ha.ne' hb.ne', abs_div, abs_of_pos (mul_pos ha hb), div_le_iff₀ (mul_pos ha hb),
    show 1 / ε * |x - y| * ((|x| + ε) * (|y| + ε)) = |x - y| * ((|x| + ε) * (|y| + ε)) / ε by ring,
    le_div_iff₀ hε]
  linarith [adamDir_key ε x y hε]

/-! ### Exactly at every width -/

theorem adamU_hid {n : ℕ} (φ φ' dloss : ℝ → ℝ) {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (η ε : ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ) (i : Fin n) :
    hid (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ' i
      = hrow ξ' (E i) + adamFeat φ' η ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i) := by
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
  have hg : ∀ j, adamFirst β₁ β₂ (ε / n)
      (gradU φ' (1 / n) (chi φ dloss (1 / n) (Ue E) (ve E) ξ) (Ue E) (ve E) ξ i j)
      = adamDir ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ * (vrow (E i) * φ' (hrow ξ (E i)))
          * (ξ j * (1 / Real.sqrt d))) := by
    intro j
    rw [adamFirst_eq hβ₁ hβ₂, ← adamDir_scale ε _ hn]
    congr 1
    simp only [gradU, hid_Ue, ve_apply]
    field_simp
  rw [hid_apply]
  simp only [adamU, hg]
  simp only [adamFeat, Ue, sub_mul, Finset.sum_sub_distrib, mul_assoc, ← Finset.mul_sum]
  simp only [hrow]
  ring

theorem adam_out_eq {n : ℕ} (φ φ' dloss : ℝ → ℝ) {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) (η ε : ℝ)
    (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ) :
    out φ (1 / n) (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ)
        (adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ'
      = (∑ i, adamMap φ φ' η ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i)) / n := by
  rw [out_eq, ← div_eq_mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Fin.pos i)
  rw [adamU_hid φ φ' dloss hβ₁ hβ₂ η ε E ξ ξ' i]
  have hv : adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ i
      = vrow (E i) - η * adamDir ε (chi φ dloss (1 / n) (Ue E) (ve E) ξ * φ (hrow ξ (E i))) := by
    simp only [adamV, gradV, adamFirst_eq hβ₁ hβ₂, hid_Ue, ve_apply]
    rw [← adamDir_scale ε _ hn]
    congr 3
    ring
  rw [hv]
  simp only [adamMap, adamFeat, ← sub_eq_add_neg]

/-! ### The limit -/

theorem adamFeat_locPoly {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) {ε : ℝ} (hε : 0 < ε) (η : ℝ) (ξ ξ' : Fin d → ℝ)
    (θ0 : ℕ → ℝ) : LocPoly 1 (fun θ r => adamFeat φ' η ε (θ 0) ξ ξ' r ^ 2) θ0 := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hc : LocPoly (k := d + 1) 1 (fun θ _ => θ 0) θ0 := LocPoly.coord zero_lt_one
  have hG : LocPoly (k := d + 1) 1 (fun _ r => vrow r * φ' (hrow ξ r)) θ0 :=
    LocPoly.of_row (measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))) hM0 1 fun r => by
      rw [abs_mul, pow_one, mul_comm M]
      exact mul_le_mul ((abs_vrow_le r).trans (le_one_add_norm r)) (hM _) (abs_nonneg _) (by positivity)
  have hS : LocPoly (k := d + 1) 1 (fun θ r => (∑ j, adamDir ε (θ 0 * (vrow r * φ' (hrow ξ r))
      * (ξ j * (1 / Real.sqrt d))) * ξ' j) * (1 / Real.sqrt d)) θ0 :=
    (LocPoly.sum Finset.univ fun j _ =>
      (((hc.mul hG).mul (LocPoly.const (ξ j * (1 / Real.sqrt d)))).comp (adamDir_lip hε)).mul
        (LocPoly.const (ξ' j))).mul (LocPoly.const _)
  exact ((hS.const_mul η).neg.mul (hS.const_mul η).neg).congr fun θ r => by
    simp only [adamFeat]
    ring

theorem adamMap_locPoly {φ φ' : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) {ε : ℝ} (hε : 0 < ε) (η : ℝ) (ξ ξ' : Fin d → ℝ)
    (θ0 : ℕ → ℝ) :
    LocPoly 1 (fun θ r => adamMap φ φ' η ε (θ 0) ξ ξ' r) θ0 ∧
      LocPoly 1 (fun θ r => adamFeat φ' η ε (θ 0) ξ ξ' r ^ 2) θ0 := by
  have hc : LocPoly (k := d + 1) 1 (fun θ _ => θ 0) θ0 := LocPoly.coord zero_lt_one
  have hA1 := ((hc.mul ((locPoly_hrow 1 θ0 ξ).comp hφ)).comp (adamDir_lip hε)).const_mul η
  have hS := adamFeat_locPoly hφ'm hM hε η ξ ξ' θ0
  refine ⟨?_, hS⟩
  have hG : LocPoly (k := d + 1) 1 (fun _ r => vrow r * φ' (hrow ξ r)) θ0 := by
    have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
    exact LocPoly.of_row (measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))) hM0 1 fun r => by
      rw [abs_mul, pow_one, mul_comm M]
      exact mul_le_mul ((abs_vrow_le r).trans (le_one_add_norm r)) (hM _) (abs_nonneg _) (by positivity)
  have hSum : LocPoly (k := d + 1) 1 (fun θ r => (∑ j, adamDir ε (θ 0 * (vrow r * φ' (hrow ξ r))
      * (ξ j * (1 / Real.sqrt d))) * ξ' j) * (1 / Real.sqrt d)) θ0 :=
    (LocPoly.sum Finset.univ fun j _ =>
      (((hc.mul hG).mul (LocPoly.const (ξ j * (1 / Real.sqrt d)))).comp (adamDir_lip hε)).mul
        (LocPoly.const (ξ' j))).mul (LocPoly.const _)
  exact ((locPoly_vrow 1 θ0).sub hA1).mul (((locPoly_hrow 1 θ0 ξ').sub (hSum.const_mul η)).comp hφ)

/-- **One μP Adam step: the output converges** to E adamMap(χ̊, Z), χ̊ = ℓ'(0). -/
theorem adam_out_limit {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hℓ : ContinuousAt dloss 0) {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1)
    (hβ₂ : β₂ ≠ 1) {ε : ℝ} (hε : 0 < ε) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => out φ (1 / n) (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ)
        (adamV φ dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ')
      (∫ r, adamMap φ φ' η ε (dloss 0) ξ ξ' r ∂(stdPi (d + 1))) := by
  have hL := lln_locPoly (adamMap_locPoly hφ hφ'm hM hε η ξ ξ' (fun _ => dloss 0)).1
    (θ := fun n E _ => chi φ dloss (1 / n) (Ue E) (ve E) ξ)
    (fun s hs => by
      obtain rfl : s = 0 := by omega
      exact chi_limit hφ hℓ ξ)
  exact CvP.congr (fun n E => (adam_out_eq φ φ' dloss hβ₁ hβ₂ η ε E ξ ξ').symm) hL

/-- **One μP Adam step: feature-change limit**: ms(h̄' − h̄) → E adamFeat(χ̊, Z)². -/
theorem adam_feature_limit {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) (hℓ : ContinuousAt dloss 0) {β₁ β₂ : ℝ} (hβ₁ : β₁ ≠ 1)
    (hβ₂ : β₂ ≠ 1) {ε : ℝ} (hε : 0 < ε) (η : ℝ) (ξ ξ' : Fin d → ℝ) :
    CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => hid (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ' i - hid (Ue E) ξ' i))
      (∫ r, adamFeat φ' η ε (dloss 0) ξ ξ' r ^ 2 ∂(stdPi (d + 1))) := by
  have hL := lln_locPoly (adamMap_locPoly hφ hφ'm hM hε η ξ ξ' (fun _ => dloss 0)).2
    (θ := fun n E _ => chi φ dloss (1 / n) (Ue E) (ve E) ξ)
    (fun s hs => by
      obtain rfl : s = 0 := by omega
      exact chi_limit hφ hℓ ξ)
  refine CvP.congr (fun n E => ?_) hL
  rw [Ops.meanSquare_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [adamU_hid φ φ' dloss hβ₁ hβ₂ η ε E ξ ξ' i, hid_Ue]
  ring

/-- Self-input coordinate contributions have the same sign, so a nonzero active row gives a nonzero update. -/
theorem adamFeat_self_ne_zero {φ' : ℝ → ℝ} {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    {ξ : Fin d → ℝ} (hξ : ξ ≠ 0) {r : Fin (d + 1) → ℝ} (hv : vrow r ≠ 0)
    (hφ' : φ' (hrow ξ r) ≠ 0) : adamFeat φ' η ε χ ξ ξ r ≠ 0 := by
  obtain ⟨j, hj⟩ := Function.ne_iff.1 hξ
  have hd : 0 < (d : ℝ) := Nat.cast_pos.2 (Fin.pos j)
  have hsqrt : 0 < Real.sqrt d := Real.sqrt_pos.2 hd
  let a := χ * (vrow r * φ' (hrow ξ r))
  have ha : a ≠ 0 := by
    dsimp [a]
    exact mul_ne_zero hχ (mul_ne_zero hv hφ')
  have hterm_nonneg : ∀ k, 0 ≤ a *
      (adamDir ε (a * (ξ k * (1 / Real.sqrt d))) * ξ k) := by
    intro k
    unfold adamDir
    have hden : 0 < |a * (ξ k * (1 / Real.sqrt d))| + ε := by positivity
    rw [show a * (a * (ξ k * (1 / Real.sqrt d)) /
        (|a * (ξ k * (1 / Real.sqrt d))| + ε) * ξ k) =
        (a ^ 2 * ξ k ^ 2 / Real.sqrt d) / (|a * (ξ k * (1 / Real.sqrt d))| + ε) by ring]
    apply div_nonneg
    · positivity
    · exact hden.le
  have hterm_pos : 0 < a *
      (adamDir ε (a * (ξ j * (1 / Real.sqrt d))) * ξ j) := by
    unfold adamDir
    have hden : 0 < |a * (ξ j * (1 / Real.sqrt d))| + ε := by positivity
    rw [show a * (a * (ξ j * (1 / Real.sqrt d)) /
        (|a * (ξ j * (1 / Real.sqrt d))| + ε) * ξ j) =
        (a ^ 2 * ξ j ^ 2 / Real.sqrt d) / (|a * (ξ j * (1 / Real.sqrt d))| + ε) by ring]
    apply div_pos
    · exact div_pos (mul_pos (sq_pos_of_ne_zero ha) (sq_pos_of_ne_zero hj)) hsqrt
    · exact hden
  have hsum : (∑ k, adamDir ε (a * (ξ k * (1 / Real.sqrt d))) * ξ k) ≠ 0 := by
    intro hz
    have : 0 < a * ∑ k, adamDir ε (a * (ξ k * (1 / Real.sqrt d))) * ξ k := by
      rw [Finset.mul_sum]
      exact Finset.sum_pos' (fun k _ => hterm_nonneg k) ⟨j, Finset.mem_univ j, hterm_pos⟩
    rw [hz, mul_zero] at this
    exact lt_irrefl 0 this
  unfold adamFeat
  dsimp [a] at hsum
  exact neg_ne_zero.mpr (mul_ne_zero hη (mul_ne_zero hsum (one_div_ne_zero hsqrt.ne')))

/-- Positive joint derivative/readout support makes the limiting mean-square feature change on the training input
    strictly positive.  The support premise is about the Gaussian initial row, not about the feature change. -/
theorem adam_feature_integral_pos {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    {ξ : Fin d → ℝ} (hξ : ξ ≠ 0)
    (hsupp : 0 < (stdPi (d + 1)) {r | vrow r ≠ 0 ∧ φ' (hrow ξ r) ≠ 0}) :
    0 < ∫ r, adamFeat φ' η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  have hLP := adamFeat_locPoly hφ'm hM hε η ξ ξ (fun _ => χ)
  obtain ⟨hm, C, hC, q, hb⟩ := hLP
  have h0 : pd 1 (fun _ => χ) (fun _ => χ) ≤ 1 := by
    rw [pd_self]
    exact zero_le_one
  have hint : Integrable (fun r => adamFeat φ' η ε χ ξ ξ r ^ 2) (stdPi (d + 1)) :=
    (memLp_of_pow_bound (hm (fun _ => χ)).aestronglyMeasurable hC q
      fun r => (hb _ _ r h0 h0).1).integrable one_le_two
  rw [integral_pos_iff_support_of_nonneg (fun r => sq_nonneg _) hint]
  refine lt_of_lt_of_le hsupp (measure_mono ?_)
  intro r hr
  rw [Set.mem_setOf_eq] at hr
  simp only [Function.mem_support, ne_eq]
  exact pow_ne_zero 2 (adamFeat_self_ne_zero hη hε hχ hξ hr.1 hr.2)

lemma vrow_zero_null : (stdPi (d + 1)) {r | vrow r = 0} = 0 := by
  have hmap := (measurePreserving_eval (fun _ : Fin (d + 1) => gaussianReal 0 1) (Fin.last d)).map_eq
  have hmap' : Measure.map (fun r : Fin (d + 1) → ℝ => r (Fin.last d)) (stdPi (d + 1)) =
      gaussianReal 0 1 := by simpa [stdPi] using hmap
  change (stdPi (d + 1)) {r | r (Fin.last d) = 0} = 0
  have hm : Measurable fun r : Fin (d + 1) → ℝ => r (Fin.last d) := measurable_pi_apply _
  rw [show {r : Fin (d + 1) → ℝ | r (Fin.last d) = 0} = (fun r => r (Fin.last d)) ⁻¹' {0} by ext; simp,
    ← Measure.map_apply hm (measurableSet_singleton 0), hmap']
  have := nullSingletonClass_gaussianReal (μ := 0) one_ne_zero
  exact measure_singleton 0

/-- The derivative-support condition alone suffices: the independent Gaussian readout coordinate is nonzero almost
    surely. -/
theorem adam_feature_integral_pos_of_support {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    {ξ : Fin d → ℝ} (hξ : ξ ≠ 0)
    (hsupp : 0 < (stdPi (d + 1)) {r | φ' (hrow ξ r) ≠ 0}) :
    0 < ∫ r, adamFeat φ' η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  apply adam_feature_integral_pos hφ'm hM hη hε hχ hξ
  by_contra h
  have hj : (stdPi (d + 1)) {r | vrow r ≠ 0 ∧ φ' (hrow ξ r) ≠ 0} = 0 :=
    bot_unique (not_lt.mp h)
  have hsub : {r | φ' (hrow ξ r) ≠ 0} ⊆
      {r | vrow r ≠ 0 ∧ φ' (hrow ξ r) ≠ 0} ∪ {r | vrow r = 0} := by
    intro r hr
    by_cases hv : vrow r = 0
    · exact Set.mem_union_right _ hv
    · exact Set.mem_union_left _ ⟨hv, hr⟩
  have hz := measure_mono_null hsub (measure_union_null hj (vrow_zero_null (d := d)))
  rw [hz] at hsupp
  exact lt_irrefl 0 hsupp

/-- Positive derivative support for the input-weight row lifts to the full initial row and gives a positive Adam
    feature-change limit. -/
theorem adam_feature_integral_pos_of_input_support {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) {η ε χ : ℝ} (hη : η ≠ 0) (hε : 0 < ε) (hχ : χ ≠ 0)
    {ξ : Fin d → ℝ} (hξ : ξ ≠ 0) (hsupp : 0 < (stdPi d) {u | φ' (hinit ξ u) ≠ 0}) :
    0 < ∫ r, adamFeat φ' η ε χ ξ ξ r ^ 2 ∂(stdPi (d + 1)) := by
  apply adam_feature_integral_pos_of_support hφ'm hM hη hε hχ hξ
  have hh : Measurable (hinit ξ) := by unfold hinit; fun_prop
  have hm : MeasurableSet {u : Fin d → ℝ | φ' (hinit ξ u) ≠ 0} := by
    rw [show {u : Fin d → ℝ | φ' (hinit ξ u) ≠ 0} = {u | φ' (hinit ξ u) = 0}ᶜ by ext; simp]
    exact ((hφ'm.comp hh) (measurableSet_singleton 0)).compl
  have hset : {r : Fin (d + 1) → ℝ | φ' (hrow ξ r) ≠ 0} =
      (fun r => Fin.init r) ⁻¹' {u | φ' (hinit ξ u) ≠ 0} := by
    ext r
    simp only [Set.mem_setOf_eq, Set.mem_preimage, hrow_eq]
  rw [hset, ← Measure.map_apply (Programs.measurable_init d) hm, Programs.stdPi_map_init]
  exact hsupp

/-- The executed self-input mean-square feature change converges to a strictly positive constant. -/
theorem adam_feature_limit_pos_of_input_support {φ φ' dloss : ℝ → ℝ} {Lφ M : ℝ}
    (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|) (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) (hℓ : ContinuousAt dloss 0) {β₁ β₂ : ℝ}
    (hβ₁ : β₁ ≠ 1) (hβ₂ : β₂ ≠ 1) {η ε : ℝ} (hη : η ≠ 0) (hε : 0 < ε)
    (hχ : dloss 0 ≠ 0) {ξ : Fin d → ℝ} (hξ : ξ ≠ 0)
    (hsupp : 0 < (stdPi d) {u | φ' (hinit ξ u) ≠ 0}) :
    ∃ c, 0 < c ∧ CvP (fun n => Limits.weightLaw n (d + 1))
      (fun n E => Ops.meanSquare n
        (fun i => hid (adamU φ φ' dloss (1 / n) η (ε / n) β₁ β₂ (Ue E) (ve E) ξ) ξ i -
          hid (Ue E) ξ i)) c := by
  let c := ∫ r, adamFeat φ' η ε (dloss 0) ξ ξ r ^ 2 ∂(stdPi (d + 1))
  refine ⟨c, adam_feature_integral_pos_of_input_support hφ'm hM hη hε hχ hξ hsupp, ?_⟩
  exact adam_feature_limit hφ hφ'm hM hℓ hβ₁ hβ₂ hε η ξ ξ

lemma deriv_support_pos_of_integral {φ' : ℝ → ℝ} {M : ℝ} (hφ'm : Measurable φ')
    (hM : ∀ x, |φ' x| ≤ M) (ξ : Fin d → ℝ)
    (hpos : 0 < ∫ u, φ' (hinit ξ u) ^ 2 ∂(stdPi d)) :
    0 < (stdPi d) {u | φ' (hinit ξ u) ≠ 0} := by
  have hint : Integrable (fun u => φ' (hinit ξ u) ^ 2) (stdPi d) := by
    refine Integrable.of_bound (C := M ^ 2) ?_ (Eventually.of_forall fun u => ?_)
    · exact ((hφ'm.comp (by unfold hinit; fun_prop)).pow_const 2).aestronglyMeasurable
    · rw [Real.norm_eq_abs, abs_pow]
      exact pow_le_pow_left₀ (abs_nonneg _) (hM _) 2
  have hs := (integral_pos_iff_support_of_nonneg (fun u => sq_nonneg _) hint).mp hpos
  have heq : Function.support (fun u => φ' (hinit ξ u) ^ 2) = {u | φ' (hinit ξ u) ≠ 0} := by
    ext u
    simp [Function.mem_support]
  rwa [heq] at hs

/-! ### Finite-step scalar reduction -/

/-- A zero-initialised EMA `y (s + 1) = b y s + (1 - b) a s` is the weighted history of `a`. -/
theorem ema_unroll {b : ℝ} {y a : ℕ → ℝ} (h0 : y 0 = 0) (h : ∀ s, y (s + 1) = b * y s + (1 - b) * a s)
    (t : ℕ) : y t = ∑ s ∈ range t, (1 - b) * b ^ (t - 1 - s) * a s := by
  induction t with
  | zero => simp [h0]
  | succ t ih =>
      rw [h t, ih, sum_range_succ, Finset.mul_sum]
      simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, mul_one]
      congr 1
      refine sum_congr rfl fun s hs => ?_
      rw [show t - s = (t - 1 - s) + 1 by have := mem_range.1 hs; omega, pow_succ]
      ring

/-- For `B = d = 1`, one `rsA` hidden-coordinate Adam step: the moments and the pre-activation increment
    `−η · (m̂ / (N̂ + ε)) · x`. -/
theorem rsA_scalar_step (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := rsA φ φ' η ε β₁ β₂ 1 ξ t θ r
    let S' := rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r
    let Z := hu S.u (ξ 0)
    let H := θ t * S.v * φ' Z
    S'.m 0 = β₁ * S.m 0 + (1 - β₁) * (H * x) ∧
      S'.N 0 = Real.sqrt (β₂ * S.N 0 ^ 2 + (1 - β₂) * (H * x) ^ 2) ∧
      hu S'.u (ξ 0) - Z =
        -η * (((S'.m 0) / (1 - β₁ ^ (t + 1))) / (S'.N 0 / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)) * x := by
  dsimp only
  simp only [rsA, hu, Fin.sum_univ_one, Fin.isValue, Nat.cast_one, Real.sqrt_one,
    mul_one, div_one, sum_range_one, add_zero]
  exact ⟨by ring, by congr 1; ring, by ring⟩

/-- For the scalar (`B = d = 1`) recursion, the first moment is the finite
nonnegative-coefficient EMA of all realised scalar hidden gradients. -/
theorem rsA_scalar_first_moment (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ)
    (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).m 0 =
      ∑ s ∈ Finset.range t, (1 - β₁) * β₁ ^ (t - 1 - s) *
        (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x) :=
  ema_unroll (y := fun s => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).m 0) (by simp [rsA])
    (fun s => (rsA_scalar_step φ φ' η ε β₁ β₂ x s θ r).1) t

/-- The coefficients in `rsA_scalar_first_moment` are nonnegative on the
executable Adam domain. -/
theorem rsA_scalar_first_moment_coeff_nonneg {β₁ : ℝ} (hβ₁0 : 0 ≤ β₁)
    (hβ₁1 : β₁ < 1) (t s : ℕ) :
    0 ≤ (1 - β₁) * β₁ ^ (t - 1 - s) :=
  mul_nonneg (sub_nonneg.2 hβ₁1.le) (pow_nonneg hβ₁0 _)

/-- For the scalar (`B = d = 1`) recursion, the squared square-root
second-moment accumulator is the finite nonnegative-coefficient EMA of the
squared realised hidden gradients. -/
theorem rsA_scalar_second_moment (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ)
    (hβ₂0 : 0 < β₂) (hβ₂1 : β₂ < 1) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).N 0 ^ 2 =
      ∑ s ∈ Finset.range t, (1 - β₂) * β₂ ^ (t - 1 - s) *
        (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x) ^ 2 :=
  ema_unroll (y := fun s => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).N 0 ^ 2) (by simp [rsA])
    (fun s => by
      rw [(rsA_scalar_step φ φ' η ε β₁ β₂ x s θ r).2.1]
      exact Real.sq_sqrt (add_nonneg (mul_nonneg hβ₂0.le (sq_nonneg _))
        (mul_nonneg (sub_nonneg.mpr hβ₂1.le) (sq_nonneg _)))) t

/-- The scalar second-moment accumulator is nonnegative. -/
theorem rsA_scalar_second_moment_nonneg (φ φ' : ℝ → ℝ)
    (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    0 ≤ (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).N 0 := by
  dsimp only
  cases t with
  | zero => simp [rsA]
  | succ t =>
      rw [(rsA_scalar_step φ φ' η ε β₁ β₂ x t θ r).2.1]
      exact Real.sqrt_nonneg _

/-- In the scalar recursion, the denominator accumulator is the nonnegative
square root of its finite second-moment history. -/
theorem rsA_scalar_second_moment_sqrt (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ)
    (hβ₂0 : 0 < β₂) (hβ₂1 : β₂ < 1) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).N 0 = Real.sqrt
      (∑ s ∈ Finset.range t, (1 - β₂) * β₂ ^ (t - 1 - s) *
        (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
          φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x) ^ 2) := by
  dsimp only
  rw [← rsA_scalar_second_moment φ φ' η ε β₁ β₂ x hβ₂0 hβ₂1 t θ r,
    Real.sqrt_sq (rsA_scalar_second_moment_nonneg φ φ' η ε β₁ β₂ x t θ r)]

/-- The coefficients in `rsA_scalar_second_moment` are nonnegative on the
executable Adam domain. -/
theorem rsA_scalar_second_moment_coeff_nonneg {β₂ : ℝ} (hβ₂0 : 0 < β₂)
    (hβ₂1 : β₂ < 1) (t s : ℕ) :
    0 ≤ (1 - β₂) * β₂ ^ (t - 1 - s) :=
  mul_nonneg (sub_nonneg.2 hβ₂1.le) (pow_nonneg hβ₂0.le _)

/-- One scalar readout step: the moments and the readout increment. -/
theorem rsA_scalar_readout_step (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    let S := rsA φ φ' η ε β₁ β₂ 1 ξ t θ r
    let S' := rsA φ φ' η ε β₁ β₂ 1 ξ (t + 1) θ r
    S'.mv = β₁ * S.mv + (1 - β₁) * (θ t * φ (hu S.u (ξ 0))) ∧
      S'.Nv = Real.sqrt (β₂ * S.Nv ^ 2 + (1 - β₂) * (θ t * φ (hu S.u (ξ 0))) ^ 2) ∧
      S'.v - S.v = -η * ((S'.mv / (1 - β₁ ^ (t + 1))) /
        (S'.Nv / Real.sqrt (1 - β₂ ^ (t + 1)) + ε)) := by
  dsimp only
  simp only [rsA, Nat.cast_one, mul_one, div_one, sum_range_one, Nat.add_zero, true_and]
  ring

/-- The readout first moment is the EMA of the realised readout gradients. -/
theorem rsA_scalar_readout_first_moment (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (t : ℕ) (θ : ℕ → ℝ)
    (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).mv =
      ∑ s ∈ range t, (1 - β₁) * β₁ ^ (t - 1 - s) *
        (θ s * φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0))) :=
  ema_unroll (y := fun s => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).mv) (by simp [rsA])
    (fun s => (rsA_scalar_readout_step φ φ' η ε β₁ β₂ x s θ r).1) t

/-- The readout second moment is the square root of the EMA of the squared readout gradients. -/
theorem rsA_scalar_readout_second_moment_sqrt (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ) (hβ₂ : 0 < β₂)
    (hβ₂' : β₂ < 1) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).Nv =
      Real.sqrt (∑ s ∈ range t, (1 - β₂) * β₂ ^ (t - 1 - s) *
        (θ s * φ (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0))) ^ 2) := by
  dsimp only
  have hsq : ∀ t, (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) t θ r).Nv ^ 2 =
      ∑ s ∈ range t, (1 - β₂) * β₂ ^ (t - 1 - s) *
        (θ s * φ (hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).u (fun _ => x))) ^ 2 :=
    ema_unroll (y := fun s => (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).Nv ^ 2) (by simp [rsA])
      fun s => by
        rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x s θ r).2.1]
        exact Real.sq_sqrt (add_nonneg (mul_nonneg hβ₂.le (sq_nonneg _))
          (mul_nonneg (sub_nonneg.mpr hβ₂'.le) (sq_nonneg _)))
  rw [← hsq t, Real.sqrt_sq]
  cases t with
  | zero => simp [rsA]
  | succ t =>
      rw [(rsA_scalar_readout_step φ φ' η ε β₁ β₂ x t θ r).2.1]
      exact Real.sqrt_nonneg _

/-- For `B = d = 1`, telescope the pre-activation increments through step `t`. -/
private theorem rsA_scalar_preactivation_telescope (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ)
    (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0) -
        hu (rsA φ φ' η ε β₁ β₂ 1 ξ 0 θ r).u (ξ 0) =
      ∑ s ∈ Finset.range t,
        (-η * (((rsA φ φ' η ε β₁ β₂ 1 ξ (s + 1) θ r).m 0 /
            (1 - β₁ ^ (s + 1))) /
          ((rsA φ φ' η ε β₁ β₂ 1 ξ (s + 1) θ r).N 0 /
            Real.sqrt (1 - β₂ ^ (s + 1)) + ε))) * x := by
  dsimp only
  rw [← sum_range_sub (fun s => hu (rsA φ φ' η ε β₁ β₂ 1 (fun _ _ => x) s θ r).u (fun _ => x))]
  exact sum_congr rfl fun s _ => (rsA_scalar_step φ φ' η ε β₁ β₂ x s θ r).2.2

/-- L1: on the executable Adam domain, the scalar pre-activation displacement
is the sum of bias-corrected directions written entirely in finite gradient
histories; the bias corrections and the full denominators are positive. -/
theorem rsA_scalar_preactivation (φ φ' : ℝ → ℝ) (η ε β₁ β₂ x : ℝ)
    (hβ₁0 : 0 ≤ β₁) (hβ₁1 : β₁ < 1) (hβ₂0 : 0 < β₂) (hβ₂1 : β₂ < 1)
    (hε : 0 < ε) (t : ℕ) (θ : ℕ → ℝ) (r : Fin 2 → ℝ) :
    let ξ : ℕ → Fin 1 → ℝ := fun _ _ => x
    hu (rsA φ φ' η ε β₁ β₂ 1 ξ t θ r).u (ξ 0) -
        hu (rsA φ φ' η ε β₁ β₂ 1 ξ 0 θ r).u (ξ 0) =
      ∑ q ∈ Finset.range t, -η *
        (((∑ s ∈ Finset.range (q + 1), (1 - β₁) * β₁ ^ (q - s) *
            (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
              φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x)) /
          (1 - β₁ ^ (q + 1))) /
        (Real.sqrt (∑ s ∈ Finset.range (q + 1),
            (1 - β₂) * β₂ ^ (q - s) *
              (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
                φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x) ^ 2) /
          Real.sqrt (1 - β₂ ^ (q + 1)) + ε)) * x ∧
      -- the denominators here are those of the first conjunct, i.e. the executed ones
      ∀ q,
        0 < 1 - β₁ ^ (q + 1) ∧
        0 < Real.sqrt (1 - β₂ ^ (q + 1)) ∧
        0 < Real.sqrt (∑ s ∈ Finset.range (q + 1),
            (1 - β₂) * β₂ ^ (q - s) *
              (θ s * (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).v *
                φ' (hu (rsA φ φ' η ε β₁ β₂ 1 ξ s θ r).u (ξ 0)) * x) ^ 2) /
          Real.sqrt (1 - β₂ ^ (q + 1)) + ε := by
  dsimp only
  constructor
  · rw [rsA_scalar_preactivation_telescope φ φ' η ε β₁ β₂ x t θ r]
    apply Finset.sum_congr rfl
    intro q hq
    rw [rsA_scalar_first_moment φ φ' η ε β₁ β₂ x (q + 1) θ r,
      rsA_scalar_second_moment_sqrt φ φ' η ε β₁ β₂ x hβ₂0 hβ₂1 (q + 1) θ r]
    simp only [Nat.add_sub_cancel]
  · intro q
    have hβ₁pow : β₁ ^ (q + 1) < 1 :=
      pow_lt_one₀ hβ₁0 hβ₁1 (Nat.succ_ne_zero q)
    have hβ₂pow : β₂ ^ (q + 1) < 1 :=
      pow_lt_one₀ hβ₂0.le hβ₂1 (Nat.succ_ne_zero q)
    have hsqrt : 0 < Real.sqrt (1 - β₂ ^ (q + 1)) :=
      Real.sqrt_pos.2 (sub_pos.2 hβ₂pow)
    refine ⟨sub_pos.2 hβ₁pow, hsqrt, ?_⟩
    exact add_pos_of_nonneg_of_pos (div_nonneg (Real.sqrt_nonneg _) hsqrt.le) hε

end TensorEngine.Programs.Training
