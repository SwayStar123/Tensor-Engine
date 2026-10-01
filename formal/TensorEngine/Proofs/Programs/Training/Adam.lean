/- One μP Adam step of the one-hidden-layer network (Tensor Programs IVb in its simplest case), in probability.

   Adam's first step is entrywise sign-like: u = g / (|g| + ε) (`adamFirst_eq`, the shipped formula of
   `torch_precond._adam` at t = 1). μP in the gauge of `Training/Defs.lean` (readout multiplier 1/n): learning
   rate η and epsilon ε/n on both U and v (the gradients are O(1/n) per entry, so ε must scale like them for
   the limit to stay sign-like but smooth). Then every updated quantity is a row function of the row and χ:
   * `adamU_hid`, `adam_out_eq`: exactly, h̄'_i = h̄_i + adamFeat(χ, row i) and f' = (1/n) Σ_i adamMap(χ, row i);
   * `adam_out_limit`: f' → E adamMap(χ̊, Z), χ̊ = ℓ'(0); `adam_feature_limit`: ms(h̄' − h̄) → E adamFeat(χ̊, Z)².
   Unlike SGD the limit depends on the coordinates ξ_j of the input, not only on the Gram ⟨ξ, ξ̄⟩ (Adam is not
   rotation invariant). Hypotheses: φ Lipschitz, φ' measurable and bounded (relu included), ε > 0 fixed
   (ε → 0, pure sign, is discontinuous and excluded), β₁, β₂ ≠ 1, ℓ' continuous at 0. -/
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

theorem adamMap_locPoly {φ φ' : ℝ → ℝ} {Lφ M : ℝ} (hφ : ∀ x y, |φ x - φ y| ≤ Lφ * |x - y|)
    (hφ'm : Measurable φ') (hM : ∀ x, |φ' x| ≤ M) {ε : ℝ} (hε : 0 < ε) (η : ℝ) (ξ ξ' : Fin d → ℝ)
    (θ0 : ℕ → ℝ) :
    LocPoly 1 (fun θ r => adamMap φ φ' η ε (θ 0) ξ ξ' r) θ0 ∧
      LocPoly 1 (fun θ r => adamFeat φ' η ε (θ 0) ξ ξ' r ^ 2) θ0 := by
  have hM0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  have hc : LocPoly (k := d + 1) 1 (fun θ _ => θ 0) θ0 := LocPoly.coord zero_lt_one
  have hG : LocPoly (k := d + 1) 1 (fun _ r => vrow r * φ' (hrow ξ r)) θ0 :=
    LocPoly.of_row (measurable_vrow.mul (hφ'm.comp (measurable_hrow ξ))) hM0 1 fun r => by
      rw [abs_mul, pow_one, mul_comm M]
      exact mul_le_mul ((abs_vrow_le r).trans (le_one_add_norm r)) (hM _) (abs_nonneg _) (by positivity)
  have hA1 := ((hc.mul ((locPoly_hrow 1 θ0 ξ).comp hφ)).comp (adamDir_lip hε)).const_mul η
  have hS : LocPoly (k := d + 1) 1 (fun θ r => (∑ j, adamDir ε (θ 0 * (vrow r * φ' (hrow ξ r))
      * (ξ j * (1 / Real.sqrt d))) * ξ' j) * (1 / Real.sqrt d)) θ0 :=
    (LocPoly.sum Finset.univ fun j _ =>
      (((hc.mul hG).mul (LocPoly.const (ξ j * (1 / Real.sqrt d)))).comp (adamDir_lip hε)).mul
        (LocPoly.const (ξ' j))).mul (LocPoly.const _)
  refine ⟨?_, ?_⟩
  · exact ((locPoly_vrow 1 θ0).sub hA1).mul (((locPoly_hrow 1 θ0 ξ').sub (hS.const_mul η)).comp hφ)
  · exact ((hS.const_mul η).neg.mul (hS.const_mul η).neg).congr fun θ r => by
      simp only [adamFeat]
      ring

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

/-- **One μP Adam step: the feature change is Θ(1)**: ms(h̄' − h̄) → E adamFeat(χ̊, Z)². -/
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

end TensorEngine.Programs.Training
