/- The first forward pivot and the positive limit of ⟨|tanh h2_0|⟩_n.

   * `pivot_fI_zero`: the limit pivot of the first forward use of W is nonzero when act is nonzero somewhere (a
     first-of-class pivot, `GenX.pivot_first_ne`; unlike the transposed pivots it needs no ℓ' or act' condition);
   * `absTanh_cvp`: ⟨|tanh h2_0|⟩_n converges in probability under the iid network law to a limit L0 > 0: the
     limit h2*_0 is the nondegenerate Gaussian (pivot) ξ_2 shifted by the constant η Fs_0 (Fs_0 is the forward
     outer term of an empty history), and |tanh| vanishes at a single point. -/
import TensorEngine.Proofs.Programs.Adam.Eps0
import TensorEngine.Proofs.Programs.Adam.TanhAdam

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX Limits

section Pivot

variable {c : Cfg} (hc : Reg c) {T : ℕ} {Fs Gs : OuterFns} (hF : OuterPL Fs) (hG : OuterPL Gs)
include hc hF hG

/-- **The pivot of the first forward use of W is nonzero** when act is not identically 0: its limit input
    x1_0 = act(ξ_0) is not a.e. 0. -/
theorem pivot_fI_zero (hact : ∃ a, c.act a ≠ 0) :
    cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (fI 0)
      (GenX.thetaStarG (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) (idealPsi c Fs Gs) (K T) (fI 0))) (fI 0) (fI 0)
      ≠ 0 := by
  obtain ⟨a, ha⟩ := hact
  have hfirst : ∀ s < fI 0, cls (aMat T) aTr s ≠ cls (aMat T) aTr (fI 0) := by
    intro s hs hcl
    have hsK : s < K T := by
      unfold fI at hs
      have := piv_K_ge T
      omega
    have := piv_cls_fI T hsK hcl
    unfold fI at hs
    omega
  refine GenX.pivot_first_ne _ _ _ _ _ (jointPL_idealPhi hc hF hG) hfirst (fun _ => a) ?_
  rw [piv_inp, phiRow_fI]
  unfold x1
  have hk0 : 0 < fI 0 := by
    unfold fI
    omega
  rw [h1_zero, (limP c T Fs Gs).pRow_first hk0 (piv_phi_lt_two c Fs Gs (by norm_num)) (piv_first_two T (by norm_num))]
  exact ha

end Pivot

section Row

variable (c : Cfg) (T : ℕ) (Fs Gs : OuterFns)

/-- The limit row at the first forward use of W: its pivot times its own Gaussian coordinate. -/
lemma uStar_fI_zero (ξ : Fin (K T) → ℝ) :
    uStar c T Fs Gs ξ (fI 0) = GenX.pg (thStar c T Fs Gs) 0 (fI 0) (fI 0) * ξ ⟨fI 0, fI_lt_K (Nat.zero_le T)⟩ := by
  have hk : ∀ s < fI 0, aMat T s ≠ aMat T (fI 0) := by
    intro s hs hm
    have hW : ¬ IsW s := by
      unfold IsW
      unfold fI at hs
      omega
    have hsK : s < K T := by
      unfold fI at hs
      have := piv_K_ge T
      omega
    have h := piv_aMat_ne_zero T hsK hW
    rw [hm, aMat_fI] at h
    simp at h
  unfold uStar thStar
  simp only [eg, fI_lt_K (Nat.zero_le T), ↓reduceDIte]
  exact GenX.zG_first_use (aMat T) aTr (fun _ => 1) (idealPhi c Fs Gs) hk (K T) (fI_lt_K (Nat.zero_le T)) _ ξ

/-- The forward outer term of the empty history does not depend on the row. -/
lemma zStar_zero_const (ξ ξ' : Fin (K T) → ℝ) : zStar c T Fs Gs ξ 0 = zStar c T Fs Gs ξ' 0 := by
  unfold zStar
  rw [idealZ_eq, idealZ_eq]
  unfold evIdeal
  simp only [↓reduceIte]
  exact congrArg (Fs (0 / 3)) (funext fun r => r.elim0)

end Row

section Positive

lemma reg_eps0Cfg {η β₁ β₂ ε : ℝ} (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) : Reg (eps0Cfg η β₁ β₂ ε) :=
  { reg_tanhCfg (η := η) (β₁ := β₁) hβ₂ hβ₂' hε with
    dl := ⟨1, zero_le_one, fun x y => by
      show |x - y| ≤ 1 * |x - y|
      rw [one_mul]⟩ }

variable {c : Cfg} (hc : Reg c)
include hc

/-- **The limit of ⟨|tanh h2_0|⟩_n is positive.** The limit h2*_0 = (pivot) ξ_2 − η Fs_0 is a nondegenerate affine
    function of one Gaussian coordinate and |tanh| vanishes at a single point. -/
theorem absTanh_limit_pos (hact : ∃ a, c.act a ≠ 0) :
    0 < ∫ ξ, |Real.tanh (trainQ c 2 0 (uStar c 0 (Fstar c 0) (Gstar c 0) ξ) (zStar c 0 (Fstar c 0) (Gstar c 0) ξ))|
      ∂(stdPi (K 0)) := by
  set Fs := Fstar c 0
  set Gs := Gstar c 0
  have hfirst : ∀ s < fI 0, cls (aMat 0) aTr s ≠ cls (aMat 0) aTr (fI 0) := by
    intro s hs hcl
    have hsK : s < K 0 := by
      unfold fI at hs
      have := piv_K_ge 0
      omega
    have := piv_cls_fI 0 hsK hcl
    unfold fI at hs
    omega
  have hp : GenX.pg (thStar c 0 Fs Gs) 0 (fI 0) (fI 0) ≠ 0 := by
    have h := pivot_fI_zero hc (hc.pwHyp (T := 0)).hF (hc.pwHyp (T := 0)).hG (T := 0) hact
    rwa [cholRec_first _ _ hfirst, ← GenX.pivotStar_first _ _ _ _ _ (fI_lt_K (Nat.zero_le 0)) hfirst] at h
  set p := GenX.pg (thStar c 0 Fs Gs) 0 (fI 0) (fI 0)
  set k0 := zStar c 0 Fs Gs 0 0
  have hfun : (fun ξ : Fin (K 0) → ℝ =>
      |Real.tanh (trainQ c 2 0 (uStar c 0 Fs Gs ξ) (zStar c 0 Fs Gs ξ))|)
      = fun ξ => |Real.tanh (p * ξ ⟨fI 0, fI_lt_K (Nat.zero_le 0)⟩ - c.η * k0)| := by
    funext ξ
    show |Real.tanh (uStar c 0 Fs Gs ξ (fI 0) - c.η * zStar c 0 Fs Gs ξ (3 * 0))| = _
    rw [uStar_fI_zero, mul_zero, zStar_zero_const c 0 Fs Gs ξ 0]
  rw [hfun]
  have hcont : Continuous fun ξ : Fin (K 0) → ℝ =>
      |Real.tanh (p * ξ ⟨fI 0, fI_lt_K (Nat.zero_le 0)⟩ - c.η * k0)| :=
    (lip_tanh.continuous.comp ((continuous_const.mul (continuous_apply _)).sub continuous_const)).abs
  have := isOpenPosMeasure_stdPi (K 0)
  refine integral_pos_of_integrable_nonneg_nonzero (x := fun _ => (c.η * k0 + 1) / p) hcont ?_
    (fun ξ => abs_nonneg _) ?_
  · refine Integrable.of_bound hcont.aestronglyMeasurable 1 (Eventually.of_forall fun ξ => ?_)
    rw [Real.norm_eq_abs, abs_abs]
    exact (Real.abs_tanh_lt_one _).le
  · simp only [mul_div_cancel₀ _ hp, add_sub_cancel_left]
    exact abs_ne_zero.2 fun h => one_ne_zero (Real.tanh_injective (h.trans Real.tanh_zero.symm))

end Positive

/-- A Lipschitz function of one coordinate is pseudo-Lipschitz of degree 1. -/
lemma pl_coord {k : ℕ} {g : ℝ → ℝ} (hg : Lip g) (j : Fin k) :
    ∃ L, PseudoLipschitz (fun u : Fin k → ℝ => g (u j)) L 1 := by
  obtain ⟨L, hL0, hL⟩ := hg
  refine ⟨L, fun u u' => ?_⟩
  have h1 : |u j - u' j| ≤ ‖u - u'‖ := by simpa using norm_le_pi_norm (u - u') j
  have h2 : (1 : ℝ) ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u, norm_nonneg u']
  calc |g (u j) - g (u' j)| ≤ L * |u j - u' j| := hL _ _
    _ ≤ L * ‖u - u'‖ := by gcongr
    _ ≤ L * (1 + ‖u‖ + ‖u'‖) ^ 1 * ‖u - u'‖ := by
        rw [pow_one]
        nlinarith [mul_nonneg hL0 (norm_nonneg (u - u')), norm_nonneg (u - u'), norm_nonneg u, norm_nonneg u']

/-- **Under the iid network law, ⟨|tanh h2_0|⟩_n converges in probability to a positive constant.** -/
theorem absTanh_cvp : ∃ L0 : ℝ, 0 < L0 ∧ CvP (fun n => netLawD 2 n) (fun _ θ => absTanhAvg θ) L0 := by
  have hc : Reg (eps0Cfg 1 0 (1 / 2) 1) := reg_eps0Cfg (by norm_num) (by norm_num) one_pos
  obtain ⟨L, hL⟩ := pl_coord (k := 1) (g := fun x => |Real.tanh x|) (j := 0)
    (let ⟨L, hL0, hL⟩ := lip_tanh
     ⟨L, hL0, fun x y => (abs_abs_sub_abs_le_abs_sub _ _).trans (hL x y)⟩)
  have h := adam_avg_limit_netLaw hc.regA hc.dactB hc.dact (T := 0) ![((2 : Fin 5), 0)] (fun d => by simp) hL
  have hact : ∃ a, (eps0Cfg 1 0 (1 / 2) 1).act a ≠ 0 :=
    ⟨1, fun h => one_ne_zero (Real.tanh_injective (h.trans Real.tanh_zero.symm))⟩
  have hp := absTanh_limit_pos hc hact
  refine ⟨_, hp, fun ε hε => ?_⟩
  have h' := h ε hε
  have e : ∀ n (θ : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ)), absTanhAvg θ
      = (∑ i, (fun u : Fin 1 → ℝ => |Real.tanh (u 0)|) fun d => stateQ (eps0Cfg 1 0 (1 / 2) 1)
          (run (eps0Cfg 1 0 (1 / 2) 1) (networkState θ) (![((2 : Fin 5), 0)] d).2) (![((2 : Fin 5), 0)] d).1 i) / n :=
    fun n θ => rfl
  simp only [e]
  exact h'
