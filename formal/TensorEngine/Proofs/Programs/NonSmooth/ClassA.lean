/- Members of class 𝒜 (P447 Corollaries 1.5, 1.6): a parameter-controlled map is jointly continuous wherever its
   frozen map is continuous, and a piecewise expression without kink atoms is continuous at a.e. evaluation point,
   so piecewise programs satisfying `KinksOK` are in class 𝒜 (`classA_of_pw`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NonSmooth.ClassADefs
import TensorEngine.Proofs.Programs.NonSmooth.PB

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

lemma stacked_append {a : ℕ} (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (m u : Fin a → ℝ) :
    stacked f (Fin.append m u) = f m u := by
  unfold stacked
  simp only [Fin.append_left, Fin.append_right]

/-- **Parameter control gives joint continuity** (TP III `defn:parameterControlled`, P70 eq. 19): if
    |φ(m; u) − φ(m₀; u)| ≤ f(m) φ̄(u) for m near m₀ (TP III's f may be ∞ elsewhere), with f continuous at m₀,
    f(m₀) = 0 and φ̄ polynomially bounded, then φ is jointly continuous at (m₀; u₀) wherever the frozen map
    φ(m₀; ·) is continuous at u₀. -/
lemma continuousAt_stacked_of_paramCtrl {a : ℕ} {φ : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {m₀ u₀ : Fin a → ℝ}
    {f φbar : (Fin a → ℝ) → ℝ} (hf0 : f m₀ = 0) (hf : ContinuousAt f m₀) {C : ℝ} {p : ℕ}
    (hbar : ∀ u, |φbar u| ≤ C * (1 + ‖u‖) ^ p) (hctrl : ∀ᶠ m in 𝓝 m₀, ∀ u, |φ m u - φ m₀ u| ≤ f m * φbar u)
    (hu : ContinuousAt (φ m₀) u₀) : ContinuousAt (stacked φ) (Fin.append m₀ u₀) := by
  have hC : 0 ≤ C := by
    have h0 := hbar 0
    simp only [norm_zero, add_zero, one_pow, mul_one] at h0
    exact (abs_nonneg (φbar 0)).trans h0
  rw [Metric.continuousAt_iff]
  intro ε hε
  obtain ⟨η₀, hη₀, hctrl_ball⟩ := Metric.eventually_nhds_iff.1 hctrl
  obtain ⟨η₁', hη₁', hu_ball⟩ := Metric.continuousAt_iff.1 hu (ε / 2) (by linarith)
  set η₁ : ℝ := min η₁' 1
  have hη₁ : 0 < η₁ := lt_min hη₁' one_pos
  set M : ℝ := C * (2 + ‖u₀‖) ^ p
  have hM : 0 ≤ M := mul_nonneg hC (by positivity)
  set εf : ℝ := ε / (2 * (M + 1))
  have hεf : 0 < εf := div_pos hε (by linarith)
  obtain ⟨η₂, hη₂, hf_ball⟩ := Metric.continuousAt_iff.1 hf εf hεf
  set η : ℝ := min η₀ (min η₁ η₂)
  have hη : 0 < η := lt_min hη₀ (lt_min hη₁ hη₂)
  refine ⟨η, hη, ?_⟩
  intro v hv
  set m : Fin a → ℝ := fun b => v (Fin.castAdd a b)
  set u : Fin a → ℝ := fun c => v (Fin.natAdd a c)
  have hv' : ‖v - Fin.append m₀ u₀‖ < η := by simpa [dist_eq_norm] using hv
  have hdm : dist m m₀ < η := by
    rw [dist_eq_norm]
    refine (pi_norm_lt_iff hη).2 fun b => ?_
    have hb := norm_le_pi_norm (v - Fin.append m₀ u₀) (Fin.castAdd a b)
    simp only [Pi.sub_apply, Fin.append_left] at hb ⊢
    exact hb.trans_lt hv'
  have hdu : dist u u₀ < η := by
    rw [dist_eq_norm]
    refine (pi_norm_lt_iff hη).2 fun c => ?_
    have hc := norm_le_pi_norm (v - Fin.append m₀ u₀) (Fin.natAdd a c)
    simp only [Pi.sub_apply, Fin.append_right] at hc ⊢
    exact hc.trans_lt hv'
  have hdm0 : dist m m₀ < η₀ := hdm.trans_le (min_le_left _ _)
  have hdm2 : dist m m₀ < η₂ := hdm.trans_le ((min_le_right _ _).trans (min_le_right _ _))
  have hdu1 : dist u u₀ < η₁ := hdu.trans_le ((min_le_right _ _).trans (min_le_left _ _))
  have hdu1' : dist u u₀ < η₁' := hdu1.trans_le (min_le_left _ _)
  have hdu_one : ‖u - u₀‖ < 1 := by simpa [dist_eq_norm] using hdu1.trans_le (min_le_right _ _)
  have h1 : |φ m₀ u - φ m₀ u₀| < ε / 2 := by simpa [Real.dist_eq] using hu_ball hdu1'
  have hfm : |f m| < εf := by simpa [Real.dist_eq, hf0, sub_zero] using hf_ball hdm2
  have hnu : ‖u‖ ≤ ‖u₀‖ + 1 := by
    have htri : ‖u‖ ≤ ‖u - u₀‖ + ‖u₀‖ := by simpa [sub_add_cancel] using norm_add_le (u - u₀) u₀
    linarith
  have h1u : 1 + ‖u‖ ≤ 2 + ‖u₀‖ := by linarith
  have hnonneg : 0 ≤ 1 + ‖u‖ := by linarith [norm_nonneg u]
  have hbu : |φbar u| ≤ M :=
    (hbar u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hnonneg h1u p) hC)
  have h2 : |φ m u - φ m₀ u| < ε / 2 := by
    have hle : |φ m u - φ m₀ u| ≤ |f m| * M :=
      calc |φ m u - φ m₀ u| ≤ f m * φbar u := hctrl_ball hdm0 u
        _ ≤ |f m * φbar u| := le_abs_self _
        _ = |f m| * |φbar u| := abs_mul _ _
        _ ≤ |f m| * M := mul_le_mul_of_nonneg_left hbu (abs_nonneg _)
    have hlt1 : |f m| * M ≤ |f m| * (M + 1) :=
      mul_le_mul_of_nonneg_left (le_add_of_nonneg_right zero_le_one) (abs_nonneg _)
    have hlt2 : |f m| * (M + 1) < εf * (M + 1) := mul_lt_mul_of_pos_right hfm (by linarith)
    have heq : εf * (M + 1) = ε / 2 := by
      calc εf * (M + 1) = ε / 2 / (M + 1) * (M + 1) := by
            dsimp only [εf]
            rw [div_div]
        _ = ε / 2 := div_mul_cancel₀ (ε / 2) (by linarith : (0 : ℝ) < M + 1).ne'
    linarith
  rw [Real.dist_eq, stacked_append]
  change |φ m u - φ m₀ u₀| < ε
  have htri := abs_sub_le (φ m u) (φ m₀ u) (φ m₀ u₀)
  linarith

lemma stacked_pwFun (e : (a : ℕ) → PExpr (a + a)) (a : ℕ) : stacked (pwFun e a) = (e a).eval := by
  funext v
  unfold stacked pwFun
  congr 1
  funext i
  refine Fin.addCases (fun b => ?_) (fun c => ?_) i
  · simp only [Fin.append_left]
  · simp only [Fin.append_right]

private lemma continuousAt_heav {x : ℝ} (hx : x ≠ 0) : ContinuousAt heav x := by
  rw [Metric.continuousAt_iff]
  intro ε hε
  refine ⟨|x|, abs_pos.2 hx, ?_⟩
  intro y hy
  rw [Real.dist_eq] at hy
  rw [heav_eq_of_lt hy, dist_self]
  exact hε

/-- A well-formed piecewise expression is continuous at u ω for μ-a.e. ω when its kinks have no atom. -/
lemma PExpr.ae_continuousAt_eval {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {u : Ω → Fin d → ℝ}
    (e : PExpr d) (he : e.WF) (hk : e.NoKinkAtom μ u) : ∀ᵐ ω ∂μ, ContinuousAt e.eval (u ω) :=
  match e, he, hk with
  | .var j, _, _ => ae_of_all _ fun _ => (continuous_apply j).continuousAt
  | .comp _ args, ⟨⟨_, _, hg⟩, ha⟩, hk => by
    have ih : ∀ i, ∀ᵐ ω ∂μ, ContinuousAt (args i).eval (u ω) :=
      fun i => PExpr.ae_continuousAt_eval (args i) (ha i) (hk i)
    filter_upwards [ae_all_iff.2 ih] with ω hω
    exact hg.continuous.continuousAt.comp (continuousAt_pi.2 hω)
  | .step κ, he, ⟨hk1, hk2⟩ => by
    have ih : ∀ᵐ ω ∂μ, ContinuousAt κ.eval (u ω) := PExpr.ae_continuousAt_eval κ he hk1
    have hne : ∀ᵐ ω ∂μ, κ.eval (u ω) ≠ 0 := by
      rw [ae_iff]
      simpa using hk2
    filter_upwards [ih, hne] with ω hc h0
    exact (continuousAt_heav h0).comp hc

lemma PExpr.regAt_eval {d k : ℕ} {pt : (Fin k → ℝ) → Fin d → ℝ} (e : PExpr d) (he : e.WF)
    (hk : e.NoKinkAtom (stdPi k) pt) : RegAt e.eval pt :=
  ⟨(PB.eval (m := d) (u := fun i ξ => ξ i) PB.coord e he).2, PExpr.ae_continuousAt_eval e he hk⟩

/-- **Piecewise programs without kink atoms are in class 𝒜.** -/
theorem classA_of_pw {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}
    (hφ : PWF eφ) (hψ : PWF eψ) {K : ℕ} (hKO : KinksOK mat tr σ eφ eψ K) :
    ClassA mat tr σ (pwFun eφ) (pwFun eψ) K :=
  ⟨fun a => by
    rw [stacked_pwFun]
    exact PExpr.measurable_eval (eφ a) (hφ a),
   fun b => by
    rw [stacked_pwFun]
    exact PExpr.measurable_eval (eψ b) (hψ b),
   fun a ha => by
    rw [stacked_pwFun]
    exact PExpr.regAt_eval (eφ a) (hφ a) (hKO.1 a ha),
   fun b hb => by
    rw [stacked_pwFun]
    exact PExpr.regAt_eval (eψ b) (hψ b) (hKO.2 b hb)⟩

end TensorEngine.Programs.GenX.NonSmooth
