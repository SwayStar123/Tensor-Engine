import TensorEngine.Proofs.DyckTower.Pivot
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Finset Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.Tower

open Programs Programs.Measurable

open Real

private lemma ratio {D b q y : ℝ} (hD : 1 ≤ D) (hb : |b| ≤ D) (hy : |y| ≤ D)
    (hq : 0 < q) (hl : 1 ≤ q * D) (hu : q ≤ D) :
    exp (-(3*D^3)) * gaussDens 0 1 y ≤ gaussDens b (√q) y := by
  have hd : 0 < D := by linarith
  have he : (y - b)^2 / (2*q) ≤ 2 * D^3 := by
    rw [div_le_iff₀ (by positivity)]
    calc
      _ ≤ (D + D)^2 := by
        rw [← sq_abs]
        gcongr
        exact (abs_sub _ _).trans (add_le_add hy hb)
      _ = 4*D^2*1 := by ring
      _ ≤ 4*D^2*(q*D) := by gcongr
      _ = _ := by ring
  have hs : √q ≤ exp (D^3) :=
    (sqrt_le_iff.mpr ⟨hd.le, hu.trans (by nlinarith)⟩).trans
      ((le_trans (le_self_pow₀ hD (by decide : 3 ≠ 0)) (by linarith : D^3 ≤ D^3 + 1)).trans
        (add_one_le_exp _))
  rw [gaussDens, gaussDens, mul_one, sq_sqrt hq.le, ← mul_assoc, mul_comm _ (√(2*π))⁻¹,
    mul_assoc, mul_inv, mul_assoc]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  have he' : exp (-(3*D^3)) * exp (-(y - 0)^2 / (2*1^2)) ≤
      (exp (D^3))⁻¹ * exp (-(y-b)^2 / (2*q)) := by
    rw [← exp_neg, ← exp_add, ← exp_add, exp_le_exp]
    rw [neg_div, neg_div]
    linarith [sq_nonneg (y-0)]
  exact he'.trans (mul_le_mul_of_nonneg_right (one_div_le_one_div_of_le
    (sqrt_pos.mpr hq) hs |>.trans_eq (one_div _) |>.trans' (one_div _).symm.le) (exp_pos _).le)

private lemma oneDim {D b q : ℝ} (hD : 1 ≤ D) (hb : |b| ≤ D)
    (hq : 0 < q) (hl : 1 ≤ q * D) (hu : q ≤ D)
    {f : ℝ → ℝ≥0∞} (hf : Measurable f) (hz : ∀ y, D < |y| → f y = 0) :
    ENNReal.ofReal (exp (-(3*D^3))) * (∫⁻ y, f y ∂gaussianReal 0 1) ≤
      ∫⁻ x, f (b + √q * x) ∂gaussianReal 0 1 := by
  have e := lintegral_affine_gaussianReal one_pos 0 hf
  simp only [one_mul, zero_add] at e
  rw [e, lintegral_affine_gaussianReal (sqrt_pos.mpr hq) b hf,
    ← lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
  refine lintegral_mono fun y => ?_
  dsimp
  rcases le_or_gt |y| D with h | h
  · rw [← mul_assoc, ← ENNReal.ofReal_mul (exp_pos _).le]
    exact mul_le_mul_left (ENNReal.ofReal_le_ofReal (ratio hD hb h hq hl hu)) _
  simp [hz y h]

variable {M K : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {φ : (j : ℕ) → Row j → ℝ}
variable {γ : ℕ → ℝ}

/-- Population shift in the simple-use regression. -/
abbrev shift (mat : ℕ → Fin M) (tr : ℕ → Bool) (φ : (j : ℕ) → Row j → ℝ) (γ : ℕ → ℝ) (i : ℕ) :=
  meanStar mat tr 1 φ γ (law mat tr φ γ i)

/-- Compare the triangular row law with iid standard normals on a bounded box. -/
lemma boxDensity (hm : ∀ i, Measurable (φ i)) {D R : ℝ} (hD : 1 ≤ D) (hR : R ≤ D)
    (hmn : ∀ i < K, ∀ u, ‖u‖ ≤ R → |shift mat tr φ γ i u| ≤ D)
    (hq : ∀ i < K, 0 < pivot mat tr φ γ i ∧ 1 ≤ pivot mat tr φ γ i * D ∧ pivot mat tr φ γ i ≤ D)
    {f : Row K → ℝ≥0∞} (hf : Measurable f) (hz : ∀ u, R < ‖u‖ → f u = 0) :
    ENNReal.ofReal (exp (-(3*D^3))) ^ K * (∫⁻ u, f u ∂stdPi K) ≤ ∫⁻ u, f u ∂law mat tr φ γ K := by
  induction K with
  | zero =>
    have he : (stdPi 0) = Measure.dirac Fin.elim0 := by
      ext s _
      rcases s.eq_empty_or_nonempty with h | ⟨x,hx⟩
      · simp [h]
      have : s = Set.univ := Set.eq_univ_of_forall fun y => Subsingleton.elim x y ▸ hx
      simp [this]
    simp [he, law, limLaw]
  | succ k ih =>
    let F (u : Row k) (x : ℝ) := f (Fin.snoc u x)
    have hF : Measurable (Function.uncurry F) := hf.comp (measurable_snoc k)
    have hf' : Measurable fun u => ∫⁻ x, F u x ∂gaussianReal 0 1 := hF.lintegral_prod_right
    have hz' (u : Row k) (h : R < ‖u‖) : (∫⁻ x, F u x ∂gaussianReal 0 1) = 0 := by
      have he (x : ℝ) : F u x = 0 := by
        apply hz
        apply h.trans_le
        apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).mpr
        intro i
        simpa using norm_le_pi_norm (Fin.snoc (α := fun _ => ℝ) u x) i.castSucc
      simp [he]
    have h := ih (fun i hi => hmn i (by omega)) (fun i hi => hq i (by omega)) hf' hz'
    let μ := law mat tr φ γ k
    have : IsProbabilityMeasure μ := isProbabilityMeasure_limLaw hm k
    let S := stepRow mat tr 1 φ γ μ
    have hs : Measurable S := measurable_stepRow hm μ
    have hsn := measurePreserving_snocRow k
    change _ ≤ ∫⁻ u, f u ∂(μ.prod (gaussianReal 0 1)).map S
    rw [← hsn.map_eq, lintegral_map hf hsn.measurable,
      lintegral_prod (fun p => f (Fin.snoc p.1 p.2)) (hf.comp hsn.measurable).aemeasurable,
      lintegral_map hf hs,
      lintegral_prod (fun p => f (S p)) (hf.comp hs).aemeasurable, pow_succ', mul_assoc]
    apply (mul_le_mul_right h _).trans
    rw [← lintegral_const_mul _ hf']
    refine lintegral_mono fun u => ?_
    dsimp
    rcases le_or_gt ‖u‖ R with hu | hu
    · obtain ⟨hp,hl,hr⟩ := hq k (by omega)
      apply oneDim hD (hmn k (by omega) u hu) hp hl hr (f := F u)
        (hF.comp (measurable_const.prodMk measurable_id))
      intro y hy
      apply hz
      exact (hR.trans_lt hy).trans_le (by simpa using norm_le_pi_norm (Fin.snoc (α := fun _ => ℝ) u y) (Fin.last k))
    rw [hz' u hu, mul_zero]
    exact bot_le

end TensorEngine.BorelFeedback.VarDim.Tower
