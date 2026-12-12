import TensorEngine.Proofs.Programs.Measurable.CtrlClass
import TensorEngine.Proofs.BorelFeedback.VarDim.SmoothWindowOsc

open MeasureTheory ProbabilityTheory Real
open scoped RealInnerProductSpace

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs.Measurable

variable {d : ℕ} {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

def ctrlAffine (g : Row (d+1) → ℝ) (v : Row d → H) (a : H) (s : ℝ) (u : Row d) (x : ℝ) :=
  g (Fin.snoc u (⟪a,v u⟫ + s*x))

def ctrlMean (g : Row (d+1) → ℝ) (v : Row d → H) (a : H) (s : ℝ) (u : Row d) :=
  ∫ x, ctrlAffine g v a s u x ∂gaussianReal 0 1

/-- Controlled Gaussian smoothing with regressors read from the retained class only. -/
lemma ctrl_kernel_bounds {g : Row (d+1) → ℝ} (hg : Measurable g) (hc : Controlled g)
    {v : Row d → H} {V : ℝ} (hV : 0 ≤ V) (hv : ∀ u, ‖v u‖ ≤ V * ‖u‖)
    (a₀ : H) {s₀ : ℝ} (hs₀ : 0 < s₀) (r : ℕ) :
    Controlled (ctrlMean g v a₀ s₀) ∧
    ∃ δ > (0 : ℝ), ∃ M L : Row d → ℝ, Measurable M ∧ Controlled M ∧
      Measurable L ∧ Controlled L ∧ (∀ u, 0 ≤ L u) ∧
      ∀ a s, dist a a₀ < δ → |s-s₀| < δ → ∀ u,
        MemLp (ctrlAffine g v a s u) r (gaussianReal 0 1) ∧
        (∫ x, |ctrlAffine g v a s u x| ^ r ∂gaussianReal 0 1) ≤ M u ∧
        |ctrlMean g v a s u - ctrlMean g v a₀ s₀ u| ≤ L u * (dist a a₀ + |s-s₀|) := by
  obtain ⟨β,h0,h2,hb⟩ := hc.exists_bound
  obtain ⟨A,Bf,hA,hBf,h⟩ := hb β le_rfl
  have hf := abs_snoc_ctrl_le hA hBf h0.le h
  have hfm : ∀ u : Row d, Measurable fun y => g (Fin.snoc u y) :=
    fun u => hg.comp ((measurable_snoc d).comp (measurable_const.prodMk measurable_id))
  constructor
  · exact ⟨A * subquadM 0 (Bf * cBeta β * s₀ ^ β) β,_,β,h0,h2,
      fun u => (abs_smoothK_ctrl_le hf hBf h0 h2 hV hv (le_refl ‖a₀‖) hs₀.le le_rfl u).trans_eq
        (by ring)⟩
  let B := ‖a₀‖+1
  let S := s₀+1
  let lo := s₀/2
  have hlo : 0 < lo := half_pos hs₀
  let D := Bf*cBeta β*(1+B*V)^β
  let E := Bf*cBeta β*S^β
  have hM (j : ℕ) : 0 ≤ subquadM j E β := integral_nonneg fun x => by positivity
  have hn (D : ℝ) : Measurable fun u : Row d => exp (D*‖u‖^β) :=
    (continuous_exp.comp (continuous_const.mul (continuous_norm.rpow_const fun _ => Or.inr h0.le))).measurable
  refine ⟨min 1 lo,lt_min one_pos hlo,fun u => A^r * exp (r*D*‖u‖^β) * subquadM 0 (r*E) β,
    fun u => A/lo * exp (D*‖u‖^β) * (V * subquadM 1 E β * ‖u‖ + (subquadM 0 E β + subquadM 2 E β)),
    (measurable_const.mul (hn _)).mul measurable_const,
    ((controlled_const _).mul (controlled_exp _ h0 h2)).mul (controlled_const _),
    (measurable_const.mul (hn _)).mul ((measurable_const.mul measurable_norm).add measurable_const),
    ((controlled_const _).mul (controlled_exp _ h0 h2)).mul
      (((controlled_const _).mul controlled_norm).add (controlled_const _)),?_,?_⟩
  · exact fun u => mul_nonneg (mul_nonneg (div_nonneg hA hlo.le) (exp_pos _).le)
      (add_nonneg (mul_nonneg (mul_nonneg hV (hM 1)) (norm_nonneg u)) (add_nonneg (hM 0) (hM 2)))
  intro a s ha hs u
  have hB : ‖a‖ ≤ B := by
    unfold B
    have ht := ha.trans_le (min_le_left _ _)
    rw [dist_eq_norm] at ht
    linarith [norm_sub_norm_le a a₀]
  have hs' : lo ≤ s := by
    have := (abs_lt.1 (hs.trans_le (min_le_right _ _))).1
    unfold lo at this ⊢
    linarith
  have hS : s ≤ S := by
    unfold S
    linarith [(abs_lt.1 (hs.trans_le (min_le_left _ _))).2]
  have hE : 0 ≤ E := mul_nonneg (mul_nonneg hBf (cBeta_nonneg β)) (rpow_nonneg (hlo.le.trans (hs'.trans hS)) _)
  refine ⟨memLp_of_ctrl ((hfm u).comp (by fun_prop)) hE h0 h2 r
    (abs_ctrl_integrand_le hf hBf h0.le hV hv hB (hlo.le.trans hs') hS u),
    ctrl_moment_le hf hBf h0 h2 hV hv hB (hlo.le.trans hs') hS r u,?_⟩
  rw [dist_eq_norm]
  exact (abs_smoothK_ctrl_sub_le hf hfm hBf h0 h2 hV hv hB (lt_add_one ‖a₀‖).le hlo hs' hS
    (half_lt_self hs₀).le (lt_add_one s₀).le u).trans_eq (by ring)

end TensorEngine.BorelFeedback.VarDim
