/- Polynomially bounded tests form a test class (P76 §5.2, Lemma 4.3; gap G5a, Theorem A).

   For Borel polynomially bounded φ: the polynomially bounded functions contain the constants, coordinates and inputs
   and are closed under sums and products; Borel members are μ_k-integrable (`polyMoments_limLaw`); F_* is polynomially
   bounded (`polyBounded_smoothStar`); and a member f at k + 1 has the polynomial envelopes
   H_f = A¹²R^{12p} m_{12p} (1 + ‖u‖)^{12dp} and L_f = A R^p (V + 1) m_{p+2} (1 + ‖u‖)^{d(p+1)}/s₀ of Lemma 4.3
   (`polyClass`). -/
import TensorEngine.Proofs.Programs.Measurable.TestClass

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- A Borel g with |g(x)| ≤ C(1 + |x|)^p is in L¹²(N(0, 1)). -/
lemma memLp_twelve_of_le {g : ℝ → ℝ} (hg : Measurable g) {C : ℝ} {p : ℕ} (h : ∀ x, |g x| ≤ C * (1 + |x|) ^ p) :
    MemLp g 12 (gaussianReal 0 1) := by
  have hm : MemLp (fun x : ℝ => (1 + |x|) ^ p) 12 (gaussianReal 0 1) := by
    refine (integrable_norm_rpow_iff (by fun_prop) (by norm_num) (by norm_num)).1 ?_
    refine (Limits.integrable_one_add_abs_pow (12 * p) 1).congr (Eventually.of_forall fun x => ?_)
    have h12 : (12 : ℝ≥0∞).toReal = ((12 : ℕ) : ℝ) := by norm_num
    show (1 + |x|) ^ (12 * p) = ‖(1 + |x|) ^ p‖ ^ (12 : ℝ≥0∞).toReal
    rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + |x|) p), h12, Real.rpow_natCast, ← pow_mul, mul_comm]
  exact (hm.const_mul C).of_le hg.aestronglyMeasurable (Eventually.of_forall fun x => by
    rw [Real.norm_eq_abs, Real.norm_eq_abs]
    exact (h x).trans (le_abs_self _))

/-- c(1 + ‖u‖)^m is Borel and polynomially bounded. -/
lemma measurable_polyBounded_pow {k : ℕ} (c : ℝ) (m : ℕ) :
    Measurable (fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m) ∧ PolyBounded fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m :=
  ⟨measurable_const.mul ((measurable_const.add continuous_norm.measurable).pow_const m),
    |c|, m, fun u => by rw [abs_mul, abs_of_nonneg (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) m)]⟩

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- **Polynomially bounded tests form a test class** for Borel polynomially bounded φ. -/
theorem polyClass (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) :
    TestClass mat tr σ φ fun _ => PolyBounded where
  const_mem := PolyBounded.const
  add_mem := PolyBounded.add
  mul_mem := PolyBounded.mul
  eg_mem := polyBounded_eg
  inp_mem := polyBounded_inp hφ
  integrable hf hfb := (polyMoments_limLaw hφm hφ _).integrable hf.aestronglyMeasurable hfb
  smoothStar_mem _ hfb := polyBounded_smoothStar hφ hfb
  envelope {k f} hf hfb B s₀ S hs₀ := by
    obtain ⟨A, hA, p, hp⟩ := hfb.exists_nonneg
    have hf' := abs_comp_snoc_le hA hp
    have hfm : ∀ u : Fin k → ℝ, Measurable fun y => f (Fin.snoc (α := fun _ => ℝ) u y) := fun u =>
      hf.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
    obtain ⟨V, hV, d, hd, hv⟩ := exists_regVec_bound (mat := mat) (tr := tr) (ν := limLaw mat tr σ φ k) hφ
    set R := 1 + |B| * V + |S|
    set Lc := A * R ^ p * (V + 1) * gaussAbsMoment (p + 2) / s₀
    have hLc : 0 ≤ Lc :=
      div_nonneg (mul_nonneg (by positivity) (integral_nonneg fun x => by positivity)) hs₀.le
    refine ⟨fun u => A ^ 12 * R ^ (12 * p) * gaussAbsMoment (12 * p) * (1 + ‖u‖) ^ (12 * d * p),
      fun u => Lc * (1 + ‖u‖) ^ (d * (p + 1)), (measurable_polyBounded_pow _ _).1,
      (measurable_polyBounded_pow _ _).2, (measurable_polyBounded_pow _ _).1, (measurable_polyBounded_pow _ _).2,
      fun u => mul_nonneg hLc (by positivity), fun u a s ha hs hsS => ?_⟩
    replace ha := ha.trans (le_abs_self B)
    replace hsS := hsS.trans (le_abs_self S)
    refine ⟨memLp_twelve_of_le (C := A * R ^ p * (1 + ‖u‖) ^ (d * p)) (p := p) ((hfm u).comp (by fun_prop))
      (abs_smoothing_integrand_le hf' hd hV hv ha (hs₀.le.trans hs) hsS u),
      smoothing_moment_le hf' hd hV hv ha (hs₀.le.trans hs) hsS u, fun a' s' ha' hs' hs'S => ?_⟩
    exact (abs_smoothK_sub_le hf' hfm hd hV hv ha (ha'.trans (le_abs_self B)) hs₀ hs hsS hs'
      (hs'S.trans (le_abs_self S)) u).trans_eq (by ring)

end TensorEngine.Programs.Measurable
