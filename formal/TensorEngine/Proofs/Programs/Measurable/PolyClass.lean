/- Polynomially bounded tests form a test class (by `Smoothing.lean`; gap G5a, for `netsor_measurable_master_rate`).

   For Borel polynomially bounded φ: the polynomially bounded functions contain the constants, coordinates and inputs
   and are closed under sums and products; Borel members are μ_k-integrable (`polyMoments_limLaw`); F_* is polynomially
   bounded (`polyBounded_smoothStar`); and a member f at k + 1 has the polynomial envelopes
   H_f = A^r R^{rp} m_{rp} (1 + ‖u‖)^{rdp} at every order r and L_f = A R^p (V + 1) m_{p+2} (1 + ‖u‖)^{d(p+1)}/s₀
   of Lemma 4.3 (`polyClass`). -/
import TensorEngine.Proofs.Programs.Measurable.TestClass

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

/-- A Borel g with |g(x)| ≤ C(1 + |x|)^p is in L^r(N(0, 1)). -/
lemma memLp_of_le {g : ℝ → ℝ} (hg : Measurable g) {C : ℝ} {p : ℕ} (r : ℕ) (h : ∀ x, |g x| ≤ C * (1 + |x|) ^ p) :
    MemLp g r (gaussianReal 0 1) := by
  have habs : ∀ x : ℝ, |(1 + |x|) ^ p| = (1 + |x|) ^ p := fun x => abs_of_nonneg (by positivity)
  refine memLp_of_abs_le hg (by fun_prop) ((Limits.integrable_one_add_abs_pow (r * p) 1).congr
    (Eventually.of_forall fun x => ?_)) fun x => (habs x).symm ▸ h x
  simp only [habs, ← pow_mul, mul_comm p r]

/-- c(1 + ‖u‖)^m is Borel and polynomially bounded. -/
lemma measurable_polyBounded_pow {k : ℕ} (c : ℝ) (m : ℕ) :
    Measurable (fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m) ∧ PolyBounded fun u : Fin k → ℝ => c * (1 + ‖u‖) ^ m :=
  ⟨measurable_const.mul ((measurable_const.add continuous_norm.measurable).pow_const m),
    |c|, m, fun u => by rw [abs_mul, abs_of_nonneg (pow_nonneg (by positivity : (0 : ℝ) ≤ 1 + ‖u‖) m)]⟩

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ}

/-- **Polynomially bounded tests form a test class** for Borel polynomially bounded φ. -/
theorem polyClass (hφm : ∀ a, Measurable (φ a)) (hφ : ∀ a, PolyBounded (φ a)) :
    TestClass mat tr σ φ θ fun _ => PolyBounded where
  const_mem := PolyBounded.const
  add_mem := PolyBounded.add
  mul_mem := PolyBounded.mul
  eg_mem := polyBounded_eg
  inp_mem := polyBounded_inp hφ
  integrable hf hfb := (polyMoments_limLaw hφm hφ _).integrable hf.aestronglyMeasurable hfb
  smoothStar_mem _ hfb := polyBounded_smoothStar hφ hfb
  comp_mem hf r hr := hf.comp r hr
  envelope {k f} hf hfb r B s₀ S hs₀ := by
    obtain ⟨A, hA, p, hp⟩ := hfb.exists_nonneg
    have hf' := abs_comp_snoc_le hA hp
    have hfm : ∀ u : Fin k → ℝ, Measurable fun y => f (Fin.snoc (α := fun _ => ℝ) u y) := fun u =>
      hf.comp ((measurable_snoc k).comp (measurable_const.prodMk measurable_id))
    obtain ⟨V, hV, d, hd, hv⟩ := exists_regVec_bound (mat := mat) (tr := tr) (ν := limLaw mat tr σ φ θ k) hφ
    set R := 1 + |B| * V + |S|
    set Lc := A * R ^ p * (V + 1) * gaussAbsMoment (p + 2) / s₀
    have hLc : 0 ≤ Lc :=
      div_nonneg (mul_nonneg (by positivity) (integral_nonneg fun x => by positivity)) hs₀.le
    refine ⟨fun u => A ^ r * R ^ (r * p) * gaussAbsMoment (r * p) * (1 + ‖u‖) ^ (r * d * p),
      fun u => Lc * (1 + ‖u‖) ^ (d * (p + 1)), (measurable_polyBounded_pow _ _).1,
      (measurable_polyBounded_pow _ _).2, (measurable_polyBounded_pow _ _).1, (measurable_polyBounded_pow _ _).2,
      fun u => mul_nonneg hLc (by positivity), fun u a s ha hs hsS => ?_⟩
    replace ha := ha.trans (le_abs_self B)
    replace hsS := hsS.trans (le_abs_self S)
    refine ⟨memLp_of_le (C := A * R ^ p * (1 + ‖u‖) ^ (d * p)) (p := p) ((hfm u).comp (by fun_prop)) r
      (abs_smoothing_integrand_le hf' hd hV hv ha (hs₀.le.trans hs) hsS u),
      smoothing_moment_le hf' hd hV hv ha (hs₀.le.trans hs) hsS r u, fun a' s' ha' hs' hs'S => ?_⟩
    exact (abs_smoothK_sub_le hf' hfm hd hV hv ha (ha'.trans (le_abs_self B)) hs₀ hs hsS hs'
      (hs'S.trans (le_abs_self S)) u).trans_eq (by ring)

end TensorEngine.Programs.Measurable
