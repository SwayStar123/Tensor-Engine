/- Gaussian witness inputs at init on the width ray: a scaled row of the `input` source's block (`gaussRow`), within an
   exact certificate with entry fourth moment 3 at its scale's exponent (also `gmix = 1`: a point-mass mixture). -/
import TensorEngine.AbsInt.Witness

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory ProbabilityTheory

/-- `f` of one coordinate has `f`'s standard Gaussian expectation. -/
theorem coord_comp {f : ℝ → ℝ} (q : ℕ × ℕ) (hm : Measurable f) (hf : Integrable f (gaussianReal 0 1)) :
    Integrable (fun ω : WΩ => f (ω q)) gaussianEntries ∧
      ∫ ω, f (ω q) ∂gaussianEntries = ∫ z, f z ∂gaussianReal 0 1 :=
  ⟨(coord_hasLaw q).integrable_comp hf, (coord_hasLaw q).integral_comp hm.aestronglyMeasurable⟩

/-- An average of `n > 0` integrable terms of expectation `v` has expectation `v`. -/
theorem avg_integral {n : ℕ} (hn : 0 < n) {F : ℕ → WΩ → ℝ} {v : ℝ}
    (hF : ∀ j, Integrable (F j) gaussianEntries ∧ ∫ ω, F j ω ∂gaussianEntries = v) :
    Integrable (fun ω => (∑ j ∈ Finset.range n, F j ω) / n) gaussianEntries ∧
      ∫ ω, (∑ j ∈ Finset.range n, F j ω) / n ∂gaussianEntries = v := by
  refine ⟨(integrable_finsetSum _ fun j _ => (hF j).1).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun j _ => (hF j).1]
  simp only [fun j => (hF j).2, Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  field_simp

theorem abs_pow_four (z : ℝ) : |z| ^ 4 = z ^ 4 := Even.pow_abs (by decide) z

theorem gaussian_abs_pow_four : ∫ z, |z| ^ 4 ∂gaussianReal 0 1 = 3 := by
  simp only [abs_pow_four, Limits.integral_pow_four_gaussianReal]
  norm_num

/-- Row `k` of the `input` source's block scaled by `s N`: entries `s N ω (2⌈N⌉ + k, j)`, iid N(0, s N²). -/
noncomputable def gaussRow (k : ℕ) (s : ℝ → ℝ) (N : ℝ) (ω : WΩ) (j : ℕ) : ℝ :=
    s N * ω (2 * ⌈N⌉₊ + k, j)

/-- `gaussRow`'s average `p`-th absolute moment over `d > 0` entries: `|s N|^p E|Z|^p`. -/
theorem gaussRow_moment (k p : ℕ) (s : ℝ → ℝ) {d : ℕ} (hd : 0 < d) (N : ℝ) :
    Integrable (fun ω => (∑ j ∈ Finset.range d, |gaussRow k s N ω j| ^ p) / d) gaussianEntries ∧
      ∫ ω, (∑ j ∈ Finset.range d, |gaussRow k s N ω j| ^ p) / d ∂gaussianEntries =
        |s N| ^ p * ∫ z, |z| ^ p ∂gaussianReal 0 1 :=
  avg_integral hd fun j => by
    have hi : Integrable (fun z => |s N * z| ^ p) (gaussianReal 0 1) :=
      ((Limits.integrable_abs_pow_gaussian p 1).const_mul (|s N| ^ p)).congr
        (ae_of_all _ fun z => by simp only [abs_mul, mul_pow])
    obtain ⟨h1, h2⟩ := coord_comp (2 * ⌈N⌉₊ + k, j) (by fun_prop) hi
    refine ⟨h1, h2.trans ?_⟩
    simp only [abs_mul, mul_pow, integral_const_mul]

theorem measurable_gaussRow (k : ℕ) (s : ℝ → ℝ) (N : ℝ) {n : ℕ} :
    Measurable fun ω (j : Fin n) => gaussRow k s N ω j :=
  measurable_pi_iff.mpr fun _ => (measurable_pi_apply _).const_mul _

/-- The scale of width¹: `N² = N^(2 val width¹)`. -/
theorem width_sq (N : ℝ) : N ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width 1)) := by
  rw [val_wwidth, ← Real.rpow_natCast]
  norm_num

/-- The scale of width^q: `(N^q)² = N^(2 val width^q)`. -/
theorem width_pow_sq (q : ℚ) {N : ℝ} (hN : 1 ≤ N) :
    (N ^ (q : ℝ)) ^ 2 = N ^ (2 * val wA (fun _ => 1) (Mlp2.width q)) := by
  rw [val_wwidth, ← Real.rpow_natCast, ← Real.rpow_mul (by linarith)]
  ring_nf

/-- `gaussRow`'s certificate at exponent `e`: exact, entry fourth moment 3, a function of the `input` draw. -/
def gaussRowCert (e : Exp) : Cert := ⟨e, 1, some 1, 1, [], { m4 := some 3 }, some ["input"]⟩

/-- `gaussRow` of any nonempty size, its scale `s² = N^(2 val e)`, lies within `gaussRowCert e`. -/
theorem gaussRow_conc (asm : String → Prop) (k : ℕ) {s : ℝ → ℝ} {e : Exp}
    (hs : ∀ N : ℝ, 1 ≤ N → s N ^ 2 = N ^ (2 * val wA (fun _ => 1) e)) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow k s) (gaussRowCert e) := by
  have h2 := fun N hN => gaussRow_moment k 2 s (hd N hN) N
  have h4 := fun N hN => gaussRow_moment k 4 s (hd N hN) N
  simp only [sq_abs, abs_pow_four] at h2 h4
  have hE : ∀ N : ℝ, 1 ≤ N → ems gaussianEntries d (gaussRow k s) N = N ^ (2 * val wA (fun _ => 1) e) :=
    fun N hN => by
      rw [ems]
      simp only [ms]
      rw [(h2 N hN).2, integral_sq_gaussianReal_zero, hs N hN]
      simp
  refine ⟨fun _ => ⟨fun N hN _ => (h2 N hN).1, ⟨fun l hl => by cases hl; exact one_pos, fun N hN _ =>
    ⟨by simp [gaussRowCert, hE N hN], fun l hl => by cases hl; simp [gaussRowCert, hE N hN]⟩⟩⟩,
    fun _ => ⟨⟨fun M hM N hN _ => ?_, fun _ h => by simp [gaussRowCert] at h, fun _ h =>
        by simp [gaussRowCert] at h⟩,
        fun N _ => ?_,
      fun N _ => measurable_gaussRow k s N⟩⟩
  · cases hM
    refine ⟨(h4 N hN).1, le_of_eq ?_⟩
    have hN0 : 0 ≤ N := by linarith
    simp only [ms4]
    rw [(h4 N hN).2, Limits.integral_pow_four_gaussianReal, show s N ^ 4 = (s N ^ 2) ^ 2 by ring, hs N hN,
      ← Real.rpow_natCast, ← Real.rpow_mul hN0]
    simp only [gaussRowCert]
    ring_nf
    simp
  · let _ : MeasurableSpace WΩ := ⨆ l ∈ ["input"], witnessSrc l N
    exact measurable_pi_iff.mpr fun j => ((measurable_coordSigma (B := witnessBlocks "input" N)
      (q := (2 * ⌈N⌉₊ + k, j)) (by simp [witnessBlocks])).mono
      (le_iSup₂ (f := fun l (_ : l ∈ ["input"]) => witnessSrc l N) "input" (by simp)) le_rfl).const_mul _

/-- `gaussRowCert e` with the Gaussian law as a mixture (`gmix = 1`: a point mass at the variance). -/
def gaussRowMixCert (e : Exp) : Cert := { gaussRowCert e with law := { m4 := some 3, gmix := some 1 } }

/-- `gaussRow` of any nonempty size, its scale `s² = N^(2 val e)`, lies within `gaussRowMixCert e`. -/
theorem gaussRow_conc_mix (asm : String → Prop) (k : ℕ) {s : ℝ → ℝ} {e : Exp}
    (hs : ∀ N : ℝ, 1 ≤ N → s N ^ 2 = N ^ (2 * val wA (fun _ => 1) e)) {d : ℝ → ℕ}
    (hd : ∀ N : ℝ, 1 ≤ N → 0 < d N) :
    ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries d (gaussRow k s) (gaussRowMixCert e) := by
  obtain ⟨hc, hf⟩ := gaussRow_conc asm k hs hd
  refine ⟨hc, fun hst => ?_⟩
  obtain ⟨⟨h4, -, -⟩, hdep, hmeas⟩ := hf hst
  refine ⟨⟨h4, fun T hT N hN _ => ?_, fun _ h => by simp [gaussRowMixCert] at h⟩, hdep, hmeas⟩
  obtain rfl : T = 1 := (Option.some.inj hT).symm
  refine ⟨fun _ => Measure.dirac (s N ^ 2).toNNReal, fun i _ => ⟨?_, by simp, ?_⟩⟩
  · have h1 : HasLaw (fun ω : WΩ => ω (2 * ⌈N⌉₊ + k, i)) (gaussMix (Measure.dirac 1)) gaussianEntries := by
      rw [gaussMix, Measure.dirac_bind measurable_gaussianReal_var]
      exact coord_hasLaw _
    have h := hasLaw_gaussMix_const_mul h1 (s N)
    rw [Measure.map_dirac, mul_one] at h
    exact h
  · unfold MixRatio
    rw [lintegral_dirac, lintegral_dirac, Real.coe_toNNReal _ (sq_nonneg _), hs N hN, one_mul,
      ← ENNReal.ofReal_mul (by positivity)]
    exact ENNReal.ofReal_le_ofReal (le_of_eq (by simp [gaussRowMixCert, gaussRowCert]; ring))

theorem gaussian_abs_sq : ∫ z, |z| ^ 2 ∂gaussianReal 0 1 = 1 := by
  simp [sq_abs, integral_sq_gaussianReal_zero]

end TensorEngine.AbsInt
