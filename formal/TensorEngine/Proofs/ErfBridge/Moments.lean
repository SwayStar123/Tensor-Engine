/- The moments J_m(t) = ∫_0^∞ u^m e^{−u²−2tu} du, t ≥ 0: finite and positive, with the recurrences obtained by
   integrating d/du [u^m e^{−u²−2tu}] over (0, ∞):
     2 J_1 + 2 t J_0 = 1,    (n + 1) J_n = 2 J_{n+2} + 2 t J_{n+1}.
   With ρ_n = J_{n+1}/J_n > 0 these read ρ_n (t + ρ_{n+1}) = (n + 1)/2 and J_0 = 1/(2 (t + ρ_0)): Laplace's
   continued fraction for erfc (`Erfc.lean` relates J_0 to erfc). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.FunProp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Push

open MeasureTheory Set Filter Topology

namespace TensorEngine.ErfBridge

/-- The integrand u^m e^{−u²−2tu}. -/
noncomputable def mw (t : ℝ) (m : ℕ) (u : ℝ) : ℝ := u ^ m * Real.exp (-u ^ 2 - 2 * t * u)

/-- J_m(t). -/
noncomputable def mom (t : ℝ) (m : ℕ) : ℝ := ∫ u in Ioi (0 : ℝ), mw t m u

lemma continuous_mw (t : ℝ) (m : ℕ) : Continuous (mw t m) := by
  unfold mw; fun_prop

lemma mw_nonneg (t : ℝ) (m : ℕ) {u : ℝ} (hu : 0 ≤ u) : 0 ≤ mw t m u := by
  unfold mw; positivity

lemma mw_pos (t : ℝ) (m : ℕ) {u : ℝ} (hu : 0 < u) : 0 < mw t m u := by
  unfold mw; positivity

lemma mw_le (t : ℝ) (ht : 0 ≤ t) (m : ℕ) {u : ℝ} (hu : 0 ≤ u) : mw t m u ≤ u ^ m * Real.exp (-1 * u ^ 2) := by
  unfold mw
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  apply Real.exp_le_exp.mpr
  nlinarith [mul_nonneg ht hu]

lemma integrableOn_mw (t : ℝ) (ht : 0 ≤ t) (m : ℕ) : IntegrableOn (mw t m) (Ioi 0) := by
  have h := integrableOn_rpow_mul_exp_neg_mul_sq (b := 1) one_pos (s := (m : ℝ)) (by
    have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
    linarith)
  simp only [Real.rpow_natCast] at h
  refine Integrable.mono' h (continuous_mw t m).aestronglyMeasurable ?_
  rw [ae_restrict_iff' measurableSet_Ioi]
  refine Eventually.of_forall fun u hu => ?_
  rw [Real.norm_of_nonneg (mw_nonneg t m (le_of_lt hu))]
  exact mw_le t ht m (le_of_lt hu)

lemma mom_pos (t : ℝ) (ht : 0 ≤ t) (m : ℕ) : 0 < mom t m := by
  unfold mom
  rw [setIntegral_pos_iff_support_of_nonneg_ae
    ((ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun u hu => mw_nonneg t m (le_of_lt hu)))
    (integrableOn_mw t ht m)]
  have hsub : Ioi (0 : ℝ) ⊆ Function.support (mw t m) ∩ Ioi 0 := fun u hu =>
    ⟨(mw_pos t m hu).ne', hu⟩
  have := measure_mono (μ := volume) hsub
  rw [Real.volume_Ioi] at this
  rw [top_le_iff] at this
  rw [this]
  exact ENNReal.zero_lt_top

/-- d/du [u^m e^{−u²−2tu}] = m (u^{m−1} e) − 2 (u^{m+1} e) − 2t (u^m e) = m w_{m−1} − 2 w_{m+1} − 2t w_m. -/
lemma hasDerivAt_mw (t : ℝ) (m : ℕ) (u : ℝ) :
    HasDerivAt (mw t m) ((m : ℝ) * mw t (m - 1) u - 2 * mw t (m + 1) u - 2 * t * mw t m u) u := by
  have h1 : HasDerivAt (fun x : ℝ => x ^ m) ((m : ℝ) * u ^ (m - 1)) u := hasDerivAt_pow m u
  have h2 : HasDerivAt (fun x : ℝ => Real.exp (-x ^ 2 - 2 * t * x))
      (Real.exp (-u ^ 2 - 2 * t * u) * (-(2 * u) - 2 * t)) u := by
    have h3 : HasDerivAt (fun x : ℝ => -x ^ 2 - 2 * t * x) (-(2 * u) - 2 * t) u := by
      have := ((hasDerivAt_pow 2 u).neg).sub ((hasDerivAt_id u).const_mul (2 * t))
      convert this using 1
      · funext x; simp
      · simp
    exact h3.exp
  have := h1.mul h2
  unfold mw
  convert this using 1
  rw [pow_succ]
  ring

lemma tendsto_mw (t : ℝ) (ht : 0 ≤ t) (m : ℕ) : Tendsto (mw t m) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero m) ?_ ?_
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with u hu using mw_nonneg t m hu
  · filter_upwards [eventually_ge_atTop (1 : ℝ)] with u hu
    unfold mw
    apply mul_le_mul_of_nonneg_left _ (by positivity)
    apply Real.exp_le_exp.mpr
    nlinarith [mul_nonneg ht (by linarith : (0 : ℝ) ≤ u)]

/-- The integrated identity: m J_{m−1} − 2 J_{m+1} − 2t J_m = −0^m. -/
theorem mom_ftc (t : ℝ) (ht : 0 ≤ t) (m : ℕ) :
    (m : ℝ) * mom t (m - 1) - 2 * mom t (m + 1) - 2 * t * mom t m = -((0 : ℝ) ^ m) := by
  have e1 : IntegrableOn (fun u => (m : ℝ) * mw t (m - 1) u) (Ioi 0) :=
    (integrableOn_mw t ht (m - 1)).const_mul _
  have e2 : IntegrableOn (fun u => 2 * mw t (m + 1) u) (Ioi 0) := (integrableOn_mw t ht (m + 1)).const_mul _
  have e3 : IntegrableOn (fun u => 2 * t * mw t m u) (Ioi 0) := (integrableOn_mw t ht m).const_mul _
  have i12 : IntegrableOn (fun u => (m : ℝ) * mw t (m - 1) u - 2 * mw t (m + 1) u) (Ioi 0) := e1.sub e2
  have i123 : IntegrableOn (fun u => (m : ℝ) * mw t (m - 1) u - 2 * mw t (m + 1) u - 2 * t * mw t m u) (Ioi 0) :=
    i12.sub e3
  have hint := integral_Ioi_of_hasDerivAt_of_tendsto (a := 0) (f := mw t m)
    (f' := fun u => (m : ℝ) * mw t (m - 1) u - 2 * mw t (m + 1) u - 2 * t * mw t m u)
    (continuous_mw t m).continuousWithinAt (fun u _ => hasDerivAt_mw t m u) i123 (tendsto_mw t ht m)
  rw [integral_sub i12 e3, integral_sub e1 e2, integral_const_mul, integral_const_mul,
    integral_const_mul] at hint
  unfold mom
  rw [hint]
  simp [mw]

theorem mom_rec0 (t : ℝ) (ht : 0 ≤ t) : 2 * mom t 1 + 2 * t * mom t 0 = 1 := by
  have := mom_ftc t ht 0
  simp at this
  linarith

theorem mom_rec_succ (t : ℝ) (ht : 0 ≤ t) (n : ℕ) :
    ((n : ℝ) + 1) * mom t n = 2 * mom t (n + 2) + 2 * t * mom t (n + 1) := by
  have h := mom_ftc t ht (n + 1)
  have e1 : n + 1 - 1 = n := by omega
  have e2 : (0 : ℝ) ^ (n + 1) = 0 := by simp
  have e3 : mom t (n + 1 + 1) = mom t (n + 2) := rfl
  rw [e1, e2, e3] at h
  push_cast at h
  linarith

/-- ρ_n = J_{n+1}/J_n. -/
noncomputable def rho (t : ℝ) (n : ℕ) : ℝ := mom t (n + 1) / mom t n

lemma rho_pos (t : ℝ) (ht : 0 ≤ t) (n : ℕ) : 0 < rho t n :=
  div_pos (mom_pos t ht _) (mom_pos t ht _)

/-- ρ_n (t + ρ_{n+1}) = (n+1)/2. -/
theorem rho_rec (t : ℝ) (ht : 0 ≤ t) (n : ℕ) : rho t n * (t + rho t (n + 1)) = ((n : ℝ) + 1) / 2 := by
  have h := mom_rec_succ t ht n
  have h0 := (mom_pos t ht n).ne'
  have h1 := (mom_pos t ht (n + 1)).ne'
  have hr : rho t n * (t + rho t (n + 1)) = (t * mom t (n + 1) + mom t (n + 2)) / mom t n := by
    unfold rho
    rw [show mom t (n + 1 + 1) = mom t (n + 2) from rfl]
    field_simp
  rw [hr, div_eq_div_iff h0 two_ne_zero]
  linarith

/-- J_0 = 1/(2 (t + ρ_0)). -/
theorem mom_zero_eq (t : ℝ) (ht : 0 ≤ t) : mom t 0 = 1 / (2 * (t + rho t 0)) := by
  have h := mom_rec0 t ht
  have h0 := (mom_pos t ht 0).ne'
  have hr := rho_pos t ht 0
  have hden : 2 * (t + rho t 0) = 1 / mom t 0 := by
    unfold rho
    field_simp
    linarith
  rw [hden]
  field_simp

end TensorEngine.ErfBridge
