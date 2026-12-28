/- A common convolution on the support preserves linear identities between gates. A linear
   section of the read projection makes each convolution a smooth gate on ambient rows
   without adding reads. -/
import Mathlib.Analysis.Calculus.BumpFunction.Convolution
import Mathlib.Analysis.Calculus.ContDiff.Convolution
import Mathlib.MeasureTheory.SpecificCodomains.Pi
import TensorEngine.Proofs.DyckTracking.PathShear

open Finset MeasureTheory Filter Metric
open scoped ContDiff Convolution Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim Programs

variable {K L M : ℕ} {C : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ}

/-- Borel and locally bounded, only on reconstructed rows. -/
structure Regular (R : Row K →L[ℝ] Row K) (g : ℕ → Row K → ℝ) : Prop where
  meas : ∀ j ≤ K, Measurable (fun z => g j (R z))
  bound : ∀ b : ℝ, ∃ A : ℝ, 0 ≤ A ∧ ∀ j ≤ K, ∀ z, ‖z‖ ≤ b → |g j (R z)| ≤ A

lemma Regular.localInt (hg : Regular R g) {j : ℕ} (hj : j ≤ K) :
    LocallyIntegrable (fun z => g j (R z)) volume := by
  refine locallyIntegrable_iff.mpr fun s hs => ?_
  obtain ⟨b,hb⟩ := hs.isBounded.subset_closedBall (0 : Row K)
  obtain ⟨A,-,hA⟩ := hg.bound b
  have : IsFiniteMeasure ((volume : Measure (Row K)).restrict s) := ⟨by
    rw [Measure.restrict_apply_univ]
    exact hs.measure_lt_top⟩
  exact Integrable.mono' (integrable_const A) (hg.meas j hj).aestronglyMeasurable
    ((ae_restrict_mem hs.measurableSet).mono fun z hz => hA j hj z (by simpa using hb hz))

private lemma section_exists (P : Row K →ₗ[ℝ] Row K) :
    ∃ S : Row K →L[ℝ] Row K, ∀ z, P (S (P z)) = P z := by
  obtain ⟨u,hu⟩ := P.rangeRestrict.exists_rightInverse_of_surjective P.range_rangeRestrict
  obtain ⟨v,hv⟩ := u.exists_extend
  refine ⟨v.toContinuousLinearMap, fun z => ?_⟩
  have h1 : v (P z) = u (P.rangeRestrict z) := LinearMap.congr_fun hv (P.rangeRestrict z)
  have h2 := LinearMap.congr_fun hu (P.rangeRestrict z)
  change P (v (P z)) = _
  rw [h1]
  exact congrArg Subtype.val h2

private def mask (U : Usage C M 0) (k : ℕ) : Row K →ₗ[ℝ] Row K where
  toFun z j := if j.val ∈ U.reads k then z j else 0
  map_add' x y := by
    funext j
    simp [ite_add_ite]
  map_smul' c z := by
    funext j
    simp [mul_ite]

private lemma exists_lift (U : Usage C M 0) (R : Row K →L[ℝ] Row K) :
    ∃ S : ℕ → Row K →L[ℝ] Row K,
      (∀ k x y, (∀ j : Fin K, j.val ∈ U.reads k → x j = y j) → S k x = S k y) ∧
      ∀ k z (j : Fin K), j.val ∈ U.reads k → R (S k (R z)) j = R z j := by
  choose v hv using fun k => section_exists ((mask U k).comp R.toLinearMap)
  refine ⟨fun k => (v k).comp (mask U k).toContinuousLinearMap, ?_, ?_⟩
  · intro k x y hxy
    refine congrArg (v k) (show mask U k x = mask U k y from ?_)
    funext j
    by_cases hj : j.val ∈ U.reads k
    · simp [mask, hj, hxy j hj]
    · simp [mask, hj]
  · intro k z j hj
    have he := congrFun (hv k z) j
    simpa [mask, hj] using he

private def bump (K n : ℕ) : ContDiffBump (0 : Row K) :=
  ⟨(1 / ((n:ℝ)+1)) / 2, 1 / ((n:ℝ)+1), by positivity, by
    have : 0 < 1 / ((n:ℝ)+1) := by positivity
    linarith⟩

private abbrev kernel (K n : ℕ) := (bump K n).normed volume

private def conv (R : Row K →L[ℝ] Row K) (g : ℕ → Row K → ℝ) (n k : ℕ) :=
  kernel K n ⋆[ContinuousLinearMap.lsmul ℝ ℝ, volume] (fun z => g k (R z))

private lemma conv_eq (R : Row K →L[ℝ] Row K) (g : ℕ → Row K → ℝ) (n k : ℕ) (z : Row K) :
    conv R g n k z = ∫ y, kernel K n y * g k (R (z-y)) := rfl

private lemma conv_smooth (hg : Regular R g) {j : ℕ} (hj : j ≤ K) (n : ℕ) :
    ContDiff ℝ ∞ (conv R g n j) :=
  (bump K n).hasCompactSupport_normed.contDiff_convolution_left _ (bump K n).contDiff_normed (hg.localInt hj)

private lemma conv_ae (hg : Regular R g) {j : ℕ} (hj : j ≤ K) :
    ∀ᵐ z ∂volume, Tendsto (fun n => conv R g n j z) atTop (𝓝 (g j (R z))) := by
  refine ContDiffBump.ae_convolution_tendsto_right_of_locallyIntegrable
    (φ := bump K) (K := 2) ?_ ?_ (hg.localInt hj)
  · exact tendsto_one_div_add_atTop_nhds_zero_nat
  · exact Eventually.of_forall fun n => by
      simp [bump]
      linarith

private lemma conv_bound (hg : Regular R g) (b : ℝ) :
    ∃ A : ℝ, 0 ≤ A ∧ ∀ n j, j ≤ K → ∀ z, ‖z‖ ≤ b → |conv R g n j z| ≤ A := by
  obtain ⟨A,hA,h⟩ := hg.bound (b+1)
  refine ⟨A,hA,fun n j hj z hz => ?_⟩
  rw [← Real.norm_eq_abs, ← dist_zero_right]
  refine dist_convolution_le (R := (bump K n).rOut) hA (bump K n).support_normed_eq.subset
    (bump K n).nonneg_normed (bump K n).integral_normed (hg.meas j hj).aestronglyMeasurable ?_
  intro x hx
  have h1 : (bump K n).rOut ≤ 1 := div_le_self zero_le_one (by simp)
  rw [dist_zero_right, Real.norm_eq_abs]
  refine h j hj x ?_
  have := mem_ball.mp hx
  rw [dist_eq_norm] at this
  linarith [norm_sub_norm_le x z]

/-- The smoothed field is the average of the field, not a reconstruction that adds reads. -/
private lemma conv_compatible (hc : Compatible U B d R g) (hg : Regular R g) (n : ℕ)
    (l : Fin L) (z : Row K) :
    R (field U B (conv R g n) l z) = field U B (conv R g n) l z := by
  let F (y : Row K) := kernel K n y • field U B g l (R (z-y))
  have hi (r : ℕ) (hr : r ≤ K) :
      Integrable (fun y => kernel K n y * g r (R (z-y))) volume :=
    ((bump K n).hasCompactSupport_normed.convolutionExists_left (ContinuousLinearMap.lsmul ℝ ℝ)
      ((bump K n).contDiff_normed (n := ⊤)).continuous (hg.localInt hr) z).integrable
  have he (j : Fin K) (y) : F y j =
      ∑ r ∈ U.partners j, B l j r * (kernel K n y * g r (R (z-y))) := by
    simp only [F, Pi.smul_apply, smul_eq_mul, field, mul_sum]
    exact sum_congr rfl fun _ _ => by ring
  have hit (j : Fin K) (r) (hr : r ∈ U.partners j) :=
    (hi r ((U.mem_partners.mp hr).1.trans j.isLt).le).const_mul (B l j r)
  have hF : Integrable F volume := by
    refine integrable_pi_iff.mpr fun j => ?_
    simp_rw [he]
    exact integrable_finsetSum _ (hit j)
  have heq : field U B (conv R g n) l z = ∫ y, F y := by
    funext j
    rw [eval_integral (integrable_pi_iff.mp hF)]
    simp_rw [he, integral_finsetSum _ (hit j), integral_const_mul, field, conv_eq]
  rw [heq, ← R.integral_comp_comm hF]
  refine integral_congr_ae ?_
  have hae := (Measure.measurePreserving_sub_left (volume : Measure (Row K)) z).quasiMeasurePreserving.ae
    (hc.links l)
  filter_upwards [hae] with y hy
  simp only [F, map_smul, hy]

/-- Every smoothing uses the same labelled table and exactly the original read permissions.
The estimates are uniform on compact sets even though the smooth derivatives need not be. -/
theorem mollify (hc : Compatible U B d R g) (hr : Reads U g) (hg : Regular R g) :
    ∃ f : ℕ → ℕ → Row K → ℝ,
      (∀ n, Compatible U B d R (f n)) ∧ (∀ n, Reads U (f n)) ∧
      (∀ n j, j ≤ K → ContDiff ℝ ∞ (f n j)) ∧
      (∀ j ≤ K, ∀ᵐ z ∂volume, Tendsto (fun n => f n j (R z)) atTop (𝓝 (g j (R z)))) ∧
      ∀ b : ℝ, ∃ A : ℝ, 0 ≤ A ∧ ∀ n j, j ≤ K → ∀ z, ‖z‖ ≤ b → |f n j (R z)| ≤ A := by
  obtain ⟨S,hS,hR⟩ := exists_lift U R
  let f (n j : ℕ) (z : Row K) := conv R g n j (S j z)
  have he (n j) (hj : j ≤ K) (z : Row K) : f n j (R z) = conv R g n j z := by
    rw [show f n j (R z) = _ from conv_eq R g n j (S j (R z)), conv_eq]
    refine integral_congr_ae (ae_of_all _ fun y => congrArg (kernel K n y * ·) ?_)
    refine hr j hj _ _ fun i hi => ?_
    rw [map_sub, map_sub, Pi.sub_apply, Pi.sub_apply, hR j z i hi]
  refine ⟨f, fun n => ⟨hc.past, hc.proj, hc.src, fun l => ?_⟩, fun n k _ x y hxy =>
    congrArg (conv R g n k) (hS k x y hxy), fun n j hj => (conv_smooth hg hj n).comp (S j).contDiff, ?_, ?_⟩
  · refine ae_of_all _ fun z => ?_
    have hf : field U B (f n) l (R z) = field U B (conv R g n) l z := by
      funext i
      exact sum_congr rfl fun r hri => congrArg _
        (he n r ((U.mem_partners.mp hri).1.trans i.isLt).le z)
    rw [hf]
    exact conv_compatible hc hg n l z
  · intro j hj
    simp_rw [fun n => he n j hj]
    exact conv_ae hg hj
  · intro b
    obtain ⟨A,hA,h⟩ := conv_bound hg b
    exact ⟨A,hA, fun n j hj z hz => (he n j hj z).symm ▸ h n j hj z hz⟩

end TensorEngine.DyckTracking.PathJet
