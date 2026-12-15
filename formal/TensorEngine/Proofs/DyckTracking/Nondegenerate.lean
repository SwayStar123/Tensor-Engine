/- A common strictly positive density minorant against the active Lebesgue measure propagates along bounded Gaussian
transitions and gives uniform floors for positive tests. -/
import TensorEngine.Proofs.DyckTracking.ActLeb
import TensorEngine.Proofs.DyckTracking.PTransition

open MeasureTheory ProbabilityTheory Real Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k p d : ℕ} {V S l : ℝ} {Vi li Si : ι → ℝ} {μ : ι → Param p → Measure (Row k)}
  {ν : ι → Param p → Measure (Row (k+1))} {M : ι → Row k → Jet p} {Sj : ι → Jet p} {b : ι → ℕ → ℝ} {x : Param p}

local notation "γ" => gaussianReal 0 1

/-- A strictly positive density `h` against `actLeb A` below every measure of the family. -/
structure Minor {ι : Type} (μ : ι → Measure (Row k)) (A : Finset (Fin k)) (h : Row k → ℝ≥0∞) : Prop where
  meas : Measurable h
  pos : ∀ u, 0 < h u
  le : ∀ i, (actLeb A).withDensity h ≤ μ i

/-- A positive test that is positive at one measure of a family below which sits a positive density minorant, with
every measure absolutely continuous against the active Lebesgue measure, is uniformly positive. -/
lemma floor_of_minor {ι : Type} {μ : ι → Measure (Row k)} {A : Finset (Fin k)} {h : Row k → ℝ≥0∞}
    (hM : Minor μ A h) (hac : ∀ i, μ i ≪ actLeb A) (hp : ∀ i, PolyMoments (μ i)) {f : Row k → ℝ}
    (hf : Measurable f) (hg : PolyBounded f) (hn : 0 ≤ f) (hex : ∃ i, 0 < ∫ u, f u ∂μ i) :
    ∃ δ : ℝ, 0 < δ ∧ ∀ i, δ ≤ ∫ u, f u ∂μ i := by
  obtain ⟨i₀, hi₀⟩ := hex
  have hfi (i) : Integrable f (μ i) := (hp i).integrable hf.aestronglyMeasurable hg
  have hfν : Integrable f ((actLeb A).withDensity h) := (hfi i₀).mono_measure (hM.le i₀)
  refine ⟨_, (integral_nonneg hn).lt_of_ne fun he => hi₀.ne' ?_, fun i =>
    integral_mono_measure (hM.le i) (ae_of_all _ hn) (hfi i)⟩
  have hz := (integral_eq_zero_iff_of_nonneg hn hfν).mp he.symm
  have hl : actLeb A ≪ (actLeb A).withDensity h :=
    withDensity_absolutelyContinuous' hM.meas.aemeasurable (ae_of_all _ fun u => (hM.pos u).ne')
  exact integral_eq_zero_of_ae ((hac i₀).ae_le (hl.ae_le hz))

private def gaussMinor (V : ℝ) (d : ℕ) (l S : ℝ) (u : Row k) (y : ℝ) : ℝ :=
  (√(2 * π) * S)⁻¹ * exp (-(|y| + V * (1 + ‖u‖)^d)^2 / (2 * l^2))

private lemma gaussMinor_le {m : Row k → ℝ} {s : ℝ} {b : ℕ → ℝ} (h : Osc V d b m) (hl : 0 < l) (hls : l ≤ s)
    (hsS : s ≤ S) (u : Row k) (y : ℝ) : gaussMinor V d l S u y ≤ gaussDens (m u) s y := by
  have hs0 : 0 < s := hl.trans_le hls
  have hS := hs0.trans_le hsS
  unfold gaussMinor gaussDens
  refine mul_le_mul ((inv_le_inv₀ (by positivity) (by positivity)).mpr ?_) (exp_le_exp.mpr ?_)
    (exp_pos _).le (by positivity)
  · exact mul_le_mul_of_nonneg_left hsS (sqrt_nonneg _)
  · rw [neg_div, neg_div, neg_le_neg_iff]
    refine div_le_div₀ (sq_nonneg _) (sq_le_sq.mpr ?_) (by positivity) ?_
    · exact (abs_sub _ _).trans ((add_le_add le_rfl (h.growth u)).trans (le_abs_self _))
    · gcongr

private lemma gaussMinor_pos (V : ℝ) (d : ℕ) {l S : ℝ} (hS : 0 < S) (u : Row k) (y : ℝ) : 0 < gaussMinor V d l S u y := by
  unfold gaussMinor
  positivity

section At

variable (H : PTransition μ ν d Vi li Si b M Sj) (hx : inside x) (hV : ∀ i, Vi i ≤ V) (hl0 : 0 < l)
  (hl : ∀ i, l ≤ li i) (hS : ∀ i, Si i ≤ S)
include H hx hV hS hl0 hl

/-- A positive density minorant of the inputs gives one for the outputs of a transition with uniform channel
constants, against the active Lebesgue measure with the new coordinate active exactly when the std is positive. -/
lemma PTransition.minor {A : Finset (Fin k)} {A' : Finset (Fin (k+1))} {h : Row k → ℝ≥0∞}
    (hμ : Minor (fun i => μ i x) A h) (hA : ∀ j : Fin k, j.castSucc ∈ A' ↔ j ∈ A)
    (hlast : ∀ i, Fin.last k ∈ A' ↔ 0 < scaleAtP Sj x i) : ∃ h', Minor (fun i => ν i x) A' h' := by
  have hh : Measurable fun w : Row (k+1) => h (Fin.init w) :=
    hμ.meas.comp (measurable_pi_iff.mpr fun j => measurable_pi_apply _)
  rcases isEmpty_or_nonempty ι with hι | ⟨⟨i₀⟩⟩
  · exact ⟨1, measurable_const, fun _ => one_pos, fun i => isEmptyElim i⟩
  rcases H.live_at hx with ha | ha
  · have hl' : Fin.last k ∈ A' := (hlast i₀).mpr (ha i₀)
    have hS0 : 0 < S := (ha i₀).trans_le ((H.scale_bounds hx i₀).2.trans (hS i₀))
    refine ⟨fun w => h (Fin.init w) * ENNReal.ofReal (gaussMinor V d l S (Fin.init w) (w (Fin.last k))),
      ⟨hh.mul (ENNReal.measurable_ofReal.comp (by unfold gaussMinor; fun_prop)), fun w => ?_, fun i => ?_⟩⟩
    · exact ENNReal.mul_pos (hμ.pos _).ne' (ENNReal.ofReal_pos.mpr (gaussMinor_pos V d hS0 _ _)).ne'
    · calc _ ≤ (actLeb A').withDensity fun w => h (Fin.init w) *
            ENNReal.ofReal (gaussDens (meanAtP M x i (Fin.init w)) (scaleAtP Sj x i) (w (Fin.last k))) :=
          withDensity_mono (ae_of_all _ fun w => mul_le_mul' le_rfl (ENNReal.ofReal_le_ofReal
            (gaussMinor_le ((H.osc_at hx i).relax (hV i)) hl0
              (hl i |>.trans ((H.branch_at hx i).resolve_right fun he => (ha i).ne' he.1))
              ((H.scale_bounds hx i).2.trans (hS i)) _ _)))
        _ = (((actLeb A).withDensity h).prod γ).map (extend (meanAtP M x i) (scaleAtP Sj x i)) :=
          (map_extend_live (H.osc_at hx i).meas (ha i) hμ.meas hA hl').symm
        _ ≤ ((μ i x).prod γ).map (extend (meanAtP M x i) (scaleAtP Sj x i)) :=
          Measure.map_mono (Measure.prod_mono (hμ.le i) le_rfl) (H.measurable_extend hx i)
        _ = ν i x := (H.next i x hx).symm
  · have hl' : Fin.last k ∉ A' := fun hm => by simpa [ha i₀] using (hlast i₀).mp hm
    refine ⟨fun w => h (Fin.init w), ⟨hh, fun w => hμ.pos _, fun i => ?_⟩⟩
    calc _ = (((actLeb A).withDensity h).prod γ).map (extend (meanAtP M x i) (scaleAtP Sj x i)) :=
          (map_extend_dead (H.osc_at hx i).meas (fun u => congrFun (H.mean_dead hx ha i) u) (ha i) hμ.meas hA hl').symm
      _ ≤ ((μ i x).prod γ).map (extend (meanAtP M x i) (scaleAtP Sj x i)) :=
          Measure.map_mono (Measure.prod_mono (hμ.le i) le_rfl) (H.measurable_extend hx i)
      _ = ν i x := (H.next i x hx).symm

end At

end TensorEngine.DyckTracking
