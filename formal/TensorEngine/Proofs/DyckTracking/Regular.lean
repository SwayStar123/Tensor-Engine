/- Moments controlled by the size, mutual absolute continuity, and Gaussian transitions that preserve both. -/
import TensorEngine.Proofs.DyckTracking.Kernel
import TensorEngine.Proofs.DyckTracking.Control

open MeasureTheory ProbabilityTheory Real Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback Programs.Measurable

variable {ι : Type} {k d : ℕ} {ρ V S l : ι → ℝ} {μ : ι → Measure (Row k)} {ν : ι → Measure (Row (k+1))}
variable {m : ι → Row k → ℝ} {s : ι → ℝ} {b : ι → ℕ → ℝ}

local notation "γ" => gaussianReal 0 1

/-- Polynomial integrability, moments controlled by the size, and one null-set class. -/
structure RegularLaws (ρ : ι → ℝ) (μ : ι → Measure (Row k)) : Prop where
  poly : ∀ i, PolyMoments (μ i)
  moments : ∀ p : ℕ, Ctl ρ fun i => ∫ u, (1 + ‖u‖)^p ∂μ i
  equiv : ∀ i j, μ i ≪ μ j

def extend (m : Row k → ℝ) (s : ℝ) (z : Row k × ℝ) := append z.1 (m z.1 + s*z.2)

/-- Gaussian transitions with per-index channels and a common zero pattern. -/
structure Transition (μ : ι → Measure (Row k)) (ν : ι → Measure (Row (k+1))) (d : ℕ) (V l S : ι → ℝ)
    (b : ι → ℕ → ℝ) (m : ι → Row k → ℝ) (s : ι → ℝ) : Prop where
  channel : ∀ i, Channel (V i) d (l i) (S i) (b i) (m i) (s i)
  live : (∀ i, 0 < s i) ∨ ∀ i, s i = 0
  next : ∀ i, ν i = ((μ i).prod γ).map (extend (m i) (s i))
  poly : ∀ i, PolyMoments (ν i)

section Ctl

variable (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S)
include h1 hV hS

lemma ctl_kernelCost (p : ℕ) : Ctl ρ fun i => kernelCost (V i) (S i) p :=
  (((Ctl.const ρ 1).add h1 hV).add h1 hS |>.pow h1 p).mul h1 (Ctl.const ρ (gaussAbsMoment p))

lemma ctl_stepCost (hl : Ctl ρ fun i => (l i)⁻¹) (p : ℕ) :
    Ctl ρ fun i => stepCost (V i) (S i) (l i) p := by
  have hs : Ctl ρ fun i => shiftCost (V i) (S i) (l i) p := by
    have := ((((Ctl.const ρ 1).add h1 hV).add h1 hS |>.pow h1 p).mul h1 (Ctl.const ρ 2)).mul h1
      ((Ctl.const ρ (gaussAbsMoment (p+2))).mul h1 hl)
    refine this.mono fun i => le_of_eq ?_
    unfold shiftCost
    ring_nf
  exact (ctl_kernelCost h1 hV hS p).add h1 (hs.mul h1 hV)

end Ctl

variable (H : Transition μ ν d V l S b m s) [∀ i, IsProbabilityMeasure (μ i)]
include H

omit [∀ i, IsProbabilityMeasure (μ i)] in
lemma Transition.measurable_extend (i : ι) : Measurable (extend (m i) (s i)) :=
  (measurable_snoc _).comp
    (measurable_fst.prodMk (((H.channel i).meas.comp measurable_fst).add (measurable_const.mul measurable_snd)))

lemma Transition.integral (i : ι) {f : Row (k+1) → ℝ} (hf : Measurable f) (hg : PolyBounded f) :
    ∫ u, f u ∂ν i = ∫ u, kernel (m i) (s i) f u ∂μ i := by
  have hm := H.measurable_extend i
  have hi := (H.poly i).integrable hf.aestronglyMeasurable hg
  rw [H.next] at hi ⊢
  rw [integral_map hm.aemeasurable hf.aestronglyMeasurable]
  exact integral_prod _ ((integrable_map_measure hf.aestronglyMeasurable hm.aemeasurable).mp hi)

omit H [∀ i, IsProbabilityMeasure (μ i)] in
private lemma gaussian_affine_null {c a : ℝ} (ha : a ≠ 0) (B : Set ℝ) :
    γ ((fun z => c + a*z) ⁻¹' B) = 0 ↔ MeasureTheory.volume B = 0 := by
  have he : (fun z => c + a*z) ⁻¹' B = (fun z => a*z) ⁻¹' ((fun y => c + y) ⁻¹' B) := rfl
  have hv : MeasureTheory.volume ((fun z => c + a*z) ⁻¹' B) = ENNReal.ofReal |a⁻¹| * MeasureTheory.volume B := by
    rw [he, Real.volume_preimage_mul_left ha, measure_preimage_add]
  have hn : MeasureTheory.volume ((fun z => c + a*z) ⁻¹' B) = 0 ↔ MeasureTheory.volume B = 0 := by
    rw [hv, mul_eq_zero]
    simp [ha]
  rw [← hn]
  exact ⟨fun h => gaussianReal_absolutelyContinuous' 0 one_ne_zero h,
    fun h => gaussianReal_absolutelyContinuous 0 one_ne_zero h⟩

omit [∀ i, IsProbabilityMeasure (μ i)] in
/-- Positive noise makes mutually absolutely continuous inputs give mutually absolutely continuous outputs. -/
lemma Transition.equiv (hμ : ∀ i j, μ i ≪ μ j) (i j : ι) : ν i ≪ ν j := by
  rcases H.live with hp | hz
  · refine Measure.AbsolutelyContinuous.mk fun A hA hj => ?_
    let N := fun x : ι => fun u : Row k => γ (Prod.mk u ⁻¹' (extend (m x) (s x) ⁻¹' A))
    have hN (x) : ν x A = ∫⁻ u, N x u ∂μ x := by
      rw [H.next, Measure.map_apply (H.measurable_extend x) hA,
        Measure.prod_apply ((H.measurable_extend x) hA)]
    have hnull (x u) : N x u = 0 ↔ MeasureTheory.volume {y | append u y ∈ A} = 0 :=
      gaussian_affine_null (c := m x u) (hp x).ne' {y | append u y ∈ A}
    have hj' := (lintegral_eq_zero_iff (measurable_measure_prodMk_left
      ((H.measurable_extend j) hA))).mp ((hN j).symm.trans hj)
    have hi' : ∀ᵐ u ∂μ i, N i u = 0 :=
      (hμ i j).ae_le (hj'.mono fun u hu => (hnull i u).mpr ((hnull j u).mp hu))
    rw [hN, lintegral_congr_ae hi', lintegral_zero]
  · have hm (x) : m x = 0 := ((H.channel x).branch.resolve_left
      (not_le_of_gt (by rw [hz x]; exact (H.channel x).low))).2
    have he (x) : extend (m x) (s x) = extend (m i) (s i) := by
      simp [hm, hz]
    rw [H.next i, H.next j, he j]
    exact ((hμ i j).prod (Measure.AbsolutelyContinuous.refl _)).map (H.measurable_extend i)

omit [∀ i, IsProbabilityMeasure (μ i)] in
/-- Uniform channel constants dominating the per-index ones. -/
lemma Transition.relax {V' l' S' : ℝ} (hV : ∀ i, V i ≤ V') (hl0 : 0 < l') (hl : ∀ i, l' ≤ l i)
    (hS : ∀ i, S i ≤ S') :
    Transition μ ν d (fun _ => V') (fun _ => l') (fun _ => S') b m s :=
  { H with channel := fun i => (H.channel i).relax (hV i) hl0 (hl i) (hS i) }

lemma Transition.regular (h1 : ∀ i, 1 ≤ ρ i) (hV : Ctl ρ V) (hS : Ctl ρ S) (hμ : RegularLaws ρ μ) :
    RegularLaws ρ ν := by
  refine ⟨H.poly, fun p => ?_, fun i j => H.equiv hμ.equiv i j⟩
  refine ((ctl_kernelCost h1 hV hS p).mul h1 (hμ.moments (d*p))).mono fun i => ?_
  let f := fun u : Row (k+1) => (1 + ‖u‖)^p
  have hu (u) : |f u| ≤ 1 * (1 + ‖u‖)^p := by
    unfold f
    rw [abs_of_nonneg (by positivity), one_mul]
  have hc := (H.channel i)
  have hk : 0 ≤ kernelCost (V i) (S i) p := by
    have := gauss_moment_nonneg p
    have := hc.nonneg
    have := hc.scale.trans hc.high
    unfold kernelCost
    positivity
  have hI : 0 ≤ ∫ u, (1 + ‖u‖)^(d*p) ∂μ i := integral_nonneg fun _ => by positivity
  rw [abs_of_nonneg (integral_nonneg fun _ => by positivity), abs_mul, abs_of_nonneg hk, abs_of_nonneg hI]
  rw [H.integral i (f := f) (by
    unfold f
    fun_prop) ⟨1,p,hu⟩, ← integral_const_mul]
  refine integral_mono_of_nonneg (ae_of_all _ fun u => integral_nonneg fun _ => by positivity)
    (((hμ.poly i) (d*p)).const_mul _) (ae_of_all _ fun u => ?_)
  refine (le_abs_self _).trans ((hc.growth_kernel zero_le_one hu u).trans ?_)
  rw [one_mul]

end TensorEngine.DyckTracking
