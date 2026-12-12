import TensorEngine.Proofs.VardimRate.BorelTails.KernelBall
import TensorEngine.Proofs.VardimRate.BorelTails.KernelCost
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedKernel

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

open scoped RealInnerProductSpace

/-- Uniform in f, including past-conditioned means; the tolerance enters the lower-cost branch only. -/
lemma kernel_pair {d : ℕ → ℝ} {B L V W ρ : ℝ} (hd : ∀ j, 1 ≤ d j) (hB : 0 ≤ B)
    (hL : 0 < L) (hV : 1 ≤ V) (hW : 1 ≤ W) (hρ : 0 < ρ) (hrw : ρ ≤ W)
    (ν : Measure (Fin k → ℝ))
    (hv : ∀ r ≥ (1:ℝ), ∀ u, (∀ j : Fin k, |u j| ≤ r ^ d j) → ‖regVec mat tr σ φ ν u‖ ≤ V*r^d k) :
    ∃ C > (0:ℝ), ∀ (K γ t : ℝ), 1 ≤ K → 0 < γ → 0 < t →
    ∀ (a b : EuclideanSpace ℝ (RegIdx mat tr σ φ ν)) (s s' : ℝ),
      ‖a‖ ≤ W → ‖b‖ ≤ W → s ∈ Set.Icc ρ W → s' ∈ Set.Icc ρ W →
      ‖a-b‖ ≤ γ/(V+1)*t → |s-s'| ≤ γ/(V+1)*t →
      ∀ f : (Fin (k+1) → ℝ) → ℝ, Measurable f → RowBound d B L f →
      ∀ e u : Fin k → ℝ, (∀ j : Fin k, |u j| ≤ radius K e ^ d j) →
        let m := ⟪a,regVec mat tr σ φ ν u⟫
        (∀ y : ℝ, |f (Fin.snoc (α := fun _ => ℝ) u (m+s*y))| ≤
          L * (2*(W*V))^B * (radius K e + |y|)^B) ∧
        |rowSmooth f u m s - averagedStep mat tr σ φ ν b s' f u| ≤
          kernelCost C B (d k) K (γ*t) e := by
  have hw := zero_lt_one.trans_le hW
  have hwv := le_mul_of_one_le_right hw.le hV
  obtain ⟨C,hC,hc⟩ := weighted_kernel_min B (d k) L ρ (W*V) hB (hd k) hL hρ (hrw.trans hwv)
  refine ⟨C,hC,fun K γ t hK hγ ht a b s s' ha hb hs hs' hab hss f hf hL' e u hu => ?_⟩
  let r := radius K e
  have hr : 1 ≤ r := radius_one hK e
  have hv' := hv r hr u hu
  have hs₀ := hρ.trans_le hs.1
  refine ⟨hL'.trial hd hr (one_le_mul_of_one_le_of_one_le hW hV) hu (mean_ball ha hv')
    (by
      rw [abs_of_pos hs₀]
      exact hs.2.trans hwv),?_⟩
  refine hc r hr _ (mul_pos hγ ht).le _ (measurable_section hf u)
    (hL'.section hd hr hu) _ _ s s' (mean_ball ha hv') (mean_ball hb hv')
    ⟨hs.1,hs.2.trans hwv⟩ ⟨hs'.1,hs'.2.trans hwv⟩ ?_
  rw [← inner_sub_left]
  refine (add_le_add (mean_ball hab hv') hss).trans ?_
  have h₁ := Real.one_le_rpow hr (zero_le_one.trans (hd k))
  have h₀ : 0 ≤ γ/(V+1)*t := by positivity
  refine (add_le_add le_rfl (le_mul_of_one_le_right h₀ h₁)).trans_eq ?_
  field_simp

end TensorEngine.Programs.Measurable
