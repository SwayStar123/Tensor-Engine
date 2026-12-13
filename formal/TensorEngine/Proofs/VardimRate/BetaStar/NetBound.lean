import TensorEngine.Proofs.VardimRate.BetaStar.EventRates
import TensorEngine.Proofs.VardimRate.BetaStar.ObservableControl
import TensorEngine.Proofs.VardimRate.BetaStar.ParameterNet
import TensorEngine.Proofs.VardimRate.BetaStar.RowEnvelope

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} (P : Program C)

/-- On the Lipschitz event the grid costs at most a polynomial factor in the pointwise tail. -/
theorem measure_uniform_of_net {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω)
    (F : Ω → P.Params → ℝ) (G : Set Ω) {K ε L δ u b : ℝ}
    (hK : 0 ≤ K) (hε : 0 < ε) (hL : 0 ≤ L) (hδ : L*ε+u ≤ δ) (hb : 0 ≤ b)
    (hlip : ∀ x ∈ G, ∀ θ ψ : P.Params, θ.Bounded K → ψ.Bounded K → |F x θ-F x ψ| ≤ L*θ.gap ψ)
    (htail : ∀ ψ : P.Params, ψ.Bounded K → μ {x | u ≤ |F x ψ|} ≤ ENNReal.ofReal b) :
    μ (G ∩ {x | ∃ θ : P.Params, θ.Bounded K ∧ δ < |F x θ|}) ≤
      ENNReal.ofReal ((2*K/ε+2)^(2*P.T^2+P.T)*b) := by
  obtain ⟨S,hS,hbound,hcover⟩ := P.params_grid K ε hK hε
  have hsub : G ∩ {x | ∃ θ : P.Params, θ.Bounded K ∧ δ < |F x θ|} ⊆
      ⋃ ψ ∈ S, {x | u ≤ |F x ψ|} := by
    rintro x ⟨hx,θ,hθ,hF⟩
    obtain ⟨ψ,hψ,hgap⟩ := hcover θ hθ
    have hDiff := (hlip x hx θ ψ hθ (hbound ψ hψ)).trans (mul_le_mul_of_nonneg_left hgap.le hL)
    have htri : |F x θ| ≤ |F x θ-F x ψ| + |F x ψ| := by
      simpa only [sub_add_cancel] using abs_add_le (F x θ-F x ψ) (F x ψ)
    have hu : u ≤ |F x ψ| := by linarith only [hDiff,htri,hF,hδ]
    exact Set.mem_iUnion.2 ⟨ψ,Set.mem_iUnion.2 ⟨hψ,hu⟩⟩
  refine (measure_mono hsub).trans ((measure_biUnion_finset_le S _).trans ?_)
  refine (sum_le_sum (fun ψ hψ => htail ψ (hbound ψ hψ))).trans ?_
  rw [sum_const,nsmul_eq_mul,← ENNReal.ofReal_natCast,← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
  apply ENNReal.ofReal_le_ofReal
  apply mul_le_mul_of_nonneg_right _ hb
  refine (Nat.cast_le.mpr hS).trans ?_
  rw [Nat.cast_pow,Nat.cast_add,Nat.cast_one]
  exact pow_le_pow_left₀ (by positivity)
    (by linarith only [Nat.ceil_lt_add_one (show 0 ≤ 2*K/ε by positivity)]) _

variable [Fintype C] [Nonempty C] [DecidableEq C]

/-- A scaled centered average has a uniform rate if the pointwise Gaussian tail pays for the grid. -/
theorem uniform_scaled_rate (p q : ℕ) (hp : P.Valid p q) {R β K : ℝ} (hK : 0 ≤ K)
    (c : C) {r : ℕ} (hr : 0 < r) (hβ : β ≤ min 1 (2 / (r : ℝ)))
    {F : P.Params → (Fin P.T → ℝ) → ℝ} (H : P.ObservableControl K r F)
    (s δ : (C → ℕ) → ℝ)
    (hnet : ∀ L > (0 : ℝ), ∃ B > (0 : ℝ), ∃ a > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ,
      Balanced n R (minDim n) → N ≤ minDim n →
      ∃ ε > (0 : ℝ), ∃ u b : ℝ, 0 ≤ s n ∧ s n*L*ε+u ≤ δ n ∧ 0 ≤ b ∧
        (2*K/ε+2)^(2*P.T^2+P.T)*b ≤ B*Real.exp (-(a*(minDim n:ℝ)^β)) ∧
        ∀ f : (Fin P.T → ℝ) → ℝ, Measurable f → (∀ z, |f z| ≤ H.growth * (1 + ‖z‖ ^ r)) →
          (Measure.pi fun _ : Fin (n c) => Programs.stdPi P.T)
            {z | u ≤ |s n * ((∑ i, (f (z i) - ∫ v, f v ∂Programs.stdPi P.T)) / n c)|} ≤
            ENNReal.ofReal b) :
    P.EventRate R β fun n => {x | ∃ θ : P.Params, θ.Bounded K ∧
      δ n < |s n * (P.rowAverage n x c (F θ) - P.rowMean c (F θ))|} := by
  let W := fun z : Fin P.T → ℝ => 1 + ‖z‖ ^ r
  let I := ∫ z, W z ∂Programs.stdPi P.T
  let G (n : C → ℕ) := {x | P.rowAverage n x c W ≤ I + 1}
  let D (n : C → ℕ) (x : P.Sample n) (θ : P.Params) :=
    s n * (P.rowAverage n x c (F θ) - P.rowMean c (F θ))
  suffices h : P.EventRate R β (fun n => G n ∩ {x | ∃ θ : P.Params, θ.Bounded K ∧ δ n < |D n x θ|}) by
    refine P.eventRate_mono (P.eventRate_union (P.rowEnvelope_rate p q hp c hr hβ) h) fun n x hx => ?_
    exact or_iff_not_imp_left.mpr fun he =>
      ⟨show P.rowAverage n x c W ≤ I + 1 from le_of_not_gt he, hx⟩
  let L := 1 + H.lip * (2 * I + 1)
  have hI : 0 ≤ I := integral_nonneg fun _ => by positivity
  have hL : 0 < L := by
    unfold L
    positivity [H.lip_nonneg]
  obtain ⟨B,hB,a,ha,N,h⟩ := hnet L hL
  refine ⟨B,hB,a,ha,N,?_⟩
  intro n hn hN
  obtain ⟨ε,hε,u,b,hs,hbudget,hb,hcard,htail⟩ := h n hn hN
  refine (P.measure_uniform_of_net (P.sampleLaw n) (D n) (G n) hK hε (mul_nonneg hs hL.le)
    hbudget hb ?_ ?_).trans (ENNReal.ofReal_le_ofReal hcard)
  · intro x hx θ ψ hθ hψ
    unfold D
    rw [← mul_sub,abs_mul,abs_of_nonneg hs,mul_assoc]
    exact mul_le_mul_of_nonneg_left (P.observable_centered_lip H x c θ ψ hθ hψ hx) hs
  · intro θ hθ
    let A (z : Fin (n c) → Fin P.T → ℝ) := s n * ((∑ i, F θ (z i)) / n c - P.rowMean c (F θ))
    have hm : Measurable A := (((measurable_sum _ fun i _ =>
      (H.measurable θ hθ).comp (measurable_pi_apply i)).div_const _).sub_const _).const_mul _
    change P.sampleLaw n ((fun x => P.gaussianRow n x c) ⁻¹' {z | u ≤ |A z|}) ≤ _
    rw [P.gaussian_row_event n p q hp hn.pos c _ (measurableSet_le measurable_const hm.abs)]
    have hc : (n c : ℝ) ≠ 0 := (Nat.cast_pos.mpr (hn.pos c)).ne'
    have ht := htail _ ((H.masked P c).measurable θ hθ) ((H.masked P c).envelope θ hθ)
    simp only [sum_sub_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,sub_div,
      mul_div_cancel_left₀ _ hc] at ht
    exact ht

end TensorEngine.VardimReal.BetaStar.Program
