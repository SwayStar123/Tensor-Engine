/- TP4b Thm 2.6.10 [TP4b:1219-1239] for programs in Def 2.6.1's syntax: `compile_exec` carries the scalar history
   conclusions of `Feedback.lean` to the interleaved program. -/
import TensorEngine.Proofs.Programs.OuterNG.Feedback
import TensorEngine.Proofs.Programs.OuterNG.Interleaved

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d a b : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}

/-- Uniform moments and a.s. convergence put each coordinate in L^p at positive widths, converging in L^p. -/
private lemma coord_lp [IsProbabilityMeasure μ] {v : ℕ → S → Fin b → ℝ} {c : Fin b → ℝ}
    (hm : ∀ n, AEMeasurable (v n) μ) (hM : ScalarMoments (fun _ => μ) v)
    (hv : ∀ᵐ ω ∂μ, Tendsto (fun n => v n ω) atTop (𝓝 c)) {p : ℝ} (hp : 1 ≤ p) (i : Fin b) :
    (∀ n, 0 < n → MemLp (fun ω => v n ω i) (ENNReal.ofReal p) μ) ∧
      Tendsto (fun n => eLpNorm (fun ω => v n ω i - c i) (ENNReal.ofReal p) μ) atTop (𝓝 0) := by
  obtain ⟨k, hk⟩ := exists_nat_gt p
  obtain ⟨C, hC⟩ := hM k
  -- The moment hypothesis starts at width one, so shift the widths by one.
  let Y (n : ℕ) (ω : S) := v (n + 1) ω i
  have hmY (n : ℕ) : AEMeasurable (Y n) μ := (measurable_pi_apply i).comp_aemeasurable (hm (n + 1))
  have hY : CvP (fun _ => μ) Y (c i) := by
    have ht : TendstoInMeasure μ Y atTop (fun _ => c i) :=
      tendstoInMeasure_of_tendsto_ae (fun n => (hmY n).aestronglyMeasurable)
        (hv.mono fun _ h => (tendsto_pi_nhds.1 h i).comp (tendsto_add_atTop_nat 1))
    simpa only [CvP, Real.dist_eq] using tendstoInMeasure_iff_dist.1 ht
  have hB : ∃ B : ℝ, ∀ n, Integrable (fun ω => |Y n ω| ^ k) μ ∧ ∫ ω, |Y n ω| ^ k ∂μ ≤ B := by
    refine ⟨C, fun n => ?_⟩
    obtain ⟨hi, hc⟩ := hC (n + 1) n.succ_pos
    have hle (ω : S) : |Y n ω| ^ k ≤ ‖v (n + 1) ω‖ ^ k := by
      refine pow_le_pow_left₀ (abs_nonneg _) ?_ k
      simpa only [Real.norm_eq_abs] using norm_le_pi_norm (v (n + 1) ω) i
    have hYi : Integrable (fun ω => |Y n ω| ^ k) μ :=
      hi.mono' ((hmY n).abs.pow_const k).aestronglyMeasurable (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) k)]
        exact hle ω)
    exact ⟨hYi, (integral_mono hYi hi hle).trans hc⟩
  obtain ⟨hmem, hlim⟩ := eLpNorm_of_moment (μ := fun _ => μ) hp hk hmY hY hB
  refine ⟨fun n hn => ?_, (tendsto_add_atTop_iff_nat 1).1 hlim⟩
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn.ne'
  exact hmem m

/-- TP4b Thm 2.6.10 [TP4b:1219-1239] for a Def 2.6.1 program on any coupling of the widths, with initial scalars
    θ → c₀ a.s. and c̊ the compiled limit. Setup 2.6.3 (PL ψ): the scalars converge a.s. to c̊, at the a.s.
    Õ(n^-1/2) rate of Def 1.2.5 when θ has it. Setup 2.6.4 (polynomially smooth ψ): the same, and with uniform
    initial moments every scalar converges in every real L^p, p ≥ 1. -/
theorem nexort_master_theorem (N : Nexort M V d a b) (hθ : ∀ᵐ ω ∂μ, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    (∀ hN : N.PL, (∀ n, MeasurePreserving (X n) μ (primitiveLaw M V n)) →
      (∀ᵐ ω ∂μ, Tendsto (fun n => (N.exec (X n ω) (θ n ω)).2) atTop (𝓝 ((N.hist hN).limit c₀))) ∧
      ((∀ n, AEMeasurable (θ n) μ) → ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - (N.hist hN).limit c₀‖))) ∧
    (∀ (E : EntryLaws M) (hS : N.Smooth), (∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) →
      (∀ᵐ ω ∂μ, Tendsto (fun n => (N.exec (X n ω) (θ n ω)).2) atTop (𝓝 ((N.hist hS.pl).limit c₀))) ∧
      (ASRootRate μ (fun n ω => ‖θ n ω - c₀‖) →
        ASRootRate μ (fun n ω => ‖(N.exec (X n ω) (θ n ω)).2 - (N.hist hS.pl).limit c₀‖)) ∧
      ((∀ n, AEMeasurable (θ n) μ) → ScalarMoments (fun _ => μ) θ → ∀ p : ℝ, 1 ≤ p → ∀ i : Fin b,
        (∀ n, 0 < n → MemLp (fun ω => (N.exec (X n ω) (θ n ω)).2 i) (ENNReal.ofReal p) μ) ∧
          Tendsto (fun n => eLpNorm (fun ω => (N.exec (X n ω) (θ n ω)).2 i - (N.hist hS.pl).limit c₀ i)
            (ENNReal.ofReal p) μ) atTop (𝓝 0))) := by
  have hscal (h : N.PL) (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).2 = (N.hist h).eval (X n ω) (θ n ω) :=
    (Nexort.compile_exec N h _ _).1
  refine ⟨fun hN hX => ?_, fun E hS hX => ?_⟩
  · have : IsProbabilityMeasure μ := by
      apply (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1
      rw [(hX 0).map_eq]
      infer_instance
    simp only [hscal hN]
    exact ⟨gaussian_history_ae _ hX hθ, gaussian_history_rate _ hX⟩
  · have : IsProbabilityMeasure μ := by
      apply (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1
      rw [(hX 0).map_eq]
      infer_instance
    simp only [hscal hS.pl]
    have hH := N.hist_smooth hS hS.pl
    obtain ⟨hae, hrate⟩ := nongaussian_history_ae _ E hX hθ hH
    exact ⟨hae, hrate, fun hm hM _ hp i => coord_lp (aemeasurable_history _ (fun n => (hX n).measurable) hm)
      (nongaussian_history_moments _ E hX hm hM hH) hae hp i⟩

end TensorEngine.Programs.OuterNG
