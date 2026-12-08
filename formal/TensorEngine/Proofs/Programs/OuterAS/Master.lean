import TensorEngine.Proofs.Programs.OuterAS.Concentration
import TensorEngine.Proofs.Programs.OuterAS.Completion
import TensorEngine.Proofs.Programs.OuterAS.Simultaneous

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterAS

open Rate
open Limits (PseudoLipschitz)
variable {M d K : ℕ} (P : ScalarProgram M d) {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
variable {c₀ : Fin d → ℝ}

/-- P73 Thm 1.1(iii), [TP4b:1219-1239], for deterministic inputs approaching their limit at any speed. -/
theorem nexort_deterministic (hf : PseudoLipschitz f L p) {s : ℕ → Fin d → ℝ}
    (hs : Tendsto s atTop (𝓝 c₀)) :
    CvI InvSqRate (fun n => matsLaw M n) (fun n W => P.avg f (s n) n W) (P.ketAvg f c₀) := by
  intro ε hε
  obtain ⟨δ, hδ, hbad⟩ := local_avg_invSq P hf c₀ ε hε
  refine rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one) ?_ hbad
  filter_upwards [Metric.tendsto_nhds.1 hs δ hδ] with n hn
  exact measure_mono fun W hW => ⟨s n, by simpa only [dist_eq_norm] using hn, hW⟩

section WidthLaws

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
  {W : ∀ n, Ω n → Idx M n → ℝ} {θ : ∀ n, Ω n → Fin d → ℝ}

/-- P73 Thm 1.1(i), estimate (26), [TP4b:1219-1239], controls empirical moments under tight inputs. -/
theorem nexort_tight_moments (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : Tight μ (fun n ω => ‖θ n ω‖)) (K q : ℕ) :
    Tight μ (fun n ω => Outer.momA q (P.rows K (θ n ω) n (W n ω))) := by
  intro η hη
  obtain ⟨b, hb⟩ := hθ (η / 2) (ENNReal.half_pos hη.ne')
  obtain ⟨t, ht⟩ := rowMoment_cube_invSq P K q (le_max_right b 0)
  refine ⟨t, ?_⟩
  filter_upwards [hb, (rateIdeal_invSqRate.null ht).eventually
    (ge_mem_nhds (ENNReal.half_pos hη.ne'))] with n hn htn
  let A := {V : Idx M n → ℝ | ∃ c : Fin d → ℝ, ‖c‖ ≤ max b 0 ∧ t < Outer.momA q (P.rows K c n V)}
  have hsub : {ω | t < Outer.momA q (P.rows K (θ n ω) n (W n ω))} ⊆
      {ω | b < ‖θ n ω‖} ∪ (W n) ⁻¹' A := by
    intro ω hω
    by_cases hc : b < ‖θ n ω‖
    · exact Or.inl hc
    · exact Or.inr ⟨θ n ω, (le_of_not_gt hc).trans (le_max_left b 0), hω⟩
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    ((add_le_add hn (((hW n).measure_preimage_le A).trans htn)).trans_eq (ENNReal.add_halves η)))

/-- A bad readout requires a bad scalar draw or a bad Gaussian array for the entire local cube. -/
theorem avg_cvI (hf : PseudoLipschitz f L p) {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2)
    (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : ∀ i, CvI I μ (fun n ω => θ n ω i) (c₀ i)) :
    CvI I μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀) := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hbad⟩ := local_avg_invSq P hf c₀ ε hε
  let A := fun n => {V : Idx M n → ℝ | ∃ c : Fin d → ℝ,
    ‖c - c₀‖ < δ ∧ ε ≤ |P.avg f c n V - P.ketAvg f c₀|}
  have hA : I (fun n => matsLaw M n (A n)) := hI.of_le_div_pow (fun _ => prob_le_one) hC hbad
  have hs := (CvI.norm_pi hI hθ) δ hδ
  refine hI.mono (fun n => ?_) (hI.add hs hA)
  have hsub : {ω | ε ≤ |P.avg f (θ n ω) n (W n ω) - P.ketAvg f c₀|} ⊆
      {ω | δ ≤ |‖θ n ω - c₀‖ - 0|} ∪ (W n) ⁻¹' A n := by
    intro ω hω
    by_cases hc : ‖θ n ω - c₀‖ < δ
    · exact Or.inr ⟨θ n ω, hc, hω⟩
    · refine Or.inl ?_
      -- Unfold membership in the scalar deviation event to expose its defining inequality.
      change δ ≤ |‖θ n ω - c₀‖ - 0|
      calc
        δ ≤ ‖θ n ω - c₀‖ := le_of_not_gt hc
        _ = |‖θ n ω - c₀‖ - 0| := by
          rw [sub_zero, abs_of_nonneg (norm_nonneg (θ n ω - c₀))]
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add le_rfl ((hW n).measure_preimage_le (A n))))

end WidthLaws

section PrimitiveLaws

variable {M V d K : ℕ} (P : PrimitiveProgram M V d)
    {f : (Fin (K + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} {c₀ : Fin d → ℝ}
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → PrimitiveDraw M V n} {θ : ∀ n, Ω n → Fin d → ℝ}

/-- Product cylinders have their original outer measure even for nonmeasurable scalar inputs. -/
private lemma primitive_avg_cvI (hf : PseudoLipschitz f L p) {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I 2)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvI I μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI I μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) := by
  choose W hW hmatch using fun n => lift_gaussian_vector_inputs (hX n)
  have mass (n : ℕ) (s : Set (Ω n)) :
      ((μ n).prod (matsLaw (V + 1) n)) (Prod.fst ⁻¹' s) = μ n s := by
    rw [← Set.prod_univ, Measure.prod_prod, measure_univ, mul_one]
  have hinput (a : Fin d) : CvI I (fun n => (μ n).prod (matsLaw (V + 1) n))
      (fun n z => θ n z.1 a) (c₀ a) := by
    intro ε hε
    change I (fun n => ((μ n).prod _) (Prod.fst ⁻¹' {ω | ε ≤ |θ n ω a - c₀ a|}))
    simpa only [mass] using hθ a ε hε
  have h := avg_cvI P.encoded hf hI hW hinput
  have havg (n : ℕ) (z : Ω n × Residual V n) :
      P.encoded.avg f (θ n z.1) n (W n z) = P.avg f (θ n z.1) (X n z.1) :=
    avg_of_completion P (hmatch n z) f (θ n z.1)
  intro ε hε
  have ht := h ε hε
  simp only [havg] at ht
  change I (fun n => ((μ n).prod _) (Prod.fst ⁻¹' {ω | ε ≤
    |P.avg f (θ n ω) (X n ω) - P.encoded.ketAvg f c₀|})) at ht
  simpa only [mass] using ht

/-- P73 Thm 1.1(i) for the supplied Gaussian vectors and matrices. -/
theorem nexort_in_probability (hf : PseudoLipschitz f L p)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvP μ (fun n ω => θ n ω a) (c₀ a)) :
    CvP μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  primitive_avg_cvI P hf rateIdeal_probRate hX hθ

/-- P73 Thm 1.1(iii) preserves complete convergence at every fixed tolerance. -/
theorem nexort_complete (hf : PseudoLipschitz f L p)
    (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a)) :
    CvI SummableRate μ (fun n ω => P.avg f (θ n ω) (X n ω)) (P.encoded.ketAvg f c₀) :=
  primitive_avg_cvI P hf rateIdeal_summableRate hX hθ

end PrimitiveLaws

section GivenSpace

variable {S : Type*} [MeasurableSpace S] {ν : Measure S}
    {W : ∀ n, S → Idx M n → ℝ} {θ : ℕ → S → Fin d → ℝ}

theorem avg_ae_of_ae_scalars (hf : PseudoLipschitz f L p)
    (hW : ∀ n, MeasurePreserving (W n) ν (matsLaw M n))
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂ν, Tendsto (fun n => P.avg f (θ n ω) n (W n ω)) atTop (𝓝 (P.ketAvg f c₀)) := by
  have htol (k : ℕ) : ∀ᵐ ω ∂ν, ∀ᶠ n in atTop,
      |P.avg f (θ n ω) n (W n ω) - P.ketAvg f c₀| < 1 / ((k : ℝ) + 1) := by
    obtain ⟨δ, hδ, hbad⟩ := local_avg_invSq P hf c₀ (1 / ((k : ℝ) + 1)) (by positivity)
    let A := fun n => {V : Idx M n → ℝ | ∃ c : Fin d → ℝ, ‖c - c₀‖ < δ ∧
      1 / ((k : ℝ) + 1) ≤ |P.avg f c n V - P.ketAvg f c₀|}
    have hav := ProgramsAS.ae_eventually_of_summable (A := A)
      (invSq_summable (fun _ => prob_le_one) hbad) ν W
      (fun n => (hW n).measurable) (fun n => (hW n).map_eq)
    filter_upwards [hθ, hav] with ω hlim havoid
    filter_upwards [Metric.tendsto_nhds.1 hlim δ hδ, havoid] with n hn hnot
    exact lt_of_not_ge fun h => hnot ⟨θ n ω, by simpa only [dist_eq_norm] using hn, h⟩
  filter_upwards [ae_all_iff.2 htol] with ω hω
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨k, hk⟩ := exists_nat_one_div_lt hε
  filter_upwards [hω k] with n hn
  simpa only [Real.dist_eq] using hn.trans hk

/-- Simultaneous PL tests for the matrix encoding on the space of a.s. scalar convergence. -/
theorem encoded_ae (K : ℕ) (hW : ∀ n, MeasurePreserving (W n) ν (matsLaw M n))
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n ω) n (W n ω)) atTop (𝓝 (P.ketAvg f c₀)) := by
  unfold ScalarProgram.avg ScalarProgram.ketAvg
  apply ae_all_pl_tests (fun n ω => P.rows K (θ n ω) n (W n ω))
    (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.scale) (K := K) (kernPL_at P c₀) le_rfl).1
  exact fun _ _ _ hf => avg_ae_of_ae_scalars P hf hW hθ

end GivenSpace

/-- P73 Thm 1.1(ii) on the original Setup 2.6.3 space, including empty primitive families. -/
theorem nexort_ae_readout {M V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ)
    {S : Type*} [MeasurableSpace S] {ν : Measure S}
    {X : ∀ n, S → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) ν (primitiveLaw M V n))
    {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ}
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n ω) (X n ω)) atTop (𝓝 (P.encoded.ketAvg f c₀)) := by
  haveI : IsProbabilityMeasure ν := by
    apply (Measure.isProbabilityMeasure_map_iff (hX 0).measurable.aemeasurable).1
    rw [(hX 0).map_eq]
    infer_instance
  obtain ⟨W, hW, hmatch⟩ := lift_gaussian_vector_process hX
  let ρ := Measure.infinitePi fun n => matsLaw (V + 1) n
  have hfst : MeasurePreserving (Prod.fst : S × (∀ m, Idx (V + 1) m → ℝ) → S) (ν.prod ρ) ν :=
    measurePreserving_fst
  have hae := encoded_ae P.encoded K hW (θ := fun n z => θ n z.1) (hfst.quasiMeasurePreserving.ae hθ)
  filter_upwards [Measure.ae_ae_of_ae_prod hae] with ω hω
  obtain ⟨z, hz⟩ := hω.exists
  intro f L p hf
  refine Tendsto.congr ?_ (hz f L p hf)
  intro n
  exact congrArg (fun R : Fin n → Fin (K + K) → ℝ => (∑ i, f (R i)) / n)
    (rows_of_completion P (hmatch n (ω, z)) K (θ n ω))

/-- P73 Thm 1.1(iii) transports complete inputs along any recoupling of their full one-width draws. -/
theorem nexort_ae_every_coupling {M V d : ℕ} (P : PrimitiveProgram M V d) (K : ℕ)
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {X : ∀ n, Ω n → PrimitiveDraw M V n} (hX : ∀ n, MeasurePreserving (X n) (μ n) (primitiveLaw M V n))
    {θ : ∀ n, Ω n → Fin d → ℝ} {c₀ : Fin d → ℝ}
    (hθ : ∀ a, CvI SummableRate μ (fun n ω => θ n ω a) (c₀ a))
    {S : Type*} [MeasurableSpace S] (ν : Measure S) (U : ∀ n, S → Ω n)
    (hU : ∀ n, MeasurePreserving (U n) ν (μ n)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n (U n ω)) (X n (U n ω))) atTop (𝓝 (P.encoded.ketAvg f c₀)) := by
  have ha (a : Fin d) := ProgramsAS.ae_tendsto_of_summable (hθ a) ν U
    (fun n => (hU n).measurable) (fun n => (hU n).map_eq)
  apply nexort_ae_readout P K (X := fun n ω => X n (U n ω)) (fun n => (hX n).comp (hU n))
    (θ := fun n ω => θ n (U n ω))
  filter_upwards [ae_all_iff.2 ha] with ω hω
  exact tendsto_pi_nhds.2 hω

end TensorEngine.Programs.OuterAS
