import TensorEngine.Proofs.Programs.OuterAS.Concentration
import TensorEngine.Proofs.Programs.OuterAS.Simultaneous
import TensorEngine.Proofs.ProgramsAS.Coupling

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
  obtain ⟨t, ht⟩ := rowMoment_cube P K q (le_max_right b 0)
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
theorem avg_cvI (hf : PseudoLipschitz f L p) {I : (ℕ → ℝ≥0∞) → Prop} (hI : RateIdeal I)
    (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : ∀ i, CvI I μ (fun n ω => θ n ω i) (c₀ i)) :
    CvI I μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀) := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hbad⟩ := local_avg_invSq P hf c₀ ε hε
  let A := fun n => {V : Idx M n → ℝ | ∃ c : Fin d → ℝ,
    ‖c - c₀‖ < δ ∧ ε ≤ |P.avg f c n V - P.ketAvg f c₀|}
  have hA : I (fun n => matsLaw M n (A n)) := hI.of_inv_sq (fun _ => prob_le_one) hC hbad
  have hs := (CvI.norm_pi hI hθ) δ hδ
  refine hI.mono (fun n => ?_) (hI.add hs hA)
  have hsub : {ω | ε ≤ |P.avg f (θ n ω) n (W n ω) - P.ketAvg f c₀|} ⊆
      {ω | δ ≤ |‖θ n ω - c₀‖ - 0|} ∪ (W n) ⁻¹' A n := by
    intro ω hω
    by_cases hc : ‖θ n ω - c₀‖ < δ
    · exact Or.inr ⟨θ n ω, hc, hω⟩
    · exact Or.inl (by simpa only [sub_zero, abs_of_nonneg (norm_nonneg _)] using (le_of_not_gt hc))
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans
    (add_le_add_left ((hW n).measure_preimage_le (A n)) _))

/-- P73 Thm 1.1(i), [TP4b:1219-1239], gives convergence in probability of PL readouts and Avg scalars. -/
theorem nexort_in_probability (hf : PseudoLipschitz f L p)
    (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : ∀ i, CvP μ (fun n ω => θ n ω i) (c₀ i)) :
    CvP μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀) :=
  avg_cvI P hf rateIdeal_probRate hW hθ

/-- P73 Thm 1.1(iii), [TP4b:1219-1239], gives summable deviations of PL readouts and Avg scalars. -/
theorem nexort_complete (hf : PseudoLipschitz f L p)
    (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : ∀ i, CvI SummableRate μ (fun n ω => θ n ω i) (c₀ i)) :
    CvI SummableRate μ (fun n ω => P.avg f (θ n ω) n (W n ω)) (P.ketAvg f c₀) :=
  avg_cvI P hf rateIdeal_summableRate hW hθ

/-- P73 Thm 1.1(iii) and Prop 2.2, [TP4b:1219-1239], preserve the full one-width laws under recoupling. -/
theorem nexort_ae_every_coupling (K : ℕ)
    (hW : ∀ n, MeasurePreserving (W n) (μ n) (matsLaw M n))
    (hθ : ∀ i, CvI SummableRate μ (fun n ω => θ n ω i) (c₀ i))
    {S : Type*} [MeasurableSpace S] (ν : Measure S) (U : ∀ n, S → Ω n)
    (hU : ∀ n, MeasurePreserving (U n) ν (μ n)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n (U n ω)) n (W n (U n ω))) atTop (𝓝 (P.ketAvg f c₀)) := by
  unfold ScalarProgram.avg ScalarProgram.ketAvg
  apply ae_all_pl_tests (fun n ω => P.rows K (θ n (U n ω)) n (W n (U n ω)))
    (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.scale) (K := K) (kernPL_at P c₀) le_rfl).1
  intro f L p hf
  exact ProgramsAS.ae_tendsto_of_summable (nexort_complete P hf hW hθ) ν U
    (fun n => (hU n).measurable) (fun n => (hU n).map_eq)

end WidthLaws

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

/-- P73 Thm 1.1(ii), E1, [TP4b:1219-1239], proves Setup 2.6.3 on the space of a.s. input convergence. -/
theorem nexort_ae (K : ℕ) (hW : ∀ n, MeasurePreserving (W n) ν (matsLaw M n))
    (hθ : ∀ᵐ ω ∂ν, Tendsto (fun n => θ n ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂ν, ∀ (f : (Fin (K + K) → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p →
      Tendsto (fun n => P.avg f (θ n ω) n (W n ω)) atTop (𝓝 (P.ketAvg f c₀)) := by
  unfold ScalarProgram.avg ScalarProgram.ketAvg
  apply ae_all_pl_tests (fun n ω => P.rows K (θ n ω) n (W n ω))
    (Outer.frRows_good (mat := P.mat) (tr := P.tr) (σ := P.scale) (K := K) (kernPL_at P c₀) le_rfl).1
  exact fun _ _ _ hf => avg_ae_of_ae_scalars P hf hW hθ

end GivenSpace

end TensorEngine.Programs.OuterAS
