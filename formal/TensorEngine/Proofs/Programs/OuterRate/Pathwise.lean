import Mathlib.Probability.Kernel.Disintegration.StandardBorel
import TensorEngine.Proofs.Programs.OuterRate.Program
import TensorEngine.Proofs.ProgramsAS.Coupling

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.OuterRate

variable {Ω : Type*} [MeasurableSpace Ω] {ρ : Measure Ω}

/-- TP4b Def 1.2.5 [TP4b:433] on one specified space, simultaneously for all exponent allowances. -/
def ASRootRate (ρ : Measure Ω) (X : ℕ → Ω → ℝ) : Prop :=
  ∀ᵐ ω ∂ρ, ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n : ℕ => (n : ℝ) ^ ((1 / 2 : ℝ) - ε) * X n ω) atTop (𝓝 0)

theorem ASRootRate.congr_eventually {X Y : ℕ → Ω → ℝ} (hX : ASRootRate ρ X)
    (he : ∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, X n ω = Y n ω) : ASRootRate ρ Y := by
  filter_upwards [hX, he] with ω hω hxy
  intro ε hε
  exact (hω ε hε).congr' (hxy.mono fun n hn => by rw [hn])

/-- Borel–Cantelli at a countable sequence of exponent allowances on any realization of the laws. -/
theorem asRootRate_of_complete {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)]
    {μ : ∀ n, Measure (A n)} {e : ∀ n, A n → ℝ} (h : RootRate μ e)
    (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n)) (hlaw : ∀ n, ρ.map (X n) = μ n) :
    ASRootRate ρ (fun n ω => e n (X n ω)) := by
  sorry

/-- Truncate only the scalars at deterministic block thresholds, eventually leaving each sample intact. -/
theorem complete_input_modification {M d : ℕ} [IsProbabilityMeasure ρ]
    (X : ∀ n, Ω → Input M d n) (hm : ∀ n, Measurable (X n))
    (hμ : GaussianInputs (fun n => ρ.map (X n))) (hi : ASRootRate ρ fun n ω => ‖(X n ω).2‖) :
    ∃ Y : ∀ n, Ω → Input M d n, (∀ n, Measurable (Y n)) ∧ GaussianInputs (fun n => ρ.map (Y n)) ∧
      RootRate (fun n => ρ.map (Y n)) (fun _ x => ‖x.2‖) ∧
      (∀ᵐ ω ∂ρ, ∀ᶠ n in atTop, Y n ω = X n ω) := by
  sorry

open ProbabilityTheory MeasurableSpace in
/-- Attach each second marginal conditionally on its observation of the same original sample. -/
theorem extend_width_couplings {A B : ℕ → Type*}
    [∀ n, MeasurableSpace (A n)] [∀ n, MeasurableSpace (B n)]
    [∀ n, StandardBorelSpace (A n)] [∀ n, StandardBorelSpace (B n)] [∀ n, Nonempty (B n)]
    (ρ : Measure Ω) [IsProbabilityMeasure ρ] (X : ∀ n, Ω → A n) (hm : ∀ n, Measurable (X n))
    (π : ∀ n, Measure (A n × B n)) (hlaw : ∀ n, (π n).map Prod.fst = ρ.map (X n)) :
    ∃ Q : Measure (Ω × (∀ n, B n)), Q.map Prod.fst = ρ ∧
      ∀ n, Q.map (fun z => (X n z.1, z.2 n)) = π n := by
  -- The first marginal has the full mass of the joint law.
  letI jointProb (n : ℕ) : IsProbabilityMeasure (π n) := by
    apply (Measure.isProbabilityMeasure_map_iff (μ := π n) measurable_fst.aemeasurable).mp
    rw [hlaw n]
    infer_instance
  let law (ω : Ω) : Measure (∀ n, B n) :=
    Measure.infinitePi fun n => (π n).condKernel (X n ω)
  letI lawProb (ω : Ω) : IsProbabilityMeasure (law ω) := by
    dsimp only [law]
    infer_instance
  -- On a finite cylinder the conditional product mass is a finite product of measurable functions.
  have hmeas : Measurable law := by
    refine Measurable.measure_of_isPiSystem_of_isProbabilityMeasure
      (generateFrom_squareCylinders (α := B)).symm
      (isPiSystem_squareCylinders (fun _ => isPiSystem_measurableSet)
        (fun _ => MeasurableSet.univ)) ?_
    rintro _ ⟨s, t, ht, rfl⟩
    have ht' (i : ℕ) : MeasurableSet (t i) := ht i (Set.mem_univ i)
    have mass (ω : Ω) : law ω ((s : Set ℕ).pi t) = ∏ i ∈ s, (π i).condKernel (X i ω) (t i) :=
      Measure.infinitePi_pi (fun i => (π i).condKernel (X i ω)) (fun i _ => ht' i)
    simp only [mass]
    exact Finset.measurable_fun_prod s fun i _ => ((π i).condKernel.measurable_coe (ht' i)).comp (hm i)
  let κ : Kernel Ω (∀ n, B n) := ⟨law, hmeas⟩
  letI : IsMarkovKernel κ := ⟨lawProb⟩
  refine ⟨ρ ⊗ₘ κ, Measure.fst_compProd ρ κ, fun n => ?_⟩
  let pair := fun z : Ω × (∀ i, B i) => (X n z.1, z.2 n)
  have hpair : Measurable pair :=
    ((hm n).comp measurable_fst).prodMk ((measurable_pi_apply n).comp measurable_snd)
  calc
    (ρ ⊗ₘ κ).map pair = (ρ.map (X n)) ⊗ₘ (π n).condKernel := by
      -- Compare the two integrals over the same original sample.
      ext1 s hs
      rw [Measure.map_apply hpair hs, Measure.compProd_apply (hpair hs), Measure.compProd_apply hs,
        lintegral_map (Kernel.measurable_kernel_prodMk_left (κ := (π n).condKernel) hs) (hm n)]
      refine lintegral_congr fun ω => ?_
      -- Evaluation at width n recovers that factor of the conditional product.
      have heval : (κ ω).map (fun y => y n) = (π n).condKernel (X n ω) :=
        Measure.infinitePi_map_eval (fun i => (π i).condKernel (X i ω)) n
      have hsection : MeasurableSet (Prod.mk (X n ω) ⁻¹' s) := measurable_prodMk_left hs
      rw [← heval, Measure.map_apply (measurable_pi_apply n) hsection]
    _ = π n := by
      -- Disintegrating against the specified first marginal reconstructs the joint law.
      have hfst : (π n).fst = ρ.map (X n) := hlaw n
      rw [← hfst]
      exact (π n).disintegrate (π n).condKernel

end TensorEngine.Programs.OuterRate
