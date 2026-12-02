/- Proofs of the generated claim statements of area ProgramsMeasurable (`Generated/ProgramsMeasurable.lean`, from
   `tensor_engine/claims/programs_measurable.py`): P76 Theorems A and B (`Programs/Measurable/Master.lean`), a.s.
   under any coupling by first Borel–Cantelli (`ProgramsAS.ae_tendsto_of_summable`), the PL identification of the
   limit (`PLLimit.lean`), the witnesses (`Witness.lean`, `WitnessCtrl.lean`, `WitnessLimit.lean`) and TP3's Z
   (`Identify.lean`). -/
import TensorEngine.Generated.ProgramsMeasurable
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import TensorEngine.Proofs.Programs.Measurable.Identify

namespace TensorEngine

open MeasureTheory

/-- The n⁻² rate gives a.s. convergence under any coupling of the widths. -/
lemma Programs.Measurable.as_of_rate {M : ℕ} {X : ∀ n, (Programs.Idx M n → ℝ) → ℝ} {c : ℝ}
    (h : ∀ ε, 0 < ε → Rate.InvSqRate fun n => Programs.matsLaw M n {Ws | ε ≤ |X n Ws - c|})
    {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) (W : ∀ n, Ω → Programs.Idx M n → ℝ)
    (hW : ∀ n, Measurable (W n)) (hlaw : ∀ n, P.map (W n) = Programs.matsLaw M n) :
    ∀ᵐ ω ∂P, Filter.Tendsto (fun n => X n (W n ω)) Filter.atTop (nhds c) :=
  ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n) (X := X)
    (fun ε hε => Rate.invSq_summable (fun _ => prob_le_one) (h ε hε)) P W hW hlaw

theorem netsor_measurable_master_rate_identity_holds : netsor_measurable_master_rate_identity := by
  intro M mat tr σ φ hφm hφ K ψ hψm hψ
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_measurable_master_rate (mat := mat) (tr := tr)
    (σ := σ) hφm hφ hψm hψ hε
  exact ⟨(Programs.Measurable.polyClass hφm hφ).integrable hψm hψ, h,
    fun P W hW hlaw => Programs.Measurable.as_of_rate h P W hW hlaw⟩

theorem netsor_measurable_pl_limit_identity_holds : netsor_measurable_pl_limit_identity :=
  fun _ _ _ _ hφ K => ⟨fun _ _ _ hψ => Programs.Measurable.integral_limLaw_eq_zG hφ hψ,
    Programs.Measurable.limLaw_eq_map_zG hφ K⟩

theorem netsor_measurable_witness_identity_holds : netsor_measurable_witness_identity := by
  obtain ⟨hm, hb, hψm, hψb, hpl, hc⟩ := Programs.Measurable.witness_hyps
  obtain ⟨-, -, hd, hmean⟩ := Programs.Measurable.witness_stein
  exact ⟨hm, hb, hψm, hψb, hpl, hc, fun _ hε => Programs.Measurable.witness_rate hε, hmean ▸ hd⟩

theorem netsor_controlled_master_rate_identity_holds : netsor_controlled_master_rate_identity := by
  intro M mat tr σ φ h1 hφm hφ K ψ hψm hψ
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_controlled_master_rate (mat := mat) (tr := tr)
    (σ := σ) h1 hφm hφ hψm hψ hε
  exact ⟨(Programs.Measurable.ctrlClass h1 hφm hφ).integrable hψm hψ, h,
    fun P W hW hlaw => Programs.Measurable.as_of_rate h P W hW hlaw⟩

theorem netsor_controlled_witness_identity_holds : netsor_controlled_witness_identity := by
  obtain ⟨hm, hb, hψm, hψb, hpφ, hpψ⟩ := Programs.Measurable.witnessCtrl_hyps
  exact ⟨fun _ _ _ => rfl, hm, hb, hψm, hψb, hpφ, hpψ, fun _ hε => Programs.Measurable.witnessCtrl_rate hε,
    Programs.Measurable.witnessCtrl_innovation.2⟩

theorem netsor_measurable_zdot_identification_identity_holds : netsor_measurable_zdot_identification_identity :=
  fun _ _ _ _ hφm hφ K => Programs.Measurable.zdot_identification hφm hφ K

theorem netsor_measurable_master_tp3_identity_holds : netsor_measurable_master_tp3_identity := by
  intro M mat tr σ φ hφm hφ K ψ hψm hψ
  obtain ⟨hint, h⟩ := Programs.Measurable.netsor_measurable_master_zRow (mat := mat) (tr := tr) (σ := σ) hφm hφ hψm hψ
  exact ⟨hint, h, fun P W hW hlaw => Programs.Measurable.as_of_rate h P W hW hlaw⟩

theorem zdot_ae_derivative_counterexample_identity_holds : zdot_ae_derivative_counterexample_identity := by
  obtain ⟨hd, hz, hr, hpos⟩ := Programs.Measurable.zdot_ae_derivative_counterexample
  exact ⟨hd, hz, hr, fun P W hW hlaw => Programs.Measurable.as_of_rate hr P W hW hlaw, hpos⟩

end TensorEngine
