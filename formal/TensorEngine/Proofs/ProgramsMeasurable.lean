/- Proofs of the generated claim statements of area ProgramsMeasurable (`TensorEngine/Generated/ProgramsMeasurable.lean`,
   generated from `tensor_engine/claims/programs_measurable.py`): P76 Theorems A and B
   (`Programs/Measurable/Master.lean`), a.s. under any coupling by first Borel–Cantelli
   (`ProgramsAS.ae_tendsto_of_summable`), and their witnesses (`Programs/Measurable/Witness.lean`, `WitnessCtrl.lean`). -/
import TensorEngine.Generated.ProgramsMeasurable
import TensorEngine.Proofs.Programs.Measurable.Witness
import TensorEngine.Proofs.Programs.Measurable.WitnessCtrl
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.ProgramsAS.Coupling

namespace TensorEngine

theorem netsor_measurable_master_rate_identity_holds : netsor_measurable_master_rate_identity := by
  intro M mat tr σ φ hφm hφ K ψ hψm hψ
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_measurable_master_rate (mat := mat) (tr := tr)
    (σ := σ) hφm hφ hψm hψ hε
  refine ⟨h, fun P W hW hlaw => ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n)
    (X := fun n Ws => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n)
    (fun ε hε => Rate.invSq_summable (fun _ => MeasureTheory.prob_le_one) (h ε hε)) P W hW hlaw⟩

theorem netsor_measurable_witness_identity_holds : netsor_measurable_witness_identity :=
  ⟨Programs.Measurable.witness_hyps.1, Programs.Measurable.witness_hyps.2.1, Programs.Measurable.witness_hyps.2.2.1,
    Programs.Measurable.witness_hyps.2.2.2.1, Programs.Measurable.witness_hyps.2.2.2.2.1,
    Programs.Measurable.witness_hyps.2.2.2.2.2, fun _ hε => Programs.Measurable.witness_rate hε⟩

theorem netsor_controlled_master_rate_identity_holds : netsor_controlled_master_rate_identity := by
  intro M mat tr σ φ h1 hφm hφ K ψ hψm hψ
  have h := fun ε (hε : 0 < ε) => Programs.Measurable.netsor_controlled_master_rate (mat := mat) (tr := tr)
    (σ := σ) h1 hφm hφ hψm hψ hε
  refine ⟨h, fun P W hW hlaw => ProgramsAS.ae_tendsto_of_summable (μ := fun n => Programs.matsLaw M n)
    (X := fun n Ws => (∑ i, ψ (Programs.gvarsT mat tr σ φ n K Ws i)) / n)
    (fun ε hε => Rate.invSq_summable (fun _ => MeasureTheory.prob_le_one) (h ε hε)) P W hW hlaw⟩

theorem netsor_controlled_witness_identity_holds : netsor_controlled_witness_identity :=
  ⟨fun _ _ _ => rfl, Programs.Measurable.witnessCtrl_hyps.1, Programs.Measurable.witnessCtrl_hyps.2.1,
    Programs.Measurable.witnessCtrl_hyps.2.2.1, Programs.Measurable.witnessCtrl_hyps.2.2.2.1,
    Programs.Measurable.witnessCtrl_hyps.2.2.2.2.1, Programs.Measurable.witnessCtrl_hyps.2.2.2.2.2,
    fun _ hε => Programs.Measurable.witnessCtrl_rate hε⟩

end TensorEngine
