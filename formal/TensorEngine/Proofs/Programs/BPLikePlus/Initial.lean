import TensorEngine.Proofs.VardimReal.Profile
import TensorEngine.Proofs.Programs.Initial.Law

open MeasureTheory ProbabilityTheory
open scoped Matrix MatrixOrder

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [DecidableEq C] (S : Spec C) {T d : ℕ} (c : C) (e : Fin d → Fin T)

/-- Select the raw seed coordinates of one CDC before its input mean and covariance are applied. -/
def Spec.seedRows (N : C → ℕ) (W : WIdx S N → ℝ) : Fin (N c) → Fin d → ℝ :=
  fun j i => execute S N W T (e i) j

/-- The seed row sums have product Gaussian law and are independent of the remaining matrix entries. -/
theorem fresh_class_seed_law (hf : Function.Injective (fun i => S.mat (e i)))
    (hc : ∀ i, S.outputClass (e i) = c) (ht : ∀ i, S.tr (e i) = false)
    (hx : ∀ i m u, S.σ (e i) * S.φ (e i) m u = 1) (N : C → ℕ) (hN : ∀ a, 0 < N a) :
    Measurable (S.seedRows c e N) ∧
    (law S N).map (S.seedRows c e N) = Measure.pi (fun _ : Fin (N c) => stdPi d) ∧
    IndepFun (S.seedRows c e N)
      (fun W (z : {i : WIdx S N // ∀ j, i.1 ≠ S.mat (e j)}) => W z.val) (law S N) := by
  sorry

/-- P72 referee R2 implements TP2 assm:samplingVariableDim [F:511-517] with any PSD input covariance. -/
theorem gaussian_class_inputs (hf : Function.Injective (fun i => S.mat (e i)))
    (hc : ∀ i, S.outputClass (e i) = c) (ht : ∀ i, S.tr (e i) = false)
    (hx : ∀ i m u, S.σ (e i) * S.φ (e i) m u = 1) (N : C → ℕ) (hN : ∀ a, 0 < N a)
    (μ : Fin d → ℝ) (V : Matrix (Fin d) (Fin d) ℝ) (hV : V.PosSemidef) :
    let U := fun W (j : Fin (N c)) => μ + CFC.sqrt V *ᵥ S.seedRows c e N W j
    (law S N).map U = Measure.pi (fun _ : Fin (N c) => IV.ivRow μ V) ∧
    IndepFun U (fun W (z : {i : WIdx S N // ∀ j, i.1 ≠ S.mat (e j)}) => W z.val) (law S N) := by
  obtain ⟨hm, hlaw, hi⟩ := fresh_class_seed_law S c e hf hc ht hx N hN
  let g := fun u : Fin d → ℝ => μ + CFC.sqrt V *ᵥ u
  have hg : Measurable g := IV.measurable_mulVec_add μ (CFC.sqrt V)
  let f := fun (u : Fin (N c) → Fin d → ℝ) j => g (u j)
  have hf' : Measurable f := measurable_pi_iff.2 fun j => hg.comp (measurable_pi_apply j)
  constructor
  · change (law S N).map (f ∘ S.seedRows c e N) = _
    rw [← Measure.map_map hf' hm, hlaw]
    change (Measure.pi fun _ : Fin (N c) => stdPi d).map (fun u j => g (u j)) = _
    rw [Measure.pi_map_pi (fun _ => hg.aemeasurable), IV.ivRow_eq μ V]
  · exact hi.comp hf' measurable_id

end TensorEngine.VardimReal
