import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeOperators
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.SpikeMoments

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate
open Blocks.RectangularTranspose (output)

set_option maxHeartbeats 850000 in
private lemma spike_zero_of_off (n : PosProfile (Fin 2)) (W : Draw 2 n)
    (hoff : ¬ ∃ i, 1 < |Blocks.RectangularTranspose.avg (spikeMatrix n W)-3/2| *
      output (spikeMatrix n W) i) (α q : ℝ) (hq : 2 < q) :
    (program6B α).average .source n 0 (test6B q) W = 0 := by
  let P := program6B α
  let G (k : ℕ) := P.run .source n k W
  let m := n.1 0
  let d := n.1 1
  let a := 1/√(m:ℝ)
  let A := spikeMatrix n W
  let i₀ := Fin.castLE (le_outerWidth n.1 0)
  let i₁ := Fin.castLE (le_outerWidth n.1 1)
  have he : √((m:ℝ)⁻¹) = a := by simp [a,Real.sqrt_inv]
  have h0 (i : Fin d) : G 1 (i₁ i) 0 = Ops.linear a A (fun _ => 1) i := by
    refine (window_run_active_last P .source n 0 W i).trans ?_
    change √((m:ℝ)⁻¹) * (∑ j, A i j * 1) = _
    rw [he,Ops.linear_apply,mul_comm]
  have h1 (j : Fin m) : G 2 (i₀ j) 1 = output A j := by
    refine (window_run_active_last P .source n 1 W j).trans ?_
    change √((m:ℝ)⁻¹) * (∑ i : Fin d, A i j * G 1 (i₁ i) 0) = Ops.linearT a A (Ops.linear a A (fun _ => 1)) j
    rw [he,Ops.linearT_apply,mul_comm]
    simp_rw [h0,mul_comm (A _ j)]
    rfl
  have ht : P.scalars n (G 2) 0 = Blocks.RectangularTranspose.avg A := by
    refine (windowScalars_instruction (P := P) n (fun _ => none) (G 2) 0 le_rfl).trans ?_
    change winAvg m (fun i => G 2 i 1) = _
    rw [winAvg_eq (le_outerWidth n.1 0),Blocks.RectangularTranspose.avg,div_eq_inv_mul]
    exact congrArg ((m:ℝ)⁻¹ * ·) (Finset.sum_congr rfl fun j _ => h1 j)
  have hgate (j : Fin m) : P.gate 2 (G 2 (i₀ j)) (P.scalars n (G 2)) = 0 := by
    change criticalGate (G 2 (i₀ j) 1) (P.scalars n (G 2) 0) = 0
    rw [h1,ht,critical_gate_eq,ite_eq_right (fun h => hoff ⟨j,h⟩)]
  have h2 (i : Fin d) : G 3 (i₁ i) 2 = 0 := by
    refine (window_run_active_last P .source n 2 W i).trans ?_
    change √((m:ℝ)⁻¹) * (∑ j : Fin m, activeMatrix P n 2 W i j *
      P.gate 2 (G 2 (i₀ j)) (P.scalars n (G 2))) = 0
    simp [hgate]
  have hgate' (i : Fin d) : P.gate 3 (G 3 (i₁ i)) (P.scalars n (G 3)) = 0 := by
    change signedPower α (G 3 (i₁ i) 2) = 0
    simp [h2,signedPower]
  have h3 (j : Fin m) : G 4 (i₀ j) 3 = 0 := by
    refine (window_run_active_last P .source n 3 W j).trans ?_
    change √((m:ℝ)⁻¹) * (∑ i : Fin d, activeMatrix P n 3 W j i *
      P.gate 3 (G 3 (i₁ i)) (P.scalars n (G 3))) = 0
    simp [hgate']
  change winAvg m (fun i => |G 4 i 3|^q) = 0
  rw [winAvg_eq (le_outerWidth n.1 0)]
  refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun j _ => ?_)
  change |G 4 (i₀ j) 3|^q = 0
  rw [h3,abs_zero,Real.zero_rpow (by linarith : q ≠ 0)]

/-- Chebyshev and Gaussian/chi-square tails put every finite row below the critical activation threshold. -/
lemma spike_finite_off (q : ℝ) (hq : 2 < q) :
    let P := program6B ((q-2)/(2*q))
    let f := test6B q
    Tendsto (fun j => let n := profile6B j
      matsLaw 2 (Width n) {W | P.average .source n 0 f W = 0}) atTop (𝓝 1) := by
  intro P f
  have ht := ENNReal.Tendsto.sub (tendsto_const_nhds (x := (1:ℝ≥0∞))) spike_all_off
    (Or.inl ENNReal.one_ne_top)
  rw [tsub_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' ht tendsto_const_nhds ?_
    (Eventually.of_forall fun _ => prob_le_one)
  refine Eventually.of_forall fun j => ?_
  let n := profile6B j
  let E := {W : Draw 2 n | P.average .source n 0 f W = 0}
  let T := {W : Draw 2 n | ∃ i, 1 < |Blocks.RectangularTranspose.avg (spikeMatrix n W)-3/2| *
    output (spikeMatrix n W) i}
  have hu : E ∪ T = Set.univ := by
    apply Set.eq_univ_of_forall
    intro W
    by_cases h : W ∈ T
    · exact Or.inr h
    · exact Or.inl (spike_zero_of_off n W h _ q hq)
  apply tsub_le_iff_right.2
  exact (show (1:ℝ≥0∞) = matsLaw 2 (Width n) (E ∪ T) by rw [hu,measure_univ]).trans_le
    (measure_union_le E T)

#print axioms spike_finite_off

end TensorEngine.BorelFeedback.VarDim
