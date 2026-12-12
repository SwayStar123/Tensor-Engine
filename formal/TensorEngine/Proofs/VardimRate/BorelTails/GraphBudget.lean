import TensorEngine.Proofs.VardimRate.BorelTails.GraphPlan
import TensorEngine.Proofs.VardimRate.BorelTails.Rate

open Filter MeasureTheory TensorEngine.Programs.Measurable
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

omit [Fintype C] [Nonempty C] in
lemma GraphLabels.gate_poly (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (k : ℕ) : PolyBounded (rowGate P.spec P.D k) := by
  by_cases hk : k < P.D
  · rw [show rowGate P.spec P.D k = fun u => P.spec.rowInput u k from
      funext fun u => ite_eq_left hk]
    exact (hL.2.2.2.2.2 k hk).2.1.polyBounded (hL.2.2.2.2.2 k hk).1
  · have he : rowGate P.spec P.D k = fun _ => 0 := by
      funext u
      simp [rowGate, hk]
    rw [he]
    exact PolyBounded.const 0

/-- A sufficient graph certificate, not an optimality assertion for each particular graph. -/
theorem vardim_borel_graph_rate (P : Observable C) (L : GraphLabels) (hL : GraphLabels.Valid P L)
    (R ε : ℝ) (_hR : 1 ≤ R) (hε : 0 < ε) :
    Upper P (box R) (fun n => center P (minimumRatios n)) (fun x => x ^ (2 / GraphLabels.budget P L)) ε := by
  have hp := zero_lt_two.trans_le (L.budget_two P)
  have hv : (TailScale.power (2 / L.budget P)).Valid :=
    ⟨div_pos zero_lt_two hp, div_le_one_of_le₀ (L.budget_two P) hp.le⟩
  obtain ⟨K,hK,a,ha,h⟩ := weighted_readout hL.1 (L.gate_poly P hL) hL.2.1 hv hp.le
    (mul_div_cancel₀ _ hp.ne').le (L.plan P hL) (L.readout_test P hL) R
  refine fixed_box_rate hv hε ⟨K,hK,a,ha,fun n hn t ht hu => ?_⟩
  let z : PosProfile C := ⟨n,box_profile_pos hn⟩
  exact (masked_dev_transfer P hL.1 (L.gate_poly P hL) hL.2.1 (minimumRatios n)
    (positive_minimum_ratios z.2) t z).le.trans (h z hn t ht hu)

/-- The first gate reads nothing: its degree-two label costs no Gram growth. -/
lemma transpose_graph_instance :
    let P : Observable Bool := ⟨transposeSpec, 2, false, fun u => u 1⟩
    let L : GraphLabels := ⟨fun k => if k = 1 then {0} else if k = 2 then {1} else ∅, fun k => if k = 0 then 2 else 1, 1⟩
    GraphLabels.Valid P L ∧ L.degree 0 ≠ L.degree 1 ∧
      Polynomial P 2 1 ∧ exponent P.D 2 1 < 2 / L.budget P := by
  refine ⟨⟨transpose_hyps.1, measurable_pi_apply 1, zero_le_one, transpose_tail_instance.2.2.2,
    ?_, fun k hk => ⟨?_, ?_, ?_⟩⟩, by norm_num,
    ⟨transpose_hyps.1, fun k _ => stepGate_growth k 2 (by norm_num), transpose_tail_instance.2.2⟩, ?_⟩
  · intro u v huv
    exact huv 1 (by simp) rfl
  · dsimp only
    split <;> norm_num
  · interval_cases k
    · exact stepGate_growth 0 2 (by norm_num)
    · exact stepGate_growth 1 1 zero_le_one
  · intro u v huv
    interval_cases k
    · rw [Subsingleton.elim u v]
    · have h : u = v := funext fun j => huv j (by simp) (by
        fin_cases j
        rfl)
      rw [h]
  · let P : Observable Bool := ⟨transposeSpec, 2, false, fun u => u 1⟩
    let L : GraphLabels := ⟨fun k => if k = 1 then {0} else if k = 2 then {1} else ∅, fun k => if k = 0 then 2 else 1, 1⟩
    have hr : L.rowDegree P 0 = 1 := rfl
    have hs : L.rowDegree P 1 = 1 := by
      change max (1 : ℝ) (2 * 0) = 1
      norm_num
    have hi : L.inputDegree P 1 = 1 := by
      change (1 : ℝ) * max 0 (L.rowDegree P 0) = 1
      rw [hr]
      norm_num
    have hz : L.inputDegree P 0 = 0 := by
      change (2 : ℝ) * 0 = 0
      norm_num
    change exponent 2 2 1 < 2 / L.budget P
    norm_num [GraphLabels.budget, List.ofFn_succ, exponent, hr, hs, hi, hz,
      show P.D = 2 from rfl, show P.spec = transposeSpec from rfl,
      show P.cls = false from rfl, show L.readout = 1 from rfl,
      show L.reads 2 = {1} from rfl, Spec.outputClass, transposeSpec, max_def, min_def]
    split_ifs <;> norm_num at *

#print axioms vardim_borel_graph_rate

end TensorEngine.VardimReal.BorelTails
