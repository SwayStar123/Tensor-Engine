import TensorEngine.Proofs.VardimRate.BorelTails.GraphPlan
import TensorEngine.Proofs.VardimRate.BorelTails.ControlledTranspose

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

/-- The transpose reuses A, not B: g = A1, y = B(g²), z = Aᵀy. -/
private def quadraticGraph : Observable Unit :=
  ⟨{ refocusSpec 2 with
      mat := fun j => if j = 1 then (1 : Fin 2) else (0 : Fin 2)
      tr := fun j => decide (j = 2) }, 3, (), fun u => u 2 ^ 4⟩

private def quadraticLabels : GraphLabels :=
  ⟨fun k => {k-1}, fun k => if k = 1 then 2 else if k = 0 then 0 else 1, 4⟩

private lemma quadratic_budget : quadraticLabels.budget quadraticGraph = 4 := by
  let L := quadraticLabels
  let P := quadraticGraph
  have hr : L.rowDegree P 0 = 1 := rfl
  have hs : L.rowDegree P 1 = 1 := by
    change max (1 : ℝ) 0 = 1
    norm_num
  have ht : L.rowDegree P 2 = 1 := by
    change max (max (1 : ℝ) (0 * 0)) 0 = 1
    norm_num
  have h₀ : L.inputDegree P 0 = 0 := by
    change (0 : ℝ) * 0 = 0
    norm_num
  have h₁ : L.inputDegree P 1 = 2 := by
    change (2 : ℝ) * max 0 (L.rowDegree P 0) = 2
    rw [hr]
    norm_num
  have h₂ : L.inputDegree P 2 = 1 := by
    change (1 : ℝ) * max (max 0 0) (L.rowDegree P 1) = 1
    rw [hs]
    norm_num
  -- Only stages 0 and 2 have an opposite-use cross term.
  let gram := max (max (max 2 (2 * L.inputDegree P 0)) (2 * L.inputDegree P 1)) (2 * L.inputDegree P 2)
  let cross := max (max (max 0 0) 0) (L.rowDegree P 0 + L.inputDegree P 2)
  change max (max (max (max gram 0) (max 0 0)) (max (max 0 cross) 0))
    (4 * max (max (max 0 0) 0) (L.rowDegree P 2)) = 4
  norm_num [gram, cross, hr, ht, h₀, h₁, h₂, max_def]

/-- The quadratic gate forces q = 2 among integer labels, but its square never feeds the transpose correction. -/
lemma transpose_graph_instance :
    let P := quadraticGraph
    let L := quadraticLabels
    GraphLabels.Valid P L ∧ L.degree 0 ≠ L.degree 1 ∧
      Polynomial P 2 4 ∧ ¬ Growth 1 (fun u : Fin 1 → ℝ => P.spec.rowInput u 1) ∧
      exponent P.D 2 4 < 2 / L.budget P := by
  have hg (j : ℕ) (hj : j < 3) : Growth 2
      (fun u : Fin j → ℝ => quadraticGraph.spec.σ j * quadraticGraph.spec.φ j 0 u) := by
    have h := (refocus_gates 2).2 j hj
    norm_num at h
    exact h
  have hm : Measurable quadraticGraph.test := (measurable_pi_apply (2 : Fin 3)).pow_const 4
  have hb : Growth 4 quadraticGraph.test := by
    refine ⟨1, one_pos, fun u => ?_⟩
    change |u (2 : Fin 3) ^ 4| ≤ _
    rw [abs_pow,one_mul,show (4:ℝ) = ((4:ℕ):ℝ) by norm_num,Real.rpow_natCast]
    exact pow_le_pow_left₀ (abs_nonneg _) ((Real.norm_eq_abs (u (2 : Fin 3)) ▸ norm_le_pi_norm u (2 : Fin 3)).trans
      (by linarith)) _
  have hp : MeasProgram quadraticGraph.spec 3 :=
    ⟨(refocus_gates 2).1.momentFree, (refocus_gates 2).1.measurable⟩
  refine ⟨⟨hp, hm, by norm_num [quadraticLabels], hb, ?_, ?_⟩,
    by norm_num [quadraticLabels], ⟨hp, hg, hm, hb⟩, ?_, ?_⟩
  · intro u v huv
    exact congrArg (· ^ 4) (huv (2 : Fin 3) (by decide) rfl)
  · intro j hj
    change j < 3 at hj
    refine ⟨?_, ?_, ?_⟩
    · dsimp only [quadraticLabels]
      split_ifs <;> norm_num
    · interval_cases j
      · refine ⟨1, one_pos, fun u => ?_⟩
        change |(1 : ℝ)*1| ≤ 1 * (1 + ‖u‖) ^ (0 : ℝ)
        norm_num
      · exact hg 1 (by decide)
      · refine ⟨1, one_pos, fun u => ?_⟩
        change |(1 : ℝ)*u 1| ≤ 1 * (1 + ‖u‖) ^ (1 : ℝ)
        rw [one_mul, one_mul, Real.rpow_one]
        exact (Real.norm_eq_abs (u 1) ▸ norm_le_pi_norm u 1).trans (by linarith)
    · intro u v huv
      interval_cases j
      · rfl
      · change (1:ℝ)*u 0^2 = 1*v 0^2
        rw [huv 0 (by decide) rfl]
      · change (1:ℝ)*u 1 = 1*v 1
        rw [huv 1 (by decide) rfl]
  · rintro ⟨A,hA,h⟩
    have he := h (fun _ => 2*A+1)
    change |(1:ℝ)*(2*A+1)^2| ≤ A * (1 + ‖fun _ : Fin 1 => 2*A+1‖) ^ (1:ℝ) at he
    rw [one_mul,abs_of_nonneg (sq_nonneg _),Real.rpow_one,pi_norm_const,Real.norm_eq_abs,
      abs_of_pos (by positivity)] at he
    nlinarith
  · rw [quadratic_budget]
    norm_num [exponent, quadraticGraph, min_def]

#print axioms vardim_borel_graph_rate

end TensorEngine.VardimReal.BorelTails
