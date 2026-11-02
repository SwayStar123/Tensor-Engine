/- Convergence in probability of averages over the rows with a random parameter, and domination arguments. -/
import TensorEngine.Proofs.CLT.NetsorCLTScale
import TensorEngine.Proofs.CLT.VectorDelta

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Blocks (PLx)
open Limits Programs

variable {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}

/-- A random variable dominated by one that vanishes in probability, outside an event of vanishing
    probability, vanishes in probability. -/
lemma cvp_zero_of_dom {X U Z : ∀ n, Ω n → ℝ} {c δ : ℝ} (hδ : 0 < δ) (hZ : CvP μ Z c)
    (hU : CvP μ U 0) (hdom : ∀ n ω, |Z n ω - c| < δ → |X n ω| ≤ |U n ω|) : CvP μ X 0 := by
  intro ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (by simpa using (hZ δ hδ).add (hU ε hε)) (Eventually.of_forall fun n => zero_le)
    (Eventually.of_forall fun n => ?_)
  refine (measure_mono fun ω hω => ?_).trans (measure_union_le _ _)
  simp only [Set.mem_ofPred_eq, sub_zero] at hω ⊢
  by_cases h : |Z n ω - c| < δ
  · exact Or.inr (hω.trans (hdom n ω h))
  · exact Or.inl (not_lt.1 h)

/-- A deterministic sequence tending to 0 vanishes in probability. -/
lemma cvp_of_tendsto {b : ℕ → ℝ} (hb : Tendsto b atTop (𝓝 0)) : CvP μ (fun n _ => b n) 0 := by
  refine CvP.of_le (fun _ _ => 0) (fun _ _ => tendsto_const_nhds) fun ε hε => ?_
  obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp hb ε hε
  filter_upwards [eventually_ge_atTop N] with n hn
  have he : ¬ ε ≤ |b n - 0| := by
    simpa only [Real.dist_eq] using (not_le_of_gt (hN n hn))
  have hempty : {ω : Ω n | ε ≤ |b n - 0|} = ∅ := Set.eq_empty_of_forall_notMem fun ω => he
  rw [hempty, measure_empty]

/-- Law of large numbers for rows with a parameter that is random but converges, when the dependence on the
    parameter is Lipschitz with polynomial growth in the row. -/
lemma cvp_avg_param {k : ℕ} (G : ∀ n, Ω n → Fin n → Fin k → ℝ) (T : ((Fin k → ℝ) → ℝ) → ℝ)
    (hLLN : ∀ f, PLx f → CvP μ (fun n ω => (∑ i, f (G n ω i)) / n) (T f))
    (H : (Fin k → ℝ) → ℝ → ℝ) {r : ℝ} (rh : ∀ n, Ω n → ℝ) (hr : CvP μ rh r)
    (hH : PLx (fun u => H u r)) {K : ℝ} {q : ℕ}
    (hlip : ∀ u x, |x - r| < 1 → |H u x - H u r| ≤ K * (1 + ‖u‖) ^ (q + 1) * |x - r|) :
    CvP μ (fun n ω => (∑ i, H (G n ω i) (rh n ω)) / n) (T (fun u => H u r)) := by
  have hw := hLLN _ (PLx.norm_pow (k := k) q)
  have hU : CvP μ (fun n ω => K * |rh n ω - r| * ((∑ i, (1 + ‖G n ω i‖) ^ (q + 1)) / n)) 0 := by
    have h1 := (hr.sub (CvP.const (μ := μ) r)).comp (fun x => |x|) continuous_abs.continuousAt
    have h2 := ((CvP.const (μ := μ) K).mul h1).mul hw
    refine h2.congr_lim (by simp)
  have hD : CvP μ (fun n ω => (∑ i, (H (G n ω i) (rh n ω) - H (G n ω i) r)) / n) 0 := by
    refine cvp_zero_of_dom one_pos hr hU (fun n ω hω => ?_)
    have hs : |∑ i, (H (G n ω i) (rh n ω) - H (G n ω i) r)| ≤
        K * |rh n ω - r| * ∑ i, (1 + ‖G n ω i‖) ^ (q + 1) := by
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      have := hlip (G n ω i) (rh n ω) hω
      linarith
    rw [abs_div, Nat.abs_cast]
    refine ((div_le_div_of_nonneg_right hs (Nat.cast_nonneg n)).trans_eq (mul_div_assoc _ _ _)).trans ?_
    exact le_abs_self _
  have hsum : ∀ n ω, (∑ i, H (G n ω i) (rh n ω)) / n =
      (∑ i, H (G n ω i) r) / n + (∑ i, (H (G n ω i) (rh n ω) - H (G n ω i) r)) / n := by
    intro n ω
    rw [← add_div, Finset.sum_sub_distrib]
    congr 1
    ring
  refine CvP.congr (fun n ω => (hsum n ω).symm) ((hLLN _ hH).add hD |>.congr_lim (add_zero _))


/-- A statistic of the first factor vanishes in probability under the product law as well. -/
lemma cvp_prod_fst {B : ℕ → Type*} [∀ n, MeasurableSpace (B n)] [∀ n, IsProbabilityMeasure (μ n)]
    (ν : ∀ n, Measure (B n)) [∀ n, IsProbabilityMeasure (ν n)] {X : ∀ n, Ω n → ℝ} {c : ℝ}
    (h : CvP μ X c) : CvP (fun n => (μ n).prod (ν n)) (fun n p => X n p.1) c :=
  CvP.transport (Ω' := fun n => Ω n × B n) (μ' := fun n => (μ n).prod (ν n)) (f := fun n p => p.1)
    (fun n => measurable_fst) (fun n => by rw [Measure.map_fst_prod, measure_univ, one_smul]) h

end TensorEngine.CLT
