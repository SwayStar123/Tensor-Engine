import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Activation
import TensorEngine.Proofs.TP4Class.Analytic.Kernel
import TensorEngine.Proofs.TP4Class.Geometry
import TensorEngine.Proofs.CLT.LayeredPL
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.ProgramsAS.Coupling
import Mathlib.MeasureTheory.Measure.Portmanteau
import Mathlib.Topology.Algebra.InfiniteSum.ENNReal

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory ProbabilityTheory Programs
open scoped BigOperators ENNReal Topology

variable {k d : ℕ}

def model (p : AbcParam (k + 1)) (d : ℕ) (φ : ℝ → ℝ) : Network k d := ⟨p, φ⟩

/-- Nonzero inputs retain positive variance through every hidden layer. -/
private lemma featureCov_diag_pos {φ : ℝ → ℝ} (hφ : Smooth φ) (hne : ∃ x, φ x ≠ 0)
    (ξ : Input d) (hx : ξ ≠ 0) (j : ℕ) : 0 < featureCov φ j ξ ξ := by
  obtain ⟨_, _, hpl⟩ := hφ.2 φ (by simp)
  induction j with
  | zero =>
    obtain ⟨i, hi⟩ : ∃ i : Fin d, ξ i ≠ 0 := by
      by_contra! hall
      exact hx (funext hall)
    change 0 < (∑ i, ξ i * ξ i) / (d : ℝ)
    exact div_pos
      (Finset.sum_pos' (fun i _ => mul_self_nonneg (ξ i)) ⟨i, Finset.mem_univ i, mul_self_pos.mpr hi⟩)
      (Nat.cast_pos.mpr (Nat.zero_lt_of_lt i.isLt))
  | succ j ih =>
    let q := featureCov φ j ξ ξ
    have hq : 0 < q := ih
    have hs : q / Real.sqrt q = Real.sqrt q := by
      apply (div_eq_iff (Real.sqrt_pos.2 hq).ne').2
      rw [← pow_two, Real.sq_sqrt hq.le]
    have hgauss := Limits.gaussAvg_eq_std (fun x => φ x ^ 2)
      (hφ.1.continuous.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at hgauss
    have hm : Measurable (fun x : ℝ => φ (Real.sqrt q * x) ^ 2) :=
      ((hφ.1.continuous.comp (continuous_const.mul continuous_id)).pow 2).measurable
    change 0 < ∫ z : Fin 2 → ℝ, φ (Real.sqrt q * z 0) *
      φ (q / Real.sqrt q * z 0 + Real.sqrt (q - (q / Real.sqrt q) ^ 2) * z 1) ∂stdPi 2
    rw [hs, Real.sq_sqrt hq.le]
    simp only [sub_self, Real.sqrt_zero, zero_mul, add_zero, ← pow_two]
    rw [integral_stdPi_coord (0 : Fin 2) hm, ← hgauss]
    exact Limits.gaussAvg_sq_pos hφ.1.continuous (CLT.pseudoLipschitz_scalar_growth hpl) hne
      (Real.toNNReal_pos.2 hq).ne'

/-- The GP boundary violates even a realization-dependent logit bound [MP:20–22, 38–46, 384–409]. -/
theorem boundary_unbounded (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hne : ∃ x, N.act x ≠ 0)
    (hb : N.param.initCost (Fin.last _) = 1/2) (ξ : Input d) (hx : ξ ≠ 0) :
    ∀ᵐ z ∂widthLaw k d, ∀ B : ℕ, ∃ᶠ n in atTop, B < |initialLogit N ξ n (z n)| := by
  obtain ⟨law, hpanel, hgauss⟩ := initial_law N hφ hi
  let q := featureCov N.act (k + 1) ξ ξ
  have hq : 0 < q := featureCov_diag_pos hφ hne ξ hx (k + 1)
  have hmap : (law : Measure (Input d → ℝ)).map (fun g => g ξ) = gaussianReal 0 q.toNNReal := by
    simpa only [if_pos hb, Fin.sum_univ_one, one_mul, mul_one, q] using
      hgauss 1 (fun _ => ξ) (fun _ => 1)
  have hX : TendstoInDistribution (initialLogit N ξ) atTop (fun g : Input d → ℝ => g ξ)
      (drawLaw k d) (law : Measure (Input d → ℝ)) :=
    (hpanel 1 (fun _ => ξ)).continuous_comp (continuous_apply (0 : Fin 1))
  let X (n : ℕ) := (hX.forall_aemeasurable n).mk (initialLogit N ξ n)
  have hm (n : ℕ) : Measurable (X n) := (hX.forall_aemeasurable n).measurable_mk
  have he (n : ℕ) : initialLogit N ξ n =ᵐ[drawLaw k d n] X n :=
    (hX.forall_aemeasurable n).ae_eq_mk
  have hX' : TendstoInDistribution X atTop (fun g : Input d → ℝ => g ξ)
      (drawLaw k d) (law : Measure (Input d → ℝ)) :=
    TendstoInDistribution.congr he Filter.EventuallyEq.rfl hX
  have hsame : ∀ᵐ z ∂widthLaw k d, ∀ n, initialLogit N ξ n (z n) = X n (z n) :=
    ae_all_iff.2 fun n =>
      (measurePreserving_eval_infinitePi (drawLaw k d) n).quasiMeasurePreserving.ae (he n)
  have hfreq (B : ℕ) : ∀ᵐ z ∂widthLaw k d, ∃ᶠ n in atTop, (B : ℝ) < X n (z n) := by
    let G := Set.Ioi (B : ℝ)
    let A (n : ℕ) := X n ⁻¹' G
    have hG : IsOpen G := isOpen_Ioi
    have hA (n : ℕ) : MeasurableSet (A n) := (hm n) hG.measurableSet
    have hpos : 0 < gaussianReal 0 q.toNNReal G := by
      refine pos_iff_ne_zero.2 fun h => ?_
      have hvol := gaussianReal_absolutelyContinuous' 0 (Real.toNNReal_pos.2 hq).ne' h
      exact (hG.measure_pos volume ⟨(B : ℝ) + 1, show (B : ℝ) < B + 1 from lt_add_one _⟩).ne' hvol
    have hprob (n : ℕ) : (drawLaw k d n).map (X n) G = drawLaw k d n (A n) :=
      Measure.map_apply (hm n) hG.measurableSet
    have hlo := ProbabilityMeasure.le_liminf_measure_open_of_tendsto hX'.tendsto hG
    simp only [ProbabilityMeasure.coe_mk, hmap, hprob] at hlo
    have hs : ∑' n, drawLaw k d n (A n) = ∞ := by
      by_contra hfin
      have hz := ENNReal.tendsto_atTop_zero_of_tsum_ne_top hfin
      rw [hz.liminf_eq] at hlo
      exact (not_le_of_gt hpos) hlo
    exact ProgramsAS.ae_frequently_product hA hs
  filter_upwards [hsame, ae_all_iff.2 hfreq] with z hz hB
  intro B
  refine (hB B).mono fun n hn => ?_
  rw [← hz n] at hn
  exact hn.trans_le (le_abs_self _)

-- [MP:57] “An abc-parametrization is stable iff all of the following are true (with intuitions in parentheses):”
-- [MP:62] “a_{L+1}+b_{L+1}\ge1/2.”  [MP:44] “f_{t}(\xi)=O_{*}(1)”.
-- SP, L=d=1, c=1, tanh, ξ=1: s=1/2, q=1, r=3/2. Conditional variance is mean(tanh²(Gᵢ)).
-- It tends to a positive number. Independent widths exceed each fixed Gaussian tail cutoff infinitely often.
/-- The SP singleton satisfies every listed facet and violates the product-space logit bound [TP4:685–702, MP:20–22]. -/
theorem standard_boundary_counterexample :
    let N := model (standard 1 1) 1 Real.tanh
    N.param.Pseudostable ∧ InitialStable N ∧ ¬ Stable N ∧
      ∀ᵐ z ∂widthLaw 0 1, ∀ B : ℕ, ∃ᶠ n in atTop, B < |initialLogit N 1 n (z n)| := by
  let N := model (standard 1 1) 1 Real.tanh
  change N.param.Pseudostable ∧ InitialStable N ∧ ¬ Stable N ∧ _
  have hp : N.param.Pseudostable := (standard_stable_iff (L := 1) 1).2 le_rfl
  have hpure : pure Real.tanh ≤ paperActivations := le_sup_left
  have hφ : Smooth N.act := eventually_pure.1 (smooth_paper.filter_mono hpure)
  have hne : ∃ x, N.act x ≠ 0 :=
    (eventually_pure.1 (activation_witnesses.filter_mono hpure)).1
  have hb : N.param.initCost (Fin.last 1) = 1 / 2 := by
    norm_num [N, model, AbcParam.initCost, standard]
  have hx : (1 : Input 1) ≠ 0 := by
    intro h
    have h0 : (1 : ℝ) = 0 := congrFun h (0 : Fin 1)
    exact one_ne_zero h0
  have hfreq := boundary_unbounded N hφ hp.1 hne hb 1 hx
  refine ⟨hp, (initial_iff N hφ hne).2 hp.1, ?_, hfreq⟩
  intro hs
  let u : Routine 1 :=
    ⟨1, fun _ => 1, fun _ _ => 0, fun _ => differentiable_const _, by
      intro t
      simpa only [deriv_const'] using (continuous_const : Continuous (fun _ : ℝ => (0 : ℝ)))⟩
  obtain ⟨bound, hbound⟩ := (hs.2 u 0 1).2
  letI : IsProbabilityMeasure (widthLaw 0 1) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, hz, hzfreq⟩ := (hbound.and hfreq).exists
  obtain ⟨B, hB⟩ := exists_nat_gt (bound (initialHistory N z))
  apply hzfreq B
  filter_upwards [hz] with n hn
  change |initialLogit N 1 n (z n)| ≤ bound (initialHistory N z) at hn
  exact not_lt_of_ge (hn.trans hB.le)

/-- A negative minimum forces a diverging preactivation at a first offending layer [MP:619–625, 292–296]. -/
theorem negative_r_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : p.r < 0) : ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

/-- Diverging output scalings have a noncancelling logit witness [MP:773–779, 1105–1115]. -/
theorem bad_output_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : 0 ≤ p.r) (hb : p.stepCost (Fin.last _) < 1 ∨ p.initCost (Fin.last _) + p.r < 1) :
    ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  sorry

theorem strict_readout_of_stable (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hs : Stable N) : 1/2 < N.param.initCost (Fin.last _) := by
  classical
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let ξ : Input d := fun _ => 1
  have hξ : ξ ≠ 0 := by
    intro he
    let i : Fin d := ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩
    have hi : (1 : ℝ) = 0 := congrFun he i
    exact one_ne_zero hi
  have hne : ∃ x, N.act x ≠ 0 := by
    by_contra hne
    have hzero (x : ℝ) : N.act x = 0 := by
      by_contra hx
      exact hne ⟨x, hx⟩
    obtain ⟨A, hA, h⟩ := ((hs.1 ξ hξ).1 .post (Fin.last k)).2
    obtain ⟨z, hz⟩ := h.exists
    obtain ⟨n, hn⟩ := hz.exists
    have hA' : A ≤ 0 := by
      simpa [widthScale, vector, Weights.x, hzero, Soundness.rms] using hn
    exact (not_le_of_gt hA) hA'
  have hi := (initial_iff N hφ hne).1 hs.1
  by_contra h
  have hb : N.param.initCost (Fin.last _) = 1 / 2 := le_antisymm (le_of_not_gt h) hi.2
  let u : Routine d :=
    { η := 0
      sample := fun _ => ξ
      loss := fun _ => id
      diff := fun _ => differentiable_id
      continuousGrad := fun _ => by simpa using continuous_const }
  obtain ⟨bound, hbound⟩ := (hs.2 u 0 ξ).2
  obtain ⟨z, hz, hbounded⟩ := ((boundary_unbounded N hφ hi hne hb ξ hξ).and hbound).exists
  obtain ⟨B, hB⟩ := exists_nat_gt (bound (initialHistory N z))
  apply hz B
  filter_upwards [hbounded] with n hn
  change |initialLogit N ξ n (z n)| ≤ bound (initialHistory N z) at hn
  exact not_lt_of_ge (hn.trans hB.le)

/-- TP4 Thm 3.3 with literal product-space almost-sure stability [MP:56–75, 606–611, 1121–1134]. -/
theorem stability_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔ p.Pseudostable ∧ 1/2 < p.initCost (Fin.last _) := by
  by_cases hi : p.InitStable
  · by_cases hr : 0 ≤ p.r
    · by_cases hb : 1 ≤ p.stepCost (Fin.last _) ∧ 1 ≤ p.initCost (Fin.last _) + p.r
      · have hp : p.Pseudostable := ⟨hi, hr, hb⟩
        filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
        exact ⟨fun hs => ⟨hp, strict_readout_of_stable _ hφ hs⟩,
          fun h => stable_of_conditions _ hφ ha.1 hp h.2⟩
      · have bad : p.stepCost (Fin.last _) < 1 ∨ p.initCost (Fin.last _) + p.r < 1 := by
          by_cases h : 1 ≤ p.stepCost (Fin.last _)
          · exact Or.inr (lt_of_not_ge (fun h' => hb ⟨h, h'⟩))
          · exact Or.inl (lt_of_not_ge h)
        filter_upwards [bad_output_unstable p d hi hr bad] with φ hn
        exact ⟨fun hs => (hn hs).elim, fun h => (hb h.1.2.2).elim⟩
    · filter_upwards [negative_r_unstable p d hi (lt_of_not_ge hr)] with φ hn
      exact ⟨fun hs => (hn hs).elim, fun h => (hr h.1.2.1).elim⟩
  · filter_upwards [smooth_paper, activation_witnesses] with φ hφ ha
    exact ⟨fun hs => (hi ((initial_iff _ hφ ha.1).1 hs.1)).elim, fun h => (hi h.1.1).elim⟩

/-- In the quotient coordinates only the critical readout face is removed [MP:56–75]. -/
theorem stability_poly (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) ↔
      ((∀ i : Layer k, p.initCost i.castSucc = (1 - AbcParam.firstIndicator i) / 2) ∧
        coords p ∈ poly (k + 1)) ∧ 1 / 2 < (coords p).1 := by
  filter_upwards [stability_iff p d] with φ h
  simpa only [pseudostable_iff_poly, coords] using h

end TensorEngine.TP4Class.Analytic
