import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.MeasurableSpace.Instances
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Learning
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Passes

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

open private MuSample RowField RowExpr RowExpr.congr RowExpr.sum RowExpr.mul RowExpr.input
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation RowExpr.swap RowExpr.column
  RowExpr.mean RowExpr.sub RowExpr.probe MuSample.mk MuSample.n MuSample.pos MuSample.c MuSample.z
  matrixEdge compile_row_exprs MuEdge MuEdge.layer MuEdge.atRow MuEdge.input MuEdge.middle
  MuEdge.output
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private FieldIndex fieldSlot fieldCov fieldGaussian fieldGaussian_pair bp_field_law
  pass_marginals from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private MuState MuState.input MuState.action MuPast mu_initial_state mu_history_state
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private normal_of_rows from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private edgeAverage tangent_isFiniteMeasure from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private updatePrefix layerLogit layerLogit_deriv segmentWeights baseSamples edgeAverage
  edgeAverage_mono from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private layerSum_eq_on from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

open private primitive_rows_succ RowLine RowLine.ofProgram RowLine.next RowLine.regValue
  vectorValue snocRow from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

/-- Only saturated output-gain inequalities contribute to the frozen tangent sum [eq:delflimit]. -/
theorem active_operator_update (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • E.activeOperator p t (fun u => S.error u.val (E.f p S u.val z))‖) := by
  let χ {n : ℕ} (z : Draw H d n) (u : Fin (t+1)) := S.error u.val (E.f p S u.val z)
  obtain ⟨ε, hε, hcube⟩ := E.frozen_contraction_cube p S t
  obtain ⟨henv, htransport⟩ := E.finite_tangent_transport p hi hg hb hr S t
  have hrate : Tendsto (fun n : ℕ => (n : ℝ) ^ (-ε)) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hε).comp tendsto_natCast_atTop_atTop
  unfold Vanishes at htransport ⊢
  filter_upwards [henv ε hε, hcube, htransport] with z hχ hC hT
  let K (n : ℕ) := E.activeOperator p t (χ (z n))
  let C (n : ℕ) := E.empiricalActiveOperator p S t (χ (z n)) (z n)
  have hnorm : Tendsto (fun n => ‖K n - C n‖) atTop (𝓝 0) := by
    apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hrate
    · exact Filter.Eventually.of_forall fun n => norm_nonneg _
    · filter_upwards [hχ, hC] with n hn h
      exact h _ hn
  have hD : Tendsto (fun n => K n - C n) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hnorm
  have hF : Tendsto (fun n => E.f p S (t+1) (z n) - E.f p S t (z n) + S.η • C n)
      atTop (𝓝 0) := tendsto_zero_iff_norm_tendsto_zero.mpr hT
  apply tendsto_zero_iff_norm_tendsto_zero.mp
  have hsum := hF.add (hD.const_smul S.η)
  simp only [smul_zero, add_zero] at hsum
  refine hsum.congr fun n => ?_
  change _ + S.η • C n + S.η • (K n - C n) = _ + S.η • K n
  rw [smul_sub]
  abel

/-- Frozen active tangent contributions give an operator of the error history [eqn:memoryfulkernelupdate]. -/
theorem positive_operator (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) : E.OperatorRegime p := by
  refine ⟨E.activeOperator p, ?_, E.active_operator_update p hi hg hb hr⟩
  constructor
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]
  · intro q hq t χ
    funext a
    simp [activeOperator, NT.operator, NT.response, NT.timeIndex, hq]

/-- Squared ReLU after an inactive second matrix gives power four with just one active matrix. -/
theorem inactive_layer_power :
    let q : AbcdParam 2 := ⟨![0, 0, 1], ![0, 1/2, 0], ![0, 2, 1], 1⟩
    q.radius 0 = 0 ∧ q.radius 1 = 1 ∧ q.radius 2 = 1 ∧ q.outInit = 1 ∧
      featurePower (H := 1) q 2 = 4 := by
  norm_num [featurePower, AbcdParam.radius, AbcdParam.outInit, Fin.sum_univ_succ,
    Fin.last, Fin.castSucc, Fin.succ]

/-- The masked downhill readout response includes the optimizer used by the execution. -/
private def readoutResponse (x : ℝ) : ℝ := -E.Q (Fin.last (H+1)) 0 (fun _ => -x)

/-- On a masked example the output step splits exactly into two empirical pairings. -/
private theorem probe_output_split (hg : p.InitFaithful) (ho : p.outInit = 1) (a : Fin B)
    (η : ℝ) {n : ℕ} (hn : 0 < n) (z : Draw H d n) :
    E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a =
      E.probeLayerPair p a (Fin.last H) true id η n z +
        (η * (n : ℝ) ^ (-p.radius (Fin.last (H+1)))) *
          E.probeLayerPair p a (Fin.last H) false E.readoutResponse η n z := by
  let o := Fin.last (H+1)
  let S := singleProbe a η
  let W := initial p z
  let W' := E.weights p S 1 z
  let x (i : Fin n) := E.feature true (Fin.last H) W i a
  let y (i : Fin n) := E.feature true (Fin.last H) W' i a
  let D (i : Fin n) := z.1 i (Fin.last d)
  let A := η * (n : ℝ) ^ (-p.radius o)
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hw (i : Fin n) : W (.output i) = (n : ℝ)⁻¹ * D i := by
    change (n : ℝ) ^ (-p.outInit) * D i = _
    rw [ho, Real.rpow_neg_one]
  have hQ (i : Fin n) :
      rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) =
        E.Q o 0 (fun _ => -x i) := by
    change E.Q o 0 _ = E.Q o 0 _
    congr 1
    funext u
    simp [optimizerInput, Edge.layer, hg.2, routine, S, singleProbe, ite_mul, jacobian, x, feature]
  have hexp : -(p.a o + p.c o) = -p.radius o + (-1) := by
    have hne : o.val ≠ 0 := Nat.succ_ne_zero H
    rw [AbcdParam.radius, if_neg hne]
    ring
  have hw' (i : Fin n) :
      W' (.output i) = (n : ℝ)⁻¹ * D i + A * (n : ℝ)⁻¹ * E.readoutResponse (x i) := by
    change (1-0) * W (.output i) -
      η * (n : ℝ) ^ (-(p.a o + p.c o)) *
        rawUpdate p E.φ E.data (E.routine S) 0 (fun _ => W) (.output i) / 1 = _
    rw [hw, hQ, hexp, Real.rpow_add hn', Real.rpow_neg_one]
    dsimp only [A, readoutResponse, o]
    ring
  have hf₁ : E.f p S 1 z a = ∑ i, W' (.output i) * y i := by
    simp only [f, logits, Ops.linear_apply, mul_one, y, feature, if_true, W'] <;> rfl
  have hf₀ : E.f p S 0 z a = ∑ i, W (.output i) * x i := by
    simp only [f, logits, Ops.linear_apply, mul_one, x, feature, if_true, W,
      weights, trained, history] <;> rfl
  rw [hf₁, hf₀]
  simp only [probeLayerPair, if_pos rfl, Bool.false_eq_true, if_false, if_true]
  change (∑ i, W' (.output i) * y i) - (∑ i, W (.output i) * x i) =
    (∑ i, D i * (y i - x i)) / n + A * ((∑ i, E.readoutResponse (x i) * y i) / n)
  rw [← Finset.sum_sub_distrib, Finset.sum_div, Finset.sum_div, Finset.mul_sum,
    ← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro i _
  rw [hw', hw, div_eq_mul_inv, div_eq_mul_inv]
  ring

/-- A finite hidden prefix attains its minimum radius. -/
private theorem exists_zero_hidden_radius (hr : p.r = 0) :
    ∃ j : Fin (H+1), p.radius j.castSucc = 0 := by
  obtain ⟨j, _, hj⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
    (fun i : Fin (H+1) => p.radius i.castSucc)
  exact ⟨j, hj.symm.trans hr⟩

/-- The one-step logit has a positive large-rate coefficient on a masked nonzero example. -/
theorem one_step_output_power (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (δ : ℝ) (hδ : ReluAsymptote E.φ δ)
    (a : Fin B) (ha : ∃ i, E.data a i ≠ 0) :
    ∃ F : ℝ → ℝ, ∃ c : ℝ, 0 < c ∧
      (∀ η : ℝ, 0 < η → Vanishes (fun n z =>
        E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η)) ∧
      Tendsto (fun η => F η / η ^ (featurePower p δ +
        (if p.radius (Fin.last (H+1)) = 0 then 1 else 0))) atTop (𝓝 c) := by
  let o := Fin.last (H+1)
  let l := Fin.last H
  have ho : p.outInit = 1 := by
    rcases hn with hout | hout
    · have hne : o.val ≠ 0 := Nat.succ_ne_zero H
      change p.radius o = 0 at hout
      rw [AbcdParam.radius, if_neg hne] at hout
      have hlo : 1 ≤ p.outInit := by simpa only [hr, add_zero] using hb.2.1
      change p.a o + p.b o = 1
      change 1 ≤ p.a o + p.b o at hlo
      have hbc : p.b o ≤ p.c o := hb.2.2
      linarith only [hlo, hout, hbc]
    · simpa only [hr, add_zero] using hout
  obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hr
  obtain ⟨R, _, hpairs, _⟩ := E.probe_row_transition p hi hg hb a ha δ hδ l
    ⟨j, Fin.le_last j, hj⟩ (fun k _ => E.probe_overlap_prefix p hi hg hb a ha δ hδ k)
  have hpow : probePower p δ l = featurePower p δ := by
    simp only [l, probePower, featurePower, Fin.le_last, true_and, Fin.val_last]
  have hq : Blocks.PLx (fun u : Rows 1 => E.readoutResponse (u 0)) := by
    have hneg : Blocks.PLx (fun u : Rows 1 => -u 0) := by
      simpa only [neg_one_mul] using (Blocks.PLx.coord (0 : Fin 1)).const_mul (-1)
    have h := Blocks.PLx.comp_pl (s := fun (_ : Fin 1) (u : Rows 1) => -u 0)
      (E.optimizer.regular o 0) (fun _ => hneg)
    simpa only [readoutResponse, neg_one_mul, o] using h.const_mul (-1)
  have hqpos {x : ℝ} (hx : 0 < x) : 0 < E.readoutResponse x :=
    neg_pos.mpr (sign_eq_neg_one_iff.mp ((E.optimizer.first o (-x)).trans (sign_neg (neg_lt_zero.mpr hx))))
  have hqzero : E.readoutResponse 0 = 0 := by
    have h := E.optimizer.first o 0
    rw [sign_zero, sign_eq_zero_iff] at h
    change -E.Q o 0 (fun _ => -(0 : ℝ)) = 0
    rw [neg_zero, h, neg_zero]
  have hcont : Continuous E.readoutResponse := by
    obtain ⟨_, _, hqcont⟩ := hq
    exact hqcont.continuous.comp (show Continuous (fun x : ℝ => fun _ : Fin 1 => x) by fun_prop)
  obtain ⟨hU, U, hUw, hUr⟩ := hpairs true id (Blocks.PLx.coord 0)
  obtain ⟨hV, V, hVw, hVr⟩ := hpairs false E.readoutResponse hq
  have hcu := E.probe_pair_pos R δ hδ true id continuous_id (fun _ h => h) (fun _ h => h) hU
  have hcv := E.probe_pair_pos R δ hδ false E.readoutResponse hcont
    (fun x hx => by
      rcases hx.eq_or_lt with rfl | h
      · exact hqzero.ge
      · exact (hqpos h).le) (fun _ hx => hqpos hx) hV
  rw [hpow] at hUr hVr
  let F (η : ℝ) := U η + (if p.radius o = 0 then η else 0) * V η
  have hwidth (η : ℝ) (hη : 0 < η) : Vanishes (fun _ z =>
      E.f p (singleProbe a η) 1 z a - E.f p (singleProbe a η) 0 z a - F η) := by
    have hgN : Tendsto (fun n : ℕ => η * (n : ℝ) ^ (-p.radius o)) atTop
        (𝓝 (if p.radius o = 0 then η else 0)) := by
      by_cases hz : p.radius o = 0
      · simp only [hz, if_true, neg_zero, Real.rpow_zero, mul_one]
        exact tendsto_const_nhds
      · have hpos := lt_of_le_of_ne (hb.1 o) (Ne.symm hz)
        have h := ((tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop).const_mul η
        rw [mul_zero] at h
        rw [if_neg hz]
        exact h
    filter_upwards [tends_of_vanishes_sub (hUw η hη), tends_of_vanishes_sub (hVw η hη)]
      with z hu hv
    have hsum := hu.add (hgN.mul hv)
    have hlim : Tendsto (fun n => E.f p (singleProbe a η) 1 (z n) a -
          E.f p (singleProbe a η) 0 (z n) a) atTop (𝓝 (F η)) := by
      refine hsum.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn'
      exact (E.probe_output_split p hg ho a η hn' (z n)).symm
    simpa only [sub_self] using hlim.sub_const (F η)
  by_cases hz : p.radius (Fin.last (H+1)) = 0
  · refine ⟨F, _, hcv, hwidth, ?_⟩
    have hinv : Tendsto (fun η : ℝ => η⁻¹) atTop (𝓝 0) := tendsto_inv_atTop_zero
    have hlim := (hUr.mul hinv).add hVr
    simp only [mul_zero, zero_add] at hlim
    refine hlim.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    simp only [F, o, if_pos hz, Real.rpow_add_one hη.ne']
    field_simp [hη.ne', (Real.rpow_pos_of_pos hη (featurePower p δ)).ne'] <;> ring
  · refine ⟨F, _, hcu, hwidth, ?_⟩
    simpa only [F, o, if_neg hz, zero_mul, add_zero] using hUr

/-- The product law has a nonempty almost-sure event for any path-independent claim it supports. -/
private theorem of_ae_widthLaw {q : Prop} (hq : ∀ᵐ _ ∂widthLaw H d, q) : q := by
  letI : IsProbabilityMeasure (widthLaw H d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨_, h⟩ := hq.exists
  exact h

/-- Comparing rates η and 2η identifies the power of a linear response. -/
private theorem linear_large_rate_power {F : ℝ → ℝ} {s c k : ℝ} (hc : 0 < c)
    (hlinear : ∀ η : ℝ, 0 < η → F η = η * k)
    (hlim : Tendsto (fun η => F η / η ^ s) atTop (𝓝 c)) : s = 1 := by
  have htwo : (0 : ℝ) < 2 := by norm_num
  have hscale : Tendsto (fun η : ℝ => 2 * η) atTop atTop :=
    Tendsto.const_mul_atTop htwo tendsto_id
  have hscaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop (𝓝 c) :=
    hlim.comp hscale
  have hrescaled : Tendsto (fun η : ℝ => F (2 * η) / (2 * η) ^ s) atTop
      (𝓝 (((2 : ℝ) / 2 ^ s) * c)) := by
    refine (hlim.const_mul ((2 : ℝ) / 2 ^ s)).congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with η hη
    change (2 : ℝ) / 2 ^ s * (F η / η ^ s) = F (2 * η) / (2 * η) ^ s
    rw [hlinear η hη, hlinear (2 * η) (mul_pos htwo hη),
      Real.mul_rpow htwo.le hη.le, div_mul_div_comm, mul_assoc]
  have heq : (2 : ℝ) / 2 ^ s * c = c := tendsto_nhds_unique hrescaled hscaled
  have hratio : (2 : ℝ) / 2 ^ s = 1 :=
    mul_right_cancel₀ hc.ne' (heq.trans (one_mul c).symm)
  have hpower : (2 : ℝ) = 2 ^ s := by
    simpa only [one_mul] using (div_eq_iff (Real.rpow_pos_of_pos htwo s).ne').mp hratio
  exact (Real.strictMono_rpow_of_base_gt_one (by norm_num : (1 : ℝ) < 2)).injective
    (by simpa only [Real.rpow_one] using hpower.symm)

/-- Large-step growth with exponent different from one excludes the operator [TP4b:3236–3258]. -/
theorem nonresonant_exclusion (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (hr : p.r = 0) (h : ¬ E.Resonant p) : ¬ E.OperatorRegime p := by
  rintro ⟨K, _, hK⟩
  obtain ⟨δ, hδ⟩ := E.activation.asymptote
  obtain ⟨a, j, hj⟩ := E.nonzero
  obtain ⟨F, c, hc, hF, hlim⟩ :=
    E.one_step_output_power p hi hg hb hn hr δ hδ a ⟨j, hj⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then -1 else 0
  let k : ℝ := -(K 0 χ a)
  have hlinear (η : ℝ) (hη : 0 < η) : F η = η * k := by
    have hFη := hF η hη
    have hKη : Vanishes (fun _ z =>
        ‖E.f p (singleProbe a η) 1 z - E.f p (singleProbe a η) 0 z + η • K 0 χ‖) :=
      hK (singleProbe a η) 0
    unfold Vanishes at hFη hKη
    apply of_ae_widthLaw (H := H) (d := d)
    filter_upwards [hFη, hKη] with z hzF hzK
    let D : ℕ → ℝ := fun n =>
      E.f p (singleProbe a η) 1 (z n) a - E.f p (singleProbe a η) 0 (z n) a
    have hv : Tendsto (fun n =>
        E.f p (singleProbe a η) 1 (z n) - E.f p (singleProbe a η) 0 (z n) + η • K 0 χ)
        atTop (𝓝 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr hzK
    have hcoord : Tendsto (fun n => D n + η * K 0 χ a) atTop (𝓝 0) :=
      ((continuous_apply a).tendsto (0 : Rows B)).comp hv
    have hsum : Tendsto (fun n => (D n - F η) + (F η + η * K 0 χ a)) atTop
        (𝓝 (0 + (F η + η * K 0 χ a))) :=
      hzF.add tendsto_const_nhds
    rw [zero_add] at hsum
    have hshift : Tendsto (fun n => D n + η * K 0 χ a) atTop
        (𝓝 (F η + η * K 0 χ a)) :=
      hsum.congr fun n => by ring
    have hzero := tendsto_nhds_unique hshift hcoord
    calc
      F η = (F η + η * K 0 χ a) - η * K 0 χ a := by ring
      _ = η * k := by simp only [hzero, zero_sub, k, mul_neg]
  have hs := linear_large_rate_power hc hlinear hlim
  by_cases hout : p.radius (Fin.last (H+1)) = 0
  · obtain ⟨i, hi₀⟩ := exists_zero_hidden_radius p hr
    let v : Fin (H+1) → ℝ := fun m =>
      if p.radius m.castSucc = 0 then δ ^ (H + 1 - m.val) else 0
    have hv (m : Fin (H+1)) : 0 ≤ v m := by
      dsimp [v]
      split
      · exact pow_nonneg hδ.1.le _
      · exact le_rfl
    have hvi : 0 < v i := by
      simpa only [v, if_pos hi₀] using pow_pos hδ.1 (H + 1 - i.val)
    have hle : v i ≤ ∑ m, v m :=
      Finset.single_le_sum (fun m _ => hv m) (Finset.mem_univ i)
    have hpos : 0 < featurePower p δ := hvi.trans_le hle
    have hsum : featurePower p δ + 1 = 1 := by simpa only [if_pos hout] using hs
    linarith
  · exact h ⟨hout, δ, hδ, by simpa only [if_neg hout, add_zero] using hs⟩

/-- At unit readout exponent the executed history is μP with width-dependent gains. -/
private theorem history_eq_mu_gains (hi : p.InitStable) (hg : p.InitFaithful)
    (ho : p.outInit = 1) (S : Schedule B) {n : ℕ} (hn : 0 < n) (z : Draw H d n) (t : ℕ) :
    history p E.φ E.data (E.routine S) 0 (plain H d) z t =
      history (AbcdParam.mup (H+1)) E.φ E.data (E.routine S) 0
        (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t := by
  let m := AbcdParam.mup (H+1)
  obtain ⟨hm, hmQ, hmHidden, hmLast, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
  change m.InitStable at hm
  change m.InitFaithful at hmQ
  change (∀ l : Fin (H+1), m.radius l.castSucc = 0) at hmHidden
  change m.radius (Fin.last (H+1)) = 0 at hmLast
  have hmOut' : m.outInit = 1 := by
    simp only [sub_zero] at hmOut
    exact hmOut
  have hinit (l : Layer H) : p.a l + p.b l = m.a l + m.b l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · exact (hi.1 j).trans (hm.1 j).symm
    · exact ho.trans hmOut'.symm
  have hgrad (l : Layer H) : p.d l - p.a l = m.d l - m.a l := by
    rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
    · rw [hg.1 j, hmQ.1 j, ho, hmOut']
      ring
    · simp only [hg.2, hmQ.2, sub_self]
  have hstep (l : Layer H) : (n : ℝ) ^ (-(m.a l + m.c l)) * (n : ℝ) ^ (-p.radius l) =
      (n : ℝ) ^ (-(p.a l + p.c l)) := by
    have hrad : m.radius l = 0 := by
      rcases Fin.eq_castSucc_or_eq_last l with ⟨j, rfl⟩ | rfl
      · exact hmHidden j
      · exact hmLast
    have hexp : -(m.a l + m.c l) + -p.radius l = -(p.a l + p.c l) := by
      unfold AbcdParam.radius at hrad ⊢
      linarith
    have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
    rw [← Real.rpow_add hn', hexp]
  have hraw (s : ℕ) (past : Fin (s+1) → Weights H d n) (e : Edge H d n) :
      rawUpdate p E.φ E.data (E.routine S) s past e =
        rawUpdate m E.φ E.data (E.routine S) s past e := by
    simp only [rawUpdate, optimizerInput, hgrad e.layer]
  change history p E.φ E.data (E.routine S) 0 (plain H d) z t =
    history m E.φ E.data (E.routine S) 0 (fun _ _ _ _ l => ((n : ℝ) ^ (-p.radius l))⁻¹) z t
  induction t with
  | zero =>
    funext s e
    simp only [history, initial, hinit e.layer]
  | succ t ih =>
    simp only [history, ih, hraw, plain, sub_zero, one_mul, div_one, div_inv_eq_mul]
    congr 1
    funext e
    rw [← hstep e.layer]
    ring

/-- Strict slack in both readout powers absorbs the two row factors in each summand. -/
private theorem inactive_logit_decay (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (ho : ¬ p.ActiveOutput) (S : Schedule B) (t : ℕ) :
    Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
  let o := p.radius (Fin.last (H+1))
  have hor : 0 < o := lt_of_le_of_ne (hb.1 _) (fun h => ho (Or.inl h.symm))
  have htr : 1 < p.outInit + p.r :=
    lt_of_le_of_ne hb.2.1 (fun h => ho (Or.inr h.symm))
  let ε := min o (p.outInit + p.r - 1) / 4
  have hε : 0 < ε := div_pos (lt_min hor (sub_pos.mpr htr)) (by norm_num)
  have h₁ : 2*ε-o < 0 := by
    dsimp [ε]
    linarith [min_le_left o (p.outInit+p.r-1)]
  have h₂ : 1+2*ε-p.outInit-p.r < 0 := by
    dsimp [ε]
    linarith [min_le_right o (p.outInit+p.r-1)]
  have hr : 0 ≤ p.r := (Finset.le_inf'_iff _ _).2 fun j _ => hb.1 j.castSucc
  have hl (j : Fin (H+1)) : p.r ≤ p.radius j.castSucc :=
    Finset.inf'_le _ (Finset.mem_univ j)
  filter_upwards [E.normalized_row_envelope p hi hg hb S t (Fin.last H) true hr
    (fun j _ => hl j) hε] with z hz
  apply squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) _
    (by simpa only [zero_add] using
      (AdamSdeLimit.tendsto_nat_rpow_zero h₁).add (AdamSdeLimit.tendsto_nat_rpow_zero h₂))
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hnpos
  apply (pi_norm_le_iff_of_nonneg (by positivity)).2
  intro a
  let W := E.weights p S t (z n)
  let V := initial p (z n)
  let x := fun i => E.feature true (Fin.last H) W i a
  let y := fun i => E.feature true (Fin.last H) V i a
  have hterm (i : Fin n) :
      |W (.output i) * x i - V (.output i) * y i| ≤
        (n : ℝ)^(ε-1-o) * (n : ℝ)^ε + (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r) := by
    rw [show W (.output i) * x i - V (.output i) * y i =
      (W (.output i)-V (.output i)) * x i + V (.output i) * (x i-y i) by ring]
    refine (abs_add_le _ _).trans ?_
    simp only [abs_mul]
    exact add_le_add
      (mul_le_mul (hn i).2.2 ((hn i).1 a).1 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
      (mul_le_mul (hn i).2.1 ((hn i).1 a).2.2 (abs_nonneg _) (Real.rpow_nonneg hn'.le _))
  rw [Real.norm_eq_abs]
  change |logits E.φ E.data W a - logits E.φ E.data V a| ≤ _
  simp only [logits, Ops.linear_apply, mul_one, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum (fun i _ => hterm i)).trans ?_)
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  apply le_of_eq
  calc
    _ = (n : ℝ)^(1 : ℝ) * ((n : ℝ)^(ε-1-o) * (n : ℝ)^ε +
        (n : ℝ)^(ε-p.outInit) * (n : ℝ)^(ε-p.r)) := by rw [Real.rpow_one]
    _ = _ := by
      rw [mul_add, ← Real.rpow_add hn', ← Real.rpow_add hn',
        ← Real.rpow_add hn', ← Real.rpow_add hn']
      congr 1 <;> congr 1 <;> ring

/-- At a nonzero example a test dominating the Jacobian square has positive tangent integral. -/
private theorem tangent_test_pos (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) (l : Layer H)
    (F : NT.SiteValues 0 B → ℝ) (hF : NT.SitePL F) (hdom : ∀ v, v (0,a)^2 ≤ F v) :
    0 < ∫ v, F v ∂NT.tangent H 0 E.φ E.data 1 l := by
  classical
  let q := AbcdParam.ntp (H+1)
  obtain ⟨hi, hg, hh, ho, _⟩ := uniform_self (H := H) (1/2) (by norm_num) (by norm_num)
  change q.InitStable at hi
  change q.InitFaithful at hg
  change ∀ j : Fin (H+1), q.radius j.castSucc = 1/2 at hh
  change q.radius (Fin.last (H+1)) = 0 at ho
  have hr : 1/2 ≤ q.r := (Finset.le_inf'_iff _ _).2 fun j _ => (hh j).ge
  have hb : q.TrainBounds := by
    refine ⟨?_, by linarith [hi.2], ?_⟩
    · intro j
      rcases Fin.eq_castSucc_or_eq_last j with ⟨k, rfl⟩ | rfl
      · rw [hh k]
        norm_num
      · exact ho.ge
    · norm_num [q, AbcdParam.ntp, AbcdParam.uniform, Fin.last]
  obtain ⟨ε, hε, hlow⟩ := E.attainable_optimizer_inputs q hi hg hb 0 a ha
  let S := singleProbe a (ε/2)
  obtain ⟨c, hc, hL⟩ := hlow _ (half_pos hε) (half_lt_self hε) 0 le_rfl l
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A,hA⟩ := NT.jacobian_readout E.φ E.data (E.routine S) hs 1 l F hF
  rw [← NT.jacobian_readout_ket E.φ E.data (E.routine S) hs 1 l F hF A hA]
  have hZ (n : ℕ) : MeasurePreserving (fun z : (m : ℕ) → Draw H d m => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun m => primitiveLaw H (d+1) m) n
  obtain ⟨z, hz, hlim⟩ := (hL.and (A.ae _ hZ)).exists
  apply hc.trans_le (ge_of_tendsto hlim ?_)
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  let J := NT.baseTangent (T := 0) E.φ E.data 1 (z n)
  have hgrad (e : Edge H d n) :
      optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n)) e = -J e (0,a) := by
    simp [J, S, singleProbe, routine, optimizerInput, NT.baseTangent, q, ite_mul]
  change c ≤ layerMeanSq (optimizerInput q E.φ E.data (E.routine S) 0 (initial q (z n))) l at hn
  simp only [layerMeanSq, hgrad, neg_sq] at hn
  let N := layerSum (d := d) (n := n) (fun _ => 1) l
  let D := (n : ℝ) ^ (2 * NT.countExponent l)
  have hD : 0 < D := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
  have hcount : D ≤ N := by
    obtain ⟨j, _⟩ := ha
    have hdNat : 1 ≤ d := (Nat.zero_le j.val).trans_lt j.isLt
    have hd : (1 : ℝ) ≤ d := by exact_mod_cast hdNat
    have hhf : 2 * (1/2 : ℝ) = 1 := by norm_num
    by_cases h0 : l.val = 0
    · simpa [D, N, NT.countExponent, layerSum, h0, hhf, nsmul_eq_mul] using
        (le_mul_of_one_le_right (Nat.cast_nonneg n : (0 : ℝ) ≤ n) hd)
    · by_cases hmid : l.val ≤ H
      · have hne : l ≠ Fin.last (H+1) := by
          intro he
          rw [he] at hmid
          exact (Nat.not_succ_le_self H) hmid
        simp [D, N, NT.countExponent, layerSum, h0, hmid, hne, nsmul_eq_mul, Real.rpow_two, pow_two]
      · have he : l = Fin.last (H+1) := Fin.ext (by
          have := l.isLt
          change l.val = H+1
          omega)
        have hout : l.val = 0 ∨ l = Fin.last (H+1) := Or.inr he
        have hboundary : NT.countExponent l = 1/2 := if_pos hout
        simp [D, N, hboundary, layerSum, h0, hmid, hhf, nsmul_eq_mul]
  have hmono : layerSum (fun e => (J e (0,a))^2) l ≤ layerSum (fun e => F (J e)) l := by
    unfold layerSum
    split
    · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
    · split
      · exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hdom _
      · exact Finset.sum_le_sum fun j _ => hdom _
  rw [hA n hnpos]
  apply (le_div_iff₀ hD).2
  exact (mul_le_mul_of_nonneg_left hcount hc.le).trans
    (((le_div_iff₀ (hD.trans_le hcount)).1 hn).trans hmono)

/-- A nonzero limiting logit coordinate witnesses nontriviality on the product law. -/
private theorem nontrivial_of_coordinate (S : Schedule B) (a : Fin B) {v : ℝ} (hv : v ≠ 0)
    (h : Vanishes (fun _ z => E.f p S 1 z a - E.f p S 0 z a - v)) : E.Nontrivial p := by
  refine ⟨S, 1, ?_⟩
  intro hzero
  obtain ⟨z, hz, hd⟩ := ((tends_of_vanishes_sub h).and hzero).exists
  have hvec : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
    tendsto_zero_iff_norm_tendsto_zero.mpr hd
  exact hv (tendsto_nhds_unique hz (((continuous_apply a).tendsto (0 : Rows B)).comp hvec))

/-- A scalar optimizer applied to one masked column gives a PL diagonal test on the tangent field. -/
private theorem diagonal_site_pl (l : Layer H) (a : Fin B) (g : ℝ → ℝ)
    (hg : Blocks.PLx (fun w : Rows 1 => g (w 0))) :
    NT.SitePL (fun v : NT.SiteValues 0 B => v (0,a) * g (v (0,a))) := by
  classical
  let R : Routine H B := ⟨1, fun _ _ w => g (w 0), fun _ _ _ => 0⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  have hf := (NT.response_tests (T := 0) R l 0 hg χ).1 (0,a)
  simpa [NT.response, NT.timeIndex, R, χ, ite_mul] using hf

/-- Sign preservation gives a strictly positive diagonal contraction in each layer. -/
private theorem masked_operator_pos (l : Layer H) (a : Fin B) (ha : ∃ j, E.data a j ≠ 0) :
    0 < NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0
      (fun _ b => if b = a then 1 else 0) (0,a) l := by
  classical
  let μ := NT.tangent H 0 E.φ E.data 1 l
  let g := fun x : ℝ => E.Q l 0 (fun _ => x)
  have hg : Blocks.PLx (fun w : Rows 1 => g (w 0)) :=
    Blocks.PLx.comp_pl (E.optimizer.regular l 0) (fun _ => Blocks.PLx.coord (0 : Fin 1))
  have hpos (x : ℝ) (hx : x ≠ 0) : 0 < x * g x := by
    have hsg : SignType.sign (g x) = SignType.sign x := E.optimizer.first l x
    rcases lt_or_gt_of_ne hx with h | h
    · exact mul_pos_of_neg_of_neg h (sign_eq_neg_one_iff.mp (hsg.trans (sign_neg h)))
    · exact mul_pos h (sign_eq_one_iff.mp (hsg.trans (sign_pos h)))
  have hnon (x : ℝ) : 0 ≤ x * g x := by
    by_cases h : x = 0
    · simp [h]
    · exact (hpos x h).le
  let J := fun v : NT.SiteValues 0 B => v (0,a)
  have h₁ : 0 < ∫ v, J v * J v ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a id (Blocks.PLx.coord 0))
      (fun v => by simp [J, pow_two])
  have h₂ : 0 < ∫ v, J v * (J v + g (J v)) ∂μ :=
    E.tangent_test_pos a ha l _ (diagonal_site_pl l a (fun x => x + g x)
      ((Blocks.PLx.coord (0 : Fin 1)).add hg)) (fun v => by
        change J v ^ 2 ≤ J v * (J v + g (J v))
        nlinarith only [hnon (J v)])
  have hi₁ : Integrable (fun v => J v * J v) μ := Integrable.of_integral_ne_zero h₁.ne'
  have hi₂ : Integrable (fun v => J v * (J v + g (J v))) μ := Integrable.of_integral_ne_zero h₂.ne'
  have hi : Integrable (fun v => J v * g (J v)) μ := (hi₂.sub hi₁).congr (ae_of_all _ fun v => by
    change J v * (J v + g (J v)) - J v * J v = J v * g (J v)
    ring)
  have hmass := (integral_pos_iff_support_of_nonneg (fun v => mul_self_nonneg (J v)) hi₁).1 h₁
  have hresponse : 0 < ∫ v, J v * g (J v) ∂μ := by
    apply (integral_pos_iff_support_of_nonneg (fun v => hnon (J v)) hi).2
    apply hmass.trans_le (measure_mono ?_)
    intro v hv
    change J v * J v ≠ 0 at hv
    exact (hpos _ (left_ne_zero_of_mul hv)).ne'
  simpa [J, g, μ, NT.operator, NT.response, NT.timeIndex, ite_mul] using hresponse

/-- At positive radius an active layer makes the masked tangent sum strictly positive. -/
private theorem active_probe_nontrivial (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : 0 < p.r) (ha : p.ActiveOutput) : E.Nontrivial p := by
  classical
  obtain ⟨a, j, hj⟩ := E.nonzero
  let S : Schedule B := ⟨1, fun _ _ b => if b = a then 1 else 0, fun _ _ => Blocks.PLx.const _⟩
  let χ : Fin 1 → Rows B := fun _ b => if b = a then 1 else 0
  let active (l : Layer H) := (l = Fin.last (H+1) ∧ p.radius l = 0) ∨
    (l ≠ Fin.last (H+1) ∧ p.outInit + p.radius l = 1)
  let term (l : Layer H) := if active l then
    NT.operator (NT.tangent H 0 E.φ E.data 1) E.Q 0 χ (0,a) l else 0
  have hpos (l : Layer H) := E.masked_operator_pos l a ⟨j, hj⟩
  have hnon (l : Layer H) : 0 ≤ term l := by
    by_cases h : active l
    · simpa only [term, if_pos h] using (hpos l).le
    · simp only [term, if_neg h, le_refl]
  obtain ⟨l, hl⟩ : ∃ l, active l := by
    rcases ha with h | h
    · exact ⟨_, Or.inl ⟨rfl,h⟩⟩
    · obtain ⟨i, _, he⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty
        (fun i : Fin (H+1) => p.radius i.castSucc)
      change p.r = p.radius i.castSucc at he
      exact ⟨i.castSucc, Or.inr ⟨Fin.castSucc_ne_last i, he ▸ h⟩⟩
  have hK : 0 < E.activeOperator p 0 χ a := by
    change 0 < ∑ k, term k
    have ht : 0 < term l := by simpa only [term, if_pos hl] using hpos l
    exact ht.trans_le (Finset.single_le_sum (fun k _ => hnon k) (Finset.mem_univ l))
  apply E.nontrivial_of_coordinate p S a (neg_ne_zero.mpr hK.ne')
  have hlim := E.active_operator_update p hi hg hb hr S 0
  filter_upwards [hlim] with z hz
  have hv : Tendsto (fun n => E.f p S 1 (z n) - E.f p S 0 (z n) + E.activeOperator p 0 χ)
      atTop (𝓝 0) := by
    apply tendsto_zero_iff_norm_tendsto_zero.mpr
    simpa only [S, Nat.zero_add, one_smul, χ] using hz
  have hva : Tendsto (fun n => E.f p S 1 (z n) a - E.f p S 0 (z n) a + E.activeOperator p 0 χ a)
      atTop (𝓝 0) := ((continuous_apply a).tendsto (0 : Rows B)).comp hv
  simpa only [sub_neg_eq_add] using hva

/-- The readout and transported feature terms are the two possible active terms [thm:nontrivial]. -/
theorem nontrivial_iff (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    E.Nontrivial p ↔ p.ActiveOutput := by
  constructor
  · rintro ⟨S, t, h⟩
    by_contra ho
    exact h (E.inactive_logit_decay p hi hg hb ho S t)
  · intro ha
    rcases p.exponent_dichotomy hb with hr | hr
    · obtain ⟨δ, hδ⟩ := E.activation.asymptote
      obtain ⟨a, j, hj⟩ := E.nonzero
      obtain ⟨F, c, hc, hF, hlim⟩ := E.one_step_output_power p hi hg hb ha hr δ hδ a ⟨j, hj⟩
      obtain ⟨η, hη, hratio⟩ := ((eventually_gt_atTop (0 : ℝ)).and
        (hlim.eventually (Ioi_mem_nhds hc))).exists
      have hne : F η ≠ 0 := by
        intro h
        simp [h] at hratio
      exact E.nontrivial_of_coordinate p (singleProbe a η) a hne (hF η hη)
    · exact E.active_probe_nontrivial p hi hg hb hr ha

/-- The feature-learning branch has deterministic logits on every fixed horizon [item:FLDeterministic]. -/
theorem feature_output_limit (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hr : p.r = 0) (S : Schedule B) : ∃ y : ℕ → Rows B, y 0 = 0 ∧
      ∀ᵐ z ∂widthLaw H d, ∀ t, Tendsto (fun n => E.f p S t (z n)) atTop (𝓝 (y t)) := by
  have hs : Smooth E.φ (E.routine S) :=
    ⟨E.activation.diff, E.activation.derivative, S.regular, E.optimizer.regular⟩
  obtain ⟨A, hA⟩ := Clip.frozen_readouts E.φ E.data (E.routine S) hs 1
  have hZ (n : ℕ) : MeasurePreserving (fun z : (n : ℕ) → Draw H d n => z n)
      (widthLaw H d) (primitiveLaw H (d+1) n) :=
    measurePreserving_eval_infinitePi (fun n => primitiveLaw H (d+1) n) n
  have hout : 1 ≤ p.outInit := by linarith [hb.2.1]
  rcases eq_or_lt_of_le hout with ho | ho
  · let γ (n : ℕ) : Clip.Gains H := fun _ l => (n : ℝ) ^ (-p.radius l)
    let γ₀ : Clip.Gains H := fun _ l => if p.radius l = 0 then 1 else 0
    have hγ (s : ℕ) : Tendsto (fun n => γ n s) atTop (𝓝 (γ₀ s)) := by
      apply tendsto_pi_nhds.2
      intro l
      change Tendsto (fun n : ℕ => (n : ℝ) ^ (-p.radius l)) atTop
        (𝓝 (if p.radius l = 0 then (1 : ℝ) else 0))
      by_cases hz : p.radius l = 0
      · rw [if_pos hz, hz, neg_zero]
        simpa only [Real.rpow_zero] using
          (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
      · have hp : 0 < p.radius l := lt_of_le_of_ne (hb.1 l) (Ne.symm hz)
        rw [if_neg hz]
        exact (tendsto_rpow_neg_atTop hp).comp tendsto_natCast_atTop_atTop
    let y : ℕ → Rows B := fun t a => (A γ₀ t (.logit a)).ket
    refine ⟨y, funext (E.mu_initial_ket_zero S hs A hA γ₀), ?_⟩
    have hcoord (t : ℕ) (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S t (z n) a) atTop (𝓝 (y t a)) := by
      have hread := Clip.adapted_readout E.φ E.data (E.routine S) hs 1 A hA t (.logit a)
        (fun n (z : (m : ℕ) → Draw H d m) => z n) hZ (fun n _ => γ n) γ₀
        (ae_of_all _ fun _ s _ => hγ s)
      filter_upwards [hread] with z hz
      refine hz.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hw := E.history_eq_mu_gains p hi hg ho.symm S hn (z n) t
      simp only [Clip.frozenStatistic, f, weights, trained, sub_self, γ, hw]
    have hall := ae_all_iff.2 (fun t => ae_all_iff.2 (hcoord t))
    exact hall.mono fun _ hz t => tendsto_pi_nhds.2 (hz t)
  · have hinactive : ¬ p.ActiveOutput := by
      rintro (h | h)
      · have hlast := hb.2.2
        change p.a (Fin.last (H+1)) + p.b (Fin.last (H+1)) > 1 at ho
        have hne : (Fin.last (H+1)).val ≠ 0 := by
          change H + 1 ≠ 0
          omega
        rw [AbcdParam.radius, if_neg hne] at h
        linarith
      · linarith
    have hinc (t : ℕ) : Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖) := by
      by_contra h
      exact hinactive ((E.nontrivial_iff p hi hg hb).mp ⟨S, t, h⟩)
    let m := AbcdParam.mup (H+1)
    obtain ⟨hm, _, _, _, hmOut⟩ := uniform_self (H := H) 0 (by norm_num) (by norm_num)
    have hexp : m.outInit - p.outInit = -(p.outInit - 1) := by
      change m.outInit = 1 - 0 at hmOut
      rw [hmOut]
      ring
    have hscale : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit)) atTop (𝓝 0) := by
      rw [hexp]
      exact (tendsto_rpow_neg_atTop (sub_pos.mpr ho)).comp tendsto_natCast_atTop_atTop
    have hcoord (a : Fin B) : ∀ᵐ z ∂widthLaw H d,
        Tendsto (fun n => E.f p S 0 (z n) a) atTop (𝓝 0) := by
      filter_upwards [(A 0 0 (.logit a)).ae (fun n z => z n) hZ] with z hz
      have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (m.outInit - p.outInit) *
          (A 0 0 (.logit a)).eval (z n)) atTop (𝓝 0) := by
        simpa only [zero_mul] using hscale.mul hz
      refine hp.congr' ?_
      filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
      have hμ : (A 0 0 (.logit a)).eval (z n) = logits E.φ E.data (initial m (z n)) a :=
        hA 0 0 (.logit a) n hn (z n)
      rw [hμ]
      exact (E.initial_logits_rescale p hi hm hn (z n) a).symm
    refine ⟨fun _ => 0, rfl, ?_⟩
    have hall : ∀ᵐ z ∂widthLaw H d, ∀ t,
        Tendsto (fun n => ‖E.f p S t (z n) - E.f p S 0 (z n)‖) atTop (𝓝 0) :=
      ae_all_iff.2 hinc
    filter_upwards [ae_all_iff.2 hcoord, hall] with z hz hzt
    intro t
    have hinit : Tendsto (fun n => E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_pi_nhds.2 hz
    have hdiff : Tendsto (fun n => E.f p S t (z n) - E.f p S 0 (z n)) atTop (𝓝 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr (hzt t)
    simpa only [sub_add_cancel, zero_add] using hdiff.add hinit

/-- An eventual positive lower bound survives passage to the limit. -/
private theorem not_learns_of_fixes {post kernel : Bool} {l : Fin (H+1)}
    (hfix : E.Fixes p post kernel l) : ¬ E.Learns p post kernel l := by
  rintro ⟨S, t, c, hc, hlow⟩
  have hvan := hfix S t
  unfold Vanishes at hvan
  apply of_ae_widthLaw (H := H) (d := d)
  filter_upwards [hlow, hvan] with z hzlow hzvan
  exact (not_le_of_gt hc) (ge_of_tendsto hzvan hzlow)

/-- Extracting an attained minimum identifies the executed feature-learning branch [thm:abcdclassification]. -/
theorem feature_iff_zero (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (post kernel : Bool) :
    ((∃ l, E.Learns p post kernel l) ↔ p.r = 0) ∧
    (E.Learns p post kernel (Fin.last H) ↔ p.r = 0) ∧
    ((∀ l, E.Fixes p post kernel l) ↔ 0 < p.r) ∧
    (E.Fixes p post kernel (Fin.last H) ↔ 0 < p.r) := by
  rcases p.exponent_dichotomy hb with hz | hp
  · obtain ⟨j, hj⟩ := exists_zero_hidden_radius p hz
    have hlearn := E.learns_after_active p hi hg hb (Fin.last H) j (Fin.le_last j) hj post kernel
    have hnot : ¬ E.Fixes p post kernel (Fin.last H) :=
      fun hfix => E.not_learns_of_fixes p hfix hlearn
    refine ⟨⟨fun _ => hz, fun _ => ⟨Fin.last H, hlearn⟩⟩, ⟨fun _ => hz, fun _ => hlearn⟩,
      ⟨fun hfix => (hnot (hfix _)).elim, fun hpos => (hpos.ne' hz).elim⟩,
      ⟨fun hfix => (hnot hfix).elim, fun hpos => (hpos.ne' hz).elim⟩⟩
  · have hfix (l : Fin (H+1)) : E.Fixes p post kernel l := by
      refine E.fixes_before_active p hi hg hb l (fun j _ => ?_) post kernel
      have hle : p.r ≤ p.radius j.castSucc :=
        Finset.inf'_le (fun i : Fin (H+1) => p.radius i.castSucc) (Finset.mem_univ j)
      exact hp.trans_le hle
    have hnot (l : Fin (H+1)) : ¬ E.Learns p post kernel l :=
      E.not_learns_of_fixes p (hfix l)
    refine ⟨⟨?_, fun hz => (hp.ne' hz).elim⟩, ⟨fun hl => (hnot _ hl).elim, fun hz => (hp.ne' hz).elim⟩,
      ⟨fun _ => hp, fun _ => hfix⟩, ⟨fun _ => hp, fun _ => hfix _⟩⟩
    rintro ⟨l, hl⟩
    exact (hnot l hl).elim

/-- Both radius branches give an executed regime, including at resonance [TP4b:1675–1705]. -/
theorem regime_alternatives (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds) :
    (∃ l, E.Learns p true false l) ∨ E.OperatorRegime p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl (hf.mpr hz)
  · exact Or.inr (E.positive_operator p hi hg hb hp)

def ExclusiveRegimes : Prop :=
  ((∃ l, E.Learns p true false l) ∧ ¬ E.OperatorRegime p) ∨
    (E.OperatorRegime p ∧ ¬ ∃ l, E.Learns p true false l)

/-- The nonresonant classification has no dependence on the disputed slope test [cor:dichotomyMain]. -/
theorem nonresonant_dichotomy (hi : p.InitStable) (hg : p.InitFaithful) (hb : p.TrainBounds)
    (hn : p.ActiveOutput) (h : ¬ E.Resonant p) : E.ExclusiveRegimes p := by
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  rcases p.exponent_dichotomy hb with hz | hp
  · exact Or.inl ⟨hf.mpr hz, E.nonresonant_exclusion p hi hg hb hn hz h⟩
  · exact Or.inr ⟨E.positive_operator p hi hg hb hp, fun he => hp.ne' (hf.mp he)⟩

/-- The outstanding implication in the printed corollary is isolated at resonance [TP4b:1709–1711]. -/
theorem dynamical_dichotomy_iff (h₀ : E.StableInit p) (ht : E.StableTraining p)
    (hQ : ∀ t, E.FaithfulAt p t) (hnon : E.Nontrivial p) :
    E.ExclusiveRegimes p ↔ (p.r = 0 → E.Resonant p → ¬ E.OperatorRegime p) := by
  obtain ⟨hi, hg, hb⟩ := (E.stable_faithful p).mp ⟨h₀, ht, hQ⟩
  have hn := (E.nontrivial_iff p hi hg hb).mp hnon
  have hf := (E.feature_iff_zero p hi hg hb true false).1
  constructor
  · intro h hz _ hop
    rcases h with h | h
    · exact h.2 hop
    · exact h.2 (hf.mpr hz)
  · intro h
    by_cases hres : E.Resonant p
    · rcases p.exponent_dichotomy hb with hz | hp
      · exact Or.inl ⟨hf.mpr hz, h hz hres⟩
      · exact Or.inr ⟨E.positive_operator p hi hg hb hp, fun he => hp.ne' (hf.mp he)⟩
    · exact E.nonresonant_dichotomy p hi hg hb hn hres

end Experiment
end TensorEngine.TP4bLimits
