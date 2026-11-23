import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.Coefficients.SmoothShift
import TensorEngine.Proofs.ActLower.Moments
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.TP4Class.Analytic.Program
import TensorEngine.Proofs.TP4Class.Analytic.Activation
import TensorEngine.Proofs.TP4Class.Analytic.Kernel
import TensorEngine.Proofs.TP4Class.Geometry
import TensorEngine.Proofs.CLT.LayeredPL
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Limits.MLP
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.Rate.Ideal
import TensorEngine.Proofs.Programs.Rate.Stab
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Soundness.Vec
import Mathlib.Data.Finset.Max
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

/-- A negative width exponent eventually beats each fixed bound on a sample path. -/
private lemma width_multiple_gt {a e : ℝ} (ha : 0 < a) (he : e < 0) (B : ℝ) :
    ∀ᶠ n : ℕ in atTop, B < a * widthScale n e := by
  have hscale : Tendsto (fun n : ℕ => widthScale n e) atTop atTop :=
    (tendsto_rpow_atTop (neg_pos.mpr he)).comp tendsto_natCast_atTop_atTop
  exact (hscale.const_mul_atTop ha).eventually (eventually_gt_atTop B)

/-- The original internal matrix has eventually bounded gain on the product of the width draws. -/
private lemma initial_hidden_op (p : AbcParam (k + 1)) (hi : p.InitStable) (j : Fin k) :
    ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, Stab.OpNormLe ((initWeights p (z n)).hidden j) 8 := by
  let bad (n : ℕ) := {W : Idx k n → ℝ | ¬ Stab.OpNormLe (fun i m => blk W j i m / Real.sqrt n) 8}
  have hsum : ∑' n, matsLaw k n (bad n) ≠ ∞ :=
    Rate.opNorm_I Rate.rateIdeal_summableRate j
  let mats := fun (n : ℕ) (z : Samples k d) => (z n).2
  have hmats (n : ℕ) : MeasurePreserving (mats n) (widthLaw k d) (matsLaw k n) :=
    (measurePreserving_snd (μ := Limits.weightLaw n (d + 1)) (ν := matsLaw k n)).comp
      (measurePreserving_eval_infinitePi (drawLaw k d) n)
  have hj₀ : j.succ.val ≠ 0 := Nat.succ_ne_zero j.val
  have hj : p.initCost j.succ.castSucc = 1 / 2 := by
    simpa only [AbcParam.firstIndicator, if_neg hj₀, sub_zero] using hi.1 j.succ
  filter_upwards [ProgramsAS.ae_eventually_of_summable hsum (widthLaw k d) mats
    (fun n => (hmats n).measurable) (fun n => (hmats n).map_eq)] with z hz
  filter_upwards [hz] with n hn
  have hmat : (initWeights p (z n)).hidden j = fun i m => blk (mats n z) j i m / Real.sqrt n := by
    funext i m
    simp only [initWeights, hj, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow,
      mats, div_eq_mul_inv, mul_comm]
  rw [hmat]
  exact not_not.mp hn

/-- A stable displacement bounds the changed matrix on its current input, even for dependent inputs. -/
private lemma stable_hidden_action (N : Network k d) (hi : N.param.InitStable) (hs : Stable N)
    (u : Routine d) (t : ℕ) (ξ : Input d) (l : Layer k) :
    StarUpper N (fun _ z => Soundness.rms
      (hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l)) := by
  refine Fin.cases ?_ (fun j => ?_) l
  · have h (n : ℕ) (z : Draw k d n) :
        hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ 0 = change N .pre u t 0 ξ z := by
      funext i
      simp only [hiddenUpdate, Fin.cases_zero, change, vector, Weights.h, Fin.induction_zero,
        Training.hid, Ops.linear_apply, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib] <;> ring
    simpa only [h] using (hs.2 u t ξ).1 .pre (0 : Layer k)
  · obtain ⟨H, hH⟩ := (hs.2 u t ξ).1 .pre j.succ
    obtain ⟨X, hX⟩ := (hs.2 u t ξ).1 .post j.castSucc
    refine ⟨fun f => H f + 8 * X f, ?_⟩
    filter_upwards [hH, hX, initial_hidden_op N.param hi j (d := d)] with z hpre hpost hop
    filter_upwards [hpre, hpost, hop] with n hh hx hW
    let v := initWeights N.param (z n)
    let w := state N u t (z n)
    let dx := change N .post u t j.castSucc ξ (z n)
    let dh := change N .pre u t j.succ ξ (z n)
    let old := fun i => ∑ m, v.hidden j i m * dx m
    have hsplit : hiddenUpdate v w N.act ξ j.succ = fun i => dh i + -old i := by
      funext i
      simp only [dh, old, dx, v, w, hiddenUpdate, Fin.cases_succ, change, vector, Weights.x,
        Weights.h, Fin.induction_succ, Ops.linear_apply, mul_one, Pi.sub_apply, sub_mul, mul_sub,
        Finset.sum_sub_distrib]
      ring
    have hgain : Soundness.rms old ≤ 8 * Soundness.rms dx :=
      Soundness.rms_op_le (by norm_num : (0 : ℝ) ≤ 8) hW dx
    have hneg : Soundness.rms (fun i => -old i) = Soundness.rms old := by
      simp only [Soundness.rms, neg_sq]
    change |Soundness.rms (hiddenUpdate v w N.act ξ j.succ)| ≤ _
    rw [abs_of_nonneg (Soundness.rms_nonneg _), hsplit]
    calc
      _ ≤ Soundness.rms dh + Soundness.rms (fun i => -old i) := Soundness.rms_add_le _ _
      _ ≤ H (initialHistory N z) + 8 * X (initialHistory N z) := by
        rw [hneg]
        have hh' : Soundness.rms dh ≤ H (initialHistory N z) := (le_abs_self _).trans hh
        have hx' : Soundness.rms dx ≤ X (initialHistory N z) := (le_abs_self _).trans hx
        linarith only [hgain, hh', hx']

/-- Choose the earliest layer where the current adjoint scale makes a hidden update grow. -/
private lemma first_negative_layer (f : Layer k → ℝ) (h : ∃ l, f l < 0) :
    ∃ l, f l < 0 ∧ ∀ j < l, 0 ≤ f j := by
  classical
  let S := Finset.univ.filter (fun l => f l < 0)
  obtain ⟨i, hi⟩ := h
  have hS : S.Nonempty := ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩⟩
  refine ⟨S.min' hS, (Finset.mem_filter.mp (S.min'_mem hS)).2, ?_⟩
  intro j hj
  by_contra! hneg
  exact (not_le_of_gt hj) (Finset.min'_le S j (Finset.mem_filter.mpr ⟨Finset.mem_univ j, hneg⟩))

open private initial_bp_grams backGram from TensorEngine.Proofs.TP4Class.Analytic.Kernel
open private abs_gram_le_rms widthScale_add widthScale_ne widthScale_mean widthScale_factor transpose_step_apply encoded_congr
  encoded_map encoded_mul encoded_add encoded_matrix_action encoded_const
  encoded_initial_pre encoded_readout_column atLimit_rms from TensorEngine.Proofs.TP4Class.Analytic.Program
open private hasDerivAt_sigmaGelu hasDerivAt_geluSlope geluDensity_le
  from TensorEngine.Proofs.TP4Class.Analytic.Activation

/-- The step size is fixed before taking the almost-sure width limit. -/
private abbrev ProbePoint (k d : ℕ) := ℝ × Samples k d × ℕ

private def probeFilter (k d : ℕ) : Filter (ProbePoint k d) :=
  (𝓝[>] (0 : ℝ)).curry ((ae (widthLaw k d)).curry atTop)

private abbrev atDraw (s : Statistic k d) (x : ProbePoint k d) := s x.2.2 (x.2.1 x.2.2)

private lemma eventually_probe {P : ProbePoint k d → Prop} :
    (∀ᶠ x in probeFilter k d, P x) ↔
      ∀ᶠ a in 𝓝[>] (0 : ℝ), ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, P (a, z, n) := by
  unfold probeFilter
  rw [Filter.eventually_curry_iff]
  simp_rw [Filter.eventually_curry_iff]

/-- Width-only limits lift through both outer quantifiers. -/
private lemma probe_limit {s : Statistic k d} {a : ℝ} (h : AtLimit s a) :
    Tendsto (atDraw s) (probeFilter k d) (𝓝 a) := by
  intro U hU
  refine (eventually_probe (P := fun x => atDraw s x ∈ U)).2 (Eventually.of_forall fun _ => ?_)
  filter_upwards [h] with z hz
  exact hz hU

/-- Every inner width tail remains a tail after fixing the rate and draw. -/
private lemma probe_width : Tendsto (fun x : ProbePoint k d => x.2.2) (probeFilter k d) atTop := by
  intro U hU
  exact (eventually_probe (P := fun x => x.2.2 ∈ U)).2 (Eventually.of_forall fun _ =>
    Eventually.of_forall fun _ => hU)

/-- The outer probe parameter tends to zero. -/
private lemma probe_rate : Tendsto (fun x : ProbePoint k d => x.1) (probeFilter k d) (𝓝 0) := by
  intro U hU
  refine (eventually_probe (P := fun x => x.1 ∈ U)).2 ?_
  filter_upwards [nhdsWithin_le_nhds hU] with a ha
  exact Eventually.of_forall fun _ => Eventually.of_forall fun _ => ha

/-- Rate and width factors can be cancelled on this event. -/
private lemma probe_pos : ∀ᶠ x in probeFilter k d, 0 < x.1 ∧ 0 < x.2.2 := by
  have ha : ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a := self_mem_nhdsWithin
  refine eventually_probe.2 ?_
  filter_upwards [ha] with a h
  refine Eventually.of_forall fun _ => ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  exact ⟨h, hn⟩

/-- A nonnegative width power selects precisely the zero-exponent blocks. -/
private lemma probe_power {e : ℝ} (he : 0 ≤ e) :
    Tendsto (fun x : ProbePoint k d => widthScale x.2.2 e) (probeFilter k d)
      (𝓝 (if e = 0 then 1 else 0)) := by
  by_cases hz : e = 0
  · subst e
    simpa [widthScale] using (tendsto_const_nhds (x := (1 : ℝ)) (f := probeFilter k d))
  rw [if_neg hz]
  exact ((tendsto_rpow_neg_atTop (lt_of_le_of_ne he (Ne.symm hz))).comp
    tendsto_natCast_atTop_atTop).comp probe_width

/-- The probe uses the same example and unit loss derivative at both steps. -/
private def linearProbe (ξ : Input d) (a : ℝ) : Routine d :=
  ⟨a, fun _ => ξ, fun _ => id, fun _ => differentiable_id,
    fun _ => by simpa only [deriv_id'] using (continuous_const : Continuous (fun _ : ℝ => (1 : ℝ)))⟩

/-- Backpropagate a prescribed readout through the initial hidden weights. -/
private def seededBack (N : Network k d) (ξ : Input d) (v : Rows k d) (l : Layer k) : Rows k d :=
  fun n z => ({initWeights N.param z with readout := v n z} : Weights k d n).back N.act ξ l

private abbrev unitBack (N : Network k d) (ξ : Input d) :=
  seededBack N ξ (fun _ z => Training.ve z.1)

/-- Changing the readout leaves every preactivation fixed. -/
private lemma replace_readout_h {n : ℕ} (w : Weights k d n) (v : Fin n → ℝ) (φ : ℝ → ℝ)
    (ξ : Input d) (l : Layer k) : ({w with readout := v} : Weights k d n).h φ ξ l = w.h φ ξ l := rfl

/-- The initial readout scale factors through every transpose and gate. -/
private lemma initial_back_scale (N : Network k d) (ξ : Input d) {n : ℕ} (z : Draw k d n)
    (l : Layer k) (i : Fin n) : (initWeights N.param z).back N.act ξ l i =
      widthScale n (N.param.initCost (Fin.last _)) * unitBack N ξ l n z i := by
  induction l using Fin.reverseInduction generalizing i
  · simp only [Weights.back, Fin.reverseInduction_last, unitBack, seededBack, replace_readout_h]
    change (_ * _) * _ = _ * (_ * _)
    ring
  · rename_i j ih
    let w := initWeights N.param z
    let s := widthScale n (N.param.initCost (Fin.last _))
    have hb : w.back N.act ξ j.succ = fun i => s * unitBack N ξ j.succ n z i := funext ih
    have hrec (v : Weights k d n) : v.back N.act ξ j.castSucc i =
        Ops.linearT 1 (v.hidden j) (v.back N.act ξ j.succ) i * deriv N.act (v.h N.act ξ j.castSucc i) := by
      unfold Weights.back
      rw [Fin.reverseInduction_castSucc] <;> rfl
    let w' : Weights k d n := {w with readout := Training.ve z.1}
    change w.back N.act ξ j.castSucc i = s * w'.back N.act ξ j.castSucc i
    rw [hrec w, hrec w', hb, Ops.linearT_smul]
    change (s * Ops.linearT 1 (w.hidden j) (unitBack N ξ j.succ n z) i) *
        deriv N.act (w.h N.act ξ j.castSucc i) =
      s * (Ops.linearT 1 (w.hidden j) (unitBack N ξ j.succ n z) i *
        deriv N.act (w.h N.act ξ j.castSucc i))
    ring

/-- Convert the incoming self-overlap to the normalization of its own fan-in. -/
private def incomingGram {n : ℕ} (w v : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) (l : Layer k) : ℝ :=
  Fin.cases (motive := fun _ => ℝ) (Training.gram ξ ξ)
    (fun j => Training.gram (w.x φ ξ j.castSucc) (v.x φ ξ j.castSucc)) l

/-- The initialized Gram limits also identify the energy of the standardized adjoint. -/
private lemma probe_initial_grams (N : Network k d) (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ : Input d) (l : Layer k) :
    AtLimit (fun _ z => Training.gram ((initWeights N.param z).x N.act ξ l)
      ((initWeights N.param z).x N.act ξ l)) (featureCov N.act (l.val + 1) ξ ξ) ∧
    AtLimit (fun n z => Training.gram (unitBack N ξ l n z) (unitBack N ξ l n z))
      (∏ j : Layer k, if l ≤ j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ else 1) := by
  constructor
  · filter_upwards [initial_bp_grams N hφ hi ξ ξ] with z hz
    simpa only [Training.gram, dotProduct, widthScale, Real.rpow_neg_one, div_eq_inv_mul]
      using (hz l).1
  · filter_upwards [initial_bp_grams N hφ hi ξ ξ] with z hz
    apply (hz l).2.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    let s := N.param.initCost (Fin.last _)
    have hpow : widthScale n (1 - 2 * s) * (widthScale n s * widthScale n s) = (n : ℝ)⁻¹ := by
      rw [← widthScale_add hn, ← widthScale_add hn, show 1 - 2 * s + (s + s) = 1 by ring]
      exact Real.rpow_neg_one _
    simp only [backGram, dotProduct, initial_back_scale, Training.gram]
    change widthScale n (1 - 2 * s) *
      (∑ i, (widthScale n s * _) * (widthScale n s * _)) = _
    simp_rw [mul_mul_mul_comm (widthScale n s) _ (widthScale n s)]
    rw [← Finset.mul_sum, ← mul_assoc, hpow, div_eq_inv_mul]

/-- Apply a weight increment to the features of a prescribed evaluation state. -/
private def blockIncrement {n : ℕ} (w v r : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (l : Layer k) : Fin n → ℝ :=
  Fin.cases (motive := fun _ => Fin n → ℝ) (Training.hid (v.input - w.input) ξ)
    (fun j => Ops.linear 1 (v.hidden j - w.hidden j) (r.x φ ξ j.castSucc)) l

/-- Both increments use the same final query row. -/
private lemma block_increment_add {n : ℕ} (w v r : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (l : Layer k) : hiddenUpdate w r φ ξ l = blockIncrement w v r φ ξ l + blockIncrement v r r φ ξ l := by
  cases l using Fin.cases <;> funext i <;>
    simp only [hiddenUpdate, blockIncrement, Fin.cases_zero, Fin.cases_succ, Pi.add_apply,
      Training.hid, Ops.linear_apply, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib] <;> ring

/-- A unit-slope step contracts exactly with the mixed incoming Gram at either evaluation time. -/
private lemma step_contraction (p : AbcParam (k + 1)) {n : ℕ} (hn : 0 < n)
    (w r : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) (a : ℝ) (t : ℕ) (l : Layer k) (i : Fin n) :
    blockIncrement w (w.step φ p (linearProbe ξ a) t) r φ ξ l i =
      -(a * widthScale n (p.bodyCost l)) * incomingGram w r φ ξ l * w.back φ ξ l i := by
  cases l using Fin.cases with
  | zero =>
    let D := 1 / Real.sqrt (d : ℝ)
    let c := -(a * widthScale n (p.stepCost 0)) * w.back φ ξ 0 i
    have hcost : p.bodyCost (0 : Layer k) = p.stepCost 0 := by simp [AbcParam.bodyCost, AbcParam.firstIndicator]
    have hw (j : Fin d) : ((w.step φ p (linearProbe ξ a) t).input i j - w.input i j) * ξ j =
        (c * D) * (ξ j * ξ j) := by
      simp only [Weights.step, linearProbe, deriv_id, Fin.castSucc_zero, c, D]
      ring
    have hden : D * D = 1 / (d : ℝ) := by
      rw [← pow_two, div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg d)]
    rw [hcost]
    simp only [blockIncrement, incomingGram, Fin.cases_zero, Training.hid, Ops.linear_apply,
      Pi.sub_apply, hw, ← Finset.mul_sum, Training.gram]
    calc
      _ = c * (∑ j, ξ j * ξ j) * (D * D) := by ring
      _ = _ := by rw [hden]; dsimp only [c]; ring
  | succ j =>
    let x := w.x φ ξ j.castSucc
    let y := r.x φ ξ j.castSucc
    let q := p.stepCost j.succ.castSucc
    let b := w.back φ ξ j.succ i
    have hw (m : Fin n) : (w.step φ p (linearProbe ξ a) t).hidden j i m - w.hidden j i m =
        (-(a * widthScale n q) * b) * x m := by
      simp only [Weights.step, linearProbe, deriv_id, q, b, x]
      ring
    have hq : p.bodyCost j.succ = q - 1 := by simp [AbcParam.bodyCost, AbcParam.firstIndicator, q]
    simp only [blockIncrement, incomingGram, Fin.cases_succ, Ops.linear_apply, Pi.sub_apply, hw,
      mul_one]
    rw [hq]
    simp only [mul_assoc, ← Finset.mul_sum, Training.gram]
    linear_combination a * b * widthScale_mean hn q (∑ m, x m * y m)

/-- The current input to a changed block is the second argument of its rank-one contraction. -/
private lemma first_hidden_action (N : Network k d) (ξ : Input d) (a : ℝ) {n : ℕ}
    (hn : 0 < n) (z : Draw k d n) (l : Layer k) (i : Fin n) :
    let w := initWeights N.param z
    let v := state N (linearProbe ξ a) 1 z
    hiddenUpdate w v N.act ξ l i =
      -(a * widthScale n (N.param.initCost (Fin.last _) + N.param.bodyCost l)) *
        incomingGram w v N.act ξ l * unitBack N ξ l n z i := by
  let w := initWeights N.param z
  let v := state N (linearProbe ξ a) 1 z
  change blockIncrement w (w.step N.act N.param (linearProbe ξ a) 0) v N.act ξ l i = _
  rw [step_contraction N.param hn w v N.act ξ a 0 l i, initial_back_scale,
    widthScale_add hn (N.param.initCost (Fin.last _)) (N.param.bodyCost l)]
  ring

private abbrev ProbeRows (k d : ℕ) := (x : ProbePoint k d) → Fin x.2.2 → ℝ
private abbrev liftRows (v : Rows k d) : ProbeRows k d := fun x => v x.2.2 (x.2.1 x.2.2)
private abbrev rowSize (v : ProbeRows k d) := fun x => Soundness.rms (v x)

private abbrev NearRows (v w : ProbeRows k d) : Prop :=
  Tendsto (fun x => Soundness.rms (v x - w x)) (probeFilter k d) (𝓝 0)

/-- Every fixed encoded row, including a squared tangent, has a deterministic RMS limit. -/
private lemma encoded_size {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) {v : Rows k d} (hv : EncodedRows N v) :
    ∃ A, Tendsto (rowSize (liftRows v)) (probeFilter k d) (𝓝 A) := by
  obtain ⟨a, ha⟩ := represented_limit N hφ hi hs _ (encode_row_gram N _ _ hv hv)
  have h : AtLimit (fun n z => Soundness.rms (v n z) ^ 2) a := by
    unfold AtLimit at ha ⊢
    simpa only [Soundness.rms_sq, Training.gram, ← pow_two] using ha
  exact ⟨Real.sqrt a, probe_limit (s := fun n z => Soundness.rms (v n z)) (atLimit_rms h)⟩

/-- A scalar difference multiplying an initialization row vanishes in empirical RMS. -/
private lemma near_coeff {c b : ProbePoint k d → ℝ} {v : ProbeRows k d} {A : ℝ}
    (hc : Tendsto (fun x => c x - b x) (probeFilter k d) (𝓝 0))
    (hv : Tendsto (rowSize v) (probeFilter k d) (𝓝 A)) :
    NearRows (fun x i => c x * v x i) (fun x i => b x * v x i) := by
  have h := hc.abs.mul hv
  simpa only [NearRows, rowSize, Pi.sub_def, ← sub_mul, Soundness.rms_smul, abs_zero, zero_mul] using h

/-- Row errors add under the empirical triangle inequality. -/
private lemma near_add {v w V W : ProbeRows k d} (hv : NearRows v V) (hw : NearRows w W) :
    NearRows (fun x => v x + w x) (fun x => V x + W x) := by
  apply squeeze_zero (fun _ => Soundness.rms_nonneg _) _ (by simpa using hv.add hw)
  intro x
  have h : v x + w x - (V x + W x) = (v x - V x) + (w x - W x) := by abel
  rw [h]
  exact Soundness.rms_add_le _ _

/-- An initial hidden matrix has bounded gain on an arbitrary row error. -/
private lemma near_matrix (N : Network k d) (hi : N.param.InitStable) (j : Fin k)
    {v w : ProbeRows k d} (h : NearRows v w) :
    NearRows (fun x => Ops.linear 1 ((initWeights N.param (x.2.1 x.2.2)).hidden j) (v x))
      (fun x => Ops.linear 1 ((initWeights N.param (x.2.1 x.2.2)).hidden j) (w x)) := by
  have hop : ∀ᶠ x in probeFilter k d, Stab.OpNormLe ((initWeights N.param (x.2.1 x.2.2)).hidden j) 8 :=
    eventually_probe.2 (Eventually.of_forall fun _ => initial_hidden_op N.param hi j)
  apply squeeze_zero' (.of_forall fun _ => Soundness.rms_nonneg _) _ (by simpa using h.const_mul 8)
  filter_upwards [hop] with x hx
  simpa only [Ops.linear_apply, Pi.sub_def, mul_one, mul_sub, Finset.sum_sub_distrib] using
    Soundness.rms_op_le (by norm_num : (0 : ℝ) ≤ 8) hx (v x - w x)

/-- Small normalized row errors also control their pairings with a fixed encoded row. -/
private lemma near_gram {v w y : ProbeRows k d} {A : ℝ} (h : NearRows v w)
    (hy : Tendsto (rowSize y) (probeFilter k d) (𝓝 A)) :
    Tendsto (fun x => Training.gram (y x) (v x) - Training.gram (y x) (w x))
      (probeFilter k d) (𝓝 0) := by
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le
    (by simpa using (hy.mul h).neg) (by simpa using hy.mul h)
  all_goals
    intro x
    beta_reduce
    have he : Training.gram (y x) (v x) - Training.gram (y x) (w x) =
        Training.gram (y x) (v x - w x) := by
      simp only [Training.gram, Pi.sub_apply, mul_sub, Finset.sum_sub_distrib, sub_div]
    rw [he]
    first | exact (abs_le.mp (abs_gram_le_rms _ _)).1 | exact (abs_le.mp (abs_gram_le_rms _ _)).2

/-- Undo a vanishing normalization of a row with bounded leading term. -/
private lemma near_unscale {b : ProbePoint k d → ℝ} {v w T : ProbeRows k d} {A : ℝ}
    (hb : Tendsto b (probeFilter k d) (𝓝 0)) (hpos : ∀ᶠ x in probeFilter k d, 0 < b x)
    (ht : Tendsto (rowSize T) (probeFilter k d) (𝓝 A))
    (h : NearRows (fun x i => (v x i - w x i) / b x) T) : NearRows v w := by
  let D : ProbeRows k d := fun x i => (v x i - w x i) / b x
  have hD : Tendsto (fun x => Soundness.rms (D x - T x) + rowSize T x) (probeFilter k d) (𝓝 A) := by
    simpa using h.add ht
  apply squeeze_zero' (.of_forall fun _ => Soundness.rms_nonneg _) _ (by simpa using hb.mul hD)
  filter_upwards [hpos] with x hx
  have he : v x - w x = fun i => b x * D x i := by
    funext i
    dsimp only [D, Pi.sub_apply]
    field_simp [hx.ne']
    <;> ring
  have ht' : Soundness.rms (D x) ≤ Soundness.rms (D x - T x) + Soundness.rms (T x) := by
    simpa only [Pi.sub_apply, sub_add_cancel] using Soundness.rms_add_le (D x - T x) (T x)
  rw [he, Soundness.rms_smul, abs_of_pos hx]
  exact mul_le_mul_of_nonneg_left ht' hx.le

/-- The two paper activations have bounded and Lipschitz slopes at each fixed smoothing. -/
private lemma probe_lipschitz : ∀ᶠ φ in paperActivations, GenX.Lip φ ∧ GenX.Lip (deriv φ) := by
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  constructor
  · refine ⟨GenX.lip_tanh, ?_⟩
    rw [funext fun x => (GenX.hasDerivAt_tanh x).deriv]
    exact GenX.lip_dtanh
  · change ∀ᶠ σ in 𝓝[>] (0 : ℝ), GenX.Lip (sigmaGelu σ) ∧ GenX.Lip (deriv (sigmaGelu σ))
    filter_upwards [show ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ from self_mem_nhdsWithin] with σ hσ
    constructor
    · apply GenX.lip_of_deriv (hasDerivAt_sigmaGelu hσ) zero_le_one
      intro x
      change |Ops.normCdf _| ≤ 1
      rw [abs_of_nonneg (Gelu.normCdf_nonneg _)]
      exact Gelu.normCdf_le_one _
    · rw [funext fun x => (hasDerivAt_sigmaGelu hσ x).deriv]
      exact GenX.lip_of_deriv (hasDerivAt_geluSlope hσ) (by positivity) (geluDensity_le hσ)

private abbrev initRow (N : Network k d) (ξ : Input d) (l : Layer k) : Rows k d :=
  fun _ z => (initWeights N.param z).x N.act ξ l

private abbrev probeState (N : Network k d) (ξ : Input d) (x : ProbePoint k d) :=
  state N (linearProbe ξ x.1) 1 (x.2.1 x.2.2)

private abbrev trialGram (N : Network k d) (ξ : Input d) (l : Layer k) (x : ProbePoint k d) :=
  incomingGram (initWeights N.param (x.2.1 x.2.2)) (probeState N ξ x) N.act ξ l

private abbrev probeScale (e : ℝ) (x : ProbePoint k d) := x.1 * widthScale x.2.2 e

private def probeDifference (N : Network k d) (ξ : Input d) (e : ℝ) (kind : Feature)
    (l : Layer k) : ProbeRows k d := fun x i =>
  (vector N kind (initWeights N.param (x.2.1 x.2.2)) l ξ i -
    vector N kind (probeState N ξ x) l ξ i) / probeScale e x

private abbrev firstExponent (N : Network k d) (l : Layer k) :=
  N.param.initCost (Fin.last _) + N.param.bodyCost l

/-- Pull the common step scale out of the exact rank-one update and the old matrix action. -/
private lemma probe_difference_eq (N : Network k d) (ξ : Input d) (e : ℝ) (l : Layer k)
    (x : ProbePoint k d) (ha : 0 < x.1) (hn : 0 < x.2.2) :
    probeDifference N ξ e .pre l x =
      Fin.cases (motive := fun _ => Fin x.2.2 → ℝ) 0
        (fun j => Ops.linear 1 ((initWeights N.param (x.2.1 x.2.2)).hidden j)
          (probeDifference N ξ e .post j.castSucc x)) l +
      fun i => (widthScale x.2.2 (firstExponent N l - e) * trialGram N ξ l x) *
        liftRows (unitBack N ξ l) x i := by
  let n := x.2.2
  let z := x.2.1 n
  let w := initWeights N.param z
  let v := probeState N ξ x
  let b := probeScale e x
  have hb : b ≠ 0 := mul_ne_zero ha.ne' (widthScale_ne hn _)
  have act (j : Layer k) (i : Fin n) : hiddenUpdate w v N.act ξ j i =
      -b * ((widthScale n (firstExponent N j - e) * trialGram N ξ j x) * unitBack N ξ j n z i) := by
    change hiddenUpdate (initWeights N.param z) (state N (linearProbe ξ x.1) 1 z) N.act ξ j i = _
    rw [first_hidden_action N ξ x.1 hn z j i]
    have hs := widthScale_add hn e (firstExponent N j - e)
    rw [show e + (firstExponent N j - e) = firstExponent N j by ring] at hs
    change -(x.1 * widthScale n (firstExponent N j)) * trialGram N ξ j x * _ = _
    rw [hs]
    dsimp only [b, probeScale, n]
    ring
  cases l using Fin.cases with
  | zero =>
    funext i
    have he : v.h N.act ξ 0 i - w.h N.act ξ 0 i = hiddenUpdate w v N.act ξ 0 i := by
      simp only [hiddenUpdate, Weights.h, Fin.cases_zero, Fin.induction_zero, Training.hid,
        Ops.linear_apply, Pi.sub_apply, sub_mul, Finset.sum_sub_distrib]
    simp only [Fin.cases_zero, zero_add]
    apply (div_eq_iff hb).2
    change w.h N.act ξ 0 i - v.h N.act ξ 0 i = _
    nlinarith only [he, act 0 i]
  | succ j =>
    funext i
    let X := w.x N.act ξ j.castSucc
    let Y := v.x N.act ξ j.castSucc
    have he : v.h N.act ξ j.succ i - w.h N.act ξ j.succ i =
        (∑ m, w.hidden j i m * (Y m - X m)) + hiddenUpdate w v N.act ξ j.succ i := by
      simp only [hiddenUpdate, Weights.h, Fin.cases_succ, Fin.induction_succ, Ops.linear_apply,
        Pi.sub_apply, mul_one, sub_mul, mul_sub, Finset.sum_sub_distrib, X, Y, Weights.x]
      ring
    simp only [Fin.cases_succ, Pi.add_apply]
    apply (div_eq_iff hb).2
    have hsum : Ops.linear 1 (w.hidden j) (probeDifference N ξ e .post j.castSucc x) i * b =
        -(∑ m, w.hidden j i m * (Y m - X m)) := by
      rw [Ops.linear_apply, mul_one, Finset.sum_mul, ← Finset.sum_neg_distrib]
      apply Finset.sum_congr rfl
      intro m _
      change w.hidden j i m * ((X m - Y m) / b) * b = _
      field_simp [hb]
      <;> ring
    change w.h N.act ξ j.succ i - v.h N.act ξ j.succ i =
      (Ops.linear 1 (w.hidden j) (probeDifference N ξ e .post j.castSucc x) i + _) * b
    rw [add_mul, hsum]
    nlinarith only [he, act j.succ i]

/-- Initial hidden matrices in either orientation are program instructions. -/
private lemma encoded_initial_mat {N : Network k d} (hi : N.param.InitStable) (j : Fin k)
    (tr : Bool) {v : Rows k d} (hv : EncodedRows N v) :
    EncodedRows N (fun n z => if tr then Ops.linearT 1 ((initWeights N.param z).hidden j) (v n z)
      else Ops.linear 1 ((initWeights N.param z).hidden j) (v n z)) := by
  have hj : N.param.initCost j.succ.castSucc = 1 / 2 := by
    simpa [AbcParam.firstIndicator] using hi.1 j.succ
  apply encoded_congr N (encoded_matrix_action N hv j tr)
  intro n hn z i
  have hscale : widthScale n (N.param.initCost j.succ.castSucc) = 1 / Real.sqrt n := by
    rw [hj, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow, one_div, one_div]
  cases tr <;> simp only [Bool.false_eq_true, if_false, if_true, Ops.linear_apply,
    Ops.linearT_apply, initWeights, hscale, mul_one, Finset.sum_mul] <;>
      exact Finset.sum_congr rfl fun _ _ => by ring

/-- A prescribed encoded seed can reuse every initial transpose. -/
private lemma encoded_seeded_back {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ : Input d) {v : Rows k d} (hv : EncodedRows N v) (l : Layer k) :
    EncodedRows N (seededBack N ξ v l) := by
  have gate (j : Layer k) := encoded_map N (encoded_initial_pre N hφ hi j ξ) (deriv N.act)
    (hφ.2 (deriv N.act) (by simp))
  induction l using Fin.reverseInduction
  · apply encoded_congr N (encoded_mul N hv (gate (Fin.last k)))
    intro n hn z i
    simp only [seededBack, Weights.back, Fin.reverseInduction_last, replace_readout_h]
  · rename_i j ih
    apply encoded_congr N (encoded_mul N (encoded_initial_mat hi j true ih) (gate j.castSucc))
    intro n hn z i
    simp only [seededBack, Weights.back, Fin.reverseInduction_castSucc, replace_readout_h, if_pos rfl]

private abbrev liveBlock (N : Network k d) (e : ℝ) (l : Layer k) : ℝ :=
  if firstExponent N l = e then 1 else 0

/-- The forward tangent has one local source for each surviving outer product. -/
private def probeTangent (N : Network k d) (ξ : Input d) (e : ℝ) (l : Layer k) : Rows k d :=
  Fin.induction (motive := fun _ => Rows k d)
    (fun n z i => liveBlock N e 0 * Training.gram ξ ξ * unitBack N ξ 0 n z i)
    (fun j T n z i =>
      let w := initWeights N.param z
      Ops.linear 1 (w.hidden j) (fun m => deriv N.act (w.h N.act ξ j.castSucc m) * T n z m) i +
        liveBlock N e j.succ * featureCov N.act j.succ.val ξ ξ *
          unitBack N ξ j.succ n z i) l

private abbrev gatedTangent (N : Network k d) (ξ : Input d) (e : ℝ) (l : Layer k) : Rows k d :=
  fun n z i => deriv N.act ((initWeights N.param z).h N.act ξ l i) * probeTangent N ξ e l n z i

/-- The initial tangent and its derivative gate have finite program representations. -/
private lemma encoded_probe_tangent {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (ξ : Input d) (e : ℝ) (l : Layer k) :
    EncodedRows N (probeTangent N ξ e l) ∧ EncodedRows N (gatedTangent N ξ e l) := by
  have B (j : Layer k) := encoded_seeded_back hφ hi ξ (encoded_readout_column N) j
  have gate (j : Layer k) := encoded_map N (encoded_initial_pre N hφ hi j ξ) (deriv N.act)
    (hφ.2 (deriv N.act) (by simp))
  induction l using Fin.induction with
  | zero =>
    have h : EncodedRows N (probeTangent N ξ e 0) := by
      simpa only [probeTangent, Fin.induction_zero] using
        encoded_mul N (encoded_const N (liveBlock N e 0 * Training.gram ξ ξ)) (B 0)
    exact ⟨h, encoded_mul N (gate 0) h⟩
  | succ j ih =>
    have h : EncodedRows N (probeTangent N ξ e j.succ) := by
      exact
        encoded_add N (encoded_initial_mat hi j false ih.2)
          (encoded_mul N (encoded_const N (liveBlock N e j.succ * featureCov N.act j.succ.val ξ ξ)) (B j.succ))
    exact ⟨h, encoded_mul N (gate j.succ) h⟩

/-- Taylor expansion on the fixed tangent needs a fourth moment only at initialization. -/
private lemma probe_gate_error {φ : ℝ → ℝ} (hφ : Smooth φ) (hL : GenX.Lip φ)
    (hS : GenX.Lip (deriv φ)) {b : ProbePoint k d → ℝ} {H Y T : ProbeRows k d} {M : ℝ}
    (hb : Tendsto b (probeFilter k d) (𝓝 0)) (hbpos : ∀ᶠ x in probeFilter k d, 0 < b x)
    (hT : Tendsto (fun x => Soundness.rms (fun i => T x i * T x i)) (probeFilter k d) (𝓝 M))
    (h : NearRows (fun x i => (H x i - Y x i) / b x) T) :
    NearRows (fun x i => (φ (H x i) - φ (Y x i)) / b x)
      (fun x i => deriv φ (H x i) * T x i) := by
  obtain ⟨L, hL₀, hLip⟩ := hL
  obtain ⟨S, hS₀, hSlope⟩ := hS
  have htay := Coefficients.taylor_second_order φ (deriv φ) S (fun x => (hφ.1 x).hasDerivAt) hSlope
  let D : ProbeRows k d := fun x i => (H x i - Y x i) / b x - T x i
  have hsum := (h.const_mul L).add (((hb.const_mul (S / 2)).mul hT))
  apply squeeze_zero' (.of_forall fun _ => Soundness.rms_nonneg _) _ (by simpa only [mul_zero, zero_mul, add_zero] using hsum)
  filter_upwards [hbpos] with x hx
  let h' := fun i => H x i - b x * T x i
  let A := fun i => (φ (h' i) - φ (Y x i)) / b x
  let B := fun i => (φ (H x i) - φ (h' i)) / b x - deriv φ (H x i) * T x i
  have hA : Soundness.rms A ≤ L * Soundness.rms (D x) := by
    apply Soundness.rms_le_mul_rms hL₀
    intro i
    have e : h' i - Y x i = D x i * b x := by
      dsimp [h', D]
      field_simp [hx.ne']
      <;> ring
    rw [show |A i| = |φ (h' i) - φ (Y x i)| / b x by simp [A, abs_div, abs_of_pos hx]]
    apply (div_le_iff₀ hx).2
    simpa only [e, abs_mul, abs_of_pos hx, mul_assoc] using hLip (h' i) (Y x i)
  have hB : Soundness.rms B ≤ (S / 2 * b x) * Soundness.rms (fun i => T x i * T x i) := by
    apply Soundness.rms_le_mul_rms (mul_nonneg (div_nonneg hS₀ zero_le_two) hx.le)
    intro i
    have e : B i = -(φ (H x i + -(b x * T x i)) - φ (H x i) -
        deriv φ (H x i) * -(b x * T x i)) / b x := by
      dsimp only [B, h']
      rw [← sub_eq_add_neg]
      field_simp [hx.ne']
      <;> ring
    rw [e, abs_div, abs_neg, abs_of_pos hx, abs_of_nonneg (mul_self_nonneg (T x i)), div_le_iff₀ hx]
    calc
      _ ≤ _ := htay (H x i) (-(b x * T x i))
      _ = _ := by ring
  have he : (fun i => (φ (H x i) - φ (Y x i)) / b x) -
      (fun i => deriv φ (H x i) * T x i) = fun i => A i + B i := by
    funext i
    simp only [Pi.sub_apply, A, B]
    ring
  rw [he]
  exact (Soundness.rms_add_le A B).trans (add_le_add hA hB)

/-- A bounded width factor preserves smallness of the learning rate. -/
private lemma probe_scale_limit {e : ℝ} (he : 0 ≤ e) :
    Tendsto (probeScale e : ProbePoint k d → ℝ) (probeFilter k d) (𝓝 0) := by
  simpa only [zero_mul] using (probe_rate (k := k) (d := d)).mul (probe_power he)

/-- All step normalizations are positive at positive width and rate. -/
private lemma probe_scale_pos (e : ℝ) : ∀ᶠ x in probeFilter k d, 0 < probeScale e x := by
  filter_upwards [probe_pos (k := k) (d := d)] with x hx
  exact mul_pos hx.1 (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hx.2) _)

/-- The mixed incoming Gram converges once the previous feature row is tracked. -/
private lemma trial_gram_limit {N : Network k d} (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (j : Fin k)
    (hx : NearRows (liftRows (initRow N ξ j.castSucc)) fun x => (probeState N ξ x).x N.act ξ j.castSucc) :
    Tendsto (trialGram N ξ j.succ) (probeFilter k d) (𝓝 (featureCov N.act j.succ.val ξ ξ)) := by
  have hX := (encode_initial_forward N hφ hi (linearProbe ξ 0)).feature j.castSucc ξ
  have hcross := near_gram hx (encoded_size hφ hi hs hX).choose_spec
  have hdg := (probe_limit (probe_initial_grams N hφ hi ξ j.castSucc).1).sub hcross
  rw [sub_zero] at hdg
  refine Filter.Tendsto.congr (fun x => ?_) hdg
  change Training.gram ((initWeights N.param (x.2.1 x.2.2)).x N.act ξ j.castSucc)
      ((initWeights N.param (x.2.1 x.2.2)).x N.act ξ j.castSucc) -
    (Training.gram ((initWeights N.param (x.2.1 x.2.2)).x N.act ξ j.castSucc)
      ((initWeights N.param (x.2.1 x.2.2)).x N.act ξ j.castSucc) -
      Training.gram ((initWeights N.param (x.2.1 x.2.2)).x N.act ξ j.castSucc)
      ((probeState N ξ x).x N.act ξ j.castSucc)) = _
  exact sub_sub_cancel _ _

/-- Propagate the normalized first variation only as far as the nonsupercritical prefix. -/
private lemma first_prefix_tangent {N : Network k d} (hφ : Smooth N.act) (hL : GenX.Lip N.act)
    (hS : GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) {e : ℝ} (he : 0 ≤ e)
    (l : Layer k) (hprev : ∀ j ≤ l, e ≤ firstExponent N j) :
    NearRows (probeDifference N ξ e .post l) (liftRows (gatedTangent N ξ e l)) ∧
      NearRows (liftRows (initRow N ξ l)) (fun x => (probeState N ξ x).x N.act ξ l) ∧
      NearRows (fun x => (initWeights N.param (x.2.1 x.2.2)).h N.act ξ l)
        (fun x => (probeState N ξ x).h N.act ξ l) := by
  have lim {v : Rows k d} (hv : EncodedRows N v) := encoded_size hφ hi hs hv
  have finish (j : Layer k)
      (h : NearRows (probeDifference N ξ e .pre j) (liftRows (probeTangent N ξ e j))) :
      NearRows (probeDifference N ξ e .post j) (liftRows (gatedTangent N ξ e j)) ∧
        NearRows (liftRows (initRow N ξ j)) (fun x => (probeState N ξ x).x N.act ξ j) ∧
        NearRows (fun x => (initWeights N.param (x.2.1 x.2.2)).h N.act ξ j)
          (fun x => (probeState N ξ x).h N.act ξ j) := by
    obtain ⟨hT, hG⟩ := encoded_probe_tangent hφ hi ξ e j
    obtain ⟨M, hM⟩ := lim (encoded_mul N hT hT)
    have hg : NearRows (probeDifference N ξ e .post j) (liftRows (gatedTangent N ξ e j)) :=
      probe_gate_error hφ hL hS (H := fun x => (initWeights N.param (x.2.1 x.2.2)).h N.act ξ j)
        (Y := fun x => (probeState N ξ x).h N.act ξ j) (T := liftRows (probeTangent N ξ e j))
        (probe_scale_limit he) (probe_scale_pos e) hM h
    exact ⟨hg, near_unscale (probe_scale_limit he) (probe_scale_pos e) (lim hG).choose_spec hg,
      near_unscale (probe_scale_limit he) (probe_scale_pos e) (lim hT).choose_spec h⟩
  have localTerm (j : Layer k) (hj : e ≤ firstExponent N j)
      (hG : Tendsto (trialGram N ξ j) (probeFilter k d) (𝓝 (featureCov N.act j.val ξ ξ))) :
      NearRows (fun x i => (widthScale x.2.2 (firstExponent N j - e) * trialGram N ξ j x) *
        liftRows (unitBack N ξ j) x i)
        (fun x i => (liveBlock N e j * featureCov N.act j.val ξ ξ) * liftRows (unitBack N ξ j) x i) := by
    have hc := (probe_power (k := k) (d := d) (sub_nonneg.mpr hj)).mul hG
    have hcoeff : Tendsto (fun x => widthScale x.2.2 (firstExponent N j - e) * trialGram N ξ j x -
        liveBlock N e j * featureCov N.act j.val ξ ξ) (probeFilter k d) (𝓝 0) := by
      simpa only [liveBlock, sub_eq_zero, sub_self] using hc.sub_const
        ((if firstExponent N j - e = 0 then 1 else 0) * featureCov N.act j.val ξ ξ)
    exact near_coeff hcoeff (lim (encoded_seeded_back hφ hi ξ (encoded_readout_column N) j)).choose_spec
  induction l using Fin.induction with
  | zero =>
    apply finish
    have h := localTerm 0 (hprev 0 le_rfl) tendsto_const_nhds
    apply h.congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx
    simp only [probe_difference_eq N ξ e 0 x hx.1 hx.2, Fin.cases_zero, zero_add,
      probeTangent, Fin.induction_zero, liftRows, featureCov, Fin.val_zero]
  | succ j ih =>
    obtain ⟨hd, hx, _⟩ := ih (fun i hj => hprev i (hj.trans (le_of_lt j.castSucc_lt_succ)))
    have hgram := trial_gram_limit hφ hi hs ξ j hx
    apply finish
    have h := near_add (near_matrix N hi j hd) (localTerm j.succ (hprev _ le_rfl) hgram)
    apply h.congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx'
    simp only [probe_difference_eq N ξ e j.succ x hx'.1 hx'.2, Fin.cases_succ, Pi.add_apply,
      Pi.sub_apply]
    rfl

/-- Each active hidden tangent block has a positive training diagonal. -/
private lemma body_diagonal_pos (N : Network k d) (hφ : Smooth N.act)
    (ha : ∃ x, N.act x ≠ 0) (hd : ∃ x, deriv N.act x ≠ 0)
    (ξ : Input d) (hx : ξ ≠ 0) (l : Layer k) : 0 < bodyKernel N l ξ ξ := by
  obtain ⟨_, _, hpl⟩ := hφ.2 (deriv N.act) (by simp)
  let g := deriv N.act
  have hg : Continuous g := hpl.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hcov := featureCov_diag_pos hφ ha ξ hx
  unfold bodyKernel
  apply mul_pos (hcov l.val)
  apply Finset.prod_pos
  intro j _
  split
  · let q := featureCov N.act j.val ξ ξ
    have hq : 0 < q := hcov j.val
    have hdiv : q / Real.sqrt q = Real.sqrt q := by
      apply (div_eq_iff (Real.sqrt_pos.2 hq).ne').2
      rw [← pow_two, Real.sq_sqrt hq.le]
    change 0 < ∫ z : Fin 2 → ℝ, g (Real.sqrt q * z 0) *
      g (q / Real.sqrt q * z 0 + Real.sqrt (q - (q / Real.sqrt q) ^ 2) * z 1) ∂stdPi 2
    rw [hdiv, Real.sq_sqrt hq.le]
    simp only [sub_self, Real.sqrt_zero, zero_mul, add_zero, ← pow_two]
    have hm : Measurable (fun x : ℝ => g (Real.sqrt q * x) ^ 2) :=
      ((hg.comp (continuous_const.mul continuous_id)).pow 2).measurable
    have heq := Limits.gaussAvg_eq_std (fun x => g x ^ 2) (hg.pow 2).measurable q.toNNReal
    rw [Real.coe_sqrt, Real.coe_toNNReal _ hq.le] at heq
    rw [integral_stdPi_coord (0 : Fin 2) hm, ← heq]
    exact Limits.gaussAvg_sq_pos hg (CLT.pseudoLipschitz_scalar_growth hpl) hd
      (Real.toNNReal_pos.2 hq).ne'
  · exact zero_lt_one

/-- At the first offending block only its predecessors enter the current-input Gram. -/
private lemma immediate_probe_lower (N : Network k d) (hφ : Smooth N.act)
    (hlip : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) (l : Layer k)
    (hprev : ∀ j < l, 0 ≤ firstExponent N j) (hQ : 0 < featureCov N.act l.val ξ ξ)
    (hK : 0 < bodyKernel N l ξ ξ) :
    ∃ a : ℝ, 0 < a ∧ Lower (fun _ z => Soundness.rms (hiddenUpdate (initWeights N.param z)
      (state N (linearProbe ξ a) 1 z) N.act ξ l)) (firstExponent N l) := by
  let Q := featureCov N.act l.val ξ ξ
  let P := ∏ j : Layer k, if l ≤ j then gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ else 1
  have hP : 0 < P := pos_of_mul_pos_right (show 0 < Q * P from hK) hQ.le
  have hgram : Tendsto (trialGram N ξ l) (probeFilter k d) (𝓝 Q) := by
    cases l using Fin.cases with
    | zero => exact tendsto_const_nhds
    | succ j =>
      have hx := (first_prefix_tangent hφ hlip.1 hlip.2 hi hs ξ (e := 0) le_rfl j.castSucc
        (fun i hi => hprev i (lt_of_le_of_lt hi j.castSucc_lt_succ))).2.1
      exact trial_gram_limit hφ hi hs ξ j hx
  have hB : AtLimit (fun n z => Soundness.rms (unitBack N ξ l n z)) (Real.sqrt P) := by
    apply atLimit_rms
    simpa only [Soundness.rms_sq, Training.gram, ← pow_two] using (probe_initial_grams N hφ hi ξ l).2
  have hG := hgram.eventually_const_le (half_lt_self hQ)
  have hpos := Real.sqrt_pos.mpr hP
  have hbound := (probe_limit hB).eventually_const_le (half_lt_self hpos)
  have hBoth := hG.and hbound
  change ∀ᶠ a in 𝓝[>] (0 : ℝ), ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, _ at hBoth
  obtain ⟨a, ha, h⟩ := ((show ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a from self_mem_nhdsWithin).and hBoth).exists
  refine ⟨a, ha, a * (Q / 2) * (Real.sqrt P / 2), by positivity, ?_⟩
  filter_upwards [h] with z hz
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  let x : ProbePoint k d := (a, z, n)
  let g := trialGram N ξ l x
  have hg : Q / 2 ≤ g := hn.1
  have hgrad : Real.sqrt P / 2 ≤ Soundness.rms (unitBack N ξ l n (z n)) := hn.2
  let S := widthScale n (firstExponent N l)
  have hS : 0 < S := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
  have heq := funext (first_hidden_action N ξ a hnpos (z n) l)
  rw [abs_of_nonneg (Soundness.rms_nonneg _), heq, Soundness.rms_smul]
  change a * (Q / 2) * (Real.sqrt P / 2) * S ≤ |-(a * S) * g| * _
  rw [abs_mul, abs_neg, abs_of_pos (mul_pos ha hS), abs_of_nonneg ((half_pos hQ).le.trans hg)]
  calc
    _ = (a * S) * (Q / 2) * (Real.sqrt P / 2) := by ring
    _ ≤ _ := mul_le_mul (mul_le_mul_of_nonneg_left hg (mul_pos ha hS).le) hgrad
      (half_pos hpos).le (mul_nonneg (mul_pos ha hS).le ((half_pos hQ).le.trans hg))

/-- Empirical RMS changes by at most the RMS of the row difference. -/
private lemma near_size {v w : ProbeRows k d} (h : NearRows v w) {A : ℝ}
    (hw : Tendsto (rowSize w) (probeFilter k d) (𝓝 A)) :
    Tendsto (rowSize v) (probeFilter k d) (𝓝 A) := by
  have triangle (u y : ProbeRows k d) (x : ProbePoint k d) :
      rowSize u x ≤ Soundness.rms (u x - y x) + rowSize y x := by
    simpa only [rowSize, Pi.sub_apply, sub_add_cancel] using Soundness.rms_add_le (u x - y x) (y x)
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le (by simpa using hw.sub h) (by simpa using h.add hw)
  · intro x
    have hd : Soundness.rms (w x - v x) = Soundness.rms (v x - w x) := by
      rw [show w x - v x = -(v x - w x) by abel]
      simp only [Soundness.rms, Pi.neg_apply, neg_sq]
    linarith only [triangle w v x, hd]
  · exact triangle v w

/-- Inner products move across the two orientations of an executed weight matrix. -/
private lemma gram_pull {n : ℕ} (W : Fin n → Fin n → ℝ) (x y : Fin n → ℝ) :
    Training.gram y (Ops.linear 1 W x) = Training.gram (Ops.linearT 1 W y) x := by
  unfold Training.gram
  congr 1
  simp only [Ops.linear_apply, Ops.linearT_apply, mul_one, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

private abbrev constantInput (d : ℕ) (t : ℝ) : Input d := fun _ => t

/-- Tangent of the initial forward sweep in the negative constant-input direction. -/
private def inputTangent (N : Network k d) (t : ℝ) (l : Layer k) : Rows k d :=
  Fin.induction (motive := fun _ => Rows k d)
    (fun _ z i => -Training.hid (initWeights N.param z).input (constantInput d 1) i)
    (fun j T n z => Ops.linear 1 ((initWeights N.param z).hidden j) (fun i =>
      deriv N.act ((initWeights N.param z).h N.act (constantInput d t) j.castSucc i) * T n z i)) l

private abbrev inputPostTangent (N : Network k d) (t : ℝ) (l : Layer k) : Rows k d :=
  fun n z i => deriv N.act ((initWeights N.param z).h N.act (constantInput d t) l i) *
    inputTangent N t l n z i

private abbrev inputDifference (N : Network k d) (t : ℝ) (kind : Feature) (l : Layer k) : ProbeRows k d :=
  fun x i => let w := initWeights N.param (x.2.1 x.2.2)
    (vector N kind w l (constantInput d t) i - vector N kind w l (constantInput d (t + x.1)) i) / x.1

/-- The input derivative can be taken before the width limit on the fixed initialization rows. -/
private lemma input_tangent_limit {N : Network k d} (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (t : ℝ) (l : Layer k) :
    EncodedRows N (inputTangent N t l) ∧ EncodedRows N (inputPostTangent N t l) ∧
      NearRows (inputDifference N t .post l) (liftRows (inputPostTangent N t l)) := by
  have finish (j : Layer k) (hT : EncodedRows N (inputTangent N t j))
      (hnear : NearRows (inputDifference N t .pre j) (liftRows (inputTangent N t j))) :
      EncodedRows N (inputTangent N t j) ∧ EncodedRows N (inputPostTangent N t j) ∧
      NearRows (inputDifference N t .post j) (liftRows (inputPostTangent N t j)) := by
    have hG := encoded_map N (encoded_initial_pre N hφ hi j (constantInput d t)) (deriv N.act)
      (hφ.2 (deriv N.act) (by simp))
    have hM := encoded_size hφ hi hs (encoded_mul N hT hT)
    exact ⟨hT, encoded_mul N hG hT,
      probe_gate_error hφ hL.1 hL.2
        (H := fun x => (initWeights N.param (x.2.1 x.2.2)).h N.act (constantInput d t) j)
        (Y := fun x => (initWeights N.param (x.2.1 x.2.2)).h N.act (constantInput d (t + x.1)) j)
        probe_rate (probe_pos.mono fun _ h => h.1) hM.choose_spec hnear⟩
  induction l using Fin.induction with
  | zero =>
    apply finish
    · apply encoded_congr N (encoded_mul N (encoded_const N (-1))
        (encoded_initial_pre N hφ hi 0 (constantInput d 1)))
      intro n hn z i
      simp only [inputTangent, Fin.induction_zero, neg_one_mul, Weights.h]
    · apply (tendsto_const_nhds (x := (0 : ℝ))).congr'
      filter_upwards [probe_pos (k := k) (d := d)] with x hx
      have he : inputDifference N t .pre 0 x = liftRows (inputTangent N t 0) x := by
        funext i
        simp only [inputDifference, vector, inputTangent, Fin.induction_zero, liftRows, Weights.h,
          Training.hid, Ops.linear_apply, constantInput, mul_one, ← Finset.sum_mul]
        field_simp [hx.1.ne']
        <;> ring
      simp [he, Soundness.rms]
  | succ j ih =>
    have ht : EncodedRows N (inputTangent N t j.succ) := by
      exact encoded_initial_mat hi j false ih.2.1
    apply finish _ ht
    apply (near_matrix N hi j ih.2.2).congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx
    have he : inputDifference N t .pre j.succ x = Ops.linear 1
        ((initWeights N.param (x.2.1 x.2.2)).hidden j) (inputDifference N t .post j.castSucc x) := by
      funext i
      simp only [inputDifference, vector, Weights.h, Fin.induction_succ, Weights.x, Ops.linear_apply, mul_one]
      rw [← Finset.sum_sub_distrib, Finset.sum_div]
      apply Finset.sum_congr rfl
      intro m _
      ring
    rw [he]
    rfl

private abbrev frozenBack (N : Network k d) (ξ : Input d) :=
  seededBack N ξ (initRow N ξ (Fin.last k))

/-- Pairing an input tangent with the final feature equals its pairing with any intermediate adjoint. -/
private lemma radial_pairing (N : Network k d) (t : ℝ) {n : ℕ} (z : Draw k d n) (l : Layer k) :
    Training.gram (initRow N (constantInput d t) (Fin.last k) n z)
      (inputPostTangent N t (Fin.last k) n z) =
      Training.gram (frozenBack N (constantInput d t) l n z) (inputTangent N t l n z) := by
  let ξ := constantInput d t
  let w := initWeights N.param z
  let G := fun j i => deriv N.act (w.h N.act ξ j i)
  have gate (u T g : Fin n → ℝ) :
      Training.gram u (fun i => g i * T i) = Training.gram (fun i => u i * g i) T := by
    simp only [Training.gram, mul_assoc]
  induction l using Fin.reverseInduction
  · simpa only [frozenBack, seededBack, Weights.back, Fin.reverseInduction_last, replace_readout_h,
      inputPostTangent] using gate (initRow N ξ (Fin.last k) n z) (inputTangent N t (Fin.last k) n z)
        (G (Fin.last k))
  · rename_i j ih
    rw [ih]
    let B := frozenBack N ξ j.succ n z
    change Training.gram B (inputTangent N t j.succ n z) = _
    rw [inputTangent, Fin.induction_succ, gram_pull, gate]
    congr 1
    funext i
    simp only [B, frozenBack, seededBack, Weights.back, Fin.reverseInduction_castSucc, replace_readout_h]
    rfl

/-- Reversing a displacement preserves its RMS. -/
private lemma near_symm {v w : ProbeRows k d} (h : NearRows v w) : NearRows w v := by
  apply h.congr
  intro x
  rw [show w x - v x = -(v x - w x) by abel]
  simp only [Soundness.rms, Pi.neg_apply, neg_sq]

/-- The empirical triangle inequality composes two approximations. -/
private lemma near_trans {u v w : ProbeRows k d} (hu : NearRows u v) (hv : NearRows v w) :
    NearRows u w := by
  apply squeeze_zero (fun _ => Soundness.rms_nonneg _) _ (by simpa using hu.add hv)
  intro x
  have heq : u x - w x = (u x - v x) + (v x - w x) := by abel
  rw [heq]
  exact Soundness.rms_add_le _ _

/-- An unchanged row contributes zero error at every width. -/
private lemma near_refl (u : ProbeRows k d) : NearRows u u := by
  have h (x : ProbePoint k d) : Soundness.rms (u x - u x) = 0 := by
    simp [Soundness.rms]
  simpa only [NearRows, h] using tendsto_const_nhds (x := (0 : ℝ)) (f := probeFilter k d)

/-- A vanishing coefficient kills a row with a finite RMS limit. -/
private lemma near_zero_mul {c : ProbePoint k d → ℝ} {v : ProbeRows k d} {A : ℝ}
    (hc : Tendsto c (probeFilter k d) (𝓝 0)) (hv : Tendsto (rowSize v) (probeFilter k d) (𝓝 A)) :
    NearRows (fun x i => c x * v x i) 0 := by
  simpa only [NearRows, rowSize, Pi.zero_apply, sub_zero, Soundness.rms_smul, abs_zero, zero_mul] using hc.abs.mul hv

/-- Two approximations to one initial row retain its self-overlap. -/
private lemma near_selfGram {u v X : ProbeRows k d} {A Q : ℝ} (hu : NearRows u X) (hv : NearRows v X)
    (hX : Tendsto (rowSize X) (probeFilter k d) (𝓝 A))
    (hQ : Tendsto (fun x => Training.gram (X x) (X x)) (probeFilter k d) (𝓝 Q)) :
    Tendsto (fun x => Training.gram (u x) (v x)) (probeFilter k d) (𝓝 Q) := by
  have h₁ := near_gram hv hX
  have h₂ := near_gram hu (near_size hv hX)
  have hcomm {n : ℕ} (z w : Fin n → ℝ) : Training.gram z w = Training.gram w z := by
    simp only [Training.gram, mul_comm]
  have hXV : Tendsto (fun x => Training.gram (X x) (v x)) (probeFilter k d) (𝓝 Q) := by
    simpa only [sub_add_cancel, zero_add] using h₁.add hQ
  have hvX := hXV.congr (fun x => hcomm (X x) (v x))
  have huv : Tendsto (fun x => Training.gram (v x) (u x)) (probeFilter k d) (𝓝 Q) := by
    simpa only [sub_add_cancel, zero_add] using h₂.add hvX
  exact huv.congr (fun x => hcomm _ _)

/-- Transpose gain is bounded on the same initial-matrix event. -/
private lemma near_transpose (N : Network k d) (hi : N.param.InitStable) (j : Fin k)
    {v w : ProbeRows k d} (h : NearRows v w) :
    NearRows (fun x => Ops.linearT 1 ((initWeights N.param (x.2.1 x.2.2)).hidden j) (v x))
      (fun x => Ops.linearT 1 ((initWeights N.param (x.2.1 x.2.2)).hidden j) (w x)) := by
  have hop : ∀ᶠ x in probeFilter k d, Stab.OpNormLe ((initWeights N.param (x.2.1 x.2.2)).hidden j) 8 :=
    eventually_probe.2 (Eventually.of_forall fun _ => initial_hidden_op N.param hi j)
  apply squeeze_zero' (.of_forall fun _ => Soundness.rms_nonneg _) _ (by simpa using h.const_mul 8)
  filter_upwards [hop] with x hx
  refine le_of_eq_of_le ?_
    (Soundness.rms_op_le (by norm_num : (0 : ℝ) ≤ 8) (Stab.opNormLe_transpose hx) (v x - w x))
  congr 1
  funext i
  simp only [Ops.linearT_apply, Pi.sub_apply, mul_one, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun m _ => by ring

/-- A Lipschitz coordinate map propagates RMS errors. -/
private lemma near_lip {f : ℝ → ℝ} (hf : GenX.Lip f) {v w : ProbeRows k d} (h : NearRows v w) :
    NearRows (fun x i => f (v x i)) (fun x i => f (w x i)) := by
  obtain ⟨L, hL, hlip⟩ := hf
  apply squeeze_zero (fun _ => Soundness.rms_nonneg _) _ (by simpa using h.const_mul L)
  exact fun x => Soundness.rms_le_mul_rms hL (fun i => hlip (v x i) (w x i))

/-- A bounded derivative gate can be moved past a row with finite initial fourth moment. -/
private lemma near_product_gate {g : ℝ → ℝ} (hL : GenX.Lip g) {L : ℝ} (hL₀ : 0 ≤ L)
    (hcap : ∀ y, |g y| ≤ L) {h H v V : ProbeRows k d} {M : ℝ}
    (hh : NearRows h H) (hv : NearRows v V)
    (hM : Tendsto (fun x => Soundness.rms (fun i => V x i * V x i)) (probeFilter k d) (𝓝 M)) :
    NearRows (fun x i => v x i * g (h x i)) (fun x i => V x i * g (H x i)) := by
  let dG : ProbeRows k d := fun x i => g (h x i) - g (H x i)
  have hG : Tendsto (rowSize dG) (probeFilter k d) (𝓝 0) := near_lip hL hh
  have hd {x : ProbePoint k d} (i : Fin x.2.2) : |dG x i| ≤ 2 * L :=
    (abs_sub _ _).trans (by linarith [hcap (h x i), hcap (H x i)])
  have hG₂ : Tendsto (fun x => Soundness.rms (fun i => dG x i * dG x i)) (probeFilter k d) (𝓝 0) := by
    apply squeeze_zero (fun _ => Soundness.rms_nonneg _) _ (by simpa using hG.const_mul (2 * L))
    exact fun x => Soundness.rms_le_mul_rms (by linarith) fun i => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_right (hd i) (abs_nonneg _)
  have hB : NearRows (fun x i => V x i * g (h x i)) (fun x i => V x i * g (H x i)) := by
    have hsq : Tendsto (fun x => Soundness.rms (fun i => V x i * dG x i) ^ 2) (probeFilter k d) (𝓝 0) := by
      apply squeeze_zero (fun _ => sq_nonneg _) _ (by simpa using hM.mul hG₂)
      intro x
      have he : Soundness.rms (fun i => V x i * dG x i) ^ 2 =
          Training.gram (fun i => V x i * V x i) (fun i => dG x i * dG x i) := by
        rw [Soundness.rms_sq]
        simp only [Training.gram]
        congr 1
        exact Finset.sum_congr rfl fun i _ => by ring
      rw [he]
      exact (le_abs_self _).trans (abs_gram_le_rms _ _)
    simpa only [NearRows, Pi.sub_def, ← mul_sub, dG, Real.sqrt_sq (Soundness.rms_nonneg _),
      Real.sqrt_zero, Function.comp_def] using Real.continuous_sqrt.continuousAt.tendsto.comp hsq
  apply near_trans _ hB
  apply squeeze_zero (fun _ => Soundness.rms_nonneg _) _ (by simpa using hv.const_mul L)
  intro x
  apply Soundness.rms_le_mul_rms hL₀
  intro i
  change |v x i * _ - V x i * _| ≤ L * |v x i - V x i|
  rw [← sub_mul, abs_mul, mul_comm L]
  exact mul_le_mul_of_nonneg_left (hcap _) (abs_nonneg _)

private abbrev radialEnergy (φ : ℝ → ℝ) (d L : ℕ) (t : ℝ) :=
  featureCov φ L (constantInput d t) (constantInput d t)

/-- On a diagonal the two Gaussian coordinates collapse to a single preactivation. -/
private lemma radial_succ {φ : ℝ → ℝ} (hφ : Continuous φ) (d L : ℕ) (t : ℝ)
    (hq : 0 ≤ radialEnergy φ d L t) :
    radialEnergy φ d (L + 1) t =
      Limits.gaussAvg (fun y => φ y ^ 2) (radialEnergy φ d L t).toNNReal := by
  let q := radialEnergy φ d L t
  have hb : q / Real.sqrt q = Real.sqrt q := by
    rcases eq_or_lt_of_le hq with h | h
    · change 0 = q at h
      simp [← h]
    · apply (div_eq_iff (Real.sqrt_pos.mpr h).ne').2
      rw [← pow_two, Real.sq_sqrt h.le]
  have h := Limits.gaussAvg_eq_std (fun x => φ x ^ 2) (hφ.pow 2).measurable q.toNNReal
  rw [Real.coe_sqrt, Real.coe_toNNReal _ hq] at h
  change (∫ z : Fin 2 → ℝ, φ (Real.sqrt q * z 0) *
    φ (q / Real.sqrt q * z 0 + Real.sqrt (q - (q / Real.sqrt q) ^ 2) * z 1) ∂stdPi 2) = _
  have h0 : q - radialEnergy φ d L t = 0 := sub_self _
  rw [hb, Real.sq_sqrt hq, h0]
  simp only [Real.sqrt_zero, zero_mul, add_zero, ← pow_two]
  have hm : Measurable (fun x : ℝ => φ (Real.sqrt q * x) ^ 2) :=
    ((hφ.comp (continuous_const.mul continuous_id)).pow 2).measurable
  rw [integral_stdPi_coord (0 : Fin 2) hm]
  exact h.symm

/-- Constant input amplitude has squared length independent of the input dimension. -/
private lemma radial_zero (φ : ℝ → ℝ) (d : ℕ) [NeZero d] (t : ℝ) :
    radialEnergy φ d 0 t = t ^ 2 := by
  change (∑ _ : Fin d, t * t) / (d : ℝ) = _
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [Nat.cast_ne_zero.mpr (NeZero.ne d : d ≠ 0)]
  <;> ring

/-- Each layer composes its incoming variance with a continuous Gaussian expectation. -/
private lemma radial_continuous {φ : ℝ → ℝ} (hφ : Smooth φ) (d : ℕ) [NeZero d] (L : ℕ) :
    Continuous (radialEnergy φ d L) ∧ ∀ t, 0 ≤ radialEnergy φ d L t := by
  obtain ⟨C, p, hpl⟩ := hφ.2 φ (by simp)
  have hG := Limits.continuous_gaussAvg (hφ.1.continuous.pow 2)
    (Limits.growth_sq (CLT.pseudoLipschitz_scalar_growth hpl))
  induction L with
  | zero =>
    refine ⟨?_, fun t => ?_⟩
    · rw [funext (radial_zero φ d)]
      exact continuous_id.pow 2
    · rw [radial_zero]
      exact sq_nonneg t
  | succ L ih =>
    have he := funext fun t => radial_succ hφ.1.continuous d L t (ih.2 t)
    rw [he]
    exact ⟨hG.comp (continuous_real_toNNReal.comp ih.1), fun t => integral_nonneg fun y => sq_nonneg _⟩

/-- Both paper families have increasing endpoint energies on some positive input interval. -/
private lemma different_energies (d L : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, ∃ b R : ℝ, 0 < b ∧ b < R ∧ radialEnergy φ d L b < radialEnergy φ d L R := by
  rw [paperActivations, Filter.eventually_sup, Filter.eventually_pure]
  have hone : constantInput d 1 ≠ 0 := by
    intro h
    exact one_ne_zero (congrFun h ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩)
  constructor
  · have hφ : Smooth Real.tanh := eventually_pure.1 (smooth_paper.filter_mono le_sup_left)
    have ha := (eventually_pure.1 (activation_witnesses.filter_mono le_sup_left)).1
    have hp := featureCov_diag_pos hφ ha (constantInput d 1) hone L
    have hz (j : ℕ) : radialEnergy Real.tanh d j 0 = 0 := by
      induction j with
      | zero => rw [radial_zero]; norm_num
      | succ j ih =>
        rw [radial_succ hφ.1.continuous _ _ _ (le_of_eq ih.symm), ih]
        simp [Limits.gaussAvg]
    have hc := (radial_continuous hφ d L).1.continuousAt (x := 0)
    rw [ContinuousAt, hz] at hc
    have hsmall : ∀ᶠ t : ℝ in 𝓝[>] 0, radialEnergy Real.tanh d L t < radialEnergy Real.tanh d L 1 :=
      nhdsWithin_le_nhds (hc.eventually_lt_const hp)
    have hlt : ∀ᶠ t : ℝ in 𝓝[>] 0, t < 1 := nhdsWithin_le_nhds (gt_mem_nhds zero_lt_one)
    obtain ⟨t, ht, ht₁, hQ⟩ := ((show ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t from self_mem_nhdsWithin).and
      (hlt.and hsmall)).exists
    exact ⟨t, 1, ht, ht₁, hQ⟩
  · change ∀ᶠ σ : ℝ in 𝓝[>] 0, _
    have hsmooth : ∀ᶠ σ : ℝ in 𝓝[>] 0, Smooth (sigmaGelu σ) :=
      smooth_paper.filter_mono le_sup_right
    filter_upwards [hsmooth, show ∀ᶠ σ : ℝ in 𝓝[>] 0, 0 < σ from self_mem_nhdsWithin] with σ hφ hσ
    let φ := sigmaGelu σ
    let c := Ops.normCdf 0
    have hc : 0 < c := Gelu.normCdf_pos _
    let κ := c ^ 2 / 2
    have hκ : 0 < κ := half_pos (sq_pos_of_pos hc)
    obtain ⟨C, p, hpl⟩ := hφ.2 φ (Or.inl rfl)
    have hlo (v : NNReal) : κ * (v : ℝ) ≤ Limits.gaussAvg (fun y => φ y ^ 2) v := by
      have hleft := (ActLower.gauss_sq_le measurable_relu ActLower.relu_sq_le v).1
      have hright := Limits.integrable_of_growth (hφ.1.continuous.pow 2).measurable
        (Limits.growth_sq (CLT.pseudoLipschitz_scalar_growth hpl)) v
      calc
        _ = c ^ 2 * ∫ y, Ops.relu y ^ 2 ∂gaussianReal 0 v := by rw [gaussian_relu_sq]; dsimp [κ]; ring
        _ = ∫ y, c ^ 2 * Ops.relu y ^ 2 ∂gaussianReal 0 v := (integral_const_mul _ _).symm
        _ ≤ _ := by
          apply integral_mono (hleft.const_mul _) hright
          intro y
          by_cases hy : 0 ≤ y
          · have harg : 0 ≤ Real.sqrt 2 * y / σ := by positivity
            have hy' : c * y ≤ φ y := by
              change _ ≤ y * Ops.normCdf _ + _
              have hCDF := mul_le_mul_of_nonneg_right (Gelu.strictMono_normCdf.monotone harg) hy
              exact (hCDF.trans_eq (mul_comm _ _)).trans (le_add_of_nonneg_right (by positivity))
            simpa [Ops.relu_real, max_eq_right hy, max_eq_left hy, mul_pow] using
              pow_le_pow_left₀ (mul_nonneg hc.le hy) hy' 2
          · simp [Ops.relu_real, max_eq_right (le_of_not_ge hy), max_eq_left (le_of_not_ge hy), sq_nonneg]
    have hg (j : ℕ) (t : ℝ) : κ ^ j * t ^ 2 ≤ radialEnergy φ d j t := by
      induction j with
      | zero => simp [radial_zero]
      | succ j ih =>
        have hn := (radial_continuous hφ d j).2 t
        rw [radial_succ hφ.1.continuous _ _ _ hn]
        have h := hlo (radialEnergy φ d j t).toNNReal
        rw [Real.coe_toNNReal _ hn] at h
        calc
          _ = κ * (κ ^ j * t ^ 2) := by rw [pow_succ]; ring
          _ ≤ _ := (mul_le_mul_of_nonneg_left ih hκ.le).trans h
    let R := 2 + |radialEnergy φ d L 1 / κ ^ L|
    have hR : 1 < R := by dsimp [R]; linarith [abs_nonneg (radialEnergy φ d L 1 / κ ^ L)]
    have hfrac : radialEnergy φ d L 1 / κ ^ L < R := by dsimp [R]; linarith [le_abs_self (radialEnergy φ d L 1 / κ ^ L)]
    have hlin := (div_lt_iff₀ (pow_pos hκ L)).1 hfrac
    have hsquare : R ≤ R ^ 2 := by nlinarith [mul_nonneg (sub_nonneg.mpr hR.le) (show 0 ≤ R by linarith)]
    have hRκ : R * κ ^ L ≤ κ ^ L * R ^ 2 := (mul_comm _ _).le.trans
      (mul_le_mul_of_nonneg_left hsquare (pow_pos hκ L).le)
    exact ⟨1, R, zero_lt_one, hR, hlin.trans_le (hRκ.trans (hg L R))⟩

/-- An increase of the terminal energy forces a nonzero frozen adjoint at every chosen block. -/
private lemma frozen_probe_input {p : AbcParam (k + 1)} (d : ℕ) [NeZero d]
    (hi : p.InitStable) (hs : 1 / 2 < p.initCost (Fin.last _)) (l : Layer k) :
    ∀ᶠ φ in paperActivations, ∃ (ξ : Input d) (A : ℝ), ξ ≠ 0 ∧ 0 < A ∧
      AtLimit (fun n z => Soundness.rms (frozenBack (model p d φ) ξ l n z)) A := by
  filter_upwards [smooth_paper, probe_lipschitz, different_energies d (k + 1)] with φ hφ hL hE
  let N := model p d φ
  let Q := radialEnergy φ d (k + 1)
  obtain ⟨b, R, hb, hbR, hQR⟩ := hE
  let c := (Q R - Q b) / (2 * (R - b))
  have hc : 0 < c := div_pos (sub_pos.mpr hQR) (by linarith)
  have hslope : c * (R - b) = (Q R - Q b) / 2 := by
    dsimp only [c]
    field_simp [sub_ne_zero.mpr hbR.ne']
    <;> ring
  have hcont : Continuous (fun t => Q t - c * t) :=
    (radial_continuous hφ d (k + 1)).1.sub (continuous_const.mul continuous_id)
  obtain ⟨t, ht, hmin⟩ := isCompact_Icc.exists_isMinOn (Set.nonempty_Icc.mpr hbR.le) hcont.continuousOn
  have htR : t < R := by
    apply lt_of_le_of_ne ht.2
    intro he
    have h := (isMinOn_iff.mp hmin) b (Set.left_mem_Icc.mpr hbR.le)
    change Q t - c * t ≤ Q b - c * b at h
    rw [he] at h
    nlinarith only [h, hslope, hQR]
  let ξ := constantInput d t
  have hx : ξ ≠ 0 := by
    intro h
    exact (hb.trans_le ht.1).ne' (congrFun h ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩)
  let last : Layer k := Fin.last k
  let X := initRow N ξ last
  let B := frozenBack N ξ l
  let D := inputDifference N t .post last
  let T := inputPostTangent N t last
  have henc : EncodedRows N X := (encode_initial_forward N hφ hi (linearProbe ξ 0)).feature last ξ
  have hB : EncodedRows N B := encoded_seeded_back hφ hi ξ henc l
  obtain ⟨v, hv⟩ := represented_limit N hφ hi hs _ (encode_row_gram N _ _ hB hB)
  have hroot : AtLimit (fun n z => Soundness.rms (B n z)) (Real.sqrt v) := by
    apply atLimit_rms
    simpa only [Training.gram, Soundness.rms_sq, ← pow_two] using hv
  refine ⟨ξ, _, hx, ?_, hroot⟩
  by_contra! hz
  have hz' : Real.sqrt v = 0 := le_antisymm hz (Real.sqrt_nonneg _)
  rw [hz'] at hroot
  have hT := input_tangent_limit (N := N) hφ hL hi hs t last
  have hd := near_size hT.2.2 (encoded_size hφ hi hs hT.2.1).choose_spec
  have hX := encoded_size hφ hi hs henc
  have hdiff := near_gram hT.2.2 (y := liftRows X) hX.choose_spec
  have hprefix := encoded_size hφ hi hs (input_tangent_limit (N := N) hφ hL hi hs t l).1
  have hGram : Tendsto (fun x => Training.gram (liftRows X x) (liftRows T x)) (probeFilter k d) (𝓝 0) := by
    rw [tendsto_zero_iff_abs_tendsto_zero]
    apply squeeze_zero (fun _ => abs_nonneg _) _ (by simpa using (probe_limit hroot).mul hprefix.choose_spec)
    intro x
    rw [show Training.gram (liftRows X x) (liftRows T x) = _ from radial_pairing N t (x.2.1 x.2.2) l]
    exact abs_gram_le_rms _ _
  have hXD : Tendsto (fun x => Training.gram (liftRows X x) (D x)) (probeFilter k d) (𝓝 0) := by
    have h := hdiff.add hGram
    rw [zero_add] at h
    exact h.congr fun x => sub_add_cancel _ _
  let E (s : ℝ) : Statistic k d := fun n z =>
    Training.gram (initRow N (constantInput d s) last n z) (initRow N (constantInput d s) last n z)
  have hElim (s : ℝ) : AtLimit (E s) (Q s) :=
    (probe_initial_grams N hφ hi (constantInput d s) last).1
  let slope := fun x : ProbePoint k d => (atDraw (E (t + x.1)) x - atDraw (E t) x) / x.1
  have hzero : Tendsto slope (probeFilter k d) (𝓝 0) := by
    have h := ((probe_rate (k := k) (d := d)).mul (hd.pow 2)).sub (hXD.const_mul 2)
    simp only [zero_mul, mul_zero, sub_zero] at h
    apply h.congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx'
    let y := initRow N (constantInput d (t + x.1)) last x.2.2 (x.2.1 x.2.2)
    let u := liftRows X x
    let Δ := fun i => (u i - y i) / x.1
    have hsum : (∑ i, y i * y i) - (∑ i, u i * u i) =
        x.1 ^ 2 * (∑ i, Δ i ^ 2) - (2 * x.1) * ∑ i, u i * Δ i := by
      simp only [Finset.mul_sum, ← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl
      intro i _
      dsimp only [Δ]
      field_simp [hx'.1.ne']
      <;> ring
    change x.1 * Soundness.rms Δ ^ 2 - 2 * Training.gram u Δ =
      (Training.gram y y - Training.gram u u) / x.1
    simp only [Soundness.rms_sq, Training.gram]
    rw [← sub_div, hsum]
    field_simp [hx'.1.ne', (Nat.cast_pos.mpr hx'.2 : 0 < (x.2.2 : ℝ)).ne']
    <;> ring
  have hsmall := hzero.eventually_lt_const (half_pos hc)
  change ∀ᶠ a in 𝓝[>] (0 : ℝ), ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, slope (a, z, n) < c / 2 at hsmall
  have haR : ∀ᶠ a : ℝ in 𝓝[>] 0, a < R - t :=
    nhdsWithin_le_nhds (gt_mem_nhds (sub_pos.mpr htR))
  obtain ⟨a, ha, ha', hsm⟩ := ((show ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a from self_mem_nhdsWithin).and
    (haR.and hsmall)).exists
  have hta : t + a ∈ Set.Icc b R := ⟨by linarith [ht.1], by linarith⟩
  have lower := (isMinOn_iff.mp hmin) (t + a) hta
  change Q t - c * t ≤ Q (t + a) - c * (t + a) at lower
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, h₁, h₂, h₃⟩ := ((hElim (t + a)).and ((hElim t).and hsm)).exists
  have hu : (Q (t + a) - Q t) / a ≤ c / 2 :=
    le_of_tendsto ((h₁.sub h₂).div_const a) (h₃.mono fun _ hp => hp.le)
  have := (div_le_iff₀ ha).1 hu
  nlinarith only [this, lower, mul_pos ha hc]

private abbrev lagRatio (N : Network k d) (x : ProbePoint k d) :=
  widthScale x.2.2 (N.param.initCost (Fin.last _) - N.param.stepCost (Fin.last _)) / x.1

private abbrev lagAdjoint (N : Network k d) (ξ : Input d) (l : Layer k) : ProbeRows k d :=
  fun x i => -(probeState N ξ x).back N.act ξ l i /
    (x.1 * widthScale x.2.2 (N.param.stepCost (Fin.last _)))

/-- At every fixed positive rate the old readout drops out of the second seed. -/
private lemma lag_ratio_limit (N : Network k d)
    (h : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _)) :
    Tendsto (lagRatio N) (probeFilter k d) (𝓝 0) := by
  have hw : Tendsto (fun n : ℕ => widthScale n (N.param.initCost (Fin.last _) - N.param.stepCost (Fin.last _)))
      atTop (𝓝 0) := (tendsto_rpow_neg_atTop (sub_pos.mpr h)).comp tendsto_natCast_atTop_atTop
  intro U hU
  refine (eventually_probe (P := fun x => lagRatio N x ∈ U)).2
    (Eventually.of_forall fun a : ℝ => Eventually.of_forall fun _ => ?_)
  have h : Tendsto (fun n : ℕ =>
      widthScale n (N.param.initCost (Fin.last _) - N.param.stepCost (Fin.last _)) / a) atTop (𝓝 0) := by
    simpa using hw.div_const a
  exact h hU

/-- The old transpose acquires a single feature row times a scalar feedback Gram. -/
private lemma probe_transpose_step (N : Network k d) (ξ : Input d) (j : Fin k)
    (x : ProbePoint k d) (hn : 0 < x.2.2) (Y : Fin x.2.2 → ℝ) (i : Fin x.2.2) :
    let w := initWeights N.param (x.2.1 x.2.2)
    Ops.linearT 1 ((probeState N ξ x).hidden j) Y i =
      Ops.linearT 1 (w.hidden j) Y i + (-(x.1 * widthScale x.2.2 (firstExponent N j.succ)) *
        Training.gram (liftRows (unitBack N ξ j.succ) x) Y) * w.x N.act ξ j.castSucc i := by
  let w := initWeights N.param (x.2.1 x.2.2)
  let s := N.param.initCost (Fin.last _)
  have hb (i : Fin x.2.2) : w.back N.act ξ j.succ i / widthScale x.2.2 s =
      liftRows (unitBack N ξ j.succ) x i := by
    rw [initial_back_scale]
    exact mul_div_cancel_left₀ _ (widthScale_ne hn s)
  have he : N.param.stepCost j.succ.castSucc + s - 1 = firstExponent N j.succ := by
    simp [firstExponent, AbcParam.bodyCost, AbcParam.firstIndicator, s] <;> ring
  have h := transpose_step_apply hn N.param w N.act (linearProbe ξ x.1) 0 j Y i s
  simp only [linearProbe, deriv_id, mul_one, hb, he] at h
  change Ops.linearT 1 ((w.step N.act N.param (linearProbe ξ x.1) 0).hidden j) Y i = _
  refine h.trans ?_
  ring

/-- After dividing the new adjoint by the learning rate, its seed is the frozen feature. -/
private lemma lag_adjoint_limit {N : Network k d} (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d)
    (hqs : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (hfirst : ∀ j, 0 ≤ firstExponent N j) (l : Layer k) :
    NearRows (lagAdjoint N ξ l) (liftRows (frozenBack N ξ l)) := by
  let X := fun j => initRow N ξ j
  let last : Layer k := Fin.last k
  have hX (j : Layer k) : EncodedRows N (X j) := (encode_initial_forward N hφ hi (linearProbe ξ 0)).feature j ξ
  have B (j : Layer k) := encoded_seeded_back hφ hi ξ (hX last) j
  have lim {v : Rows k d} (hv : EncodedRows N v) := encoded_size hφ hi hs hv
  obtain ⟨L, hL₀, hLip⟩ := hL.1
  have hcap (y : ℝ) : |deriv N.act y| ≤ L := by
    apply norm_deriv_le_of_lip' (𝕜 := ℝ) (f := N.act) (x₀ := y) hL₀
    exact Eventually.of_forall fun x => hLip x y
  have gate (j : Layer k) {u : ProbeRows k d} {v : Rows k d} (hv : EncodedRows N v)
      (hu : NearRows u (liftRows v)) :
      NearRows (fun x i => u x i * deriv N.act ((probeState N ξ x).h N.act ξ j i))
        (fun x i => liftRows v x i * deriv N.act ((initWeights N.param (x.2.1 x.2.2)).h N.act ξ j i)) :=
    near_product_gate hL.2 hL₀ hcap
      (near_symm (first_prefix_tangent hφ hL.1 hL.2 hi hs ξ (e := 0) le_rfl j (fun i _ => hfirst i)).2.2)
      hu (lim (encoded_mul N hv hv)).choose_spec
  let A := fun j => lagAdjoint N ξ j
  let F := fun j => frozenBack N ξ j
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  induction l using Fin.reverseInduction
  · let U : ProbeRows k d := fun x i => -(probeState N ξ x).readout i / (x.1 * widthScale x.2.2 q)
    have hu : NearRows U (liftRows (X last)) := by
      have hr : Tendsto (fun x => -lagRatio N x) (probeFilter k d) (𝓝 0) := by simpa using (lag_ratio_limit N hqs).neg
      have he := near_add (near_refl (liftRows (X last))) (near_zero_mul hr
        (lim (encoded_readout_column N)).choose_spec)
      simp only [neg_zero, Pi.zero_apply, add_zero] at he
      apply he.congr'
      filter_upwards [probe_pos (k := k) (d := d)] with x hx
      have hU : U x = fun i => liftRows (X last) x i + (-lagRatio N x) * Training.ve (x.2.1 x.2.2).1 i := by
        funext i
        change -((widthScale x.2.2 s * _ - x.1 * widthScale x.2.2 q * deriv id _ * _)) / _ = _
        rw [deriv_id, widthScale_factor hx.2 s q]
        dsimp only [lagRatio, q, s, X, liftRows, initRow, last]
        field_simp [hx.1.ne', widthScale_ne hx.2 (N.param.stepCost (Fin.last _))]
        <;> simp only [trajectory, linearProbe]
        <;> ring
      rw [hU] <;> rfl
    have h := gate last (hX last) hu
    apply h.congr
    intro x
    congr 1
    funext i
    simp only [lagAdjoint, frozenBack, seededBack, Weights.back, Fin.reverseInduction_last,
      replace_readout_h, U, X, last, liftRows, Pi.sub_apply]
    ring
  · rename_i j ih
    let v : Rows k d := fun n z => Ops.linearT 1 ((initWeights N.param z).hidden j) (F j.succ n z)
    let u : ProbeRows k d := fun x => Ops.linearT 1 ((probeState N ξ x).hidden j) (A j.succ x)
    have hv : EncodedRows N v := encoded_initial_mat hi j true (B j.succ)
    have hu : NearRows u (liftRows v) := by
      have hb := encoded_seeded_back hφ hi ξ (encoded_readout_column N) j.succ
      obtain ⟨C, hC⟩ := represented_limit N hφ hi hs _ (encode_row_gram N _ _ hb (B j.succ))
      have hg₀ := near_gram ih (lim hb).choose_spec
      have hg : Tendsto (fun x => Training.gram (liftRows (unitBack N ξ j.succ) x) (A j.succ x))
          (probeFilter k d) (𝓝 C) := by
        have h := hg₀.add (probe_limit hC)
        rw [zero_add] at h
        exact h.congr fun x => sub_add_cancel _ _
      have hcoef := (probe_scale_limit (k := k) (d := d) (hfirst j.succ)).neg.mul hg
      simp only [neg_zero, zero_mul] at hcoef
      have h := near_add (near_transpose N hi j ih) (near_zero_mul hcoef (lim (hX j.castSucc)).choose_spec)
      simp only [Pi.zero_apply, add_zero] at h
      apply h.congr'
      filter_upwards [probe_pos (k := k) (d := d)] with x hx
      have he := funext (probe_transpose_step N ξ j x hx.2 (A j.succ x))
      change _ = Soundness.rms (Ops.linearT 1 ((probeState N ξ x).hidden j) (A j.succ x) - v _ _)
      rw [he] <;> rfl
    have h := gate j.castSucc hv hu
    apply h.congr
    intro x
    let W := probeState N ξ x
    let a := -(x.1 * widthScale x.2.2 q)⁻¹
    have hb : A j.succ x = fun i => a * W.back N.act ξ j.succ i := by
      funext i
      change -_ / _ = -_⁻¹ * _
      ring
    have ha (i : Fin x.2.2) : lagAdjoint N ξ j.castSucc x i =
        u x i * deriv N.act (W.h N.act ξ j.castSucc i) := by
      have hrec : W.back N.act ξ j.castSucc i =
          Ops.linearT 1 (W.hidden j) (W.back N.act ξ j.succ) i * deriv N.act (W.h N.act ξ j.castSucc i) := by
        unfold Weights.back
        rw [Fin.reverseInduction_castSucc] <;> rfl
      change -(W.back N.act ξ j.castSucc i) / _ =
        Ops.linearT 1 (W.hidden j) (A j.succ x) i * _
      rw [hrec, hb, Ops.linearT_smul]
      dsimp only [a, q]
      ring
    have hf (i : Fin x.2.2) : liftRows (F j.castSucc) x i = liftRows v x i *
        deriv N.act ((initWeights N.param (x.2.1 x.2.2)).h N.act ξ j.castSucc i) := by
      simp only [v, F, liftRows, frozenBack, seededBack, Weights.back, Fin.reverseInduction_castSucc, replace_readout_h]
    congr 1
    funext i
    change u x i * _ - liftRows v x i * _ = lagAdjoint N ξ j.castSucc x i - liftRows (F j.castSucc) x i
    rw [ha, hf]

private abbrev secondProbeState (N : Network k d) (ξ : Input d) (x : ProbePoint k d) :=
  state N (linearProbe ξ x.1) 2 (x.2.1 x.2.2)

private abbrev secondExponent (N : Network k d) (l : Layer k) :=
  N.param.stepCost (Fin.last _) + N.param.bodyCost l

private def lagAction (N : Network k d) (ξ : Input d) (l : Layer k) : ProbeRows k d := fun x i =>
  let w := initWeights N.param (x.2.1 x.2.2)
  let v := secondProbeState N ξ x
  (-lagRatio N x * incomingGram w v N.act ξ l) * liftRows (unitBack N ξ l) x i +
    incomingGram (probeState N ξ x) v N.act ξ l * lagAdjoint N ξ l x i

/-- At time two the two past outer products have different readout scales. -/
private lemma lag_action_eq (N : Network k d) (ξ : Input d) (l : Layer k) (x : ProbePoint k d)
    (ha : 0 < x.1) (hn : 0 < x.2.2) :
    hiddenUpdate (initWeights N.param (x.2.1 x.2.2)) (secondProbeState N ξ x) N.act ξ l =
      fun i => (x.1 ^ 2 * widthScale x.2.2 (secondExponent N l)) * lagAction N ξ l x i := by
  let n := x.2.2
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let w := initWeights N.param (x.2.1 n)
  let u := probeState N ξ x
  let v := secondProbeState N ξ x
  rw [block_increment_add w u v]
  funext i
  simp only [Pi.add_apply]
  change blockIncrement w (w.step N.act N.param (linearProbe ξ x.1) 0) v N.act ξ l i +
    blockIncrement u (u.step N.act N.param (linearProbe ξ x.1) 1) v N.act ξ l i = _
  rw [step_contraction N.param hn w v N.act ξ x.1 0 l i, step_contraction N.param hn u v N.act ξ x.1 1 l i,
    initial_back_scale]
  dsimp only [lagAction, lagAdjoint, lagRatio, liftRows, secondExponent]
  change -(x.1 * widthScale n _) * incomingGram w v N.act ξ l * (widthScale n s * _) +
    -(x.1 * widthScale n _) * incomingGram u v N.act ξ l * u.back N.act ξ l i =
      (x.1 ^ 2 * widthScale n (q + _)) * ((-(widthScale n (s - q) / x.1) * _) * _ +
        _ * (-u.back N.act ξ l i / (x.1 * widthScale n q)))
  rw [widthScale_factor hn s q, widthScale_add hn q (N.param.bodyCost l)]
  dsimp only [n, s, q, w, u, v]
  field_simp [ha.ne', widthScale_ne hn (N.param.stepCost (Fin.last _))]
  <;> ring

/-- Multiply a convergent row by a convergent scalar feedback register. -/
private lemma near_weight {v V : ProbeRows k d} {c : ProbePoint k d → ℝ} {a A : ℝ}
    (hv : NearRows v V) (hV : Tendsto (rowSize V) (probeFilter k d) (𝓝 A))
    (hc : Tendsto c (probeFilter k d) (𝓝 a)) :
    NearRows (fun x i => c x * v x i) (fun x i => a * V x i) := by
  apply near_trans (v := fun x i => c x * V x i)
  · have h := hc.abs.mul hv
    simpa only [NearRows, Pi.sub_def, ← mul_sub, Soundness.rms_smul, mul_zero] using h
  · apply near_coeff _ hV
    simpa only [sub_self] using hc.sub_const a

/-- Stop the second forward sweep before a divergent weight can alter its own input. -/
private lemma lag_action_limit {N : Network k d} (hφ : Smooth N.act)
    (hL : GenX.Lip N.act ∧ GenX.Lip (deriv N.act)) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d)
    (hqs : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _))
    (hfirst : ∀ j, 0 ≤ firstExponent N j) (l : Layer k)
    (hprev : ∀ j < l, 0 ≤ secondExponent N j) :
    NearRows (lagAction N ξ l) (fun x i => featureCov N.act l.val ξ ξ * liftRows (frozenBack N ξ l) x i) := by
  let X := fun j => initRow N ξ j
  let Y := fun j (x : ProbePoint k d) => (probeState N ξ x).x N.act ξ j
  let Z := fun j (x : ProbePoint k d) => (secondProbeState N ξ x).x N.act ξ j
  let F := fun j => frozenBack N ξ j
  let Q := fun (j : Layer k) => featureCov N.act j.val ξ ξ
  have hX (j : Layer k) : EncodedRows N (X j) := (encode_initial_forward N hφ hi (linearProbe ξ 0)).feature j ξ
  have lim {v : Rows k d} (hv : EncodedRows N v) := encoded_size hφ hi hs hv
  have hF (j : Layer k) := encoded_seeded_back hφ hi ξ (hX (Fin.last k)) j
  have hY (j : Layer k) : NearRows (Y j) (liftRows (X j)) :=
    near_symm (first_prefix_tangent hφ hL.1 hL.2 hi hs ξ (e := 0) le_rfl j (fun i _ => hfirst i)).2.1
  let G (t : ℕ) (j : Layer k) (x : ProbePoint k d) :=
    incomingGram (state N (linearProbe ξ x.1) t (x.2.1 x.2.2)) (secondProbeState N ξ x) N.act ξ j
  have localTerm (j : Layer k) (h₀ : Tendsto (G 0 j) (probeFilter k d) (𝓝 (Q j)))
      (h₁ : Tendsto (G 1 j) (probeFilter k d) (𝓝 (Q j))) :
      NearRows (lagAction N ξ j) (fun x i => Q j * liftRows (F j) x i) := by
    have hc := (lag_ratio_limit N hqs).neg.mul h₀
    simp only [neg_zero, zero_mul] at hc
    have h := near_add (near_zero_mul hc (lim (encoded_seeded_back hφ hi ξ (encoded_readout_column N) j)).choose_spec)
      (near_weight (lag_adjoint_limit hφ hL hi hs ξ hqs hfirst j) (lim (hF j)).choose_spec h₁)
    simp only [Pi.zero_apply, zero_add] at h
    exact h
  let close := fun j => NearRows (lagAction N ξ j) (fun x i => Q j * liftRows (F j) x i)
  have vanish (j : Layer k) (hj : 0 ≤ secondExponent N j) (h : close j) :
      NearRows (fun x => hiddenUpdate (initWeights N.param (x.2.1 x.2.2)) (secondProbeState N ξ x) N.act ξ j) 0 := by
    have hlim := (lim (hF j)).choose_spec.const_mul |Q j|
    have hsize := near_size h (A := |Q j| * (lim (hF j)).choose) (by
      refine hlim.congr fun x => ?_
      simp only [rowSize, Soundness.rms_smul]
      rfl)
    have hc := ((probe_rate (k := k) (d := d)).pow 2).mul (probe_power (k := k) (d := d) hj)
    simp only [zero_pow (by norm_num : 2 ≠ 0), zero_mul] at hc
    apply (near_zero_mul hc hsize).congr'
    filter_upwards [probe_pos (k := k) (d := d)] with x hx
    rw [lag_action_eq N ξ j x hx.1 hx.2]
  have sweep (j : Layer k) (hprev : ∀ i < j, 0 ≤ secondExponent N i) :
      close j ∧ (0 ≤ secondExponent N j → NearRows (Z j) (liftRows (X j))) := by
    induction j using Fin.induction with
    | zero =>
      have h := localTerm 0 tendsto_const_nhds tendsto_const_nhds
      refine ⟨h, fun hj => near_lip hL.1 ?_⟩
      apply (vanish 0 hj h).congr
      intro x
      congr 1
      funext i
      simp only [hiddenUpdate, Fin.cases_zero, Weights.h, Fin.induction_zero, Pi.sub_apply,
        Pi.zero_apply, sub_zero, Training.hid, Ops.linear_apply, sub_mul, Finset.sum_sub_distrib]
    | succ j ih =>
      have hpre := (ih (fun i hi => hprev i (hi.trans j.castSucc_lt_succ))).2 (hprev _ j.castSucc_lt_succ)
      have hQ := probe_limit (probe_initial_grams N hφ hi ξ j.castSucc).1
      have hsize := (lim (hX j.castSucc)).choose_spec
      have h := localTerm j.succ (near_selfGram (near_refl _) hpre hsize hQ)
        (near_selfGram (hY _) hpre hsize hQ)
      refine ⟨h, fun hj => near_lip hL.1 ?_⟩
      have hsweep := near_add (near_matrix N hi j hpre) (vanish j.succ hj h)
      simp only [Pi.zero_apply, add_zero] at hsweep
      apply hsweep.congr
      intro x
      congr 1
      funext i
      simp only [hiddenUpdate, Fin.cases_succ, Weights.h, Fin.induction_succ, liftRows, X, Z,
        initRow, Weights.x, Ops.linear_apply, Pi.sub_apply, Pi.add_apply, sub_mul, Finset.sum_sub_distrib, mul_one]
      ring
  exact (sweep l hprev).1

/-- The first supercritical block has a nonzero normalized self-action on a linear-loss probe. -/
private lemma supercritical_action_lower (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hi : p.InitStable) (hstrict : 1 / 2 < p.initCost (Fin.last _))
    (t : ℕ) (seed : ℝ) (l : Layer k)
    (hstep : (t = 1 ∧ seed = p.initCost (Fin.last _)) ∨
      (t = 2 ∧ seed = p.stepCost (Fin.last _) ∧ seed < p.initCost (Fin.last _) ∧
        ∀ i, 0 ≤ p.initCost (Fin.last _) + p.bodyCost i))
    (hprev : ∀ j < l, 0 ≤ seed + p.bodyCost j) (hl : seed + p.bodyCost l < 0) :
    ∀ᶠ φ in paperActivations, ∃ (ξ : Input d) (u : Routine d), ξ ≠ 0 ∧
      (∀ j, u.sample j = ξ ∧ u.loss j = id) ∧ 0 < u.η ∧
      Lower (fun _ z => Soundness.rms (hiddenUpdate (initWeights p z)
        (state (model p d φ) u t z) φ ξ l)) (seed + p.bodyCost l) := by
  rcases hstep with ⟨rfl, rfl⟩ | ⟨rfl, rfl, hlag, hfirst⟩
  · filter_upwards [smooth_paper, probe_lipschitz, activation_witnesses] with φ hφ hLip hw
    let N := model p d φ
    let ξ : Input d := fun _ => 1
    have hx : ξ ≠ 0 := by
      intro h
      exact one_ne_zero (congrFun h ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩)
    obtain ⟨a, ha, hlow⟩ := immediate_probe_lower N hφ hLip hi hstrict ξ l hprev
      (featureCov_diag_pos hφ hw.1 ξ hx l.val) (body_diagonal_pos N hφ hw.1 hw.2 ξ hx l)
    exact ⟨ξ, linearProbe ξ a, hx, fun _ => ⟨rfl, rfl⟩, ha, hlow⟩
  · filter_upwards [smooth_paper, probe_lipschitz, activation_witnesses,
      frozen_probe_input d hi hstrict l] with φ hφ hL ha hinput
    obtain ⟨ξ, A, hx, hA, hF⟩ := hinput
    let N := model p d φ
    let Q := featureCov φ l.val ξ ξ
    have hQ : 0 < Q := featureCov_diag_pos hφ ha.1 ξ hx l.val
    have hv := lag_action_limit (N := N) hφ hL hi hstrict ξ hlag hfirst l hprev
    have hsize : Tendsto (rowSize (fun x i => Q * liftRows (frozenBack N ξ l) x i))
        (probeFilter k d) (𝓝 (Q * A)) := by
      refine ((probe_limit hF).const_mul Q).congr fun x => ?_
      simp only [rowSize, Soundness.rms_smul, abs_of_pos hQ]
      try rfl
    have hqa := mul_pos hQ hA
    have H := (near_size hv hsize).eventually_const_le (half_lt_self hqa)
    change ∀ᶠ a in 𝓝[>] (0 : ℝ), ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
      Q * A / 2 ≤ Soundness.rms (lagAction N ξ l (a, z, n)) at H
    obtain ⟨a, hpos, hw⟩ := ((show ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a from self_mem_nhdsWithin).and H).exists
    refine ⟨ξ, linearProbe ξ a, hx, fun _ => ⟨rfl, rfl⟩, hpos,
      a ^ 2 * (Q * A / 2), mul_pos (sq_pos_of_pos hpos) (half_pos hqa), ?_⟩
    filter_upwards [hw] with z hz
    filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
    let S := widthScale n (secondExponent N l)
    have hS : 0 < S := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
    rw [abs_of_nonneg (Soundness.rms_nonneg _)]
    refine le_of_le_of_eq ?_
      (congrArg Soundness.rms (lag_action_eq N ξ l (a, z, n) hpos hnpos)).symm
    rw [Soundness.rms_smul, abs_of_pos (mul_pos (sq_pos_of_pos hpos) hS)]
    change a ^ 2 * (Q * A / 2) * S ≤ (a ^ 2 * S) * _
    rw [mul_right_comm (a ^ 2) (Q * A / 2) S]
    exact mul_le_mul_of_nonneg_left hn (mul_nonneg (sq_nonneg a) hS.le)

/-- A negative minimum forces a diverging preactivation at a first offending layer [MP:619–625, 292–296]. -/
theorem negative_r_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : p.r < 0) : ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  by_cases hstrict : 1 / 2 < p.initCost (Fin.last _)
  case neg =>
    filter_upwards [smooth_paper] with φ hφ
    intro hs
    exact hstrict (strict_readout_of_stable (model p d φ) hφ hs)
  let s := p.initCost (Fin.last _)
  let q := p.stepCost (Fin.last _)
  have use_step (t : ℕ) (seed : ℝ)
      (hstep : (t = 1 ∧ seed = s) ∨
        (t = 2 ∧ seed = q ∧ seed < s ∧ ∀ i, 0 ≤ s + p.bodyCost i))
      (hbad : ∃ i, seed + p.bodyCost i < 0) :
      ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
    obtain ⟨l, hl, hprev⟩ := first_negative_layer (fun i => seed + p.bodyCost i) hbad
    filter_upwards [supercritical_action_lower p d hi hstrict t seed l hstep hprev hl] with φ hw
    obtain ⟨ξ, u, _, _, _, A, hA, hlow⟩ := hw
    intro hs
    obtain ⟨B, hbound⟩ := stable_hidden_action (model p d φ) hi hs u t ξ l
    letI : IsProbabilityMeasure (widthLaw k d) := by
      unfold widthLaw
      infer_instance
    obtain ⟨z, hz, hb⟩ := (hlow.and hbound).exists
    obtain ⟨n, hn, hB, hlarge⟩ :=
      (hz.and (hb.and (width_multiple_gt hA hl (B (initialHistory (model p d φ) z))))).exists
    exact (not_le_of_gt hlarge) (hn.trans hB)
  by_cases immediate : ∃ i, s + p.bodyCost i < 0
  · exact use_step 1 s (Or.inl ⟨rfl, rfl⟩) immediate
  · have hfirst (i : Layer k) : 0 ≤ s + p.bodyCost i :=
      le_of_not_gt (fun h => immediate ⟨i, h⟩)
    obtain ⟨l, _, heq⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
    change p.r = p.layerR l at heq
    have hl : p.layerR l < 0 := by rwa [← heq]
    change min s q + p.bodyCost l < 0 at hl
    have hqs : q < s := by
      by_contra! hsq
      rw [min_eq_left hsq] at hl
      exact (not_lt_of_ge (hfirst l)) hl
    rw [min_eq_right hqs.le] at hl
    exact use_step 2 q (Or.inr ⟨rfl, rfl, hqs, hfirst⟩) ⟨l, hl⟩

/-- Only the initial readout supplies the adjoint in the first hidden update. -/
private def firstBodyRate (p : AbcParam (k + 1)) : ℝ :=
  p.r + (p.initCost (Fin.last _) - min (p.initCost (Fin.last _)) (p.stepCost (Fin.last _)))

/-- The trained readout pairs the initial feature with the new one on the training input. -/
private lemma first_logit_split (N : Network k d) (u : Routine d) (ξ : Input d)
    (hx : u.sample 0 = ξ) (hloss : u.loss 0 = id) (e : ℝ) {n : ℕ} (hn : 0 < n)
    (z : Draw k d n) :
    let v := initWeights N.param z
    let w := state N u 1 z
    let x := v.x N.act ξ (Fin.last k)
    let y := w.x N.act ξ (Fin.last k)
    logits N u 1 ξ n z - initialLogit N ξ n z =
      -(u.η * widthScale n (N.param.stepCost (Fin.last _) - 1)) * Training.gram x y +
      widthScale n (N.param.initCost (Fin.last _) + e - 1) *
        Training.gram (Training.ve z.1) (fun i => (y i - x i) / widthScale n e) := by
  let v := initWeights N.param z
  let w := state N u 1 z
  let x := v.x N.act ξ (Fin.last k)
  let y := w.x N.act ξ (Fin.last k)
  let q := N.param.stepCost (Fin.last _)
  let s := N.param.initCost (Fin.last _)
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
  have he : widthScale n e ≠ 0 := (Real.rpow_pos_of_pos hn' _).ne'
  have hpower (b : ℝ) : widthScale n (b - 1) = widthScale n b * n := by
    simp only [widthScale, show -(b - 1) = -b + 1 by ring, Real.rpow_add hn', Real.rpow_one]
  have hsum : widthScale n (s + e) = widthScale n s * widthScale n e := by
    simp only [widthScale, show -(s + e) = -s + -e by ring, Real.rpow_add hn']
  have hw (i : Fin n) : w.readout i - v.readout i = -(u.η * widthScale n q) * x i := by
    change v.readout i - u.η * widthScale n q * deriv (u.loss 0) (v.f N.act (u.sample 0)) *
      v.x N.act (u.sample 0) (Fin.last k) i - v.readout i = _
    rw [hloss, deriv_id, hx]
    dsimp only [x]
    ring
  change w.f N.act ξ - v.f N.act ξ = -(u.η * widthScale n (q - 1)) * Training.gram x y +
    widthScale n (s + e - 1) * Training.gram (Training.ve z.1) (fun i => (y i - x i) / widthScale n e)
  rw [logit_change, hpower q, hpower (s + e), hsum]
  apply congrArg₂ (· + ·)
  · change (∑ i, (w.readout i - v.readout i) * y i) = _
    simp only [hw, Training.gram]
    calc
      _ = -(u.η * widthScale n q) * ∑ i, x i * y i := by
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => mul_assoc _ _ _
      _ = _ := by field_simp [hn'.ne'] <;> ring
  · change (∑ i, widthScale n s * Training.ve z.1 i * (y i - x i)) = _
    have hf : (∑ i, Training.ve z.1 i * ((y i - x i) / widthScale n e)) =
        (∑ i, Training.ve z.1 i * (y i - x i)) / widthScale n e := by
      simp only [Finset.sum_div, mul_div_assoc]
    simp only [Training.gram, hf, mul_assoc, ← Finset.mul_sum]
    field_simp [hn'.ne', he] <;> ring

/-- The surviving terms in the first variation come from the minimizing hidden blocks. -/
private def firstBodyDiagonal (N : Network k d) (ξ : Input d) : ℝ :=
  ∑ l : Layer k, if N.param.layerR l = N.param.r then bodyKernel N l ξ ξ else 0

/-- Transposing the old matrix moves the forward tangent pairing to the previous gate. -/
private lemma tangent_pairing (N : Network k d) (ξ : Input d) (e : ℝ) {n : ℕ} (z : Draw k d n) :
    Training.gram (Training.ve z.1) (gatedTangent N ξ e (Fin.last k) n z) =
      ∑ j : Layer k, liveBlock N e j * featureCov N.act j.val ξ ξ *
        Training.gram (unitBack N ξ j n z) (unitBack N ξ j n z) := by
  classical
  let B := fun j => unitBack N ξ j n z
  let T := fun j => probeTangent N ξ e j n z
  let c := fun j => liveBlock N e j * featureCov N.act j.val ξ ξ
  let v := fun j => c j * Training.gram (B j) (B j)
  have scale (b t : Fin n → ℝ) (u : ℝ) : Training.gram b (fun i => t i + u * b i) =
      Training.gram b t + u * Training.gram b b := by
    simp only [Training.gram, mul_add, mul_left_comm _ u, Finset.sum_add_distrib,
      ← Finset.mul_sum, add_div, mul_div_assoc]
  have pref (l : Layer k) : Training.gram (B l) (T l) =
      ∑ j ∈ Finset.univ.filter (· ≤ l), v j := by
    induction l using Fin.induction with
    | zero =>
      have heq : Finset.univ.filter (· ≤ (0 : Layer k)) = {0} := by
        ext i
        simp
      rw [heq, Finset.sum_singleton]
      simpa only [T, probeTangent, Fin.induction_zero, v, c, featureCov, Fin.val_zero, zero_add,
        Training.gram, mul_zero, Finset.sum_const_zero, zero_div] using scale (B 0) (fun _ => 0) (c 0)
    | succ j ih =>
      have heq : Finset.univ.filter (· ≤ j.succ) =
          insert j.succ (Finset.univ.filter (· ≤ j.castSucc)) := by
        ext i
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
        change i.val ≤ j.val + 1 ↔ i = j.succ ∨ i.val ≤ j.val
        rw [Fin.ext_iff]
        change i.val ≤ j.val + 1 ↔ i.val = j.val + 1 ∨ i.val ≤ j.val
        omega
      have hnot : j.succ ∉ Finset.univ.filter (· ≤ j.castSucc) := by
        simp [not_le.mpr j.castSucc_lt_succ]
      rw [heq, Finset.sum_insert hnot, ← ih]
      let w := initWeights N.param z
      let g := fun m => deriv N.act (w.h N.act ξ j.castSucc m)
      let t := Ops.linear 1 (w.hidden j) (fun m => g m * T j.castSucc m)
      have ht : T j.succ = fun i => t i + c j.succ * B j.succ i := by
        simp only [T, t, c, B, probeTangent, Fin.induction_succ, g, w]
      have hb (m : Fin n) : B j.castSucc m =
          Ops.linearT 1 (w.hidden j) (B j.succ) m * g m := by
        unfold B unitBack seededBack Weights.back
        rw [Fin.reverseInduction_castSucc]
        rfl
      have hswap : Training.gram (B j.succ) t = Training.gram (B j.castSucc) (T j.castSucc) := by
        rw [show t = Ops.linear 1 (w.hidden j) (fun m => g m * T j.castSucc m) from rfl, gram_pull]
        simp only [Training.gram, hb, mul_assoc]
      rw [ht, scale, hswap, add_comm]
  have hlast (i : Fin n) : Training.ve z.1 i * gatedTangent N ξ e (Fin.last k) n z i =
      B (Fin.last k) i * T (Fin.last k) i := by
    simp only [B, T, unitBack, seededBack, Weights.back, Fin.reverseInduction_last,
      replace_readout_h, gatedTangent, mul_assoc]
  calc
    _ = Training.gram (B (Fin.last k)) (T (Fin.last k)) := by simp only [Training.gram, hlast]
    _ = _ := by
      have hp := pref (Fin.last k)
      rw [Finset.filter_true_of_mem (fun j _ => Fin.le_last j)] at hp
      simpa [v, c, B] using hp

/-- Small-step expansion of the two empirical overlaps before the trained readout [MP:675–717, 824–843]. -/
private lemma first_overlap_expansion (p : AbcParam (k + 1)) (hi : p.InitStable)
    (hstrict : 1 / 2 < p.initCost (Fin.last _)) (he : 0 ≤ firstBodyRate p)
    (ξ : Input d) (hx : ξ ≠ 0) :
    ∀ᶠ φ in paperActivations, ∀ ε : ℝ, 0 < ε → ∀ᶠ a in 𝓝[>] (0 : ℝ),
      ∀ u : Routine d, u.η = a → u.sample 0 = ξ → u.loss 0 = id →
      ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
        let x := (initWeights p (z n)).x φ ξ (Fin.last k)
        let y := (state (model p d φ) u 1 (z n)).x φ ξ (Fin.last k)
        |Training.gram x y - featureCov φ (k + 1) ξ ξ| ≤ ε ∧
          |Training.gram (Training.ve (z n).1) (fun i => (y i - x i) / widthScale n (firstBodyRate p))
            / a + firstBodyDiagonal (model p d φ) ξ| ≤ ε := by
  filter_upwards [smooth_paper, probe_lipschitz] with φ hφ hLip
  let N := model p d φ
  let e := firstBodyRate p
  let last : Layer k := Fin.last k
  let X := initRow N ξ last
  let Y : ProbeRows k d := fun x => (probeState N ξ x).x φ ξ last
  let V : ProbeRows k d := liftRows (fun _ z => Training.ve z.1)
  let Q := featureCov φ (k + 1) ξ ξ
  let K := firstBodyDiagonal N ξ
  have diff (j : Layer k) : firstExponent N j - e = p.layerR j - p.r := by
    dsimp only [firstExponent, e, N, model, firstBodyRate, AbcParam.layerR]
    ring
  have bound (j : Layer k) : e ≤ firstExponent N j := by
    have h := Finset.inf'_le p.layerR (Finset.mem_univ j)
    change p.r ≤ p.layerR j at h
    linarith only [diff j, h]
  have live (j : Layer k) : firstExponent N j = e ↔ p.layerR j = p.r := by
    rw [← sub_eq_zero, diff, sub_eq_zero]
  obtain ⟨hD, hX, _⟩ := first_prefix_tangent (N := N) hφ hLip.1 hLip.2 hi hstrict ξ he last
    (fun j _ => bound j)
  have lim {v : Rows k d} (hv : EncodedRows N v) := encoded_size hφ hi hstrict hv
  have hxsize := lim (v := X) ((encode_initial_forward N hφ hi (linearProbe ξ 0)).feature last ξ)
  have hcross := near_gram hX hxsize.choose_spec
  have hQ : Tendsto (fun x => Training.gram (liftRows X x) (Y x)) (probeFilter k d) (𝓝 Q) := by
    have h := (probe_limit (probe_initial_grams N hφ hi ξ last).1).sub hcross
    rw [sub_zero] at h
    exact h.congr fun x => sub_sub_cancel _ _
  have hv := near_gram hD (lim (encoded_readout_column N)).choose_spec
  have hK : Tendsto (fun x => Training.gram (V x) (liftRows (gatedTangent N ξ e last) x))
      (probeFilter k d) (𝓝 K) := by
    simp only [V, liftRows, last, tangent_pairing]
    unfold K firstBodyDiagonal
    apply tendsto_finsetSum Finset.univ
    intro j _
    have h := (probe_limit (probe_initial_grams N hφ hi ξ j).2).const_mul
      (liveBlock N e j * featureCov φ j.val ξ ξ)
    by_cases hj : N.param.layerR j = N.param.r
    · simp only [liveBlock, if_pos ((live j).2 hj), if_pos hj, bodyKernel, one_mul]
      simp only [liveBlock, if_pos ((live j).2 hj), one_mul] at h
      exact h
    · simpa only [liveBlock, if_neg (fun heq => hj ((live j).1 heq)), if_neg hj, zero_mul] using h
  have hB : Tendsto (fun x => Training.gram (V x) (probeDifference N ξ e .post last x))
      (probeFilter k d) (𝓝 K) := by
    have h := hv.add hK
    rw [zero_add] at h
    exact h.congr fun x => sub_add_cancel _ _
  intro ε hε
  have h1 := (Metric.tendsto_nhds.mp hQ ε hε).and (Metric.tendsto_nhds.mp hB ε hε)
  change ∀ᶠ a in 𝓝[>] (0 : ℝ), ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, _ at h1
  filter_upwards [h1] with a ha
  intro u hu hξ hloss
  filter_upwards [ha] with z hz
  filter_upwards [hz] with n hn
  have hw : state N u 1 (z n) = state N (linearProbe ξ a) 1 (z n) := by
    simp only [state, trajectory, Weights.step, linearProbe, hu, hξ, hloss]
  change |Training.gram (X n (z n)) ((state N u 1 (z n)).x φ ξ last) - Q| ≤ ε ∧ _
  rw [show state (model p d φ) u 1 (z n) = _ from hw]
  let x : ProbePoint k d := (a, z, n)
  let v := Training.ve (z n).1
  let Yₙ := Y x
  let Xₙ := X n (z n)
  let S := widthScale n e
  have hb : Training.gram v (fun i => (Yₙ i - Xₙ i) / S) / a + K =
      -(Training.gram (V x) (probeDifference N ξ e .post last x) - K) := by
    change ((∑ i, v i * ((Yₙ i - Xₙ i) / S)) / (n : ℝ)) / a + K =
      -((∑ i, v i * ((Xₙ i - Yₙ i) / (a * S))) / (n : ℝ) - K)
    have hsum : ∑ i, v i * ((Xₙ i - Yₙ i) / (a * S)) =
        -(∑ i, v i * ((Yₙ i - Xₙ i) / S)) / a := by
      rw [← Finset.sum_neg_distrib, Finset.sum_div]
      apply Finset.sum_congr rfl
      intro i _
      simp only [div_eq_mul_inv, mul_inv_rev]
      ring
    rw [hsum]
    ring
  refine ⟨?_, ?_⟩
  · simpa only [Real.dist_eq] using hn.1.le
  · refine (congrArg abs hb).trans_le ?_
    rw [abs_neg]
    simpa only [Real.dist_eq] using hn.2.le

/-- The two hidden-row overlaps have opposite signs at a small positive linear-loss step. -/
private lemma first_probe_overlaps (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hstrict : 1 / 2 < p.initCost (Fin.last _)) (he : 0 ≤ firstBodyRate p) :
    ∀ᶠ φ in paperActivations, ∃ (ξ : Input d) (u : Routine d) (A B : ℝ),
      ξ ≠ 0 ∧ u.sample 0 = ξ ∧ u.loss 0 = id ∧ 0 < u.η ∧ 0 < A ∧ 0 < B ∧
      ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop,
        let x := (initWeights p (z n)).x φ ξ (Fin.last k)
        let y := (state (model p d φ) u 1 (z n)).x φ ξ (Fin.last k)
        A ≤ Training.gram x y ∧
          Training.gram (Training.ve (z n).1) (fun i => (y i - x i) / widthScale n (firstBodyRate p)) ≤ -B := by
  classical
  let ξ : Input d := fun _ => 1
  have hx : ξ ≠ 0 := by
    intro h
    have h₁ : (1 : ℝ) = 0 := congrFun h ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩
    exact one_ne_zero h₁
  filter_upwards [first_overlap_expansion p hi hstrict he ξ hx, smooth_paper, activation_witnesses]
    with φ hexp hφ ha
  let N := model p d φ
  let Q := featureCov φ (k + 1) ξ ξ
  let K := firstBodyDiagonal N ξ
  have hQ : 0 < Q := featureCov_diag_pos hφ ha.1 ξ hx (k + 1)
  have hdiag (l : Layer k) : 0 < bodyKernel N l ξ ξ :=
    body_diagonal_pos N hφ ha.1 ha.2 ξ hx l
  obtain ⟨l, _, hl⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty p.layerR
  change p.r = p.layerR l at hl
  have hK : 0 < K := by
    change 0 < ∑ i : Layer k, if p.layerR i = p.r then bodyKernel N i ξ ξ else 0
    apply Finset.sum_pos'
    · intro i _
      split
      · exact (hdiag i).le
      · exact le_rfl
    · refine ⟨l, Finset.mem_univ l, ?_⟩
      rw [if_pos hl.symm]
      exact hdiag l
  let ε := min Q K / 2
  have hε : 0 < ε := half_pos (lt_min hQ hK)
  have hpos : ∀ᶠ a : ℝ in 𝓝[>] 0, 0 < a := self_mem_nhdsWithin
  obtain ⟨a, hα, h⟩ := (hpos.and (hexp ε hε)).exists
  let u : Routine d :=
    ⟨a, fun _ => ξ, fun _ => id, fun _ => differentiable_id,
      fun _ => by simpa only [deriv_id'] using (continuous_const : Continuous (fun _ : ℝ => (1 : ℝ)))⟩
  refine ⟨ξ, u, Q / 2, a * (K / 2), hx, rfl, rfl, hα, half_pos hQ,
    mul_pos hα (half_pos hK), ?_⟩
  filter_upwards [h u rfl rfl rfl] with z hz
  filter_upwards [hz] with n hn
  obtain ⟨h₁, h₂⟩ := hn
  constructor
  · have hεQ : ε ≤ Q / 2 := by
      dsimp only [ε]
      linarith only [min_le_left Q K]
    change |_ - Q| ≤ ε at h₁
    linarith only [(abs_le.mp h₁).1, hεQ]
  · have hεK : ε ≤ K / 2 := by
      dsimp only [ε]
      linarith only [min_le_right Q K]
    have hu := (abs_le.mp h₂).2
    change _ + K ≤ ε at hu
    have hdiv : Training.gram (Training.ve (z n).1)
        (fun i => ((state N u 1 (z n)).x φ ξ (Fin.last k) i -
          (initWeights p (z n)).x φ ξ (Fin.last k) i) / widthScale n (firstBodyRate p)) / a ≤ -(K / 2) := by
      linarith only [hu, hεK]
    exact ((div_le_iff₀ hα).mp hdiv).trans_eq (by ring)

/-- Diverging output scalings have a noncancelling logit witness [MP:773–779, 1105–1115]. -/
theorem bad_output_unstable (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hi : p.InitStable)
    (hr : 0 ≤ p.r) (hb : p.stepCost (Fin.last _) < 1 ∨ p.initCost (Fin.last _) + p.r < 1) :
    ∀ᶠ φ in paperActivations, ¬ Stable (model p d φ) := by
  by_cases hstrict : 1 / 2 < p.initCost (Fin.last _)
  case neg =>
    filter_upwards [smooth_paper] with φ hφ
    intro hs
    exact hstrict (strict_readout_of_stable (model p d φ) hφ hs)
  let s := p.initCost (Fin.last _)
  let q := p.stepCost (Fin.last _)
  let e := firstBodyRate p
  have he : 0 ≤ e := add_nonneg hr (sub_nonneg.mpr (min_le_left s q))
  have hbad : q - 1 < 0 ∨ s + e - 1 < 0 := by
    rcases hb with hq | hs
    · exact Or.inl (sub_neg.mpr hq)
    · by_cases h : s ≤ q
      · have heq : e = p.r := by
          change p.r + (s - min s q) = p.r
          rw [min_eq_left h, sub_self, add_zero]
        rw [heq]
        exact Or.inr (sub_neg.mpr hs)
      · have hqs := lt_of_not_ge h
        change s + p.r < 1 at hs
        exact Or.inl (by linarith only [hqs, hs, hr])
  filter_upwards [first_probe_overlaps p d hi hstrict he] with φ h
  obtain ⟨ξ, u, A, B, _, hx, hloss, hη, hA, hB, hrows⟩ := h
  let N := model p d φ
  intro hstable
  obtain ⟨C₀, hc₀⟩ := (hstable.2 u 0 ξ).2
  obtain ⟨C₁, hc₁⟩ := (hstable.2 u 1 ξ).2
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, hz, h₀, h₁⟩ := (hrows.and (hc₀.and hc₁)).exists
  let M := C₀ (initialHistory N z) + C₁ (initialHistory N z)
  have hbound : ∀ᶠ n in atTop,
      (u.η * A) * widthScale n (q - 1) + B * widthScale n (s + e - 1) ≤ M := by
    filter_upwards [hz, h₀, h₁, eventually_gt_atTop (0 : ℕ)] with n hxn h0n h1n hn
    let x := (initWeights p (z n)).x φ ξ (Fin.last k)
    let y := (state N u 1 (z n)).x φ ξ (Fin.last k)
    obtain ⟨hxy, hv⟩ := hxn
    have hu := mul_le_mul_of_nonneg_left hxy
      (mul_nonneg hη.le (Real.rpow_nonneg (Nat.cast_nonneg n) (-(q - 1))))
    have ho := mul_le_mul_of_nonneg_left hv
      (Real.rpow_nonneg (Nat.cast_nonneg n) (-(s + e - 1)))
    change u.η * widthScale n (q - 1) * A ≤ u.η * widthScale n (q - 1) * Training.gram x y at hu
    change widthScale n (s + e - 1) *
      Training.gram (Training.ve (z n).1) (fun i => (y i - x i) / widthScale n e) ≤
      widthScale n (s + e - 1) * -B at ho
    have hlog := first_logit_split N u ξ hx hloss e hn (z n)
    change logits N u 1 ξ n (z n) - initialLogit N ξ n (z n) =
      -(u.η * widthScale n (q - 1)) * Training.gram x y + widthScale n (s + e - 1) *
      Training.gram (Training.ve (z n).1) (fun i => (y i - x i) / widthScale n e) at hlog
    change |initialLogit N ξ n (z n)| ≤ C₀ (initialHistory N z) at h0n
    change |logits N u 1 ξ n (z n)| ≤ C₁ (initialHistory N z) at h1n
    dsimp only [M]
    linarith only [hu, ho, hlog, (abs_le.mp h0n).2, (abs_le.mp h1n).1]
  rcases hbad with hq | hs
  · obtain ⟨n, hn, hlarge⟩ := (hbound.and (width_multiple_gt (mul_pos hη hA) hq M)).exists
    have hnonneg : 0 ≤ B * widthScale n (s + e - 1) :=
      mul_nonneg hB.le (Real.rpow_nonneg (Nat.cast_nonneg n) _)
    linarith only [hn, hlarge, hnonneg]
  · obtain ⟨n, hn, hlarge⟩ := (hbound.and (width_multiple_gt hB hs M)).exists
    have hnonneg : 0 ≤ (u.η * A) * widthScale n (q - 1) :=
      mul_nonneg (mul_pos hη hA).le (Real.rpow_nonneg (Nat.cast_nonneg n) _)
    linarith only [hn, hlarge, hnonneg]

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
