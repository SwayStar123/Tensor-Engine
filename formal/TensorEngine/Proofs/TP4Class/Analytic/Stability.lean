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
  -- Stop the new forward sweep at the input to l. Its overlap with the training feature
  -- is positive near η = 0. At step one the normalized adjoint has positive Gaussian energy.
  -- At step two, divide the new readout by the width scale at the updated readout: its leading row is -η x₀.
  -- For the frozen-feature adjoint the terminal second moment is E[(φ(H)φ′(H))²] > 0.
  -- Conditional Gaussian regression gives Mᵢ ≥ E[φ′(Hᵢ)²] Mᵢ₊₁. Continuity preserves this
  -- lower bound and the incoming Gram at a small fixed η. The first update is smaller by n^(seed - s).
  sorry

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

/-- The surviving terms in the first variation come from the minimizing hidden blocks. -/
private def firstBodyDiagonal (N : Network k d) (ξ : Input d) : ℝ :=
  ∑ l : Layer k, if N.param.layerR l = N.param.r then bodyKernel N l ξ ξ else 0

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
  -- Each block update is a fixed rank-one matrix times a. Its first variation against ve
  -- is minus the incoming Gram times the normalized adjoint energy. After rescaling, exactly
  -- the minimizing blocks survive, giving firstBodyDiagonal by the Gaussian backward recursion.
  -- Use initial operator norms and empirical fourth moments of the tangent rows to bound the
  -- RMS Taylor remainder by O(a² * widthScale n (firstBodyRate p)) before dividing by a.
  sorry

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
