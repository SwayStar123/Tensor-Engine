import TensorEngine.Proofs.Programs.OuterRate.Pathwise
import TensorEngine.Proofs.Programs.NonSmooth.Dir
import TensorEngine.Proofs.TP4Class.Analytic.Stability

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs Programs.NoRank.Initial Programs.OuterRate
open scoped BigOperators ENNReal Topology

open private TensorEngine.Programs.OuterRate.exists_eventual_cutoffs from
  TensorEngine.Proofs.Programs.OuterRate.Pathwise
open private initFeature_snoc continuous_initFeature initReadoutJoin initReadoutJoin_mp from
  TensorEngine.Proofs.TP4Class.Analytic.Program
open private continuous_logits from TensorEngine.Proofs.TP4Class.Analytic.Kernel
open private linearProbe from TensorEngine.Proofs.TP4Class.Analytic.Stability

variable {k d : ℕ}

/-- A nonzero initial evaluation tending to zero can bound the width of any measurable statistic. -/
private theorem starUpper_of_vanishing_evaluation (N : Network k d) (ξ : Input d)
    (hm : ∀ n, Measurable (initialLogit N ξ n)) (hzero : AtLimit (initialLogit N ξ) 0)
    (hnz : ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, initialLogit N ξ n (z n) ≠ 0)
    (s : Statistic k d) (hs : ∀ n, Measurable (s n)) : StarUpper N s := by
  classical
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  let X (n : ℕ) (z : Samples k d) := |initialLogit N ξ n (z n)|
  let Y (n : ℕ) (z : Samples k d) := |s n (z n)|
  let small (j n : ℕ) := {z : Samples k d | 1 ≤ X n z * (j : ℝ)}
  let large (j m : ℕ) := {z : Samples k d | (m : ℝ) < Y j z}
  have hsmall (j n : ℕ) : MeasurableSet (small j n) :=
    measurableSet_le measurable_const (((hm n).comp (measurable_pi_apply n)).abs.mul_const _)
  have hlarge (j m : ℕ) : MeasurableSet (large j m) :=
    measurableSet_lt measurable_const (((hs j).comp (measurable_pi_apply j)).abs)
  obtain ⟨N₀, hN₀⟩ := exists_eventual_cutoffs (ρ := widthLaw k d) small hsmall (by
    intro j
    filter_upwards [hzero] with z hz
    have ht : Tendsto (fun n => X n z * (j : ℝ)) atTop (𝓝 0) := by
      simpa only [X, abs_zero, zero_mul] using (continuous_abs.continuousAt.tendsto.comp hz).mul_const (j : ℝ)
    exact (ht.eventually_lt_const zero_lt_one).mono fun _ h => not_le.mpr h)
  obtain ⟨T, hT⟩ := exists_eventual_cutoffs (ρ := widthLaw k d) large hlarge (by
    intro j
    refine ae_of_all _ fun z => ?_
    filter_upwards [eventually_ge_atTop ⌈Y j z⌉₊] with m hm'
    exact not_lt.mpr ((Nat.le_ceil _).trans (Nat.cast_le.mpr hm')))
  let D (j : ℕ) := max (N₀ j) (∑ i ∈ Finset.range (N₀ j), T i)
  refine ⟨fun g => (D ⌈|g ξ|⁻¹⌉₊ : ℝ), ?_⟩
  filter_upwards [hN₀, hT, hnz] with z hN hTz hz
  obtain ⟨m, hm'⟩ := eventually_atTop.1 hTz
  filter_upwards [hN, hz, eventually_ge_atTop m] with n hn hx hmn
  let j := ⌈(X n z)⁻¹⌉₊
  have hpos : 0 < X n z := abs_pos.mpr hx
  have hnN : n < N₀ j := by
    apply lt_of_not_ge
    intro h
    apply hn j h
    change 1 ≤ X n z * (j : ℝ)
    calc
      1 = X n z * (X n z)⁻¹ := (mul_inv_cancel₀ hpos.ne').symm
      _ ≤ X n z * (j : ℝ) := mul_le_mul_of_nonneg_left (Nat.le_ceil _) hpos.le
  have hTn : T n ≤ D j := (Finset.single_le_sum (f := T)
    (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr hnN)).trans (le_max_right _ _)
  exact le_of_not_gt (hm' (D j) (hmn.trans (hnN.le.trans (le_max_left _ _))) n hTn)

/-- Given a nonzero last-layer feature vector, its independent Gaussian readout has no atom at zero. -/
private theorem initial_eval_ne_zero (N : Network k d) (hφ : Smooth N.act)
    (hinit : InitialStable N) (ξ : Input d) (hξ : ξ ≠ 0)
    (hm : ∀ n, Measurable (initialLogit N ξ n)) :
    ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, initialLogit N ξ n (z n) ≠ 0 := by
  classical
  let X {n : ℕ} (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  have hbad (n : ℕ) (hn : 0 < n) :
      drawLaw k d n {z | X z ≠ 0 ∧ initialLogit N ξ n z = 0} = 0 := by
    let E := {z : Draw k d n | X z ≠ 0 ∧ initialLogit N ξ n z = 0}
    have hX : Measurable (X (n := n)) := measurable_pi_iff.2 fun i =>
      (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable
    have hE : MeasurableSet E := (measurableSet_eq_fun hX measurable_const).compl.inter
      (measurableSet_eq_fun (hm n) measurable_const)
    let join := @initReadoutJoin k d n
    have hJ := initReadoutJoin_mp k d n
    change drawLaw k d n E = 0
    rw [← hJ.map_eq, Measure.map_apply hJ.measurable hE,
      Measure.prod_apply (hJ.measurable hE)]
    refine le_antisymm ?_ (zero_le _)
    refine (lintegral_mono (g := fun _ => (0 : ℝ≥0∞)) fun p => ?_).trans_eq (by simp)
    let a := X (snocCol (p.1, fun _ => 0), p.2)
    have hfeat (v : Fin n → ℝ) : X (join (p, v)) = a :=
      congrFun (initFeature_snoc N ξ p.1 v p.2) (Fin.last k)
    by_cases h : a = 0
    · have he : Prod.mk p ⁻¹' (join ⁻¹' E) = ∅ := Set.eq_empty_iff_forall_notMem.mpr
        fun v hv => hv.1 ((hfeat v).trans h)
      simp [he]
    · let c := widthScale n (N.param.initCost (Fin.last _))
      have hc : 0 < c := Real.rpow_pos_of_pos (by exact_mod_cast hn : (0 : ℝ) < n) _
      have ha : ∃ i, a i ≠ 0 := by
        by_contra! h₀
        exact h (funext h₀)
      have hnull : stdPi n {v | ∑ i, (c * a i) * v i = 0} = 0 := by
        apply GenX.NonSmooth.stdPi_lin_null
        obtain ⟨i, hi⟩ := ha
        exact ⟨i, mul_ne_zero hc.ne' hi⟩
      refine (measure_mono ?_).trans_eq hnull
      intro v hv
      have hlog : initialLogit N ξ n (join (p,v)) = ∑ i, (c * a i) * v i := by
        simp only [initialLogit, Weights.f, Ops.linear_apply, mul_one]
        change (∑ i, (initWeights N.param (join (p,v))).readout i * X (join (p,v)) i) = _
        rw [hfeat v]
        simp only [initWeights, join, initReadoutJoin, Training.ve, snocCol, Fin.snoc_last]
        exact Finset.sum_congr rfl fun _ _ => by
          dsimp only [c]
          ring
      exact hlog.symm.trans hv.2
  have hall : ∀ᵐ z ∂widthLaw k d, ∀ n, 0 < n →
      X (z n) ≠ 0 → initialLogit N ξ n (z n) ≠ 0 := by
    refine ae_all_iff.2 fun n => ?_
    by_cases hn : 0 < n
    · have hb := (measurePreserving_eval_infinitePi (drawLaw k d) n).quasiMeasurePreserving.ae
        (measure_eq_zero_iff_ae_notMem.1 (hbad n hn))
      exact hb.mono fun _ h _ hx hf => h ⟨hx, hf⟩
    · exact ae_of_all _ fun _ h => (hn h).elim
  obtain ⟨A, hA, hlo⟩ := ((hinit ξ hξ).1 .post (Fin.last k)).2
  filter_upwards [hall, hlo] with z hz hl
  filter_upwards [hl, eventually_gt_atTop (0 : ℕ)] with n hn hnpos
  apply hz n hnpos
  intro he
  change A * widthScale n 0 ≤ |Soundness.rms (X (z n))| at hn
  exact (not_le_of_gt hA) (by simpa [he, widthScale, Soundness.rms] using hn)

private theorem measurable_initial_eval (N : Network k d) (hφ : Smooth N.act) (ξ : Input d) (n : ℕ) :
    Measurable (initialLogit N ξ n) := by
  obtain ⟨_, _, hderiv⟩ := hφ.2 (deriv N.act) (by simp)
  exact (continuous_logits N (linearProbe ξ 1) 0 ξ n hφ.1.continuous
    (CLT.pseudoLipschitz_scalar_continuous hderiv)).measurable

/-- On the strict readout face a same-width envelope can majorize any measurable statistic. -/
theorem starUpper_of_strict_initialization [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hi : N.param.InitStable) (hs : 1 / 2 < N.param.initCost (Fin.last _))
    (ξ : Input d) (hξ : ξ ≠ 0) (s : Statistic k d) (hm : ∀ n, Measurable (s n)) :
    StarUpper N s := by
  have hmeas := measurable_initial_eval N hφ ξ
  exact starUpper_of_vanishing_evaluation N ξ hmeas (initial_zero N hφ hi hs ξ)
    (initial_eval_ne_zero N hφ ((initial_iff N hφ hne).2 hi) ξ hξ hmeas) s hm

/-- On the strict face a measurable statistic has a starred lower bound precisely when it eventually avoids zero. -/
theorem starLower_iff_eventually_ne_zero [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hi : N.param.InitStable) (hs : 1 / 2 < N.param.initCost (Fin.last _))
    (ξ : Input d) (hξ : ξ ≠ 0) (s : Statistic k d) (hm : ∀ n, Measurable (s n)) :
    StarLower N s ↔ ∀ᵐ z ∂widthLaw k d, ∀ᶠ n in atTop, s n (z n) ≠ 0 := by
  constructor
  · rintro ⟨A, hA⟩
    filter_upwards [hA] with z hz
    exact hz.mono fun _ h => abs_pos.mp (lt_of_lt_of_le h.1 h.2)
  · intro hnz
    obtain ⟨B, hB⟩ := starUpper_of_strict_initialization N hφ hne hi hs ξ hξ
      (fun n z => (s n z)⁻¹) (fun n => (hm n).inv)
    refine ⟨fun g => (B g)⁻¹, ?_⟩
    filter_upwards [hB, hnz] with z hz hne'
    filter_upwards [hz, hne'] with n hn hx
    have hpos := inv_pos.mpr (abs_pos.mpr hx)
    rw [abs_inv] at hn
    have hbound := lt_of_lt_of_le hpos hn
    exact ⟨inv_pos.mpr hbound, by simpa only [inv_inv] using (inv_le_inv₀ hbound hpos).2 hn⟩

/-- Shrinking initial Gaussian logits have a positive starred lower bound. -/
theorem starLower_initialLogit_of_strict [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hi : N.param.InitStable) (hs : 1 / 2 < N.param.initCost (Fin.last _))
    (ξ : Input d) (hξ : ξ ≠ 0) : StarLower N (initialLogit N ξ) ∧ AtLimit (initialLogit N ξ) 0 := by
  have hm := measurable_initial_eval N hφ ξ
  refine ⟨(starLower_iff_eventually_ne_zero N hφ hne hi hs ξ hξ _ hm).2 ?_,
    initial_zero N hφ hi hs ξ⟩
  exact initial_eval_ne_zero N hφ ((initial_iff N hφ hne).2 hi) ξ hξ hm

private theorem measurable_change_rms (N : Network k d) (hφ : Smooth N.act) (kind : Feature)
    (u : Routine d) (t : ℕ) (l : Layer k) (ξ : Input d) (n : ℕ) :
    Measurable (fun z : Draw k d n => Soundness.rms (change N kind u t l ξ z)) := by
  obtain ⟨_, _, hderiv⟩ := hφ.2 (deriv N.act) (by simp)
  have hd := CLT.pseudoLipschitz_scalar_continuous hderiv
  have hh (j : ℕ) (i : Fin n) :
      Continuous (fun z : Draw k d n => (state N u j z).h N.act ξ l i) := by
    obtain ⟨hu, hw, _⟩ := continuous_state_weights N u j n hφ.1.continuous hd
    exact continuous_preactivation N (state N u j) ξ hφ.1.continuous hu hw l i
  have hc (i : Fin n) : Continuous (fun z : Draw k d n => change N kind u t l ξ z i) := by
    cases kind with
    | pre => exact (hh t i).sub (hh 0 i)
    | post => exact (hφ.1.continuous.comp (hh t i)).sub (hφ.1.continuous.comp (hh 0 i))
  exact (Real.continuous_sqrt.comp ((continuous_finsetSum Finset.univ
    fun i _ => (hc i).pow 2).div_const (n : ℝ))).measurable

/-- With unrestricted same-width envelopes, initialization suffices for every smooth strict-readout model. -/
theorem stable_iff_initial_of_strict [NeZero d] (N : Network k d) (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hs : 1 / 2 < N.param.initCost (Fin.last _)) :
    Stable N ↔ N.param.InitStable := by
  refine ⟨fun h => (initial_iff N hφ hne).1 h.1, fun hi => ⟨(initial_iff N hφ hne).2 hi, ?_⟩⟩
  let ξ₀ : Input d := fun _ => 1
  have hξ₀ : ξ₀ ≠ 0 := by
    intro he
    exact one_ne_zero (congrFun he ⟨0, Nat.pos_of_ne_zero (NeZero.ne d)⟩)
  have bound := starUpper_of_strict_initialization N hφ hne hi hs ξ₀ hξ₀
  obtain ⟨_, _, hderiv⟩ := hφ.2 (deriv N.act) (by simp)
  have hd := CLT.pseudoLipschitz_scalar_continuous hderiv
  intro u t ξ
  refine ⟨?_, bound _ (fun n => (continuous_logits N u t ξ n hφ.1.continuous hd).measurable)⟩
  exact fun kind l => bound _ (measurable_change_rms N hφ kind u t l ξ)

/-- A linear loss changes a tanh feature even when its RMS tends to zero [MP:89–103]. -/
theorem shallow_tanh_starred_feature_learning (p : AbcParam 1) (hi : p.InitStable)
    (hs : 1 / 2 < p.initCost (Fin.last 1)) :
    Moves (model p 1 Real.tanh) .post .displacement (Fin.last 0) := by
  let N := model p 1 Real.tanh
  let u := linearProbe (1 : Input 1) 1
  have hpure : pure Real.tanh ≤ paperActivations := le_sup_left
  have hφ : Smooth N.act := eventually_pure.1 (smooth_paper.filter_mono hpure)
  have hne : ∃ x, N.act x ≠ 0 := (eventually_pure.1 (activation_witnesses.filter_mono hpure)).1
  have hx : (1 : Input 1) ≠ 0 := fun h => one_ne_zero (congrFun h (0 : Fin 1))
  refine ⟨u, 1, by norm_num, (1 : Input 1), ?_⟩
  apply (starLower_iff_eventually_ne_zero N hφ hne hi hs 1 hx _
    (measurable_change_rms N hφ .post u 1 (Fin.last 0) 1)).2
  filter_upwards [initial_eval_ne_zero N hφ ((initial_iff N hφ hne).2 hi) 1 hx
    (measurable_initial_eval N hφ 1)] with z hz
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hlog hn
  let w := initWeights p (z n)
  obtain ⟨i, hi⟩ : ∃ i, w.readout i ≠ 0 := by
    by_contra! hall
    apply hlog
    change w.f Real.tanh 1 = 0
    simp [Weights.f, Ops.linear_apply, hall]
  have hid (v : Weights 0 1 n) : v.h Real.tanh 1 (Fin.last 0) i = v.input i 0 := by
    change v.h Real.tanh 1 0 i = _
    simp [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply, Fin.sum_univ_one]
  have hb : w.back Real.tanh 1 0 i = w.readout i * deriv Real.tanh (w.input i 0) := by
    change w.back Real.tanh 1 (Fin.last 0) i = _
    simp only [Weights.back, Fin.reverseInduction_last, hid]
  have hg : deriv Real.tanh (w.input i 0) ≠ 0 := by
    rw [(GenX.hasDerivAt_tanh _).deriv, ActLower.one_sub_tanh_sq]
    exact (one_div_pos.mpr (pow_pos (Real.cosh_pos _) 2)).ne'
  let v := w.step Real.tanh p u 0
  let c := widthScale n (p.stepCost (0 : Layer 0).castSucc)
  have hc : 0 < c := Real.rpow_pos_of_pos (by exact_mod_cast hn : (0 : ℝ) < n) _
  have hstep : v.input i 0 = w.input i 0 - c * (w.readout i * deriv Real.tanh (w.input i 0)) := by
    simp only [v, Weights.step, u, linearProbe, deriv_id, Pi.one_apply, mul_one, one_mul,
      Nat.cast_one, Real.sqrt_one, div_one, hb, c]
  apply Soundness.rms_ne_zero
  intro he
  have he' := congrFun he i
  change Real.tanh (v.h Real.tanh 1 (Fin.last 0) i) -
    Real.tanh (w.h Real.tanh 1 (Fin.last 0) i) = 0 at he'
  simp only [hid] at he'
  have heq := tanh_strictMono.injective (sub_eq_zero.mp he')
  exact (mul_ne_zero hc.ne' (mul_ne_zero hi hg)) (by linarith only [hstep, heq])

/-- A Gaussian tanh MLP with readout step cost zero satisfies same-width stability. -/
theorem same_width_stability_counterexample :
    let p : AbcParam 1 := ⟨fun _ => 0, fun j => if j = Fin.last 1 then 3 else 0, 0⟩
    Stable (model p 1 Real.tanh) ∧ ¬ p.Pseudostable := by
  intro p
  let N := model p 1 Real.tanh
  have hs : p.initCost (Fin.last 1) = 3 := by simp [p, AbcParam.initCost]
  have hi : p.InitStable := by
    constructor
    · intro i
      have hbody : p.initCost i.castSucc = 0 := by
        simp [p, AbcParam.initCost, Fin.castSucc_ne_last]
      rw [hbody, show i = 0 from Subsingleton.elim _ _]
      norm_num [AbcParam.firstIndicator]
    · rw [hs]
      norm_num
  have hstrict : 1 / 2 < p.initCost (Fin.last 1) := by
    rw [hs]
    norm_num
  have hpure : pure Real.tanh ≤ paperActivations := le_sup_left
  have hφ : Smooth N.act := eventually_pure.1 (smooth_paper.filter_mono hpure)
  have hne : ∃ x, N.act x ≠ 0 := (eventually_pure.1 (activation_witnesses.filter_mono hpure)).1
  refine ⟨(stable_iff_initial_of_strict N hφ hne hstrict).2 hi, ?_⟩
  intro hp
  have hq := hp.2.2.1
  norm_num [p, AbcParam.stepCost] at hq

end TensorEngine.TP4Class.Analytic
