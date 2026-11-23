import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.TP4Class.Analytic.Stability
import TensorEngine.Proofs.TP4Class.Analytic.Witnesses
import TensorEngine.Soundness.Vec
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs
open scoped BigOperators Topology
variable {k d : ℕ}

inductive Action (k : ℕ) where
  | hidden (l : Layer k)
  | readout
  | initialReadout

def Action.rate (p : AbcParam (k + 1)) : Action k → ℝ
  | .hidden l => p.layerR l
  | .readout => p.stepCost (Fin.last _) - 1
  | .initialReadout => p.initCost (Fin.last _) + p.r - 1

def Action.stat (N : Network k d) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Action k → Statistic k d
  | .hidden l => fun _ z => Soundness.rms (hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l)
  | .readout => fun _ z => readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ
  | .initialReadout => fun _ z => readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ

def Maximal (N : Network k d) (a : Action k) : Prop :=
  ∃ u : Routine d, ∃ t ξ, 0 < t ∧ ExactOrder (Action.stat N u t ξ a)

/-- Width factors can be cancelled at positive widths. -/
private theorem positive_widthScale {n : ℕ} (hn : 0 < n) (e : ℝ) : 0 < widthScale n e :=
  Real.rpow_pos_of_pos (by exact_mod_cast hn) _

/-- Consecutive width scalings add their exponents. -/
private theorem widthScale_add {n : ℕ} (hn : 0 < n) (e f : ℝ) :
    widthScale n (e + f) = widthScale n e * widthScale n f := by
  have hn' : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  unfold widthScale
  rw [show -(e + f) = -e + -f by ring, Real.rpow_add hn']

/-- A deterministic limit of the normalized statistic supplies an eventual bound. -/
private theorem upper_of_normalized_limit {s : Statistic k d} {e c : ℝ}
    (h : AtLimit (normalized s e) c) : Upper s e := by
  refine ⟨|c| + 1, by linarith [abs_nonneg c], ?_⟩
  filter_upwards [h] with z hz
  have hv : Tendsto (fun n => |normalized s e n (z n)|) atTop (𝓝 |c|) :=
    continuous_abs.continuousAt.tendsto.comp hz
  filter_upwards [eventually_gt_atTop (0 : ℕ), hv.eventually_le_const (by linarith :
      |c| < |c| + 1)] with n hn hnB
  have hScale := positive_widthScale hn e
  rw [normalized, abs_div, abs_of_pos hScale] at hnB
  exact (div_le_iff₀ hScale).mp hnB

/-- The input layer has fixed fan-in, while a hidden-to-hidden contraction uses an empirical Gram. -/
private def actionInputGram {n : ℕ} (v w : Weights k d n) (φ : ℝ → ℝ) (ζ ξ : Input d)
    (l : Layer k) : ℝ :=
  Fin.cases (motive := fun _ => ℝ)
    ((1 / Real.sqrt d) ^ 2 * ∑ i, ζ i * ξ i)
    (fun j => Training.gram (v.x φ ζ j.castSucc) (w.x φ ξ j.castSucc)) l

/-- One past update divided by the layer's width factor and applied to the current input. -/
private def hiddenActionTerm (N : Network k d) (u : Routine d) (t : ℕ) (ξ : Input d)
    (l : Layer k) (j : ℕ) : Rows k d :=
  fun n z i =>
    -u.η * deriv (u.loss j) (logits N u j (u.sample j) n z) *
      actionInputGram (state N u j z) (state N u t z) N.act (u.sample j) ξ l *
      ((state N u j z).back N.act (u.sample j) l i /
        widthScale n (min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))))

/-- Contract the telescoping weight increments against a single query vector. -/
private theorem contract_steps {m : ℕ} (w v : ℕ → Fin m → ℝ) (x : Fin m → ℝ)
    (c : ℕ → ℝ) (t : ℕ) (h : ∀ j i, w (j + 1) i - w j i = c j * v j i) :
    (∑ i, (w t i - w 0 i) * x i) = ∑ j ∈ Finset.range t, c j * ∑ i, v j i * x i := by
  calc
    (∑ i, (w t i - w 0 i) * x i) =
        ∑ j ∈ Finset.range t, ((∑ i, w (j + 1) i * x i) - ∑ i, w j i * x i) := by
      rw [Finset.sum_range_sub (fun j => ∑ i, w j i * x i) t]
      simp only [sub_mul, Finset.sum_sub_distrib]
    _ = _ := by
      apply Finset.sum_congr rfl
      intro j _
      rw [← Finset.sum_sub_distrib, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      rw [← sub_mul, h, mul_assoc]

/-- The local action is the sum of all past SGD outer products evaluated at the current layer input. -/
private theorem hidden_action_sum (N : Network k d) (u : Routine d) (t : ℕ) (ξ : Input d)
    (l : Layer k) {n : ℕ} (hn : 0 < n) (z : Draw k d n) (i : Fin n) :
    hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l i =
      widthScale n (N.param.layerR l) * ∑ j ∈ Finset.range t, hiddenActionTerm N u t ξ l j n z i := by
  let b := min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))
  let S := widthScale n b
  have hS : S ≠ 0 := (positive_widthScale hn b).ne'
  have hCancel (x : ℝ) : S * (x / S) = x := by rw [mul_comm S (x / S), div_mul_cancel₀ _ hS]
  let g (j : ℕ) := deriv (u.loss j) (logits N u j (u.sample j) n z)
  let c (l : Layer k) (j : ℕ) :=
    -u.η * widthScale n (N.param.stepCost l.castSucc) * g j *
      (state N u j z).back N.act (u.sample j) l i
  cases l using Fin.cases with
  | zero =>
    let D : ℝ := 1 / Real.sqrt d
    have hScale : widthScale n (N.param.layerR 0) =
        widthScale n (N.param.stepCost (0 : Layer k).castSucc) * S := by
      rw [← widthScale_add hn (N.param.stepCost (0 : Layer k).castSucc) b]
      congr 1
      simp [AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, S, b] <;> ring
    have hsum := contract_steps (fun j => (state N u j z).input i) u.sample ξ
      (fun j => c 0 j * D) t (by
        intro j v
        simp only [state, trajectory, Weights.step, c, g, logits, D]
        ring)
    simp only [hiddenUpdate, Fin.cases_zero, Training.hid, Ops.linear_apply, Pi.sub_apply]
    change (∑ v, ((state N u t z).input i v - (state N u 0 z).input i v) * ξ v) * D = _
    rw [hsum, Finset.sum_mul, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [hScale]
    simp only [hiddenActionTerm, actionInputGram, Fin.cases_zero]
    change (c 0 j * D * (∑ v, u.sample j v * ξ v)) * D =
      (widthScale n (N.param.stepCost (0 : Layer k).castSucc) * S) *
        (-u.η * g j * (D ^ 2 * ∑ v, u.sample j v * ξ v) *
          ((state N u j z).back N.act (u.sample j) 0 i / S))
    symm
    calc
      _ = (-u.η * widthScale n (N.param.stepCost (0 : Layer k).castSucc) * g j *
            (D ^ 2 * ∑ v, u.sample j v * ξ v)) *
            (S * ((state N u j z).back N.act (u.sample j) 0 i / S)) := by ring
      _ = _ := by
        rw [hCancel]
        unfold c
        ring
  | succ m =>
    let x (j : ℕ) := (state N u j z).x N.act (u.sample j) m.castSucc
    let y := (state N u t z).x N.act ξ m.castSucc
    let q := N.param.stepCost m.succ.castSucc
    have hExponent : N.param.layerR m.succ = (q + b) + (-1) := by
      simp [AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, q, b] <;> ring
    have hScale : widthScale n (N.param.layerR m.succ) = widthScale n q * S * n := by
      rw [hExponent, widthScale_add hn, widthScale_add hn]
      simp only [widthScale, S, neg_neg, Real.rpow_one]
    have hsum := contract_steps (fun j => (state N u j z).hidden m i) x y (c m.succ) t (by
      intro j v
      simp only [state, trajectory, Weights.step, c, g, logits, x]
      ring)
    simp only [hiddenUpdate, Fin.cases_succ, Ops.linear_apply, Pi.sub_apply, mul_one]
    change (∑ v, ((state N u t z).hidden m i v - (state N u 0 z).hidden m i v) * y v) = _
    rw [hsum, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro j _
    rw [hScale]
    simp only [hiddenActionTerm, actionInputGram, Fin.cases_succ]
    change c m.succ j * (∑ v, x j v * y v) =
      (widthScale n q * S * n) * (-u.η * g j * Training.gram (x j) y *
        ((state N u j z).back N.act (u.sample j) m.succ i / S))
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
    have hGram : (n : ℝ) * Training.gram (x j) y = ∑ v, x j v * y v := by
      rw [Training.gram, mul_comm, div_mul_cancel₀ _ hn']
    calc
      _ = c m.succ j * ((n : ℝ) * Training.gram (x j) y) := by rw [hGram]
      _ = (-u.η * widthScale n q * g j * ((n : ℝ) * Training.gram (x j) y)) *
          (S * ((state N u j z).back N.act (u.sample j) m.succ i / S)) := by
        rw [hCancel]
        unfold c q
        ring
      _ = _ := by ring

/-- The RMS triangle inequality over a finite SGD history. -/
private theorem rms_sum_le {n : ℕ} (s : Finset ℕ) (v : ℕ → Fin n → ℝ) :
    Soundness.rms (fun i => ∑ j ∈ s, v j i) ≤ ∑ j ∈ s, Soundness.rms (v j) := by
  induction s using Finset.induction_on with
  | empty => simp [Soundness.rms]
  | insert j s hj ih =>
    simp only [Finset.sum_insert hj]
    exact (Soundness.rms_add_le (v j) (fun i => ∑ a ∈ s, v a i)).trans (add_le_add le_rfl ih)

/-- RMS is the square root of the diagonal empirical Gram. -/
private theorem rms_eq_sqrt_gram {n : ℕ} (v : Fin n → ℝ) :
    Soundness.rms v = Real.sqrt (Training.gram v v) := by
  simp only [Soundness.rms, Training.gram, pow_two]

/-- The squared RMS of a rescaled row reads one diagonal Gram. -/
private theorem rms_scaled_sq {n : ℕ} (c : ℝ) (v : Fin n → ℝ) :
    Soundness.rms (fun i => c * v i) ^ 2 = c ^ 2 * Training.gram v v := by
  rw [Soundness.rms_sq]
  simp only [Training.gram, mul_pow, ← Finset.mul_sum, mul_div_assoc]
  simp only [pow_two]

/-- Scaled local actions have finite limits for every routine [TP4:975–981, MP:357–361, 1173–1174]. -/
theorem action_upper (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (a : Action k) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Upper (Action.stat N u t ξ a) (Action.rate N.param a) := by
  cases a with
  | readout =>
    obtain ⟨c, h⟩ := represented_limit N hφ hp.1 hs _ (encode_readout_terms N hφ hp u t ξ).1
    exact upper_of_normalized_limit h
  | initialReadout =>
    obtain ⟨c, h⟩ := represented_limit N hφ hp.1 hs _ (encode_readout_terms N hφ hp u t ξ).2
    exact upper_of_normalized_limit h
  | hidden l =>
    let rmsTerm (j : ℕ) : Statistic k d := fun n z => Soundness.rms (hiddenActionTerm N u t ξ l j n z)
    have hTerm (j : ℕ) : Upper (rmsTerm j) := by
      obtain ⟨f, hf⟩ := deterministic_logit N hφ hp hs u j (u.sample j)
      have hb := (encode_stage N hφ hp u j).2 l (u.sample j)
      obtain ⟨M, hM⟩ := represented_limit N hφ hp.1 hs _ (encode_row_gram N _ _ hb hb)
      have hInput : ∃ G, AtLimit (fun _ z =>
          actionInputGram (state N u j z) (state N u t z) N.act (u.sample j) ξ l) G := by
        cases l using Fin.cases with
        | zero =>
          simp only [actionInputGram, Fin.cases_zero]
          exact ⟨_, Filter.Eventually.of_forall fun _ => tendsto_const_nhds⟩
        | succ m =>
          simpa only [actionInputGram, Fin.cases_succ] using
            represented_limit N hφ hp.1 hs _ (encode_row_gram N _ _
            ((encode_stage N hφ hp u j).1.feature m.castSucc (u.sample j))
            ((encode_stage N hφ hp u t).1.feature m.castSucc ξ))
      obtain ⟨G, hG⟩ := hInput
      have hLimit : AtLimit (rmsTerm j) (Real.sqrt ((-u.η * deriv (u.loss j) f * G) ^ 2 * M)) := by
        filter_upwards [hf, hM, hG] with z hzf hzM hzG
        have hη : Tendsto (fun _ : ℕ => -u.η) atTop (𝓝 (-u.η)) := tendsto_const_nhds
        have hSlope := (u.continuousGrad j).continuousAt.tendsto.comp hzf
        have hCoefficient := (hη.mul hSlope).mul hzG
        have hSq : Tendsto (fun n => rmsTerm j n (z n) ^ 2) atTop
            (𝓝 ((-u.η * deriv (u.loss j) f * G) ^ 2 * M)) := by
          refine ((hCoefficient.pow 2).mul hzM).congr fun n => ?_
          exact (rms_scaled_sq _ _).symm
        refine (Real.continuous_sqrt.continuousAt.tendsto.comp hSq).congr fun n => ?_
        exact Real.sqrt_sq (Soundness.rms_nonneg _)
      have h0 : normalized (rmsTerm j) 0 = rmsTerm j := by
        funext n z
        simp only [normalized, widthScale, neg_zero, Real.rpow_zero, div_one]
      exact upper_of_normalized_limit (e := 0) (by rw [h0]; exact hLimit)
    choose B hB hBound using hTerm
    have hAll : ∀ᵐ z ∂widthLaw k d, ∀ j ∈ Finset.range t,
        ∀ᶠ n in atTop, |rmsTerm j n (z n)| ≤ B j := by
      apply (eventually_all_finset _).2
      intro j _
      simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hBound j
    refine ⟨1 + ∑ j ∈ Finset.range t, B j, ?_, ?_⟩
    · linarith [Finset.sum_nonneg (s := Finset.range t) (fun j _ => (hB j).le)]
    · filter_upwards [hAll] with z hz
      filter_upwards [eventually_gt_atTop (0 : ℕ), (eventually_all_finset _).2 hz] with n hn hnBound
      let scale := widthScale n (N.param.layerR l)
      have hScale : 0 < scale := positive_widthScale hn _
      have hSum : hiddenUpdate (initWeights N.param (z n)) (state N u t (z n)) N.act ξ l =
          fun i => scale * ∑ j ∈ Finset.range t, hiddenActionTerm N u t ξ l j n (z n) i :=
        funext (hidden_action_sum N u t ξ l hn (z n))
      change |Soundness.rms (hiddenUpdate (initWeights N.param (z n)) (state N u t (z n)) N.act ξ l)| ≤
        (1 + ∑ j ∈ Finset.range t, B j) * scale
      rw [hSum, abs_of_nonneg (Soundness.rms_nonneg _),
        ← Real.sqrt_sq (Soundness.rms_nonneg _), rms_scaled_sq, Real.sqrt_mul (sq_nonneg scale),
        Real.sqrt_sq_eq_abs, abs_of_pos hScale, ← rms_eq_sqrt_gram,
        mul_comm (1 + ∑ j ∈ Finset.range t, B j) scale]
      apply mul_le_mul_of_nonneg_left _ hScale.le
      refine (rms_sum_le (Finset.range t) _).trans ?_
      calc
        (∑ j ∈ Finset.range t, rmsTerm j n (z n)) ≤ ∑ j ∈ Finset.range t, B j :=
          Finset.sum_le_sum (fun j hj => (le_abs_self _).trans (hnBound j hj))
        _ ≤ _ := by linarith

open private featureCov_diag_pos from TensorEngine.Proofs.TP4Class.Analytic.Stability
open private probe_readout_updates gaussianPair_diag_pos from TensorEngine.Proofs.TP4Class.Analytic.Witnesses

/-- Half the absolute limiting value works simultaneously for almost every width history. -/
private theorem lower_of_limit {s : Statistic k d} {c : ℝ} (hc : c ≠ 0) (h : AtLimit s c) :
    Lower s := by
  have hp := abs_pos.mpr hc
  refine ⟨|c| / 2, half_pos hp, ?_⟩
  filter_upwards [h] with z hz
  have hAbs := continuous_abs.continuousAt.tendsto.comp hz
  have h := hAbs.eventually_const_le (half_lt_self hp)
  simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one, Function.comp_apply] using h

/-- The diagonal of a two-time probe overlap at zero step size is the initialization energy. -/
private theorem probe_feature_overlap (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (ξ : Input d) (l : Layer k) (j t : ℕ) (hj : j ≤ t) (ht : t ≤ 2) :
    ∃ G : ℝ → ℝ, (∀ a, AtLimit (fun _ z => Training.gram
      ((state N (probe ξ a) j z).x N.act ξ l) ((state N (probe ξ a) t z).x N.act ξ l)) (G a)) ∧
      ContinuousAt G 0 ∧ G 0 = featureCov N.act (l.val + 1) ξ ξ := by
  -- Compile the constant loss slope and the step size as separate scalar inputs [MP:510–597].
  -- By master_initial_ae, rates aₙ → a give the same limit as the constant input a.
  -- A diagonal choice of widths (convergence in probability suffices) gives continuity at zero.
  -- At zero both rows are initial features. Gaussian forward conditioning gives their covariance.
  sorry

/-- The fixed first-layer input contributes its ordinary normalized squared length. -/
private theorem probe_input_overlap (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (ξ : Input d) (l : Layer k) (j t : ℕ) (hj : j ≤ t) (ht : t ≤ 2) :
    ∃ G : ℝ → ℝ, (∀ a, AtLimit (fun _ z => actionInputGram (state N (probe ξ a) j z)
      (state N (probe ξ a) t z) N.act ξ ξ l) (G a)) ∧
      ContinuousAt G 0 ∧ G 0 = featureCov N.act l.val ξ ξ := by
  cases l using Fin.cases with
  | zero =>
    refine ⟨fun _ => (1 / Real.sqrt d) ^ 2 * ∑ i, ξ i * ξ i, fun _ =>
      Filter.Eventually.of_forall (fun _ => tendsto_const_nhds), continuousAt_const, ?_⟩
    change (1 / Real.sqrt d) ^ 2 * _ = _ / (d : ℝ)
    rw [div_pow, one_pow, Real.sq_sqrt (Nat.cast_nonneg d), one_div, div_eq_inv_mul]
  | succ l =>
    exact probe_feature_overlap N hφ hp ξ l.castSucc j t hj ht

/-- The probe adjoint is measured in units of the larger of the two readout scales. -/
private def probeBack (N : Network k d) (ξ : Input d) (a : ℝ) (j : ℕ) (l : Layer k) : Rows k d :=
  fun n z i => (state N (probe ξ a) j z).back N.act ξ l i /
    widthScale n (min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)))

/-- Conditional Gaussian projection leaves an independent variance term at each transposed matrix. -/
private theorem probe_backward_grams (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (ξ : Input d) (hQ : ∀ j, 0 < featureCov N.act j ξ ξ) :
    let immediate := N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)
    let seed := if immediate then deriv N.act else fun x => N.act x * deriv N.act x
    ∃ V : Layer k → ℝ, V (Fin.last k) = gaussianPair (featureCov N.act k) seed ξ ξ ∧
      (∀ j : Fin k, gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ * V j.succ ≤ V j.castSucc) ∧
      ∀ l a,
        let G (j : ℕ) : Statistic k d := fun n z =>
          let v := probeBack N ξ a j l n z
          Training.gram v v
        AtLimit (G 0) (if immediate then V l else 0) ∧
          (¬ immediate → AtLimit (G 1) (a ^ 2 * V l)) := by
  -- The fixed-slope program gives deterministic almost-sure Gram limits by master_initial_ae.
  -- Freezing the width powers kills the initial seed on the lag chart.
  -- The next normalized seed is -a times the frozen feature. Condition each initial matrix on
  -- its forward product, then expose its independent residual in reverse order (res-lagres §2).
  -- Its transpose contributes slope energy times the next variance, plus a squared conditional
  -- mean. The removed one-dimensional projection has vanishing empirical RMS since Qⱼ > 0.
  sorry

/-- A nonzero continuous derivative is nonzero somewhere off the zero set of its primitive. -/
private theorem overlap_seed_ne_zero {φ : ℝ → ℝ} (hd : Continuous (deriv φ))
    (hne : ∃ x, deriv φ x ≠ 0) : ∃ x, φ x * deriv φ x ≠ 0 := by
  obtain ⟨x, hx⟩ := hne
  by_contra h
  have hz (y : ℝ) : φ y * deriv φ y = 0 := by
    by_contra hy
    exact h ⟨y, hy⟩
  have heq : φ =ᶠ[𝓝 x] (fun _ => (0 : ℝ)) :=
    (hd.continuousAt.eventually_ne hx).mono fun y hy => (mul_eq_zero.mp (hz y)).resolve_right hy
  exact hx (heq.deriv_eq.trans (by simp))

/-- Both backward seeds have strictly positive energy all the way down to the selected block. -/
private theorem probe_adjoint_rms (p : AbcParam (k + 1)) (d : ℕ) (hp : p.Pseudostable)
    (ξ : Input d) (hx : ξ ≠ 0) (l : Layer k) :
    ∀ᶠ φ in paperActivations, ∃ B : ℝ, 0 < B ∧ ∀ a : ℝ,
      let N := model p d φ
      let R (j : ℕ) : Statistic k d := fun n z => Soundness.rms (probeBack N ξ a j l n z)
      AtLimit (R 0) (if p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _) then B else 0) ∧
        (p.stepCost (Fin.last _) < p.initCost (Fin.last _) → AtLimit (R 1) (|a| * B)) := by
  filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
  let N := model p d φ
  have hQ := featureCov_diag_pos hφ hne.1 ξ hx
  obtain ⟨_, _, hact⟩ := hφ.2 φ (by simp)
  obtain ⟨_, _, hder⟩ := hφ.2 (deriv φ) (by simp)
  have hD (j : ℕ) : 0 < gaussianPair (featureCov φ j) (deriv φ) ξ ξ :=
    gaussianPair_diag_pos hder (hQ j) hne.2
  obtain ⟨V, hlast, hstep, hgram⟩ := probe_backward_grams N hφ hp ξ hQ
  have hV (i : Layer k) : 0 < V i := by
    induction i using Fin.reverseInduction with
    | last =>
      rw [hlast]
      split
      · exact hD k
      · have hd : Continuous (deriv φ) :=
          hder.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
        exact gaussianPair_diag_pos (g := fun x => φ x * deriv φ x)
          (Programs.PseudoLipschitz.mul' hact hder) (hQ k) (overlap_seed_ne_zero hd hne.2)
    | cast j ih => exact (mul_pos (hD j.val) ih).trans_le (hstep j)
  refine ⟨Real.sqrt (V l), Real.sqrt_pos.mpr (hV l), ?_⟩
  intro a
  have rmsLimit (j : ℕ) {c : ℝ}
      (h : AtLimit (fun n z => let v := probeBack N ξ a j l n z; Training.gram v v) c) :
      AtLimit (fun n z => Soundness.rms (probeBack N ξ a j l n z)) (Real.sqrt c) := by
    filter_upwards [h] with z hz
    exact (Real.continuous_sqrt.continuousAt.tendsto.comp hz).congr fun n => (rms_eq_sqrt_gram _).symm
  obtain ⟨h₀, h₁⟩ := hgram l a
  constructor
  · have h := rmsLimit 0 h₀
    by_cases hi : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)
    · simpa only [N, model, if_pos hi] using h
    · simpa only [N, model, if_neg hi, Real.sqrt_zero] using h
  · intro hlag
    have h := rmsLimit 1 (h₁ (not_le_of_gt hlag))
    simpa only [Real.sqrt_mul (sq_nonneg a), Real.sqrt_sq_eq_abs] using h

/-- A probe summand has an RMS limit determined by its scalar overlap and its own adjoint. -/
private theorem probe_term_rms (N : Network k d) (ξ : Input d) (a : ℝ) (l : Layer k)
    (j t : ℕ) {G B : ℝ}
    (hG : AtLimit (fun _ z => actionInputGram (state N (probe ξ a) j z)
      (state N (probe ξ a) t z) N.act ξ ξ l) G)
    (hB : AtLimit (fun n z => Soundness.rms (probeBack N ξ a j l n z)) B) :
    AtLimit (fun n z => Soundness.rms (hiddenActionTerm N (probe ξ a) t ξ l j n z)) (|-a * G| * B) := by
  filter_upwards [hG, hB] with z hzG hzB
  have h := (continuous_abs.continuousAt.tendsto.comp (hzG.const_mul (-a))).mul hzB
  refine h.congr fun n => ?_
  have e : hiddenActionTerm N (probe ξ a) t ξ l j n (z n) =
      fun i => (-a * actionInputGram (state N (probe ξ a) j (z n)) (state N (probe ξ a) t (z n)) N.act ξ ξ l) *
        probeBack N ξ a j l n (z n) i := by
    funext i
    simp only [hiddenActionTerm, probeBack, probe, deriv_id, mul_one]
  rw [e]
  exact (Soundness.rms_smul _ _).symm

/-- A vanishing first update cannot cancel a nonzero second update in RMS. -/
private theorem rms_add_limit_zero_left (v w : Rows k d) {B : ℝ}
    (hv : AtLimit (fun n z => Soundness.rms (v n z)) 0)
    (hw : AtLimit (fun n z => Soundness.rms (w n z)) B) :
    AtLimit (fun n z => Soundness.rms (fun i => v n z i + w n z i)) B := by
  filter_upwards [hv, hw] with z hzv hzw
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le
    (by simpa only [sub_zero] using hzw.sub hzv) (by simpa only [zero_add] using hzv.add hzw)
  · intro n
    let x := v n (z n)
    let y := w n (z n)
    have h := Soundness.rms_add_le (fun i => (-1 : ℝ) * x i) (fun i => x i + y i)
    have he : (fun i => (-1 : ℝ) * x i + (x i + y i)) = y := funext fun i => by ring
    rw [he, Soundness.rms_smul, abs_neg, abs_one, one_mul] at h
    exact sub_le_iff_le_add.mpr (by simpa only [add_comm] using h)
  · intro n
    exact Soundness.rms_add_le _ _

/-- A positive continuous diagonal stays positive at some strictly positive probe rate. -/
private theorem positive_probe_rate {G : ℝ → ℝ} (hG : ContinuousAt G 0) (h₀ : 0 < G 0) :
    ∃ a : ℝ, 0 < a ∧ 0 < G a := by
  have hright : ∀ᶠ a in 𝓝[>] (0 : ℝ), 0 < a := self_mem_nhdsWithin
  exact (hright.and ((hG.tendsto.mono_left nhdsWithin_le_nhds).eventually (Ioi_mem_nhds h₀))).exists

/-- At zero layer rate the finite sum of normalized past updates is the executed row. -/
private theorem hidden_lower_of_probe_sum (N : Network k d) (ξ : Input d) (a : ℝ) (t : ℕ)
    (l : Layer k) (hl : N.param.layerR l = 0) {c : ℝ} (hc : c ≠ 0)
    (h : AtLimit (fun n z => Soundness.rms (fun i =>
      ∑ j ∈ Finset.range t, hiddenActionTerm N (probe ξ a) t ξ l j n z i)) c) :
    Lower (Action.stat N (probe ξ a) t ξ (.hidden l)) := by
  apply lower_of_limit hc
  filter_upwards [h] with z hz
  refine hz.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have H := funext (hidden_action_sum N (probe ξ a) t ξ l hn (z n))
  simp only [hl, widthScale, neg_zero, Real.rpow_zero, one_mul] at H
  exact congrArg Soundness.rms H.symm

/-- The delayed witness retains the second outer product after its vanishing first summand. -/
private theorem hidden_probe_witness (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (l : Layer k) (hl : p.layerR l = 0) :
    ∀ᶠ φ in paperActivations, ∃ u : Routine d, ∃ t ξ, 0 < t ∧
      Lower (Action.stat (model p d φ) u t ξ (.hidden l)) := by
  let ξ : Input d := 1
  have hx : ξ ≠ 0 := one_ne_zero
  filter_upwards [smooth_paper, activation_witnesses, probe_adjoint_rms p d hp ξ hx l]
    with φ hφ hnonzero hback
  let N := model p d φ
  have hQ := featureCov_diag_pos hφ hnonzero.1 ξ hx l.val
  obtain ⟨B, hB, hback⟩ := hback
  by_cases hi : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)
  · obtain ⟨G, hG, hcont, hzero⟩ := probe_input_overlap N hφ hp ξ l 0 1 (by omega) (by omega)
    obtain ⟨a, ha, hpos⟩ := positive_probe_rate hcont (by rw [hzero]; exact hQ)
    have hb := (hback a).1
    rw [if_pos hi] at hb
    have h := probe_term_rms N ξ a l 0 1 (hG a) hb
    refine ⟨probe ξ a, 1, ξ, by omega, hidden_lower_of_probe_sum N ξ a 1 l hl
      (mul_ne_zero (abs_ne_zero.mpr (mul_ne_zero (neg_ne_zero.mpr ha.ne') hpos.ne')) hB.ne') ?_⟩
    simpa only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] using h
  · obtain ⟨G, hG, hcont, hzero⟩ := probe_input_overlap N hφ hp ξ l 1 2 (by omega) (by omega)
    obtain ⟨a, ha, hpos⟩ := positive_probe_rate hcont (by rw [hzero]; exact hQ)
    obtain ⟨F, hF, _, _⟩ := probe_input_overlap N hφ hp ξ l 0 2 (by omega) (by omega)
    obtain ⟨hb₀, hb₁⟩ := hback a
    rw [if_neg hi] at hb₀
    let v := hiddenActionTerm N (probe ξ a) 2 ξ l 0
    let w := hiddenActionTerm N (probe ξ a) 2 ξ l 1
    have hv : AtLimit (fun n z => Soundness.rms (v n z)) 0 := by
      simpa only [mul_zero] using probe_term_rms N ξ a l 0 2 (hF a) hb₀
    have hw := probe_term_rms N ξ a l 1 2 (hG a) (hb₁ (lt_of_not_ge hi))
    refine ⟨probe ξ a, 2, ξ, by omega, hidden_lower_of_probe_sum N ξ a 2 l hl
      (mul_ne_zero (abs_ne_zero.mpr (mul_ne_zero (neg_ne_zero.mpr ha.ne') hpos.ne'))
        (mul_ne_zero (abs_ne_zero.mpr ha.ne') hB.ne')) ?_⟩
    simpa only [Finset.sum_range_succ, Finset.sum_range_zero, zero_add] using
      rms_add_limit_zero_left v w hv hw

/-- The learned readout pairs its old feature with the feature after the very same update. -/
private theorem readout_probe_witness (N : Network k d) [NeZero d] (hφ : Smooth N.act)
    (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable) (hq : N.param.ReadoutMaxUpdate) :
    ∃ u : Routine d, ∃ t ξ, 0 < t ∧ Lower (Action.stat N u t ξ .readout) := by
  let ξ : Input d := 1
  obtain ⟨G, hG, hcont, hzero⟩ := probe_feature_overlap N hφ hp ξ (Fin.last k) 0 1 (by omega) (by omega)
  have hQ := featureCov_diag_pos hφ hne ξ (one_ne_zero : ξ ≠ 0) (k + 1)
  obtain ⟨a, ha, hpos⟩ := positive_probe_rate hcont (by rw [hzero]; exact hQ)
  refine ⟨probe ξ a, 1, ξ, by omega, lower_of_limit (mul_ne_zero (neg_ne_zero.mpr ha.ne') hpos.ne') ?_⟩
  filter_upwards [hG a] with z hz
  refine (hz.const_mul (-a)).congr fun n => ?_
  have he := (probe_readout_updates N hq ξ a (z n)).1
  rw [Action.stat]
  beta_reduce at he ⊢
  rw [he]
  simp only [Training.gram, mul_comm]

open private lag_first_features probe_displacement_limit from TensorEngine.Proofs.TP4Class.Analytic.Witnesses
open private atLimit_unscale from TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Compensating the initial readout in the body rates preserves the probe's first hidden trajectory. -/
private theorem slow_readout_chart (p : AbcParam (k + 1)) (hp : p.Pseudostable)
    (hi : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _)) (S : ℝ)
    (hS : p.initCost (Fin.last _) ≤ S) (h₂ : S ≤ 2) :
    ∃ q : AbcParam (k + 1), q.Pseudostable ∧ q.initCost (Fin.last _) = S ∧
      q.stepCost (Fin.last _) = 2 ∧ q.r = p.r ∧
      ∀ (φ : ℝ → ℝ) (ξ : Input d) (a : ℝ) {n : ℕ} (_ : 0 < n) (z : Draw k d n),
        let A := fun v act => Action.stat (model v d φ) (probe ξ a) 1 ξ act n z
        A q .initialReadout = widthScale n (S - p.initCost (Fin.last _)) * A p .initialReadout ∧
          (p.stepCost (Fin.last _) = 2 → A q .readout = A p .readout) := by
  let δ := p.initCost (Fin.last _) - S
  let A := (2 - (p.c + δ)) / 2
  let q : AbcParam (k + 1) :=
    ⟨Fin.lastCases (motive := fun _ => ℝ) A (fun l => p.a l.castSucc), Fin.lastCases (motive := fun _ => ℝ) (S - A) (fun l => p.b l.castSucc),
      p.c + δ⟩
  have hInit (l : Layer k) : q.initCost l.castSucc = p.initCost l.castSucc := by
    simp only [q, AbcParam.initCost, Fin.lastCases_castSucc]
  have hStep (l : Layer k) : q.stepCost l.castSucc = p.stepCost l.castSucc + δ := by
    simp only [q, AbcParam.stepCost, Fin.lastCases_castSucc]
    ring
  have hs : q.initCost (Fin.last _) = S := by
    simp only [q, AbcParam.initCost, Fin.lastCases_last]
    ring
  have hq : q.stepCost (Fin.last _) = 2 := by
    simp only [q, AbcParam.stepCost, Fin.lastCases_last, A]
    ring
  have hLayer : q.layerR = p.layerR := by
    funext l
    simp only [AbcParam.layerR, hs, hq, min_eq_left h₂, min_eq_left hi, AbcParam.bodyCost, hStep, δ]
    ring
  have hr : q.r = p.r := by simp only [AbcParam.r, hLayer]
  have hstable : q.Pseudostable := by
    refine ⟨⟨fun l => (hInit l).trans (hp.1.1 l), ?_⟩, ?_, ?_, ?_⟩
    · rw [hs]
      exact hp.1.2.trans hS
    · change 0 ≤ q.r
      rw [hr]
      exact hp.2.1
    · rw [hq]
      norm_num
    · rw [hs, hr]
      exact hp.2.2.2.trans (add_le_add hS le_rfl)
  refine ⟨q, hstable, hs, hq, hr, ?_⟩
  intro φ ξ a n hn z
  let w (v : AbcParam (k + 1)) := trajectory v φ (probe ξ a) z
  let l := Fin.last k
  have hScale : q.initCost (Fin.last _) = p.initCost (Fin.last _) + (S - p.initCost (Fin.last _)) := by
    rw [hs]
    ring
  obtain ⟨h₀, h₁⟩ := lag_first_features q p φ (S - p.initCost (Fin.last _)) hInit hScale
    (fun l => by rw [hStep]; dsimp [δ]; ring) hn z ξ a l
  change (w q 0).x φ ξ l = (w p 0).x φ ξ l at h₀
  change (w q 1).x φ ξ l = (w p 1).x φ ξ l at h₁
  constructor
  · change (∑ i, (widthScale n (q.initCost (Fin.last _)) * Training.ve z.1 i) *
        ((w q 1).x φ ξ l i - (w q 0).x φ ξ l i)) =
      widthScale n (S - p.initCost (Fin.last _)) * ∑ i,
        (widthScale n (p.initCost (Fin.last _)) * Training.ve z.1 i) *
          ((w p 1).x φ ξ l i - (w p 0).x φ ξ l i)
    rw [h₀, h₁, hScale, widthScale_add hn, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring
  · intro h₂p
    have hinc (v : AbcParam (k + 1)) (i : Fin n) :
        (w v 1).readout i - (w v 0).readout i =
          -(a * widthScale n (v.stepCost (Fin.last _)) * (w v 0).x φ ξ l i) := by
      simp only [w, trajectory, Weights.step, probe, deriv_id, mul_one, l]
      ring
    change (∑ i, ((w q 1).readout i - (w q 0).readout i) * (w q 1).x φ ξ l i) =
      ∑ i, ((w p 1).readout i - (w p 0).readout i) * (w p 1).x φ ξ l i
    simp only [hinc, hq, h₂p, h₀, h₁]

/-- Lifting the readout cost to two gives separate pathwise limits even on the GP boundary. -/
private theorem slow_probe_limits (p : AbcParam (k + 1)) (hp : p.Pseudostable)
    (hf : p.ReadoutMaxInit) (hq : p.stepCost (Fin.last _) = 2) (φ : ℝ → ℝ) (hφ : Smooth φ)
    (ξ : Input d) (a : ℝ) :
    ∃ c, AtLimit (Action.stat (model p d φ) (probe ξ a) 1 ξ .initialReadout) c ∧
      AtLimit (Action.stat (model p d φ) (probe ξ a) 1 ξ .readout) 0 := by
  change p.initCost (Fin.last _) + p.r = 1 at hf
  have hr : 0 ≤ p.r := hp.2.1
  have hle : p.initCost (Fin.last _) ≤ 2 := by linarith
  obtain ⟨q, hp', hs', hq', hr', hpath⟩ := slow_readout_chart (d := d) p hp (by rw [hq]; exact hle) 2 hle le_rfl
  let M := model q d φ
  let A := Action.stat M (probe ξ a) 1 ξ
  have hstrict : 1/2 < q.initCost (Fin.last _) := by rw [hs']; norm_num
  obtain ⟨hout, hold⟩ := encode_readout_terms M hφ hp' (probe ξ a) 1 ξ
  obtain ⟨c, hc⟩ := represented_limit M hφ hp'.1 hstrict _ hold
  obtain ⟨b, hb⟩ := represented_limit M hφ hp'.1 hstrict _ hout
  change AtLimit (normalized (A .initialReadout) (q.initCost (Fin.last _) + q.r - 1)) c at hc
  change AtLimit (normalized (A .readout) (q.stepCost (Fin.last _) - 1)) b at hb
  have he : q.initCost (Fin.last _) + q.r - 1 = 2 - p.initCost (Fin.last _) := by
    rw [hs', hr']
    linarith
  rw [he] at hc
  have he' : q.stepCost (Fin.last _) - 1 = 1 := by rw [hq']; norm_num
  rw [he'] at hb
  have hzero : AtLimit (A .readout) 0 := by
    simpa only [if_neg one_ne_zero] using atLimit_unscale (zero_le_one : (0 : ℝ) ≤ 1) hb
  refine ⟨c, ?_, ?_⟩
  · filter_upwards [hc] with z hz
    refine hz.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    dsimp only [normalized, A, M]
    have h1 := (hpath φ ξ a hn (z n)).1
    dsimp only at h1
    rw [h1]
    exact mul_div_cancel_left₀ _ (positive_widthScale hn _).ne'
  · filter_upwards [hzero] with z hz
    refine hz.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (hpath φ ξ a hn (z n)).2 hq

/-- A minimizing hidden block contributes a strictly positive tangent diagonal on the initial-readout face. -/
private theorem init_face_tangent_pos (N : Network k d) (hφ : Smooth N.act)
    (hne : (∃ x, N.act x ≠ 0) ∧ ∃ x, deriv N.act x ≠ 0)
    (hf : N.param.ReadoutMaxInit) (ξ : Input d) (hx : ξ ≠ 0) :
    0 < tangentKernel N ξ ξ := by
  classical
  have hQ := featureCov_diag_pos hφ hne.1 ξ hx
  obtain ⟨_, _, hder⟩ := hφ.2 (deriv N.act) (by simp)
  have hblock (l : Layer k) : 0 < bodyKernel N l ξ ξ := by
    unfold bodyKernel
    refine mul_pos (hQ l.val) (Finset.prod_pos fun j _ => ?_)
    split
    · exact gaussianPair_diag_pos hder (hQ j.val) hne.2
    · exact zero_lt_one
  obtain ⟨l, hl, hm⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty N.param.layerR
  change N.param.r = N.param.layerR l at hm
  have he : N.param.initCost (Fin.last _) + N.param.layerR l = 1 := by
    rw [← hm]
    exact hf
  let V := fun j : Layer k => if N.param.initCost (Fin.last _) + N.param.layerR j = 1
    then bodyKernel N j ξ ξ else 0
  have hV (j : Layer k) : 0 ≤ V j := by
    dsimp only [V]
    split
    · exact (hblock j).le
    · exact le_rfl
  have hsum := Finset.single_le_sum (fun j _ => hV j) hl
  have hVl : 0 < V l := by simpa only [V, if_pos he] using hblock l
  unfold tangentKernel
  refine add_pos_of_nonneg_of_pos ?_ (hVl.trans_le hsum)
  split
  · exact (hQ (k + 1)).le
  · exact le_rfl

/-- Suppressing the learned readout isolates the old-readout contraction also when both faces are tight. -/
private theorem initial_readout_probe_witness (p : AbcParam (k + 1)) (d : ℕ) [NeZero d]
    (hp : p.Pseudostable) (hf : p.ReadoutMaxInit) :
    ∀ᶠ φ in paperActivations, ∃ u : Routine d, ∃ t ξ, 0 < t ∧
      Lower (Action.stat (model p d φ) u t ξ .initialReadout) := by
  have hr₀ : 0 ≤ p.r := hp.2.1
  change p.initCost (Fin.last _) + p.r = 1 at hf
  have hs₁ : p.initCost (Fin.last _) ≤ 1 := by linarith
  obtain ⟨q, hq, hS, hstep, hr, hpath⟩ := slow_readout_chart (d := d) p hp
    (hs₁.trans hp.2.2.1) (p.initCost (Fin.last _)) le_rfl (by linarith)
  have hface : q.ReadoutMaxInit := by
    change q.initCost (Fin.last _) + q.r = 1
    rw [hS, hr, hf]
  have hw : ∀ᶠ φ in paperActivations, ∃ (ξ : Input d) (a c : ℝ), c ≠ 0 ∧
      AtLimit (Action.stat (model q d φ) (probe ξ a) 1 ξ .initialReadout) c := by
    by_cases hflat : q.r = 0
    · have hs : q.initCost (Fin.last _) = 1 := by
        change q.initCost (Fin.last _) + q.r = 1 at hface
        simpa only [hflat, add_zero] using hface
      have hi : q.initCost (Fin.last _) ≤ q.stepCost (Fin.last _) := by rw [hs, hstep]; norm_num
      filter_upwards [smooth_paper, first_logit_cubic q d hq hflat (Or.inl hface) hi] with φ hφ h₃
      let M := model q d φ
      obtain ⟨ξ, _, hC, h₃⟩ := h₃
      obtain ⟨a, _, ha⟩ : ∃ a, 0 < a ∧ firstLogit M ξ a ≠ 0 := by
        by_contra! h
        have heq : Set.EqOn (firstLogit M ξ) (fun _ => 0) (Set.Ici 0) := by
          intro b hb
          rcases eq_or_lt_of_le (Set.mem_Ici.mp hb) with he | hpos
          · subst b
            exact zero_mul _
          · exact h b hpos
        apply h₃
        have hmem : (0 : ℝ) ∈ Set.Ici 0 := Set.mem_Ici.mpr le_rfl
        rw [← iteratedDerivWithin_eq_iteratedDeriv (uniqueDiffOn_Ici 0) hC hmem,
          iteratedDerivWithin_congr (n := 3) heq hmem, iteratedDerivWithin_const] <;> norm_num
      obtain ⟨_, _, hU⟩ := slow_probe_limits q hq hface hstep φ hφ ξ a
      have hF := first_logit_limit M hφ hq hflat hi ξ a
      have h₀ := initial_zero M hφ hq.1 (by change 1/2 < q.initCost (Fin.last _); rw [hs]; norm_num) ξ
      refine ⟨ξ, a, _, ha, ?_⟩
      filter_upwards [hF, h₀, hU] with z hzF hz₀ hzU
      have h := (hzF.sub hz₀).sub hzU
      simp only [sub_zero] at h
      refine h.congr fun n => ?_
      have e := logit_change (initWeights q (z n)) (state M (probe ξ a) 1 (z n)) φ ξ
      change logits M (probe ξ a) 1 ξ n (z n) - initialLogit M ξ n (z n) = _ at e
      change (logits M (probe ξ a) 1 ξ n (z n) - initialLogit M ξ n (z n)) -
        readoutUpdate (initWeights q (z n)) (state M (probe ξ a) 1 (z n)) φ ξ =
          readoutOnFeatureChange (initWeights q (z n)) (state M (probe ξ a) 1 (z n)) φ ξ
      rw [e]
      ring
    · have hpos : 0 < q.r := lt_of_le_of_ne hq.2.1 (Ne.symm hflat)
      filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
      let M := model q d φ
      let ξ : Input d := 1
      obtain ⟨c, hc, hU⟩ := slow_probe_limits q hq hface hstep φ hφ ξ 1
      have hD : AtLimit (fun n z => logits M (probe ξ 1) 1 ξ n z - initialLogit M ξ n z) c := by
        filter_upwards [hU, hc] with z hzU hzc
        have h := hzU.add hzc
        rw [zero_add] at h
        exact h.congr fun n => (logit_change (initWeights q (z n)) (state M (probe ξ 1) 1 (z n)) φ ξ).symm
      have he := probe_displacement_limit (positive_r_kernel M hφ hq hpos).2 ξ 1 1 hD
      have hdiag := init_face_tangent_pos M hφ hne hface ξ (one_ne_zero : ξ ≠ 0)
      refine ⟨ξ, 1, c, ?_, hc⟩
      rw [he]
      simpa only [Nat.cast_one, one_mul] using neg_ne_zero.mpr hdiag.ne'
  filter_upwards [hw] with φ hwφ
  obtain ⟨ξ, a, c, hc, h⟩ := hwφ
  refine ⟨probe ξ a, 1, ξ, by omega, lower_of_limit hc ?_⟩
  filter_upwards [h] with z hz
  refine hz.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  simpa only [sub_self, widthScale, neg_zero, Real.rpow_zero, one_mul] using (hpath φ ξ a hn (z n)).1

/-- A critical local action has a nonzero training witness [TP4:983–1007, MP:1173–1174]. -/
theorem critical_action_lower (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (a : Action k) (ha : Action.rate p a = 0) :
    ∀ᶠ φ in paperActivations, ∃ u : Routine d, ∃ t ξ, 0 < t ∧ Lower (Action.stat (model p d φ) u t ξ a) := by
  cases a with
  | hidden l => exact hidden_probe_witness p d hp l ha
  | readout =>
    filter_upwards [smooth_paper, activation_witnesses] with φ hφ hne
    exact readout_probe_witness (model p d φ) hφ hne.1 hp (sub_eq_zero.mp ha)
  | initialReadout => exact initial_readout_probe_witness p d hp (sub_eq_zero.mp ha)

/-- A decaying upper bound rules out an order-one lower bound on independent widths. -/
private theorem not_lower_of_positive_rate {s : Statistic k d} {e : ℝ} (he : 0 < e)
    (hu : Upper s e) : ¬ Lower s := by
  rintro ⟨A, hA, hLower⟩
  obtain ⟨B, _, hUpper⟩ := hu
  have hScale : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop
  have hScaled : Tendsto (fun n : ℕ => B * widthScale n e) atTop (𝓝 (B * 0)) :=
    tendsto_const_nhds.mul hScale
  have hSmall : ∀ᶠ n : ℕ in atTop, B * widthScale n e < A :=
    hScaled.eventually_lt_const (by simpa only [mul_zero] using hA)
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, hzU, hzL⟩ := (hUpper.and hLower).exists
  obtain ⟨n, hnU, hnL, hnSmall⟩ := (hzU.and (hzL.and hSmall)).exists
  have hOne : widthScale n 0 = 1 := by simp only [widthScale, neg_zero, Real.rpow_zero]
  rw [hOne, mul_one] at hnL
  exact (not_lt_of_ge (hnL.trans hnU)) hnSmall

theorem maximal_iff_rate_zero (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (a : Action k) :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → (Maximal (model p d φ) a ↔ Action.rate p a = 0) := by
  by_cases hp : p.Pseudostable
  · by_cases ha : Action.rate p a = 0
    · filter_upwards [stability_iff p d, smooth_paper, critical_action_lower p d hp a ha]
        with φ hStability hφ hLower
      intro hStable
      refine ⟨fun _ => ha, fun _ => ?_⟩
      obtain ⟨u, t, ξ, ht, hl⟩ := hLower
      have hu := action_upper (model p d φ) hφ hp (hStability.mp hStable).2 a u t ξ
      change Upper (Action.stat (model p d φ) u t ξ a) (Action.rate p a) at hu
      rw [ha] at hu
      exact ⟨u, t, ξ, ht, hu, hl⟩
    · have hRate : 0 ≤ Action.rate p a := by
        cases a with
        | hidden l => exact hp.2.1.trans (Finset.inf'_le p.layerR (Finset.mem_univ l))
        | readout => exact sub_nonneg.mpr hp.2.2.1
        | initialReadout => exact sub_nonneg.mpr hp.2.2.2
      have hPositive := lt_of_le_of_ne hRate (Ne.symm ha)
      filter_upwards [stability_iff p d, smooth_paper] with φ hStability hφ
      intro hStable
      constructor
      · rintro ⟨u, t, ξ, _, _, hl⟩
        exact (not_lower_of_positive_rate hPositive
          (action_upper (model p d φ) hφ hp (hStability.mp hStable).2 a u t ξ) hl).elim
      · exact fun h => (ha h).elim
  · filter_upwards [stability_iff p d] with φ hStability
    exact fun hStable => (hp (hStability.mp hStable).1).elim

/-- TP4 Prop 5.3 tests ΔWˡ on the current input to the layer [TP4:983–991, prop:maximalupdate]. -/
theorem maximal_hidden_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (l : Layer k) :
    ∀ᶠ φ in paperActivations, Stable (model p d φ) → (Maximal (model p d φ) (.hidden l) ↔ p.layerR l = 0) :=
  maximal_iff_rate_zero p d (.hidden l)

/-- TP4 Prop 5.5 characterizes both readout faces independently [TP4:1001–1007, prop:lastlayermaximal]. -/
theorem maximal_readout_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → (Maximal N .readout ↔ p.stepCost (Fin.last _) = 1) ∧
        (Maximal N .initialReadout ↔ p.initCost (Fin.last _) + p.r = 1) := by
  filter_upwards [maximal_iff_rate_zero p d .readout, maximal_iff_rate_zero p d .initialReadout] with φ h₁ h₂
  intro _ hs
  exact ⟨(h₁ hs).trans sub_eq_zero, (h₂ hs).trans sub_eq_zero⟩

/-- The observed maximal actions select the shared μP orbit [TP4:1010–1013]. -/
theorem maximal_iff_muP_orbit (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      Stable N → (((∀ l, Maximal N (.hidden l)) ∧ Maximal N .readout ∧
        Maximal N .initialReadout) ↔ AbcParam.SameOrbit (muP (k + 1)) p) := by
  have hidden := Filter.eventually_all.mpr (maximal_hidden_iff p d)
  filter_upwards [hidden, maximal_readout_iff p d, stability_iff p d] with φ hh ho hs
  intro _ stable
  obtain ⟨out, ini⟩ := ho stable
  rw [← muP_characterization]
  constructor
  · rintro ⟨body, readout, init⟩
    refine ⟨(hs.mp stable).1, ?_, ini.mp init⟩
    intro j
    refine Fin.lastCases ?_ (fun i => ?_) j
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using out.mp readout
    · simpa [AbcParam.MaxUpdated] using ((hh i) stable).mp (body i)
  · rintro ⟨_, all, init⟩
    refine ⟨fun i => ((hh i) stable).mpr ?_, out.mpr ?_, ini.mpr init⟩
    · simpa [AbcParam.MaxUpdated] using all i.castSucc
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using all (Fin.last (k + 1))

end TensorEngine.TP4Class.Analytic
