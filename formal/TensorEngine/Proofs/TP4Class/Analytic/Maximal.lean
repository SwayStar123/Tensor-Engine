import Batteries.Tactic.OpenPrivate
import TensorEngine.Proofs.TP4Class.Analytic.Stability
import TensorEngine.Proofs.TP4Class.Analytic.Witnesses
import TensorEngine.Proofs.Programs.Initial.Limit
import TensorEngine.Proofs.Programs.Initial.PL
import TensorEngine.Soundness.Vec
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Topology.Compactification.OnePoint.Basic
import Mathlib.Topology.TietzeExtension
import Mathlib.MeasureTheory.Integral.DominatedConvergence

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

open private encoded_base encoded_congr encoded_mul encoded_add encoded_const encoded_map
  encoded_matrix_action encoded_register encoded_readout_column encoded_gram_rows initPreRow_pl
  weights_h_zero weights_h_succ linear_rank_sub transpose_step_apply widthScale_factor widthScale_mean
  from TensorEngine.Proofs.TP4Class.Analytic.Program

private abbrev ProbeWeights (k d : ℕ) := (n : ℕ) → Draw k d n → Weights k d n

/-- Encode a matrix by its actions so that each SGD outer product needs just one empirical Gram. -/
private structure ProbeEncoding (M : Network k d) (ξ : Input d) (m : ℝ) (w : ProbeWeights k d) : Prop where
  input : EncodedRows M (fun n z => Training.hid (w n z).input ξ)
  forward : ∀ j (v : Rows k d), EncodedRows M v →
    EncodedRows M (fun n z => Ops.linear 1 ((w n z).hidden j) (v n z))
  transpose : ∀ j (v : Rows k d), EncodedRows M v →
    EncodedRows M (fun n z => Ops.linearT 1 ((w n z).hidden j) (v n z))
  readout : EncodedRows M (fun n z i => (w n z).readout i / widthScale n m)

/-- Both sweeps use the same encoded weights and the same training input. -/
private theorem probe_sweeps {M : Network k d} {ξ : Input d} {m : ℝ} {w : ProbeWeights k d}
    (hw : ProbeEncoding M ξ m w) {φ : ℝ → ℝ} (hφ : Smooth φ) :
    (∀ l, EncodedRows M (fun n z => (w n z).x φ ξ l)) ∧
    (∀ l, EncodedRows M (fun n z i => (w n z).back φ ξ l i / widthScale n m)) := by
  have pre (l : Layer k) : EncodedRows M (fun n z => (w n z).h φ ξ l) := by
    induction l using Fin.induction with
    | zero => simpa only [weights_h_zero] using hw.input
    | succ j ih =>
      have h := hw.forward j (fun n z i => φ ((w n z).h φ ξ j.castSucc i))
        (encoded_map M ih φ (hφ.2 φ (by simp)))
      simp only [weights_h_succ]
      exact h
  refine ⟨fun l => encoded_map M (pre l) φ (hφ.2 φ (by simp)), ?_⟩
  have gate (l : Layer k) := encoded_map M (pre l) (deriv φ) (hφ.2 (deriv φ) (by simp))
  intro l
  induction l using Fin.reverseInduction
  · apply encoded_congr M (encoded_mul M hw.readout (gate (Fin.last k)))
    intro n _ z i
    simp only [Weights.back, Fin.reverseInduction_last]
    ring
  · rename_i j ih
    apply encoded_congr M (encoded_mul M (hw.transpose j _ ih) (gate j.castSucc))
    intro n _ z i
    let b := (w n z).back φ ξ j.succ
    let S := widthScale n m
    have hb : (fun a => b a / S) = fun a => S⁻¹ * b a := by
      funext a
      rw [div_eq_mul_inv, mul_comm]
    change Ops.linearT 1 ((w n z).hidden j) (fun a => b a / S) i *
      deriv φ ((w n z).h φ ξ j.castSucc i) = (w n z).back φ ξ j.castSucc i / S
    rw [hb, Ops.linearT_smul, Weights.back, Fin.reverseInduction_castSucc]
    change _ = (Ops.linearT 1 ((w n z).hidden j) b i * _) / S
    ring

/-- Balance makes every initial hidden matrix a normalized Gaussian block on the original draw. -/
private theorem probe_init_encoding (M N : Network k d) (hp : N.param.InitStable) (ξ : Input d)
    (m : ℝ) (hm : m ≤ N.param.initCost (Fin.last _)) :
    ProbeEncoding M ξ m (fun _ z => initWeights N.param z) := by
  let p := N.param
  have hfirst : p.initCost 0 = 0 := by simpa [AbcParam.firstIndicator] using hp.1 (0 : Layer k)
  have hscale (n : ℕ) (j : Fin k) : widthScale n (p.initCost j.succ.castSucc) = 1 / Real.sqrt n := by
    have h : p.initCost j.succ.castSucc = 1/2 := by simpa [AbcParam.firstIndicator] using hp.1 j.succ
    rw [h, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
    exact (one_div _).symm
  constructor
  · let f := fun (_ : Fin 0 → ℝ) (x : Fin (d + 1) → ℝ) => (∑ j : Fin d, x j.castSucc * ξ j) * (1 / Real.sqrt d)
    have hf : Programs.NoRank.Initial.Joint f := (initPreRow_pl ξ 0 0).pl
    apply encoded_congr M (encoded_base M Fin.elim0 f hf)
    intro n _ z i
    change _ = Training.hid (initWeights p z).input ξ i
    simp [f, Training.hid, initWeights, hfirst, widthScale, Training.Ue, Ops.linear_apply]
  · intro j v hv
    apply encoded_congr M (encoded_matrix_action M hv j false)
    intro n _ z i
    change Ops.linear (1 / Real.sqrt n) (blk z.2 j) (v n z) i = Ops.linear 1 ((initWeights p z).hidden j) (v n z) i
    simp only [initWeights, hscale, Ops.linear_apply, mul_one, Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => by ring
  · intro j v hv
    apply encoded_congr M (encoded_matrix_action M hv j true)
    intro n _ z i
    change Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (v n z) i = Ops.linearT 1 ((initWeights p z).hidden j) (v n z) i
    simp only [initWeights, hscale, Ops.linearT_apply, mul_one, Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => by ring
  · apply encoded_congr M (encoded_mul M (encoded_register M (.scale _ (sub_nonneg.mpr hm))) (encoded_readout_column M))
    intro n hn z i
    change widthScale n (p.initCost (Fin.last _) - m) * _ = (widthScale n (p.initCost (Fin.last _)) * _) / widthScale n m
    rw [widthScale_factor hn (p.initCost (Fin.last _)) m]
    field_simp [(positive_widthScale hn m).ne'] <;> ring

/-- The normalized SGD update accepts the same scalar step size in every coordinate. -/
private theorem probe_step_encoding (M N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (ξ : Input d) (a : ℕ → ℝ) (ha : EncodedRows M (fun n _ _ => -a n)) (t : ℕ)
    (w : ProbeWeights k d) :
    let m := min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))
    ProbeEncoding M ξ m w → ProbeEncoding M ξ m (fun n z => (w n z).step N.act N.param (probe ξ (a n)) t) := by
  intro m hw
  let p := N.param
  obtain ⟨hx, hb⟩ := probe_sweeps hw hφ
  have hpow (l : Layer k) := encoded_register M (.scale (p.layerR l)
    (hp.2.1.trans (Finset.inf'_le p.layerR (Finset.mem_univ l))))
  have h₀ : p.layerR 0 = p.stepCost 0 + m := by
    simp [p, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, m] <;> ring
  have hj (j : Fin k) : p.layerR j.succ = p.stepCost j.succ.castSucc + m - 1 := by
    simp [p, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, m] <;> ring
  constructor
  · let D := 1 / Real.sqrt d
    let Q := (∑ j, ξ j * ξ j) * (D * D)
    apply encoded_congr M (encoded_add M hw.input (encoded_mul M (encoded_mul M
      (encoded_mul M ha (encoded_const M Q)) (hpow 0)) (hb 0)))
    intro n hn z i
    let W := w n z
    let b := W.back N.act ξ 0 i
    change Training.hid W.input ξ i + (-a n * Q * widthScale n (p.layerR 0) * (b / widthScale n m)) = _
    rw [h₀, widthScale_add hn]
    let v (j : Fin n) := a n * widthScale n (p.stepCost 0) * W.back N.act ξ 0 j * D
    have he : (W.step N.act p (probe ξ (a n)) t).input = fun j u => W.input j u - v j * ξ u := by
      funext j u
      simp only [Weights.step, probe, deriv_id, mul_one, Fin.castSucc_zero, v, D]
      ring
    change _ = Training.hid (W.step N.act p (probe ξ (a n)) t).input ξ i
    rw [he]
    simp only [Training.hid, linear_rank_sub]
    change (Training.hid W.input ξ i) + _ = (Training.hid W.input ξ i) - (v i * _) * D
    dsimp only [v, b, Q]
    field_simp [(positive_widthScale hn m).ne'] <;> ring
  · intro j v hv
    apply encoded_congr M (encoded_add M (hw.forward j v hv) (encoded_mul M
      (encoded_mul M ha (hb j.succ)) (encoded_mul M (hpow j.succ) (encoded_gram_rows M (hx j.castSucc) hv))))
    intro n hn z i
    let W := w n z
    let x := W.x N.act ξ j.castSucc
    let b := W.back N.act ξ j.succ
    let c (i : Fin n) := a n * widthScale n (p.stepCost j.succ.castSucc) * b i
    have he : (W.step N.act p (probe ξ (a n)) t).hidden j = fun i u => W.hidden j i u - c i * x u := by
      funext i u
      simp only [Weights.step, probe, deriv_id, mul_one, c, b, x]
    change Ops.linear 1 (W.hidden j) (v n z) i + (-a n * (b i / widthScale n m)) *
      (widthScale n (p.layerR j.succ) * Training.gram x (v n z)) = Ops.linear 1 ((W.step N.act p (probe ξ (a n)) t).hidden j) (v n z) i
    rw [he, linear_rank_sub, hj, Training.gram, widthScale_mean hn, widthScale_add hn]
    dsimp only [c]
    field_simp [(positive_widthScale hn m).ne'] <;> ring
  · intro j v hv
    apply encoded_congr M (encoded_add M (hw.transpose j v hv) (encoded_mul M
      (encoded_mul M ha (hx j.castSucc)) (encoded_mul M (hpow j.succ) (encoded_gram_rows M (hb j.succ) hv))))
    intro n hn z i
    simpa only [probe, deriv_id, mul_one, hj, Register.value] using
      (transpose_step_apply hn p (w n z) N.act (probe ξ (a n)) t j (v n z) i m).symm
  · let q := p.stepCost (Fin.last _)
    have he : 0 ≤ q - m := sub_nonneg.mpr (min_le_right _ _)
    apply encoded_congr M (encoded_add M hw.readout (encoded_mul M (encoded_mul M ha
      (encoded_register M (.scale _ he))) (hx (Fin.last k))))
    intro n hn z i
    change (w n z).readout i / widthScale n m +
      -a n * widthScale n (q - m) * _ = ((w n z).step N.act p (probe ξ (a n)) t).readout i / widthScale n m
    simp only [Weights.step, probe, deriv_id, mul_one]
    change _ = ((w n z).readout i - a n * widthScale n q * _) / widthScale n m
    rw [widthScale_factor hn q m]
    field_simp [(positive_widthScale hn m).ne'] <;> ring

open private widthLaw_gaussianDraws encoded_feedback mean_const from TensorEngine.Proofs.TP4Class.Analytic.Program
open private first_scale_limit from TensorEngine.Proofs.TP4Class.Analytic.FirstStep

/-- A convergent scalar schedule is a continuous scalar-only read of reciprocal width. -/
private theorem encoded_schedule (M : Network k d) (a : ℕ → ℝ) {a₀ : ℝ}
    (ha : Tendsto a atTop (𝓝 a₀)) : EncodedRows M (fun n _ _ => a n) := by
  let e := OnePoint.continuousMapMkNat (fun n => widthScale (n+1) 1) 0
    (by simpa only [if_neg one_ne_zero, Function.comp_def] using
      (first_scale_limit (e := 1) zero_le_one).comp (tendsto_add_atTop_nat 1))
  let f := OnePoint.continuousMapMkNat (fun n => a (n+1)) a₀ (ha.comp (tendsto_add_atTop_nat 1))
  have hinj : Function.Injective e := by
    intro x y h
    induction x using OnePoint.rec <;> induction y using OnePoint.rec
    · rfl
    · rename_i j
      exact ((positive_widthScale (Nat.zero_lt_succ j) 1).ne' h.symm).elim
    · rename_i i
      exact ((positive_widthScale (Nat.zero_lt_succ i) 1).ne' h).elim
    · rename_i i j
      change ((↑(i+1) : ℝ) ^ (-(1 : ℝ))) = ((↑(j+1) : ℝ) ^ (-(1 : ℝ))) at h
      simp only [Real.rpow_neg_one, inv_inj] at h
      have hij : i + 1 = j + 1 := by exact_mod_cast h
      rw [show i = j by omega]
  obtain ⟨F, hF⟩ := ContinuousMap.exists_extension (e.continuous.isClosedEmbedding hinj) f
  have heval (i : ℕ) : F (widthScale (i+1) 1) = a (i+1) := DFunLike.congr_fun hF (i : OnePoint ℕ)
  apply encoded_congr M (encoded_feedback M (encoded_register M (.scale 1 zero_le_one)) F F.continuous)
  intro n hn z i
  cases n with
  | zero => omega
  | succ n =>
    change F ((∑ _ : Fin (n+1), widthScale (n+1) 1) / (n+1 : ℕ)) = _
    rw [mean_const (Nat.succ_pos n), heval]

open Programs.NoRank.Initial in
/-- A zero auxiliary activation makes every optional logit register identically zero. -/
private theorem probe_encoded_limit (p : AbcParam (k+1)) {X : Statistic k d}
    (h : Represented (⟨p, fun _ => 0⟩ : Network k d) X) :
    (∃ b, AtLimit X b) ∧ ∀ n, 0 < n → Measurable (X n) := by
  let M : Network k d := ⟨p, fun _ => 0⟩
  obtain ⟨r, K, reg, P, o, hP, hψ, ho, he⟩ := h
  let c (n : ℕ) (j : Fin r) := match reg j with
    | .scale e _ => widthScale n e
    | .initial _ => 0
  let b (j : Fin r) : ℝ := match reg j with
    | .scale e _ => if e = 0 then 1 else 0
    | .initial _ => 0
  have hreg (n : ℕ) (z : Draw k d n) : (fun j => (reg j).value M n z) = c n := by
    funext j
    cases hj : reg j with
    | scale e _ => simp only [c, hj, Register.value]
    | initial ξ => simp [c, hj, Register.value, initialLogit, M, Weights.f, Weights.x, Ops.linear_apply]
  have hc : Tendsto c atTop (𝓝 b) := by
    apply tendsto_pi_nhds.mpr
    intro j
    cases hj : reg j with
    | scale e he => simpa only [c, b, hj] using first_scale_limit he
    | initial ξ => simpa only [c, b, hj] using (tendsto_const_nhds : Tendsto (fun _ : ℕ => (0 : ℝ)) atTop (𝓝 0))
  have heq (n : ℕ) (hn : 0 < n) (z : Draw k d n) : X n z = P.eval o (c n) z :=
    (he n hn z).trans (congrArg (fun u => P.eval o u z) (hreg n z))
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  constructor
  · refine ⟨P.limit 0 1 o b, ?_⟩
    filter_upwards [master_initial_ae P 0 1 (fun j _ => hP j) (fun j _ => hψ j)
      (widthLaw k d) (fun n z => z n) (widthLaw_gaussianDraws k d) (fun n _ => c n) b
      (ae_of_all _ fun _ => hc) o ho] with z hz
    exact hz.congr' ((eventually_gt_atTop 0).mono fun n hn => (heq n hn (z n)).symm)
  · intro n hn
    rw [show X n = fun z => P.eval o (c n) z from funext (heq n hn)]
    have hcont := continuous_eval P (fun j _ => hP j) (fun j _ => hψ j) o ho n
    exact (hcont.comp (continuous_const.prodMk continuous_id)).measurable

/-- A convergent probe-rate schedule gives a deterministic two-time Gram limit. -/
private theorem probe_overlap_schedule (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (ξ : Input d) (l : Layer k) (j t : ℕ) (a : ℕ → ℝ)
    {a₀ : ℝ} (ha : Tendsto a atTop (𝓝 a₀)) :
    let X : Statistic k d := fun n z => Training.gram ((state N (probe ξ (a n)) j z).x N.act ξ l)
      ((state N (probe ξ (a n)) t z).x N.act ξ l)
    (∃ b, AtLimit X b) ∧ ∀ n, 0 < n → Measurable (X n) := by
  let M : Network k d := ⟨N.param, fun _ => 0⟩
  let m := min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))
  have hstage (s : ℕ) : ProbeEncoding M ξ m (fun n z => state N (probe ξ (a n)) s z) := by
    induction s with
    | zero => exact probe_init_encoding M N hp.1 ξ m (min_le_left _ _)
    | succ s ih => exact probe_step_encoding M N hφ hp ξ a (encoded_schedule M _ ha.neg) s _ ih
  exact probe_encoded_limit N.param (encode_row_gram M _ _ ((probe_sweeps (hstage j) hφ).1 l)
    ((probe_sweeps (hstage t) hφ).1 l))

/-- Interleave a diagonal sequence with the zero probe to detect discontinuity of a width limit. -/
private theorem continuous_probe_limit (X : ℝ → Statistic k d) (G : ℝ → ℝ)
    (hG : ∀ a, AtLimit (X a) (G a)) (hm : ∀ a n, 0 < n → Measurable (X a n))
    (hpath : ∀ u : ℕ → ℝ, Tendsto u atTop (𝓝 0) →
      ∃ c, AtLimit (fun n => X (u n) n) c) : ContinuousAt G 0 := by
  classical
  let μ := widthLaw k d
  letI : IsProbabilityMeasure μ := by
    unfold μ widthLaw
    infer_instance
  let f (x : ℝ) := min 1 |x - G 0|
  have hf : Continuous f := continuous_const.min (continuous_id.sub continuous_const).abs
  have hf₀ : f (G 0) = 0 := by simp [f]
  let E (a : ℝ) (n : ℕ) := ∫ z : Samples k d, f (X a n (z n)) ∂μ
  have hE (u : ℕ → ℝ) (c : ℝ) (hc : AtLimit (fun n => X (u n) n) c) :
      Tendsto (fun n => E (u n) n) atTop (𝓝 (f c)) := by
    have hm' : ∀ᶠ n : ℕ in atTop, AEStronglyMeasurable (fun z : Samples k d => f (X (u n) n (z n))) μ :=
      (eventually_gt_atTop 0).mono fun n hn =>
        (hf.measurable.comp ((hm (u n) n hn).comp (measurable_pi_apply n))).aestronglyMeasurable
    have hb : ∀ n, ∀ᵐ z : Samples k d ∂μ, ‖f (X (u n) n (z n))‖ ≤ 1 := by
      intro n
      exact ae_of_all _ fun z => by
        dsimp only [f]
        rw [Real.norm_eq_abs, abs_of_nonneg (le_min zero_le_one (abs_nonneg _))]
        exact min_le_left _ _
    have h := tendsto_integral_filter_of_dominated_convergence (bound := fun _ : Samples k d => (1 : ℝ))
      hm' (Eventually.of_forall hb) (integrable_const _) (hc.mono fun z hz => hf.continuousAt.tendsto.comp hz)
    simpa only [integral_const, probReal_univ, one_smul, E, μ] using h
  by_contra hbad
  rw [Metric.continuousAt_iff] at hbad
  push_neg at hbad
  obtain ⟨ε, hε, hbad⟩ := hbad
  let δ := min 1 ε / 2
  have hδ : 0 < δ := half_pos (lt_min one_pos hε)
  have hsmall : Tendsto (fun j : ℕ => 1 / ((j : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  choose u hu hgap using fun j : ℕ => hbad (1 / ((j : ℝ) + 1)) (by positivity)
  have hu₀ : Tendsto u atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.mpr
    intro η hη
    obtain ⟨j, hj⟩ := eventually_atTop.1 (hsmall.eventually_lt_const hη)
    exact ⟨j, fun i hi => (hu i).trans (hj i hi)⟩
  have hlarge (i : ℕ) : ∀ᶠ n : ℕ in atTop, δ ≤ E (u i) n := by
    have h := hE (fun _ => u i) _ (hG (u i))
    apply h.eventually_const_le
    have he : ε ≤ |G (u i) - G 0| := by simpa only [Real.dist_eq] using hgap i
    exact (half_lt_self (lt_min one_pos hε)).trans_le (min_le_min_left 1 he)
  choose B hB using fun i => eventually_atTop.1 (hlarge i)
  let b : ℕ → ℕ := Nat.rec (B 0) (fun i v => max (v+1) (B (i+1)))
  have hb : StrictMono b := strictMono_nat_of_lt_succ fun i => Nat.lt_of_lt_of_le (Nat.lt_succ_self _) (le_max_left _ _)
  have hB' (i : ℕ) : B i ≤ b i := by cases i with
    | zero => exact le_rfl
    | succ i => exact le_max_right _ _
  let w (i : ℕ) := 2 * b i
  have hw : StrictMono w := fun i j hij => Nat.mul_lt_mul_of_pos_left (hb hij) (by omega : 0 < 2)
  let v (n : ℕ) := if h : n ∈ Set.range w then u h.choose else 0
  have hvw (i : ℕ) : v (w i) = u i := by
    have h : w i ∈ Set.range w := ⟨i, rfl⟩
    simp only [v, dif_pos h, hw.injective h.choose_spec]
  have hodd (i : ℕ) : v (2*i+1) = 0 := by
    apply dif_neg
    rintro ⟨j, hj⟩
    dsimp only [w] at hj
    omega
  have hv : Tendsto v atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.mpr
    intro η hη
    obtain ⟨i, hi⟩ := Metric.tendsto_atTop.mp hu₀ η hη
    refine ⟨w i, fun n hn => ?_⟩
    by_cases h : n ∈ Set.range w
    · obtain ⟨j, rfl⟩ := h
      rw [hvw]
      exact hi j (hw.le_iff_le.mp hn)
    · simpa only [v, dif_neg h, dist_self] using hη
  obtain ⟨c, hc⟩ := hpath v hv
  have ht : Tendsto (fun i : ℕ => 2*i+1) atTop atTop :=
    (strictMono_nat_of_lt_succ (fun i => by omega) : StrictMono (fun i : ℕ => 2*i+1)).tendsto_atTop
  have heq : c = G 0 := by
    obtain ⟨z, hz, hz₀⟩ := (show ∀ᵐ z ∂μ, _ from hc.and (hG 0)).exists
    apply tendsto_nhds_unique_of_eventuallyEq (hz.comp ht) (hz₀.comp ht)
    exact Eventually.of_forall fun i => by simp only [Function.comp_apply, hodd]
  subst c
  have hzero := (hE v _ hc).comp hw.tendsto_atTop
  rw [hf₀] at hzero
  obtain ⟨i, hi⟩ := (hzero.eventually_lt_const hδ).exists
  change E (v (w i)) (w i) < δ at hi
  rw [hvw] at hi
  exact hi.not_ge (hB i (w i) ((hB' i).trans (by dsimp [w]; omega)))

open private initial_bp_contractions from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- The diagonal of a two-time probe overlap at zero step size is the initialization energy. -/
private theorem probe_feature_overlap (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (ξ : Input d) (l : Layer k) (j t : ℕ) (hj : j ≤ t) (ht : t ≤ 2) :
    ∃ G : ℝ → ℝ, (∀ a, AtLimit (fun _ z => Training.gram
      ((state N (probe ξ a) j z).x N.act ξ l) ((state N (probe ξ a) t z).x N.act ξ l)) (G a)) ∧
      ContinuousAt G 0 ∧ G 0 = featureCov N.act (l.val + 1) ξ ξ := by
  classical
  let X (a : ℝ) : Statistic k d := fun _ z => Training.gram ((state N (probe ξ a) j z).x N.act ξ l)
    ((state N (probe ξ a) t z).x N.act ξ l)
  have hfixed (a : ℝ) := probe_overlap_schedule N hφ hp ξ l j t (fun _ => a) tendsto_const_nhds
  choose G hG using fun a => (hfixed a).1
  have hX (a : ℝ) : AtLimit (X a) (G a) := hG a
  refine ⟨G, hX, continuous_probe_limit X G hX (fun a => (hfixed a).2)
    (fun u hu => (probe_overlap_schedule N hφ hp ξ l j t u hu).1), ?_⟩
  have hfrozen {n : ℕ} (z : Draw k d n) (s : ℕ) : state N (probe ξ 0) s z = initWeights N.param z := by
    induction s with
    | zero => rfl
    | succ s ih =>
      change (state N (probe ξ 0) s z).step N.act N.param (probe ξ 0) s = _
      rw [ih]
      cases h : initWeights N.param z
      simp [Weights.step, probe, h]
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, hz, hi⟩ := ((hX 0).and (initial_bp_contractions N hφ hp.1 ξ ξ)).exists
  apply tendsto_nhds_unique hz
  refine ((hi l).1).congr fun n => ?_
  change widthScale n 1 * dotProduct _ _ = X 0 n (z n)
  simp only [X, hfrozen, Training.gram, widthScale, Real.rpow_neg_one, div_eq_inv_mul, dotProduct]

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

open private backGram reweight_gram from TensorEngine.Proofs.TP4Class.Analytic.Kernel

/-- At initialization the independent readout contributes one unit of incoming variance. -/
private theorem probe_initial_grams (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.InitStable) (ξ : Input d) :
    let D := fun l : Layer k => gaussianPair (featureCov N.act l.val) (deriv N.act) ξ ξ
    ∃ V : Layer k → ℝ, V (Fin.last k) = D (Fin.last k) ∧
      (∀ j : Fin k, V j.castSucc = D j.castSucc * V j.succ) ∧ ∀ l a,
      AtLimit (fun n z => Training.gram (probeBack N ξ a 0 l n z) (probeBack N ξ a 0 l n z))
        (if N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _) then V l else 0) := by
  intro D
  let V := Fin.reverseInduction (motive := fun _ : Layer k => ℝ)
    (D (Fin.last k)) (fun j v => D j.castSucc * v)
  have hlast : V (Fin.last k) = D (Fin.last k) := by simp only [V, Fin.reverseInduction_last]
  have hnext (j : Fin k) : V j.castSucc = D j.castSucc * V j.succ := by
    simp only [V, Fin.reverseInduction_castSucc]
  refine ⟨V, hlast, hnext, ?_⟩
  intro l a
  filter_upwards [initial_bp_contractions N hφ hp ξ ξ] with z hz
  have hV (j : Layer k) : Tendsto (fun n => backGram N ξ ξ j n (z n)) atTop (𝓝 (V j)) := by
    induction j using Fin.reverseInduction
    · have h := ((hz (Fin.last k)).2).add_const (D (Fin.last k))
      simpa only [Fin.lastCases_last, mul_one, D, sub_add_cancel, zero_add, hlast] using h
    · rename_i j ih
      have h := ((hz j.castSucc).2).add (ih.const_mul (D j.castSucc))
      simpa only [Fin.lastCases_castSucc, D, sub_add_cancel, zero_add, hnext] using h
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let b := min s q
  let T (n : ℕ) := (initWeights N.param (z n)).back N.act ξ l
  have ht : Tendsto (fun n => widthScale n (1 - 2*s) * dotProduct (T n) (T n)) atTop
      (𝓝 (V l)) := hV l
  have hb : 1 - 2*s ≤ 1 - 2*b := by linarith [show b ≤ s from min_le_left _ _]
  have h := reweight_gram (x := fun n => dotProduct (T n) (T n)) hb ht
  have he : (1 - 2*b = 1 - 2*s) ↔ s ≤ q := by
    constructor
    · intro h
      have hbs : b = s := by linarith
      exact hbs ▸ (show b ≤ q from min_le_right _ _)
    · intro h
      rw [show b = s from min_eq_left h]
  simp only [he] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  change widthScale n (1 - 2*b) * dotProduct (T n) (T n) =
    Training.gram (fun i => T n i / widthScale n b) (fun i => T n i / widthScale n b)
  have hs : widthScale n (1 - 2*b) * (widthScale n b * widthScale n b) = (n : ℝ)⁻¹ := by
    rw [← widthScale_add hn, ← widthScale_add hn, show 1 - 2*b + (b + b) = 1 by ring]
    exact Real.rpow_neg_one _
  change widthScale n (1 - 2*b) * (∑ i, T n i * T n i) =
    (∑ i, (T n i / widthScale n b) * (T n i / widthScale n b)) / (n : ℝ)
  rw [div_eq_mul_inv _ (n : ℝ), ← hs, Finset.sum_mul, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  field_simp [(positive_widthScale hn b).ne'] <;> ring

/-- Backpropagation through a fixed body is linear in its readout seed. -/
private theorem probe_back_smul {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d)
    (r : Fin n → ℝ) (c : ℝ) (l : Layer k) :
    ({w with readout := fun i => c * r i}).back φ ξ l =
      fun i => c * ({w with readout := r}).back φ ξ l i := by
  induction l using Fin.reverseInduction
  · funext i
    simp only [Weights.back, Fin.reverseInduction_last, mul_assoc]
    rfl
  · rename_i j ih
    funext i
    have hrec (v : Weights k d n) : v.back φ ξ j.castSucc i =
        Ops.linearT 1 (v.hidden j) (v.back φ ξ j.succ) i * deriv φ (v.h φ ξ j.castSucc i) := by
      unfold Weights.back
      rw [Fin.reverseInduction_castSucc]
    rw [hrec, hrec, ih, Ops.linearT_smul, mul_assoc]
    rfl

/-- Normalize the old readout separately so that its vanishing lag coefficient can be frozen. -/
private def probeSeedWeights (N : Network k d) (q r : ℝ) {n : ℕ} (z : Draw k d n) : Weights k d n :=
  {initWeights N.param z with readout := fun i => widthScale n q * r * Training.ve z.1 i}

/-- The old terminal feature is the readout seed for the gradient of the frozen overlap. -/
private def frozenFeatureGram (N : Network k d) (ξ : Input d) (l : Layer k) : Statistic k d := fun _ z =>
  let w := initWeights N.param z
  let v := ({w with readout := w.x N.act ξ (Fin.last k)}).back N.act ξ l
  Training.gram v v

/-- With zero initial readout the first update changes only the readout itself. -/
private theorem probe_zero_seed_gram (N : Network k d) (ξ : Input d) (a q : ℝ)
    (l : Layer k) {n : ℕ} (hn : 0 < n) (z : Draw k d n) :
    let w := (probeSeedWeights N q 0 z).step N.act N.param (probe ξ a) 0
    q = N.param.stepCost (Fin.last _) →
    Training.gram (fun i => w.back N.act ξ l i / widthScale n q)
      (fun i => w.back N.act ξ l i / widthScale n q) = a^2 * frozenFeatureGram N ξ l n z := by
  intro w hq
  let W := initWeights N.param z
  let x := W.x N.act ξ (Fin.last k)
  let B := ({W with readout := x}).back N.act ξ l
  let Z := probeSeedWeights N q 0 z
  have hz : Z = {W with readout := fun i => 0 * x i} := by simp [Z, W, probeSeedWeights]
  have hzB (j : Layer k) (i : Fin n) : Z.back N.act ξ j i = 0 := by
    rw [hz, probe_back_smul]
    exact zero_mul _
  have hzX : Z.x N.act ξ (Fin.last k) = x := rfl
  have hw : w = {W with readout := fun i => (-a * widthScale n q) * x i} := by
    change Z.step N.act N.param (probe ξ a) 0 = _
    simp only [Weights.step, probe, deriv_id, mul_one, hzB, mul_zero, zero_mul, sub_zero, hzX, ← hq]
    congr 1
    funext i
    change widthScale n q * 0 * Training.ve z.1 i - a * widthScale n q * x i = _
    ring
  have hb : (fun i => w.back N.act ξ l i / widthScale n q) = fun i => -a * B i := by
    funext i
    rw [hw, probe_back_smul]
    change (-a * widthScale n q * B i) / widthScale n q = _
    field_simp [(positive_widthScale hn q).ne'] <;> ring
  rw [hb]
  change Training.gram (fun i => -a * B i) (fun i => -a * B i) = a^2 * Training.gram B B
  simp only [Training.gram, ← mul_div_assoc, Finset.mul_sum]
  apply congrArg (fun t : ℝ => t / n)
  exact Finset.sum_congr rfl fun i _ => by ring

/-- The lag step-one Gram has the same limit after setting the old seed to zero. -/
private theorem lag_probe_gram (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hle : N.param.stepCost (Fin.last _) < N.param.initCost (Fin.last _)) (ξ : Input d) (l : Layer k) :
    ∃ V, AtLimit (frozenFeatureGram N ξ l) V ∧ ∀ a, AtLimit
      (fun n z => Training.gram (probeBack N ξ a 1 l n z) (probeBack N ξ a 1 l n z)) (a^2 * V) := by
  let M : Network k d := ⟨N.param, fun _ => 0⟩
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let R (n : ℕ) := widthScale n (s - q)
  have hR : Tendsto R atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop (sub_pos.mpr hle)).comp tendsto_natCast_atTop_atTop
  have hm : min s q = q := min_eq_right hle.le
  let X (a : ℝ) (r : ℕ → ℝ) : Statistic k d := fun n z =>
    let w := (probeSeedWeights N q (r n) z).step N.act N.param (probe ξ a) 0
    let b := fun i => w.back N.act ξ l i / widthScale n q
    Training.gram b b
  have hX (a : ℝ) (r : ℕ → ℝ) (hr : Tendsto r atTop (𝓝 0)) : ∃ u, AtLimit (X a r) u := by
    have hinit := probe_init_encoding M N hp.1 ξ q hle.le
    have hw : ProbeEncoding M ξ q (fun n z => probeSeedWeights N q (r n) z) := by
      refine ⟨hinit.input, hinit.forward, hinit.transpose, ?_⟩
      apply encoded_congr M (encoded_mul M (encoded_schedule M r hr) (encoded_readout_column M))
      intro n hn z i
      change r n * Training.ve z.1 i = widthScale n q * r n * Training.ve z.1 i / widthScale n q
      field_simp [(positive_widthScale hn q).ne'] <;> ring
    have ht := probe_step_encoding M N hφ hp ξ (fun _ => a) (encoded_const M (-a)) 0
      (fun n z => probeSeedWeights N q (r n) z)
    change ProbeEncoding M ξ (min s q) _ → ProbeEncoding M ξ (min s q) _ at ht
    rw [hm] at ht
    have hb := (probe_sweeps (ht hw) hφ).2 l
    exact (probe_encoded_limit N.param (encode_row_gram M _ _ hb hb)).1
  obtain ⟨V, hV⟩ := hX 1 (fun _ => 0) tendsto_const_nhds
  have hV' : AtLimit (frozenFeatureGram N ξ l) V := by
    filter_upwards [hV] with z hz
    apply hz.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    simpa only [one_pow, one_mul] using probe_zero_seed_gram N ξ 1 q l hn (z n) rfl
  refine ⟨V, hV', ?_⟩
  intro a
  let mix (n : ℕ) := if n % 2 = 0 then R n else 0
  have hmix : Tendsto mix atTop (𝓝 0) := by
    apply Metric.tendsto_atTop.mpr
    intro ε hε
    obtain ⟨m, hm'⟩ := Metric.tendsto_atTop.mp hR ε hε
    refine ⟨m, fun n hn => ?_⟩
    dsimp only [mix]
    split
    · exact hm' n hn
    · simpa only [dist_self] using hε
  obtain ⟨L, hL⟩ := hX a R hR
  obtain ⟨U, hU⟩ := hX a mix hmix
  have hzero : AtLimit (X a (fun _ => 0)) (a^2 * V) := by
    filter_upwards [hV'] with z hz
    apply (hz.const_mul (a^2)).congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact (probe_zero_seed_gram N ξ a q l hn (z n) rfl).symm
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨z, h₁, h₂, h₃⟩ := (hL.and (hU.and hzero)).exists
  have hsub (j : ℕ) : Tendsto (fun i : ℕ => 2*i+j) atTop atTop :=
    (strictMono_nat_of_lt_succ (fun i => by omega) : StrictMono (fun i : ℕ => 2*i+j)).tendsto_atTop
  have he : L = U := by
    apply tendsto_nhds_unique_of_eventuallyEq (h₁.comp (hsub 0)) (h₂.comp (hsub 0))
    exact Eventually.of_forall fun i => by
      have hpar : (2*i+0) % 2 = 0 := by omega
      simp only [Function.comp_apply, X, mix, if_pos hpar]
  have ho : U = a^2 * V := by
    apply tendsto_nhds_unique_of_eventuallyEq (h₂.comp (hsub 1)) (h₃.comp (hsub 1))
    exact Eventually.of_forall fun i => by
      have hpar : (2*i+1) % 2 ≠ 0 := by omega
      simp only [Function.comp_apply, X, mix, if_neg hpar]
  rw [← ho, ← he]
  filter_upwards [hL] with z hz
  apply hz.congr'
  filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
  have hw : probeSeedWeights N q (R n) (z n) = initWeights N.param (z n) := by
    unfold probeSeedWeights R
    rw [← widthScale_factor hn s q]
    rfl
  change X a R n (z n) = Training.gram (probeBack N ξ a 1 l n (z n)) (probeBack N ξ a 1 l n (z n))
  have hb : probeBack N ξ a 1 l n (z n) =
      fun i => (state N (probe ξ a) 1 (z n)).back N.act ξ l i / widthScale n q := by
    funext i
    unfold probeBack
    rw [show min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _)) = q from hm]
  rw [hb]
  dsimp only [X, state, trajectory]
  rw [hw]
open private first_test_limit firstTest first_comp_pl from
  TensorEngine.Proofs.TP4Class.Analytic.FirstStep

/-- Testing only the first coordinate of the one-step law recovers any initial Gaussian gate moment. -/
private theorem probe_gate_gram (N : Network k d) (hφ : Smooth N.act) (hp : N.param.InitStable)
    (ξ : Input d) (l : Layer k) (hq : 0 < featureCov N.act l.val ξ ξ) (g : ℝ → ℝ)
    (hg : GenX.Plx (fun x : Fin 3 → ℝ => g (x 0))) (hgm : Measurable g) :
    AtLimit (fun _ z => let y := fun i => g ((initWeights N.param z).h N.act ξ l i)
      Training.gram y y) (gaussianPair (featureCov N.act l.val) g ξ ξ) := by
  let p := uniform (k+1) 0
  let M := model p d N.act
  obtain ⟨hu, hr⟩ := uniform_spec (L := k+1) (t := 0) (by constructor <;> norm_num)
  obtain ⟨hstep, hinit, _⟩ := uniform_readout_costs hu
  have hi : p.initCost (Fin.last _) ≤ p.stepCost (Fin.last _) := by
    rw [hstep, hinit, hr, sub_zero]
  let Q := featureCov N.act l.val ξ ξ
  let f (u : ℝ) := g (Real.sqrt Q * u) * g (Real.sqrt Q * u)
  have hm : Measurable f := (hgm.comp (measurable_const.mul measurable_id)).mul
    (hgm.comp (measurable_const.mul measurable_id))
  have hdiag : gaussianPair (featureCov N.act l.val) g ξ ξ = ∫ z : Fin 3 → ℝ, f (z 0) ∂stdPi 3 := by
    have hroot : Real.sqrt Q ^ 2 = Q := Real.sq_sqrt hq.le
    have hdiv : Q / Real.sqrt Q = Real.sqrt Q := (div_eq_iff (Real.sqrt_pos.mpr hq).ne').mpr
      (by rw [← pow_two, hroot])
    change (∫ z : Fin 2 → ℝ, g (Real.sqrt Q * z 0) *
      g (Q / Real.sqrt Q * z 0 + Real.sqrt (Q - (Q / Real.sqrt Q)^2) * z 1) ∂stdPi 2) = _
    simp only [hdiv, hroot, sub_self, Real.sqrt_zero, zero_mul, add_zero]
    exact (integral_stdPi_coord (0 : Fin 2) hm).trans (integral_stdPi_coord (0 : Fin 3) hm).symm
  let F := fun u : Fin 3 → ℝ => g (u 0) * g (u 0)
  have h := first_test_limit M hφ hu.1 hr hi ξ 0 l F (hg.mul hg)
  have hsame (n : ℕ) (z : Draw k d n) :
      (initWeights p z).h N.act ξ l = (initWeights N.param z).h N.act ξ l := by
    have hcost (i : Layer k) : p.initCost i.castSucc = N.param.initCost i.castSucc :=
      (hu.1.1.1 i).trans (hp.1 i).symm
    have hinput := hcost (0 : Layer k)
    change p.initCost 0 = N.param.initCost 0 at hinput
    simp only [Weights.h, initWeights, hinput, hcost]
  rw [hdiag]
  filter_upwards [h] with z hz
  change Tendsto (fun n => firstTest M ξ 0 l F n (z n)) atTop
    (𝓝 (∫ u : Fin 3 → ℝ, f (u 0) ∂stdPi 3)) at hz
  refine hz.congr fun n => ?_
  simp only [firstTest, F, Matrix.cons_val_zero, Training.gram, M, model, hsame]

/-- At the terminal layer the frozen-overlap adjoint is exactly the feature times its gate. -/
private theorem frozen_terminal_gram (N : Network k d) (hφ : Smooth N.act) (hp : N.param.InitStable)
    (ξ : Input d) (hQ : 0 < featureCov N.act k ξ ξ) :
    AtLimit (frozenFeatureGram N ξ (Fin.last k)) (gaussianPair (featureCov N.act k)
      (fun x => N.act x * deriv N.act x) ξ ξ) := by
  have h₁ := first_comp_pl (m := 3) (g := N.act) hφ (by simp) (GenX.plx_coord (0 : Fin 3))
  have h₂ := first_comp_pl (m := 3) (g := deriv N.act) hφ (by simp) (GenX.plx_coord (0 : Fin 3))
  have h := probe_gate_gram N hφ hp ξ (Fin.last k) hQ _ (h₁.mul h₂)
    (hφ.1.continuous.measurable.mul (measurable_deriv N.act))
  filter_upwards [h] with z hz
  refine hz.congr fun n => ?_
  simp only [frozenFeatureGram, Weights.back, Fin.reverseInduction_last, Weights.x]
  rfl

open private initPreRow initProgram initProgram_pre rows_prefix from
  TensorEngine.Proofs.TP4Class.Analytic.Program

/-- Read a forward preactivation from a tape that has already reached its layer. -/
private def frozenPre (ξ : Input d) (j : ℕ) {t : ℕ} (u : Fin (d+1+t) → ℝ) : ℝ :=
  if h : j ≤ t then initPreRow ξ j (fun i => u (Fin.castLE (Nat.add_le_add_left h _) i)) else 0

/-- The mirrored tape stores the incoming adjoint before multiplication by the local gate. -/
private def frozenAdjoint (N : Network k d) (ξ : Input d) (j : ℕ) {t : ℕ} (u : Fin (d+1+t) → ℝ) : ℝ :=
  (if j = k then N.act (frozenPre ξ j u) else eg u (d+1+(2*k-1-j))) * deriv N.act (frozenPre ξ j u)

/-- Each reverse instruction uses the matching forward block for the first time in transpose orientation. -/
private def frozenTape (N : Network k d) (ξ : Input d) : Programs.NoRank.Initial.Program k (d+1) 0 where
  mat t := if h : t < k then some ⟨t, h⟩ else
    if h' : t < 2*k then some ⟨2*k-1-t, by omega⟩ else none
  tr t := decide (k ≤ t)
  σ _ := 1
  φ t _ u := if t < k then N.act (initPreRow ξ t u) else frozenAdjoint N ξ (2*k-t) u
  ψ _ _ _ := 0

/-- Selecting old columns or padding with zero preserves the row's pseudo-Lipschitz bound. -/
private theorem frozen_pre_pl (ξ : Input d) (j : ℕ) (t : ℕ) {m : ℕ}
    (row : (Fin m → ℝ) → Fin (d+1+t) → ℝ) (hr : ∀ i, GenX.Plx (fun x => row x i)) :
    GenX.Plx (fun x => frozenPre ξ j (row x)) := by
  by_cases h : j ≤ t
  · simp only [frozenPre, dif_pos h]
    cases j with
    | zero =>
      change GenX.Plx (fun x => (∑ i : Fin d, row x (Fin.castLE _ i.castSucc) * ξ i) * (1 / Real.sqrt d))
      exact (GenX.plx_sum (fun i : Fin d => fun x =>
        row x (Fin.castLE (Nat.add_le_add_left h (d+1)) i.castSucc) * ξ i)
        (fun i => (hr _).mul (GenX.plx_const (ξ i)))).mul (GenX.plx_const _)
    | succ j => exact hr _
  · simpa only [frozenPre, dif_neg h] using (GenX.plx_const (m := m) 0)

/-- The seed and the gate are evaluated on the same preactivation at the top. -/
private theorem frozen_adjoint_pl (N : Network k d) (hφ : Smooth N.act) (ξ : Input d)
    (j t : ℕ) {m : ℕ} (row : (Fin m → ℝ) → Fin (d+1+t) → ℝ) (hr : ∀ i, GenX.Plx (fun x => row x i)) :
    GenX.Plx (fun x => frozenAdjoint N ξ j (row x)) := by
  have h := frozen_pre_pl ξ j t row hr
  have hg := first_comp_pl (g := deriv N.act) hφ (by simp) h
  unfold frozenAdjoint
  by_cases hj : j = k
  · simp only [if_pos hj]
    exact (first_comp_pl (g := N.act) hφ (by simp) h).mul hg
  · simp only [if_neg hj]
    by_cases hi : d+1+(2*k-1-j) < d+1+t
    · simpa only [eg, dif_pos hi] using (hr ⟨d+1+(2*k-1-j), hi⟩).mul hg
    · simpa only [eg, dif_neg hi] using (GenX.plx_const 0).mul hg

open Programs.NoRank.Initial in
/-- Row regularity of the frozen program is independent of the scalar context. -/
private theorem frozen_input_pl (N : Network k d) (hφ : Smooth N.act) (ξ : Input d) (t : ℕ) {m : ℕ}
    (a : (Fin m → ℝ) → Fin (0+t) → ℝ) (u : (Fin m → ℝ) → Fin (d+1+t) → ℝ)
    (hu : ∀ i, GenX.Plx (fun z => u z i)) :
    GenX.Plx (fun z => (frozenTape N ξ).input t (a z) (u z)) := by
  by_cases ht : t < k
  · simpa only [Program.input, frozenTape, dif_pos ht, if_pos ht, frozenPre, dif_pos le_rfl,
      Fin.castLE_refl] using first_comp_pl (g := N.act) hφ (by simp) (frozen_pre_pl ξ t t u hu)
  · by_cases ht' : t < 2*k
    · simp only [Program.input, frozenTape, dif_neg ht, dif_pos ht', if_neg ht]
      exact frozen_adjoint_pl N hφ ξ (2*k-t) t u hu
    · simp only [Program.input, frozenTape, dif_neg ht, dif_neg ht']
      exact GenX.plx_const 0

open Programs.NoRank.Initial in
/-- Forward columns of the frozen tape agree with the initialization program at every width. -/
private theorem frozen_tape_pre (N : Network k d) (hp : N.param.InitStable) (ξ : Input d)
    {n : ℕ} (z : Draw k d n) (l : Layer k) {t : ℕ} (ht : l.val ≤ t) (i : Fin n) :
    frozenPre ξ l.val (Fin.append (z.1 i) ((frozenTape N ξ).rows t Fin.elim0 z i)) =
      (initWeights N.param z).h N.act ξ l i := by
  let P := frozenTape N ξ
  let Q := initProgram N ξ
  have hprefix (b : ℕ) (hb : b ≤ k) : P.rows b Fin.elim0 z = Q.rows b Fin.elim0 z := by
    induction b with
    | zero => rfl
    | succ b ih =>
      have hlt : b < k := by omega
      have hh := ih (Nat.le_of_succ_le hb)
      funext i
      change Fin.snoc (α := fun _ => ℝ) (P.rows b Fin.elim0 z i) _ = Fin.snoc (Q.rows b Fin.elim0 z i) _
      rw [hh]
      apply congrArg (Fin.snoc (α := fun _ => ℝ) (Q.rows b Fin.elim0 z i))
      rw [show IV.gvarsV P.matIndex P.tr P.σ (fixed P.input Fin.elim0) (fixed P.ψ Fin.elim0) n z.1 b
        (zeroExtend z.2) = IV.gvarsV Q.matIndex Q.tr Q.σ (fixed Q.input Fin.elim0) (fixed Q.ψ Fin.elim0) n z.1 b
        (zeroExtend z.2) from hh]
      simp [P, Q, frozenTape, initProgram, Program.matIndex, Program.input, hlt, hlt.not_ge,
        IV.inpV, fixed]
  rw [frozenPre, dif_pos ht, ← initProgram_pre N hp ξ z l i]
  apply congrArg (initPreRow ξ l.val)
  funext u
  induction u using Fin.addCases with
  | left a =>
    change Fin.append (z.1 i) (P.rows t Fin.elim0 z i) (Fin.castAdd t a) = _
    simp only [Fin.append_left]
  | right a =>
    change Fin.append (z.1 i) (P.rows t Fin.elim0 z i) (Fin.natAdd (d+1) (Fin.castLE ht a)) = _
    simp only [Fin.append_right, rows_prefix P Fin.elim0 z ht, hprefix l.val (Nat.le_of_lt_succ l.isLt)]
    rfl

open Programs.NoRank.Initial in
/-- Reading the reverse tape after its mirrored slot gives the executed frozen-feature adjoint. -/
private theorem frozen_tape_back (N : Network k d) (hp : N.param.InitStable) (ξ : Input d)
    {n : ℕ} (z : Draw k d n) (l : Layer k) :
    ∀ t, 2*k-l.val ≤ t → ∀ i : Fin n,
      frozenAdjoint N ξ l.val (Fin.append (z.1 i) ((frozenTape N ξ).rows t Fin.elim0 z i)) =
        (let w := initWeights N.param z; {w with readout := w.x N.act ξ (Fin.last k)}).back N.act ξ l i := by
  let P := frozenTape N ξ
  let w := initWeights N.param z
  let v := {w with readout := w.x N.act ξ (Fin.last k)}
  induction l using Fin.reverseInduction
  · intro t ht i
    have hk : k ≤ t := by
      change 2*k-k ≤ t at ht
      omega
    have hpre : frozenPre ξ k (Fin.append (z.1 i) ((frozenTape N ξ).rows t Fin.elim0 z i)) =
        (initWeights N.param z).h N.act ξ (Fin.last k) i := frozen_tape_pre N hp ξ z (Fin.last k) hk i
    simp only [frozenAdjoint, Fin.val_last, eq_self_iff_true, if_true, hpre,
      Weights.back, Fin.reverseInduction_last, Weights.x]
    rfl
  · rename_i j ih
    intro t ht i
    let b := 2*k-1-j.val
    have hj := j.isLt
    have hb : k ≤ b := by dsimp [b]; omega
    have hb' : b < 2*k := by dsimp [b]; omega
    have hsucc : 2*k-j.succ.val = b := by dsimp [b]; omega
    have hmir : 2*k-1-b = j.val := by dsimp [b]; omega
    have hbj : 2*k-b = j.succ.val := by dsimp [b]; omega
    have hbt : b+1 ≤ t := by change 2*k-j.val ≤ t at ht; dsimp [b]; omega
    have hmat : P.mat b = some j := by
      simp only [P, frozenTape, dif_neg hb.not_gt, dif_pos hb']
      exact congrArg some (Fin.ext hmir)
    have hblk : blk (zeroExtend z.2) (P.matIndex b) = blk z.2 j := by
      funext i a
      simp only [Program.matIndex, hmat, blk, zeroExtend, Fin.snoc_castSucc]
    have hx : IV.inpV P.σ (fixed P.input Fin.elim0) (fixed P.ψ Fin.elim0) z.1
        (P.rows b Fin.elim0 z) = v.back N.act ξ j.succ := by
      funext a
      simp only [IV.inpV, fixed, Program.input, hmat]
      change 1 * (if b < k then _ else frozenAdjoint N ξ (2*k-b) _) = _
      rw [if_neg hb.not_gt, one_mul, hbj]
      exact ih b hsucc.le a
    have hidx : d+1+b < d+1+t := by omega
    have hrow : eg (Fin.append (z.1 i) (P.rows t Fin.elim0 z i)) (d+1+b) =
        Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (v.back N.act ξ j.succ) i := by
      rw [eg, dif_pos hidx]
      change Fin.append (z.1 i) (P.rows t Fin.elim0 z i) (Fin.natAdd (d+1) (Fin.castLE hbt (Fin.last b))) = _
      rw [Fin.append_right, rows_prefix P Fin.elim0 z hbt]
      change Fin.snoc (α := fun _ => ℝ) _ _ (Fin.last b) = _
      rw [Fin.snoc_last]
      have htr : P.tr b = true := by simp [P, frozenTape, hb]
      rw [htr, if_pos rfl, hblk, hx]
    have hscale : widthScale n (N.param.initCost j.succ.castSucc) = 1 / Real.sqrt n := by
      have hc : N.param.initCost j.succ.castSucc = 1/2 := by simpa [AbcParam.firstIndicator] using hp.1 j.succ
      rw [hc, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
      exact (one_div _).symm
    have hvw : Ops.linearT (1 / Real.sqrt n) (blk z.2 j) (v.back N.act ξ j.succ) i =
        Ops.linearT 1 (v.hidden j) (v.back N.act ξ j.succ) i := by
      change _ = Ops.linearT 1 ((initWeights N.param z).hidden j) _ i
      simp only [initWeights, hscale, Ops.linearT_apply, mul_one, Finset.sum_mul]
      exact Finset.sum_congr rfl fun a _ => by ring
    have hpre : frozenPre ξ j.val (Fin.append (z.1 i) ((frozenTape N ξ).rows t Fin.elim0 z i)) =
        (initWeights N.param z).h N.act ξ j.castSucc i :=
      frozen_tape_pre N hp ξ z j.castSucc (t := t) (by change j.val ≤ t; omega) i
    change (if j.val = k then _ else eg (Fin.append (z.1 i) (P.rows t Fin.elim0 z i)) (d+1+b)) *
      deriv N.act (frozenPre ξ j.val _) = v.back N.act ξ j.castSucc i
    rw [if_neg hj.ne, hrow, hvw, hpre]
    unfold Weights.back
    rw [Fin.reverseInduction_castSucc]
    rfl


open ProbabilityTheory in
/-- Integrating out one standard Gaussian preserves the squared mean and adds the squared gain. -/
private theorem probe_affine_square (g b c : ℝ) :
    (∫ z : ℝ, (g * (b + c*z))^2 ∂gaussianReal 0 1) = (g*b)^2 + g^2*c^2 := by
  let γ := gaussianReal 0 1
  have hi : Integrable (fun z : ℝ => z) γ := (memLp_id_gaussianReal (μ := 0) (v := 1) 1).integrable le_rfl
  have hs : Integrable (fun z : ℝ => z^2) γ := (memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable_sq
  let a := 2*g^2*b*c
  have he (z : ℝ) : (g*(b+c*z))^2 = ((g*b)^2 + a*z) + (g^2*c^2)*z^2 := by
    dsimp [a]
    ring
  simp_rw [he]
  have h1 : Integrable (fun z : ℝ => (g*b)^2 + a*z) γ := (integrable_const _).add (hi.const_mul a)
  have h2 : Integrable (fun z : ℝ => g^2*c^2*z^2) γ := hs.const_mul _
  rw [integral_add h1 h2, integral_add (integrable_const _) (hi.const_mul a), integral_const_mul,
    integral_const_mul]
  simp [γ, integral_id_gaussianReal, integral_sq_gaussianReal_zero]

/-- A new Gaussian coordinate in a gated row contributes its full conditional variance. -/
private theorem probe_gaussian_variance {m : ℕ} (g b : (Fin m → ℝ) → ℝ) (c : ℝ)
    (Y : (Fin (m+1) → ℝ) → ℝ) (hg : GenX.Plx g) (hb : GenX.Plx b) (hY : GenX.Plx Y)
    (he : ∀ u x, Y (Fin.snoc u x) = g u * (b u + c*x)) :
    (∫ u, g u ^ 2 ∂stdPi m) * c^2 ≤ ∫ u, Y u ^ 2 ∂stdPi (m+1) := by
  have sqInt {j : ℕ} {f : (Fin j → ℝ) → ℝ} (hf : GenX.Plx f) : Integrable (fun u => f u ^ 2) (stdPi j) := by
    obtain ⟨L, p, h⟩ := hf.pl
    simpa only [pow_two] using GenX.integrable_sq_of_pl h
  rw [integral_stdPi_insertNth (Fin.last m) (sqInt hY)]
  simp only [Fin.insertNth_last']
  simp_rw [he, probe_affine_square]
  rw [integral_add (sqInt (hg.mul hb)) ((sqInt hg).mul_const _), integral_mul_const]
  exact le_add_of_nonneg_left (integral_nonneg fun _ => sq_nonneg _)

/-- Substitute a finite family of row tests into one pseudo-Lipschitz test. -/
private theorem probe_comp_pl {m r : ℕ} {f : (Fin r → ℝ) → ℝ} (hf : GenX.Plx f)
    {u : (Fin m → ℝ) → Fin r → ℝ} (hu : ∀ i, GenX.Plx (fun x => u x i)) :
    GenX.Plx (fun x => f (u x)) := by
  obtain ⟨L, p, h⟩ := hf.pl
  exact LocPL.comp_pl h (F := fun i _ x => u x i) hu

open GenX in
/-- At a first use of an orientation the innovation pivot is the RMS of the entire input. -/
private theorem probe_fresh_variance {M m : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (t : ℕ) → (Fin t → ℝ) → (Fin t → ℝ) → ℝ) (hφ : JointPL φ)
    (hfirst : ∀ t < m, cls mat tr t ≠ cls mat tr m)
    (g x : (Fin m → ℝ) → ℝ) (hg : Plx g) (hx : Plx x)
    (hin : ∀ a u, σ m * φ m a u = x u) :
    let θ := thetaStarG mat tr σ φ ψ (m+1) (m+1)
    let Z := zG mat tr σ φ (m+1) θ
    (∫ u, g (Fin.init (Z u))^2 ∂stdPi (m+1)) *
        (∫ u, x (Fin.init (Z u))^2 ∂stdPi (m+1)) ≤
      ∫ u, (g (Fin.init (Z u)) * Z u (Fin.last m))^2 ∂stdPi (m+1) := by
  intro θ Z
  let θ₀ := thetaStarG mat tr σ φ ψ (m+1) m
  let P := zG mat tr σ φ m θ₀
  let c := pg θ 0 m m
  let b := fun u => Z (Fin.snoc (α := fun _ => ℝ) u 0) (Fin.last m)
  have hrest : restP θ = θ₀ := restP_growP _ _
  have hpre (u : Fin (m+1) → ℝ) : Fin.init (Z u) = P (Fin.init u) := by
    simpa only [Z, P, hrest] using init_zGM mat tr σ φ θ u
  have hcoord (n : ℕ) (p : GenX.ParG n) (i : Fin n) : Plx (fun u => zG mat tr σ φ n p u i) := by
    obtain ⟨L, q, h⟩ := (locPL_stGM mat tr σ φ hφ n p i 0).pl_at
    exact LocPL.of_pl h
  have hb : Plx b := by
    apply probe_comp_pl (u := fun v : Fin m → ℝ => Fin.snoc v (0 : ℝ)) (hcoord _ θ (Fin.last m))
    intro i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simpa only [Fin.snoc_last] using (plx_const 0 : Plx (fun _ : Fin m → ℝ => 0))
    · simpa only [Fin.snoc_castSucc] using plx_coord j
  have he (u : Fin m → ℝ) (v : ℝ) : Z (Fin.snoc u v) (Fin.last m) = b u + c*v := by
    have hc (i : Fin m) := hfirst i.val i.isLt
    simp only [Z, b, c, GenX.zG, GenX.stG, Fin.snoc_last, Matrix.cons_val_zero, Fin.init_snoc,
      GenX.newG, hc, if_false, Finset.sum_const_zero, zero_add, GenX.aRow, GenX.eg_last, Fin.snoc_last]
    ring
  have project (F : (Fin m → ℝ) → ℝ) (hF : Plx F) :
      (∫ u, F (Fin.init (Z u))^2 ∂stdPi (m+1)) = ∫ u, F (P u)^2 ∂stdPi m := by
    have hp := probe_comp_pl hF (fun i => hcoord m θ₀ i)
    obtain ⟨L, p, hp⟩ := hp.pl
    have hm := hp.continuous.pow 2
    simp_rw [hpre]
    exact (integral_map (measurable_init m).aemeasurable hm.measurable.aestronglyMeasurable).symm.trans
      (congrArg (fun μ => ∫ u, F (P u)^2 ∂μ) (stdPi_map_init m))
  have hc : c^2 = ∫ u, x (P u)^2 ∂stdPi m := by
    have hgram : gramG mat tr σ φ m θ₀ m m = ∫ u, x (P u)^2 ∂stdPi m := by
      apply integral_congr_ae (ae_of_all _ fun u => ?_)
      simp only [inpM, dif_pos le_rfl, Fin.castLE_refl, hin, pow_two, P]
    change pg θ 0 m m ^ 2 = _
    rw [pivotStar_first mat tr σ φ ψ (Nat.lt_succ_self m) hfirst, hgram,
      Real.sq_sqrt (integral_nonneg fun _ => sq_nonneg _)]
  rw [project g hg, project x hx, ← hc]
  apply probe_gaussian_variance (fun u => g (P u)) b c (fun u => g (Fin.init (Z u)) * Z u (Fin.last m))
    (probe_comp_pl hg (fun i => hcoord m θ₀ i)) hb
    ((probe_comp_pl hg (fun j => hcoord (m+1) θ j.castSucc)).mul (hcoord (m+1) θ (Fin.last m)))
  intro u a
  rw [hpre, Fin.init_snoc, he]


open Programs.NoRank.Initial in
/-- With identity covariance the initial-vector decoder simply keeps each raw Gaussian column. -/
private theorem probe_enc_row {D t : ℕ} (u : Fin (D+t) → ℝ) :
    IV.encRow (0 : Fin D → ℝ) 1 u t = u := by
  classical
  funext i
  by_cases hi : i.val < D
  · simp only [IV.encRow, hi, Matrix.one_apply, ite_mul, eg, i.isLt, dite_true, one_mul, zero_mul,
      Pi.zero_apply, zero_add]
    rw [Fintype.sum_eq_single (⟨i.val, hi⟩ : Fin D)]
    · simp [Fin.ext_iff]
    · intro l hl
      simp [Ne.symm hl]
  · simp [IV.encRow, hi, eg, i.isLt]

open Programs.NoRank.Initial in
/-- Appending one matrix answer keeps every old column, including the Gaussian input columns. -/
private theorem probe_row_init {D r : ℕ} (P : Program k D r) {n b : ℕ}
    (c : Fin r → ℝ) (z : Programs.NoRank.Initial.Draw k D n) (i : Fin n) :
    Fin.init (n := D + b) (Fin.append (z.1 i) (P.rows (b+1) c z i) : Fin (D + (b+1)) → ℝ) =
      Fin.append (z.1 i) (P.rows b c z i) := by
  funext a
  induction a using Fin.addCases with
  | left a =>
    change Fin.append _ _ (Fin.castAdd (b+1) a) = Fin.append _ _ (Fin.castAdd b a)
    simp only [Fin.append_left]
  | right a =>
    change Fin.append _ _ (Fin.natAdd D a.castSucc) = Fin.append _ _ (Fin.natAdd D a)
    simp only [Fin.append_right, Program.rows, IV.gvarsV, Fin.snoc_castSucc]

open scoped MatrixOrder in
open GenX Programs.NoRank.Initial in
/-- The first transposed use adds a fresh scalar Gaussian after the forward gate has been read. -/
private theorem frozen_reverse_gram_le (N : Network k d) (hφ : Smooth N.act) (hp : N.param.InitStable)
    (ξ : Input d) (V : Layer k → ℝ) (hV : ∀ l, AtLimit (frozenFeatureGram N ξ l) (V l)) (j : Fin k)
    (hq : 0 < featureCov N.act j.val ξ ξ) :
    gaussianPair (featureCov N.act j.val) (deriv N.act) ξ ξ * V j.succ ≤ V j.castSucc := by
  classical
  let D := d+1
  let b := 2*k-1-j.val
  let m := D+b
  let P := frozenTape N ξ
  let c : Fin 0 → ℝ := Fin.elim0
  let W := IV.encMat P.matIndex D
  let T := IV.encTr P.tr D
  let S := IV.encSig P.σ D
  let F := IV.encPhi (0 : Fin D → ℝ) 1 (fixed P.input c)
  let J := IV.encPsi (0 : Fin D → ℝ) 1 (fixed P.ψ c)
  let θ := thetaStarG W T S F J (m+1) (m+1)
  let Z := zG W T S F (m+1) θ
  let g (u : Fin m → ℝ) := deriv N.act (frozenPre ξ j.val u)
  let x (u : Fin m → ℝ) := frozenAdjoint N ξ j.succ.val u
  have hj := j.isLt
  have hb : k ≤ b := by dsimp [b]; omega
  have hb' : b < 2*k := by dsimp [b]; omega
  have hmir : 2*k-1-b = j.val := by dsimp [b]; omega
  have hnext : 2*k-b = j.succ.val := by dsimp [b]; omega
  have hadj : 2*k-j.succ.val = b := by dsimp [b]; omega
  have hmat : P.mat b = some j := by
    simp only [P, frozenTape, dif_neg hb.not_gt, dif_pos hb']
    exact congrArg some (Fin.ext hmir)
  have hg : Plx g := first_comp_pl (g := deriv N.act) hφ (by simp)
    (frozen_pre_pl ξ j.val b id (fun i => plx_coord i))
  have hx : Plx x := frozen_adjoint_pl N hφ ξ j.succ.val b id (fun i => plx_coord i)
  have hP (t : ℕ) : Joint (P.input t) :=
    (frozen_input_pl N hφ ξ t (fun z i => z (i.castAdd (D+t)))
      (fun z i => z (Fin.natAdd (0+t) i)) (fun i => plx_coord _)).pl
  have hfixed : IV.JointPLV (fixed P.input c) := fun t =>
    (frozen_input_pl N hφ ξ t (fun z => Fin.append c (fun i : Fin t => z (i.castAdd (D+t))))
      (fun z i => z (Fin.natAdd t i)) (fun i => plx_coord _)).pl
  have hF : JointPL F := IV.jointPL_encPhi _ _ hfixed
  have hin (a u) : S m * F m a u = x u := by
    have hd : D ≤ m := by dsimp [m]; omega
    simp only [S, F, m, IV.encSig, IV.encPhi_add, if_neg hd.not_gt,
      Nat.add_sub_cancel_left, probe_enc_row, fixed, Program.input, hmat]
    change 1 * (if b < k then _ else frozenAdjoint N ξ (2*k-b) u) = _
    rw [if_neg hb.not_gt, one_mul, hnext]
  have fresh (s : ℕ) (hs : s < m) : cls W T s ≠ cls W T m := by
    by_cases hd : s < D
    · exact IV.cls_fresh_ne P.matIndex P.tr hd (by dsimp [m]; omega)
    · obtain ⟨i, rfl⟩ : ∃ i, s = D+i := ⟨s-D, by omega⟩
      have hi : i < b := by dsimp [m] at hs; omega
      intro heq
      obtain ⟨hw, ht⟩ := (Programs.cls_eq_iff W T).mp heq
      have hD (a : ℕ) : ¬ D+a < D := by omega
      by_cases hforward : i < k
      · simp [T, IV.encTr, m, hD, Nat.add_sub_cancel_left, P, frozenTape, hforward.not_ge, hb] at ht
      · have hi' : i < 2*k := hi.trans hb'
        have label (a : ℕ) (ha : k ≤ a) (ha' : a < 2*k) : (W (D+a)).val = 2*k-1-a := by
          simp only [W, IV.encMat, dif_neg (hD a), Nat.add_sub_cancel_left, Fin.val_castAdd,
            Program.matIndex, P, frozenTape, dif_neg ha.not_gt, dif_pos ha', Fin.val_castSucc]
        have hv := congrArg Fin.val hw
        change (W (D+i)).val = (W (D+b)).val at hv
        rw [label i (le_of_not_gt hforward) hi', label b hb hb'] at hv
        omega
  have hineq := probe_fresh_variance W T S F J hF fresh g x hg hx hin
  let μ := widthLaw k d
  letI : IsProbabilityMeasure μ := by
    unfold μ widthLaw
    infer_instance
  let row {n : ℕ} (z : Draw k d n) (i : Fin n) := Fin.append (z.1 i) (P.rows (b+1) c z i)
  have identify (f : (Fin (m+1) → ℝ) → ℝ) (hf : Plx f) (Y : Statistic k d) (L : ℝ)
      (hY : AtLimit Y L) (hfin : ∀ n (z : Draw k d n), (∑ i, f (row z i)) / n = Y n z) :
      (∫ u, f (Z u) ∂stdPi (m+1)) = L := by
    let o : Readout 0 D (b+1) := .test (fun _ u => f u)
    have ho : o.Regular := (probe_comp_pl hf (fun i => plx_coord (Fin.natAdd (0+(b+1+1)) i))).pl
    have h := master_initial_ae P 0 1 (fun j _ => hP j) (fun j _ => Or.inl (GenX.plx_const 0).pl)
      μ (fun n z => z n) (widthLaw_gaussianDraws k d) (fun _ _ => c) c
      (ae_of_all _ fun _ => tendsto_const_nhds) o ho
    obtain ⟨z, hz, hy⟩ := (h.and hY).exists
    have heq : P.limit 0 1 o c = L :=
      tendsto_nhds_unique_of_eventuallyEq hz hy (Eventually.of_forall fun n => hfin n (z n))
    simp only [Program.limit, Program.limitRow, IV.zV, o, CFC.sqrt_one, probe_enc_row] at heq
    exact heq
  let G (u : Fin (m+1) → ℝ) := g (Fin.init u)
  let X (u : Fin (m+1) → ℝ) := x (Fin.init u)
  let Y (u : Fin (m+1) → ℝ) := G u * u (Fin.last m)
  have hg' : Plx G := probe_comp_pl hg (fun i => plx_coord i.castSucc)
  have hx' : Plx X := probe_comp_pl hx (fun i => plx_coord i.castSucc)
  have hy' : Plx Y := hg'.mul (plx_coord _)
  have sqPL {a : ℕ} {f : (Fin a → ℝ) → ℝ} (hf : Plx f) : Plx (fun u => f u^2) := by
    simpa only [pow_two] using hf.mul hf
  have hgate := probe_gate_gram N hφ hp ξ j.castSucc hq (deriv N.act)
    (first_comp_pl (g := deriv N.act) hφ (by simp) (plx_coord (0 : Fin 3))) (measurable_deriv _)
  have egate := identify (fun u => G u ^ 2) (sqPL hg') _ _ hgate (by
    intro n z
    apply congrArg (fun a : ℝ => a / n)
    apply Finset.sum_congr rfl
    intro i _
    rw [pow_two]
    change g (Fin.init (row z i)) * g (Fin.init (row z i)) = _
    have hpre0 : frozenPre ξ j.val (Fin.append (z.1 i) (P.rows b c z i)) =
        (initWeights N.param z).h N.act ξ j.castSucc i :=
      frozen_tape_pre N hp ξ z j.castSucc (t := b) (by change j.val ≤ b; omega) i
    simp only [row, probe_row_init, g, hpre0])
  have ex := identify (fun u => X u ^ 2) (sqPL hx') _ _ (hV j.succ) (by
    intro n z
    apply congrArg (fun a : ℝ => a / n)
    apply Finset.sum_congr rfl
    intro i _
    have hx := frozen_tape_back N hp ξ z j.succ b hadj.le i
    simp only [X, x, row, probe_row_init, pow_two]
    exact congrArg₂ (· * ·) hx hx)
  have ey := identify (fun u => Y u ^ 2) (sqPL hy') _ _ (hV j.castSucc) (by
    intro n z
    apply congrArg (fun a : ℝ => a / n)
    apply Finset.sum_congr rfl
    intro i _
    have ht : 2*k-j.castSucc.val ≤ b+1 := by dsimp [b]; omega
    have gateEq : g (Fin.init (row z i)) = deriv N.act (frozenPre ξ j.val (row z i)) := by
      have hpre0 : frozenPre ξ j.val (Fin.append (z.1 i) (P.rows b c z i)) =
          (initWeights N.param z).h N.act ξ j.castSucc i :=
        frozen_tape_pre N hp ξ z j.castSucc (t := b) (by change j.val ≤ b; omega) i
      have hpre1 : frozenPre ξ j.val (Fin.append (z.1 i) (P.rows (b+1) c z i)) =
          (initWeights N.param z).h N.act ξ j.castSucc i :=
        frozen_tape_pre N hp ξ z j.castSucc (t := b+1) (by change j.val ≤ b+1; omega) i
      simp only [g, row, probe_row_init, hpre0, hpre1]
    have hlast : eg (row z i) (D+b) = row z i (Fin.last m) := by
      simp only [eg]
      rw [dif_pos (by simp only [D]; omega)]
      rfl
    have hback := frozen_tape_back N hp ξ z j.castSucc (b+1) ht i
    change (if j.val = k then _ else eg (row z i) (D+b)) * deriv N.act (frozenPre ξ j.val (row z i)) = _ at hback
    rw [if_neg hj.ne, hlast, ← gateEq, mul_comm] at hback
    simp only [Y, G, pow_two, hback])
  change (∫ u, G (Z u)^2 ∂stdPi (m+1)) * (∫ u, X (Z u)^2 ∂stdPi (m+1)) ≤
    ∫ u, Y (Z u)^2 ∂stdPi (m+1) at hineq
  rwa [egate, ex, ey] at hineq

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
  dsimp only
  obtain ⟨I, hlast, hnext, hinit⟩ := probe_initial_grams N hφ hp.1 ξ
  by_cases hi : N.param.initCost (Fin.last _) ≤ N.param.stepCost (Fin.last _)
  · refine ⟨I, ?_, fun j => (hnext j).ge, fun l a => ⟨hinit l a, fun h => (h hi).elim⟩⟩
    simpa only [if_pos hi, Fin.val_last] using hlast
  · choose V hV hlag using lag_probe_gram N hφ hp (lt_of_not_ge hi) ξ
    refine ⟨V, ?_, ?_, ?_⟩
    · letI : IsProbabilityMeasure (widthLaw k d) := by
        unfold widthLaw
        infer_instance
      obtain ⟨z, hz, hz'⟩ := ((hV (Fin.last k)).and (frozen_terminal_gram N hφ hp.1 ξ (hQ k))).exists
      simpa only [if_neg hi] using tendsto_nhds_unique hz hz'
    · intro j
      exact frozen_reverse_gram_le N hφ hp.1 ξ V hV j (hQ j.val)
    · intro l a
      simpa only [if_neg hi] using And.intro (hinit l a) (fun _ : ¬ N.param.initCost (Fin.last _) ≤
        N.param.stepCost (Fin.last _) => hlag l a)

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
