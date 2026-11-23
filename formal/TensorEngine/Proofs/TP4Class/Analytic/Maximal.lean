import TensorEngine.Proofs.TP4Class.Analytic.Stability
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

/-- A critical local action has a nonzero training witness [TP4:983–1007, MP:1173–1174]. -/
theorem critical_action_lower (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (a : Action k) (ha : Action.rate p a = 0) :
    ∀ᶠ φ in paperActivations, ∃ u : Routine d, ∃ t ξ, 0 < t ∧ Lower (Action.stat (model p d φ) u t ξ a) := by
  sorry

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
