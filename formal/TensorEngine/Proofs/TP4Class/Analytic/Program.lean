import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.TP4Class.Analytic.Observables
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs Programs.NoRank.Initial
open scoped Topology

variable {k d : ℕ}

inductive Register (d : ℕ) where
  | scale (exponent : ℝ) (nonnegative : 0 ≤ exponent)
  | initial (ξ : Input d)

def Register.value (N : Network k d) : Register d → Statistic k d
  | .scale e _ => fun n _ => widthScale n e
  | .initial ξ => initialLogit N ξ

/-- An exact NETSOR⊤⁺ readout, with only width powers and untrained logits as external scalars. -/
def Represented (N : Network k d) (s : Statistic k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (o : Readout m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ o.Regular ∧
    ∀ n, 0 < n → ∀ z, s n z = P.eval o (fun i => (a i).value N n z) z

def prefixRate (p : AbcParam (k + 1)) (l : Layer k) : ℝ :=
  (Finset.univ.filter (· ≤ l)).inf' ⟨l, by simp⟩ p.layerR

def normalized (s : Statistic k d) (e : ℝ) : Statistic k d :=
  fun n z => s n z / widthScale n e

abbrev Rows (k d : ℕ) := (n : ℕ) → Draw k d n → Fin n → ℝ

def EncodedRows (N : Network k d) (v : Rows k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (f : Test m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ Joint f ∧
    ∀ n, 0 < n → ∀ z i, let c := fun j => (a j).value N n z
      v n z i = f (Fin.append c (fun j : Fin (K+1) => P.momentAt K c z j.val))
        (Fin.append (z.1 i) (P.rows K c z i))

variable (N : Network k d)

/-- Concatenate two finite programs with shared matrices and take a product Moment [TP4:1424–1440]. -/
theorem encode_row_gram (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w) :
    Represented N (fun _ z => Programs.Training.gram (v _ z) (w _ z)) := by
  sorry

structure ForwardEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop where
  feature : ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun _ z i => (state N u t z).x N.act ξ l i)
  changeRow : ∀ (kind : Feature) (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i =>
    change N kind u t l ξ z i / widthScale n (prefixRate N.param l))
  readout : EncodedRows N (fun n z i => ((state N u t z).readout i - (initWeights N.param z).readout i) /
    widthScale n (N.param.stepCost (Fin.last _)))

def BackEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop :=
  ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i => (state N u t z).back N.act ξ l i /
    widthScale n (min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))))

/-- The input rows and fresh forward matrices start the time induction [MP:305–309]. -/
theorem encode_initial_forward (hφ : Smooth N.act) (hp : N.param.InitStable) (u : Routine d) :
    ForwardEncoding N u 0 := by
  sorry

/-- Expand all past outer products against the new forward inputs [MP:415–469, 493–509]. -/
theorem encode_next_forward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (past : ∀ j, j ≤ t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    ForwardEncoding N u (t + 1) := by
  sorry

/-- Transposed propagation uses the current forward rows and only earlier SGD updates [MP:469–495]. -/
theorem encode_backward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (now : ForwardEncoding N u t) (past : ∀ j, j < t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    BackEncoding N u t := by
  sorry

theorem encode_stage (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ) :
    ForwardEncoding N u t ∧ BackEncoding N u t := by
  induction t using Nat.strong_induction_on with
  | _ t past =>
    have now : ForwardEncoding N u t := by
      cases t with
      | zero => exact encode_initial_forward N hφ hp.1 u
      | succ t => exact encode_next_forward N hφ hp u t (fun j hj => past j (Nat.lt_succ_of_le hj))
    exact ⟨now, encode_backward N hφ hp u t now past⟩

/-- thm:initstable [MP:251–282], retaining the expectation in eq:initstable. -/
theorem initial_iff [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) :
    InitialStable N ↔ N.param.InitStable := by
  sorry

/-- The untrained logit is a vanishing initial scalar on the open readout face [MP:382–384]. -/
theorem initial_zero (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) : AtLimit (initialLogit N ξ) 0 := by
  sorry

/-- Apply master_initial_ae to the actual Gaussian draw [TP4:1536–1549, MP:510–517]. -/
theorem represented_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (s : Statistic k d) (he : Represented N s) :
    ∃ a, AtLimit s a := by
  sorry

/-- Squared normalized lifetime (pre)feature displacement, eq:Zzt [MP:415–509, 612–618]. -/
theorem encode_hidden_change (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (kind : Feature) (l : Layer k) (ξ : Input d) :
    Represented N (normalized (fun _ z => (Soundness.rms (change N kind u t l ξ z)) ^ 2)
      (2 * prefixRate N.param l)) := by
  sorry

/-- The two empirical readouts in eq:delflimit after their separate width scalings [MP:498–509, 593–604]. -/
theorem encode_readout_terms (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (ξ : Input d) :
    Represented N (normalized (fun _ z =>
      readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ) (N.param.stepCost (Fin.last _) - 1)) ∧
    Represented N (normalized (fun _ z =>
      readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ)
      (N.param.initCost (Fin.last _) + N.param.r - 1)) := by
  sorry

theorem executed_bounds (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hs : 1/2 < N.param.initCost (Fin.last _))
    (u : Routine d) (t : ℕ) (ξ : Input d) :
    (∀ kind l, StarUpper N (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
      StarUpper N (logits N u t ξ) := by
  sorry

/-- TP4 Thm 3.3 sufficiency on independent widths, prop:pseudostable=>stable [MP:606–611]. -/
theorem stable_of_conditions [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) : Stable N :=
  ⟨(initial_iff N hφ hne).2 hp.1, executed_bounds N hφ hp hs⟩

/-- The strict output facets kill both lifetime logit terms [MP:598–604]. -/
theorem trivial_of_strict_facets (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (ho : ¬ N.param.ReadoutTight) : Trivial N := by
  sorry

/-- A positive prefix rate freezes each (pre)feature and its Gram [MP:612–618, eq:Zzt]. -/
theorem fixes_of_prefix_pos (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (l : Layer k) (hl : 0 < prefixRate N.param l) :
    ∀ kind o, Fixes N kind o l := by
  sorry

/-- Restore a width factor that converges to zero or one. -/
private theorem atLimit_of_normalized {s : Statistic k d} {e a : ℝ} (he : 0 ≤ e)
    (h : AtLimit (normalized s e) a) : ∃ b, AtLimit s b := by
  obtain ⟨c, hc⟩ : ∃ c : ℝ, Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 c) := by
    by_cases hz : e = 0
    · refine ⟨1, ?_⟩
      simpa only [widthScale, hz, neg_zero, Real.rpow_zero] using
        (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
    · have he' : 0 < e := lt_of_le_of_ne he (Ne.symm hz)
      exact ⟨0, (tendsto_rpow_neg_atTop he').comp tendsto_natCast_atTop_atTop⟩
  refine ⟨a * c, ?_⟩
  unfold AtLimit at h ⊢
  filter_upwards [h] with z hz
  refine (hz.mul hc).congr' ?_
  filter_upwards [eventually_ne_atTop (0 : ℕ)] with n hn
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hScale : widthScale n e ≠ 0 := (Real.rpow_pos_of_pos hn' (-e)).ne'
  exact div_mul_cancel₀ (s n (z n)) hScale

/-- With vanishing initial logits every trained logit has a deterministic limit [MP:382–384, 593–597]. -/
theorem deterministic_logit (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (u : Routine d) (t : ℕ) (ξ : Input d) :
    ∃ a, AtLimit (logits N u t ξ) a := by
  let update : Statistic k d := fun _ z =>
    readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ
  let feature : Statistic k d := fun _ z =>
    readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ
  obtain ⟨hUpdate, hFeature⟩ := encode_readout_terms N hφ hp u t ξ
  obtain ⟨a, ha⟩ := represented_limit N hφ hp.1 hs _ hUpdate
  obtain ⟨b, hb⟩ := represented_limit N hφ hp.1 hs _ hFeature
  obtain ⟨a', ha'⟩ := atLimit_of_normalized (s := update) (sub_nonneg.mpr hp.2.2.1) ha
  obtain ⟨b', hb'⟩ := atLimit_of_normalized (s := feature) (sub_nonneg.mpr hp.2.2.2) hb
  have hInitial := initial_zero N hφ hp.1 hs ξ
  refine ⟨a' + b', ?_⟩
  unfold AtLimit at hInitial ha' hb' ⊢
  filter_upwards [hInitial, ha', hb'] with z hz hza hzb
  have hSum : Tendsto (fun n => initialLogit N ξ n (z n) + (update n (z n) + feature n (z n)))
      atTop (𝓝 (a' + b')) := by
    simpa only [zero_add] using hz.add (hza.add hzb)
  refine hSum.congr fun n => ?_
  have hChange : logits N u t ξ n (z n) - initialLogit N ξ n (z n) =
      update n (z n) + feature n (z n) :=
    logit_change (initWeights N.param (z n)) (state N u t (z n)) N.act ξ
  linarith only [hChange]

/-- TP4 thm:main (4), including the deterministic trained logits [MP:172–175, 593–597]. -/
theorem deterministic_of_zero_r (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : N.param.r = 0) :
    (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧
    ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a := by
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by
    linarith [initCost_of_r_zero hp.2.2 hr]
  exact ⟨initial_zero N hφ hp.1 hs, deterministic_logit N hφ hp hs⟩

end TensorEngine.TP4Class.Analytic
