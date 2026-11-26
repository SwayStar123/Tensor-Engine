import TensorEngine.Proofs.TP4Class.Analytic.Maximal
import TensorEngine.Proofs.TP4Class.Analytic.Standard

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs
open scoped Topology BigOperators

variable {k d : ℕ}

open private actionInputGram hiddenActionTerm hidden_action_sum rms_eq_sqrt_gram rms_sum_le
  from TensorEngine.Proofs.TP4Class.Analytic.Maximal
open private encoded_loss_slope encoded_const encoded_mul encoded_gram_rows
  from TensorEngine.Proofs.TP4Class.Analytic.Program
open private tight_continuous_abs from TensorEngine.Proofs.TP4Class.Analytic.Kernel
open private not_uniformLower_of_tails from TensorEngine.Proofs.TP4Class.Analytic.Standard

/-- Each normalized rank-one contribution to a hidden action is tight, including at critical initialization. -/
private theorem hidden_term_tight (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (u : Routine d) (t : ℕ) (ξ : Input d) (l : Layer k) (j : ℕ) :
    Tight (drawLaw k d) (fun n z => Soundness.rms (hiddenActionTerm N u t ξ l j n z)) := by
  have hG : EncodedRows N (fun _ z _ =>
      actionInputGram (state N u j z) (state N u t z) N.act (u.sample j) ξ l) := by
    cases l using Fin.cases with
    | zero =>
      simp only [actionInputGram, Fin.cases_zero]
      exact encoded_const N _
    | succ m =>
      simpa only [actionInputGram, Fin.cases_succ] using
        encoded_gram_rows N ((encode_stage N hφ hp u j).1.feature m.castSucc (u.sample j))
          ((encode_stage N hφ hp u t).1.feature m.castSucc ξ)
  have hχ := encoded_loss_slope N hp u j (encode_stage N hφ hp u j).1
  have hb := (encode_stage N hφ hp u j).2 l (u.sample j)
  have hterm : EncodedRows N (hiddenActionTerm N u t ξ l j) :=
    encoded_mul N (encoded_mul N (encoded_mul N (encoded_const N (-u.η)) hχ) hG) hb
  have hM := represented_tight N hφ hp.1 (encode_row_gram N _ _ hterm hterm)
  have hn := tight_continuous_abs Real.continuous_sqrt hM
  simpa only [← rms_eq_sqrt_gram, abs_of_nonneg (Soundness.rms_nonneg _)] using hn

/-- All three executed actions divided by their prescribed width powers are bounded in probability. -/
theorem normalized_action_tight (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (a : Action k) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Tight (drawLaw k d) (fun n z => |normalized (Action.stat N u t ξ a) (Action.rate N.param a) n z|) := by
  cases a with
  | readout => exact represented_tight N hφ hp.1 (encode_readout_terms N hφ hp u t ξ).1
  | initialReadout => exact represented_tight N hφ hp.1 (encode_readout_terms N hφ hp u t ξ).2
  | hidden l =>
    refine Tight.mono ?_ (Tight.sum (Finset.range t) (fun j _ => hidden_term_tight N hφ hp u t ξ l j))
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    intro z
    let scale := widthScale n (N.param.layerR l)
    have hScale : 0 < scale := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _
    have hSum : hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l =
        fun i => scale * ∑ j ∈ Finset.range t, hiddenActionTerm N u t ξ l j n z i :=
      funext (hidden_action_sum N u t ξ l hn z)
    change |Soundness.rms (hiddenUpdate (initWeights N.param z) (state N u t z) N.act ξ l) / scale| ≤ _
    rw [hSum, abs_div, abs_of_nonneg (Soundness.rms_nonneg _), abs_of_pos hScale]
    apply (div_le_iff₀ hScale).2
    rw [Soundness.rms_smul, abs_of_pos hScale, mul_comm _ scale]
    exact mul_le_mul_of_nonneg_left (rms_sum_le (Finset.range t) _) hScale.le

/-- A positive action rate gives vanishing tails at every fixed positive threshold. -/
private theorem action_tail (N : Network k d) (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (a : Action k) (he : 0 < Action.rate N.param a) (u : Routine d) (t : ℕ) (ξ : Input d)
    (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n => drawLaw k d n {z | ε ≤ |Action.stat N u t ξ a n z|}) atTop (𝓝 0) := by
  let e := Action.rate N.param a
  let s := Action.stat N u t ξ a
  have ht := normalized_action_tight N hφ hp a u t ξ
  have hs : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop
  rw [ENNReal.tendsto_nhds_zero]
  intro δ hδ
  obtain ⟨B, hB⟩ := ht δ hδ
  have hsmall : ∀ᶠ n in atTop, |B| * widthScale n e < ε := by
    apply (hs.const_mul |B|).eventually_lt_const
    simpa only [mul_zero] using hε
  filter_upwards [hB, hsmall, eventually_gt_atTop (0 : ℕ)] with n hn hnB hnpos
  refine (measure_mono (t := {z | B < |normalized s e n z|}) ?_).trans hn
  intro z hz
  have hscale : 0 < widthScale n e := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hnpos) _
  change ε ≤ |s n z| at hz
  change B < |s n z / widthScale n e|
  rw [abs_div, abs_of_pos hscale, lt_div_iff₀ hscale]
  exact ((mul_le_mul_of_nonneg_right (le_abs_self B) hscale.le).trans_lt hnB).trans_le hz

/-- With both readout inequalities slack, each finite-time logit change vanishes in probability [MP:598–604]. -/
theorem trivial_in_probability_of_strict_facets (N : Network k d) (hφ : Smooth N.act)
    (hp : N.param.Pseudostable) (hf : ¬ N.param.ReadoutTight) (u : Routine d) (t : ℕ) (ξ : Input d) :
    Programs.CvP (drawLaw k d) (fun n z => logits N u t ξ n z - initialLogit N ξ n z) 0 := by
  have hq : 0 < Action.rate N.param .readout :=
    sub_pos.mpr (lt_of_le_of_ne hp.2.2.1 fun h => hf (Or.inr h.symm))
  have hs : 0 < Action.rate N.param .initialReadout :=
    sub_pos.mpr (lt_of_le_of_ne hp.2.2.2 fun h => hf (Or.inl h.symm))
  have vanishes (a : Action k) (he : 0 < Action.rate N.param a) :
      CvP (drawLaw k d) (Action.stat N u t ξ a) 0 := by
    intro ε hε
    simpa only [sub_zero] using action_tail N hφ hp a he u t ξ ε hε
  have h := (vanishes .readout hq).add (vanishes .initialReadout hs)
  rw [zero_add] at h
  refine CvP.congr (fun n z => ?_) h
  exact (logit_change (initWeights N.param z) (state N u t z) N.act ξ).symm

/-- A local action has an order-one witness exactly at rate zero [TP4:983–1007]. -/
theorem maximal_iff_rate_zero (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable)
    (a : Action k) :
    ∀ᶠ φ in paperActivations, Maximal (model p d φ) a ↔ Action.rate p a = 0 := by
  by_cases ha : Action.rate p a = 0
  · exact (maximal_of_rate_zero p d hp a ha).mono fun _ hm => ⟨fun _ => ha, fun _ => hm⟩
  have hRate : 0 ≤ Action.rate p a := by
    cases a with
    | hidden l => exact hp.2.1.trans (Finset.inf'_le p.layerR (Finset.mem_univ l))
    | readout => exact sub_nonneg.mpr hp.2.2.1
    | initialReadout => exact sub_nonneg.mpr hp.2.2.2
  have he := lt_of_le_of_ne hRate (Ne.symm ha)
  filter_upwards [smooth_paper] with φ hφ
  refine ⟨?_, fun h => (ha h).elim⟩
  rintro ⟨u, t, ξ, _, _, A, hA, hLower⟩
  let N := model p d φ
  exfalso
  apply not_uniformLower_of_tails N _ (action_tail N hφ hp a he u t ξ)
  refine ⟨fun _ => A, ?_⟩
  filter_upwards [hLower] with z hz
  exact ⟨hA, by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hz⟩

/-- The update is evaluated on the current layer input [TP4:983–991]. -/
theorem maximal_hidden_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) (l : Layer k) :
    ∀ᶠ φ in paperActivations, Maximal (model p d φ) (.hidden l) ↔ p.layerR l = 0 :=
  maximal_iff_rate_zero p d hp (.hidden l)

/-- The two readout actions select their respective facets [TP4:1001–1007]. -/
theorem maximal_readout_iff (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      (Maximal N .readout ↔ p.stepCost (Fin.last _) = 1) ∧
      (Maximal N .initialReadout ↔ p.initCost (Fin.last _) + p.r = 1) := by
  filter_upwards [maximal_iff_rate_zero p d hp .readout, maximal_iff_rate_zero p d hp .initialReadout]
    with φ h₁ h₂
  exact ⟨h₁.trans sub_eq_zero, h₂.trans sub_eq_zero⟩

/-- The observed maximal actions select the shared μP orbit [TP4:1010–1013]. -/
theorem maximal_iff_muP_orbit (p : AbcParam (k + 1)) (d : ℕ) [NeZero d] (hp : p.Pseudostable) :
    ∀ᶠ φ in paperActivations, let N := model p d φ
      ((∀ l, Maximal N (.hidden l)) ∧ Maximal N .readout ∧ Maximal N .initialReadout) ↔
        AbcParam.SameOrbit (muP (k + 1)) p := by
  have hidden := Filter.eventually_all.mpr (maximal_hidden_iff p d hp)
  filter_upwards [hidden, maximal_readout_iff p d hp] with φ hh ho
  dsimp only at ho ⊢
  obtain ⟨out, ini⟩ := ho
  rw [← muP_characterization]
  constructor
  · rintro ⟨body, readout, init⟩
    refine ⟨hp, ?_, ini.mp init⟩
    intro j
    refine Fin.lastCases ?_ (fun i => ?_) j
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using out.mp readout
    · simpa [AbcParam.MaxUpdated] using (hh i).mp (body i)
  · rintro ⟨_, all, init⟩
    refine ⟨fun i => (hh i).mpr ?_, out.mpr ?_, ini.mpr init⟩
    · simpa [AbcParam.MaxUpdated] using all i.castSucc
    · simpa [AbcParam.MaxUpdated, AbcParam.ReadoutMaxUpdate] using all (Fin.last (k + 1))

end TensorEngine.TP4Class.Analytic
