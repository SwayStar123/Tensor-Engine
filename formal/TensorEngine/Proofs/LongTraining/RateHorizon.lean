/- A growing Gaussian training horizon obtained from the existing finite-horizon
   certificate. The inverse budget below is explicit; no logarithmic growth is claimed. -/
import TensorEngine.Proofs.LongTraining.RatePivot
import TensorEngine.Proofs.RatesGeneral.Train
import Mathlib.Data.Nat.Find

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.LongTraining

open Programs Programs.GenX RatesGen

/-- The output of the actual simultaneously updated three-layer MLP. -/
def executedOutput (act dact dl : ℝ → ℝ) (η : ℝ) (T n t : ℕ)
    (Ws : Idx (tK T + 1) n → ℝ) : ℝ :=
  netOut act (tState act dact dl η T Ws t).2.1 (tState act dact dl η T Ws t).1
    (tState act dact dl η T Ws t).2.2 ![1, 0]

/-- The corresponding moment in the shipped tensor-program limit. -/
def limitOutput (act dact dl : ℝ → ℝ) (η : ℝ) (T t : ℕ) : ℝ :=
  ∫ ξ, tPsi act dact dl η T (outIdx T t)
    (fun c : Fin (outIdx T t) => pg (thetaStarG (tMat T) (tTr T) (fun _ => 1)
      (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T) (outIdx T t)) 4 c c)
    (zG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T) (outIdx T t)
      (thetaStarG (tMat T) (tTr T) (fun _ => 1) (tPhi act dact dl η T)
        (tPsi act dact dl η T) (tK T) (outIdx T t)) ξ) ∂(stdPi (outIdx T t))

/-- Exactly the rate constants of `netsor_mlp_t_steps_rate`, with its pivot floor derived. -/
def trainingRate (act dact dl : ℝ → ℝ) (κ η : ℝ) (T : ℕ) : RC :=
  let lam := trainingPivotFloor act dact dl η T
  let cm := cMax (cls (tMat T) (tTr T)) (tK T)
  let Θ := thBd (fun _ => 1) (fun Θ _ => tPhiC κ η Θ T)
    (fun Θ _ => tPsiC κ η Θ T) lam cm (tK T)
  rMom (fun _ => 1) (fun _ => tPhiC κ η Θ T) (fun _ => tPsiC κ η Θ T)
    lam Θ cm (tK T)

/-- Coefficient for error threshold 1/(T+1), including every time up to T. -/
def trainingVarianceBudget (act dact dl : ℝ → ℝ) (κ η : ℝ) (T : ℕ) : ℝ :=
  |(trainingRate act dact dl κ η T).A| * ((T : ℝ) + 1) ^ 2
    + |(trainingRate act dact dl κ η T).B|

/-- Width guaranteeing probability at most 1/(T+1) at accuracy 1/(T+1). -/
def trainingWidthBudget (act dact dl : ℝ → ℝ) (κ η : ℝ) (T : ℕ) : ℕ :=
  ⌈((T : ℝ) + 1) ^ 2 * trainingVarianceBudget act dact dl κ η T⌉₊ + 1

/-- Largest horizon certified by the explicit recursion at this width. -/
def trainingHorizon (act dact dl : ℝ → ℝ) (κ : ℝ) (η : ℕ → ℝ) (n : ℕ) : ℕ :=
  Nat.findGreatest (fun T => trainingWidthBudget act dact dl κ (η T) T ≤ n) n

lemma trainingHorizon_tendsto (act dact dl : ℝ → ℝ) (κ : ℝ) (η : ℕ → ℝ) :
    Tendsto (trainingHorizon act dact dl κ η) atTop atTop := by
  apply tendsto_atTop.2
  intro b
  filter_upwards [eventually_ge_atTop (max b (trainingWidthBudget act dact dl κ (η b) b))] with n hn
  exact Nat.le_findGreatest ((le_max_left _ _).trans hn) ((le_max_right _ _).trans hn)

section Rate

variable {act dact dl : ℝ → ℝ} {κ η : ℝ} {T : ℕ}
  (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|)
  (hd : ∀ x y, |dact x - dact y| ≤ κ * |x - y|)
  (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|)
  (ha0 : |act 0| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ) (hl0 : |dl 0| ≤ κ)
  (hND : NonDegenerateG (tMat T) (tTr T) (fun _ => 1)
    (tPhi act dact dl η T) (tPsi act dact dl η T) (tK T))

include ha hd hl ha0 hdb hl0 hND

lemma executedOutput_rate {t n : ℕ} (ht : t ≤ T) (hn : 1 ≤ n) {ε : ℝ} (hε : 0 < ε) :
    matsLaw (tK T + 1) n {Ws | ε ≤ |executedOutput act dact dl η T n t Ws
      - limitOutput act dact dl η T t|} ≤ ENNReal.ofReal
        ((trainingRate act dact dl κ η T).A / (n * ε ^ 2)
          + (trainingRate act dact dl κ η T).B / n) :=
  (netsor_mlp_t_steps_rate ha hd hl ha0 hdb hl0).2
    (trainingPivotFloor_pos _ _ _ _ _) (trainingPivotFloor_ok hND) t ht n hn ε hε

/-- A uniform finite-horizon statement for the executed Gaussian network, with no rate assumption. -/
theorem executedOutput_uniform_budget {n : ℕ}
    (hn : trainingWidthBudget act dact dl κ η T ≤ n) :
    matsLaw (tK T + 1) n {Ws | ∃ t ≤ T, 1 / ((T : ℝ) + 1) ≤
      |executedOutput act dact dl η T n t Ws - limitOutput act dact dl η T t|}
      ≤ ENNReal.ofReal (1 / ((T : ℝ) + 1)) := by
  have hn1 : 1 ≤ n := (Nat.le_add_left _ _).trans hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn1
  have hs : (0 : ℝ) < (T : ℝ) + 1 := by positivity
  have hV : 0 ≤ trainingVarianceBudget act dact dl κ η T := by
    unfold trainingVarianceBudget
    positivity
  have hnV : ((T : ℝ) + 1) ^ 2 * trainingVarianceBudget act dact dl κ η T ≤ n := by
    refine (Nat.le_ceil _).trans ?_
    exact_mod_cast (Nat.le_succ _).trans hn
  let E := fun t => {Ws : Idx (tK T + 1) n → ℝ |
    1 / ((T : ℝ) + 1) ≤ |executedOutput act dact dl η T n t Ws - limitOutput act dact dl η T t|}
  have hE : {Ws : Idx (tK T + 1) n → ℝ | ∃ t ≤ T, Ws ∈ E t}
      = ⋃ t ∈ Finset.range (T + 1), E t := by
    ext Ws
    simp only [Set.mem_ofPred_eq, Set.mem_iUnion, Finset.mem_range]
    simp only [Nat.lt_succ_iff]
    constructor
    · rintro ⟨t, ht, h⟩
      exact ⟨t, ht, h⟩
    · rintro ⟨t, ht, h⟩
      exact ⟨t, ht, h⟩
  change matsLaw (tK T + 1) n {Ws | ∃ t ≤ T, Ws ∈ E t} ≤ _
  rw [hE]
  refine (measure_finset_iUnion_ofReal (matsLaw (tK T + 1) n) E
    (Finset.range (T + 1)) (m := T + 1) (by simp) (div_nonneg hV hn'.le) ?_).trans ?_
  · intro t ht
    have h := executedOutput_rate ha hd hl ha0 hdb hl0 hND
      (Nat.lt_succ_iff.mp (Finset.mem_range.mp ht)) hn1 (one_div_pos.mpr hs)
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
    have hA := le_abs_self (trainingRate act dact dl κ η T).A
    have hB := le_abs_self (trainingRate act dact dl κ η T).B
    calc
      _ ≤ |(trainingRate act dact dl κ η T).A| / (n * (1 / ((T : ℝ) + 1)) ^ 2)
          + |(trainingRate act dact dl κ η T).B| / n := by gcongr
      _ = trainingVarianceBudget act dact dl κ η T / n := by
        unfold trainingVarianceBudget
        field_simp
  · apply ENNReal.ofReal_le_ofReal
    push_cast
    apply (le_div_iff₀ hs).2
    calc
      _ = ((T : ℝ) + 1) ^ 2 * trainingVarianceBudget act dact dl κ η T / n := by ring
      _ ≤ 1 := (div_le_one hn').2 hnV

end Rate

/-- The finite-horizon bound for tanh/logistic SGD has only a width condition. -/
theorem tanh_logistic_uniform_budget {η : ℝ} (hη : η ≠ 0) (T : ℕ) {n : ℕ}
    (hn : trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 η T ≤ n) :
    matsLaw (tK T + 1) n {Ws | ∃ t ≤ T, 1 / ((T : ℝ) + 1) ≤
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T n t Ws
        - limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic η T t|}
      ≤ ENNReal.ofReal (1 / ((T : ℝ) + 1)) := by
  obtain ⟨ha, hd, hl, ha0, hdb, hl0⟩ := tanh_logistic_regularity
  obtain ⟨hinj, hdact, hdact2, hdl, hbd⟩ := tanh_logistic_T_hyps
  exact executedOutput_uniform_budget ha hd hl ha0 hdb hl0
    (mlpT_nonDegenerate lip_tanh lip_dtanh lip_dlogistic hη hinj hdact hdact2 hdl hbd) hn

/-- A diverging training horizon for the Gaussian tanh/logistic MLP, uniformly over
    all earlier times. Its growth is the inverse of the displayed certificate,
    not a claim of logarithmic growth. The learning rate may depend on the horizon. -/
theorem tanh_logistic_growing_horizon (η : ℕ → ℝ) (hη : ∀ T, η T ≠ 0) :
    let H := trainingHorizon Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 η
    Tendsto H atTop atTop ∧ ∀ ε > 0,
      Tendsto (fun n => matsLaw (tK (H n) + 1) n {Ws | ∃ t ≤ H n, ε ≤
        |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic
            (η (H n)) (H n) n t Ws
          - limitOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic
            (η (H n)) (H n) t|}) atTop (𝓝 0) := by
  intro H
  have hH : Tendsto H atTop atTop := trainingHorizon_tendsto _ _ _ _ _
  refine ⟨hH, fun ε hε => ?_⟩
  have hR : Tendsto (fun n => 1 / ((H n : ℝ) + 1)) atTop (𝓝 0) := by
    simpa only [one_div, Function.comp_def] using tendsto_inv_atTop_zero.comp
      ((tendsto_natCast_atTop_atTop.comp hH).atTop_add tendsto_const_nhds)
  have hR' : Tendsto (fun n => ENNReal.ofReal (1 / ((H n : ℝ) + 1))) atTop (𝓝 0) := by
    simpa only [ENNReal.ofReal_zero] using ENNReal.tendsto_ofReal hR
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hR'
    (Eventually.of_forall fun _ => zero_le) ?_
  filter_upwards [eventually_ge_atTop
      (trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic 2 (η 0) 0),
    hR.eventually_le_const hε] with n hn hεn
  have hb : trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2) dlogistic
      2 (η (H n)) (H n) ≤ n := by
    exact Nat.findGreatest_spec
      (P := fun T => trainingWidthBudget Real.tanh (fun x => 1 - Real.tanh x ^ 2)
        dlogistic 2 (η T) T ≤ n) (Nat.zero_le n) hn
  refine (measure_mono ?_).trans (tanh_logistic_uniform_budget (hη (H n)) (H n) hb)
  rintro Ws ⟨t, ht, h⟩
  exact ⟨t, ht, hεn.trans h⟩

#print axioms executedOutput_uniform_budget
#print axioms tanh_logistic_uniform_budget
#print axioms tanh_logistic_growing_horizon

end TensorEngine.LongTraining
