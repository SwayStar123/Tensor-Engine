-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.PLClamp
import TensorEngine.Proofs.RankFree.WitnessRegularity
import TensorEngine.Proofs.RankFree.CodedDigits
import TensorEngine.Proofs.RankFree.CodedReplay
import TensorEngine.Proofs.RankFree.CodedTents
import TensorEngine.Proofs.RankFree.CodedProbability
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit
import Mathlib.Data.Fin.Tuple.Sort

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- One-sided Lipschitzness in the scalar argument at its center, not on pairs in its neighborhood. -/
def LipschitzAtCenter {k l : ℕ} (f : Kernel k l) (θ₀ : Row l) : Prop :=
  ∃ ρ > 0, ∃ C ≥ 0, ∀ u θ, ‖θ - θ₀‖ ≤ ρ → |f (u, θ) - f (u, θ₀)| ≤ C * ‖θ - θ₀‖

/-- T2-G's nine-query program, parameterized by the Cantor code, decoder and tent family. -/
def codedProgram (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ) :
    Program 7 9 3 where
  mat := fun k => if h : k < 6 then ⟨k, by omega⟩ else 6
  tr := fun k => k == 8
  stage := fun l => if l = 0 then 1 else 8
  ordered := by
    intro a b hab
    by_cases ha : a = 0
    · subst a
      by_cases hb : b = 0 <;> simp [hb]
    · have hb : b ≠ 0 := by omega
      simp [ha, hb]
  terminal := by
    intro l _
    by_cases hl : l = 0 <;> simp [hl]
  φ := fun k (u, θ) =>
    if k < 7 then 1 else if k = 7 then 1 + max 0 ((eg θ 0) ^ 2 - |eg u 6|)
    else tent (fun i => eg u (i.val + 1)) (eg θ 2)
  scalar := fun l =>
    if l = 0 then .inl fun (u, _) => eg u 0
    else if l = 1 then .inl fun (u, θ) => eg θ 0 * code (fun i => eg u (i.val + 1))
    else .inr fun θ => decode (eg θ 0) (eg θ 1)

/-- Gate and scalar regularity kept by T2-G. -/
def CodedRegular (P : Program 7 9 3) : Prop :=
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9

section CodedRegularity
set_option maxHeartbeats 1200000

private lemma coded_gate7 (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ) :
    let P := codedProgram code decode tent
    P.φ 7 = fun v : Row 7 × Row (count 3 P.stage 7) =>
      1 + max ((eg v.2 0)^2 - |eg v.1 6|) 0 := by
  dsimp only
  funext v
  simp [codedProgram, max_comm]

private lemma coded_gates_cont (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (htent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) :
    ∀ k < 9, Continuous ((codedProgram code decode tent).φ k) := by
  intro k hk
  let P := codedProgram code decode tent
  change Continuous (P.φ k)
  by_cases h : k < 7
  · simp only [P, codedProgram, h, if_true]
    exact continuous_const
  · have he : k = 7 ∨ k = 8 := by omega
    rcases he with rfl | rfl
    · rw [coded_gate7 code decode tent]
      change Continuous (fun v : Row 7 × Row (count 3 P.stage 7) =>
        1 + max ((eg v.2 0)^2 - |eg v.1 6|) 0)
      exact continuous_const.add ((((continuous_eg 0).comp continuous_snd).pow 2).sub
        (((continuous_eg 6).comp continuous_fst).abs) |>.max continuous_const)
    · simp only [P, codedProgram, show ¬ (8:ℕ) < 7 by decide, show (8:ℕ) ≠ 7 by decide, if_false]
      change Continuous (fun v : Row 8 × Row (count 3 P.stage 8) =>
        tent (fun i => eg v.1 (i.val + 1)) (eg v.2 2))
      exact htent.comp ((continuous_pi fun i : Fin 5 => (continuous_eg (i.val + 1)).comp continuous_fst).prodMk
        ((continuous_eg 2).comp continuous_snd))

private lemma coded_frozen_meas (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (htent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) {k : ℕ} (hk : k ≤ 9) :
    ∀ a, Measurable ((codedProgram code decode tent).frozen k a) := by
  let P := codedProgram code decode tent
  intro a
  change Measurable (P.frozen k a)
  by_cases ha : a < k
  · rw [P.frozen_gate_eq k a ha]
    exact ((coded_gates_cont code decode tent htent a (ha.trans_le hk)).measurable).comp
      (measurable_id.prodMk measurable_const)
  · rw [P.frozen_gate_outside k a (Nat.le_of_not_lt ha)]
    exact measurable_const

private lemma coded_initial_mean_zero (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (htent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ 9) :
    (codedProgram code decode tent).star k 0 = 0 := by
  let P := codedProgram code decode tent
  have hm : ∀ a, Measurable (P.frozen k a) := coded_frozen_meas code decode tent htent hk
  have hm₁ : ∀ a, Measurable (P.frozen 1 a) := coded_frozen_meas code decode tent htent (by decide)
  have hφ0 : P.frozen 1 0 = fun _ => 1 := by rw [P.frozen_gate_eq 1 0 (by decide)]; rfl
  have hr : (P.law k).map (GenX.restrRow hk₁) = P.law 1 := by
    rw [← P.law_frozen_prefix hk₁]
    change (Measurable.limLaw P.mat P.tr 1 (P.frozen k) 1 k).map _ = _
    rw [Measurable.limLaw_eq_map_zRow hm k, Measurable.limLaw_eq_map_zRow hm 1,
      Measure.map_map (GenX.measurable_restrRow hk₁) (Measurable.measurable_zRow hm k),
      ← GenX.stdPi_map_restr hk₁,
      Measure.map_map (Measurable.measurable_zRow hm 1) (GenX.measurable_restrRow hk₁)]
    congr 1
    exact funext (Measurable.restrRow_zRow hk₁)
  change P.star k 0 = 0
  have hcount : 0 < count 3 P.stage k := P.lt_count_iff.mpr ⟨by decide, hk₁⟩
  rw [star_eq_of_lt P hcount]
  change (∫ u : Row k, eg (read u 1) 0 ∂P.law k) = 0
  simp_rw [read_eq_restrRow hk₁]
  rw [← integral_map (GenX.measurable_restrRow hk₁).aemeasurable
      ((Measurable.measurable_eg _ _).aestronglyMeasurable), hr]
  change (∫ u : Row 1, u 0 ∂P.law 1) = 0
  rw [Program.law, Measurable.integral_limLaw_one hm₁ (by simp [hφ0]) (measurable_pi_apply _)]
  simp [integral_id_gaussianReal]

private lemma coded_centers (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (htent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) (hdec₀ : decode 0 0 = 0)
    {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ 9) :
    ∀ l, (codedProgram code decode tent).star k l = 0 := by
  let P := codedProgram code decode tent
  have h₀ : P.star k 0 = 0 := coded_initial_mean_zero code decode tent htent hk₁ hk
  have h₁ : P.star k 1 = 0 := by
    by_cases h : 1 < count 3 P.stage k
    · rw [star_eq_of_lt P h]
      change (∫ u : Row k, eg (fun a : Fin 1 => P.star k a) 0 *
          code (fun i : Fin 7 => eg (read u 8) (i.val + 1)) ∂P.law k) = 0
      simp [eg, h₀]
    · simp [Program.star, Program.scalars, h]
  intro l
  change P.star k l = 0
  by_cases h : l < count 3 P.stage k
  · have hl := (P.lt_count_iff.mp h).1
    interval_cases l
    · exact h₀
    · exact h₁
    · rw [star_eq_of_lt P h]
      change decode (eg (fun a : Fin 2 => P.star k a) 0)
        (eg (fun a : Fin 2 => P.star k a) 1) = 0
      simp [eg, h₀, h₁, hdec₀]
  · simp [Program.star, Program.scalars, h]

/-- A bounded code multiplied by a centered scalar has a constant oscillation envelope. -/
private lemma coded_scalar_hcont {k l : ℕ} (f : Kernel k l) (ν : Measure (Row k)) [IsProbabilityMeasure ν]
    (hm : Measurable f) (B : ℝ) (hB : 0 ≤ B) (j : ℕ)
    (h : ∀ u a, |f (u,a)| ≤ B * |eg a j|) :
    HCont 0 f ν (fun _ => 0) := by
  have hzero (u : Row k) : f (u, 0) = 0 := by
    have he := h u (0 : Row l)
    simp only [eg, Pi.zero_apply, dite_eq_ite, ite_self, abs_zero, mul_zero, abs_nonpos_iff] at he
    exact he
  refine ⟨hm, ⟨1, zero_lt_one, B, hB, fun u a ha => ?_⟩,
    1, zero_lt_one, B, hB, (fun r _ => B * r), ?_, ?_, ?_⟩
  · change ‖a - (0 : Row l)‖ ≤ 1 at ha
    have he := (abs_eg_le_norm a j).trans (show ‖a‖ ≤ 1 by simpa only [sub_zero] using ha)
    simpa only [pow_zero, mul_one] using (h u a).trans
      (by simpa only [mul_one] using mul_le_mul_of_nonneg_left he hB)
  · intro r hr
    refine ⟨measurable_const, fun u => ⟨mul_nonneg hB hr.1.le, ?_⟩⟩
    simpa only [pow_zero, mul_one] using mul_le_mul_of_nonneg_left hr.2 hB
  · simp only [integral_const, probReal_univ, smul_eq_mul, one_mul]
    have hc : Continuous (fun r : ℝ => B * r) := continuous_const.mul continuous_id
    simpa only [mul_zero] using hc.continuousAt.tendsto.mono_left
      (nhdsWithin_le_nhds : 𝓝[>] (0 : ℝ) ≤ 𝓝 0)
  · filter_upwards with u r hr v a _ ha
    change ‖a - (0 : Row l)‖ ≤ r at ha
    rw [show (fun _ : Fin l => (0 : ℝ)) = 0 from rfl, hzero, sub_zero]
    exact (h v a).trans (mul_le_mul_of_nonneg_left
      ((abs_eg_le_norm a j).trans (by simpa only [sub_zero] using ha)) hB)

lemma coded_program_regular (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCode : Measurable code) (hCodeB : ∀ u, |code u| ≤ 2)
    (hDec : Measurable (fun s : ℝ × ℝ => decode s.1 s.2))
    (hDecC : ContinuousAt (fun s : ℝ × ℝ => decode s.1 s.2) (0,0)) (hDec₀ : decode 0 0 = 0)
    (hTent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2))
    (hTentLip : ∀ u v s, |tent u s - tent v s| ≤ 2 * ‖u - v‖)
    (hTentB : ∀ u s, |tent u s| ≤ |s|)
    (hCv : (codedProgram code decode tent).scalarCv Rate.FastRate 9) :
    CodedRegular (codedProgram code decode tent) := by
  let P := codedProgram code decode tent
  change CodedRegular P
  have hStar {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ 9) (l : ℕ) : P.star k l = 0 :=
    coded_centers code decode tent hTent hDec₀ hk₁ hk l
  have hStar' {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ 9) {l : ℕ} :
      (fun j : Fin l => P.star k j) = 0 := funext fun j => hStar hk₁ hk j
  refine ⟨?_, ?_, hCv⟩
  · intro k hk
    refine ⟨coded_gates_cont code decode tent hTent k hk, ?_⟩
    by_cases h : k < 7
    · simp only [P, codedProgram, h, ite_true]
      refine ⟨fun _ _ _ => by simp [norm_nonneg], ⟨1, zero_lt_one, 0, le_rfl, by simp⟩, ?_⟩
      exact ⟨1, zero_lt_one, 1, zero_le_one, by simp⟩
    · have he : k = 7 ∨ k = 8 := by omega
      rcases he with rfl | rfl
      · rw [hStar' (by decide : 1 ≤ 7) (by decide : 7 ≤ 9), coded_gate7 code decode tent]
        change _ ∧ LipschitzAtCenter (fun v : Row 7 × Row (count 3 P.stage 7) =>
          1 + max ((eg v.2 0)^2 - |eg v.1 6|) 0) 0 ∧ Growth 0 _ 0
        have hlip (u : Row 7) (θ : Row (count 3 P.stage 7)) (hθ : ‖θ‖ ≤ 1) :
            |max ((eg θ 0)^2 - |eg u 6|) 0| ≤ ‖θ‖ := by
          rw [abs_of_nonneg (le_max_right _ _)]
          apply max_le
          · have he := abs_eg_le_norm θ 0
            rw [← sq_abs (eg θ 0)]
            exact (sub_le_self _ (abs_nonneg _)).trans
              ((pow_le_pow_left₀ (abs_nonneg _) he 2).trans
                (by nlinarith [mul_nonneg (norm_nonneg θ) (sub_nonneg.mpr hθ)]))
          · exact norm_nonneg θ
        refine ⟨?_, ⟨1, zero_lt_one, 1, zero_le_one, ?_⟩, 1, zero_lt_one, 2, by norm_num, ?_⟩
        · intro u v θ
          change |(1 + max ((eg θ 0)^2 - |eg u 6|) 0) -
            (1 + max ((eg θ 0)^2 - |eg v 6|) 0)| ≤ 2*‖u - v‖
          rw [add_sub_add_left_eq_sub]
          refine (abs_max_sub_max_le_abs _ _ _).trans ?_
          rw [show (eg θ 0)^2 - |eg u 6| - ((eg θ 0)^2 - |eg v 6|) =
            |eg v 6| - |eg u 6| by ring, abs_sub_comm]
          exact ((abs_abs_sub_abs_le_abs_sub _ _).trans (abs_eg_sub_le_norm u v 6)).trans
            (by linarith only [norm_nonneg (u - v)])
        · intro u θ hθ
          simp only [sub_zero] at hθ ⊢
          have hz : eg (0 : Row (count 3 P.stage 7)) 0 = 0 := by simp [eg]
          rw [hz, zero_pow (by decide : (2 : ℕ) ≠ 0), zero_sub, max_eq_right (neg_nonpos.mpr (abs_nonneg _)),
            add_zero, add_sub_cancel_left, one_mul]
          exact hlip u θ hθ
        · intro u θ hθ
          simp only [sub_zero, pow_zero, mul_one] at hθ ⊢
          have h := hlip u θ hθ
          rw [abs_of_nonneg (le_max_right _ _)] at h
          rw [abs_of_nonneg (by positivity)]
          linarith only [h, hθ]
      · rw [hStar' (by decide : 1 ≤ 8) (by decide : 8 ≤ 9)]
        have hz (u : Row 5) : tent u 0 = 0 := abs_nonpos_iff.mp (by simpa using hTentB u 0)
        let row (u : Row 8) : Row 5 := fun i => eg u (i.val + 1)
        refine ⟨fun u v θ => ?_, ⟨1, zero_lt_one, 1, zero_le_one, ?_⟩, 1, zero_lt_one, 1, zero_le_one, ?_⟩
        · change |tent (row u) (eg θ 2) - tent (row v) (eg θ 2)| ≤ _
          apply (hTentLip _ _ _).trans
          refine mul_le_mul_of_nonneg_left ((pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i => ?_) (by norm_num)
          exact abs_eg_sub_le_norm u v _
        · intro u θ _
          change |tent (row u) (eg θ 2) - tent (row u) (eg (0 : Row (count 3 P.stage 8)) 2)| ≤ _
          rw [show eg (0 : Row (count 3 P.stage 8)) 2 = 0 by simp [eg], hz, sub_zero, sub_zero, one_mul]
          exact (hTentB _ _).trans (abs_eg_le_norm θ 2)
        · intro u θ hθ
          change |tent (row u) (eg θ 2)| ≤ _
          simpa only [pow_zero, mul_one] using (hTentB _ _).trans ((abs_eg_le_norm θ 2).trans (by simpa using hθ))
  · intro l hl
    interval_cases l
    · have hm := coded_frozen_meas code decode tent hTent (show 1 ≤ 9 by decide)
      have hφ (a : ℕ) : Measurable.PolyBounded (P.frozen 1 a) := by
        by_cases ha : a = 0
        · subst a
          rw [P.frozen_gate_eq 1 0 (by decide)]
          exact Measurable.PolyBounded.const _
        · rw [P.frozen_gate_outside 1 a (by omega)]
          exact Measurable.PolyBounded.const _
      have hp : Measurable.PolyMoments (P.law 1) := Measurable.polyMoments_limLaw hm hφ 1
      change HCont 1 (fun v : Row 1 × Row 0 => eg v.1 0) (P.law 1)
        (fun j : Fin 0 => P.star 1 j)
      simpa only [Bool.false_eq_true, ite_false, zero_add] using
        local_pl_hcont hp (localPL_add_eg (k := 1) (p := 0) 0 0 (fun j : Fin 0 => P.star 1 j) false)
    · change HCont 0 (fun v : Row 8 × Row 1 => eg v.2 0 * code (fun i => eg v.1 (i.val+1))) (P.law 8)
        (fun j : Fin 1 => P.star 8 j)
      rw [hStar' (by decide : 1 ≤ 8) (by decide : 8 ≤ 9)]
      haveI : IsProbabilityMeasure (P.law 8) :=
        Measurable.isProbabilityMeasure_limLaw (coded_frozen_meas code decode tent hTent (by decide : 8 ≤ 9)) 8
      refine coded_scalar_hcont _ _ ?_ 2 (by norm_num) 0 ?_
      · exact ((Measurable.measurable_eg _ _).comp measurable_snd).mul
          (hCode.comp (measurable_pi_iff.2 fun i => (Measurable.measurable_eg _ _).comp measurable_fst))
      · intro u a
        rw [abs_mul, mul_comm]
        exact mul_le_mul_of_nonneg_right (hCodeB _) (abs_nonneg _)
    · change Measurable (fun v : Row 2 => decode (eg v 0) (eg v 1)) ∧
        ContinuousAt (fun v : Row 2 => decode (eg v 0) (eg v 1))
          (fun j : Fin 2 => P.star 8 j)
      rw [hStar' (by decide : 1 ≤ 8) (by decide : 8 ≤ 9)]
      let f (v : Row 2) : ℝ × ℝ := (eg v 0, eg v 1)
      have hf : Continuous f := (continuous_eg 0).prodMk (continuous_eg 1)
      refine ⟨hDec.comp hf.measurable, ?_⟩
      have hf₀ : f 0 = (0,0) := by simp [f,eg]
      have hh : ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (f 0) := by
        rw [hf₀]; exact hDecC
      exact hh.comp hf.continuousAt

private lemma coded_first_scalar_cv (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hTent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) :
    let P := codedProgram code decode tent
    Conv Rate.FastRate (fun n W => P.emp (P.rows 9 n W) 0) 0 := by
  dsimp only
  let P := codedProgram code decode tent
  have hp (a : ℕ) : Measurable.PolyBounded (P.frozen 1 a) := by
    by_cases ha : a = 0
    · subst a
      rw [P.frozen_gate_eq 1 0 (by decide)]
      exact Measurable.PolyBounded.const _
    · rw [P.frozen_gate_outside 1 a (by omega)]
      exact Measurable.PolyBounded.const _
  -- Use the measurable master theorem at horizon one: later feedback has no effect
  -- on this initial column.
  have hm := coded_frozen_meas code decode tent hTent (by decide : 1 ≤ 9)
  have hPop : (∫ u : Row 1, u 0 ∂P.law 1) = 0 := by
    have hs := coded_initial_mean_zero code decode tent hTent (k := 1) le_rfl (by decide)
    have hc : 0 < count 3 P.stage 1 := by
      change 0 < count 3 (fun l => if l = 0 then 1 else 8) 1
      decide
    change P.star 1 0 = 0 at hs
    rw [star_eq_of_lt P hc] at hs
    exact hs
  intro ε hε
  have hpCoord : Measurable.PolyBounded (fun u : Row 1 => u 0) :=
    Measurable.polyBounded_eg 0
  have h := Measurable.netsor_measurable_master_rate (mat := P.mat) (tr := P.tr) (σ := 1) hm hp
      (measurable_pi_apply (0 : Fin 1)) hpCoord hε
  have hLaw : Measurable.limLaw P.mat P.tr 1 (P.frozen 1) 1 1 = P.law 1 := rfl
  rw [hLaw, hPop] at h
  have he (n : ℕ) (W : Draw 7 n) : P.emp (P.rows 9 n W) 0 =
      (∑ i, Programs.gvarsT P.mat P.tr 1 (P.frozen 1) n 1 W i 0) / n := by
    have hcnt : 0 < count 3 P.stage 1 := by
      change 0 < count 3 (fun l => if l = 0 then 1 else 8) 1
      decide
    rw [emp_rows_prefix P (by decide : 1 ≤ 9) W hcnt, emp_eq_of_lt P (P.rows 1 n W) hcnt]
    have hpref (i : Fin n) : P.rows 1 n W i 0 =
        Programs.gvarsT P.mat P.tr 1 (P.frozen 1) n 1 W i 0 := by
      have hφ : P.frozen 1 0 = (fun _ => 1) := by rw [P.frozen_gate_eq 1 0 (by decide)]; rfl
      rw [Measurable.gvarsT_eq_rowX, show (0 : Fin 1) = Fin.last 0 by rfl]
      let Y : GenX.InMap := Measurable.rowX 1 (P.frozen 1)
      have h₁ := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input (k := 0) W) i
      have h₂ := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) Y (k := 0) W) i
      have hh : P.input 0 (P.rows 0 n W) =
          Y 0 (GenX.gvarsT P.mat P.tr Y n 0 W) := by
        funext i
        have hpi : P.input 0 (P.rows 0 n W) i = 1 := by
          simp [P, Program.input, codedProgram]
        rw [hpi]
        simp [Y, Measurable.rowX, hφ]
      rw [hh] at h₁
      exact h₁.trans h₂.symm
    change (∑ i, P.rows 1 n W i 0) / n = _
    simp_rw [hpref]
  change Rate.FastRate (fun n => matsLaw 7 n {W | ε ≤ |P.emp (P.rows 9 n W) 0 - 0|})
  simp_rw [he]
  exact h

private lemma coded_second_scalar_cv (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCodeB : ∀ u, |code u| ≤ 2)
    (hTent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) :
    let P := codedProgram code decode tent
    Conv Rate.FastRate (fun n W => P.emp (P.rows 9 n W) 1) 0 := by
  dsimp only
  let P := codedProgram code decode tent
  have h := coded_first_scalar_cv code decode tent hTent
  intro ε hε
  refine (h (ε/2) (half_pos hε)).mono (fun n hn => measure_mono ?_)
  intro W hW
  have hbd : |P.emp (P.rows 9 n W) 1| ≤ 2 * |P.emp (P.rows 9 n W) 0| := by
    have hcnt : 1 < count 3 P.stage 9 := by
      change 1 < count 3 (fun l => if l = 0 then 1 else 8) 9
      decide
    rw [emp_eq_of_lt P (P.rows 9 n W) hcnt]
    let m := P.emp (P.rows 9 n W) 0
    let f (i : Fin n) := code (fun j => eg (read (P.rows 9 n W i) 8) (j.val+1))
    change |avg (fun i => m * f i)| ≤ 2 * |m|
    rw [avg_mul_const, abs_mul]
    have hL : |avg f| ≤ 2 := by
      unfold avg
      rw [abs_div, abs_of_nonneg (Nat.cast_nonneg n : (0 : ℝ) ≤ n), div_le_iff₀ (Nat.cast_pos.mpr hn)]
      exact (abs_sum_le_sum_abs _ _).trans ((sum_le_sum (fun i _ => hCodeB _)).trans_eq
        (by simp [nsmul_eq_mul, mul_comm]))
    exact (mul_le_mul_of_nonneg_left hL (abs_nonneg _)).trans_eq (mul_comm _ _)
  change ε ≤ |P.emp (P.rows 9 n W) 1 - 0| at hW
  change ε/2 ≤ |P.emp (P.rows 9 n W) 0 - 0|
  simp only [sub_zero] at hW ⊢
  linarith

/-- Once the decoded parameter has an eventual almost-sure envelope tending
to zero, all three executed registers converge at FastRate. -/
private lemma coded_scalarCv_of_decoder (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCodeB : ∀ u, |code u| ≤ 2)
    (hTent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2))
    (hDec₀ : decode 0 0 = 0)
    (hDec : let P := codedProgram code decode tent
      Conv Rate.FastRate (fun n W => decode (P.emp (P.rows 9 n W) 0) (P.emp (P.rows 9 n W) 1)) 0) :
    (codedProgram code decode tent).scalarCv Rate.FastRate 9 := by
  let P := codedProgram code decode tent
  have hStar (l : ℕ) : P.star 9 l = 0 := coded_centers code decode tent hTent hDec₀ (by decide) le_rfl l
  intro l hl
  change l < 3 at hl
  rw [hStar l]
  interval_cases l
  · exact coded_first_scalar_cv code decode tent hTent
  · exact coded_second_scalar_cv code decode tent hCodeB hTent
  · refine Rate.CvI.congr ?_ hDec
    intro n W
    have hcnt : 2 < count 3 P.stage 9 := by
      change 2 < count 3 (fun l => if l = 0 then 1 else 8) 9
      decide
    rw [emp_eq_of_lt P (P.rows 9 n W) hcnt]
    rfl


/-- The measurable classes of the width-n menu select the exact knot whenever
one class fires; at the center only large-width (small) knots can fire. -/
private lemma coded_registry (k : ℕ → ℕ) (A : (Σ n, Fin (k n)) → Set (ℝ × ℝ))
    (hA : ∀ i, MeasurableSet (A i)) (hdisj : Pairwise (fun i j => Disjoint (A i) (A j)))
    (hguard : ∀ i p, p ∈ A i → Real.exp (-(i.1 : ℝ)) < |p.1|)
    (knots : (Σ n, Fin (k n)) → ℝ) (U : ℕ → ℝ) (hU : Tendsto U atTop (𝓝 0))
    (hknots : ∀ i, |knots i| ≤ U i.1) :
    ∃ decode : ℝ → ℝ → ℝ, Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      (∀ i p, p ∈ A i → decode p.1 p.2 = knots i) ∧
      (∀ p, (∀ i, p ∉ A i) → decode p.1 p.2 = 0) := by
  let F (p : ℝ × ℝ) (i : Σ n, Fin (k n)) := (A i).indicator (fun _ => knots i) p
  let D (p : ℝ × ℝ) := ∑' i, F p i
  let decode (s t : ℝ) := D (s,t)
  have hzero (p : ℝ × ℝ) (hp : ∀ i, p ∉ A i) : D p = 0 := by
    change (∑' i, F p i) = 0
    simp [F, hp]
  have hEq (i : Σ n, Fin (k n)) (p : ℝ × ℝ) (hp : p ∈ A i) : D p = knots i := by
    unfold D
    rw [tsum_eq_single i]
    · exact Set.indicator_of_mem hp _
    · intro j hj
      apply Set.indicator_of_notMem
      exact fun h => Set.disjoint_left.mp (hdisj hj) h hp
  have h0 : D (0,0) = 0 := by
    apply hzero
    intro i hi
    have h := hguard i (0,0) hi
    simp only [Prod.fst, abs_zero] at h
    exact (not_lt_of_ge (Real.exp_pos _).le) h
  refine ⟨decode, ?_, ?_, h0, ?_, ?_⟩
  · change Measurable D
    exact Measurable.tsum fun i => measurable_const.indicator (hA i)
  · change ContinuousAt D (0,0)
    rw [Metric.continuousAt_iff]
    intro ε hε
    obtain ⟨N, hN⟩ := eventually_atTop.1 (hU.eventually (Iio_mem_nhds hε))
    refine ⟨Real.exp (-(N : ℝ)), Real.exp_pos _, fun p hp => ?_⟩
    have hm : |p.1| < Real.exp (-(N : ℝ)) := by
      have hle : dist p.1 (0 : ℝ) ≤ dist p (0,0) := by
        rw [Prod.dist_eq]; exact le_max_left _ _
      simpa [Real.dist_eq] using hle.trans_lt hp
    rw [h0, Real.dist_eq, sub_zero]
    by_cases hall : ∀ i, p ∉ A i
    · simpa [hzero p hall] using hε
    · push_neg at hall
      obtain ⟨i, hi⟩ := hall
      have hlarge : N ≤ i.1 := by
        by_contra! h
        have hlt : -(N : ℝ) ≤ -(i.1 : ℝ) := neg_le_neg (by exact_mod_cast h.le)
        exact (not_lt_of_ge ((Real.exp_le_exp.mpr hlt).trans (hguard i p hi).le)) hm
      rw [hEq i p hi]
      exact (hknots i).trans_lt (hN _ hlarge)
  · intro i p hp
    exact hEq i p hp
  · intro p hp
    exact hzero p hp

/-- Measurable finite-menu decoding, using only ordered sample images and
without selecting any inverse on the ambient real line. -/
private lemma coded_menu_decode {Ω : Type*} [TopologicalSpace Ω] [T1Space Ω]
    [MeasurableSpace Ω] [StandardBorelSpace Ω]
    (A : ℕ → Set Ω) (hA : TopologicalSpace.IsTopologicalBasis (Set.range A))
    (hAm : ∀ j, MeasurableSet (A j)) (key : Ω → ℝ) (hKey : Measurable key)
    (k : ℕ → ℕ) (good : ∀ n, Fin (k n) → ℝ × (Fin n → Ω) → Prop)
    (hg : ∀ n j, MeasurableSet {p | good n j p})
    (hgPerm : ∀ n j s (x : Fin n → Ω) (e : Equiv.Perm (Fin n)), good n j (s,x ∘ e) ↔ good n j (s,x))
    (knots : ∀ n, Fin (k n) → ℝ) (U : ℕ → ℝ) (hU : Tendsto U atTop (𝓝 0))
    (hU₀ : ∀ n, 0 ≤ U n) (hknots : ∀ n j, |knots n j| ≤ U n) :
    ∃ decode : ℝ → ℝ → ℝ, Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      ∀ n > 0, ∀ (s : ℝ) (x : Fin n → Ω), Function.Injective (key ∘ x) →
        let y := s * ((∑ i, repeatedCode A (x i)) / (n : ℝ))
        |decode s y| ≤ U n ∧ (Real.exp (-(n : ℝ)) < |s| → (∃ j, good n j (s,x)) →
          ∃ j, good n j (s,x) ∧ decode s y = knots n j) := by
  classical
  let space (n : ℕ) := ℝ × (Fin n → Ω)
  let D (n : ℕ) (j : Fin (k n)) : Set (space n) := {p |
    0 < n ∧ Real.exp (-(n : ℝ)) < |p.1| ∧ StrictMono (key ∘ p.2) ∧
      good n j p ∧ ∀ i < j, ¬ good n i p}
  let E (n : ℕ) (p : space n) : ℝ × ℝ := (p.1, p.1 * ((∑ i, repeatedCode A (p.2 i)) / (n : ℝ)))
  let R (i : Σ n, Fin (k n)) := E i.1 '' D i.1 i.2
  have hD (n : ℕ) (j : Fin (k n)) : MeasurableSet (D n j) := by
    have hK (i : Fin n) : Measurable (fun p : space n => key (p.2 i)) :=
      hKey.comp ((measurable_pi_apply i).comp measurable_snd)
    have hstrict : MeasurableSet {p : space n | StrictMono (key ∘ p.2)} := by
      have he : {p : space n | StrictMono (key ∘ p.2)} =
         ⋂ i : Fin n, ⋂ j : Fin n, {p | i < j → key (p.2 i) < key (p.2 j)} := by
        ext p
        simp [StrictMono]
      rw [he]
      apply MeasurableSet.iInter
      intro i
      apply MeasurableSet.iInter
      intro j
      by_cases h : i < j
      · simpa only [h, true_implies] using measurableSet_lt (hK i) (hK j)
      · simp [h]
    have hminimal : MeasurableSet {p : space n | ∀ i < j, ¬ good n i p} := by
      have he : {p : space n | ∀ i < j, ¬ good n i p} =
         ⋂ i : Fin (k n), {p | i < j → ¬ good n i p} := by
        ext p
        simp only [Set.mem_iInter, Set.mem_setOf_eq]
        rfl
      rw [he]
      apply MeasurableSet.iInter
      intro i
      by_cases hi : i < j
      · simp only [hi, true_implies]
        exact (hg n i).compl
      · simp [hi]
    exact (MeasurableSet.const _).inter ((measurableSet_lt measurable_const measurable_fst.abs).inter
      (hstrict.inter ((hg n j).inter hminimal)))
  have hR (i : Σ n, Fin (k n)) : MeasurableSet (R i) := by
    by_cases hn : 0 < i.1
    · unfold R
      simp only [E, ← mul_div_assoc]
      apply measurable_encoded_image A hA hAm key hn (hD _ _)
      intro p hp
      exact ⟨abs_pos.mp ((Real.exp_pos _).trans hp.2.1), hp.2.2.1⟩
    · have he : D i.1 i.2 = ∅ := by ext p; simp [D, hn]
      simp [R, he]
  have hW {n m : ℕ} {s : ℝ} (hn : 0 < n) (hm : 0 < m) (hs : s ≠ 0)
      (x : Fin n → Ω) (y : Fin m → Ω) (hx : Function.Injective (key ∘ x))
      (hy : Function.Injective (key ∘ y)) (hE : E n (s,x) = E m (s,y)) : n = m := by
    refine repeatedCode_width_eq A hA hn hm x y (Function.Injective.of_comp hx) (Function.Injective.of_comp hy) ?_
    exact (mul_right_inj' hs).mp (congrArg Prod.snd hE)
  have hdisj : Pairwise (fun i j : Σ n, Fin (k n) => Disjoint (R i) (R j)) := by
    rintro ⟨n,i⟩ ⟨m,j⟩ hij
    apply Set.disjoint_left.mpr
    rintro q ⟨⟨s,x⟩, hx, rfl⟩ ⟨⟨t,y⟩, hy, hE⟩
    have hst : t = s := congrArg Prod.fst hE
    subst t
    have hs := abs_pos.mp ((Real.exp_pos _).trans hx.2.1)
    have hn := hW hx.1 hy.1 hs x y hx.2.2.1.injective hy.2.2.1.injective hE.symm
    change n = m at hn
    subst m
    have hxy := repeatedCode_ordered_eq A hA key hx.1 x y hx.2.2.1 hy.2.2.1
      ((mul_right_inj' hs).mp (congrArg Prod.snd hE.symm))
    subst y
    rcases lt_trichotomy i j with h | h | h
    · exact hy.2.2.2.2 i h hx.2.2.2.1
    · exact hij (by subst j; rfl)
    · exact hx.2.2.2.2 j h hy.2.2.2.1
  have hguard (i : Σ n, Fin (k n)) (p : ℝ × ℝ) (hp : p ∈ R i) :
      Real.exp (-(i.1 : ℝ)) < |p.1| := by
    obtain ⟨⟨s,x⟩, hx, rfl⟩ := hp
    exact hx.2.1
  obtain ⟨decode, hm, hc, h₀, hEq, hz⟩ :=
    coded_registry k R hR hdisj hguard (fun i => knots i.1 i.2) U hU (fun i => hknots i.1 i.2)
  refine ⟨decode, hm, hc, h₀, fun n hn s x hx => ?_⟩
  dsimp only
  let q := E n (s,x)
  constructor
  · by_cases h : ∀ i, q ∉ R i
    · rw [hz q h, abs_zero]; exact hU₀ n
    · push_neg at h
      obtain ⟨⟨m,j⟩, hj⟩ := h
      have heq := hEq ⟨m,j⟩ q hj
      obtain ⟨⟨t,y⟩, hy, hE⟩ := hj
      have hst : t = s := congrArg Prod.fst hE
      subst t
      have hs := abs_pos.mp ((Real.exp_pos _).trans hy.2.1)
      have he := hW hn hy.1 hs x y hx hy.2.2.1.injective hE.symm
      change n = m at he
      subst m
      rw [heq]
      exact hknots n j
  · rintro hs ⟨j₀,hj₀⟩
    let J := univ.filter (fun j => good n j (s,x))
    have hJ : J.Nonempty := ⟨j₀, mem_filter.mpr ⟨mem_univ _, hj₀⟩⟩
    let j := J.min' hJ
    have hJ' : j ∈ J := J.min'_mem hJ
    have hj : good n j (s,x) := (mem_filter.mp hJ').2
    let e := Tuple.sort (key ∘ x)
    have he : StrictMono (key ∘ (x ∘ e)) :=
      (Tuple.monotone_sort (key ∘ x)).strictMono_of_injective (hx.comp e.injective)
    have hD' : (s, x ∘ e) ∈ D n j := by
      refine ⟨hn, hs, he, (hgPerm n j s x e).mpr hj, fun i hi h => ?_⟩
      exact (not_le_of_gt hi) (J.min'_le _ (mem_filter.mpr ⟨mem_univ _, (hgPerm n i s x e).mp h⟩))
    have hE : E n (s, x ∘ e) = q := by
      unfold E q
      congr 2
      change (∑ i, repeatedCode A (x (e i))) / (n : ℝ) = (∑ i, repeatedCode A (x i)) / (n : ℝ)
      rw [Equiv.sum_comp e (fun i => repeatedCode A (x i))]
    exact ⟨j, hj, hEq ⟨n,j⟩ q ⟨(s,x ∘ e), hD', hE⟩⟩


private def codedData (v : Row 8) : Row 7 := fun i => v ⟨i.val+1, by omega⟩
private def codedFeatures (v : Row 7) : Row 5 := fun i => v ⟨i.val, by omega⟩

private def codedRamp (s z : ℝ) : ℝ := max 0 (s^2 - |z|)

private def codedSpikeRms {n : ℕ} (s : ℝ) (z : Row n) : ℝ :=
  let w : Row n := fun i => codedRamp s (z i)
  let r : Row n := fun i => w i - avg w
  √(ip r r)

private def codedRecover {n : ℕ} (s : ℝ) (x : Fin n → Row 7) : Row n :=
  let z : Row n := fun i => x i 5
  let m := avg (fun i => codedRamp s (z i))
  let π := codedSpikeRms s z
  fun i => (x i 6 - (1+m) * z i) / π

private lemma codedEmp_zero {n k : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (hk : 1 ≤ k) (G : Fin n → Row k) :
    (codedProgram code decode tent).emp G 0 = avg (fun i => G i ⟨0, hk⟩) := by
  let P := codedProgram code decode tent
  change P.emp G 0 = _
  have hcnt : 0 < count 3 P.stage k :=
    P.lt_count_iff.mpr ⟨by decide, show P.stage 0 ≤ k from hk⟩
  rw [emp_eq_of_lt P G hcnt]
  change avg (fun i => eg (read (G i) 1) 0) = _
  rw [show (fun i => eg (read (G i) 1) 0) = (fun i => G i ⟨0,hk⟩) from funext fun i => by
    simp [read, eg, show 0 < k from hk]]

private lemma codedEmp_one {n : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (G : Fin n → Row 8) :
    (codedProgram code decode tent).emp G 1 =
      (avg fun i => G i 0) * avg (fun i => code (codedData (G i))) := by
  let P := codedProgram code decode tent
  change P.emp G 1 = _
  have hcnt : 1 < count 3 P.stage 8 := by
    change 1 < count 3 (fun j => if j = 0 then 1 else 8) 8
    decide
  rw [emp_eq_of_lt P G hcnt]
  change avg (fun i => P.emp G 0 * code (fun j : Fin 7 => eg (read (G i) 8) (j.val+1))) = _
  have hRead (u : Row 8) : (fun j : Fin 7 => eg (read u 8) (j.val+1)) = codedData u := by
    funext j
    have hj : j.val+1 < 8 := by omega
    simp [codedData, read, eg, hj]
  have hEmp : P.emp G 0 = avg (fun i => G i 0) := codedEmp_zero (by decide : 1 ≤ 8) G
  simp only [hRead, avg_mul_const, hEmp]

private lemma codedEmp_two {n : ℕ} {code : Row 7 → ℝ} {decode : ℝ → ℝ → ℝ}
    {tent : Row 5 → ℝ → ℝ} (G : Fin n → Row 8) :
    (codedProgram code decode tent).emp G 2 =
      decode (avg fun i => G i 0) ((avg fun i => G i 0) * avg (fun i => code (codedData (G i)))) := by
  let P := codedProgram code decode tent
  change P.emp G 2 = _
  have hcnt : 2 < count 3 P.stage 8 := by
    change 2 < count 3 (fun j => if j = 0 then 1 else 8) 8
    decide
  rw [emp_eq_of_lt P G hcnt]
  change decode (P.emp G 0) (P.emp G 1) = _
  rw [codedEmp_zero (by decide : 1 ≤ 8), codedEmp_one]
  rfl

private lemma coded_input_meas (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCode : Measurable code) (hDec : Measurable (fun x : ℝ × ℝ => decode x.1 x.2))
    (hTent : Continuous (fun x : Row 5 × ℝ => tent x.1 x.2)) :
    GenX.Meas (codedProgram code decode tent).input := by
  let P := codedProgram code decode tent
  intro n k
  by_cases hk₀ : k < 7
  · change Measurable (fun G : Fin n → Row k => fun i : Fin n =>
      if k < 9 then P.φ k (G i, fun l => P.emp G l) else 0)
    simp only [if_pos (show k < 9 by omega), P, codedProgram, hk₀, if_true]
    exact measurable_const
  · by_cases hk : k < 9
    · have he : k = 7 ∨ k = 8 := by omega
      rcases he with rfl | rfl
      · have h0 : Measurable (fun G : Fin n → Row 7 => P.emp G 0) := by
          have hEmp (G : Fin n → Row 7) : P.emp G 0 = avg (fun i => G i 0) :=
            codedEmp_zero (by decide : 1 ≤ 7) G
          simp_rw [hEmp]
          unfold avg
          fun_prop
        apply measurable_pi_iff.2
        intro i
        change Measurable (fun G : Fin n → Row 7 =>
          if 7 < 9 then P.φ 7 (G i, fun l => P.emp G l) else 0)
        simp only [if_pos (by decide : 7 < 9), coded_gate7 code decode tent]
        have hm : Measurable (fun G : Fin n → Row 7 => eg (G i) 6) :=
          (Measurable.measurable_eg _ _).comp (measurable_pi_apply i)
        have hθ (G : Fin n → Row 7) : eg (fun l : Fin (count 3 P.stage 7) => P.emp G l) 0 = P.emp G 0 := by
          rfl
        change Measurable (fun G : Fin n → Row 7 => 1 + max 0 ((P.emp G 0)^2 - |eg (G i) 6|))
        exact measurable_const.add (measurable_const.max ((h0.pow_const 2).sub hm.abs))
      · have h0 : Measurable (fun G : Fin n → Row 8 => avg (fun i => G i 0)) := by unfold avg; fun_prop
        have hc : Measurable (codedData : Row 8 → Row 7) :=
          measurable_pi_iff.2 fun j => measurable_pi_apply _
        have h1 : Measurable (fun G : Fin n → Row 8 => avg (fun i => code (codedData (G i)))) :=
          (Finset.measurable_sum _ fun i _ => hCode.comp (hc.comp (measurable_pi_apply i))).div_const _
        have h2 : Measurable (fun G : Fin n → Row 8 => P.emp G 2) := by
          have hp (G : Fin n → Row 8) : P.emp G 2 =
              decode (avg fun i => G i 0) ((avg fun i => G i 0) * avg (fun i => code (codedData (G i)))) :=
            codedEmp_two G
          simp_rw [hp]
          exact hDec.comp (h0.prodMk (h0.mul h1))
        apply measurable_pi_iff.2
        intro i
        change Measurable (fun G : Fin n → Row 8 =>
          if 8 < 9 then P.φ 8 (G i, fun l => P.emp G l) else 0)
        have hφ : P.φ 8 = (fun v => tent (codedFeatures (codedData v.1)) (eg v.2 2)) := by
          funext v
          simp only [P, codedProgram, show ¬ (8 : ℕ) < 7 by decide, show (8 : ℕ) ≠ 7 by decide, if_false]
          congr 1
          funext j
          have hj : j.val + 1 < 8 := by omega
          simp [codedFeatures, codedData, eg, hj]
        have hθ (G : Fin n → Row 8) : eg (fun l : Fin (count 3 P.stage 8) => P.emp G l) 2 = P.emp G 2 := by
          rfl
        simp only [if_pos (by decide : 8 < 9), hφ, hθ]
        have hfeat : Measurable (codedFeatures : Row 7 → Row 5) :=
          measurable_pi_iff.2 fun i => measurable_pi_apply _
        have hu : Measurable (fun G : Fin n → Row 8 => codedFeatures (codedData (G i))) :=
          hfeat.comp (hc.comp (measurable_pi_apply i))
        exact hTent.measurable.comp (hu.prodMk h2)
    · change Measurable (fun G : Fin n → Row k => fun i : Fin n =>
        if k < 9 then P.φ k (G i, fun l => P.emp G l) else 0)
      simp only [if_neg hk]
      exact measurable_const


/-- A unit mean contributes exactly one to the finite average. -/
private lemma avg_add_one_of_width {n : ℕ} (hn : n ≠ 0) (w : Row n) :
    avg (fun i => 1 + w i) = 1 + avg w := by
  rw [avg_add]
  congr 1
  have h : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  simp [avg, nsmul_eq_mul, h]

private lemma coded_prefix_replay (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    {n : ℕ} (hn : n ≠ 0) (E : Fin n → Row 8) :
    let P := codedProgram code decode tent
    let F := initCol E
    let z := lastCol F
    let s := avg (fun i => F i 0)
    let w : Row n := fun i => codedRamp s (z i)
    let π := codedSpikeRms s z
    GenX.resGen P.mat P.tr P.input 8 E = (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
      ((1+avg w) * z i + π * lastCol E i)) ∧
    GenX.ansS P.mat P.tr P.input 8 E = (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
      ((if π = 0 then 0 else lastCol E) i)) := by
  dsimp only
  let P := codedProgram code decode tent
  let F := initCol E
  let z := lastCol F
  let s := avg (fun i => F i 0)
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  have h₀ : ∀ t < 7, ∀ u < t, cls P.mat P.tr u ≠ cls P.mat P.tr t := by
    intro t ht u hu
    interval_cases t <;> interval_cases u <;> simp [P, codedProgram, cls]
  have h₁ : ∀ t < 7, ∀ u < t, cls P.mat P.tr u ≠ oppClass P.mat P.tr t := by
    intro t ht u hu
    interval_cases t <;> interval_cases u <;> simp [P, codedProgram, cls, oppClass, bClass, fClass]
  have hInput : ∀ k < 7, ∀ G : Fin n → Row k, P.input k G = fun _ => 1 := by
    intro k hk G
    funext i
    simp [Program.input, P, codedProgram, hk, show k < 9 by omega]
  have hF := resGen_all_fresh P.mat P.tr P.input hn h₀ h₁ hInput F
  have hcl : cls P.mat P.tr 6 = cls P.mat P.tr 7 := by simp [P, codedProgram, cls]
  have hop : ∀ j < 7, cls P.mat P.tr j ≠ oppClass P.mat P.tr 7 := by
    intro j hj
    interval_cases j <;> simp [P, codedProgram, cls, oppClass, bClass, fClass]
  have hAns := replay_repeat_last P.mat P.tr P.input hn hcl (h₀ 6 (by decide))
    (h₁ 6 (by decide)) hop (hInput 6 (by decide)) E hF
  have hgate : P.input 7 F = fun i => 1 + w i := by
    funext i
    change 1 + codedRamp (P.emp F 0) (F i 6) = _
    rw [codedEmp_zero (by decide : 1 ≤ 7)]
    rfl
  have hmean : avg (P.input 7 F) = 1 + avg w := by rw [hgate, avg_add_one_of_width hn]
  have hπ : √(ip (fun i => P.input 7 F i - avg (P.input 7 F))
      (fun i => P.input 7 F i - avg (P.input 7 F))) = π := by
    rw [hmean, hgate]
    simp only [add_sub_add_left_eq_sub]
    rfl
  dsimp only at hAns
  rw [hπ, hmean] at hAns
  refine ⟨?_, hAns.2⟩
  rw [StableDeg.resGen_succ, hF.1]
  change (fun i => Fin.snoc (α := fun _ => ℝ) (F i)
    (GenX.newCoord P.mat P.tr P.input F (GenX.colOf (GenX.ansS P.mat P.tr P.input 8 E)) i)) = _
  have hlast := hAns.1
  rw [StableDeg.resGen_succ, GenX.colOf_snoc_last, hF.1] at hlast
  rw [hlast]
  rfl

private lemma coded_final_replay (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    {n : ℕ} (hn : n ≠ 0) (E : Fin n → Row 9) :
    let P := codedProgram code decode tent
    let F := initCol (initCol E)
    let s := avg (fun i => F i 0)
    let z := lastCol F
    let a := lastCol (initCol E)
    let ξ := lastCol E
    let w : Row n := fun i => codedRamp s (z i)
    let π := codedSpikeRms s z
    let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
    let Y := P.input 8 G
    let β := √(ip Y Y)
    let q : Row n := fun i => (w i - avg w) / π
    0 < π →
    (∀ i, codedData (G i) 5 = z i ∧ codedRecover s (fun j => codedData (G j)) i = a i ∧
      codedFeatures (codedData (G i)) = (fun j => F i ⟨j.val+1, by omega⟩)) ∧
    (0 < β → GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 =
      fun i => ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)) := by
  dsimp only
  let P := codedProgram code decode tent
  let F := initCol (initCol E)
  let s := avg (fun i => F i 0)
  let z := lastCol F
  let a := lastCol (initCol E)
  let ξ := lastCol E
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
  let Y := P.input 8 G
  let β := √(ip Y Y)
  let q : Row n := fun i => (w i - avg w) / π
  change 0 < π → _
  intro hπ
  obtain ⟨hG,hA⟩ := coded_prefix_replay code decode tent hn (initCol E)
  have hZ (i : Fin n) : codedData (G i) 5 = z i := by
    change G i 6 = z i
    rw [show G = _ from hG]
    change Fin.snoc (α := fun _ => ℝ) (F i) _ ((6 : Fin 7).castSucc) = z i
    rw [Fin.snoc_castSucc]
    rfl
  have hLast (i : Fin n) : codedData (G i) 6 = (1+avg w)*z i + π*a i := by
    change G i (Fin.last 7) = _
    rw [show G = _ from hG]
    exact Fin.snoc_last _ _
  have hRecovered (i : Fin n) : codedRecover s (fun j => codedData (G j)) i = a i := by
    unfold codedRecover
    simp_rw [hZ, hLast]
    change ((1+avg w)*z i + π*a i - (1+avg w)*z i) / π = _
    field_simp [hπ.ne']
    ring
  have hFeat (i : Fin n) : codedFeatures (codedData (G i)) =
      (fun j => F i ⟨j.val+1, by omega⟩) := by
    funext j
    rw [show G = _ from hG]
    change Fin.snoc (α := fun _ => ℝ) (F i) _ (Fin.castSucc ⟨j.val+1, by omega⟩) = _
    exact Fin.snoc_castSucc _ _ _
  refine ⟨fun i => ⟨hZ i, hRecovered i, hFeat i⟩, ?_⟩
  intro hβ
  let c := cls P.mat P.tr
  let x := GenX.xin P.input G
  have hSame : ∀ j < 8, c j ≠ c 8 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls]
  have hOther : ∀ j < 6, c j ≠ oppClass P.mat P.tr 8 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have hc₀ : c 6 = oppClass P.mat P.tr 8 := by simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have hc₁ : c 7 = oppClass P.mat P.tr 8 := by simp [c, P, codedProgram, cls, oppClass, bClass, fClass]
  have ha₀ : GenX.colOf (GenX.ansS P.mat P.tr P.input 8 (initCol E)) 6 = z := by
    rw [hA, GenX.colOf_snoc_lt _ _ (by decide : 6 < 7)]
    rfl
  have ha₁ : GenX.colOf (GenX.ansS P.mat P.tr P.input 8 (initCol E)) 7 = a := by
    rw [hA, GenX.colOf_snoc_last, if_neg hπ.ne']
  have hx₀ : x 6 = fun _ => 1 := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 6 ≤ 8)]
    funext i
    rfl
  have hx₁ : x 7 = fun i => 1+w i := by
    unfold x GenX.xin
    rw [dite_eq_left (by decide : 7 ≤ 8)]
    have hinit : (fun i (j : Fin 7) => G i (Fin.castLE (by decide : 7 ≤ 8) j)) = F := by
      rw [show G = _ from hG]
      funext i j
      exact Fin.snoc_castSucc _ _ j
    rw [hinit]
    funext i
    change 1 + codedRamp (P.emp F 0) (F i 6) = _
    rw [codedEmp_zero (by decide : 1 ≤ 7)]
    rfl
  have hf : ∀ j < 6, c j ≠ c 6 := by
    intro j hj
    interval_cases j <;> simp [c, P, codedProgram, cls]
  have hcls : c 6 = c 7 := by simp [c, P, codedProgram, cls]
  have hd₀ := (fresh_const_residual c x hn hf hx₀).2.2
  have hd₁ : gsDir c x 7 = q := by
    have hR := (last_repeat_residual c x hn hcls hf hx₀).2
    rw [hx₁, avg_add_one_of_width hn] at hR
    simp only [add_sub_add_left_eq_sub] at hR
    rw [gsDir_eq, gsNrm, hR]
    funext i
    change π⁻¹ * (w i-avg w) = (w i-avg w) / π
    ring
  exact replay_flip_last_two P.mat P.tr P.input E z a q hSame hOther hc₀ hc₁ ha₀ ha₁ hd₀ hd₁ hβ


/-- The centered energy of a bump supported on a single row. -/
private lemma single_row_centered_energy {n : ℕ} (hn : 0 < n) (i : Fin n) {B : ℝ} :
    let w : Row n := fun j => if j = i then B else 0
    let q : Row n := fun j => w j - avg w
    avg w = B / n ∧ ip q q = B ^ 2 * ((n : ℝ) - 1) / n^2 := by
  dsimp only
  let w : Row n := fun j => if j = i then B else 0
  let q : Row n := fun j => w j - avg w
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hm : avg w = B / n := by simp [avg, w]
  refine ⟨hm, ?_⟩
  change (∑ j, q j * q j) / n = _
  have he : (∑ j, q j * q j) = (B - B/n)^2 + (n-1 : ℕ) • ((B/n)^2) := by
    rw [← Finset.sum_erase_add _ _ (Finset.mem_univ i)]
    have hh : ∑ j ∈ Finset.univ.erase i, q j * q j = (n-1 : ℕ) • ((B/n)^2) := by
      calc
        _ = ∑ _j ∈ (Finset.univ : Finset (Fin n)).erase i, (B/n)^2 := by
          apply Finset.sum_congr rfl
          intro j hj
          simp [q, w, hm, (Finset.mem_erase.mp hj).1, pow_two]
        _ = _ := by simp
    rw [hh]
    simp [q, w, hm, pow_two, add_comm]
  rw [he, nsmul_eq_mul, Nat.cast_sub hn]
  push_cast
  field_simp
  ring

private lemma single_row_rms {n : ℕ} (hn : 1 < n) (i : Fin n) {B : ℝ} (hB : 0 < B) :
    let w : Row n := fun j => if j = i then B else 0
    let q : Row n := fun j => w j - avg w
    √(ip q q) = B * √((n : ℝ)-1) / n := by
  dsimp only
  obtain ⟨_, h⟩ := single_row_centered_energy (by omega : 0 < n) i (B := B)
  dsimp only at h
  have hn' : (1 : ℝ) ≤ n := by exact_mod_cast (show 1 ≤ n by omega)
  rw [h, Real.sqrt_div (mul_nonneg (sq_nonneg B) (sub_nonneg.mpr hn')), Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hB.le,
    Real.sqrt_sq (Nat.cast_nonneg n)]

/-- A single supported ramp yields a coherent direction of order sqrt(n)
on that row while its L1 projection remains small. -/
private lemma coded_spike_output_lower
    {n : ℕ} (hn : 1 < n) (i : Fin n) (z a ξ Y : Row n)
    {r d T : ℝ} (hr : 0 < r) (hd : 0 < d) (hT : 0 ≤ T)
    (hξ : ∀ j, |ξ j| ≤ T) (hz : ∀ j, |z j| ≤ T)
    (hY : ∀ j, |Y j| ≤ r) (ha : d*r ≤ ip a Y)
    (hproj : 2*T / √((n : ℝ)-1) ≤ d/2) :
    let w : Row n := fun j => if j = i then 1 else 0
    let π := √(ip (fun j => w j - avg w) (fun j => w j - avg w))
    let q : Row n := fun j => (w j - avg w)/π
    let β := √(ip Y Y)
    d*r*√((n : ℝ)-1)/4 - 3*T*r ≤
      |ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)| := by
  dsimp only
  let w : Row n := fun j => if j = i then 1 else 0
  let π := √(ip (fun j => w j - avg w) (fun j => w j - avg w))
  let q : Row n := fun j => (w j - avg w)/π
  let β := √(ip Y Y)
  change _ ≤ |ip z Y + (ip a Y - β * ip q ξ) * q i + β * (ξ i - avg ξ)|
  have hn' : (0 : ℝ) < n := by positivity
  have hn₁ : (2 : ℝ) ≤ n := by exact_mod_cast (show 2 ≤ n by omega)
  have hm : avg w = 1 / (n : ℝ) := (single_row_centered_energy (by omega) i (B := 1)).1
  have hπ' : π = √((n : ℝ)-1) / n := by
    simpa only [one_mul] using single_row_rms hn i (show (0 : ℝ) < 1 by norm_num)
  have hS : 0 < √((n : ℝ)-1) := Real.sqrt_pos_of_pos (by linarith)
  have hπ : 0 < π := hπ'.symm ▸ div_pos hS hn'
  have hβ : β ≤ r := by
    apply Real.sqrt_le_iff.mpr
    refine ⟨hr.le, ?_⟩
    have hh (j : Fin n) : Y j * Y j ≤ r^2 := by
      rw [← pow_two, ← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hY j) 2
    change avg (fun j => Y j * Y j) ≤ _
    refine (avg_le_avg hh).trans ?_
    rw [show (fun _ : Fin n => r^2) = (fun _ => r^2*1) by simp, avg_mul_const]
    exact (mul_le_mul_of_nonneg_left avg_one_le_one (sq_nonneg r)).trans_eq (mul_one _)
  have hY' : |ip z Y| ≤ T*r := by
    unfold ip
    rw [abs_div, abs_of_pos hn', div_le_iff₀ hn']
    refine (abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ _j : Fin n, T*r := sum_le_sum fun j _ => by
        rw [abs_mul]
        exact mul_le_mul (hz j) (hY j) (abs_nonneg _) hT
      _ = _ := by simp [nsmul_eq_mul, mul_comm, mul_left_comm]
  have hM : avg w ≤ 1/2 := by
    rw [hm]
    exact div_le_div_of_nonneg_left zero_le_one (by norm_num) hn₁
  have hD : d*r/2 ≤ ip a Y - β * (T * (2 * avg w / π)) := by
    have hratio : T * (2 * avg w / π) = 2*T / √((n : ℝ)-1) := by
      rw [hm, hπ']; field_simp [hn'.ne', hS.ne'] <;> ring
    rw [hratio]
    have h := mul_le_mul hβ hproj (by positivity : 0 ≤ 2*T/√((n : ℝ)-1)) hr.le
    linarith only [h, ha]
  have hL := active_spike_coordinate w ξ (b := ip z Y) (by omega : 0 < n)
    (fun j => by dsimp [w]; split_ifs <;> norm_num) hπ hT hξ hM (Real.sqrt_nonneg _)
    (show 0 ≤ d*r/2 by positivity) hD i (by simp [w])
  refine le_trans ?_ hL
  have he : d*r/2/(2*π) ≥ d*r*√((n : ℝ)-1)/4 := by
    have hp : √((n : ℝ)-1) * π ≤ 1 := by
      rw [hπ', ← mul_div_assoc, ← pow_two,
        Real.sq_sqrt (show 0 ≤ (n : ℝ)-1 by linarith)]
      exact (div_le_iff₀ hn').2 (by linarith)
    apply (le_div_iff₀ (show 0 < 2*π by positivity)).2
    have h := mul_le_mul_of_nonneg_left hp (show 0 ≤ d*r/2 by positivity)
    convert h using 1
    · ring
    · ring
  have hE := add_le_add hY' (mul_le_mul_of_nonneg_right hβ (by positivity : 0 ≤ 2*T))
  linarith only [he, hE]


/-- Close pairs can spoil at most that many of the positive innovation hits. -/
private lemma many_isolated_hits {n d : ℕ} (hn : 0 < n) (u : Fin n → Row d)
    (a : Row n) {b r : ℝ} (hb : 0 < b)
    (hPos : 3*b ≤ avg (fun i => if 1 ≤ a i then (1 : ℝ) else 0))
    (hClose : (avg fun i => ∑ j ∈ univ.erase i,
      if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0) ≤ b) :
    ∃ I : Finset (Fin n), 2*b ≤ (I.card : ℝ) / n ∧
      (∀ i ∈ I, 1 ≤ a i) ∧ (∀ i, a i ≤ 0 → ∀ j ∈ I, 2*r ≤ ‖u i-u j‖) := by
  classical
  let I := univ.filter fun i => 1 ≤ a i ∧ ∀ j ≠ i, 2*r < ‖u i-u j‖
  have hI (i : Fin n) (hi : i ∈ I) : 1 ≤ a i ∧ ∀ j ≠ i, 2*r < ‖u i-u j‖ :=
    (mem_filter.mp hi).2
  have hh (i : Fin n) : (if 1 ≤ a i then (1 : ℝ) else 0) ≤
      (if i ∈ I then 1 else 0) + ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0 := by
    have hnon : (0 : ℝ) ≤ ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0 :=
      sum_nonneg fun j _ => by split_ifs <;> norm_num
    by_cases hi : i ∈ I
    · rw [if_pos hi, if_pos (hI i hi).1]
      exact le_add_of_nonneg_right hnon
    · rw [if_neg hi, zero_add]
      by_cases hp : 1 ≤ a i
      · rw [if_pos hp]
        have hex : ∃ j, j ≠ i ∧ ‖u i-u j‖ ≤ 2*r := by
          by_contra! h
          exact hi (mem_filter.mpr ⟨mem_univ i, hp, fun j hj => h j hj⟩)
        obtain ⟨j,hj,hj'⟩ := hex
        have he := single_le_sum (s := univ.erase i)
          (f := fun j => if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0)
          (fun j _ => by split_ifs <;> norm_num) (mem_erase.mpr ⟨hj,mem_univ _⟩)
        simpa only [if_pos hj'] using he
      · rw [if_neg hp]
        exact hnon
  have ha := avg_le_avg hh
  rw [avg_add] at ha
  have hCard : avg (fun i : Fin n => if i ∈ I then (1 : ℝ) else 0) = I.card / n := by
    rw [avg, Finset.sum_boole]
    congr 2
    simp [Finset.filter_mem_eq_inter, Finset.univ_inter]
  rw [hCard] at ha
  refine ⟨I, by linarith only [ha, hPos, hClose], fun i hi => (hI i hi).1, ?_⟩
  intro i hi j hj
  have hne : i ≠ j := by intro h; subst i; linarith only [hi, (hI j hj).1]
  exact (hI j hj).2 i hne |>.le.trans_eq (norm_sub_rev _ _)

/-- A compact Gaussian row box has a finite menu of uniformly bounded,
Lipschitz tents, with a measurable decoder choosing a template that aligns
whenever the positive-hit and close-pair statistics are favorable. -/
private lemma coded_menu_functions {b c : ℝ} (hb : 0 < b) (hc : 0 < c) (hc₁ : c ≤ 1) :
    let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
    let r (n : ℕ) := c * U (n+1)
    let T (n : ℕ) := (n : ℝ)^(1/100:ℝ)
    ∃ (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      Measurable code ∧ (∀ u, |code u| ≤ 2) ∧
      Measurable (fun p : ℝ × ℝ => decode p.1 p.2) ∧
      ContinuousAt (fun p : ℝ × ℝ => decode p.1 p.2) (0,0) ∧ decode 0 0 = 0 ∧
      Continuous (fun p : Row 5 × ℝ => tent p.1 p.2) ∧
      (∀ u v s, |tent u s - tent v s| ≤ ‖u-v‖) ∧ (∀ u s, |tent u s| ≤ |s|) ∧
      ∀ n > 0, ∀ (s : ℝ) (u : Fin n → Row 7), Function.Injective (fun i => u i 0) →
        let v : Fin n → Row 5 := fun i => codedFeatures (u i)
        let a := codedRecover s u
        let p := decode s (s * avg (fun i => code (u i)))
        |p| ≤ U n ∧
        (Real.exp (-(n : ℝ)) < |s| → (∀ i, ‖v i‖ ≤ T n) →
          3*b ≤ (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) →
          (avg fun i => ∑ j ∈ univ.erase i, if ‖v i-v j‖ ≤ 2*r n then (1 : ℝ) else 0) ≤ b →
          (∀ i, 0 ≤ tent (v i) p ∧ tent (v i) p ≤ r n) ∧ b*r n ≤ ip a (fun i => tent (v i) p)) := by
  dsimp only
  classical
  let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
  let r (n : ℕ) := c * U (n+1)
  let T (n : ℕ) := (n : ℝ)^(1/100:ℝ)
  have hU₀ (n : ℕ) : 0 < U n := Real.rpow_pos_of_pos (by positivity) _
  have hr (n : ℕ) : 0 < r n := mul_pos hc (hU₀ _)
  have hUL : Tendsto U atTop (𝓝 0) := by
    have hcast : Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
    exact (tendsto_rpow_neg_atTop (by norm_num : 0 < (1/5:ℝ))).comp hcast
  have hUM : StrictAnti U := by
    intro m n h
    apply Real.rpow_lt_rpow_of_neg (by positivity) _ (by norm_num : -(1/5:ℝ) < 0)
    exact_mod_cast Nat.succ_lt_succ h
  choose N hN using fun n => row_finite_net (d := 5) (T n) (half_pos (hr n))
  let C (n : ℕ) := (N n).powerset
  let k (n : ℕ) := Fintype.card (C n)
  let e (n : ℕ) : Fin (k n) ≃ (C n) := (Fintype.equivFin (C n)).symm
  let f (n : ℕ) (j : Fin (k n)) : Row 5 → ℝ := positiveTent (r n) (e n j).1
  have hfB (n : ℕ) (j : Fin (k n)) (u : Row 5) : 0 ≤ f n j u ∧ f n j u ≤ U (n+1) :=
    ⟨positiveTent_nonneg _ _ _, (positiveTent_le (hr n).le _ _).trans
      (mul_le_of_le_one_left (hU₀ _).le hc₁)⟩
  obtain ⟨tent, knots, hTent, hTentLip, hTentB, hK⟩ :=
    decreasing_tent_windows k U hUM hU₀ hUL f (fun n j => positiveTent_continuous _ _)
      hfB (fun n j => positiveTent_lip _ _)
  obtain ⟨A, hA⟩ := TopologicalSpace.exists_seq_basis (Row 7)
  have hAm (j : ℕ) : MeasurableSet (A j) := (hA.isOpen ⟨j, rfl⟩).measurableSet
  let code := repeatedCode A
  let score (n : ℕ) (j : Fin (k n)) (p : ℝ × (Fin n → Row 7)) :=
    ip (codedRecover p.1 p.2) (fun i => f n j (codedFeatures (p.2 i)))
  let good (n : ℕ) (j : Fin (k n)) (p : ℝ × (Fin n → Row 7)) := b*r n ≤ score n j p
  have hCfeat : Continuous codedFeatures := continuous_pi (fun _ => continuous_apply _)
  have hCrec (n : ℕ) : Measurable (fun p : ℝ × (Fin n → Row 7) => codedRecover p.1 p.2) := by
    unfold codedRecover codedSpikeRms codedRamp avg ip
    fun_prop
  have hScore (n : ℕ) (j : Fin (k n)) : Measurable (score n j) := by
    unfold score ip
    apply Measurable.div_const
    apply Finset.measurable_sum
    intro i _
    have hA := (measurable_pi_apply i).comp (hCrec n)
    have hEval : Measurable (fun p : ℝ × (Fin n → Row 7) => p.2 i) :=
      (measurable_pi_apply i).comp measurable_snd
    have hF := (positiveTent_continuous (r n) (e n j).1).measurable.comp
      (hCfeat.measurable.comp hEval)
    exact hA.mul hF
  have hPerm (n : ℕ) (j : Fin (k n)) (s : ℝ) (v : Fin n → Row 7) (p : Equiv.Perm (Fin n)) :
      good n j (s,v ∘ p) ↔ good n j (s,v) := by
    have hm (z : Row n) : avg (z ∘ p) = avg z := by
      unfold avg
      rw [← Equiv.sum_comp p z]
      rfl
    have hpi (x y : Row n) : ip (x ∘ p) (y ∘ p) = ip x y := by
      unfold ip
      congr 1
      simpa [Function.comp_def] using Equiv.sum_comp p (fun i => x i * y i)
    let w : Row n := fun i => codedRamp s (v i 5)
    have hmean : (avg fun i => codedRamp s ((v ∘ p) i 5)) = avg w := hm w
    let r₀ : Row n := fun i => w i - avg w
    have he : (fun i => codedRamp s ((v ∘ p) i 5) - avg w) = r₀ ∘ p := rfl
    have hrec : codedRecover s (v ∘ p) = codedRecover s v ∘ p := by
      unfold codedRecover codedSpikeRms
      dsimp only
      rw [hmean, he, hpi r₀ r₀]
      rfl
    change b*r n ≤ ip (codedRecover s (v ∘ p)) (fun i => f n j (codedFeatures ((v ∘ p) i))) ↔
      b*r n ≤ ip (codedRecover s v) (fun i => f n j (codedFeatures (v i)))
    rw [hrec]
    exact congrArg (fun t : ℝ => b*r n ≤ t) (hpi (codedRecover s v) (fun i => f n j (codedFeatures (v i)))) |>.to_iff
  obtain ⟨decode, hDec, hDecC, hDec₀, hDecExact⟩ :=
    coded_menu_decode A hA hAm (fun v : Row 7 => v 0) (measurable_pi_apply 0)
      k good (fun n j => measurableSet_le measurable_const (hScore n j)) hPerm knots U hUL
      (fun n => (hU₀ n).le) (fun n j => by
        rw [abs_of_pos ((hU₀ _).trans (hK n j).1)]
        exact (hK n j).2.1.le)
  refine ⟨code,decode,tent,repeatedCode_measurable A hAm,fun u => ?_,hDec,hDecC,hDec₀,
    hTent,hTentLip,fun u s => ?_,fun n hn s u hinj => ?_⟩
  · have h := repeatedCode_bounds A u
    simpa only [code, abs_of_nonneg h.1] using h.2
  · exact (abs_of_nonneg (hTentB u s).1).trans_le (hTentB u s).2
  · let p := decode s (s * avg (fun i => code (u i)))
    let v (i : Fin n) := codedFeatures (u i)
    let a := codedRecover s u
    have hd := hDecExact n hn s u hinj
    refine ⟨hd.1, fun hs hv hpos hclose => ?_⟩
    obtain ⟨I,hI,hIpos,hsep⟩ := many_isolated_hits hn v a hb hpos hclose
    obtain ⟨S,hS,hval⟩ := net_tent_alignment (hr n) (N n) v a I
      (fun i => hN n _ (hv i)) hIpos hsep
    let j : Fin (k n) := e n |>.symm ⟨S, mem_powerset.mpr hS⟩
    have he : (e n j).1 = S := congrArg Subtype.val ((e n).apply_symm_apply _)
    have hg : good n j (s,u) := by
      change b*r n ≤ ip a (fun i => positiveTent (r n) (e n j).1 (v i))
      rw [he]
      refine le_trans ?_ hval
      rw [mul_div_assoc]
      have h := mul_le_mul_of_nonneg_left hI (half_pos (hr n)).le
      linarith only [h]
    obtain ⟨j',hgood,hDec_j⟩ := hd.2 hs ⟨j,hg⟩
    have heval (i : Fin n) : tent (v i) p = f n j' (v i) := by
      change tent (v i) (decode s (s * ((∑ i, repeatedCode A (u i)) / (n : ℝ)))) = _
      rw [hDec_j, (hK n j').2.2]
    refine ⟨fun i => ?_, ?_⟩
    · rw [heval]
      exact ⟨positiveTent_nonneg _ _ _, positiveTent_le (hr n).le _ _⟩
    · change b*r n ≤ ip a (fun i => tent (v i) p)
      rw [show (fun i => tent (v i) p) = fun i => f n j' (v i) from funext heval]
      exact hgood


/-- Polynomial width exponents for the aligned single-spike row. -/
private lemma coded_scale_comparison {b c : ℝ} (hb : 0 < b) (hc : 0 < c) :
    ∀ᶠ n : ℕ in atTop,
      let T := (n : ℝ)^(1/100:ℝ)
      let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
      2 ≤ n ∧ 2*T / √((n:ℝ)-1) ≤ b/2 ∧
      (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ b*r*√((n:ℝ)-1)/4 - 3*T*r := by
  have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have hpow : ∀ᶠ n : ℕ in atTop, (n : ℝ)^(-(49/100:ℝ)) ≤ b/48 :=
    ((tendsto_rpow_neg_atTop (by norm_num : 0 < (49/100:ℝ))).comp hcast).eventually
      (Iic_mem_nhds (by positivity))
  filter_upwards [eventually_ge_atTop (2:ℕ), hpow] with n hn hp
  dsimp only
  let T := (n : ℝ)^(1/100:ℝ)
  let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
  have hn₂ : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have hn' : (0 : ℝ) < n := by linarith
  have hS : 0 < √((n : ℝ)-1) := Real.sqrt_pos_of_pos (by linarith)
  have hs : √(n : ℝ)/2 ≤ √((n : ℝ)-1) := by
    apply (Real.le_sqrt (by positivity) (by linarith)).2
    rw [div_pow, Real.sq_sqrt hn'.le]
    linarith
  have ht : T ≤ (b/48) * √(n : ℝ) := by
    have he : T = (n : ℝ)^(-(49/100:ℝ)) * √(n : ℝ) := by
      rw [Real.sqrt_eq_rpow, ← Real.rpow_add hn']
      norm_num [T]
    exact he.le.trans (mul_le_mul_of_nonneg_right hp (Real.sqrt_nonneg _))
  have hpr : 2*T / √((n:ℝ)-1) ≤ b/2 := by
    apply (div_le_iff₀ hS).2
    have h := mul_le_mul_of_nonneg_left hs (half_pos hb).le
    nlinarith only [h, ht, mul_pos hb (Real.sqrt_pos_of_pos hn')]
  have hr : (c/2)*(n : ℝ)^(-(1/5:ℝ)) ≤ r := by
    have hN : ((n + 2 : ℕ) : ℝ) ≤ 2*(n : ℝ) := by push_cast; linarith
    have hN' : 0 < ((n+2:ℕ):ℝ) := by positivity
    have hP := Real.rpow_le_rpow_of_nonpos hN' hN (by norm_num : -(1/5:ℝ) ≤ 0)
    rw [Real.mul_rpow (by norm_num : (0:ℝ) ≤ 2) hn'.le] at hP
    have h2 := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1:ℝ) ≤ 2)
      (by norm_num : (-1:ℝ) ≤ -(1/5:ℝ))
    rw [Real.rpow_neg_one] at h2
    have hh := mul_le_mul_of_nonneg_right h2 (Real.rpow_nonneg hn'.le (-(1/5:ℝ)))
    calc
      _ = c * ((2 : ℝ)⁻¹ * (n : ℝ)^(-(1/5:ℝ))) := by ring
      _ ≤ r := mul_le_mul_of_nonneg_left (hh.trans hP) hc.le
  change 2 ≤ n ∧ 2*T / √((n:ℝ)-1) ≤ b/2 ∧ _ ≤ b*r*√((n:ℝ)-1)/4 - 3*T*r
  refine ⟨hn,hpr, ?_⟩
  have hr₀ : 0 ≤ r := by dsimp [r]; positivity
  have he : (b*c/32)*(n : ℝ)^(3/10:ℝ) =
      (b/16)*√(n:ℝ)*((c/2)*(n : ℝ)^(-(1/5:ℝ))) := by
    rw [Real.sqrt_eq_rpow]
    rw [show ∀ x y : ℝ, b/16*x*(c/2*y) = (b*c/32)*(x*y) by intros; ring,
      ← Real.rpow_add hn']
    congr 1
    norm_num
  rw [he]
  refine (mul_le_mul_of_nonneg_left hr (by positivity)).trans ?_
  have h₁ := mul_le_mul_of_nonneg_left hs (show 0 ≤ b*r by positivity)
  have h₂ := mul_le_mul_of_nonneg_right ht (show 0 ≤ 3*r by positivity)
  linarith only [h₁,h₂]

private lemma coded_close_bound_scale {b c p : ℝ} (hb : 0 < b)
    (hc : 0 < c) (hc₀ : c ≤ 1/4) (hcp : c ≤ b*p/16) {n : ℕ} (hn : 0 < n) :
    (n : ℝ)*(2*(2*(c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)))))^5 / b ≤ p/4 := by
  have hn' : 0 < (n : ℝ) := by exact_mod_cast hn
  have hpow : ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)) ≤ (n : ℝ)^(-(1/5:ℝ)) :=
    Real.rpow_le_rpow_of_nonpos hn' (by exact_mod_cast Nat.le_add_right n 2) (by norm_num)
  have hB := pow_le_pow_left₀ (show 0 ≤ 4*c*((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)) by positivity)
    (mul_le_mul_of_nonneg_left hpow (show 0 ≤ 4*c by positivity)) 5
  have he : (n:ℝ)*(4*c*(n:ℝ)^(-(1/5:ℝ)))^5 = (4*c)^5 := by
    rw [mul_pow, ← Real.rpow_mul_natCast hn'.le,
      show -(1/5:ℝ)*((5:ℕ):ℝ) = -1 by norm_num, Real.rpow_neg_one]
    field_simp
  have hbnd := mul_le_mul_of_nonneg_left hB hn'.le
  rw [he] at hbnd
  have h₁ : (4*c)^5 ≤ 4*c := by
    simpa only [pow_one] using pow_le_pow_of_le_one (show 0 ≤ 4*c by positivity)
      (show 4*c ≤ 1 by linarith) (by decide : 1 ≤ 5)
  apply (div_le_iff₀ hb).2
  calc
    _ = (n : ℝ)*(4*c*((n+2 : ℕ) : ℝ)^(-(1/5:ℝ)))^5 := by ring
    _ ≤ _ := hbnd.trans (h₁.trans (by linarith only [hcp]))


private def codedCloseRows {n : ℕ} (r : ℝ) (E : Fin n → Row 9) : ℝ :=
  let u (i : Fin n) : Row 5 := fun j => E i ⟨j.val+1, by omega⟩
  avg fun i => ∑ j ∈ univ.erase i, if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0

private structure CodedGood {n : ℕ} (b c : ℝ) (E : Fin n → Row 9) : Prop where
  smallMean : (1/4 : ℝ) < √(n : ℝ) * avg (fun i => E i 0)
  largeMean : √(n : ℝ) * avg (fun i => E i 0) < 1/2
  onlyOne : ∃ i, |E i 6| < (1 : ℝ)/(32*n) ∧ ∀ j ≠ i, (1 : ℝ)/(4*n) ≤ |E j 6|
  maxSeed : ∀ i j, |E i j| ≤ (n : ℝ)^(1/100:ℝ)
  positive : 4*b ≤ avg (fun i => if 1 ≤ E i 7 then (1 : ℝ) else 0)
  sparsePairs : codedCloseRows (c * ((n+2:ℕ):ℝ)^(-(1/5:ℝ))) E ≤ b
  keyDistinct : Function.Injective (fun i => E i 1)

/-- The good coded-profile event has a fixed mass: the close-pair radius
is chosen after the positive mean/occupancy mass. -/
private lemma coded_good_probability :
    ∃ b > (0 : ℝ), ∃ c > (0 : ℝ), c ≤ 1/4 ∧ ∃ p > (0 : ℝ≥0∞), ∀ᶠ n in atTop,
      p ≤ Limits.weightLaw n 9 {E | CodedGood b c E} := by
  obtain ⟨b,hb,hpos⟩ := gaussian_one_sided_positive_fraction
  obtain ⟨p,hp,hbase⟩ := gaussian_coded_base_event
  have hp' : p ≠ ⊤ := ne_top_of_le_ne_top ENNReal.one_ne_top ((hbase 1 one_pos).trans prob_le_one)
  let P := p.toReal
  have hP : 0 < P := ENNReal.toReal_pos hp.ne' hp'
  let c := min (1/4 : ℝ) (b*P/16)
  have hc : 0 < c := lt_min (by norm_num) (by positivity)
  have hc₁ : c ≤ 1/4 := min_le_left _ _
  have hc₂ : c ≤ b*P/16 := min_le_right _ _
  let μ (n : ℕ) := Limits.weightLaw n 9
  let A (n : ℕ) : Set (Fin n → Row 9) := {E |
    (1/4 : ℝ) < √(n : ℝ)*avg (fun i => E i 0) ∧ √(n : ℝ)*avg (fun i => E i 0) < 1/2 ∧
    ∃ i, |E i 6| < (1 : ℝ)/(32*n) ∧ ∀ j ≠ i, (1 : ℝ)/(4*n) ≤ |E j 6|}
  let C (n : ℕ) : Set (Fin n → Row 9) := {E | b < codedCloseRows (c*((n+2:ℕ):ℝ)^(-(1/5:ℝ))) E}
  let H (n : ℕ) : Set (Fin n → Row 9) := {E | (avg fun i => if 1 ≤ E i 7 then (1 : ℝ) else 0) < 4*b}
  let M (n : ℕ) : Set (Fin n → Row 9) := {E | ∃ j i, (n : ℝ)^(1/100:ℝ) < |E i j|}
  let J (n : ℕ) : Set (Fin n → Row 9) := {E | ¬ Function.Injective (fun i => E i 1)}
  have hH (n : ℕ) : μ n (H n) =
      stdPi n {a | (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*b} := by
    let S : Set (Row n) := {a | (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*b}
    have hi (i : Fin n) : Measurable (fun a : Row n => if 1 ≤ a i then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le measurable_const (measurable_pi_apply i))
        measurable_const measurable_const
    have hs : MeasurableSet S :=
      measurableSet_lt ((Finset.measurable_sum _ fun i _ => hi i).div_const _) measurable_const
    exact (weightLaw_column n 9 7).measure_preimage hs.nullMeasurableSet
  have hJ (n : ℕ) : μ n (J n) = 0 := by
    have h := (weightLaw_column n 9 1).quasiMeasurePreserving.ae (stdPi_injective_ae n)
    exact ae_iff.mp h
  have hC (n : ℕ) (hn : 0 < n) : μ n (C n) ≤ ENNReal.ofReal (P/4) := by
    let r := c*((n+2:ℕ):ℝ)^(-(1/5:ℝ))
    let V (E : Fin n → Row 9) : Fin n → Row 5 := fun i j => E i ⟨j.val+1, by omega⟩
    have hP : MeasurePreserving V (μ n) (Limits.weightLaw n 5) := coded_feature_columns n
    let S : Set (Fin n → Row 5) := {u | b ≤ avg fun i => ∑ j ∈ univ.erase i,
      if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0}
    have hr (i j : Fin n) : Measurable (fun u : Fin n → Row 5 => if ‖u i-u j‖ ≤ 2*r then (1 : ℝ) else 0) :=
      Measurable.ite (measurableSet_le (by fun_prop) measurable_const) measurable_const measurable_const
    have hSm : MeasurableSet S :=
      measurableSet_le measurable_const
        ((Finset.measurable_sum _ fun i _ => Finset.measurable_sum _ fun j _ => hr i j).div_const _)
    have hsub : C n ⊆ V ⁻¹' S := fun _ h => le_of_lt (show b < _ from h)
    refine (measure_mono hsub).trans ?_
    rw [hP.measure_preimage hSm.nullMeasurableSet]
    exact (gaussian_close_pairs_markov hn (by dsimp [r]; positivity) hb).trans
      (ENNReal.ofReal_le_ofReal (coded_close_bound_scale hb hc hc₁ hc₂ hn))
  have hH' : Rate.ProbRate fun n => μ n (H n) := by simpa only [hH] using hpos
  have hM : Rate.ProbRate fun n => μ n (M n) := gaussian_max_array (by norm_num)
  refine ⟨b,hb,c,hc,hc₁,ENNReal.ofReal (P/2),ENNReal.ofReal_pos.mpr (by positivity),?_⟩
  filter_upwards [eventually_ge_atTop (1:ℕ),
    hH'.eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 (by positivity : 0 < P/8))),
    hM.eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 (by positivity : 0 < P/8)))] with n hn hHn hMn
  let G : Set (Fin n → Row 9) := {E | CodedGood b c E}
  have hsub : A n ⊆ G ∪ C n ∪ H n ∪ M n ∪ J n := by
    intro E he
    by_contra! h
    have hc' : E ∉ C n := fun he' => h (Or.inl (Or.inl (Or.inl (Or.inr he'))))
    have hh' : E ∉ H n := fun he' => h (Or.inl (Or.inl (Or.inr he')))
    have hm' : E ∉ M n := fun he' => h (Or.inl (Or.inr he'))
    have hj' : E ∉ J n := fun he' => h (Or.inr he')
    have hg : E ∈ G := by
      exact ⟨he.1, he.2.1, he.2.2, fun i j => le_of_not_gt (fun hij => hm' ⟨j,i,hij⟩),
        le_of_not_gt (show ¬ _ < 4*b from hh'), le_of_not_gt (show ¬ b < _ from hc'), not_not.mp hj'⟩
    exact h (Or.inl (Or.inl (Or.inl (Or.inl hg))))
  have hle : p ≤ μ n G + μ n (C n) + μ n (H n) + μ n (M n) + μ n (J n) := by
    refine (hbase n hn).trans ((measure_mono hsub).trans ?_)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    refine (measure_union_le _ _).trans (add_le_add ?_ le_rfl)
    exact measure_union_le _ _
  have hR := ENNReal.toReal_mono (by finiteness) hle
  rw [hJ, add_zero] at hR
  rw [ENNReal.toReal_add (by finiteness) (by finiteness), ENNReal.toReal_add (by finiteness) (by finiteness),
    ENNReal.toReal_add (by finiteness) (by finiteness)] at hR
  have hCr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top (hC n hn)).trans_eq (ENNReal.toReal_ofReal (by positivity))
  have hHr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top hHn.le).trans_eq (ENNReal.toReal_ofReal (by positivity))
  have hMr := (ENNReal.toReal_mono ENNReal.ofReal_ne_top hMn.le).trans_eq (ENNReal.toReal_ofReal (by positivity))
  apply (ENNReal.ofReal_le_iff_le_toReal (measure_ne_top (μ n) G)).2
  change P / 2 ≤ (μ n G).toReal
  change P ≤ _ at hR
  linarith only [hR, hCr, hHr, hMr]


private lemma coded_decoded_cv (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (hCode : Measurable code) (hDec : Measurable (fun x : ℝ × ℝ => decode x.1 x.2))
    (hTent : Continuous (fun x : Row 5 × ℝ => tent x.1 x.2))
    (U : ℕ → ℝ) (hU : Tendsto U atTop (𝓝 0))
    (hD : ∀ n > 0, ∀ (s : ℝ) (u : Fin n → Row 7), Function.Injective (fun i => u i 0) →
      |decode s (s * avg (fun i => code (u i)))| ≤ U n) :
    let P := codedProgram code decode tent
    Conv Rate.FastRate (fun n W => decode (P.emp (P.rows 9 n W) 0) (P.emp (P.rows 9 n W) 1)) 0 := by
  dsimp only
  let P := codedProgram code decode tent
  have hX : GenX.Meas P.input := coded_input_meas code decode tent hCode hDec hTent
  intro ε hε
  obtain ⟨N, hN⟩ := eventually_atTop.1 (hU.eventually (Iio_mem_nhds hε))
  refine (Rate.FastRate.below N).mono (fun n hn => ?_)
  by_cases hN' : n < N
  · simpa only [if_pos hN'] using (prob_le_one :
      matsLaw 7 n {W | ε ≤ |decode (P.emp (P.rows 9 n W) 0) (P.emp (P.rows 9 n W) 1) - 0|} ≤ 1)
  · rw [if_neg hN']
    apply le_of_eq
    let S : Set (Fin n → Row 8) := {G | ε ≤ |P.emp G 2|}
    have hG (G : Fin n → Row 8) : P.emp G 2 =
        decode (avg fun i => G i 0) ((avg fun i => G i 0) * avg (fun i => code (codedData (G i)))) :=
      codedEmp_two G
    have hS : MeasurableSet S := by
      apply measurableSet_le measurable_const
      have hv : Measurable (fun G : Fin n → Row 8 => P.emp G 2) := by
        simp_rw [hG]
        have h0 : Measurable (fun G : Fin n → Row 8 => avg (fun i => G i 0)) := by unfold avg; fun_prop
        have hc : Measurable codedData := measurable_pi_iff.2 fun _ => measurable_pi_apply _
        have h1 : Measurable (fun G : Fin n → Row 8 => avg (fun i => code (codedData (G i)))) :=
          (Finset.measurable_sum _ fun i _ => hCode.comp (hc.comp (measurable_pi_apply i))).div_const _
        exact hDec.comp (h0.prodMk (h0.mul h1))
      exact hv.abs
    have h2 : 2 < count 3 P.stage 8 := by
      change 2 < count 3 (fun j => if j=0 then 1 else 8) 8
      decide
    have heq (W : Draw 7 n) :
        decode (P.emp (P.rows 9 n W) 0) (P.emp (P.rows 9 n W) 1) = P.emp (P.rows 8 n W) 2 := by
      rw [← emp_rows_prefix P (by decide : 8 ≤ 9) W h2,
        emp_eq_of_lt P (P.rows 9 n W) (h2.trans_le (P.count_mono (by decide : 8 ≤ 9)))]
      rfl
    change matsLaw 7 n {W | ε ≤ |decode (P.emp (P.rows 9 n W) 0) (P.emp (P.rows 9 n W) 1) - 0|} = 0
    simp_rw [heq, sub_zero]
    change matsLaw 7 n ((P.rows 8 n) ⁻¹' S) = 0
    rw [← Measure.map_apply (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 8) hS,
      GenX.resampleGen_law P.mat P.tr P.input hX,
      Measure.map_apply (GenX.measurable_resGen P.mat P.tr P.input hX 8) hS]
    have hAE : ∀ᵐ E ∂(Limits.weightLaw n 8), E ∉ (GenX.resGen P.mat P.tr P.input 8) ⁻¹' S := by
      have ha := (weightLaw_column n 8 1).quasiMeasurePreserving.ae (stdPi_injective_ae n)
      filter_upwards [ha] with E hE hbad
      let G := GenX.resGen P.mat P.tr P.input 8 E
      have hpref := (coded_prefix_replay code decode tent (by omega : n ≠ 0) E).1
      have hKey (i : Fin n) : codedData (G i) 0 = E i 1 := by
        rw [show G = _ from hpref]
        rfl
      have hInjective : Function.Injective (fun i => codedData (G i) 0) := by
        simpa only [hKey] using hE
      have hBound := hD n hn (avg fun i => G i 0) (fun i => codedData (G i)) hInjective
      have hEval := hG G
      rw [← hEval] at hBound
      exact not_le_of_gt ((lt_of_le_of_lt hBound (hN _ (le_of_not_gt hN')))) hbad
    have hzero := ae_iff.mp hAE
    let F := GenX.resGen P.mat P.tr P.input (n := n) 8
    have hset : {E | ¬ E ∉ F ⁻¹' S} = F ⁻¹' S := by
      ext E
      exact not_not
    rw [hset] at hzero
    exact hzero

/-- At the one-hit rows the moving bump is positive only at the distinguished
coordinate, whose normalized direction is the standard single-row spike. -/
private lemma coded_one_ramp {n : ℕ} (hn : 1 < n) (s : ℝ) (z : Row n) (i : Fin n)
    (hLo : (1/4:ℝ) < √(n:ℝ)*s) (hHi : √(n:ℝ)*s < 1/2)
    (hi : |z i| < (1:ℝ)/(32*n)) (hj : ∀ j ≠ i, (1:ℝ)/(4*n) ≤ |z j|) :
    let w : Row n := fun j => codedRamp s (z j)
    let π := codedSpikeRms s z
    let v : Row n := fun j => if j = i then 1 else 0
    let κ := √(ip (fun j => v j - avg v) (fun j => v j - avg v))
    0 < π ∧ (fun j => (w j - avg w)/π) = fun j => (v j - avg v)/κ := by
  dsimp only
  let w : Row n := fun j => codedRamp s (z j)
  let π := codedSpikeRms s z
  let v : Row n := fun j => if j = i then 1 else 0
  let κ := √(ip (fun j => v j - avg v) (fun j => v j - avg v))
  have hn' : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hLo' : 1/(16*(n:ℝ)) < s^2 := by
    have hp := pow_lt_pow_left₀ hLo (by norm_num : (0:ℝ) ≤ 1/4) (by norm_num : (2:ℕ) ≠ 0)
    rw [mul_pow, Real.sq_sqrt hn'.le] at hp
    apply (div_lt_iff₀ (by positivity : (0:ℝ) < 16*n)).2
    nlinarith only [hp]
  have hHi' : s^2 ≤ 1/(4*(n:ℝ)) := by
    have hp := pow_le_pow_left₀ ((by norm_num : (0:ℝ) ≤ 1/4).trans hLo.le) hHi.le 2
    rw [mul_pow, Real.sq_sqrt hn'.le] at hp
    apply (le_div_iff₀ (by positivity : (0:ℝ) < 4*n)).2
    nlinarith only [hp]
  let B := w i
  have hB : 0 < B := by
    unfold B w codedRamp
    apply lt_max_of_lt_right
    apply sub_pos.mpr
    exact hi.trans_le ((div_le_div_of_nonneg_left zero_le_one (by positivity) (by linarith)).trans hLo'.le)
  have hW : w = fun j => if j=i then B else 0 := by
    funext j
    by_cases h : j=i
    · subst j; simp [B]
    · change max 0 (s^2 - |z j|) = _
      rw [max_eq_left (sub_nonpos.mpr (hHi'.trans (hj j h))), if_neg h]
  have hW' : w = fun j => B * v j := by
    rw [hW]
    funext j
    by_cases h : j=i <;> simp [v,h]
  have hκ : κ = √((n:ℝ)-1) / n := by
    simpa only [one_mul] using single_row_rms hn i (show (0:ℝ) < 1 by norm_num)
  have hπ' : π = B * κ := by
    unfold π codedSpikeRms
    change √(ip (fun j => w j-avg w) (fun j => w j-avg w)) = _
    rw [hW, single_row_rms hn i hB, hκ]
    ring
  have hκ' : 0 < κ := by
    rw [hκ]
    have hcast : (1 : ℝ) < n := by exact_mod_cast hn
    exact div_pos (Real.sqrt_pos_of_pos (sub_pos.mpr hcast)) hn'
  have hπ : 0 < π := hπ'.symm ▸ mul_pos hB hκ'
  refine ⟨hπ, ?_⟩
  funext j
  change (w j - avg w)/π = (v j - avg v)/κ
  rw [hπ', hW', avg_mul_const]
  field_simp [hB.ne', hκ'.ne']
  <;> ring

end CodedRegularity

/-- The decoder aligns the transpose query with the single-spike direction. -/
lemma coded_coordinate_spike :
    ∃ (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      let P := codedProgram code decode tent
      CodedRegular P ∧ ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|} := by
  obtain ⟨b,hb,c,hc,hc₁,p,hp,hprob⟩ := coded_good_probability
  obtain ⟨code,decode,tent,hCode,hCodeB,hDec,hDecC,hDec₀,hTent,hTentLip,hTentB,hMenu⟩ :=
    coded_menu_functions hb hc (hc₁.trans (by norm_num))
  let P := codedProgram code decode tent
  let U (n : ℕ) := ((n+1 : ℕ) : ℝ)^(-(1/5:ℝ))
  have hUL : Tendsto U atTop (𝓝 0) := by
    have hcast : Tendsto (fun n : ℕ => ((n+1 : ℕ) : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp (tendsto_add_atTop_nat 1)
    exact (tendsto_rpow_neg_atTop (by norm_num : 0 < (1/5:ℝ))).comp hcast
  have hDecodeCv := coded_decoded_cv code decode tent hCode hDec hTent U hUL
    (fun n hn s u hu => (hMenu n hn s u hu).1)
  have hCv := coded_scalarCv_of_decoder code decode tent hCodeB hTent hDec₀ hDecodeCv
  have hReg : CodedRegular P := coded_program_regular code decode tent hCode hCodeB hDec hDecC hDec₀ hTent
    (fun u v s => (hTentLip u v s).trans (by linarith only [norm_nonneg (u-v)])) hTentB hCv
  refine ⟨code,decode,tent,hReg,p,hp,b*c/32,by positivity,?_⟩
  have hX : GenX.Meas P.input := coded_input_meas code decode tent hCode hDec hTent
  have hscale := coded_scale_comparison hb hc
  have hguard : ∀ᶠ n : ℕ in atTop, Real.exp (-(n : ℝ))*√(n:ℝ) < 1/4 := by
    have hcast : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
    have h := ((tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (1/2) 1 one_pos).comp hcast).eventually
      (Iio_mem_nhds (by norm_num : (0:ℝ) < 1/4))
    refine h.mono fun n hn => ?_
    simpa only [Function.comp_def, neg_one_mul, mul_neg_one, ← Real.sqrt_eq_rpow, mul_comm] using hn
  filter_upwards [hprob,hscale,hguard] with n hnGood hnScale hnGuard
  obtain ⟨hn,hProj,hCompare⟩ := hnScale
  let R : Set (Fin n → Row 9) := {G | ∃ i : Fin n, (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |G i 8|}
  have hR : MeasurableSet R := by
    have he : R = ⋃ i : Fin n, {G : Fin n → Row 9 | (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |G i 8|} := by
      ext G; simp [R]
    rw [he]
    exact MeasurableSet.iUnion fun i => measurableSet_le measurable_const
      (((measurable_pi_apply (8 : Fin 9)).comp (measurable_pi_apply i)).abs)
  change p ≤ matsLaw 7 n ((P.rows 9 n) ⁻¹' R)
  rw [← Measure.map_apply (ClipMom.measurable_gvarsT (mat := P.mat) (tr := P.tr) hX 9) hR,
    GenX.resampleGen_law P.mat P.tr P.input hX,
    Measure.map_apply (GenX.measurable_resGen P.mat P.tr P.input hX 9) hR]
  refine hnGood.trans (measure_mono ?_)
  rintro E hE
  change CodedGood b c E at hE
  let F := initCol (initCol E)
  let G := GenX.resGen P.mat P.tr P.input 8 (initCol E)
  let s := avg (fun i => F i 0)
  let z := lastCol F
  let a := lastCol (initCol E)
  let ξ := lastCol E
  let w : Row n := fun i => codedRamp s (z i)
  let π := codedSpikeRms s z
  let Y := P.input 8 G
  let β := √(ip Y Y)
  let q : Row n := fun i => (w i - avg w) / π
  let u (i : Fin n) := codedData (G i)
  let v (i : Fin n) := codedFeatures (u i)
  let θ := decode s (s * avg (fun i => code (u i)))
  let T := (n : ℝ)^(1/100:ℝ)
  let r := c * ((n+2 : ℕ) : ℝ)^(-(1/5:ℝ))
  obtain ⟨i,hi,hrest⟩ := hE.onlyOne
  obtain ⟨hπ,hq⟩ :=
    coded_one_ramp (by omega : 1<n) s z i hE.smallMean hE.largeMean hi hrest
  have hForm := coded_final_replay code decode tent (by omega : n ≠ 0) E hπ
  obtain ⟨hData,hReplay⟩ := hForm
  have hG₈ := (coded_prefix_replay code decode tent (by omega : n ≠ 0) (initCol E)).1
  have hKey (i : Fin n) : u i 0 = E i 1 := by
    change G i 1 = E i 1
    rw [show G = _ from hG₈]
    rfl
  have hsG : avg (fun i => G i 0) = s := by
    change avg (fun i => G i 0) = avg (fun i => F i 0)
    rw [show G = _ from hG₈]
    rfl
  have hKeyInj : Function.Injective (fun i => u i 0) := by simpa only [hKey] using hE.keyDistinct
  have hWin : Real.exp (-(n : ℝ)) < |s| := by
    have h := hnGuard.trans (show (1/4 : ℝ) < √(n:ℝ)*s from hE.smallMean)
    have hh : Real.exp (-(n : ℝ))*√(n:ℝ) < s*√(n:ℝ) := by
      simpa only [mul_comm s] using h
    exact (lt_of_mul_lt_mul_right hh (Real.sqrt_nonneg (n:ℝ))).trans_le (le_abs_self s)
  have hV (i : Fin n) : ‖v i‖ ≤ T := by
    rw [show v i = _ from (hData i).2.2]
    exact (pi_norm_le_iff_of_nonneg (by dsimp [T]; positivity)).2 fun j => hE.maxSeed i ⟨j.val+1, by omega⟩
  have hPos : 3*b ≤ avg (fun i => if 1 ≤ codedRecover s u i then (1 : ℝ) else 0) := by
    have hc (i : Fin n) : codedRecover s u i = E i 7 := (hData i).2.1
    simp_rw [hc]
    exact (show 3*b ≤ 4*b by linarith only [hb]).trans hE.positive
  have hClose : (avg fun i => ∑ j ∈ univ.erase i, if ‖v i-v j‖ ≤ 2*r then (1 : ℝ) else 0) ≤ b := by
    have hv (i : Fin n) : v i = (fun j => E i ⟨j.val+1, by omega⟩) := (hData i).2.2
    simp_rw [hv]
    exact hE.sparsePairs
  obtain ⟨hYB,hYcoeff⟩ := (hMenu n (by omega) s u hKeyInj).2 hWin hV hPos hClose
  have hY (i : Fin n) : Y i = tent (v i) θ := by
    change (if 8 < 9 then P.φ 8 (G i, fun l => P.emp G l) else 0) = _
    have hv : (fun j : Fin 5 => eg (G i) (j.val+1)) = v i := by
      funext j
      have hj : j.val+1 < 8 := by omega
      simp [v, u, codedFeatures, codedData, eg, hj]
    simp only [if_pos (by decide : 8 < 9), P, codedProgram,
      if_neg (by decide : ¬ (8:ℕ) < 7), if_neg (by decide : (8:ℕ) ≠ 7), hv]
    change tent (v i) (P.emp G 2) = tent (v i) θ
    rw [codedEmp_two, hsG]
  have hYcap (i : Fin n) : |Y i| ≤ r := by
    rw [hY, abs_of_nonneg (hYB i).1]
    exact (hYB i).2
  have hAY : b*r ≤ ip a Y := by
    have hA : codedRecover s u = a := funext fun j => (hData j).2.1
    have hYY : (fun i => tent (v i) θ) = Y := funext fun j => (hY j).symm
    rwa [hA,hYY] at hYcoeff
  have hr : 0 < r := by dsimp [r]; positivity
  have hβ : 0 < β := by
    refine Real.sqrt_pos_of_pos (lt_of_le_of_ne (ip_self_nonneg Y) (fun h => ?_))
    have hz := eq_zero_of_ip_self Y h.symm
    rw [hz, ip_zero_right] at hAY
    exact (not_le_of_gt (mul_pos hb hr)) hAY
  have hLower := coded_spike_output_lower (by omega : 1 < n) i z a ξ Y hr hb
    (show 0 ≤ T by positivity) (fun i => hE.maxSeed i 8) (fun i => hE.maxSeed i 6) hYcap hAY hProj
  have hG (j : Fin n) : GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 j =
      ip z Y + (ip a Y - β * ip q ξ) * q j + β * (ξ j - avg ξ) := congrFun (hReplay hβ) j
  refine ⟨i, ?_⟩
  change (b*c/32)*(n : ℝ)^(3/10:ℝ) ≤ |GenX.colOf (GenX.resGen P.mat P.tr P.input 9 E) 8 i|
  rw [hG, show q = _ from hq]
  exact hCompare.trans hLower

lemma moment_of_coordinate_spike (P : Program 7 9 3) {c₀ : ℝ≥0∞} {c₁ : ℝ} (hc₁ : 0 < c₁)
    (h : ∀ᶠ n in atTop,
      c₀ ≤ matsLaw 7 n {W | ∃ i : Fin n, c₁ * (n : ℝ) ^ (3 / 10 : ℝ) ≤ |P.rows 9 n W i 8|}) :
    ∃ b > (0 : ℝ), ∀ᶠ n in atTop, c₀ ≤ matsLaw 7 n {W |
      b * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  refine ⟨c₁ ^ 4, pow_pos hc₁ _, ?_⟩
  filter_upwards [h, eventually_ge_atTop (1 : ℕ)] with n hn hn1
  apply hn.trans (measure_mono ?_)
  rintro W ⟨i, hi⟩
  have hnr : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  let x := GenX.colOf (P.rows 9 n W) 8
  have hx : x i = P.rows 9 n W i 8 := by simp [x, GenX.colOf]
  have hp := pow_le_pow_left₀ (show 0 ≤ c₁ * (n : ℝ) ^ (3 / 10 : ℝ) by positivity) hi 4
  have he : ((n : ℝ) ^ (3 / 10 : ℝ)) ^ (4 : ℕ) = (n : ℝ) ^ (1 / 5 : ℝ) * n := by
    rw [← Real.rpow_mul_natCast hnr.le, ← Real.rpow_add_one hnr.ne']
    congr 1
    norm_num
  rw [mul_pow, he, ← mul_assoc, ← hx] at hp
  change c₁ ^ 4 * (n : ℝ) ^ (1 / 5 : ℝ) ≤ mom 4 x
  unfold mom
  apply (le_div_iff₀ hnr).2
  exact hp.trans (Finset.single_le_sum (fun j _ => pow_nonneg (abs_nonneg (x j)) _) (mem_univ i))

/-- T2-G, nine MatMuls (source indices 0–8): pointwise-at-center scalar control does not suffice. -/
lemma coded_witness :
    ∃ (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ),
      let P := codedProgram code decode tent
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9 ∧
      ∃ c₀ > (0 : ℝ≥0∞), ∃ c₁ > (0 : ℝ), ∀ᶠ n in atTop,
        c₀ ≤ matsLaw 7 n {W | c₁ * (n : ℝ) ^ (1 / 5 : ℝ) ≤
          mom 4 (GenX.colOf (P.rows 9 n W) 8)} := by
  obtain ⟨code, decode, tent, hreg, c₀, hc₀, c₁, hc₁, h⟩ := coded_coordinate_spike
  exact ⟨code, decode, tent, hreg.1, hreg.2.1, hreg.2.2, c₀, hc₀,
    moment_of_coordinate_spike _ hc₁ h⟩

end TensorEngine.Programs.RankFree
