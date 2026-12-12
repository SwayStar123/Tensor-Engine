import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.PLClamp
import TensorEngine.Proofs.RankFree.WitnessRegularity
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.Programs.ClipMom.Seed
import TensorEngine.Proofs.Programs.Measurable.WitnessLimit

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- One-sided Lipschitzness in the scalar argument at its center, not on pairs in its neighborhood. -/
def LipschitzAtCenter {k l : ℕ} (f : Kernel k l) (θ₀ : Row l) : Prop :=
  ∃ ρ > 0, ∃ C ≥ 0, ∀ u θ, ‖θ - θ₀‖ ≤ ρ → |f (u, θ) - f (u, θ₀)| ≤ C * ‖θ - θ₀‖

/-- Nine matrix uses parameterized by the Cantor code, decoder and tent family. -/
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

/-- Gate and scalar regularity of the coded program. -/
def CodedRegular (P : Program 7 9 3) : Prop :=
      (∀ k < 9, Continuous (P.φ k) ∧
        (∀ u v θ, |P.φ k (u, θ) - P.φ k (v, θ)| ≤ 2 * ‖u - v‖) ∧
        LipschitzAtCenter (P.φ k) (fun l => P.star k l) ∧
        Growth 0 (P.φ k) (fun l => P.star k l)) ∧
      P.scalarCont (fun l => if l = 0 then 1 else 0) ∧ P.scalarCv Rate.FastRate 9

lemma coded_gate7 (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ) :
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

lemma coded_frozen_meas (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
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

lemma coded_initial_mean_zero (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
    (htent : Continuous (fun v : Row 5 × ℝ => tent v.1 v.2)) {k : ℕ} (hk₁ : 1 ≤ k) (hk : k ≤ 9) :
    (codedProgram code decode tent).star k 0 = 0 := by
  let P := codedProgram code decode tent
  have hm : ∀ a, Measurable (P.frozen k a) := coded_frozen_meas code decode tent htent hk
  have hm₁ : ∀ a, Measurable (P.frozen 1 a) := coded_frozen_meas code decode tent htent (by decide)
  have hφ0 : P.frozen 1 0 = fun _ => 1 := by
    rw [P.frozen_gate_eq 1 0 (by decide)]
    rfl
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

lemma coded_centers (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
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

set_option maxHeartbeats 1200000 in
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
        rw [hf₀]
        exact hDecC
      exact hh.comp hf.continuousAt

end TensorEngine.Programs.RankFree
