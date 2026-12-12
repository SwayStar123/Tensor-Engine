import TensorEngine.Proofs.Programs.Measurable.Master
import TensorEngine.Proofs.RankFree.CodedExecution
import TensorEngine.Proofs.RankFree.CodedProbability

open MeasureTheory ProbabilityTheory Filter Finset Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.RankFree

set_option maxHeartbeats 1200000 in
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
  -- Feedback starts after the initial column.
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
      have hφ : P.frozen 1 0 = (fun _ => 1) := by
        rw [P.frozen_gate_eq 1 0 (by decide)]
        rfl
      rw [gvarsT_eq_rowX, show (0 : Fin 1) = Fin.last 0 by rfl]
      let Y : GenX.InMap := rowX 1 (P.frozen 1)
      have h₁ := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) P.input (k := 0) W) i
      have h₂ := congrFun (ClipMom.gvarsT_last (mat := P.mat) (tr := P.tr) Y (k := 0) W) i
      have hh : P.input 0 (P.rows 0 n W) =
          Y 0 (GenX.gvarsT P.mat P.tr Y n 0 W) := by
        funext i
        have hpi : P.input 0 (P.rows 0 n W) i = 1 := by
          simp [P, Program.input, codedProgram]
        rw [hpi]
        simp [Y, rowX, hφ]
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

/-- Fast convergence of the decoder suffices for all three registers. -/
lemma coded_scalarCv_of_decoder (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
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

set_option maxHeartbeats 1200000 in
lemma coded_decoded_cv (code : Row 7 → ℝ) (decode : ℝ → ℝ → ℝ) (tent : Row 5 → ℝ → ℝ)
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
        have h0 : Measurable (fun G : Fin n → Row 8 => avg (fun i => G i 0)) := by
          unfold avg
          fun_prop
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

end TensorEngine.Programs.RankFree
