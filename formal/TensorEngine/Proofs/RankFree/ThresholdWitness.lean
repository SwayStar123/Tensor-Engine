import TensorEngine.Proofs.RankFree.ThresholdSource
import TensorEngine.Proofs.RankFree.ThresholdSeed
import TensorEngine.Proofs.RankFree.ThresholdTails

open MeasureTheory Filter Topology
open scoped ENNReal Classical

noncomputable section
namespace TensorEngine.Programs.RankFree
open StableDeg (mom)

private lemma threshold_pull_rate {X Z : ℕ → Type*}
    [∀ n, MeasurableSpace (X n)] [∀ n, MeasurableSpace (Z n)]
    {μ : ∀ n, Measure (X n)} {ν : ∀ n, Measure (Z n)}
    (f : ∀ n, X n → Z n) (hf : ∀ n, MeasurePreserving (f n) (μ n) (ν n))
    (S : ∀ n, Set (Z n)) (hS : ∀ n, MeasurableSet (S n))
    (h : Rate.ProbRate fun n => ν n (S n)) :
    Rate.ProbRate fun n => μ n (f n ⁻¹' S n) := by
  have he (n : ℕ) : μ n (f n ⁻¹' S n) = ν n (S n) := by
    rw [← (hf n).map_eq, Measure.map_apply (hf n).measurable (hS n)]
  simpa only [he] using h

lemma threshold_growth :
    Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)} := by
  let s := thresholdScale
  let Band (n : ℕ) : Set ℝ := Set.Icc (s n^1001) (s n^999)
  let A (n : ℕ) := Set.Ioo (-(s n^1001/2)) (s n^1001/2)
  let H (n : ℕ) := Set.Ioo (-(s n^999)) (s n^999)
  let R (n : ℕ) : Set (ℝ × ℝ) := Set.Ioo 0 (s n^216) ×ˢ Set.Iic (-1)
  let Ety (n : ℕ) := Fin n → Row 3
  let col (n : ℕ) (j : Fin 3) (E : Ety n) : Row n := fun i => E i j
  let pair (n : ℕ) (E : Ety n) : Fin n → ℝ × ℝ := fun i => (E i 0,E i 1)
  let μ (n : ℕ) := Limits.weightLaw n 3
  let B₀ (n : ℕ) : Set (Ety n) := {E | hitFraction (A n) (col n 0 E) < s n^1002}
  let B₁ (n : ℕ) : Set (Ety n) := {E | s n^998 < hitFraction (H n) (col n 0 E)}
  let B₂ (n : ℕ) : Set (Ety n) := {E | hitFraction (R n) (pair n E) < s n^217}
  let B₃ (n : ℕ) : Set (Ety n) := {E |
    avg (fun i => (pair n E i).2 * (if 0 < (pair n E i).1 then 1 else 0)) < -(s n^300)}
  let Bmax (j : Fin 3) (n : ℕ) : Set (Ety n) := {E | ∃ i, (n : ℝ)^(1/2000 : ℝ) < |E i j|}
  have h₀ : Rate.ProbRate fun n => μ n (B₀ n) :=
    threshold_pull_rate (col · 0) (fun n => weightLaw_column n 3 0)
      (fun n => {z | hitFraction (A n) z < s n^1002})
      (fun _ => measurableSet_lt (measurable_hitFraction measurableSet_Ioo) measurable_const) threshold_low_rate
  have h₁ : Rate.ProbRate fun n => μ n (B₁ n) :=
    threshold_pull_rate (col · 0) (fun n => weightLaw_column n 3 0)
      (fun n => {z | s n^998 < hitFraction (H n) z})
      (fun _ => measurableSet_lt measurable_const (measurable_hitFraction measurableSet_Ioo)) threshold_high_rate
  have h₂ : Rate.ProbRate fun n => μ n (B₂ n) :=
    threshold_pull_rate pair threshold_columns_pair
      (fun n => {z | hitFraction (R n) z < s n^217})
      (fun _ => measurableSet_lt (measurable_hitFraction (measurableSet_Ioo.prod measurableSet_Iic)) measurable_const)
      threshold_rect_rate
  have h₃ : Rate.ProbRate fun n => μ n (B₃ n) := by
    apply threshold_pull_rate pair threshold_columns_pair
      (fun n => {z : Fin n → ℝ × ℝ |
        avg (fun i => (z i).2 * (if 0 < (z i).1 then 1 else 0)) < -(s n^300)}) _ threshold_baseline_rate
    intro n
    apply measurableSet_lt _ measurable_const
    unfold avg
    exact (Finset.measurable_sum _ fun i _ =>
      (measurable_snd.comp (measurable_pi_apply i)).mul
        (((measurable_const (a := (1 : ℝ))).indicator measurableSet_Ioi).comp
          (measurable_fst.comp (measurable_pi_apply i)))).div_const _
  have hmax (j : Fin 3) : Rate.ProbRate fun n => μ n (Bmax j n) := by
    apply threshold_pull_rate (col · j) (fun n => weightLaw_column n 3 j)
      (fun n => {z | ∃ i : Fin n, (n : ℝ)^(1/2000 : ℝ) < |z i|}) _
      (gaussian_max_power (by norm_num : (0 : ℝ) < 1/2000))
    intro n
    have he : {z : Row n | ∃ i : Fin n, (n : ℝ)^(1/2000 : ℝ) < |z i|} =
        ⋃ i : Fin n, {z : Row n | (n : ℝ)^(1/2000 : ℝ) < |z i|} := by
      ext z
      simp
    rw [he]
    exact MeasurableSet.iUnion fun _ => measurableSet_lt measurable_const (measurable_pi_apply _).abs
  have hband : Rate.ProbRate fun n => stdPi n {z | |avg z| ∉ Band n} := by
    refine Rate.rateIdeal_probRate.mono (fun n => measure_mono ?_)
      (gaussian_mean_band (by norm_num : (0 : ℝ) < 1/2000))
    intro z hz
    change ¬ (s n^1001 ≤ |avg z| ∧ |avg z| ≤ s n^999) at hz
    rw [not_and_or] at hz
    change |avg z| ≤ (n : ℝ)^(-1/2-1/2000 : ℝ) ∨ (n : ℝ)^(-1/2+1/2000 : ℝ) ≤ |avg z|
    have ha : s n^1001 = (n : ℝ)^(-1/2-1/2000 : ℝ) := by
      rw [thresholdScale_pow]; norm_num
    have hb : s n^999 = (n : ℝ)^(-1/2+1/2000 : ℝ) := by
      rw [thresholdScale_pow]; norm_num
    rw [← ha, ← hb]
    exact hz.imp (fun h => (not_le.mp h).le) (fun h => (not_le.mp h).le)
  let U (n : ℕ) := ((B₀ n ∪ B₁ n) ∪ (B₂ n ∪ B₃ n)) ∪ (Bmax 0 n ∪ Bmax 2 n)
  have hU : Rate.ProbRate fun n => μ n (U n) := by
    let I := Rate.rateIdeal_probRate
    refine I.mono (fun n => (measure_union_le _ _).trans (add_le_add ?_ ?_))
      (I.add (I.add (I.add h₀ h₁) (I.add h₂ h₃)) (I.add (hmax 0) (hmax 2)))
    · exact (measure_union_le _ _).trans (add_le_add (measure_union_le _ _) (measure_union_le _ _))
    · exact measure_union_le _ _
  refine Rate.rateIdeal_probRate.mono_eventually (fun _ => prob_le_one) ?_
    (Rate.rateIdeal_probRate.add hU hband)
  filter_upwards [eventually_gt_atTop 0, thresholdScale_zero.eventually (Iic_mem_nhds (by norm_num : (0 : ℝ) < 1/4))]
    with n hn hs
  apply threshold_bad_resample hn _ (Band n) measurableSet_Icc
  intro a ha
  apply measure_mono
  intro E hE
  by_contra hbad
  simp only [U, Set.mem_union, not_or] at hbad
  have he₀ : s n^1002 ≤ hitFraction (A n) (col n 0 E) := not_lt.mp hbad.1.1.1
  have he₁ : hitFraction (H n) (col n 0 E) ≤ s n^998 := not_lt.mp hbad.1.1.2
  have he₂ : s n^217 ≤ hitFraction (R n) (pair n E) := not_lt.mp hbad.1.2.1
  have he₃ : -(s n^300) ≤ ip (col n 1 E) (fun i => if 0 < E i 0 then 1 else 0) :=
    not_lt.mp hbad.1.2.2
  have hinv : (s n)⁻¹ = (n : ℝ)^(1/2000 : ℝ) := by
    change (thresholdScale n)⁻¹ = _
    rw [thresholdScale, ← Real.rpow_neg (Nat.cast_nonneg n), neg_neg]
  have hz (j : Fin 3) (hj : E ∉ Bmax j n) (i : Fin n) : |E i j| ≤ (s n)⁻¹ := by
    rw [hinv]
    exact not_lt.mp (fun h => hj ⟨i,h⟩)
  have hl : s n^1002 ≤ thresholdFraction {i | |E i 0| < s n^1001/2} := by
    simpa only [hitFraction, Set.indicator_apply, thresholdFraction, A, col, Set.mem_Ioo,
      Set.mem_setOf_eq, abs_lt, and_comm] using he₀
  have hh : thresholdFraction {i | |E i 0| < s n^999} ≤ s n^998 := by
    simpa only [hitFraction, Set.indicator_apply, thresholdFraction, H, col, Set.mem_Ioo,
      Set.mem_setOf_eq, abs_lt, and_comm] using he₁
  have hr : s n^217 ≤ thresholdFraction {i | 0 < E i 0 ∧ E i 0 ≤ s n^216 ∧ E i 1 ≤ -1} := by
    refine he₂.trans (avg_le_avg fun i => ?_)
    let T : Set (Fin n) := {i | 0 < E i 0 ∧ E i 0 ≤ s n^216 ∧ E i 1 ≤ -1}
    by_cases hi : pair n E i ∈ R n
    · have hi' : (0 < E i 0 ∧ E i 0 < s n^216) ∧ E i 1 ≤ -1 := hi
      have hT : i ∈ T := ⟨hi'.1.1, hi'.1.2.le, hi'.2⟩
      rw [Set.indicator_of_mem hi]
      split_ifs with h
      · exact le_rfl
      · exact (h hT).elim
    · rw [Set.indicator_of_notMem hi]
      split_ifs <;> norm_num
  have hout := threshold_seed_bound hn.ne' (thresholdScale_pos hn) hs ha.1 ha.2 E hl hh hr he₃
    (hz 0 hbad.2.1) (hz 2 hbad.2.2)
  rw [thresholdScale_pow, ← Real.rpow_neg (Nat.cast_nonneg n),
    show -(-(↑(100 : ℕ) : ℝ)/2000) = 1/20 by norm_num] at hout
  exact (not_le_of_gt hout) hE

lemma threshold_divergence (h : Rate.ProbRate fun n => matsLaw 2 n {W |
    mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ (n : ℝ) ^ (1 / 20 : ℝ)}) :
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  intro B
  have hp : Tendsto (fun n : ℕ => (n : ℝ) ^ (1 / 20 : ℝ)) atTop atTop :=
    (tendsto_rpow_atTop (by norm_num : (0 : ℝ) < 1 / 20)).comp tendsto_natCast_atTop_atTop
  apply Rate.rateIdeal_probRate.mono_eventually (fun _ => prob_le_one) _ h
  filter_upwards [hp.eventually (eventually_ge_atTop B)] with n hn
  exact measure_mono fun W hW => hW.trans hn

/-- A globally Lipschitz zero pivot and a bounded atom-free piecewise gate can still give divergent moments. -/
lemma threshold_witness :
    thresholdWitness.gateCont (fun _ => 0) ∧ thresholdWitness.scalarCont (fun _ => 1) ∧
    thresholdWitness.pivot 2 = 0 ∧ LipschitzWith 2 (thresholdWitness.φ 2) ∧
    Limits.PseudoLipschitz thresholdRampExpr.eval 2 0 ∧ thresholdRampExpr.WF ∧
    thresholdRampExpr.NoKinkAtom (thresholdWitness.law 2)
      (fun u => Fin.append (fun l : Fin 1 => thresholdWitness.star 2 l) u) ∧
      (∀ (u : Row 2) (θ : Row 1), thresholdRampExpr.eval (Fin.append θ u) = thresholdWitness.φ 2 (u, θ)) ∧
    thresholdTransposeExpr.WF ∧
      (∀ (u : Row 3) (θ : Row 1), thresholdTransposeExpr.eval (Fin.append θ u) = thresholdWitness.φ 3 (u, θ)) ∧
    thresholdTransposeExpr.NoKinkAtom (thresholdWitness.law 3)
      (fun u => Fin.append (fun l : Fin 1 => thresholdWitness.star 3 l) u) ∧
    (∀ (u : Row 3) (θ : Row 1), |thresholdWitness.φ 3 (u, θ)| ≤ 1) ∧
    ∀ B : ℝ, Rate.ProbRate fun n => matsLaw 2 n {W |
      mom 4 (GenX.colOf (thresholdWitness.rows 4 n W) 3) ≤ B} := by
  let h := threshold_regular
  refine ⟨h.1, h.2.1, h.2.2.1, threshold_pivot_lipschitz, thresholdRampExpr_pl, thresholdRampExpr_wf, ?_,
    thresholdRampExpr_eval,
    thresholdTransposeExpr_wf, thresholdTransposeExpr_eval, thresholdTransposeExpr_noKinkAtom, ?_,
    threshold_divergence threshold_growth⟩
  · intro j
    fin_cases j <;> trivial
  intro u θ
  change |if 0 < eg u 2 - eg u 1 + (eg u 1)^7 then (1 : ℝ) else 0| ≤ 1
  split_ifs <;> norm_num

end TensorEngine.Programs.RankFree
