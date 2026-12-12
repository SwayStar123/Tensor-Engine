import TensorEngine.Proofs.RankFree.SpikeTails
import TensorEngine.Proofs.RankFree.GrowthBounds
import TensorEngine.Proofs.ProgramsAS.Witness
import Mathlib.Probability.Independence.Basic

open Finset Filter MeasureTheory ProbabilityTheory Set
open scoped Classical ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.RankFree

/-- Any two distinct coordinates of a standard Gaussian row have the product law. -/
lemma stdPi_pair {n : ℕ} {i j : Fin n} (hij : i ≠ j) :
    MeasurePreserving (fun z : Row n => (z i,z j)) (stdPi n)
      ((gaussianReal 0 1).prod (gaussianReal 0 1)) := by
  let ν := gaussianReal 0 1
  let μ : Fin n → Measure ℝ := fun _ => ν
  have h : iIndepFun (fun i (z : Row n) => z i) (stdPi n) :=
    iIndepFun_pi (μ := μ) (X := fun _ => id) (fun _ => aemeasurable_id)
  refine ⟨(measurable_pi_apply i).prodMk (measurable_pi_apply j), ?_⟩
  rw [(h.indepFun hij).map_prod_eq_prod_map_map (measurable_pi_apply i).aemeasurable
    (measurable_pi_apply j).aemeasurable]
  exact congrArg₂ Measure.prod (measurePreserving_eval (μ := μ) i).map_eq
    (measurePreserving_eval (μ := μ) j).map_eq

/-- Distinct Gaussian columns of the iid array are independent. -/
lemma weightLaw_pair_columns {n k : ℕ} {i j : Fin k} (hij : i ≠ j) :
    MeasurePreserving (fun E : Fin n → Row k => ((fun r => E r i),(fun r => E r j)))
      (Limits.weightLaw n k) ((stdPi n).prod (stdPi n)) := by
  let ν := gaussianReal 0 1
  have h₁ := measurePreserving_pi (fun _ : Fin n => stdPi k) (fun _ : Fin n => ν.prod ν)
    (fun _ => stdPi_pair hij)
  have h₂ := measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin n) (fun _ => ν) (fun _ => ν)
  exact h₂.comp h₁

/-- Ties between distinct entries of a standard Gaussian column occur on a null set. -/
lemma stdPi_injective_ae (n : ℕ) : ∀ᵐ z : Row n ∂(stdPi n), Function.Injective z := by
  classical
  refine ae_iff.mpr ?_
  let B (i j : Fin n) := {z : Row n | i ≠ j ∧ z i = z j}
  have h0 (i j : Fin n) : stdPi n (B i j) = 0 := by
    by_cases hij : i = j
    · simp [B, hij]
    · have hm := stdPi_pair hij
      let E : Set (ℝ × ℝ) := {p | p.1 = p.2}
      have hE : MeasurableSet E := measurableSet_eq_fun measurable_fst measurable_snd
      have hpre : B i j = (fun z : Row n => (z i, z j)) ⁻¹' E := by
        ext z; simp [B, E, hij]
      rw [hpre, hm.measure_preimage hE.nullMeasurableSet, Measure.prod_apply hE]
      have hsec (x : ℝ) : Prod.mk x ⁻¹' E = {x} := by ext y; simp [E, eq_comm]
      let : NullSingletonClass (gaussianReal 0 1) := nullSingletonClass_gaussianReal one_ne_zero
      simp [hsec]
  have hbad : {z : Row n | ¬ Function.Injective z} ⊆ ⋃ i, ⋃ j, B i j := by
    intro z hz
    change ¬ Function.Injective z at hz
    unfold Function.Injective at hz
    push_neg at hz
    obtain ⟨i,j,hz,hij⟩ := hz
    exact mem_iUnion.2 ⟨i, mem_iUnion.2 ⟨j, hij, hz⟩⟩
  refine le_antisymm ((measure_mono hbad).trans (measure_iUnion_le _ |>.trans ?_)) bot_le
  apply (ENNReal.tsum_eq_zero.2 _).le
  intro i
  exact le_antisymm ((measure_iUnion_le _).trans (ENNReal.tsum_eq_zero.2 (h0 i)).le) bot_le

/-- Probability of one distinguished hit and no other hits in a larger measurable set. -/
lemma iid_exactly_one_inner {n : ℕ} (ν : Measure ℝ) [IsProbabilityMeasure ν]
    {A B : Set ℝ} (hA : MeasurableSet A) (hB : MeasurableSet B) (hAB : A ⊆ B) :
    (Measure.pi fun _ : Fin n => ν) {z | ∃ i, z i ∈ A ∧ ∀ j ≠ i, z j ∉ B} =
      (n : ℝ≥0∞) * ν A * (ν Bᶜ) ^ (n-1) := by
  let S (i j : Fin n) : Set ℝ := if j = i then A else Bᶜ
  let F (i : Fin n) : Set (Row n) := univ.pi (S i)
  have hf (i : Fin n) (z : Row n) : z ∈ F i ↔ z i ∈ A ∧ ∀ j ≠ i, z j ∉ B := by
    constructor
    · intro hz
      refine ⟨by simpa [S] using hz i (mem_univ i), fun j hj => ?_⟩
      simpa [S, hj] using hz j (mem_univ j)
    · rintro ⟨ha, hb⟩ j _
      by_cases h : j = i
      · subst j; simp [S, ha]
      · simp [S, h, hb j h]
  have he : {z : Row n | ∃ i, z i ∈ A ∧ ∀ j ≠ i, z j ∉ B} = ⋃ i, F i := by ext z; simp [hf]
  have hd : Pairwise (fun i j => Disjoint (F i) (F j)) := by
    intro i j hij
    exact Set.disjoint_left.mpr fun z hz hz' => ((hf j z).mp hz').2 i hij (hAB ((hf i z).mp hz).1)
  have hm (i : Fin n) : MeasurableSet (F i) :=
    MeasurableSet.univ_pi fun j => by by_cases h : j = i <;> simp [S, h, hA, hB.compl]
  rw [he, measure_iUnion hd hm, tsum_fintype]
  have hprob (i : Fin n) : (Measure.pi fun _ : Fin n => ν) (F i) =
      ν A * (ν Bᶜ) ^ (n-1) := by
    unfold F
    rw [Measure.pi_pi, ← prod_erase_mul _ _ (mem_univ i)]
    have hP : ∏ j ∈ univ.erase i, ν (S i j) = (ν Bᶜ) ^ (n-1) := by
      calc
        _ = ∏ j ∈ univ.erase i, ν Bᶜ := prod_congr rfl fun j hj => by simp [S, (mem_erase.mp hj).1]
        _ = _ := by simp
    rw [hP]
    simp [S, mul_comm]
  simp only [hprob, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

/-- The Gaussian single-spike event has a width-independent positive lower bound. -/
lemma gaussian_single_spike_probability :
    ∃ c > (0 : ℝ≥0∞), ∀ n > 0, c ≤ stdPi n {z |
      ∃ i, |z i| < (1 : ℝ) / (32*n) ∧ ∀ j ≠ i, (1 : ℝ) / (4*n) ≤ |z j|} := by
  obtain ⟨C, hC, hmass⟩ := TensorEngine.ProgramsAS.Witness.gauss_Ioo_ge
  refine ⟨ENNReal.ofReal (C/64), ENNReal.ofReal_pos.2 (by positivity), fun n hn => ?_⟩
  let ν := gaussianReal 0 1
  let A := Ioo (-(1 / (32*(n : ℝ)))) (1 / (32*(n : ℝ)))
  let B := Ioo (-(1 / (4*(n : ℝ)))) (1 / (4*(n : ℝ)))
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  have hab : 1 / (32 * (n : ℝ)) ≤ 1 / (4 * (n : ℝ)) :=
    div_le_div_of_nonneg_left zero_le_one (by positivity) (by linarith)
  have hA : MeasurableSet A := measurableSet_Ioo
  have hB : MeasurableSet B := measurableSet_Ioo
  have hAB : A ⊆ B := Ioo_subset_Ioo (neg_le_neg hab) hab
  have hset : {z : Row n | ∃ i, |z i| < 1 / (32 * (n : ℝ)) ∧
      ∀ j ≠ i, 1 / (4 * (n : ℝ)) ≤ |z j|} =
      {z : Row n | ∃ i, z i ∈ A ∧ ∀ j ≠ i, z j ∉ B} := by
    ext z
    have hA' (x : ℝ) : x ∈ A ↔ |x| < 1/(32*(n:ℝ)) := abs_lt.symm
    have hB' (x : ℝ) : x ∈ B ↔ |x| < 1/(4*(n:ℝ)) := abs_lt.symm
    simp only [Set.mem_setOf_eq, hA', hB', not_lt]
  rw [hset]
  change ENNReal.ofReal (C / 64) ≤ (Measure.pi fun _ : Fin n => ν) _
  rw [iid_exactly_one_inner ν hA hB hAB]
  have hL : C * (1 / (32 * (n : ℝ))) ≤ ν.real A := by
    have hl := hmass (1 / (32 * (n : ℝ))) (by positivity)
      ((div_le_iff₀ (by positivity)).2 (by linarith))
    exact (ENNReal.toReal_ofReal (by positivity)).symm.trans_le (ENNReal.toReal_mono (measure_ne_top ν A) hl)
  have hU : ν.real B ≤ 1 / (2 * (n : ℝ)) := by
    have h : ν B ≤ ENNReal.ofReal (2*(1/(4*(n:ℝ)))) :=
      TensorEngine.ProgramsAS.Witness.gauss_Ioo_le
    have hh := ENNReal.toReal_mono ENNReal.ofReal_ne_top h
    rw [ENNReal.toReal_ofReal (by positivity)] at hh
    exact hh.trans_eq (by ring)
  have hq : 1 - 1 / (2 * (n : ℝ)) ≤ ν.real Bᶜ := by
    unfold Measure.real
    rw [prob_compl_eq_one_sub hB, ENNReal.toReal_sub_of_le prob_le_one ENNReal.one_ne_top, ENNReal.toReal_one]
    change (ν B).toReal ≤ 1 / (2 * (n : ℝ)) at hU
    linarith only [hU]
  have hb : (1/2 : ℝ) ≤ (ν.real Bᶜ) ^ (n-1) := by
    have hh : (1 / (2*(n:ℝ))) ≤ 1 := (div_le_iff₀ (by positivity)).2 (by linarith)
    have hbern := one_add_mul_sub_le_pow (n := n-1) (a := 1-1/(2*(n:ℝ))) (by linarith)
    rw [show (1:ℝ) - 1/(2*(n:ℝ)) - 1 = -(1/(2*(n:ℝ))) by ring, mul_neg] at hbern
    have hcast : ((n-1 : ℕ) : ℝ) ≤ (n : ℝ) := by exact_mod_cast Nat.sub_le n 1
    have hdiv := mul_le_mul_of_nonneg_right hcast (by positivity : 0 ≤ 1/(2*(n:ℝ)))
    have he : (n : ℝ)*(1/(2*(n:ℝ))) = 1/2 := by field_simp
    refine le_trans ?_ (hbern.trans (pow_le_pow_left₀ (sub_nonneg.mpr hh) hq _))
    linarith only [hdiv, he]
  rw [ENNReal.ofReal_le_iff_le_toReal (by finiteness)]
  rw [ENNReal.toReal_mul, ENNReal.toReal_mul, ENNReal.toReal_natCast, ENNReal.toReal_pow]
  have h := mul_le_mul (mul_le_mul_of_nonneg_left hL hn'.le) hb (by norm_num)
    (mul_nonneg hn'.le ENNReal.toReal_nonneg)
  change C / 64 ≤ (n : ℝ) * ν.real A * (ν.real Bᶜ) ^ (n-1)
  exact le_trans (by field_simp; norm_num) h


/-- A shifted interval has Gaussian mass at most its length. -/
private lemma gaussian_interval_le (x : ℝ) {r : ℝ} (hr : 0 ≤ r) :
    gaussianReal 0 1 (Icc (x-r) (x+r)) ≤ ENNReal.ofReal (2*r) := by
  rw [gaussianReal_apply 0 one_ne_zero]
  calc
    _ ≤ ∫⁻ _ in Icc (x-r) (x+r), (1 : ℝ≥0∞) := lintegral_mono fun z => by
      rw [gaussianPDF_def]
      exact ENNReal.ofReal_le_one.mpr (TensorEngine.ProgramsAS.Witness.pdf_le_one z)
    _ = _ := by rw [setLIntegral_const, one_mul, Real.volume_Icc]; congr 1; ring

/-- A sup-norm ball of radius r has Gaussian mass at most (2r)^d. -/
lemma stdPi_ball_le {d : ℕ} (x : Row d) {r : ℝ} (hr : 0 ≤ r) :
    stdPi d (Metric.closedBall x r) ≤ ENNReal.ofReal ((2*r)^d) := by
  have he : Metric.closedBall x r = Set.univ.pi (fun i => Icc (x i-r) (x i+r)) := by
    ext z
    rw [Metric.mem_closedBall, dist_eq_norm, pi_norm_le_iff_of_nonneg hr]
    simp only [mem_univ_pi, Pi.sub_apply, Real.norm_eq_abs, abs_le, Set.mem_Icc]
    constructor
    · intro h i
      exact ⟨by linarith only [(h i).1], by linarith only [(h i).2]⟩
    · intro h i
      exact ⟨by linarith only [(h i).1], by linarith only [(h i).2]⟩
  rw [he]
  change (Measure.pi fun _ : Fin d => gaussianReal 0 1) _ ≤ _
  rw [Measure.pi_pi]
  refine (prod_le_prod' fun i _ => gaussian_interval_le (x i) hr).trans_eq ?_
  simp [ENNReal.ofReal_pow (by positivity : 0 ≤ 2*r)]

/-- Two independent Gaussian rows in dimension d are close with probability O(r^d). -/
lemma stdPi_close_pair_le {d : ℕ} {r : ℝ} (hr : 0 ≤ r) :
    ((stdPi d).prod (stdPi d)) {p | ‖p.1-p.2‖ ≤ r} ≤ ENNReal.ofReal ((2*r)^d) := by
  let A : Set (Row d × Row d) := {p | ‖p.1-p.2‖ ≤ r}
  have hA : MeasurableSet A := measurableSet_le (by fun_prop) measurable_const
  change ((stdPi d).prod (stdPi d)) A ≤ _
  rw [Measure.prod_apply hA]
  refine le_trans (lintegral_mono (g := fun _ => ENNReal.ofReal ((2*r)^d)) (fun x => ?_)) ?_
  swap
  · simp
  have he : Prod.mk x ⁻¹' A = Metric.closedBall x r := by
    ext y
    change ‖x-y‖ ≤ r ↔ _
    rw [Metric.mem_closedBall, dist_eq_norm, norm_sub_rev]
  rw [he]
  exact stdPi_ball_le x hr

private lemma weightLaw_pair_rows {n d : ℕ} {i j : Fin n} (hij : i ≠ j) :
    MeasurePreserving (fun E : Fin n → Row d => (E i,E j))
      (Limits.weightLaw n d) ((stdPi d).prod (stdPi d)) := by
  let μ : Fin n → Measure (Row d) := fun _ => stdPi d
  have hi : iIndepFun (fun i (E : Fin n → Row d) => E i) (Limits.weightLaw n d) :=
    iIndepFun_pi (μ := μ) (X := fun _ => id) (fun _ => aemeasurable_id)
  refine ⟨(measurable_pi_apply i).prodMk (measurable_pi_apply j), ?_⟩
  rw [(hi.indepFun hij).map_prod_eq_prod_map_map (measurable_pi_apply i).aemeasurable
    (measurable_pi_apply j).aemeasurable]
  exact congrArg₂ Measure.prod (measurePreserving_eval (μ := μ) i).map_eq
    (measurePreserving_eval (μ := μ) j).map_eq

/-- The relative number of ordered close pairs is small with a fixed
polynomial-in-radius bound, without any independence between different pairs. -/
lemma gaussian_close_pairs_markov {n d : ℕ} (hn : 0 < n) {r ε : ℝ}
    (hr : 0 ≤ r) (hε : 0 < ε) :
    Limits.weightLaw n d {E | ε ≤ avg fun i => ∑ j ∈ univ.erase i,
      if ‖E i-E j‖ ≤ r then (1 : ℝ) else 0} ≤ ENNReal.ofReal ((n : ℝ) * (2*r)^d / ε) := by
  let μ := Limits.weightLaw n d
  let A (i j : Fin n) : Set (Fin n → Row d) := {E | ‖E i-E j‖ ≤ r}
  let f (i j : Fin n) := (A i j).indicator (fun _ => (1 : ℝ))
  let Q (E : Fin n → Row d) := avg fun i => ∑ j ∈ univ.erase i, f i j E
  have hvm (i j : Fin n) : MeasurableSet (A i j) := measurableSet_le (by fun_prop) measurable_const
  have hfi (i j : Fin n) : Integrable (f i j) μ := (integrable_const _).indicator (hvm i j)
  have hQi : Integrable Q μ :=
    (integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => hfi i j).div_const _
  have hQ₀ (E : Fin n → Row d) : 0 ≤ Q E := avg_nonneg (fun i =>
    sum_nonneg (fun j _ => Set.indicator_nonneg (fun _ _ => zero_le_one) E))
  have hQ : ∫ E, Q E ∂μ ≤ (n : ℝ) * (2*r)^d := by
    unfold Q avg
    rw [integral_div, integral_finsetSum _ (fun i _ => integrable_finsetSum _ fun j _ => hfi i j)]
    have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr hn
    apply (div_le_iff₀ hn').2
    have hpair (i j : Fin n) (hij : i ≠ j) : ∫ E, f i j E ∂μ ≤ (2*r)^d := by
      rw [show (∫ E, f i j E ∂μ) = μ.real (A i j) from integral_indicator_one (hvm i j)]
      have he : A i j = (fun E : Fin n → Row d => (E i,E j)) ⁻¹' {p | ‖p.1-p.2‖ ≤ r} := rfl
      have hmeas : MeasurableSet {p : Row d × Row d | ‖p.1-p.2‖ ≤ r} :=
        measurableSet_le (by fun_prop) measurable_const
      have htail : μ (A i j) ≤ ENNReal.ofReal ((2*r)^d) := by
        rw [he, (weightLaw_pair_rows hij).measure_preimage hmeas.nullMeasurableSet]
        exact stdPi_close_pair_le hr
      exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top htail).trans_eq
        (ENNReal.toReal_ofReal (by positivity))
    have hsum (i : Fin n) : (∑ j ∈ univ.erase i, ∫ E, f i j E ∂μ) ≤ (n : ℝ)*(2*r)^d := by
      calc
        _ ≤ ∑ _j ∈ (univ : Finset (Fin n)).erase i, (2*r)^d := sum_le_sum fun j hj =>
          hpair i j (Ne.symm (mem_erase.mp hj).1)
        _ ≤ ∑ _j : Fin n, (2*r)^d := sum_le_sum_of_subset_of_nonneg (erase_subset _ _) (fun _ _ _ => by positivity)
        _ = _ := by simp [nsmul_eq_mul]
    have he (i : Fin n) : (∫ E, ∑ j ∈ univ.erase i, f i j E ∂μ) =
        ∑ j ∈ univ.erase i, ∫ E, f i j E ∂μ :=
      integral_finsetSum _ (fun j _ => hfi i j)
    simp_rw [he]
    calc
      _ ≤ ∑ _i : Fin n, (n : ℝ) * (2*r)^d := sum_le_sum fun i _ => hsum i
      _ = _ := by simp [nsmul_eq_mul, mul_assoc, mul_comm, mul_left_comm]
  have hM := mul_meas_ge_le_integral_of_nonneg (.of_forall hQ₀) hQi ε
  have hle := (le_div_iff₀ hε).2 (by simpa only [mul_comm] using hM.trans hQ)
  have ht := ENNReal.ofReal_le_ofReal hle
  rw [Measure.real, ENNReal.ofReal_toReal (measure_ne_top μ _)] at ht
  have he (E : Fin n → Row d) : Q E = avg (fun i => ∑ j ∈ univ.erase i,
      if ‖E i-E j‖ ≤ r then (1 : ℝ) else 0) := by
    unfold Q
    congr 1
  simpa [he, μ, mul_comm r (2:ℝ)] using ht


/-- A fixed positive fraction of iid standard Gaussian entries are at least one. -/
lemma gaussian_one_sided_positive_fraction :
    ∃ b > (0 : ℝ), Rate.ProbRate fun n => stdPi n {a |
      (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*b} := by
  let ν := gaussianReal 0 1
  let A : Set ℝ := Ici 1
  have hμ : 0 < ν.real A := ENNReal.toReal_pos
    ((TensorEngine.ProgramsAS.Witness.gauss_Ioo_pos.trans_le (measure_mono (by
      intro z hz; exact hz.1.le : Ioo (1:ℝ) 2 ⊆ A))).ne') (measure_ne_top ν _)
  refine ⟨ν.real A / 8, by positivity, ?_⟩
  have ht : Tendsto (fun n : ℕ => 4 / ((n : ℝ) * ν.real A)) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop.atTop_mul_const hμ)
  have hlim := ENNReal.tendsto_ofReal ht
  rw [ENNReal.ofReal_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hlim (.of_forall fun _ => bot_le) ?_
  filter_upwards [eventually_ge_atTop (1 : ℕ)] with n hn
  have h := iid_hitFraction_small (show 0 < n by omega) ν measurableSet_Ici hμ
  change stdPi n {a | (avg fun i => if 1 ≤ a i then (1 : ℝ) else 0) < 4*(ν.real A / 8)} ≤ _
  rw [show 4 * (ν.real A / 8) = ν.real A / 2 by ring]
  refine (measure_mono (t := {a : Row n |
    (avg fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) < ν.real A / 2}) ?_).trans h
  intro a ha
  change (avg fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) < ν.real A / 2
  have he : (fun i => A.indicator (fun _ => (1 : ℝ)) (a i)) =
      (fun i => if 1 ≤ a i then (1 : ℝ) else 0) := by
    funext i
    by_cases h : 1 ≤ a i <;> simp [A, h]
  rwa [he]

/-- The Gaussian trigger mean and the sparse bump occupancy have joint
probability bounded below uniformly in width. -/
lemma gaussian_coded_base_event :
    ∃ p > (0 : ℝ≥0∞), ∀ n > 0, p ≤ Limits.weightLaw n 9 {E |
      (1/4 : ℝ) < √(n : ℝ) * avg (fun i => E i 0) ∧
      √(n : ℝ) * avg (fun i => E i 0) < 1/2 ∧
      ∃ i, |E i 6| < (1 : ℝ) / (32*n) ∧ ∀ j ≠ i, (1 : ℝ) / (4*n) ≤ |E j 6|} := by
  let ν := gaussianReal 0 1
  let A : Set ℝ := Ioo (1/4 : ℝ) (1/2)
  have hp : 0 < ν A := by
    letI : ν.IsOpenPosMeasure := ⟨fun U hU hne hzero =>
      hU.measure_ne_zero volume hne (gaussianReal_absolutelyContinuous' 0 one_ne_zero hzero)⟩
    exact isOpen_Ioo.measure_pos _ ⟨1/3, by norm_num, by norm_num⟩
  obtain ⟨c,hc,hc'⟩ := gaussian_single_spike_probability
  refine ⟨(ν A)*c, ENNReal.mul_pos hp.ne' hc.ne', fun n hn => ?_⟩
  let B : Set (Row n) := {z | ∃ i, |z i| < (1 : ℝ)/(32*n) ∧
    ∀ j ≠ i, (1 : ℝ)/(4*n) ≤ |z j|}
  let C : Set (Row n) := (fun x : Row n => √(n:ℝ)*avg x) ⁻¹' A
  have hBm : MeasurableSet B := by
    have he : B = ⋃ i : Fin n, ({z : Row n | |z i| < (1 : ℝ)/(32*n)} ∩
        ⋂ j : Fin n, {z : Row n | j ≠ i → (1 : ℝ)/(4*n) ≤ |z j|}) := by ext z; simp [B]
    rw [he]
    refine MeasurableSet.iUnion fun i => (measurableSet_lt (measurable_pi_apply i).abs measurable_const).inter
      (MeasurableSet.iInter fun j => ?_)
    by_cases h : j ≠ i
    · have hs : {z : Row n | j ≠ i → (1 : ℝ)/(4*n) ≤ |z j|} = {z | (1 : ℝ)/(4*n) ≤ |z j|} := by
        ext z; simp [h]
      rw [hs]
      exact measurableSet_le measurable_const (measurable_pi_apply j).abs
    · simp [h]
  have hm := stdPi_normalized_mean hn
  have hCm : MeasurableSet C := hm.measurable measurableSet_Ioo
  have hC : stdPi n C = ν A := hm.measure_preimage measurableSet_Ioo.nullMeasurableSet
  let f (E : Fin n → Row 9) := ((fun i => E i 0),(fun i => E i 6))
  have hf : MeasurePreserving f (Limits.weightLaw n 9) ((stdPi n).prod (stdPi n)) :=
    weightLaw_pair_columns (by decide : (0 : Fin 9) ≠ 6)
  have he : {E : Fin n → Row 9 |
      (1/4 : ℝ) < √(n : ℝ) * avg (fun i => E i 0) ∧
      √(n : ℝ) * avg (fun i => E i 0) < 1/2 ∧
      ∃ i, |E i 6| < (1 : ℝ) / (32*n) ∧ ∀ j ≠ i, (1 : ℝ) / (4*n) ≤ |E j 6|} =
      f ⁻¹' (C ×ˢ B) := by
    ext E
    simp [f, C, B, A, and_assoc]
  rw [he, hf.measure_preimage (hCm.prod hBm).nullMeasurableSet, Measure.prod_prod, hC]
  gcongr
  exact hc' n hn


/-- Pulling any fixed number of columns back from the iid law preserves
the Gaussian maximum event by a finite union bound. -/
lemma gaussian_max_array {k : ℕ} {δ : ℝ} (hδ : 0 < δ) :
    Rate.ProbRate fun n => Limits.weightLaw n k {E | ∃ j i, (n : ℝ)^δ < |E i j|} := by
  let A (n : ℕ) : Set (Row n) := {z | ∃ i, (n : ℝ)^δ < |z i|}
  have hA (n : ℕ) : MeasurableSet (A n) := by
    have he : A n = ⋃ i : Fin n, {z : Row n | (n : ℝ)^δ < |z i|} := by ext z; simp [A]
    rw [he]
    exact MeasurableSet.iUnion fun i => measurableSet_lt measurable_const (measurable_pi_apply i).abs
  have hrate : Rate.ProbRate fun n => ∑ _j : Fin k, stdPi n (A n) :=
    Rate.rateIdeal_probRate.finset_sum univ (fun _ _ => gaussian_max_power hδ)
  refine Rate.rateIdeal_probRate.mono (fun n => ?_) hrate
  let B (j : Fin k) := (fun E : Fin n → Row k => fun i => E i j) ⁻¹' A n
  have he : {E : Fin n → Row k | ∃ j i, (n : ℝ)^δ < |E i j|} = ⋃ j, B j := by
    ext E
    simp [B,A]
  rw [he]
  refine (measure_iUnion_fintype_le _ _).trans (sum_le_sum fun j _ => ?_)
  exact ((weightLaw_column n k j).measure_preimage (hA n).nullMeasurableSet).le

/-- The five feature columns are iid Gaussian, by one cyclic reindexing and
one prefix restriction. -/
lemma coded_feature_columns (n : ℕ) :
    MeasurePreserving (fun E : Fin n → Row 9 => fun i (j : Fin 5) => E i ⟨j.val+1, by omega⟩)
      (Limits.weightLaw n 9) (Limits.weightLaw n 5) := by
  let e := (Equiv.addRight (1 : Fin 9)).symm
  have hrow : MeasurePreserving (fun v : Row 9 => fun j => v (j+1)) (stdPi 9) (stdPi 9) := by
    have h := measurePreserving_piCongrLeft (fun _ : Fin 9 => gaussianReal 0 1) e
    have he : (⇑(MeasurableEquiv.piCongrLeft (fun _ : Fin 9 => ℝ) e)) =
        (fun v : Row 9 => fun j => v (j+1)) := by
      funext v j
      rw [show j = e (e.symm j) from (e.apply_symm_apply j).symm,
        MeasurableEquiv.piCongrLeft_apply_apply]
      simp [e]
    simpa only [stdPi, he] using h
  have hshift : MeasurePreserving (fun E : Fin n → Row 9 => fun i j => E i (j+1))
      (Limits.weightLaw n 9) (Limits.weightLaw n 9) :=
    measurePreserving_pi (fun _ : Fin n => stdPi 9) (fun _ => stdPi 9) (fun _ => hrow)
  have hrestrict : MeasurePreserving (StableDeg.firstCols (n := n) (show 5 ≤ 9 by decide))
      (Limits.weightLaw n 9) (Limits.weightLaw n 5) :=
    ⟨StableDeg.measurable_firstCols _, StableDeg.weightLaw_map_firstCols _⟩
  have h := hrestrict.comp hshift
  have he : StableDeg.firstCols (show 5 ≤ 9 by decide) ∘ (fun E : Fin n → Row 9 => fun i j => E i (j+1)) =
      (fun E : Fin n → Row 9 => fun i (j : Fin 5) => E i ⟨j.val+1, by omega⟩) := by
    funext E i j
    change E i ((Fin.castLE (show 5 ≤ 9 by decide) j) + 1) = E i ⟨j.val+1, by omega⟩
    congr 1
    apply Fin.eq_of_val_eq
    rw [Fin.val_add]
    simp [Nat.mod_eq_of_lt (show j.val+1 < 9 by omega)]
  simpa only [he] using h

end TensorEngine.Programs.RankFree
