import TensorEngine.Proofs.StableDegree.Moments.GVar
import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimRate.Support
import TensorEngine.Proofs.VardimRate.Witnesses

open MeasureTheory Filter
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (S : Spec C)
variable {T : ℕ} {L Lψ : ℝ} {p pψ : ℕ}

namespace Forward

/-- P72 (25) reads each within-matrix Gram entry at its original source width. -/
theorem gram_tracks (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k < T)
    (hA : Tracks T (fun n E => sampleFactor S n T k E) (refFactor S T k))
    {a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) (hm : S.mat a = S.mat b) :
    Tracks T (fun n E => sampleGram S n T k E a b) (refGram S T k a b) := by
  -- Both forward uses read the source class of their common matrix.
  let c := S.inputClass a
  have hbc : S.inputClass b = c := by
    simp [c, Spec.inputClass, hf a (ha.trans_lt hk), hf b (hb.trans_lt hk), hm]
  let x := inp (fun _ => 1) (rowGate S T) k
  let f (u : Fin k → ℝ) := x a u * x b u
  -- The prefix-input product is the test in the definition of the reference Gram.
  have hgate (j : ℕ) : ∃ (Lj : ℝ) (pj : ℕ), Limits.PseudoLipschitz (rowGate S T j) Lj pj := by
    by_cases hj : j < T
    · refine ⟨L, p, fun u v => ?_⟩
      simpa only [rowGate, if_pos hj] using S.rowInput_pseudoLipschitz P hj j u v
    · refine ⟨0, 0, fun u v => ?_⟩
      simp [rowGate, hj]
  obtain ⟨Lf, pf, hpl⟩ := pseudoLipschitz_gram (fun _ => 1) (rowGate S T) hgate k a b
  have havg : Tracks T (fun n E => linearAverage n c f (sampleFactor S n T k E) E)
      (refGram S T k a b) :=
    class_average_tracks hk.le c (fun n E => sampleFactor S n T k E) (refFactor S T k) hA f hpl
  intro ε hε s
  obtain ⟨K, hK⟩ := havg ε hε s
  refine ⟨K, fun n hn => ?_⟩
  have hwidth : n c ≤ outerWidth n := Finset.le_sup (Finset.mem_univ c)
  have hq : (outerWidth n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr ((hn c).trans_le hwidth).ne'
  let r := Real.sqrt (outerWidth n) / Real.sqrt (n c)
  have hr : r ^ 2 = (outerWidth n : ℝ) / n c := by
    simp only [r, div_pow, Real.sq_sqrt (Nat.cast_nonneg (outerWidth n)),
      Real.sq_sqrt (Nat.cast_nonneg (n c))]
  have hgram (E : Seeds n T) :
      sampleGram S n T k E a b = linearAverage n c f (sampleFactor S n T k E) E := by
    let G := resampled S n T k E
    -- Each padded input carries one width factor on the active rows.
    have hx (j : ℕ) (hj : j ≤ k) (hc : S.inputClass j = c) (i : Fin (outerWidth n)) :
        GenX.xin (paddedInput S T n) G j i = if i.val < n c then r * x j (G i) else 0 := by
      simp only [GenX.xin, dif_pos hj, paddedInput, hc, r, x, inp, one_mul]
    have hprod (i : Fin (outerWidth n)) :
        GenX.xin (paddedInput S T n) G a i * GenX.xin (paddedInput S T n) G b i =
          if i.val < n c then r ^ 2 * f (G i) else 0 := by
      rw [hx a ha rfl, hx b hb hbc]
      by_cases hi : i.val < n c
      · simp only [if_pos hi, f]
        ring
      · simp only [if_neg hi, zero_mul]
    calc
      sampleGram S n T k E a b =
          (∑ i : Fin (outerWidth n), if i.val < n c then r ^ 2 * f (G i) else 0) / outerWidth n := by
        change (∑ i, GenX.xin (paddedInput S T n) G a i * GenX.xin (paddedInput S T n) G b i) /
          (outerWidth n : ℝ) = _
        simp only [hprod]
      -- Drop the zero padding and cancel its squared scale against the outer width.
      _ = (r ^ 2 * ∑ i : Fin (n c), f (G (rowIndex n c i))) / outerWidth n := by
        simp only [sum_pad hwidth (fun i => r ^ 2 * f (G i)), rowIndex, Finset.mul_sum]
      _ = (∑ i : Fin (n c), f (G (rowIndex n c i))) / n c := by
        rw [hr, div_mul_comm, mul_div_cancel_right₀ _ hq]
      -- On each retained row the resampled history is the sample factor applied to its innovations.
      _ = linearAverage n c f (sampleFactor S n T k E) E := by
        simp only [linearAverage, G, resampled_row S n hk.le E]
  simpa only [hgram] using hK n hn

private theorem sampleFactor_succ_entry (n : C → ℕ) {k : ℕ} (E : Seeds n T) (a t : Fin (k + 1)) :
    sampleFactor S n T (k + 1) E a t = cholRec S.mat (sampleGram S n T k E) a t := by
  -- Dropping the last innovation column recovers the same prefix of E.
  have hx (b : ℕ) (hb : b ≤ k) :
      GenX.xin (paddedInput S T n) (resampled S n T (k + 1) E) b =
        GenX.xin (paddedInput S T n) (resampled S n T k E) b :=
    StableDeg.xin_resGen_succ S.mat (fun _ => false) (X := paddedInput S T n)
      hb (prefixRows (n := n) (k + 1) E)
  -- Row a reads only inner products of inputs through a, including the case a = k.
  have ha : (a : ℕ) ≤ k := Nat.le_of_lt_succ a.isLt
  refine cholRec_congr S.mat (Γ := sampleGram S n T (k + 1) E) (Γ' := sampleGram S n T k E)
    a (fun c d hc hd => ?_) t
  exact congrArg₂ (ip (n := outerWidth n)) (hx c (hc.trans ha)) (hx d (hd.trans ha))

/-- Assemble an appended coefficient row and the previous block in the finite sup norm. -/
theorem factor_tracks_succ (P : PLProgram S T L p) {k : ℕ} (hk : k < T)
    (hA : Tracks T (fun n E => sampleFactor S n T k E) (refFactor S T k))
    (hrow : ∀ t : Fin (k + 1), Tracks T
      (fun n E => cholRec S.mat (sampleGram S n T k E) k t)
      (cholRec S.mat (refGram S T k) k t)) :
    Tracks T (fun n E => sampleFactor S n T (k + 1) E) (refFactor S T (k + 1)) := by
  classical
  intro ε hε s
  obtain ⟨K, hK⟩ := hA ε hε s
  choose R hR using fun t : Fin (k + 1) => hrow t ε hε s
  refine ⟨K + ∑ t, R t, fun n hn => ?_⟩
  let old : Set (Seeds n T) := {E | ε ≤ ‖sampleFactor S n T k E - refFactor S T k‖}
  let rowBad (t : Fin (k + 1)) : Set (Seeds n T) :=
    {E | ε ≤ ‖cholRec S.mat (sampleGram S n T k E) k t - cholRec S.mat (refGram S T k) k t‖}
  -- Outside these events the finite sup norm is small in every row and column.
  have hsub : {E : Seeds n T | ε ≤ ‖sampleFactor S n T (k + 1) E - refFactor S T (k + 1)‖}
      ⊆ old ∪ ⋃ t, rowBad t := by
    intro E hE
    -- Read membership in the deviation event as the norm inequality used below.
    change ε ≤ ‖sampleFactor S n T (k + 1) E - refFactor S T (k + 1)‖ at hE
    by_contra hgood
    simp only [old, rowBad, Set.mem_union, Set.mem_iUnion, Set.mem_setOf_eq,
      not_or, not_exists, not_le] at hgood
    have hsmall : ‖sampleFactor S n T (k + 1) E - refFactor S T (k + 1)‖ < ε := by
      refine (pi_norm_lt_iff hε).2 fun a => (pi_norm_lt_iff hε).2 fun t => ?_
      change ‖sampleFactor S n T (k + 1) E a t - refFactor S T (k + 1) a t‖ < ε
      rw [sampleFactor_succ_entry S n E a t]
      refine Fin.lastCases ?_ (fun i => ?_) a
      · -- The last reference row is the Cholesky row of the previous Gram matrix.
        simpa only [refFactor, limStage, Fin.lastCases_last, Fin.val_last] using hgood.2 t
      · by_cases ht : (t : ℕ) < k
        · -- Restrict the old block's norm bound to this entry.
          let D := sampleFactor S n T k E - refFactor S T k
          have hi : ‖D i‖ ≤ ‖D‖ := norm_le_pi_norm D i
          have hij : ‖D i ⟨t, ht⟩‖ < ε :=
            (norm_le_pi_norm (D i) ⟨t, ht⟩).trans_lt (hi.trans_lt hgood.1)
          simpa only [D, Pi.sub_apply, sampleFactor, refFactor, limStage, Fin.lastCases_castSucc,
            Fin.coe_castSucc, dif_pos ht] using hij
        · -- The extra column of every earlier row is zero in both factors.
          have hit : (i : ℕ) < (t : ℕ) := i.isLt.trans_le (le_of_not_gt ht)
          simpa only [refFactor, limStage, Fin.lastCases_castSucc, Fin.coe_castSucc, dif_neg ht,
            cholRec_gt S.mat (sampleGram S n T k E) hit, sub_zero, norm_zero] using hε
    exact (not_le.mpr hsmall) hE
  -- The finite union adds the constants, with the same width factor in every term.
  let μ := Limits.weightLaw (outerWidth n) T
  let w : ℝ≥0∞ := ((minDim n : ℝ≥0∞)⁻¹) ^ s
  calc
    _ ≤ μ (old ∪ ⋃ t, rowBad t) := measure_mono hsub
    _ ≤ μ old + ∑ t, μ (rowBad t) :=
      (measure_union_le _ _).trans (add_le_add le_rfl (measure_iUnion_fintype_le μ rowBad))
    _ ≤ (K : ℝ≥0∞) * w + ∑ t, (R t : ℝ≥0∞) * w :=
      add_le_add (hK n hn) (Finset.sum_le_sum fun t _ => hR t n hn)
    _ = ((K + ∑ t, R t : ℝ≥0) : ℝ≥0∞) * w := by
      rw [ENNReal.coe_add, ENNReal.ofNNReal_finsetSum, add_mul, Finset.sum_mul]

/-- P72 Lemma 5 applied to the finite forward recursion, with no rank-failure term. -/
theorem factor_tracks (P : PLProgram S T L p) (hf : S.Forward T) :
    ∀ k ≤ T, Tracks T (fun n E => sampleFactor S n T k E) (refFactor S T k) := by
  intro k
  induction k with
  | zero =>
    intro _ ε hε s
    refine ⟨0, fun n _ => ?_⟩
    -- The factor difference has no entries at stage zero.
    have hnorm (E : Seeds n T) : ‖sampleFactor S n T 0 E - refFactor S T 0‖ = 0 := by
      have hdiff : sampleFactor S n T 0 E - refFactor S T 0 = (0 : Fin 0 → Fin 0 → ℝ) :=
        Subsingleton.elim _ _
      rw [hdiff, norm_zero]
    -- A positive threshold makes the deviation event empty.
    have hempty : {E : Seeds n T | ε ≤ ‖sampleFactor S n T 0 E - refFactor S T 0‖} = ∅ := by
      refine Set.eq_empty_iff_forall_notMem.mpr fun E hE => ?_
      change ε ≤ ‖sampleFactor S n T 0 E - refFactor S T 0‖ at hE
      rw [hnorm E] at hE
      exact (not_le.mpr hε) hE
    calc
      Limits.weightLaw (outerWidth n) T {E | ε ≤ ‖sampleFactor S n T 0 E - refFactor S T 0‖} = 0 := by
        rw [hempty, measure_empty]
      _ ≤ (↑(0 : ℝ≥0) : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := zero_le
  | succ k ih =>
    intro hk
    have hlt : k < T := Nat.lt_of_succ_le hk
    have hA := ih hlt.le
    apply factor_tracks_succ S P hlt hA
    intro t
    apply chol_tracks S.mat k (fun n E => sampleGram S n T k E) (refGram S T k)
    · exact fun a ha b hb hm => gram_tracks S P hf hlt hA ha hb hm
    · exact fun u hu _ hz n hn => ae_sample_zero_pivot S P hf hu hlt.le hz n hn

theorem classTest_pl (c : C) (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    Limits.PseudoLipschitz (classTest S c ψ) |Lψ| pψ := by
  let m (u : Fin T → ℝ) (j : Fin T) := if S.outputClass j = c then u j else 0
  have hm (u : Fin T → ℝ) : ‖m u‖ ≤ ‖u‖ := by
    refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => ?_
    by_cases hj : S.outputClass j = c
    · simpa only [m, if_pos hj] using norm_le_pi_norm u j
    · simp [m, hj]
  have sub (u v : Fin T → ℝ) : m u - m v = m (u - v) := by
    funext j
    by_cases hj : S.outputClass j = c <;> simp [m, hj]
  intro u v
  refine (hψ.abs_const (m u) (m v)).trans ?_
  rw [sub]
  gcongr
  exacts [hm u, hm v, hm _]

private theorem measurable_cropped_resampled (P : PLProgram S T L p) (n : C → ℕ) :
    Measurable (fun E : Seeds n T => cropHistory S n (resampled S n T T E)) := by
  have hX : GenX.Meas (paddedInput S T n) := by
    intro q k
    -- The row gate is continuous before the horizon and zero afterwards.
    have hgate : Measurable (rowGate S T k) := by
      change Measurable (fun u : Fin k → ℝ => if k < T then S.rowInput u k else 0)
      by_cases hk : k < T
      · simpa only [if_pos hk] using (S.rowInput_pseudoLipschitz P hk k).continuous.measurable
      · simpa only [if_neg hk] using
          (measurable_const : Measurable (fun _ : Fin k → ℝ => (0 : ℝ)))
    refine measurable_pi_iff.mpr fun i => ?_
    -- The coordinate determines whether the input is scaled or padded with zero.
    by_cases hi : i.val < n (S.inputClass k)
    · simp only [paddedInput, ite_eq_left hi]
      exact (hgate.comp (measurable_pi_apply i)).const_mul _
    · simp only [paddedInput, ite_eq_right hi]
      exact measurable_const
  -- Restrict the innovations to the prefix expected by the resampling map.
  have hpref : Measurable (prefixRows (T := T) (n := n) T) :=
    measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun t =>
      (continuous_eg (k := T) t).measurable.comp (measurable_pi_apply i)
  have hres : Measurable (resampled S n T T) :=
    (GenX.measurable_resGen S.mat (fun _ => false) (paddedInput S T n) hX T).comp hpref
  refine measurable_pi_iff.mpr fun t => measurable_pi_iff.mpr fun i => ?_
  -- On an active output row the width bound supplies the index for the projection.
  by_cases hi : i < n (S.outputClass t)
  · simp only [cropHistory, dite_eq_left hi]
    exact (measurable_pi_apply t).comp
      ((measurable_pi_apply (rowIndex n (S.outputClass t) ⟨i, hi⟩)).comp hres)
  · simp only [cropHistory, dite_eq_right hi]
    exact measurable_const

/-- P72 (21)–(22) give the deviation event of the executed row test at every profile. -/
theorem executed_deviation_eq (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Continuous ψ) (n : C → ℕ) (hn : ∀ b, 0 < n b) (ε a : ℝ) :
    law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|} =
      Limits.weightLaw (outerWidth n) T {E |
        ε ≤ ‖linearAverage n c (classTest S c ψ) (sampleFactor S n T T E) E - a‖} := by
  let B : Set (Fin T → ℕ → ℝ) := {H | ε ≤ |empiricalAverage S n H c ψ - a|}
  -- The class average is continuous in the history because its mask is fixed.
  have hB : MeasurableSet B := by
    have havg : Continuous (fun H : Fin T → ℕ → ℝ => empiricalAverage S n H c ψ) := by
      unfold empiricalAverage
      refine (continuous_finsetSum _ fun i _ => hψ.comp (continuous_pi fun t => ?_)).div_const _
      unfold history
      split_ifs
      · exact (continuous_apply (i : ℕ)).comp (continuous_apply t)
      · exact continuous_const
    exact measurableSet_le measurable_const (havg.measurable.sub_const a).abs
  have hexec : Measurable (fun W => execute S n W T) :=
    measurable_pi_iff.mpr fun t => measurable_pi_iff.mpr fun i =>
      (continuous_execute S n P.momentFree (fun k hk => (P.pl k hk).continuous) T le_rfl t i).measurable
  -- On each class row, cropping keeps exactly the coordinates selected by the test.
  have havg (E : Seeds n T) : empiricalAverage S n (cropHistory S n (resampled S n T T E)) c ψ =
      linearAverage n c (classTest S c ψ) (sampleFactor S n T T E) E := by
    unfold empiricalAverage linearAverage
    apply congrArg (fun x : ℝ => x / n c)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← resampled_row S n le_rfl E (rowIndex n c i)]
    unfold classTest
    apply congrArg ψ
    funext t
    by_cases ht : S.outputClass t = c
    · have hi : (i : ℕ) < n (S.outputClass t) := by simpa only [ht] using i.isLt
      -- Both embeddings select the same natural coordinate in the padded array.
      have hrow : rowIndex n (S.outputClass t) ⟨i, hi⟩ = rowIndex n c i := Fin.ext rfl
      simpa only [history, if_pos ht, cropHistory, dif_pos hi] using
        congrArg (fun j : Fin (outerWidth n) => resampled S n T T E j t) hrow
    · simp only [history, if_neg ht]
  -- Evaluate the common history law on the deviation set and identify its seed preimage.
  change law S n ((fun W => execute S n W T) ⁻¹' B) = _
  rw [← Measure.map_apply hexec hB, resampled_law S P hf le_rfl n hn,
    Measure.map_apply (measurable_cropped_resampled S P n) hB]
  simp only [B, Set.preimage_ofPred_eq, havg, Real.norm_eq_abs]

/-- P72 (26) for the executed test against the triangular Gaussian reference. -/
theorem executed_reference_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ProfileBound s fun n => law S n {W |
      ε ≤ |empiricalAverage S n (execute S n W T) c ψ - referenceMean S c ψ|} := by
  obtain ⟨K, hK⟩ := class_average_tracks (T := T) le_rfl c
    (fun n E => sampleFactor S n T T E) (refFactor S T T) (factor_tracks S P hf T le_rfl)
    (classTest S c ψ) (classTest_pl S c ψ hψ) ε hε s
  refine ⟨K, fun n hn => ?_⟩
  -- Apply the resampling identity at the fixed profile before using its rate.
  calc
    law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - referenceMean S c ψ|} =
        Limits.weightLaw (outerWidth n) T {E |
          ε ≤ ‖linearAverage n c (classTest S c ψ) (sampleFactor S n T T E) E - referenceMean S c ψ‖} :=
      executed_deviation_eq S P hf c ψ hψ.continuous n hn ε (referenceMean S c ψ)
    _ ≤ (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := hK n hn

/-- Identify the unit-ratio limit on the diagonal sequence of widths. -/
theorem unit_realLimit_eq_of_profile_rate (P : PLProgram S T L p) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ) (a : ℝ)
    (ha : ∀ ε > 0, ProfileBound 1 fun n => law S n {W |
      ε ≤ |empiricalAverage S n (execute S n W T) c ψ - a|}) : S.realLimit (fun _ => 1) c ψ = a := by
  let n (m : ℕ) (_ : C) := m
  -- Every positive diagonal width has ratio exactly one.
  have hn (b : C) : Tendsto (fun m : ℕ => (n m b : ℝ) / m) atTop (𝓝 1) :=
    tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (Nat.cast_ne_zero.mpr hm)).symm)
  have hreal := (netsor_master_vardim_real_pl S P c ψ hψ (fun _ => 1)
    (fun _ => zero_lt_one) n hn).1
  apply CvP.unique hreal
  intro ε hε
  obtain ⟨K, hK⟩ := ha ε hε
  -- The profile bound on this diagonal is the inverse-width rate for the same observable.
  apply Rate.rateIdeal_invRate.null
  refine ⟨(K : ℝ≥0∞), ENNReal.coe_ne_top, fun m hm => ?_⟩
  have hmin : minDim (n m) = m := by simp only [minDim, n, Finset.inf'_const]
  simpa only [hmin, pow_one, div_eq_mul_inv] using hK (n m) (fun _ => hm)

/-- P72 (25), forward hats have unit scale and the reverse-history vector vanishes at every stage. -/
theorem stage_eq_one (hf : S.Forward T) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) :
    S.stage ρ T = S.stage (fun _ => 1) T := by
  induction T with
  | zero => rfl
  | succ k ih =>
    let st := S.stage (fun _ => 1) k
    have hold : S.stage ρ k = st := ih (fun t ht => hf t (ht.trans (Nat.lt_succ_self k)))
    change (S.stage ρ k).step S ρ k = st.step S (fun _ => 1) k
    rw [hold]
    have hcross : st.cross S k = 0 := by
      funext t
      have hr : ¬ S.reverse k t := fun h => h.2
        ((hf t (t.isLt.trans (Nat.lt_succ_self k))).trans (hf k (Nat.lt_succ_self k)).symm)
      simp [Stage.cross, hr]
    have hcoef : st.coefVec S ρ k = st.coefVec S (fun _ => 1) k := by
      simp [Stage.coefVec, hcross]
    have hscale (i : ℕ) (hi : i ≤ k) : S.hatScale ρ i = S.hatScale (fun _ => 1) i := by
      simp [Spec.hatScale, Spec.inputClass, hf i (Nat.lt_succ_of_le hi), (hρ (S.source (S.mat i))).ne']
    unfold Stage.step
    apply congrArg₂ Stage.mk
    · funext i j
      by_cases hij : (i = k ∧ j ≤ k) ∨ (j = k ∧ i ≤ k)
      · have hi : i ≤ k := by rcases hij with ⟨rfl, _⟩ | ⟨_, hi⟩ <;> omega
        simp only [if_pos hij, hscale i hi]
      · simp only [if_neg hij]
    · rw [hcoef]

end Forward

/-- P72 Theorem 1(2), the forward Gaussian reference at every ratio (TP1 [L:3774], [L:3806]). -/
theorem forward_realLimit_eq (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c) :
    S.realLimit ρ c ψ = Forward.referenceMean S c ψ := by
  calc
    _ = S.realLimit (fun _ => 1) c ψ := by
      -- Expose the stage in both the integrand and the Gaussian covariance.
      unfold Spec.realLimit Spec.realRow
      rw [Forward.stage_eq_one S hf ρ hρ]
    _ = _ := Forward.unit_realLimit_eq_of_profile_rate S P c ψ hψ _ (fun ε hε =>
      Forward.executed_reference_rate S P hf c ψ hψ ε hε 1)

/-- P72 Theorem 1(2), the PL rate for TP1 `thm:netsorMasterTheoremVarDim` [L:3771], [L:3774]. -/
theorem vardim_forward_rate (P : PLProgram S T L p) (hf : S.Forward T) (c : C)
    (ψ : (Fin T → ℝ) → ℝ) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (ε : ℝ) (hε : 0 < ε) (s : ℕ) :
    ∃ K : ℝ≥0, ∀ n : C → ℕ, (∀ b, 0 < n b) →
      law S n {W | ε ≤ |empiricalAverage S n (execute S n W T) c ψ - S.realLimit (fun _ => 1) c ψ|} ≤
        (K : ℝ≥0∞) * ((minDim n : ℝ≥0∞)⁻¹) ^ s := by
  rw [forward_realLimit_eq S P hf c ψ hψ (fun _ => 1) (fun _ => zero_lt_one)]
  exact Forward.executed_reference_rate S P hf c ψ hψ ε hε s

#print axioms Forward.stage_eq_one
#print axioms forward_realLimit_eq
#print axioms vardim_forward_rate

end TensorEngine.VardimReal
