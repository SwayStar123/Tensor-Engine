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
  sorry

/-- Assemble an appended coefficient row and the previous block in the finite sup norm. -/
theorem factor_tracks_succ (P : PLProgram S T L p) {k : ℕ} (hk : k < T)
    (hA : Tracks T (fun n E => sampleFactor S n T k E) (refFactor S T k))
    (hrow : ∀ t : Fin (k + 1), Tracks T
      (fun n E => cholRec S.mat (sampleGram S n T k E) k t)
      (cholRec S.mat (refGram S T k) k t)) :
    Tracks T (fun n E => sampleFactor S n T (k + 1) E) (refFactor S T (k + 1)) := by
  sorry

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
  -- Each padded input reads a continuous gate on an active row, or a constant.
  have hX : GenX.Meas (paddedInput S T n) := by
    intro q k
    have hgate : Measurable (rowGate S T k) := by
      change Measurable (fun u : Fin k → ℝ => if k < T then S.rowInput u k else 0)
      by_cases hk : k < T
      · simpa only [if_pos hk] using (S.rowInput_pseudoLipschitz P hk k).continuous.measurable
      · simpa only [if_neg hk] using
          (measurable_const : Measurable (fun _ : Fin k → ℝ => (0 : ℝ)))
    refine measurable_pi_iff.mpr fun i => ?_
    unfold paddedInput
    split_ifs
    · exact measurable_const.mul (hgate.comp (measurable_pi_apply i))
    · exact measurable_const
  -- Restrict the innovations before resampling, then project the active output coordinates.
  have hpref : Measurable (prefixRows (T := T) (n := n) T) :=
    measurable_pi_iff.mpr fun i => measurable_pi_iff.mpr fun t =>
      (continuous_eg (k := T) t).measurable.comp (measurable_pi_apply i)
  have hres : Measurable (resampled S n T T) :=
    (GenX.measurable_resGen S.mat (fun _ => false) (paddedInput S T n) hX T).comp hpref
  refine measurable_pi_iff.mpr fun t => measurable_pi_iff.mpr fun i => ?_
  unfold cropHistory
  split_ifs with hi
  · exact (measurable_pi_apply t).comp ((measurable_pi_apply (rowIndex n (S.outputClass t) ⟨i, hi⟩)).comp hres)
  · exact measurable_const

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
      simp only [history, if_pos ht, cropHistory, dif_pos hi, rowIndex, Fin.castLE]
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
