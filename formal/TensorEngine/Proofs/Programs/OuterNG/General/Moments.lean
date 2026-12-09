/- Row moments and pathwise Õ(n^-1/2) row stability for every polynomially smooth prefix under Setup 2.6.4 draws
   (no staging): per-coordinate moments from TP4b Lemma 4.9.2 (`regular_prefix`), max-row Õ(1) (`smooth_maxRow`),
   and pathwise line-by-line stability (`smooth_rows_otilde`, `smooth_rows_scalar_lp_rate`). -/
import TensorEngine.Proofs.Programs.OuterNG.OTilde
import TensorEngine.Proofs.Programs.OuterNG.Partials
import TensorEngine.Proofs.Programs.OuterNG.Staged.Moments
import TensorEngine.Proofs.Programs.OuterNG.Staged.Pathwise
import TensorEngine.Proofs.Programs.Univ.Lindeberg.Entry

open MeasureTheory ProbabilityTheory Filter
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ}

/-- A natural moment bound in `MomLe` gives the corresponding Lᴺ seminorm bound. -/
private lemma eLpNorm_of_momLe {M' n N : ℕ} (hN : 1 ≤ N) {P : Measure (Idx M' n → ℝ)}
    {F : (Idx M' n → ℝ) → ℝ} (hFm : AEStronglyMeasurable F P) {B : ℝ} (hM : Univ.MomLe P F N B) :
    eLpNorm F N P ≤ ENNReal.ofReal (B ^ (N : ℝ)⁻¹) := by
  have hN0 : (N : ℝ≥0∞) ≠ 0 := by exact_mod_cast (show N ≠ 0 by omega)
  have hNTop : (N : ℝ≥0∞) ≠ ∞ := ENNReal.natCast_ne_top N
  have hNpos : (0 : ℝ) < N := by exact_mod_cast (show 0 < N by omega)
  have hmem : MemLp F N P := (integrable_norm_rpow_iff hFm hN0 hNTop).1 (by
    simpa only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast] using hM.1)
  rw [hmem.eLpNorm_eq_integral_rpow_norm hN0 hNTop]
  simp only [Real.norm_eq_abs, ENNReal.toReal_natCast, Real.rpow_natCast]
  exact ENNReal.ofReal_le_ofReal (Real.rpow_le_rpow
    (integral_nonneg fun W => pow_nonneg (abs_nonneg (F W)) N) hM.2 (inv_nonneg.mpr hNpos.le))

/-- Every moment of every coordinate of a smooth prefix at fixed scalars is uniformly bounded under Setup 2.6.4
    (TP4b Lemma 4.9.2). -/
private lemma smooth_coord_moments {P : PrimitiveProgram M V d} {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) {k : ℕ} (hk : k ≤ K) (j : Fin (k + k)) :
    UnifMoments (fun n => drawLaw E V n) fun n (α : Fin n) x => P.rows k c x α j := by
  obtain ⟨m₀, hm₀⟩ := E.moments
  obtain ⟨m, hm, hγ⟩ := Univ.exists_inClass_gaussian m₀
  have hEnc (n : ℕ) (e : Idx ((M + 1) + V) n) : Univ.InClass m (encodedEntry E V n e) := by
    unfold encodedEntry
    by_cases h : e.1.val < M
    · rw [dif_pos h]
      exact hm _ (hm₀ n _)
    · rw [dif_neg h]
      exact hγ
  have hsk : SmoothPrefix P.encoded k := fun i hi => hs i (hi.trans_le hk)
  have hreg := regular_prefix P.encoded k hsk (m := m) j
  refine UnifMoments.of_nat fun N hN => ?_
  obtain ⟨C, D, hC⟩ := hreg.values.moments [] 0 N
  refine ⟨(C * (1 + ‖c‖) ^ D) ^ (N : ℝ)⁻¹, fun n α => ?_⟩
  have hmeas : Measurable fun x : PrimitiveDraw M V n => P.rows k c x α j :=
    (measurable_pi_apply j).comp ((measurable_pi_apply α).comp (measurable_rows P k c n))
  have hcomp : (fun W : Idx ((M + 1) + V) n → ℝ => P.encoded.rows k c n W α j) =
      (fun x : PrimitiveDraw M V n => P.rows k c x α j) ∘ readDraw := by
    funext W
    exact congrFun (congrFun (rows_of_completion P ⟨fun _ => rfl, rfl⟩ k c) α) j
  have hEm : AEStronglyMeasurable (fun W : Idx ((M + 1) + V) n → ℝ => P.encoded.rows k c n W α j)
      (Univ.prodLaw (encodedEntry E V n)) := by
    rw [hcomp]
    exact (hmeas.comp (readDraw_preserving E V n).measurable).aestronglyMeasurable
  rw [← eLpNorm_comp_measurePreserving hmeas.aestronglyMeasurable (readDraw_preserving E V n), ← hcomp]
  exact eLpNorm_of_momLe hN hEm (hC n ((), α) c (encodedEntry E V n) (hEnc n) [] le_rfl)

/-- Every moment of every executed row of a smooth prefix at fixed scalars is uniformly bounded in width and row
    (TP4b Lemma 4.9.2). -/
theorem smooth_row_moments {P : PrimitiveProgram M V d} {K : ℕ} (hs : SmoothPrefix P.encoded K)
    (E : EntryLaws M) (c : Fin d → ℝ) {k : ℕ} (hk : k ≤ K) :
    UnifMoments (fun n => drawLaw E V n) fun n (α : Fin n) x => ‖P.rows k c x α‖ := by
  intro p hp
  choose C hC using fun j : Fin (k + k) => smooth_coord_moments hs E c hk j p hp
  refine ⟨∑ j : Fin (k + k), max (C j) 0, fun n α => ?_⟩
  have hrowm : AEStronglyMeasurable (fun x => ‖P.rows k c x α‖) (drawLaw E V n) :=
    ((measurable_pi_apply α).comp (measurable_rows P k c n)).norm.aestronglyMeasurable
  have hsum : (fun x : PrimitiveDraw M V n => ∑ j : Fin (k + k), ‖P.rows k c x α j‖) =
      ∑ j : Fin (k + k), fun x => ‖P.rows k c x α j‖ := by
    funext x
    simp only [Finset.sum_apply]
  calc
    _ ≤ eLpNorm (fun x => ∑ j : Fin (k + k), ‖P.rows k c x α j‖) (ENNReal.ofReal p) (drawLaw E V n) := by
      refine eLpNorm_mono_real hrowm fun x => ?_
      rw [norm_norm]
      exact (pi_norm_le_iff_of_nonneg (Finset.sum_nonneg fun _ _ => norm_nonneg _)).2 fun j =>
        Finset.single_le_sum (f := fun j => ‖P.rows k c x α j‖) (fun _ _ => norm_nonneg _) (Finset.mem_univ j)
    _ ≤ ∑ j : Fin (k + k), eLpNorm (fun x => ‖P.rows k c x α j‖) (ENNReal.ofReal p) (drawLaw E V n) := by
      rw [hsum]
      exact eLpNorm_sum_le (ENNReal.one_le_ofReal.2 hp)
    _ ≤ ∑ j : Fin (k + k), ENNReal.ofReal (max (C j) 0) := Finset.sum_le_sum fun j _ => by
      have hm : AEStronglyMeasurable (fun x => P.rows k c x α j) (drawLaw E V n) :=
        ((measurable_pi_apply j).comp ((measurable_pi_apply α).comp (measurable_rows P k c n))).aestronglyMeasurable
      exact (eLpNorm_norm _ hm).trans_le ((hC j n α).trans (ENNReal.ofReal_le_ofReal (le_max_left _ _)))
    _ = ENNReal.ofReal (∑ j : Fin (k + k), max (C j) 0) :=
      (ENNReal.ofReal_sum_of_nonneg fun j _ => le_max_right _ _).symm

/-- The largest executed row of a smooth prefix at fixed scalars is Õ(1) under Setup 2.6.4 draws. -/
theorem smooth_maxRow {P : PrimitiveProgram M V d} {K : ℕ} (hs : SmoothPrefix P.encoded K) (E : EntryLaws M)
    (c : Fin d → ℝ) {k : ℕ} (hk : k ≤ K) :
    OTilde (fun n => drawLaw E V n) 0 fun _ x => ‖P.rows k c x‖ := by
  refine (OTilde.sup_of_bounded (fun n α => ((measurable_pi_apply α).comp (measurable_rows P k c n)).norm)
    (smooth_row_moments hs E c hk)).mono (fun n => (measurable_rows P k c n).norm.aestronglyMeasurable)
    fun _ x => ?_
  rw [abs_norm]
  exact (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun α =>
    (norm_norm _).symm.le.trans (norm_le_pi_norm (fun α => ‖P.rows k c x α‖) α)

/-- The scaled matrix operator norm `‖W_w / √n‖_op` is Õ(1) under Setup 2.6.4 draws. -/
theorem opNorm_otilde (E : EntryLaws M) (w : Fin M) :
    OTilde (fun n => drawLaw E V n) 0 fun n x => Univ.opNorm fun i j => blk x.2 w i j / Real.sqrt n := by
  obtain ⟨m, hmE⟩ := E.moments
  have hW : OTilde (fun n => Univ.prodLaw (E.law n)) 0
      fun n Ws => Univ.opNorm fun i j => blk Ws w i j / Real.sqrt n := fun q hq ε hε => by
    obtain ⟨C, hC⟩ := Univ.opNorm_moments m hq hε
    exact ⟨C, (eventually_ge_atTop 1).mono fun n hn => by simpa only [zero_add] using hC hn _ (hmE n) w⟩
  have : ∀ n, IsProbabilityMeasure (Univ.prodLaw (E.law n)) := fun n => by
    unfold Univ.prodLaw
    infer_instance
  have hsnd (n : ℕ) : MeasurePreserving Prod.snd (drawLaw E V n) (Univ.prodLaw (E.law n)) :=
    measurePreserving_snd (μ := Measure.pi fun _ : Fin n => stdPi V) (ν := Univ.prodLaw (E.law n))
  have hm (n : ℕ) : AEStronglyMeasurable (fun Ws : Idx M n → ℝ => Univ.opNorm fun i j => blk Ws w i j / Real.sqrt n)
      (Univ.prodLaw (E.law n)) := by
    have hb : Measurable fun Ws : Idx M n → ℝ => fun i j => blk Ws w i j / Real.sqrt n :=
      measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => (measurable_pi_apply (w, i, j)).div_const _
    have h := Univ.continuous_opNorm.measurable.comp hb
    exact h.aestronglyMeasurable
  exact OTilde.comp hsnd hm hW

/-- Pathwise line-by-line `Õ(n^(-1/2))` row stability for any smooth prefix across two draws (no staging). -/
theorem smooth_rows_otilde {P : PrimitiveProgram M V d} {K : ℕ} (hs : SmoothPrefix P.encoded K) {E : EntryLaws M}
    {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {ν : ∀ n, Measure (Ω n)}
    {X X' : ∀ n, Ω n → PrimitiveDraw M V n} (hX : ∀ n, Measurable (X n))
    (hX' : ∀ n, MeasurePreserving (X' n) (ν n) (drawLaw E V n)) {c : ∀ n, Ω n → Fin d → ℝ} {c' : Fin d → ℝ}
    (hm : ∀ n, AEMeasurable (c n) (ν n)) (hc : OTilde ν (-(1 / 2)) fun n ω => ‖c n ω - c'‖)
    (hD : ∀ k < K, OTilde ν (-(1 / 2)) fun n ω => Real.sqrt (Stab.ms fun α =>
      stepValue (P.step k) (X n ω) ((P.line k).reg (c n ω) (P.rows k (c n ω) (X n ω))) α -
        stepValue (P.step k) (X' n ω) ((P.line k).reg (c n ω) (P.rows k (c n ω) (X n ω))) α)) :
    OTilde ν (-(1 / 2)) fun n ω => traceDistance (P.rows K (c n ω) (X n ω)) (P.rows K c' (X' n ω)) := by
  have : ∀ n, IsProbabilityMeasure (ν n) := fun n =>
    (Measure.isProbabilityMeasure_map_iff (hX' n).measurable.aemeasurable).1 ((hX' n).map_eq ▸ inferInstance)
  have hdcm (n : ℕ) : AEStronglyMeasurable (fun ω => ‖c n ω - c'‖) (ν n) :=
    ((hm n).sub aemeasurable_const).norm.aestronglyMeasurable
  have hR (k n : ℕ) : AEMeasurable (fun ω => P.rows k (c n ω) (X n ω)) (ν n) :=
    (measurable_primitive_rows P k n).comp_aemeasurable ((hX n).aemeasurable.prodMk (hm n))
  have hR' (k n : ℕ) : Measurable fun ω => P.rows k c' (X' n ω) := (measurable_rows P k c' n).comp (hX' n).measurable
  have hΔ (k n : ℕ) : AEStronglyMeasurable
      (fun ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω))) (ν n) :=
    (measurable_traceDistance.comp_aemeasurable ((hR k n).prodMk (hR' k n).aemeasurable)).aestronglyMeasurable
  suffices h : ∀ k ≤ K, OTilde ν (-(1 / 2))
      fun n ω => traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) from h K le_rfl
  intro k hk
  induction k with
  | zero =>
    have h0 : (fun n ω => traceDistance (P.rows 0 (c n ω) (X n ω)) (P.rows 0 c' (X' n ω))) = fun _ _ => 0 := by
      funext n ω
      rw [traceDistance, Finset.sum_eq_zero fun j _ => Fin.elim0 j, Real.sqrt_zero]
    rw [h0]
    exact OTilde.zero
  | succ k ih =>
    have hkK : k < K := hk
    have ih := ih hkK.le
    obtain ⟨L, hL, p, hstep⟩ := traceDistance_rows_succ_le P k
    have hM : OTilde ν 0 fun n ω => ‖P.rows k c' (X' n ω)‖ :=
      OTilde.comp hX' (fun n => (measurable_rows P k c' n).norm.aestronglyMeasurable) (smooth_maxRow hs E c' hkK.le)
    have hsq : OTilde ν 0 fun n ω =>
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := by
      have h := ih.width_mul (1 / 2)
      rw [neg_add_cancel] at h
      simpa only [← Real.sqrt_eq_rpow] using h
    have hop : OTilde ν 0 fun n ω => opFactor (P.step k) (X' n ω) := by
      cases P.step k with
      | register => simpa [opFactor] using OTilde.const (ν := ν) (0 : ℝ)
      | input v => simpa [opFactor] using OTilde.const (ν := ν) (0 : ℝ)
      | matMul w t σ =>
        have hm (n : ℕ) : AEStronglyMeasurable
            (fun x : PrimitiveDraw M V n => Univ.opNorm fun i j => blk x.2 w i j / Real.sqrt n) (drawLaw E V n) :=
          (Univ.continuous_opNorm.measurable.comp (measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
            ((measurable_pi_apply (w, i, j)).comp measurable_snd).div_const _)).aestronglyMeasurable
        exact (OTilde.comp hX' hm (opNorm_otilde E w)).const_mul |σ|
    have hopm (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + opFactor (P.step k) (X' n ω)) (ν n) :=
      aestronglyMeasurable_const.add ((measurable_opFactor _ n).comp (hX' n).measurable).aestronglyMeasurable
    -- The envelope's base 1 + 2‖c'‖ + ‖Δc‖ + 2‖rows at c'‖ + √nΔ_k is Õ(1).
    have hbase := (((OTilde.const (ν := ν) (1 + 2 * ‖c'‖)).add (hc.mono_exp (by norm_num))).add
      (hM.const_mul 2)).add hsq
    have hbasem (n : ℕ) : AEStronglyMeasurable (fun ω => 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X' n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)))
        (ν n) :=
      ((aestronglyMeasurable_const.add (hdcm n)).add ((hR' k n).norm.aestronglyMeasurable.const_mul 2)).add
        ((hΔ k n).const_mul _)
    have hEnv := (hbase.pow hbasem (p + 1) p.succ_pos).const_mul L
    have hEnvm (n : ℕ) : AEStronglyMeasurable (fun ω => L * |1 + 2 * ‖c'‖ + ‖c n ω - c'‖ +
        2 * ‖P.rows k c' (X' n ω)‖ + Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω))
          (P.rows k c' (X' n ω))| ^ (p + 1)) (ν n) :=
      ((continuous_abs.comp_aestronglyMeasurable (hbasem n)).pow _).const_mul L
    have hF₁ := ((OTilde.const (ν := ν) 1).add hop).mul hEnv hopm hEnvm
    have hF₂ := hc.add (ih.const_mul (1 + (P.line k).order))
    have hF := hF₁.mul hF₂ (fun n => (hopm n).mul (hEnvm n)) fun n => (hdcm n).add ((hΔ k n).const_mul _)
    refine ((ih.add (hD k hkK)).add (hF.mono_exp (by simp))).mono (hΔ (k + 1)) fun n ω => ?_
    have hb : 0 ≤ 1 + 2 * ‖c'‖ + ‖c n ω - c'‖ + 2 * ‖P.rows k c' (X' n ω)‖ +
        Real.sqrt n * traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := by
      have := Real.sqrt_nonneg (n : ℝ)
      have : 0 ≤ traceDistance (P.rows k (c n ω) (X n ω)) (P.rows k c' (X' n ω)) := Real.sqrt_nonneg _
      positivity
    rw [abs_of_nonneg (show 0 ≤ traceDistance _ _ from Real.sqrt_nonneg _), abs_of_nonneg hb]
    exact hstep (c n ω) c' (X n ω) (X' n ω)

/-- On Setup 2.6.4 draws of a smooth prefix, rows at `L^p`-root-rate scalars stay at that rate from rows at `c'`. -/
theorem smooth_rows_scalar_lp_rate {S : Type*} [MeasurableSpace S] {μ : Measure S} {P : PrimitiveProgram M V d}
    {K : ℕ} (hs : SmoothPrefix P.encoded K) {E : EntryLaws M} {X : ∀ n, S → PrimitiveDraw M V n}
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) {c : ℕ → S → Fin d → ℝ} {c' : Fin d → ℝ}
    (hc : LpRootRate μ fun n ω => ‖c n ω - c'‖) (hm : ∀ n, AEMeasurable (c n) μ) :
    LpRootRate μ fun n ω => traceDistance (P.rows K (c n ω) (X n ω)) (P.rows K c' (X n ω)) :=
  lpRootRate_iff.2 (smooth_rows_otilde hs (fun n => (hX n).measurable) hX hm (lpRootRate_iff.1 hc) fun _ _ => by
    simpa only [sub_self, Stab.ms, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero,
      zero_div, Real.sqrt_zero] using OTilde.zero (ν := fun _ : ℕ => μ) (a := -(1 / 2)))

end TensorEngine.Programs.OuterNG
