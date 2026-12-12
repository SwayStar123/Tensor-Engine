-- owner: S-G5b
import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.ParamControlled.Anticipative
import TensorEngine.Proofs.ParamControlled.Bridge
import TensorEngine.Proofs.ParamControlled.External
import TensorEngine.Proofs.ParamControlled.Modes
import TensorEngine.Proofs.ParamControlled.RankLocal
import TensorEngine.Proofs.ParamControlled.RankChart
import TensorEngine.Proofs.ParamControlled.NoRank
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.General.Example
import TensorEngine.Proofs.ProgramsAS.YangWitness

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate ProgramsAS NoRank

/-- Yang's existing witness: duplicate forward uses and a moment-dependent input. -/
def yangExample : Spec 1 := ⟨ywMat, ywTr, ywSig, ywPhi, ywPsi, 4⟩

/-- Constant input, duplicate input, then a transposed multiply reading the first output. -/
def transposeExample : Spec 1 :=
  ⟨fun _ => 0, fun a => decide (a = 2), fun _ => 1,
    fun a _ u => if a = 2 then eg u 0 else 1,
    fun b m u => if b = 3 then (eg u 0)^2 else ywPsi b m u, 3⟩

/-- A final test that actually reads the last moment. -/
def testExample : transposeExample.Test := fun m u => m (Fin.last _) + eg u 0 ^ 2

private lemma transpose_jointPL :
    JointPL transposeExample.φ ∧ JointPL transposeExample.ψ := by
  constructor
  · intro a
    refine Plx.pl ?_
    by_cases ha : a = 2
    · subst a
      simpa [transposeExample, eg] using (plx_coord (Fin.natAdd 2 (0 : Fin 2)))
    · simpa [transposeExample, ha] using (plx_const (m := a+a) 1)
  · intro a
    by_cases ha : a = 3
    · subst a
      refine Plx.pl ?_
      simpa [transposeExample, eg, sq] using
        (plx_coord (Fin.natAdd 3 (0 : Fin 3))).mul (plx_coord (Fin.natAdd 3 (0 : Fin 3)))
    · simpa [transposeExample, ha] using jointPL_ywPsi a

private lemma duplicate_prefix_rank (p : Spec 1) (hK : p.K = 3)
    (hφ₀ : ∀ m u, p.φ 0 m u = 1) (hφ₁ : ∀ m u, p.φ 1 m u = 1)
    (hσ₀ : p.σ 0 = 1) (hσ₁ : p.σ 1 = 1)
    (hc : cls p.mat p.tr 0 = cls p.mat p.tr 1) :
    p.rank InvSqRate := by
  intro u j hu hj _ hz
  rw [hK] at hj
  have hu' : u = 0 ∨ u = 1 := by omega
  rcases hu' with rfl | rfl
  · have h : p.pivotStar 0 = 1 := by
      change cholRec _ _ 0 0 = 1
      rw [cholRec_diag]
      simp [gramG, inpM, hσ₀, hφ₀]
    exact (one_ne_zero (h.symm.trans hz)).elim
  · refine rateIdeal_invSqRate.of_eq_zero fun n => ?_
    have h (W : Idx 1 n → ℝ) : p.pivot n 1 W = 0 := by
      refine empPivot_eq_zero_of_rel p.mat p.tr p.σ p.φ p.ψ W (fun _ => 1) fun i => ?_
      rw [Fin.sum_univ_one]
      change p.input 1 1 n W i = if cls p.mat p.tr 0 = cls p.mat p.tr 1 then 1 * p.input 1 0 n W i else 0
      unfold Spec.input
      rw [xin_xM _ _ _ _ le_rfl, xin_xM _ _ _ _ (Nat.zero_le 1)]
      simp [hc, hσ₀, hσ₁, hφ₀, hφ₁]
    simp [h]

/-- Example for the global stage, clamp, bridge, rank, and mixed and all-degrees readouts. -/
lemma transpose_hypotheses :
    transposeExample.Global ∧ ClassALoc transposeExample ∧ transposeExample.rank InvSqRate ∧
    DegMomentFree transposeExample.mat transposeExample.tr transposeExample.σ
      transposeExample.φ transposeExample.ψ transposeExample.K ∧
    transposeExample.pivotStar 1 = 0 ∧
    (∀ a, Measurable (transposeExample.frozen a)) ∧
    (∀ a, Programs.Measurable.PolyBounded (transposeExample.frozen a)) ∧
    RankStableOpp transposeExample.mat transposeExample.tr transposeExample.σ
      transposeExample.φ transposeExample.ψ transposeExample.K ∧
    ZdotMom transposeExample.mat transposeExample.tr
      (xM transposeExample.σ transposeExample.φ transposeExample.ψ) transposeExample.K ∧
    MomBdd (transposeExample.rows transposeExample.K) ∧
    (∀ a < transposeExample.K, Admissible Set.univ 2 (transposeExample.φ a)
      (fun b => transposeExample.mstar b) (transposeExample.row a)) ∧
    (∀ b ≤ transposeExample.K, Admissible Set.univ 1 (transposeExample.ψ b)
      (fun c => transposeExample.mstar c) (transposeExample.row b)) ∧
    OppCondition transposeExample Set.univ ∧
    Admissible Set.univ 1 testExample (fun b => transposeExample.mstar b)
      (transposeExample.row transposeExample.K) ∧
    transposeExample.GlobalTest testExample ∧ transposeExample.LocalTest testExample := by
  let p := transposeExample
  obtain ⟨hφ, hψ⟩ := transpose_jointPL
  have hG := classA_of_jointPL p hφ hψ
  have hA := global_to_local p hG
  have hc : cls p.mat p.tr 0 = cls p.mat p.tr 1 := rfl
  have hR : p.rank InvSqRate :=
    duplicate_prefix_rank p rfl (fun _ _ => rfl) (fun _ _ => rfl) rfl rfl hc
  have hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K :=
    fun _ _ _ => ⟨fun _ _ _ => rfl, fun _ _ _ _ _ _ => rfl⟩
  have hz : p.pivotStar 1 = 0 := by
    let Γ := gramG p.mat p.tr p.σ p.φ 1 (p.star 1)
    have h00 : Γ 0 0 = 1 := by simp [Γ, gramG, inpM, p, transposeExample]
    have h10 : Γ 1 0 = 1 := by simp [Γ, gramG, inpM, p, transposeExample]
    have h11 : Γ 1 1 = 1 := by simp [Γ, gramG, inpM, p, transposeExample]
    have hL00 : cholRec (cls p.mat p.tr) Γ 0 0 = 1 := by rw [cholRec_diag]; simp [h00]
    have hL10 : cholRec (cls p.mat p.tr) Γ 1 0 = 1 := by
      rw [cholRec_lt_same _ _ Nat.zero_lt_one hc, h10, hL00]
      simp
    change cholRec (cls p.mat p.tr) Γ 1 1 = 0
    rw [cholRec_diag, h11, Fin.sum_univ_one]
    simp [hc, hL10]
  have hfrozen (a : ℕ) : NonSmooth.PB (p.frozen a) := by
    by_cases ha : a < p.K
    · obtain ⟨L, r, hl⟩ := hφ.pl_moments a (fun b => p.mstar b)
      have heq : p.frozen a = p.φ a (fun b => p.mstar b) := funext fun _ => ite_eq_left ha
      rw [heq]
      exact NonSmooth.PB.of_pl hl
    · have heq : p.frozen a = fun _ => 0 := funext fun _ => ite_eq_right ha
      rw [heq]
      exact NonSmooth.PB.const 0
  have hOpp : RankStableOpp p.mat p.tr p.σ p.φ p.ψ p.K := by
    intro u j hu hj hm _ hp
    exact rateIdeal_invSqRate.null (hR u j hu hj hm hp)
  have hZ := zdotMom_of_rankStableOpp p.mat p.tr p.σ p.φ p.ψ hφ hψ p.K hOpp
  have hB := momBdd_of_rankStableOpp p.mat p.tr p.σ p.φ p.ψ hφ hψ p.K hOpp
  have hcts : Continuous (Function.uncurry testExample) := by
    change Continuous (fun x : (Fin (p.K+1) → ℝ) × (Fin p.K → ℝ) =>
      x.1 (Fin.last p.K) + eg x.2 0 ^ 2)
    exact ((continuous_apply _).comp continuous_fst).add (((continuous_eg 0).comp continuous_snd).pow 2)
  have hu (u : Fin p.K → ℝ) : |eg u 0| ≤ ‖u‖ := by
    have hi : 0 < p.K := by decide
    rw [eg_of_lt _ ⟨0, hi⟩, ← Real.norm_eq_abs]
    exact norm_le_pi_norm _ _
  have htest (m : Fin (p.K+1) → ℝ) (u : Fin p.K → ℝ) :
      |testExample m u| ≤ ‖m‖ + ‖u‖^2 := by
    unfold testExample
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [← Real.norm_eq_abs]
      exact norm_le_pi_norm _ _
    · rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hu u) 2
  have hgtest : p.GlobalTest testExample := by
    refine ⟨hcts.measurable, ⟨1, 2, zero_le_one, ?_⟩, ae_of_all _ fun _ => hcts.continuousAt⟩
    intro v
    change |testExample v.1 v.2| ≤ _
    refine (htest v.1 v.2).trans ?_
    simp only [one_mul]
    have h := pow_le_pow_left₀ (norm_nonneg _) (norm_snd_le v) 2
    nlinarith [norm_fst_le v, norm_nonneg v]
  have hltest : p.LocalTest testExample := by
    let c : Fin (p.K+1) → ℝ := fun b => p.mstar b
    refine ⟨hcts.measurable, ae_of_all _ fun _ => hcts.continuousAt, 1, one_pos, 2 + ‖c‖, 2,
      by positivity, ?_⟩
    intro m u hm
    change ‖m - c‖ ≤ 1 at hm
    have hh : ‖m‖ ≤ 1 + ‖c‖ := by
      simpa only [sub_add_cancel] using ((norm_add_le (m-c) c).trans (add_le_add hm le_rfl))
    refine (htest m u).trans ?_
    nlinarith [norm_nonneg u, norm_nonneg c, mul_nonneg (norm_nonneg c) (sq_nonneg ‖u‖),
      mul_nonneg (norm_nonneg u) (norm_nonneg c)]
  exact ⟨hG, hA, hR, hMF, hz, fun a => (hfrozen a).1,
    fun a => let ⟨C, r, _, h⟩ := (hfrozen a).2; ⟨C, r, h⟩,
    hOpp, hZ, hB, fun a ha => all_admissible (Or.inr rfl) (hA.input a ha),
    fun b hb => all_admissible (Or.inl rfl) (hA.moment b hb), opp_condition_univ p hA hOpp,
    all_admissible (Or.inl rfl) hltest, hgtest, hltest⟩

/-- The transposed use normalises by a positive limiting moment that can be singular away from the limit. -/
def normalizationExample : Spec 1 :=
  { transposeExample with
    φ := fun a m u => if a = 2 then eg u 0 / eg m 1 else 1
    ψ := fun b _ u => if b = 1 then 1 + (eg u 0)^2 else 0 }

/-- Every extended coordinate is bounded by the row sup norm. -/
lemma abs_eg_le_norm {a : ℕ} (u : Fin a → ℝ) (b : ℕ) : |eg u b| ≤ ‖u‖ := by
  by_cases h : b < a
  · rw [eg_of_lt _ ⟨b, h⟩, ← Real.norm_eq_abs]
    exact norm_le_pi_norm _ _
  · simpa only [eg, dif_neg h, abs_zero] using norm_nonneg u

private lemma normalization_first_moment : normalizationExample.mstar 1 = 2 := by
  let p := normalizationExample
  have h0 : p.pivotStar 0 = 1 := by
    change cholRec _ _ 0 0 = 1
    rw [cholRec_diag]
    simp [gramG, inpM, p, normalizationExample, transposeExample]
  have hp : pg (p.star 1) 0 0 0 = 1 := (pivotStar_last p 0).trans h0
  have hrow (ξ : Fin 1 → ℝ) : eg (p.row 1 ξ) 0 = ξ 0 := by
    have he : eg (p.row 1 ξ) 0 = p.row 1 ξ (Fin.last 0) := eg_of_lt _ (Fin.last 0)
    rw [he]
    change stG p.mat p.tr p.σ p.φ 1 (p.star 1) ξ (Fin.last 0) 0 = ξ 0
    simp [stG, newG, aRow, hp, eg]
    rw [show (0 : Fin 1) = Fin.last 0 from rfl, Fin.snoc_last] <;> rfl
  change (∫ ξ, 1 + (eg (p.row 1 ξ) 0)^2 ∂(stdPi 1)) = 2
  simp_rw [hrow]
  have hint : Integrable (fun ξ : Fin 1 → ℝ => (ξ 0)^2) (stdPi 1) := by
    simpa only [pow_two] using (NonSmooth.PB.coord (0 : Fin 1)).integrable_mul (NonSmooth.PB.coord (0 : Fin 1))
  rw [integral_add (integrable_const _) hint]
  have hs : (∫ ξ : Fin 1 → ℝ, (ξ 0)^2 ∂(stdPi 1)) = 1 := by
    simpa using Programs.integral_sq_coord 1 (0 : Fin 1)
  norm_num [hs]

/-- Nonvacuity of the clamp reduction on a genuinely local program. -/
lemma normalization_hypotheses :
    ClassALoc normalizationExample ∧ ¬ normalizationExample.Global ∧
    normalizationExample.mstar 1 = 2 ∧ normalizationExample.rank InvSqRate := by
  let p := normalizationExample
  have h₁ : p.mstar 1 = 2 := normalization_first_moment
  have hφ (a : ℕ) : Measurable (Function.uncurry (p.φ a)) := by
    change Measurable (fun z : (Fin a → ℝ) × (Fin a → ℝ) =>
      if a = 2 then eg z.2 0 / eg z.1 1 else 1)
    by_cases ha : a = 2
    · simp only [ite_eq_left ha]
      exact ((continuous_eg (k := a) 0).measurable.comp measurable_snd).div
        ((continuous_eg (k := a) 1).measurable.comp measurable_fst)
    · simp only [ite_eq_right ha]
      exact measurable_const
  have hψ (a : ℕ) : Continuous (Function.uncurry (p.ψ a)) := by
    change Continuous (fun z : (Fin a → ℝ) × (Fin a → ℝ) =>
      if a = 1 then 1 + (eg z.2 0)^2 else 0)
    by_cases ha : a = 1
    · simp only [ite_eq_left ha]
      exact continuous_const.add (((continuous_eg (k := a) 0).comp continuous_snd).pow 2)
    · simp only [ite_eq_right ha]
      exact continuous_const
  have hstack {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} (hf : Measurable (Function.uncurry f)) :
      Measurable (NonSmooth.stacked f) := by
    let T (v : Fin (a+a) → ℝ) := ((fun b => v (Fin.castAdd a b)), (fun c => v (Fin.natAdd a c)))
    have hm : Measurable T :=
      (measurable_pi_iff.2 fun b => measurable_pi_apply (Fin.castAdd a b)).prodMk
        (measurable_pi_iff.2 fun c => measurable_pi_apply (Fin.natAdd a c))
    change Measurable (Function.uncurry f ∘ T)
    exact hf.comp hm
  refine ⟨⟨fun a _ => hstack (hφ a), fun b _ => hstack (hψ b).measurable, ?_, ?_⟩, ?_, h₁, ?_⟩
  · intro a ha
    by_cases he : a = 2
    · subst a
      let c (b : Fin 2) := p.mstar b
      have hegc : eg c 1 = 2 := (eg_of_lt _ (1 : Fin 2)).trans h₁
      refine ⟨hφ 2, ae_of_all _ fun ξ => ?_, 1, one_pos, 1, 1, zero_le_one, ?_⟩
      · change ContinuousAt (fun x : (Fin 2 → ℝ) × (Fin 2 → ℝ) => eg x.2 0 / eg x.1 1)
          (c, p.row 2 ξ)
        exact ((continuous_eg 0).comp continuous_snd).continuousAt.div
          ((continuous_eg 1).comp continuous_fst).continuousAt (by rw [hegc]; norm_num)
      · intro m u hm
        change ‖m-c‖ ≤ 1 at hm
        have he : eg m 1 - 2 = (m-c) (1 : Fin 2) := by
          have eg₁ (v : Fin 2 → ℝ) : eg v 1 = v 1 := eg_of_lt v ⟨1, by decide⟩
          rw [← hegc, eg₁ m, eg₁ c] <;> rfl
        have hn : |eg m 1 - 2| ≤ 1 := by
          rw [he, ← Real.norm_eq_abs]
          exact (norm_le_pi_norm _ _).trans hm
        have hp : 1 ≤ eg m 1 := by linarith [(abs_le.mp hn).1]
        change |eg u 0 / eg m 1| ≤ _
        rw [abs_div, abs_of_nonneg (zero_le_one.trans hp), one_mul, pow_one]
        exact (div_le_self (abs_nonneg _) hp).trans (by linarith [abs_eg_le_norm u 0])
    · refine ⟨hφ a, ae_of_all _ fun ξ => ?_, 1, one_pos, 1, 0, zero_le_one, ?_⟩
      · change ContinuousAt (fun z : (Fin a → ℝ) × (Fin a → ℝ) =>
          if a = 2 then eg z.2 0 / eg z.1 1 else 1) ((fun b : Fin a => p.mstar b), p.row a ξ)
        simp only [ite_eq_right he]
        exact continuousAt_const
      · intro m u _
        simp [p, normalizationExample, he]
  · intro b hb
    refine ⟨(hψ b).measurable, ae_of_all _ fun _ => (hψ b).continuousAt, 1, one_pos, 1, 2, zero_le_one, ?_⟩
    intro m u _
    by_cases h : b = 1
    · change |(if b = 1 then 1 + (eg u 0)^2 else 0)| ≤ _
      rw [if_pos h, abs_of_nonneg (by positivity), one_mul]
      have hp := pow_le_pow_left₀ (abs_nonneg _) (abs_eg_le_norm u 0) 2
      rw [sq_abs] at hp
      nlinarith [norm_nonneg u]
    · simp [p, normalizationExample, h] <;> positivity
  · intro hA
    obtain ⟨C, q, hC, hg⟩ := (hA.2.2.1 2 (by decide)).1
    let t : ℝ := C * 3^q + 2
    have ht : 1 ≤ t := by
      have hnon : 0 ≤ C * (3 : ℝ)^q := by positivity
      dsimp [t]
      linarith
    let m : Fin 2 → ℝ := fun _ => 1/t
    let u : Fin 2 → ℝ := fun _ => 1
    have hm : ‖m‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun _ => by
      change ‖1/t‖ ≤ 1
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact div_le_one_of_le₀ ht (by linarith)
    have hu : ‖u‖ ≤ 1 := (pi_norm_le_iff_of_nonneg zero_le_one).2 fun _ => by simp [u]
    have hnorm : 1 + ‖Fin.append m u‖ ≤ 3 := by linarith [norm_append_le m u]
    have hbound := (hg (Fin.append m u)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hnorm q) hC)
    rw [NonSmooth.stacked_append] at hbound
    change |eg u 0 / eg m 1| ≤ _ at hbound
    have eu : eg u 0 = 1 := (eg_of_lt u ⟨0, by decide⟩).trans rfl
    have em : eg m 1 = 1/t := (eg_of_lt m ⟨1, by decide⟩).trans rfl
    rw [eu, em] at hbound
    rw [one_div_div, div_one, abs_of_nonneg (zero_le_one.trans ht)] at hbound
    exact (not_le_of_gt (by dsimp [t]; linarith : C * 3^q < t)) hbound
  · exact duplicate_prefix_rank p rfl (fun _ _ => rfl) (fun _ _ => rfl) rfl rfl rfl

/-- Witness for both product-coupling modes, with a non-moment-free degenerate input. -/
lemma yang_hypotheses :
    ClassALoc yangExample ∧
    YangRankStable yangExample.mat yangExample.tr yangExample.σ yangExample.φ yangExample.ψ
      (productLaw 1) (fun n ω => ω n) yangExample.K ∧
    YangRankStableCond yangExample.mat yangExample.tr yangExample.σ yangExample.φ yangExample.ψ
      (productLaw 1) (fun n ω => ω n) yangExample.K := by
  exact ⟨global_to_local yangExample (classA_of_jointPL yangExample jointPL_ywPhi jointPL_ywPsi),
    yangRankStable_yw (productLaw 1) (fun n ω => ω n) 4,
    yangRankStableCond_yw (productLaw 1) (fun n ω => ω n) 4⟩

end TensorEngine.Programs.GenX.ParamControlled
