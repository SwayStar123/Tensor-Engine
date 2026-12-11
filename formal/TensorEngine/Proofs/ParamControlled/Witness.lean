-- owner: S-G5b
import Mathlib.Probability.Independence.InfinitePi
import TensorEngine.Proofs.ParamControlled.Anticipative
import TensorEngine.Proofs.ParamControlled.Bridge
import TensorEngine.Proofs.ParamControlled.External
import TensorEngine.Proofs.ParamControlled.Modes
import TensorEngine.Proofs.ParamControlled.NoRank
import TensorEngine.Proofs.Programs.NoRank.Opp
import TensorEngine.Proofs.Programs.General.Example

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
  have hZ := zdotMom_of_rankStableOpp p.mat p.tr p.σ hφ hψ p.K hOpp
  have hB := momBdd_of_rankStableOpp p.mat p.tr p.σ hφ hψ p.K hOpp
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
    have hh : ‖m‖ ≤ 1 + ‖c‖ := by simpa only [sub_add_cancel] using
      (norm_add_le (m-c) c).trans (add_le_add hm le_rfl)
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

private lemma abs_eg_le_norm {a : ℕ} (u : Fin a → ℝ) (b : ℕ) : |eg u b| ≤ ‖u‖ := by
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
    rw [eg_of_lt _ (0 : Fin 1)]
    change stG p.mat p.tr p.σ p.φ 1 (p.star 1) ξ (Fin.last 0) 0 = ξ 0
    simp [stG, newG, aRow, hp, eg_of_lt _ (0 : Fin 1)]
  change (∫ ξ, 1 + (eg (p.row 1 ξ) 0)^2 ∂(stdPi 1)) = 2
  simp_rw [hrow]
  have hint : Integrable (fun ξ : Fin 1 → ℝ => (ξ 0)^2) (stdPi 1) := by
    simpa only [pow_two] using (NonSmooth.PB.coord (0 : Fin 1)).integrable_mul (NonSmooth.PB.coord (0 : Fin 1))
  rw [integral_add (integrable_const _) hint]
  have hs : (∫ ξ : Fin 1 → ℝ, (ξ 0)^2 ∂(stdPi 1)) = 1 := by
    simpa using Programs.integral_sq_coord 1 (0 : Fin 1)
  simp [hs]

/-- Nonvacuity of the clamp reduction on a genuinely local program. -/
lemma normalization_hypotheses :
    ClassALoc normalizationExample ∧ ¬ normalizationExample.Global ∧
    normalizationExample.mstar 1 = 2 ∧ normalizationExample.rank InvSqRate := by
  let p := normalizationExample
  have h₁ : p.mstar 1 = 2 := normalization_first_moment
  have hφ (a : ℕ) : Measurable (Function.uncurry (p.φ a)) := by
    by_cases ha : a = 2
    · simpa only [p, normalizationExample, if_pos ha, Function.uncurry] using
        (((continuous_eg (k := a) 0).measurable.comp measurable_snd).div
          ((continuous_eg (k := a) 1).measurable.comp measurable_fst))
    · simpa only [p, normalizationExample, if_neg ha, Function.uncurry] using
        (measurable_const : Measurable fun _ : (Fin a → ℝ) × (Fin a → ℝ) => (1 : ℝ))
  have hψ (a : ℕ) : Continuous (Function.uncurry (p.ψ a)) := by
    by_cases ha : a = 1
    · simpa only [p, normalizationExample, if_pos ha, Function.uncurry] using
        (continuous_const.add ((((continuous_eg (k := a) 0).comp continuous_snd)).pow 2))
    · simpa only [p, normalizationExample, if_neg ha, Function.uncurry] using
        (continuous_const : Continuous fun _ : (Fin a → ℝ) × (Fin a → ℝ) => (0 : ℝ))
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
          rw [← hegc, eg_of_lt _ (1 : Fin 2), eg_of_lt _ (1 : Fin 2)] <;> rfl
        have hn : |eg m 1 - 2| ≤ 1 := by
          rw [he, ← Real.norm_eq_abs]
          exact (norm_le_pi_norm _ _).trans hm
        have hp : 1 ≤ eg m 1 := by linarith [(abs_le.mp hn).1]
        change |eg u 0 / eg m 1| ≤ _
        rw [abs_div, abs_of_nonneg (zero_le_one.trans hp), one_mul, pow_one]
        exact (div_le_self (abs_nonneg _) hp).trans (by linarith [abs_eg_le_norm u 0])
    · refine ⟨hφ a, ae_of_all _ fun ξ => ?_, 1, one_pos, 1, 0, zero_le_one, ?_⟩
      · simpa only [p, normalizationExample, if_neg he, Function.uncurry] using
          (continuousAt_const (c := (1 : ℝ)) (x := ((fun b : Fin a => p.mstar b), p.row a ξ)))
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
    · simp [p, normalizationExample, h]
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
    rw [eg_of_lt _ (0 : Fin 2), eg_of_lt _ (1 : Fin 2)] at hbound
    change |1 / (1/t)| ≤ _ at hbound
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

/-- The final transposed use has an external coefficient near one. -/
def externalExample : ExtSpec 1 1 :=
  ⟨transposeExample.mat, transposeExample.tr, transposeExample.σ,
    fun a x u => if a = 2 then x.2 0 * eg u 0 else 1,
    fun b x => transposeExample.ψ b x.1, transposeExample.K, fun _ => 1⟩

/-- Nonconstant parameter sequence selected from the current Gaussian matrix entry. -/
def anticipatingExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (∑ j, ω n j) / (n + 1)

/-- Use the next, independent width's draw to randomize the parameter. -/
def independentExample (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1)

lemma independentExample_nonconstant (n : ℕ) :
    ∃ ω ω', independentExample n ω ≠ independentExample n ω' := by
  refine ⟨fun _ _ => 0, fun _ _ => Real.pi / 2, ?_⟩
  intro h
  have he := congrFun h (0 : Fin 1)
  simp only [independentExample, Real.sin_zero, zero_div, add_zero, Real.sin_pi_div_two] at he
  have hpos : (0 : ℝ) < 1 / (n + 1) := by positivity
  linarith

lemma independentExample_measurable (n : ℕ) : Measurable (independentExample n) := by
  unfold independentExample
  fun_prop

lemma independentExample_indep (n : ℕ) :
    IndepFun (independentExample n) ((productCoupling 1).weights n) (productLaw 1) := by
  let f : (Idx 1 (n+1) → ℝ) → Fin 1 → ℝ :=
    fun x _ => 1 + Real.sin (x (0, 0, 0)) / (n + 1)
  have hi := (iIndepFun_infinitePi (P := matsLaw 1) (X := fun _ x => x)
    (fun _ => measurable_id)).indepFun (Nat.succ_ne_self n)
  exact hi.comp (show Measurable f by dsimp [f]; fun_prop) measurable_id

lemma independentExample_bound (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) :
    ‖independentExample n ω - externalExample.center‖ ≤ (1 : ℝ) / (n + 1) := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  change ‖1 + Real.sin (ω (n+1) (0, 0, 0)) / (n + 1) - 1‖ ≤ _
  rw [add_sub_cancel_left, Real.norm_eq_abs, abs_div, abs_of_pos (by positivity : (0 : ℝ) < n + 1)]
  exact div_le_div_of_nonneg_right (abs_le.2 ⟨Real.neg_one_le_sin _, Real.sin_le_one _⟩) (by positivity)

lemma independentExample_as :
    ConvergesAS (productLaw 1) independentExample externalExample.center := by
  exact ae_of_all _ fun ω => tendsto_iff_norm_sub_tendsto_zero.mpr
    (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
      tendsto_one_div_add_atTop_nhds_zero_nat (fun _ => norm_nonneg _) (fun n => independentExample_bound n ω))

lemma independentExample_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    ParamCvI I (productLaw 1) independentExample externalExample.center := by
  intro ε hε
  refine hI.mono_eventually (b := fun _ => 0) (fun _ => (measure_mono (Set.subset_univ _)).trans_eq measure_univ) ?_ hI.zero
  · filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε]
      with n hn
    have hz : {ω | ε ≤ ‖independentExample n ω - externalExample.center‖} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun ω hω =>
        (not_lt_of_ge hω) ((independentExample_bound n ω).trans_lt hn)
    rw [hz, measure_empty]

lemma externalExample_no_rank_failure (θ : Fin 1 → ℝ) (n : ℕ) (W : Idx 1 n → ℝ) :
    W ∉ externalExample.badRank θ externalExample.K n := by
  rintro ⟨a, ha, hl, hz, hp⟩
  change a < 3 at ha
  interval_cases a
  · have h0 : externalExample.limit.pivotStar 0 = 1 := by
      change cholRec _ _ 0 0 = 1
      rw [cholRec_diag]
      norm_num [gramG, inpM, externalExample, ExtSpec.atParam, transposeExample]
    rw [h0] at hz
    norm_num at hz
  · apply hp
    refine empPivot_eq_zero_of_rel _ _ _ _ _ W (fun _ => 1) fun j => ?_
    simp [xin, xM, externalExample, ExtSpec.atParam, transposeExample, cls]
  · obtain ⟨j, hj, _⟩ := hl
    have hj' := Finset.mem_Ioo.mp hj
    change 2 < j ∧ j < 3 at hj'
    omega

lemma independentExample_eventualRank :
    EventualRank externalExample (productCoupling 1) independentExample :=
  ae_of_all _ fun ω => Eventually.of_forall fun n =>
    externalExample_no_rank_failure (independentExample n ω) n ((productCoupling 1).weights n ω)

/-- The independent parameter is always in the good-rank event, even before taking limits. -/
lemma independentExample_rank_rate (I : (ℕ → ENNReal) → Prop) (hI : RateIdeal I 2) :
    I (fun n => productLaw 1 {ω | ω n ∈ externalExample.badRank
      (independentExample n ω) externalExample.K n}) := by
  refine hI.mono (b := fun _ => 0) (fun n => ?_) hI.zero
  have hz : {ω | ω n ∈ externalExample.badRank (independentExample n ω) externalExample.K n} = ∅ :=
    Set.eq_empty_iff_forall_notMem.mpr fun ω => externalExample_no_rank_failure (independentExample n ω) n (ω n)
  rw [hz, measure_empty]

private lemma degree_admissible {A : Type*} [NormedAddCommGroup A] [MeasurableSpace A]
    {a q d : ℕ} {f : A → (Fin a → ℝ) → ℝ} {c : A} {z : (Fin a → ℝ) → Fin a → ℝ}
    (S : Set ℕ) (hq : q = 1 ∨ q = 2) (hd : q*d = 2)
    (hR : LocalRegAt f c z) (hD : DegreeAtMost d f c) : Admissible S q f c z := by
  obtain ⟨δ, hδ, C, hC, hb⟩ := hD
  have hexp : (d : ℝ) = 2 / (q : ℝ) := by
    have hq0 : (q : ℝ) ≠ 0 := by rcases hq with rfl | rfl <;> norm_num
    apply (eq_div_iff hq0).2
    rw [mul_comm, ← Nat.cast_mul, hd]
    norm_num
  refine ⟨hR, δ, hδ, C, 0, d, 0, hC, le_rfl, ?_, ?_⟩
  · rcases hq with rfl | rfl <;> norm_num
  intro m u hm
  have hs : ‖u‖ ≤ max (maskedNorm S u) (maskedNorm Sᶜ u) := by
    refine (pi_norm_le_iff_of_nonneg (le_max_of_le_left (norm_nonneg _))).2 fun i => ?_
    classical
    by_cases hi : (i : ℕ) ∈ S
    · apply le_max_of_le_left
      unfold maskedNorm
      simpa only [hi, if_true] using norm_le_pi_norm (fun j : Fin a => if (j : ℕ) ∈ S then u j else 0) i
    · apply le_max_of_le_right
      have hi' : (i : ℕ) ∈ Sᶜ := hi
      unfold maskedNorm
      simpa only [hi', if_true] using norm_le_pi_norm (fun j : Fin a => if (j : ℕ) ∈ Sᶜ then u j else 0) i
  have hp : (1 + ‖u‖)^d ≤ (1 + maskedNorm S u)^d + (1 + maskedNorm Sᶜ u)^d := by
    rcases le_total (maskedNorm S u) (maskedNorm Sᶜ u) with h | h
    · rw [max_eq_right h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_left (by positivity))
    · rw [max_eq_left h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) d).trans
        (le_add_of_nonneg_right (by positivity))
  have hz : Real.rpow (1 + maskedNorm Sᶜ u) 0 = 1 := Real.rpow_zero _
  have ht : Real.rpow (1 + maskedNorm Sᶜ u) (2 / (q : ℝ)) = (1 + maskedNorm Sᶜ u)^d := by
    rw [← hexp]
    exact Real.rpow_natCast _ _
  exact (hb m u hm).trans (mul_le_mul_of_nonneg_left
    (by rw [hz, ht, pow_zero, one_mul]; linarith) hC)

/-- A joint mixed-growth witness with an anticipative parameter and a parameter-free prefix. -/
lemma external_hypotheses :
    ExtLocal externalExample ∧
    (∀ a < externalExample.K, DegreeAtMost 1 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center)) ∧
    (∀ b ≤ externalExample.K, DegreeAtMost 2 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center)) ∧
    (∀ n, Measurable (anticipatingExample n)) ∧
    ParamCvI ProbRate (productLaw 1) anticipatingExample externalExample.center ∧
    ConvergesAS (productLaw 1) anticipatingExample externalExample.center ∧
    (∀ a < externalExample.K, Admissible {0, 1} 2 (externalExample.φ a)
      ((fun b => externalExample.limit.mstar b), externalExample.center) (externalExample.limit.row a)) ∧
    (∀ b ≤ externalExample.K, Admissible {0, 1} 1 (externalExample.ψ b)
      ((fun c => externalExample.limit.mstar c), externalExample.center) (externalExample.limit.row b)) ∧
    DrivenOpp externalExample (productCoupling 1) anticipatingExample {0, 1} ∧
    PrefixFree externalExample {0, 1} := by
  let p := transposeExample
  let e := externalExample
  have hp := transpose_hypotheses.2.1
  have hlim : e.limit = p := by
    have hφ : e.limit.φ = p.φ := by
      funext a m u
      simp [e, p, externalExample, ExtSpec.atParam, transposeExample]
    change (Spec.mk p.mat p.tr p.σ e.limit.φ p.ψ p.K : Spec 1) = p
    rw [hφ] <;> rfl
  let c (a : ℕ) : (Fin a → ℝ) × (Fin 1 → ℝ) := ((fun b => e.limit.mstar b), e.center)
  have hφC (a : ℕ) : Continuous (Function.uncurry (e.φ a)) := by
    by_cases ha : a = 2
    · change Continuous (fun x : ((Fin a → ℝ) × (Fin 1 → ℝ)) × (Fin a → ℝ) =>
        if a = 2 then x.1.2 0 * eg x.2 0 else 1)
      simp only [if_pos ha]
      exact ((continuous_apply _).comp (continuous_snd.comp continuous_fst)).mul
        ((continuous_eg _).comp continuous_snd)
    · simpa only [e, externalExample, if_neg ha, Function.uncurry] using
        (continuous_const : Continuous fun _ : ((Fin a → ℝ) × (Fin 1 → ℝ)) × (Fin a → ℝ) => (1 : ℝ))
  have hφD (a : ℕ) : DegreeAtMost 1 (e.φ a) (c a) := by
    refine ⟨1, one_pos, 2, by norm_num, ?_⟩
    intro x u hx
    have ht := (norm_le_pi_norm (x.2 - (c a).2) (0 : Fin 1)).trans
      ((norm_snd_le (x-c a)).trans hx)
    change ‖x.2 0 - 1‖ ≤ 1 at ht
    rw [Real.norm_eq_abs, abs_le] at ht
    have h2 : |x.2 0| ≤ 2 := by rw [abs_le]; constructor <;> linarith [ht.1, ht.2]
    by_cases ha : a = 2
    · change |(if a = 2 then x.2 0 * eg u 0 else 1)| ≤ _
      rw [if_pos ha, abs_mul, pow_one]
      calc
        _ ≤ 2 * ‖u‖ := mul_le_mul h2 (abs_eg_le_norm u 0) (abs_nonneg _) (by norm_num)
        _ ≤ _ := by linarith
    · simp only [e, externalExample, if_neg ha, abs_one, pow_one]
      linarith [norm_nonneg u]
  have hψD (b : ℕ) : DegreeAtMost 2 (e.ψ b) (c b) := by
    refine ⟨1, one_pos, 1, zero_le_one, ?_⟩
    intro x u _
    have hs := pow_le_pow_left₀ (abs_nonneg _) (abs_eg_le_norm u 0) 2
    rw [sq_abs] at hs
    have hz : e.ψ b x u = if b = 3 ∨ b = 1 then (eg u 0)^2 else 0 := by
      by_cases h : b = 3
      · simp [e, externalExample, transposeExample, h]
      · by_cases h' : b = 1
        · subst b
          simp [e, externalExample, transposeExample, ywPsi, eg, sq]
        · simp [e, externalExample, transposeExample, ywPsi, h, h']
    rw [hz, one_mul]
    by_cases h : b = 3 ∨ b = 1
    · rw [if_pos h, abs_of_nonneg (sq_nonneg _)]
      nlinarith [norm_nonneg u]
    · rw [if_neg h, abs_zero]
      positivity
  have hφR (a : ℕ) : LocalRegAt (e.φ a) (c a) (e.limit.row a) := by
    obtain ⟨δ, hδ, C, hC, hb⟩ := hφD a
    exact ⟨(hφC a).measurable, ae_of_all _ fun _ => (hφC a).continuousAt, δ, hδ, C, 1, hC, hb⟩
  have hψR (b : ℕ) (hb : b ≤ e.K) : LocalRegAt (e.ψ b) (c b) (e.limit.row b) := by
    dsimp only [c]
    rw [hlim]
    exact localRegAt_prod_ignore e.center (hp.moment b hb)
  have he : ExtLocal e :=
    ⟨fun a => (hφC a).measurable,
      fun b => ((classA_measurable_maps p hp).2 b).comp
        ((measurable_fst.comp measurable_fst).prodMk measurable_snd),
      fun a _ => hφR a, hψR⟩
  have hΘm (n : ℕ) : Measurable (anticipatingExample n) := by
    refine measurable_pi_iff.2 fun i => ?_
    exact measurable_const.add
      (((Finset.measurable_sum _ fun j _ => (measurable_pi_apply j).comp (measurable_pi_apply n)).sin).div_const _)
  have hΘb (n : ℕ) (ω : ∀ n, Idx 1 n → ℝ) :
      ‖anticipatingExample n ω - e.center‖ ≤ 1 / ((n : ℝ)+1) := by
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
    rw [Real.norm_eq_abs]
    change |1 + Real.sin (∑ j, ω n j) / ((n : ℝ)+1) - 1| ≤ _
    rw [add_sub_cancel_left, abs_div, abs_of_nonneg (by positivity : 0 ≤ (n : ℝ)+1)]
    exact div_le_div_of_nonneg_right (Real.abs_sin_le_one _) (by positivity)
  have hΘp : ParamCvI ProbRate (productLaw 1) anticipatingExample e.center := by
    intro ε hε
    refine rateIdeal_probRate.mono_eventually (b := fun _ => 0) (fun _ => prob_le_one) ?_ rateIdeal_probRate.zero
    filter_upwards [(tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hε] with n hn
    have hz : {ω | ε ≤ ‖anticipatingExample n ω - e.center‖} = ∅ :=
      Set.eq_empty_iff_forall_notMem.mpr fun ω hw => (not_lt_of_ge hw) ((hΘb n ω).trans_lt hn)
    rw [hz, measure_empty]
  have hΘas : ConvergesAS (productLaw 1) anticipatingExample e.center :=
    ae_of_all _ fun ω => tendsto_iff_norm_sub_tendsto_zero.mpr
      (tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds
        tendsto_one_div_add_atTop_nhds_zero_nat (fun _ => norm_nonneg _) (fun n => hΘb n ω))
  refine ⟨he, fun a _ => hφD a, fun b _ => hψD b, hΘm, hΘp, hΘas,
    fun a _ => degree_admissible _ (Or.inr rfl) rfl (hφR a) (hφD a),
    fun b hb => degree_admissible _ (Or.inl rfl) rfl (hψR b hb) (hψD b), ?_, ?_⟩
  · intro a ha ha' t ht hc
    have ha1 : a = 1 := by
      simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ha'
      omega
    have ht0 : t = 0 := by omega
    subst t
    subst a
    exfalso
    simpa [e, externalExample, transposeExample, cls, oppClass, fClass, bClass] using hc
  · intro a ha ha' b hb θ n G i
    simp only [Set.mem_insert_iff, Set.mem_singleton_iff] at ha'
    have hb2 : b ≠ 2 := by omega
    simp [e, externalExample, ExtSpec.atParam, transposeExample, xin, xM, hb2]

/-- The external readout combines the coefficient with a polynomial row statistic. -/
def exampleReadout : externalExample.Test := fun x u => x.2 0 * (1 + ‖u‖^2) + x.1 (Fin.last _)

/-- The external test appearing in the deterministic, independent and anticipative instances. -/
lemma example_readout_hypotheses :
    externalExample.LocalTest exampleReadout ∧
    DegreeAtMost 2 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center) ∧
    Admissible {0, 1} 1 exampleReadout ((fun b => externalExample.limit.mstar b), externalExample.center)
      (externalExample.limit.row externalExample.K) := by
  let c : (Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ) :=
    ((fun b => externalExample.limit.mstar b), externalExample.center)
  let C : ℝ := 3 + ‖c.1‖
  have hC : 0 ≤ C := by positivity
  have hgrowth (x : (Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ))
      (u : Fin externalExample.K → ℝ) (hx : ‖x - c‖ ≤ 1) :
      |exampleReadout x u| ≤ C * (1 + ‖u‖)^2 := by
    have hθ := (norm_le_pi_norm (x.2 - c.2) (0 : Fin 1)).trans ((norm_snd_le (x-c)).trans hx)
    change ‖x.2 0 - 1‖ ≤ 1 at hθ
    have hθ' : |x.2 0| ≤ 2 := by
      rw [Real.norm_eq_abs, abs_le] at hθ
      rw [abs_le]
      constructor <;> linarith [hθ.1, hθ.2]
    have hm : |x.1 (Fin.last _)| ≤ 1 + ‖c.1‖ := by
      rw [← Real.norm_eq_abs]
      refine (norm_le_pi_norm _ _).trans ?_
      have h := (norm_add_le (x.1 - c.1) c.1).trans
        (add_le_add ((norm_fst_le (x-c)).trans hx) le_rfl)
      simpa only [sub_add_cancel] using h
    calc
      _ ≤ |x.2 0| * (1 + ‖u‖^2) + |x.1 (Fin.last _)| := by
        unfold exampleReadout
        simpa only [abs_mul, abs_of_nonneg (show 0 ≤ 1 + ‖u‖^2 by positivity)] using abs_add_le _ _
      _ ≤ 2 * (1 + ‖u‖^2) + (1 + ‖c.1‖) :=
        add_le_add (mul_le_mul_of_nonneg_right hθ' (by positivity)) hm
      _ ≤ C * (1 + ‖u‖)^2 := by
        dsimp [C]
        nlinarith [norm_nonneg u, norm_nonneg c.1, mul_nonneg (norm_nonneg u) (norm_nonneg c.1),
          mul_nonneg (sq_nonneg ‖u‖) (norm_nonneg c.1)]
  have hcont : Continuous (Function.uncurry exampleReadout) := by
    change Continuous (fun x : ((Fin (externalExample.K + 1) → ℝ) × (Fin 1 → ℝ)) ×
      (Fin externalExample.K → ℝ) => x.1.2 0 * (1 + ‖x.2‖^2) + x.1.1 (Fin.last _))
    fun_prop
  refine ⟨⟨hcont.measurable, ae_of_all _ fun _ => hcont.continuousAt, 1, one_pos, C, 2, hC, hgrowth⟩,
    ⟨1, one_pos, C, hC, hgrowth⟩, ?_⟩
  refine ⟨⟨hcont.measurable, ae_of_all _ fun _ => hcont.continuousAt, 1, one_pos, C, 2, hC, hgrowth⟩,
    1, one_pos, C, 0, 2, 0, hC, le_rfl, by norm_num, ?_⟩
  intro x u hx
  let S : Set ℕ := {0, 1}
  have hs : ‖u‖ ≤ max (maskedNorm S u) (maskedNorm Sᶜ u) := by
    have h0 : 0 ≤ max (maskedNorm S u) (maskedNorm Sᶜ u) := le_max_of_le_left (norm_nonneg _)
    refine (pi_norm_le_iff_of_nonneg h0).2 fun j => ?_
    classical
    by_cases hj : (j : ℕ) ∈ S
    · apply le_max_of_le_left
      unfold maskedNorm
      simpa only [hj, if_true] using norm_le_pi_norm (fun i : Fin externalExample.K => if (i : ℕ) ∈ S then u i else 0) j
    · apply le_max_of_le_right
      have hcj : (j : ℕ) ∈ Sᶜ := hj
      unfold maskedNorm
      simpa only [hcj, if_true] using norm_le_pi_norm (fun i : Fin externalExample.K => if (i : ℕ) ∈ Sᶜ then u i else 0) j
  have hp : (1 + ‖u‖)^2 ≤ (1 + maskedNorm S u)^2 + (1 + maskedNorm Sᶜ u)^2 := by
    rcases le_total (maskedNorm S u) (maskedNorm Sᶜ u) with h | h
    · rw [max_eq_right h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) 2).trans
        (le_add_of_nonneg_left (sq_nonneg _))
    · rw [max_eq_left h] at hs
      exact (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hs) 2).trans
        (le_add_of_nonneg_right (sq_nonneg _))
  have hzero : Real.rpow (1 + maskedNorm Sᶜ u) 0 = 1 := Real.rpow_zero _
  have htwo : Real.rpow (1 + maskedNorm Sᶜ u) (2 / (↑(1 : ℕ) : ℝ)) = (1 + maskedNorm Sᶜ u)^2 := by
    norm_num only [Nat.cast_one, div_one]
    exact Real.rpow_natCast _ 2
  exact (hgrowth x u hx).trans (mul_le_mul_of_nonneg_left
    (by rw [hzero, htwo, pow_zero, one_mul]; linarith) hC)

/-- Borel parameter feedback that varies with the first nonconstant moment. -/
def exampleFeedback (a : ℕ) (m : Fin a → ℝ) : Fin 1 → ℝ :=
  fun _ => 1 + (eg m 1 - externalExample.limit.mstar 1) * (if 1 < a then 1 else 0)

/-- Witness for encoding the external coefficient via internal moments. -/
lemma example_feedback_hypotheses :
    (∀ a, Measurable (exampleFeedback a)) ∧
    (∀ a ≤ externalExample.K,
      ContinuousAt (exampleFeedback a) (fun b => externalExample.limit.mstar b) ∧
      exampleFeedback a (fun b => externalExample.limit.mstar b) = externalExample.center) ∧
    (externalExample.internalize exampleFeedback).rank ProbRate := by
  have hc (a : ℕ) : Continuous (exampleFeedback a) := by
    refine continuous_pi fun _ => ?_
    exact continuous_const.add (((continuous_eg 1).sub continuous_const).mul continuous_const)
  refine ⟨fun a => (hc a).measurable, fun a _ => ⟨(hc a).continuousAt, ?_⟩, ?_⟩
  · funext i
    unfold exampleFeedback
    by_cases ha : 1 < a
    · have he : eg (fun b : Fin a => externalExample.limit.mstar b) 1 = externalExample.limit.mstar 1 := by
        exact eg_of_lt _ ⟨1, ha⟩
      simp [he, externalExample]
    · simp [ha, externalExample]
  · let q := externalExample.internalize exampleFeedback
    intro u j hu hj _ hz
    change j < 3 at hj
    have hu' : u = 0 ∨ u = 1 := by omega
    rcases hu' with rfl | rfl
    · have hzero : q.pivotStar 0 = 1 := by
        unfold Spec.pivotStar
        rw [cholRec_diag]
        simp [gramG, inpM, q, ExtSpec.internalize, ExtSpec.atParam, externalExample, transposeExample]
      exact (one_ne_zero (hzero.symm.trans hz)).elim
    · refine rateIdeal_probRate.of_eq_zero fun n => ?_
      have hzero (W : Idx 1 n → ℝ) : q.pivot n 1 W = 0 := by
        refine empPivot_eq_zero_of_rel q.mat q.tr q.σ q.φ q.ψ W (fun _ => 1) fun i => ?_
        rw [Fin.sum_univ_one]
        let G := q.rows 1 n W
        change xin (xM q.σ q.φ q.ψ) G 1 i =
          if cls q.mat q.tr 0 = cls q.mat q.tr 1 then 1 * xin (xM q.σ q.φ q.ψ) G 0 i else 0
        rw [xin_xM _ _ _ G le_rfl, xin_xM _ _ _ G (Nat.zero_le 1)]
        simp [q, cls, ExtSpec.internalize, ExtSpec.atParam, externalExample, transposeExample]
      simp [hzero]

#print axioms independentExample_nonconstant
#print axioms independentExample_indep
#print axioms independentExample_rate
#print axioms independentExample_as
#print axioms independentExample_eventualRank
#print axioms independentExample_rank_rate

end TensorEngine.Programs.GenX.ParamControlled
