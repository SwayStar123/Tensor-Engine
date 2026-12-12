-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.NoRankMoment
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NoRank.ZdotMaster

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NoRank

variable {M : ℕ} (p : Spec M)


/-- All-coordinate tightness implies the selected-prefix tightness at every earlier stage. -/
private lemma masked_univ_of_prefix_momBdd {a b : ℕ} (hB : MomBdd (p.rows b)) (ha : a ≤ b) :
    MaskedMomBdd (matsLaw M) Set.univ (p.rows a) := by
  intro j _ q
  refine Tight.mono (Eventually.of_forall fun n W => ?_) (hB q)
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
  have hprefix : p.rows b n W i (Fin.castLE ha j) = p.rows a n W i j :=
    congrFun (congrFun (gvarsT_restrictD p.mat p.tr (xM p.σ p.φ p.ψ) ha W) i) j
  rw [← hprefix]
  have hn := norm_le_pi_norm (p.rows b n W i) (Fin.castLE ha j)
  rw [Real.norm_eq_abs] at hn
  exact pow_le_pow_left₀ (abs_nonneg _) hn q

/-- Known widthwise tightness bypasses the opposite-pivot step in the mixed induction. -/
private lemma known_tight_stage_prefix (hA : ClassALoc p) {b : ℕ} (hb : b ≤ p.K)
    (hB : ∀ a ≤ b, MaskedMomBdd (matsLaw M) Set.univ (p.rows a)) :
    MixedStage p Set.univ b := by
  let e := p.noExternal
  let W := productCoupling M
  let Θ := zeroExternal M
  have hE := extLocal_of_readoutOnly p (0 : Fin 0 → ℝ) hA
  have hΘ := zeroExternal_rate p
  have hs : ∀ a ≤ b, DrivenStage e W Θ Set.univ a := by
    intro a ha
    induction a with
    | zero => exact driven_stage_zero e W Θ hE hΘ Set.univ
    | succ a ih =>
      have h := ih (Nat.le_of_succ_le ha)
      have hK : a + 1 ≤ p.K := ha.trans hb
      have hinput := driven_input_close e W Θ hE hΘ hK h
        (admissible_prod_ignore (all_admissible (Or.inr rfl) (hA.input a hK)))
      have hc := driven_grow_close e W Θ hK h (propagate_driven_input e W Θ hK hinput)
      have ht := noExternal_masked p hA (hB (a+1) ha)
      exact ⟨driven_grow_moments e W Θ hE hΘ hK h hc ht
        (admissible_prod_ignore (all_admissible (Or.inl rfl) (hA.moment (a+1) hK))), hc, ht⟩
  exact mixedStage_of_noExternal p hA hb (hs b le_rfl)

/-- Tightness of input quadratic means from tightness of preceding output moments. -/
lemma zdot_input_tight (hA : ClassALoc p) {a : ℕ} (ha : a < p.K)
    (hB : MomBdd (p.rows a)) :
    Stab.BddInProb (fun n W => (∑ i, |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2) / n) := by
  have hs := known_tight_stage_prefix p hA ha.le
    (fun b hb => masked_univ_of_prefix_momBdd p hB hb)
  let m (n : ℕ) (W : Idx M n → ℝ) (b : Fin a) := p.moment a b n W
  let c (b : Fin a) := p.mstar b
  obtain ⟨δ, hδ, C, r, hC, hbound⟩ := (hA.input a ha).growth
  have hm := CvI.norm_pi rateIdeal_probRate (fun b : Fin a => hs.1 b b.isLt.le)
  have hdev : Tendsto (fun n => matsLaw M n {W | δ ≤ ‖m n W - c‖}) atTop (𝓝 0) := by
    simpa only [ProbRate, sub_zero, abs_of_nonneg (norm_nonneg _)] using hm δ hδ
  let A : ℝ := (|p.σ a| * C)^2 * 2^(r*2)
  let Y (n : ℕ) (W : Idx M n → ℝ) := A * (1 + (∑ i, ‖p.rows a n W i‖^(r*2)) / n)
  have hY : Tight (matsLaw M) Y :=
    ((tight_const 1).add (hB (r*2))).const_mul (a := A) (by dsimp [A]; positivity)
  intro ε hε
  obtain ⟨B, hB'⟩ := hY (ε / 2) (ENNReal.half_pos hε.ne')
  refine ⟨B, ?_⟩
  filter_upwards [hB', ENNReal.tendsto_nhds_zero.1 hdev _ (ENNReal.half_pos hε.ne')] with n hn hgood
  refine (measure_mono (t := {W | B < Y n W} ∪ {W | δ ≤ ‖m n W - c‖}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hn hgood).trans (ENNReal.add_halves ε).le))
  intro W hW
  by_cases hbad : δ ≤ ‖m n W - c‖
  · exact Or.inr hbad
  apply Or.inl
  have hW' : B < (∑ i, |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2) / n := hW
  apply hW'.trans_le
  have hrow (i : Fin n) :
      |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2 ≤ A * (1 + ‖p.rows a n W i‖^(r*2)) := by
    rw [xin_xM p.σ p.φ p.ψ (p.rows a n W) le_rfl, abs_mul]
    have hg := hbound (m n W) (p.rows a n W i) (lt_of_not_ge hbad).le
    calc
      _ ≤ (|p.σ a| * (C * (1 + ‖p.rows a n W i‖)^r))^2 :=
        pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_left hg (abs_nonneg _)) 2
      _ = (|p.σ a| * C)^2 * (1 + ‖p.rows a n W i‖)^(r*2) := by
        rw [← mul_assoc, mul_pow, ← pow_mul]
      _ ≤ _ := by
        unfold A
        rw [mul_assoc]
        exact mul_le_mul_of_nonneg_left
          (by simpa only [abs_norm] using Limits.one_add_pow_le ‖p.rows a n W i‖ (norm_nonneg _) (r*2))
          (sq_nonneg _)
  calc
    _ ≤ (∑ i, A * (1 + ‖p.rows a n W i‖^(r*2))) / n :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hrow i) (Nat.cast_nonneg _)
    _ = A * ((n : ℝ) / n + (∑ i, ‖p.rows a n W i‖^(r*2)) / n) := by
      rw [← Finset.mul_sum, mul_div_assoc, Finset.sum_add_distrib, add_div]
      simp
    _ ≤ Y n W := mul_le_mul_of_nonneg_left (add_le_add (div_self_le_one _) le_rfl) (by positivity)

/-- The Gaussian and Ż pieces transfer input tightness to the new column's moments. -/
lemma zdot_output_tight (hA : ClassALoc p) {a : ℕ} (ha : a < p.K)
    (hZ : ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K) (hB : MomBdd (p.rows a))
    (hx : Stab.BddInProb (fun n W => (∑ i, |xin (xM p.σ p.φ p.ψ) (p.rows a n W) a i|^2) / n)) :
    MomBdd (p.rows (a+1)) := by
  let X : InMap := fun {d} => xM p.σ p.φ p.ψ (n := d)
  obtain ⟨hφ, hψ⟩ := classA_measurable_maps p hA
  have hX : Meas X := meas_xM_of_meas p.σ hφ hψ
  refine momBdd_of_zdotMom p.mat p.tr hX (a+1) ?_ (zdotMom_stage p.mat p.tr (Nat.succ_le_of_lt ha) hZ)
  intro k hk
  have hka : k ≤ a := Nat.lt_succ_iff.mp hk
  rcases hka.eq_or_lt with rfl | hlt
  · simpa only [Stab.ms, sq_abs] using hx
  · have hprefix := momBdd_stage p.mat p.tr (fun _ _ => X) hka hB
    simpa only [Stab.ms, sq_abs] using zdot_input_tight p hA (hlt.trans ha) hprefix

lemma momBdd_empty_prefix : MomBdd (p.rows 0) := by
  exact momBdd_of_cols p.mat p.tr (K := 0) le_rfl (xM p.σ p.φ p.ψ) (fun c => c.elim0)

lemma momBdd_of_zdot_A (hA : ClassALoc p)
    (hZ : ZdotMom p.mat p.tr (xM p.σ p.φ p.ψ) p.K) : MomBdd (p.rows p.K) := by
  have h : ∀ a ≤ p.K, MomBdd (p.rows a) := by
    intro a ha
    induction a with
    | zero => exact momBdd_empty_prefix p
    | succ a ih =>
      have hB := ih (Nat.le_of_succ_le ha)
      exact zdot_output_tight p hA ha hZ hB (zdot_input_tight p hA ha hB)
  exact h p.K le_rfl

end TensorEngine.Programs.GenX.ParamControlled
