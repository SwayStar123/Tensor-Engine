/- (G2) `FeatureLearningStatement`: the maximal update is attained below a base lr η₀ for W_O, W_down, the embedding,
   the final gain and the readout (task 44, B6).

   For each group, step t < T and small η > 0 the summed limit own-update constant Σ_p `ownLim` of the scaled config is
   positive (`eventually_o_pos`, `eventually_down_pos` here; `FeatureLearningVec.lean` for the vector groups): a nonzero
   own-update direction at η = 0 (step-0 gradient Grams of `InitPos.lean` through Adam's first step `adS₁`) gives a
   positive limit at every small η > 0 by the continuity of the limit in the lr scale (`AdamNet/Cont.lean`). Finitely
   many such conditions hold below one η₀ (`Filter.eventually_all`), and each transports to `ConvergesPos` under the
   network's own law (`convergesPos_of_ownLim`). -/
import TensorEngine.Proofs.Transformer.FeatureLearningVec

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet InProb

variable {c : Cfg}

lemma matInRE_scaleLr (η : ℝ) (m : Mat c.L c.H) (q : Fin c.S) :
    matInRE (c := c.scaleLr η) m q = matInRE (c := c) m q := by
  cases m <;> rfl

lemma ownLim_mat_scaleLr (η : ℝ) (T t : ℕ) (m : Mat c.L c.H) (q : Fin c.S) :
    ownLim (c.scaleLr η) T t (.mat m) q = ((tfNet c).scaleLr η).ownStar T m (matInRE (c := c) m q) t := by
  show (tfNet (c.scaleLr η)).ownStar T m (matInRE (c := c.scaleLr η) m q) t = _
  rw [tfNet_scaleLr, matInRE_scaleLr]
  rfl

/-- **A positive step-1 direction of matrix m on the input at position p** (at zero lr) gives a positive summed limit
    own update for all small η > 0. -/
lemma eventually_mat_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (m : Mat c.L c.H) (p : Fin c.S)
    (hdir : 0 < ∫ ξ, ((tfNet (c.scaleLr 0)).dir T ((tfNet (c.scaleLr 0)).Ostar T) m false
      (matInRE (c := c) m p) ξ) ^ 2 ∂(stdPi ((tfNet (c.scaleLr 0)).K T))) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat m) q := by
  rw [tfNet_scaleLr] at hdir
  filter_upwards [eventually_nhdsGT_of_exists (Net.exists_ownStar_pos_of_dir (tfNet_reg hw.reg) tfNet_wf hw.β₁ ht
    (ins_useTag m p) (hw.lr _).ne' hdir)] with η hη
  refine lt_of_lt_of_le ?_ (single_le_sum (fun q _ => ownLim_nonneg (c := c.scaleLr η) T t (.mat m) q) (mem_univ p))
  rw [ownLim_mat_scaleLr]
  exact hη

/-- **W_O^{lh}**: the summed limit own update is positive for all small η > 0. -/
lemma eventually_o_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) (h : Fin c.H) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.o l h)) q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  obtain ⟨p, hp⟩ := Net.exists_ownVec_sq_pos hr0 (Net.outerPL_star T hr0) (fun p => (hr0.mgrad (.o l h) p).1)
    (fun p => (hr0.mgrad (.o l h) p).2) (Net.stepReg_acfg hr0 hw.β₁ (hr0.meps _)) ((witness_gramPos hw T).1 l h)
  refine eventually_mat_pos hw ht (.o l h) p ?_
  refine lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ => ?_))
  exact congrArg (· ^ 2) (Net.dir_fwd_eq_ownVec (net := tfNet (c.scaleLr 0)) (.o l h) p ξ).symm

/-- **W_down^l**: the summed limit own update is positive for all small η > 0. -/
lemma eventually_down_pos (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (l : Fin c.L) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.down l)) q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  obtain ⟨p, hp⟩ := Net.exists_ownVec_sq_pos hr0 (Net.outerPL_star T hr0) (fun p => (hr0.mgrad (.down l) p).1)
    (fun p => (hr0.mgrad (.down l) p).2) (Net.stepReg_acfg hr0 hw.β₁ (hr0.meps _)) ((witness_gramPos hw T).2.1 l)
  refine eventually_mat_pos hw ht (.down l) p ?_
  refine lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ => ?_))
  exact congrArg (· ^ 2) (Net.dir_fwd_eq_ownVec (net := tfNet (c.scaleLr 0)) (.down l) p ξ).symm

/-- **(G2) The maximal update is attained below a base lr η₀** (`FeatureLearningStatement`): at the witness, for every
    T there is η₀ > 0 such that for every base lr η ∈ (0, η₀), step t < T, layer and head, Σ_p ms of the own update of
    W_O, W_down, the embedding, the final gain and the readout converges in probability, under the network's own iid
    init, to a positive constant. Proof: at η = 0 the step-0 gradient Grams are positive (`witness_gramPos`, with the
    same-row second moment of the final gain's gradient, `gF_not_ae_zero`), so the Adam first-step direction is nonzero
    and the limit own update, η² times a limit continuous in η (`AdamNet/Cont.lean`), is positive at every small
    η > 0; η₀ is below the finitely many thresholds. -/
theorem transformer_adam_feature_learning : FeatureLearningStatement := by
  intro c hw T
  have h : ∀ᶠ η in 𝓝[>] (0 : ℝ), ∀ t : Fin T,
      (∀ l h, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.o l h)) q) ∧
      (∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.down l)) q) ∧
      0 < ∑ q, ownLim (c.scaleLr η) T t .embed q ∧ 0 < ∑ q, ownLim (c.scaleLr η) T t .gainF q ∧
      0 < ∑ q, ownLim (c.scaleLr η) T t .readout q := by
    refine eventually_all.2 fun t => ?_
    have ht : (t : ℕ) + 1 ≤ T := t.2
    exact (eventually_all.2 fun l => eventually_all.2 fun h => eventually_o_pos hw ht l h).and
      ((eventually_all.2 fun l => eventually_down_pos hw ht l).and ((eventually_embed_pos hw ht).and
        ((eventually_gainF_pos hw ht).and (eventually_readout_pos hw ht))))
  obtain ⟨η₀, hη₀, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 h
  refine ⟨η₀, hη₀, fun η h0 h1 t ht => ?_⟩
  obtain ⟨ho, hd, he, hg, hr⟩ := hsub (Set.mem_Ioo.2 ⟨h0, h1⟩) ⟨t, ht⟩
  have hreg := hw.reg.scaleLr η
  exact ⟨fun l h => convergesPos_of_ownLim hreg (Nat.succ_le_of_lt ht) _ (ho l h),
    fun l => convergesPos_of_ownLim hreg (Nat.succ_le_of_lt ht) _ (hd l),
    convergesPos_of_ownLim hreg (Nat.succ_le_of_lt ht) _ he, convergesPos_of_ownLim hreg (Nat.succ_le_of_lt ht) _ hg,
    convergesPos_of_ownLim hreg (Nat.succ_le_of_lt ht) _ hr⟩

end TensorEngine.Programs.Transformer
