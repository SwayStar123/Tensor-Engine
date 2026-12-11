/- (G2) `FeatureLearningStatement`: own updates have positive limits below a base lr η₀ for W_O, W_V, W_down, W_up,
   the embedding, the block and final gains and the readout.

   For each group, step t < T and small η > 0 the summed limit own-update constant Σ_p `ownLim` of the scaled config is
   positive (`eventually_mat_pos_of_gram` here; `FeatureLearningVec.lean` for the vector groups): a nonzero
   own-update direction at η = 0 (step-0 gradient Grams of `InitPos.lean` and `InitBwd.lean` through Adam's first step
   `adS₁`) gives a positive limit at every small η > 0 by the continuity of the limit in the lr scale
   (`AdamNet/Cont.lean`). Finitely many such conditions hold below one η₀ (`Filter.eventually_all`), and each
   transports to `ConvergesPos` under the network's own law (`convergesPos_of_ownLim`). -/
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

/-- **A matrix with a positive step-0 gradient Gram** (`GramPos`, at zero lr) has a positive summed limit own update
    for all small η > 0 (Align: some coordinate of the step-1 own-update vector has positive energy). -/
lemma eventually_mat_pos_of_gram (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) (m : Mat c.L c.H)
    (hg : 0 < ∑ p, ∑ q, (∫ ξ, (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0
      ((tfNet (c.scaleLr 0)).mgrad m).l ξ p * (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0
        ((tfNet (c.scaleLr 0)).mgrad m).l ξ q ∂(stdPi ((tfNet (c.scaleLr 0)).K T))) *
      ∫ ξ, (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).mgrad m).r ξ p *
        (tfNet (c.scaleLr 0)).rowsAt T ((tfNet (c.scaleLr 0)).Ostar T) 0 ((tfNet (c.scaleLr 0)).mgrad m).r ξ q
          ∂(stdPi ((tfNet (c.scaleLr 0)).K T))) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat m) q := by
  have hr0 := tfNet_reg (hw.reg.scaleLr 0)
  obtain ⟨p, hp⟩ := Net.exists_ownVec_sq_pos hr0 (Net.outerPL_star T hr0) (fun p => (hr0.mgrad m p).1)
    (fun p => (hr0.mgrad m p).2) (Net.stepReg_acfg hr0 hw.β₁ (hr0.meps m)) hg
  cases m <;>
  exact eventually_mat_pos hw ht _ p (lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ =>
    congrArg (· ^ 2) (Net.dir_fwd_eq_ownVec (net := tfNet (c.scaleLr 0)) _ p ξ).symm)))

/-- **(G2) Positive own-update limits below a base lr η₀** (`FeatureLearningStatement`): at the witness, for every
    T there is η₀ > 0 such that for every base lr η ∈ (0, η₀), step t < T, layer and head, Σ_p ms of the own update of
    W_O, W_V, W_down, W_up, the embedding, the block gains (the attention gains when H ≥ 1), the final gain and the
    readout converges in probability, under the network's own iid init, to a positive constant. Proof: at η = 0 the
    step-0 gradient Grams are positive (`witness_gramPos`, `witness_initPos_bwd`) and the gains' same-row gradients are
    not a.e. zero, so the Adam first-step direction is nonzero and the limit own update, η² times a limit continuous
    in η (`AdamNet/Cont.lean`), is positive at every small η > 0; η₀ is below the finitely many thresholds. -/
theorem transformer_adam_feature_learning : FeatureLearningStatement := by
  intro c hw T
  have hg := witness_gramPos hw T
  have hb := witness_initPos_bwd T hw
  have h : ∀ᶠ η in 𝓝[>] (0 : ℝ), ∀ t : Fin T,
      (∀ l h, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.o l h)) q) ∧
      (∀ l h, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.v l h)) q) ∧
      (∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.down l)) q) ∧
      (∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.mat (.up l)) q) ∧
      0 < ∑ q, ownLim (c.scaleLr η) T t .embed q ∧
      (0 < c.H → ∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.gainA l) q) ∧
      (∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.gainM l) q) ∧
      0 < ∑ q, ownLim (c.scaleLr η) T t .gainF q ∧ 0 < ∑ q, ownLim (c.scaleLr η) T t .readout q := by
    refine eventually_all.2 fun t => ?_
    have ht : (t : ℕ) + 1 ≤ T := t.2
    have hA : ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < c.H → ∀ l, 0 < ∑ q, ownLim (c.scaleLr η) T t (.gainA l) q := by
      by_cases hH : 0 < c.H
      · filter_upwards [eventually_all.2 fun l => eventually_gainA_pos hw hH ht l] with η hη
        exact fun _ => hη
      · exact Eventually.of_forall fun _ h => absurd h hH
    exact (eventually_all.2 fun l => eventually_all.2 fun h => eventually_mat_pos_of_gram hw ht (.o l h) (hg.1 l h)).and
      ((eventually_all.2 fun l => eventually_all.2 fun h => eventually_mat_pos_of_gram hw ht (.v l h) (hb.1 l h)).and
      ((eventually_all.2 fun l => eventually_mat_pos_of_gram hw ht (.down l) (hg.2.1 l)).and
      ((eventually_all.2 fun l => eventually_mat_pos_of_gram hw ht (.up l) (hb.2.1 l)).and
      ((eventually_embed_pos hw ht).and (hA.and ((eventually_all.2 fun l => eventually_gainM_pos hw ht l).and
      ((eventually_gainF_pos hw ht).and (eventually_readout_pos hw ht))))))))
  obtain ⟨η₀, hη₀, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 h
  refine ⟨η₀, hη₀, fun η h0 h1 t ht => ?_⟩
  obtain ⟨ho, hv, hd, hu, he, hA, hM, hg, hr⟩ := hsub (Set.mem_Ioo.2 ⟨h0, h1⟩) ⟨t, ht⟩
  have hreg := hw.reg.scaleLr η
  have hT := Nat.succ_le_of_lt ht
  exact ⟨fun l h => convergesPos_of_ownLim hreg hT _ (ho l h), fun l h => convergesPos_of_ownLim hreg hT _ (hv l h),
    fun l => convergesPos_of_ownLim hreg hT _ (hd l), fun l => convergesPos_of_ownLim hreg hT _ (hu l),
    convergesPos_of_ownLim hreg hT _ he, fun hH l => convergesPos_of_ownLim hreg hT _ (hA hH l),
    fun l => convergesPos_of_ownLim hreg hT _ (hM l), convergesPos_of_ownLim hreg hT _ hg,
    convergesPos_of_ownLim hreg hT _ hr⟩

end TensorEngine.Programs.Transformer
