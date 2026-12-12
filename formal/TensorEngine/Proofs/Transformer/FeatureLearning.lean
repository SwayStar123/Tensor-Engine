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

local notation "φ" => FNet.fw (tfZ c)

/-- The step-1 direction of a use of matrix k on the right factor Rr p is Align's `ownVec` of the pairs. -/
lemma dir_pairs {T : ℕ} {k : Mat c.L c.H} {Lr Rr : Fin c.S → GRE c} (hs : PairsAre ((tfZ c).net.mgrad k) Lr Rr)
    (p : Fin c.S) (ξ : Fin ((tfZ c).net.K T) → ℝ) :
    (tfZ c).net.dir T ((tfZ c).net.Ostar T) k false (Rr p) ξ = ownVec ((tfZ c).net.acfg ((tfZ c).net.meps k))
      (stdPi ((tfZ c).net.K T)) (fun ξ q => row0 c T (Lr q) ξ) (fun ξ q => row0 c T (Rr q) ξ) ξ p := by
  unfold Net.dir ownVec
  simp only [Bool.false_eq_true, ↓reduceIte]
  refine integral_congr_ae (Eventually.of_forall fun ξ' => ?_)
  have h := hs (fun L R => row0 c T L ξ * row0 c T R ξ') fun r => by simp [row0, Net.reR_cst]
  simp only [Net.entry0, Net.mOuterR, pairing]
  rw [h]

/-- **A matrix whose step-0 gradient Gram is positive** (`GramPos`, at zero lr; Lr, Rr its pairs) has a positive
    summed limit own update for all small η > 0 (Align: some coordinate of the step-1 own-update vector has positive
    energy, `exists_ownVec_sq_pos`; continuity in the lr scale, `AdamNet/Cont.lean`). -/
lemma eventually_mat_pos_of_gram (hw : Witness c) {T t : ℕ} (ht : t + 1 ≤ T) {m : Mat c.L c.H}
    {Lr Rr : Fin c.S → GRE c} (hs : PairsAre ((tfZ c).net.mgrad m) Lr Rr) (hm : ∀ p, Rr p = matInRE m p)
    (hLr : ∀ p, (Lr p).Reg (tfZ c).net.Bdd) (hRr : ∀ p, (Rr p).Reg (tfZ c).net.Bdd)
    (hg : GramPos T ((tfZ c).net.mgrad m)) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.mat m) q := by
  have hr0 := tfZ_netReg hw.reg
  obtain ⟨p, hp⟩ := Net.exists_ownVec_sq_pos hr0 (Net.outerPL_star T hr0.pw) hLr hRr
    (Net.stepReg_acfg hr0 hw.β₁ (hr0.meps m)) ((GramPos.iff_pairs hs).1 hg)
  have hdir : 0 < ∫ ξ, ((tfZ c).net.dir T ((tfZ c).net.Ostar T) m false (matInRE m p) ξ) ^ 2
      ∂(stdPi ((tfZ c).net.K T)) := by
    rw [← hm]
    exact lt_of_lt_of_eq hp (integral_congr_ae (Eventually.of_forall fun ξ => congrArg (· ^ 2) (dir_pairs hs p ξ).symm))
  rw [← net_zero] at hdir
  filter_upwards [eventually_nhdsGT_of_exists (Net.exists_ownStar_pos_of_dir (tfF_netReg hw.reg) tfF_netWf hw.β₁ ht
    (ins_useTag m p) (hw.lr _).ne' hdir)] with η hη
  exact lt_of_lt_of_le hη (single_le_sum (fun q _ => ownLimOf_nonneg _ T t (.mat m) q) (mem_univ p))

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
      (∀ l h, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.mat (.o l h)) q) ∧
      (∀ l h, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.mat (.v l h)) q) ∧
      (∀ l, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.mat (.down l)) q) ∧
      (∀ l, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.mat (.up l)) q) ∧
      0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t .embed q ∧
      (0 < c.H → ∀ l, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.gainA l) q) ∧
      (∀ l, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.gainM l) q) ∧
      0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t .gainF q ∧ 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t
        .readout q := by
    refine eventually_all.2 fun t => ?_
    have ht : (t : ℕ) + 1 ≤ T := t.2
    have hA : ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < c.H → ∀ l, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t (.gainA l) q := by
      by_cases hH : 0 < c.H
      · filter_upwards [eventually_all.2 fun l => eventually_gainA_pos hw hH ht l] with η hη
        exact fun _ => hη
      · exact Eventually.of_forall fun _ h => absurd h hH
    exact (eventually_all.2 fun l => eventually_all.2 fun h => eventually_mat_pos_of_gram hw ht (sum_gm_o · l h) (fun _
      => rfl) (fun _ => trivial) (fun _ => trivial) (hg.1 l h)).and
      ((eventually_all.2 fun l => eventually_all.2 fun h => eventually_mat_pos_of_gram hw ht (sum_gm_v · l h) (fun _ =>
        rfl) (fun _ => trivial) (fun _ => trivial) (hb.1 l h)).and
      ((eventually_all.2 fun l => eventually_mat_pos_of_gram hw ht (sum_gm_down · l) (fun _ => rfl) (fun _ => trivial)
        (fun _ => ⟨hw.reg.act, trivial⟩) (hg.2.1 l)).and
      ((eventually_all.2 fun l => eventually_mat_pos_of_gram hw ht (sum_gm_up · l) (fun _ => rfl) (fun _ => trivial)
        (fun _ => trivial) (hb.2.1 l)).and
      ((eventually_embed_pos hw ht).and (hA.and ((eventually_all.2 fun l => eventually_gainM_pos hw ht l).and
      ((eventually_gainF_pos hw ht).and (eventually_readout_pos hw ht))))))))
  obtain ⟨η₀, hη₀, hsub⟩ := mem_nhdsGT_iff_exists_Ioo_subset.1 h
  refine ⟨η₀, hη₀, fun η h0 h1 t ht => ?_⟩
  obtain ⟨ho, hv, hd, hu, he, hA, hM, hg, hr⟩ := hsub (Set.mem_Ioo.2 ⟨h0, h1⟩) ⟨t, ht⟩
  have hT := Nat.succ_le_of_lt ht
  have cp : ∀ g, 0 < ∑ q, ownLimOf c ((tfF c).net.scaleLr η) T t g q → ConvergesPos (c.scaleLr η) (ownMs (c.scaleLr η)
    g t) :=
    fun g hpos => convergesPos_of_ownLim (hw.reg.scaleLr η) hT g (hpos.trans_eq (sum_congr rfl fun q _ =>
      (ownLim_scaleLr η T t g q).symm))
  exact ⟨fun l h => cp _ (ho l h), fun l h => cp _ (hv l h), fun l => cp _ (hd l), fun l => cp _ (hu l), cp _ he,
    fun hH l => cp _ (hA hH l), fun l => cp _ (hM l), cp _ hg, cp _ hr⟩

end TensorEngine.Programs.Transformer
