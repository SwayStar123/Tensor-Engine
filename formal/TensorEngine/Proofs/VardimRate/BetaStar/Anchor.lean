import TensorEngine.Proofs.VardimRate.BetaStar.NormalEquations
import TensorEngine.Proofs.VardimRate.BetaStar.HatLaw
import TensorEngine.Proofs.VardimRate.BetaStar.StageCorrection
import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.VardimRate.BetaStar.GateObservables

open MeasureTheory ProbabilityTheory Finset Filter
open scoped MatrixOrder Matrix Topology

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- Compact normalized box K_R. -/
def RatioBox (R : ℝ) (ρ : C → ℝ) : Prop :=
  (∀ c, 1 ≤ ρ c ∧ ρ c ≤ R) ∧ ∃ c, ρ c = 1

/-- The balanced profile supplies a point of the normalized ratio box. -/
theorem profile_ratios (n : C → ℕ) (R : ℝ) (hn : Balanced n R (minDim n)) :
    RatioBox R (VardimRate.minimumRatios n) := by
  have hν : 0 < (minDim n : ℝ) := zero_lt_one.trans_le hn.one_le
  refine ⟨fun c => ?_, ?_⟩
  · exact ⟨(le_div_iff₀ hν).2 (by simpa using hn.lower c),
      (div_le_iff₀ hν).2 (hn.upper c)⟩
  · obtain ⟨c, _, hc⟩ := Finset.exists_mem_eq_inf' Finset.univ_nonempty n
    change minDim n = n c at hc
    exact ⟨c, by rw [VardimRate.minimumRatios, ← hc, div_self hν.ne']⟩

/-- Lemma 6a: the exact equations recover the complete Gaussian stage and the frozen scalars. -/
theorem exact_stage (p q : ℕ) (hp : P.Valid p q) (ρ : C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (θ : P.Params) (hs : P.Stein ρ θ) (hg : P.ApproxEquations ρ θ 0) :
    let S := P.spec.freeze (P.spec.alpha ρ)
    (Programs.stdPi P.T).map (fun z => (WithLp.toLp 2 (P.hats θ z) : Vec (Fin P.T))) =
      multivariateGaussian 0 ((S.stage ρ P.T).hatCov P.T) ∧
    (∀ j : Fin P.T, P.keptMoment j → θ.mu j = P.spec.alpha ρ j) ∧
    (∀ t : Fin P.T, P.zdot θ t =ᵐ[Programs.stdPi P.T] fun z =>
      P.spec.feedbackDot ρ t (WithLp.toLp 2 (P.hats θ z))) ∧
    P.rowMean P.testClass (P.rowTest θ) = P.center ρ := by
  have hnormal := fun t r hr => P.zdot_normal p q hp ρ hρ θ hs hg t r hr
  let S := P.frozen ρ
  let μ := Programs.stdPi P.T
  have agree : ∀ (k : ℕ) (hk : k ≤ P.T), P.CovAgree ρ θ k hk ∧
      (∀ᵐ z ∂μ, P.RowsAgree ρ θ k hk z) ∧ P.ScalarsAgree ρ θ k := by
    intro k
    induction k with
    | zero =>
      intro _
      exact ⟨fun i => i.elim0,ae_of_all _ fun _ i => i.elim0,
        fun _ hi => (Nat.not_lt_zero _ hi).elim⟩
    | succ k ih =>
      intro hk
      obtain ⟨hc,hr,hμ⟩ := ih (Nat.le_of_succ_le hk)
      have hnew := P.covariance_agreement_step p q hp ρ hρ θ hk hg hc hr hμ
      exact ⟨hnew, P.rows_agreement_step p q hp ρ hρ θ hk hnew hr hμ hnormal,
        P.scalar_agreement_step p q hp ρ hρ θ hk hg hc hr hμ⟩
  obtain ⟨hc,hr,hμ⟩ := agree P.T le_rfl
  have hmap := P.prefixHats_law p q hp ρ hρ θ le_rfl hc
  have hH (z : Fin P.T → ℝ) : P.prefixHats θ le_rfl z = WithLp.toLp 2 (P.hats θ z) := by
    rfl
  have hpad (z : Fin P.T → ℝ) : padHats (WithLp.toLp 2 (P.hats θ z) : Vec (Fin P.T)) = P.hatAt θ z := by
    funext i
    by_cases hi : i < P.T
    · rw [← hH]; exact P.pad_prefixHats θ le_rfl z hi
    · simp [padHats,hatAt,hi]
  have hmap' : μ.map (fun z => (WithLp.toLp 2 (P.hats θ z) : Vec (Fin P.T))) =
      multivariateGaussian 0 ((S.stage ρ P.T).hatCov P.T) := by
    have he := funext hH
    rw [he] at hmap
    exact hmap
  refine ⟨hmap',fun i => hμ i i.isLt, ?_,?_⟩
  · intro t
    filter_upwards [hr] with z hz
    have hh := hz t
    rw [P.rowG_eq] at hh
    change P.hats θ z t+P.zdot θ t z = _ at hh
    unfold Spec.feedbackDot Spec.feedbackRow Spec.realRow
    have he : (P.spec.freeze (P.spec.alpha ρ)).outputClass t = P.spec.outputClass t := rfl
    simp only [if_pos he,hpad,PiLp.toLp_apply]
    change P.zdot θ t z = S.row (S.stage ρ P.T).coef (P.hatAt θ z) P.T t - P.hats θ z t
    linarith only [hh]
  · let F (h : Vec (Fin P.T)) :=
      P.test (Fin.append (fun t : Fin P.T => P.spec.alpha ρ t) (S.realRow ρ P.T P.testClass h))
    obtain ⟨L,hL⟩ := hp.regularity
    obtain ⟨L',_,htest⟩ := hp.test_regularity
    have hFC : Continuous F := by
      refine htest.continuous.comp ((Fin.continuous_append _ _).comp
        (continuous_const.prodMk (continuous_pi fun i => ?_)))
      change Continuous (fun h : Vec (Fin P.T) => if S.outputClass i = P.testClass then
        S.row (S.stage ρ P.T).coef (padHats h) P.T i else 0)
      refine continuous_if_const _ (fun _ => ?_) (fun _ => continuous_const)
      obtain ⟨K,e,hK⟩ := S.exists_prefixPL_row (hL.freeze_pl _) (S.stage ρ P.T).coef le_rfl i
      exact hK.continuous P.T
    have hmask (z : Fin P.T → ℝ) : P.rowTest θ (P.mask P.testClass z) = P.rowTest θ z := by
      unfold rowTest
      congr 2
      funext i
      by_cases hi : P.spec.outputClass i = P.testClass
      · rw [if_pos hi,if_pos hi]
        exact (P.row_class_local θ _ _ i).1 fun j hj => if_pos (hj.trans hi)
      · simp only [if_neg hi]
    change (∫ z, P.rowTest θ (P.mask P.testClass z) ∂μ) =
      ∫ h, F h ∂multivariateGaussian 0 ((S.stage ρ P.T).hatCov P.T)
    simp_rw [hmask]
    have he : ∀ᵐ z ∂μ, P.rowTest θ z = F (P.prefixHats θ le_rfl z) := by
      filter_upwards [hr] with z hz
      rw [hH]
      exact P.test_of_full_agreement p q hp ρ θ z hz hμ
    rw [integral_congr_ae he,← hmap,
      integral_map (P.prefixHats_measurable θ le_rfl).aemeasurable hFC.aestronglyMeasurable]

/-- The normalized ratio set is a closed subset of the coordinate box. -/
theorem ratioBox_compact (R : ℝ) : IsCompact {ρ : C → ℝ | RatioBox R ρ} := by
  let S : Set (C → ℝ) := Set.pi Set.univ (fun _ => Set.Icc 1 R)
  let T : Set (C → ℝ) := ⋃ c : C, {ρ | ρ c = (1:ℝ)}
  have hS : IsCompact S := isCompact_univ_pi (fun _ => isCompact_Icc)
  have hT : IsClosed T := isClosed_iUnion_of_finite (fun c =>
    isClosed_eq (continuous_apply c) continuous_const)
  have he : {ρ : C → ℝ | RatioBox R ρ} = S ∩ T := by
    ext ρ
    simp only [RatioBox,S,T,Set.mem_setOf_eq,Set.mem_inter_iff,Set.mem_pi,Set.mem_iUnion,
      Set.mem_Icc,Set.mem_univ,true_implies]
  exact he ▸ hS.inter_right hT

private abbrev ParameterCoordinates :=
  (Fin P.T → Fin P.T → ℝ) × ((Fin P.T → Fin P.T → ℝ) × (Fin P.T → ℝ))

private def readParams (x : P.ParameterCoordinates) : P.Params := ⟨x.1,x.2.1,x.2.2⟩

private theorem parameterBox_eq_ball (K : ℝ) (hK : 0 ≤ K) :
    {x : P.ParameterCoordinates | (P.readParams x).Bounded K} = Metric.closedBall 0 K := by
  ext x
  rw [Metric.mem_closedBall,dist_zero_right,Prod.norm_def,Prod.norm_def,max_le_iff,max_le_iff]
  simp only [pi_norm_le_iff_of_nonneg hK,Real.norm_eq_abs,Set.mem_setOf_eq,Params.Bounded,readParams]
  exact ⟨fun ⟨h,hμ⟩ => ⟨fun t s => (h t s).1,(fun t s => (h t s).2),hμ⟩,
    fun ⟨ha,hg,hμ⟩ => ⟨fun t s => ⟨ha t s,hg t s⟩,hμ⟩⟩

private theorem observable_continuous_box {K : ℝ} {r : ℕ}
    {F : P.Params → (Fin P.T → ℝ) → ℝ} (H : P.ObservableControl K r F) :
    ContinuousOn (fun x : P.ParameterCoordinates => ∫ z, F (P.readParams x) z ∂Programs.stdPi P.T)
      {x | (P.readParams x).Bounded K} := by
  let I := ∫ z : Fin P.T → ℝ, (1+‖z‖^r) ∂Programs.stdPi P.T
  have hI : 0 ≤ I := integral_nonneg (fun _ => by positivity)
  let L := H.lip*I
  have hL : 0 ≤ L := mul_nonneg H.lip_nonneg hI
  apply (LipschitzOnWith.of_dist_le_mul (K := L.toNNReal) ?_).continuousOn
  intro x hx y hy
  rw [Real.dist_eq,dist_eq_norm,Real.coe_toNNReal L hL]
  exact P.observable_mean_lip H (P.readParams x) (P.readParams y) hx hy

/-- Compactness at the moving center (2.20), after exact solutions have been identified. -/
theorem anchor (p q : ℕ) (hp : P.Valid p q) (R K ε : ℝ) (hR : 1 ≤ R) (hK : 0 < K) (hε : 0 < ε) :
    ∃ η > (0 : ℝ), ∀ ρ, RatioBox R ρ → ∀ θ : P.Params, θ.Bounded K → P.Stein ρ θ →
      P.ApproxEquations ρ θ η → |P.rowMean P.testClass (P.rowTest θ) - P.center ρ| ≤ ε/2 := by
  classical
  by_contra! he
  let δ (n : ℕ) : ℝ := 1/((n:ℝ)+1)
  have hδ (n : ℕ) : 0 < δ n := by unfold δ; positivity
  choose ρ hρ θ hθ hs hg hb using fun n => he (δ n) (hδ n)
  let X := (C → ℝ) × P.ParameterCoordinates
  let S0 : Set (C → ℝ) := {ρ | RatioBox R ρ}
  let S1 : Set P.ParameterCoordinates := {x | (P.readParams x).Bounded K}
  let S : Set X := S0 ×ˢ S1
  let x (n : ℕ) : X := (ρ n,(θ n).a,(θ n).gamma,(θ n).mu)
  have hx (n : ℕ) : x n ∈ S := ⟨hρ n,hθ n⟩
  have hSc : IsCompact S := ratioBox_compact R |>.prod (by
    change IsCompact {x : P.ParameterCoordinates | (P.readParams x).Bounded K}
    rw [P.parameterBox_eq_ball K hK.le]
    exact isCompact_closedBall _ _)
  obtain ⟨y,hy,φ,hφ,ht⟩ := hSc.tendsto_subseq hx
  let θ' := P.readParams y.2
  have hyρ : RatioBox R y.1 := hy.1
  have hS1 : ∀ x ∈ S, x.2 ∈ S1 := fun _ h => h.2
  have ht' : Tendsto (x ∘ φ) atTop (𝓝[S] y) :=
    tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _ ht
      (Eventually.of_forall fun n => hx (φ n))
  have hδ' : Tendsto (δ ∘ φ) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat.comp hφ.tendsto_atTop
  have hρpos (z : X) (hz : z ∈ S) (c : C) : 0 < z.1 c :=
    zero_lt_one.trans_le ((show RatioBox R z.1 from hz.1).1 c).1
  have hscale (t : Fin P.T) : ContinuousOn (fun z : X => P.spec.hatScale z.1 t) S :=
    ((continuous_apply _).comp continuous_fst).continuousOn.div
      (((continuous_apply _).comp continuous_fst).continuousOn) (fun z hz => (hρpos z hz _).ne')
  have hgamma (t j : Fin P.T) : Continuous (fun z : X => (P.readParams z.2).gamma t j) :=
    (continuous_apply j).comp ((continuous_apply t).comp (continuous_fst.comp (continuous_snd.comp continuous_snd)))
  have ha (t j : Fin P.T) : Continuous (fun z : X => (P.readParams z.2).a t j) :=
    (continuous_apply j).comp ((continuous_apply t).comp (continuous_fst.comp continuous_snd))
  have hmu (j : Fin P.T) : Continuous (fun z : X => (P.readParams z.2).mu j) :=
    (continuous_apply j).comp (continuous_snd.comp (continuous_snd.comp continuous_snd))
  have havg {r : ℕ} {F : P.Params → (Fin P.T → ℝ) → ℝ} (H : P.ObservableControl K r F) :
      ContinuousOn (fun z : X => ∫ g, F (P.readParams z.2) g ∂Programs.stdPi P.T) S :=
    (P.observable_continuous_box H).comp continuous_snd.continuousOn hS1
  have hstein : P.Stein y.1 θ' := by
    intro t j hj
    obtain ⟨H⟩ := P.hObservable p q hp K hK t
    let J := (P.coordObservable K j).mul P H
    let L (z : X) := P.spec.hatScale z.1 t * ∫ g, g j * P.rowH (P.readParams z.2) g t ∂Programs.stdPi P.T
    let R' (z : X) := ∑ r ∈ P.opposite t, (if j ≤ r then (P.readParams z.2).a r j else 0) *
      (P.readParams z.2).gamma t r
    have hL : ContinuousOn L S := (hscale t).mul (havg J)
    have hA (r : Fin P.T) : Continuous (fun z : X => if j ≤ r then (P.readParams z.2).a r j else 0) :=
      continuous_if_const _ (fun _ => ha r j) (fun _ => continuous_const)
    have hR' : ContinuousOn R' S := continuousOn_finsetSum _ fun r _ =>
      ((hA r).mul (hgamma t r)).continuousOn
    have hEq : L ∘ x ∘ φ = R' ∘ x ∘ φ := funext fun n => hs (φ n) t j hj
    have hl := (hL y hy).tendsto.comp ht'
    have hr := (hR' y hy).tendsto.comp ht'
    change Tendsto (R' ∘ x ∘ φ) atTop (𝓝 (R' y)) at hr
    rw [← hEq] at hr
    exact tendsto_nhds_unique hl hr
  have hgram (t r s : Fin P.T) (hr : r ∈ insert t (P.same t)) (hs' : s ∈ insert t (P.same t)) :
      |(∑ i ∈ insert t (P.same t), (if i ≤ r then θ'.a r i else 0)*
        (if i ≤ s then θ'.a s i else 0)) -
        P.spec.hatScale y.1 t * P.rowMean (P.spec.inputClass t)
          (fun z => P.rowH θ' z r*P.rowH θ' z s)| ≤ 0 := by
    obtain ⟨Hr⟩ := P.hObservable p q hp K hK r
    obtain ⟨Hs⟩ := P.hObservable p q hp K hK s
    let H := (Hr.mul P Hs).masked P (P.spec.inputClass t)
    have hc (a b : Fin P.T) :
        Continuous fun z : X => if a ≤ b then (P.readParams z.2).a b a else 0 := by
      by_cases hh : a ≤ b
      · simpa only [if_pos hh] using ha b a
      · simp only [if_neg hh]
        exact continuous_const
    have hG := ((continuousOn_finsetSum (s := insert t (P.same t)) fun i _ =>
      ((hc i r).mul (hc i s)).continuousOn).sub ((hscale t).mul (havg H))).abs
    exact le_of_tendsto_of_tendsto ((hG y hy).tendsto.comp ht') hδ'
      (Eventually.of_forall fun n => (hg (φ n)).1 t r hr s hs')
  have hmoment (j : Fin P.T) (hj : P.keptMoment j) :
      |θ'.mu j-P.rowMean (P.spec.momentClass j) (fun z => P.rowMoment θ' z j)| ≤ 0 := by
    obtain ⟨H⟩ := P.momentObservable p q hp K hK j hj
    have hM := ((hmu j).continuousOn.sub (havg (H.masked P (P.spec.momentClass j)))).abs
    exact le_of_tendsto_of_tendsto ((hM y hy).tendsto.comp ht') hδ'
      (Eventually.of_forall fun n => (hg (φ n)).2 j hj)
  obtain ⟨L,hL⟩ := hp.regularity
  obtain ⟨L',_,htest⟩ := hp.test_regularity
  have hcenter : ContinuousOn (fun z : X => P.center z.1) S := by
    intro z hz
    exact ((hL.classRowLimit_continuousAt htest P.testClass (hρpos z hz)).comp
      continuous_fst.continuousAt).continuousWithinAt
  obtain ⟨H⟩ := P.testObservable p q hp K hK
  have hlast := ((havg (H.masked P P.testClass)).sub hcenter).abs
  have hle : ε/2 ≤ |P.rowMean P.testClass (P.rowTest θ')-P.center y.1| :=
    ge_of_tendsto ((hlast y hy).tendsto.comp ht') (Eventually.of_forall fun n => (hb (φ n)).le)
  have hExact := (P.exact_stage p q hp y.1 (hρpos y hy) θ' hstein ⟨fun t r hr s hs => hgram t r s hr hs,hmoment⟩).2.2.2
  rw [hExact,sub_self,abs_zero] at hle
  linarith

end TensorEngine.VardimReal.BetaStar.Program
