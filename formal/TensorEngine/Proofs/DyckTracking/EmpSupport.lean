/- Null sets of one population row are avoided at every active row of a
   prefix stopped on the rank and leverage diagnostics. -/
import TensorEngine.Proofs.DyckTracking.EmpRelations
import TensorEngine.Proofs.DyckTracking.Support
import TensorEngine.Proofs.DyckTracking.Skip

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX AllRoots

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ}
  {U : Usage C M 0} {R : WithTop ℝ} {x : Sample U K R k} {i : Region U K R}
  {f : Row (k+1) → ℝ}

local notation "outC" => U.skeleton.outputClass k
local notation "γ" => gaussianReal 0 1

lemma Basis.conditional_null (hb : Basis x) (hlev : ∀ j, restrictP x j j ≤ 1/2)
    (hs : 0 < sigma x) (hr : Reads U outC f) (j : Fin (width x.i outC))
    (hz : nullProbe f (focus x j) = 0) :
    ∀ᵐ z ∂stdPi (Width x.i.val), f (rows (push x z) (Fin.castLE (le_outerWidth _ outC) j)) = 0 := by
  have he := (innovation_law (restrictP_symm x) hb.idem hlev).2 j
  have hl : 0 < sd x j := mul_pos hs (sqrt_pos.mpr (by linarith [hlev j]))
  have hz' := gaussianReal_absolutelyContinuous' 0 one_ne_zero
    (((ENNReal.toReal_eq_zero_iff _).mp hz).resolve_right (measure_ne_top _ _))
  have h0 : ∀ᵐ y ∂γ, f (argument x j y) = 0 :=
    ae_iff.mpr (gaussian_affine_preimage_null hl.ne' hz')
  rw [← he] at h0
  have h1 := ae_of_ae_map (measurable_coord j).aemeasurable h0
  have h2 := ae_of_ae_map (measurable_innovation _).aemeasurable h1
  rw [← stdPi_map_castLE _ _ (le_outerWidth x.i.val.val outC)] at h2
  filter_upwards [ae_of_ae_map (measurable_pi_iff.mpr fun _ => measurable_pi_apply _).aemeasurable h2] with z h
  refine Eq.trans ?_ h
  change _ = f (argument x j ((projStd (restrictP x) *ᵥ trim (le_outerWidth _ _) z) j))
  erw [hb.active z j]
  unfold argument focus sd
  rw [(center_reads x).mask, projStd_row_scale ((hlev j).trans_lt (by norm_num)), mul_assoc]
  apply hr
  intro l
  cases l using Fin.lastCases with
  | last => simp [append]
  | cast r =>
    intro hrc
    change U.skeleton.outputClass r = outC at hrc
    simp [append, VarDim.Program.mask, hrc]

variable (h : FreeReusable U K) (hk : k < K)
include h hk

private lemma pop_sections (hz : f =ᵐ[lawAt U i.val (k+1)] 0) :
    ∀ᵐ u ∂lawAt U i.val k, ∀ᵐ z ∂γ,
      f (append u (meanAt U i.val k u + √(pivot U i.val k) * z)) = 0 := by
  have he : lawAt U i.val (k+1) =
      ((lawAt U i.val k).prod γ).map (extend (meanAt U i.val k) (√(pivot U i.val k))) := by
    rw [lawAt_eq_limLaw, limLaw, ← lawAt_eq_limLaw]
    rfl
  rw [he] at hz
  have hm : Measurable (extend (meanAt U i.val k) (√(pivot U i.val k))) :=
    measurable_population_step (p := moving U i.val) h.borel hk
  exact Measure.ae_ae_of_ae_prod (ae_of_ae_map hm.aemeasurable hz)

omit h hk [DecidableEq C] [Nonempty C] in
lemma init_ae {p : StageSeed i k → Prop} (ht : ∀ᵐ e ∂seedLaw i k, p e) :
    ∀ᵐ e ∂seedLaw i (k+1), p (initCol e) := by
  rw [ae_iff] at ht ⊢
  exact measure_mono_null (Set.Subset.refl _) (le_zero_iff.mp
    ((seedLaw_initCol_le i {e | ¬ p e}).trans ht.le))

private lemma push_null (hm : Measurable f) (j : Fin (Width i.val))
    (hs : ∀ᵐ e ∂seedLaw i k, let y : Sample U K R k := ⟨i,e⟩
      Ranked y → Rank y → ∀ᵐ z ∂stdPi (Width i.val), f (rows (push y z) j) = 0) :
    ∀ᵐ e ∂seedLaw i (k+1), Ranked (⟨i,e⟩ : Sample U K R (k+1)) →
      f (rows (⟨i,e⟩ : Sample U K R (k+1)) j) = 0 := by
  let D := {e : StageSeed i (k+1) | f (rows (⟨i,e⟩ : Sample U K R (k+1)) j) ≠ 0}
  let G := {e : StageSeed i k | ∀ᵐ z ∂stdPi (Width i.val), f (rows (push ⟨i,e⟩ z) j) = 0}
  have hd : MeasurableSet D := (hm.comp ((measurable_pi_apply j).comp
    (measurable_window_resampled (v := .input) (k := k+1) h.borel hk i.val))) (MeasurableSet.singleton 0).compl
  have h0 := stopped i hd G (b := 0) (fun e he => (ae_iff.mp he).le)
  have hg : ∀ᵐ e ∂seedLaw i (k+1), e ∉ D ∩ initCol ⁻¹' G := by
    rw [ae_iff]
    simp only [not_not]
    exact le_zero_iff.mp h0
  filter_upwards [init_ae hs, hg] with e hprev hgood
  rintro ⟨hp, hr⟩
  exact by_contra fun hn => hgood ⟨hn, hprev hp hr⟩

lemma Support.succ (hs : Support i k) : Support i (k+1) := by
  intro c f hm hr hz
  have hn := pop_sections h hk hz
  suffices hh : ∀ j : Fin (Width i.val), j.val < width i c →
      ∀ᵐ e ∂seedLaw i (k+1), Ranked (⟨i,e⟩ : Sample U K R (k+1)) →
        f (rows (⟨i,e⟩ : Sample U K R (k+1)) j) = 0 by
    have h' : ∀ j : Fin (Width i.val), ∀ᵐ e ∂seedLaw i (k+1), Ranked (⟨i,e⟩ : Sample U K R (k+1)) →
        j.val < width i c → f (rows (⟨i,e⟩ : Sample U K R (k+1)) j) = 0 := by
      intro j
      by_cases hj : j.val < width i c
      · exact (hh j hj).mono fun _ he hr _ => he hr
      exact ae_of_all _ fun _ _ hle => False.elim (hj hle)
    exact (ae_all_iff.mpr h').mono fun e he hr j => he j hr
  intro j hj
  refine push_null h hk hm j ?_
  by_cases hne : c = outC
  swap
  · have hdrop : drop f =ᵐ[lawAt U i.val k] 0 := by
      filter_upwards [hn] with u hu
      obtain ⟨z, he⟩ := hu.exists
      exact (reads_append_eq hne hr u _).symm.trans he
    filter_upwards [hs c _ (drop_meas hm) hr.drop hdrop] with e he
    intro y hp _
    refine ae_of_all _ fun z => ?_
    erw [rows_next y z j, reads_append_eq hne hr]
    exact he hp j hj
  subst c
  rcases (pivot_nn U i.val k).eq_or_lt with hzero | hlive
  · let G (u : Row k) := f (append u (relation U i.val k u))
    have hrel : Measurable (relation U i.val k) := Finset.measurable_sum (prev U i.val k) fun r _ =>
      (measurable_eg k r).const_mul (U.skeleton.coef (moving U i.val) k r)
    have hg : Measurable G := hm.comp ((measurable_snoc _).comp (measurable_id.prodMk hrel))
    have hr' : Reads U outC G := by
      intro u v huv
      have he : relation U i.val k u = relation U i.val k v := by
        refine sum_congr rfl fun r hmem => ?_
        obtain ⟨hlt, hs⟩ := mem_keep_lt hmem
        rw [GenX.eg_fin _ hlt, GenX.eg_fin _ hlt, huv _ (outputClass_eq_of_same (P := U.skeleton) hs)]
      unfold G
      rw [he]
      apply hr
      intro l
      cases l using Fin.lastCases with
      | last => simp [append]
      | cast t => exact fun ht => by simpa [append] using huv t ht
    have hz' : G =ᵐ[lawAt U i.val k] 0 := by
      filter_upwards [hn] with u hu
      obtain ⟨z, he⟩ := hu.exists
      have hd : meanAt U i.val k u = relation U i.val k u :=
        meanStar_of_qStar_eq_zero (θ := (moving U i.val).γ)
          (population_resStar_integrable h.borel (h.growth i.val) hk) hzero.symm u
      rw [hd, ← hzero, sqrt_zero, zero_mul, add_zero] at he
      exact he
    filter_upwards [hs outC G hg hr' hz', hs.basis h hk] with e he hh
    intro y hp hRank
    obtain ⟨hb, hd⟩ := hh hp hRank
    obtain ⟨hσ, hc⟩ := hb.discard (hd hzero.symm)
    refine ae_of_all _ fun z => ?_
    have hrow := hb.active z ⟨j,hj⟩
    dsimp only at hrow
    rw [hc, hσ, zero_mul, add_zero] at hrow
    exact (congrArg f hrow).trans (he hp j hj)
  · have hprob : nullProbe f =ᵐ[lawAt U i.val k] 0 := by
      filter_upwards [hn] with u hu
      have he := volume_null (u := u) (a := meanAt U i.val k u) hm (sqrt_pos.mpr hlive) hu
      unfold nullProbe
      rw [gaussianReal_absolutelyContinuous 0 one_ne_zero he]
      rfl
    filter_upwards [hs _ _ (nullProbe_meas hm) (nullProbe_reads hr) hprob, hs.basis h hk] with e he hh
    intro y hp hRank
    obtain ⟨hlev, hσ⟩ := hRank.live hlive
    exact (hh hp hRank).1.conditional_null hσ hlev hr ⟨j,hj⟩
      (((nullProbe_reads hr).mask _).trans (he hp j hj))

omit hk in
/-- On prefixes with nonsingular sampled retained blocks and nondegenerate
live marginals, every single-class population null relation holds at all
sampled rows of that class, almost surely. -/
theorem ranked_support (i : Region U K R) (hK : k ≤ K) : Support i k := by
  induction k with
  | zero =>
    intro c f hm _ hz
    have he : f Fin.elim0 = 0 := (ae_dirac_iff (measurableSet_eq_fun hm measurable_const)).mp hz
    exact ae_of_all _ fun _ _ _ _ => (congrArg f (Subsingleton.elim _ _)).trans he
  | succ k ih => exact (ih (Nat.le_of_succ_le hK)).succ h hK

end TensorEngine.DyckTracking.Empirical
