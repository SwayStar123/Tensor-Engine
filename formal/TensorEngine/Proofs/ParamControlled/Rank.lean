-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.RankPreimages
import TensorEngine.Proofs.ParamControlled.Clamp

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

lemma global_to_local (hA : p.Global) : ClassALoc p := by
  have hpt (a : ℕ) : limPtA p.mat p.tr p.σ p.φ p.ψ p.K a =
      fun ξ => Fin.append (fun b : Fin a => p.mstar b) (p.row a ξ) := by
    funext ξ
    unfold limPtA
    have heq : (fun b : Fin a => pg (p.star a) 4 b b) = fun b : Fin a => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ b.isLt
    rw [heq] <;> rfl
  have hlocal {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : Measurable (stacked f)) (h : RegAt (stacked f) (limPtA p.mat p.tr p.σ p.φ p.ψ p.K a)) :
      LocalRegAt f (fun b => p.mstar b) (p.row a) := by
    rw [hpt] at h
    obtain ⟨⟨C, r, hC, hg⟩, hcts⟩ := h
    let c (b : Fin a) := p.mstar b
    let B : ℝ := 2 + ‖c‖
    refine ⟨measurable_of_stacked_joint hf, ?_, 1, one_pos, C * B^r, r, by positivity, ?_⟩
    · have heq : Function.uncurry f =
          stacked f ∘ (fun x : (Fin a → ℝ) × (Fin a → ℝ) => Fin.append x.1 x.2) :=
        funext fun x => (stacked_append f x.1 x.2).symm
      rw [heq]
      filter_upwards [hcts] with ξ hξ
      exact hξ.comp (x := (c, p.row a ξ)) (Fin.continuous_append a a).continuousAt
    · intro m u hm
      change ‖m - c‖ ≤ 1 at hm
      have hn : ‖m‖ ≤ 1 + ‖c‖ := by
        simpa only [sub_add_cancel] using
          (norm_add_le (m - c) c).trans (add_le_add hm le_rfl)
      have hbound : 1 + ‖Fin.append m u‖ ≤ B * (1 + ‖u‖) := by
        dsimp [B]
        nlinarith [norm_append_le m u, norm_nonneg c, norm_nonneg u]
      calc
        |f m u| = |stacked f (Fin.append m u)| := by rw [stacked_append]
        _ ≤ C * (1 + ‖Fin.append m u‖)^r := hg _
        _ ≤ C * (B * (1 + ‖u‖))^r :=
          mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbound r) hC
        _ = C * B^r * (1 + ‖u‖)^r := by rw [mul_pow, mul_assoc]
  exact ⟨fun a _ => hA.1 a, fun b _ => hA.2.1 b,
    fun a ha => hlocal (hA.1 a) (hA.2.2.1 a ha),
    fun b hb => hlocal (hA.2.1 b) (hA.2.2.2 b hb)⟩

lemma degMomentFree_clamped (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K)
    {δ : ℝ} (hδ : 0 < δ) :
    DegMomentFree (p.clamped δ).mat (p.clamped δ).tr (p.clamped δ).σ
      (p.clamped δ).φ (p.clamped δ).ψ (p.clamped δ).K := by
  intro u hu hz
  obtain ⟨hU, hS⟩ := hMF u hu ((pivotStar_clamp p hδ hu.le).symm.trans hz)
  exact ⟨fun m m' v => hU _ _ v, fun a ha hc m m' v => hS a ha hc _ _ v⟩

lemma exact_transfer_from_clamp (hI : RateIdeal I 2) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global)
    (he : ∀ u < p.K, (p.clamped δ).pivotStar u = 0 → ∃ β, ExactInI (p.clamped δ) I u β) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  let q := p.clamped δ
  intro u hu hz
  obtain ⟨β, hβ⟩ := he u hu ((pivotStar_clamp p hδ hu.le).trans hz)
  have hp : q.pivots I u := by
    intro a j haj hj ha hmat
    by_cases h0 : q.pivotStar a = 0
    · obtain ⟨b, hb⟩ := he a (ha.trans hu) h0
      exact Or.inr (exactInI_implies_pivot q hI hb)
    · exact Or.inl h0
  have hs := (global_stage_rate hI).1 q hA u hu.le hp
  have hEsc := escapeI_of_moments p hI hδ (q := q) (k := u) (u := u) fun b hb =>
    (hs.1 b hb.le).congr_lim ((thetaStarG_clamp p hδ).2 b (hb.trans hu).le)
  refine ⟨β, hI.mono (fun n => (measure_mono fun W hw => ?_).trans (measure_union_le _ _))
    (hI.add hEsc hβ)⟩
  by_cases hE : W ∈ escape p q u u δ n
  · exact Or.inl hE
  · apply Or.inr
    intro hrel
    have hr := exec_rows_clamp p hδ hE
    have hx (a : ℕ) (ha : a ≤ u) (i : Fin n) : q.input u a n W i = p.input u a n W i :=
      congrFun (exec_xin_clamp p hδ hE hr.1 hr.2 ha) i
    apply hw
    intro i
    rw [← hx u le_rfl i, hrel i]
    exact Finset.sum_congr rfl fun s hs =>
      congrArg (β s * ·) (hx s (ProgramsAS.earlier_cls p.mat p.tr s hs).1 i)

lemma exactInI_global (hI : RateIdeal I 2) (hA : p.Global)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  classical
  intro u
  induction u using Nat.strong_induction_on with
  | h u ih =>
    intro hu hz
    have hprev : ∀ a, a < u → p.pivotStar a = 0 → ∃ β, ExactInI p I a β :=
      fun a ha hp => ih a ha (ha.trans hu) hp
    let β : ℕ → ℕ → ℝ := fun a =>
      if h : a < u ∧ p.pivotStar a = 0 then (hprev a h.1 h.2).choose else 0
    have hb : ∀ a < u, p.pivotStar a = 0 → ExactInI p I a (β a) := by
      intro a ha hp
      simpa only [β, dif_pos (And.intro ha hp)] using (hprev a ha hp).choose_spec
    have hpiv : p.pivots I u := by
      intro a j haj hj ha hm
      by_cases hp : p.pivotStar a = 0
      · exact Or.inr (exactInI_implies_pivot p hI (hb a ha hp))
      · exact Or.inl hp
    have hL : EarlierLimitRelations p u β :=
      fun a ha hp => limit_grel_A p hI hA (ha.trans hu)
        (fun v j hv hj hv' hm => hpiv v j hv hj (hv'.trans_le (Nat.succ_le_of_lt ha)) hm)
        (hb a ha hp)
    obtain ⟨c, hc⟩ := limit_span_A p (global_to_local p hA) hu hz
    exact ⟨c, exact_from_preimages p hI hA hu hMF hz c
      (gaussian_preimages_off_rate p hI hA hu hpiv β hb hL) hc⟩

lemma exactInI_A (hI : RateIdeal I 2) (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) :
    ∀ u < p.K, p.pivotStar u = 0 → ∃ β, ExactInI p I u β := by
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p hA
  have hg := classA_clamp p hA hδ hr
  exact exact_transfer_from_clamp p hI hδ hg
    (exactInI_global (p.clamped δ) hI hg (degMomentFree_clamped p hMF hδ))

/-- P447b Thm 3.1: moment-free degenerate inputs provide the inverse-square rank rate. -/
theorem rankStableI_invSq_of_degMomentFree_A (hA : ClassALoc p)
    (hMF : DegMomentFree p.mat p.tr p.σ p.φ p.ψ p.K) : p.rank InvSqRate := by
  intro u j hu hj _ hz
  obtain ⟨β, hb⟩ := exactInI_A p rateIdeal_invSqRate hA hMF u (hu.trans hj) hz
  exact exactInI_implies_pivot p rateIdeal_invSqRate hb

#print axioms rankStableI_invSq_of_degMomentFree_A

end TensorEngine.Programs.GenX.ParamControlled
