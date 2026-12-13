/- Localize moment and covariate arguments without changing nearby stage evaluations. -/
import TensorEngine.Proofs.Programs.Resampling.ClampLimit
import TensorEngine.Proofs.Programs.Resampling.StageRegularity

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- A local program with its moment arguments clamped at their original starred values. -/
def ExtSpec.clampedMoments (r : ℝ) : ExtSpec M l :=
  { e with
    φ := fun a x u => e.φ a (clampBox (fun b => e.limit.mstar b) r x.1, x.2) u
    ψ := fun a x u => e.ψ a (clampBox (fun b => e.limit.mstar b) r x.1, x.2) u }

private def localGrowthAt {a : ℕ}
    (f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ)
    (m₀ : Fin a → ℝ) (θ₀ : Fin l → ℝ) (r : ℝ) : Prop :=
  ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m θ u, ‖m-m₀‖ ≤ r → ‖θ-θ₀‖ ≤ r → |f (m,θ) u| ≤ C * (1+‖u‖)^q

private lemma has_localGrowthAt {a : ℕ}
    {f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {θ₀ : Fin l → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ}
    (h : LocalRegAt f (m₀,θ₀) z) : ∃ r > 0, localGrowthAt f m₀ θ₀ r := by
  obtain ⟨r,hr,C,q,hC,hb⟩ := h.growth
  exact ⟨r,hr,C,q,hC,fun m θ u hm hθ => hb (m,θ) u (max_le hm hθ)⟩

private lemma localGrowthAt_mono {a : ℕ}
    {f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {θ₀ : Fin l → ℝ} {r s : ℝ}
    (hrs : r ≤ s) (h : localGrowthAt f m₀ θ₀ s) : localGrowthAt f m₀ θ₀ r := by
  obtain ⟨C,q,hC,hb⟩ := h
  exact ⟨C,q,hC,fun m θ u hm hθ => hb m θ u (hm.trans hrs) (hθ.trans hrs)⟩

private lemma clampLocalRegAt {a : ℕ}
    {f : ((Fin a → ℝ) × (Fin l → ℝ)) → (Fin a → ℝ) → ℝ}
    {m₀ : Fin a → ℝ} {θ₀ : Fin l → ℝ} {z : (Fin a → ℝ) → Fin a → ℝ} {r : ℝ} (hr : 0 < r)
    (h : LocalRegAt f (m₀,θ₀) z) (hg : localGrowthAt f m₀ θ₀ r) :
    LocalRegAt (fun p u => f (clampBox m₀ r p.1,p.2) u) (m₀,θ₀) z := by
  let F := fun x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ) =>
    ((clampBox m₀ r x.1.1, x.1.2), x.2)
  have hF : Continuous F := (((continuous_clampBox m₀ r).comp
    (continuous_fst.comp continuous_fst)).prodMk
    (continuous_snd.comp continuous_fst)).prodMk continuous_snd
  have heq (ξ : Fin a → ℝ) : F ((m₀,θ₀),z ξ) = ((m₀,θ₀), z ξ) := by
    simp [F, clampBox_eq (m₀ := m₀) (m := m₀) (by simpa using hr.le)]
  refine ⟨h.measurable.comp hF.measurable, ?_, ?_⟩
  · filter_upwards [h.continuous] with ξ hξ
    exact hξ.comp_of_eq hF.continuousAt (heq ξ)
  · obtain ⟨C,q,hC,hb⟩ := hg
    exact ⟨r,hr,C,q,hC, fun m u hm =>
      hb _ _ u (clampBox_dist_le m₀ _ hr.le) ((norm_snd_le (m-(m₀,θ₀))).trans hm)⟩

/-- Choose common local radii and make the executed maps globally bounded in the moment variable. -/
lemma ext_global_near_of_clamp (he : ExtLocal e) :
    ∃ r > 0, ExtLocal (e.clampedMoments r) ∧ GlobalNear (e.clampedMoments r) r := by
  let G (a : ℕ) (r : ℝ) : Prop :=
    (a < e.K → localGrowthAt (e.φ a) (fun b => e.limit.mstar b) e.center r) ∧
    localGrowthAt (e.ψ a) (fun b => e.limit.mstar b) e.center r
  have hex (a : ℕ) (ha : a ≤ e.K) : ∃ r > 0, G a r := by
    obtain ⟨s,hs,hψ⟩ := has_localGrowthAt (he.moments a ha)
    by_cases hlt : a < e.K
    · obtain ⟨r,hr,hφ⟩ := has_localGrowthAt (he.inputs a hlt)
      exact ⟨min r s, lt_min hr hs, fun _ => localGrowthAt_mono (min_le_left _ _) hφ,
        localGrowthAt_mono (min_le_right _ _) hψ⟩
    · exact ⟨s,hs, fun h => (hlt h).elim, hψ⟩
  obtain ⟨r,hr,hg⟩ := commonFiniteRadius hex
    (fun a r s hle h => ⟨fun ha => localGrowthAt_mono hle (h.1 ha),
      localGrowthAt_mono hle h.2⟩)
  have hstar := thetaStarG_clamp e.limit hr
  have hm (a : ℕ) (ha : a ≤ e.K) :
      (fun b : Fin a => (e.clampedMoments r).limit.mstar b) = fun b : Fin a => e.limit.mstar b :=
    funext fun b => hstar.2 b (b.isLt.le.trans ha)
  have hz (a : ℕ) (ha : a ≤ e.K) : (e.clampedMoments r).limit.row a = e.limit.row a := (hstar.1 a ha).2
  refine ⟨r, hr, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  · intro a
    exact (he.measPhi a).comp
      ((((continuous_clampBox _ _).measurable.comp (measurable_fst.comp measurable_fst)).prodMk
        (measurable_snd.comp measurable_fst)).prodMk measurable_snd)
  · intro a
    exact (he.measPsi a).comp
      ((((continuous_clampBox _ _).measurable.comp (measurable_fst.comp measurable_fst)).prodMk
        (measurable_snd.comp measurable_fst)).prodMk measurable_snd)
  · intro a ha
    change LocalRegAt _ ((fun b : Fin a => (e.clampedMoments r).limit.mstar b), e.center) ((e.clampedMoments r).limit.row a)
    rw [hm a ha.le, hz a ha.le]
    exact clampLocalRegAt hr (he.inputs a ha) ((hg a ha.le).1 ha)
  · intro a ha
    change LocalRegAt _ ((fun b : Fin a => (e.clampedMoments r).limit.mstar b), e.center) ((e.clampedMoments r).limit.row a)
    rw [hm a ha, hz a ha]
    exact clampLocalRegAt hr (he.moments a ha) (hg a ha).2
  · intro a ha
    obtain ⟨C,q,hC,h⟩ := (hg a ha.le).1 ha
    refine ⟨C,q,hC,fun m θ u hθ => ?_⟩
    exact (h _ _ u (clampBox_dist_le _ _ hr.le) hθ).trans (by gcongr; exact norm_snd_le (m,u))
  · intro a ha
    obtain ⟨C,q,hC,h⟩ := (hg a ha).2
    refine ⟨C,q,hC,fun m θ u hθ => ?_⟩
    exact (h _ _ u (clampBox_dist_le _ _ hr.le) hθ).trans (by gcongr; exact norm_snd_le (m,u))

/-- A nearby array stores moments in the unclipped box at every earlier instruction. -/
lemma stored_clamp {r : ℝ} {k a : ℕ} (ha : a ≤ k) {T : ParG k} (h : ‖T - e.limit.star k‖ ≤ r) :
    clampBox (fun b : Fin a => e.limit.mstar b) r (fun b => pg T 4 b b) =
      fun b : Fin a => pg T 4 b b := by
  apply clampBox_eq
  refine (pi_norm_le_iff_of_nonneg ((norm_nonneg _).trans h)).2 fun b => ?_
  simp only [Pi.sub_apply, Real.norm_eq_abs]
  rw [show e.limit.mstar b = pg (e.limit.star k) 4 b b from
    (momStar_eq e.mat e.tr e.σ e.limit.φ e.limit.ψ (b.isLt.trans_le ha)).symm]
  exact (pg_lipM _ _ _ _ _).trans h

/-- Only use clipped maps outside the parameter neighborhood. -/
def localized (r : ℝ) {k : ℕ} (v : ParG k × (Fin l → ℝ)) : Spec M :=
  if ‖v - (e.limit.star k, e.center)‖ ≤ r then e.atParam v.2
  else (e.clampedMoments r).atParam (clampBox e.center r v.2)

lemma localized_agree {r : ℝ} {k : ℕ} (v : ParG k × (Fin l → ℝ)) :
    let q := (e.clampedMoments r).atParam (clampBox e.center r v.2)
    AgreeAt (localized e r v).φ q.φ v.1 k ∧ AgreeAt (localized e r v).ψ q.ψ v.1 k := by
  dsimp only [localized]
  split_ifs with h
  · have hθ := clampBox_eq ((norm_snd_le (v - (e.limit.star k, e.center))).trans h)
    have hm := (norm_fst_le (v - (e.limit.star k, e.center))).trans h
    rw [hθ]
    exact ⟨fun a ha u => congrArg (fun m => e.φ a (m,v.2) u) (stored_clamp e ha hm).symm,
      fun a ha u => congrArg (fun m => e.ψ a (m,v.2) u) (stored_clamp e ha hm).symm⟩
  · exact ⟨fun _ _ _ => rfl, fun _ _ _ => rfl⟩

lemma localized_eq {r : ℝ} {k : ℕ} {v : ParG k × (Fin l → ℝ)}
    (h : ‖v - (e.limit.star k, e.center)‖ ≤ r) : localized e r v = e.atParam v.2 :=
  ite_eq_left h

lemma localized_center {r : ℝ} (hr : 0 < r) (k : ℕ) :
    localized e r (e.limit.star k, e.center) = e.limit :=
  localized_eq e (by simpa using hr.le)

open NonSmooth

/-- A common localization regularizes every prefix and agrees with the program near its center. -/
lemma localized_regular (he : ExtLocal e) :
    ∃ r > 0, ∀ k ≤ e.K, ExtStageLocReg e k (localized e r) := by
  obtain ⟨r, hr, hq, hg⟩ := ext_global_near_of_clamp e he
  refine ⟨r, hr, fun k hk => ?_⟩
  let q := e.clampedMoments r
  let F (v : ParG k × (Fin l → ℝ)) := q.atParam (clampBox e.center r v.2)
  have reg : ExtStageLocReg q k F := extStageLocReg_of_local q hq hr hg hk
  have eq : q.limit.star k = e.limit.star k := ((thetaStarG_clamp e.limit hr).1 k hk).1
  have hz (v : ParG k × (Fin l → ℝ)) :
      zG e.mat e.tr e.σ (localized e r v).φ k v.1 = zG e.mat e.tr e.σ (F v).φ k v.1 :=
    zG_congr_phi e.mat e.tr e.σ v.1 fun a ha => (localized_agree e v).1 a ha.le
  constructor
  · intro i j
    have h := reg.state i j
    rw [eq] at h
    refine LocReg.congr ?_ h
    intro v ξ
    exact congrArg (fun S => S ξ i j)
      (stG_congr_phi e.mat e.tr e.σ (φ := (F v).φ) (φ' := (localized e r v).φ)
        k v.1 fun a ha u => ((localized_agree e v).1 a ha.le u).symm)
  · intro a ha haK
    have h := reg.input a ha haK
    rw [eq] at h
    refine LocReg.congr ?_ h
    intro v ξ
    dsimp only
    rw [hz, inpM_congr_phi e.σ v.1 (localized_agree (r := r) e v).1]
    rfl
  · have h := reg.moment
    rw [eq] at h
    refine LocReg.congr ?_ h
    intro v ξ
    dsimp only
    rw [hz, (localized_agree (r := r) e v).2 k le_rfl]
    rfl

end TensorEngine.Programs.GenX.ParamControlled
