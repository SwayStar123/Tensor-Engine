import TensorEngine.Proofs.ParamControlled.ExtStageRegularity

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

private lemma commonFiniteRadius {P : ℕ → ℝ → Prop} {K : ℕ}
    (hp : ∀ a ≤ K, ∃ δ > 0, P a δ)
    (hmono : ∀ a {r s : ℝ}, r ≤ s → P a s → P a r) :
    ∃ r > 0, ∀ a ≤ K, P a r := by
  induction K with
  | zero =>
    obtain ⟨r, hr, h⟩ := hp 0 le_rfl
    exact ⟨r, hr, fun a ha => (Nat.eq_zero_of_le_zero ha).symm ▸ h⟩
  | succ k ih =>
    obtain ⟨r, hr, h⟩ := ih (fun a ha => hp a (ha.trans (Nat.le_succ k)))
    obtain ⟨s, hs, hlast⟩ := hp (k+1) le_rfl
    refine ⟨min r s, lt_min hr hs, fun a ha => ?_⟩
    rcases ha.lt_or_eq with hlt | rfl
    · exact hmono a (min_le_left _ _) (h a (Nat.le_of_lt_succ hlt))
    · exact hmono _ (min_le_right _ _) hlast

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

/-- Moment clamping does not change a limiting pivot. -/
lemma clamp_starPivot {r : ℝ} (hr : 0 < r) {a : ℕ} (ha : a ≤ e.K) :
    (e.clampedMoments r).limit.pivotStar a = e.limit.pivotStar a :=
  pivotStar_clamp e.limit hr ha

/-- Up to the first escape the clamped and original prefixes agree, including every pivot
read from a common prefix. The common radius is centered at the *limit* parameter slice. -/
lemma clamp_prefix_agree {r : ℝ} (hr : 0 < r) (θ : Fin l → ℝ)
    {j n : ℕ} (W : Idx M n → ℝ)
    (hgood : ∀ b < j, |((e.clampedMoments r).atParam θ).moment j b n W - e.limit.mstar b| < r) :
    ((e.clampedMoments r).atParam θ).rows j n W = (e.atParam θ).rows j n W ∧
      (∀ b ≤ j, ((e.clampedMoments r).atParam θ).moment j b n W = (e.atParam θ).moment j b n W) ∧
      ∀ a ≤ j, ((e.clampedMoments r).atParam θ).pivot n a W = (e.atParam θ).pivot n a W := by
  let p := e.atParam θ
  let c := e.limit.mstar
  have h := exec_rows_clampAt p c hr hgood
  exact ⟨h.1, h.2, fun a ha => exec_pivot_clampAt p c hr ha hgood h.1 h.2⟩

end TensorEngine.Programs.GenX.ParamControlled
