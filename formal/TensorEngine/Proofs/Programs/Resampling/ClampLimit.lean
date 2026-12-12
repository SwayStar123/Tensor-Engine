/- Clipping moment arguments preserves the limiting program. -/
import TensorEngine.Proofs.Programs.Resampling.ClampExecution
import TensorEngine.Proofs.Programs.Resampling.RowRegularity

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth
variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- A common radius for the finitely many input and moment growth bounds. -/
def CommonRadius (δ : ℝ) : Prop :=
  (∀ a < p.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ δ →
    |p.φ a m u| ≤ C * (1 + ‖u‖)^q) ∧
  ∀ a ≤ p.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ δ →
    |p.ψ a m u| ≤ C * (1 + ‖u‖)^q

lemma exists_commonRadius (h : ClassALoc p) : ∃ δ > 0, CommonRadius p δ := by
  let Growth (a : ℕ) (f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ) (r : ℝ) : Prop :=
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ r →
      |f m u| ≤ C * (1 + ‖u‖)^q
  have mono {a : ℕ} {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ} {r s : ℝ} (hrs : r ≤ s) :
      Growth a f s → Growth a f r := by
    rintro ⟨C, q, hC, hb⟩
    exact ⟨C, q, hC, fun m u hm => hb m u (hm.trans hrs)⟩
  let G (a : ℕ) (r : ℝ) : Prop := (a < p.K → Growth a (p.φ a) r) ∧ Growth a (p.ψ a) r
  have he (a : ℕ) (ha : a ≤ p.K) : ∃ r > 0, G a r := by
    obtain ⟨s, hs, hψ⟩ := (h.moment a ha).growth
    by_cases ht : a < p.K
    · obtain ⟨r, hr, hφ⟩ := (h.input a ht).growth
      exact ⟨min r s, lt_min hr hs, fun _ => mono (min_le_left _ _) hφ, mono (min_le_right _ _) hψ⟩
    · exact ⟨s, hs, fun hc => (ht hc).elim, hψ⟩
  obtain ⟨r, hr, hg⟩ := commonFiniteRadius he (fun _ _ _ hrs h => ⟨fun ha => mono hrs (h.1 ha), mono hrs h.2⟩)
  exact ⟨r, hr, fun a ha => (hg a ha.le).1 ha, fun a ha => (hg a ha).2⟩

private lemma clampBox_star_eq {k a : ℕ} (ha : a ≤ k) {δ : ℝ} (hδ : 0 < δ) :
    clampBox (fun b : Fin a => p.mstar b) δ (fun b : Fin a => pg (p.star k) 4 b b) =
      fun b : Fin a => pg (p.star k) 4 b b := by
  have heq : (fun b : Fin a => pg (p.star k) 4 b b) = fun b : Fin a => p.mstar b :=
    funext fun b => momStar_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ha)
  rw [heq]
  exact clampBox_eq (by simpa only [sub_self, norm_zero] using hδ.le)

lemma thetaStarG_clamp {δ : ℝ} (hδ : 0 < δ) :
    (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
    ∀ b ≤ p.K, (p.clamped δ).mstar b = p.mstar b := by
  let q := p.clamped δ
  have hφ (k a : ℕ) (ha : a ≤ k) (v : Fin a → ℝ) :
      q.φ a (fun b => pg (p.star k) 4 b b) v = p.φ a (fun b => pg (p.star k) 4 b b) v :=
    congrArg (fun m => p.φ a m v) (clampBox_star_eq p ha hδ)
  have hψ (k a : ℕ) (ha : a ≤ k) (v : Fin a → ℝ) :
      q.ψ a (fun b => pg (p.star k) 4 b b) v = p.ψ a (fun b => pg (p.star k) 4 b b) v :=
    congrArg (fun m => p.ψ a m v) (clampBox_star_eq p ha hδ)
  have hstar (k : ℕ) : q.star k = p.star k :=
    thetaStarG_congr_at p.mat p.tr p.σ p.K k fun a ha v =>
      ⟨(hφ a a le_rfl v).symm, (hψ a a le_rfl v).symm⟩
  have hrow (k : ℕ) : q.row k = p.row k := by
    change zG p.mat p.tr p.σ q.φ k (q.star k) = p.row k
    rw [hstar]
    exact zG_congr_phi p.mat p.tr p.σ _ fun a ha v => hφ k a ha.le v
  refine ⟨fun k _ => ⟨hstar k, hrow k⟩, fun b _ => ?_⟩
  change (∫ ξ, q.ψ b (fun j => pg (q.star b) 4 j j) (q.row b ξ) ∂(stdPi b)) =
    ∫ ξ, p.ψ b (fun j => pg (p.star b) 4 j j) (p.row b ξ) ∂(stdPi b)
  rw [hstar, hrow]
  exact integral_congr_ae (Eventually.of_forall fun ξ => hψ b b le_rfl _)

lemma gramStar_clamp {δ : ℝ} (hδ : 0 < δ) {u : ℕ} (hu : u ≤ p.K) :
    gramG p.mat p.tr p.σ (p.clamped δ).φ u ((p.clamped δ).star u) =
      gramG p.mat p.tr p.σ p.φ u (p.star u) := by
  rw [((thetaStarG_clamp p hδ).1 u hu).1]
  exact gramG_congr_phi p.mat p.tr p.σ (φ' := p.φ) _ fun a ha v =>
    congrArg (fun m => p.φ a m v) (clampBox_star_eq p ha hδ)

lemma pivotStar_clamp {δ : ℝ} (hδ : 0 < δ) {u : ℕ} (hu : u ≤ p.K) :
    (p.clamped δ).pivotStar u = p.pivotStar u := by
  change cholRec (cls p.mat p.tr) (gramG p.mat p.tr p.σ (p.clamped δ).φ u ((p.clamped δ).star u)) u u =
    p.pivotStar u
  rw [gramStar_clamp p hδ hu] <;> rfl

lemma classA_clamp (h : ClassALoc p) {δ : ℝ} (hδ : 0 < δ) (hr : CommonRadius p δ) :
    (p.clamped δ).Global := by
  let q := p.clamped δ
  have hstar := thetaStarG_clamp p hδ
  let pull {a : ℕ} (v : Fin (a+a) → ℝ) :=
    (clampBox (fun b : Fin a => p.mstar b) δ (fun b => v (Fin.castAdd a b)), fun c : Fin a => v (Fin.natAdd a c))
  have hpull {a : ℕ} : Continuous (pull (a := a)) :=
    ((continuous_clampBox _ _).comp (continuous_pi fun b => continuous_apply (Fin.castAdd a b))).prodMk
      (continuous_pi fun c => continuous_apply (Fin.natAdd a c))
  have hφ (a : ℕ) : Measurable (Function.uncurry (p.φ a)) := by
    by_cases ha : a < p.K
    · exact (h.input a ha).measurable
    · exact measurable_of_stacked_joint (h.measurablePhiTail a (le_of_not_gt ha))
  have hψ (a : ℕ) : Measurable (Function.uncurry (p.ψ a)) := by
    by_cases ha : a ≤ p.K
    · exact (h.moment a ha).measurable
    · exact measurable_of_stacked_joint (h.measurablePsiTail a (lt_of_not_ge ha))
  have hreg {a : ℕ} (ha : a ≤ p.K) {f : (Fin a → ℝ) → (Fin a → ℝ) → ℝ}
      (hf : LocalRegAt f (fun b => p.mstar b) (p.row a))
      (hg : ∃ (C : ℝ) (r : ℕ), 0 ≤ C ∧ ∀ m v, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ δ →
        |f m v| ≤ C * (1 + ‖v‖)^r) :
      RegAt (Function.uncurry f ∘ pull) (limPtA q.mat q.tr q.σ q.φ q.ψ q.K a) := by
    obtain ⟨C, r, hC, hb⟩ := hg
    refine ⟨⟨C, r, hC, fun v => (hb (pull v).1 (pull v).2 (clampBox_dist_le _ _ hδ.le)).trans ?_⟩, ?_⟩
    · have hv : ‖(pull v).2‖ ≤ ‖v‖ :=
        (pi_norm_le_iff_of_nonneg (norm_nonneg v)).2 fun j => norm_le_pi_norm v (Fin.natAdd a j)
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hv) r) hC
    · have hp (ξ : Fin a → ℝ) :
          pull (limPtA q.mat q.tr q.σ q.φ q.ψ q.K a ξ) = ((fun b : Fin a => p.mstar b), p.row a ξ) := by
        have hpg : (fun b : Fin a => pg (q.star a) 4 b b) = fun b : Fin a => p.mstar b :=
          funext fun b => (momStar_eq q.mat q.tr q.σ q.φ q.ψ b.isLt).trans (hstar.2 b (b.isLt.le.trans ha))
        change pull (Fin.append (fun b : Fin a => pg (q.star a) 4 b b) (q.row a ξ)) = _
        let m₀ : Fin a → ℝ := fun b => p.mstar b
        have eqc : clampBox m₀ δ m₀ = m₀ :=
          clampBox_eq (show ‖m₀ - m₀‖ ≤ δ by simpa only [sub_self, norm_zero] using hδ.le)
        rw [hpg, (hstar.1 a ha).2]
        change pull (Fin.append m₀ (p.row a ξ)) = (m₀, p.row a ξ)
        simp only [pull, Fin.append_left, Fin.append_right]
        exact congrArg (fun m => (m, p.row a ξ)) eqc
      filter_upwards [hf.continuous] with ξ hξ
      exact (show ContinuousAt (Function.uncurry f) (pull (limPtA q.mat q.tr q.σ q.φ q.ψ q.K a ξ)) from by
        rw [hp]; exact hξ).comp
        (x := limPtA q.mat q.tr q.σ q.φ q.ψ q.K a ξ) hpull.continuousAt
  exact ⟨fun a => (hφ a).comp hpull.measurable, fun b => (hψ b).comp hpull.measurable,
    fun a ha => hreg ha.le (h.input a ha) (hr.1 a ha),
    fun b hb => hreg hb (h.moment b hb) (hr.2 b hb)⟩

end TensorEngine.Programs.GenX.ParamControlled
