-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.Global
import TensorEngine.Proofs.RatesGeneral.MasterClamp

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate
variable {M : ℕ} (p : Spec M) {I : (ℕ → ℝ≥0∞) → Prop}

/-- Coordinatewise projection onto a closed sup-norm box. -/
def clampBox {a : ℕ} (m₀ : Fin a → ℝ) (δ : ℝ) (m : Fin a → ℝ) : Fin a → ℝ :=
  m₀ + RatesGen.clampM (δ - 1) (m - m₀)

/-- Clamp each moment argument around its limiting value. -/
def Spec.clamped (δ : ℝ) : Spec M :=
  { p with
    φ := fun a m u => p.φ a (clampBox (fun b => p.mstar b) δ m) u
    ψ := fun a m u => p.ψ a (clampBox (fun b => p.mstar b) δ m) u }

/-- A common radius for the finitely many input and moment growth bounds. -/
def CommonRadius (δ : ℝ) : Prop :=
  (∀ a < p.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ δ →
    |p.φ a m u| ≤ C * (1 + ‖u‖)^q) ∧
  ∀ a ≤ p.K, ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ m u, ‖m - (fun b : Fin a => p.mstar b)‖ ≤ δ →
    |p.ψ a m u| ≤ C * (1 + ‖u‖)^q

/-- Escape of any moment strictly before u. -/
def escape (q : Spec M) (k u : ℕ) (δ : ℝ) (n : ℕ) : Set (Idx M n → ℝ) :=
  {W | ∃ b < u, δ ≤ |q.moment k b n W - p.mstar b|}

lemma exists_commonRadius (h : ClassALoc p) : ∃ δ > 0, CommonRadius p δ := by
  sorry

lemma thetaStarG_clamp {δ : ℝ} (hδ : 0 < δ) :
    (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
    ∀ b ≤ p.K, (p.clamped δ).mstar b = p.mstar b := by
  sorry

lemma classA_clamp (h : ClassALoc p) {δ : ℝ} (hδ : 0 < δ) (hr : CommonRadius p δ) :
    (p.clamped δ).Global := by
  sorry

lemma clampBox_eq {a : ℕ} {m₀ m : Fin a → ℝ} {δ : ℝ} (hm : ‖m - m₀‖ ≤ δ) :
    clampBox m₀ δ m = m := by
  unfold clampBox
  have h : ‖m - m₀‖ ≤ (δ - 1) + 1 := by linarith
  rw [RatesGen.clampM_eq h]
  abel

/-- Executed rows and all their readout moments agree before escape. -/
lemma exec_rows_clamp {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n) :
    (p.clamped δ).rows u n W = p.rows u n W ∧
    ∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W := by
  have h := RatesGen.exec_agree_at p.mat p.tr p.σ (K := u)
    (φ := (p.clamped δ).φ) (ψ := (p.clamped δ).ψ) (φ' := p.φ) (ψ' := p.ψ) W
  have hr := h fun k hk x => by
    have hnorm : ‖(fun b : Fin k => (p.clamped δ).moment u b n W) - (fun b : Fin k => p.mstar b)‖ ≤ δ :=
      (pi_norm_le_iff_of_nonneg hδ.le).2 fun b => by
        rw [Real.norm_eq_abs]
        exact (lt_of_not_ge fun hge => hW ⟨b, b.isLt.trans_le hk, hge⟩).le
    exact ⟨congrArg (fun m => p.φ k m x) (clampBox_eq hnorm),
      congrArg (fun m => p.ψ k m x) (clampBox_eq hnorm)⟩
  exact ⟨hr.1.symm, fun b hb => (hr.2 b hb).symm⟩

/-- Only the pivot comparison remains after sharing the execution congruence. -/
lemma exec_pivot_clamp {δ : ℝ} (hδ : 0 < δ) {u n : ℕ} (hu : u ≤ p.K)
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n)
    (hr : (p.clamped δ).rows u n W = p.rows u n W)
    (hm : ∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W) :
    (p.clamped δ).pivot n u W = p.pivot n u W := by
  sorry

lemma exec_eq_clamp_of_not_bad {δ : ℝ} (hδ : 0 < δ) {u n : ℕ} (hu : u ≤ p.K)
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n) :
    (p.clamped δ).rows u n W = p.rows u n W ∧
    (∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W) ∧
    (p.clamped δ).pivot n u W = p.pivot n u W := by
  let h := exec_rows_clamp p hδ hW
  exact ⟨h.1, h.2, exec_pivot_clamp p hδ hu hW h.1 h.2⟩

/-- At step u use only the moments strictly before u, then transfer the next pivot. -/
lemma pivotsOKI_clamp (hI : RateIdeal I 2) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) (hR : p.rank I) :
    ∀ u ≤ p.K, (p.clamped δ).pivots I u ∧ I (fun n => matsLaw M n (escape p (p.clamped δ) u u δ n)) := by
  sorry

/-- Transport the readout using the minimum of the program and test radii, including m_K. -/
lemma local_readout_of_clamp (hI : RateIdeal I 2) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) (hP : (p.clamped δ).pivots I p.K)
    (hE : I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n))) :
    LocalConclusion p I := by
  sorry

lemma rank_of_top_pivots (q : Spec M) (hP : q.pivots I q.K) : q.rank I := by
  intro u j hu hj hm hz
  exact (hP u j hu hj (hu.trans hj) hm).resolve_left (fun h => h hz)

/-- P447b Thm 1.7, existential choice of a common clamp radius and abstract GlobalStage. -/
theorem clamp_reduction (hI : RateIdeal I 2) (hG : GlobalStage I)
    (h : ClassALoc p) (hR : p.rank I) :
    (∃ δ > 0, CommonRadius p δ ∧ (p.clamped δ).Global ∧ (p.clamped δ).rank I ∧
      (∀ k ≤ p.K, (p.clamped δ).star k = p.star k ∧ (p.clamped δ).row k = p.row k) ∧
      I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n)) ∧
      ∀ n W, W ∉ escape p (p.clamped δ) p.K p.K δ n →
        (p.clamped δ).rows p.K n W = p.rows p.K n W ∧
        ∀ b ≤ p.K, (p.clamped δ).moment p.K b n W = p.moment p.K b n W) ∧
    LocalConclusion p I := by
  obtain ⟨δ, hδ, hr⟩ := exists_commonRadius p h
  have hA := classA_clamp p h hδ hr
  obtain ⟨hP, hE⟩ := pivotsOKI_clamp p hI hG hδ hA hR p.K le_rfl
  refine ⟨⟨δ, hδ, hr, hA, rank_of_top_pivots _ hP, (thetaStarG_clamp p hδ).1, hE, ?_⟩,
    local_readout_of_clamp p hI hG hδ hA hP hE⟩
  intro n W hW
  exact ⟨(exec_eq_clamp_of_not_bad p hδ le_rfl hW).1,
    (exec_eq_clamp_of_not_bad p hδ le_rfl hW).2.1⟩

/-- P447b Thm 2.2b, all local moment and test readouts in a rate ideal. -/
theorem local_master_rate (hI : RateIdeal I 2) (h : ClassALoc p) (hR : p.rank I) :
    LocalConclusion p I :=
  (clamp_reduction p hI (global_stage_rate hI).1 h hR).2

/-- P447b Cor 1.7b, convergence in probability under RankStableG. -/
theorem local_master_prob (h : ClassALoc p) (hR : RankStableG p.mat p.tr p.σ p.φ p.ψ p.K) :
    LocalConclusion p ProbRate :=
  (clamp_reduction p rateIdeal_probRate global_stage_prob.1 h hR).2

#print axioms clamp_reduction
#print axioms local_master_rate
#print axioms local_master_prob

end TensorEngine.Programs.GenX.ParamControlled
