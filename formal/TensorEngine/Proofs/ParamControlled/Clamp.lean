import TensorEngine.Proofs.ParamControlled.Global
import TensorEngine.Proofs.ParamControlled.ClampExec

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

variable {order : ℕ}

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

lemma escapeI_of_moments (hI : RateIdeal I order) {q : Spec M} {k u : ℕ} {δ : ℝ} (hδ : 0 < δ)
    (hm : ∀ b < u, CvI I (matsLaw M) (q.moment k b) (p.mstar b)) :
    I (fun n => matsLaw M n (escape p q k u δ n)) := by
  refine hI.mono (fun n => ?_) (hI.finset_sum (Finset.range u) fun b hb => hm b (Finset.mem_range.1 hb) δ hδ)
  refine (measure_mono (s := escape p q k u δ n)
    (t := ⋃ b ∈ Finset.range u, {W | δ ≤ |q.moment k b n W - p.mstar b|}) ?_).trans
    (measure_biUnion_finset_le _ _)
  rintro W ⟨b, hb, h⟩
  exact Set.mem_iUnion₂.2 ⟨b, Finset.mem_range.2 hb, h⟩

/-- At step u use only the moments strictly before u, then transfer the next pivot. -/
lemma pivotsOKI_clamp_prefix (hI : RateIdeal I order) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) :
    ∀ u ≤ p.K, p.pivots I u → (p.clamped δ).pivots I u ∧ I (fun n => matsLaw M n (escape p (p.clamped δ) u u δ n)) := by
  let q := p.clamped δ
  have ok : ∀ u ≤ p.K, p.pivots I u → q.pivots I u := by
    intro u
    induction u with
    | zero => exact fun _ _ _ _ _ _ h => (Nat.not_lt_zero _ h).elim
    | succ u ih =>
      intro hu hR
      have hp := ih (Nat.le_of_succ_le hu) (fun a j haj hj ha hm => hR a j haj hj (ha.trans_le (Nat.le_succ u)) hm)
      intro a j haj hj ha hmat
      rcases Nat.lt_succ_iff_lt_or_eq.1 ha with hlt | rfl
      · exact hp a j haj hj hlt hmat
      by_cases hz : q.pivotStar a = 0
      · apply Or.inr
        have he := escapeI_of_moments p hI hδ (fun b hb =>
          ((hG q hA a (Nat.le_of_succ_le hu) hp).1 b hb.le).congr_lim ((thetaStarG_clamp p hδ).2 b (hb.le.trans (Nat.le_of_succ_le hu))))
        have hz' : p.pivotStar a = 0 := (pivotStar_clamp p hδ (Nat.le_of_succ_le hu)).symm.trans hz
        have hR' := (hR a j haj hj (Nat.lt_succ_self a) hmat).resolve_left fun h => h hz'
        refine hI.mono (fun n => (measure_mono fun W hW => ?_).trans (measure_union_le _ _)) (hI.add he hR')
        by_cases hE : W ∈ escape p q a a δ n
        · exact Or.inl hE
        · exact Or.inr fun h => hW ((exec_eq_clamp_of_not_bad p hδ (Nat.le_of_succ_le hu) hE).2.2.trans h)
      · exact Or.inl hz
  intro u hu hR
  have hp := ok u hu hR
  exact ⟨hp, escapeI_of_moments p hI hδ (fun b hb =>
    ((hG q hA u hu hp).1 b hb.le).congr_lim ((thetaStarG_clamp p hδ).2 b (hb.le.trans hu)))⟩

lemma pivotsOKI_clamp (hI : RateIdeal I order) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) (hR : p.rank I) :
    ∀ u ≤ p.K, (p.clamped δ).pivots I u ∧ I (fun n => matsLaw M n (escape p (p.clamped δ) u u δ n)) := by
  intro u hu
  apply pivotsOKI_clamp_prefix p hI hG hδ hA u hu
  intro a j haj hj _ hm
  by_cases h : p.pivotStar a = 0
  · exact Or.inr (hR a j haj hj hm h)
  · exact Or.inl h

/-- Transport the readout using the minimum of the program and test radii, including m_K. -/
lemma local_readout_of_clamp (hI : RateIdeal I order) (hG : GlobalStage I) {δ : ℝ} (hδ : 0 < δ)
    (hA : (p.clamped δ).Global) (hP : (p.clamped δ).pivots I p.K)
    (hE : I (fun n => matsLaw M n (escape p (p.clamped δ) p.K p.K δ n))) :
    LocalConclusion p I := by
  let q := p.clamped δ
  have hstar := thetaStarG_clamp p hδ
  have hstage := hG q hA p.K le_rfl hP
  have htransfer {X Y : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ} {E : ∀ n, Set (Idx M n → ℝ)}
      (hE' : I fun n => matsLaw M n (E n)) (hY : CvI I (matsLaw M) Y c)
      (heq : ∀ n W, W ∉ E n → X n W = Y n W) : CvI I (matsLaw M) X c := by
    intro ε hε
    refine hI.mono (fun n => (measure_mono fun W hW => ?_).trans (measure_union_le _ _)) (hI.add hE' (hY ε hε))
    by_cases hb : W ∈ E n
    · exact Or.inl hb
    · apply Or.inr
      change ε ≤ |Y n W - c|
      rw [← heq n W hb]
      exact hW
  have hq (b : ℕ) (hb : b ≤ p.K) : CvI I (matsLaw M) (q.moment p.K b) (p.mstar b) :=
    (hstage.1 b hb).congr_lim (hstar.2 b hb)
  refine ⟨fun b hb => htransfer hE (hq b hb) fun n W hW => ((exec_rows_clamp p hδ hW).2 b hb).symm, ?_⟩
  intro f hf
  obtain ⟨ρ, hρ, C, r, hC, hg⟩ := hf.growth
  let m₀ (b : Fin (p.K+1)) := p.mstar b
  have h₀ : clampBox m₀ ρ m₀ = m₀ := clampBox_eq (by simpa only [sub_self, norm_zero] using hρ.le)
  let f' : p.Test := fun m u => f (clampBox m₀ ρ m) u
  let H (v : (Fin (p.K+1) → ℝ) × (Fin p.K → ℝ)) := (clampBox m₀ ρ v.1, v.2)
  have hH : Continuous H := ((continuous_clampBox _ _).comp continuous_fst).prodMk continuous_snd
  have hreg : q.GlobalTest f' := by
    refine ⟨hf.measurable.comp hH.measurable, ⟨C, r, hC, ?_⟩, ?_⟩
    · intro v
      exact (hg _ _ (clampBox_dist_le _ _ hρ.le)).trans
        (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (norm_snd_le v)) r) hC)
    · have hc (ξ : Fin p.K → ℝ) : H ((fun b => q.mstar b), q.row p.K ξ) = (m₀, p.row p.K ξ) := by
        have hm : (fun b : Fin (p.K+1) => q.mstar b) = m₀ :=
          funext fun b => hstar.2 b (Nat.lt_succ_iff.mp b.isLt)
        rw [hm, (hstar.1 p.K le_rfl).2]
        exact congrArg (fun m => (m, p.row p.K ξ)) h₀
      change ∀ᵐ ξ ∂(stdPi p.K),
        ContinuousAt (Function.uncurry f ∘ H) ((fun b : Fin (p.K+1) => q.mstar b), q.row p.K ξ)
      filter_upwards [hf.continuous] with ξ hξ
      have hh : ContinuousAt (Function.uncurry f) (H ((fun b : Fin (p.K+1) => q.mstar b), q.row p.K ξ)) := by
        rw [hc ξ]
        exact hξ
      exact hh.comp (x := ((fun b : Fin (p.K+1) => q.mstar b), q.row p.K ξ)) hH.continuousAt
  have hex : q.expect f' = p.expect f := by
    apply integral_congr_ae
    apply Eventually.of_forall
    intro ξ
    have hm : (fun b : Fin (p.K+1) => q.mstar b) = m₀ :=
      funext fun b => hstar.2 b (Nat.lt_succ_iff.mp b.isLt)
    change f (clampBox m₀ ρ fun b => q.mstar b) (q.row p.K ξ) = f m₀ (p.row p.K ξ)
    rw [hm, h₀, (hstar.1 p.K le_rfl).2]
  have hρE := escapeI_of_moments p hI hρ (q := q) (k := p.K) (u := p.K+1)
    fun b hb => hq b (Nat.lt_succ_iff.mp hb)
  have hbad : I fun n => matsLaw M n (escape p q p.K p.K δ n ∪ escape p q p.K (p.K+1) ρ n) :=
    hI.mono (fun n => measure_union_le _ _) (hI.add hE hρE)
  refine htransfer hbad ((hstage.2.2 rfl f' hreg).congr_lim hex) fun n W hW => ?_
  have hrw := exec_rows_clamp p hδ (fun h => hW (Or.inl h))
  have hnorm : ‖(fun b : Fin (p.K+1) => q.moment p.K b n W) - m₀‖ ≤ ρ :=
    (pi_norm_le_iff_of_nonneg hρ.le).2 fun b => by
      rw [Real.norm_eq_abs]
      exact (lt_of_not_ge fun h => hW (Or.inr ⟨b, b.isLt, h⟩)).le
  have hmw : (fun b : Fin (p.K+1) => q.moment p.K b n W) = fun b : Fin (p.K+1) => p.moment p.K b n W :=
    funext fun b => hrw.2 b (Nat.lt_succ_iff.mp b.isLt)
  unfold Spec.average
  change _ = (∑ i, f (clampBox m₀ ρ fun b => q.moment p.K b n W) (q.rows p.K n W i)) / n
  rw [clampBox_eq hnorm, hmw, hrw.1]

lemma rank_of_top_pivots (q : Spec M) (hP : q.pivots I q.K) : q.rank I := by
  intro u j hu hj hm hz
  exact (hP u j hu hj (hu.trans hj) hm).resolve_left (fun h => h hz)

/-- A common clamp radius and reduction to the abstract global stage theorem. -/
theorem clamp_reduction (hI : RateIdeal I order) (hG : GlobalStage I)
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

/-- Moment and test readouts under local growth in a rate ideal. -/
theorem local_master_rate (hI : RateIdeal I order) (h : ClassALoc p) (hR : p.rank I) :
    LocalConclusion p I :=
  (clamp_reduction p hI (global_stage_rate hI).1 h hR).2

/-- Convergence in probability under local growth and rank stability. -/
theorem local_master_prob (h : ClassALoc p) (hR : RankStableG p.mat p.tr p.σ p.φ p.ψ p.K) :
    LocalConclusion p ProbRate :=
  (clamp_reduction p rateIdeal_probRate global_stage_prob.1 h hR).2

#print axioms clamp_reduction
#print axioms local_master_rate
#print axioms local_master_prob

end TensorEngine.Programs.GenX.ParamControlled
