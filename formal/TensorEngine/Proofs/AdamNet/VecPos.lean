/- Positivity of the own update of vector parameters at small learning rates (task 44, B6).

   A vector parameter's own update is entrywise: at zero lr (`vownDir_zero`, `vownDirMean_zero`) the direction at a
   limit row ξ is −lr · adS₁(G(ξ)) times the input, with the gradient G(ξ) = Σ_p L_p(ξ) R_p(ξ) at the same row (not a
   Gram product over two independent rows, as for a matrix). Pure analysis on an arbitrary probability space:
   * `exists_sq_pos_diag`: when the inputs are the right factors of the gradients, Σ_p L_p · (adS₁(G_d) R_dp)
     = adS₁(G_d) G_d ≥ 0, so some position's squared update has positive mean as soon as one G_d is not a.e. zero;
   * `exists_integral_ne_zero`: the same for the mean update when the left factors are constants;
   * a Gram product with a constant factor is the second moment of G (`integral_sq_pos_of_gram_const_right`).
   Then the limit own updates are positive at every small η > 0 by Cont's continuity in η
   (`eventually_vownStar_pos`, `eventually_vownMean_ne`). -/
import TensorEngine.Proofs.AdamNet.Cont
import TensorEngine.Proofs.AdamNet.SupportGram

open MeasureTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamNet

/-! ### Alignment at one row -/

section Diag

variable {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {P : ℕ} {c : AdamMlp.Cfg}

/-- **Some position's update has positive second moment**: with gradients G_d = Σ_p L_p R_dp at the same row, the
    update at position p is Σ_d w adS₁(G_d) R_dp, and Σ_p L_p (that) = w Σ_d adS₁(G_d) G_d, which vanishes only if
    every G_d does. -/
theorem exists_sq_pos_diag {D : ℕ} {L : Ω → Fin P → ℝ} {R : Fin D → Ω → Fin P → ℝ} (h : StepReg c)
    (hL : Measurable L) (hR : ∀ d, L2Vec μ (R d)) {w : ℝ} (hw : w ≠ 0)
    (hG : ∃ d, ¬ ∀ᵐ ξ ∂μ, ∑ p, L ξ p * R d ξ p = 0) :
    ∃ p, 0 < ∫ ξ, (∑ d, w * adS₁ c (∑ q, L ξ q * R d ξ q) * R d ξ p) ^ 2 ∂μ := by
  by_contra hno
  push Not at hno
  have hGm : ∀ d, Measurable fun ξ => ∑ q, L ξ q * R d ξ q := fun d =>
    Finset.measurable_sum _ fun q _ => ((measurable_pi_apply q).comp hL).mul ((hR d).measurable_coord q)
  have hterm : ∀ d p, MemLp (fun ξ => w * adS₁ c (∑ q, L ξ q * R d ξ q) * R d ξ p) 2 μ := fun d p => by
    refine ((hR d).memLp p).of_le_mul (c := |w|) ((((continuous_adS₁ c h).measurable.comp (hGm d)).const_mul w).mul
      ((hR d).measurable_coord p)).aestronglyMeasurable (Eventually.of_forall fun ξ => ?_)
    rw [norm_mul, norm_mul, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs]
    exact mul_le_mul_of_nonneg_right (by simpa using mul_le_mul_of_nonneg_left (abs_adS₁_le c h _) (abs_nonneg w))
      (abs_nonneg _)
  have hae : ∀ p, ∀ᵐ ξ ∂μ, ∑ d, w * adS₁ c (∑ q, L ξ q * R d ξ q) * R d ξ p = 0 := fun p => by
    have hint := (memLp_finsetSum (f := fun d ξ => w * adS₁ c (∑ q, L ξ q * R d ξ q) * R d ξ p) univ
      fun d _ => hterm d p).integrable_sq
    have h0 := le_antisymm (hno p) (integral_nonneg fun ξ => sq_nonneg _)
    filter_upwards [(integral_eq_zero_iff_of_nonneg (fun ξ => sq_nonneg _) hint).1 h0] with ξ hξ
    exact pow_eq_zero_iff two_ne_zero |>.1 hξ
  obtain ⟨d₀, hd₀⟩ := hG
  refine hd₀ ?_
  filter_upwards [ae_all_iff.2 hae] with ξ hξ
  have hsum : ∑ p, L ξ p * ∑ d, w * adS₁ c (∑ q, L ξ q * R d ξ q) * R d ξ p =
      w * ∑ d, adS₁ c (∑ q, L ξ q * R d ξ q) * ∑ q, L ξ q * R d ξ q := by
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_congr rfl fun d _ => sum_congr rfl fun p _ => ?_
    ring
  simp only [hξ, mul_zero, sum_const_zero] at hsum
  have hz := (mul_eq_zero.1 hsum.symm).resolve_left hw
  have hnn : ∀ d ∈ univ, 0 ≤ adS₁ c (∑ q, L ξ q * R d ξ q) * ∑ q, L ξ q * R d ξ q := fun d _ => by
    rw [mul_comm]
    exact mul_adS₁_nonneg c h _
  have := (sum_eq_zero_iff_of_nonneg hnn).1 hz d₀ (mem_univ d₀)
  exact (mul_adS₁_eq_zero_iff c h).1 (by rwa [mul_comm] at this)

variable [IsProbabilityMeasure μ] in
/-- **The mean update is nonzero at some position** when the left factors are constants ℓ_p and G = Σ_p ℓ_p R_p is not
    a.e. zero: Σ_p ℓ_p E[adS₁(G) R_p] = E[adS₁(G) G] > 0. -/
theorem exists_integral_ne_zero {ℓ : Fin P → ℝ} {R : Ω → Fin P → ℝ} (h : StepReg c) (hR : L2Vec μ R)
    (hG : ¬ ∀ᵐ ξ ∂μ, ∑ p, ℓ p * R ξ p = 0) :
    ∃ p, ∫ ξ, adS₁ c (∑ q, ℓ q * R ξ q) * R ξ p ∂μ ≠ 0 := by
  by_contra hno
  push Not at hno
  have hGm : Measurable fun ξ => ∑ q, ℓ q * R ξ q :=
    Finset.measurable_sum _ fun q _ => (hR.measurable_coord q).const_mul _
  have hint : ∀ p, Integrable (fun ξ => adS₁ c (∑ q, ℓ q * R ξ q) * R ξ p) μ := fun p =>
    integrable_adS₁_mul h hGm (hR.integrable p)
  have hGint : Integrable (fun ξ => adS₁ c (∑ q, ℓ q * R ξ q) * ∑ p, ℓ p * R ξ p) μ :=
    integrable_adS₁_mul h hGm (integrable_finsetSum _ fun p _ => (hR.integrable p).const_mul _)
  have h0 : ∫ ξ, adS₁ c (∑ q, ℓ q * R ξ q) * ∑ p, ℓ p * R ξ p ∂μ = 0 := by
    have e : ∀ ξ, adS₁ c (∑ q, ℓ q * R ξ q) * ∑ p, ℓ p * R ξ p =
        ∑ p, ℓ p * (adS₁ c (∑ q, ℓ q * R ξ q) * R ξ p) := fun ξ => by
      rw [mul_sum]
      exact sum_congr rfl fun p _ => by ring
    simp_rw [e]
    rw [integral_finsetSum _ fun p _ => (hint p).const_mul _]
    exact sum_eq_zero fun p _ => by rw [integral_const_mul, hno p, mul_zero]
  have hge : 0 ≤ fun ξ => adS₁ c (∑ q, ℓ q * R ξ q) * ∑ p, ℓ p * R ξ p := fun ξ => by
    show 0 ≤ _ * _
    rw [mul_comm]
    exact mul_adS₁_nonneg c h _
  refine hG ?_
  filter_upwards [(integral_eq_zero_iff_of_nonneg hge hGint).1 h0] with ξ hξ
  exact (mul_adS₁_eq_zero_iff c h).1 (by simpa [mul_comm] using hξ)

/-- A function with positive second moment is not a.e. zero. -/
lemma not_ae_zero_of_integral_sq_pos {G : Ω → ℝ} (hpos : 0 < ∫ ξ, G ξ ^ 2 ∂μ) : ¬ ∀ᵐ ξ ∂μ, G ξ = 0 := fun h => by
  rw [integral_congr_ae (g := fun _ => 0) (h.mono fun ξ hξ => by simp [hξ]), integral_zero] at hpos
  exact lt_irrefl _ hpos

variable {L R : Ω → Fin P → ℝ}

variable [IsProbabilityMeasure μ] in
/-- **A Gram product with a constant right factor is the second moment of G** = Σ_p L_p R_p. -/
lemma integral_sq_pos_of_gram_const_right (hL : L2Vec μ L) {b : Fin P → ℝ} (hb : ∀ ξ p, R ξ p = b p)
    (hpos : 0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ) :
    0 < ∫ ξ, (∑ p, L ξ p * R ξ p) ^ 2 ∂μ := by
  have e : ∀ ξ, ∑ p, L ξ p * R ξ p = ∑ p, b p * L ξ p := fun ξ =>
    sum_congr rfl fun p _ => by rw [hb, mul_comm]
  simp_rw [e, integral_sq_sum_mul hL]
  refine hpos.trans_eq (sum_congr rfl fun p _ => sum_congr rfl fun q _ => ?_)
  simp only [hb, integral_const, probReal_univ, smul_eq_mul, one_mul]
  ring

variable [IsProbabilityMeasure μ] in
/-- **A Gram product with a constant left factor is the second moment of G** = Σ_p L_p R_p. -/
lemma integral_sq_pos_of_gram_const_left (hR : L2Vec μ R) {b : Fin P → ℝ} (hb : ∀ ξ p, L ξ p = b p)
    (hpos : 0 < ∑ p, ∑ q, (∫ ξ, L ξ p * L ξ q ∂μ) * ∫ ξ, R ξ p * R ξ q ∂μ) :
    0 < ∫ ξ, (∑ p, L ξ p * R ξ p) ^ 2 ∂μ := by
  have e : ∀ ξ, ∑ p, L ξ p * R ξ p = ∑ p, R ξ p * L ξ p := fun ξ => sum_congr rfl fun p _ => mul_comm _ _
  simp_rw [e]
  refine integral_sq_pos_of_gram_const_right hR hb (hpos.trans_eq (sum_congr rfl fun p _ => sum_congr rfl fun q _ => ?_))
  simp only [mul_comm]

end Diag

/-! ### The direction of a vector own update at zero lr -/

/-- An eventually-positive-lr statement from a positive threshold. -/
lemma eventually_nhdsGT_of_exists {P : ℝ → Prop} (h : ∃ η₁ > 0, ∀ η ∈ Set.Ioo 0 η₁, P η) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), P η := by
  obtain ⟨η₁, h0, hP⟩ := h
  exact mem_nhdsGT_iff_exists_Ioo_subset.2 ⟨η₁, h0, hP⟩

section Zero

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat] {net : Net Tag Mat Vec}

namespace Net

/-- **At η = 0 the mean vector own-update direction is Adam's first step of the step-0 gradient times the step-0
    input**, at the static limit rows (`vownDir_zero` without the square). -/
theorem vownDirMean_zero (hreg : net.Reg) (hwf : net.WF) (hβ : 0 ≤ net.β₁ ∧ net.β₁ < 1) {T t : ℕ}
    (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec) (rs : Fin D → RE Tag Vec) :
    net.vownDirMean T vs rs t 0 = ∫ ξ, ∑ d, -net.vlr (vs d) * adS₁ (net.acfg (net.veps (vs d)))
      ((net.scaleLr 0).vOuterR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
        ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) (vs d) 0) *
      (net.scaleLr 0).reR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
        ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) 0 (rs d) ∂(stdPi ((net.scaleLr 0).K T)) := by
  have hreg0 := scaleLr_reg hreg 0
  have hwf0 := scaleLr_wf hwf 0
  have hz : (net.scaleLr 0).ZeroLr := ⟨fun k => zero_mul _, fun v => zero_mul _⟩
  have hst := static_ae hreg0 (outerPL_star T hreg0) hz fun sel hsel _ _ hf => avg_limit hreg0 hwf0 sel hsel hf
  unfold vownDirMean
  refine integral_congr_ae (hst.mono fun ξ hξ => ?_)
  show net.vdirQ vs rs t 0 _ _ = _
  unfold vdirQ
  refine sum_congr rfl fun d _ => ?_
  have hc := stepReg_acfg hreg hβ (hreg.veps (vs d))
  have hg : (fun r : Fin (t + 1) => (net.scaleLr 0).vOuterR ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ)
      ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ) (vs d) r) = fun _ => (net.scaleLr 0).vOuterR
        ((net.scaleLr 0).uStar T ((net.scaleLr 0).Ostar T) ξ) ((net.scaleLr 0).zStar T ((net.scaleLr 0).Ostar T) ξ)
        (vs d) 0 := funext fun r => by
    simp only [vOuterR_scaleLr, reR_static hz hξ (by omega : (r : ℕ) ≤ T)]
  rw [hg, adS_const_hist _ hc, adS₁_eq _ hc, reR_static hz hξ ht]

/-- A positive vector own-update direction at η = 0 gives a positive limit own update for all small η > 0. -/
theorem eventually_vownStar_pos (hreg : net.Reg) (hwf : net.WF) {T t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (hpos : 0 < net.vownDir T vs rs t 0) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), 0 < (net.scaleLr η).vownStar T vs rs t :=
  eventually_nhdsGT_of_exists (exists_vownStar_pos hreg hwf ht vs hrs hpos)

/-- A nonzero mean vector own-update direction at η = 0 gives a nonzero limit mean own update for all small η > 0. -/
theorem eventually_vownMean_ne (hreg : net.Reg) (hwf : net.WF) {T t : ℕ} (ht : t + 1 ≤ T) {D : ℕ} (vs : Fin D → Vec)
    {rs : Fin D → RE Tag Vec} (hrs : ∀ d, (rs d).Reg net.Bdd) (hne : net.vownDirMean T vs rs t 0 ≠ 0) :
    ∀ᶠ η in 𝓝[>] (0 : ℝ), (net.scaleLr η).vownMean T vs rs t ≠ 0 := by
  have h := ((vownDirMean_cont hreg hwf ht vs hrs 0).eventually_ne hne).filter_mono
    (nhdsWithin_le_nhds (s := Set.Ioi 0))
  filter_upwards [h, self_mem_nhdsWithin] with η hη hpos
  rw [vownMean_scaleLr]
  exact mul_ne_zero (ne_of_gt hpos) hη

end Net

end Zero

end TensorEngine.Programs.AdamNet
