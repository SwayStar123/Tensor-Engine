/- Mixture of experts with ONE router shared by the whole layer over a FIXED number N of experts, as the token count
   m grows (round 4, T10): the analogue of multi-query attention.

   Token j has features x_j ∈ ℝ^d (d fixed; the rows of a Gaussian embedding table for m distinct tokens: iid
   N(0, I_d)), the router R (N × d, iid N(0, 1)) is shared by every token, the logits are the executed
   `Ops.linear (1/√d) R x_j`. Every token statistic F(R, x_j) (bounded, measurable: selections, gates, ...) has a
   CONDITIONAL limit: the token average minus E_x F(R, x) → 0 in probability with Chebyshev rate B²/(m ε²)
   (`sr_cond_limit`, an instance of `cond_lln`; the experts' weights, also shared, can be added to R in the same way).
   The limit E_x F(R, x) is a RANDOM variable: for the routing statistic "expert e0 is among the top k and its logit
   is positive" (1 ≤ k < N) it is a continuous function of R at R* (expert e0's row e_0, the others -e_0, value 1/2)
   and at R** (the others 2 e_0, value 0) (`sr_condMean_star`, `sr_condMean_star2`, `continuousAt_srCond`), hence not
   a.e. constant, and the token average converges in probability to NO constant (`sr_no_deterministic_limit`). So the
   load of an expert at init is random (it depends on the router draw) and does not concentrate with more tokens. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.FixedKV
import TensorEngine.Proofs.Blocks.TopK
import TensorEngine.Proofs.Programs.NonSmooth.MlpInit

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX Programs.GenX.NonSmooth
open Limits (PseudoLipschitz)

variable {N d : ℕ}

/-- The router logits of a token with features x: `Ops.linear (1/√d)` with the shared router matrix R. -/
def srLogits (R : Fin N × Fin d → ℝ) (x : Fin d → ℝ) : Fin N → ℝ :=
  Ops.linear (1 / Real.sqrt d) (fun e c => R (e, c)) x

/-- The routing statistic of a token: expert e0 is among the top k, with a positive logit. -/
def srStat (k : ℕ) (e0 : Fin N) (R : Fin N × Fin d → ℝ) (x : Fin d → ℝ) : ℝ :=
  selInd k (srLogits R x) e0 * heav (srLogits R x e0)

variable (N d)

/-- The joint law of the shared router and the m token rows. -/
def srLaw (m : ℕ) : Measure ((Fin N × Fin d → ℝ) × (Fin m → Fin d → ℝ)) :=
  (stdG (Fin N × Fin d)).prod (Limits.weightLaw m d)

variable {N d}

/-- The token average of a statistic. -/
def srAvg {m : ℕ} (F : (Fin N × Fin d → ℝ) → (Fin d → ℝ) → ℝ) (w : (Fin N × Fin d → ℝ) × (Fin m → Fin d → ℝ)) :
    ℝ := (∑ j, F w.1 (w.2 j)) / m

lemma continuous_srLogits_joint (e : Fin N) :
    Continuous fun p : (Fin N × Fin d → ℝ) × (Fin d → ℝ) => srLogits p.1 p.2 e := by
  unfold srLogits
  simp only [Ops.linear_apply]
  refine (continuous_finset_sum _ fun c _ => ?_).mul continuous_const
  exact ((continuous_apply (e, c)).comp continuous_fst).mul ((continuous_apply c).comp continuous_snd)

lemma continuous_srLogits (x : Fin d → ℝ) (e : Fin N) : Continuous fun R : Fin N × Fin d → ℝ => srLogits R x e :=
  (continuous_srLogits_joint e).comp (continuous_id.prodMk continuous_const)

lemma measurable_srStat (k : ℕ) (e0 : Fin N) : Measurable (Function.uncurry (srStat (d := d) k e0)) := by
  have hE := PExpr.measurable_eval (selE k (fun e (r : Fin N → ℝ) => r e) e0) (wf_selE k (fun e => PLx.coord e) e0)
  have hc : Measurable fun p : (Fin N × Fin d → ℝ) × (Fin d → ℝ) => fun e => srLogits p.1 p.2 e :=
    measurable_pi_iff.2 fun e => (continuous_srLogits_joint e).measurable
  have e : Function.uncurry (srStat (d := d) k e0) = fun p => (selE k (fun e (r : Fin N → ℝ) => r e) e0).eval
      (fun e => srLogits p.1 p.2 e) * heav (srLogits p.1 p.2 e0) := by
    funext p
    simp only [Function.uncurry, srStat, eval_selE]
  rw [e]
  exact (hE.comp hc).mul (measurable_heav.comp (continuous_srLogits_joint e0).measurable)

lemma srStat_bound (k : ℕ) (e0 : Fin N) (R : Fin N × Fin d → ℝ) (x : Fin d → ℝ) : |srStat k e0 R x| ≤ 1 := by
  unfold srStat
  have h1 := selInd_mem k (srLogits R x) e0
  have h2 : 0 ≤ heav (srLogits R x e0) ∧ heav (srLogits R x e0) ≤ 1 := by unfold heav; split_ifs <;> norm_num
  rw [abs_le]
  constructor <;> nlinarith

/-- **Conditional limit (shared router).** For every bounded measurable token statistic F(R, x) the token average
    minus its conditional mean E_x F(R, x) tends to 0 in probability, with rate B² / (m ε²). -/
theorem sr_cond_limit {F : (Fin N × Fin d → ℝ) → (Fin d → ℝ) → ℝ} (hF : Measurable (Function.uncurry F))
    {B : ℝ} (hB : ∀ R x, |F R x| ≤ B) {m : ℕ} (hm : 0 < m) {ε : ℝ} (hε : 0 < ε) :
    srLaw N d m {w | ε ≤ |srAvg F w - condMean F w.1|} ≤ ENNReal.ofReal (B ^ 2 / (m * ε ^ 2)) :=
  cond_lln (stdG (Fin N × Fin d)) hF hB hm hε

/-! ### The conditional limit of the routing statistic is random -/

/-- The router R*: expert e0's row e_0, every other row -e_0. -/
def rStar (e0 : Fin N) (hd : 0 < d) (s : ℝ) : Fin N × Fin d → ℝ :=
  fun p => if p.2 = ⟨0, hd⟩ then (if p.1 = e0 then 1 else s) else 0

lemma srLogits_rStar (e0 : Fin N) (hd : 0 < d) (s : ℝ) (x : Fin d → ℝ) (e : Fin N) :
    srLogits (rStar e0 hd s) x e = (if e = e0 then 1 else s) * x ⟨0, hd⟩ * (1 / Real.sqrt d) := by
  unfold srLogits rStar
  rw [Ops.linear_apply, Finset.sum_eq_single ⟨0, hd⟩]
  · simp
  · intro c _ hc
    simp [hc]
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma sqrt_d_pos (hd : 0 < d) : 0 < 1 / Real.sqrt d := by
  have : (0 : ℝ) < d := by exact_mod_cast hd
  positivity

/-- At R* (others -e_0) the statistic is heav(x_0) for every token. -/
lemma srStat_rStar {k : ℕ} (hk : 1 ≤ k) (e0 : Fin N) (hd : 0 < d) (x : Fin d → ℝ) :
    srStat k e0 (rStar e0 hd (-1)) x = heav (x ⟨0, hd⟩) := by
  have hs := sqrt_d_pos hd
  unfold srStat
  rw [srLogits_rStar, if_pos rfl]
  rcases lt_trichotomy (x ⟨0, hd⟩) 0 with h | h | h
  · have : heav (x ⟨0, hd⟩) = 0 := by unfold heav; rw [if_neg (by linarith)]
    rw [this]
    have : heav (1 * x ⟨0, hd⟩ * (1 / Real.sqrt d)) = 0 := by
      unfold heav; rw [if_neg (by nlinarith)]
    rw [this, mul_zero]
  · rw [h]
    simp [heav]
  · have h1 : heav (x ⟨0, hd⟩) = 1 := by unfold heav; rw [if_pos h]
    have h2 : heav (1 * x ⟨0, hd⟩ * (1 / Real.sqrt d)) = 1 := by unfold heav; rw [if_pos (by positivity)]
    rw [h1, h2, mul_one]
    refine selInd_of_max hk fun e he => ?_
    rw [srLogits_rStar, srLogits_rStar, if_neg he, if_pos rfl]
    nlinarith

/-- At R** (others 2 e_0) the statistic vanishes for every token (k ≤ N - 1). -/
lemma srStat_rStar2 {k : ℕ} (hk : k ≤ N - 1) (e0 : Fin N) (hd : 0 < d) (x : Fin d → ℝ) :
    srStat k e0 (rStar e0 hd 2) x = 0 := by
  have hs := sqrt_d_pos hd
  unfold srStat
  rcases le_or_gt (x ⟨0, hd⟩) 0 with h | h
  · have : heav (srLogits (rStar e0 hd 2) x e0) = 0 := by
      unfold heav
      rw [srLogits_rStar, if_pos rfl, if_neg (by nlinarith)]
    rw [this, mul_zero]
  · rw [selInd_of_min hk fun e he => ?_, zero_mul]
    rw [srLogits_rStar, srLogits_rStar, if_neg he, if_pos rfl]
    nlinarith

lemma sr_condMean_star {k : ℕ} (hk : 1 ≤ k) (e0 : Fin N) (hd : 0 < d) :
    condMean (srStat k e0) (rStar e0 hd (-1)) = 1 / 2 := by
  unfold condMean
  simp_rw [srStat_rStar hk e0 hd]
  have h := integral_stdPi_coord (k := d) ⟨0, hd⟩ (f := fun x => heav x ^ 2) (measurable_heav.pow_const 2)
  have e : ∀ x : ℝ, heav x ^ 2 = heav x := fun x => by unfold heav; split_ifs <;> norm_num
  simp_rw [e] at h
  rw [h]
  have := gauss_heav_sq
  simp_rw [e] at this
  exact this

lemma sr_condMean_star2 {k : ℕ} (hk : k ≤ N - 1) (e0 : Fin N) (hd : 0 < d) :
    condMean (srStat k e0) (rStar e0 hd 2) = 0 := by
  unfold condMean
  simp_rw [srStat_rStar2 hk e0 hd]
  simp

/-- **Continuity of the conditional mean** at a router where the statistic is locally constant around almost every
    token (dominated convergence; the exceptional tokens x_0 = 0 are null). -/
lemma continuousAt_srCond {k : ℕ} (e0 : Fin N) (hd : 0 < d) (R0 : Fin N × Fin d → ℝ)
    (hloc : ∀ x : Fin d → ℝ, x ⟨0, hd⟩ ≠ 0 → ∀ᶠ R in 𝓝 R0, srStat k e0 R x = srStat k e0 R0 x) :
    ContinuousAt (condMean (srStat k e0)) R0 := by
  unfold condMean
  have hm := measurable_srStat (d := d) k e0
  refine continuousAt_of_dominated (bound := fun _ => (1 : ℝ)) (Eventually.of_forall fun R => ?_)
    (Eventually.of_forall fun R => Eventually.of_forall fun x => ?_) (integrable_const _) ?_
  · exact (hm.comp (measurable_const.prodMk measurable_id)).aestronglyMeasurable
  · rw [Real.norm_eq_abs]
    exact srStat_bound k e0 R x
  · have hnull : stdPi d {x : Fin d → ℝ | x ⟨0, hd⟩ = 0} = 0 :=
      NonSmooth.stdPi_zero_null_of_affine ⟨0, hd⟩ (measurable_pi_apply _)
        (fun ξ => ⟨1, 0, one_ne_zero, fun x => by simp⟩)
    rw [ae_iff]
    refine measure_mono_null (fun x hx => ?_) hnull
    simp only [Set.mem_setOf_eq] at hx ⊢
    by_contra h0
    have he : (fun R => srStat k e0 R x) =ᶠ[𝓝 R0] fun _ => srStat k e0 R0 x := hloc x h0
    exact hx (continuousAt_const.congr he.symm)

lemma loc_rStar {k : ℕ} (hk : 1 ≤ k) (e0 : Fin N) (hd : 0 < d) (x : Fin d → ℝ) (hx : x ⟨0, hd⟩ ≠ 0) :
    ∀ᶠ R in 𝓝 (rStar e0 hd (-1)), srStat k e0 R x = srStat k e0 (rStar e0 hd (-1)) x := by
  have hs := sqrt_d_pos hd
  rcases lt_or_gt_of_ne hx with h | h
  · have hopen : IsOpen {R : Fin N × Fin d → ℝ | srLogits R x e0 < 0} := isOpen_lt (continuous_srLogits x e0)
      continuous_const
    have hmem : rStar e0 hd (-1) ∈ {R : Fin N × Fin d → ℝ | srLogits R x e0 < 0} := by
      simp only [Set.mem_setOf_eq]
      rw [srLogits_rStar, if_pos rfl]
      nlinarith
    filter_upwards [hopen.mem_nhds hmem] with R hR
    simp only [Set.mem_setOf_eq] at hR hmem
    unfold srStat
    have h1 : heav (srLogits R x e0) = 0 := by unfold heav; rw [if_neg (by linarith)]
    have h2 : heav (srLogits (rStar e0 hd (-1)) x e0) = 0 := by unfold heav; rw [if_neg (by linarith)]
    rw [h1, h2, mul_zero, mul_zero]
  · set U : Set (Fin N × Fin d → ℝ) := {R | 0 < srLogits R x e0} ∩
      ⋂ e ∈ Finset.univ.erase e0, {R | srLogits R x e < srLogits R x e0} with hU
    have hopen : IsOpen U := (isOpen_lt continuous_const (continuous_srLogits x e0)).inter
      (isOpen_biInter_finset fun e _ => isOpen_lt (continuous_srLogits x e) (continuous_srLogits x e0))
    have hval : ∀ R ∈ U, srStat k e0 R x = 1 := by
      intro R hR
      simp only [hU, Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_iInter] at hR
      unfold srStat
      rw [selInd_of_max hk fun e he => hR.2 e (Finset.mem_erase.2 ⟨he, Finset.mem_univ _⟩), one_mul]
      unfold heav
      rw [if_pos hR.1]
    have hmem : rStar e0 hd (-1) ∈ U := by
      simp only [hU, Set.mem_inter_iff, Set.mem_setOf_eq, Set.mem_iInter]
      refine ⟨?_, fun e he => ?_⟩
      · rw [srLogits_rStar, if_pos rfl]
        positivity
      · rw [srLogits_rStar, srLogits_rStar, if_neg (Finset.ne_of_mem_erase he), if_pos rfl]
        nlinarith
    filter_upwards [hopen.mem_nhds hmem] with R hR
    rw [hval R hR, hval _ hmem]

lemma loc_rStar2 {k : ℕ} (hk : k ≤ N - 1) (e0 : Fin N) (hd : 0 < d) (x : Fin d → ℝ) (hx : x ⟨0, hd⟩ ≠ 0) :
    ∀ᶠ R in 𝓝 (rStar e0 hd 2), srStat k e0 R x = srStat k e0 (rStar e0 hd 2) x := by
  have hs := sqrt_d_pos hd
  rw [srStat_rStar2 hk e0 hd]
  rcases lt_or_gt_of_ne hx with h | h
  · have hopen : IsOpen {R : Fin N × Fin d → ℝ | srLogits R x e0 < 0} := isOpen_lt (continuous_srLogits x e0)
      continuous_const
    have hmem : rStar e0 hd 2 ∈ {R : Fin N × Fin d → ℝ | srLogits R x e0 < 0} := by
      simp only [Set.mem_setOf_eq]
      rw [srLogits_rStar, if_pos rfl]
      nlinarith
    filter_upwards [hopen.mem_nhds hmem] with R hR
    unfold srStat
    have h1 : heav (srLogits R x e0) = 0 := by unfold heav; rw [if_neg (by linarith)]
    rw [h1, mul_zero]
  · set U : Set (Fin N × Fin d → ℝ) := ⋂ e ∈ Finset.univ.erase e0, {R | srLogits R x e0 < srLogits R x e} with hU
    have hopen : IsOpen U :=
      isOpen_biInter_finset fun e _ => isOpen_lt (continuous_srLogits x e0) (continuous_srLogits x e)
    have hmem : rStar e0 hd 2 ∈ U := by
      simp only [hU, Set.mem_iInter, Set.mem_setOf_eq]
      intro e he
      rw [srLogits_rStar, srLogits_rStar, if_neg (Finset.ne_of_mem_erase he), if_pos rfl]
      nlinarith
    filter_upwards [hopen.mem_nhds hmem] with R hR
    simp only [hU, Set.mem_iInter, Set.mem_setOf_eq] at hR
    unfold srStat
    rw [selInd_of_min hk fun e he => hR e (Finset.mem_erase.2 ⟨he, Finset.mem_univ _⟩), zero_mul]

/-- A function a.e. equal to a constant takes that constant at each of its continuity points (open sets have
    positive measure). -/
lemma eq_of_ae_const_continuousAt {X : Type*} [TopologicalSpace X] [MeasurableSpace X] {μ : Measure X}
    [μ.IsOpenPosMeasure] {f : X → ℝ} {c : ℝ} (hc : ∀ᵐ x ∂μ, f x = c) {x0 : X} (hx0 : ContinuousAt f x0) :
    f x0 = c := by
  by_contra hne
  have hδ : 0 < |f x0 - c| := abs_pos.2 (sub_ne_zero.2 hne)
  obtain ⟨t, ht, hto, hx0t⟩ := mem_nhds_iff.1 (hx0 (Metric.ball_mem_nhds (f x0) hδ))
  have hpos : μ t ≠ 0 := hto.measure_ne_zero μ ⟨x0, hx0t⟩
  apply hpos
  rw [ae_iff] at hc
  refine measure_mono_null (fun x hx => ?_) hc
  simp only [Set.mem_setOf_eq]
  intro hfx
  have := ht hx
  simp only [Set.mem_preimage, Metric.mem_ball, Real.dist_eq, hfx] at this
  rw [abs_sub_comm] at this
  exact lt_irrefl _ this

/-- **The conditional limit of the routing statistic is not a.e. constant** (1 ≤ k < N, d ≥ 1). -/
theorem sr_condMean_not_ae_const {k : ℕ} (hk1 : 1 ≤ k) (hkN : k < N) (e0 : Fin N) (hd : 0 < d) :
    ¬ ∃ c : ℝ, ∀ᵐ R ∂(stdG (Fin N × Fin d)), condMean (srStat k e0) R = c := by
  rintro ⟨c, hc⟩
  have := openPos_stdG (Fin N × Fin d)
  have h1 := eq_of_ae_const_continuousAt hc (continuousAt_srCond e0 hd _ fun x hx => loc_rStar hk1 e0 hd x hx)
  have h2 := eq_of_ae_const_continuousAt hc
    (continuousAt_srCond e0 hd _ fun x hx => loc_rStar2 (by omega) e0 hd x hx)
  rw [sr_condMean_star hk1 e0 hd] at h1
  rw [sr_condMean_star2 (by omega) e0 hd] at h2
  linarith

lemma srLaw_lim_set (m : ℕ) {k : ℕ} (e0 : Fin N) (c ε : ℝ) :
    srLaw N d m {w | ε ≤ |condMean (srStat k e0) w.1 - c|}
      = (stdG (Fin N × Fin d)) {R | ε ≤ |condMean (srStat k e0) R - c|} := by
  have hS : MeasurableSet {R : Fin N × Fin d → ℝ | ε ≤ |condMean (srStat k e0) R - c|} :=
    measurableSet_le measurable_const
      (((measurable_condMean (measurable_srStat k e0)).sub measurable_const).abs)
  have hset : {w : (Fin N × Fin d → ℝ) × (Fin m → Fin d → ℝ) | ε ≤ |condMean (srStat k e0) w.1 - c|}
      = {R | ε ≤ |condMean (srStat k e0) R - c|} ×ˢ Set.univ := by
    ext w
    simp
  rw [srLaw, hset, Measure.prod_prod, measure_univ, mul_one]

/-- **No deterministic limit (shared router, fixed N, growing token count).** For 1 ≤ k < N the token average of the
    routing statistic converges in probability to NO constant: its limit is the non-constant random variable
    E_x[srStat | R]. -/
theorem sr_no_deterministic_limit {k : ℕ} (hk1 : 1 ≤ k) (hkN : k < N) (e0 : Fin N) (hd : 0 < d) :
    ¬ ∃ c : ℝ, ∀ ε > 0, Tendsto (fun m => srLaw N d m {w | ε ≤ |srAvg (srStat k e0) w - c|}) atTop (𝓝 0) := by
  rintro ⟨c, hc⟩
  refine sr_condMean_not_ae_const hk1 hkN e0 hd ⟨c, ?_⟩
  have hnull : ∀ ε > 0, (stdG (Fin N × Fin d)) {R | 2 * ε ≤ |condMean (srStat k e0) R - c|} = 0 := by
    intro ε hε
    have h1 : Tendsto (fun m : ℕ => srLaw N d m {w | ε ≤ |srAvg (srStat k e0) w - condMean (srStat k e0) w.1|})
        atTop (𝓝 0) := by
      have hb : Tendsto (fun m : ℕ => ENNReal.ofReal (1 ^ 2 / (m * ε ^ 2))) atTop (𝓝 0) := by
        rw [← ENNReal.ofReal_zero]
        refine ENNReal.tendsto_ofReal ?_
        have e : (fun m : ℕ => (1 : ℝ) ^ 2 / (m * ε ^ 2)) = fun m : ℕ => (1 / ε ^ 2) / m := by
          funext m
          ring
        rw [e]
        exact tendsto_const_div_atTop_nhds_zero_nat _
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hb (Eventually.of_forall fun _ => zero_le)
        ?_
      filter_upwards [eventually_gt_atTop 0] with m hm
      exact sr_cond_limit (measurable_srStat k e0) (srStat_bound k e0) hm hε
    have h2 := hc ε hε
    have hbound : ∀ᶠ m in atTop,
        (stdG (Fin N × Fin d)) {R | 2 * ε ≤ |condMean (srStat k e0) R - c|}
          ≤ srLaw N d m {w | ε ≤ |srAvg (srStat k e0) w - condMean (srStat k e0) w.1|}
            + srLaw N d m {w | ε ≤ |srAvg (srStat k e0) w - c|} := by
      refine Eventually.of_forall fun m => ?_
      rw [← srLaw_lim_set m e0 c (2 * ε)]
      refine le_trans (measure_mono ?_) (measure_union_le _ _)
      intro w hw
      simp only [Set.mem_setOf_eq, Set.mem_union] at hw ⊢
      by_contra hcon
      push Not at hcon
      have h3 := abs_sub_le (condMean (srStat k e0) w.1) (srAvg (srStat k e0) w) c
      have h4 := abs_sub_comm (condMean (srStat k e0) w.1) (srAvg (srStat k e0) w)
      linarith [hcon.1, hcon.2]
    have hlim := le_of_tendsto_of_tendsto tendsto_const_nhds (h1.add h2) hbound
    simpa using hlim
  have hunion : {R : Fin N × Fin d → ℝ | ¬ condMean (srStat k e0) R = c}
      ⊆ ⋃ n : ℕ, {R | 2 * (1 / (2 * ((n : ℝ) + 1))) ≤ |condMean (srStat k e0) R - c|} := by
    intro R hR
    simp only [Set.mem_setOf_eq, Set.mem_iUnion] at hR ⊢
    have hpos : 0 < |condMean (srStat k e0) R - c| := abs_pos.2 (sub_ne_zero.2 hR)
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt hpos
    exact ⟨n, by
      have : 2 * (1 / (2 * ((n : ℝ) + 1))) = 1 / ((n : ℝ) + 1) := by field_simp
      rw [this]
      exact hn.le⟩
  rw [ae_iff]
  refine measure_mono_null hunion (measure_iUnion_null fun n => hnull _ ?_)
  positivity

end TensorEngine.Blocks
