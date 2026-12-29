/- Compactly supported smooth densities: use the forward formula to see the paths and the
   inverse formula to pass to Borel gates. -/
import TensorEngine.Proofs.DyckTracking.PathIntegral
import TensorEngine.Proofs.DyckTracking.PathMollify

open Finset MeasureTheory Metric Filter
open scoped ContDiff Topology

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback BorelFeedback.VarDim Programs

variable {K L M : ℕ} {C : Type} {U : Usage C M 0} {B : Table L} {d : Row K}
  {R : Row K →L[ℝ] Row K} {g : ℕ → Row K → ℝ} {q : Row K → ℝ} {α : List (Fin L)} {p : Knobs L}

/-- The next input integrated against the shifted weight on the full hat space. -/
def mean (U : Usage C M 0) (B : Table L) (d : Row K) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (q : Row K → ℝ) (p : Knobs L) : ℝ :=
  ∫ z, g K (R z) * q (z - drift U B d R g p z)

private lemma meas_drift (hg : ∀ j ≤ K, Measurable (fun z => g j (R z))) (p : Knobs L) :
    Measurable (drift U B d R g p) := by
  have hl (l : Fin L) : Measurable (fun z => field U B g l (R z)) := by
    refine measurable_pi_iff.mpr fun j => Finset.measurable_sum _ fun r hr => measurable_const.mul ?_
    exact hg r ((U.mem_partners.mp hr).1.trans j.isLt).le
  exact measurable_const.add (Finset.measurable_sum _ fun l _ => (hl l).const_smul (p.2 l))

/-- Change-of-variables identity for the forward recursion with Borel gates and a measurable weight. -/
lemma mean_eq (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : ∀ j ≤ K, Measurable (fun z => g j (R z))) (hq : Measurable q) (p : Knobs L) :
    mean U B d R g q p = ∫ x, g K (R (forward (drift U B d R g p) x K)) * q x := by
  let f := drift U B d R g p
  have hm : Measurable f := meas_drift hg _
  have hs : StrictPast f := strict_drift hc hr p
  have hx (n) : Measurable (fun x => forward f x n) := by
    induction n with
    | zero => exact measurable_id
    | succ n ih => exact measurable_id.add (hm.comp ih)
  let F (x) := g K (R (forward f x K)) * q x
  have hF : Measurable F := ((hg K le_rfl).comp (hx K)).mul hq
  have h := hs.preserve hm
  change _ = ∫ x, F x
  calc _ = ∫ z, F (z - f z) := integral_congr_ae (ae_of_all _ fun z => by
          simp only [F, hs.forward_sub]
          rfl)
    _ = ∫ x, F x ∂(volume.map fun z => z - f z) := (integral_map h.measurable.aemeasurable
          hF.aestronglyMeasurable).symm
    _ = _ := by rw [h.map_eq]

private lemma compact_vanish (hc : Compatible U B d R g) (hr : Reads U g)
    (hg : ∀ j ≤ K, ContDiff ℝ ∞ (g j)) (hq : ContDiff ℝ ∞ q) (hs : HasCompactSupport q)
    (hn : ¬ ∃ ls, Path U B d K ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i) :
    response α (mean U B d R g q) p = 0 := by
  let Z (w : Knobs L × Row K) := R (forward (drift U B d R g w.1) w.2 K)
  let F (w : Knobs L × Row K) := g K (Z w) * q w.2
  have hz : ContDiff ℝ ∞ Z := R.contDiff.comp (smooth_forward U B d R hg K)
  have hF : ContDiff ℝ ∞ F := ((hg K le_rfl).comp hz).mul (hq.comp contDiff_snd)
  obtain ⟨b,hb⟩ := hs.isCompact.isBounded.subset_closedBall (0 : Row K)
  let D := closedBall (0 : Row K) b
  let μ := (volume : Measure (Row K)).restrict D
  have : IsFiniteMeasure μ := isFiniteMeasure_restrict.mpr (isCompact_closedBall (0 : Row K) b).measure_lt_top.ne
  have hb' : ∀ᵐ x ∂μ, ‖id x‖ ≤ b :=
    (ae_restrict_mem measurableSet_closedBall).mono fun x hx => by simpa using hx
  have he : mean U B d R g q = fun t => ∫ x, F (t,id x) ∂μ := by
    funext t
    rw [mean_eq hc hr (fun j hj => (hg j hj).continuous.measurable.comp R.measurable) hq.continuous.measurable]
    refine (setIntegral_eq_integral_of_forall_compl_eq_zero (s := D) ?_).symm
    intro x hx
    have h0 : q x = 0 := by
      by_contra hne
      exact hx (hb (subset_tsupport _ (Function.mem_support.mpr hne)))
    exact mul_eq_zero_of_right _ h0
  rw [he, response, mixed_integral hF measurable_id hb']
  refine integral_eq_zero_of_ae (ae_of_all _ fun x => ?_)
  beta_reduce
  rw [← mixed_data]
  have hx : ContDiff ℝ ∞ (fun t => Z (t,x)) := hz.comp (contDiff_id.prodMk contDiff_const)
  have h0 : response α (fun t => g K (Z (t,x))) p = 0 := by
    by_contra hne
    exact hn (path_of_response_ne hx hg hr (x := R x) (fun t => smooth_fixed hc hr hg t x) le_rfl hne)
  change mixed _ (fun t => g K (Z (t,x)) * q x) p = 0
  rw [mixed_mul_const (f := fun t => g K (Z (t,x))) ((hg K le_rfl).comp hx), ← response, h0, zero_mul]

/-- At fixed z the inverse integrand is smooth in the parameters and in this finite tuple. -/
abbrev Data (K L : ℕ) := Row K × ℝ × (Fin L → Row K)

def encode (U : Usage C M 0) (B : Table L) (R : Row K →L[ℝ] Row K)
    (g : ℕ → Row K → ℝ) (z : Row K) : Data K L := (z, g K (R z), fun l => field U B g l (R z))

private def amount (d : Row K) (w : Knobs L × Data K L) :=
  w.1.1 • d + ∑ l, w.1.2 l • w.2.2.2 l

def integrand (d : Row K) (q : Row K → ℝ) (w : Knobs L × Data K L) :=
  w.2.2.1 * q (w.2.1 - amount d w)

private lemma smooth_amount (d : Row K) : ContDiff ℝ ∞ (amount (L := L) d) := by
  unfold amount
  fun_prop

lemma smooth_integrand (hq : ContDiff ℝ ∞ q) (d : Row K) :
    ContDiff ℝ ∞ (integrand (L := L) d q) :=
  contDiff_snd.snd.fst.mul (hq.comp (contDiff_snd.fst.sub (smooth_amount d)))

lemma meas_encode (hg : ∀ j ≤ K, Measurable (fun z => g j (R z))) :
    Measurable (encode U B R g) := by
  refine measurable_id.prodMk ((hg K le_rfl).prodMk (measurable_pi_iff.mpr fun l =>
    measurable_pi_iff.mpr fun j => Finset.measurable_sum _ fun r hr => measurable_const.mul ?_))
  exact hg r ((U.mem_partners.mp hr).1.trans j.isLt).le

private lemma encode_tendsto {a : ℕ → ℕ → Row K → ℝ}
    (ht : ∀ j ≤ K, ∀ᵐ z ∂volume, Tendsto (fun n => a n j (R z)) atTop (𝓝 (g j (R z)))) :
    ∀ᵐ z ∂volume, Tendsto (fun n => encode U B R (a n) z) atTop (𝓝 (encode U B R g z)) := by
  have he : ∀ᵐ z ∂volume, ∀ j ≤ K, Tendsto (fun n => a n j (R z)) atTop (𝓝 (g j (R z))) :=
    ae_all_iff.mpr fun j => ae_all_iff.mpr (ht j)
  filter_upwards [he] with z hz
  refine tendsto_const_nhds.prodMk_nhds ((hz K le_rfl).prodMk_nhds (tendsto_pi_nhds.mpr fun l =>
    tendsto_pi_nhds.mpr fun j => tendsto_finsetSum _ fun r hr => ?_))
  exact tendsto_const_nhds.mul (hz r ((U.mem_partners.mp hr).1.trans j.isLt).le)

variable {ι : Type} {a : ι → ℕ → Row K → ℝ}

private def Local (R : Row K →L[ℝ] Row K) (a : ι → ℕ → Row K → ℝ) : Prop :=
  ∀ b : ℝ, ∃ A : ℝ, 0 ≤ A ∧ ∀ n j, j ≤ K → ∀ z, ‖z‖ ≤ b → |a n j (R z)| ≤ A

private lemma encode_bound (U : Usage C M 0) (B : Table L) (ha : Local R a) (b : ℝ) :
    ∃ T : ℝ, ∀ n z, ‖z‖ ≤ b → ‖encode U B R (a n) z‖ ≤ T := by
  obtain ⟨A,hA,h⟩ := ha b
  let T (l : Fin L) (j : Fin K) := ∑ r ∈ U.partners j, |B l j r| * A
  have hn (l j) : 0 ≤ T l j := sum_nonneg fun _ _ => mul_nonneg (abs_nonneg _) hA
  let W := ∑ l, ∑ j, T l j
  have hW : 0 ≤ W := sum_nonneg fun _ _ => sum_nonneg fun _ _ => hn _ _
  refine ⟨max b (max A W), fun n z hz => ?_⟩
  have he : ‖fun l => field U B (a n) l (R z)‖ ≤ W := by
    refine (pi_norm_le_iff_of_nonneg hW).mpr fun l => (pi_norm_le_iff_of_nonneg hW).mpr fun j => ?_
    rw [Real.norm_eq_abs]
    refine (abs_sum_le_sum_abs _ _).trans (le_trans ?_ (show T l j ≤ W from
      (single_le_sum (f := T l) (fun _ _ => hn _ _) (mem_univ j)).trans
        (single_le_sum (f := fun i => ∑ j, T i j) (fun _ _ => sum_nonneg fun _ _ => hn _ _) (mem_univ l))))
    exact sum_le_sum fun r hr => by
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (h n r ((U.mem_partners.mp hr).1.trans j.isLt).le z hz) (abs_nonneg _)
  exact max_le_max hz (max_le_max (h n K le_rfl z hz) he)

private lemma forward_bound (U : Usage C M 0) (B : Table L) (d : Row K)
    (ha : Local R a) (b c : ℝ) (k : ℕ) :
    ∃ T : ℝ, ∀ n p x, ‖p‖ ≤ c → ‖x‖ ≤ b → ‖forward (drift U B d R (a n) p) x k‖ ≤ T := by
  induction k with
  | zero => exact ⟨b,fun _ _ _ _ hx => hx⟩
  | succ k ih =>
    obtain ⟨D,hD⟩ := ih
    obtain ⟨A,hA⟩ := encode_bound U B ha D
    obtain ⟨T,hT⟩ := ((isCompact_closedBall (0 : Knobs L) c).prod (isCompact_closedBall (0 : Data K L) A)
      ).exists_bound_of_continuousOn (smooth_amount d).continuous.continuousOn
    refine ⟨b+T, fun n p x hp hx => ?_⟩
    rw [forward]
    refine (norm_add_le _ _).trans (add_le_add hx ?_)
    exact hT (p,encode U B R (a n) (forward (drift U B d R (a n) p) x k))
      ⟨by simpa using hp, by simpa using hA n _ (hD n p x hp hx)⟩

private lemma mean_local (ha : Local R a) (hc : ∀ n, Compatible U B d R (a n)) (hr : ∀ n, Reads U (a n))
    (hs : HasCompactSupport q) (p : Knobs L) :
    ∃ T : ℝ, ∀ n, mean U B d R (a n) q =ᶠ[𝓝 p] fun t =>
      ∫ z in closedBall (0 : Row K) T, integrand d q (t,encode U B R (a n) z) := by
  obtain ⟨b,hb⟩ := hs.isCompact.isBounded.subset_closedBall (0 : Row K)
  obtain ⟨T,hT⟩ := forward_bound U B d ha b (‖p‖+1) K
  refine ⟨T, fun n => ?_⟩
  filter_upwards [ball_mem_nhds p one_pos] with t ht
  have htp : ‖t‖ ≤ ‖p‖+1 := by
    have hh := mem_ball.mp ht
    rw [dist_eq_norm] at hh
    linarith [norm_sub_norm_le t p]
  refine (setIntegral_eq_integral_of_forall_compl_eq_zero
    (f := fun z => integrand d q (t,encode U B R (a n) z)) ?_).symm
  intro z hz
  have h0 : q (z - drift U B d R (a n) t z) = 0 := by
    by_contra hne
    have hm := hb (subset_tsupport _ (Function.mem_support.mpr hne))
    have hb' := hT n t _ htp (by simpa only [mem_closedBall, dist_zero_right] using hm)
    rw [(strict_drift (hc n) (hr n) t).forward_sub] at hb'
    exact hz (by simpa using hb')
  exact mul_eq_zero_of_right _ h0

/-- The jet support rule for Borel gates on any compatible linear support, tested against
any smooth compactly supported hat density. Labels may repeat in both the jet and the path. -/
theorem borel_compact (hc : Compatible U B d R g) (hr : Reads U g) (hg : Regular R g)
    (hq : ContDiff ℝ ∞ q) (hs : HasCompactSupport q)
    (hn : ¬ ∃ ls, Path U B d K ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i) :
    response α (mean U B d R g q) p = 0 := by
  obtain ⟨f,hc',hr',hs',ht,hb⟩ := mollify hc hr hg
  let G : Option ℕ → ℕ → Row K → ℝ := fun n => n.elim g f
  have hcG : ∀ n, Compatible U B d R (G n)
    | none => hc
    | some n => hc' n
  have hrG : ∀ n, Reads U (G n)
    | none => hr
    | some n => hr' n
  have hl : Local R G := by
    intro b
    obtain ⟨A,hA,h⟩ := hg.bound b
    obtain ⟨A',hA',h'⟩ := hb b
    refine ⟨max A A', hA.trans (le_max_left _ _), ?_⟩
    exact fun n j hj z hz => by
      cases n with
      | none => exact (h j hj z hz).trans (le_max_left _ _)
      | some n => exact (h' n j hj z hz).trans (le_max_right _ _)
  obtain ⟨T,hT⟩ := mean_local hl hcG hrG hs p
  let μ := (volume : Measure (Row K)).restrict (closedBall 0 T)
  have : IsFiniteMeasure μ := isFiniteMeasure_restrict.mpr (isCompact_closedBall _ _).measure_lt_top.ne
  obtain ⟨A,hA⟩ := encode_bound U B hl T
  have hB (n) : ∀ᵐ z ∂μ, ‖encode U B R (G n) z‖ ≤ A :=
    (ae_restrict_mem measurableSet_closedBall).mono fun z hz => hA n z (by simpa using hz)
  have hm (n) : Measurable (encode U B R (f n)) :=
    meas_encode fun j hj => (hs' n j hj).continuous.measurable.comp R.measurable
  let vs := source :: α.map axis
  have hlim := mixed_tendsto (μ := μ) (smooth_integrand (L := L) hq d)
    (meas_encode (U := U) (B := B) hg.meas) hm (hB none) (fun n => hB (some n))
    (ae_restrict_of_ae (encode_tendsto ht)) vs p
  refine (mixed_congr (hT none) vs).trans ?_
  refine tendsto_nhds_unique hlim (tendsto_const_nhds.congr (fun n => ?_))
  exact (compact_vanish (hc' n) (hr' n) (hs' n) hq hs hn).symm.trans (mixed_congr (hT (some n)) vs)

end TensorEngine.DyckTracking.PathJet
