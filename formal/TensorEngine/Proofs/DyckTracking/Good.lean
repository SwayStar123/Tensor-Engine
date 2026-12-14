/- P483 §14, P484 §13: the good event of a sample and its probability. A record with leverage at most one half at
   every prefix step lies on the stopped event of the integrated energy moments. -/
import TensorEngine.Proofs.DyckTracking.Moment
import TensorEngine.Proofs.DyckTracking.FitAssemble

open MeasureTheory Finset Real
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {R : ℝ} {U : Usage C M}

/-- Every prefix step of a sample has leverage at most one half. -/
def LevOk (tt : ℕ → ℕ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ j, proj x.prev (tt k) j j ≤ 1/2) ∧ LevOk tt x.prev

/-- A record with leverage at most one half at every prefix step is on the stopped event of its constants. -/
lemma Record.mem_stopped {B : ℕ → ℝ} {c : ℕ → ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} :
    ∀ {k} (x : Sample U K R k), Record B c ε ρ tt x → LevOk tt x →
      x.e ∈ stopped x.i tt (fun j => B j * ρ ^ c j) (fun j => B j * ρ ^ c j) k
  | 0, _, _, _ => Set.mem_univ _
  | k+1, x, h, hl => ⟨Record.mem_stopped x.prev h.prev hl.2, hl.1, h.step.slope_ctl, h.step.scale_ctl⟩

/-- An empirical Gram value of zero gives zero leverage. -/
lemma proj_le_half_of_zero {y : Sample U K R k} {t : ℕ} (hz : empiricalD y t = 0) (j) : proj y t j j ≤ 1/2 := by
  rw [proj_D, hz, mul_zero, div_zero]
  norm_num

/-- The record of a step gives leverage at most one half: a dead feature has empirical Gram zero, a live one has the
Gram floor `1/ρ` and the width condition `16 B ρ^(c+2) <= width`. -/
lemma StepRecord.lev (h : Admissible U K) {t : ℕ} (hk : k < K) (ht : Link U k t) {B ε ρ : ℝ} {c : ℕ}
    {y : Sample U K R k} (hsz : size U K y.i.val ≤ ρ) (hρ : 1 ≤ ρ) (hr : StepRecord B c ε ρ t y)
    (hdead : U.Opp t k → pivot U y.i.val t = 0 → empiricalD y t = 0) (hε : B * ρ ^ c * ε ≤ 1 / (2 * ρ))
    (hw : 16 * (B * ρ ^ (c + 2)) ≤ width y.i (U.skeleton.outputClass k)) (j) : proj y t j j ≤ 1/2 := by
  rcases ht with ⟨he, -⟩ | hopp
  · exact proj_le_half_of_zero (by simp [empiricalD, emp, feature_first he, winAvg]) j
  have htk := hopp.1
  rcases (h.pivot_nonneg (htk.trans hk) y.i.val).lt_or_eq with hP | hP
  · have hρ0 : 0 < ρ := zero_lt_one.trans_le hρ
    have hl : 1 / ρ ≤ pop y.i fun u => feature U k t u ^ 2 := by
      rw [opp_gram hopp h hk y.i, div_le_iff₀ hρ0, mul_comm]
      exact (one_le_size_mul_pivot (htk.trans hk) hP).trans (mul_le_mul_of_nonneg_right hsz hP.le)
    have e : (1 / ρ / 2) ^ 2 * (16 * (B * ρ ^ (c + 2))) = 4 * (B * ρ ^ c) := by
      field_simp
      ring
    refine hr.half (one_div_pos.mpr hρ0) hl (hε.trans_eq (by field_simp)) ?_ j
    exact e.symm.le.trans (mul_le_mul_of_nonneg_left hw (by positivity))
  · exact proj_le_half_of_zero (hdead hopp hP.symm) j

/-- One step of the failure recursion: the new events fail with fibre probability at most `b` over the seeds on which
the earlier events and the checks `Pre` of the prefix hold, and `Pre` fails on the earlier good event with probability
at most `c`. -/
lemma seedLaw_step (i : Region U K R) {Gd Pre : Set (StageSeed i k)} {New : Set (StageSeed i (k+1))}
    (hGd : MeasurableSet Gd) (hPre : MeasurableSet Pre) (hNew : MeasurableSet New) {b c : ℝ≥0∞}
    (hb : ∀ e ∈ Gd ∩ Pre, stdPi (Width i.val) {z | snocCol (e, z) ∈ Newᶜ} ≤ b)
    (hc : seedLaw i k (Gd ∩ Preᶜ) ≤ c) :
    seedLaw i (k+1) (initCol ⁻¹' (Gd ∩ Pre) ∩ New)ᶜ ≤ seedLaw i k Gdᶜ + c + b := by
  have hD : MeasurableSet (initCol ⁻¹' (Gd ∩ Pre) ∩ New)ᶜ :=
    (((measurable_initCol _ _) (hGd.inter hPre)).inter hNew).compl
  have h1 := seedLaw_cond i hD (Gd ∩ Pre) (b := b) fun e he => by
    refine le_trans (measure_mono fun z hz => ?_) (hb e he)
    simp only [Set.mem_setOf_eq, Set.mem_compl_iff, Set.mem_inter_iff, Set.mem_preimage, initCol_snocCol] at hz ⊢
    exact fun hn => hz ⟨he, hn⟩
  have h2 : seedLaw i k (Gd ∩ Pre)ᶜ ≤ seedLaw i k Gdᶜ + c := by
    refine le_trans (measure_mono fun e he => ?_) ((measure_union_le _ _).trans (add_le_add le_rfl hc))
    by_cases hg : e ∈ Gd
    · exact Or.inr ⟨hg, fun hp => he ⟨hg, hp⟩⟩
    · exact Or.inl hg
  calc _ ≤ seedLaw i k (Gd ∩ Pre)ᶜ + b := h1
    _ ≤ seedLaw i k Gdᶜ + c + b := add_le_add h2 le_rfl

end TensorEngine.DyckTracking
