-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankEvents
import TensorEngine.Proofs.ParamControlled.Clamp
import TensorEngine.Proofs.Programs.General.X.MRowCvp

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- Uniform off-rank control of the deviation of an arbitrary resampled statistic. -/
def UniformOff (k : ℕ) (X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ) (c : ℝ) : Prop :=
  ∀ ε > 0, ∃ δ > 0, ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ θ, ‖θ - e.center‖ < δ → ∀ n ≥ 1,
    Limits.weightLaw n k ({E | ε ≤ |X θ n E - c|} \ resampledRank e θ k n) ≤ C / (n : ℝ≥0∞)^2

/-- Along a sequence tending to the center, an off-rank bound is ordinary inverse-square
convergence under the restricted width laws. -/
lemma UniformOff.along {k : ℕ} {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (h : UniformOff e k X c)
    (hB : ∀ θ n, MeasurableSet (resampledRank e θ k n))
    (θ : ℕ → Fin l → ℝ) (hθ : Tendsto θ atTop (𝓝 e.center)) :
    CvI InvSqRate (fun n => (Limits.weightLaw n k).restrict (resampledRank e (θ n) k n)ᶜ)
      (fun n => X (θ n) n) c := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := h ε hε
  have tail : InvSqRate (fun n => C / (n : ℝ≥0∞)^2) := ⟨C, hC, fun _ _ => le_rfl⟩
  refine rateIdeal_invSqRate.mono_eventually (fun n => ?_) ?_ tail
  · rw [Measure.restrict_apply' (hB (θ n) n).compl]
    exact prob_le_one
  · filter_upwards [hθ.eventually (Metric.ball_mem_nhds _ hδ), eventually_ge_atTop 1] with n hn hn1
    have hnear : ‖θ n - e.center‖ < δ := by simpa only [Metric.mem_ball, dist_eq_norm] using hn
    rw [Measure.restrict_apply' (hB (θ n) n).compl]
    exact hb (θ n) hnear n hn1

/-- A diagonal selection recovers a common radius and bound from all convergent parameter sequences. -/
lemma UniformOff.of_along {k : ℕ} {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (hB : ∀ θ n, MeasurableSet (resampledRank e θ k n))
    (h : ∀ θ : ℕ → Fin l → ℝ, Tendsto θ atTop (𝓝 e.center) →
      CvI InvSqRate (fun n => (Limits.weightLaw n k).restrict (resampledRank e (θ n) k n)ᶜ)
        (fun n => X (θ n) n) c) :
    UniformOff e k X c := by
  classical
  intro ε hε
  let mass (y : Fin l → ℝ) (n : ℕ) :=
    Limits.weightLaw n k ({E | ε ≤ |X y n E - c|} \ resampledRank e y k n)
  by_contra hfail
  have pick (j : ℕ) : ∃ y : (Fin l → ℝ) × ℕ,
      ‖y.1 - e.center‖ < 1 / ((j : ℝ) + 1) ∧ 1 ≤ y.2 ∧
      ((j : ℝ≥0∞) + 1)^2 / (y.2 : ℝ≥0∞)^2 < mass y.1 y.2 := by
    by_contra hnone
    apply hfail
    refine ⟨1 / ((j : ℝ) + 1), by positivity, ((j : ℝ≥0∞) + 1)^2, by simp, ?_⟩
    intro y hy n hn
    exact le_of_not_gt (fun hbad => hnone ⟨(y,n), hy, hn, hbad⟩)
  choose bad hbad using pick
  have hj_lt (j : ℕ) : j < (bad j).2 := by
    by_contra hj
    have hc : ((bad j).2 : ℝ≥0∞) ≤ (j : ℝ≥0∞) + 1 :=
      (Nat.cast_le.mpr (Nat.le_of_not_gt hj)).trans le_self_add
    have hpow := pow_le_pow_left' hc 2
    have hn : ((bad j).2 : ℝ≥0∞)^2 ≠ 0 := by
      have := (hbad j).2.1
      positivity
    have hratio : 1 ≤ ((j : ℝ≥0∞)+1)^2 / ((bad j).2 : ℝ≥0∞)^2 := by
      exact (ENNReal.le_div_iff_mul_le (Or.inl hn) (Or.inl (by simp))).2 (by simpa using hpow)
    exact not_lt_of_ge (show mass (bad j).1 (bad j).2 ≤ 1 from prob_le_one)
      (hratio.trans_lt (hbad j).2.2)
  let S (n : ℕ) := (Finset.range n).filter (fun j => (bad j).2 = n)
  let θ (n : ℕ) : Fin l → ℝ := if hx : (S n).Nonempty then (bad ((S n).max' hx)).1 else e.center
  have hθ : Tendsto θ atTop (𝓝 e.center) := by
    rw [Metric.tendsto_atTop]
    intro d hd
    obtain ⟨J, hJ⟩ :=
      eventually_atTop.1 ((tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).eventually_lt_const hd)
    use (∑ j ∈ Finset.range J, (bad j).2) + 1
    intro n hn
    rw [dist_eq_norm]
    by_cases hs : (S n).Nonempty
    · let j := (S n).max' hs
      have hj : (bad j).2 = n := (Finset.mem_filter.mp (Finset.max'_mem (S n) hs)).2
      have hj' : J ≤ j := by
        by_contra hlt
        have hjmem : j ∈ Finset.range J := Finset.mem_range.2 (lt_of_not_ge hlt)
        have hle := Finset.single_le_sum (f := fun j => (bad j).2) (fun _ _ => Nat.zero_le _) hjmem
        omega
      have hnear := (hbad j).1.trans (hJ j hj')
      simpa only [θ, dite_eq_left hs] using hnear
    · simpa only [θ, dite_eq_right hs, sub_self, norm_zero] using hd
  obtain ⟨C, hC, hbound⟩ := h θ hθ ε hε
  obtain ⟨j, hj⟩ := exists_nat_gt C.toReal
  let n := (bad j).2
  have hmem : j ∈ S n := Finset.mem_filter.2 ⟨Finset.mem_range.2 (hj_lt j), rfl⟩
  let b := (S n).max' ⟨j, hmem⟩
  have hjb : j ≤ b := Finset.le_max' _ _ hmem
  have hb : (bad b).2 = n :=
    (Finset.mem_filter.1 (Finset.max'_mem _ ⟨j, hmem⟩)).2
  have hθn : θ n = (bad b).1 := dite_eq_left ⟨j, hmem⟩
  have hnb := hbound n (hbad j).2.1
  change ((Limits.weightLaw n k).restrict (resampledRank e (θ n) k n)ᶜ)
    {E | ε ≤ |X (θ n) n E - c|} ≤ C / (n : ℝ≥0∞)^2 at hnb
  rw [Measure.restrict_apply' (hB (θ n) n).compl, hθn] at hnb
  have hsmall : C ≤ ((b : ℝ≥0∞)+1)^2 := by
    have hCj : C ≤ (j : ℝ≥0∞) := by
      have hle := ENNReal.ofReal_le_ofReal hj.le
      simpa [ENNReal.ofReal_toReal hC] using hle
    have h1 : (1 : ℝ≥0∞) ≤ (b : ℝ≥0∞) + 1 := le_add_of_nonneg_left bot_le
    calc
      C ≤ (j : ℝ≥0∞) := hCj
      _ ≤ (b : ℝ≥0∞) := Nat.cast_le.2 hjb
      _ ≤ (b : ℝ≥0∞) + 1 := le_self_add
      _ = 1 * ((b : ℝ≥0∞) + 1) := by simp
      _ ≤ ((b : ℝ≥0∞)+1)^2 := by rw [pow_two]; gcongr
  have hlarge : ((b : ℝ≥0∞)+1)^2 / (n : ℝ≥0∞)^2 < mass (bad b).1 n := by
    simpa only [hb] using (hbad b).2.2
  exact (not_lt_of_ge ((show mass (bad b).1 n ≤ C / (n : ℝ≥0∞)^2 from hnb).trans
    (ENNReal.div_le_div_right hsmall _))) hlarge

/-- The shared rate-ideal Cholesky calculus applies on the rank-good restricted law. -/
lemma uniformOff_cholRec {k a : ℕ}
    (G : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℕ → ℕ → ℝ) (G₀ : ℕ → ℕ → ℝ)
    (hB : ∀ θ n, MeasurableSet (resampledRank e θ k n))
    (hG : ∀ u v, UniformOff e k (fun θ n E => G θ n E u v) (G₀ u v))
    (hZ : ∀ u < a, cls e.mat e.tr u = cls e.mat e.tr a → cholRec (cls e.mat e.tr) G₀ u u = 0 →
      ∀ θ n E, E ∉ resampledRank e θ k n → cholRec (cls e.mat e.tr) (G θ n E) u u = 0)
    (t : ℕ) :
    UniformOff e k (fun θ n E => cholRec (cls e.mat e.tr) (G θ n E) a t)
      (cholRec (cls e.mat e.tr) G₀ a t) := by
  refine UniformOff.of_along e hB fun θ hθ => ?_
  refine cholRec_cvI_deg (cls e.mat e.tr) rateIdeal_invSqRate
    (μ := fun n => (Limits.weightLaw n k).restrict (resampledRank e (θ n) k n)ᶜ)
    (fun n E => G (θ n) n E) G₀
    (fun u v => UniformOff.along e (hG u v) hB θ hθ) a (fun u hu hc => ?_) t
  by_cases hz : cholRec (cls e.mat e.tr) G₀ u u = 0
  · right
    refine rateIdeal_invSqRate.of_eq_zero fun n => ?_
    have hs : {E | cholRec (cls e.mat e.tr) (G (θ n) n E) u u ≠ 0} ∩
        (resampledRank e (θ n) k n)ᶜ = ∅ := by
      exact Set.eq_empty_iff_forall_notMem.mpr fun E hE => hE.1 (hZ u hu hc hz (θ n) n E hE.2)
    rw [Measure.restrict_apply' (hB (θ n) n).compl, hs, measure_empty]
  · exact Or.inl hz

/-- Uniform deviation of the resampled parameter array at a fixed prefix. -/
def UniformStageOff (k : ℕ) : Prop :=
  UniformOff e k
    (fun θ _ E => ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k E - e.limit.star k‖) 0

/-- The parameters at the empty prefix are deterministic and identical. -/
lemma uniformStageOff_zero : UniformStageOff e 0 := by
  intro ε hε
  refine ⟨1, zero_lt_one, 0, by simp, ?_⟩
  intro θ _ n _
  have hab (E : Fin n → Fin 0 → ℝ) :
      thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K 0 E = e.limit.star 0 :=
    funext fun i => i.elim0
  simp only [hab, sub_self, norm_zero, abs_zero, hε.not_ge, Set.ofPred_false, Set.empty_sdiff, measure_empty]
  exact bot_le

/-- The regularity interface for the starred row with a jointly varying external parameter. -/
structure ExtStageLocReg (r : ℝ) (k : ℕ) : Prop where
  state : ∀ (s : Fin k) (q : Fin 2),
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      stG e.mat e.tr e.σ (e.atParam (clampBox e.center r v.2)).φ k v.1 ξ s q)
      (e.limit.star k, e.center)
  input : ∀ a ≤ k,
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      let p := e.atParam (clampBox e.center r v.2)
      inpM e.σ p.φ v.1 k a (zG e.mat e.tr e.σ p.φ k v.1 ξ))
      (e.limit.star k, e.center)
  moment :
    LocReg (fun (v : ParG k × (Fin l → ℝ)) ξ =>
      let p := e.atParam (clampBox e.center r v.2)
      p.ψ k (fun b => pg v.1 4 b b) (zG e.mat e.tr e.σ p.φ k v.1 ξ))
      (e.limit.star k, e.center)

/-- Extend the shared row regularity calculus from the stored slots to the joint parameter. -/
lemma extStageLocReg_of_local (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    (hg : GlobalNear e r) {k : ℕ} (hk : k < e.K) : ExtStageLocReg e r k := by
  sorry

/-- Control one slot of the added row by the regular LLN and stabilized pivots. -/
lemma uniformStageOff_newRow_of_locReg (he : ExtLocal e) {r : ℝ} (hr : 0 < r)
    {k : ℕ} (hk : k < e.K) (hreg : ExtStageLocReg e r k) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  sorry

/-- Control one slot of the added row by the regular LLN and stabilized pivots. -/
lemma uniformStageOff_newRow (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    {k : ℕ} (hk : k < e.K) (hh : UniformStageOff e k) (t : Fin (k+1)) (q : Fin 5) :
    UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q) := by
  exact uniformStageOff_newRow_of_locReg e he hr hk (extStageLocReg_of_local e he hr hg hk) hh t q

/-- Bad rank in the first k columns remains bad after a new column is appended. -/
lemma resampledRank_init_subset (θ : Fin l → ℝ) (k n : ℕ) :
    (initCol : (Fin n → Fin (k+1) → ℝ) → Fin n → Fin k → ℝ) ⁻¹' resampledRank e θ k n ⊆
      resampledRank e θ (k+1) n := by
  rintro E ⟨a, hl, hzero, hp⟩
  refine ⟨Fin.castSucc a, hl, hzero, ?_⟩
  exact (growP_oldM _ _ a a 0).trans_ne hp

/-- An off-rank bound at the old prefix transports through column deletion. -/
lemma uniformOff_init {k : ℕ} {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (h : UniformOff e k X c) :
    UniformOff e (k+1) (fun θ n E => X θ n (initCol E)) c := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := h ε hε
  refine ⟨δ, hδ, C, hC, fun θ hθ n hn => ?_⟩
  let A : Set (Fin n → Fin k → ℝ) := {E | ε ≤ |X θ n E - c|} \ resampledRank e θ k n
  have hsub : ({E | ε ≤ |X θ n (initCol E) - c|} \ resampledRank e θ (k+1) n) ⊆ initCol ⁻¹' A :=
    fun _ hE => ⟨hE.1, fun hbad => hE.2 (resampledRank_init_subset e θ k n hbad)⟩
  calc
    _ ≤ Limits.weightLaw n (k+1) (initCol ⁻¹' A) := measure_mono hsub
    _ ≤ ((Limits.weightLaw n (k+1)).map initCol) A :=
      Measure.le_map_apply (measurable_initCol n k).aemeasurable A
    _ ≤ _ := by rw [weightLaw_map_initCol]; exact hb θ hθ n hn

/-- Lift the old parameter block by column deletion and combine it with the new row by finite union. -/
lemma uniformStageOff_grow {k : ℕ}
    (hh : UniformOff e (k+1)
      (fun θ _ E => ‖thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E) -
        e.limit.star k‖) 0)
    (hrow : ∀ t q, UniformOff e (k+1)
      (fun θ _ E => newRowHat e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k
        (thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K k (initCol E)) E t q)
      (newRowStar e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K k (e.limit.star k) t q)) :
    UniformStageOff e (k+1) := by
  sorry

lemma uniform_stage_off_rank (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (k : ℕ) (hk : k ≤ e.K) : UniformStageOff e k := by
  induction k with
  | zero => exact uniformStageOff_zero e
  | succ k ih =>
    have hp := ih (Nat.le_of_succ_le hk)
    exact uniformStageOff_grow e (uniformOff_init e hp) (uniformStageOff_newRow e he hr hg hk hp)

/-- The final readout adds the terminal moment by the regular LLN. -/
lemma uniform_readout_of_stage (he : ExtLocal e) {r : ℝ} (hr : 0 < r) (hg : GlobalNear e r)
    (hs : UniformStageOff e e.K) (f : e.Test) (hf : e.LocalTest f) :
    UniformOff e e.K (fun θ n E => resampledAverage e f θ n E) (e.expect f) := by
  sorry

end TensorEngine.Programs.GenX.ParamControlled
