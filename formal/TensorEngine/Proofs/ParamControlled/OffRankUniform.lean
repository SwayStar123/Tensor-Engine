-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.OffRankEvents
import TensorEngine.Proofs.ParamControlled.LLNRate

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

/-- The regular LLN transfers uniform off-rank convergence of the parameter to its Gaussian row average. -/
lemma UniformOff.average {V : Type*} [SeminormedAddCommGroup V] {k : ℕ}
    {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → V} {c : V}
    (hx : UniformOff e k (fun θ n E => ‖X θ n E - c‖) 0)
    {F : V → (Fin k → ℝ) → ℝ} (hF : LocReg F c) :
    UniformOff e k (fun θ n E => (∑ i, F (X θ n E) (E i)) / n)
      (∫ ξ, F c ξ ∂(stdPi k)) := by
  intro ε hε
  obtain ⟨η, hη, D, hD, hlln⟩ := lln_param_reg_off_rank_uniform hF ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := hx η hη
  refine ⟨δ, hδ, C+D, ENNReal.add_ne_top.2 ⟨hC,hD⟩, ?_⟩
  intro θ hθ n hn
  have hc := hb θ hθ n hn
  simp only [sub_zero, abs_of_nonneg (norm_nonneg _)] at hc
  exact (hlln (X θ) (resampledRank e θ k) n hn).trans ((add_le_add hc le_rfl).trans_eq (by rw [ENNReal.add_div]))

/-- Join the resampled parameter with the external parameter without changing the off-rank rate. -/
lemma UniformOff.withCovariate {V : Type*} [SeminormedAddCommGroup V] {k : ℕ}
    {X : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → V} {c : V}
    (hx : UniformOff e k (fun θ n E => ‖X θ n E - c‖) 0) :
    UniformOff e k (fun θ n E => ‖(X θ n E, θ) - (c, e.center)‖) 0 := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := hx ε hε
  refine ⟨min δ ε, lt_min hδ hε, C, hC, fun θ hθ n hn => ?_⟩
  refine (measure_mono ?_).trans (hb θ (lt_of_lt_of_le hθ (min_le_left _ _)) n hn)
  intro E h
  refine ⟨?_, h.2⟩
  have hd : ε ≤ max ‖X θ n E - c‖ ‖θ - e.center‖ := by
    have hh : ε ≤ ‖(X θ n E, θ) - (c, e.center)‖ := by
      simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _)] using h.1
    exact hh
  simpa only [Set.mem_ofPred_eq, sub_zero, abs_of_nonneg (norm_nonneg _)] using
    (le_max_iff.1 hd).resolve_right (not_le_of_gt (hθ.trans_le (min_le_right _ _)))

/-- Shrink the parameter neighborhood to replace a statistic by one equal there. -/
lemma UniformOff.congrNear {k : ℕ}
    {X Y : (Fin l → ℝ) → ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ}
    (hX : UniformOff e k X c) {r : ℝ} (hr : 0 < r)
    (h : ∀ θ, ‖θ - e.center‖ < r → ∀ n E, X θ n E = Y θ n E) :
    UniformOff e k Y c := by
  intro ε hε
  obtain ⟨δ, hδ, C, hC, hb⟩ := hX ε hε
  refine ⟨min δ r, lt_min hδ hr, C, hC, fun θ hθ n hn => ?_⟩
  simp only [← h θ (hθ.trans_le (min_le_right _ _)) n]
  exact hb θ (hθ.trans_le (min_le_left _ _)) n hn

end TensorEngine.Programs.GenX.ParamControlled
