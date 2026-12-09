import TensorEngine.Proofs.VardimRate.BalancedTracking

/-! P71 modes along proportional schedules. The complete rate is the ratio-schedule tail at `w = m`, `s = 2`
    (`feedback_ratio_tail`). -/

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal Rate

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)
  [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include P hρ hn in
/-- Along a positive real-ratio path, class averages have P68's summable deviations. -/
theorem classAverage_complete (c : C) : (classRowModel S T c ρ n).CompleteAverages := by
  have : Nonempty C := ⟨c⟩
  rintro f ⟨Lf, pf, hf⟩ ε hε
  obtain ⟨K, hK, htail⟩ := feedback_ratio_tail S P hf c hρ n (w := fun m => (m : ℝ)) hn hε 2
  refine rateIdeal_invSqRate.mono_eventually (fun m => prob_le_one (μ := law S (n m))) ?_ ⟨K, hK, fun _ _ => le_rfl⟩
  filter_upwards [htail] with m hm
  rw [ENNReal.ofReal_natCast, ← ENNReal.inv_pow, ← div_eq_mul_inv] at hm
  exact hm

include P hρ hn in
/-- P71 mean and sampling modes along any diverging reindexing of a real-ratio profile (TP3 [A:311]). -/
theorem vardim_modes_reindex.{u} (c : C) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop) :
    RowModel.MeanModes.{u} (classRowModel S T c ρ (n ∘ s)) := by
  apply (classRowModel S T c ρ (n ∘ s)).meanModes_of_estimates (plTests_testClass _)
    (((widths_of_ratio hρ hn).1 c).comp hs) (classRows_symmetric c P) (classRows_integrable c P)
  intro f hf r hr
  exact MeanPower.reindex (classAverage_powerMeans c P hρ hn f hf r hr) hs

include P hρ hn in
/-- Linear width growth in the experiment index gives moving-field a.s. convergence by P68 (27). -/
theorem vardim_modes.{u} (c : C) : RowModel.Modes.{u} (classRowModel S T c ρ n) :=
  (classRowModel S T c ρ n).modes_of_estimates (plTests_testClass _) ((widths_of_ratio hρ hn).1 c)
    (classRows_symmetric c P) (classRows_integrable c P)
    (classAverage_powerMeans c P hρ hn) (classAverage_complete P hρ hn c)

omit [Fintype C] in
/-- Permutations act on the original moment-free history even with arbitrary unused moment maps. -/
theorem historyRows_symmetric (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).SymmetricRows := by
  let D := historyRowModel S T c ρ n
  -- Each on-class coordinate executes continuously because the vector instructions ignore moments.
  have hm (m : ℕ) : Measurable (D.row m) := by
    refine measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun t => ?_
    change Measurable fun W : WIdx S (n m) → ℝ =>
      if S.outputClass t = c then execute S (n m) W T t i else 0
    split_ifs
    · exact (continuous_execute S (n m) Q.momentFree (fun k hk => (Q.pl k hk).continuous)
        T le_rfl t i).measurable
    · exact measurable_const
  -- Use common prefix bounds so that a PL test can be composed with the entire masked row.
  let a := (S.stage ρ T).coef
  let H := fun (t : Fin T) (h : ℕ → ℝ) => if S.outputClass t = c then S.row a h T t else 0
  obtain ⟨B, hB, hb⟩ := exists_bias_bound S T
  obtain ⟨M, hM, ha⟩ := exists_coef_bound a T
  have hK := rowK_nonneg Q.L_nonneg hB hM p T
  have hH (t : Fin T) : PrefixPL T (rowK L B M p T) (rowE p T) (H t) := by
    have ht := (S.prefixPL_row Q hB hb hM le_rfl ha).1 t
    by_cases hc : S.outputClass t = c
    · simpa only [H, ite_eq_left hc] using ht
    · simpa only [H, ite_eq_right hc, zero_mul, one_mul] using
        ht.const_mul (show |(0 : ℝ)| ≤ 1 by norm_num)
  have hlim : Continuous (S.realRow ρ T c) := continuous_pi fun t => (hH t).continuous T
  refine ⟨hm, hlim.measurable, ?_, ?_⟩
  · rintro f ⟨Lf, pf, hf⟩
    -- The tested prefix is square-integrable even when the hat covariance is singular.
    have htest := PrefixPL.comp hH hK hf.abs_const (abs_nonneg Lf) (le_refl |f 0|)
    exact (htest.memLp_gaussian (ProbabilityTheory.multivariateGaussian 0
      ((S.stage ρ T).hatCov T))).integrable (by norm_num)
  · intro m π
    -- Lift the row permutation to the weights by acting only in the selected class.
    let τ : CoordinatePerm (n m) := Function.update (fun _ => 1) c π
    have hτc : τ c = π := by simp only [τ, Function.update_self]
    let perm := fun (x : Fin (n m c) → Fin T → ℝ) (i : Fin (n m c)) => x (π i)
    have hp : Measurable perm := measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
    have he : perm ∘ D.row m = D.row m ∘ permuteWeights S τ := by
      funext W i t
      change history S c (execute S (n m) W T) (π i) t =
        history S c (execute S (n m) (permuteWeights S τ W) T) i t
      rw [execute_permute S τ W T]
      by_cases hc : S.outputClass t = c
      · -- Identify the class before evaluating its dependent permutation at i.
        have hcoord : coordinateMap τ (S.outputClass t) (i : ℕ) = (π i : ℕ) := by
          rw [hc, coordinateMap, dite_eq_left i.isLt, hτc]
        simp only [history, ite_eq_left hc, permuteHistory]
        exact congrArg (execute S (n m) W T t) hcoord.symm
      · simp only [history, ite_eq_right hc]
    -- Equivariance and invariance of the Gaussian seed give equality of the row-array laws.
    have hτ := permuteWeights_measurePreserving S τ
    change ((law S (n m)).map (D.row m)).map perm = (law S (n m)).map (D.row m)
    rw [Measure.map_map hp (hm m), he, ← Measure.map_map (hm m) hτ.measurable, hτ.map_eq]

include hρ hn in
private theorem historyAverage_powerMeans (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).PowerMeans :=
  fun f ⟨_, _, hf⟩ r hr => (netsor_master_vardim_real_pl S Q c f hf ρ hρ n hn).2.2 r hr

include hρ hn in
/-- Project away the zero moments in the equivalent feedback program (P71 Theorem 1). -/
theorem historyAverage_complete (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).CompleteAverages := by
  rintro f ⟨Lf, pf, hf⟩
  let D := historyRowModel S T c ρ n
  let E := classRowModel S.dropMoments T c ρ n
  let g := fun v : Fin (T + T) → ℝ => f fun t => v (Fin.natAdd T t)
  have hg : Limits.PseudoLipschitz g |Lf| pf :=
    pseudoLipschitz_comp_natAdd hf.abs_const (abs_nonneg Lf)
  -- Projecting the class row gives the original vector history at every width and seed.
  have havg : E.average g = D.average f := by
    funext m W
    change (∑ i : Fin (n m c), g (classRows S.dropMoments T c (n m) W i)) / (n m c : ℝ) =
      empiricalAverage S (n m) (execute S (n m) W T) c f
    calc
      _ = empiricalAverage S.dropMoments (n m) (execute S.dropMoments (n m) W T) c f := by
        simp only [empiricalAverage, g, classRows, Fin.append_right]
      -- The class mask is identical, so transport the execution through the same average.
      _ = _ := congrArg (fun G : Fin T → ℕ → ℝ => empiricalAverage S (n m) G c f)
        (execute_dropMoments S Q.momentFree (n m) W (k := T) le_rfl)
  have hrate : CvI InvSqRate (fun m => law S (n m)) (E.average g) (E.expectation g) :=
    classAverage_complete Q.dropMoments hρ hn c g ⟨|Lf|, pf, hg⟩
  rw [havg] at hrate
  -- The rate and the moment-free master theorem give probability limits of the same average.
  have hproj : CvP (fun m => law S (n m)) (D.average f) (E.expectation g) :=
    fun ε hε => rateIdeal_invSqRate.null (hrate ε hε)
  have horig : CvP (fun m => law S (n m)) (D.average f) (D.expectation f) :=
    (netsor_master_vardim_real_pl S Q c f hf ρ hρ n hn).1
  exact hrate.congr_lim (CvP.unique hproj horig)

include hρ hn in
/-- TP3 [X:11-32], [X:103-116] on a reindexed moment-free profile, including repeated widths. -/
theorem vardim_moment_free_modes_reindex.{u} (Q : PLProgram S T L p) (c : C) {s : ℕ → ℕ}
    (hs : Tendsto s atTop atTop) : RowModel.MeanModes.{u} (historyRowModel S T c ρ (n ∘ s)) := by
  apply (historyRowModel S T c ρ (n ∘ s)).meanModes_of_estimates (plTests_testClass _)
    (((widths_of_ratio hρ hn).1 c).comp hs) (historyRows_symmetric Q c) (historyRows_integrable Q c)
  intro f hf r hr
  exact MeanPower.reindex (historyAverage_powerMeans hρ hn Q c f hf r hr) hs

include hρ hn in
/-- The moving-field a.s. upgrade for the moment-free program uses the rate in the experiment index. -/
theorem vardim_moment_free_modes.{u} (Q : PLProgram S T L p) (c : C) :
    RowModel.Modes.{u} (historyRowModel S T c ρ n) :=
  (historyRowModel S T c ρ n).modes_of_estimates (plTests_testClass _) ((widths_of_ratio hρ hn).1 c)
    (historyRows_symmetric Q c) (historyRows_integrable Q c) (historyAverage_powerMeans hρ hn Q c)
    (historyAverage_complete hρ hn Q c)

#print axioms classAverage_complete
#print axioms vardim_modes
#print axioms vardim_modes_reindex
#print axioms vardim_moment_free_modes
#print axioms vardim_moment_free_modes_reindex

end TensorEngine.ProgramsModes
