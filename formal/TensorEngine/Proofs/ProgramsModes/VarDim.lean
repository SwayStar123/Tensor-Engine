import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.ProgramsAS.DistMoment

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal Rate

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ}

/-- The original execution stays inside the clipping interval at every scalar and vector read. -/
def boundedReads (S : Spec C) (T : ℕ) (N : C → ℕ) (U : ℝ) : Set (WIdx S N → ℝ) :=
  {W | ∀ k : Fin T, |outMoment S N W k| ≤ U ∧ ∀ i, |outVec S N W k i| ≤ U}

/-- Exact agreement with the doubly clipped evaluator on its unclipped trajectory. -/
theorem classRows_clipped {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (c : C) :
    classRows (S.clipped U) T c N W = classRows S T c N W := by
  sorry

variable {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)

include P in
/-- P71 Lemma 6 for the scalar reads, keeping the inverse square root of the class size. -/
theorem clipped_moment_sensitivity (R J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
      ∀ W ∈ operatorEvent S N J, ∀ W' ∈ operatorEvent S N J, ∀ b : Fin T,
        |outMoment (S.clipped U) N W b - outMoment (S.clipped U) N W' b| ≤
          H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  let B := ∑ k ∈ range T, (|S.σ k * S.φ k 0 0| + |S.ψ k 0 0|)
  let Q := (1 + J) * ((1 + Real.sqrt R * L) * 3 ^ p)
  refine ⟨((T : ℝ) + 1) * Real.sqrt R * B * Q ^ T, p * T, ?_⟩
  intro N ν U hB hU W hW W' hW' b
  have hL := P.L_nonneg
  have hU0 : 0 ≤ U := zero_le_one.trans hU
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.mpr (zero_lt_one.trans_le hB.one_le)
  have hbias (k : ℕ) (hk : k < T) :
      |(S.clipped U).σ k * (S.clipped U).φ k 0 0| ≤ B ∧ |(S.clipped U).ψ k 0 0| ≤ B := by
    rw [(clipped_bias (S := S) hU0 k).1, (clipped_bias (S := S) hU0 k).2]
    exact bias_le S T k hk
  let Z := L * (1 + 2 * U) ^ p
  have hZ : 0 ≤ Z := mul_nonneg hL (pow_nonneg (by linarith) _)
  have hjoint := outVec_outMoment_sub_le (S.clipped U) (P.clipped hU0) hbias hB hJ hW hW' b.isLt
  have hscalar := (le_add_of_nonneg_left (norm_nonneg _)).trans hjoint
  have hbase : (1 + J) * (1 + max Z (Real.sqrt R * Z)) ≤ Q * U ^ p := by
    rw [max_eq_right (le_mul_of_one_le_left hZ (Real.one_le_sqrt.mpr hB.R_one_le))]
    dsimp only [Z, Q]
    rw [← mul_assoc (Real.sqrt R) L, mul_assoc (1 + J) _ (U ^ p)]
    exact mul_le_mul_of_nonneg_left (one_add_clipLip_le (mul_nonneg (Real.sqrt_nonneg _) hL) p hU)
      (by linarith)
  have hQ : 1 ≤ Q :=
    one_le_mul_of_one_le_of_one_le (by linarith) (one_le_mul_of_one_le_of_one_le
      (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg R) hL)) (one_le_pow₀ (by norm_num)))
  have hQ0 : 0 ≤ Q := zero_le_one.trans hQ
  have hbase0 : 0 ≤ (1 + J) * (1 + max Z (Real.sqrt R * Z)) :=
    mul_nonneg (by linarith) (by linarith [le_max_left Z (Real.sqrt R * Z)])
  have hp : ((1 + J) * (1 + max Z (Real.sqrt R * Z))) ^ (b : ℕ) ≤ (Q * U ^ p) ^ T :=
    (pow_le_pow_left₀ hbase0 hbase _).trans
      (pow_le_pow_right₀ (one_le_mul_of_one_le_of_one_le hQ (one_le_pow₀ hU)) b.isLt.le)
  have hBT : 0 ≤ B := sum_nonneg fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hcoef : lipD R B (max Z (Real.sqrt R * Z)) J b ≤
      ((T : ℝ) + 1) * Real.sqrt R * B * Q ^ T * (1 + U) ^ (p * T) := by
    have hbT : ((b : ℕ) : ℝ) ≤ T := by exact_mod_cast b.isLt.le
    calc
      _ ≤ ((T : ℝ) + 1) * Real.sqrt R * B * (Q * U ^ p) ^ T := by
        unfold lipD
        exact mul_le_mul (by gcongr) hp (pow_nonneg hbase0 _) (by positivity)
      _ = ((T : ℝ) + 1) * Real.sqrt R * B * Q ^ T * U ^ (p * T) := by
        rw [mul_pow Q (U ^ p), ← pow_mul]
        ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hU0 (by linarith) _)
        (by positivity)
  rw [div_mul_eq_mul_div, le_div_iff₀ hν, mul_comm _ (Real.sqrt ν)]
  exact hscalar.trans (mul_le_mul_of_nonneg_right hcoef (Real.sqrt_nonneg _))

include P in
/-- A PL class average costs one inverse square root of width on the bounded-read set. -/
theorem classAverage_local_lipschitz (c : C) (R J : ℝ) (hJ : 0 ≤ J) :
    RowModel.ForPL (d := T + T) fun f =>
      ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
        let G := operatorEvent S N J ∩ boundedReads S T N U
        let avg := fun (W : WIdx S N → ℝ) => (∑ i, f (classRows S T c N W i)) / N c
        ∀ W ∈ G, ∀ W' ∈ G, |avg W - avg W'| ≤
          H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  sorry

variable [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include P hρ hn in
/-- P71 (1.1)–(1.2) and (3.1) localize all reads at any positive polynomial cutoff. -/
theorem classReads_localization :
    ∃ (a R J : ℝ), 0 < a ∧ 0 ≤ J ∧ (∀ᶠ m in atTop, Balanced (n m) R (a * m)) ∧
      ∀ δ : ℝ, 0 < δ → InvSqRate (fun m => law S (n m)
        (operatorEvent S (n m) J ∩ boundedReads S T (n m) ((m : ℝ) ^ δ))ᶜ) := by
  sorry

/-- P68 (24), (27) on rectangular Gaussian seeds, allowing an inverse-square exceptional set. -/
theorem invSq_of_local_lipschitz {X : ∀ m, (WIdx S (n m) → ℝ) → ℝ} {ℓ : ℝ}
    (hc : CvP (fun m => law S (n m)) X ℓ) (G : ∀ m, Set (WIdx S (n m) → ℝ))
    (hG : InvSqRate (fun m => law S (n m) (G m)ᶜ))
    (hX : ∀ᶠ m in atTop, ∀ W ∈ G m, ∀ W' ∈ G m,
      |X m W - X m W'| ≤ (m : ℝ) ^ (-(1 / 4 : ℝ)) * Real.sqrt (∑ x, (W x - W' x) ^ 2)) :
    CvI InvSqRate (fun m => law S (n m)) X ℓ := by
  sorry

include P hρ hn in
/-- Along a positive real-ratio path, a small polynomial cutoff gives P68's summable deviations. -/
theorem classAverage_complete (c : C) : (classRowModel S T c ρ n).CompleteAverages := by
  sorry

include P hρ hn in
/-- P71 mean and sampling modes along any diverging reindexing of a real-ratio profile (TP3 [A:311]). -/
theorem vardim_modes_reindex (c : C) {s : ℕ → ℕ} (hs : Tendsto s atTop atTop) :
    (classRowModel S T c ρ (n ∘ s)).MeanModes := by
  apply (classRowModel S T c ρ (n ∘ s)).meanModes_of_estimates (((widths_of_ratio hρ hn).1 c).comp hs)
    (classRows_symmetric c P) (classRows_integrable c P)
  intro f Lf pf hf r hr
  exact MeanPower.reindex (classAverage_powerMeans c P hρ hn f Lf pf hf r hr) hs

include P hρ hn in
/-- Linear width growth in the experiment index gives moving-field a.s. convergence by P68 (27). -/
theorem vardim_modes (c : C) : (classRowModel S T c ρ n).Modes :=
  (classRowModel S T c ρ n).modes_of_estimates ((widths_of_ratio hρ hn).1 c)
    (classRows_symmetric c P) (classRows_integrable c P)
    (classAverage_powerMeans c P hρ hn) (classAverage_complete P hρ hn c)

/-- The original VarDim history when the vector instructions ignore the scalar registers. -/
def historyRowModel (S : Spec C) (T : ℕ) (c : C) (ρ : C → ℝ) (n : ℕ → C → ℕ) :
    RowModel (fun m => WIdx S (n m) → ℝ) (EuclideanSpace ℝ (Fin T)) (fun m => n m c) T where
  law m := law S (n m)
  row m W i := history S c (execute S (n m) W T) i
  noise := ProbabilityTheory.multivariateGaussian 0 ((S.stage ρ T).hatCov T)
  limitRow := S.realRow ρ T c
  law_prob _ := inferInstance
  noise_prob := inferInstance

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
    · simpa only [H, if_pos hc] using ht
    · simpa only [H, if_neg hc, zero_mul, one_mul] using
        ht.const_mul (show |(0 : ℝ)| ≤ 1 by norm_num)
  have hlim : Continuous (S.realRow ρ T c) := continuous_pi fun t => (hH t).continuous T
  refine ⟨hm, hlim.measurable, ?_, ?_⟩
  · intro f Lf pf hf
    -- The tested prefix is square-integrable even when the hat covariance is singular.
    have htest := PrefixPL.comp hH hK hf.abs_const (abs_nonneg Lf) (le_refl |f 0|)
    exact (htest.memLp_gaussian (ProbabilityTheory.multivariateGaussian 0
      ((S.stage ρ T).hatCov T))).integrable (by norm_num)
  · intro m π
    -- Lift the row permutation to the weights by acting only in the selected class.
    let τ : CoordinatePerm (n m) := Function.update (fun _ => 1) c π
    let perm := fun (x : Fin (n m c) → Fin T → ℝ) (i : Fin (n m c)) => x (π i)
    have hp : Measurable perm := measurable_pi_iff.2 fun i => measurable_pi_apply (π i)
    have he : perm ∘ D.row m = D.row m ∘ permuteWeights S τ := by
      funext W i t
      change history S c (execute S (n m) W T) (π i) t =
        history S c (execute S (n m) (permuteWeights S τ W) T) i t
      rw [execute_permute S τ W T]
      by_cases hc : S.outputClass t = c
      · simp [history, permuteHistory, hc, coordinateMap, τ, i.isLt]
      · simp only [history, if_neg hc]
    -- Equivariance and invariance of the Gaussian seed give equality of the row-array laws.
    have hτ := permuteWeights_measurePreserving S τ
    change ((law S (n m)).map (D.row m)).map perm = (law S (n m)).map (D.row m)
    rw [Measure.map_map hp (hm m), he, ← Measure.map_map (hm m) hτ.measurable, hτ.map_eq]

/-- Dropping unused moment maps preserves every finite-width vector read. -/
theorem historyRows_integrable (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).IntegrableRows := by
  intro f Lf pf hf m i
  let g : (Fin (T + T) → ℝ) → ℝ := fun v => f (fun t => v (Fin.natAdd T t))
  have hg : Limits.PseudoLipschitz g |Lf| pf :=
    pseudoLipschitz_comp_natAdd hf.abs_const (abs_nonneg Lf)
  -- Dropping the moment maps leaves the seed indices and Gaussian law definitionally equal.
  have h : Integrable (fun W : WIdx S (n m) → ℝ => g (classRows S.dropMoments T c (n m) W i))
      (law S (n m)) :=
    classRows_integrable (ρ := ρ) (n := n) c Q.dropMoments g |Lf| pf hg m i
  have htest : (fun W : WIdx S (n m) → ℝ => g (classRows S.dropMoments T c (n m) W i)) =
      (fun W : WIdx S (n m) → ℝ => f (history S c (execute S (n m) W T) i)) := by
    funext W
    calc
      g (classRows S.dropMoments T c (n m) W i) =
          f (history S.dropMoments c (execute S.dropMoments (n m) W T) i) := by
        -- The right half of the class row is its vector history.
        simp only [g, classRows, Fin.append_right]
      _ = f (history S c (execute S (n m) W T) i) :=
        -- Both histories use the same class mask, so transport only the execution.
        congrArg (fun G : Fin T → ℕ → ℝ => f (history S c G i))
          (execute_dropMoments S Q.momentFree (n m) W (k := T) le_rfl)
  rw [htest] at h
  exact h

include hρ hn in
private theorem historyAverage_powerMeans (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).PowerMeans :=
  fun f _ _ hf r hr => (netsor_master_vardim_real_pl S Q c f hf ρ hρ n hn).2.2 r hr

include hρ hn in
/-- Project away the zero moments in the equivalent feedback program (P71 Theorem 1). -/
theorem historyAverage_complete (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).CompleteAverages := by
  intro f Lf pf hf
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
    simp only [empiricalAverage, g, classRows, Fin.append_right,
      execute_dropMoments S Q.momentFree (n m) W (k := T) le_rfl]
  have hrate : CvI InvSqRate (fun m => law S (n m)) (E.average g) (E.expectation g) :=
    classAverage_complete Q.dropMoments hρ hn c g |Lf| pf hg
  rw [havg] at hrate
  -- The rate and the moment-free master theorem give probability limits of the same average.
  have hproj : CvP (fun m => law S (n m)) (D.average f) (E.expectation g) :=
    fun ε hε => rateIdeal_invSqRate.null (hrate ε hε)
  have horig : CvP (fun m => law S (n m)) (D.average f) (D.expectation f) :=
    (netsor_master_vardim_real_pl S Q c f hf ρ hρ n hn).1
  exact hrate.congr_lim (CvP.unique hproj horig)

include hρ hn in
/-- TP3 [X:11-32], [X:103-116] on a reindexed moment-free profile, including repeated widths. -/
theorem vardim_momentFree_modes_reindex (Q : PLProgram S T L p) (c : C) {s : ℕ → ℕ}
    (hs : Tendsto s atTop atTop) : (historyRowModel S T c ρ (n ∘ s)).MeanModes := by
  apply (historyRowModel S T c ρ (n ∘ s)).meanModes_of_estimates (((widths_of_ratio hρ hn).1 c).comp hs)
    (historyRows_symmetric Q c) (historyRows_integrable Q c)
  intro f Lf pf hf r hr
  exact MeanPower.reindex (historyAverage_powerMeans hρ hn Q c f Lf pf hf r hr) hs

include hρ hn in
/-- The moving-field a.s. upgrade for the moment-free program uses the rate in the experiment index. -/
theorem vardim_momentFree_modes (Q : PLProgram S T L p) (c : C) : (historyRowModel S T c ρ n).Modes :=
  (historyRowModel S T c ρ n).modes_of_estimates ((widths_of_ratio hρ hn).1 c)
    (historyRows_symmetric Q c) (historyRows_integrable Q c) (historyAverage_powerMeans hρ hn Q c)
    (historyAverage_complete hρ hn Q c)

#print axioms clipped_moment_sensitivity
#print axioms vardim_modes
#print axioms vardim_modes_reindex
#print axioms vardim_momentFree_modes
#print axioms vardim_momentFree_modes_reindex

end TensorEngine.ProgramsModes
