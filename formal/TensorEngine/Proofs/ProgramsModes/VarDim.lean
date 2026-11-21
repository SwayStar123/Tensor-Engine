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

open ProbabilityTheory Metric in
/-- P68 (27) bounds the mass of raw seeds separated from a half-mass set. -/
private lemma measureReal_le_of_separated_seeds {N : C → ℕ} {A B : Set (WIdx S N → ℝ)}
    {r : ℝ} (hr : 0 < r) (hA : 1 / 2 ≤ (law S N).real A)
    (hsep : ∀ V ∈ B, ∀ W ∈ A, r ≤ Real.sqrt (∑ i, (V i - W i) ^ 2)) :
    (law S N).real B ≤ (4 + Real.sqrt 2) ^ 8 / r ^ 8 := by
  let e := MeasurableEquiv.toLp 2 (WIdx S N → ℝ)
  let A' := e.symm ⁻¹' A
  -- A measurable equivalence transports the measure of every set, including the typical set.
  have hmap (s : Set (EuclideanSpace ℝ (WIdx S N))) :
      (stdGaussian _).real s = (law S N).real (e ⁻¹' s) := by
    rw [← map_law_toLp S (N := N)]
    exact congrArg ENNReal.toReal (e.map_apply (μ := law S N) s)
  have hpre : e ⁻¹' A' = A := by
    ext W
    change e.symm (e W) ∈ A ↔ W ∈ A
    rw [e.symm_apply_apply]
  have hA' : 1 / 2 ≤ (stdGaussian _).real A' := by simpa only [hmap, hpre] using hA
  have hne : A'.Nonempty := Set.nonempty_iff_ne_empty.2 fun h0 => by
    rw [h0, measureReal_empty] at hA'
    norm_num at hA'
  -- Pairwise separation bounds the infimum even when the typical set is not closed.
  let F := {y : EuclideanSpace ℝ (WIdx S N) | r ≤ infDist y A'}
  have hsub : B ⊆ e ⁻¹' F := by
    intro V hV
    apply (le_infDist hne).2
    intro y hy
    simpa only [EuclideanSpace.dist_eq, Real.dist_eq, sq_abs] using hsep V hV (e.symm y) hy
  calc
    (law S N).real B ≤ (law S N).real (e ⁻¹' F) := measureReal_mono hsub
    _ = (stdGaussian _).real F := (hmap F).symm
    _ ≤ _ := by simpa using ProgramsAS.measureReal_le_infDist_le hA' 4 hr

/-- P68 (24), (27) on rectangular Gaussian seeds, allowing an inverse-square exceptional set. -/
theorem invSq_of_local_lipschitz {X : ∀ m, (WIdx S (n m) → ℝ) → ℝ} {ℓ : ℝ}
    (hc : CvP (fun m => law S (n m)) X ℓ) (G : ∀ m, Set (WIdx S (n m) → ℝ))
    (hG : InvSqRate (fun m => law S (n m) (G m)ᶜ))
    (hX : ∀ᶠ m in atTop, ∀ W ∈ G m, ∀ W' ∈ G m,
      |X m W - X m W'| ≤ (m : ℝ) ^ (-(1 / 4 : ℝ)) * Real.sqrt (∑ x, (W x - W' x) ^ 2)) :
    CvI InvSqRate (fun m => law S (n m)) X ℓ := by
  classical
  intro ε hε
  let bad (m : ℕ) (t : ℝ) := {W | t ≤ |X m W - ℓ|}
  let B (m : ℕ) := (G m)ᶜ ∪ bad m (ε / 2)
  -- The complement of B is both typical for X and inside the Lipschitz region.
  have hB : ProbRate (fun m => law S (n m) (B m)) :=
    rateIdeal_probRate.mono (fun m => measure_union_le (μ := law S (n m)) (G m)ᶜ (bad m (ε / 2)))
      (rateIdeal_probRate.add (rateIdeal_invSqRate.null hG) (hc (ε / 2) (half_pos hε)))
  have hhalf : ∀ᶠ m in atTop, law S (n m) (B m) < (2 : ENNReal)⁻¹ :=
    hB.eventually (gt_mem_nhds (ENNReal.inv_pos.2 ENNReal.ofNat_ne_top))
  let K := (4 + Real.sqrt 2) ^ 8 / (ε / 2) ^ 8
  have hK : InvSqRate (fun m : ℕ => ENNReal.ofReal K / (m : ENNReal) ^ 2) :=
    ⟨ENNReal.ofReal K, ENNReal.ofReal_ne_top, fun _ _ => le_rfl⟩
  refine rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one) ?_ (rateIdeal_invSqRate.add hG hK)
  filter_upwards [hhalf, hX, eventually_gt_atTop (0 : ℕ)] with m hmB hmX hm
  have hm0 : (0 : ℝ) < m := by exact_mod_cast hm
  have hroot := Real.rpow_pos_of_pos hm0 (1 / 4 : ℝ)
  have hA : 1 / 2 ≤ (law S (n m)).real (B m)ᶜ := by
    have h1 := measureReal_union_le (μ := law S (n m)) (B m) (B m)ᶜ
    rw [Set.union_compl_self, probReal_univ] at h1
    have h2 : (law S (n m)).real (B m) ≤ 1 / 2 := by
      refine (ENNReal.toReal_mono (by simp) hmB.le).trans_eq ?_
      norm_num
    linarith
  -- Inside G, an ε-deviation is at least (ε/2) m^(1/4) from every typical seed.
  have hsep (V : WIdx S (n m) → ℝ) (hV : V ∈ G m ∩ bad m ε)
      (W : WIdx S (n m) → ℝ) (hW : W ∈ (B m)ᶜ) :
      ε / 2 * (m : ℝ) ^ (1 / 4 : ℝ) ≤ Real.sqrt (∑ i, (V i - W i) ^ 2) := by
    have hWG : W ∈ G m := by
      by_contra hw
      exact hW (Or.inl hw)
    have hsmall : |X m W - ℓ| < ε / 2 := lt_of_not_ge fun h => hW (Or.inr h)
    have hgap : ε / 2 ≤ |X m V - X m W| := by
      have hlarge : ε ≤ |X m V - ℓ| := hV.2
      linarith only [hlarge, hsmall, abs_sub_le (X m V) (X m W) ℓ]
    have hLip := hmX V hV.1 W hWG
    rw [Real.rpow_neg hm0.le, inv_mul_eq_div] at hLip
    exact (le_div_iff₀ hroot).mp (hgap.trans hLip)
  have htail := measureReal_le_of_separated_seeds (mul_pos (half_pos hε) hroot) hA hsep
  -- The eighth power of the separation radius supplies exactly two powers of m.
  have hpow : ((m : ℝ) ^ (1 / 4 : ℝ)) ^ (8 : ℕ) = (m : ℝ) ^ (2 : ℕ) := by
    rw [← Real.rpow_mul_natCast hm0.le, ← Real.rpow_natCast (m : ℝ) 2]
    norm_num
  have hlocal : law S (n m) (G m ∩ bad m ε) ≤ ENNReal.ofReal K / (m : ENNReal) ^ 2 := by
    rw [← ofReal_div_sq K hm.ne', ← ofReal_measureReal]
    apply ENNReal.ofReal_le_ofReal
    simpa only [mul_pow, hpow, K, div_div] using htail
  -- Add the exceptional probability, which already has the required rate.
  have hsub : bad m ε ⊆ (G m)ᶜ ∪ (G m ∩ bad m ε) := by
    intro V hV
    by_cases h : V ∈ G m
    · exact Or.inr ⟨h, hV⟩
    · exact Or.inl h
  exact ((measure_mono hsub).trans (measure_union_le _ _)).trans (add_le_add_left hlocal _)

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
  sorry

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
  sorry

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
