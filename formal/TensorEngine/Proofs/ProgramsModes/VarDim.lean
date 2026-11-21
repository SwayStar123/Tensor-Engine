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

private theorem clipTest_classRows_eq {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (c : C) (i : Fin (N c)) (f : (Fin (T + T) → ℝ) → ℝ) :
    clipTest U f (classRows (S.clipped U) T c N W i) = f (classRows S T c N W i) := by
  rw [classRows_clipped hU hW c]
  unfold clipTest
  apply congrArg f
  funext t
  apply Limits.clip_of_abs_le
  refine Fin.addCases (fun b => ?_) (fun j => ?_) t
  · simpa only [classRows, Fin.append_left] using (hW b).1
  · -- The class mask selects either the executed coordinate or zero.
    by_cases hc : S.outputClass j = c
    · have hi : (i : ℕ) < N (S.outputClass j) := by simpa only [hc] using i.isLt
      simpa only [classRows, Fin.append_right, history, if_pos hc, execute_eq_outVec,
        Programs.eg, dif_pos hi] using (hW j).2 ⟨i, hi⟩
    · simpa only [classRows, Fin.append_right, history, if_neg hc, abs_zero] using hU

private theorem clipped_lipD_le {R J B L U : ℝ} (hR : 1 ≤ R) (hJ : 0 ≤ J) (hB : 0 ≤ B)
    (hL : 0 ≤ L) (hU : 1 ≤ U) (p : ℕ) (k : Fin T) :
    let Z := L * (1 + 2 * U) ^ p
    lipD R B (max Z (Real.sqrt R * Z)) J k ≤
      lipD R B (Real.sqrt R * L) J k * 3 ^ (p * (k : ℕ)) * (1 + U) ^ (p * T) := by
  intro Z
  have hU0 := zero_le_one.trans hU
  have hZ : 0 ≤ Z := mul_nonneg hL (pow_nonneg (by linarith) _)
  rw [max_eq_right (le_mul_of_one_le_left hZ (Real.one_le_sqrt.mpr hR))]
  -- Each energy step contributes at most one factor of U^p.
  have hstep : 1 + Real.sqrt R * Z ≤ (1 + Real.sqrt R * L) * 3 ^ p * U ^ p := by
    dsimp only [Z]
    rw [← mul_assoc (Real.sqrt R) L]
    exact one_add_clipLip_le (mul_nonneg (Real.sqrt_nonneg R) hL) p hU
  have hbase := mul_le_mul_of_nonneg_left hstep (show 0 ≤ 1 + J by linarith)
  have hgrow : U ^ (p * (k : ℕ)) ≤ (1 + U) ^ (p * T) :=
    (pow_le_pow_left₀ hU0 (show U ≤ 1 + U by linarith) _).trans
      (pow_le_pow_right₀ (by linarith) (Nat.mul_le_mul_left p k.isLt.le))
  calc
    _ ≤ (((k : ℕ) : ℝ) + 1) * Real.sqrt R * B *
        ((1 + J) * ((1 + Real.sqrt R * L) * 3 ^ p * U ^ p)) ^ (k : ℕ) :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase _) (by positivity)
    _ = lipD R B (Real.sqrt R * L) J k * 3 ^ (p * (k : ℕ)) * U ^ (p * (k : ℕ)) := by
      simp only [lipD, mul_pow, pow_mul]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_left hgrow (by
      unfold lipD
      positivity)

include P in
/-- A PL class average costs one inverse square root of width on the bounded-read set. -/
theorem classAverage_local_lipschitz (c : C) (R J : ℝ) (hJ : 0 ≤ J) :
    RowModel.ForPL (d := T + T) fun f =>
      ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
        let G := operatorEvent S N J ∩ boundedReads S T N U
        let avg := fun (W : WIdx S N → ℝ) => (∑ i, f (classRows S T c N W i)) / N c
        ∀ W ∈ G, ∀ W' ∈ G, |avg W - avg W'| ≤
          H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  intro f Lf pf hf
  let B := ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|)
  let A (k : Fin T) := lipD R B (Real.sqrt R * L) J k * 3 ^ (p * (k : ℕ))
  refine ⟨|Lf| * 2 ^ pf * ∑ k, A k, pf + p * T, ?_⟩
  intro N ν U hB hU
  dsimp only
  intro W hW W' hW'
  have hU0 := zero_le_one.trans hU
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.mpr (zero_lt_one.trans_le hB.one_le)
  let S' := S.clipped U
  let μ (X : WIdx S N → ℝ) (b : Fin T) := outMoment S' N X b
  let u (X : WIdx S N → ℝ) (i : Fin (N c)) := history S' c (execute S' N X T) i
  let F (a v : Fin T → ℝ) := clipTest U f (Fin.append a v)
  have hF (a a' v v' : Fin T → ℝ) : |F a v - F a' v'| ≤ |Lf| * (1 + 2 * U) ^ pf *
      (∑ b, |a b - a' b| + ∑ j, |v j - v' j|) := by
    simpa only [F, sum_abs_append_sub] using clipTest_sub_le hf hU0 (Fin.append a v) (Fin.append a' v')
  have hLip : 0 ≤ |Lf| * (1 + 2 * U) ^ pf := by positivity
  -- Averaging divides each history column's Euclidean norm by the square root of the class size.
  have havg := abs_rowMap_avg_sub_le (f := F) (hB.pos c) hLip hF (μ W) (μ W') (u W) (u W')
  have hread (X : WIdx S N → ℝ) (hX : X ∈ boundedReads S T N U) (i : Fin (N c)) :
      F (μ X) (u X i) = f (classRows S T c N X i) := clipTest_classRows_eq hU0 hX c i f
  simp only [hread W hW.2, hread W' hW'.2] at havg
  let d := Real.sqrt (∑ x, (W x - W' x) ^ 2)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hBias : 0 ≤ B := sum_nonneg fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)
  have hbias (j : ℕ) (hj : j < T) : |S'.σ j * S'.φ j 0 0| ≤ B ∧ |S'.ψ j 0 0| ≤ B := by
    rw [(clipped_bias (S := S) hU0 j).1, (clipped_bias (S := S) hU0 j).2]
    exact bias_le S T j hj
  have hgap (k : Fin T) : |μ W k - μ W' k| +
      ‖(WithLp.toLp 2 fun i => u W i k - u W' i k : Vec (N c))‖ / Real.sqrt (N c) ≤
      A k * ((1 + U) ^ (p * T) * d / Real.sqrt ν) := by
    have he := outVec_outMoment_sub_le S' (P.clipped hU0) hbias hB hJ
      (W := W) (W' := W') hW.1 hW'.1 k.isLt
    have hcoef := clipped_lipD_le hB.R_one_le hJ hBias P.L_nonneg hU p k
    -- Use the joint energy before projecting, so the broadcast moment has the same width factor.
    have hv := (div_le_div_of_nonneg_right (norm_history_execute_sub_le S' (N := N) W W' c k)
      (Real.sqrt_nonneg (N c))).trans (div_le_div_of_nonneg_left (norm_nonneg _) hν
        (Real.sqrt_le_sqrt (hB.lower c)))
    calc
      _ ≤ |μ W k - μ W' k| + ‖outVec S' N W k - outVec S' N W' k‖ / Real.sqrt ν :=
        add_le_add le_rfl hv
      _ ≤ A k * (1 + U) ^ (p * T) * d / Real.sqrt ν := by
        apply (le_div_iff₀ hν).2
        rw [add_mul, div_mul_cancel₀ _ hν.ne', add_comm, mul_comm |μ W k - μ W' k| (Real.sqrt ν)]
        exact he.trans (mul_le_mul_of_nonneg_right hcoef hd)
      _ = _ := by ring
  -- The terminal test supplies the remaining pf powers of the cutoff.
  have htest : (1 + 2 * U) ^ pf ≤ (2 * (1 + U)) ^ pf :=
    pow_le_pow_left₀ (by linarith) (by linarith) pf
  refine havg.trans ?_
  rw [← sum_add_distrib]
  calc
    _ ≤ (|Lf| * (2 * (1 + U)) ^ pf) * ∑ k, A k * ((1 + U) ^ (p * T) * d / Real.sqrt ν) :=
      mul_le_mul (mul_le_mul_of_nonneg_left htest (abs_nonneg _))
        (sum_le_sum fun k _ => hgap k) (sum_nonneg fun k _ => by positivity) (by positivity)
    _ = _ := by
      rw [← sum_mul, mul_pow, pow_add]
      ring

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
