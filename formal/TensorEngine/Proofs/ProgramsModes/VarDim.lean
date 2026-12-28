import TensorEngine.Proofs.ProgramsAS.DistMoment
import TensorEngine.Proofs.ProgramsModes.Models
import TensorEngine.Proofs.VardimPL.Truncation

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal Rate

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ}

/-- The original execution stays inside the clipping interval at every scalar and vector read. -/
def boundedReads (S : Spec C) (T : ℕ) (N : C → ℕ) (U : ℝ) : Set (WIdx S N → ℝ) :=
  {W | ∀ k : Fin T, |outMoment S N W k| ≤ U ∧ ∀ i, |outVec S N W k i| ≤ U}

variable (S) in
/-- While the original reads before `k - 1` lie in `[-U, U]`, the clipped program executes every instruction before `k`
    and its moments exactly as the original. -/
theorem clipped_agree {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) (W : WIdx S N → ℝ) : ∀ k : ℕ,
    (∀ j, j + 1 < k → |outMoment S N W j| ≤ U ∧ ∀ i, |outVec S N W j i| ≤ U) →
      execute (S.clipped U) N W k = execute S N W k ∧
        ∀ b < k, outMoment (S.clipped U) N W b = outMoment S N W b := by
  intro k
  induction k with
  | zero => exact fun _ => ⟨rfl, fun b hb => absurd hb (Nat.not_lt_zero b)⟩
  | succ k ih =>
    intro hb
    obtain ⟨he, hm⟩ := ih fun j hj => hb j (by omega)
    have hμ : (fun b : Fin k => Limits.clip U (outMoment (S.clipped U) N W b)) =
        fun b : Fin k => outMoment S N W b := by
      funext b
      rw [hm b b.isLt]
      exact Limits.clip_of_abs_le (hb b (by omega)).1
    have hh (a : C) (i : ℕ) :
        (fun j => Limits.clip U (history (S.clipped U) a (execute (S.clipped U) N W k) i j)) =
          history S a (execute S N W k) i := by
      rw [he]
      funext j
      refine Limits.clip_of_abs_le (x := history S a (execute S N W k) i j) ?_
      -- Off-class reads and coordinates beyond the output width both read zero.
      unfold history
      split_ifs
      · rw [execute_eq_outVec S (N := N) W j]
        unfold Programs.eg
        split_ifs with hi
        · exact (hb j (by omega)).2 ⟨i, hi⟩
        · simpa only [abs_zero] using hU
      · simpa only [abs_zero] using hU
    have hx : input (S.clipped U) N (execute (S.clipped U) N W k) = input S N (execute S N W k) := by
      funext i
      rw [input_execute (S.clipped U) N W k i, input_execute S N W k i]
      exact congrArg₂ (fun μ u => S.σ k * S.φ k μ u) hμ (hh (S.inputClass k) i)
    have hk : outMoment (S.clipped U) N W k = outMoment S N W k := by
      rw [outMoment_eq (S.clipped U) N W k, outMoment_eq S N W k]
      apply congrArg (fun z : ℝ => z / N (S.momentClass k))
      exact Finset.sum_congr rfl fun i _ => congrArg₂ (S.ψ k) hμ (hh (S.momentClass k) i)
    refine ⟨congrArg₂ (Fin.snoc (α := fun _ : Fin (k + 1) => ℕ → ℝ)) he (congrArg (applyOp S N W k) hx),
      fun b hb' => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hb' with hb' | rfl
    · exact hm b hb'
    · exact hk

/-- Exact agreement with the doubly clipped evaluator on its unclipped trajectory. -/
theorem classRows_clipped {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (c : C) :
    classRows (S.clipped U) T c N W = classRows S T c N W := by
  obtain ⟨he, hm⟩ := clipped_agree S hU W T fun j hj => hW ⟨j, by omega⟩
  funext i
  exact congrArg₂ (fun (μ : Fin T → ℝ) (G : Fin T → ℕ → ℝ) => Fin.append μ (history S c G i))
    (funext fun b => hm b b.isLt) he

variable {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)

include P in
/-- The column-difference bound (`BoundedLip.col_seed_lipschitz`) for the scalar reads, keeping the inverse square root of the class size. -/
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

/-- On the bounded-read set the clipped program and test average exactly as the original. -/
theorem classAverage_clipped_eq {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (c : C) (f : (Fin (T + T) → ℝ) → ℝ) :
    classAverage (S.clipped U) T c N (clipTest U f) W = classAverage S T c N f W := by
  unfold classAverage
  simp only [clipTest_classRows_eq hU hW c _ f]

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
/-- The column-difference bound for the clipped class average: one inverse square root of width on the operator event, with no
    bound on the reads. -/
theorem clippedClassAverage_lipschitz (c : C) (R J : ℝ) (hJ : 0 ≤ J) :
    RowModel.ForPL (d := T + T) fun f =>
      ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
        let avg := classAverage (S.clipped U) T c N (clipTest U f)
        ∀ W ∈ operatorEvent S N J, ∀ W' ∈ operatorEvent S N J, |avg W - avg W'| ≤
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
      (W := W) (W' := W') hW hW' k.isLt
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

/-- A failed read has `q`-th power at most the width bound times the summed `q`-th read moments. -/
theorem boundedReads_compl_subset {N : C → ℕ} {R ν U : ℝ} (hB : Balanced N R ν) (hU : 0 < U) (q : ℕ) :
    (boundedReads S T N U)ᶜ ⊆
      {W | U ^ q ≤ R * ν * ∑ k : Fin T, (|outMoment S N W k| ^ q + empMoment S N W k q)} := by
  let X (k : Fin T) (W : WIdx S N → ℝ) := |outMoment S N W k| ^ q + empMoment S N W k q
  have hx (k : Fin T) (W : WIdx S N → ℝ) : 0 ≤ X k W :=
    add_nonneg (pow_nonneg (abs_nonneg _) _) (empMoment_nonneg N W k q)
  have hwidth : 1 ≤ R * ν := one_le_mul_of_one_le_of_one_le hB.R_one_le hB.one_le
  intro W hW
  by_contra hnW
  have hsmall : R * ν * ∑ k, X k W < U ^ q := lt_of_not_ge hnW
  apply hW
  intro k
  have hk : X k W ≤ ∑ j, X j W := single_le_sum (fun j _ => hx j W) (mem_univ k)
  have bound (x : ℝ) (h : |x| ^ q ≤ R * ν * ∑ j, X j W) : |x| ≤ U := by
    by_contra! hgt
    exact (not_lt_of_ge (pow_le_pow_left₀ hU.le hgt.le q)) (h.trans_lt hsmall)
  refine ⟨bound _ (((le_add_of_nonneg_right (empMoment_nonneg N W k q)).trans hk).trans
    (le_mul_of_one_le_left (sum_nonneg fun j _ => hx j W) hwidth)), fun i => bound _ ?_⟩
  -- The full output-class sum contains the power at the selected coordinate.
  calc
    |outVec S N W k i| ^ q ≤ ∑ j, |outVec S N W k j| ^ q :=
      single_le_sum (f := fun j : Fin (N (S.outputClass k)) => |outVec S N W k j| ^ q)
        (fun j _ => pow_nonneg (abs_nonneg (outVec S N W k j)) q) (mem_univ i)
    _ = (N (S.outputClass k) : ℝ) * empMoment S N W k q := by
      rw [empMoment, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (hB.pos _).ne')]
    _ ≤ R * ν * ∑ j, X j W := mul_le_mul (hB.upper _)
      ((le_add_of_nonneg_left (pow_nonneg (abs_nonneg _) q)).trans hk)
      (empMoment_nonneg N W k q) (zero_le_one.trans hwidth)

include P in
/-- One Markov bound covers all reads, at a cost of at most the largest class width. -/
theorem boundedReads_compl_le (R : ℝ) (q : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 0 < U →
      law S N (boundedReads S T N U)ᶜ ≤ ENNReal.ofReal (R * ν * H / U ^ q) := by
  obtain ⟨Ms, hs⟩ := uniform_scalar_moments_feedback (R := R) S P
  obtain ⟨Mv, hv⟩ := uniform_moments_feedback (R := R) S P
  let H := ∑ k : Fin T, (|Ms k q| + |Mv k q|)
  refine ⟨H, sum_nonneg (fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _)), ?_⟩
  intro N ν U hB hU
  let X (k : Fin T) (W : WIdx S N → ℝ) := |outMoment S N W k| ^ q + empMoment S N W k q
  let Y (W : WIdx S N → ℝ) := ∑ k, X k W
  have hx (k : Fin T) (W : WIdx S N → ℝ) : 0 ≤ X k W :=
    add_nonneg (pow_nonneg (abs_nonneg _) _) (empMoment_nonneg N W k q)
  have hy (W : WIdx S N → ℝ) : 0 ≤ Y W := sum_nonneg fun k _ => hx k W
  have hi (k : Fin T) : Integrable (X k) (law S N) :=
    (hs N ν hB k k.isLt q).1.add (hv N ν hB k k.isLt q).1
  have hY : Integrable Y (law S N) := integrable_finsetSum univ fun k _ => hi k
  -- Proposition 9 bounds the expected sum of the scalar and empirical vector moments.
  have hmean : ∫ W, Y W ∂law S N ≤ H := by
    change (∫ W, ∑ k, X k W ∂law S N) ≤ ∑ k : Fin T, (|Ms k q| + |Mv k q|)
    rw [integral_finsetSum univ fun k _ => hi k]
    apply sum_le_sum
    intro k _
    dsimp only [X]
    rw [integral_add (hs N ν hB k k.isLt q).1 (hv N ν hB k k.isLt q).1]
    exact add_le_add ((hs N ν hB k k.isLt q).2.trans (le_abs_self _))
      ((hv N ν hB k k.isLt q).2.trans (le_abs_self _))
  have hwidth0 : 0 ≤ R * ν := zero_le_one.trans (one_le_mul_of_one_le_of_one_le hB.R_one_le hB.one_le)
  have hsub := boundedReads_compl_subset (S := S) (T := T) hB hU q
  refine (measure_mono hsub).trans ((Univ.meas_ge_le_ofReal_integral
    (hY.const_mul (R * ν)) (fun W => mul_nonneg hwidth0 (hy W)) (pow_pos hU q)).trans ?_)
  apply ENNReal.ofReal_le_ofReal
  rw [integral_const_mul]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hmean hwidth0) (pow_pos hU q).le

variable [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include P hρ hn in
/-- The pseudo-Lipschitz growth bounds localize all reads at any positive polynomial cutoff. -/
theorem classReads_localization :
    ∃ (a R J : ℝ), 0 < a ∧ 0 ≤ J ∧ (∀ᶠ m in atTop, Balanced (n m) R (a * m)) ∧
      ∀ δ : ℝ, 0 < δ → InvSqRate (fun m => law S (n m)
        (operatorEvent S (n m) J ∩ boundedReads S T (n m) ((m : ℝ) ^ δ))ᶜ) := by
  -- Take common lower and upper slopes strictly outside all the limiting ratios.
  have hne : (univ : Finset C).Nonempty := ⟨S.momentClass 0, mem_univ _⟩
  obtain ⟨lo, _, hlo⟩ := exists_min_image univ ρ hne
  obtain ⟨hi, _, hhi⟩ := exists_max_image univ ρ hne
  let a := ρ lo / 2
  let b := 2 * ρ hi
  let R := b / a
  have ha : 0 < a := half_pos (hρ lo)
  have hab : a ≤ b := by
    change ρ lo / 2 ≤ 2 * ρ hi
    linarith [hhi lo (mem_univ _), hρ hi]
  have hR : 1 ≤ R := (le_div_iff₀ ha).2 (by simpa only [one_mul] using hab)
  have hR0 := zero_le_one.trans hR
  have hb : ρ hi < b := by
    change ρ hi < 2 * ρ hi
    linarith [hρ hi]
  have hbox : ∀ᶠ m in atTop, ∀ c, (n m c : ℝ) / m ∈ Set.Ioo a b :=
    eventually_all.2 fun c => (hn c).eventually (Ioo_mem_nhds
      ((half_lt_self (hρ lo)).trans_le (hlo c (mem_univ c)))
      ((hhi c (mem_univ c)).trans_lt hb))
  have hbal : ∀ᶠ m in atTop, Balanced (n m) R (a * m) := by
    filter_upwards [hbox, tendsto_natCast_atTop_atTop.eventually_ge_atTop (1 / a),
      eventually_gt_atTop 0] with m hm hm1 hm0
    have hmpos : (0 : ℝ) < m := Nat.cast_pos.mpr hm0
    refine ⟨(div_le_iff₀' ha).1 hm1, hR, fun c => ((lt_div_iff₀ hmpos).1 (hm c).1).le,
      fun c => ((div_lt_iff₀ hmpos).1 (hm c).2).le.trans_eq ?_⟩
    dsimp only [R]
    field_simp [ha.ne'] <;> ring
  let J := Kstar R ((S.M : ℝ) + 1)
  refine ⟨a, R, J, ha, Kstar_nonneg _ _, hbal, ?_⟩
  intro δ hδ
  obtain ⟨q, hq⟩ := exists_nat_ge (3 / δ)
  have hδq : 3 ≤ δ * q := (div_le_iff₀' hδ).1 hq
  obtain ⟨H, hH, hreads⟩ := boundedReads_compl_le P R q
  let B := 1 / a ^ 2 + R * a * H
  -- Absorb the finite prefix into the inverse-square constant.
  refine rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one)
    (b := fun m => ENNReal.ofReal B / (m : ENNReal) ^ 2) ?_
    ⟨ENNReal.ofReal B, ENNReal.ofReal_ne_top, fun _ _ => le_rfl⟩
  filter_upwards [hbal, eventually_ge_atTop 1] with m hm hm1
  have hm1' : (1 : ℝ) ≤ m := by exact_mod_cast hm1
  have hmpos : (0 : ℝ) < m := zero_lt_one.trans_le hm1'
  -- The Gaussian operator tail at linear width is bounded by 1/(a m)².
  have hop := operatorEvent_compl_Kstar S (n m) hm (J := (S.M : ℝ) + 1)
    (by linarith) (le_add_of_nonneg_left (Nat.cast_nonneg _))
  have hop' : law S (n m) (operatorEvent S (n m) J)ᶜ ≤
      ENNReal.ofReal ((1 / a ^ 2) / (m : ℝ) ^ 2) := by
    refine hop.trans (ENNReal.ofReal_le_ofReal ?_)
    calc
      _ ≤ Real.exp (-(2 * (a * m))) := by linarith [Real.exp_pos (-(2 * (a * m)))]
      _ ≤ 4 / (2 * (a * m)) ^ 2 := by
        rw [le_div_iff₀ (by positivity), mul_comm]
        exact (pow_mul_exp_neg_le_pow 2 (ν := 2 * (a * m)) (by positivity)).trans_eq (by norm_num)
      _ = _ := by field_simp [ha.ne', hmpos.ne'] <;> ring
  -- The cutoff's q-th power absorbs the linear count of reads and two more powers of m.
  have hpow : (m : ℝ) ^ 3 ≤ ((m : ℝ) ^ δ) ^ q := by
    rw [← Real.rpow_mul_natCast hmpos.le, ← Real.rpow_natCast (m : ℝ) 3]
    exact Real.rpow_le_rpow_of_exponent_le hm1' hδq
  have hread : law S (n m) (boundedReads S T (n m) ((m : ℝ) ^ δ))ᶜ ≤
      ENNReal.ofReal ((R * a * H) / (m : ℝ) ^ 2) := by
    refine (hreads (n m) _ _ hm (Real.rpow_pos_of_pos hmpos δ)).trans (ENNReal.ofReal_le_ofReal ?_)
    calc
      _ ≤ R * (a * m) * H / (m : ℝ) ^ 3 :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) hpow
      _ = _ := by field_simp [hmpos.ne'] <;> ring
  rw [Set.compl_inter, ← ofReal_div_pow B (by omega : m ≠ 0) 2]
  refine (measure_union_le _ _).trans ((add_le_add hop' hread).trans_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← add_div]

omit [DecidableEq C] [Fintype C] in
open ProbabilityTheory Metric in
/-- The Gaussian distance tail (`measureReal_le_infDist_le`) at order `2k` bounds the mass of raw seeds `r`-separated from a half-mass set. -/
theorem measureReal_le_of_separated_seeds {N : C → ℕ} {A B : Set (WIdx S N → ℝ)} (k : ℕ)
    {r : ℝ} (hr : 0 < r) (hA : 1 / 2 ≤ (law S N).real A)
    (hsep : ∀ V ∈ B, ∀ W ∈ A, r ≤ Real.sqrt (∑ i, (V i - W i) ^ 2)) :
    (law S N).real B ≤ (k + Real.sqrt 2) ^ (2 * k) / r ^ (2 * k) := by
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
    -- The seed equivalence and its inverse preserve each raw coordinate.
    simpa only [e, EuclideanSpace.dist_eq, MeasurableEquiv.toLp_apply,
      MeasurableEquiv.toLp_symm_apply, PiLp.toLp_apply, Real.dist_eq, sq_abs] using
      hsep V hV (e.symm y) hy
  calc
    (law S N).real B ≤ (law S N).real (e ⁻¹' F) := measureReal_mono hsub
    _ = (stdGaussian _).real F := (hmap F).symm
    _ ≤ _ := ProgramsAS.measureReal_le_infDist_le hA' k hr

#print axioms clipped_moment_sensitivity

end TensorEngine.ProgramsModes
