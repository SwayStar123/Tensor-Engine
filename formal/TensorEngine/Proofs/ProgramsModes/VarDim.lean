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
  -- Keep the scalar reads alongside the padded execution at each prefix.
  have run (k : ℕ) : k ≤ T → execute (S.clipped U) N W k = execute S N W k ∧
      ∀ b : Fin k, outMoment (S.clipped U) N W b = outMoment S N W b := by
    induction k with
    | zero => exact fun _ => ⟨rfl, fun b => Fin.elim0 b⟩
    | succ k ih =>
      intro hk
      have hkT : k < T := hk
      obtain ⟨he, hm⟩ := ih hkT.le
      have hμ : (fun b : Fin k => Limits.clip U (outMoment (S.clipped U) N W b)) =
          fun b : Fin k => outMoment S N W b := by
        funext b
        rw [hm b]
        exact Limits.clip_of_abs_le (hW ⟨b, b.isLt.trans hkT⟩).1
      have hh (a : C) (r : ℕ) :
          (fun j => Limits.clip U (history (S.clipped U) a (execute (S.clipped U) N W k) r j)) =
            history S a (execute S N W k) r := by
        rw [he]
        funext j
        refine Limits.clip_of_abs_le (x := history S a (execute S N W k) r j) ?_
        -- Off-class reads and coordinates beyond the output width both read zero.
        unfold history
        split_ifs
        · rw [execute_eq_outVec S (N := N) W j]
          unfold Programs.eg
          split_ifs with hr
          · exact (hW ⟨j, j.isLt.trans hkT⟩).2 ⟨r, hr⟩
          · simpa only [abs_zero] using hU
        · simpa only [abs_zero] using hU
      have hx : input (S.clipped U) N (execute (S.clipped U) N W k) =
          input S N (execute S N W k) := by
        funext r
        rw [input_execute (S.clipped U) N W k r, input_execute S N W k r]
        exact congrArg₂ (fun μ u => S.σ k * S.φ k μ u) hμ (hh (S.inputClass k) r)
      have hm' : outMoment (S.clipped U) N W k = outMoment S N W k := by
        rw [outMoment_eq (S.clipped U) N W k, outMoment_eq S N W k]
        apply congrArg (fun z : ℝ => z / N (S.momentClass k))
        exact Finset.sum_congr rfl fun r _ => congrArg₂ (S.ψ k) hμ (hh (S.momentClass k) r)
      constructor
      · -- Both last vectors apply the same oriented matrix to the same input.
        exact congrArg₂ (Fin.snoc (α := fun _ : Fin (k + 1) => ℕ → ℝ)) he
          (congrArg (applyOp S N W k) hx)
      · exact fun b => Fin.lastCases hm' (fun j => hm j) b
  obtain ⟨he, hm⟩ := run T le_rfl
  funext i
  exact congrArg₂ (fun (μ : Fin T → ℝ) (G : Fin T → ℕ → ℝ) => Fin.append μ (history S c G i))
    (funext hm) he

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

include P in
/-- One Markov bound covers all reads, at a cost of at most the largest class width. -/
private theorem boundedReads_compl_le (R : ℝ) (q : ℕ) :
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
  have hwidth : 1 ≤ R * ν := one_le_mul_of_one_le_of_one_le hB.R_one_le hB.one_le
  have hwidth0 := zero_le_one.trans hwidth
  -- A failed read contributes its full power after multiplying by the width bound.
  have hsub : (boundedReads S T N U)ᶜ ⊆ {W | U ^ q ≤ R * ν * Y W} := by
    intro W hW
    by_contra hnW
    have hsmall : R * ν * Y W < U ^ q := lt_of_not_ge hnW
    apply hW
    intro k
    have hk : X k W ≤ Y W := single_le_sum (fun j _ => hx j W) (mem_univ k)
    have bound (x : ℝ) (h : |x| ^ q ≤ R * ν * Y W) : |x| ≤ U := by
      by_contra! hgt
      exact (not_lt_of_ge (pow_le_pow_left₀ hU.le hgt.le q)) (h.trans_lt hsmall)
    refine ⟨bound _ (((le_add_of_nonneg_right (empMoment_nonneg N W k q)).trans hk).trans
      (le_mul_of_one_le_left (hy W) hwidth)), fun i => bound _ ?_⟩
    -- The full output-class sum contains the power at the selected coordinate.
    calc
      |outVec S N W k i| ^ q ≤ ∑ j, |outVec S N W k j| ^ q :=
        single_le_sum (f := fun j : Fin (N (S.outputClass k)) => |outVec S N W k j| ^ q)
          (fun j _ => pow_nonneg (abs_nonneg (outVec S N W k j)) q) (mem_univ i)
      _ = (N (S.outputClass k) : ℝ) * empMoment S N W k q := by
        rw [empMoment, mul_div_cancel₀ _ (Nat.cast_ne_zero.mpr (hB.pos _).ne')]
      _ ≤ R * ν * Y W := mul_le_mul (hB.upper _)
        ((le_add_of_nonneg_left (pow_nonneg (abs_nonneg _) q)).trans hk)
        (empMoment_nonneg N W k q) hwidth0
  refine (measure_mono hsub).trans ((Univ.meas_ge_le_ofReal_integral
    (hY.const_mul (R * ν)) (fun W => mul_nonneg hwidth0 (hy W)) (pow_pos hU q)).trans ?_)
  apply ENNReal.ofReal_le_ofReal
  rw [integral_const_mul]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hmean hwidth0) (pow_pos hU q).le

variable [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include P hρ hn in
/-- P71 (1.1)–(1.2) and (3.1) localize all reads at any positive polynomial cutoff. -/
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
  rw [Set.compl_inter, ← ofReal_div_sq B (by omega : m ≠ 0)]
  refine (measure_union_le _ _).trans ((add_le_add hop' hread).trans_eq ?_)
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← add_div]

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
    -- The seed equivalence and its inverse preserve each raw coordinate.
    simpa only [e, EuclideanSpace.dist_eq, MeasurableEquiv.toLp_apply,
      MeasurableEquiv.toLp_symm_apply, PiLp.toLp_apply, Real.dist_eq, sq_abs] using
      hsep V hV (e.symm y) hy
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
  exact ((measure_mono hsub).trans (measure_union_le _ _)).trans (add_le_add le_rfl hlocal)

include P hρ hn in
/-- Along a positive real-ratio path, a small polynomial cutoff gives P68's summable deviations. -/
theorem classAverage_complete (c : C) : (classRowModel S T c ρ n).CompleteAverages := by
  intro f Lf pf hf
  obtain ⟨a, R, J, ha, hJ, hbal, htail⟩ := classReads_localization P hρ hn
  obtain ⟨H, e, hlip⟩ := classAverage_local_lipschitz P c R J hJ f Lf pf hf
  -- Reserve one factor of the cutoff to absorb the fixed Lipschitz constant.
  let δ : ℝ := (1 / 4 : ℝ) / ((e + 1 : ℕ) : ℝ)
  have he : 0 < ((e + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos e)
  have hδ : 0 < δ := div_pos (by norm_num) he
  have hδe : δ * ((e + 1 : ℕ) : ℝ) = 1 / 4 := div_mul_cancel₀ _ he.ne'
  let U (m : ℕ) : ℝ := (m : ℝ) ^ δ
  have hUlim : Tendsto U atTop atTop :=
    (tendsto_rpow_atTop hδ).comp tendsto_natCast_atTop_atTop
  let G (m : ℕ) := operatorEvent S (n m) J ∩ boundedReads S T (n m) (U m)
  -- Localization controls the complement of the set on which concentration needs the bound.
  refine invSq_of_local_lipschitz (S := S) (n := n)
    (classAverage_cvp c P hρ hn f Lf pf hf) G (htail δ hδ) ?_
  filter_upwards [hbal, eventually_gt_atTop (0 : ℕ), hUlim.eventually_ge_atTop 1,
    hUlim.eventually_ge_atTop (|H| * 2 ^ e / Real.sqrt a)] with m hB hm hU hH W hW W' hW'
  have hm' : 0 < (m : ℝ) := Nat.cast_pos.mpr hm
  have hU0 : 0 ≤ U m := zero_le_one.trans hU
  have hbase : 0 ≤ 1 + U m := add_nonneg zero_le_one hU0
  have hconst := (div_le_iff₀ (Real.sqrt_pos.mpr ha)).mp hH
  -- The e+1 cutoff factors give m^(1/4), written to cancel the square-root denominator.
  have hpower : U m ^ (e + 1) = (m : ℝ) ^ (-(1 / 4 : ℝ)) * Real.sqrt m := by
    dsimp only [U]
    rw [← Real.rpow_mul_natCast hm'.le δ (e + 1), hδe,
      Real.sqrt_eq_rpow, ← Real.rpow_add hm', show -(1 / 4 : ℝ) + 1 / 2 = 1 / 4 by norm_num]
  have hlocal := hlip (n m) (a * m) (U m) hB hU W hW W' hW'
  refine hlocal.trans (mul_le_mul_of_nonneg_right ?_ (Real.sqrt_nonneg _))
  apply (div_le_iff₀ (Real.sqrt_pos.mpr (mul_pos ha hm'))).2
  calc
    H * (1 + U m) ^ e ≤ |H| * (2 * U m) ^ e :=
      mul_le_mul (le_abs_self _) (pow_le_pow_left₀ hbase (by linarith only [hU]) e)
        (pow_nonneg hbase e) (abs_nonneg _)
    _ = (|H| * 2 ^ e) * U m ^ e := by rw [mul_pow, mul_assoc]
    _ ≤ (U m * Real.sqrt a) * U m ^ e := mul_le_mul_of_nonneg_right hconst (pow_nonneg hU0 e)
    _ = U m ^ (e + 1) * Real.sqrt a := by
      rw [pow_succ]
      ring
    _ = _ := by
      rw [hpower, Real.sqrt_mul ha.le]
      ring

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
    calc
      _ = empiricalAverage S.dropMoments (n m) (execute S.dropMoments (n m) W T) c f := by
        simp only [empiricalAverage, g, classRows, Fin.append_right]
      -- The class mask is identical, so transport the execution through the same average.
      _ = _ := congrArg (fun G : Fin T → ℕ → ℝ => empiricalAverage S (n m) G c f)
        (execute_dropMoments S Q.momentFree (n m) W (k := T) le_rfl)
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
