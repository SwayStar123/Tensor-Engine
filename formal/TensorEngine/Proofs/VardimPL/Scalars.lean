/- VarDim initial scalars (TP2 [F:298-301], TP3 [A:311]) on the shipped evaluator: a jointly pseudo-Lipschitz
   feedback program reads its scalar registers `c ∈ ℝ^r` as its first `r` moments (`Spec.setScalars`). The clipped
   execution agrees with the original while the reads stay in the clipping interval; the clipped program moves
   Lipschitz-ly in `c` (feedback stability `outVec_outMoment_sub_le_with` with the register gap as source), and its
   clipped class average is Lipschitz in `c` and in the seed. -/
import TensorEngine.Proofs.ProgramsModes.VarDim

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip clip_of_abs_le)
open ProgramsModes (classRows boundedReads)

variable {C : Type} [DecidableEq C] {r : ℕ}

/-- The program reading the scalar registers `c` as its first `r` moments, through constant moment maps. -/
def Spec.setScalars (S : Spec C) (c : Fin r → ℝ) : Spec C :=
  { S with ψ := fun b μ u => if h : b < r then c ⟨b, h⟩ else S.ψ b μ u }

variable {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

omit [DecidableEq C] in
/-- Constant moment maps keep the joint pseudo-Lipschitz constants. -/
theorem FeedbackPLProgram.setScalars (P : FeedbackPLProgram S T L p) (c : Fin r → ℝ) :
    FeedbackPLProgram (S.setScalars c) T L p := by
  refine ⟨P.L_nonneg, P.input_pl, fun b hb => ?_⟩
  by_cases h : b < r
  · intro v v'
    simp only [Spec.setScalars, dite_eq_left h, sub_self, abs_zero]
    exact mul_nonneg (mul_nonneg P.L_nonneg (by positivity)) (norm_nonneg _)
  · simpa only [Spec.setScalars, dite_eq_right h] using P.moment_pl b hb

omit [DecidableEq C] in
/-- With registers in the ball of radius `R`, the biases are at most those of `S` plus `R`. -/
theorem setScalars_bias {c : Fin r → ℝ} {R : ℝ} (hc : ‖c‖ ≤ R) : ∀ k < T,
    |(S.setScalars c).σ k * (S.setScalars c).φ k 0 0| ≤
        ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) + R ∧
      |(S.setScalars c).ψ k 0 0| ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) + R := fun k hk => by
  have hR : 0 ≤ R := (norm_nonneg c).trans hc
  obtain ⟨h1, h2⟩ := bias_le S T k hk
  refine ⟨le_add_of_le_of_nonneg h1 hR, ?_⟩
  by_cases h : k < r
  · simp only [Spec.setScalars, dite_eq_left h]
    have hs : 0 ≤ ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) :=
      sum_nonneg fun j _ => add_nonneg (abs_nonneg _) (abs_nonneg _)
    have hck := norm_le_pi_norm c ⟨k, h⟩
    rw [Real.norm_eq_abs] at hck
    linarith
  · simpa only [Spec.setScalars, dite_eq_right h] using le_add_of_le_of_nonneg h2 hR

/-! ### Agreement of the clipped and original executions -/

variable (S) in
/-- While the original reads before `j` lie in `[-U, U]`, the clipped program's `j`-th read is the original's. -/
theorem clipped_read_eq {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) (W : WIdx S N → ℝ) {j : ℕ}
    (hb : ∀ a < j, |outMoment S N W a| ≤ U ∧ ∀ i, |outVec S N W a i| ≤ U) :
    outMoment (S.clipped U) N W j = outMoment S N W j ∧ outVec (S.clipped U) N W j = outVec S N W j := by
  obtain ⟨he, hm⟩ := ProgramsModes.clipped_agree S hU W (j + 1) fun a ha => hb a (by omega)
  refine ⟨hm j (Nat.lt_succ_self j), ?_⟩
  have e1 := execute_at (S.clipped U) N W (Fin.last j)
  have e2 := execute_at S N W (Fin.last j)
  rw [Fin.val_last] at e1 e2
  have h : next (S.clipped U) N W (execute (S.clipped U) N W j) = next S N W (execute S N W j) :=
    e1.symm.trans ((congrFun he _).trans e2)
  unfold outVec nextE
  rw [h]
  rfl

/-- Reads of the clipped program in `[-U, U]` are the original's, which therefore lie there too. -/
theorem boundedReads_of_clipped {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads (S.clipped U) T N U) : W ∈ boundedReads S T N U := by
  have key : ∀ j < T, |outMoment S N W j| ≤ U ∧ ∀ i, |outVec S N W j i| ≤ U := by
    intro j
    induction j using Nat.strong_induction_on with
    | _ j ih =>
      intro hj
      obtain ⟨hm, hv⟩ := clipped_read_eq S hU W fun a ha => ih a ha (ha.trans hj)
      rw [← hm, ← hv]
      exact hW ⟨j, hj⟩
  exact fun k => key k k.isLt

/-! ### The clipped program is Lipschitz in the registers -/

omit [DecidableEq C] in
/-- The register moments of the clipped program are the registers. -/
private theorem setScalars_clipped_psi {c : Fin r → ℝ} {U : ℝ} {b : ℕ} (h : b < r) (μ u : Fin b → ℝ) :
    ((S.setScalars c).clipped U).ψ b μ u = c ⟨b, h⟩ := by
  simp only [Spec.clipped, Spec.setScalars, dite_eq_left h]

omit [DecidableEq C] in
/-- Past the registers, the clipped moment maps do not depend on the registers. -/
private theorem setScalars_clipped_psi_eq {c c' : Fin r → ℝ} {U : ℝ} {b : ℕ} (h : ¬b < r) :
    ((S.setScalars c).clipped U).ψ b = ((S.setScalars c').clipped U).ψ b := by
  funext μ u
  simp only [Spec.clipped, Spec.setScalars, dite_eq_right h]

/-- Feedback stability (`outVec_outMoment_sub_le_with`) with the register gap as source: on the operator event, the
    clipped programs at `c` and `c'` move every vector and scaled moment by `(k+1) √ν Σ|c - c'| ((1+J)(1+√R L_U))^k`. -/
theorem setScalars_clipped_gap (P : FeedbackPLProgram S T L p) {N : C → ℕ} {R ν J U : ℝ} (hB : Balanced N R ν)
    (hJ : 0 ≤ J) (hU : 0 ≤ U) {W : WIdx S N → ℝ} (hW : W ∈ operatorEvent S N J) (c c' : Fin r → ℝ) (k : Fin T) :
    rowNorm N (S.outputClass k) (fun i => execute ((S.setScalars c).clipped U) N W T k i -
        execute ((S.setScalars c').clipped U) N W T k i) +
      Real.sqrt ν * |outMoment ((S.setScalars c).clipped U) N W k - outMoment ((S.setScalars c').clipped U) N W k| ≤
      (k + 1) * (Real.sqrt ν * ∑ b, |c b - c' b|) *
        ((1 + J) * (1 + Real.sqrt R * (L * (1 + 2 * U) ^ p))) ^ (k : ℕ) := by
  have P₁ := (P.setScalars c).clipped hU
  have hLu : 0 ≤ L * (1 + 2 * U) ^ p := P₁.L_nonneg
  -- A register moment map is the register; the other moment maps are shared.
  have hψ : ∀ k < T, ∀ μ u, |((S.setScalars c).clipped U).ψ k μ u - ((S.setScalars c').clipped U).ψ k μ u| ≤
      ∑ b, |c b - c' b| := by
    intro k _ μ u
    by_cases hr : k < r
    · rw [setScalars_clipped_psi hr, setScalars_clipped_psi hr]
      exact single_le_sum (f := fun b => |c b - c' b|) (fun b _ => abs_nonneg _) (mem_univ (⟨k, hr⟩ : Fin r))
    · rw [setScalars_clipped_psi_eq (c' := c') hr, sub_self, abs_zero]
      exact sum_nonneg fun _ _ => abs_nonneg _
  have h := outVec_outMoment_sub_le_with ((S.setScalars c).clipped U) P₁ (bias_le _ T) hB hJ
    ((S.setScalars c').clipped U).ψ hψ hW hW k.isLt
  have hmax : max (L * (1 + 2 * U) ^ p) (Real.sqrt R * (L * (1 + 2 * U) ^ p)) =
      Real.sqrt R * (L * (1 + 2 * U) ^ p) :=
    max_eq_right (le_mul_of_one_le_left hLu (Real.one_le_sqrt.2 hB.R_one_le))
  simp only [sub_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, sum_const_zero, Real.sqrt_zero,
    mul_zero, zero_add, hmax] at h
  have e1 := execute_at ((S.setScalars c).clipped U) N W k
  have e2 := execute_at ((S.setScalars c').clipped U) N W k
  rw [e1, e2]
  exact h

/-! ### Clipped class averages -/

section Average

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

omit [DecidableEq C] in
/-- A coordinate is at most the row norm. -/
theorem abs_le_rowNorm {N : C → ℕ} {a : C} (x : ℕ → ℝ) (i : Fin (N a)) : |x i| ≤ rowNorm N a x := by
  simpa only [rowNorm, rowVec, WithLp.ofLp_toLp, Real.norm_eq_abs] using PiLp.norm_apply_le (rowVec N a x) i

variable (S) in
/-- A clipped test's class average moves by `|L_f| (1 + 2U)^{p_f}` times the moment gaps and the column gaps,
    normalised by the class width. -/
theorem avg_clipTest_sub_le (hf : Limits.PseudoLipschitz f Lf pf) {U : ℝ} (hU : 0 ≤ U) {N : C → ℕ} {cl : C}
    (hn : 0 < N cl) (μ μ' : Fin T → ℝ) (H H' : Fin T → ℕ → ℝ) :
    |(∑ i : Fin (N cl), clipTest U f (Fin.append μ (history S cl H i))) / N cl -
        (∑ i : Fin (N cl), clipTest U f (Fin.append μ' (history S cl H' i))) / N cl| ≤
      |Lf| * (1 + 2 * U) ^ pf *
        (∑ b, |μ b - μ' b| +
          ∑ j : Fin T, rowNorm N (S.outputClass j) (fun i => H j i - H' j i) / Real.sqrt (N cl)) := by
  have hL : 0 ≤ |Lf| * (1 + 2 * U) ^ pf := by positivity
  refine (abs_rowMap_avg_sub_le (f := fun μ u => clipTest U f (Fin.append μ u)) hn hL
    (fun μ μ' u u' => (clipTest_sub_le hf hU _ _).trans_eq (by rw [sum_abs_append_sub])) μ μ' _ _).trans ?_
  gcongr with j
  exact norm_history_sub_le S cl H H' j

/-- The clipped class average with registers `c` on the seed `W`. -/
def clipAvg (S : Spec C) (T : ℕ) (cl : C) (f : (Fin (T + T) → ℝ) → ℝ) (U : ℝ) (c : Fin r → ℝ) (N : C → ℕ)
    (W : WIdx S N → ℝ) : ℝ :=
  (∑ i : Fin (N cl), clipTest U f (classRows ((S.setScalars c).clipped U) T cl N W i)) / N cl

/-- Two clipped class averages differ by at most `|L_f| (1+2U)^{p_f} / √ν` times the summed vector and scaled moment
    gaps of their executions. -/
theorem clipAvg_sub_le (hf : Limits.PseudoLipschitz f Lf pf) {U : ℝ} (hU : 0 ≤ U) {N : C → ℕ} {R ν : ℝ}
    (hB : Balanced N R ν) (cl : C) (c c' : Fin r → ℝ) (W W' : WIdx S N → ℝ) :
    |clipAvg S T cl f U c N W - clipAvg S T cl f U c' N W'| ≤ |Lf| * (1 + 2 * U) ^ pf / Real.sqrt ν *
      ∑ k : Fin T, (rowNorm N (S.outputClass k) (fun i => execute ((S.setScalars c).clipped U) N W T k i -
          execute ((S.setScalars c').clipped U) N W' T k i) +
        Real.sqrt ν *
          |outMoment ((S.setScalars c).clipped U) N W k - outMoment ((S.setScalars c').clipped U) N W' k|) := by
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hsn : Real.sqrt ν ≤ Real.sqrt (N cl) := Real.sqrt_le_sqrt (hB.lower cl)
  have h := avg_clipTest_sub_le S hf hU (hB.pos cl) (fun b => outMoment ((S.setScalars c).clipped U) N W b)
    (fun b => outMoment ((S.setScalars c').clipped U) N W' b) (execute ((S.setScalars c).clipped U) N W T)
    (execute ((S.setScalars c').clipped U) N W' T)
  refine h.trans ?_
  have key : ∑ b : Fin T,
      |outMoment ((S.setScalars c).clipped U) N W b - outMoment ((S.setScalars c').clipped U) N W' b| +
      ∑ j : Fin T, rowNorm N (S.outputClass j) (fun i => execute ((S.setScalars c).clipped U) N W T j i -
        execute ((S.setScalars c').clipped U) N W' T j i) / Real.sqrt (N cl) ≤
      (∑ k : Fin T, (rowNorm N (S.outputClass k) (fun i => execute ((S.setScalars c).clipped U) N W T k i -
          execute ((S.setScalars c').clipped U) N W' T k i) +
        Real.sqrt ν * |outMoment ((S.setScalars c).clipped U) N W k -
          outMoment ((S.setScalars c').clipped U) N W' k|)) / Real.sqrt ν := by
    rw [sum_add_distrib, add_div, sum_div, sum_div, add_comm (∑ k : Fin T, _ / Real.sqrt ν)]
    refine add_le_add (le_of_eq (sum_congr rfl fun b _ => by field_simp)) (sum_le_sum fun j _ => ?_)
    exact div_le_div_of_nonneg_left (norm_nonneg _) hν hsn
  calc _ ≤ |Lf| * (1 + 2 * U) ^ pf * ((∑ k : Fin T, (rowNorm N (S.outputClass k)
          (fun i => execute ((S.setScalars c).clipped U) N W T k i - execute ((S.setScalars c').clipped U) N W' T k i) +
        Real.sqrt ν * |outMoment ((S.setScalars c).clipped U) N W k -
          outMoment ((S.setScalars c').clipped U) N W' k|)) / Real.sqrt ν) :=
        mul_le_mul_of_nonneg_left key (by positivity)
    _ = _ := by ring

variable (S) in
/-- In the clipping interval, the clipped test on the clipped class row is the test on the original row. -/
theorem clipTest_classRows_clipped {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (cl : C) (i : Fin (N cl)) (f : (Fin (T + T) → ℝ) → ℝ) :
    clipTest U f (classRows (S.clipped U) T cl N W i) = f (classRows S T cl N W i) := by
  rw [ProgramsModes.classRows_clipped hU hW cl]
  unfold clipTest
  apply congrArg f
  funext t
  apply Limits.clip_of_abs_le
  refine Fin.addCases (fun b => ?_) (fun j => ?_) t
  · simpa only [classRows, Fin.append_left] using (hW b).1
  · -- The class mask selects either the executed coordinate or zero.
    by_cases hc : S.outputClass j = cl
    · have hi : (i : ℕ) < N (S.outputClass j) := by simpa only [hc] using i.isLt
      simpa only [classRows, Fin.append_right, history, ite_eq_left hc, execute_eq_outVec,
        Programs.eg, dite_eq_left hi] using (hW j).2 ⟨i, hi⟩
    · simpa only [classRows, Fin.append_right, history, ite_eq_right hc, abs_zero] using hU

/-- In the clipping interval, the clipped class average is the original one. -/
theorem avg_eq_clipAvg {U : ℝ} (hU : 0 ≤ U) {N : C → ℕ} {cl : C} (c : Fin r → ℝ) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads (S.setScalars c) T N U) :
    (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl = clipAvg S T cl f U c N W := by
  unfold clipAvg
  congr 1
  exact sum_congr rfl fun i _ => (clipTest_classRows_clipped (S.setScalars c) hU hW cl i f).symm

omit [DecidableEq C] in
/-- The clipped program's growth factor raised to at most the horizon is polynomial in the clipping level. -/
private theorem clipQ_pow_le {a J U : ℝ} (ha : 0 ≤ a) (hJ : 0 ≤ J) (hU : 1 ≤ U) (p : ℕ) {k T : ℕ} (hk : k ≤ T) :
    ((1 + J) * (1 + a * (1 + 2 * U) ^ p)) ^ k ≤ ((1 + J) * ((1 + a) * 3 ^ p)) ^ T * U ^ (p * T) := by
  have hβ : 1 ≤ (1 + J) * ((1 + a) * 3 ^ p) :=
    one_le_mul_of_one_le_of_one_le (by linarith)
      (one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ (by norm_num)))
  have hb : (1 + J) * (1 + a * (1 + 2 * U) ^ p) ≤ (1 + J) * ((1 + a) * 3 ^ p) * U ^ p := by
    rw [mul_assoc]
    exact mul_le_mul_of_nonneg_left (one_add_clipLip_le ha p hU) (by linarith)
  calc _ ≤ ((1 + J) * ((1 + a) * 3 ^ p) * U ^ p) ^ k := pow_le_pow_left₀ (by positivity) hb k
    _ = ((1 + J) * ((1 + a) * 3 ^ p)) ^ k * U ^ (p * k) := by rw [mul_pow, ← pow_mul]
    _ ≤ _ := mul_le_mul (pow_le_pow_right₀ hβ hk) (pow_le_pow_right₀ hU (Nat.mul_le_mul_left p hk))
        (by positivity) (by positivity)

/-- The register gap of the clipped programs, with a constant polynomial in the clipping level. -/
theorem setScalars_clipped_poly (P : FeedbackPLProgram S T L p) (R₀ J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ {N : C → ℕ} {ν U : ℝ}, Balanced N R₀ ν → 1 ≤ U → ∀ W ∈ operatorEvent S N J,
      ∀ (c c' : Fin r → ℝ) (k : Fin T),
        rowNorm N (S.outputClass k) (fun i => execute ((S.setScalars c).clipped U) N W T k i -
            execute ((S.setScalars c').clipped U) N W T k i) +
          Real.sqrt ν * |outMoment ((S.setScalars c).clipped U) N W k - outMoment ((S.setScalars c').clipped U) N W k|
          ≤ H * U ^ (p * T) * (Real.sqrt ν * ∑ b, |c b - c' b|) := by
  have hL := P.L_nonneg
  refine ⟨((T : ℝ) + 1) * ((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T, by positivity,
    fun {N ν U} hB hU W hW c c' k => (setScalars_clipped_gap P hB hJ (by linarith) hW c c' k).trans ?_⟩
  have hs : 0 ≤ Real.sqrt ν * ∑ b, |c b - c' b| := by positivity
  have hq := clipQ_pow_le (a := Real.sqrt R₀ * L) (by positivity) hJ hU p k.isLt.le
  rw [mul_assoc (Real.sqrt R₀) L] at hq
  have hk : (k : ℝ) + 1 ≤ T + 1 := by exact_mod_cast Nat.succ_le_succ k.isLt.le
  calc _ ≤ ((T : ℝ) + 1) * (Real.sqrt ν * ∑ b, |c b - c' b|) *
        (((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T * U ^ (p * T)) :=
        mul_le_mul (mul_le_mul_of_nonneg_right hk hs) hq (by positivity) (by positivity)
    _ = _ := by ring

/-- The clipped class average is Lipschitz in the registers on the operator event, with a constant polynomial in
    the clipping level. -/
theorem clipAvg_scalars_poly (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (cl : C)
    (R₀ J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ {N : C → ℕ} {ν U : ℝ}, Balanced N R₀ ν → 1 ≤ U → ∀ W ∈ operatorEvent S N J,
      ∀ c c' : Fin r → ℝ, |clipAvg S T cl f U c N W - clipAvg S T cl f U c' N W| ≤
        H * U ^ (pf + p * T) * ∑ b, |c b - c' b| := by
  obtain ⟨H, hH, hgap⟩ := setScalars_clipped_poly P R₀ J hJ (r := r)
  refine ⟨|Lf| * 3 ^ pf * T * H, by positivity, fun {N ν U} hB hU W hW c c' => ?_⟩
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hU0 : 0 ≤ U := by linarith
  have hf3 : (1 + 2 * U) ^ pf ≤ 3 ^ pf * U ^ pf := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith) pf
  refine (clipAvg_sub_le hf hU0 hB cl c c' W W).trans ?_
  have hsum := sum_le_sum fun (k : Fin T) (_ : k ∈ univ) => hgap hB hU W hW c c' k
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  have hs : 0 ≤ ∑ b, |c b - c' b| := sum_nonneg fun _ _ => abs_nonneg _
  calc _ ≤ |Lf| * (1 + 2 * U) ^ pf / Real.sqrt ν * (T * (H * U ^ (p * T) * (Real.sqrt ν * ∑ b, |c b - c' b|))) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ = |Lf| * (1 + 2 * U) ^ pf * T * H * U ^ (p * T) * ∑ b, |c b - c' b| := by
        field_simp
    _ ≤ |Lf| * (3 ^ pf * U ^ pf) * T * H * U ^ (p * T) * ∑ b, |c b - c' b| := by gcongr
    _ = _ := by ring

/-- On the operator event, the clipped class average is Lipschitz in the seed, uniformly over registers in a ball,
    with a constant polynomial in the clipping level (`outVec_outMoment_sub_le_with`). -/
theorem clipAvg_seed_poly (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (cl : C)
    (R₀ J R : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ {N : C → ℕ} {ν U : ℝ}, Balanced N R₀ ν → 1 ≤ U → ∀ W ∈ operatorEvent S N J,
      ∀ W' ∈ operatorEvent S N J, ∀ c : Fin r → ℝ, ‖c‖ ≤ R →
        |clipAvg S T cl f U c N W - clipAvg S T cl f U c N W'| ≤
          H * U ^ (pf + p * T) / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  set B := ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) + R
  have hL := P.L_nonneg
  refine ⟨|Lf| * 3 ^ pf * T * (((T : ℝ) + 1) * Real.sqrt R₀ * |B| *
    ((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T), by positivity, fun {N ν U} hB hU W hW W' hW' c hc => ?_⟩
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  have hU0 : 0 ≤ U := by linarith
  have hR1 : 1 ≤ Real.sqrt R₀ := Real.one_le_sqrt.2 hB.R_one_le
  set S' := (S.setScalars c).clipped U
  have P' := (P.setScalars c).clipped hU0
  have hLu : 0 ≤ L * (1 + 2 * U) ^ p := P'.L_nonneg
  have hb : ∀ k < T, |S'.σ k * S'.φ k 0 0| ≤ B ∧ |S'.ψ k 0 0| ≤ B := fun k hk => by
    rw [(clipped_bias (S := S.setScalars c) hU0 k).1, (clipped_bias (S := S.setScalars c) hU0 k).2]
    exact setScalars_bias hc k hk
  have hB0 : 0 ≤ B := add_nonneg (sum_nonneg fun _ _ => add_nonneg (abs_nonneg _) (abs_nonneg _))
    ((norm_nonneg c).trans hc)
  set d := Real.sqrt (∑ x, (W x - W' x) ^ 2)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hf3 : (1 + 2 * U) ^ pf ≤ 3 ^ pf * U ^ pf := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith) pf
  have hterm (k : Fin T) : rowNorm N (S.outputClass k) (fun i => execute S' N W T k i - execute S' N W' T k i) +
      Real.sqrt ν * |outMoment S' N W k - outMoment S' N W' k| ≤
      ((T : ℝ) + 1) * Real.sqrt R₀ * |B| * ((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T * U ^ (p * T) * d := by
    have he : rowNorm N (S.outputClass k) (fun i => execute S' N W T k i - execute S' N W' T k i) =
        ‖outVec S' N W k - outVec S' N W' k‖ := congrArg norm (rowVec_execute_sub S' W W' k)
    rw [he]
    refine (outVec_outMoment_sub_le S' P' hb hB hJ hW hW' k.isLt).trans ?_
    have hq := clipQ_pow_le (a := Real.sqrt R₀ * L) (by positivity) hJ hU p k.isLt.le
    rw [mul_assoc (Real.sqrt R₀) L, ← max_eq_right (le_mul_of_one_le_left hLu hR1)] at hq
    have hk : (k : ℝ) + 1 ≤ T + 1 := by exact_mod_cast Nat.succ_le_succ k.isLt.le
    unfold lipD
    calc _ ≤ (((T : ℝ) + 1) * Real.sqrt R₀ * |B|) *
          (((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T * U ^ (p * T)) * d := by
          gcongr
          all_goals first | exact le_abs_self B | exact hB0 | exact le_rfl
      _ = _ := by ring
  refine (clipAvg_sub_le hf hU0 hB cl c c W W').trans ?_
  have hsum := sum_le_sum fun (k : Fin T) (_ : k ∈ univ) => hterm k
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
  calc _ ≤ |Lf| * (1 + 2 * U) ^ pf / Real.sqrt ν * (T * (((T : ℝ) + 1) * Real.sqrt R₀ * |B| *
        ((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T * U ^ (p * T) * d)) :=
        mul_le_mul_of_nonneg_left hsum (by positivity)
    _ ≤ |Lf| * (3 ^ pf * U ^ pf) / Real.sqrt ν * (T * (((T : ℝ) + 1) * Real.sqrt R₀ * |B| *
        ((1 + J) * ((1 + Real.sqrt R₀ * L) * 3 ^ p)) ^ T * U ^ (p * T) * d)) := by gcongr
    _ = _ := by
      rw [pow_add]
      ring

end Average

end TensorEngine.VardimReal
