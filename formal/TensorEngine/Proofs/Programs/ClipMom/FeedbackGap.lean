/- P71 Lemma 8 for feedback programs, bias-free and explicit (p7c (5.6)-(5.11)): against the clipped program, the
   input and scalar gaps obey the joint recursion `GapRec`, so `Executes.mean_sq_gap_le` bounds the second moment of
   the clipping gap by the moments of earlier instructions only. -/
import TensorEngine.Proofs.Programs.ClipMom.Feedback
import TensorEngine.Proofs.Programs.ClipMom.ProfileMoments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open Programs.ClipMom

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (N : C → ℕ)

/-- P71 (4.18)–(4.19) for an input: against the clipped program on a history `G`, the gap is the defect plus the
    clipped Lipschitz constant times the scalar and history gaps. -/
theorem FeedbackPLProgram.input_gap_le (P : FeedbackPLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {j : ℕ} (hj : j < T)
    (W : WIdx S N → ℝ) (G : Fin j → ℕ → ℝ) :
    rowNorm N (S.inputClass j) (input S N (execute S N W j) - input (S.clipped K) N G) ≤
      ‖clipDefect S N K W j‖ + L * (1 + 2 * K) ^ p * (Real.sqrt (N (S.inputClass j)) *
        ∑ b : Fin j, |outMoment S N W b - moments (S.clipped K) N G b| +
          ∑ l : Fin j, rowNorm N (S.outputClass l) (execute S N W j l - G l)) := by
  let c := S.inputClass j
  let d : Vec (N c) := WithLp.toLp 2 fun i => input S N (execute S N W j) i - input (S.clipped K) N G i
  have hc := P.clipped hK
  have he : d - clipDefect S N K W j = WithLp.toLp 2 fun i : Fin (N c) =>
      (S.clipped K).σ j * (S.clipped K).φ j (fun b => outMoment S N W b) (history S c (execute S N W j) i) -
        (S.clipped K).σ j * (S.clipped K).φ j (fun b => moments (S.clipped K) N G b) (history S c G i) := by
    ext i
    have e2 : input (S.clipped K) N G i = (S.clipped K).σ j *
        (S.clipped K).φ j (fun b => moments (S.clipped K) N G b) (history S c G i) := rfl
    simp only [d, clipDefect, PiLp.sub_apply, input_execute, e2]
    ring
  have hf : ‖d - clipDefect S N K W j‖ ≤ L * (1 + 2 * K) ^ p * (Real.sqrt (N c) *
      ∑ b : Fin j, |outMoment S N W b - moments (S.clipped K) N G b| +
        ∑ l : Fin j, rowNorm N (S.outputClass l) (execute S N W j l - G l)) := by
    rw [he]
    refine ((norm_rowMap_sub_le hc.L_nonneg hc.Lm_nonneg (hc.input_lip j hj) _ _ _ _).trans_eq
      (mul_add _ _ _).symm).trans ?_
    gcongr with l
    · exact hc.L_nonneg
    · exact norm_history_sub_le S c (execute S N W j) G l
  exact (norm_le_norm_add_norm_sub' d (clipDefect S N K W j)).trans (add_le_add le_rfl hf)

/-- P71 (4.18)–(4.19) for a moment: against the clipped program on a history `G`, the scalar gap is the defect's mean
    plus the clipped Lipschitz constant times the earlier scalar and history gaps. -/
theorem FeedbackPLProgram.moment_gap_le (P : FeedbackPLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {b : ℕ} (hb : b < T)
    (hn : 0 < N (S.momentClass b)) (W : WIdx S N → ℝ) (G : Fin b → ℕ → ℝ) :
    |outMoment S N W b - moments (S.clipped K) N G b| ≤
      ‖momentDefect S N K W b‖ / Real.sqrt (N (S.momentClass b)) + L * (1 + 2 * K) ^ p *
        (∑ a : Fin b, |outMoment S N W a - moments (S.clipped K) N G a| +
          ∑ l : Fin b, rowNorm N (S.outputClass l) (execute S N W b l - G l) / Real.sqrt (N (S.momentClass b))) := by
  let c := S.momentClass b
  let n := N c
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  have hc := P.clipped hK
  let u := fun i : Fin n => history S c (execute S N W b) i
  let uK := fun i : Fin n => history S c G i
  let μ := fun a : Fin b => outMoment S N W a
  let μK := fun a : Fin b => moments (S.clipped K) N G a
  have e2 : moments (S.clipped K) N G b = (∑ i, (S.clipped K).ψ b μK (uK i)) / n := by
    rw [moments, dite_eq_left le_rfl]
    rfl
  rw [outMoment_eq S N W b, e2]
  have h1 : |(∑ i, S.ψ b μ (u i)) / n - (∑ i, (S.clipped K).ψ b μ (u i)) / n| ≤
      ‖momentDefect S N K W b‖ / Real.sqrt n := by
    have h := sum_abs_le_sqrt_mul_norm (momentDefect S N K W b)
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hn', div_le_div_iff₀ hn' hs]
    calc |∑ i, (S.ψ b μ (u i) - (S.clipped K).ψ b μ (u i))| * Real.sqrt n
        ≤ (Real.sqrt n * ‖momentDefect S N K W b‖) * Real.sqrt n :=
          mul_le_mul_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans h) hs.le
      _ = ‖momentDefect S N K W b‖ * n := by
          rw [mul_comm (Real.sqrt n), mul_assoc, Real.mul_self_sqrt hn'.le]
  have h2 := abs_rowMap_avg_sub_le hn hc.L_nonneg (hc.moment_lip b hb) μ μK u uK
  have hcol : ∑ l : Fin b, ‖(WithLp.toLp 2 fun i => u i l - uK i l : Vec n)‖ / Real.sqrt n ≤
      ∑ l : Fin b, rowNorm N (S.outputClass l) (execute S N W b l - G l) / Real.sqrt n :=
    sum_le_sum fun l _ => div_le_div_of_nonneg_right (norm_history_sub_le S c (execute S N W b) G l) hs.le
  have := abs_sub_le ((∑ i, S.ψ b μ (u i)) / n) ((∑ i, (S.clipped K).ψ b μ (u i)) / n)
    ((∑ i, (S.clipped K).ψ b μK (uK i)) / n)
  linarith [mul_le_mul_of_nonneg_left hcol hc.L_nonneg]

/-- A history column gap of the two executions is their vectors' gap. -/
private theorem rowNorm_execute_sub (K : ℝ) (W : WIdx S N → ℝ) {j : ℕ} (l : Fin j) :
    rowNorm N (S.outputClass l) (execute S N W j l - execute (S.clipped K) N W j l) =
      vn ((specRun S N).col W l - (clipRun S N K).col W l) := by
  unfold rowNorm rowVec vn
  rw [execute_at S N W l, execute_at (S.clipped K) N W l]
  rfl

/-- Against the clipped execution, the input and scalar gaps obey the joint recursion with the clipped Lipschitz
    constant times `√R`, charged to both defects over `√ν`. -/
theorem FeedbackPLProgram.gapRec (P : FeedbackPLProgram S T L p) {R ν : ℝ} (hB : Balanced N R ν) {K : ℝ}
    (hK : 0 ≤ K) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    (specRun S N).GapRec (clipRun S N K) W ν (Real.sqrt R * (L * (1 + 2 * K) ^ p))
      (fun j => (‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν)
      (fun j => |outMoment S N W j - outMoment (S.clipped K) N W j|) k := by
  set lam := L * (1 + 2 * K) ^ p
  have hlam : 0 ≤ lam := (P.clipped hK).L_nonneg
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one hB.one_le)
  have hρ : 1 ≤ Real.sqrt R := Real.one_le_sqrt.2 hB.R_one_le
  -- The clipped scalar reads of the clipped execution are its own moments.
  have hread {j : ℕ} (b : Fin j) :
      moments (S.clipped K) N (execute (S.clipped K) N W j) b = outMoment (S.clipped K) N W b :=
    moments_execute (S.clipped K) N W b.isLt.le
  refine ⟨fun j => by positivity, fun j => abs_nonneg _, fun j hj => ?_, fun j hj => ?_⟩
  · have h := P.input_gap_le N hK (hj.trans_lt hk) W (execute (S.clipped K) N W j)
    simp only [hread, rowNorm_execute_sub] at h
    rw [Fin.sum_univ_eq_sum_range (fun l => |outMoment S N W l - outMoment (S.clipped K) N W l|),
      Fin.sum_univ_eq_sum_range (fun l => vn ((specRun S N).col W l - (clipRun S N K).col W l))] at h
    have hF : (specRun S N).paddedHistory W j = execute S N W j :=
      funext fun b => (execute_eq_outVec S W b).symm
    have hY : (clipRun S N K).paddedHistory W j = execute (S.clipped K) N W j :=
      funext fun b => (execute_eq_outVec (S.clipped K) W b).symm
    rw [hF, hY, sum_add_distrib, ← sum_div]
    set E := ∑ l ∈ range j, vn ((specRun S N).col W l - (clipRun S N K).col W l)
    set G := ∑ l ∈ range j, |outMoment S N W l - outMoment (S.clipped K) N W l|
    have hE : 0 ≤ E := sum_nonneg fun l _ => vn_nonneg _
    have hG : 0 ≤ G := sum_nonneg fun l _ => abs_nonneg _
    -- Broadcasting a scalar gap into the input class costs at most `√(R ν)`.
    have hn : Real.sqrt (N (S.inputClass j)) ≤ Real.sqrt R * Real.sqrt ν := by
      rw [← Real.sqrt_mul (zero_le_one.trans hB.R_one_le)]
      exact Real.sqrt_le_sqrt (hB.upper _)
    have key : ‖clipDefect S N K W j‖ + lam * (Real.sqrt (N (S.inputClass j)) * G + E) ≤
        ‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖ + Real.sqrt R * lam * (E + Real.sqrt ν * G) := by
      nlinarith [mul_le_mul_of_nonneg_left hn (mul_nonneg hlam hG), mul_le_mul_of_nonneg_left hρ (mul_nonneg hlam hE),
        norm_nonneg (momentDefect S N K W j)]
    calc _ ≤ (‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖ +
          Real.sqrt R * lam * (E + Real.sqrt ν * G)) /
          Real.sqrt ν := div_le_div_of_nonneg_right (h.trans key) hν.le
      _ = _ := by field_simp
  · have h := P.moment_gap_le N hK (hj.trans_lt hk) (hB.pos (S.momentClass j)) W (execute (S.clipped K) N W j)
    simp only [hread, rowNorm_execute_sub] at h
    rw [Fin.sum_univ_eq_sum_range (fun l => |outMoment S N W l - outMoment (S.clipped K) N W l|),
      Fin.sum_univ_eq_sum_range (fun l => vn ((specRun S N).col W l - (clipRun S N K).col W l) /
        Real.sqrt (N (S.momentClass j))), ← sum_div] at h
    rw [sum_add_distrib, ← sum_div]
    set E := ∑ l ∈ range j, vn ((specRun S N).col W l - (clipRun S N K).col W l)
    set G := ∑ l ∈ range j, |outMoment S N W l - outMoment (S.clipped K) N W l|
    have hE : 0 ≤ E := sum_nonneg fun l _ => vn_nonneg _
    have hG : 0 ≤ G := sum_nonneg fun l _ => abs_nonneg _
    -- Averaging over the moment class divides by at least `√ν`.
    have hm : Real.sqrt ν ≤ Real.sqrt (N (S.momentClass j)) := Real.sqrt_le_sqrt (hB.lower _)
    have hd : ‖momentDefect S N K W j‖ / Real.sqrt (N (S.momentClass j)) +
        lam * (G + E / Real.sqrt (N (S.momentClass j))) ≤
          ‖momentDefect S N K W j‖ / Real.sqrt ν + lam * (G + E / Real.sqrt ν) := by
      gcongr
    calc _ ≤ ‖momentDefect S N K W j‖ / Real.sqrt ν + lam * (G + E / Real.sqrt ν) := h.trans hd
      _ ≤ (‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν +
          Real.sqrt R * lam * (E / Real.sqrt ν + G) := by
        gcongr ?_ + ?_
        · exact div_le_div_of_nonneg_right (le_add_of_nonneg_left (norm_nonneg _)) hν.le
        · nlinarith [mul_le_mul_of_nonneg_left hρ (mul_nonneg hlam (add_nonneg hG (div_nonneg hE hν.le)))]
      _ = _ := by ring

/-- The clipping gap squared is the empirical mean square of the two executions' difference. -/
theorem clipGap_sq_eq (S : Spec C) (K : ℝ) (W : WIdx S N → ℝ) (k : ℕ) :
    clipGap S N K W k ^ 2 = Programs.StableDeg.mom 2 ((specRun S N).col W k - (clipRun S N K).col W k) := by
  have hn : (0 : ℝ) ≤ N (S.outputClass k) := Nat.cast_nonneg _
  simp only [clipGap, div_pow, Real.sq_sqrt hn, EuclideanSpace.real_norm_sq_eq, Programs.StableDeg.mom, Pi.sub_apply,
    specRun, clipRun, sq_abs]
  rfl

/-- P71 (4.20), with the propagation constants of the recursion; AM-GM in `K^β` replaces Hölder. -/
def clipErr (R J L : ℝ) (p : ℕ) (Mo Ms : ℕ → ℕ → ℝ) (k β : ℕ) : ℝ :=
  (1 + Real.sqrt R * (L * 3 ^ p)) ^ (2 * (k + 1)) / 2 *
    ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) +
      8 * ((k : ℝ) + 1) ^ 3 * R ^ 2 * (L * 3 ^ p) ^ 4 *
        ∑ j ∈ range (k + 1), 2 * budgetBound Mo Ms j (clipExp p β))

/-- `(x + y)^4 ≤ 8 (x^4 + y^4)` for nonnegative `x, y`. -/
private theorem add_pow_four_le {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) : (x + y) ^ 4 ≤ 8 * (x ^ 4 + y ^ 4) := by
  have h := sum_pow_le (univ : Finset (Fin 2)) (f := ![x, y]) (fun i _ => by fin_cases i <;> simpa) 3
  norm_num [Fin.sum_univ_two] at h
  linarith

/-- P71 Lemma 8 / p7c Lemma `prefix_clipping_error_from_predecessor_moments`, squared: the `K`-clipping gap of
instruction `k` has second moment `clipErr · K^{2(k+1)p} / K^{2β}`, using the empirical and scalar moments of
instructions before `k` only. -/
theorem prefix_clipping_error_from_predecessor_moments (P : FeedbackPLProgram S T L p) {R ν J : ℝ}
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) {k : ℕ} (hk : k < T) {Mo Ms : ℕ → ℕ → ℝ}
    (hMo : ∀ j < k, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (empMoment S N W j r) ∂law S N ≤ ENNReal.ofReal (Mo j r))
    (hMs : ∀ b < k, ∀ r : ℕ,
      ∫⁻ W, ENNReal.ofReal (|outMoment S N W b| ^ r) ∂law S N ≤ ENNReal.ofReal (Ms b r))
    (β : ℕ) {K : ℝ} (hK : 1 ≤ K) :
    ∫⁻ W, ENNReal.ofReal (clipGap S N K W k ^ 2) ∂law S N ≤
      ENNReal.ofReal (clipErr R J L p Mo Ms k β * K ^ (2 * ((k + 1) * p)) / K ^ (2 * β)) := by
  have hK0 : 0 < K := by linarith
  have hL := P.L_nonneg
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one hB.one_le)
  have := Kstar_nonneg R J
  let A := 8 * R ^ 2 * (L * 3 ^ p) ^ 4
  let budget (W : WIdx S N → ℝ) (j : ℕ) :=
    defectBudget S N W j (S.inputClass j) (clipExp p β) + defectBudget S N W j (S.momentClass j) (clipExp p β)
  let Q := A * ∑ j ∈ range (k + 1), 2 * budgetBound Mo Ms j (clipExp p β)
  have hb0 (j m : ℕ) : 0 ≤ budgetBound Mo Ms j m := by
    unfold budgetBound
    positivity
  have hA : 0 ≤ A := by positivity
  have hQ0 : 0 ≤ Q := mul_nonneg hA (sum_nonneg fun j _ => mul_nonneg zero_le_two (hb0 j _))
  -- P71 (4.17): the weighted fourth powers of both defects are paid by the defect budgets.
  have hdef (W : WIdx S N → ℝ) : (K ^ (2 * β)) ^ 2 * ∑ j ∈ range (k + 1),
      ((‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν) ^ 4 ≤
        A * ∑ j ∈ range (k + 1), budget W j := by
    rw [mul_sum, mul_sum]
    refine sum_le_sum fun j hj => ?_
    have hjT : j < T := (mem_range.1 hj).trans_le hk
    have h1 := P.clipDefect_pow_four_le N hB hK β hjT W
    have h2 := P.momentDefect_pow_four_le N hB hK β hjT W
    have h8 := add_pow_four_le (div_nonneg (norm_nonneg (clipDefect S N K W j)) hν.le)
      (div_nonneg (norm_nonneg (momentDefect S N K W j)) hν.le)
    have hK4 : (K ^ (2 * β)) ^ 2 = K ^ (4 * β) := by rw [← pow_mul]; ring_nf
    rw [add_div, hK4]
    calc K ^ (4 * β) * (‖clipDefect S N K W j‖ / Real.sqrt ν + ‖momentDefect S N K W j‖ / Real.sqrt ν) ^ 4
        ≤ K ^ (4 * β) * (8 * (R ^ 2 * (L * 3 ^ p) ^ 4 / K ^ (4 * β) * budget W j)) :=
          mul_le_mul_of_nonneg_left (h8.trans (mul_le_mul_of_nonneg_left
            ((add_le_add h1 h2).trans_eq (mul_add _ _ _).symm) (by norm_num))) (by positivity)
      _ = A * budget W j := by
          simp only [A]
          field_simp
  have hQ : ∫⁻ W, ENNReal.ofReal ((K ^ (2 * β)) ^ 2 * ∑ j ∈ range (k + 1),
      ((‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν) ^ 4) ∂law S N ≤
        ENNReal.ofReal Q := by
    refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (hdef W)).trans (lintegral_ofReal_mul_le hA ?_)
    have hm (j : ℕ) (hj : j ∈ range (k + 1)) (c : C) : Measurable fun W => defectBudget S N W j c (clipExp p β) :=
      P.measurable_defectBudget N (by have := mem_range.1 hj; omega) c _
    refine lintegral_ofReal_sum_le _ (fun j hj => (hm j hj _).add (hm j hj _))
      (fun j _ W => add_nonneg (defectBudget_nonneg N W j _ _) (defectBudget_nonneg N W j _ _))
      (fun j _ => mul_nonneg zero_le_two (hb0 j _)) fun j hj => ?_
    have hjk : j ≤ k := Nat.lt_succ_iff.mp (mem_range.1 hj)
    have hD (c : C) := P.lintegral_defectBudget_le N (hjk.trans hk.le) (fun l hl => hMo l (by omega))
      (fun b hb => hMs b (by omega)) c (clipExp p β)
    rw [two_mul]
    exact lintegral_ofReal_add_le (hm j hj _) (fun W => defectBudget_nonneg N W j _ _)
      (fun W => defectBudget_nonneg N W j _ _) (hb0 j _) (hb0 j _) (hD _) (hD _)
  have h8 := (specRun_executes P N).mean_sq_gap_le (clipRun_executes P N hK0.le) hB hJ hJ1 hk
    (mul_nonneg (Real.sqrt_nonneg R) (P.clipped hK0.le).L_nonneg) (pow_pos hK0 _)
    hQ0 (fun W => P.gapRec N hB hK0.le hk W) hQ
  simp_rw [clipGap_sq_eq]
  refine h8.trans (ENNReal.ofReal_le_ofReal ?_)
  -- `1 + 2K ≤ 3K` turns the clipped Lipschitz constant into `K^p` per instruction.
  have hgrow : 1 + Real.sqrt R * (L * (1 + 2 * K) ^ p) ≤ (1 + Real.sqrt R * (L * 3 ^ p)) * K ^ p := by
    have h3 : (1 + 2 * K) ^ p ≤ 3 ^ p * K ^ p := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by linarith) (by linarith) p
    have hKp : 1 ≤ K ^ p := one_le_pow₀ hK
    nlinarith [mul_le_mul_of_nonneg_left h3 (mul_nonneg (Real.sqrt_nonneg R) hL), Real.sqrt_nonneg R]
  have hpow : (1 + Real.sqrt R * (L * (1 + 2 * K) ^ p)) ^ (2 * (k + 1)) ≤
      (1 + Real.sqrt R * (L * 3 ^ p)) ^ (2 * (k + 1)) * K ^ (2 * ((k + 1) * p)) := by
    rw [show 2 * ((k + 1) * p) = p * (2 * (k + 1)) by ring, pow_mul K p, ← mul_pow]
    exact pow_le_pow_left₀ (by positivity) hgrow _
  calc _ ≤ (1 + Real.sqrt R * (L * 3 ^ p)) ^ (2 * (k + 1)) * K ^ (2 * ((k + 1) * p)) / (2 * K ^ (2 * β)) *
        ((1 + Kstar R J + 2 * Real.sqrt (2 * (2 * (k + 2) : ℕ))) ^ (4 * (k + 2)) + ((k : ℝ) + 1) ^ 3 * Q) := by
        gcongr
    _ = _ := by
        simp only [clipErr, Q, A]
        field_simp

#print axioms prefix_clipping_error_from_predecessor_moments

end TensorEngine.VardimReal
