/- P71 Lemma 8, pathwise (p7c (5.10)-(5.11)): the gaps between the execution and its `K`-clipped version (same
   seed), vectors and scalars together, obey one causal recursion driven by the clipping defects on the original
   inputs; a moment's gap enters a vector's input at `√R` times its own size. -/
import TensorEngine.Proofs.VardimPL.Clip

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (N : C → ℕ)

variable (S) in
/-- P71's defect of input `j` on the original inputs: `σφ_j(μ, h_i) - σφ_j(clip μ, clip h_i)`. -/
def clipDefect (K : ℝ) (W : WIdx S N → ℝ) (j : ℕ) : Vec (N (S.inputClass j)) :=
  WithLp.toLp 2 fun i =>
    S.σ j * S.φ j (fun b => outMoment S N W b) (history S (S.inputClass j) (execute S N W j) i) -
      (S.clipped K).σ j * (S.clipped K).φ j (fun b => outMoment S N W b)
        (history S (S.inputClass j) (execute S N W j) i)

variable (S) in
/-- The defect of moment `b` on the original inputs: `ψ_b(μ, h_i) - ψ_b(clip μ, clip h_i)`. -/
def momentDefect (K : ℝ) (W : WIdx S N → ℝ) (b : ℕ) : Vec (N (S.momentClass b)) :=
  WithLp.toLp 2 fun i =>
    S.ψ b (fun a => outMoment S N W a) (history S (S.momentClass b) (execute S N W b) i) -
      (S.clipped K).ψ b (fun a => outMoment S N W a) (history S (S.momentClass b) (execute S N W b) i)

/-- Original minus clipped output of instruction `j`, same seed. -/
private def gapVec (K : ℝ) (W : WIdx S N → ℝ) (j : ℕ) : Vec (N (S.outputClass j)) :=
  WithLp.toLp 2 fun i =>
    next S N W (execute S N W j) i - next (S.clipped K) N W (execute (S.clipped K) N W j) i

private theorem clipGap_eq (K : ℝ) (W : WIdx S N → ℝ) (k : ℕ) :
    clipGap S N K W k = ‖gapVec N K W k‖ / Real.sqrt (N (S.outputClass k)) := by
  unfold clipGap
  congr 2

omit [DecidableEq C] in
/-- Both executions apply the same matrix, so their gap is at most `V` times the input gap. -/
private theorem applyOp_gap_le (W : WIdx S N → ℝ) (k : ℕ) (x y : ℕ → ℝ) :
    ‖(WithLp.toLp 2 fun i : Fin (N (S.outputClass k)) => applyOp S N W k x i - applyOp S N W k y i : Vec _)‖ ≤
      opNormMax S N W * ‖(WithLp.toLp 2 fun i : Fin (N (S.inputClass k)) => x i - y i : Vec _)‖ := by
  have h0 : applyOp S N (W - W) k y = 0 := by
    funext i
    unfold applyOp Programs.eg
    split_ifs <;> simp [matrix, Ops.linear_apply, Ops.linearT_apply]
  have h : rowNorm N (S.outputClass k) (applyOp S N W k (x - y)) ≤
      opNormMax S N W * rowNorm N (S.inputClass k) (x - y) :=
    oriented_operator_bound S W k _ (opNormMax_nonneg S N W)
      (((mem_operatorEvent_iff S N (opNormMax_nonneg S N W)).2 le_rfl) (S.mat k))
  have hs := applyOp_sub S W W k x y
  rw [h0, add_zero] at hs
  calc _ = rowNorm N (S.outputClass k) (applyOp S N W k (x - y)) := by rw [← hs]; rfl
    _ ≤ _ := h

/-- A history column of the gap is at most the predecessor's gap. -/
private theorem history_gap_le (K : ℝ) (W : WIdx S N → ℝ) {j : ℕ} (c : C) (l : Fin j) :
    ‖(WithLp.toLp 2 fun i : Fin (N c) =>
      history S c (execute S N W j) i l - history S c (execute (S.clipped K) N W j) i l : Vec _)‖ ≤
      ‖gapVec N K W l‖ := by
  refine (norm_history_sub_le S c _ _ l).trans_eq ?_
  unfold rowNorm rowVec gapVec
  rw [execute_at S N W l, execute_at (S.clipped K) N W l]

/-- P71 (4.18)-(4.19) for an input: the vector gap is driven by the defect and the earlier gaps. -/
private theorem FeedbackPLProgram.gap_step (P : FeedbackPLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {j : ℕ}
    (hj : j < T) (W : WIdx S N → ℝ) :
    ‖gapVec N K W j‖ ≤ opNormMax S N W * (‖clipDefect S N K W j‖ + L * (1 + 2 * K) ^ p *
      (Real.sqrt (N (S.inputClass j)) * ∑ b : Fin j, |outMoment S N W b - outMoment (S.clipped K) N W b| +
        ∑ l : Fin j, ‖gapVec N K W l‖)) := by
  set c := S.inputClass j
  set d : Vec (N c) := WithLp.toLp 2 fun i =>
    input S N (execute S N W j) i - input (S.clipped K) N (execute (S.clipped K) N W j) i
  have he : d - clipDefect S N K W j = WithLp.toLp 2 fun i : Fin (N c) =>
      (S.clipped K).σ j * (S.clipped K).φ j (fun b => outMoment S N W b) (history S c (execute S N W j) i) -
        (S.clipped K).σ j * (S.clipped K).φ j (fun b => outMoment (S.clipped K) N W b)
          (history S c (execute (S.clipped K) N W j) i) := by
    ext i
    have e1 : input S N (execute S N W j) i = S.σ j * S.φ j (fun b : Fin j => outMoment S N W b)
        (history S c (execute S N W j) i) := input_execute S N W j i
    have e2 : input (S.clipped K) N (execute (S.clipped K) N W j) i = (S.clipped K).σ j *
        (S.clipped K).φ j (fun b : Fin j => outMoment (S.clipped K) N W b)
          (history S c (execute (S.clipped K) N W j) i) := input_execute (S.clipped K) N W j i
    simp only [d, clipDefect, PiLp.sub_apply, e1, e2]
    ring
  have hf : ‖d - clipDefect S N K W j‖ ≤ L * (1 + 2 * K) ^ p *
      (Real.sqrt (N c) * ∑ b : Fin j, |outMoment S N W b - outMoment (S.clipped K) N W b| +
        ∑ l : Fin j, ‖gapVec N K W l‖) := by
    rw [he]
    refine ((norm_rowMap_sub_le (P.clipped hK).L_nonneg (P.clipped hK).Lm_nonneg ((P.clipped hK).input_lip j hj)
      _ _ _ _).trans_eq (mul_add _ _ _).symm).trans ?_
    gcongr with l
    · exact (P.clipped hK).L_nonneg
    · exact history_gap_le N K W c l
  have ht := norm_le_norm_add_norm_sub' d (clipDefect S N K W j)
  exact (applyOp_gap_le N W j _ _).trans (mul_le_mul_of_nonneg_left (by linarith) (opNormMax_nonneg S N W))

/-- P71 (4.18)-(4.19) for a moment: the scalar gap is driven by the defect's mean and the earlier gaps. -/
private theorem FeedbackPLProgram.momentGap_step (P : FeedbackPLProgram S T L p) {K : ℝ} (hK : 0 ≤ K) {b : ℕ}
    (hb : b < T) (hn : 0 < N (S.momentClass b)) (W : WIdx S N → ℝ) :
    |outMoment S N W b - outMoment (S.clipped K) N W b| ≤
      ‖momentDefect S N K W b‖ / Real.sqrt (N (S.momentClass b)) + L * (1 + 2 * K) ^ p *
        (∑ a : Fin b, |outMoment S N W a - outMoment (S.clipped K) N W a| +
          ∑ l : Fin b, ‖gapVec N K W l‖ / Real.sqrt (N (S.momentClass b))) := by
  set c := S.momentClass b
  set n := N c
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs : 0 < Real.sqrt n := Real.sqrt_pos.2 hn'
  set u := fun i : Fin n => history S c (execute S N W b) i
  set uK := fun i : Fin n => history S c (execute (S.clipped K) N W b) i
  set μ := fun a : Fin b => outMoment S N W a
  set μK := fun a : Fin b => outMoment (S.clipped K) N W a
  have e1 : outMoment S N W b = (∑ i, S.ψ b μ (u i)) / n := outMoment_eq S N W b
  have e2 : outMoment (S.clipped K) N W b = (∑ i, (S.clipped K).ψ b μK (uK i)) / n :=
    outMoment_eq (S.clipped K) N W b
  rw [e1, e2]
  have h1 : |(∑ i, S.ψ b μ (u i)) / n - (∑ i, (S.clipped K).ψ b μ (u i)) / n| ≤
      ‖momentDefect S N K W b‖ / Real.sqrt n := by
    have h := sum_abs_le_sqrt_mul_norm (momentDefect S N K W b)
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hn', div_le_div_iff₀ hn' hs]
    calc |∑ i, (S.ψ b μ (u i) - (S.clipped K).ψ b μ (u i))| * Real.sqrt n
        ≤ (Real.sqrt n * ‖momentDefect S N K W b‖) * Real.sqrt n :=
          mul_le_mul_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans h) hs.le
      _ = ‖momentDefect S N K W b‖ * n := by
          rw [mul_comm (Real.sqrt n), mul_assoc, Real.mul_self_sqrt hn'.le]
  have h2 := abs_rowMap_avg_sub_le hn (P.clipped hK).L_nonneg ((P.clipped hK).moment_lip b hb) μ μK u uK
  have hcol : ∑ l : Fin b, ‖(WithLp.toLp 2 fun i => u i l - uK i l : Vec n)‖ / Real.sqrt n ≤
      ∑ l : Fin b, ‖gapVec N K W l‖ / Real.sqrt n :=
    sum_le_sum fun l _ => div_le_div_of_nonneg_right (history_gap_le N K W c l) hs.le
  have hL := (P.clipped hK).L_nonneg
  have := abs_sub_le ((∑ i, S.ψ b μ (u i)) / n) ((∑ i, (S.clipped K).ψ b μ (u i)) / n)
    ((∑ i, (S.clipped K).ψ b μK (uK i)) / n)
  linarith [mul_le_mul_of_nonneg_left hcol hL]

/-- P71 Lemma 8, pathwise: a finite induction over the joint recursion, normalised by the balance floor `ν`. -/
theorem FeedbackPLProgram.clipGap_le (P : FeedbackPLProgram S T L p) {R ν : ℝ} (hB : Balanced N R ν) {K : ℝ}
    (hK : 1 ≤ K) {k : ℕ} (hk : k < T) (W : WIdx S N → ℝ) :
    clipGap S N K W k ≤ (1 + opNormMax S N W) ^ (k + 2) * (1 + Real.sqrt R * (L * 3 ^ p)) ^ (k + 1) *
      K ^ ((k + 1) * p) *
        ∑ j ∈ range (k + 1), (‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν := by
  set V := opNormMax S N W
  set lam := L * (1 + 2 * K) ^ p
  set ρ := Real.sqrt R
  have hV : 0 ≤ V := opNormMax_nonneg S N W
  have hL := P.L_nonneg
  have hlam : 0 ≤ lam := (P.clipped (by linarith)).L_nonneg
  have hρ : 1 ≤ ρ := Real.one_le_sqrt.2 hB.R_one_le
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (by linarith [hB.one_le])
  set a : ℕ → ℝ := fun j => ‖gapVec N K W j‖ / Real.sqrt ν
  set g : ℕ → ℝ := fun j => |outMoment S N W j - outMoment (S.clipped K) N W j|
  set τ : ℕ → ℝ := fun j => (‖clipDefect S N K W j‖ + ‖momentDefect S N K W j‖) / Real.sqrt ν
  have ha : ∀ j, 0 ≤ a j := fun j => by positivity
  have hg : ∀ j, 0 ≤ g j := fun j => abs_nonneg _
  have hτ : ∀ j, 0 ≤ τ j := fun j => by positivity
  have hr : ∀ j < k + 1, a j + g j ≤ (1 + V) * ρ * lam * ∑ l ∈ range j, (a l + g l) + (1 + V) * τ j := by
    intro j hj
    have hjT : j < T := by omega
    have hsa : 0 ≤ ∑ l ∈ range j, a l := sum_nonneg fun l _ => ha l
    have hsg : 0 ≤ ∑ l ∈ range j, g l := sum_nonneg fun l _ => hg l
    have hz : ∑ l ∈ range j, (a l + g l) = ∑ l ∈ range j, a l + ∑ l ∈ range j, g l := sum_add_distrib
    -- the vector gap
    have hin : Real.sqrt (N (S.inputClass j)) / Real.sqrt ν ≤ ρ := by
      rw [div_le_iff₀ hν, ← Real.sqrt_mul (by linarith [hB.R_one_le])]
      exact Real.sqrt_le_sqrt (hB.upper _)
    have h1 := P.gap_step N (by linarith : (0 : ℝ) ≤ K) hjT W
    rw [Fin.sum_univ_eq_sum_range (fun l => ‖gapVec N K W l‖),
      Fin.sum_univ_eq_sum_range (fun b => |outMoment S N W b - outMoment (S.clipped K) N W b|)] at h1
    have ha1 : a j ≤ V * (‖clipDefect S N K W j‖ / Real.sqrt ν) +
        V * lam * (Real.sqrt (N (S.inputClass j)) / Real.sqrt ν * ∑ l ∈ range j, g l + ∑ l ∈ range j, a l) := by
      have e : V * (‖clipDefect S N K W j‖ / Real.sqrt ν) +
          V * lam * (Real.sqrt (N (S.inputClass j)) / Real.sqrt ν * ∑ l ∈ range j, g l + ∑ l ∈ range j, a l) =
          V * (‖clipDefect S N K W j‖ + lam * (Real.sqrt (N (S.inputClass j)) * ∑ l ∈ range j, g l +
            ∑ l ∈ range j, ‖gapVec N K W l‖)) / Real.sqrt ν := by
        simp only [a, ← sum_div]
        field_simp
      rw [e]
      exact div_le_div_of_nonneg_right h1 hν.le
    have ha2 : a j ≤ V * (‖clipDefect S N K W j‖ / Real.sqrt ν) +
        V * ρ * lam * ∑ l ∈ range j, (a l + g l) := by
      have hVl : 0 ≤ V * lam := mul_nonneg hV hlam
      have h1' := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hin hsg) hVl
      have h2' := mul_le_mul_of_nonneg_left (le_mul_of_one_le_left hsa hρ) hVl
      rw [hz]
      linarith
    -- the moment gap
    have hn := hB.pos (S.momentClass j)
    have hsn : Real.sqrt ν ≤ Real.sqrt (N (S.momentClass j)) := Real.sqrt_le_sqrt (hB.lower _)
    have h2 := P.momentGap_step N (by linarith : (0 : ℝ) ≤ K) hjT hn W
    rw [Fin.sum_univ_eq_sum_range (fun l => ‖gapVec N K W l‖ / Real.sqrt (N (S.momentClass j))),
      Fin.sum_univ_eq_sum_range (fun b => |outMoment S N W b - outMoment (S.clipped K) N W b|)] at h2
    have hd1 : ‖momentDefect S N K W j‖ / Real.sqrt (N (S.momentClass j)) ≤
        ‖momentDefect S N K W j‖ / Real.sqrt ν := div_le_div_of_nonneg_left (norm_nonneg _) hν hsn
    have hd2 : ∑ l ∈ range j, ‖gapVec N K W l‖ / Real.sqrt (N (S.momentClass j)) ≤ ∑ l ∈ range j, a l :=
      sum_le_sum fun l _ => div_le_div_of_nonneg_left (norm_nonneg _) hν hsn
    have hg2 : g j ≤ ‖momentDefect S N K W j‖ / Real.sqrt ν + ρ * lam * ∑ l ∈ range j, (a l + g l) := by
      have h1' := mul_le_mul_of_nonneg_left (le_mul_of_one_le_left (add_nonneg hsa hsg) hρ) hlam
      have h2' := mul_le_mul_of_nonneg_left hd2 hlam
      rw [hz]
      linarith
    have hτj : τ j = ‖clipDefect S N K W j‖ / Real.sqrt ν + ‖momentDefect S N K W j‖ / Real.sqrt ν := by
      simp only [τ, add_div]
    have hm0 : 0 ≤ ‖momentDefect S N K W j‖ / Real.sqrt ν := by positivity
    have hc0 : 0 ≤ ‖clipDefect S N K W j‖ / Real.sqrt ν := by positivity
    rw [hτj]
    linarith [mul_nonneg hV hm0, mul_nonneg hV hc0]
  have hsum : ∑ j ∈ range (k + 1), (a j + g j) ≤ (1 + (1 + V) * ρ * lam) ^ (k + 1) *
      ∑ j ∈ range (k + 1), (1 + V) * τ j :=
    sum_recursion_bound (by positivity) (fun j _ => mul_nonneg (by linarith) (hτ j)) hr (k + 1) le_rfl
  have hek : clipGap S N K W k ≤ a k := by
    rw [clipGap_eq]
    exact div_le_div_of_nonneg_left (norm_nonneg _) hν (Real.sqrt_le_sqrt (hB.lower _))
  have hak : a k ≤ ∑ j ∈ range (k + 1), (a j + g j) :=
    (le_add_of_nonneg_right (hg k)).trans
      (single_le_sum (f := fun j => a j + g j) (fun j _ => add_nonneg (ha j) (hg j)) (mem_range.2 k.lt_succ_self))
  have hKp : 1 ≤ K ^ p := one_le_pow₀ hK
  have hlam3 : lam ≤ L * 3 ^ p * K ^ p := by
    have h3 : (1 + 2 * K) ^ p ≤ (3 * K) ^ p := pow_le_pow_left₀ (by linarith) (by linarith) p
    rw [mul_pow] at h3
    simpa only [lam, mul_assoc] using mul_le_mul_of_nonneg_left h3 hL
  have hgrow : 1 + (1 + V) * ρ * lam ≤ (1 + V) * (1 + ρ * (L * 3 ^ p)) * K ^ p := by
    have h1 : (1 + V) * ρ * lam ≤ (1 + V) * ρ * (L * 3 ^ p * K ^ p) :=
      mul_le_mul_of_nonneg_left hlam3 (by positivity)
    have h2 : (1 : ℝ) ≤ (1 + V) * K ^ p := one_le_mul_of_one_le_of_one_le (by linarith) hKp
    nlinarith
  have hpow : (1 + (1 + V) * ρ * lam) ^ (k + 1) ≤
      (1 + V) ^ (k + 1) * (1 + ρ * (L * 3 ^ p)) ^ (k + 1) * K ^ ((k + 1) * p) := by
    rw [mul_comm (k + 1) p, pow_mul, ← mul_pow, ← mul_pow]
    exact pow_le_pow_left₀ (by positivity) hgrow _
  have hτs : 0 ≤ ∑ j ∈ range (k + 1), τ j := sum_nonneg fun j _ => hτ j
  calc
    clipGap S N K W k ≤ (1 + (1 + V) * ρ * lam) ^ (k + 1) * ∑ j ∈ range (k + 1), (1 + V) * τ j :=
      hek.trans (hak.trans hsum)
    _ = (1 + (1 + V) * ρ * lam) ^ (k + 1) * (1 + V) * ∑ j ∈ range (k + 1), τ j := by
      rw [← mul_sum]
      ring
    _ ≤ (1 + V) ^ (k + 1) * (1 + ρ * (L * 3 ^ p)) ^ (k + 1) * K ^ ((k + 1) * p) * (1 + V) *
        ∑ j ∈ range (k + 1), τ j := by gcongr
    _ = _ := by ring

#print axioms FeedbackPLProgram.clipGap_le

end TensorEngine.VardimReal
