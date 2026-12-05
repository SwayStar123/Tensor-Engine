/- P71 Lemma 8 for class averages of programs with registers: the clipped class average (`clipAvg`) is within
   `C / K` of the original one in L¹, uniformly over registers in a ball and balanced profiles. Pathwise, the moment
   gaps follow a causal recursion (the moment map's clipping defect plus the clipped map's Lipschitz constant times the
   earlier gaps); `FeedbackCase.mean_gap` and the uniform moment tables integrate it. -/
import TensorEngine.Proofs.VardimPL.Scalars
import TensorEngine.Proofs.Programs.ClipMom.FeedbackDefect

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip)
open ProgramsModes (classRows)

variable {C : Type} [DecidableEq C] {r : ℕ} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

/-- The budget `1 + Σ_b |μ_b|^m + Σ_j E_n|h^j|^m` of an execution. -/
def readBudget (S : Spec C) (T : ℕ) (N : C → ℕ) (W : WIdx S N → ℝ) (m : ℕ) : ℝ :=
  1 + ∑ b : Fin T, |outMoment S N W b| ^ m + ∑ j : Fin T, empMoment S N W j m

/-- Averaged over a class, `(1 + Σ_t |row_t|)^(s+1)` of a row of horizon `a ≤ T` is at most `(2T+1)^s` times the
    budget of order `s + 1`. -/
theorem avg_row_pow_le {N : C → ℕ} (W : WIdx S N → ℝ) {a : ℕ} (ha : a ≤ T) {cl : C} (hn : 0 < N cl) (s : ℕ) :
    (∑ i : Fin (N cl), (1 + ∑ t, |(Fin.append (fun b : Fin a => outMoment S N W b)
      (history S cl (execute S N W a) i) : Fin (a + a) → ℝ) t|) ^ (s + 1)) / N cl ≤
      (2 * T + 1) ^ s * readBudget S T N W (s + 1) := by
  have hn' : (0 : ℝ) < N cl := by exact_mod_cast hn
  set μ : Fin a → ℝ := fun b => outMoment S N W b
  set h : ℕ → Fin a → ℝ := fun i => history S cl (execute S N W a) i
  -- Jensen over the `2a + 1` terms `1`, `|μ_b|`, `|h_j|`.
  have hpt (i : ℕ) : (1 + ∑ t, |(Fin.append μ (h i) : Fin (a + a) → ℝ) t|) ^ (s + 1) ≤
      (2 * T + 1) ^ s * (1 + ∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1)) := by
    have hj := pow_sum_le_card_mul_sum_pow (s := univ)
      (f := (Fin.cons 1 fun t => |(Fin.append μ (h i) : Fin (a + a) → ℝ) t| : Fin (a + a + 1) → ℝ))
      (fun t _ => Fin.cases zero_le_one (fun l => abs_nonneg _) t) s
    simp only [Fin.sum_univ_succ, Fin.cons_zero, Fin.cons_succ, one_pow, card_univ, Fintype.card_fin] at hj
    have hsplit : ∑ t, |(Fin.append μ (h i) : Fin (a + a) → ℝ) t| ^ (s + 1) =
        ∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1) := by
      simp only [Fin.sum_univ_add, Fin.append_left, Fin.append_right]
    rw [hsplit] at hj
    have haT : (a : ℝ) ≤ T := by exact_mod_cast ha
    have hc : ((a + a + 1 : ℕ) : ℝ) ^ s ≤ (2 * T + 1) ^ s :=
      pow_le_pow_left₀ (by positivity) (by push_cast; linarith) s
    have h0 : 0 ≤ 1 + (∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1)) := by positivity
    calc _ ≤ _ := hj
      _ ≤ (2 * T + 1) ^ s * (1 + (∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1))) :=
        mul_le_mul_of_nonneg_right hc h0
      _ = _ := by ring
  have hsub (g : ℕ → ℝ) (hg : ∀ b, 0 ≤ g b) : ∑ b : Fin a, g b ≤ ∑ b : Fin T, g b := by
    rw [Fin.sum_univ_eq_sum_range g, Fin.sum_univ_eq_sum_range g]
    exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 ha) fun b _ _ => hg b
  have havg : (∑ i : Fin (N cl), (1 + ∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1))) / N cl =
      1 + ∑ b, |μ b| ^ (s + 1) + ∑ j, (∑ i : Fin (N cl), |h i j| ^ (s + 1)) / N cl := by
    rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, sum_comm, add_div,
      mul_div_cancel_left₀ _ hn'.ne', sum_div]
  have hemp : ∑ j : Fin a, (∑ i : Fin (N cl), |h i j| ^ (s + 1)) / N cl ≤ ∑ j : Fin T, empMoment S N W j (s + 1) :=
    (sum_le_sum fun j _ => pow_avg_le S W cl j (Nat.succ_ne_zero s)).trans
      (hsub (fun j => empMoment S N W j (s + 1)) fun j => empMoment_nonneg N W j _)
  have hmom : ∑ b, |μ b| ^ (s + 1) ≤ ∑ b : Fin T, |outMoment S N W b| ^ (s + 1) :=
    hsub (fun b => |outMoment S N W b| ^ (s + 1)) fun b => by positivity
  calc _ ≤ (∑ i : Fin (N cl), (2 * T + 1) ^ s * (1 + ∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1))) / N cl :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le
    _ = (2 * T + 1) ^ s * ((∑ i : Fin (N cl), (1 + ∑ b, |μ b| ^ (s + 1) + ∑ j, |h i j| ^ (s + 1))) / N cl) := by
        rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := by
        rw [havg]
        unfold readBudget
        gcongr

/-- The vector gap of a program and its clipped version, read off the execution at any horizon, is the clipping
    gap times the square root of the output width. -/
theorem rowNorm_execute_clipped (S : Spec C) {N : C → ℕ} (K : ℝ) (W : WIdx S N → ℝ) {m : ℕ} (j : Fin m)
    (hn : 0 < N (S.outputClass j)) :
    rowNorm N (S.outputClass j) (fun i => execute S N W m j i - execute (S.clipped K) N W m j i) =
      clipGap S N K W j * Real.sqrt (N (S.outputClass j)) := by
  have e1 : execute S N W m j = next S N W (execute S N W j) := execute_at S N W j
  have e2 : execute (S.clipped K) N W m j = next (S.clipped K) N W (execute (S.clipped K) N W j) :=
    execute_at (S.clipped K) N W j
  have hs : Real.sqrt (N (S.outputClass j)) ≠ 0 := (Real.sqrt_pos.2 (by exact_mod_cast hn)).ne'
  unfold clipGap
  rw [div_mul_cancel₀ _ hs, e1, e2]
  rfl

omit [DecidableEq C] in
/-- Raising the base `≥ 1` to a larger power and moving the denominator. -/
private theorem mul_pow_div_le {a b K : ℝ} (ha : 0 ≤ a) (hb : 1 ≤ b) (hK : 0 < K) {m n β : ℕ} (hmn : m ≤ n) :
    a * b ^ m / K ^ β ≤ a / K ^ β * b ^ n := by
  rw [div_mul_eq_mul_div]
  exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hb hmn) ha) (by positivity)

/-- A history column's clipping gap, normalised by any class width, is at most `√R₀` clipping gaps. -/
theorem history_clip_gap_le {N : C → ℕ} {R₀ ν : ℝ} (hB : Balanced N R₀ ν) (K : ℝ) (W : WIdx S N → ℝ) (m : ℕ) (a : C)
    (j : Fin m) :
    ‖(WithLp.toLp 2 fun i : Fin (N a) => history S a (execute S N W m) i j -
      history (S.clipped K) a (execute (S.clipped K) N W m) i j : Vec _)‖ / Real.sqrt (N a) ≤
      Real.sqrt R₀ * clipGap S N K W j := by
  have h := norm_history_sub_le S (N := N) a (execute S N W m) (execute (S.clipped K) N W m) j
  rw [rowNorm_execute_clipped S K W j (hB.pos _)] at h
  have ha : 0 < Real.sqrt (N a) := Real.sqrt_pos.2 (by exact_mod_cast hB.pos a)
  have hg : 0 ≤ clipGap S N K W j := by
    unfold clipGap
    positivity
  have hw : Real.sqrt (N (S.outputClass j)) ≤ Real.sqrt R₀ * Real.sqrt (N a) := by
    rw [← Real.sqrt_mul (by linarith [hB.R_one_le])]
    exact Real.sqrt_le_sqrt ((hB.upper _).trans (mul_le_mul_of_nonneg_left (hB.lower a) (by linarith [hB.R_one_le])))
  rw [div_le_iff₀ ha]
  calc _ ≤ _ := h
    _ ≤ clipGap S N K W j * (Real.sqrt R₀ * Real.sqrt (N a)) := mul_le_mul_of_nonneg_left hw hg
    _ = _ := by ring

/-- Pathwise P71 Lemma 8 for the moments: the moment gaps of a program and its clipped version follow the causal
    recursion `e_b ≤ L 3^p K^{-β} (2T+1)^s budget + L_K (√R₀ Σ_j gap_j + Σ_{a<b} e_a)`. -/
theorem outMoment_clip_rec (P : FeedbackPLProgram S T L p) {N : C → ℕ} {R₀ ν : ℝ} (hB : Balanced N R₀ ν) {K : ℝ}
    (hK : 1 ≤ K) {β s : ℕ} (hs : p + 1 + β ≤ s + 1) (W : WIdx S N → ℝ) {b : ℕ} (hb : b < T) :
    |outMoment S N W b - outMoment (S.clipped K) N W b| ≤
      (L * 3 ^ p / K ^ β * ((2 * T + 1) ^ s * readBudget S T N W (s + 1)) +
        L * (1 + 2 * K) ^ p * (Real.sqrt R₀ * ∑ j : Fin T, clipGap S N K W j)) +
      L * (1 + 2 * K) ^ p * ∑ a ∈ range b, |outMoment S N W a - outMoment (S.clipped K) N W a| := by
  have hK0 : (0 : ℝ) ≤ K := by linarith
  have PK := P.clipped hK0
  have hL := P.L_nonneg
  have hLK : 0 ≤ L * (1 + 2 * K) ^ p := PK.L_nonneg
  have hn : 0 < N (S.momentClass b) := hB.pos _
  have hn' : (0 : ℝ) < N (S.momentClass b) := by exact_mod_cast hn
  have hg (j : ℕ) : 0 ≤ clipGap S N K W j := by
    unfold clipGap
    positivity
  set μ : Fin b → ℝ := fun a => outMoment S N W a
  set h : ℕ → Fin b → ℝ := fun i => history S (S.momentClass b) (execute S N W b) i
  have hdef : |(∑ i : Fin (N (S.momentClass b)), S.ψ b μ (h i)) / N (S.momentClass b) -
      (∑ i : Fin (N (S.momentClass b)), (S.clipped K).ψ b μ (h i)) / N (S.momentClass b)| ≤
      L * 3 ^ p / K ^ β * ((2 * T + 1) ^ s * readBudget S T N W (s + 1)) := by
    refine (abs_avg_sub_avg_le _ _).trans ?_
    have hpt (i : ℕ) : |S.ψ b μ (h i) - (S.clipped K).ψ b μ (h i)| ≤
        L * 3 ^ p / K ^ β * (1 + ∑ t, |(Fin.append μ (h i) : Fin (b + b) → ℝ) t|) ^ (s + 1) := by
      have h1 := jointClip_defect_le (P.moment_pl b hb) hL hK β μ (h i)
      rw [← sum_abs_append] at h1
      exact h1.trans (mul_pow_div_le (by positivity) (le_add_of_nonneg_right (sum_nonneg fun _ _ => abs_nonneg _))
        (by linarith) hs)
    calc _ ≤ (∑ i : Fin (N (S.momentClass b)), L * 3 ^ p / K ^ β *
          (1 + ∑ t, |(Fin.append μ (h i) : Fin (b + b) → ℝ) t|) ^ (s + 1)) / N (S.momentClass b) :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le
      _ = L * 3 ^ p / K ^ β * ((∑ i : Fin (N (S.momentClass b)),
          (1 + ∑ t, |(Fin.append μ (h i) : Fin (b + b) → ℝ) t|) ^ (s + 1)) / N (S.momentClass b)) := by
          rw [← mul_sum, mul_div_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left (avg_row_pow_le W hb.le hn s) (by positivity)
  have hlip : |(∑ i : Fin (N (S.momentClass b)), (S.clipped K).ψ b μ (h i)) / N (S.momentClass b) -
      outMoment (S.clipped K) N W b| ≤ L * (1 + 2 * K) ^ p *
        (∑ a ∈ range b, |outMoment S N W a - outMoment (S.clipped K) N W a| +
          Real.sqrt R₀ * ∑ j : Fin T, clipGap S N K W j) := by
    rw [outMoment_eq (S.clipped K) N W b]
    refine (abs_rowMap_avg_sub_le hn hLK (PK.moment_lip b hb) _ _ _ _).trans
      (mul_le_mul_of_nonneg_left (add_le_add (le_of_eq ?_) ?_) hLK)
    · exact Fin.sum_univ_eq_sum_range (fun a => |outMoment S N W a - outMoment (S.clipped K) N W a|) b
    · refine (sum_le_sum fun j _ => history_clip_gap_le hB K W b _ j).trans ?_
      rw [← mul_sum]
      refine mul_le_mul_of_nonneg_left ?_ (Real.sqrt_nonneg _)
      rw [Fin.sum_univ_eq_sum_range (fun j => clipGap S N K W j), Fin.sum_univ_eq_sum_range (fun j => clipGap S N K W j)]
      exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hb.le) fun j _ _ => hg j
  have h1 : |outMoment S N W b - (∑ i : Fin (N (S.momentClass b)), (S.clipped K).ψ b μ (h i)) /
      N (S.momentClass b)| ≤ L * 3 ^ p / K ^ β * ((2 * T + 1) ^ s * readBudget S T N W (s + 1)) := by
    rw [outMoment_eq S N W b]
    exact hdef
  have he := (abs_sub_le (outMoment S N W b) ((∑ i : Fin (N (S.momentClass b)), (S.clipped K).ψ b μ (h i)) /
    N (S.momentClass b)) (outMoment (S.clipped K) N W b)).trans (add_le_add h1 hlip)
  linarith

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

/-- Pathwise P71 Lemma 8 for a class average of (moments, row): the clipping error is at most the test's tail and
    the moment maps' clipping defects against the budget, plus the clipped maps' Lipschitz constants times the
    vector clipping gaps. -/
theorem classAverage_clip_le (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) {N : C → ℕ}
    {R₀ ν : ℝ} (hB : Balanced N R₀ ν) (cl : C) {K : ℝ} (hK : 1 ≤ K) {β s : ℕ} (hs1 : pf + 2 ≤ s + 1)
    (hs2 : p + 1 + β ≤ s + 1) (W : WIdx S N → ℝ) :
    |(∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl -
        (∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl| ≤
      (|Lf| * 2 ^ pf / K + |Lf| * (1 + 2 * K) ^ pf * (T * (1 + L * (1 + 2 * K) ^ p) ^ T * (L * 3 ^ p / K ^ β))) *
          ((2 * T + 1) ^ s * readBudget S T N W (s + 1)) +
        |Lf| * (1 + 2 * K) ^ pf * Real.sqrt R₀ * (T * (1 + L * (1 + 2 * K) ^ p) ^ T * (L * (1 + 2 * K) ^ p) + 1) *
          ∑ j : Fin T, clipGap S N K W j := by
  have hK0 : (0 : ℝ) ≤ K := by linarith
  have hL := P.L_nonneg
  set LK := L * (1 + 2 * K) ^ p
  set LfK := |Lf| * (1 + 2 * K) ^ pf
  have hLK : 0 ≤ LK := (P.clipped hK0).L_nonneg
  have hLfK : 0 ≤ LfK := by positivity
  set Bud := (2 * T + 1) ^ s * readBudget S T N W (s + 1)
  set G := ∑ j : Fin T, clipGap S N K W j
  have hBud : 0 ≤ Bud := by
    unfold Bud readBudget
    exact mul_nonneg (by positivity) (add_nonneg (add_nonneg zero_le_one (sum_nonneg fun b _ => by positivity))
      (sum_nonneg fun j _ => empMoment_nonneg N W j _))
  have hG : 0 ≤ G := sum_nonneg fun j _ => by
    unfold clipGap
    positivity
  set e := fun b : ℕ => |outMoment S N W b - outMoment (S.clipped K) N W b|
  set A₀ := L * 3 ^ p / K ^ β * Bud + LK * (Real.sqrt R₀ * G)
  have hA0 : 0 ≤ A₀ := add_nonneg (mul_nonneg (div_nonneg (mul_nonneg hL (by positivity)) (by positivity)) hBud)
    (mul_nonneg hLK (mul_nonneg (Real.sqrt_nonneg _) hG))
  have hsum : ∑ b : Fin T, e b ≤ T * (A₀ * (1 + LK) ^ T) := by
    have hb (b : Fin T) : e b ≤ A₀ * (1 + LK) ^ T :=
      (Programs.ClipMom.rec_bound hLK fun j hj => outMoment_clip_rec P hB hK hs2 W (lt_of_le_of_lt hj b.isLt)).trans
        (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) b.isLt.le) hA0)
    calc _ ≤ ∑ _b : Fin T, A₀ * (1 + LK) ^ T := sum_le_sum fun b _ => hb b
      _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn : 0 < N cl := hB.pos cl
  have hn' : (0 : ℝ) < N cl := by exact_mod_cast hn
  -- The test's tail on the original row.
  have htail : |(∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl -
      (∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl| ≤ |Lf| * 2 ^ pf / K * Bud := by
    refine (abs_avg_sub_avg_le _ _).trans ?_
    have hpt (i : Fin (N cl)) : |f (classRows S T cl N W i) - clipTest K f (classRows S T cl N W i)| ≤
        |Lf| * 2 ^ pf / K * (1 + ∑ t, |(Fin.append (fun b : Fin T => outMoment S N W b)
          (history S cl (execute S N W T) i) : Fin (T + T) → ℝ) t|) ^ (s + 1) := by
      have h2 := mul_pow_div_le (β := 1) (a := |Lf| * 2 ^ pf) (K := K) (by positivity)
        (le_add_of_nonneg_right (sum_nonneg (s := univ) fun t _ => abs_nonneg (classRows S T cl N W i t))) (by linarith) hs1
      rw [pow_one] at h2
      exact (clipTest_tail_le hf hK (classRows S T cl N W i)).trans h2
    calc _ ≤ (∑ i : Fin (N cl), |Lf| * 2 ^ pf / K * (1 + ∑ t, |(Fin.append (fun b : Fin T => outMoment S N W b)
          (history S cl (execute S N W T) i) : Fin (T + T) → ℝ) t|) ^ (s + 1)) / N cl :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le
      _ = |Lf| * 2 ^ pf / K * ((∑ i : Fin (N cl), (1 + ∑ t, |(Fin.append (fun b : Fin T => outMoment S N W b)
          (history S cl (execute S N W T) i) : Fin (T + T) → ℝ) t|) ^ (s + 1)) / N cl) := by
          rw [← mul_sum, mul_div_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left (avg_row_pow_le W le_rfl hn s) (by positivity)
  -- The clipped test is Lipschitz in the moment gaps and the column gaps.
  have hclip : |(∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl -
      (∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl| ≤
      LfK * (∑ b : Fin T, e b + Real.sqrt R₀ * G) := by
    refine (avg_clipTest_sub_le S hf hK0 hn (fun b => outMoment S N W b) (fun b => outMoment (S.clipped K) N W b)
      (execute S N W T) (execute (S.clipped K) N W T)).trans (mul_le_mul_of_nonneg_left (add_le_add le_rfl ?_) hLfK)
    rw [mul_sum]
    refine sum_le_sum fun j _ => ?_
    have hw : Real.sqrt (N (S.outputClass j)) ≤ Real.sqrt R₀ * Real.sqrt (N cl) := by
      rw [← Real.sqrt_mul (by linarith [hB.R_one_le])]
      exact Real.sqrt_le_sqrt ((hB.upper _).trans (mul_le_mul_of_nonneg_left (hB.lower cl) (by linarith [hB.R_one_le])))
    have hg : 0 ≤ clipGap S N K W j := by
      unfold clipGap
      positivity
    rw [rowNorm_execute_clipped S K W j (hB.pos _), div_le_iff₀ (Real.sqrt_pos.2 hn')]
    calc _ ≤ clipGap S N K W j * (Real.sqrt R₀ * Real.sqrt (N cl)) := mul_le_mul_of_nonneg_left hw hg
      _ = _ := by ring
  have hmid := abs_sub_le ((∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl)
    ((∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl)
    ((∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl)
  have hfin : LfK * (∑ b : Fin T, e b + Real.sqrt R₀ * G) ≤ LfK * (T * (A₀ * (1 + LK) ^ T) + Real.sqrt R₀ * G) :=
    mul_le_mul_of_nonneg_left (add_le_add hsum le_rfl) hLfK
  calc _ ≤ |Lf| * 2 ^ pf / K * Bud + LfK * (T * (A₀ * (1 + LK) ^ T) + Real.sqrt R₀ * G) :=
        hmid.trans (add_le_add htail (hclip.trans hfin))
    _ = _ := by
        simp only [A₀]
        ring

end TensorEngine.VardimReal
