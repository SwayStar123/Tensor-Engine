/- P71 Lemma 8 for class averages: a test's clipped class average is within `D / K` of the original one in L¹,
   uniformly over a feedback family. Pathwise, P71 (4.19) (`moment_gap_le`) is solved by `rec_bound`; `local_defects`,
   `mean_gap` and `moment_tables` integrate it. -/
import TensorEngine.Proofs.VardimPL.Scalars
import TensorEngine.Proofs.Programs.ClipMom.FeedbackMoments

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

open TensorEngine.Limits (clip)
open ProgramsModes (classRows)

variable {C : Type} [DecidableEq C] {r : ℕ} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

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

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

/-- Pathwise P71 Lemma 8 for a class average of (moments, row): the test's tail against `defectBudget`, plus
    `L_f(K) (T+1) (1 + L_K)^(T+1)` times the moment defects and the vector clipping gaps (P71 (4.19) solved). -/
theorem classAverage_clip_le (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) {N : C → ℕ}
    {R₀ ν : ℝ} (hB : Balanced N R₀ ν) (cl : C) {K : ℝ} (hK : 1 ≤ K) (W : WIdx S N → ℝ) :
    |(∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl -
        (∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl| ≤
      |Lf| * 2 ^ pf / K * defectBudget S N W T cl (pf + 2) +
        |Lf| * (1 + 2 * K) ^ pf * (T + 1) * (1 + L * (1 + 2 * K) ^ p) ^ (T + 1) *
          (∑ b : Fin T, ‖momentDefect S N K W b‖ / Real.sqrt ν +
            Real.sqrt R₀ * ∑ j : Fin T, clipGap S N K W j) := by
  have hK0 : (0 : ℝ) ≤ K := by linarith
  set LK := L * (1 + 2 * K) ^ p
  set LfK := |Lf| * (1 + 2 * K) ^ pf
  have hLK : 0 ≤ LK := (P.clipped hK0).L_nonneg
  have hLfK : 0 ≤ LfK := by positivity
  have hν : 0 < Real.sqrt ν := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one hB.one_le)
  set G := ∑ j : Fin T, clipGap S N K W j
  set D := ∑ b : Fin T, ‖momentDefect S N K W b‖ / Real.sqrt ν
  have hg (j : ℕ) : 0 ≤ clipGap S N K W j := by
    unfold clipGap
    positivity
  have hG : 0 ≤ Real.sqrt R₀ * G := mul_nonneg (Real.sqrt_nonneg _) (sum_nonneg fun j _ => hg j)
  have hD : 0 ≤ D := sum_nonneg fun b _ => div_nonneg (norm_nonneg _) hν.le
  -- A history gap normalised by any class width is at most `√R₀ Σ clipGap`.
  have hcols {m : ℕ} (hm : m ≤ T) (c : C) : ∑ l : Fin m, rowNorm N (S.outputClass l)
      (fun i => execute S N W m l i - execute (S.clipped K) N W m l i) / Real.sqrt (N c) ≤ Real.sqrt R₀ * G := by
    have hc : 0 < Real.sqrt (N c) := Real.sqrt_pos.2 (by exact_mod_cast hB.pos c)
    calc _ ≤ ∑ l : Fin m, Real.sqrt R₀ * clipGap S N K W l := sum_le_sum fun l _ => by
          have hw : Real.sqrt (N (S.outputClass l)) ≤ Real.sqrt R₀ * Real.sqrt (N c) := by
            rw [← Real.sqrt_mul (by linarith [hB.R_one_le])]
            exact Real.sqrt_le_sqrt ((hB.upper _).trans
              (mul_le_mul_of_nonneg_left (hB.lower c) (by linarith [hB.R_one_le])))
          rw [rowNorm_execute_clipped S K W l (hB.pos _), div_le_iff₀ hc]
          calc _ ≤ clipGap S N K W l * (Real.sqrt R₀ * Real.sqrt (N c)) := mul_le_mul_of_nonneg_left hw (hg l)
            _ = _ := by ring
      _ ≤ _ := by
          rw [← mul_sum, Fin.sum_univ_eq_sum_range (fun j => clipGap S N K W j)]
          exact mul_le_mul_of_nonneg_left ((sum_le_sum_of_subset_of_nonneg (range_subset_range.2 hm)
            fun j _ _ => hg j).trans_eq (Fin.sum_univ_eq_sum_range _ T).symm) (Real.sqrt_nonneg _)
  set e := fun b : ℕ => |outMoment S N W b - outMoment (S.clipped K) N W b|
  -- P71 (4.19) on the clipped execution: `e_b ≤ D + L_K √R₀ G + L_K Σ_{a<b} e_a`.
  have hrec (b : ℕ) (hb : b < T) : e b ≤ (D + LK * (Real.sqrt R₀ * G)) + LK * ∑ a ∈ range b, e a := by
    have h := P.moment_gap_le N hK0 hb (hB.pos _) W (execute (S.clipped K) N W b)
    have hsum : ∑ a : Fin b, |outMoment S N W a - moments (S.clipped K) N (execute (S.clipped K) N W b) a| =
        ∑ a ∈ range b, e a := by
      rw [← Fin.sum_univ_eq_sum_range e b]
      exact sum_congr rfl fun a _ =>
        congrArg (fun x => |outMoment S N W a - x|) (moments_execute (S.clipped K) N W a.isLt.le)
    have hD1 : ‖momentDefect S N K W b‖ / Real.sqrt ν ≤ D := by
      have h1 := single_le_sum (s := univ) (f := fun b : Fin T => ‖momentDefect S N K W b‖ / Real.sqrt ν)
        (fun b _ => div_nonneg (norm_nonneg _) hν.le) (mem_univ (⟨b, hb⟩ : Fin T))
      exact h1
    have hmb : Real.sqrt ν ≤ Real.sqrt (N (S.momentClass b)) := Real.sqrt_le_sqrt (hB.lower _)
    have hdef : ‖momentDefect S N K W b‖ / Real.sqrt (N (S.momentClass b)) ≤ D :=
      (div_le_div_of_nonneg_left (norm_nonneg _) hν hmb).trans hD1
    rw [hsum] at h
    simp only [Pi.sub_def] at h
    calc e b ≤ _ := h
      _ ≤ D + LK * (∑ a ∈ range b, e a + Real.sqrt R₀ * G) :=
          add_le_add hdef (mul_le_mul_of_nonneg_left (add_le_add le_rfl (hcols hb.le _)) hLK)
      _ = _ := by ring
  set A₀ := D + LK * (Real.sqrt R₀ * G)
  have hA0 : 0 ≤ A₀ := add_nonneg hD (mul_nonneg hLK hG)
  have hQ : 1 ≤ (1 + LK) ^ T := one_le_pow₀ (by linarith)
  have hsum : ∑ b : Fin T, e b ≤ T * (A₀ * (1 + LK) ^ T) := by
    have hb (b : Fin T) : e b ≤ A₀ * (1 + LK) ^ T :=
      (Programs.ClipMom.rec_bound hLK fun j hj => hrec j (lt_of_le_of_lt hj b.isLt)).trans
        (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) b.isLt.le) hA0)
    calc _ ≤ ∑ _b : Fin T, A₀ * (1 + LK) ^ T := sum_le_sum fun b _ => hb b
      _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hn : 0 < N cl := hB.pos cl
  have hn' : (0 : ℝ) < N cl := by exact_mod_cast hn
  -- The test's tail on the original rows, against the defect budget.
  have htail : |(∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl -
      (∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl| ≤
        |Lf| * 2 ^ pf / K * defectBudget S N W T cl (pf + 2) := by
    refine (abs_avg_sub_avg_le _ _).trans ?_
    have hpt (i : Fin (N cl)) : |f (classRows S T cl N W i) - clipTest K f (classRows S T cl N W i)| ≤
        |Lf| * 2 ^ pf / K * (1 + (∑ b : Fin T, |outMoment S N W b| +
          ∑ l, |history S cl (execute S N W T) i l|)) ^ (pf + 2) := by
      have h := clipTest_tail_le hf hK (classRows S T cl N W i)
      rw [classRows, sum_abs_append] at h
      exact h.trans_eq (by ring)
    calc _ ≤ (∑ i : Fin (N cl), |Lf| * 2 ^ pf / K * (1 + (∑ b : Fin T, |outMoment S N W b| +
          ∑ l, |history S cl (execute S N W T) i l|)) ^ (pf + 2)) / N cl :=
          div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpt i) hn'.le
      _ = |Lf| * 2 ^ pf / K * ((∑ i : Fin (N cl), (1 + (∑ b : Fin T, |outMoment S N W b| +
          ∑ l, |history S cl (execute S N W T) i l|)) ^ (pf + 2)) / N cl) := by
          rw [← mul_sum, mul_div_assoc]
      _ ≤ _ := mul_le_mul_of_nonneg_left (avg_one_add_pow_le N W hn (by omega)) (by positivity)
  -- The clipped test is Lipschitz in the moment gaps and the column gaps.
  have hclip : |(∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl -
      (∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl| ≤
        LfK * (∑ b : Fin T, e b + Real.sqrt R₀ * G) := by
    refine (avg_clipTest_sub_le S hf hK0 hn (fun b => outMoment S N W b) (fun b => outMoment (S.clipped K) N W b)
      (execute S N W T) (execute (S.clipped K) N W T)).trans (mul_le_mul_of_nonneg_left ?_ hLfK)
    exact add_le_add le_rfl (hcols le_rfl cl)
  have hmid := abs_sub_le ((∑ i : Fin (N cl), f (classRows S T cl N W i)) / N cl)
    ((∑ i : Fin (N cl), clipTest K f (classRows S T cl N W i)) / N cl)
    ((∑ i : Fin (N cl), clipTest K f (classRows (S.clipped K) T cl N W i)) / N cl)
  have hfin : ∑ b : Fin T, e b + Real.sqrt R₀ * G ≤ (T + 1) * (1 + LK) ^ (T + 1) * (D + Real.sqrt R₀ * G) := by
    have h1 : (1 + LK) ^ T ≤ (1 + LK) ^ (T + 1) := pow_le_pow_right₀ (by linarith) T.le_succ
    have hT : (0 : ℝ) ≤ T := Nat.cast_nonneg T
    rw [pow_succ]
    nlinarith [mul_nonneg (mul_nonneg hT hD) (mul_nonneg hLK (zero_le_one.trans hQ)),
      mul_nonneg (mul_nonneg hT hG) (zero_le_one.trans hQ), mul_nonneg hG (mul_nonneg hLK (zero_le_one.trans hQ)),
      mul_nonneg hD (zero_le_one.trans hQ), mul_le_mul_of_nonneg_left hQ hG]
  calc _ ≤ |Lf| * 2 ^ pf / K * defectBudget S N W T cl (pf + 2) + LfK * (∑ b : Fin T, e b + Real.sqrt R₀ * G) :=
        hmid.trans (add_le_add htail hclip)
    _ ≤ _ := by
        rw [mul_assoc LfK, mul_assoc LfK]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hfin hLfK)

omit [DecidableEq C] in
/-- `x⁴ ≤ y / u⁴` gives `x ≤ (1 + y) / u`. -/
private theorem le_of_pow_four_le {x y u : ℝ} (hu : 0 < u) (h : x ^ 4 ≤ y / u ^ 4) :
    x ≤ (1 + y) / u := by
  have hw : (x * u) ^ 4 ≤ y := by
    rw [mul_pow, ← le_div_iff₀ (by positivity)]
    exact h
  rw [le_div_iff₀ hu]
  nlinarith [sq_nonneg ((x * u) ^ 2 - 1 / 2), sq_nonneg (x * u - 1 / 2)]

/-- The clipping gap of a feedback program is measurable in the seed. -/
theorem FeedbackPLProgram.measurable_clipGap (P : FeedbackPLProgram S T L p) (N : C → ℕ) {K : ℝ} (hK : 0 ≤ K)
    {k : ℕ} (hk : k < T) : Measurable fun W => clipGap S N K W k := by
  have hc (W : WIdx S N → ℝ) : clipGap S N K W k =
      Real.sqrt (Programs.StableDeg.mom 2 ((Programs.ClipMom.specRun S N).col W k -
        (Programs.ClipMom.clipRun S N K).col W k)) := by
    rw [← clipGap_sq_eq, Real.sqrt_sq (by unfold clipGap; positivity)]
  simp_rw [hc]
  unfold Programs.StableDeg.mom
  exact ((Finset.measurable_sum _ fun i _ => ((((Programs.ClipMom.specRun_executes P N).meas k hk i).sub
    ((Programs.ClipMom.clipRun_executes P N hK).meas k hk i)).abs.pow_const 2)).div_const _).sqrt

/-- P71 Lemma 8 for class averages, uniformly over a feedback family: `E|A - A^K| ≤ D / K` for every `K ≥ 1`. -/
theorem classAverage_clip_l1 {J : ℕ} {B R₀ : ℝ} (hf : Limits.PseudoLipschitz f Lf pf) (cl : C) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (z : Programs.ClipMom.FeedbackCase C T J p L B R₀) (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal |(∑ i : Fin (z.width cl), f (classRows z.spec T cl z.width W i)) / z.width cl -
        (∑ i : Fin (z.width cl), clipTest K f (classRows (z.spec.clipped K) T cl z.width W i)) / z.width cl|
          ∂law z.spec z.width ≤ ENNReal.ofReal (D / K) := by
  set e₀ := pf + p * (T + 1)
  obtain ⟨A, m, hA, hdef⟩ := Programs.ClipMom.FeedbackCase.local_defects (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R₀) (4 * (e₀ + 1))
  obtain ⟨Mv, Ms, hM⟩ := Programs.ClipMom.FeedbackCase.moment_tables (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R₀)
  have hgap (b : Fin T) := Programs.ClipMom.FeedbackCase.mean_gap (C := C) (J := J) (p := p) (L := L) (B := B)
    (R := R₀) b.isLt (e₀ + 1)
  choose Ag hAg0 hAg using hgap
  set c := |Lf| * 3 ^ pf * (T + 1) * ((1 + |L|) * 3 ^ p) ^ (T + 1)
  set Dv := 1 + ∑ b : Fin T, |Mv b m|
  set a := |Lf| * 2 ^ pf * budgetBound Mv Ms T (pf + 2) + c * (T * (1 + A * Dv))
  set g := c * Real.sqrt R₀ * ∑ b : Fin T, Ag b
  have hc : 0 ≤ c := by positivity
  have hDv : 0 ≤ Dv := by positivity
  have hbB : 0 ≤ budgetBound Mv Ms T (pf + 2) := by
    unfold budgetBound
    positivity
  have ha : 0 ≤ a := by positivity
  have hg : 0 ≤ g := mul_nonneg (by positivity) (sum_nonneg fun b _ => hAg0 b)
  refine ⟨a + g, add_nonneg ha hg, fun z K hK => ?_⟩
  have hK0 : 0 < K := by linarith
  have hL := z.regular.L_nonneg
  have hφ := fun j (hj : j < T) => z.regular.continuous_input hj
  have hψ := fun b (hb : b < T) => z.regular.continuous_moment hb
  have hν : 0 < Real.sqrt z.floor := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one z.balanced.one_le)
  have hgap0 (W : WIdx z.spec z.width → ℝ) (j : ℕ) : 0 ≤ clipGap z.spec z.width K W j := by
    unfold clipGap
    positivity
  have hvB0 (W : WIdx z.spec z.width → ℝ) : 0 ≤ z.vectorBudget W T m :=
    add_nonneg zero_le_one (sum_nonneg fun b _ => empMoment_nonneg z.width W b m)
  -- The Lipschitz constants of the clipped program and test grow like `K^e₀`.
  have hMK : |Lf| * (1 + 2 * K) ^ pf * (T + 1) * (1 + L * (1 + 2 * K) ^ p) ^ (T + 1) ≤ c * K ^ e₀ := by
    have h1 : (1 + 2 * K) ^ pf ≤ 3 ^ pf * K ^ pf := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by linarith) (by linarith) pf
    have h2 : (1 + L * (1 + 2 * K) ^ p) ^ (T + 1) ≤ ((1 + |L|) * 3 ^ p) ^ (T + 1) * K ^ (p * (T + 1)) := by
      rw [pow_mul, ← mul_pow, abs_of_nonneg hL]
      exact pow_le_pow_left₀ (by positivity) (one_add_clipLip_le hL p hK) _
    calc _ ≤ |Lf| * (3 ^ pf * K ^ pf) * (T + 1) * (((1 + |L|) * 3 ^ p) ^ (T + 1) * K ^ (p * (T + 1))) := by
          gcongr
      _ = _ := by
          simp only [c, e₀, pow_add K pf]
          ring
  -- Each moment defect is `(1 + A vB) / K^(e₀+1)` by P71 (4.17).
  have hD (W : WIdx z.spec z.width → ℝ) : ∑ b : Fin T, ‖momentDefect z.spec z.width K W b‖ / Real.sqrt z.floor ≤
      T * ((1 + A * z.vectorBudget W T m) / K ^ (e₀ + 1)) := by
    have hb (b : Fin T) : ‖momentDefect z.spec z.width K W b‖ / Real.sqrt z.floor ≤
        (1 + A * z.vectorBudget W T m) / K ^ (e₀ + 1) := by
      have h4 := (le_add_of_nonneg_left (by positivity)).trans (hdef z K hK b b.isLt W)
      have hv : z.vectorBudget W b m ≤ z.vectorBudget W T m := by
        unfold Programs.ClipMom.FeedbackCase.vectorBudget
        rw [Fin.sum_univ_eq_sum_range (fun l => empMoment z.spec z.width W l m),
          Fin.sum_univ_eq_sum_range (fun l => empMoment z.spec z.width W l m)]
        exact add_le_add le_rfl (sum_le_sum_of_subset_of_nonneg (range_subset_range.2 b.isLt.le)
          fun l _ _ => empMoment_nonneg z.width W l m)
      have h4' : (‖momentDefect z.spec z.width K W b‖ / Real.sqrt z.floor) ^ 4 ≤
          A * z.vectorBudget W b m / (K ^ (e₀ + 1)) ^ 4 := h4.trans_eq (by ring)
      refine (le_of_pow_four_le (pow_pos hK0 _) h4').trans ?_
      gcongr
    calc _ ≤ ∑ _b : Fin T, (1 + A * z.vectorBudget W T m) / K ^ (e₀ + 1) := sum_le_sum fun b _ => hb b
      _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hpt (W : WIdx z.spec z.width → ℝ) :
      |(∑ i : Fin (z.width cl), f (classRows z.spec T cl z.width W i)) / z.width cl -
        (∑ i : Fin (z.width cl), clipTest K f (classRows (z.spec.clipped K) T cl z.width W i)) / z.width cl| ≤
      K⁻¹ * ((|Lf| * 2 ^ pf * defectBudget z.spec z.width W T cl (pf + 2) +
        c * (T * (1 + A * z.vectorBudget W T m))) +
          c * Real.sqrt R₀ * K ^ (e₀ + 1) * ∑ j : Fin T, clipGap z.spec z.width K W j) := by
    have h0 : 0 ≤ ∑ b : Fin T, ‖momentDefect z.spec z.width K W b‖ / Real.sqrt z.floor +
        Real.sqrt R₀ * ∑ j : Fin T, clipGap z.spec z.width K W j :=
      add_nonneg (sum_nonneg fun b _ => div_nonneg (norm_nonneg _) hν.le)
        (mul_nonneg (Real.sqrt_nonneg _) (sum_nonneg fun j _ => hgap0 W j))
    calc _ ≤ _ := classAverage_clip_le z.regular hf z.balanced cl hK W
      _ ≤ |Lf| * 2 ^ pf / K * defectBudget z.spec z.width W T cl (pf + 2) + c * K ^ e₀ *
          (T * ((1 + A * z.vectorBudget W T m) / K ^ (e₀ + 1)) +
            Real.sqrt R₀ * ∑ j : Fin T, clipGap z.spec z.width K W j) :=
          add_le_add le_rfl (mul_le_mul hMK (add_le_add (hD W) le_rfl) h0 (by positivity))
      _ = _ := by
          field_simp
          ring
  have hdb := z.regular.measurable_defectBudget z.width le_rfl cl (pf + 2)
  have hvB : Measurable fun W => z.vectorBudget W T m :=
    measurable_const.add (Finset.measurable_sum _ fun b _ => measurable_empMoment_of z.width hφ hψ b.isLt m)
  have hvBint : ∫⁻ W, ENNReal.ofReal (z.vectorBudget W T m) ∂law z.spec z.width ≤ ENNReal.ofReal Dv := by
    unfold Programs.ClipMom.FeedbackCase.vectorBudget
    refine lintegral_ofReal_add_le measurable_const (fun _ => zero_le_one)
      (fun W => sum_nonneg fun b _ => empMoment_nonneg z.width W b m) zero_le_one
      (sum_nonneg fun b _ => abs_nonneg _) (by simp) (lintegral_ofReal_sum_le _
        (fun b _ => measurable_empMoment_of z.width hφ hψ b.isLt m) (fun b _ W => empMoment_nonneg z.width W b m)
        (fun b _ => abs_nonneg _) fun b _ => ?_)
    exact (hM z b b.isLt m).1.trans (ENNReal.ofReal_le_ofReal (le_abs_self _))
  have hdbint := z.regular.lintegral_defectBudget_le z.width le_rfl (fun l hl r => (hM z l hl r).1)
    (fun b hb r => (hM z b hb r).2) cl (pf + 2)
  have h1 : ∫⁻ W, ENNReal.ofReal (|Lf| * 2 ^ pf * defectBudget z.spec z.width W T cl (pf + 2) +
      c * (T * (1 + A * z.vectorBudget W T m))) ∂law z.spec z.width ≤ ENNReal.ofReal a :=
    lintegral_ofReal_add_le (measurable_const.mul hdb)
      (fun W => mul_nonneg (by positivity) (defectBudget_nonneg _ W T cl _))
      (fun W => mul_nonneg hc (mul_nonneg (Nat.cast_nonneg T) (add_nonneg zero_le_one (mul_nonneg hA (hvB0 W)))))
      (by positivity) (by positivity) (lintegral_ofReal_mul_le (by positivity) hdbint)
      (lintegral_ofReal_mul_le hc (lintegral_ofReal_mul_le (Nat.cast_nonneg T)
        (lintegral_ofReal_add_le measurable_const (fun _ => zero_le_one)
          (fun W => mul_nonneg hA (hvB0 W)) zero_le_one (mul_nonneg hA hDv) (by simp)
          (lintegral_ofReal_mul_le hA hvBint))))
  have h2 : ∫⁻ W, ENNReal.ofReal (c * Real.sqrt R₀ * K ^ (e₀ + 1) * ∑ j : Fin T, clipGap z.spec z.width K W j)
      ∂law z.spec z.width ≤ ENNReal.ofReal (c * Real.sqrt R₀ * K ^ (e₀ + 1) * ∑ b : Fin T, Ag b / K ^ (e₀ + 1)) :=
    lintegral_ofReal_mul_le (by positivity) (lintegral_ofReal_sum_le _
      (fun j _ => z.regular.measurable_clipGap z.width hK0.le j.isLt) (fun j _ W => hgap0 W j)
      (fun b _ => div_nonneg (hAg0 b) (by positivity)) fun b _ => hAg b z K hK)
  have hfm : Measurable fun W => |Lf| * 2 ^ pf * defectBudget z.spec z.width W T cl (pf + 2) +
      c * (T * (1 + A * z.vectorBudget W T m)) :=
    (measurable_const.mul hdb).add (measurable_const.mul (measurable_const.mul
      (measurable_const.add (measurable_const.mul hvB))))
  calc _ ≤ ∫⁻ W, ENNReal.ofReal (K⁻¹ * ((|Lf| * 2 ^ pf * defectBudget z.spec z.width W T cl (pf + 2) +
        c * (T * (1 + A * z.vectorBudget W T m))) +
          c * Real.sqrt R₀ * K ^ (e₀ + 1) * ∑ j : Fin T, clipGap z.spec z.width K W j)) ∂law z.spec z.width :=
        lintegral_mono fun W => ENNReal.ofReal_le_ofReal (hpt W)
    _ ≤ ENNReal.ofReal (K⁻¹ * (a + c * Real.sqrt R₀ * K ^ (e₀ + 1) * ∑ b : Fin T, Ag b / K ^ (e₀ + 1))) :=
        lintegral_ofReal_mul_le (inv_nonneg.2 hK0.le)
          (lintegral_ofReal_add_le hfm
            (fun W => add_nonneg (mul_nonneg (by positivity) (defectBudget_nonneg _ W T cl _))
              (mul_nonneg hc (mul_nonneg (Nat.cast_nonneg T) (add_nonneg zero_le_one (mul_nonneg hA (hvB0 W))))))
            (fun W => mul_nonneg (by positivity) (sum_nonneg fun j _ => hgap0 W j)) ha
            (mul_nonneg (by positivity) (sum_nonneg fun b _ => div_nonneg (hAg0 b) (by positivity))) h1 h2)
    _ = _ := by
        congr 1
        simp only [g, ← sum_div]
        field_simp

end TensorEngine.VardimReal
