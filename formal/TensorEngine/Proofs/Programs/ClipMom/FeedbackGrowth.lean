/- Growth of executed feedback scalars in terms of the preceding empirical column moments. -/
import TensorEngine.Proofs.Programs.ClipMom.Feedback
import TensorEngine.Proofs.VardimPL.ClipError

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L B : ℝ} {p : ℕ}

/-- Scalar growth, pathwise: `|μ_b|^q ≤ (B + L)^q · defectBudget`, by Jensen and pseudo-Lipschitz growth. -/
theorem abs_outMoment_pow_le (P : FeedbackPLProgram S T L p) (hbB : |S.ψ b 0 0| ≤ B) (hb : b < T)
    {N : C → ℕ} (hn : 0 < N (S.momentClass b)) (W : WIdx S N → ℝ) (q : ℕ) :
    |outMoment S N W b| ^ q ≤ (B + L) ^ q * defectBudget S N W b (S.momentClass b) ((p + 1) * q) := by
  have hL := P.L_nonneg
  have hB0 : 0 ≤ B := (abs_nonneg _).trans hbB
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · simp only [pow_zero, mul_zero, one_mul, defectBudget, zero_tsub]
    have : 0 ≤ ∑ l : Fin b, if S.outputClass l = S.momentClass b then empMoment S N W l 0 else 0 :=
      sum_nonneg fun l _ => by split_ifs <;> simp [empMoment_nonneg]
    have : (0 : ℝ) ≤ ∑ a : Fin b, (1 : ℝ) := by positivity
    linarith
  set c := S.momentClass b
  set n := N c
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  set μ := fun a : Fin b => outMoment S N W a
  set u := fun i : Fin n => history S c (execute S N W b) i
  set w := fun i : Fin n => 1 + (∑ a, |μ a| + ∑ l, |u i l|)
  have hw : ∀ i, 0 ≤ w i := fun i => by positivity
  have hx : ∀ i, |S.ψ b μ (u i)| ≤ (B + L) * w i ^ (p + 1) := by
    intro i
    have h := (P.moment_pl b hb).growth (Fin.append μ (u i))
    simp only [Fin.append_left, Fin.append_right] at h
    have hv : ‖(Fin.append μ (u i) : Fin (b + b) → ℝ)‖ ≤ ∑ a, |μ a| + ∑ l, |u i l| :=
      (Limits.pi_norm_le_sum_abs _).trans_eq (sum_abs_append μ (u i))
    refine h.trans ?_
    rw [abs_of_nonneg hL]
    gcongr
    · exact hbB
    · simp only [w]
      linarith
  have hpow : ∀ i, |S.ψ b μ (u i)| ^ q ≤ (B + L) ^ q * w i ^ ((p + 1) * q) := fun i => by
    rw [pow_mul, ← mul_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) (hx i) q
  have hjensen : (∑ i, |S.ψ b μ (u i)| / n) ^ q ≤ (∑ i, |S.ψ b μ (u i)| ^ q) / n := by
    obtain ⟨r, rfl⟩ : ∃ r, q = r + 1 := ⟨q - 1, by omega⟩
    have h := pow_sum_div_card_le_sum_pow (s := univ) (f := fun i : Fin n => |S.ψ b μ (u i)|)
      (fun i _ => abs_nonneg _) r
    simp only [card_univ, Fintype.card_fin] at h
    rw [← sum_div, div_pow, pow_succ (n : ℝ), ← div_div, div_le_div_iff_of_pos_right hn']
    exact h
  have he : outMoment S N W b = (∑ i, S.ψ b μ (u i)) / n := outMoment_eq S N W b
  calc |outMoment S N W b| ^ q ≤ (∑ i, |S.ψ b μ (u i)| / n) ^ q := by
        rw [he, abs_div, abs_of_pos hn', ← sum_div]
        exact pow_le_pow_left₀ (by positivity) (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) hn'.le) q
    _ ≤ (∑ i, |S.ψ b μ (u i)| ^ q) / n := hjensen
    _ ≤ (∑ i, (B + L) ^ q * w i ^ ((p + 1) * q)) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpow i) hn'.le
    _ = (B + L) ^ q * ((∑ i, w i ^ ((p + 1) * q)) / n) := by rw [← mul_sum, mul_div_assoc]
    _ ≤ _ := mul_le_mul_of_nonneg_left (avg_one_add_pow_le N W hn (by nlinarith)) (by positivity)

end TensorEngine.VardimReal

namespace TensorEngine.Programs.ClipMom.FeedbackCase

open VardimReal

variable {C : Type} [DecidableEq C] {T J p : ℕ} {L B R : ℝ}

local notation "Case" => FeedbackCase C T J p L B R

/-- Only the earlier executed vector moments are needed after expanding the causal scalar reads. -/
def vectorBudget (z : Case) (W : WIdx z.spec z.width → ℝ) (k m : ℕ) : ℝ :=
  1 + ∑ b : Fin k, empMoment z.spec z.width W b m

theorem empMoment_le_vectorBudget (z : Case) (W : WIdx z.spec z.width → ℝ)
    {b k q m : ℕ} (hb : b < k) (hq : q ≤ m) :
    empMoment z.spec z.width W b q ≤ z.vectorBudget W k m := by
  let n := z.width (z.spec.outputClass b)
  let x (i : Fin n) := |outVec z.spec z.width W b i|
  have hn : (0 : ℝ) < n := by exact_mod_cast z.balanced.pos (z.spec.outputClass b)
  -- Below one the constant pays for the smaller power, and above one the larger power does.
  have hx (i : Fin n) : x i ^ q ≤ 1 + x i ^ m := by
    have h0 : 0 ≤ x i := abs_nonneg _
    rcases le_total (x i) 1 with hi | hi
    · exact (pow_le_one₀ h0 hi (n := q)).trans (le_add_of_nonneg_right (pow_nonneg h0 m))
    · exact (pow_le_pow_right₀ hi hq).trans (le_add_of_nonneg_left zero_le_one)
  calc
    empMoment z.spec z.width W b q ≤ (∑ i : Fin n, (1 + x i ^ m)) / n :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hx i) hn.le
    _ = 1 + empMoment z.spec z.width W b m := by
      change _ = 1 + (∑ i : Fin n, x i ^ m) / n
      rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
        add_div, div_self hn.ne']
    _ ≤ _ := add_le_add le_rfl (single_le_sum (f := fun l : Fin k => empMoment z.spec z.width W l m)
      (fun l _ => empMoment_nonneg z.width W l m) (mem_univ (⟨b, hb⟩ : Fin k)))

/-- Propagate a common bound on the earlier empirical moments through the scalar reads. -/
private theorem scalar_growth_of_emp_le (n q : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) k, k < n → k < T → ∀ W (v : ℝ), 1 ≤ v →
      (∀ b < k, ∀ r ≤ m, empMoment z.spec z.width W b r ≤ v) → |outMoment z.spec z.width W k| ^ q ≤ A * v := by
  induction n generalizing q with
  | zero =>
      refine ⟨0, 0, le_rfl, ?_⟩
      intro z k hk
      exact (Nat.not_lt_zero k hk).elim
  | succ n ih =>
      -- Jensen at order q reads earlier scalars at order r.
      let r := (p + 1) * q
      obtain ⟨A, m, hA, hprev⟩ := ih r
      let c (j : ℕ) : ℝ := |B + L| ^ q * (((j + j : ℕ) : ℝ) + 1) ^ (r - 1)
      have hc (j : ℕ) : 0 ≤ c j := by
        dsimp only [c]
        positivity
      refine ⟨c n * (1 + (n : ℝ) * A + n), max m r, mul_nonneg (hc n) (by positivity), ?_⟩
      intro z k hk hkT W v hv hvec
      have hkn : k ≤ n := Nat.le_of_lt_succ hk
      have hv0 : 0 ≤ v := zero_le_one.trans hv
      -- Each of the two sums in the defect budget has at most n terms.
      have sum_bound (f : Fin k → ℝ) (u : ℝ) (hu : 0 ≤ u) (hf : ∀ b, f b ≤ u) :
          ∑ b, f b ≤ (n : ℝ) * u := by
        have h := sum_le_card_nsmul univ f u (fun b _ => hf b)
        simp only [card_univ, Fintype.card_fin, nsmul_eq_mul] at h
        exact h.trans (mul_le_mul_of_nonneg_right (by exact_mod_cast hkn) hu)
      have hs := sum_bound (fun b => |outMoment z.spec z.width W b| ^ r) (A * v) (mul_nonneg hA hv0)
        (fun b => hprev z b (b.isLt.trans_le hkn) (b.isLt.trans hkT) W v hv
          (fun l hl u hu => hvec l (hl.trans b.isLt) u (hu.trans (le_max_left m r))))
      have he := sum_bound (fun b => if z.spec.outputClass b = z.spec.momentClass k then
          empMoment z.spec z.width W b r else 0) v hv0 (fun b => by
        split_ifs
        · exact hvec b b.isLt r (le_max_right m r)
        · exact hv0)
      have hsum := add_le_add (add_le_add hv hs) he
      have hfactor : v + (n : ℝ) * (A * v) + n * v = (1 + (n : ℝ) * A + n) * v := by ring
      -- Enlarge the Jensen coefficient to the one at the end of this prefix.
      have hbase : ((k + k : ℕ) : ℝ) ≤ ((n + n : ℕ) : ℝ) := by exact_mod_cast Nat.add_le_add hkn hkn
      have hcoef : c k ≤ c n := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (add_le_add hbase (le_refl (1 : ℝ))) (r - 1)) (pow_nonneg (abs_nonneg _) q)
      have hbound := (mul_le_mul_of_nonneg_left (hsum.trans_eq hfactor) (hc k)).trans
        (mul_le_mul_of_nonneg_right hcoef (show 0 ≤ (1 + (n : ℝ) * A + n) * v by positivity))
      have hBL : 0 ≤ B + L := add_nonneg ((abs_nonneg _).trans (z.bias k hkT).2) z.regular.L_nonneg
      refine (abs_outMoment_pow_le z.regular (z.bias k hkT).2 hkT (z.balanced.pos _) W q).trans ?_
      simpa only [c, r, abs_of_nonneg hBL, defectBudget, mul_assoc] using hbound

/-- Iterating `abs_outMoment_pow_le` bounds an original scalar by moments of strictly earlier columns. -/
theorem scalar_growth (q : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) k, k < T → ∀ W,
      |outMoment z.spec z.width W k| ^ q ≤ A * z.vectorBudget W k m := by
  obtain ⟨A, m, hA, hs⟩ := scalar_growth_of_emp_le (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R) T q
  refine ⟨A, m, hA, fun z k hk W => hs z k hk hk W (z.vectorBudget W k m) ?_ ?_⟩
  · exact le_add_of_nonneg_right (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m)
  exact fun b hb r hr => empMoment_le_vectorBudget z W hb hr

end TensorEngine.Programs.ClipMom.FeedbackCase
