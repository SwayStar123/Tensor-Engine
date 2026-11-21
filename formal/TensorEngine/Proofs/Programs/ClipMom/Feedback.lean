import TensorEngine.Proofs.Programs.ClipMom.ProfileMoments
import TensorEngine.Proofs.VardimPL.ClipError

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ} {L B : ℝ} {p : ℕ}

/-- P71 (4.23), pathwise: `|μ_b|^q ≤ (B + L)^q · defectBudget`, by Jensen and pseudo-Lipschitz growth. -/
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

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {C : Type} [DecidableEq C]

/-- A member of the family sharing the constants of P71 (2.1) and the balance box. -/
structure FeedbackCase (C : Type) (T J p : ℕ) (L B R : ℝ) where
  spec : Spec C
  width : C → ℕ
  floor : ℝ
  balanced : Balanced width R floor
  matrices : spec.M ≤ J
  regular : FeedbackPLProgram spec T L p
  bias : ∀ k < T, |spec.σ k * spec.φ k 0 0| ≤ B ∧ |spec.ψ k 0 0| ≤ B

namespace FeedbackCase

variable {T J p : ℕ} {L B R : ℝ}

local notation "Case" => FeedbackCase C T J p L B R

/-- P71 uses the actual feedback execution under the rectangular matrix law. -/
def run (z : Case) : ProfileRun z.spec z.width where
  input := fun _ G => input z.spec z.width G
  col := fun W k i => outVec z.spec z.width W k i

/-- P71 (4.4) recomputes every moment with both scalar and row reads clipped. -/
def clippedRun (z : Case) (K : ℝ) : ProfileRun z.spec z.width where
  input := fun _ G => input (z.spec.clipped K) z.width G
  col := fun W k i => outVec (z.spec.clipped K) z.width W k i

/-- Only the earlier executed vector moments are needed after expanding the causal scalar reads. -/
def vectorBudget (z : Case) (W : WIdx z.spec z.width → ℝ) (k m : ℕ) : ℝ :=
  1 + ∑ b : Fin k, empMoment z.spec z.width W b m

/-- Source-normalised matrix multiplication of the native prefix gives the observed column. -/
theorem run_executes (z : Case) : z.run.Executes T := by
  refine ⟨?_, fun k hk i => (continuous_outVec_of z.width (fun _ hj => z.regular.continuous_input hj)
    (fun _ hb => z.regular.continuous_moment hb) hk i).measurable⟩
  intro W k _ i
  have hh : z.run.paddedHistory W k = execute z.spec z.width W k :=
    funext fun j => (execute_eq_outVec z.spec W j).symm
  exact congrArg (fun G => applyOp z.spec z.width W k (z.run.input k G) i) hh.symm

/-- P71 (4.6) for recursively computed scalar reads on two arbitrary histories. -/
theorem clipped_moment_lip :
    ∃ (A : ℝ) (d : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ G G' : Fin k → ℕ → ℝ,
      Real.sqrt z.floor *
          |moments (z.spec.clipped K) z.width G k - moments (z.spec.clipped K) z.width G' k| ≤
        A * K ^ d * ∑ b : Fin k, rowNorm z.width (z.spec.outputClass b) (G b - G' b) := by
  sorry

/-- P71 (4.1), (4.4)–(4.6) give bounded Lipschitz inputs after folding the scalar recursion. -/
theorem clipped_boundedLip :
    ∃ (Λ : ℝ) (d : ℕ), ∀ (z : Case) (K : ℝ), 1 ≤ K → (z.clippedRun K).BoundedLip T (Λ * K ^ d) := by
  sorry

/-- Iterating P71 (4.23) bounds an original scalar by moments of strictly earlier columns. -/
theorem scalar_growth (q : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) k, k < T → ∀ W,
      |outMoment z.spec z.width W k| ^ q ≤ A * z.vectorBudget W k m := by
  sorry

private theorem empMoment_le_vectorBudget (z : Case) (W : WIdx z.spec z.width → ℝ)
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

/-- P71 (4.17) on unmodified executed arguments, for both kinds of nonlinear evaluation. -/
theorem local_defects (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      (‖clipDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 +
          (‖momentDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  let q := clipExp p s
  obtain ⟨a, r, ha, hscalar⟩ := scalar_growth (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R) q
  -- Use one moment order for the scalar growth estimate and the direct vector reads.
  let U : ℝ := a * (1 + (T : ℝ))
  let D : ℝ := 1 + (T : ℝ) * U + T
  let weight (j : ℕ) := (((j + j : ℕ) : ℝ) + 1) ^ (q - 1)
  let F : ℝ := R ^ 2 * (L * 3 ^ p) ^ 4
  have hU : 0 ≤ U := mul_nonneg ha (by positivity)
  have hD : 0 ≤ D := add_nonneg (add_nonneg zero_le_one (mul_nonneg (Nat.cast_nonneg T) hU)) (Nat.cast_nonneg T)
  have hw (j : ℕ) : 0 ≤ weight j := pow_nonneg (by positivity) _
  have hF : 0 ≤ F := mul_nonneg (sq_nonneg R) (by positivity)
  have hA := mul_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hF) (mul_nonneg (hw T) hD)
  refine ⟨2 * F * (weight T * D), max q r, hA, ?_⟩
  intro z K hK k hk W
  let V := z.vectorBudget W k (max q r)
  have hV : 1 ≤ V := le_add_of_nonneg_right
    (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg (S := z.spec) z.width W b (max q r))
  have hV0 : 0 ≤ V := zero_le_one.trans hV
  -- Each prefix contributes at most T copies of a nonnegative common bound.
  have hsum {j : ℕ} (hj : j ≤ T) {f : Fin j → ℝ} {x : ℝ} (hx : 0 ≤ x) (hf : ∀ i, f i ≤ x) :
      ∑ i, f i ≤ (T : ℝ) * x := by
    calc
      _ ≤ (j : ℝ) * x := by
        simpa only [card_univ, Fintype.card_fin, nsmul_eq_mul] using
          (sum_le_card_nsmul univ f x fun i _ => hf i)
      _ ≤ _ := mul_le_mul_of_nonneg_right (by exact_mod_cast hj) hx
  have hread (b : Fin k) : |outMoment z.spec z.width W b| ^ q ≤ U * V := by
    have hprefix : z.vectorBudget W b r ≤ (1 + (T : ℝ)) * V := calc
      _ ≤ V + (T : ℝ) * V := add_le_add hV (hsum (b.isLt.trans hk).le hV0 fun l =>
        empMoment_le_vectorBudget z W (l.isLt.trans b.isLt) (le_max_right q r))
      _ = _ := by ring
    exact ((hscalar z b (b.isLt.trans hk) W).trans
      (mul_le_mul_of_nonneg_left hprefix ha)).trans_eq (mul_assoc a _ V).symm
  have hkk : ((k + k : ℕ) : ℝ) ≤ ((T + T : ℕ) : ℝ) := by exact_mod_cast Nat.add_le_add hk.le hk.le
  have hweight : weight k ≤ weight T :=
    pow_le_pow_left₀ (by positivity) (add_le_add hkk (le_refl (1 : ℝ))) (q - 1)
  -- The same bound applies to every class, including both classes read at step k.
  have hbudget (c : C) : defectBudget z.spec z.width W k c q ≤ weight T * (D * V) := by
    have hvec (b : Fin k) :
        (if z.spec.outputClass b = c then empMoment z.spec z.width W b q else 0) ≤ V := by
      split_ifs
      · exact empMoment_le_vectorBudget z W b.isLt (le_max_left q r)
      · exact hV0
    have h := add_le_add (add_le_add hV (hsum hk.le (mul_nonneg hU hV0) hread)) (hsum hk.le hV0 hvec)
    have hfactor : V + (T : ℝ) * (U * V) + T * V = D * V := by
      dsimp only [D]
      ring
    exact (mul_le_mul_of_nonneg_left (h.trans_eq hfactor) (hw k)).trans
      (mul_le_mul_of_nonneg_right hweight (mul_nonneg hD hV0))
  -- Add the two local estimates at decay order 4s, then use K ≥ 1 to obtain order s.
  have hKpos : 0 < K := zero_lt_one.trans_le hK
  have hboth := add_le_add (z.regular.clipDefect_pow_four_le z.width z.balanced hK s hk W)
    (z.regular.momentDefect_pow_four_le z.width z.balanced hK s hk W)
  rw [← mul_add] at hboth
  refine hboth.trans ?_
  calc
    _ ≤ F / K ^ (4 * s) * (weight T * (D * V) + weight T * (D * V)) :=
      mul_le_mul_of_nonneg_left (add_le_add (hbudget _) (hbudget _)) (div_nonneg hF (pow_nonneg hKpos.le _))
    _ = (2 * F * (weight T * D)) / K ^ (4 * s) * V := by ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (div_le_div_of_nonneg_left hA (pow_pos hKpos s)
      (pow_le_pow_right₀ hK (show s ≤ 4 * s by omega))) hV0

/-- P71 (4.18) on a fixed original vector prefix propagates scalar defects to later scalar reads. -/
theorem scalar_read_defect (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      |outMoment z.spec z.width W k -
          moments (z.spec.clipped K) z.width (execute z.spec z.width W k) k| ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  sorry

/-- P71 (4.17)–(4.19) for the entire input map, including recomputed scalar reads on the original history. -/
theorem input_defect (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      rowSize z.width (z.spec.inputClass k)
          (z.run.input k (z.run.paddedHistory W k) - (z.clippedRun K).input k (z.run.paddedHistory W k)) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  sorry

/-- P71 Proposition 9's jointly PL programs satisfy the class-wise clipping hypotheses for TP3 [A:366-379]. -/
theorem clipping :
    ∃ Λ d D m, ∀ z : Case, z.run.Clipping z.clippedRun T Λ d D m := by
  obtain ⟨Λ, d, hclip⟩ := clipped_boundedLip (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  choose D m hd using input_defect (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  exact ⟨Λ, d, D, m, fun z => ⟨run_executes z, hclip z, fun s K hK k hk W => hd s z K hK k hk W⟩⟩

/-- Integrating the scalar growth estimate uses only the preceding vector table. -/
theorem scalar_table {M : ℕ → ℕ → ℝ} {k : ℕ} (hk : k < T)
    (hM : PrefixBounds (fun z : Case => z.run) k M) (q : ℕ) :
    ∃ B' : ℝ, ∀ z : Case, ∫⁻ W, ENNReal.ofReal (|outMoment z.spec z.width W k| ^ q) ∂law z.spec z.width ≤
      ENNReal.ofReal B' := by
  sorry

/-- P71 Proposition 9 (1.1)–(1.2) for the executed feedback family in TP3 [A:366-379]. -/
theorem moment_tables :
    ∃ Mv Ms : ℕ → ℕ → ℝ, ∀ (z : Case) k, k < T → ∀ q : ℕ,
      (∫⁻ W, ENNReal.ofReal (empMoment z.spec z.width W k q) ∂law z.spec z.width ≤ ENNReal.ofReal (Mv k q)) ∧
      ∫⁻ W, ENNReal.ofReal (|outMoment z.spec z.width W k| ^ q) ∂law z.spec z.width ≤ ENNReal.ofReal (Ms k q) := by
  obtain ⟨Λ, d, D, m, hc⟩ := clipping (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R)
  choose! Mv hv using profile_moment_tables (fun z : Case => z.balanced) (fun z => z.matrices) hc
  have hs (k : ℕ) (hk : k < T) (q : ℕ) := scalar_table (C := C) (J := J) (p := p) (L := L) (B := B) (R := R)
    hk (M := Mv) (fun z b hb r => hv b (hb.trans hk) r z) q
  choose! Ms hMs using hs
  exact ⟨Mv, Ms, fun z k hk q => ⟨hv k hk q z, hMs k hk q z⟩⟩

#print axioms moment_tables

end FeedbackCase
end TensorEngine.Programs.ClipMom
