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

/-- Iterating P71 (4.23) bounds an original scalar by moments of strictly earlier columns. -/
theorem scalar_growth (q : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) k, k < T → ∀ W,
      |outMoment z.spec z.width W k| ^ q ≤ A * z.vectorBudget W k m := by
  obtain ⟨A, m, hA, hs⟩ := scalar_growth_of_emp_le (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R) T q
  refine ⟨A, m, hA, fun z k hk W => hs z k hk hk W (z.vectorBudget W k m) ?_ ?_⟩
  · exact le_add_of_nonneg_right (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m)
  intro b hb r hr
  let n := z.width (z.spec.outputClass b)
  let x : Fin n → ℝ := fun i => |outVec z.spec z.width W b i|
  -- Below one, the unit in the budget pays for any power, including order zero.
  have hpow (i : Fin n) : x i ^ r ≤ 1 + x i ^ m := by
    have hx : 0 ≤ x i := abs_nonneg _
    rcases le_total (x i) 1 with h | h
    · exact (pow_le_one₀ hx h).trans (le_add_of_nonneg_right (pow_nonneg hx m))
    · exact (pow_le_pow_right₀ h hr).trans (le_add_of_nonneg_left zero_le_one)
  calc
    empMoment z.spec z.width W b r ≤ (∑ i, (1 + x i ^ m)) / n :=
      div_le_div_of_nonneg_right (sum_le_sum fun i _ => hpow i) (Nat.cast_nonneg n)
    _ ≤ 1 + empMoment z.spec z.width W b m := by
      rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, add_div]
      exact add_le_add (div_self_le_one (n : ℝ)) le_rfl
    _ ≤ z.vectorBudget W k m := add_le_add (le_refl (1 : ℝ))
      (single_le_sum (f := fun a : Fin k => empMoment z.spec z.width W a m)
        (fun a _ => empMoment_nonneg z.width W a m) (mem_univ (⟨b, hb⟩ : Fin k)))

/-- P71 (4.17) on unmodified executed arguments, for both kinds of nonlinear evaluation. -/
theorem local_defects (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      (‖clipDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 +
          (‖momentDefect z.spec z.width K W k‖ / Real.sqrt z.floor) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  sorry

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
  obtain ⟨A, m, hA, hs⟩ := scalar_growth (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) q
  -- Taking absolute values gives a nonnegative majorant even for signed table entries.
  refine ⟨A * (1 + ∑ b : Fin k, |M b m|), fun z => ?_⟩
  refine (lintegral_mono fun W => ENNReal.ofReal_le_ofReal (hs z k hk W)).trans (lintegral_ofReal_mul_le hA ?_)
  have hmeas (b : Fin k) : Measurable fun W => empMoment z.spec z.width W b m :=
    measurable_empMoment_of z.width (fun _ hj => z.regular.continuous_input hj)
      (fun _ hj => z.regular.continuous_moment hj) (b.isLt.trans hk) m
  -- Expand the nonnegative budget so each integral matches an entry of the prefix table.
  have hsplit (W : WIdx z.spec z.width → ℝ) : ENNReal.ofReal (z.vectorBudget W k m) =
      1 + ∑ b : Fin k, ENNReal.ofReal (empMoment z.spec z.width W b m) := by
    rw [vectorBudget, ENNReal.ofReal_add zero_le_one (sum_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m),
      ENNReal.ofReal_one, ENNReal.ofReal_sum_of_nonneg fun (b : Fin k) _ => empMoment_nonneg z.width W b m]
  simp_rw [hsplit]
  rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
    lintegral_finsetSum univ fun b _ => (hmeas b).ennreal_ofReal,
    ENNReal.ofReal_add zero_le_one (sum_nonneg fun (b : Fin k) _ => abs_nonneg (M b m)), ENNReal.ofReal_one,
    ENNReal.ofReal_sum_of_nonneg fun (b : Fin k) _ => abs_nonneg (M b m)]
  exact add_le_add (le_refl (1 : ℝ≥0∞)) (sum_le_sum fun (b : Fin k) _ =>
    (hM z b b.isLt m).trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))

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
