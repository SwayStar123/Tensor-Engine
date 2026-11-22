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

/-- Use the radius bound `1 + 2K ≤ 3K` at each iteration of the scalar recurrence. -/
private theorem clipped_slope_pow_le (hL : 0 ≤ L) {K : ℝ} (hK : 1 ≤ K) (q : ℕ) :
    (1 + L * (1 + 2 * K) ^ p) ^ q ≤ (1 + |L| * 3 ^ p) ^ q * K ^ (p * q) := by
  have hK0 : 0 ≤ K := zero_le_one.trans hK
  have hp : (1 + 2 * K) ^ p ≤ 3 ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by positivity) (by linarith) p
  have h : 1 + L * (1 + 2 * K) ^ p ≤ (1 + |L| * 3 ^ p) * K ^ p := by
    rw [abs_of_nonneg hL]
    nlinarith only [mul_le_mul_of_nonneg_left hp hL, (one_le_pow₀ hK : 1 ≤ K ^ p)]
  calc
    _ ≤ ((1 + |L| * 3 ^ p) * K ^ p) ^ q := pow_le_pow_left₀ (by positivity) h q
    _ = _ := by rw [mul_pow, pow_mul]

/-- Keep the histories fixed so every earlier scalar read obeys the same recurrence. -/
private theorem clipped_moment_lip_prefix (z : Case) {K : ℝ} (hK : 1 ≤ K) {k b : ℕ}
    (hb : b ≤ k) (hbT : b < T) (G G' : Fin k → ℕ → ℝ) :
    Real.sqrt z.floor * |moments (z.spec.clipped K) z.width G b - moments (z.spec.clipped K) z.width G' b| ≤
      (1 + L * (1 + 2 * K) ^ p) ^ T * ∑ a : Fin k, rowNorm z.width (z.spec.outputClass a) (G a - G' a) := by
  let S := z.spec.clipped K
  let D := L * (1 + 2 * K) ^ p
  let s := Real.sqrt z.floor
  let δ (j : ℕ) := |moments S z.width G j - moments S z.width G' j|
  let v (a : Fin k) := rowNorm z.width (z.spec.outputClass a) (G a - G' a)
  let V := ∑ a, v a
  have hc := z.regular.clipped (zero_le_one.trans hK)
  have hD : 0 ≤ D := hc.L_nonneg
  have hs : 0 ≤ s := Real.sqrt_nonneg _
  have hv (a : Fin k) : 0 ≤ v a := norm_nonneg _
  have hV : 0 ≤ V := sum_nonneg fun a _ => hv a
  have step (j : ℕ) (hj : j ≤ b) : s * δ j ≤ D * V + D * ∑ l ∈ range j, s * δ l := by
    let c := S.momentClass j
    have hjk := hj.trans hb
    let ι := Fin.castLEEmb hjk
    let u (X : Fin k → ℕ → ℝ) (i : Fin (z.width c)) := history S c (fun a => X (ι a)) i
    let μ (X : Fin k → ℕ → ℝ) (a : Fin j) := moments S z.width X a
    let w (a : Fin j) := ‖(WithLp.toLp 2 fun i => u G i a - u G' i a : Vec (z.width c))‖
    -- Unfold just the current average, leaving its earlier scalar reads on the full histories.
    have he (X : Fin k → ℕ → ℝ) :
        moments S z.width X j = (∑ i : Fin (z.width c), S.ψ j (μ X) (u X i)) / z.width c := by
      rw [moments, dite_eq_left hjk]
      simp only [c, μ, u, ι, Fin.coe_castLEEmb]
    have havg : δ j ≤ D * ((∑ a : Fin j, δ a) + ∑ a : Fin j, w a / Real.sqrt (z.width c)) := by
      change |moments S z.width G j - moments S z.width G' j| ≤ _
      rw [he G, he G']
      exact abs_rowMap_avg_sub_le (f := S.ψ j) (z.balanced.pos c) hD
        (hc.moment_lip j (hj.trans_lt hbT)) (μ G) (μ G') (u G) (u G')
    -- A matching column contributes its Euclidean gap, and the prefix embeds in the full sum.
    have hw (a : Fin j) : w a ≤ v (ι a) :=
      norm_history_sub_le S (N := z.width) c (fun t => G (ι t)) (fun t => G' (ι t)) a
    have hrows : (∑ a, w a) ≤ V := by
      refine (sum_le_sum fun a _ => hw a).trans ?_
      simpa only [sum_map] using
        (sum_le_sum_of_subset_of_nonneg (f := v) (subset_univ (univ.map ι)) fun a _ _ => hv a)
    -- Averaging divides by the class's square-root width, which dominates the floor's.
    have hn : 0 < Real.sqrt (z.width c) := Real.sqrt_pos.2 (by exact_mod_cast z.balanced.pos c)
    have hw0 : 0 ≤ ∑ a, w a := sum_nonneg fun a _ => norm_nonneg _
    have hscaled : s * ((∑ a, w a) / Real.sqrt (z.width c)) ≤ V := calc
      _ ≤ Real.sqrt (z.width c) * ((∑ a, w a) / Real.sqrt (z.width c)) :=
        mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt (z.balanced.lower c)) (div_nonneg hw0 hn.le)
      _ = ∑ a, w a := mul_div_cancel₀ _ hn.ne'
      _ ≤ V := hrows
    rw [← sum_div] at havg
    rw [← Fin.sum_univ_eq_sum_range (fun l => s * δ l) j, ← mul_sum]
    nlinarith only [mul_le_mul_of_nonneg_left havg hs, mul_le_mul_of_nonneg_left hscaled hD]
  -- Sum the causal recursion, then enlarge the exponent to the fixed horizon.
  calc
    s * δ b ≤ D * V * (1 + D) ^ b := rec_bound (e := fun l => s * δ l) hD step
    _ ≤ (1 + D) * V * (1 + D) ^ b := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_left zero_le_one) hV) (by positivity)
    _ = (1 + D) ^ (b + 1) * V := by
      rw [pow_succ]
      ring
    _ ≤ (1 + D) ^ T * V :=
      mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (le_add_of_nonneg_right hD) hbT) hV

/-- P71 (4.6) for recursively computed scalar reads on two arbitrary histories. -/
theorem clipped_moment_lip :
    ∃ (A : ℝ) (d : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ G G' : Fin k → ℕ → ℝ,
      Real.sqrt z.floor *
          |moments (z.spec.clipped K) z.width G k - moments (z.spec.clipped K) z.width G' k| ≤
        A * K ^ d * ∑ b : Fin k, rowNorm z.width (z.spec.outputClass b) (G b - G' b) := by
  refine ⟨(1 + |L| * 3 ^ p) ^ T, p * T, by positivity, ?_⟩
  intro z K hK k hk G G'
  exact (clipped_moment_lip_prefix z hK le_rfl hk G G').trans
    (mul_le_mul_of_nonneg_right (clipped_slope_pow_le (p := p) z.regular.L_nonneg hK T)
      (sum_nonneg fun _ _ => norm_nonneg _))

/-- P71 (4.1), (4.4)–(4.6) give bounded Lipschitz inputs after folding the scalar recursion. -/
theorem clipped_boundedLip :
    ∃ (Λ : ℝ) (d : ℕ), ∀ (z : Case) (K : ℝ), 1 ≤ K → (z.clippedRun K).BoundedLip T (Λ * K ^ d) := by
  let U : ℝ := 1 + |L| * 3 ^ p
  let amp : ℝ := (|B| + |L|) * 2 ^ (p + 1)
  let lip : ℝ := (Real.sqrt R * (T : ℝ) + 1) * U ^ (T + 1)
  let Λ := max amp lip
  let d := max (p + 1) (p * (T + 1))
  refine ⟨Λ, d, ?_⟩
  intro z K hK
  let S := z.spec.clipped K
  let D := L * (1 + 2 * K) ^ p
  let Q := 1 + D
  have hK0 : 0 ≤ K := zero_le_one.trans hK
  have hc := z.regular.clipped hK0
  have hD : 0 ≤ D := hc.L_nonneg
  have hQ1 : 1 ≤ Q := le_add_of_nonneg_right hD
  have hDQ : D ≤ Q := le_add_of_nonneg_left zero_le_one
  have hamp : 0 ≤ amp := by
    dsimp only [amp]
    positivity
  have hΛ : 0 ≤ Λ := hamp.trans (le_max_left _ _)
  have hbound (A : ℝ) (a : ℕ) (hA : A ≤ Λ) (ha : a ≤ d) : A * K ^ a ≤ Λ * K ^ d :=
    mul_le_mul hA (pow_le_pow_right₀ hK ha) (pow_nonneg hK0 _) hΛ
  have hnonneg := mul_nonneg hΛ (pow_nonneg hK0 d)
  refine ⟨⟨?_, ?_⟩, hnonneg, hnonneg, ?_, ?_, ?_⟩
  · intro W k _ i
    have hh : (z.clippedRun K).paddedHistory W k = execute S z.width W k :=
      funext fun j => (execute_eq_outVec S W j).symm
    exact congrArg (fun G => applyOp S z.width W k (input S z.width G) i) hh.symm
  · intro k hk i
    exact (continuous_outVec_of (S := S) z.width (fun _ hj => hc.continuous_input hj)
      (fun _ hj => hc.continuous_moment hj) hk i).measurable
  · intro k hk G i
    -- Both kinds of reads lie in the same sup-norm ball after clipping.
    let x := Fin.append (fun a : Fin k => moments S z.width G a) (history S (S.inputClass k) G i)
    let y : Fin (k + k) → ℝ := fun a => Limits.clip K (x a)
    have hy : ‖y‖ ≤ K := Limits.norm_clip_le hK0 x
    have hg : |(z.clippedRun K).input k G i| ≤
        (|z.spec.σ k * z.spec.φ k 0 0| + |L|) * (1 + ‖y‖) ^ (p + 1) := by
      -- The two halves of the clipped joint vector are the evaluator's scalar and history reads.
      change |z.spec.σ k * z.spec.φ k (fun b => Limits.clip K (moments S z.width G b))
        (fun a => Limits.clip K (history S (S.inputClass k) G i a))| ≤ _
      have h := (z.regular.input_pl k hk).growth y
      simp only [y, x, Fin.append_left, Fin.append_right, Pi.zero_apply] at h
      exact h
    have hB := (z.bias k hk).1.trans (le_abs_self B)
    have hradius : 1 + ‖y‖ ≤ 2 * K := by linarith only [hK, hy]
    calc
      _ ≤ _ := hg
      _ ≤ (|B| + |L|) * (2 * K) ^ (p + 1) :=
        mul_le_mul (add_le_add hB (le_refl |L|)) (pow_le_pow_left₀ (by positivity) hradius (p + 1))
          (by positivity) (by positivity)
      _ = amp * K ^ (p + 1) := by rw [mul_pow, ← mul_assoc]
      _ ≤ _ := hbound amp _ (le_max_left _ _) (le_max_left _ _)
  · intro k hk G G'
    let c := S.inputClass k
    let μ (X : Fin k → ℕ → ℝ) (a : Fin k) := moments S z.width X a
    let u (X : Fin k → ℕ → ℝ) (i : Fin (z.width c)) := history S c X i
    let m := ∑ a : Fin k, |μ G a - μ G' a|
    let w (a : Fin k) := ‖(WithLp.toLp 2 fun i => u G i a - u G' i a : Vec (z.width c))‖
    let V := ∑ a : Fin k, rowNorm z.width (z.spec.outputClass a) (G a - G' a)
    let M := Q ^ T * V
    have hm0 : 0 ≤ m := sum_nonneg fun _ _ => abs_nonneg _
    have hV : 0 ≤ V := sum_nonneg fun _ _ => norm_nonneg _
    have hVM : V ≤ M := le_mul_of_one_le_left hV (one_le_pow₀ hQ1)
    -- Each of the k earlier scalar reads satisfies the prefix estimate on these histories.
    have hsum : Real.sqrt z.floor * m ≤ T * M := calc
      _ = ∑ a : Fin k, Real.sqrt z.floor * |μ G a - μ G' a| := by rw [← mul_sum]
      _ ≤ ∑ _a : Fin k, M := sum_le_sum fun a _ =>
        clipped_moment_lip_prefix z hK a.isLt.le (a.isLt.trans hk) G G'
      _ = k * M := by simp only [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ T * M := mul_le_mul_of_nonneg_right (by exact_mod_cast hk.le) (hV.trans hVM)
    -- Broadcasting the scalar gap costs at most the square root of the balance ratio.
    have hwidth : Real.sqrt (z.width c) ≤ Real.sqrt R * Real.sqrt z.floor := by
      rw [← Real.sqrt_mul (zero_le_one.trans z.balanced.R_one_le)]
      exact Real.sqrt_le_sqrt (z.balanced.upper c)
    have hbroad : Real.sqrt (z.width c) * m ≤ Real.sqrt R * (T * M) := calc
      _ ≤ (Real.sqrt R * Real.sqrt z.floor) * m := mul_le_mul_of_nonneg_right hwidth hm0
      _ = Real.sqrt R * (Real.sqrt z.floor * m) := mul_assoc _ _ _
      _ ≤ _ := mul_le_mul_of_nonneg_left hsum (Real.sqrt_nonneg _)
    have hrows : (∑ a, w a) ≤ V := sum_le_sum fun a _ => norm_history_sub_le S (N := z.width) c G G' a
    have hrow : rowNorm z.width c ((z.clippedRun K).input k G - (z.clippedRun K).input k G') ≤
        D * (Real.sqrt (z.width c) * m) + D * ∑ a, w a :=
      norm_rowMap_sub_le (f := fun m x => S.σ k * S.φ k m x) hD hD (hc.input_lip k hk)
        (μ G) (μ G') (u G) (u G')
    have hQpow : Q ^ (T + 1) ≤ U ^ (T + 1) * K ^ (p * (T + 1)) :=
      clipped_slope_pow_le (p := p) z.regular.L_nonneg hK (T + 1)
    calc
      _ ≤ _ := hrow
      _ ≤ Q * (Real.sqrt R * (T * M)) + Q * M := add_le_add
        (mul_le_mul hDQ hbroad (mul_nonneg (Real.sqrt_nonneg _) hm0) (hD.trans hDQ))
        (mul_le_mul hDQ (hrows.trans hVM) (sum_nonneg fun _ _ => norm_nonneg _) (hD.trans hDQ))
      _ = (Real.sqrt R * T + 1) * Q ^ (T + 1) * V := by
        dsimp only [M]
        rw [pow_succ]
        ring
      _ ≤ (Real.sqrt R * T + 1) * (U ^ (T + 1) * K ^ (p * (T + 1))) * V :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hQpow (by positivity)) hV
      _ = lip * K ^ (p * (T + 1)) * V := by rw [← mul_assoc (Real.sqrt R * T + 1)]
      _ ≤ _ := mul_le_mul_of_nonneg_right (hbound lip _ (le_max_right _ _) (le_max_right _ _)) hV
  · intro k hk π
    -- Bind the weights and the output coordinate in the clipped spec before rewriting the execution.
    change ∀ (W : WIdx S z.width → ℝ) (i : Fin (z.width (S.outputClass k))),
      outVec S z.width (permuteWeights S π W) k i = outVec S z.width W k (π (S.outputClass k) i)
    intro W i
    rw [outVec_apply S (permuteWeights S π W) hk i, outVec_apply S W hk (π (S.outputClass k) i),
      execute_permute S π W T]
    simp only [permuteHistory, coordinateMap, dite_eq_left i.isLt]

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

private theorem read_defect_step (z : Case) {K D : ℝ} (hK : 1 ≤ K) {k : ℕ} (hk : k < T)
    (W : WIdx z.spec z.width → ℝ)
    (hx : ‖clipDefect z.spec z.width K W k‖ / Real.sqrt z.floor ≤ D)
    (hm : ‖momentDefect z.spec z.width K W k‖ / Real.sqrt z.floor ≤ D) :
    let G := execute z.spec z.width W k
    let g := fun j => |outMoment z.spec z.width W j -
      moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
    max (g k) (rowSize z.width (z.spec.inputClass k) (input z.spec z.width G - input (z.spec.clipped K) z.width G)) ≤
      D + L * (1 + 2 * K) ^ p * ∑ b : Fin k, g b := by
  let G := execute z.spec z.width W k
  let μ := fun a : Fin k => outMoment z.spec z.width W a
  let μK := fun a : Fin k => moments (z.spec.clipped K) z.width G a
  let g := fun j => |outMoment z.spec z.width W j -
    moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
  let u := fun c => history z.spec c G
  let E := L * (1 + 2 * K) ^ p * ∑ a, |μ a - μK a|
  have hc := z.regular.clipped (K := K) (zero_le_one.trans hK)
  have hE : 0 ≤ E := mul_nonneg hc.L_nonneg (sum_nonneg fun _ _ => abs_nonneg _)
  -- Restrict each clipped scalar read to its own original prefix.
  have hread (a : Fin k) : μK a = moments (z.spec.clipped K) z.width (execute z.spec z.width W a) a := by
    apply moments_congr (z.spec.clipped K) z.width G _ a a.isLt.le le_rfl
    intro t
    dsimp only [G]
    rw [execute_at, execute_at] <;> rfl
  have hsum : (∑ a : Fin k, g a) = ∑ a, |μ a - μK a| :=
    sum_congr rfl fun a _ => congrArg (fun t => |μ a - t|) (hread a).symm
  -- Dividing by the native square root cancels the norm cost of broadcasting the scalar error.
  have rows (c : C) (x y v : ℕ → ℝ) (hd : rowNorm z.width c (x - y) / Real.sqrt z.floor ≤ D)
      (hv : ∀ i : Fin (z.width c), |y i - v i| ≤ E) : rowSize z.width c (x - v) ≤ D + E := by
    have hf : 0 < Real.sqrt z.floor := Real.sqrt_pos.2 (lt_of_lt_of_le zero_lt_one z.balanced.one_le)
    have hl := Real.sqrt_le_sqrt (z.balanced.lower c)
    have hn := hf.trans_le hl
    have hxy := (div_le_div_of_nonneg_left (norm_nonneg (rowVec z.width c (x - y))) hf hl).trans hd
    have hyv : rowNorm z.width c (y - v) ≤ E * Real.sqrt (z.width c) :=
      vn_le_of_abs_le (x := fun i : Fin (z.width c) => y i - v i) hE hv
    have ht : rowNorm z.width c (x - v) ≤ rowNorm z.width c (x - y) + rowNorm z.width c (y - v) :=
      vn_sub_le (fun i : Fin (z.width c) => x i) (fun i => y i) (fun i => v i)
    calc
      rowSize z.width c (x - v) ≤ (rowNorm z.width c (x - y) + rowNorm z.width c (y - v)) /
          Real.sqrt (z.width c) := div_le_div_of_nonneg_right ht hn.le
      _ ≤ D + E := by
        rw [add_div]
        exact add_le_add hxy ((div_le_iff₀ hn).2 hyv)
  change max (g k) (rowSize z.width (z.spec.inputClass k)
    (input z.spec z.width G - input (z.spec.clipped K) z.width G)) ≤ D + L * (1 + 2 * K) ^ p * ∑ a : Fin k, g a
  rw [hsum]
  apply max_le
  · let c := z.spec.momentClass k
    let f := fun (a : Fin k → ℝ) (i : ℕ) => z.spec.ψ k a (u c i)
    let fc := fun (a : Fin k → ℝ) (i : ℕ) => (z.spec.clipped K).ψ k a (u c i)
    have hr := rows c (f μ) (fc μ) (fc μK) hm fun i => by
      simpa only [sub_self, abs_zero, sum_const_zero, add_zero] using hc.moment_lip k hk μ μK (u c i) (u c i)
    have h₁ : outMoment z.spec z.width W k = (∑ i : Fin (z.width c), f μ i) / z.width c :=
      outMoment_eq z.spec z.width W k
    have h₂ : moments (z.spec.clipped K) z.width G k = (∑ i : Fin (z.width c), fc μK i) / z.width c := by
      rw [moments, dif_pos le_rfl] <;> rfl
    -- The absolute difference of averages is at most the RMS of the row differences.
    change |outMoment z.spec z.width W k - moments (z.spec.clipped K) z.width G k| ≤ D + E
    rw [h₁, h₂, ← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast]
    exact (div_le_div_of_nonneg_right (abs_sum_le_sum_abs _ _) (Nat.cast_nonneg (z.width c))).trans
      ((mean_abs_le_rowSize (N := z.width) c (z.balanced.pos c) (f μ - fc μK)).trans hr)
  · let c := z.spec.inputClass k
    let f := fun (a : Fin k → ℝ) (i : ℕ) => z.spec.σ k * z.spec.φ k a (u c i)
    let fc := fun (a : Fin k → ℝ) (i : ℕ) => (z.spec.clipped K).σ k * (z.spec.clipped K).φ k a (u c i)
    have hi : input z.spec z.width G = f μ := funext fun i => input_execute z.spec z.width W k i
    change rowSize z.width c (input z.spec z.width G - fc μK) ≤ D + E
    rw [hi]
    apply rows c (f μ) (fc μ) (fc μK) hx
    intro i
    simpa only [sub_self, abs_zero, sum_const_zero, mul_zero, add_zero] using hc.input_lip k hk μ μK (u c i) (u c i)

private theorem fixed_history_defects (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      let G := execute z.spec z.width W k
      let U := A / K ^ s * z.vectorBudget W k m
      |outMoment z.spec z.width W k - moments (z.spec.clipped K) z.width G k| ^ 4 ≤ U ∧
        rowSize z.width (z.spec.inputClass k)
          (input z.spec z.width G - input (z.spec.clipped K) z.width G) ^ 4 ≤ U := by
  -- Reserve four powers of the clipped Lipschitz constant for every possible predecessor.
  let t := s + p * T * 4
  let c : ℝ := 1 + |L| * 3 ^ p
  have hc : 0 ≤ c := add_nonneg zero_le_one (mul_nonneg (abs_nonneg L) (pow_nonneg (by norm_num) p))
  obtain ⟨A, m, hA, hlocal⟩ := local_defects (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) t
  refine ⟨A * c ^ (T * 4), m, mul_nonneg hA (pow_nonneg hc _), fun z K hK k hk W => ?_⟩
  let g := fun j => |outMoment z.spec z.width W j -
    moments (z.spec.clipped K) z.width (execute z.spec z.width W j) j|
  let v := fun j =>
    let G := execute z.spec z.width W j
    rowSize z.width (z.spec.inputClass j) (input z.spec z.width G - input (z.spec.clipped K) z.width G)
  let e := fun j => max (g j) (v j)
  let ℓ := L * (1 + 2 * K) ^ p
  have hℓ : 0 ≤ ℓ := (z.regular.clipped (K := K) (zero_le_one.trans hK)).L_nonneg
  have hK0 : 0 < K := zero_lt_one.trans_le hK
  let U := A / K ^ t * z.vectorBudget W k m
  have hbudget : 0 ≤ z.vectorBudget W k m :=
    add_nonneg zero_le_one (sum_nonneg fun b _ => empMoment_nonneg z.width W b m)
  have hU : 0 ≤ U := mul_nonneg (div_nonneg hA (pow_nonneg hK0.le t)) hbudget
  let D := Real.sqrt (Real.sqrt U)
  have hD : 0 ≤ D := Real.sqrt_nonneg _
  have hD4 : D ^ 4 = U := calc
    D ^ 4 = (D ^ 2) ^ 2 := by ring
    _ = U := by rw [show D ^ 2 = Real.sqrt U from Real.sq_sqrt (Real.sqrt_nonneg U), Real.sq_sqrt hU]
  have root {x : ℝ} (h : x ^ 4 ≤ U) : x ≤ D :=
    le_of_pow_le_pow_left₀ (n := 4) (by norm_num) hD (h.trans_eq hD4.symm)
  have he : e k ≤ D * (1 + ℓ) ^ k := by
    apply rec_bound (e := e) hℓ
    intro j hj
    have hjT := hj.trans_lt hk
    -- Every earlier local defect is paid for by the same moment order on the prefix at k.
    have hprefix : z.vectorBudget W j m ≤ z.vectorBudget W k m := by
      unfold vectorBudget
      simp only [Fin.sum_univ_eq_sum_range (fun b => empMoment z.spec z.width W b m)]
      exact add_le_add (le_refl (1 : ℝ)) (sum_le_sum_of_subset_of_nonneg (range_mono hj)
        (fun b _ _ => empMoment_nonneg z.width W b m))
    let x := ‖clipDefect z.spec z.width K W j‖ / Real.sqrt z.floor
    let y := ‖momentDefect z.spec z.width K W j‖ / Real.sqrt z.floor
    have hjU : x ^ 4 + y ^ 4 ≤ U := (hlocal z K hK j hjT W).trans
      (mul_le_mul_of_nonneg_left hprefix (div_nonneg hA (pow_nonneg hK0.le t)))
    have hstep := read_defect_step z hK hjT W
      (root ((le_add_of_nonneg_right (by positivity : 0 ≤ y ^ 4)).trans hjU))
      (root ((le_add_of_nonneg_left (by positivity : 0 ≤ x ^ 4)).trans hjU))
    change e j ≤ D + ℓ * ∑ a : Fin j, g a at hstep
    rw [Fin.sum_univ_eq_sum_range g] at hstep
    -- The recurrence bounds each earlier scalar defect by the maximum of the scalar and input defects.
    have hsum : (∑ a ∈ range j, g a) ≤ ∑ a ∈ range j, e a :=
      sum_le_sum fun a _ => le_max_left (g a) (v a)
    exact hstep.trans (add_le_add (le_refl D) (mul_le_mul_of_nonneg_left hsum hℓ))
  -- Bound the solved recurrence uniformly up to T and cancel its K powers against the reserve.
  have hpow : (1 + 2 * K) ^ p ≤ (3 : ℝ) ^ p * K ^ p := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith only [hK]) (by linarith only [hK]) p
  have hscale : 1 + ℓ ≤ c * K ^ p := by
    have h := mul_le_mul_of_nonneg_left hpow z.regular.L_nonneg
    dsimp only [c, ℓ]
    rw [abs_of_nonneg z.regular.L_nonneg, add_mul, one_mul, mul_assoc]
    exact add_le_add (one_le_pow₀ hK) h
  have heT : e k ≤ D * (c * K ^ p) ^ T :=
    he.trans (mul_le_mul_of_nonneg_left ((pow_le_pow_right₀ (by linarith only [hℓ] : 1 ≤ 1 + ℓ) hk.le).trans
      (pow_le_pow_left₀ (by linarith only [hℓ] : 0 ≤ 1 + ℓ) hscale T)) hD)
  have hg : 0 ≤ g k := abs_nonneg _
  have hv : 0 ≤ v k := div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)
  have h4 : e k ^ 4 ≤ A * c ^ (T * 4) / K ^ s * z.vectorBudget W k m := calc
    e k ^ 4 ≤ (D * (c * K ^ p) ^ T) ^ 4 := pow_le_pow_left₀ (hg.trans (le_max_left _ _)) heT 4
    _ = D ^ 4 * c ^ (T * 4) * K ^ (p * T * 4) := by
      simp only [mul_pow, pow_mul]
      ring
    _ = _ := by
      rw [hD4]
      dsimp only [U, t]
      rw [pow_add]
      field_simp [hK0.ne'] <;> ring
  exact ⟨(pow_le_pow_left₀ hg (le_max_left (g k) (v k)) 4).trans h4,
    (pow_le_pow_left₀ hv (le_max_right (g k) (v k)) 4).trans h4⟩

/-- P71 (4.18) on a fixed original vector prefix propagates scalar defects to later scalar reads. -/
theorem scalar_read_defect (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), 0 ≤ A ∧ ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      |outMoment z.spec z.width W k -
          moments (z.spec.clipped K) z.width (execute z.spec z.width W k) k| ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  obtain ⟨A, m, hA, h⟩ := fixed_history_defects (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) s
  exact ⟨A, m, hA, fun z K hK k hk W => (h z K hK k hk W).1⟩

/-- P71 (4.17)–(4.19) for the entire input map, including recomputed scalar reads on the original history. -/
theorem input_defect (s : ℕ) :
    ∃ (A : ℝ) (m : ℕ), ∀ (z : Case) (K : ℝ), 1 ≤ K → ∀ k < T, ∀ W,
      rowSize z.width (z.spec.inputClass k)
          (z.run.input k (z.run.paddedHistory W k) - (z.clippedRun K).input k (z.run.paddedHistory W k)) ^ 4 ≤
        A / K ^ s * z.vectorBudget W k m := by
  obtain ⟨A, m, _, h⟩ := fixed_history_defects (C := C) (T := T) (J := J) (p := p) (L := L) (B := B) (R := R) s
  refine ⟨A, m, fun z K hK k hk W => ?_⟩
  have hh : z.run.paddedHistory W k = execute z.spec z.width W k :=
    funext fun b => (execute_eq_outVec z.spec W b).symm
  rw [hh]
  exact (h z K hK k hk W).2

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
