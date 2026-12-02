/- Clipping both scalar and vector reads gives a bounded Lipschitz feedback run on each balanced profile. -/
import TensorEngine.Proofs.Programs.ClipMom.Profile
import TensorEngine.Proofs.VardimPL.Clip

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {C : Type} [DecidableEq C]

/-- A spec's execution as a profile run. -/
def specRun (S : Spec C) (N : C → ℕ) : ProfileRun S N where
  input := fun _ G => input S N G
  col := fun W k i => outVec S N W k i

/-- P71 (4.4): the `K`-clipped execution on the same seed, every moment recomputed with both reads clipped. -/
def clipRun (S : Spec C) (N : C → ℕ) (K : ℝ) : ProfileRun S N where
  input := fun _ G => input (S.clipped K) N G
  col := fun W k i => outVec (S.clipped K) N W k i

section Executes

variable {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p) (N : C → ℕ)
include P

/-- Source-normalised matrix multiplication of the native prefix gives the observed column. -/
theorem specRun_executes : (specRun S N).Executes T := by
  refine ⟨fun W k _ i => ?_, fun k hk i => (continuous_outVec_of N (fun _ hj => P.continuous_input hj)
    (fun _ hb => P.continuous_moment hb) hk i).measurable⟩
  have hh : (specRun S N).paddedHistory W k = execute S N W k := funext fun j => (execute_eq_outVec S W j).symm
  exact congrArg (fun G => applyOp S N W k (input S N G) i) hh.symm

theorem clipRun_executes {K : ℝ} (hK : 0 ≤ K) : (clipRun S N K).Executes T := by
  have hc := P.clipped hK
  refine ⟨fun W k _ i => ?_, fun k hk i => (continuous_outVec_of (S := S.clipped K) N
    (fun _ hj => hc.continuous_input hj) (fun _ hj => hc.continuous_moment hj) hk i).measurable⟩
  have hh : (clipRun S N K).paddedHistory W k = execute (S.clipped K) N W k :=
    funext fun j => (execute_eq_outVec (S.clipped K) W j).symm
  exact congrArg (fun G => applyOp (S.clipped K) N W k (input (S.clipped K) N G) i) hh.symm

end Executes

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
def run (z : Case) : ProfileRun z.spec z.width := specRun z.spec z.width

/-- P71 (4.4) recomputes every moment with both scalar and row reads clipped. -/
def clippedRun (z : Case) (K : ℝ) : ProfileRun z.spec z.width := clipRun z.spec z.width K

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
  refine ⟨clipRun_executes z.regular z.width hK0, hnonneg, hnonneg, ?_, ?_, ?_⟩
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

end FeedbackCase
end TensorEngine.Programs.ClipMom
