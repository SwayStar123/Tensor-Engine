import TensorEngine.Proofs.Programs.BPLikePlus.Yang
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) (ρ : C → ℝ) {T : ℕ} {L : ℝ} {p : ℕ}

local notation "ν" => S.feedbackHats ρ T
local notation "X" => S.feedbackInput ρ (T := T)
local notation "F" => S.freeze (S.alpha ρ)

/-- Evaluate the frozen input using only the hats preceding its multiplication. -/
def Spec.feedbackUnwinding (k : ℕ) (u : Fin k → ℝ) : ℝ :=
  ((F).stage ρ k).input F k k (Programs.eg u)

theorem feedbackUnwinding_eq (k : Fin T) (h : EuclideanSpace ℝ (Fin T)) :
    X k h = S.feedbackUnwinding ρ k (fun t => h (Fin.castLE k.isLt.le t)) := by
  rw [feedbackInput_eq_stage S ρ, Stage.input_eq F ((F).stage ρ T) k.isLt.le]
  unfold Spec.feedbackUnwinding Stage.input
  apply congrArg (fun z => (F).rowInput z k)
  apply (F).row_congr
  · exact fun i hi j => (F).stage_coef_of_le ρ k.isLt.le hi j
  · intro i hi
    simp [padHats, Programs.eg, hi, hi.trans k.isLt]

/-- Differentiation through the frozen, masked row recursion uses only earlier input maps. -/
theorem feedbackUnwinding_differentiable (k : Fin T)
    (hd : ∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) :
    Differentiable ℝ (S.feedbackUnwinding ρ k) := by
  let a := ((F).stage ρ k).coef
  have hin {t i : ℕ} (hi : i ≤ k.val) (g : (Fin k → ℝ) → Fin t → ℝ)
      (hg : ∀ s, Differentiable ℝ (fun u => g u s)) :
      Differentiable ℝ (fun u => (F).rowInput (g u) i) := by
    let readRow (u : Fin k → ℝ) (s : Fin i) : ℝ :=
      if hs : s.val < t then (if S.outputClass s = S.inputClass i then g u ⟨s, hs⟩ else 0) else 0
    have hread : Differentiable ℝ readRow := by
      apply differentiable_pi.2
      intro s
      unfold readRow
      split_ifs
      all_goals first | exact hg _ | exact differentiable_const _
    exact (hd i hi).comp hread
  have hrow (t : ℕ) : t ≤ k.val → ∀ s : Fin t,
      Differentiable ℝ (fun u : Fin k → ℝ => (F).row a (Programs.eg u) t s) := by
    induction t with
    | zero => exact fun _ s => s.elim0
    | succ t ih =>
      intro ht s
      have htk : t < k.val := ht
      have hprev := ih htk.le
      refine Fin.lastCases ?_ (fun j => ?_) s
      · simp only [Spec.row, Fin.snoc_last, Programs.eg, htk, ↓reduceDIte]
        apply Differentiable.add (differentiable_apply _)
        exact Differentiable.fun_sum fun i _ =>
          (hin (i.isLt.le.trans htk.le) _ hprev).const_mul (a t i)
      · simpa only [Spec.row, Fin.snoc_castSucc] using hprev j
  exact hin (i := k) le_rfl _ (hrow k le_rfl)

/-- The prefix PL estimate in the finite hat coordinates used for the expected partials. -/
theorem feedbackUnwinding_pl (P : FeedbackPLProgram S T L p) (k : Fin T) :
    ∃ L' p', Limits.PseudoLipschitz (S.feedbackUnwinding ρ k) L' p' := by
  obtain ⟨K, e, hp⟩ := (F).exists_prefixPL_rowInput (P.freeze_pl _) ((F).stage ρ k).coef
    k.isLt.le (le_refl k.val) k.isLt
  have hK := hp.nonneg
  let n : ℝ := k.val
  have hn : 0 ≤ n := Nat.cast_nonneg _
  have hd (u v : Fin k → ℝ) : ∑ s : Fin k, |Programs.eg u s - Programs.eg v s| ≤ n * ‖u - v‖ := by
    simpa [Programs.eg, n] using Limits.sum_abs_comp_le id u v
  have hs (u : Fin k → ℝ) : ∑ s : Fin k, |Programs.eg u s| ≤ n * ‖u‖ := by
    simpa [Programs.eg] using hd u 0
  refine ⟨K * (1 + n) ^ e * n, e, fun u v => (hp.1 (Programs.eg u) (Programs.eg v)).trans ?_⟩
  have hb : 1 + ∑ s : Fin k, |Programs.eg u s| + ∑ s : Fin k, |Programs.eg v s| ≤
      (1 + n) * (1 + ‖u‖ + ‖v‖) := by nlinarith [hs u, hs v, norm_nonneg u, norm_nonneg v]
  calc
    _ ≤ K * ((1 + n) * (1 + ‖u‖ + ‖v‖)) ^ e * (n * ‖u - v‖) :=
      mul_le_mul (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hb e) hK)
        (hd u v) (sum_nonneg fun _ _ => abs_nonneg _) (by positivity)
    _ = _ := by
      rw [mul_pow]
      ring

/-- The expected partial in TP3 [A:338] for an unwinding in the earlier hats. -/
def Spec.hatPartial (k : Fin T) (Φ : (Fin k → ℝ) → ℝ) (i : Fin k) : ℝ :=
  ∫ h, fderiv ℝ Φ (fun t => h (Fin.castLE k.isLt.le t)) (Pi.single i 1) ∂ν

/-- Stein's formula for a PL unwinding under the possibly singular CDC hat law. -/
theorem feedback_hat_stein (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) :
    (∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν) =
      ∑ j : Fin k, ((S.freeze (S.alpha ρ)).stage ρ T).cov i j * S.hatPartial ρ k Φ j := by
  sorry

/-- The derivative coefficients solve the reverse normal equations with the current orientation's variance. -/
theorem feedback_partial_normal (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) (i : Fin k) (hi : S.reverse k i) :
    (∫ h, X (Fin.castLE k.isLt.le i) h *
      (∑ j : Fin k, if S.reverse k j then S.hatScale ρ k * S.hatPartial ρ k Φ j *
        X (Fin.castLE k.isLt.le j) h else 0) ∂ν) =
      (S.aspect ρ k)⁻¹ * ∫ h, h (Fin.castLE k.isLt.le i) * X k h ∂ν := by
  let e : Fin k → Fin T := Fin.castLE k.isLt.le
  let w (j : Fin k) : ℝ := if S.reverse k j then S.hatScale ρ k * S.hatPartial ρ k Φ j else 0
  have hm (t : Fin T) : MemLp (X t) 2 ν := by
    rw [funext (feedbackInput_eq_stage S ρ t)]
    exact TransposeBounds.memLp_input F ρ (P.freeze_pl _) t.isLt
  -- Since i is reverse to k, its covariance row is supported on that reverse class.
  have hcov (j : Fin k) : ((F).stage ρ T).cov i j = if S.reverse k j then
      S.hatScale ρ i * ∫ h, X (e i) h * X (e j) h ∂ν else 0 := by
    have hclass : S.sameClass (e i) (e j) ↔ S.reverse k j :=
      S.sameClass_iff_of_reverse (l := j) hi
    simpa only [hclass] using feedback_hat_cov S ρ P hρ (e i) (e j)
  -- The inverse aspect converts the reverse hat variance to the current one.
  have hscale : (S.aspect ρ k)⁻¹ * S.hatScale ρ i = S.hatScale ρ k := by
    rw [S.hatScale_of_reverse ρ hi, Spec.aspect, Spec.revScale, Spec.hatScale, inv_div]
    apply div_mul_div_cancel₀
    exact (hρ (S.outputClass k)).ne'
  calc
    _ = ∫ h, ∑ j : Fin k, w j * (X (e i) h * X (e j) h) ∂ν := by
      refine integral_congr_ae (ae_of_all _ fun h => ?_)
      rw [mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [mul_left_comm (w j) (X (e i) h) (X (e j) h)]
      simp only [w, ite_mul, zero_mul]
    _ = ∑ j : Fin k, w j * ∫ h, X (e i) h * X (e j) h ∂ν := by
      rw [integral_finsetSum univ fun j _ => ((hm (e i)).integrable_mul (hm (e j))).const_mul (w j)]
      exact sum_congr rfl fun j _ => integral_const_mul _ _
    -- Stein's identity gives the same sum after the variance conversion on each entry.
    _ = _ := by
      rw [feedback_hat_stein S ρ P hρ k Φ hd hp hu i, mul_sum]
      refine sum_congr rfl fun j _ => ?_
      rw [hcov j]
      by_cases hj : S.reverse k j
      · simp only [w, if_pos hj]
        rw [← hscale]
        ring
      · simp only [w, if_neg hj, zero_mul, mul_zero]

/-- P71 Theorem 1's frozen law satisfies TP3 defn:ZVarDim [A:338] for every differentiable PL unwinding. -/
theorem feedback_dot_of_unwinding (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (Φ : (Fin k → ℝ) → ℝ) (hd : Differentiable ℝ Φ) {LΦ : ℝ} {pΦ : ℕ}
    (hp : Limits.PseudoLipschitz Φ LΦ pΦ)
    (hu : ∀ᵐ h ∂ν, X k h = Φ (fun t => h (Fin.castLE k.isLt.le t))) :
    S.feedbackDot ρ k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k Φ j * X (Fin.castLE k.isLt.le j) h else 0 :=
  (feedback_dot_unique S ρ P hρ k (fun j => S.hatScale ρ k * S.hatPartial ρ k Φ j) _
    (fun _ => rfl) (feedback_partial_normal S ρ P hρ k Φ hd hp hu)).symm

/-- Smooth frozen row maps give TP3's expected-partial formula [A:338] using the program's own unwinding. -/
theorem cdc_plus_zdot_derivative (P : FeedbackPLProgram S T L p) (hρ : ∀ c, 0 < ρ c) (k : Fin T)
    (hd : ∀ j ≤ k.val, Differentiable ℝ (fun u => S.σ j * S.φ j (fun b => S.alpha ρ b) u)) :
    S.feedbackDot ρ k =ᵐ[ν] fun h => ∑ j : Fin k, if S.reverse k j then
      S.hatScale ρ k * S.hatPartial ρ k (S.feedbackUnwinding ρ k) j * X (Fin.castLE k.isLt.le j) h else 0 := by
  obtain ⟨L', p', hpl⟩ := feedbackUnwinding_pl S ρ P k
  exact feedback_dot_of_unwinding S ρ P hρ k _ (feedbackUnwinding_differentiable S ρ k hd) hpl
    (ae_of_all _ (feedbackUnwinding_eq S ρ k))

end TensorEngine.VardimReal
