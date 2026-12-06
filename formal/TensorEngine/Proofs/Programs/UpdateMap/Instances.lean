/- Regularity and forms of the standard update maps at the μP rates. -/
import TensorEngine.OpsReal.Updates
import TensorEngine.Proofs.Programs.UpdateMap
import TensorEngine.Proofs.Programs.Adam.AdamMap

noncomputable section

namespace TensorEngine.Programs

/-- A linear filter of the gradient history uses only diagonal factor pairs. -/
private def linearMat_spanForm (t B : ℕ) (c η : ℝ) (a : (s : ℕ) → Fin (s + 1) → ℝ) :
    MatMap.SpanForm (fun n t' W G i j => c * W i j - η / Real.sqrt n *
      ∑ s, a t' s * G s i j) B t where
  c := c
  K p q _ := if q = p then -η * a t p.1 else 0
  eq n W d h := by
    funext i j
    have hsum : (∑ p : Factor t B, ∑ q : Factor t B,
        (if q = p then -η * a t p.1 else 0) * d p i * h q j) =
        -η * (∑ s, a t s * ∑ b, d (s, b) i * h (s, b) j) := by
      simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      rw [Fintype.sum_prod_type, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro s _
      rw [Finset.mul_sum, Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro b _
      ring
    simp only [outerHist, hsum]
    ring

/-- SGD's constant-coefficient span form. -/
def sgdMat_spanForm (η : ℝ) (B t : ℕ) : (sgdMat η).SpanForm B t where
  c := 1
  K := (linearMat_spanForm t B 1 η (fun u s => if s = Fin.last u then 1 else 0)).K
  eq n W d h := by
    unfold sgdMat
    simpa [linearMat_spanForm, ite_mul] using
      (linearMat_spanForm t B 1 η (fun u s => if s = Fin.last u then 1 else 0)).eq n W d h

/-- Heavy ball with decoupled decay has a constant-coefficient span form. -/
def heavyBallMat_spanForm (η β wd : ℝ) (B t : ℕ) : (heavyBallMat η β wd).SpanForm B t where
  c := 1 - η * wd
  K := (linearMat_spanForm t B (1 - η * wd) η (fun u s => β ^ (u - (s : ℕ)))).K
  eq n W d h := by
    exact (linearMat_spanForm t B (1 - η * wd) η (fun u s => β ^ (u - (s : ℕ)))).eq n W d h

theorem sgdMat_spanForm_continuous (η : ℝ) (B t : ℕ) (p q : Factor t B) :
    Continuous ((sgdMat_spanForm η B t).K p q) :=
  continuous_const

theorem heavyBallMat_spanForm_continuous (η β wd : ℝ) (B t : ℕ) (p q : Factor t B) :
    Continuous ((heavyBallMat_spanForm η β wd B t).K p q) :=
  continuous_const

private lemma adamHist_eq (β1 β2 ε : ℝ) (t : ℕ) (g : Fin (t + 1) → ℝ) :
    adamHist β1 β2 ε t g =
      (∑ i, Ops.emaWeights β1 (t + 1) i * g i) /
        (Real.sqrt (∑ i, Ops.emaWeights β2 (t + 1) i * g i ^ 2) + ε) := by
  have hg (i : Fin (t + 1)) : (i : ℕ) ≤ t := Nat.le_of_lt_succ i.isLt
  simp [adamHist, Ops.adamUpdate_eq, hg]

/-- The two history presentations evaluate the same bias-corrected update. -/
theorem adamHist_eq_adS (c : AdamMlp.Cfg) (t : ℕ) (g : Fin (t + 1) → ℝ) :
    adamHist c.β₁ c.β₂ c.ε t g = AdamMlp.adS c g := by
  have hw (β : ℝ) (f : Fin (t + 1) → ℝ) :
      (∑ i, Ops.emaWeights β (t + 1) i * f i) = AdamMlp.ema β f / (1 - β ^ (t + 1)) := by
    rw [AdamMlp.ema, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Ops.emaWeights, Ops.emaWeight, Nat.succ_sub_succ_eq_sub, Nat.add_sub_cancel, Nat.sub_zero]
    ring
  rw [adamHist_eq, hw c.β₁ g, hw c.β₂ (fun i => g i ^ 2)]
  simp only [AdamMlp.adS, Training.adamUpd, pow_two]

/-- Stabilized entrywise Adam has a bounded Lipschitz history map. -/
theorem adamMat_entryForm_bddLip (η β1 : ℝ) {β2 ε : ℝ}
    (hε : 0 < ε) (hb0 : 0 < β2) (hb1 : β2 < 1) :
    BddLip (adamMat_entryForm η β1 β2 ε).U := by
  let c : AdamMlp.Cfg := ⟨0, 0, 0, η, β1, β2, ε⟩
  intro t
  obtain ⟨C, _, hC⟩ := AdamMlp.adS_bound (c := c) hb0 hb1 hε (t + 1)
  obtain ⟨L, _, hL⟩ := AdamMlp.adS_lip (c := c) hb0 hb1 hε (t + 1)
  have he (g : Fin (t + 1) → ℝ) :
      (adamMat_entryForm η β1 β2 ε).U t g = -η * AdamMlp.adS c g := by
    change -η * adamHist c.β₁ c.β₂ c.ε t g = _
    rw [adamHist_eq_adS]
  refine ⟨|η| * C, |η| * L, fun g => ?_, fun g g' => ?_⟩
  · rw [he, abs_mul, abs_neg]
    exact mul_le_mul_of_nonneg_left (hC g) (abs_nonneg η)
  · rw [he, he, ← mul_sub, abs_mul, abs_neg, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL g g') (abs_nonneg η)

end TensorEngine.Programs
