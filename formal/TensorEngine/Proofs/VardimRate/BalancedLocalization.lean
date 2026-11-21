import TensorEngine.Proofs.VardimPL.Truncation
import TensorEngine.Proofs.VardimRate.BalancedProfile
import TensorEngine.Proofs.VardimRate.BalancedProjection

noncomputable section

namespace TensorEngine.VardimRate

open VardimReal

variable {C : Type} [DecidableEq C] (S : Spec C) {T p pψ : ℕ} {L Lψ R : ℝ}
    {ψ : (Fin T → ℝ) → ℝ}

/-- One projected seed supplies every instruction, including repeated and transposed uses. -/
def projectedWeights (n : C → ℕ) (R : ℝ) (W : WIdx S n → ℝ) : WIdx S n → ℝ :=
  WithLp.ofLp (spectralProjection S n R (WithLp.toLp 2 W))

/-- The statistic in P72 (31) clips the arguments of both the program and the test. -/
def localizedAverage (n : C → ℕ) (R B : ℝ) (c : C) (ψ : (Fin T → ℝ) → ℝ)
    (W : WIdx S n → ℝ) : ℝ :=
  executedAverage (S.clipped B) n c (clipTest B ψ) (projectedWeights S n R W)

/-- P72 (28) inspects the coordinates of the original execution. -/
def localizationEvent (n : C → ℕ) (R B : ℝ) (T : ℕ) : Set (WIdx S n → ℝ) :=
  operatorEvent S n (Kstar R ((S.M : ℝ) + 1)) ∩
    {W | ∀ k : Fin T, ∀ i : Fin (n (S.outputClass k)), |outVec S n W k i| ≤ B}

/-- On P72's good event the localized and original class averages coincide, pathwise. -/
theorem localizedAverage_eq_on (P : PLProgram S T L p) (n : C → ℕ) (c : C) (R : ℝ)
    {B : ℝ} (hB : 0 ≤ B) :
    Set.EqOn (localizedAverage S n R B c ψ) (executedAverage S n c ψ)
      (localizationEvent S n R B T) := by
  intro W hW
  -- The operator constraint fixes the shared seed under projection.
  have hball : WithLp.toLp 2 W ∈ spectralSeedBall S n R := hW.1
  have hweights : projectedWeights S n R W = W :=
    congrArg (fun x : EuclideanSpace ℝ (WIdx S n) => WithLp.ofLp x)
      ((spectralProjection_retraction S n R).2 hball)
  -- Each history entry is a bounded output coordinate or a padded or off-class zero.
  have hrow (k : ℕ) (hk : k ≤ T) (d : C) (i : ℕ) :
      (fun j => Limits.clip B (history S d (execute S n W k) i j)) =
        history S d (execute S n W k) i := by
    funext j
    by_cases hd : S.outputClass j = d
    · simp only [history, if_pos hd, execute_eq_outVec S W j, Programs.eg]
      split_ifs with hi
      · exact Limits.clip_of_abs_le (hW.2 ⟨j.val, j.isLt.trans_le hk⟩ ⟨i, hi⟩)
      · exact Limits.clip_zero hB
    · simpa only [history, if_neg hd] using Limits.clip_zero hB
  have hexec (k : ℕ) : k ≤ T → execute (S.clipped B) n W k = execute S n W k := by
    induction k with
    | zero => exact fun _ => rfl
    | succ k ih =>
      intro hk
      have hkt : k < T := hk
      have hprev := ih hkt.le
      -- On the common prefix, clipping fixes the row and the activation ignores moments.
      have hin : input (S.clipped B) n (execute S n W k) = input S n (execute S n W k) := by
        funext i
        change S.σ k * S.φ k _ (fun j => Limits.clip B (history S (S.inputClass k) (execute S n W k) i j)) =
          S.σ k * S.φ k _ (history S (S.inputClass k) (execute S n W k) i)
        rw [hrow k hkt.le (S.inputClass k) i]
        exact congrArg (fun v : ℝ => S.σ k * v) (P.momentFree k hkt _ _ _)
      -- Both executions apply the same oriented matrix to these inputs.
      have hnext : next (S.clipped B) n W (execute S n W k) = next S n W (execute S n W k) :=
        congrArg (applyOp S n W k) hin
      simp only [execute, hprev, hnext]
  -- The same row identity fixes every summand of the final test.
  unfold localizedAverage executedAverage empiricalAverage
  rw [hweights, hexec T le_rfl]
  apply congrArg (fun z : ℝ => z / n c)
  exact Finset.sum_congr rfl fun i _ => congrArg ψ (hrow T le_rfl c i)

/-- Unnormalized Euclidean form of P72 (30), with a common polynomial envelope for the prefix. -/
theorem projected_clipped_vector_lipschitz (P : PLProgram S T L p) (hR : 1 ≤ R) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ (k : Fin T) (W W' : WIdx S n → ℝ),
        ‖outVec (S.clipped B) n (projectedWeights S n R W) k -
          outVec (S.clipped B) n (projectedWeights S n R W') k‖ ≤
          H * B ^ (p * T) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  sorry

/-- Averaging the clipped test gains the inverse square root of its class width in P72 (31). -/
theorem localizedAverage_lipschitz (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ W W', |localizedAverage S n R B c ψ W - localizedAverage S n R B c ψ W'| ≤
        (H * B ^ (p * T + pψ) / Real.sqrt N) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  sorry

/-- P72 (35) bounds the localized test even on seeds outside the good event. -/
theorem localizedAverage_abs_le (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (c : C) (R B : ℝ), 1 ≤ B → ∀ W,
      |localizedAverage S n R B c ψ W| ≤ D * B ^ (pψ + 1) := by
  sorry

end TensorEngine.VardimRate
