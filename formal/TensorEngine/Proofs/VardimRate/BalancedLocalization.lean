import TensorEngine.Proofs.Programs.Univ.Layered.Block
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

private theorem clip_factor_pow_le {B : ℝ} (hB : 1 ≤ B) (q : ℕ) :
    (1 + 2 * B) ^ q ≤ 3 ^ q * B ^ q := by
  rw [← mul_pow]
  exact pow_le_pow_left₀ (by linarith) (by linarith) q

private theorem clipped_lipD_le {D K B : ℝ} (hD : 0 ≤ D) (hK : 0 ≤ K)
    (hL : 0 ≤ L) (hR : 1 ≤ R) (hB : 1 ≤ B) {k : ℕ} (hk : k ≤ T) :
    lipD R D (max (L * (1 + 2 * B) ^ p) (Real.sqrt R * (L * (1 + 2 * B) ^ p))) K k ≤
      lipD R D (Real.sqrt R * L * 3 ^ p) K T * B ^ (p * T) := by
  let ℓ := L * (1 + 2 * B) ^ p
  let A := Real.sqrt R * L * 3 ^ p
  let Q := (1 + K) * (1 + A)
  have hℓ : 0 ≤ ℓ := mul_nonneg hL (pow_nonneg (by linarith) p)
  have hA : 0 ≤ A := mul_nonneg (mul_nonneg (Real.sqrt_nonneg R) hL) (by positivity)
  have hQ : 1 ≤ Q := one_le_mul_of_one_le_of_one_le (by linarith : 1 ≤ 1 + K)
    (by linarith : 1 ≤ 1 + A)
  -- Each step costs at most one factor B^p, including the additive one in lipD.
  have hstep : (1 + K) * (1 + Real.sqrt R * ℓ) ≤ Q * B ^ p := by
    rw [show Q * B ^ p = (1 + K) * ((1 + A) * B ^ p) from mul_assoc _ _ _]
    refine mul_le_mul_of_nonneg_left ?_ (by linarith)
    calc
      _ ≤ B ^ p + Real.sqrt R * (L * (3 ^ p * B ^ p)) := add_le_add (one_le_pow₀ hB)
        (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (clip_factor_pow_le hB p) hL)
          (Real.sqrt_nonneg R))
      _ = _ := by
        dsimp only [A]
        ring
  -- Both the prefactor and the power are bounded at the full horizon.
  have hpow : ((1 + K) * (1 + Real.sqrt R * ℓ)) ^ k ≤ Q ^ T * B ^ (p * T) := calc
    _ ≤ (Q * B ^ p) ^ k := pow_le_pow_left₀ (by positivity) hstep k
    _ ≤ (Q * B ^ p) ^ T := pow_le_pow_right₀
      (one_le_mul_of_one_le_of_one_le hQ (one_le_pow₀ hB)) hk
    _ = _ := by rw [mul_pow, pow_mul]
  have hk' : (k : ℝ) + 1 ≤ (T : ℝ) + 1 := by exact_mod_cast Nat.succ_le_succ hk
  unfold lipD
  rw [max_eq_right (le_mul_of_one_le_left hℓ (Real.one_le_sqrt.2 hR))]
  calc
    _ ≤ ((T : ℝ) + 1) * Real.sqrt R * D * (Q ^ T * B ^ (p * T)) :=
      mul_le_mul (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hk' (Real.sqrt_nonneg R)) hD)
        hpow (pow_nonneg (by positivity) k) (by positivity)
    _ = _ := (mul_assoc _ _ _).symm

/-- Unnormalized Euclidean form of P72 (30), with a common polynomial envelope for the prefix. -/
theorem projected_clipped_vector_lipschitz (P : PLProgram S T L p) (hR : 1 ≤ R) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ (k : Fin T) (W W' : WIdx S n → ℝ),
        ‖outVec (S.clipped B) n (projectedWeights S n R W) k -
          outVec (S.clipped B) n (projectedWeights S n R W') k‖ ≤
          H * B ^ (p * T) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  let D := biasBudget S T
  let K := Kstar R ((S.M : ℝ) + 1)
  have hD : 0 ≤ D := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hK : 0 ≤ K := Kstar_nonneg _ _
  have hL := P.L_nonneg
  let H := lipD R D (Real.sqrt R * L * 3 ^ p) K T
  have hH : 0 ≤ H := by
    dsimp only [H, lipD]
    positivity
  refine ⟨H, hH, ?_⟩
  intro n N hn B hB k W W'
  have hB0 : 0 ≤ B := zero_le_one.trans hB
  let S' := S.dropMoments.clipped B
  let w := projectedWeights S n R
  -- Dropping the unused moment maps leaves only the original input biases.
  have hb (j : ℕ) (hj : j < T) : |S'.σ j * S'.φ j 0 0| ≤ D ∧ |S'.ψ j 0 0| ≤ D := by
    constructor
    · calc
        _ = |S.σ j * S.φ j 0 0| :=
          congrArg (fun x : ℝ => |x|) (clipped_bias (S := S.dropMoments) hB0 j).1
        _ ≤ D := Finset.single_le_sum (f := fun t : Fin T => |S.σ t * S.φ t 0 0|)
          (fun _ _ => abs_nonneg _) (Finset.mem_univ (⟨j, hj⟩ : Fin T))
    · change |(0 : ℝ)| ≤ D
      rwa [abs_zero]
  have heq (Z : WIdx S n → ℝ) : outVec S' n Z k = outVec (S.clipped B) n Z k :=
    outVec_dropMoments (S.clipped B) (P.clipped hB0).momentFree n Z k.isLt
  -- The projected seeds satisfy the operator bound and contract Euclidean distance.
  have hmem (Z : WIdx S n → ℝ) : w Z ∈ operatorEvent S' n K :=
    (spectralProjection_minimizes S n R (WithLp.toLp 2 Z)).1
  have hdist : Real.sqrt (∑ i, (w W i - w W' i) ^ 2) ≤ Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
    let x : EuclideanSpace ℝ (WIdx S n) := WithLp.toLp 2 W
    let y : EuclideanSpace ℝ (WIdx S n) := WithLp.toLp 2 W'
    let proj := spectralProjection S n R
    -- Remove the unit Lipschitz constant before expanding either Euclidean distance.
    have h : dist (proj x) (proj y) ≤ ((1 : NNReal) : ℝ) * dist x y :=
      (spectralProjection_retraction S n R).1.dist_le_mul x y
    rw [NNReal.coe_one, one_mul, EuclideanSpace.dist_eq (proj x) (proj y),
      EuclideanSpace.dist_eq x y] at h
    simp only [Real.dist_eq, sq_abs] at h
    -- The Euclidean function coercion reads ofLp, and (toLp 2 W).ofLp is W.
    unfold w projectedWeights
    exact h
  let ℓ := L * (1 + 2 * B) ^ p
  calc
    -- Transport the norm of the difference along the output equality at each seed.
    _ = ‖outVec S' n (w W) k - outVec S' n (w W') k‖ :=
      congrArg₂ (fun u v : Vec (n (S.outputClass k)) => ‖u - v‖)
        (heq (w W)).symm (heq (w W')).symm
    _ ≤ lipD R D (max ℓ (Real.sqrt R * ℓ)) K k * Real.sqrt (∑ i, (w W i - w W' i) ^ 2) :=
      outVec_sub_norm_le S' (P.dropMoments.clipped hB0) hb hn hK (hmem W) (hmem W') k.isLt
    _ ≤ _ := mul_le_mul (clipped_lipD_le (p := p) hD hK hL hR hB k.isLt.le) hdist
      (Real.sqrt_nonneg _) (mul_nonneg hH (pow_nonneg hB0 _))

/-- Averaging the clipped test gains the inverse square root of its class width in P72 (31). -/
theorem localizedAverage_lipschitz (P : PLProgram S T L p) (hψ : Limits.PseudoLipschitz ψ Lψ pψ)
    (hR : 1 ≤ R) (c : C) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (n : C → ℕ) (N : ℕ), Balanced n R N → ∀ B : ℝ, 1 ≤ B →
      ∀ W W', |localizedAverage S n R B c ψ W - localizedAverage S n R B c ψ W'| ≤
        (H * B ^ (p * T + pψ) / Real.sqrt N) * Real.sqrt (∑ i, (W i - W' i) ^ 2) := by
  obtain ⟨V, hV, hvec⟩ := projected_clipped_vector_lipschitz S P hR
  refine ⟨|Lψ| * 3 ^ pψ * (T : ℝ) * V, by positivity, ?_⟩
  intro n N hn B hB W W'
  have hB0 : 0 ≤ B := zero_le_one.trans hB
  let A := |Lψ| * (1 + 2 * B) ^ pψ
  let d := Real.sqrt (∑ i, (W i - W' i) ^ 2)
  let rows (Z : WIdx S n → ℝ) (i : Fin (n c)) :=
    history (S.clipped B) c (execute (S.clipped B) n (projectedWeights S n R Z) T) i
  let col (j : Fin T) : Vec (n c) := WithLp.toLp 2 fun i => rows W i j - rows W' i j
  have hA : 0 ≤ A := mul_nonneg (abs_nonneg _) (pow_nonneg (by linarith) pψ)
  -- The clipped test ignores the scalar arguments of the row-average estimate.
  have hf (μ μ' u v : Fin T → ℝ) : |clipTest B ψ u - clipTest B ψ v| ≤
      A * ((∑ j, |μ j - μ' j|) + ∑ j, |u j - v j|) :=
    (clipTest_sub_le hψ hB0 u v).trans (mul_le_mul_of_nonneg_left
      (le_add_of_nonneg_left (Finset.sum_nonneg fun _ _ => abs_nonneg _)) hA)
  have havg : |localizedAverage S n R B c ψ W - localizedAverage S n R B c ψ W'| ≤
      A * ∑ j, ‖col j‖ / Real.sqrt (n c) := by
    have h := abs_rowMap_avg_sub_le (f := fun (_ : Fin T → ℝ) u => clipTest B ψ u)
      (hn.pos c) hA hf 0 0 (rows W) (rows W')
    -- Expand the two empirical averages and identify each column with its row differences.
    simpa only [localizedAverage, executedAverage, empiricalAverage, col, rows, Pi.zero_apply,
      sub_self, abs_zero, Finset.sum_const_zero, zero_add] using h
  -- Each column reads a single output class, and balance gives √N ≤ √(n c).
  have hN : 0 < Real.sqrt (N : ℝ) := Real.sqrt_pos.2 (zero_lt_one.trans_le hn.one_le)
  have hd : 0 ≤ d := Real.sqrt_nonneg _
  have hcol (j : Fin T) : ‖col j‖ / Real.sqrt (n c) ≤ V * B ^ (p * T) * d / Real.sqrt N := by
    have h : ‖col j‖ ≤ V * B ^ (p * T) * d :=
      (norm_history_execute_sub_le (S.clipped B) (projectedWeights S n R W)
        (projectedWeights S n R W') c j).trans (hvec n N hn B hB j W W')
    exact (div_le_div_of_nonneg_right h (Real.sqrt_nonneg _)).trans
      (div_le_div_of_nonneg_left (mul_nonneg (mul_nonneg hV (pow_nonneg hB0 _)) hd)
        hN (Real.sqrt_le_sqrt (hn.lower c)))
  calc
    _ ≤ A * ∑ j, ‖col j‖ / Real.sqrt (n c) := havg
    _ ≤ (|Lψ| * (3 ^ pψ * B ^ pψ)) * ∑ _j : Fin T, V * B ^ (p * T) * d / Real.sqrt N :=
      mul_le_mul (mul_le_mul_of_nonneg_left (clip_factor_pow_le hB pψ) (abs_nonneg Lψ))
        (Finset.sum_le_sum fun j _ => hcol j) (Finset.sum_nonneg fun _ _ =>
          div_nonneg (norm_nonneg _) (Real.sqrt_nonneg _)) (by positivity)
    _ = _ := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, pow_add]
      dsimp only [d]
      ring

/-- P72 (35) bounds the localized test even on seeds outside the good event. -/
theorem localizedAverage_abs_le (hψ : Limits.PseudoLipschitz ψ Lψ pψ) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ (n : C → ℕ) (c : C) (R B : ℝ), 1 ≤ B → ∀ W,
      |localizedAverage S n R B c ψ W| ≤ D * B ^ (pψ + 1) := by
  let A : ℝ := |ψ 0| + |Lψ|
  have hA : 0 ≤ A := add_nonneg (abs_nonneg _) (abs_nonneg _)
  refine ⟨A * 2 ^ (pψ + 1), by positivity, ?_⟩
  intro n c R B hB W
  have hB₀ : 0 ≤ B := zero_le_one.trans hB
  -- Clipping bounds the norm of every test row, even outside the localization event.
  have hrow (u : Fin T → ℝ) : |clipTest B ψ u| ≤ A * 2 ^ (pψ + 1) * B ^ (pψ + 1) := by
    have hnorm := Limits.norm_clip_le hB₀ u
    calc
      |clipTest B ψ u| ≤ A * (1 + ‖fun j => Limits.clip B (u j)‖) ^ (pψ + 1) :=
        hψ.growth _
      _ ≤ A * (2 * B) ^ (pψ + 1) := mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (by positivity) (by linarith only [hB, hnorm]) _) hA
      _ = _ := by rw [mul_pow, ← mul_assoc]
  -- The finite-average bound also covers a class of width zero.
  unfold localizedAverage executedAverage empiricalAverage
  exact Programs.Univ.abs_avg_le (by positivity) (fun i => hrow _)

end TensorEngine.VardimRate
