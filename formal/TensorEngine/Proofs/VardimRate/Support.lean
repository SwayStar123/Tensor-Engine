import TensorEngine.Proofs.Programs.Degenerate.RankAny
import TensorEngine.Proofs.Programs.Degenerate.Special
import TensorEngine.Proofs.Programs.Measurable.PopGS
import TensorEngine.Proofs.VardimRate.Resampling
import TensorEngine.Proofs.VardimReal.L2Tendsto
import TensorEngine.Proofs.VardimReal.Propagate
import TensorEngine.Proofs.VardimReal.RealRowLip

open MeasureTheory

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C] [DecidableEq C] (S : Spec C) {T : ℕ} {L : ℝ} {p : ℕ}

/-- Deterministic weights for realizing the given history in the ordinary rowwise square program. -/
def liftWeights (n : C → ℕ) (W : WIdx S n → ℝ) (a : Idx S.M (outerWidth n)) : ℝ :=
  if hi : a.2.1.val < n (S.target a.1) then
    if hj : a.2.2.val < n (S.source a.1) then
      Real.sqrt (outerWidth n) * factor S n a.1 * W ⟨a.1, ⟨a.2.1.val, hi⟩, ⟨a.2.2.val, hj⟩⟩
    else 0
  else 0

private theorem linear_liftWeights (n : C → ℕ) (W : WIdx S n → ℝ) (w : Fin S.M)
    (x : ℕ → ℝ) (i : Fin (outerWidth n)) :
    Ops.linear (1 / Real.sqrt (outerWidth n)) (blk (liftWeights S n W) w) (fun j => x j) i =
      eg (Ops.linear (factor S n w) (matrix S W w) (fun j => x j)) i := by
  have hle : n (S.source w) ≤ outerWidth n := Finset.le_sup (Finset.mem_univ _)
  by_cases hi : i.val < n (S.target w)
  · simp only [eg, hi, dite_true, Ops.linear_apply, Finset.sum_mul]
    -- Embed the source indices into the square sum. Every other column has zero weight.
    symm
    refine Fintype.sum_of_injective (Fin.castLE hle) (Fin.castLE_injective hle) _ _ ?_ ?_
    · intro j hj
      have hout : ¬ j.val < n (S.source w) := fun h => hj ⟨⟨j, h⟩, Fin.ext rfl⟩
      simp [blk, liftWeights, hi, hout]
    · intro j
      -- On each retained entry the square normalization cancels the lift multiplier.
      have hq : Real.sqrt (outerWidth n) ≠ 0 := Real.sqrt_ne_zero'.2 (Nat.cast_pos.2 (Fin.pos i))
      simp only [blk, liftWeights, matrix, hi, Fin.val_castLE, j.isLt, dite_true, Fin.eta]
      field_simp [hq] <;> ring
  · simp [eg, hi, blk, liftWeights, Ops.linear_apply]

/-- Zero extension realizes a rectangular execution at square width even off its output rows. -/
theorem lift_execution (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (i : Fin (outerWidth n)) (t : Fin k) :
    gvarsR S.mat (fun _ => 1) (rowGate S T) (outerWidth n) k (liftWeights S n W) i t =
      execute S n W k t i := by
  revert hk i t
  induction k with
  | zero =>
    intro _ _ t
    exact Fin.elim0 t
  | succ k ih =>
    intro hk i t
    have hkt : k < T := hk
    refine Fin.lastCases ?_ (fun s => ?_) t
    · simp only [gvarsR, execute, Fin.snoc_last]
      -- The gate masks the old square row by input class and ignores every moment.
      have hgate (j : Fin (outerWidth n)) :
          rowGate S T k (gvarsR S.mat (fun _ => 1) (rowGate S T) (outerWidth n) k
            (liftWeights S n W) j) = input S n (execute S n W k) j := by
        rw [rowGate, if_pos hkt]
        unfold Spec.rowInput input
        rw [P.momentFree k hkt (fun b => moments S n (execute S n W k) b) 0]
        apply congrArg (fun u : Fin k → ℝ => S.σ k * S.φ k 0 u)
        funext s
        simp only [s.isLt, dite_true, Fin.eta, history, ih hkt.le j]
      simp only [hgate, next, hf k hkt, Bool.false_eq_true, if_false]
      exact linear_liftWeights S n W (S.mat k) (input S n (execute S n W k)) i
    · simpa only [gvarsR, execute, Fin.snoc_castSucc] using ih hkt.le i s

/-- P72 Lemma 7, the class histories of every execution lie in the reference Gaussian support. -/
theorem executed_row_mem_range (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k ≤ T)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (W : WIdx S n → ℝ) (c : C) (i : Fin (n c)) :
    ∃ ξ : Fin k → ℝ, history S c (execute S n W k) i =
      fun t : Fin k => if S.outputClass t = c then mv (refFactor S T k) ξ t else 0 := by
  let φ := rowGate S T
  let σ : ℕ → ℝ := fun _ => 1
  have hPL (a : ℕ) : ∃ (K : ℝ) (d : ℕ), Limits.PseudoLipschitz (φ a) K d := by
    by_cases ha : a < T
    · refine ⟨L, p, fun u v => ?_⟩
      simpa only [φ, rowGate, if_pos ha] using S.rowInput_pseudoLipschitz P ha a u v
    · exact ⟨0, 0, fun u v => by simp [φ, rowGate, ha]⟩
  -- Apply square row support at the embedded row, with no moment reads and no transposes.
  obtain ⟨ξ, hξ⟩ := GenX.rows_mem_range S.mat (fun _ => false) σ (jointPL_phiMF φ hPL) jointPL_psi0
    (GenX.degMomentFree_of_momentFree S.mat _ σ (phiMF φ) psi0 (momentFree_phiMF φ) k)
    (outerWidth n) (liftWeights S n W) (rowIndex n c i)
  rw [← zG_eq_genX S.mat (fun _ => false) σ φ k, ← gvarsT_eq_genX S.mat (fun _ => false) σ φ _ k,
    zG_false_free S.mat σ φ hPL k le_rfl ξ, gvarsT_false S.mat σ φ _ k] at hξ
  -- Project the same innovation witness onto the output coordinates of class c.
  refine ⟨ξ, ?_⟩
  funext t
  by_cases ht : S.outputClass t = c
  · simp only [history, if_pos ht]
    exact (lift_execution S P hf hk n hn W (rowIndex n c i) t).symm.trans (congrFun hξ t).symm
  · simp only [history, if_neg ht]

/-- The retained reference inputs span a zero-pivot query at every innovation row. -/
private theorem reference_input_relation (P : PLProgram S T L p) {k : ℕ}
    (hz : cholRec S.mat (refGram S T k) k k = 0) :
    ∃ b : Fin k → ℝ,
      (∀ t : Fin k, S.mat t ≠ S.mat k ∨ cholRec S.mat (refGram S T k) t t = 0 → b t = 0) ∧
      ∀ ξ : Fin k → ℝ, inp (fun _ => 1) (rowGate S T) k k (mv (refFactor S T k) ξ) =
        ∑ t : Fin k, b t * inp (fun _ => 1) (rowGate S T) k t (mv (refFactor S T k) ξ) := by
  classical
  let f (a : ℕ) (ξ : Fin k → ℝ) := inp (fun _ => 1) (rowGate S T) k a (mv (refFactor S T k) ξ)
  have hgate (a : ℕ) : ∃ (L' : ℝ) (p' : ℕ), Limits.PseudoLipschitz (rowGate S T a) L' p' := by
    by_cases ha : a < T
    · refine ⟨L, p, fun u v => ?_⟩
      simpa only [rowGate, if_pos ha] using S.rowInput_pseudoLipschitz P ha a u v
    · exact ⟨0, 0, fun u v => by simp [rowGate, ha]⟩
  have hf (a : ℕ) : Continuous (f a) ∧ MemLp (f a) 2 (stdPi k) := by
    obtain ⟨_, _, h⟩ := pseudoLipschitz_inp (σ := fun _ => 1) hgate k a
    have hpl := Programs.PseudoLipschitz.comp_mv h (refFactor S T k)
    exact ⟨hpl.continuous, memLp_two_of_pl hpl⟩
  -- The reference Gram entries are the inner products of these inputs in Gaussian L².
  let X (a : ℕ) : Lp ℝ 2 (stdPi k) := (hf a).2.toLp (f a)
  have hΓ : gramB (innerₗ (Lp ℝ 2 (stdPi k))) X = refGram S T k := by
    funext a d
    exact inner_toLp (hf a).2 (hf d).2
  have hmem := Programs.Measurable.mem_span_retSet_of_pivot_zero (c := S.mat) (X := X) k (by rwa [hΓ])
  rw [hΓ] at hmem
  -- Index the retained span by Fin k, inserting zero at every discarded column.
  let keep (a : ℕ) : Prop := S.mat a = S.mat k ∧ cholRec S.mat (refGram S T k) a a ≠ 0
  let Y (t : Fin k) : Lp ℝ 2 (stdPi k) := if keep t then X t else 0
  have hspan : X k ∈ Submodule.span ℝ (Set.range Y) := by
    refine Submodule.span_mono ?_ hmem
    rintro _ ⟨j, ⟨hj, hm, hp⟩, rfl⟩
    exact ⟨⟨j, hj⟩, if_pos (show keep j from ⟨hm, hp⟩)⟩
  obtain ⟨v, hv⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hspan
  let b (t : Fin k) : ℝ := if keep t then v t else 0
  refine ⟨b, ?_, ?_⟩
  · intro t ht
    apply if_neg
    rintro ⟨hm, hp⟩
    exact ht.elim (fun hn => hn hm) hp
  · have hsum : ∑ t : Fin k, b t • X t = X k := by
      calc
        _ = ∑ t : Fin k, v t • Y t := Finset.sum_congr rfl fun t _ => by
          by_cases ht : keep t
          · simp only [b, Y, if_pos ht]
          · simp only [b, Y, if_neg ht, zero_smul, smul_zero]
        _ = X k := hv
    have hrepr : ⇑(X k) =ᵐ[stdPi k] fun ξ => ∑ t : Fin k, b t * f t ξ := by
      rw [← hsum]
      exact coeFn_sum_smul_toLp Finset.univ b (Y := fun t : Fin k => f t) (fun t => (hf t).2)
    -- Continuity and full Gaussian support upgrade the L² identity to a pointwise one.
    haveI := isOpenPosMeasure_stdPi k
    have hcont : Continuous (fun ξ => ∑ t : Fin k, b t * f t ξ) :=
      continuous_finsetSum Finset.univ fun t _ => continuous_const.mul (hf t).1
    have heq := (Continuous.ae_eq_iff_eq (stdPi k) (hf k).1 hcont).1 ((hf k).2.coeFn_toLp.symm.trans hrepr)
    exact congrFun heq

/-- P72 Lemma 7, (23)–(24), with the same deterministic coefficients at every width. -/
theorem forward_zero_pivot_identity (P : PLProgram S T L p) (hf : S.Forward T) {k : ℕ} (hk : k < T)
    (hz : cholRec S.mat (refGram S T k) k k = 0) :
    ∃ b : Fin k → ℝ,
      (∀ t : Fin k, S.mat t ≠ S.mat k ∨ cholRec S.mat (refGram S T k) t t = 0 → b t = 0) ∧
      ∀ (n : C → ℕ), (∀ c, 0 < n c) → ∀ W : WIdx S n → ℝ,
        (∀ i : Fin (n (S.inputClass k)), input S n (execute S n W k) i =
          ∑ t : Fin k, b t * input S n (execute S n W t) i) ∧
        (∀ i : Fin (n (S.outputClass k)), next S n W (execute S n W k) i =
          ∑ t : Fin k, b t * next S n W (execute S n W t) i) := by
  classical
  obtain ⟨b, hb, href⟩ := reference_input_relation S P hz
  refine ⟨b, hb, ?_⟩
  intro n hn W
  have hin (i : Fin (n (S.inputClass k))) : input S n (execute S n W k) i =
      ∑ t : Fin k, b t * input S n (execute S n W t) i := by
    obtain ⟨ξ, hξ⟩ := executed_row_mem_range S P hf hk.le n hn W (S.inputClass k) i
    -- Each use of this matrix reads its own prefix of the same source-class history.
    have hread (a : ℕ) (ha : a ≤ k) (hm : S.mat a = S.mat k) :
        input S n (execute S n W a) i = inp (fun _ => 1) (rowGate S T) k a (mv (refFactor S T k) ξ) := by
      have haT : a < T := ha.trans_lt hk
      have hc : S.inputClass a = S.inputClass k := by
        simp only [Spec.inputClass, hf a haT, hf k hk, Bool.false_eq_true, ite_false, hm]
      rw [input, P.momentFree a haT _ 0 _, inp, dif_pos ha, one_mul, rowGate, if_pos haT, Spec.rowInput]
      apply congrArg (fun u => S.σ a * S.φ a 0 u)
      funext j
      simpa only [history, execute_at, hc, dif_pos j.isLt] using congrFun hξ (Fin.castLE ha j)
    rw [hread k le_rfl rfl, href ξ]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases hm : S.mat t = S.mat k
    · rw [hread t t.isLt.le hm]
    · simp only [hb t (Or.inl hm), zero_mul]
  refine ⟨hin, ?_⟩
  intro i
  let r : Fin (n (S.target (S.mat k))) := ⟨i.val, by
    simpa only [Spec.outputClass, hf k hk, Bool.false_eq_true, ite_false] using i.isLt⟩
  let row := matrix S W (S.mat k) r
  let x (a : ℕ) (j : Fin (n (S.source (S.mat k)))) := input S n (execute S n W a) j
  have hx : x k = ∑ t : Fin k, b t • x t := by
    funext j
    have hj : j.val < n (S.inputClass k) := by
      simpa only [Spec.inputClass, hf k hk, Bool.false_eq_true, ite_false] using j.isLt
    simpa only [x, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] using hin ⟨j.val, hj⟩
  -- The same normalized matrix row acts on every input with a retained coefficient.
  have hnext (a : ℕ) (ha : a ≤ k) (hm : S.mat a = S.mat k) :
      next S n W (execute S n W a) i = dotProduct row (x a) * factor S n (S.mat k) := by
    simp only [next, hf a (ha.trans_lt hk), Bool.false_eq_true, ite_false, hm]
    exact (eg_of_lt _ r).trans (Ops.linear_apply _ _ _ r)
  rw [hnext k le_rfl rfl, hx, dotProduct_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun t _ => ?_
  rw [dotProduct_smul, smul_eq_mul, mul_assoc]
  by_cases hm : S.mat t = S.mat k
  · rw [hnext t t.isLt.le hm]
  · simp only [hb t (Or.inl hm), zero_mul]

/-- The resampler inherits exact zero pivots even when a positive reference pivot collapses. -/
theorem ae_sample_zero_pivot (P : PLProgram S T L p) (hf : S.Forward T)
    {u k : ℕ} (hu : u < k) (hk : k ≤ T) (hz : cholRec S.mat (refGram S T k) u u = 0)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    ∀ᵐ E ∂Limits.weightLaw (outerWidth n) T, cholRec S.mat (sampleGram S n T k E) u u = 0 := by
  sorry

end TensorEngine.VardimReal.Forward
