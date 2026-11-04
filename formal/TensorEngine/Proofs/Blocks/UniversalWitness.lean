/- A non-Gaussian rectangular witness with a reused transpose and nonzero limiting mean. -/
import TensorEngine.Proofs.Blocks.Universal
import TensorEngine.Proofs.Blocks.Witness
import TensorEngine.Proofs.Programs.Univ.Witnesses

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.Univ

lemma expSpec_blockPolySmooth (d : ℕ) (hd : 0 < d) : BlockPolySmooth (expSpec d hd) := by
  intro k b
  change PolySmooth (fun v : Fin (k * d) → ℝ =>
    if k = 1 then (if h : 0 < k then v (finProdFinEquiv (⟨0, h⟩, b)) else 0)
    else if k = 0 then 1 else 0)
  by_cases hk : k = 1
  · subst hk
    simpa only [ite_true, dite_eq_left Nat.one_pos] using
      (polySmooth_coord (finProdFinEquiv ((⟨0, Nat.one_pos⟩ : Fin 1), b)))
  · by_cases h0 : k = 0
    · simpa only [ite_eq_right hk, ite_eq_left h0] using (polySmooth_const (k := k * d) (1 : ℝ))
    · simpa only [ite_eq_right hk, ite_eq_right h0] using (polySmooth_const (k := k * d) (0 : ℝ))

/-- For a dense `(d*m) × m` matrix with standardised iid entries of all finite moments,
    the executed mean of `Wᵀ(W 1 / √m) / √m` tends to the nonzero aspect ratio d. -/
theorem block_univ_expansion {μ : Measure ℝ} (hμ : Std μ)
    (hmom : ∀ q : ℕ, Integrable (fun x => |x| ^ q) μ)
    (d : ℕ) (hd : 0 < d) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseIidLaw (expSpec d hd) μ m
      {W | ε ≤ |(∑ j, expTest d hd (bvars (expSpec d hd) m W 2 j)) / m - d|}) atTop (𝓝 0) := by
  simpa only [exp_blockLimit] using block_master_univ (expSpec d hd) hμ hmom
    (expSpec_blockPL d hd) (expSpec_momentFree d hd) (expSpec_blockPolySmooth d hd) 2
    (expTest d hd) (expTest_pl d hd) ε hε

/-- A growing, aspect-four Rademacher example: all hypotheses are discharged and the limit is four. -/
theorem block_univ_rademacher_witness (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun m => denseIidLaw (expSpec 4 (by decide)) rademacher m
      {W | ε ≤ |(∑ j, expTest 4 (by decide) (bvars (expSpec 4 (by decide)) m W 2 j)) / m - 4|})
      atTop (𝓝 0) :=
  block_univ_expansion std_subG_rademacher.1 std_subG_rademacher.2.integrable_abs_pow 4 (by decide) ε hε

#print axioms block_univ_expansion
#print axioms block_univ_rademacher_witness

end TensorEngine.Blocks
