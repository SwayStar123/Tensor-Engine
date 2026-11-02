/- Universality for typed common-dimension-class programs on fixed rational dimension rays. -/
import TensorEngine.Proofs.Blocks.CDCRegularity
import TensorEngine.Proofs.Blocks.Universal

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Blocks.CDC

open Programs Programs.GenX Programs.Univ

variable {C : Type} [DecidableEq C] {D : ℕ} {S : Spec C D}

/-- The selected coordinate's same-class history is a fixed linear map. -/
def historyLinear (S : Spec C D) (k : ℕ) (c : C) (b : Fin D) :
    (Fin (k * D) → ℝ) →L[ℝ] (Fin k → ℝ) :=
  ContinuousLinearMap.pi fun t => if S.outputClass t = c then
    ContinuousLinearMap.proj (finProdFinEquiv (t, b)) else 0

lemma historyLinear_apply (k : ℕ) (c : C) (b : Fin D) (v : Fin (k * D) → ℝ) :
    historyLinear S k c b v = S.history c (fun t a => v (finProdFinEquiv (t, a))) b := by
  funext t
  simp only [historyLinear, ContinuousLinearMap.pi_apply, Spec.history]
  split_ifs <;> rfl

/-- Scalar smoothness with polynomial derivative bounds suffices for the rectangular embedding. -/
theorem blockPolySmooth_of_scalar (hPS : ∀ k, PolySmooth (fun u => S.φ k 0 u)) : BlockPolySmooth S.blocks := by
  intro k b
  change PolySmooth (fun v : Fin (k * D) → ℝ => S.φ k 0 (S.history (S.inputClass k)
    (fun t a => v (finProdFinEquiv (t, a))) b))
  simpa only [historyLinear_apply] using polySmooth_comp_linear (hPS k) (historyLinear S k (S.inputClass k) b)

/-- Iid class-(a) universality for actual CDC coordinate averages, every pseudo-Lipschitz degree.
    The limit remains the Gaussian embedded class marginal; ZVarDim identification is separate. -/
theorem classRows_master_univ {μ : Measure ℝ} (hμ : Std μ)
    (hmom : ∀ q : ℕ, Integrable (fun x => |x| ^ q) μ)
    (hφ : JointPL S.φ) (hψ : JointPL S.ψ) (hMF : MomentFree S.φ)
    (hPS : ∀ k, PolySmooth (fun u => S.φ k 0 u))
    (K : ℕ) (c : C) (f : (Fin K → ℝ) → ℝ) (hf : PLx f) :
    CvP (fun m => (denseIidLaw S.blocks μ m).map (classRows S m K c))
      (fun m x => (∑ q : Fin (m * S.size c), f (x q)) / (m * S.size c : ℕ)) (classLimit S K c f) := by
  let hPL := blockPL_of_jointPL hφ hψ
  intro ε hε
  have hm := block_master_univ S.blocks hμ hmom hPL (momentFree_blocks hMF) (blockPolySmooth_of_scalar hPS)
    K (classTest S c f) (classTest_pl c hf) ε hε
  refine hm.congr fun m => ?_
  symm
  have hfm : Measurable f := by obtain ⟨L, p, h⟩ := hf; exact h.continuous.measurable
  have havg : Measurable (fun x : Fin (m * S.size c) → (Fin K → ℝ) =>
      (∑ q, f (x q)) / (m * S.size c : ℕ)) :=
    (Finset.measurable_sum _ fun q _ => hfm.comp (measurable_pi_apply q)).div_const _
  dsimp only
  have hs : MeasurableSet {x : Fin (m * S.size c) → (Fin K → ℝ) |
      ε ≤ |(∑ q, f (x q)) / (m * S.size c : ℕ) - classLimit S K c f|} :=
    measurableSet_le measurable_const ((havg.sub_const (classLimit S K c f)).abs)
  rw [Measure.map_apply (measurable_classRows hPL m K c) hs]
  congr 1
  ext W
  simp only [Set.mem_preimage, Set.mem_ofPred_eq, classRows, class_average_eq, classLimit]

lemma expansion_polySmooth (d : ℕ) (hd : 0 < d) (k : ℕ) :
    PolySmooth (fun u => (expansion d hd).φ k 0 u) := by
  by_cases h1 : k = 1
  · subst k
    simpa only [expansion, ite_true, dite_eq_left Nat.zero_lt_one] using polySmooth_coord (⟨0, Nat.zero_lt_one⟩ : Fin 1)
  · by_cases h0 : k = 0
    · simpa only [expansion, ite_eq_right h1, ite_eq_left h0] using polySmooth_const (k := k) 1
    · simpa only [expansion, ite_eq_right h1, ite_eq_right h0] using polySmooth_const (k := k) 0

/-- A nonzero iid witness: forward then transposed use of a d*m by m expansion matrix has mean limit d. -/
theorem expansion_master_univ {μ : Measure ℝ} (hμ : Std μ)
    (hmom : ∀ q : ℕ, Integrable (fun x => |x| ^ q) μ) (d : ℕ) (hd : 0 < d) :
    CvP (fun m => (denseIidLaw (expansion d hd).blocks μ m).map (classRows (expansion d hd) m 2 false))
      (fun m x => (∑ q : Fin (m * (expansion d hd).size false), x q 1) /
        (m * (expansion d hd).size false : ℕ)) (d : ℝ) := by
  have h := classRows_master_univ hμ hmom (expansion_jointPL d hd).1 (expansion_jointPL d hd).2
    (expansion_momentFree d hd) (expansion_polySmooth d hd) 2 false (fun u => u 1) (PLx.coord 1)
  rw [expansion_classLimit] at h
  exact h

#print axioms blockPolySmooth_of_scalar
#print axioms classRows_master_univ
#print axioms expansion_master_univ

end TensorEngine.Blocks.CDC
