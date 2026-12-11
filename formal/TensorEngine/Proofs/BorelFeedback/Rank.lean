-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.Master

open Finset Filter MeasureTheory
open scoped Topology ENNReal

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K d : ℕ} {P : Program M L} {c : Coefficients L}

/-- The executed input span of a matrix-orientation class at a prefix. -/
def finiteInputSpan (P : Program M L) {n k : ℕ} (w : Fin (2*M)) (G : Fin n → Row k) :
    Submodule ℝ (Row n) :=
  Submodule.span ℝ {x | ∃ a < k, cls P.mat P.tr a = w ∧ x = GenX.xin P.X G a}

/-- Population input rank in L², computed as the rank of its finite Gram matrix. -/
def popInputRank (P : Program M L) (k : ℕ) (w : Fin (2*M)) : ℕ :=
  Matrix.rank (Matrix.of fun a b : Fin k =>
    if cls P.mat P.tr a.val = w ∧ cls P.mat P.tr b.val = w then
      ∫ u, P.inputAt a.val u (P.pop k).θ * P.inputAt b.val u (P.pop k).θ ∂(P.pop k).law
    else 0)

/-- Unconditional prefix and terminal class ranks; these claims do not assert rank stability for all subcollections. -/
def PrefixRankStable (P : Program M L) (K : ℕ) : Prop :=
  (∀ k ≤ K, ∀ w, P.badRate k fun _ => {G | Module.finrank ℝ (finiteInputSpan P w G) ≠ popInputRank P k w}) ∧
  (∀ k ≤ K, P.badRate k fun _ => P.rankEventᶜ) ∧
  ∀ {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ n, Ω → Idx M n → ℝ), Coupled μ W →
    ∀ᵐ x ∂μ, ∀ᶠ n in atTop, ∀ k ≤ K, (P.run n k (W n x) ∈ P.rankEvent) ∧
      ∀ w, Module.finrank ℝ (finiteInputSpan P w (P.run n k (W n x))) = popInputRank P k w

/-- A uniform, assumed relation on reconstructed rows; coefficients are Borel on the whole domain by extension. -/
def UniformRelation (P : Program M L) (c : Coefficients L) {k d : ℕ}
    (y : Row k × Row L → ℝ) (Y : Row k × Row L → Row d) (b : Row L → Row d) : Prop :=
  Measurable y ∧ Measurable Y ∧ Measurable b ∧
  ∃ r > 0, ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw k N = 0 ∧
    ∀ u ∉ N, ∀ t, ‖t - (P.pop k).θ‖ ≤ r →
      let x := (P.embed ∅ c k t u 0, t)
      y x = ∑ j, b t j * Y x j

/-- Transfer of an assumed uniform relation to all finite-width rows. -/
def RelationRate (P : Program M L) {k d : ℕ} (y : Row k × Row L → ℝ)
    (Y : Row k × Row L → Row d) (b : Row L → Row d) : Prop :=
  P.badRate k fun n => {G | ∃ i : Fin n,
    let t := P.evalScalars G
    y (G i,t) ≠ ∑ j, b t j * Y (G i,t) j}

/-- The finite-width Gram matrix of a vector observable. -/
def empiricalGram (P : Program M L) {n k d : ℕ} (Y : Row k × Row L → Row d)
    (G : Fin n → Row k) : Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun a b => avg fun i => Y (G i, P.evalScalars G) a * Y (G i, P.evalScalars G) b

/-- The frozen population Gram matrix. -/
def populationGram (P : Program M L) {k d : ℕ} (Y : Row k × Row L → Row d) :
    Matrix (Fin d) (Fin d) ℝ :=
  Matrix.of fun a b => P.center fun x => Y x a * Y x b

/-- Matrix kernel as the null space of multiplication on columns. -/
def matrixKer (A : Matrix (Fin d) (Fin d) ℝ) : Submodule ℝ (Row d) :=
  LinearMap.ker (Matrix.toLin' A)

/-- Whole-domain Borel lifts of a basis of the population kernel, with local uniform exactness. -/
def KernelLifts (P : Program M L) (c : Coefficients L) {k d r : ℕ} (Y : Row k × Row L → Row d)
    (v : Fin r → Row L → Row d) : Prop :=
  let t₀ := (P.pop k).θ
  (∀ a, Measurable (v a) ∧ ContinuousAt (v a) t₀) ∧
  LinearIndependent ℝ (fun a => v a t₀) ∧
  Submodule.span ℝ (Set.range fun a => v a t₀) = matrixKer (populationGram P Y) ∧
  ∃ ρ > 0, ∃ N : Set _, MeasurableSet N ∧ P.reducedLaw k N = 0 ∧
    ∀ u ∉ N, ∀ t, ‖t - t₀‖ ≤ ρ → ∀ a,
      ∑ j, v a t j * Y (P.embed ∅ c k t u 0, t) j = 0

/-- Empirical Gram rank and its lifted kernel agree with the predicted ones. -/
def LiftedGramRate (P : Program M L) {k d r : ℕ} (Y : Row k × Row L → Row d)
    (v : Fin r → Row L → Row d) : Prop :=
  P.badRate k fun _ => {G | (empiricalGram P Y G).rank ≠ (populationGram P Y).rank ∨
    matrixKer (empiricalGram P Y G) ≠ Submodule.span ℝ (Set.range fun a => v a (P.evalScalars G))}

/-- The nullspace of a vector-valued Borel function under the population row law, without a growth assumption. -/
def borelKernel (P : Program M L) {k d : ℕ} (Y : Row k → Row d) : Submodule ℝ (Row d) :=
  Submodule.span ℝ {v | ∀ᵐ u ∂(P.pop k).law, ∑ j, v j * Y u j = 0}

lemma rank_from_feedback (h : HybridHyp P K ∅ c) (hs : ∀ k ≤ K, (StagePolicy.hybrid ∅ c).Invariant P k) :
    PrefixRankStable P K := by
  sorry

lemma relation_from_feedback (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {y : Row K × Row L → ℝ} {Y : Row K × Row L → Row d} {b : Row L → Row d}
    (hr : UniformRelation P c y Y b) : RelationRate P y Y b := by
  sorry

lemma lifted_gram_stability (h : HybridHyp P K ∅ c) (hs : (StagePolicy.hybrid ∅ c).Invariant P K)
    {Y : Row K × Row L → Row d} (hm : Measurable Y)
    (hg : ∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) {r : ℕ}
    {v : Fin r → Row L → Row d} (hv : KernelLifts P c Y v) : LiftedGramRate P Y v := by
  sorry

lemma truncated_borel_gram (h : ConstantHyp P K) (hs : (StagePolicy.hybrid ∅ (fun j _ => P.coef j)).Invariant P K)
    {Y : Row K → Row d} (hY : Measurable Y) :
    P.badRate K fun _ => {G |
      matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
      (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)} := by
  sorry

/-- Thm 2.4: the reconstruction uses prefix-projected scalars, lifts are extended Borel, and (2) only transfers
    assumed relations; arbitrary Borel Gram tests in the constant branch use a truncated population kernel. -/
theorem borel_feedback_rank_stability (h : HybridHyp P K ∅ c) :
    PrefixRankStable P K ∧
    (∀ (d : ℕ) (y : Row K × Row L → ℝ) (Y : Row K × Row L → Row d) (b : Row L → Row d),
      UniformRelation P c y Y b → RelationRate P y Y b) ∧
    (∀ (d r : ℕ) (Y : Row K × Row L → Row d), Measurable Y →
      (∀ j, (StagePolicy.hybrid ∅ c).Test P (fun x => Y x j)) → ∀ v : Fin r → Row L → Row d,
      KernelLifts P c Y v → LiftedGramRate P Y v) ∧
    (ConstantHyp P K → ∀ (d : ℕ) (Y : Row K → Row d), Measurable Y →
      P.badRate K fun _ => {G |
        matrixKer (empiricalGram P (fun x => Y x.1) G) ≠ borelKernel P Y ∨
        (empiricalGram P (fun x => Y x.1) G).rank ≠ d - Module.finrank ℝ (borelKernel P Y)}) := by
  have hs := feedback_prefix_induction (.hybrid ∅ c) h
  exact ⟨rank_from_feedback h hs, fun _ _ _ _ => relation_from_feedback h (hs K le_rfl),
    fun _ _ _ hm hg _ => lifted_gram_stability h (hs K le_rfl) hm hg,
    fun hc _ _ hm => truncated_borel_gram hc
      (feedback_prefix_induction (.hybrid ∅ (fun j _ => P.coef j)) (constant_hyp_to_hyp hc) K le_rfl) hm⟩

end TensorEngine.BorelFeedback
