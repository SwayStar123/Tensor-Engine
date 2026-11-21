import TensorEngine.Proofs.ProgramsModes.ClassRows
import TensorEngine.Proofs.ProgramsAS.DistMoment

open MeasureTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal Rate

variable {C : Type} [DecidableEq C] {S : Spec C} {T : ℕ}

/-- The original execution stays inside the clipping interval at every scalar and vector read. -/
def boundedReads (S : Spec C) (T : ℕ) (N : C → ℕ) (U : ℝ) : Set (WIdx S N → ℝ) :=
  {W | ∀ k : Fin T, |outMoment S N W k| ≤ U ∧ ∀ i, |outVec S N W k i| ≤ U}

/-- Exact agreement with the doubly clipped evaluator on its unclipped trajectory. -/
theorem classRows_clipped {N : C → ℕ} {U : ℝ} (hU : 0 ≤ U) {W : WIdx S N → ℝ}
    (hW : W ∈ boundedReads S T N U) (c : C) :
    classRows (S.clipped U) T c N W = classRows S T c N W := by
  sorry

variable {L : ℝ} {p : ℕ} (P : FeedbackPLProgram S T L p)

include P in
/-- P71 Lemma 6 for the scalar reads, keeping the inverse square root of the class size. -/
theorem clipped_moment_sensitivity (R J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
      ∀ W ∈ operatorEvent S N J, ∀ W' ∈ operatorEvent S N J, ∀ b : Fin T,
        |outMoment (S.clipped U) N W b - outMoment (S.clipped U) N W' b| ≤
          H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  sorry

include P in
/-- A PL class average costs one inverse square root of width on the bounded-read set. -/
theorem classAverage_local_lipschitz (c : C) (R J : ℝ) (hJ : 0 ≤ J) :
    RowModel.ForPL (d := T + T) fun f =>
      ∃ H : ℝ, ∃ e : ℕ, ∀ (N : C → ℕ) (ν U : ℝ), Balanced N R ν → 1 ≤ U →
        let G := operatorEvent S N J ∩ boundedReads S T N U
        let avg := fun (W : WIdx S N → ℝ) => (∑ i, f (classRows S T c N W i)) / N c
        ∀ W ∈ G, ∀ W' ∈ G, |avg W - avg W'| ≤
          H * (1 + U) ^ e / Real.sqrt ν * Real.sqrt (∑ x, (W x - W' x) ^ 2) := by
  sorry

variable [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ} (hρ : ∀ a, 0 < ρ a)
  (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a)))

include P hρ hn in
/-- P71 (1.1)–(1.2) and (3.1) localize all reads at any positive polynomial cutoff. -/
theorem classReads_localization :
    ∃ (a R J : ℝ), 0 < a ∧ 0 ≤ J ∧ (∀ᶠ m in atTop, Balanced (n m) R (a * m)) ∧
      ∀ δ : ℝ, 0 < δ → InvSqRate (fun m => law S (n m)
        (operatorEvent S (n m) J ∩ boundedReads S T (n m) ((m : ℝ) ^ δ))ᶜ) := by
  sorry

/-- P68 (24), (27) on rectangular Gaussian seeds, allowing an inverse-square exceptional set. -/
theorem invSq_of_local_lipschitz {X : ∀ m, (WIdx S (n m) → ℝ) → ℝ} {ℓ : ℝ}
    (hc : CvP (fun m => law S (n m)) X ℓ) (G : ∀ m, Set (WIdx S (n m) → ℝ))
    (hG : InvSqRate (fun m => law S (n m) (G m)ᶜ))
    (hX : ∀ᶠ m in atTop, ∀ W ∈ G m, ∀ W' ∈ G m,
      |X m W - X m W'| ≤ (m : ℝ) ^ (-(1 / 4 : ℝ)) * Real.sqrt (∑ x, (W x - W' x) ^ 2)) :
    CvI InvSqRate (fun m => law S (n m)) X ℓ := by
  sorry

include P hρ hn in
/-- Along a positive real-ratio path, a small polynomial cutoff gives P68's summable deviations. -/
theorem classAverage_complete (c : C) : (classRowModel S T c ρ n).CompleteAverages := by
  sorry

include P hρ hn in
/-- PL VarDim modes at real ratios (P71 Theorem 1 and P68 (27), TP3 [A:366-379], [X:148-161]). -/
theorem vardim_modes (c : C) : (classRowModel S T c ρ n).Modes :=
  (classRowModel S T c ρ n).modes_of_estimates ((widths_of_ratio hρ hn).1 c)
    (classRows_symmetric c P) (classAverage_powerMeans c P hρ hn) (classAverage_complete P hρ hn c)

/-- The original VarDim history when the vector instructions ignore the scalar registers. -/
def historyRowModel (S : Spec C) (T : ℕ) (c : C) (ρ : C → ℝ) (n : ℕ → C → ℕ) :
    RowModel (fun m => WIdx S (n m) → ℝ) (EuclideanSpace ℝ (Fin T)) (fun m => n m c) T where
  law m := law S (n m)
  row m W i := history S c (execute S (n m) W T) i
  noise := ProbabilityTheory.multivariateGaussian 0 ((S.stage ρ T).hatCov T)
  limitRow := S.realRow ρ T c
  law_prob _ := inferInstance
  noise_prob := inferInstance

/-- Permutations act on the original moment-free history even with arbitrary unused moment maps. -/
theorem historyRows_symmetric (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).SymmetricRows := by
  sorry

include hρ hn in
/-- Project away the zero moments in the equivalent feedback program (P71 Theorem 1). -/
theorem historyAverage_complete (Q : PLProgram S T L p) (c : C) :
    (historyRowModel S T c ρ n).CompleteAverages := by
  sorry

include hρ hn in
/-- Moment-free VarDim modes (P71 Theorem 1, TP3 [A:356-364], [X:11-32], [X:103-116], [X:148-149]). -/
theorem vardim_momentFree_modes (Q : PLProgram S T L p) (c : C) : (historyRowModel S T c ρ n).Modes :=
  (historyRowModel S T c ρ n).modes_of_estimates ((widths_of_ratio hρ hn).1 c)
    (historyRows_symmetric Q c)
    (fun f _ _ hf r hr => (netsor_master_vardim_real_pl S Q c f hf ρ hρ n hn).2.2 r hr)
    (historyAverage_complete hρ hn Q c)

#print axioms vardim_modes
#print axioms vardim_momentFree_modes

end TensorEngine.ProgramsModes
