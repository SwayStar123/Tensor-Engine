import TensorEngine.Proofs.VardimRate.BorelWitness
import TensorEngine.Proofs.VardimRate.Shared

open Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs.Measurable VardimRate

/-- Astra's clipped absolute value gate. -/
def clippedGate (x : ℝ) : ℝ := min |x| 1

/-- Sol's strictly increasing gate. -/
def tanhGate (x : ℝ) : ℝ := 1 + Real.tanh x / 2

/-- Two fresh forward matrices, with the first output in the hidden class. -/
def sharedSpec (f : ℝ → ℝ) : Spec Bool :=
  { stepSpec with φ := fun k _ u => if h : 0 < k then f (u ⟨0, h⟩) else 1 }

/-- Hidden width first, tested width second. -/
def pairProfile (n m : ℕ) (b : Bool) : ℕ := if b then n else m

/-- Standard deviation of the fresh column given the hidden rows. -/
def sharedScale (f : ℝ → ℝ) (n : ℕ) (E : ℕ → Fin 2 → ℝ) : ℝ :=
  Real.sqrt ((∑ j : Fin n, f (E j 0) ^ 2) / n)

/-- Population variance of the fresh column. -/
def sharedVariance (f : ℝ → ℝ) : NNReal :=
  (∫ x, f x ^ 2 ∂gaussianReal 0 1).toNNReal

/-- Borel test of only the final coordinate. -/
def indicatorTest (A : Set ℝ) (u : Fin 2 → ℝ) : ℝ :=
  A.indicator (fun _ => 1) (u 1)

/-- Marking probability at block m (the first two blocks are omitted). -/
def markProb (m : ℕ) : ℝ := 1 / (100 * (m : ℝ) ^ 2)

/-- Number of candidate profiles at tested width m. -/
def blockSize (m : ℕ) : ℕ := ⌈(m : ℝ)^2 / markProb m ^ m⌉₊

/-- Evaluation points of the candidate profiles in block m. -/
def blockPoints (f : ℝ → ℝ) (m : ℕ) (E : ℕ → Fin 2 → ℝ)
    (a : Fin (blockSize m) × Fin m) : ℝ :=
  sharedScale f (blockSize m + a.1.val) E * E a.2 1

/-- Each example is a genuine two-MatMul forward program with bounded Lipschitz gates. -/
lemma shared_instance (f : ℝ → ℝ) (hf : f = clippedGate ∨ f = tanhGate) :
    Forward.MeasProgram (sharedSpec f) 2 ∧ (sharedSpec f).Forward 2 ∧
    LipschitzWith 1 f ∧ (∀ x, |f x| ≤ 2) ∧ 0 < sharedVariance f := by
  sorry

/-- Specialize the fresh-matrix resampling recursion on the actual active windows. -/
lemma shared_fresh_rows (f : ℝ → ℝ) (n m : ℕ) (hn : 0 < n) (hm : 0 < m)
    (E : ℕ → Fin 2 → ℝ) (i : Fin m) :
    Forward.sharedHistory (sharedSpec f) (pairProfile n m) E 1 i = sharedScale f n E * E i 1 := by
  sorry

/-- The pair of independent stage coordinates has the scalar Gaussian variance limit. -/
lemma shared_indicator_center (f : ℝ → ℝ) (hf : Measurable f) (hb : ∀ x, |f x| ≤ 2)
    (A : Set ℝ) (hA : MeasurableSet A) :
    (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A) =
      (gaussianReal 0 (sharedVariance f)).real A := by
  sorry

/-- Tanh has atomless squared gate values, hence no collisions even within one row. -/
lemma tanh_block_distinct (m : ℕ) (hm : 2 ≤ m) :
    ∀ᵐ E ∂Forward.sharedLaw 2, Function.Injective (blockPoints tanhGate m E) := by
  sorry

/-- Clipping allows an atom at one; exclude the all-saturated common prefix. -/
lemma clipped_block_distinct (m : ℕ) (hm : 2 ≤ m) :
    Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints clippedGate m E)} ≤
      gaussianReal 0 1 {x | 1 ≤ |x|} ^ blockSize m := by
  sorry

/-- Finite distinct evaluation lists admit a deterministic dyadic mesh with small extra collision probability. -/
lemma dyadic_separation (f : ℝ → ℝ) (hf : Measurable f) (m : ℕ) :
    ∃ d : ℕ, Forward.sharedLaw 2
      {E | ¬ Function.Injective (fun a => ⌊(2 : ℝ)^d * blockPoints f m E a⌋)} ≤
      Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} +
        ENNReal.ofReal ((1 / 2 : ℝ)^m) := by
  sorry

/-- A mark field is indexed by block level and integer half-open cell. -/
def markLaw : Measure (ℕ × ℤ → Bool) :=
  Measure.infinitePi fun a => ENNReal.ofReal (markProb a.1) • Measure.dirac true +
    ENNReal.ofReal (1 - markProb a.1) • Measure.dirac false

/-- The test set is the union of the marked dyadic cells from levels m ≥ 2. -/
def markedSet (d : ℕ → ℕ) (B : ℕ × ℤ → Bool) : Set ℝ :=
  {x | ∃ m ≥ 2, B (m, ⌊(2 : ℝ)^d m * x⌋) = true}

/-- On distinct cells the candidate successes are independent, each of probability p_m^m. -/
lemma block_mark_miss (f : ℝ → ℝ) (d : ℕ → ℕ) (m : ℕ) (hm : 2 ≤ m)
    (E : ℕ → Fin 2 → ℝ)
    (hd : Function.Injective (fun a => ⌊(2 : ℝ)^d m * blockPoints f m E a⌋)) :
    markLaw {B | ¬ ∃ a : Fin (blockSize m), ∀ i : Fin m,
      B (m, ⌊(2 : ℝ)^d m * blockPoints f m E (a, i)⌋) = true} ≤
      ENNReal.ofReal (Real.exp (-(m : ℝ)^2)) := by
  sorry

/-- Tonelli bounds expected population mass by the sum of the marking probabilities. -/
lemma marked_mass (d : ℕ → ℕ) (μ : Measure ℝ) [IsProbabilityMeasure μ] :
    (∫⁻ B, μ (markedSet d B) ∂markLaw) ≤ ∑' m, ENNReal.ofReal (markProb (m + 2)) := by
  sorry

/-- Borel–Cantelli on the joint space, then Fubini and Markov, fix one deterministic marking. -/
lemma extract_marking (f : ℝ → ℝ) (hf : Measurable f) (q : ℝ≥0∞) (hq : q < 1)
    (hsep : ∀ m ≥ 2, Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} ≤ q ^ blockSize m) :
    ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2, ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
        ∀ i : Fin m, blockPoints f m E (a, i) ∈ A := by
  sorry

/-- Convert perfect candidate blocks to failures within the actual shared program. -/
lemma perfect_blocks_deviate (f : ℝ → ℝ) (hf : Measurable f) (hb : ∀ x, |f x| ≤ 2)
    (A : Set ℝ) (hA : MeasurableSet A) (hmass : gaussianReal 0 (sharedVariance f) A ≤ 1 / 4)
    (E : ℕ → Fin 2 → ℝ) (hs : ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      ∀ i : Fin m, blockPoints f m E (a, i) ∈ A) :
    ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      3 / 4 ≤ |empiricalAverage (sharedSpec f) (pairProfile (blockSize m + a.val) m)
        (Forward.sharedHistory (sharedSpec f) (pairProfile (blockSize m + a.val) m) E) false (indicatorTest A) -
        (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A)| := by
  sorry

/-- Block failures force failure of the whole-lattice convergence filter (not a balanced-box claim). -/
lemma block_failures_not_tendsto (f : ℝ → ℝ) (A : Set ℝ) (E : ℕ → Fin 2 → ℝ)
    (h : ∀ᶠ m in atTop, ∃ a : Fin (blockSize m),
      3 / 4 ≤ |empiricalAverage (sharedSpec f) (pairProfile (blockSize m + a.val) m)
        (Forward.sharedHistory (sharedSpec f) (pairProfile (blockSize m + a.val) m) E) false (indicatorTest A) -
        (sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A)|) :
    ¬ Tendsto (fun n => empiricalAverage (sharedSpec f) n (Forward.sharedHistory (sharedSpec f) n E)
      false (indicatorTest A)) (profileAtTop Bool)
      (𝓝 ((sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A))) := by
  sorry

/-- The all-saturated Gaussian probability is strictly less than one. -/
lemma clipped_saturation_lt_one : gaussianReal 0 1 {x | 1 ≤ |x|} < 1 := by
  sorry

/-- Candidate blocks have min width m and log max width of order m log m. -/
lemma block_aspect :
    ∃ c > (0 : ℝ), ∃ C > (0 : ℝ), ∀ᶠ m in atTop, ∀ a : Fin (blockSize m),
      minDim (pairProfile (blockSize m + a.val) m) = m ∧
      c * m * Real.log m ≤ Real.log (blockSize m + a.val) ∧
      Real.log (blockSize m + a.val) ≤ C * m * Real.log m := by
  sorry

/-- P453 G6, both constructions, with failure on the entire unbalanced profile lattice. -/
theorem vardim_borel_g6 (f : ℝ → ℝ) (hf : f = clippedGate ∨ f = tanhGate) :
    ∃ A : Set ℝ, MeasurableSet A ∧ gaussianReal 0 (sharedVariance f) A ≤ 1 / 4 ∧
      ∀ᵐ E ∂Forward.sharedLaw 2,
        ¬ Tendsto (fun n => empiricalAverage (sharedSpec f) n (Forward.sharedHistory (sharedSpec f) n E)
          false (indicatorTest A)) (profileAtTop Bool)
          (𝓝 ((sharedSpec f).realLimit (fun _ => 1) false (indicatorTest A))) := by
  obtain ⟨_, _, hLip, hb, _⟩ := shared_instance f hf
  have hm := hLip.continuous.measurable
  have he : ∃ q : ℝ≥0∞, q < 1 ∧ ∀ m ≥ 2,
      Forward.sharedLaw 2 {E | ¬ Function.Injective (blockPoints f m E)} ≤ q ^ blockSize m := by
    rcases hf with rfl | rfl
    · exact ⟨_, clipped_saturation_lt_one, clipped_block_distinct⟩
    · exact ⟨1 / 2, by norm_num, fun m hm => by
        exact ((ae_iff.1 (tanh_block_distinct m hm)).le).trans zero_le⟩
  obtain ⟨q, hq, hsep⟩ := he
  obtain ⟨A, hA, hmass, hgood⟩ := extract_marking f hm q hq hsep
  refine ⟨A, hA, hmass, ?_⟩
  filter_upwards [hgood] with E hE
  exact block_failures_not_tendsto f A E (perfect_blocks_deviate f hm hb A hA hmass E hE)

#print axioms vardim_borel_g6

end TensorEngine.VardimReal.BorelTails
