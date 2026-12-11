import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning
import TensorEngine.Proofs.VardimRate.BetaStar.WitnessTools

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal NNReal

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- Safe indexing of a finite padded history. -/
def readAt {k : ℕ} (u : Fin k → ℝ) (i : ℕ) : ℝ := if h : i < k then u ⟨i, h⟩ else 0

/-- A square witness on one class, with an optional terminal scalar register. -/
def square {C : Type} (c : C) (D : ℕ) (key : ℕ → ℕ) (tr : ℕ → Bool) (reads : ℕ → Finset ℕ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (j : ℕ) (f : ℝ → ℝ) (terminal : Bool)
    (scalarTest : ℝ → ℝ) : Program C where
  T := D + 1
  steps := range D
  spec := {
    M := D + 1
    source := fun _ => c
    target := fun _ => c
    mat := fun k => if h : key k < D + 1 then ⟨key k, h⟩ else 0
    tr := tr
    σ := fun _ => 1
    φ := fun k _ u => if k < D then φ k u else 0
    ψ := fun k _ u => if terminal && decide (k = D) then f (readAt u j) else 0
    momentClass := fun _ => c
  }
  inputReads := fun t => ⟨reads t, ∅⟩
  momentReads := fun k => ⟨if terminal && decide (k = D) then {j} else ∅, ∅⟩
  testReads := if terminal then ⟨∅, {D}⟩ else ⟨{j}, ∅⟩
  testClass := c
  test := fun v => if terminal then scalarTest (v (Fin.castAdd (D+1) (Fin.last D)))
    else f (readAt (fun i : Fin (D+1) => v (Fin.natAdd (D+1) i)) j)

/-- The family-A Gaussian tilt witness (all later MatMuls can be padding of the depth). -/
def tilt {C : Type} (c : C) (D : ℕ) (terminal : Bool) : Program C :=
  square c D id (fun _ => false) (fun _ => ∅) (fun _ _ => 1) (D-1) Real.tanh terminal id

/-- A bounded-width obstruction with one linear Gaussian average, padded to the same depth. -/
def linear {C : Type} (c : C) (D : ℕ) (terminal : Bool) : Program C :=
  square c D id (fun _ => false) (fun _ => ∅) (fun _ _ => 1) (D-1) id terminal id

/-- Thresholded polynomial gate. -/
def reluPow (p : ℕ) (T x : ℝ) : ℝ := max (x-T) 0 ^ (p+1)

/-- Refocusing chain through fresh Aᵀ, then A, with an optional repeated final query. -/
def chain {C : Type} (c : C) (D p : ℕ) (f : ℝ → ℝ) (terminal : Bool)
    (scalarTest : ℝ → ℝ) : Program C :=
  let last := D - 1
  let eff := fun t => if t = last ∧ D % 2 = 0 then t - 1 else t
  square c D (fun t => (eff t + 1) / 2) (fun t => decide (eff t % 2 = 1))
    (fun t => if eff t = 0 then ∅ else {eff t - 1})
    (fun t u => if eff t = 0 then 1 else if eff t % 2 = 1 then
      reluPow p 0 (readAt u (eff t - 1)) else readAt u (eff t - 1))
    last f terminal scalarTest

/-- Terminal factor in family C, normalized to have limit mean one. -/
def powerWitness {C : Type} [DecidableEq C] (c : C) (D p q : ℕ) (T : ℝ)
    (terminal : Bool) : Program C :=
  let base := chain c D p (reluPow q T) false id
  let κ := (base.center (fun _ => 1))⁻¹
  chain c D p (fun x => κ * reluPow q T x) terminal (fun x => min x 2)

/-- Family B: a variance-amplifying final nonlinearity, optionally followed by clipping and a fresh MatMul. -/
def varianceWitness {C : Type} [DecidableEq C] (c : C) (D p : ℕ)
    (T : ℝ) (terminal : Bool) : Program C :=
  let j := 2 * (D / 2) - 1
  let base := chain c j p (fun x => reluPow p T x ^ 2) false id
  let κ := (Real.sqrt (base.center (fun _ => 1)))⁻¹
  square c D (fun t => if t < j then (t+1)/2 else t+1)
    (fun t => decide (t < j ∧ t % 2 = 1))
    (fun t => if t = 0 then ∅ else {t-1})
    (fun t u =>
      let x := readAt u (t-1)
      if t = 0 then 1 else if t < j then (if t % 2 = 1 then reluPow p 0 x else x)
      else if t = j then κ * reluPow p T x else max (-1) (min 1 x))
    (D-1) (fun x => min |x| 1) terminal id

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- A square witness lower bound in its own width, even off the balanced box. -/
def LocalLower (P : Program C) (β a ε : ℝ) : Prop :=
  ∃ k > (0 : ℝ), ∃ N : ℕ, ∀ n,
    (∀ c, 0 < n c) → N ≤ n P.testClass →
    ENNReal.ofReal (k * Real.exp (-(a * (n P.testClass : ℝ) ^ β))) ≤ P.tail ε n

/-- Geometric rescaling of a one-class bound on the balanced box. -/
theorem local_to_box (P : Program C) (R β a ε : ℝ) (hR : 1 ≤ R) (hβ : 0 < β) (ha : 0 < a)
    (h : LocalLower P β (a / R ^ β) ε) : Lower P R β a ε := by
  sorry

/-- Per-family validity and a finite-profile obstruction for the schedule converse. -/
theorem bounded_witness (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out) :
    let P := linear c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
    ∀ M : ℕ, ∃ δ > (0 : ℝ), ∀ n, 0 < n c → n c ≤ M → ENNReal.ofReal δ ≤ P.tail 1 n := by
  sorry

/-- Family A, with a prescribed Gaussian tilt cost. -/
theorem tilt_lower (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {a : ℝ} (ha : 0 < a) (hβ : exponent D p out = 1) :
    let P := tilt c D (out != q)
    P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
      ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P 1 a ε := by
  sorry

/-- The chain's current input is measurable in earlier draws, not the fresh reflection matrix. -/
theorem fresh_query_independent (P : Program C) (p q : ℕ) (hp : P.Valid p q)
    (n : C → ℕ) (t : Fin P.T) (hfresh : ∀ j < t.val, P.spec.mat j ≠ P.spec.mat t) :
    IndepFun (fun W => P.weights n W (P.spec.mat t)) (fun W => P.inputs n W t) (law P.spec n) := by
  sorry

/-- A new reflection matrix is independent of the previous chain input and of the identity middle operator. -/
theorem chain_inputs_independent {Ω H A : Type} [MeasurableSpace Ω] [MeasurableSpace H] [MeasurableSpace A]
    (μ : Measure Ω) [IsProbabilityMeasure μ] (M : Ω → A) (X : Ω → H)
    (hm : Measurable M) (hx : Measurable X) (hind : IndepFun M X μ)
    {N N₂ : ℕ} (h : H → Fin N₂ → ℝ) (hh : Measurable h) :
    IndepFun (h ∘ X) (fun _ => (1 : Matrix (Fin N) (Fin N) ℝ)) μ ∧
    IndepFun M (fun ω => ((1 : Matrix (Fin N) (Fin N) ℝ), h (X ω))) μ := by
  sorry

/-- The identity middle operator meets the trace and norm event at positive width. -/
theorem identity_trace_event {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (N : ℕ) (hN : 0 < N) :
    (1/2 : ℝ≥0∞) ≤ μ {_ω : Ω | ‖Matrix.toEuclideanCLM (𝕜 := ℝ) (1 : Matrix (Fin N) (Fin N) ℝ)‖ ≤ 1 ∧
      (1 : ℝ) ≤ (1 : Matrix (Fin N) (Fin N) ℝ).trace / N} := by
  sorry

/-- Conditional spike retention through one fresh symmetric round trip. -/
def SquareReflection : Prop :=
  ∃ N₀ : ℕ, ∀ {Ω H : Type} [MeasurableSpace Ω] [MeasurableSpace H]
    (μ : Measure Ω) [IsProbabilityMeasure μ] {N : ℕ} (_hN : N₀ ≤ N)
    (i : Fin N) (M : Ω → Matrix (Fin N) (Fin N) ℝ) (X : Ω → H) (h : H → Fin N → ℝ),
    Measurable M → Measurable X → Measurable h → IndepFun M X μ →
    μ.map M = (Measure.pi fun _ : Fin N => Measure.pi fun _ : Fin N => gaussianReal 0 (1 / N : NNReal)) →
    (∀ᵐ ω ∂μ, 0 ≤ h (X ω) i) → ∀ B : Set (Fin N → ℝ), MeasurableSet B →
      (1/8 : ℝ≥0∞) * μ ((h ∘ X) ⁻¹' B) ≤ μ {ω | h (X ω) ∈ B ∧
        (1/2 : ℝ) * h (X ω) i ≤ ((M ω).transpose * M ω).mulVec (h (X ω)) i}

/-- Apply the repaired conditional lemma, discharging both of its independence premises. -/
theorem square_reflection : SquareReflection := by
  obtain ⟨N₀, he⟩ := support_reflection 1 1 1 le_rfl zero_lt_one zero_lt_one
  refine ⟨max 1 N₀, ?_⟩
  intro Ω H _ _ μ _ N hN i M X h hm hx hh hind hM hpos B hB
  have hn : 0 < N := zero_lt_one.trans_le ((le_max_left _ _).trans hN)
  obtain ⟨hI, hfresh⟩ := chain_inputs_independent μ M X hm hx hind (N := N) h hh
  have hprob := he μ ((le_max_right 1 N₀).trans hN) hn (by simp) i 1 zero_lt_one
    (fun _ => (1 : Matrix (Fin N) (Fin N) ℝ)) (h ∘ X) M measurable_const (hh.comp hx) hm hI hfresh
    (by simpa using hM) hpos (identity_trace_event μ N hn) B hB
  simpa only [Function.comp_apply, mul_one, one_pow, NNReal.coe_one, Nat.cast_one] using hprob

/-- Family B, including the odd-depth clipped readout in §3. -/
theorem variance_lower (c : C) (D p q out : ℕ) (hD : 2 ≤ D) (hp : 1 ≤ p)
    (hout : OutputLabel p q out) {a : ℝ} (ha : 0 < a) (hround : SquareReflection)
    (hβ : exponent D p out = 1 / ((p : ℝ)+1) ^ (D/2)) :
    ∃ T : ℝ, 1 ≤ T ∧
      let P := varianceWitness c D p T (out != q)
      P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧
        ∃ ε > (0 : ℝ), ε ≤ 1 ∧ LocalLower P (exponent D p out) a ε := by
  sorry

/-- Family C through the test or through a terminal moment, with cost made small by the threshold. -/
theorem power_lower (c : C) (D p q out : ℕ) (hD : 1 ≤ D) (hout : OutputLabel p q out)
    {a : ℝ} (ha : 0 < a) (hround : SquareReflection)
    (hβ : exponent D p out = 2 / (((out : ℝ)+1) * ((p : ℝ)+1)^((D-1)/2))) :
    ∃ T : ℝ, 1 ≤ T ∧
      let P := powerWitness c D p out T (out != q)
      P.Valid p q ∧ P.depth = D ∧ P.outDegree p q = out ∧ LocalLower P (exponent D p out) a 1 := by
  sorry

end TensorEngine.VardimReal.BetaStar
