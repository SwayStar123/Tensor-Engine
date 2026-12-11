import TensorEngine.Proofs.Programs.OuterNG.General.Transcript.Adaptive
import TensorEngine.Proofs.Programs.OuterNG.General.Perturb

open MeasureTheory ProbabilityTheory
open scoped Matrix

noncomputable section

namespace TensorEngine.Programs.OuterNG.Transcript

open OuterAS OuterRate

variable {M V d n K : ℕ}

abbrev Inputs (V n : ℕ) := Fin n → Fin V → ℝ
abbrev Entries (M n : ℕ) := Idx M n → ℝ
abbrev History (n K : ℕ) := Fin (K * n) → ℝ

def flattenHistory (S : Rows n K) : History n K :=
  fun j => S (finProdFinEquiv.symm j).2 (finProdFinEquiv.symm j).1

def historyRows {j : ℕ} (s : Fin j → ℝ) : Rows n K :=
  fun i k =>
    if h : (finProdFinEquiv (k, i)).val < j then s ⟨_, h⟩ else 0

/-- A scaled input evaluated from the mark and the responses before the current line. -/
def inputColumn (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (k : ℕ) : Fin n → ℝ :=
  match P.step k with
  | .matMul _ _ a => a • (P.line k).reg c (wFreeRows P K c x₀ S k)
  | _ => 0

def programCoeff (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) (j : ℕ)
    (z : Inputs V n × (Fin j → ℝ)) : Entries M n :=
  if hj : j < K * n then
    let (k, i) := finProdFinEquiv.symm (⟨j, hj⟩ : Fin (K * n))
    let v := inputColumn P c z.1 (historyRows (K := K) z.2) k
    match P.step k with
    | .matMul w true _ =>
      fun e => if e.1 = w ∧ e.2.2 = i then v e.2.1 / Real.sqrt n else 0
    | .matMul w false _ =>
      fun e => if e.1 = w ∧ e.2.1 = i then v e.2.2 / Real.sqrt n else 0
    | _ => 0
  else 0

lemma measurable_programCoeff (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) (j : ℕ) :
    Measurable (programCoeff P K n c j) := by
  sorry

def programQueries (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) :
    Queries (Idx M n) (Inputs V n) :=
  ⟨programCoeff P K n c, measurable_programCoeff P K n c⟩

lemma observe_program (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ) (x : PrimitiveDraw M V n) :
    observe (programQueries P K n c) x.1 x.2 (K * n) =
      flattenHistory (matMulOutputs P K c x) := by
  sorry

def observedProjection (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n) (S : Rows n K) :
    Matrix (Idx M n) (Idx M n) ℝ :=
  projection (programQueries P K n c) x₀ (K * n) (flattenHistory S)

def leverage (P : PrimitiveProgram M V d) (c : Fin d → ℝ) (x₀ : Inputs V n)
    (S : Rows n K) (e : Idx M n) : ℝ :=
  let v := (observedProjection P c x₀ S).mulVec (Pi.single e 1)
  dotProduct v v

def residualEntry (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (x : PrimitiveDraw M V n) (e : Idx M n) : Entries M n :=
  (1 - observedProjection P c x.1 (matMulOutputs P K c x)).mulVec (Pi.single e 1)

lemma measurable_observedProjection (P : PrimitiveProgram M V d) (K n : ℕ) (c : Fin d → ℝ) :
    Measurable fun (z : Inputs V n × Rows n K) (i j : Idx M n) => observedProjection P c z.1 z.2 i j := by
  sorry

/-- The law of G given (x₀,T,S) on a product experiment; P has no dependence on T apart from S. -/
lemma program_gaussian_posterior (P : PrimitiveProgram M V d) (K : ℕ) (c : Fin d → ℝ)
    (μ : Measure (Inputs V n × Entries M n)) [IsProbabilityMeasure μ] (a : ℝ) {b : ℝ} (hb : 0 < b) :
    let ν := μ.prod (stdG (Idx M n))
    let obs := fun z : (Inputs V n × Entries M n) × Entries M n =>
      (z.1.1, z.1.2, matMulOutputs P K c (z.1.1, a • z.1.2 + b • z.2))
    ∀ᵐ s ∂ν.map obs, condDistrib Prod.snd obs ν s =
      (stdG (Idx M n)).map fun Z =>
        measuredPart (programQueries P K n c) s.1 (a • s.2.1) b (K * n) (flattenHistory s.2.2) +
          (1 - observedProjection P c s.1 s.2.2).mulVec Z := by
  sorry

end TensorEngine.Programs.OuterNG.Transcript
