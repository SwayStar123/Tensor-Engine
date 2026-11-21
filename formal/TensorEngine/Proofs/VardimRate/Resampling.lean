import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.VardimPL.Defs
import TensorEngine.Proofs.VardimRate.Defs
import TensorEngine.Proofs.VardimReal.RealRecursion

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.VardimReal.Forward

open Programs

variable {C : Type} [Fintype C]

def outerWidth (n : C → ℕ) : ℕ := univ.sup n

def rowIndex (n : C → ℕ) (c : C) (i : Fin (n c)) : Fin (outerWidth n) :=
  Fin.castLE (Finset.le_sup (Finset.mem_univ c)) i

abbrev Seeds (n : C → ℕ) (T : ℕ) := Fin (outerWidth n) → Fin T → ℝ

variable (S : Spec C)

/-- Extract the actual rectangular arrays from independent square Gaussian matrices. -/
def cropWeights (n : C → ℕ) (W : Idx S.M (outerWidth n) → ℝ) : WIdx S n → ℝ :=
  crop S (N := fun _ => outerWidth n) (fun c => Finset.le_sup (mem_univ c)) (fun a => W (a.1, a.2))

theorem cropWeights_law (n : C → ℕ) :
    (matsLaw S.M (outerWidth n)).map (cropWeights S n) = law S n := by
  sorry

variable [DecidableEq C]

/-- Discard the auxiliary coordinates before exposing any history to the rectangular program. -/
def cropHistory (n : C → ℕ) {k : ℕ} (G : Seeds n k) (t : Fin k) (i : ℕ) : ℝ :=
  if hi : i < n (S.outputClass t) then G (rowIndex n _ ⟨i, hi⟩) t else 0

/-- The ordinary forward input on an unmasked square row, extended by zero after the horizon. -/
def rowGate (T k : ℕ) (u : Fin k → ℝ) : ℝ :=
  if k < T then S.rowInput u k else 0

/-- Padding the query preserves its source-normalized inner products within each matrix. -/
def paddedInput (T : ℕ) (n : C → ℕ) : GenX.InMap :=
  fun {q} k G i => if i.val < n (S.inputClass k) then
    (Real.sqrt q / Real.sqrt (n (S.inputClass k))) * rowGate S T k (G i) else 0

theorem crop_execution {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (W : Idx S.M (outerWidth n) → ℝ) :
    cropHistory S n (GenX.gvarsT S.mat (fun _ => false) (paddedInput S T n) (outerWidth n) k W) =
      execute S n (cropWeights S n W) k := by
  sorry

/-- The first k innovation columns of a single experiment at horizon T. -/
def prefixRows {T : ℕ} (k : ℕ) {n : C → ℕ} (E : Seeds n T) : Seeds n k :=
  fun i t => eg (E i) t

def resampled (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : Seeds n k :=
  GenX.resGen S.mat (fun _ => false) (paddedInput S T n) k (prefixRows (n := n) k E)

/-- P72 Lemma 6, (21) specialized to forward queries, including singular empirical histories. -/
theorem resampled_law {T k : ℕ} {L : ℝ} {p : ℕ} (P : PLProgram S T L p)
    (hf : S.Forward T) (hk : k ≤ T) (n : C → ℕ) (hn : ∀ c, 0 < n c) :
    (law S n).map (fun W => execute S n W k) =
      (Limits.weightLaw (outerWidth n) T).map (fun E => cropHistory S n (resampled S n T k E)) := by
  sorry

def sampleGram (n : C → ℕ) (T k : ℕ) (E : Seeds n T) : ℕ → ℕ → ℝ :=
  GenX.empGram (paddedInput S T n) (resampled S n T k E)

def sampleFactor (n : C → ℕ) (T k : ℕ) (E : Seeds n T) (a b : Fin k) : ℝ :=
  cholRec S.mat (sampleGram S n T k E) a b

/-- P72 (22) in orthogonal innovation coordinates, before cropping the output class. -/
theorem resampled_row (n : C → ℕ) {T k : ℕ} (hk : k ≤ T) (E : Seeds n T)
    (i : Fin (outerWidth n)) :
    resampled S n T k E i = mv (sampleFactor S n T k E) (prefixRows (n := n) k E i) := by
  sorry

/-- Cholesky coordinates for the ratio-free reference Gaussian. -/
abbrev refFactor (T k : ℕ) := limStage S.mat (fun _ => 1) (rowGate S T) k

abbrev refGram (T k : ℕ) := limGram (fun _ => 1) (rowGate S T) (refFactor S T k)

def classTest {k : ℕ} (c : C) (ψ : (Fin k → ℝ) → ℝ) (u : Fin k → ℝ) : ℝ :=
  ψ (fun t => if S.outputClass t = c then u t else 0)

def referenceMean {T : ℕ} (c : C) (ψ : (Fin T → ℝ) → ℝ) : ℝ :=
  ∫ ξ, classTest S c ψ (mv (refFactor S T T) ξ) ∂stdPi T

end TensorEngine.VardimReal.Forward
