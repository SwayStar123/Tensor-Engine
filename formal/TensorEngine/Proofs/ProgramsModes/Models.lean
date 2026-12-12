import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs
import TensorEngine.Proofs.Programs.General.Instance
import TensorEngine.Proofs.Programs.Initial.Defs
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.ProgramsAS.ExecArrays
import TensorEngine.Proofs.ProgramsModes.RowModel
import TensorEngine.Proofs.VardimReal.Plus

open MeasureTheory ProbabilityTheory
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs VardimReal

section Square

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-- The executed moment-free G-vars and their Gaussian-seed limit. -/
def momentFreeRowModel (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (K : ℕ) :
    RowModel (fun n => Idx M n → ℝ) (Fin K → ℝ) id K where
  law := matsLaw M
  row n := gvarsT mat tr σ φ n K
  noise := stdPi K
  limitRow := zG mat tr σ φ K (thetaStarG mat tr σ φ K K)
  law_prob _ := inferInstance
  noise_prob := inferInstance

/-- The executed G-vars of a Borel program with the limit row law μ_K of P76 (2.4). -/
def measurableRowModel {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} (hφ : ∀ k, Measurable (φ k)) (K : ℕ) :
    RowModel (fun n => Idx M n → ℝ) (Fin K → ℝ) id K where
  law := matsLaw M
  row n := gvarsT mat tr σ φ n K
  noise := Programs.Measurable.limLaw mat tr σ φ 1 K
  limitRow := id
  law_prob _ := inferInstance
  noise_prob := Programs.Measurable.isProbabilityMeasure_limLaw hφ K

variable (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ)

/-- Square NETSOR⊤⁺ with a broadcast copy of its moments on each executed G-var row. -/
def feedbackRowModel : RowModel (fun n => Idx M n → ℝ) (Fin K → ℝ) id (K + K) where
  law := matsLaw M
  row n W i :=
    let G := GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K W
    Fin.append (ProgramsAS.momV ψ G) (G i)
  noise := stdPi K
  limitRow ξ := Fin.append (fun b : Fin K => GenX.momStar mat tr σ φ ψ K b)
    (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ)
  law_prob _ := inferInstance
  noise_prob := inferInstance

end Square

section Initial

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ)
  (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ) (K : ℕ)

/-- The initial-vector modes are on the actual independent pair of Gaussian inputs and matrices. -/
def initialRowModel :
    RowModel (fun n => (Fin n → Fin d → ℝ) × (Idx M n → ℝ)) (Fin (d + K) → ℝ) id (K + (d + K)) where
  law n := IV.ivLaw M n μ S
  row n q i :=
    let G := IV.gvarsV mat tr σ φ ψ n q.1 K q.2
    Fin.append (fun b : Fin K => IV.momV ψ q.1 G b) (Fin.append (q.1 i) (G i))
  noise := stdPi (d + K)
  limitRow ξ := Fin.append (fun b : Fin K => IV.momLimV mat tr σ φ ψ μ (CFC.sqrt S) K b)
    (IV.zV mat tr σ φ ψ μ (CFC.sqrt S) K ξ)
  law_prob _ := inferInstance
  noise_prob := inferInstance

end Initial

section VarDim

variable {C : Type} [DecidableEq C] (S : Spec C) (T : ℕ) (c : C)

/-- A class row carries the shared moment reads along with its class-masked vector history. -/
def classRows (N : C → ℕ) (W : WIdx S N → ℝ) (i : Fin (N c)) : Fin (T + T) → ℝ :=
  Fin.append (fun b : Fin T => outMoment S N W b) (history S c (execute S N W T) i)

/-- The class-c average of a test of the class rows. -/
def classAverage (N : C → ℕ) (f : (Fin (T + T) → ℝ) → ℝ) (W : WIdx S N → ℝ) : ℝ :=
  (∑ i, f (classRows S T c N W i)) / N c

/-- The hats of the frozen real-ratio recursion supply one limit seed per sampled row. -/
def classRowModel (ρ : C → ℝ) (n : ℕ → C → ℕ) :
    RowModel (fun m => WIdx S (n m) → ℝ) (EuclideanSpace ℝ (Fin T)) (fun m => n m c) (T + T) where
  law m := law S (n m)
  row m := classRows S T c (n m)
  noise := multivariateGaussian 0 (((S.freeze (S.alpha ρ)).stage ρ T).hatCov T)
  limitRow h := Fin.append (fun b : Fin T => S.alpha ρ b) ((S.freeze (S.alpha ρ)).realRow ρ T c h)
  law_prob _ := inferInstance
  noise_prob := inferInstance

/-- The original VarDim history when the vector instructions ignore the scalar registers. -/
def historyRowModel (ρ : C → ℝ) (n : ℕ → C → ℕ) :
    RowModel (fun m => WIdx S (n m) → ℝ) (EuclideanSpace ℝ (Fin T)) (fun m => n m c) T where
  law m := law S (n m)
  row m W i := history S c (execute S (n m) W T) i
  noise := ProbabilityTheory.multivariateGaussian 0 ((S.stage ρ T).hatCov T)
  limitRow := S.realRow ρ T c
  law_prob _ := inferInstance
  noise_prob := inferInstance

end VarDim

end TensorEngine.ProgramsModes
