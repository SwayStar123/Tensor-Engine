import Batteries.Tactic.OpenPrivate
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.LinearCombination
import TensorEngine.OpsReal
import TensorEngine.Proofs.AdamSdeLimit.Rates
import TensorEngine.Proofs.TP4bLimits.NT.Limit
import TensorEngine.Proofs.TP4bLimits.Clip.Maximal
import TensorEngine.Proofs.Programs.OuterRate.Primitive
import TensorEngine.Proofs.Programs.OddGauss
import TensorEngine.Proofs.Programs.Tight
import TensorEngine.Proofs.ProgramsAS.Coupling
import TensorEngine.Proofs.ProgramsAS.Stable
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Split
import TensorEngine.Proofs.Programs.Univ.Cavity.Theta
import TensorEngine.Proofs.Programs.Rate.Rows
import TensorEngine.Proofs.Programs.OuterRate.Projection
import TensorEngine.Soundness.DeepInitBasic
import TensorEngine.Soundness.GaussLayer
import TensorEngine.Soundness.GaussLayer2
import TensorEngine.Soundness.RatesBasic
import TensorEngine.Soundness.RatesProd
import Mathlib.MeasureTheory.Measure.OpenPos
import Mathlib.Basic.Sign.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Asymptotics
import Mathlib.Analysis.PSeries
import Mathlib.MeasureTheory.Constructions.Polish.Basic
import Mathlib.MeasureTheory.MeasurableSpace.Instances
import Mathlib.Probability.ProductMeasure
import Mathlib.Analysis.InnerProductSpace.GramMatrix
import Mathlib.Algebra.Order.Interval.Finset.SuccPred
import TensorEngine.Proofs.TP4bLimits.Dichotomy.Regimes

open MeasureTheory ProbabilityTheory Filter Topology
open scoped BigOperators ENNReal

noncomputable section
namespace TensorEngine.TP4bLimits

open Programs.OuterAS

variable {H d B : ℕ}

namespace Experiment

variable (E : Experiment H d B) (p : AbcdParam (H+1))

def featureSize (post : Bool) (S : Schedule B) (t : ℕ) (l : Fin (H+1)) : Observable H d :=
  fun _ z => E.featureEnergy post l (E.weights p S t z)

def Nontrivial : Prop :=
  ∃ S t, ¬ Vanishes (fun _ z => ‖E.f p S t z - E.f p S 0 z‖)

def Learns (post kernel : Bool) (l : Fin (H+1)) : Prop :=
  ∃ S t, Lower (E.movement p post kernel S t l)

/-- Memoryless Q sees only the current error, with a common operator across times for stationary Q. -/
def RespectsMemory (Q : Optimizer H) (K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B) : Prop :=
  (∀ q : Layer H → ℕ → ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q l t (g (Fin.last t))) →
    ∀ t χ, K t χ = K t (fun _ => χ (Fin.last t))) ∧
  (∀ q : ℝ → ℝ, (∀ l t (g : Rows (t+1)), Q l t g = q (g (Fin.last t))) →
    ∀ t χ, K t χ = K 0 (fun _ => χ (Fin.last t)))

def OperatorRegime : Prop :=
  ∃ K : (t : ℕ) → (Fin (t+1) → Rows B) → Rows B, RespectsMemory E.Q K ∧ ∀ (S : Schedule B) (t : ℕ),
    Vanishes (fun _ z => ‖E.f p S (t+1) z - E.f p S t z +
      S.η • K t (fun u => S.error u.val (E.f p S u.val z))‖)

open private MuSample RowField RowExpr RowExpr.congr RowExpr.sum RowExpr.mul RowExpr.input
  RowExpr.scalar RowExpr.mat RowExpr.map RowExpr.activation RowExpr.swap RowExpr.column
  RowExpr.mean RowExpr.sub RowExpr.probe MuSample.mk MuSample.n MuSample.pos MuSample.c MuSample.z
  matrixEdge compile_row_exprs MuEdge MuEdge.layer MuEdge.atRow MuEdge.input MuEdge.middle
  MuEdge.output
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

namespace Register

variable {ok : TrainingDraw H d B → Prop}

end Register

open private FieldIndex fieldSlot fieldCov fieldGaussian fieldGaussian_pair bp_field_law
  pass_marginals from TensorEngine.Proofs.TP4bLimits.NT.Limit

open private MuState MuState.input MuState.action MuPast mu_initial_state mu_history_state
  from TensorEngine.Proofs.TP4bLimits.Clip.Maximal

end Experiment
end TensorEngine.TP4bLimits
