/- The base hypotheses of the trained pre-norm stack without the optimizer (`PNCore`): `PNBase` without its Adam field,
   so the stream controls apply to any optimizer that supplies the layers' gains (`Gs`). -/
import TensorEngine.Proofs.TrainedDeep.Hyp

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- `PNBase` without its Adam field (and without the learning-rate scale) and the operator-norm event: the optimizer
    enters through `Gs` only. -/
structure PNCore0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (kexp : Exp) : Prop
    extends PNStruct M Lb A r kexp, PNReadout M Lb

/-- With the operator-norm event E. -/
structure PNCore (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (A : Finset String) (r : String → ℝ)
    (kexp : Exp) : Prop extends PNCore0 M Lb A r kexp where
  hop : PNHop M Lb E

/-- Every `PNBase` is a `PNCore`. -/
theorem PNBase.toCore {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {A : Finset String}
    {r : String → ℝ} {mu kexp : Exp} (H : PNBase M Lb E A r mu kexp) : PNCore M Lb E A r kexp :=
  ⟨⟨H.toPNStruct, H.toPNReadout⟩, H.hop⟩

end TensorEngine.Rules.TrainedDeep
