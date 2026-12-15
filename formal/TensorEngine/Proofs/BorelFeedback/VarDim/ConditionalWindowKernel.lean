import TensorEngine.Proofs.BorelFeedback.ConditionalGaussianMoment
import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.Programs.Measurable.CondFluct

open Set Finset Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical Matrix

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable (P : Program C M L) (v : Convention) (p : Scales) (F : Filter (PosProfile C))

/-- Earlier retained same-orientation uses. -/
abbrev sameBasis (k : ℕ) := P.keep p k (cls P.mat P.tr k)

/-- Earlier retained opposite-orientation uses. -/
abbrev oppBasis (k : ℕ) := P.keep p k (oppClass P.mat P.tr k)

variable {P v p F} {q : StagePolicy L} {D : WindowFamily C L}

/-- The Gaussian one-coordinate test kernel, lifted from the class's retained coordinates. -/
def windowConditionalTest {k : ℕ} (c : C) (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) (i : Fin (Width (D.profile n))) (z : ℝ) : ℝ :=
  condF P.mat P.tr (P.paddedWith v (D.profile n) (D.seed n)) (sameBasis P p k) (oppBasis P p k)
    (g ∘ pick (classPos P p (k+1) c)) E i z

/-- The conditional row mean on the active output window. -/
def windowConditionalMean {k : ℕ} (c : C) (g : Row (Fintype.card ↑(classPos P p (k+1) c)) → ℝ)
    (n : D.Index) (E : Fin (Width (D.profile n)) → Row k) : ℝ :=
  winAvg ((D.profile n).1 c) fun i => ∫ z, windowConditionalTest (D := D) (P := P)
      (p := p) (v := v) c g n E i z ∂gaussianReal 0 1

/-- The deterministic magnitude of one retained conditional row at the active output class. -/
def windowConditionalMagnitude (n : D.Index) (E : Fin (Width (D.profile n)) →
    Row k) (i : Fin (Width (D.profile n))) : ℝ :=
  let X : GenX.InMap := P.paddedWith v (D.profile n) (D.seed n)
  conditionalMagnitude (pick (classPos P p k (P.outputClass k)) (familyResampled (P := P) (v := v) D n E i))
    (condMean P.mat P.tr X (sameBasis P p k) (oppBasis P p k) E i)
    (condScale P.mat P.tr X (oppBasis P p k) E i)

end TensorEngine.BorelFeedback.VarDim
