/- The base hypotheses of the trained pre-norm stack without the optimizer (`PNCore`): `PNBase` without its Adam field,
   so the stream controls apply to any optimizer that supplies the layers' gains (`Gs`). -/
import TensorEngine.Proofs.TrainedDeep.Hyp

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- `PNBase` without its Adam field (and without the learning-rate scale): sizes, scales, the bounded input, the readout's
    forward claim and the operator-norm event E. The optimizer enters through `Gs` only. -/
structure PNCore0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (A : Finset String) (r : String → ℝ) (kexp : Exp) : Prop where
  pos : ∀ N, 0 < d0 N ∧ 0 < n N ∧ 0 < m N ∧ 0 < d3 N ∧ 0 < Lb N
  hd0 : SizeTheta A r d0 one
  hn : SizeTheta A r n (PreNorm.width 1)
  hm : SizeTheta A r m (PreNorm.width 1)
  hd3 : SizeTheta A r d3 one
  hL : SizeTheta A r Lb (PreNorm.depth 1)
  blkA : ∀ l, (M.Wa l).kf = (M.Wa 0).kf ∧ (M.Wa l).sd = (M.Wa 0).sd
  blkB : ∀ l, (M.Wb l).kf = (M.Wb 0).kf ∧ (M.Wb l).sd = (M.Wb 0).sd
  kE : Upper A r (fun N => M.We.kf N ^ 2) one
  kA : Upper A r (fun N => (M.Wa 0).kf N ^ 2) one
  kB : Upper A r (fun N => (M.Wb 0).kf N ^ 2) one
  kO : Upper A r (fun N => M.Wo.kf N ^ 2) one
  sE : Upper A r (fun N => M.We.sd N ^ 2) one
  sA : Upper A r (fun N => (M.Wa 0).sd N ^ 2) (PreNorm.width (-1/2))
  sB : Upper A r (fun N => (M.Wb 0).sd N ^ 2) (PreNorm.width (-1/2))
  sO : Upper A r (fun N => M.Wo.sd N ^ 2) (PreNorm.width (-1))
  kres : Upper A r (fun N => M.kres N ^ 2) kexp
  heps : 0 < M.eps
  hX : ∃ Cx, ∀ N ω, ms (d0 N) (M.X0 N ω) ≤ Cx
  hWo2 : ∀ N i j, MemLp (M.Wo.W0 N i j) 2
  horthO : ∀ N i j j', j ≠ j' → ∫ ω, M.Wo.W0 N i j ω * M.Wo.W0 N i j' ω = 0
  hsdO : ∀ N i j, ∫ ω, (M.Wo.W0 N i j ω) ^ 2 = M.Wo.sd N ^ 2
  hindO : ∀ N i, IndepFun (fun ω j => M.Wo.W0 N i j ω) (fun ω j => M.f (Lb N) N ω j)
  hfm : ∀ N j, AEStronglyMeasurable (fun ω => M.f (Lb N) N ω j) volume

/-- With the operator-norm event E. -/
structure PNCore (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (A : Finset String) (r : String → ℝ)
    (kexp : Exp) : Prop extends PNCore0 M Lb A r kexp where
  hop : PNHop M Lb E

/-- Every `PNBase` is a `PNCore`. -/
theorem PNBase.toCore {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {A : Finset String}
    {r : String → ℝ} {mu kexp : Exp} (H : PNBase M Lb E A r mu kexp) : PNCore M Lb E A r kexp :=
  ⟨⟨H.pos, H.hd0, H.hn, H.hm, H.hd3, H.hL, H.blkA, H.blkB, H.kE, H.kA, H.kB, H.kO, H.sE, H.sA, H.sB, H.sO, H.kres,
    H.heps, H.hX, H.hWo2, H.horthO, H.hsdO, H.hindO, H.hfm⟩, H.hop⟩

end TensorEngine.Rules.TrainedDeep
