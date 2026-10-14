/- The part of `Proofs/TrainedDeep/Gauss.lean` with the results that use proven claims. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.ThmHalf

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-- **alpha = 1, Gaussian init, trained by Adam, no orthogonality hypothesis** (natural form). For ANY network of the
    shape (`PNNet`: L(N) blocks, the layers' steps and grown parts Adam's executed directions of arbitrary gradient
    sequences, `PNAdam`) whose init matrices are sd times independent standard Gaussian matrices and that satisfies the
    base hypotheses `PNBase0` with the engine's alpha = 1 scales: on the operator-norm event of all 2L + 2 matrices
    (probability at least 1 - the union bound) every tensor's and channel change's truncated expected mean square is
    at most a constant times N^(2 e) for the exponent e the kernel computes (`PreNorm.vals`). -/
theorem prenorm_trained_one_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_one hr ⟨H0, pnHop_of_gauss hg⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, trained by Adam, under the depth-sum hypothesis** (natural form): as
    `prenorm_trained_one_natural` with the engine's alpha = 1/2 scales (blocks' learning rate depth^-1/2 width^-1,
    branch multiplier depth^-1/2), plus `PNHalf0` on the operator-norm event: the matrices' measurability, the base
    point's forward orthogonality of each block's branch to the stream, and the depth-sum hypothesis on the trained
    network's propagated changes. -/
theorem prenorm_trained_half_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2)))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (Hh : PNHalf0 M Lb (PNEvent Lb Ze Za Zb Zo)) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half hr ⟨H0, pnHop_of_gauss hg⟩ ⟨Hh, measurableSet_pnEvent hme hma hmb hmo⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
