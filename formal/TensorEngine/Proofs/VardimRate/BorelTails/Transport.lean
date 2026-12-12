import TensorEngine.Proofs.VardimRate.BorelTails.DepthBudget
import TensorEngine.Proofs.VardimRate.BorelTails.RatioRays

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- The local law only needs polynomial bounds on the actual masked row inputs. -/
lemma masked_dev_transfer (P : Observable C) (hp : MeasProgram P.spec P.D)
    (hg : ∀ k, PolyBounded (rowGate P.spec P.D k)) (hm : Measurable P.test)
    (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ) (z : PosProfile C) :
    tail P z.1 (center P r) ε =
      Limits.weightLaw ((localDesign P hp r hr).N z) P.D
        (devEvent (localDesign P hp r hr) P.D z P.cls (classTest P.spec P.cls P.test) ε) := by
  have htr : ∀ k < P.D, P.spec.tr k = P.spec.tr k := fun _ _ => rfl
  have hT := polyClass (mat := P.spec.mat) (tr := P.spec.tr)
    (σ := fun a => localScale P.spec r (cls P.spec.mat P.spec.tr a)) (θ := localTheta P.spec P.spec.tr r)
    (measurable_rowGate P.spec hp) hg
  have hc := integral_limLaw_eq_realLimit P.spec htr hp hr hT P.cls hm
  unfold tail average executedAverage
  rw [executed_tail_eq_resampled hp P.cls hm htr z.1 z.2, center, ← hc]
  rfl

/-- Polynomially bounded gates give the population-law identification at a positive reference ratio. -/
lemma local_dev_transfer (P : Observable C) (q b : ℝ) (hq : 1 ≤ q) (_hb : 0 ≤ b)
    (hP : Polynomial P q b) (r : C → ℝ) (hr : ∀ c, 0 < r c) (ε : ℝ)
    (z : PosProfile C) :
    tail P z.1 (center P r) ε =
      Limits.weightLaw ((localDesign P hP.1 r hr).N z) P.D
        (devEvent (localDesign P hP.1 r hr) P.D z P.cls (classTest P.spec P.cls P.test) ε) := by
  exact masked_dev_transfer P hP.1 (rowGate_mem P.spec (Tc := fun _ => PolyBounded)
    (fun _ => PolyBounded.const 0) (fun hf g ha => hf.comp g ha)
    (fun k hk => (hP.2.1 k hk).polyBounded (zero_le_one.trans hq))) hP.2.2.1 r hr ε z

end TensorEngine.VardimReal.BorelTails
