import TensorEngine.Proofs.VardimRate.BorelTails.DepthBudget
import TensorEngine.Proofs.VardimRate.BorelTails.RatioRays

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal.BorelTails

open Programs Programs.Measurable Forward VardimRate

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C]

/-- Finite-width law transport, with an arbitrary deterministic centre. -/
lemma executed_tail_eq_resampled (P : Observable C) (hp : MeasProgram P.spec P.D)
    (hm : Measurable P.test) (tr : ℕ → Bool) (htr : ∀ k < P.D, tr k = P.spec.tr k)
    (n : C → ℕ) (hn : ∀ c, 0 < n c) (a ε : ℝ) :
    tail P n a ε = Limits.weightLaw (outerWidth n) P.D
      {E | ε ≤ |winAvg (n P.cls) (fun j =>
        classTest P.spec P.cls P.test (GenX.resGen P.spec.mat tr (paddedInput P.spec P.D n) P.D E j)) - a|} := by
  let S := P.spec
  let B : Set (Fin P.D → ℕ → ℝ) := {U | ε ≤ |empiricalAverage S n U P.cls P.test - a|}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((measurable_empiricalAverage_history S n P.cls hm).sub_const a).abs
  have hX := hp.measurable_paddedInput n
  change law S n ((fun W => execute S n W P.D) ⁻¹' B) = _
  rw [← Measure.map_apply (measurable_execute S hX hn le_rfl) hB, resampled_law S hX htr le_rfl hn,
    Measure.map_apply (measurable_cropped_resampled S hX tr) hB]
  congr 1
  ext E
  simp only [B, Set.mem_preimage, Set.mem_ofPred_eq, empiricalAverage_crop, resampled,
    Forward.prefixRows_self]
  rfl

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
  rw [executed_tail_eq_resampled P hp hm _ htr z.1 z.2, center, ← hc]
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
