import TensorEngine.Proofs.Programs.Measurable.PolyClass
import TensorEngine.Proofs.Programs.Measurable.RateSucc
import TensorEngine.Proofs.VardimRate.BorelTails.Calibration
import TensorEngine.Proofs.VardimRate.BorelTails.ConditionalCost
import TensorEngine.Proofs.VardimRate.BorelTails.JointTests
import TensorEngine.Proofs.VardimRate.BorelTails.WeightedTests

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {B : ℝ} {d : ℕ → ℝ} {Z : Predictor k}

/-- Fixed-reference stops follow from the joint estimate: order-one convergence identifies the centre. -/
lemma JointTests.fixed (h : JointTests A β d B k Z) (hβ : (TailScale.power β).Valid)
    (hd : ∀ j, 1 ≤ d j) (hφ : ∀ j, Measurable (φ j)) (hg : ∀ j, PolyBounded (φ j))
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hw : WeightedTest d B k f)
    {o : A.O} (ha : A.Adm o f) {ε : ℝ} (hε : 0 < ε) :
    Cheap A (.power β) fun z => Limits.weightLaw (A.N z) k (devEvent A k z o f ε) := by
  let t := min (ε/3) 1
  have ht : 0 < t := lt_min (by positivity) one_pos
  have ht₁ : t ≤ 1 := min_le_right _ _
  have hm := h.track hβ.1.le hf hw ha one_pos
  have hq : Typical A (.power β) k fun z e =>
      |winAvg (A.r z o) (fun i => f (prefixRows A k z e i)) - Z (A.factors z) f| < t := by
    simpa only [Typical,one_mul] using JointRate.fixed hβ.2 hm ht ht₁
  have hq' : Cheap A (.power β) (fun z =>
      Limits.weightLaw (A.N z) k (movingEvent A k Z z o f t)) := by
    simpa only [Typical,not_lt,movingEvent] using hq
  have hpoly := (prefixInvariant_all A hφ (polyClass hφ hg) k).rate f hf (hw.poly hd) o ha t ht
  obtain ⟨L,hL⟩ := hpoly.small
  obtain ⟨N,hN⟩ := hq'.small hβ.1
  have hc : Typical A (.power β) k fun z _ =>
      |Z (A.factors z) f - ∫ u, f u ∂limLaw mat tr σ φ θ k| < 2*t := by
    have he : Typical A (.power β) k fun z _ =>
        L ≤ (A.m z : ℝ) → N ≤ (A.m z : ℝ) →
        |Z (A.factors z) f - ∫ u, f u ∂limLaw mat tr σ φ θ k| < 2*t := by
      refine Typical.of_eventually ?_
      filter_upwards [hL,hN] with z h₁ h₂ _ hl hn
      have : IsProbabilityMeasure (Limits.weightLaw (A.N z) k) := by
        unfold Limits.weightLaw
        infer_instance
      exact centers_near (Y := fun e => winAvg (A.r z o) (fun i => f (prefixRows A k z e i)))
        (h₂ hn) (h₁ hl)
    exact (he.and ((Typical.large A k hβ L).and (Typical.large A k hβ N))).mono
      fun _ _ he => he.1 he.2.1 he.2.2
  refine (rateClosed_cheap A (.power β)).subset (fun z e he hgood => ?_) (hq.and hc)
  let y := winAvg (A.r z o) (fun i => f (prefixRows A k z e i))
  let a := Z (A.factors z) f
  let b := ∫ u, f u ∂limLaw mat tr σ φ θ k
  change ε ≤ |y-b| at he
  change |y-a| < t ∧ |a-b| < 2*t at hgood
  linarith [abs_sub_le y a b,show t ≤ ε/3 from min_le_left _ _]

end TensorEngine.Programs.Measurable
