import TensorEngine.Proofs.VardimRate.BorelTails.JointTests
import TensorEngine.Proofs.VardimRate.BorelTails.ScaledPair
import TensorEngine.Proofs.VardimRate.BorelTails.SeedTracking

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

abbrev Queries (A : Design mat tr σ φ θ) (k : ℕ) := Samples A k × ℝ

/-- Limits on queries control each requested accuracy with joint-rate exceptional probability. -/
def jointFilter (A : Design mat tr σ φ θ) (β : ℝ) (k : ℕ) : Filter (Queries A k) where
  sets := {s | JointEvent A β k (fun z t e => ((⟨z,e⟩,t) : Queries A k) ∈ s)}
  univ_sets := JointEvent.of_eventually (Eventually.of_forall fun _ _ _ _ _ => trivial)
  sets_of_superset := fun hs h => JointEvent.mono hs fun _ _ _ _ _ he => h he
  inter_sets := fun hs ht => JointEvent.and hs ht

lemma joint_iff {p : Queries A k → Prop} :
    (∀ᶠ q in jointFilter A β k, p q) ↔ JointEvent A β k (fun z t e => p (⟨z,e⟩,t)) := Iff.rfl

lemma query_tol : ∀ᶠ q in jointFilter A β k, 0 < q.2 ∧ q.2 ≤ 1 :=
  joint_iff.2 (JointEvent.of_eventually (Eventually.of_forall fun _ _ ht hu _ => ⟨ht,hu⟩))

lemma query_sample (hβ : 0 ≤ β) :
    Tendsto (fun q : Queries A k => q.1) (jointFilter A β k) (typicalFilter A (.power β) k) :=
  fun _ hs => JointEvent.coarse hβ hs

lemma query_profile : Tendsto (fun q : Queries A k => q.1.1) (jointFilter A β k) A.F :=
  fun _ hs => JointEvent.of_eventually (Eventually.mono hs fun _ h _ _ _ _ => h)

lemma query_error {x y : Queries A k → ℝ}
    (h : ∀ δ > (0:ℝ), ∀ᶠ q in jointFilter A β k, |x q - y q| < δ*q.2) :
    Tendsto (fun q => (x q - y q) / q.2) (jointFilter A β k) (𝓝 0) := by
  refine Metric.tendsto_nhds.2 fun δ hδ => ?_
  filter_upwards [query_tol,h δ hδ] with q hq he
  rwa [Real.dist_eq,sub_zero,abs_div,abs_of_pos hq.1,div_lt_iff₀ hq.1]

variable {B : ℝ} {d : ℕ → ℝ} {Z : Predictor k} {R X : ℕ → ℝ → ℝ}

lemma JointTests.pair (h : JointTests A β d B k Z) (hβ : 0 ≤ β)
    (hI : BorelTailInvariant A (.power β) (WeightedTest d B) R X k)
    {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) (hg : WeightedTest d B k f)
    {o : A.O} (ha : A.Adm o f) :
    ScaledPair (jointFilter A β k) Prod.snd
      (fun q => winAvg (A.r q.1.1 o) (fun i => f (prefixRows A k q.1.1 q.1.2 i)))
      (fun q => Z (A.factors q.1.1) f) (∫ u, f u ∂limLaw mat tr σ φ θ k) :=
  ScaledPair.of_error ((hI.track hf hg ha).comp (query_sample hβ)) query_tol
    (query_error fun _ hδ => joint_iff.2 (h.track hβ hf hg ha hδ))

end TensorEngine.Programs.Measurable
