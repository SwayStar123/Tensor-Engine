import TensorEngine.Proofs.VardimRate.BorelTails.JointFilter
import TensorEngine.Proofs.VardimRate.BorelTails.ScaledSolve
import TensorEngine.Proofs.VardimRate.BorelTails.StageBudget

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open VardimReal.BorelTails

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {θ : ℕ → ℝ} {A : Design mat tr σ φ θ}
    {β : ℝ} {k : ℕ}

variable {B : ℝ} {d : ℕ → ℝ} {Z : Predictor k} {R X : ℕ → ℝ → ℝ}

def predictedGram (σ : ℕ → ℝ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ)
    (Z : Predictor k) (p : Multipliers) (a b : ℕ) : ℝ :=
  if a ≤ k ∧ b ≤ k then p.1 a * Z p (fun u => inp σ φ k a u * inp σ φ k b u) else 0

def predictedCross (σ : ℕ → ℝ) (φ : (j : ℕ) → (Fin j → ℝ) → ℝ)
    (Z : Predictor k) (p : Multipliers) (j a : ℕ) : ℝ :=
  if j < k ∧ a ≤ k then p.2 k * Z p (fun u => eg u j * inp σ φ k a u) else 0

variable (h : JointTests A β d B k Z) (hβ : 0 ≤ β) (hφ : ∀ a, Measurable (φ a))
    (hI : BorelTailInvariant A (.power β) (WeightedTest d B) R X k)
    (hB : StageBudget A (.power β) (WeightedTest d B) R X k)

include h hβ hφ hI hB

lemma JointTests.gram :
    let ν := limLaw mat tr σ φ θ k
    ScaledGram (jointFilter A β k) Prod.snd
      (fun q => blockGram mat tr σ φ ν (sampleGram q.1))
      (fun q => blockGram mat tr σ φ ν (predictedGram σ φ Z (A.factors q.1.1))) (popGram σ φ ν) := by
  intro ν a b
  by_cases he : cls mat tr a = cls mat tr b
  case neg =>
    simp only [blockGram,ite_eq_right he]
    exact ScaledPair.same _ tendsto_const_nhds
  simp only [blockGram,ite_eq_left he,sampleGram,sampleInput,A.ip_xin _ _ he,predictedGram]
  by_cases ha : a ≤ k
  case neg =>
    simp [ha,inp,popGram,winAvg]
    exact ScaledPair.same _ tendsto_const_nhds
  by_cases hb : b ≤ k
  case neg =>
    simp [hb,inp,popGram,winAvg]
    exact ScaledPair.same _ tendsto_const_nhds
  have hw : Tendsto (fun q : Queries A k => A.κ q.1.1 a) (jointFilter A β k) (𝓝 1) :=
    (A.gram a).comp query_profile
  have ht := h.pair hβ hI (f := fun u => inp σ φ k a u * inp σ φ k b u)
    ((measurable_inp hφ k a).mul (measurable_inp hφ k b))
    (hB.grammar a ha b hb he) ((A.adm_inp k a).mul (A.oIn_eq he ▸ A.adm_inp k b))
  simp only [ite_eq_left (And.intro ha hb)]
  simpa only [one_mul,popGram,ν,Design.factors] using (ScaledPair.same Prod.snd hw).mul ht

lemma JointTests.cross :
    let ν := limLaw mat tr σ φ θ k
    let Ξ₀ := fun j a => θ k * crossGram σ φ ν j a
    ScaledGram (jointFilter A β k) Prod.snd
      (fun q => blockCross mat tr k (sampleCross q.1) Ξ₀)
      (fun q => blockCross mat tr k (predictedCross σ φ Z (A.factors q.1.1)) Ξ₀) Ξ₀ := by
  intro ν Ξ₀ j a
  by_cases he : cls mat tr j = oppClass mat tr k ∧ cls mat tr a = cls mat tr k
  case neg =>
    simp only [blockCross,ite_eq_right he]
    exact ScaledPair.same _ tendsto_const_nhds
  simp only [blockCross,ite_eq_left he,sampleCross,sampleInput,A.ip_colOf,predictedCross]
  by_cases hj : j < k
  case neg =>
    simp [Ξ₀,crossGram,eg,hj,winAvg]
    exact ScaledPair.same _ tendsto_const_nhds
  by_cases ha : a ≤ k
  case neg =>
    simp [Ξ₀,crossGram,inp,ha,winAvg]
    exact ScaledPair.same _ tendsto_const_nhds
  have hw : Tendsto (fun q : Queries A k => (A.factors q.1.1).2 k) (jointFilter A β k) (𝓝 (θ k)) :=
    (A.dscale k ⟨j,hj,he.1⟩).comp query_profile
  have hs := h.pair hβ hI (f := fun u => eg u j * inp σ φ k a u)
    ((measurable_eg k j).mul (measurable_inp hφ k a))
    (hB.cross j hj he.1 a ha he.2)
    ((A.oOut_opp he.1 ▸ A.adm_eg k j).mul (A.oIn_eq he.2 ▸ A.adm_inp k a))
  have hre (z : A.ι) (x : ℝ) :
      A.ω z (oppClass mat tr k) * (A.ω z (cls mat tr a) * A.r z (A.oIn k) / A.N z * x) =
        (A.factors z).2 k * x := by
    simp only [Design.factors,Design.oIn,he.2]
    ring
  simp only [ite_eq_left (And.intro hj ha),hre,A.oIn_eq he.2]
  exact (ScaledPair.same Prod.snd hw).mul hs

end TensorEngine.Programs.Measurable
