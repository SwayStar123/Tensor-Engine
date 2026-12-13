import TensorEngine.Proofs.Programs.Measurable.ParamError
import TensorEngine.Proofs.VardimRate.BorelTails.ScaledSolve

open Filter MeasureTheory
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable


variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
    {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}
    {β : ℝ} {k : ℕ}

open Finset

namespace ScaledGram

variable {ι : Type*} {l : Filter ι} {t : ι → ℝ} {Γ Γ' Ξ Ξ' : ι → ℕ → ℕ → ℝ}
    {g x : ℕ → ℕ → ℝ} {ν : Measure (Fin k → ℝ)} {S U : Finset ℕ}

lemma pivot (hg : ScaledGram l t Γ Γ' g) (hd : detF S g ≠ 0) (k : ℕ) :
    ScaledPair l t (fun z => qF S k (Γ z)) (fun z => qF S k (Γ' z)) (qF S k g) := by
  unfold qF
  apply ScaledPair.sub (hg k k)
  apply ScaledPair.sum
  intro j _
  apply ScaledPair.mul _ (hg j k)
  apply hg.solve hd
  exact fun i => hg i k

lemma opposite (hg : ScaledGram l t Γ Γ' g) (hx : ScaledGram l t Ξ Ξ' x)
    (hs : detF S g ≠ 0) (hu : detF U g ≠ 0) (k j : ℕ) :
    ScaledPair l t (fun z => dF S U k (Γ z) (Ξ z) j)
      (fun z => dF S U k (Γ' z) (Ξ' z) j) (dF S U k g x j) := by
  unfold dF
  apply hg.solve hu
  intro i
  apply ScaledPair.sub (hx i k)
  apply ScaledPair.sum
  intro r _
  apply ScaledPair.mul _ (hx i r)
  apply hg.solve hs
  exact fun j => hg j k

/-- Both empirical regressions differ from the moving predictor by arbitrarily small multiples of t. -/
lemma coefficients (hg : ScaledGram l t Γ Γ' g) (hx : ScaledGram l t Ξ Ξ' x)
    (hs : detF (retained mat tr σ φ ν (cls mat tr k)) g ≠ 0)
    (hu : detF (retained mat tr σ φ ν (oppClass mat tr k)) g ≠ 0) :
    Tendsto (fun z => (t z)⁻¹ • (coefF mat tr σ φ ν (Γ z) (Ξ z) - coefF mat tr σ φ ν (Γ' z) (Ξ' z)))
      l (𝓝 0) := by
  let F := fun z i => (coefF mat tr σ φ ν (Γ z) (Ξ z) i - coefF mat tr σ φ ν (Γ' z) (Ξ' z) i) / t z
  have hc : Tendsto F l (𝓝 0) := by
    refine tendsto_pi_nhds.2 fun i => ?_
    cases i with
    | inl j =>
      have h := hg.solve hs (B := fun z i => Γ z i k) (B' := fun z i => Γ' z i k)
        (b := fun i => g i k) (fun i => hg i k) j
      exact h.error
    | inr j => exact (hg.opposite hx hs hu k j).error
  have h := (PiLp.continuous_toLp 2 _).continuousAt.tendsto.comp hc
  change Tendsto _ _ (𝓝 (WithLp.toLp 2 0)) at h
  refine h.congr fun z => ?_
  ext i
  change F z i = (t z)⁻¹ * _
  exact div_eq_inv_mul _ _

end ScaledGram

end TensorEngine.Programs.Measurable
