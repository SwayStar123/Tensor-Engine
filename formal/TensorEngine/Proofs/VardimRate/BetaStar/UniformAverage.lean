import TensorEngine.Proofs.VardimRate.BetaStar.GateObservables
import TensorEngine.Proofs.VardimRate.BetaStar.NetBound

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- A single family of controlled observables obeys a width-uniform sample-mean bound. -/
theorem uniformObservable_rate (p q : ℕ) (hp : P.Valid p q) {R β K : ℝ} (hK : 0 ≤ K)
    (c : C) (r : ℕ) (hr : 0 < r) (hβ : β ≤ min 1 (2/(r:ℝ)))
    (F : P.Params → (Fin P.T → ℝ) → ℝ) (H : P.ObservableControl K r F)
    (δ : ℝ) (hδ : 0 < δ) (hδ₁ : δ ≤ 1) :
    P.EventRate R β (fun n => {x | ∃ θ : P.Params, θ.Bounded K ∧
      δ < |P.rowAverage n x c (F θ)-P.rowMean c (F θ)|}) := by
  have h := P.uniform_scaled_rate p q hp (R := R) hK c hr hβ H (fun _ => 1) (fun _ => δ)
  simp only [one_mul] at h
  apply h
  intro L hL
  let ε := δ / (2 * L)
  have hε : 0 < ε := div_pos hδ (by positivity)
  obtain ⟨A,hA,b,hb,N,hconc⟩ := P.gaussian_average_balanced (R := R) c hr hβ H.growth (δ/2)
    (by positivity) (by linarith)
  refine ⟨(2*K/ε+2)^(2*P.T^2+P.T)*A,by positivity,b,hb,N,?_⟩
  intro n hn hN
  refine ⟨ε,hε,δ/2,A*Real.exp (-(b*(minDim n:ℝ)^β)),zero_le_one,?_,by positivity,
    (mul_assoc _ _ _).ge,hconc n hn hN⟩
  have he : L * ε = δ / 2 := by
    unfold ε
    field_simp
  rw [he, add_halves]

/-- Uniform sample means via finite parameter nets. -/
theorem uniformAverage_probability (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R K : ℝ) (hR : 1 ≤ R) (hK : 0 < K) :
    let β := exponent P.depth p (P.outDegree p q)
    ∃ M₀ > (0 : ℝ), ∀ M ≥ M₀, ∀ δ c₀ : ℝ, 0 < δ → δ ≤ 1 → 0 < c₀ → c₀ ≤ 1 →
      P.EventRate R β (fun n => {x | ¬ P.UniformAverageGood n x p q K M δ
        (c₀ * (minDim n : ℝ) ^ β)}) := by
  let D := P.depth
  let β := exponent D p (P.outDegree p q)
  let r₁ := P.gramDegree p
  let r₂ := P.outputDegree p q
  let r := max r₁ r₂
  have h₁ : 0 < r₁ := by
    unfold r₁ gramDegree
    positivity
  have h₂ : 0 < r₂ := by
    unfold r₂ outputDegree
    positivity
  have hmax : 0 < r := h₁.trans_le (le_max_left _ _)
  obtain ⟨hβ₁,hβ₂,hβ⟩ := P.envelope_exponents p q
  refine ⟨1,zero_lt_one,?_⟩
  intro M hM δ c₀ hδ hδ₁ _
  intro _
  classical
  let I := Fin P.T × Fin P.T
  let J := {t : Fin P.T // P.keptMoment t}
  let G (u : I) := fun θ z => P.rowH θ z u.1 * P.rowH θ z u.2
  let E (u : I) (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x (P.spec.inputClass u.2) (G u θ)-P.rowMean (P.spec.inputClass u.2) (G u θ)|}
  let T (u : J) := fun θ z => P.rowMoment θ z u
  let F (u : J) (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x (P.spec.momentClass u) (T u θ)-P.rowMean (P.spec.momentClass u) (T u θ)|}
  let U (n : C → ℕ) : Set (P.Sample n) := {x | ∃ θ : P.Params, θ.Bounded K ∧
    δ < |P.rowAverage n x P.testClass (P.rowTest θ)-P.rowMean P.testClass (P.rowTest θ)|}
  have hE (u : I) : P.EventRate R β (E u) := by
    obtain ⟨Ha⟩ := P.hObservable p q hp K hK u.1
    obtain ⟨Hb⟩ := P.hObservable p q hp K hK u.2
    have hC : P.ObservableControl K r₁ (G u) := by
      simpa only [r₁,gramDegree,two_mul,G] using Ha.mul P Hb
    exact P.uniformObservable_rate p q hp hK.le _ r₁ h₁ hβ₁ _ hC δ hδ hδ₁
  have hF (u : J) : P.EventRate R β (F u) := by
    obtain ⟨hC⟩ := P.momentObservable p q hp K hK (u : Fin P.T) u.property
    exact P.uniformObservable_rate p q hp hK.le _ r hmax hβ _ hC δ hδ hδ₁
  have hU : P.EventRate R β U := by
    obtain ⟨hC⟩ := P.testObservable p q hp K hK
    exact P.uniformObservable_rate p q hp hK.le _ r₂ h₂ hβ₂ _ hC δ hδ hδ₁
  have hEF := P.eventRate_union (P.eventRate_finite_union univ E (fun i _ => hE i))
    (P.eventRate_finite_union univ F (fun i _ => hF i))
  refine P.eventRate_mono (P.eventRate_union hEF hU) fun n x hx => ?_
  by_contra Hx
  apply hx
  constructor
  · intro θ hθ t j hj
    apply le_of_not_gt
    intro hh
    have hh' : x ∈ E (j,t) n := ⟨θ,hθ,hh⟩
    exact Hx (Or.inl (Or.inl (Set.mem_iUnion.2 ⟨(j,t),Set.mem_iUnion.2 ⟨mem_univ _,hh'⟩⟩)))
  · intro θ hθ t ht
    apply le_of_not_gt
    intro hh
    have hh' : x ∈ F ⟨t,ht⟩ n := ⟨θ,hθ,hh⟩
    exact Hx (Or.inl (Or.inr (Set.mem_iUnion.2 ⟨⟨t,ht⟩,Set.mem_iUnion.2 ⟨mem_univ _,hh'⟩⟩)))
  · intro θ hθ
    apply le_of_not_gt
    intro hh
    exact Hx (Or.inr (show x ∈ U n from ⟨θ,hθ,hh⟩))

end TensorEngine.VardimReal.BetaStar.Program
