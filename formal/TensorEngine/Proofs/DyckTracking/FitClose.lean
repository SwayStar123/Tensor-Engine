/- The empirical average of a parametrised test is within the summed local errors of the integral of its chain at the
   matching parameter (P484 Lemma 10.1). -/
import TensorEngine.Proofs.DyckTracking.FitMatch

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {ρ : PosProfile C → ℝ} {bw : PosProfile C → ℕ → ℕ → ℝ} {Λ : ∀ k : ℕ, PosProfile C → Param p → Measure (Row k)}
  {Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p} {Sd : ℕ → PosProfile C → Jet p}

/-- At a parameter matching the sample, the empirical average of a test is the integral of the chain at that
parameter up to the local errors. -/
theorem fit_core (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) (q : ℕ) :
    ∃ (B₁ : ℝ) (c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B₁ ∧ ∀ (i : PosProfile C) (A : ℝ) (w : Mask p → ℕ → ℝ)
      (F : Row k → Jet p), POsc A q w F → ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ), G k = F ∧
        (∀ j ≤ k, POsc (A * B₁ * ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a, ∀ t < j, v j a t ≤ wbudget (bw i) k t (w a)) ∧
        ∀ (x : Sample U K R k), x.i.val = i → ∀ (a : C) (tt : ℕ → ℕ) (η : ℕ → ℝ) (z : Param p),
          inside z → Matches tt Mn Sd z x → Bounded a tt G η x →
          |emp x a (fun u => F u (base p) z) - ∫ u, F u (base p) z ∂Λ k i z| ≤ ∑ j ∈ range k, η j := by
  obtain ⟨B₁, c₁, r, hB₁, hq⟩ := pchain h1 hs q
  refine ⟨B₁, c₁, r, hB₁, fun i A w F hF => ?_⟩
  obtain ⟨G, v, hGk, hG, hv, hrel⟩ := hq i A w F hF
  refine ⟨G, v, hGk, hG, hv, fun x hxi a tt η z hz hm hb => ?_⟩
  subst hxi
  have hfit : Fits tt (fun j u => G j u (base p) z) x := fits_of_chain x (hrel z hz) hm
  have htel := telescope (a := a) tt G η hz x hfit hb
  have h0 : G 0 0 (base p) z = ∫ u, F u (base p) z ∂Λ k x.i.val z := by
    have h := chain_pair hz hs (fun j hj i' => hp j hj i' z hz) hG (hrel z hz) (ψ := fun _ : Row 0 => (1 : ℝ))
      measurable_const (PolyBounded.const 1) k (Nat.zero_le k) le_rfl
    rw [hΛ0 x.i.val z] at h
    simp only [one_mul, hGk, integral_dirac] at h
    rw [h, Subsingleton.elim (0 : Row 0) Fin.elim0]
  rw [hGk, h0] at htel
  exact htel

end TensorEngine.DyckTracking
