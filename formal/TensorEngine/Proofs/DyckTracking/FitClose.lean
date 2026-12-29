/- A cube parameter that reproduces the fitted shift and scale of every prefix of a sample makes the chain of
   kernel steps fit the sample (the hypothesis `Fits` of the telescoping lemma), and the empirical average of a
   parametrised test is then within the summed local errors of the integral of its chain at that parameter
   (`Telescope.lean`). -/
import TensorEngine.Proofs.DyckTracking.Telescope

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

section Match

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K p : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- The cube parameter `z` gives every step the empirical slope and scale of the sample's prefix, as fitted at `i`. -/
def Matches (i : ι) (tt : ℕ → ℕ) (Mn : ∀ k : ℕ, ι → Row k → Jet p) (Sd : ℕ → ι → Jet p)
    (z : Param p) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => (∀ u, Mn k i u (base p) z = slopeHat x.prev (tt k) * feature U k (tt k) (thetaHat x.prev) u) ∧
      Sd k i (base p) z = scaleHat x.prev ∧ Matches i tt Mn Sd z x.prev

/-- The chain of kernel steps at a matching parameter is the empirical fitted kernel of every prefix. -/
theorem fits_of_chain {i : ι} {tt : ℕ → ℕ} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}
    {z : Param p} {G : ∀ j, Row j → Jet p} :
    ∀ {k} (x : Sample U K R k), (∀ j < k, ∀ u, G j u (base p) z =
      kernel (fun y => Mn j i y (base p) z) (Sd j i (base p) z) (fun w => G (j+1) w (base p) z) u) →
      Matches i tt Mn Sd z x → Fits tt (fun j u => G j u (base p) z) x
  | 0, _, _, _ => trivial
  | k+1, x, hrel, hm => by
    refine ⟨funext fun u => ?_, fits_of_chain x.prev (fun j hj => hrel j (hj.trans (Nat.lt_succ_self k))) hm.2.2⟩
    beta_reduce
    rw [hrel k (Nat.lt_succ_self k) u]
    simp only [smoothed, kernel, ← hm.1, ← hm.2.1]

end Match

section Close

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ} {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)}
  {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

/-- At a parameter matching the sample, the empirical average of a test is the integral of the chain at that
parameter up to the local errors. -/
theorem fit_core (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) (q : ℕ) :
    ∃ (B₁ : ℝ) (c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B₁ ∧ ∀ (i : ι) (A : ℝ) (w : Mask p → ℕ → ℝ)
      (F : Row k → Jet p), POsc A q w F → ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ), G k = F ∧
        (∀ j ≤ k, POsc (A * B₁ * ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a, ∀ t < j, v j a t ≤ wbudget (bw i) k t (w a)) ∧
        ∀ (x : Sample U K R k) (a : C) (tt : ℕ → ℕ) (η : ℕ → ℝ) (z : Param p),
          inside z → Matches i tt Mn Sd z x → Bounded a tt G η x →
          |emp x a (fun u => F u (base p) z) - ∫ u, F u (base p) z ∂Λ k i z| ≤ ∑ j ∈ range k, η j := by
  obtain ⟨B₁, c₁, r, hB₁, hq⟩ := pchain h1 hs q
  refine ⟨B₁, c₁, r, hB₁, fun i A w F hF => ?_⟩
  obtain ⟨G, v, hGk, hG, hv, hrel⟩ := hq i A w F hF
  refine ⟨G, v, hGk, hG, hv, fun x a tt η z hz hm hb => ?_⟩
  have hfit : Fits tt (fun j u => G j u (base p) z) x := fits_of_chain x (fun j hj => hrel j hj z hz) hm
  have htel := telescope (a := a) tt G η hz x hfit hb
  have h0 : G 0 0 (base p) z = ∫ u, F u (base p) z ∂Λ k i z := by
    have h := chain_pair hz hs (fun j hj i' => hp j hj i' z hz) hG (fun j hj => hrel j hj z hz)
      (ψ := fun _ : Row 0 => (1 : ℝ))
      measurable_const (PolyBounded.const 1) k (Nat.zero_le k) le_rfl
    rw [hΛ0 i z] at h
    simp only [one_mul, hGk, integral_dirac] at h
    rw [h, Subsingleton.elim (0 : Row 0) Fin.elim0]
  rw [hGk, h0] at htel
  exact htel

end Close

end TensorEngine.DyckTracking
