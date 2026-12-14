/- One test of the fitted chain: the empirical average of a parametrised test of one class is the chain integral up to
   the summed local floors and leverage gaps, and moves with the parameter by the stability bounds. -/
import TensorEngine.Proofs.DyckTracking.FitClose
import TensorEngine.Proofs.DyckTracking.ChainReads
import TensorEngine.Proofs.DyckTracking.LocalGood
import TensorEngine.Proofs.DyckTracking.Stability

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p : ℕ} {R : WithTop ℝ} {U : Usage C M}
  {ρ : PosProfile C → ℝ} {bw : PosProfile C → ℕ → ℕ → ℝ} {Λ : ∀ k : ℕ, PosProfile C → Param p → Measure (Row k)}
  {Mn : ∀ k : ℕ, PosProfile C → Row k → Jet p} {Sd : ℕ → PosProfile C → Jet p}

/-- A parametrised test with zero weights off the class `a` reads chain levels of that class, and its empirical average
is the chain integral at the matching parameter up to the local errors of the good local events. -/
theorem test_core (ha : Admissible U K) (hkK : k ≤ K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j))
    (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0)
    (hcls : ∀ i k' j, 0 < bw i k' j → U.skeleton.outputClass j = U.skeleton.outputClass k') (q : ℕ) (a : C) :
    ∃ (B₁ : ℝ) (c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B₁ ∧ ∀ (i : PosProfile C) (A : ℝ) (w : Mask p → ℕ → ℝ)
      (F : Row k → Jet p), POsc A q w F → (∀ a' j, j < k → U.skeleton.outputClass j ≠ a → w a' j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ), G k = F ∧
        (∀ j ≤ k, POsc (A * B₁ * ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = i → ∀ (thr ε : ℕ → ℝ) (z : Param p), inside z → Matches tt Mn Sd z x →
          LocalGood a tt G thr ε x → (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (fun u => F u (base p) z) - ∫ u, F u (base p) z ∂Λ k i z| ≤ ∑ j ∈ range k, (thr j + ε j) := by
  obtain ⟨B₁, c₁, r, hB₁, H⟩ := fit_core (K := K) (R := R) h1 hs hp hΛ0 q
  refine ⟨B₁, c₁, r, hB₁, fun i A w F hF hw => ?_⟩
  obtain ⟨G, v, hGk, hG, hv, hX⟩ := H i A w F hF
  have hR := chain_reads (U := U) (fun k' hk' j => steps_nonneg hs i k' hk' j) (fun k' hk' j hj => hcls i k' j hj)
    hG hv hw
  exact ⟨G, v, hGk, hG, hR, fun x hxi thr ε z hz hm hgood hη =>
    hX x hxi a tt (fun j => thr j + ε j) z hz hm (Bounded.of_good hkK ha htt (fun j hj => (hG j hj).toPFam) hR hη x le_rfl hgood)⟩

/-- The test of class `a` with weights zero off the class, at a parameter near the matching one. -/
theorem test_close (ha : Admissible U K) (hkK : k ≤ K) {tt : ℕ → ℕ} (htt : ∀ j < K, Link U j (tt j))
    (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0)
    (hcls : ∀ i k' j, 0 < bw i k' j → U.skeleton.outputClass j = U.skeleton.outputClass k') (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (i : PosProfile C) (A : ℝ) (w : Mask p → ℕ → ℝ)
      (F : Row k → Jet p), POsc A q w F → (∀ a' j, j < k → U.skeleton.outputClass j ≠ a → w a' j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ), G k = F ∧
        (∀ j ≤ k, POsc (A * B₁ * ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = i → ∀ (thr ε : ℕ → ℝ) (z z' : Param p) (d : ℝ),
          inside z → inside z' → Matches tt Mn Sd z x → (∀ j, |z j - z' j| ≤ d) → LocalGood a tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (fun u => F u (base p) z) - ∫ u, F u (base p) z' ∂Λ k i z'| ≤
            ∑ j ∈ range k, (thr j + ε j) + p * (A * B * ρ i ^ c) * d := by
  obtain ⟨B₁, c₁, r, hB₁, H⟩ := test_core (R := R) ha hkK htt h1 hs hp hΛ0 hcls q a
  obtain ⟨B, c, hB, hst⟩ := stability_integral h1 hs hp hΛ0 q
  refine ⟨B, B₁, c, c₁, r, hB, hB₁, fun i A w F hF hw => ?_⟩
  obtain ⟨G, v, hGk, hG, hR, hX⟩ := H i A w F hF hw
  refine ⟨G, v, hGk, hG, hR, fun x hxi thr ε z z' d hz hz' hm hd hgood hη => ?_⟩
  calc _ ≤ |emp x a (fun u => F u (base p) z) - ∫ u, F u (base p) z ∂Λ k i z| +
        |∫ u, F u (base p) z ∂Λ k i z - ∫ u, F u (base p) z' ∂Λ k i z'| := abs_sub_le _ _ _
    _ ≤ _ := add_le_add (hX x hxi thr ε z hz hm hgood hη) (hst i A w F hF z z' d hz hz' hd)

end TensorEngine.DyckTracking
