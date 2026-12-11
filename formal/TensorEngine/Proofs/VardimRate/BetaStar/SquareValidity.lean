-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.Witnesses

open Finset

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The joint sup norm controls a scalar gate applied to one coordinate. -/
theorem coordinate_pl {k p : ℕ} {f : ℝ → ℝ} {L : ℝ} (hL : 0 ≤ L)
    (hf : Limits.PLn f L p) (i : Fin k) :
    Limits.PseudoLipschitz (fun v : Fin k → ℝ => f (v i)) L p := by
  intro u v
  have hu := norm_le_pi_norm u i
  have hv := norm_le_pi_norm v i
  have huv := norm_le_pi_norm (u-v) i
  have he : ‖u i-v i‖ ≤ ‖u-v‖ := by simpa only [Pi.sub_apply] using huv
  refine (hf (u i) (v i)).trans ?_
  exact mul_le_mul
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (by linarith only [hu,hv]) _) hL) he (norm_nonneg _) (by positivity)

/-- Constant rows obey any PL degree with a nonnegative constant. -/
theorem constant_pl {k p : ℕ} {L : ℝ} (hL : 0 ≤ L) (a : ℝ) :
    Limits.PseudoLipschitz (fun _ : Fin k → ℝ => a) L p := by
  intro u v
  simp only [sub_self, abs_zero]
  positivity

/-- Shared well-formedness proof for square witness encodings. -/
theorem square_valid {C : Type} (c : C) (D p q : ℕ) (key : ℕ → ℕ) (tr : ℕ → Bool)
    (reads : ℕ → Finset ℕ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)
    (j : ℕ) (hj : j < D) (f : ℝ → ℝ) (terminal : Bool) (scalarTest : ℝ → ℝ)
    {L L' : ℝ} (hL : 0 ≤ L) (hL' : 0 ≤ L')
    (hcausal : ∀ k < D+1, ∀ s ∈ reads k, s < k ∧ s < D)
    (hdep : ∀ k < D, ∀ u u', (∀ i : Fin k, i.val ∈ reads k → u i = u' i) → φ k u = φ k u')
    (hφ : ∀ k < D, Limits.PseudoLipschitz (φ k) L p)
    (hfm : terminal = true → Limits.PLn f L p)
    (hft : terminal = false → Limits.PLn f L' q)
    (hs : terminal = true → Limits.PLn scalarTest L' q) :
    (square c D key tr reads φ j f terminal scalarTest).Valid p q := by
  have hj' : j < D+1 := by omega
  constructor
  · intro k hk
    exact (mem_range.mp hk).trans (Nat.lt_succ_self D)
  · intro k hk μ μ' u u' hm hu
    by_cases h : k < D
    · simp only [square, if_pos h, one_mul]
      exact hdep k h u u' hu
    · simp [square, h]
  · intro k hk μ μ' u u' hm hu
    by_cases h : terminal = true ∧ k = D
    · obtain ⟨hT,rfl⟩ := h
      have he := hu ⟨j,hj⟩ (by simp [square,hT])
      simpa [square,hT,readAt,hj] using congrArg f he
    · simp [square,h]
  · intro μ μ' u u' hm hu
    cases hb : terminal
    · have he := hu ⟨j,hj'⟩ (by simp [square,hb])
      change f (readAt (fun i : Fin (D+1) => Fin.append μ u (Fin.natAdd (D+1) i)) j) =
        f (readAt (fun i : Fin (D+1) => Fin.append μ' u' (Fin.natAdd (D+1) i)) j)
      have he₁ : Fin.append μ u (Fin.natAdd (D+1) ⟨j,hj'⟩) = u ⟨j,hj'⟩ :=
        Fin.append_right μ u ⟨j,hj'⟩
      have he₂ : Fin.append μ' u' (Fin.natAdd (D+1) ⟨j,hj'⟩) = u' ⟨j,hj'⟩ :=
        Fin.append_right μ' u' ⟨j,hj'⟩
      rw [readAt,readAt,dif_pos hj',dif_pos hj']
      exact congrArg f (he₁.trans (he.trans he₂.symm))
    · have he := hm (Fin.last D) (by simp [square,hb])
      change scalarTest (Fin.append μ u (Fin.castAdd (D+1) (Fin.last D))) =
        scalarTest (Fin.append μ' u' (Fin.castAdd (D+1) (Fin.last D)))
      exact congrArg scalarTest ((Fin.append_left μ u (Fin.last D)).trans
        (he.trans (Fin.append_left μ' u' (Fin.last D)).symm))
  · intro k hk s h
    obtain ⟨hks,hDs⟩ := hcausal k hk s h
    exact ⟨mem_range.mpr hDs,hks,by simp [square, Spec.inputClass, Spec.outputClass]⟩
  · intro k hk s h
    by_cases h' : terminal = true ∧ k = D
    · obtain ⟨hT,rfl⟩ := h'
      have hs' : s = j := by simpa [square,hT] using h
      exact ⟨mem_range.mpr (by omega), by omega, by simp [square,Spec.outputClass]⟩
    · simp [square,h'] at h
  · intro s h
    cases hb : terminal
    · have hs' : s = j := by simpa [square,hb] using h
      exact ⟨mem_range.mpr (by omega), by simp [square,Spec.outputClass]⟩
    · simp [square,hb] at h
  · intro k hk j h
    simp [square] at h
  · intro k hk j h
    simp [square] at h
  · intro b h
    cases hb : terminal
    · simp [square,hb] at h
    · have hb' : b = D := by simpa [square,hb] using h
      change b < D+1
      omega
  · intro k hk h μ u
    have hk' : ¬ k < D := fun h' => h (mem_range.mpr h')
    simp [square,hk']
  · refine ⟨L,hL,?_ ,?_⟩
    · intro k hk
      by_cases h : k < D
      · simpa only [square, if_pos h, one_mul] using pseudoLipschitz_comp_natAdd (hφ k h) hL
      · simpa only [square, if_neg h, one_mul] using constant_pl (p := p) hL 0
    · intro k hk
      by_cases h : terminal = true ∧ k = D
      · obtain ⟨hT,hkD⟩ := h
        subst k
        simpa [square,hT,readAt,hj] using coordinate_pl hL (hfm hT) (Fin.natAdd D ⟨j,hj⟩)
      · simpa [square,h] using constant_pl (p := p) hL 0
  · refine ⟨L',hL',?_⟩
    cases hb : terminal
    · simpa only [square, hb, Bool.false_eq_true, if_false, readAt, dite_eq_left hj'] using
        coordinate_pl hL' (hft hb) (Fin.natAdd (D+1) ⟨j,hj'⟩)
    · simpa only [square, hb, if_true] using coordinate_pl hL' (hs hb)
        (Fin.castAdd (D+1) (Fin.last D))

/-- For the square encoding, only the optional last-output moment changes the output label. -/
theorem square_outDegree {C : Type} (c : C) (D p q : ℕ)
    (key : ℕ → ℕ) (tr : ℕ → Bool) (reads : ℕ → Finset ℕ)
    (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (f : ℝ → ℝ) (terminal : Bool)
    (scalarTest : ℝ → ℝ) (hD : 1 ≤ D) :
    (square c D key tr reads φ (D-1) f terminal scalarTest).outDegree p q =
      if terminal then max q p else q := by
  let P := square c D key tr reads φ (D-1) f terminal scalarTest
  have hlive : P.liveMoments = P.testReads.scalar := by
    have hstep (S : Finset ℕ) (j : ℕ) :
        (if j ∈ S then S ∪ (P.momentReads j).scalar else S) = S := by
      simp [P, square]
    unfold Program.liveMoments
    simp_rw [hstep]
    induction (List.range P.T).reverse with
    | nil => rfl
    | cons j l ih => exact ih
  rw [show square c D key tr reads φ (D-1) f terminal scalarTest = P from rfl,
    Program.outDegree, hlive]
  cases hb : terminal
  · simp [P, square, hb]
  · have h : ∃ j ∈ P.testReads.scalar, ∃ t ∈ P.steps, (∀ s ∈ P.steps, s ≤ t) ∧
        t ∈ (P.momentReads j).vec := by
      refine ⟨D, by simp [P,square,hb], D-1, ?_, ?_, ?_⟩
      · exact mem_range.mpr (by omega)
      · intro j hj
        have := mem_range.mp hj
        omega
      · simp [P,square,hb]
    simp [h,hb]

end TensorEngine.VardimReal.BetaStar
