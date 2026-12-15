/- P484 Lemma 8.1: population integrals are Lipschitz in the parameter, with the descended jet as the derivative. -/
import TensorEngine.Proofs.DyckTracking.PCancellation

open MeasureTheory ProbabilityTheory Set Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable GenX.NonSmooth VardimReal.Forward

/-- A primitive with bounded integrand is Lipschitz on the unit interval. -/
lemma primitive.lipschitz {f g : ℝ → ℝ} (h : primitive f g) {Φ : ℝ} (hg : ∀ s ∈ Icc (0 : ℝ) 1, |g s| ≤ Φ)
    {t t' : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) (ht' : t' ∈ Icc (0 : ℝ) 1) (hle : t' ≤ t) : |f t - f t'| ≤ Φ * (t - t') := by
  obtain ⟨hi, hf⟩ := h
  have hI : IntegrableOn g (Ioc 0 1) := hi
  have hsub (a b : ℝ) (ha : 0 ≤ a) (hb : b ≤ 1) : IntegrableOn g (Ioc a b) :=
    hI.mono_set (Ioc_subset_Ioc ha hb)
  have e : f t - f t' = ∫ s in Ioc t' t, g s := by
    rw [← sub_sub_sub_cancel_right (f t) (f t') (f 0), hf t ht, hf t' ht', ← Ioc_union_Ioc_eq_Ioc ht'.1 hle,
      setIntegral_union (Ioc_disjoint_Ioc_of_le le_rfl) measurableSet_Ioc (hsub 0 t' le_rfl ht'.2)
        (hsub t' t ht'.1 ht.2)]
    ring
  rw [e, ← Real.norm_eq_abs]
  have := norm_setIntegral_le_of_norm_le_const (C := Φ) (s := Ioc t' t) (f := g) (μ := volume) measure_Ioc_lt_top
    fun s hs =>
    (Real.norm_eq_abs _ ▸ hg s ⟨ht'.1.trans hs.1.le, hs.2.trans ht.2⟩)
  rw [Real.volume_real_Ioc_of_le hle] at this
  linarith

/-- A regular jet bounded by `Φ` moves by at most `p Φ d` between two parameters at sup distance `d`. -/
lemma JReg.lipschitz : ∀ {p : ℕ} {J : Jet p}, JReg J → ∀ {Φ d : ℝ}, (∀ a x, inside x → |J a x| ≤ Φ) →
    ∀ {x x' : Param p}, inside x → inside x' → (∀ i, |x i - x' i| ≤ d) →
      |J (base p) x - J (base p) x'| ≤ p * Φ * d
  | 0, J, _, Φ, d, _, x, x', _, _, _ => by
    rw [Subsingleton.elim x x']
    simp
  | p+1, J, hJ, Φ, d, hb, x, x', hx, hx', hd => by
    obtain ⟨t, x₀, rfl⟩ := exists_front x
    obtain ⟨t', x₀', rfl⟩ := exists_front x'
    obtain ⟨ht, hx₀⟩ := inside_front_iff.mp hx
    obtain ⟨ht', hx₀'⟩ := inside_front_iff.mp hx'
    have hΦ : 0 ≤ Φ := (abs_nonneg _).trans (hb (base _) 0 inside_zero)
    have hd0 : |t - t'| ≤ d := by simpa [front] using hd 0
    have hdt (i : Fin p) : |x₀ i - x₀' i| ≤ d := by simpa [front] using hd i.succ
    have e (y : Param p) (s : ℝ) : J (base (p+1)) (front s y) = slice J false s (base p) y := by
      simp [slice, front_base]
    have h1 : |slice J false t (base p) x₀ - slice J false t' (base p) x₀| ≤ Φ * d := by
      have hP := (hJ.1 x₀ hx₀).primitive
      have hg (s : ℝ) (hs : s ∈ Icc (0 : ℝ) 1) : |slice J true s (base p) x₀| ≤ Φ :=
        hb (front true (base p)) (front s x₀) (inside_front hs hx₀)
      rcases le_total t' t with hle | hle
      · exact (hP.lipschitz hg ht ht' hle).trans (mul_le_mul_of_nonneg_left
          ((le_abs_self _).trans hd0) hΦ)
      · rw [abs_sub_comm]
        exact (hP.lipschitz hg ht' ht hle).trans (mul_le_mul_of_nonneg_left
          ((le_abs_self _).trans (by rwa [abs_sub_comm] at hd0)) hΦ)
    have h2 := JReg.lipschitz (hJ.2 false t' ht') (Φ := Φ) (d := d) (fun a x hx => hb (front false a) (front t' x)
      (inside_front ht' hx)) hx₀ hx₀' hdt
    rw [e, e]
    calc |slice J false t (base p) x₀ - slice J false t' (base p) x₀'| ≤
        |slice J false t (base p) x₀ - slice J false t' (base p) x₀| +
          |slice J false t' (base p) x₀ - slice J false t' (base p) x₀'| := abs_sub_le _ _ _
      _ ≤ Φ * d + p * Φ * d := add_le_add h1 h2
      _ = (p + 1 : ℕ) * Φ * d := by push_cast; ring

section Stability

variable {ι C : Type} {M L k t : ℕ} {p : ℕ} {U : Usage C M L} {ρ : ι → ℝ} {bw : ι → ℕ → ℕ → ℝ}
  {Λ : ∀ k : ℕ, ι → Param p → Measure (Row k)} {Mn : ∀ k : ℕ, ι → Row k → Jet p} {Sd : ℕ → ι → Jet p}

/-- Lemma 8.1 (43): an integral of a parametrised test moves by `p` times the descended bound per unit of parameter. -/
theorem stability_integral (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) (q : ℕ) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ (i : ι) (A : ℝ) (w : Mask p → ℕ → ℝ) (F : Row k → Jet p), POsc A q w F →
      ∀ (x x' : Param p) (d : ℝ), inside x → inside x' → (∀ j, |x j - x' j| ≤ d) →
        |∫ u, F u (base p) x ∂Λ k i x - ∫ u, F u (base p) x' ∂Λ k i x'| ≤ p * (A * B * ρ i ^ c) * d := by
  obtain ⟨B, c, r, hB, hq⟩ := pbackward h1 (Nat.zero_le k) hs hp q
  refine ⟨B, c, hB, fun i A w F hF x x' d hx hx' hd => ?_⟩
  obtain ⟨G, v, hG, -, hpair⟩ := hq i A w F hF
  have hv (y : Param p) (hy : inside y) : ∫ u, F u (base p) y ∂Λ k i y = G Fin.elim0 (base p) y := by
    simpa [hΛ0 i y] using hpair y hy (fun _ => 1) measurable_const (PolyBounded.const 1)
  rw [hv x hx, hv x' hx']
  have hn : ‖(Fin.elim0 : Row 0)‖ = 0 := by rw [Subsingleton.elim (Fin.elim0 : Row 0) 0, norm_zero]
  exact (hG.reg _).lipschitz (fun a y hy => by simpa [hn] using hG.growth Fin.elim0 a y hy) hx hx' hd

/-- Lemma 8.1 (44): the same for the cross moment with a first use, with the read-path budget. -/
theorem stability_cross (h1 : ∀ i, 1 ≤ ρ i) (hs : ∀ j < k, PStep U ρ bw Λ Mn Sd j)
    (hp : ∀ j ≤ k, ∀ i x, inside x → IsProbabilityMeasure (Λ j i x))
    (hΛ0 : ∀ i x, Λ 0 i x = Measure.dirac Fin.elim0) (q : ℕ) :
    ∃ (B : ℝ) (c : ℕ), 0 ≤ B ∧ ∀ (i : ι) (t : ℕ), t < k → U.partners t = ∅ → ∀ (A : ℝ) (w : ℕ → ℝ)
      (F : Row k → Jet p), POsc A q (fun _ => w) F → ∀ (x x' : Param p) (d : ℝ), inside x → inside x' →
        (∀ j, |x j - x' j| ≤ d) →
        |∫ u, eg u t * F u (base p) x ∂Λ k i x - ∫ u, eg u t * F u (base p) x' ∂Λ k i x'| ≤
          p * (B * ρ i ^ c * A * wbudget (bw i) k t w) * d := by
  obtain ⟨B, c, hB, hc⟩ := pcancellation h1 hs hp hΛ0 q
  refine ⟨B, c, hB, fun i t ht hu A w F hF x x' d hx hx' hd => ?_⟩
  obtain ⟨G, hG, hv, hb⟩ := hc t ht i hu A w F hF
  rw [hv x hx, hv x' hx']
  exact hG.lipschitz hb hx hx' hd

end Stability

end TensorEngine.DyckTracking
