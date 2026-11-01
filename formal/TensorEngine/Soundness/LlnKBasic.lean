/- Polynomially Lipschitz test functions g(p, h, h', η) of four reals: their closure rules and composition with
   `LocPoly` row functions. -/
import TensorEngine.Soundness.RatesJoint

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Limits (PseudoLipschitz)
open Programs.Training (LocPoly pd pd_nonneg)

section PolyLip

/-- A pseudo-Lipschitz function of a vector (some constant and degree). -/
def PLf {k : ℕ} (f : (Fin k → ℝ) → ℝ) : Prop := ∃ L p, PseudoLipschitz f L p

/-- g(p, h, h', η) is pseudo-Lipschitz in all four arguments. -/
def PolyLip4 (g : ℝ → ℝ → ℝ → ℝ → ℝ) : Prop := PLf fun u : Fin 4 → ℝ => g (u 0) (u 1) (u 2) (u 3)

variable {k : ℕ}

lemma lipschitzWith_abs : LipschitzWith 1 (abs : ℝ → ℝ) :=
  LipschitzWith.of_dist_le_mul fun x y => by simpa [Real.dist_eq] using abs_abs_sub_abs_le_abs_sub x y

lemma PLf.congr {f g : (Fin k → ℝ) → ℝ} (hf : PLf f) (h : ∀ u, f u = g u) : PLf g := by
  have : f = g := funext h
  exact this ▸ hf

lemma PLf.coord (a : Fin k) : PLf fun u : Fin k → ℝ => u a :=
  ⟨1, 0, fun u u' => by simpa using norm_le_pi_norm (u - u') a⟩

lemma PLf.const (c : ℝ) : PLf fun _ : Fin k → ℝ => c := ⟨0, 0, fun u u' => by simp⟩

lemma PLf.add {f g : (Fin k → ℝ) → ℝ} (hf : PLf f) (hg : PLf g) : PLf fun u => f u + g u := by
  obtain ⟨L1, p1, h1⟩ := hf
  obtain ⟨L2, p2, h2⟩ := hg
  refine ⟨|L1| + |L2|, p1 + p2, fun u u' => ?_⟩
  have hs : 1 ≤ 1 + ‖u‖ + ‖u'‖ := by linarith [norm_nonneg u, norm_nonneg u']
  have e1 : (1 + ‖u‖ + ‖u'‖) ^ p1 ≤ (1 + ‖u‖ + ‖u'‖) ^ (p1 + p2) := pow_le_pow_right₀ hs (by omega)
  have e2 : (1 + ‖u‖ + ‖u'‖) ^ p2 ≤ (1 + ‖u‖ + ‖u'‖) ^ (p1 + p2) := pow_le_pow_right₀ hs (by omega)
  have n0 := norm_nonneg (u - u')
  calc |f u + g u - (f u' + g u')| = |(f u - f u') + (g u - g u')| := by ring_nf
    _ ≤ |f u - f u'| + |g u - g u'| := abs_add_le _ _
    _ ≤ |L1| * (1 + ‖u‖ + ‖u'‖) ^ p1 * ‖u - u'‖ + |L2| * (1 + ‖u‖ + ‖u'‖) ^ p2 * ‖u - u'‖ :=
        add_le_add (h1.abs_const u u') (h2.abs_const u u')
    _ ≤ |L1| * (1 + ‖u‖ + ‖u'‖) ^ (p1 + p2) * ‖u - u'‖ + |L2| * (1 + ‖u‖ + ‖u'‖) ^ (p1 + p2) * ‖u - u'‖ := by
        gcongr
    _ = _ := by ring

lemma PLf.mul {f g : (Fin k → ℝ) → ℝ} (hf : PLf f) (hg : PLf g) : PLf fun u => f u * g u := by
  obtain ⟨L1, p1, h1⟩ := hf
  obtain ⟨L2, p2, h2⟩ := hg
  exact ⟨_, _, Programs.PseudoLipschitz.mul' h1 h2⟩

lemma PLf.comp_lip {f : (Fin k → ℝ) → ℝ} (hf : PLf f) {φ : ℝ → ℝ} {K : NNReal} (hφ : LipschitzWith K φ) :
    PLf fun u => φ (f u) := by
  obtain ⟨L, p, h⟩ := hf
  refine ⟨K * |L|, p, fun u u' => ?_⟩
  have h1 := hφ.dist_le_mul (f u) (f u')
  simp only [Real.dist_eq] at h1
  calc |φ (f u) - φ (f u')| ≤ K * |f u - f u'| := h1
    _ ≤ K * (|L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) := by
        gcongr
        exact h.abs_const u u'
    _ = _ := by ring

lemma PLf.sub {f g : (Fin k → ℝ) → ℝ} (hf : PLf f) (hg : PLf g) : PLf fun u => f u - g u :=
  (hf.add (hg.mul (PLf.const (-1)))).congr fun u => by ring

lemma PLf.sq {f : (Fin k → ℝ) → ℝ} (hf : PLf f) : PLf fun u => f u ^ 2 :=
  (hf.mul hf).congr fun u => by ring

lemma PLf.abs {f : (Fin k → ℝ) → ℝ} (hf : PLf f) : PLf fun u => |f u| :=
  hf.comp_lip (φ := _root_.abs) (K := 1) lipschitzWith_abs

end PolyLip

section Comp

variable {k T : ℕ} {θ0 : ℕ → ℝ}

lemma vec4_norm_le {a b c e c1 c2 c3 c4 M : ℝ} (h1 : 0 ≤ c1) (h2 : 0 ≤ c2) (h3 : 0 ≤ c3) (h4 : 0 ≤ c4)
    (hM : 0 ≤ M) (ha : |a| ≤ c1 * M) (hb : |b| ≤ c2 * M) (hc : |c| ≤ c3 * M) (he : |e| ≤ c4 * M) :
    ‖(![a, b, c, e] : Fin 4 → ℝ)‖ ≤ (c1 + c2 + c3 + c4) * M := by
  have m1 := mul_nonneg h1 hM
  have m2 := mul_nonneg h2 hM
  have m3 := mul_nonneg h3 hM
  have m4 := mul_nonneg h4 hM
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  fin_cases i <;> simp [Real.norm_eq_abs] <;> nlinarith

lemma vec4_norm_le' {a b c e M : ℝ} (hM : 0 ≤ M) (ha : |a| ≤ M) (hb : |b| ≤ M) (hc : |c| ≤ M) (he : |e| ≤ M) :
    ‖(![a, b, c, e] : Fin 4 → ℝ)‖ ≤ M :=
  (pi_norm_le_iff_of_nonneg hM).2 fun i => by
    fin_cases i <;> simpa [Real.norm_eq_abs]

/-- A pseudo-Lipschitz function of four `LocPoly` functions is `LocPoly`. -/
lemma LocPoly.comp4 {g : ℝ → ℝ → ℝ → ℝ → ℝ} (hg : PolyLip4 g) {A B C D : (ℕ → ℝ) → (Fin k → ℝ) → ℝ}
    (hA : LocPoly T A θ0) (hB : LocPoly T B θ0) (hC : LocPoly T C θ0) (hD : LocPoly T D θ0) :
    LocPoly T (fun θ x => g (A θ x) (B θ x) (C θ x) (D θ x)) θ0 := by
  obtain ⟨L, p, hL⟩ := hg
  obtain ⟨hAm, C1, hC1, q1, hA⟩ := hA
  obtain ⟨hBm, C2, hC2, q2, hB⟩ := hB
  obtain ⟨hCm, C3, hC3, q3, hC⟩ := hC
  obtain ⟨hDm, C4, hC4, q4, hD⟩ := hD
  have hCs0 : 0 ≤ C1 + C2 + C3 + C4 := by positivity
  refine ⟨fun θ => ?_,
    (|(fun u : Fin 4 → ℝ => g (u 0) (u 1) (u 2) (u 3)) 0| + |L|) * (1 + (C1 + C2 + C3 + C4)) ^ (p + 1)
      + |L| * (1 + 2 * (C1 + C2 + C3 + C4)) ^ p * (C1 + C2 + C3 + C4), by positivity,
    (q1 + q2 + q3 + q4) * (p + 1), fun θ θ' x h h' => ?_⟩
  · have hu : Measurable fun x => (![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ) :=
      measurable_pi_iff.2 fun i => by
        fin_cases i
        exacts [hAm θ, hBm θ, hCm θ, hDm θ]
    exact hL.continuous.measurable.comp hu
  · generalize hQ : q1 + q2 + q3 + q4 = Q
    generalize hCs : C1 + C2 + C3 + C4 = Cs at *
    generalize hG : (fun u : Fin 4 → ℝ => g (u 0) (u 1) (u 2) (u 3)) = G at *
    obtain ⟨a1, a2⟩ := hA θ θ' x h h'
    obtain ⟨b1, b2⟩ := hB θ θ' x h h'
    obtain ⟨c1, c2⟩ := hC θ θ' x h h'
    obtain ⟨d1, d2⟩ := hD θ θ' x h h'
    obtain ⟨a1', -⟩ := hA θ' θ x h' h
    obtain ⟨b1', -⟩ := hB θ' θ x h' h
    obtain ⟨c1', -⟩ := hC θ' θ x h' h
    obtain ⟨d1', -⟩ := hD θ' θ x h' h
    have hN1 : 1 ≤ 1 + ‖x‖ := by linarith [norm_nonneg x]
    generalize hN : 1 + ‖x‖ = N at *
    have hNQ : 1 ≤ N ^ Q := one_le_pow₀ hN1
    have hNQ0 : 0 ≤ N ^ Q := by positivity
    have up : ∀ q, q ≤ Q → N ^ q ≤ N ^ Q := fun q hq => pow_le_pow_right₀ hN1 hq
    have hp := pd_nonneg T θ θ'
    have lift : ∀ (c : ℝ) (q : ℕ) (v : ℝ), 0 ≤ c → q ≤ Q → |v| ≤ c * N ^ q → |v| ≤ c * N ^ Q :=
      fun c q v hc hq hv => hv.trans (mul_le_mul_of_nonneg_left (up q hq) hc)
    have lift' : ∀ (c : ℝ) (q : ℕ) (v : ℝ), 0 ≤ c → q ≤ Q → |v| ≤ c * N ^ q * pd T θ θ' →
        |v| ≤ c * (N ^ Q * pd T θ θ') := fun c q v hc hq hv => by
      rw [← mul_assoc]
      exact hv.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (up q hq) hc) hp)
    have hnu : ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ)‖ ≤ Cs * N ^ Q := by
      rw [← hCs]
      exact vec4_norm_le hC1 hC2 hC3 hC4 hNQ0 (lift C1 q1 _ hC1 (by omega) a1) (lift C2 q2 _ hC2 (by omega) b1)
        (lift C3 q3 _ hC3 (by omega) c1) (lift C4 q4 _ hC4 (by omega) d1)
    have hnu' : ‖(![A θ' x, B θ' x, C θ' x, D θ' x] : Fin 4 → ℝ)‖ ≤ Cs * N ^ Q := by
      rw [← hCs]
      exact vec4_norm_le hC1 hC2 hC3 hC4 hNQ0 (lift C1 q1 _ hC1 (by omega) a1') (lift C2 q2 _ hC2 (by omega) b1')
        (lift C3 q3 _ hC3 (by omega) c1') (lift C4 q4 _ hC4 (by omega) d1')
    have hdu : ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ) - ![A θ' x, B θ' x, C θ' x, D θ' x]‖ ≤
        Cs * (N ^ Q * pd T θ θ') := by
      have : (![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ) - ![A θ' x, B θ' x, C θ' x, D θ' x] =
          ![A θ x - A θ' x, B θ x - B θ' x, C θ x - C θ' x, D θ x - D θ' x] := by
        ext i
        fin_cases i <;> simp
      rw [this, ← hCs]
      exact vec4_norm_le hC1 hC2 hC3 hC4 (by positivity) (lift' C1 q1 _ hC1 (by omega) a2)
        (lift' C2 q2 _ hC2 (by omega) b2) (lift' C3 q3 _ hC3 (by omega) c2) (lift' C4 q4 _ hC4 (by omega) d2)
    have hpow : ∀ m : ℕ, (N ^ Q) ^ m = N ^ (Q * m) := fun m => (pow_mul N Q m).symm
    have hG1 : ∀ u, |G u| ≤ (|G 0| + |L|) * (1 + ‖u‖) ^ (p + 1) := fun u => hL.growth u
    have hGu : ∀ u, G u = g (u 0) (u 1) (u 2) (u 3) := fun u => by rw [← hG]
    have e1 : g (A θ x) (B θ x) (C θ x) (D θ x) = G ![A θ x, B θ x, C θ x, D θ x] := by
      rw [hGu]
      rfl
    have e2 : g (A θ' x) (B θ' x) (C θ' x) (D θ' x) = G ![A θ' x, B θ' x, C θ' x, D θ' x] := by
      rw [hGu]
      rfl
    beta_reduce
    rw [e1, e2]
    constructor
    · have h2 : 1 + ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ)‖ ≤ (1 + Cs) * N ^ Q := by nlinarith
      have hc : (|G 0| + |L|) * (1 + Cs) ^ (p + 1) ≤
          (|G 0| + |L|) * (1 + Cs) ^ (p + 1) + |L| * (1 + 2 * Cs) ^ p * Cs :=
        le_add_of_nonneg_right (by positivity)
      calc _ ≤ (|G 0| + |L|) * (1 + ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ)‖) ^ (p + 1) := hG1 _
        _ ≤ (|G 0| + |L|) * ((1 + Cs) * N ^ Q) ^ (p + 1) := by gcongr
        _ = (|G 0| + |L|) * (1 + Cs) ^ (p + 1) * N ^ (Q * (p + 1)) := by
          rw [mul_pow, hpow]
          ring
        _ ≤ _ := mul_le_mul_of_nonneg_right hc (by positivity)
    · have h1 := hL.abs_const (![A θ x, B θ x, C θ x, D θ x]) (![A θ' x, B θ' x, C θ' x, D θ' x])
      have h2 : 1 + ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ)‖ + ‖(![A θ' x, B θ' x, C θ' x, D θ' x] : Fin 4 → ℝ)‖
          ≤ (1 + 2 * Cs) * N ^ Q := by nlinarith
      have hc : |L| * (1 + 2 * Cs) ^ p * Cs ≤
          (|G 0| + |L|) * (1 + Cs) ^ (p + 1) + |L| * (1 + 2 * Cs) ^ p * Cs :=
        le_add_of_nonneg_left (by positivity)
      have h0 : 0 ≤ N ^ (Q * (p + 1)) * pd T θ θ' := by positivity
      have hsq : N ^ (Q * (p + 1)) = N ^ (Q * p) * N ^ Q := by
        rw [← pow_add]
        ring_nf
      calc _ ≤ |L| * (1 + ‖(![A θ x, B θ x, C θ x, D θ x] : Fin 4 → ℝ)‖ +
            ‖(![A θ' x, B θ' x, C θ' x, D θ' x] : Fin 4 → ℝ)‖) ^ p * ‖_‖ := h1
        _ ≤ |L| * ((1 + 2 * Cs) * N ^ Q) ^ p * (Cs * (N ^ Q * pd T θ θ')) := by gcongr
        _ = |L| * (1 + 2 * Cs) ^ p * Cs * (N ^ (Q * (p + 1)) * pd T θ θ') := by
            rw [mul_pow, hpow, hsq]
            ring
        _ ≤ _ * (N ^ (Q * (p + 1)) * pd T θ θ') := mul_le_mul_of_nonneg_right hc h0
        _ = _ := by ring

end Comp

section Bound

variable {r q : ℕ}

private lemma pd_extN' (θ θs : Fin r → ℝ) : pd r (extN θ) (extN θs) = ‖θ - θs‖ := by
  rw [pd]
  congr 1
  funext c
  simp [extN, c.2]

private lemma extN_fin' (θ : Fin r → ℝ) : (fun c : Fin r => extN θ c) = θ := by
  funext c
  simp [extN, c.2]

/-- A `LocPolyF` function is polynomially bounded in the row, uniformly near the limit parameter. -/
lemma LocPolyF.bound {Ψ : (Fin r → ℝ) → (Fin q → ℝ) → ℝ} {θs : Fin r → ℝ} (h : LocPolyF r Ψ θs) :
    ∃ C : ℝ, 0 ≤ C ∧ ∃ m : ℕ, ∀ θ x, ‖θ - θs‖ ≤ 1 → |Ψ θ x| ≤ C * (1 + ‖x‖) ^ m := by
  obtain ⟨-, C, hC, m, hb⟩ := h
  refine ⟨C, hC, m, fun θ x hθ => ?_⟩
  have hθ' : pd r (extN θ) (extN θs) ≤ 1 := by rwa [pd_extN']
  have h0 : pd r (extN θs) (extN θs) ≤ 1 := by
    rw [pd_extN']
    simp
  have := (hb (extN θ) (extN θs) x hθ' h0).1
  beta_reduce at this
  rwa [extN_fin'] at this

end Bound

end TensorEngine.Soundness
