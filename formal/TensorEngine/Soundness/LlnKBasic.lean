/- Polynomially Lipschitz test functions g(p, h, h', η) of four reals: their closure rules and composition with
   `LocReg` row functions. -/
import TensorEngine.Proofs.Programs.NonSmooth.Scalar

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Limits (PseudoLipschitz)
open Programs.GenX.NonSmooth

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

lemma vec4_norm_le' {a b c e M : ℝ} (hM : 0 ≤ M) (ha : |a| ≤ M) (hb : |b| ≤ M) (hc : |c| ≤ M) (he : |e| ≤ M) :
    ‖(![a, b, c, e] : Fin 4 → ℝ)‖ ≤ M :=
  (pi_norm_le_iff_of_nonneg hM).2 fun i => by
    fin_cases i <;> simpa [Real.norm_eq_abs]

lemma PolyLip4.reg {k : ℕ} {Θ : Type*} [SeminormedAddCommGroup Θ] {θ₀ : Θ}
    {g : ℝ → ℝ → ℝ → ℝ → ℝ} (hg : PolyLip4 g) {A B C D : Θ → (Fin k → ℝ) → ℝ}
    (hA : LocReg A θ₀) (hB : LocReg B θ₀) (hC : LocReg C θ₀) (hD : LocReg D θ₀) :
    LocReg (fun θ x => g (A θ x) (B θ x) (C θ x) (D θ x)) θ₀ := by
  obtain ⟨_, _, hp⟩ := hg
  exact LocReg.comp_pl hp (F := ![A, B, C, D]) fun i => by fin_cases i <;> assumption

end TensorEngine.Soundness
