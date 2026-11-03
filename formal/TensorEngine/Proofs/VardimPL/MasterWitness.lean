/- p7c §9 witnesses of the pseudo-Lipschitz real-ratio master theorem at the irrational ratios (√2, 1): the
   SwiGLU-type program and its GEGLU-type twin (same wiring, GELU(a)·b), both pseudo-Lipschitz and not Lipschitz,
   with product tests. -/
import TensorEngine.Proofs.Gelu.Pointwise
import TensorEngine.Proofs.VardimPL.Master
import TensorEngine.Proofs.VardimPL.Witness

open Filter Topology

noncomputable section

namespace TensorEngine.VardimReal

open Programs Ops

/-- The GEGLU nonlinearity: `swigluGate` with GELU in place of SiLU. -/
def gegluGate : (k : ℕ) → (Fin k → ℝ) → ℝ
  | 0, _ => 1
  | 1, _ => 1
  | 2, u => gelu (u 0) * u 1
  | 3, u => gelu (u 0) * u 1
  | _ + 4, u => gelu (u 3) * u 3

/-- The SwiGLU-type wiring (`swigluSpec_classes`) with the GEGLU nonlinearity. -/
def gegluSpec : Spec Bool := { swigluSpec with φ := fun k _ u => gegluGate k u }

/-- The product gate reading coordinates `a, b` is pseudo-Lipschitz with `L = 2`, degree 1. -/
private theorem gelu_gate_pl {m : ℕ} (a b : Fin m) (u v : Fin m → ℝ) :
    |gelu (u a) * u b - gelu (v a) * v b| ≤ 2 * (1 + ‖u‖ + ‖v‖) * ‖u - v‖ := by
  have hu : |u a| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u a
  have hv : |v b| ≤ ‖v‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v b
  have ha : |u a - v a| ≤ ‖u - v‖ := norm_le_pi_norm (u - v) a
  have hb : |u b - v b| ≤ ‖u - v‖ := norm_le_pi_norm (u - v) b
  have hg := Gelu.abs_gelu_le (u a)
  have hl := Gelu.gelu_lipschitz (u a) (v a)
  have h : |gelu (u a) * u b - gelu (v a) * v b| ≤ |u a| * |u b - v b| + 5 / 4 * |v b| * |u a - v a| := by
    rw [show gelu (u a) * u b - gelu (v a) * v b = gelu (u a) * (u b - v b) + v b * (gelu (u a) - gelu (v a))
      by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    nlinarith [abs_nonneg (u b - v b), abs_nonneg (v b)]
  nlinarith [mul_le_mul hu hb (abs_nonneg _) (norm_nonneg u), mul_le_mul hv ha (abs_nonneg _) (norm_nonneg v),
    norm_nonneg (u - v), norm_nonneg u, norm_nonneg v, abs_nonneg (v b), abs_nonneg (u a - v a)]

/-- The GEGLU program is pseudo-Lipschitz with `L = 2`, degree 1. -/
theorem gegluSpec_pl : PLProgram gegluSpec 5 2 1 := by
  refine ⟨by norm_num, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩
  simp only [gegluSpec, swigluSpec, one_mul, pow_one]
  match k, u, v with
  | 0, _, _ | 1, _, _ =>
    simp only [gegluGate, sub_self, abs_zero]
    positivity
  | 2, u, v => exact gelu_gate_pl 0 1 u v
  | 3, u, v => exact gelu_gate_pl 0 1 u v
  | m + 4, u, v => exact gelu_gate_pl 3 3 u v

/-- The GEGLU program is not Lipschitz for any constant: at `h²`, `u = (t, 1)`, `v = (t, 0)` have gap
    `GELU t = t Φ(t) ≥ t / 2` at `ℓ¹` distance 1. -/
theorem gegluSpec_not_lipschitz (L : ℝ) : ¬ LipschitzProgram gegluSpec 5 L := by
  intro P
  have h := P.lipschitz 2 (by norm_num) ![2 * L + 2, 1] ![2 * L + 2, 0]
  simp [gegluSpec, swigluSpec, gegluGate, Fin.sum_univ_two] at h
  have hΦ : 1 / 2 ≤ normCdf (2 * L + 2) := by
    rw [← Gelu.normCdf_zero]
    exact Gelu.strictMono_normCdf.monotone (by linarith [P.L_nonneg])
  have := Gelu.gelu_eq (2 * L + 2)
  nlinarith [le_abs_self (gelu (2 * L + 2)), P.L_nonneg]

#print axioms gegluSpec_pl
#print axioms gegluSpec_not_lipschitz

end TensorEngine.VardimReal
