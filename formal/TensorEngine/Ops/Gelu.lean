/- Executable exact GELU (`torch_ops.act(x, 'gelu')` = `F.gelu`, approximate='none'), mirroring ATen's CPU kernel,
   in the conventions of `TensorEngine/Ops.lean` (generic over the scalar type, Lean core only, so the
   `primcheck_elementwise` exe links without Mathlib). Bridged to ℝ in `TensorEngine/OpsReal/Gelu.lean`; evaluated
   on Float by `PrimCheck/Elementwise.lean` and compared with torch by `tests/test_lean_differential_elementwise.py`.

   * `gelu` = x · (1/2) · (1 + erf(x · √(1/2))) (ATen's `x * 0.5 * (1 + erf(x * M_SQRT1_2))`).
   * `geluVjp` = dy · (cdf + x · pdf), cdf = (1/2)(1 + erf(x √(1/2))), pdf = (2/√π) √(1/2) (1/2) exp(x · x · (−1/2))
     (ATen's `GeluBackward`: kBeta = M_2_SQRTPI * M_SQRT1_2 * 0.5).

   The error function and π come from the class `ScalarErf`. Over ℝ (`OpsReal/Gelu.lean`) erf is the true error
   function, written through Mathlib's standard Gaussian CDF Φ (erf x = 2 Φ(√2 x) − 1), so the claims are about
   x Φ(x). On Float Lean's core has no erf, so `floatErf` below computes it:
   * |t| < 1: the Maclaurin series erf t = (2/√π) Σ_{n<40} (−1)ⁿ t^(2n+1) / (n! (2n+1)) (terms a_n = −a_{n−1} t²/n;
     the neglected tail is below 1e-40 here, and the alternating terms grow at most by e^{t²} < e);
   * 1 ≤ |t| < 6: erf t = 1 − erfc t with Laplace's continued fraction
     erfc t = e^{−t²}/√π · 1/(t + (1/2)/(t + 1/(t + (3/2)/(t + 2/(t + ...))))), evaluated bottom-up from depth 300
     (converged to double precision for t ≥ 1; erfc t < 0.16 there, so the rounding of e^{−t²} costs < 1e-16);
   * |t| ≥ 6: ±1 (erfc 6 ≈ 2e-17 is below half an ulp of 1, so ±1 is the correctly rounded value);
   odd in t. Accuracy (validated numerically only, like Float's exp): ≤ 6 ulp of erf over [−7, 7] against mpmath in a
   Python emulation of this algorithm (worst in the series branch near t ≈ 0.91, where the alternating terms cancel);
   the Float `gelu` / `geluVjp` agree with 40-digit x Φ(x) / Φ(x) + x φ(x) within ~4e-16
   (`test_gelu_against_high_precision`) and with torch within ~2e-16 (`test_gelu_dense`, both in
   tests/test_lean_differential_elementwise.py). The same algorithm over ℝ is proved within 5e-17 of the real erf for
   every x (`Proofs/ErfBridge`, claims `erf_bridge_*`: it is written once generically and is `floatErf` at Float by
   `rfl`); what stays numerical is the Float rounding of its operations, exactly as for every other op. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

/-- The error function and π, for the scalar types the ops are instantiated at (`Float` here, `ℝ` in
    `OpsReal/Gelu.lean`). -/
class ScalarErf (α : Type) where
  pi : α
  erf : α → α

/-- π as a double (`M_PI`). -/
def floatPi : Float := 3.141592653589793

/-- Σ_{n<40} (−1)ⁿ t^(2n+1) / (n! (2n+1)), term by term: a_0 = t, a_n = −a_{n−1} t² / n, adding a_n / (2n+1). -/
def erfTaylorSum (t : Float) : Float := Id.run do
  let t2 := t * t
  let mut a := t
  let mut s := t
  for n in [1:40] do
    let k := n.toFloat
    a := -a * t2 / k
    s := s + a / (2 * k + 1)
  return s

/-- The continued fraction t + (1/2)/(t + 1/(t + (3/2)/(t + ...))), evaluated bottom-up from depth 300:
    erfc t = e^{−t²} / √π / (this), t > 0. -/
def erfcContFrac (t : Float) : Float := Id.run do
  let mut f := t
  for i in [0:300] do
    let k := (300 - i).toFloat
    f := t + k / 2 / f
  return f

/-- The error function on Float (see the module doc for the method and its accuracy). -/
def floatErf (x : Float) : Float :=
  if x.isNaN then x else
  let t := x.abs
  let r :=
    if t < 1 then 2 / Float.sqrt floatPi * erfTaylorSum t
    else if t < 6 then 1 - Float.exp (-(t * t)) / Float.sqrt floatPi / erfcContFrac t
    else 1
  if x < 0 then -r else r

instance : ScalarErf Float where
  pi := floatPi
  erf := floatErf

variable {α : Type}

/-- `F.gelu` (exact, ATen's formula): x · (1/2) · (1 + erf(x · √(1/2))). -/
def gelu [One α] [Add α] [Mul α] [Div α] [Scalar α] [ScalarErf α] (x : α) : α :=
  x * (1 / Scalar.ofNat 2) * (1 + ScalarErf.erf (x * Scalar.sqrt (1 / Scalar.ofNat 2)))

/-- Backward of `gelu` (ATen's `GeluBackward`): dy · (cdf + x · pdf), cdf = (1/2)(1 + erf(x √(1/2))),
    pdf = (2/√π) · √(1/2) · (1/2) · exp(x · x · (−1/2)). -/
def geluVjp [One α] [Add α] [Mul α] [Div α] [Neg α] [Scalar α] [ScalarErf α] (dy x : α) : α :=
  dy * ((1 / Scalar.ofNat 2) * (1 + ScalarErf.erf (x * Scalar.sqrt (1 / Scalar.ofNat 2))) +
    x * (Scalar.ofNat 2 / Scalar.sqrt ScalarErf.pi * Scalar.sqrt (1 / Scalar.ofNat 2) * (1 / Scalar.ofNat 2) *
      Scalar.exp (x * x * -(1 / Scalar.ofNat 2))))

end TensorEngine.Ops
