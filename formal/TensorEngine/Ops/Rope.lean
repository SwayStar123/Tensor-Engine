/- Executable RoPE, mirroring `torch_ops.rope` (same conventions as `TensorEngine/Ops.lean`: generic over the scalar
   type, Lean core only). Rotate-half layout (first half x1, second half x2): out = [x1 cos - x2 sin, x1 sin + x2 cos],
   or its transpose [x1 cos + x2 sin, -x1 sin + x2 cos] when inverse, with angle_i = (t * scale) * freq_i; the default
   freq_i = base^(-(2 i) / d), d = h + h, as torch computes it (`-arange(0, d, 2) / d`), or any frequency buffer.
   Bridged to ℝ in `TensorEngine/OpsReal/Rope.lean`; evaluated on Float by `primcheck` and compared with torch_ops by
   `tests/test_lean_differential.py`. -/
import TensorEngine.Ops

namespace TensorEngine.Ops

variable {α : Type}

/-- RoPE's default inverse frequency of pair i, base^(-(2 i) / d) with d = h + h. -/
def ropeInvFreq [Neg α] [Div α] [Scalar α] (base : α) (h : Nat) (i : Fin h) : α :=
  Scalar.rpow base (-(Scalar.ofNat (2 * i.val)) / Scalar.ofNat (h + h))

/-- RoPE angle of pair i at position t: (t * scale) * freq_i (`torch_ops.rope_angles`). -/
def ropeAngle [Mul α] [Scalar α] {h : Nat} (freq : Fin h → α) (scale : α) (t : Nat) (i : Fin h) : α :=
  Scalar.ofNat t * scale * freq i

/-- `torch_ops.rope` at position t (rotate-half) with inverse frequencies `freq` and position scale `scale`:
    [x1 cos - x2 sin, x1 sin + x2 cos], or its transpose [x1 cos + x2 sin, -x1 sin + x2 cos] when `inverse`. -/
def rope [Add α] [Sub α] [Mul α] [Neg α] [Scalar α] {h : Nat} (freq : Fin h → α) (scale : α) (inverse : Bool)
    (t : Nat) (x : Fin (h + h) → α) : Fin (h + h) → α :=
  if inverse then
    Fin.addCases (motive := fun _ => α)
      (fun i => x (Fin.castAdd h i) * Scalar.cos (ropeAngle freq scale t i)
        + x (Fin.natAdd h i) * Scalar.sin (ropeAngle freq scale t i))
      (fun i => -x (Fin.castAdd h i) * Scalar.sin (ropeAngle freq scale t i)
        + x (Fin.natAdd h i) * Scalar.cos (ropeAngle freq scale t i))
  else
    Fin.addCases (motive := fun _ => α)
      (fun i => x (Fin.castAdd h i) * Scalar.cos (ropeAngle freq scale t i)
        - x (Fin.natAdd h i) * Scalar.sin (ropeAngle freq scale t i))
      (fun i => x (Fin.castAdd h i) * Scalar.sin (ropeAngle freq scale t i)
        + x (Fin.natAdd h i) * Scalar.cos (ropeAngle freq scale t i))

end TensorEngine.Ops
