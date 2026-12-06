/- TorchLean evaluation spike (docs/research/torchlean_evaluation.md); not built by this repo. To run it inside
   TorchLean 2d148d85, prepend Mathlib's BigOperators.Field, SpecialFunctions.Exponential, Pow.Real and Real.Sqrt,
   `NN.Spec.Layers.Normalization.Core` and `NN.Spec.Core.Context.Real` imports, then our `Ops.lean` and
   `OpsReal.lean` (imports dropped), and check it with `lean` under the package environment, passing
   `--load-dynlib=.lake/build/lib/libtorchlean_tensor_cpu.so`. -/

/-! ## TorchLean's `Spec.rmsNorm` against Tensor Engine's `Ops.rmsnormGain` -/

open TorchLean Spec

namespace Spike
open TensorEngine.Ops

/-- A rank-1 TorchLean tensor from a coordinate function. -/
def vec {α : Type} [TorchLean.Storage α] {n : Nat} (x : Fin n → α) : Tensor α (.dim n .scalar) :=
  Tensor.dim fun j => Tensor.scalar (x j)

/-- A rank-1 TorchLean tensor read back as a coordinate function. -/
def coord {α : Type} [TorchLean.Storage α] {n : Nat} (t : Tensor α (.dim n .scalar)) : Fin n → α :=
  fun j => Tensor.item (Spec.get t j)

/-- TorchLean's `Spec.rmsNorm` (eps explicit) on one row: a batch of one, read back. -/
def tlRms {α : Type} [TorchLean.Storage α] [Context α] {n : Nat} (hn : 0 < n) (eps : α)
    (g x : Tensor α (.dim n .scalar)) : Tensor α (.dim n .scalar) :=
  Spec.get (Spec.rmsNorm (Tensor.dim fun _ => x) g (Nat.zero_lt_succ 0) hn eps) 0

/-! ### Float / Float32: the same inputs through both definitions -/

instance : Scalar Float32 where
  ofNat := Float32.ofNat
  sqrt := Float32.sqrt
  exp := Float32.exp
  cos := Float32.cos
  sin := Float32.sin
  tanh := Float32.tanh
  rpow := Float32.pow

/-- Deterministic test inputs: `scale * sin(0.37 j + 1.3 seed) * (1 + 0.5 cos(0.11 j seed))`. -/
def sample (seed : Nat) (n : Nat) (scale : Float) : Fin n → Float :=
  fun j =>
    let t := Float.ofNat j.val
    scale * Float.sin (0.37 * t + 1.3 * Float.ofNat seed) * (1 + 0.5 * Float.cos (0.11 * t * Float.ofNat seed))

structure Tally where
  cases : Nat := 0
  entries : Nat := 0
  bitEqual : Nat := 0
  maxUlp : Nat := 0

def ulpDist64 (a b : Float) : Nat :=
  let x := a.toBits.toNat
  let y := b.toBits.toNat
  if x ≥ y then x - y else y - x

def ulpDist32 (a b : Float32) : Nat :=
  let x := a.toBits.toNat
  let y := b.toBits.toNat
  if x ≥ y then x - y else y - x

def record (t : Tally) (entries : List (Nat × Bool)) : Tally :=
  entries.foldl (fun t (ulp, eq) =>
    { t with entries := t.entries + 1, bitEqual := t.bitEqual + (if eq then 1 else 0),
             maxUlp := max t.maxUlp ulp })
    { t with cases := t.cases + 1 }

/-- `rmsnormGain` with x / r in place of x * (1 / r): isolates the one formula difference. -/
def rmsnormDiv {α : Type} [Zero α] [Add α] [Mul α] [Div α] [Scalar α] {n : Nat} (eps : α)
    (g x : Fin n → α) : Fin n → α :=
  fun i => x i / Scalar.sqrt (meanSquare n x + eps) * g i

def widths : List Nat := [1, 2, 7, 64, 256, 1024]
def scales : List Float := [1.0, 1e-4, 1e3]
def epss : List Float := [0.0, 1e-12, 1e-6, 1e-5]

/-- Run every (n, scale, eps, seed) case in Float (binary64) and Float32 (binary32). -/
def compare : Tally × Tally × Tally := Id.run do
  let mut t64 : Tally := {}
  let mut t32 : Tally := {}
  let mut tdiv : Tally := {}
  for n in widths do
    if hn : 0 < n then
      for scale in scales do
        for eps in epss do
          for seed in [1, 2, 3] do
            let xa := (List.finRange n).toArray.map (sample seed n scale)
            let ga := (List.finRange n).toArray.map (sample (seed + 10) n 1.0)
            let x : Fin n → Float := fun i => xa[i]!
            let g : Fin n → Float := fun i => ga[i]!
            let ours := rmsnormGain eps g x
            let theirs := coord (tlRms hn eps (vec g) (vec x))
            t64 := record t64 ((List.finRange n).map fun i =>
              (ulpDist64 (theirs i) (ours i), (theirs i).toBits == (ours i).toBits))
            let div := rmsnormDiv eps g x
            tdiv := record tdiv ((List.finRange n).map fun i =>
              (ulpDist64 (theirs i) (div i), (theirs i).toBits == (div i).toBits))
            let x32 : Fin n → Float32 := fun i => (x i).toFloat32
            let g32 : Fin n → Float32 := fun i => (g i).toFloat32
            let eps32 := eps.toFloat32
            let ours32 := rmsnormGain eps32 g32 x32
            let theirs32 := coord (tlRms hn eps32 (vec g32) (vec x32))
            t32 := record t32 ((List.finRange n).map fun i =>
              (ulpDist32 (theirs32 i) (ours32 i), (theirs32 i).toBits == (ours32 i).toBits))
  return (t64, t32, tdiv)

def fmt (name : String) (t : Tally) : String :=
  s!"{name}: cases {t.cases}, entries {t.entries}, bit-equal {t.bitEqual}, max ulp {t.maxUlp}"

#eval let (a, b, c) := compare; (fmt "binary64" a, fmt "binary32" b, fmt "binary64, x / r variant" c)

/-! ### ℝ: the bridge, and an existing claim stated over TorchLean's definition -/

theorem eta_vec {α : Type} [TorchLean.Storage α] {n : Nat} (t : Tensor α (.dim n .scalar)) :
    vec (coord t) = t := by
  simp only [vec, coord, Tensor.scalar_item]
  exact Tensor.dim_unstack t

theorem sumSpec_vec {n : Nat} (v : Fin n → ℝ) :
    Tensor.sumSpec (Tensor.dim fun j => Tensor.scalar (v j)) = sumFin n v := by
  rw [Tensor.sumSpec, Tensor.foldlSpec_dim, Tensor.foldlSpec.go_zero_eq_fin_foldl]
  simp only [Tensor.foldlSpec_scalar, Fin.foldl_eq_foldl_finRange]
  rfl

theorem unstack_map2 {n : Nat} {s : Shape} (f : ℝ → ℝ → ℝ) (a b : Tensor ℝ (.dim n s)) (i : Fin n) :
    (Tensor.map2Spec f a b).unstack i = Tensor.map2Spec f (a.unstack i) (b.unstack i) :=
  Tensor.get_map2Spec a b i

theorem unstack_full {n : Nat} {s : Shape} (v : ℝ) (i : Fin n) :
    (Tensor.full (.dim n s) v).unstack i = Tensor.full s v :=
  get_full n s v i

theorem sqrt_max (v : ℝ) : MathFunctions.sqrt (max v 0) = Real.sqrt v := by
  show Real.sqrt (max v 0) = Real.sqrt v
  rcases le_total v 0 with h | h
  · rw [max_eq_right h, Real.sqrt_zero, Real.sqrt_eq_zero_of_nonpos h]
  · rw [max_eq_left h]

theorem tlRms_vec {n : Nat} (hn : 0 < n) (eps : ℝ) (g x : Fin n → ℝ) :
    coord (tlRms hn eps (vec g) (vec x)) = rmsnormGain eps g x := by
  funext i
  simp [coord, tlRms, Spec.rmsNorm, rmsnormGain, rmsnorm, meanSquare, vec, Tensor.divSpec,
    Tensor.mulSpec, Tensor.addSpec, Tensor.squareSpec, Tensor.sqrtSpec, Tensor.reduceMean,
    Tensor.reduceSum, Tensor.reduceDim, Tensor.broadcastAfterSum, Spec.Shape.rank, Spec.get,
    sumSpec_vec, unstack_map2, unstack_full, sqrt_max, div_eq_mul_inv]

/-- TorchLean's RMSNorm over ℝ is Tensor Engine's `Ops.rmsnormGain`, coordinatewise. -/
theorem tlRms_eq {n : Nat} (hn : 0 < n) (eps : ℝ) (g x : Tensor ℝ (.dim n .scalar)) :
    coord (tlRms hn eps g x) = rmsnormGain eps (coord g) (coord x) := by
  rw [← tlRms_vec hn eps, eta_vec, eta_vec]

/-- The shipped proof of `rms_norm_output_identity_holds` (Proofs/Norm.lean), its statement inlined. -/
theorem rms_norm_output_identity_ops : ∀ (n : ℕ) (eps g : ℝ) (x : Fin n → ℝ), 0 ≤ eps →
    meanSquare n (rmsnormGain eps (fun _ => g) x)
        = g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) ∧
      meanSquare n (rmsnormGain eps (fun _ => g) x) ≤ g ^ 2 := by
  intro n eps g x heps
  have hms := meanSquare_nonneg n x
  have hpos : 0 ≤ meanSquare n x + eps := by linarith
  have hR : Real.sqrt (meanSquare n x + eps) ^ 2 = meanSquare n x + eps := Real.sq_sqrt hpos
  have hout : meanSquare n (rmsnormGain eps (fun _ => g) x)
      = g ^ 2 * (meanSquare n x / (meanSquare n x + eps)) := by
    have key : ∀ i, (rmsnormGain eps (fun _ => g) x i) ^ 2
        = g ^ 2 / (meanSquare n x + eps) * x i ^ 2 := by
      intro i
      rw [rmsnormGain_apply, mul_pow, div_pow, hR]
      ring
    rw [meanSquare_eq n (rmsnormGain eps (fun _ => g) x), Finset.sum_congr rfl fun i _ => key i,
      ← Finset.mul_sum, mul_div_assoc, ← meanSquare_eq]
    ring
  refine ⟨hout, ?_⟩
  rw [hout]
  exact mul_le_of_le_one_right (sq_nonneg g) (div_le_one_of_le₀ (by linarith) hpos)

/-- `rms_norm_output_identity` (Generated/Norm.lean) stated over TorchLean's `Spec.rmsNorm` with the
    constant gain tensor `g`: the bridge plus the shipped proof. -/
theorem tl_rms_norm_output_identity : ∀ (n : ℕ) (hn : 0 < n) (eps g : ℝ) (x : Tensor ℝ (.dim n .scalar)),
    0 ≤ eps →
    meanSquare n (coord (tlRms hn eps (Tensor.full _ g) x))
        = g ^ 2 * (meanSquare n (coord x) / (meanSquare n (coord x) + eps)) ∧
      meanSquare n (coord (tlRms hn eps (Tensor.full _ g) x)) ≤ g ^ 2 := by
  intro n hn eps g x heps
  have hg : coord (Tensor.full (.dim n .scalar) g) = fun _ => g := by
    funext i
    simp [coord]
  rw [tlRms_eq, hg]
  exact rms_norm_output_identity_ops n eps g (coord x) heps

end Spike

#print axioms Spike.tl_rms_norm_output_identity
