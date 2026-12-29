/- TP3's Z with initial vectors (defn:Z [N:108-134] with ZInit [N:111]) for a moment-free program reading (v, g^(<k)):
   the limit row (Z^v, Z^g) as a map of ξ ~ N(0, I_(d+K)), read from the limit row of `netsor_measurable_master_rate` of
   the encoding whose first d G-vars are fresh matrices on the input 1 (`encMat`), through v = μ + √S ξ_(<d) (`encRow`).
   Proofs in `TPCor/BorelZInit.lean`. -/
import TensorEngine.Proofs.Programs.Measurable.IdentifyRow
import TensorEngine.Proofs.Programs.Initial.BPLikeDefs

open scoped MatrixOrder

noncomputable section

namespace TensorEngine.Programs.IV

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ : (k : ℕ) → (Fin (d + k) → ℝ) → ℝ) (μ : Fin d → ℝ) (S : Matrix (Fin d) (Fin d) ℝ)

/-- The encoding's limit row at horizon d + K (`Measurable.zRow`, A = √S). -/
abbrev zEnc (K : ℕ) : (Fin (d + K) → ℝ) → Fin (d + K) → ℝ :=
  Measurable.zRow (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K)

/-- TP3's Z with initial vectors: the limit row (Z^v, Z^g^(<K)). -/
def zRowV (K : ℕ) (ξ : Fin (d + K) → ℝ) : Fin (d + K) → ℝ :=
  encRow μ (CFC.sqrt S) (zEnc mat tr σ φ μ S K ξ) K

/-- TP3's Ẑ: Ẑ^v = Z^v (ZInit) for c < d, the encoding's Ẑ (`Measurable.zHat`) for the G-var c - d. -/
def zHatV (K c : ℕ) (ξ : Fin (d + K) → ℝ) : ℝ :=
  if c < d then eg (zRowV mat tr σ φ μ S K ξ) c
  else Measurable.zHat (encMat mat d) (encTr tr d) (encSig σ d) (encPhiP μ (CFC.sqrt S) φ) 1 (d + K) c ξ

/-- The input x_a = σ_a φ_a(Z^v, Z^g^(<a)) of G-var a (0 beyond the horizon). -/
def xRowV (K a : ℕ) (ξ : Fin (d + K) → ℝ) : ℝ :=
  if h : a ≤ K then σ a * φ a fun c => zRowV mat tr σ φ μ S K ξ (Fin.castLE (Nat.add_le_add_left h d) c) else 0

end TensorEngine.Programs.IV
