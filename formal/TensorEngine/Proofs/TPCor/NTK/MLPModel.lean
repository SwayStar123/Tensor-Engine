import TensorEngine.Proofs.CLT.GramLaw
import TensorEngine.Proofs.CLT.GaussianMixture
import TensorEngine.Proofs.Programs.Training.Defs

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs

/-- L additional hidden layers after the input embedding, with one trainable bias per hidden unit. -/
abbrev Param (L d n : ℕ) :=
  (Fin n × Fin d) ⊕ (Idx L n ⊕ ((Fin (L + 1) × Fin n) ⊕ Fin n))

variable {L d b n : ℕ}

def weight (w : Param L d n → ℝ) (s : ℕ) (i j : Fin n) : ℝ :=
  if h : s < L then w (.inr (.inl (⟨s,h⟩, i, j))) else 0

def bias (w : Param L d n → ℝ) (s : ℕ) (i : Fin n) : ℝ :=
  if h : s < L + 1 then w (.inr (.inr (.inl (⟨s,h⟩, i)))) else 0

def reader (w : Param L d n → ℝ) (i : Fin n) := w (.inr (.inr (.inr i)))

def pre (φ : ℝ → ℝ) (w : Param L d n → ℝ) (x : Fin d → ℝ) : ℕ → Fin n → ℝ
  | 0 => Training.hid (fun i j => w (.inl (i,j))) x + bias w 0
  | s + 1 => Ops.linear (1 / Real.sqrt n) (weight w s) (fun i => φ (pre φ w x s i)) + bias w (s + 1)

def output (φ : ℝ → ℝ) (w : Param L d n → ℝ) (x : Fin d → ℝ) : ℝ :=
  CLT.readout (fun i => φ (pre φ w x L i)) (reader w)

/-- Reverse index r counts layers back from the final embedding [M:194,247-258]. -/
def delta (φ Dφ : ℝ → ℝ) (w : Param L d n → ℝ) (x : Fin d → ℝ) : ℕ → Fin n → ℝ
  | 0 => fun i => reader w i * Dφ (pre φ w x L i)
  | r + 1 => fun i => Dφ (pre φ w x (L - (r + 1)) i) *
      Ops.linearT (1 / Real.sqrt n) (weight w (L - (r + 1))) (delta φ Dφ w x r) i

def cov (φ : ℝ → ℝ) (x : Fin b → Fin d → ℝ) : ℕ → Matrix (Fin b) (Fin b) ℝ
  | 0 => CLT.gram d x
  | s + 1 => fun i j => CLT.gaussMean (fun u => φ (u i) * φ (u j))
      (fun a a' => cov φ x s a a' + 1)

def backwardCov (φ Dφ : ℝ → ℝ) (x : Fin b → Fin d → ℝ) (L r : ℕ) (i j : Fin b) : ℝ :=
  ∏ s : Fin (r + 1), CLT.gaussMean (fun u => Dφ (u i) * Dφ (u j))
    (fun a a' => cov φ x (L - s) a a' + 1)

def kernel (φ Dφ : ℝ → ℝ) (x : Fin b → Fin d → ℝ) (L : ℕ) (i j : Fin b) : ℝ :=
  cov φ x (L + 1) i j + ∑ s : Fin (L + 1),
    (cov φ x s i j + 1) * backwardCov φ Dφ x L (L - s) i j

def activationGram (φ : ℝ → ℝ) (w : Param L d n → ℝ) (x : Fin b → Fin d → ℝ) :
    ℕ → Matrix (Fin b) (Fin b) ℝ
  | 0 => CLT.gram d x
  | s + 1 => CLT.gram n (fun a i => φ (pre φ w (x a) s i))

def deltaGram (φ Dφ : ℝ → ℝ) (w : Param L d n → ℝ) (x : Fin b → Fin d → ℝ) (r : ℕ) :=
  CLT.gram n (fun a => delta φ Dφ w (x a) r)

/-- The locally absolutely continuous representative and its chosen Borel weak derivative [M:651-660]. -/
structure Activation (φ Dφ : ℝ → ℝ) : Prop where
  regular : ∃ C p, Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => φ (u 0)) C p
  derivative : ∀ᵐ z ∂volume, HasDerivAt φ (Dφ z) z
  borel : Measurable Dφ
  growth : ∃ (C : ℝ) (p : ℕ), ∀ z, |Dφ z| ≤ C * (1 + |z|) ^ p

end TensorEngine.TPCor.NTK.MLP
