/- The row state of batch SGD as one vector, and its step as a piecewise linear map (area TrainingNoAtom).

   For a two-slope activation φ(x) = φ'(x) x with φ'(x) = α (x > 0), β (x ≤ 0) (relu: α = 1, β = 0), one μP SGD
   step on the batch of the per-row state z = (u, v) ∈ ℝ^(d+1) with loss gradients ϑ_b is
     u_j ← u_j − η v w_j,   v ← v − η Σ_j w_j u_j,   w = (1/(B √d)) Σ_b ϑ_b φ'(⟨u, ξ_b⟩/√d) ξ_b,
   i.e. z ← (I − η K_w) z with the symmetric matrix K_w = [[0, w], [wᵀ, 0]], where w depends on z only through
   the activation pattern S(z) = {b : ⟨u, ξ_b⟩ > 0}: w = w_S. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.Measure
import TensorEngine.Proofs.Programs.Training.Batch

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- Slope of the two-slope activation: α for x > 0, β otherwise. -/
def slope (α β x : ℝ) : ℝ := if 0 < x then α else β

/-- The two-slope activation φ(x) = slope(x) x (relu for α = 1, β = 0). -/
def twoSlope (α β x : ℝ) : ℝ := slope α β x * x

/-- The row state (input-weight row, readout) as one vector of ℝ^(d+1). -/
def pack (u : Fin d → ℝ) (v : ℝ) : Fin (d + 1) → ℝ := Fin.snoc (α := fun _ => ℝ) u v

@[simp] lemma init_pack (u : Fin d → ℝ) (v : ℝ) : Fin.init (pack u v) = u := by
  simp [pack, Fin.init_snoc]

@[simp] lemma vrow_pack (u : Fin d → ℝ) (v : ℝ) : vrow (pack u v) = v := by
  simp [pack, vrow]

lemma pack_init_vrow (z : Fin (d + 1) → ℝ) : pack (Fin.init z) (vrow z) = z := by
  simp [pack, vrow, Fin.snoc_init_self]

/-- The state after t batch SGD steps given the loss gradients θ. -/
def stateB (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) :
    Fin (d + 1) → ℝ :=
  pack (rsB φ φ' η B ξs t θ r).1 (rsB φ φ' η B ξs t θ r).2

/-- One batch SGD step on the state vector, with the loss gradients ϑ_b of the step. -/
def sgStep (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (z : Fin (d + 1) → ℝ) :
    Fin (d + 1) → ℝ :=
  pack (fun j => Fin.init z j - η * ((∑ b ∈ Finset.range B, ϑ b * (vrow z * φ' (hu (Fin.init z) (ξs b)))
        * (ξs b j * (1 / Real.sqrt d))) / B))
    (vrow z - η * ((∑ b ∈ Finset.range B, ϑ b * φ (hu (Fin.init z) (ξs b))) / B))

lemma stateB_zero (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) :
    stateB φ φ' η B ξs 0 θ = id := by
  funext r
  simp only [stateB, rsB, id]
  exact pack_init_vrow r

lemma stateB_succ (φ φ' : ℝ → ℝ) (η : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (t : ℕ) (θ : ℕ → ℝ) :
    stateB φ φ' η B ξs (t + 1) θ
      = sgStep φ φ' η B ξs (fun b => θ (t * B + b)) ∘ stateB φ φ' η B ξs t θ := by
  funext r
  simp only [stateB, rsB, sgStep, Function.comp]
  simp

/-- The linear map z ↦ (I − η K_w) z. -/
def Lw (η : ℝ) (w : Fin d → ℝ) : (Fin (d + 1) → ℝ) →ₗ[ℝ] (Fin (d + 1) → ℝ) where
  toFun z := pack (fun j => Fin.init z j - η * (vrow z * w j)) (vrow z - η * ∑ j, w j * Fin.init z j)
  map_add' x y := by
    funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [pack, vrow, Fin.init, Finset.sum_add_distrib, mul_add]
      ring
    · simp [pack, vrow, Fin.init]
      ring
  map_smul' c x := by
    funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp [pack, vrow, Fin.init]
      rw [show (∑ j, w j * (c * x j.castSucc)) = c * ∑ j, w j * x j.castSucc from by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring]
      ring
    · simp [pack, vrow, Fin.init]
      ring

/-- I − η K_w is injective as soon as η² |w|² ≠ 1. -/
lemma Lw_injective {η : ℝ} {w : Fin d → ℝ} (h : η ^ 2 * ∑ j, w j ^ 2 ≠ 1) : Function.Injective (Lw η w) := by
  rw [← LinearMap.ker_eq_bot, LinearMap.ker_eq_bot']
  intro z hz
  have hz' : pack (fun j => Fin.init z j - η * (vrow z * w j)) (vrow z - η * ∑ j, w j * Fin.init z j) = 0 := hz
  have hu : ∀ j, Fin.init z j = η * (vrow z * w j) := fun j => by
    have := congrFun hz' j.castSucc
    simp [pack, Fin.snoc] at this
    linarith
  have hv : vrow z = η * ∑ j, w j * Fin.init z j := by
    have := congrFun hz' (Fin.last d)
    simp [pack] at this
    linarith
  have hs : ∑ j, w j * Fin.init z j = η * vrow z * ∑ j, w j ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [hu j]; ring
  have hv2 : vrow z * (1 - η ^ 2 * ∑ j, w j ^ 2) = 0 := by
    rw [hs] at hv
    linear_combination hv
  have hv0 : vrow z = 0 := by
    rcases mul_eq_zero.1 hv2 with h0 | h0
    · exact h0
    · exact absurd (by linarith) h
  have hu0 : ∀ j, Fin.init z j = 0 := fun j => by rw [hu j, hv0]; ring
  rw [← pack_init_vrow z, hv0]
  funext i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp [pack]
  · simp [pack, hu0 j]

end TensorEngine.Programs.TrainNoAtom
