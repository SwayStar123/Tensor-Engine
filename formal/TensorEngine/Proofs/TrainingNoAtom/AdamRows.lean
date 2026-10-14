/- No atom at the kink for Adam, a bounded number of steps and a small learning rate (area TrainingNoAtom).

   For a two-slope activation the Adam row recursion `rsA` is, pattern by pattern, the frozen map `fz` of
   `AdamFrozen.lean` (the gradient is K_w z). The actual row follows the frozen map of its own pattern history, so
   the row after t steps lies in the union over the finitely many pattern histories σ of the frozen maps F_σ, each
   a perturbation of the identity by a contraction when a_t < 1 (`fz_lip`), hence nonsingular
   (`NS_of_contraction`). The pre-activation of a nonzero input is a nonzero linear functional of the row. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainingNoAtom.AdamFrozen
import TensorEngine.Proofs.TrainingNoAtom.Piece

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-! ### The gradient of a two-slope row is K_w z -/

lemma gu_eq (α β : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (z : Fin (d + 1) → ℝ) (j : Fin d) :
    (∑ b ∈ Finset.range B, ϑ b * (vrow z * slope α β (hu (Fin.init z) (ξs b))) * (ξs b j * (1 / Real.sqrt d))) / B
      = vrow z * wS α β B ξs ϑ (pattern B ξs z) j := by
  simp only [wS]
  have h1 : ∀ b ∈ Finset.range B, ϑ b * (vrow z * slope α β (hu (Fin.init z) (ξs b))) * (ξs b j * (1 / Real.sqrt d))
      = vrow z * (ϑ b * (if b ∈ pattern B ξs z then α else β) * (ξs b j * (1 / Real.sqrt d))) := fun b hb => by
    rw [slope_pattern α β B ξs z hb]
    ring
  rw [Finset.sum_congr rfl h1, ← Finset.mul_sum]
  ring

lemma gv_eq (α β : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (ϑ : ℕ → ℝ) (z : Fin (d + 1) → ℝ) :
    (∑ b ∈ Finset.range B, ϑ b * twoSlope α β (hu (Fin.init z) (ξs b))) / B
      = ∑ j, wS α β B ξs ϑ (pattern B ξs z) j * Fin.init z j := by
  simp only [wS]
  have h1 : ∀ b ∈ Finset.range B, ϑ b * twoSlope α β (hu (Fin.init z) (ξs b))
      = ϑ b * (if b ∈ pattern B ξs z then α else β) * (hu (Fin.init z) (ξs b)) := fun b hb => by
    simp only [twoSlope, slope_pattern α β B ξs z hb]
    ring
  rw [Finset.sum_congr rfl h1]
  simp only [hu, Finset.sum_div, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun j _ => by ring

/-! ### The row recursion as a frozen map -/

@[simp] lemma pack_castSucc (u : Fin d → ℝ) (v : ℝ) (j : Fin d) : pack u v j.castSucc = u j := by
  simp [pack]

@[simp] lemma pack_last (u : Fin d → ℝ) (v : ℝ) : pack u v (Fin.last d) = v := by
  simp [pack]

/-- An Adam row as a frozen-map state. -/
def rowFS (S : AdamRow d) : FS d := ⟨pack S.u S.v, pack S.m S.mv, pack S.N S.Nv⟩

/-- The pattern of an Adam row. -/
def patA (B : ℕ) (ξs : ℕ → Fin d → ℝ) (S : AdamRow d) : Finset ℕ := pattern B ξs (pack S.u S.v)

lemma FS.ext' {X Y : FS d} (hz : X.z = Y.z) (hm : X.m = Y.m) (hN : X.N = Y.N) : X = Y := by
  cases X
  cases Y
  simp_all

section
variable {α β η ε β₁ β₂ : ℝ} {B : ℕ} {ξs : ℕ → Fin d → ℝ}

theorem rowFS_succ (t : ℕ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) :
    rowFS (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs (t + 1) θ r)
      = fzStep β₁ β₂ ε η t (wS α β B ξs (fun b => θ (t * B + b))
          (patA B ξs (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r)))
        (rowFS (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r)) := by
  set S := rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r with hS
  have hgu := gu_eq α β B ξs (fun b => θ (t * B + b)) (pack S.u S.v)
  have hgv := gv_eq α β B ξs (fun b => θ (t * B + b)) (pack S.u S.v)
  simp only [init_pack, vrow_pack] at hgu hgv
  refine FS.ext' ?_ ?_ ?_
  · funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_last, vrow_pack, init_pack, hgu, hgv, adamCoord, ← hS]
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_castSucc, vrow_pack, init_pack, hgu, hgv, adamCoord, ← hS]
  · funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_last, vrow_pack, init_pack, hgu, hgv, ← hS]
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_castSucc, vrow_pack, init_pack, hgu, hgv, ← hS]
  · funext i
    refine Fin.lastCases ?_ (fun j => ?_) i
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_last, vrow_pack, init_pack, hgu, hgv, ← hS]
    · simp only [rowFS, fzStep, rsA, patA, Kw, pack_castSucc, vrow_pack, init_pack, hgu, hgv, ← hS]

/-- The weight vectors of the row's own pattern history. -/
def rowW (α β : ℝ) (η ε β₁ β₂ : ℝ) (B : ℕ) (ξs : ℕ → Fin d → ℝ) (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) (s : ℕ) :
    Fin d → ℝ :=
  wS α β B ξs (fun b => θ (s * B + b)) (patA B ξs (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs s θ r))

theorem rowFS_eq_fz (θ : ℕ → ℝ) (r : Fin (d + 1) → ℝ) :
    ∀ t, rowFS (rsA (twoSlope α β) (slope α β) η ε β₁ β₂ B ξs t θ r)
      = fz β₁ β₂ ε η (rowW α β η ε β₁ β₂ B ξs θ r) t (fz0 r)
  | 0 => by
      refine FS.ext' ?_ ?_ ?_
      · simp [rowFS, rsA, fz, fz0, pack_init_vrow]
      · funext i
        refine Fin.lastCases ?_ (fun j => ?_) i <;> simp [rowFS, rsA, fz, fz0, pack]
      · funext i
        refine Fin.lastCases ?_ (fun j => ?_) i <;> simp [rowFS, rsA, fz, fz0, pack]
  | t + 1 => by
      rw [rowFS_succ, rowFS_eq_fz θ r t]
      rfl

end

end TensorEngine.Programs.TrainNoAtom
