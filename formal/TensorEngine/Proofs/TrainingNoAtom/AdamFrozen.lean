/- The Adam row recursion with the activation pattern frozen (area TrainingNoAtom).

   For a two-slope activation the gradient of a row z = (u, v) at a step is K_w z = (v w, ⟨w, u⟩) with w = w_S
   depending on z only through the pattern S, so with the patterns S_s frozen the row recursion is a map of the
   initial row z_0 built from the linear maps K_(w_s), Adam's coordinatewise moments and the coordinate update
   `adamCoord`: z_(s+1) = z_s − η adamCoord(m_(s+1), N_(s+1)). We bound its Lipschitz constants in the sup norm:
   z_s − z_0 is `a_s`-Lipschitz, m_s and N_s are `G_s`-Lipschitz, with explicit recursions (`lipSeq`), a_s = O(η). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Training.AdamT
import TensorEngine.Proofs.TrainingNoAtom.AdamCoord
import TensorEngine.Proofs.TrainingNoAtom.State

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.TrainNoAtom

open Training

variable {d : ℕ}

/-- The gradient of a row at a step: K_w z = (v w_j, Σ_j w_j u_j). -/
def Kw (w : Fin d → ℝ) (z : Fin (d + 1) → ℝ) : Fin (d + 1) → ℝ :=
  pack (fun j => vrow z * w j) (∑ j, w j * Fin.init z j)

lemma Kw_sub (w : Fin d → ℝ) (x y : Fin (d + 1) → ℝ) : Kw w x - Kw w y = Kw w (x - y) := by
  funext i
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp [Kw, pack, vrow, Fin.init, mul_sub, Finset.sum_sub_distrib]
  · simp [Kw, pack, vrow, Fin.init, mul_sub]
    ring

lemma Kw_norm_le (w : Fin d → ℝ) (z : Fin (d + 1) → ℝ) : ‖Kw w z‖ ≤ (∑ j, |w j|) * ‖z‖ := by
  have hS : 0 ≤ ∑ j, |w j| := Finset.sum_nonneg fun j _ => abs_nonneg _
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.lastCases ?_ (fun j => ?_) i
  · simp only [Kw, pack, Fin.snoc_last, Real.norm_eq_abs]
    calc |∑ j, w j * Fin.init z j| ≤ ∑ j, |w j * Fin.init z j| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ j, |w j| * ‖z‖ := by
          refine Finset.sum_le_sum fun j _ => ?_
          rw [abs_mul]
          exact mul_le_mul_of_nonneg_left (by simpa [Fin.init, Real.norm_eq_abs] using norm_le_pi_norm z j.castSucc)
            (abs_nonneg _)
      _ = _ := by rw [← Finset.sum_mul]
  · simp only [Kw, pack, Fin.snoc_castSucc, Real.norm_eq_abs, vrow, abs_mul]
    calc |z (Fin.last d)| * |w j| ≤ ‖z‖ * (∑ j, |w j|) := by
          refine mul_le_mul (by simpa [Real.norm_eq_abs] using norm_le_pi_norm z (Fin.last d)) ?_ (abs_nonneg _)
            (norm_nonneg _)
          exact Finset.single_le_sum (f := fun j => |w j|) (fun j _ => abs_nonneg _) (Finset.mem_univ j)
      _ = _ := by ring

/-- The frozen Adam state of a row: parameters z = (u, v), first moments m, second-moment roots N (all in ℝ^(d+1)). -/
structure FS (d : ℕ) where
  z : Fin (d + 1) → ℝ
  m : Fin (d + 1) → ℝ
  N : Fin (d + 1) → ℝ

/-- One Adam step on the frozen row with weight vector w (gradient K_w z). -/
def fzStep (β₁ β₂ ε η : ℝ) (s : ℕ) (w : Fin d → ℝ) (Y : FS d) : FS d :=
  ⟨fun i => Y.z i - η * adamCoord β₁ β₂ ε s (β₁ * Y.m i + (1 - β₁) * Kw w Y.z i)
      (Real.sqrt (β₂ * Y.N i ^ 2 + (1 - β₂) * Kw w Y.z i ^ 2)),
   fun i => β₁ * Y.m i + (1 - β₁) * Kw w Y.z i,
   fun i => Real.sqrt (β₂ * Y.N i ^ 2 + (1 - β₂) * Kw w Y.z i ^ 2)⟩

/-- s frozen Adam steps with weight vectors W 0, ..., W (s-1). -/
def fz (β₁ β₂ ε η : ℝ) (W : ℕ → Fin d → ℝ) : ℕ → FS d → FS d
  | 0 => id
  | s + 1 => fun Y => fzStep β₁ β₂ ε η s (W s) (fz β₁ β₂ ε η W s Y)

/-- The start state of a row: moments 0. -/
def fz0 (x : Fin (d + 1) → ℝ) : FS d := ⟨x, 0, 0⟩

/-- Explicit Lipschitz recursion `(a_s, μ_s, ν_s)`: a_0 = μ_0 = ν_0 = 0, γ_s = R (1 + a_s),
    μ_(s+1) = β₁ μ_s + (1 − β₁) γ_s, ν_(s+1) = √β₂ ν_s + √(1 − β₂) γ_s,
    a_(s+1) = a_s + |η| (μ_(s+1) + K_(s+1) ν_(s+1)) / ((1 − β₁^(s+1)) ε), K = `momK`. -/
def lipSeq (R η β₁ β₂ ε : ℝ) : ℕ → ℝ × ℝ × ℝ
  | 0 => (0, 0, 0)
  | s + 1 =>
    ((lipSeq R η β₁ β₂ ε s).1 + |η| * ((β₁ * (lipSeq R η β₁ β₂ ε s).2.1
        + (1 - β₁) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)))
        + momK β₁ β₂ (s + 1) * (Real.sqrt β₂ * (lipSeq R η β₁ β₂ ε s).2.2
        + Real.sqrt (1 - β₂) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)))) / ((1 - β₁ ^ (s + 1)) * ε),
     β₁ * (lipSeq R η β₁ β₂ ε s).2.1 + (1 - β₁) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)),
     Real.sqrt β₂ * (lipSeq R η β₁ β₂ ε s).2.2 + Real.sqrt (1 - β₂) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)))

lemma lipSeq_nonneg {R η β₁ β₂ ε : ℝ} (hR : 0 ≤ R) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hε : 0 < ε) :
    ∀ s, 0 ≤ (lipSeq R η β₁ β₂ ε s).1 ∧ 0 ≤ (lipSeq R η β₁ β₂ ε s).2.1 ∧ 0 ≤ (lipSeq R η β₁ β₂ ε s).2.2
  | 0 => ⟨le_rfl, le_rfl, le_rfl⟩
  | s + 1 => by
      obtain ⟨h1, h2, h3⟩ := lipSeq_nonneg hR hβ₁ hβ₁' hε s
      have hc1 : 0 < 1 - β₁ ^ (s + 1) := by
        have : β₁ ^ (s + 1) < 1 := pow_lt_one₀ hβ₁ hβ₁' (Nat.succ_ne_zero s)
        linarith
      have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le (s + 1)
      have hb : 0 ≤ 1 - β₁ := by linarith
      have hμ : 0 ≤ β₁ * (lipSeq R η β₁ β₂ ε s).2.1
          + (1 - β₁) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)) := by positivity
      have hν : 0 ≤ Real.sqrt β₂ * (lipSeq R η β₁ β₂ ε s).2.2
          + Real.sqrt (1 - β₂) * (R * (1 + (lipSeq R η β₁ β₂ ε s).1)) := by positivity
      refine ⟨?_, hμ, hν⟩
      simp only [lipSeq]
      positivity

/-- The moment cone is preserved: N ≥ 0 and |m| ≤ K_s N. -/
lemma fz_region {β₁ β₂ ε η : ℝ} (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1)
    (W : ℕ → Fin d → ℝ) (x : Fin (d + 1) → ℝ) :
    ∀ s i, 0 ≤ (fz β₁ β₂ ε η W s (fz0 x)).N i ∧
      |(fz β₁ β₂ ε η W s (fz0 x)).m i| ≤ momK β₁ β₂ s * (fz β₁ β₂ ε η W s (fz0 x)).N i
  | 0 => fun i => by simp [fz, fz0, momK]
  | s + 1 => fun i => by
      obtain ⟨h1, h2⟩ := fz_region hβ₁ hβ₁' hβ₂ hβ₂' (ε := ε) (η := η) W x s i
      have hK := momK_nonneg (β₂ := β₂) hβ₁ hβ₁'.le s
      refine ⟨Real.sqrt_nonneg _, ?_⟩
      have := ema_bound (g := Kw (W s) (fz β₁ β₂ ε η W s (fz0 x)).z i) hβ₁ hβ₁'.le hβ₂ hβ₂' hK h1 h2
      simpa [fz, fzStep, momK, mul_div_assoc] using this

end TensorEngine.Programs.TrainNoAtom
