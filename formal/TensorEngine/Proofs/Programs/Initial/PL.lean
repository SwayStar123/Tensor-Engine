/- Pseudo-Lipschitz regularity of the initial-vector encoding: its inputs and moments are jointly pseudo-Lipschitz
   (`jointPL_encPhi`, `jointPL_encPsi`), and so are tests of (v, g) and of (moments, v, g) read on its rows
   (`pl_test_enc`, `plx_enc`). -/
import TensorEngine.Proofs.Programs.General.X.MlpStep
import TensorEngine.Proofs.Programs.Initial.Encode

open Finset Matrix

noncomputable section

namespace TensorEngine.Programs.IV

open GenX
open Limits (PseudoLipschitz)

variable {M d : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin (d + k) → ℝ) → ℝ} (μ : Fin d → ℝ) (A : Matrix (Fin d) (Fin d) ℝ)

/-! ### Pseudo-Lipschitz regularity of the encoding -/

lemma plx_encRow {a : ℕ} (K : ℕ) (c : Fin (d + K)) :
    Plx fun v : Fin (a + a) → ℝ => encRow μ A (fun c : Fin a => v (Fin.natAdd a c)) K c := by
  unfold encRow
  by_cases h : (c : ℕ) < d
  · simp only [dif_pos h]
    exact (plx_const _).add (LocPL.finset_sum _ fun l _ => (plx_const _).mul (plx_eg_right l))
  · simp only [dif_neg h]
    exact plx_eg_right _

/-- PL of (moments, row) ↦ h (shifted moments) (`encRow` of the row), from joint PL of h. -/
lemma plx_enc {K : ℕ} {h : (Fin K → ℝ) → (Fin (d + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hh : PseudoLipschitz (fun w : Fin (K + (d + K)) → ℝ =>
      h (fun b => w (Fin.castAdd (d + K) b)) fun c => w (Fin.natAdd K c)) L p) :
    Plx fun v : Fin ((d + K) + (d + K)) → ℝ => h (fun c => eg (fun b => v (Fin.castAdd (d + K) b)) (d + c))
      (encRow μ A (fun c => v (Fin.natAdd (d + K) c)) K) := by
  have := LocPL.comp_pl hh (Θ := ℝ) (θ₀ := 0)
    (F := fun r _ v => Fin.append (fun c : Fin K => eg (fun b => v (Fin.castAdd (d + K) b)) (d + c))
      (encRow μ A (fun c => v (Fin.natAdd (d + K) c)) K) r) fun r => by
    induction r using Fin.addCases with
    | left i =>
      simp only [Fin.append_left]
      exact plx_eg_left _
    | right i =>
      simp only [Fin.append_right]
      exact plx_encRow μ A K i
  simp only [Fin.append_left, Fin.append_right] at this
  exact this

lemma jointPL_encPhi (hφ : JointPLV φ) : JointPL (encPhi μ A φ) := by
  intro a
  by_cases h : d ≤ a
  · obtain ⟨K, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [encPhi_add]
    obtain ⟨L, p, h⟩ := hφ K
    exact (plx_enc μ A h).pl
  · simp only [encPhi, if_neg h]
    exact (plx_const 1).pl

lemma jointPL_encPsi (hψ : JointPLV ψ) : JointPL (encPsi μ A ψ) := by
  intro a
  by_cases h : d ≤ a
  · obtain ⟨K, rfl⟩ := Nat.exists_eq_add_of_le h
    simp only [encPsi_add]
    obtain ⟨L, p, h⟩ := hψ K
    exact (plx_enc μ A h).pl
  · simp only [encPsi, if_neg h]
    exact (plx_const 0).pl

lemma plx_encRow_self (K : ℕ) (r : Fin (d + K)) : Plx fun w : Fin (d + K) → ℝ => encRow μ A w K r := by
  unfold encRow
  by_cases h : (r : ℕ) < d
  · simp only [dif_pos h]
    refine (plx_const _).add (LocPL.finset_sum _ fun l _ => (plx_const _).mul ?_)
    simp only [eg, dif_pos (show (l : ℕ) < d + K by omega)]
    exact plx_coord _
  · simp only [dif_neg h, eg, dif_pos r.isLt]
    exact plx_coord _

/-- A test function of (v, g) read on the encoding's rows. -/
lemma pl_test_enc {K : ℕ} {f : (Fin (d + K) → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) :
    ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun w : Fin (d + K) → ℝ => f (encRow μ A w K)) L' p' :=
  Plx.pl (LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun r _ w => encRow μ A w K r) (plx_encRow_self μ A K))

end TensorEngine.Programs.IV
