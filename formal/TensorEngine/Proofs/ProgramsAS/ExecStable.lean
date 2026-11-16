/- Deterministic execution stability of a NETSOR⊤+ program with jointly pseudo-Lipschitz nonlinearities (P68 (9)–(18)):
   around a reference draw W whose matrices have ‖W_w / √n‖ ≤ 8 and whose executed rows and moments are bounded by
   R ≥ 1, every draw V within Euclidean distance R ≤ √n executes with error `execErr` at most C R^D, with C, D
   depending only on (σ, φ, ψ) and the horizon k (`execErr_le`, the case r = 0 of `execErrS_le`); hence every average
   of a jointly pseudo-Lipschitz function of (moments, row) moves by at most C R^D / √n (`avgJ_stable`). No bound on
   the execution at V is assumed. -/
import TensorEngine.Proofs.ProgramsAS.ScalarExec

open Finset

noncomputable section

namespace TensorEngine.ProgramsAS

open Programs (Idx)
open Programs.GenX (gvarsT xM momF JointPL)
open Programs.NoRank (stacked jointPL_bound)

/-- A program without scalars is a program with r = 0 scalars. -/
lemma jointPLS_of_jointPL {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPL f) :
    JointPLS fun k (_ : Fin 0 → ℝ) => f k := fun k => by
  obtain ⟨L, p, h⟩ := hf k
  have hk : k + k = 0 + k + k := by omega
  have hn : ∀ v : Fin (0 + k + k) → ℝ, ‖v ∘ Fin.cast hk‖ = ‖v‖ := fun v =>
    (finCongr hk).surjective.pi_norm_comp v
  refine ⟨L, p, fun v v' => ?_⟩
  have e : ∀ v : Fin (0 + k + k) → ℝ, joinS (fun k (_ : Fin 0 → ℝ) => f k) k (fun b => v (Fin.castAdd k b))
      (fun c => v (Fin.natAdd (0 + k) c)) = stacked (f k) (v ∘ Fin.cast hk) := fun v => by
    simp only [joinS, stacked, Function.comp_def]
    congr 2 <;> funext i <;> congr 1 <;> ext <;> simp [add_comm]
  dsimp only
  rw [e, e, ← hn v, ← hn v', ← hn (v - v')]
  exact h _ _

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

section Program

local notation "G" => gvarsT mat tr (xM σ φ ψ)

/-- **Execution stability** (P68 (11)): E_k ≤ C R^D for every reference draw W with the bounds `RefBdd` at R ≥ 1 and
every V within Euclidean distance R ≤ √n; C and D depend only on the program. -/
theorem execErr_le (hφ : JointPL φ) (hψ : JointPL ψ) (k : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n k W R →
        execErr ψ (G n k W) (G n k V) ≤ C * R ^ D := by
  obtain ⟨C, D, hC, hD, hb⟩ := execErrS_le (mat := mat) (tr := tr) (σ := σ) (jointPLS_of_jointPL hφ)
    (jointPLS_of_jointPL hψ) k
  refine ⟨C, D, hC, hD, fun n R W V hR hRn hd hW => ?_⟩
  have hz : ∀ x : Fin 0 → ℝ, ‖x‖ = 0 := fun x => by rw [Subsingleton.elim x 0, norm_zero]
  have h0 : (0 : ℝ) ≤ R := zero_le_one.trans hR
  have hc0 : √n * ‖(0 : Fin 0 → ℝ) - 0‖ ≤ R := by
    rw [hz, mul_zero]
    exact h0
  have h := hb n R 0 0 W V hR hRn hd hc0 ⟨hW, (hz 0).trans_le h0⟩
  rw [execErrS, hz, zero_add] at h
  exact h

/-- **Stability of a terminal average** (P68 (9)): an average of a function h(m_<k; row) with the joint
pseudo-Lipschitz bound moves by at most C R^D / √n. -/
theorem avgJ_stable (hφ : JointPL φ) (hψ : JointPL ψ) (k : ℕ) {h : (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hL : 0 ≤ L)
    (hh : ∀ m m' u u', |h m u - h m' u'| ≤ L * (1 + ‖m‖ + ‖u‖ + ‖m'‖ + ‖u'‖) ^ p * (‖m - m'‖ + ‖u - u'‖)) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n k W R →
        |(∑ i, h (momV ψ (G n k V)) (G n k V i)) / n - (∑ i, h (momV ψ (G n k W)) (G n k W i)) / n|
          ≤ C * R ^ D / √n := by
  obtain ⟨C, D, hC, hD, hb⟩ := execErr_le mat tr σ φ ψ hφ hψ k
  refine ⟨(L + 1) * 7 ^ p * C ^ (p + 1), D * (p + 1),
    one_le_mul_of_one_le_of_one_le (one_le_mul_of_one_le_of_one_le (by linarith) (one_le_pow₀ (by norm_num)))
      (one_le_pow₀ hC), Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)),
    fun n R W V hR hRn hd hW => ?_⟩
  have hE := hb n R W V hR hRn hd hW
  set E := execErr ψ (G n k W) (G n k V)
  set A := C * R ^ D
  have hE0 : 0 ≤ E := add_nonneg (l2_nonneg _) (by positivity)
  have hRA : R ≤ A := (le_self_pow₀ hR (by omega)).trans (le_mul_of_one_le_left (by positivity) hC)
  have hl := l2_joint_le (S := 7 * A) hL hh hW.2.2 hW.2.1 (show 1 + 4 * R + 2 * E ≤ 7 * A by
    nlinarith [one_le_mul_of_one_le_of_one_le hC (one_le_pow₀ (n := D) hR)])
  rw [← sub_div, ← sum_sub_distrib]
  refine abs_avg_le (hl.trans ?_)
  calc L * (7 * A) ^ p * E ≤ (L + 1) * (7 ^ p * A ^ p) * A := by
        rw [mul_pow]
        exact mul_le_mul (mul_le_mul_of_nonneg_right (by linarith) (by positivity)) hE hE0 (by positivity)
    _ = (L + 1) * 7 ^ p * C ^ (p + 1) * R ^ (D * (p + 1)) := by
        rw [show (L + 1) * (7 ^ p * A ^ p) * A = (L + 1) * 7 ^ p * A ^ (p + 1) by ring, mul_pow, ← pow_mul]
        ring

/-- Stability of a pseudo-Lipschitz average of the executed rows. -/
theorem avg_stable (hφ : JointPL φ) (hψ : JointPL ψ) (K : ℕ) {f : (Fin K → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hf : Limits.PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n K W R →
        |(∑ i, f (G n K V i)) / n - (∑ i, f (G n K W i)) / n| ≤ C * R ^ D / √n :=
  avgJ_stable mat tr σ φ ψ hφ hψ K (h := fun _ u => f u) (abs_nonneg L) (jointBound_of_row hf)

/-- Stability of a moment m_b, b ≤ K. -/
theorem mom_stable (hφ : JointPL φ) (hψ : JointPL ψ) {K b : ℕ} (hb : b ≤ K) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n →
      √(∑ e, (V e - W e) ^ 2) ≤ R → RefBdd mat tr σ φ ψ n K W R →
        |momF ψ (G n K V) b - momF ψ (G n K W) b| ≤ C * R ^ D / √n := by
  obtain ⟨Lψ, pψ, hψb⟩ := hψ b
  obtain ⟨C, D, hC, hD, hs⟩ := avgJ_stable mat tr σ φ ψ hφ hψ b (abs_nonneg Lψ) (jointPL_bound hψb)
  refine ⟨C, D, hC, hD, fun n R W V hR hRn hd hW => ?_⟩
  rw [← momF_gvarsT_restrict mat tr σ φ ψ hb V b le_rfl, ← momF_gvarsT_restrict mat tr σ φ ψ hb W b le_rfl,
    momF_self, momF_self]
  exact hs n R W V hR hRn hd (hW.mono mat tr σ φ ψ hb)

end Program

end TensorEngine.ProgramsAS
