/- Class maps and execution without transposes. -/
import TensorEngine.Proofs.Programs.General.Algebra
import TensorEngine.Proofs.Programs.Chol
import TensorEngine.Proofs.Programs.Transpose.Defs

open Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

lemma cls_false_iff {s t : ℕ} : cls mat (fun _ => false) s = cls mat (fun _ => false) t ↔ mat s = mat t := by
  rw [cls_eq_iff]
  simp

lemma not_opp_false (s t : ℕ) : ¬ cls mat (fun _ => false) t = oppClass mat (fun _ => false) s := by
  rw [cls_eq_opp_iff]
  simp

/-- `cholRec` depends on the class map only through which instructions share a class. -/
lemma cholRec_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t)
    (Γ : ℕ → ℕ → ℝ) : ∀ k s, cholRec c Γ k s = cholRec c' Γ k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · by_cases hm : c s = c k
    · rw [cholRec_lt_same c Γ h hm, cholRec_lt_same c' Γ h ((hc s k).1 hm), ihk s h s]
      congr 2
      refine sum_congr rfl fun t _ => ?_
      by_cases ht : c t = c k
      · rw [if_pos ht, if_pos ((hc t k).1 ht), ihk s h t, ihs t t.isLt]
      · rw [if_neg ht, if_neg (fun h' => ht ((hc t k).2 h'))]
    · rw [cholRec_lt_ne c Γ h hm, cholRec_lt_ne c' Γ h (fun h' => hm ((hc s k).2 h'))]
  · rw [cholRec_diag, cholRec_diag]
    congr 2
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : c t = c s
    · rw [if_pos ht, if_pos ((hc t s).1 ht), ihs t t.isLt]
    · rw [if_neg ht, if_neg (fun h' => ht ((hc t s).2 h'))]
  · rw [cholRec_gt c Γ h, cholRec_gt c' Γ h]

lemma limStage_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t) :
    ∀ k, limStage c σ φ k = limStage c' σ φ k
  | 0 => funext fun a => a.elim0
  | k + 1 => by
      funext a t
      simp only [limStage, limStage_classmap c c' hc k, cholRec_classmap c c' hc]

lemma cholRec_false (Γ : ℕ → ℕ → ℝ) (k s : ℕ) :
    cholRec (cls mat (fun _ => false)) Γ k s = cholRec mat Γ k s :=
  cholRec_classmap _ _ (fun s t => cls_false_iff mat) Γ k s

lemma gvarsT_false (n : ℕ) : ∀ k, gvarsT mat (fun _ => false) σ φ n k = gvarsR mat σ φ n k
  | 0 => rfl
  | k + 1 => by
      have ih := gvarsT_false n k
      funext Ws i
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat (fun _ => false) σ φ n k Ws i)
        ((if false = true then Ops.linearT (σ k / Real.sqrt n) (blk Ws (mat k))
            (fun j => φ k (gvarsT mat (fun _ => false) σ φ n k Ws j))
          else Ops.linear (σ k / Real.sqrt n) (blk Ws (mat k))
            (fun j => φ k (gvarsT mat (fun _ => false) σ φ n k Ws j))) i) = _
      rw [ih]
      rfl

end TensorEngine.Programs
