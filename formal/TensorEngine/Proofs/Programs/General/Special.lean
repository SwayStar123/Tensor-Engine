/- General NETSOR⊤: the earlier stages as special cases.
   * No transposes (`tr ≡ false`): class maps (`cls_false_iff`, `cholRec_false`, `limStage_classmap`); the limit
     row map is the stage-2 limit in `Degenerate/Special.lean` (`zG_false_free`, `netsorGen_reduces_to_reuse`).
   * Class `FwdThenBwd`: wherever both master theorems apply, their limits coincide (`netsorGen_agrees_fwdThenBwd`,
     by uniqueness of limits in probability). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.RowCvp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-! ### Uniqueness of limits in probability -/

lemma limit_unique {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {a b : ℝ}
    (ha : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |X n ω - a|}) atTop (𝓝 0))
    (hb : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |X n ω - b|}) atTop (𝓝 0)) : a = b := by
  by_contra hne
  have hε : 0 < |a - b| / 2 := by
    have := abs_pos.2 (sub_ne_zero.2 hne)
    linarith
  have hsum := (ha _ hε).add (hb _ hε)
  rw [add_zero] at hsum
  have hle : ∀ n, (1 : ENNReal) ≤ μ n {ω | |a - b| / 2 ≤ |X n ω - a|} + μ n {ω | |a - b| / 2 ≤ |X n ω - b|} := by
    intro n
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n ({ω | |a - b| / 2 ≤ |X n ω - a|} ∪ {ω | |a - b| / 2 ≤ |X n ω - b|}) := by
          refine measure_mono fun ω _ => ?_
          by_contra hc
          simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc
          have := abs_sub_le a (X n ω) b
          rw [abs_sub_comm a (X n ω)] at this
          linarith [hc.1, hc.2]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto' hsum hle
  exact absurd this (by norm_num)

/-! ### No transposes -/

section NoTranspose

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

/-- The stored rows of the limit parameters are the rows computed at their own stage. -/
lemma pg_thetaStarG (K : ℕ) : ∀ k, ∀ s < k, ∀ t (ht : t ≤ s) (q : Fin 4),
    pg (thetaStarG mat tr σ φ K k) q s t
      = newRowStar mat tr σ φ K s (thetaStarG mat tr σ φ K s) ⟨t, Nat.lt_succ_of_le ht⟩ q
  | 0, s, hs, _, _, _ => absurd hs (Nat.not_lt_zero s)
  | k + 1, s, hs, t, ht, q => by
      show pg (growP (thetaStarG mat tr σ φ K k) (newRowStar mat tr σ φ K k (thetaStarG mat tr σ φ K k))) q s t = _
      rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
      · rw [pg_growP_old _ _ q hs' (lt_of_le_of_lt ht hs')]
        exact pg_thetaStarG K k s hs' t ht q
      · exact pg_growP_new _ _ q _

end NoTranspose

/-! ### One forward and one backward use per matrix -/

/-- **Stage 3 agrees with the general theorem.** For a program of class `FwdThenBwd` where both nondegeneracy
    hypotheses hold, the general limit equals the stage-3 limit for every pseudo-Lipschitz test function
    (both are limits in probability of the same averages). -/
theorem netsorGen_agrees_fwdThenBwd (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {K : ℕ}
    (hFB : FwdThenBwd mat tr K) (hNDT : NonDegenerateT mat tr σ φ K) (hNDG : NonDegenerateG mat tr σ φ K)
    (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) :
    ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)
      = ∫ ξ, ψ (phiT mat σ φ K (thetaStar mat tr σ φ K) ξ) ∂(stdPi K) :=
  limit_unique (μ := fun n => matsLaw M n) (X := fun n Ws => (∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n)
    (netsorGen_master mat tr σ φ hφ K hNDG ψ L p hψ)
    (fun ε hε => netsorT_master mat tr σ φ hφ K hFB hNDT ψ L p hψ ε hε)

end TensorEngine.Programs
