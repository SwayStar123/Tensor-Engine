/- The row map `GenX.stG` is `QPL` in (parameters, row) with the explicit constants `qSt` of `Defs.lean`
   (`qpl_stG`, induction as `locPL_stGM`), and the stage-k integrands of the parameter recursion carry `qGram`,
   `qZd`, `qHs`, `qMom` (test function: `qComp Lf pf (qSt K)`). -/
import TensorEngine.Proofs.RatesGeneral.RegQ
import TensorEngine.Proofs.Programs.General.X.MRowLoc

noncomputable section

namespace TensorEngine.RatesGen

open TensorEngine.Programs.GenX
open TensorEngine.Programs (cls oppClass sg eg)
open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### Running maxima and class counts -/

lemma le_upTo (f : ℕ → ℝ) {a k : ℕ} (h : a ≤ k) : f a ≤ upTo f k := by
  induction k with
  | zero => simp [Nat.le_zero.1 h, upTo]
  | succ k ih =>
    rcases Nat.lt_or_ge a (k + 1) with h' | h'
    · exact (ih (by omega)).trans (le_max_left _ _)
    · rw [show a = k + 1 by omega]
      exact le_max_right _ _

lemma le_qUpTo (c : ℕ → QC) {a k : ℕ} (h : a ≤ k) : c a ≤ qUpTo c k := by
  induction k with
  | zero => simp [Nat.le_zero.1 h, qUpTo, QC.le_def]
  | succ k ih =>
    rcases Nat.lt_or_ge a (k + 1) with h' | h'
    · exact QC.le_trans (ih (by omega)) (le_qMax_left _ _)
    · rw [show a = k + 1 by omega]
      exact le_qMax_right _ _

lemma QC.le_trans {x y z : QC} (h1 : x ≤ y) (h2 : y ≤ z) : x ≤ z :=
  ⟨h1.1.trans h2.1, h1.2.1.trans h2.2.1, h1.2.2.trans h2.2.2⟩

/-- Every class has at most cm uses among the first K instructions, hence among any s ≤ K. -/
lemma card_cls_le {K cm : ℕ} (hcm : ∀ k < K, ((Finset.range K).filter fun u => cls mat tr u = cls mat tr k).card ≤ cm)
    {s : ℕ} (hs : s ≤ K) (c : Fin (2 * M)) :
    ((Finset.univ : Finset (Fin s)).filter fun t => cls mat tr t = c).card ≤ cm := by
  by_cases h : ∃ t : Fin s, cls mat tr t = c
  · obtain ⟨t₀, ht₀⟩ := h
    refine le_trans (Finset.card_le_card_of_injOn (fun t : Fin s => (t : ℕ)) ?_ ?_) (ht₀ ▸ hcm t₀ (by omega))
    · intro t ht
      simp only [Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at ht
      simp only [Finset.coe_filter, Finset.mem_range, Set.mem_setOf_eq]
      exact ⟨by omega, by rw [ht, ht₀]⟩
    · intro a _ b _ hab
      exact Fin.ext hab
  · rw [Finset.card_eq_zero.2 (Finset.filter_eq_empty_iff.2 fun t _ => fun ht => h ⟨t, ht⟩)]
    exact Nat.zero_le _

/-! ### Parameters: Lipschitz, bounded at θ₀ -/

section Generic

variable {Ξ : Type*} [SeminormedAddCommGroup Ξ] {m : ℕ} {θ₀ : Ξ} {k k' : ℕ} (Θ : ℝ) (cm : ℕ)

/-- The parameter array P θ is 1-Lipschitz in θ coordinatewise and bounded by Θ at θ₀. -/
def ParReg (P : Ξ → ParG k') (θ₀ : Ξ) : Prop :=
  (∀ θ θ' q s t, |pg (P θ) q s t - pg (P θ') q s t| ≤ ‖θ - θ'‖) ∧ ∀ q s t, |pg (P θ₀) q s t| ≤ Θ

variable {Θ} {P : Ξ → ParG k'} (hΘ : 0 ≤ Θ) (hPa : ParReg Θ P θ₀)
include hPa

lemma ParReg.qpl (q : Fin 5) (s t : ℕ) : QPL (m := m) (fun θ _ => pg (P θ) q s t) θ₀ (qPar Θ) :=
  QPL.param (fun θ θ' => hPa.1 θ θ' q s t) (hPa.2 q s t)

omit hPa

lemma pg_abs_le {θ : ParG k'} (h : ∀ s t q, |θ s t q| ≤ Θ) (q : Fin 5) (s t : ℕ) : |pg θ q s t| ≤ Θ := by
  unfold pg
  split_ifs
  · exact h _ _ _
  · simpa using hΘ
  · simpa using hΘ

lemma parReg_id {θ₀ : ParG k'} (h : ∀ s t q, |θ₀ s t q| ≤ Θ) : ParReg Θ (id : ParG k' → ParG k') θ₀ :=
  ⟨fun θ θ' q s t => pg_lipM q s t θ θ', pg_abs_le hΘ h⟩

lemma qpl_sg {S : Ξ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} {x : QC} (hx : 0 ≤ x.L)
    (hS : ∀ s q, QPL (fun θ e => S θ e s q) θ₀ x) (q : Fin 2) (t : ℕ) :
    QPL (fun θ e => sg (S θ e) q t) θ₀ x := by
  by_cases ht : t < k
  · exact QPL.congr (fun θ e => by simp only [sg, dif_pos ht]) (hS ⟨t, ht⟩ q)
  · exact QPL.congr (fun θ e => by simp only [sg, dif_neg ht])
      (QPL.const (Θ := Ξ) (m := m) (θ₀ := θ₀) (x := 0) (L := x.L) (by simpa using hx) x.p x.g)

/-! ### The row-map pieces -/

variable (hPa : ParReg Θ P θ₀) {S : Ξ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} {x : QC} (hx : 0 ≤ x.L)
  (hS : ∀ s q, QPL (fun θ e => S θ e s q) θ₀ x)
  (hcmc : ∀ s ≤ k, ∀ c : Fin (2 * M), ((Finset.univ : Finset (Fin s)).filter fun t => cls mat tr t = c).card ≤ cm)

lemma qRowA_L_nonneg : 0 ≤ (qRowA Θ cm k x).L := by
  unfold qRowA qAdd qSum qMul qCoord qPar
  dsimp only
  positivity

lemma qRowGam_L_nonneg : 0 ≤ (qRowGam Θ cm k x).L := by
  have := qRowA_L_nonneg (Θ := Θ) cm (k := k) (x := x) hΘ hx
  unfold qRowGam qAdd qSum qMul qPar
  unfold qRowA qAdd qSum qMul qCoord qPar at this ⊢
  dsimp only at this ⊢
  positivity

include hΘ hPa hx hS hcmc

lemma qpl_aRow {s : ℕ} (hs : s ≤ k) :
    QPL (fun θ e => aRow mat tr (P θ) (S θ e) (eg e) s) θ₀ (qRowA Θ cm k x) := by
  have hc : 0 ≤ (qMul (qPar Θ) x).L := by
    unfold qMul qPar
    dsimp only
    positivity
  have hcard : ((Finset.univ : Finset (Fin s)).filter fun t => cls mat tr t = oppClass mat tr s).card ≤
      min k cm := by
    refine le_min ?_ (hcmc s hs _)
    simpa using Finset.card_filter_le (Finset.univ : Finset (Fin s)) _ |>.trans (by simp [hs])
  unfold aRow
  exact (QPL.eg (m := m) (θ₀ := θ₀) s).sub (QPL.sum_ite (F := fun (t : Fin s) θ e => pg (P θ) 1 s t * sg (S θ e) 1 t)
    _ hc (fun t _ => (hPa.qpl 1 s t).mul (qpl_sg hx hS 1 t)) hcard)

end Generic

end TensorEngine.RatesGen
