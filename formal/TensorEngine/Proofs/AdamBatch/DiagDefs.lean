/- Diagonal inputs of the batch program: x_b = λ_b e_(σ b), σ injective, λ_b ≠ 0 (each training input is a multiple
   of its own coordinate vector, the inputs have pairwise disjoint supports).

   For such a batch the first layer decouples: the pre-activation h1_(t,b) = λ_b hh_t(σ b) and column σ b of U is
   trained by Adam on the history of (1/B) δx1_(r,b) act'(h1_(r,b)) λ_b only (`hh_diag_succ`), so h1_(t,b) reads the
   G-var / event coordinates of sample b only (`hh_diag_congr`, `x1_diag_congr`), and one step of its dynamics is the
   batch-1 one (`hh_diag_shift`: moving the coordinate of the transposed use of sample b at step t moves hh_(t+1)(σ b)
   through the newest gradient entry). -/
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Congr

open MeasureTheory Finset

set_option linter.deprecated false

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX

variable {d : ℕ}

/-- Diagonal inputs: every x_b (b < B) is a nonzero multiple of one standard basis vector, and distinct inputs
    use distinct basis vectors. -/
def DiagInputs (c : Cfg d) : Prop :=
  (∀ b < c.B, ∃ (j : Fin d) (a : ℝ), a ≠ 0 ∧ ∀ j', c.xs b j' = if j' = j then a else 0) ∧
  (∀ b < c.B, ∀ b' < c.B, b ≠ b' → ∀ j, c.xs b j ≠ 0 → c.xs b' j = 0)

/-- The data of diagonal inputs: x_b = λ_b e_(σ b). -/
structure DiagData (c : Cfg d) (σ : ℕ → Fin d) (lam : ℕ → ℝ) : Prop where
  inj : ∀ b b', b < c.B → b' < c.B → σ b = σ b' → b = b'
  ne : ∀ b < c.B, lam b ≠ 0
  xs : ∀ b < c.B, ∀ j, c.xs b j = if j = σ b then lam b else 0

lemma DiagInputs.data {c : Cfg d} (h : DiagInputs c) : ∃ σ lam, DiagData c σ lam := by
  classical
  haveI : Nonempty (Fin d) := ⟨(h.1 0 c.Bpos).choose⟩
  choose! σ lam hne hx using h.1
  refine ⟨σ, lam, ⟨fun b b' hb hb' hs => ?_, hne, hx⟩⟩
  by_contra hbb
  have h1 : c.xs b (σ b) ≠ 0 := by rw [hx b hb, if_pos rfl]; exact hne b hb
  have h2 := h.2 b hb b' hb' hbb (σ b) h1
  rw [hs, hx b' hb', if_pos rfl] at h2
  exact hne b' hb' h2

variable {c : Cfg d} {σ : ℕ → Fin d} {lam : ℕ → ℝ} (hD : DiagData c σ lam)
include hD

lemma h1of_diag {b : ℕ} (hb : b < c.B) (w : Fin d → ℝ) : h1of c w b = lam b * w (σ b) := by
  unfold h1of
  rw [Finset.sum_eq_single (σ b)]
  · rw [hD.xs b hb, if_pos rfl]
  · intro j _ hj
    rw [hD.xs b hb, if_neg hj, zero_mul]
  · intro h
    exact absurd (mem_univ _) h

lemma entry_diag {b : ℕ} (hb : b < c.B) (F : ℕ → ℝ) :
    ∑ b'' ∈ range c.B, F b'' * c.xs b'' (σ b) = F b * lam b := by
  rw [Finset.sum_eq_single b]
  · rw [hD.xs b hb, if_pos rfl]
  · intro b'' hb'' hne
    have hbB := mem_range.1 hb''
    rw [hD.xs b'' hbB, if_neg (fun h => hne (hD.inj b b'' hb hbB h).symm), mul_zero]
  · intro h
    exact absurd (mem_range.2 hb) h

/-- One step of the first-layer weight of the own coordinate of sample b. -/
lemma hh_diag_succ {b : ℕ} (hb : b < c.B) (u z : ℕ → ℝ) (t : ℕ) :
    hh c u z (t + 1) (σ b) = hh c u z t (σ b) - c.η * adS c (fun r : Fin (t + 1) =>
      (d1 c u z r b * c.dact (lam b * hh c u z r (σ b)) * lam b) / c.B) := by
  have hf : (fun r : Fin (t + 1) =>
      (∑ b'' ∈ range c.B, d1 c u z r b'' * c.dact (h1of c (hh c u z r) b'') * c.xs b'' (σ b)) / c.B)
      = fun r : Fin (t + 1) => (d1 c u z r b * c.dact (lam b * hh c u z r (σ b)) * lam b) / c.B := by
    funext r
    rw [entry_diag hD hb (fun b'' => d1 c u z r b'' * c.dact (h1of c (hh c u z r) b'')), h1of_diag hD hb]
  rw [hh_succ, hf]
  simp only [AdamMlp.uCarry_adam, AdamMlp.uDir_adam]

/-- The own coordinate of sample b reads the G-vars and events of sample b only. -/
lemma hh_diag_congr {b : ℕ} (hb : b < c.B) (u u' z z' : ℕ → ℝ) :
    ∀ t, (∀ r < t, u (bI c.B d r b) = u' (bI c.B d r b)) → (∀ r < t, z (eB c.B r b) = z' (eB c.B r b)) →
      u (σ b) = u' (σ b) → hh c u z t (σ b) = hh c u' z' t (σ b) := by
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
  intro hu hz h0
  cases t with
  | zero => rw [hh_zero, hh_zero]; exact h0
  | succ t =>
      have hr : ∀ r : Fin (t + 1), hh c u z r (σ b) = hh c u' z' r (σ b) := fun r =>
        ih r r.isLt (fun r' hr' => hu r' (by have := r.isLt; omega)) (fun r' hr' => hz r' (by have := r.isLt; omega)) h0
      rw [hh_diag_succ hD hb, hh_diag_succ hD hb, ih t (Nat.lt_succ_self t) (fun r' hr' => hu r' (by omega))
        (fun r' hr' => hz r' (by omega)) h0]
      congr 3
      funext r
      have hrt := r.isLt
      unfold d1
      rw [hr r, hu r (by omega), hz r (by omega)]

lemma x1_diag_congr {b : ℕ} (hb : b < c.B) (u u' z z' : ℕ → ℝ) (t : ℕ)
    (hu : ∀ r < t, u (bI c.B d r b) = u' (bI c.B d r b)) (hz : ∀ r < t, z (eB c.B r b) = z' (eB c.B r b))
    (h0 : u (σ b) = u' (σ b)) : x1 c u z t b = x1 c u' z' t b := by
  unfold x1 h1
  rw [h1of_diag hD hb, h1of_diag hD hb, hh_diag_congr hD hb u u' z z' t hu hz h0]

/-- Moving the G-var of the transposed use of sample b at step t0 (the earlier G-vars kept) moves hh_(t0+1)(σ b)
    through the newest entry of Adam's gradient history. -/
lemma hh_diag_shift {b : ℕ} (hb : b < c.B) {Fs Gs : OuterFns c.B} (u u' m : ℕ → ℝ) (t0 : ℕ)
    (hu : ∀ i < bI c.B d t0 b, u i = u' i) :
    hh c u' (idealZ c Fs Gs u' m) (t0 + 1) (σ b) = hh c u (idealZ c Fs Gs u m) t0 (σ b)
      - c.η * adS c (fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then
          ((u' (bI c.B d t0 b) - c.η * idealZ c Fs Gs u m (eB c.B t0 b))
            * c.dact (lam b * hh c u (idealZ c Fs Gs u m) t0 (σ b)) * lam b) / c.B
        else (d1 c u (idealZ c Fs Gs u m) r b * c.dact (lam b * hh c u (idealZ c Fs Gs u m) r (σ b)) * lam b) / c.B) := by
  have hz : ∀ e < eB c.B t0 b + 1, idealZ c Fs Gs u m e = idealZ c Fs Gs u' m e := fun e he =>
    idealZ_congr Fs Gs _ _ _ _ e (fun i hi => hu i (by unfold bI eB at *; omega)) (fun _ _ => rfl)
  have hlt : ∀ r < t0, bI c.B d r b < bI c.B d t0 b ∧ eB c.B r b < eB c.B t0 b + 1 := fun r hr => by
    have : r * c.B < t0 * c.B := Nat.mul_lt_mul_of_pos_right hr c.Bpos
    unfold bI eB
    omega
  have hr : ∀ r ≤ t0, hh c u (idealZ c Fs Gs u m) r (σ b) = hh c u' (idealZ c Fs Gs u' m) r (σ b) := by
    intro r hr
    refine hh_diag_congr hD hb _ _ _ _ r (fun r' hr' => hu _ (hlt r' (by omega)).1)
      (fun r' hr' => hz _ (hlt r' (by omega)).2) (hu (σ b) ?_)
    unfold bI
    omega
  rw [hh_diag_succ hD hb, ← hr t0 le_rfl]
  have hf : (fun r : Fin (t0 + 1) => (d1 c u' (idealZ c Fs Gs u' m) r b
        * c.dact (lam b * hh c u' (idealZ c Fs Gs u' m) r (σ b)) * lam b) / c.B)
      = fun r : Fin (t0 + 1) => if (r : ℕ) = t0 then
          ((u' (bI c.B d t0 b) - c.η * idealZ c Fs Gs u m (eB c.B t0 b))
            * c.dact (lam b * hh c u (idealZ c Fs Gs u m) t0 (σ b)) * lam b) / c.B
        else (d1 c u (idealZ c Fs Gs u m) r b * c.dact (lam b * hh c u (idealZ c Fs Gs u m) r (σ b)) * lam b) / c.B := by
    funext r
    have hrt := r.isLt
    by_cases hr0 : (r : ℕ) = t0
    · rw [if_pos hr0, hr0]
      unfold d1
      rw [← hr t0 le_rfl, hz (eB c.B t0 b) (by omega)]
      simp only [AdamMlp.mCarry_adam]
    · rw [if_neg hr0]
      have hrlt : (r : ℕ) < t0 := by omega
      rw [← hr r (by omega)]
      unfold d1
      rw [hu _ (hlt r hrlt).1, hz _ (hlt r hrlt).2]
  rw [hf]

end TensorEngine.Programs.AdamBatch
