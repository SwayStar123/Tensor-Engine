import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.MuonBatch.Defs
import TensorEngine.Proofs.SpanBatch.Cols

set_option linter.deprecated false

open Finset

noncomputable section

namespace TensorEngine.Programs.GenX.MuonBatch

open TensorEngine.Programs.GenX.Muon (coreIter nsCore gramTr gramN nzExec)

section RowFns

variable {C : Cfg} {μ : ℝ} {ks : ℕ} {nz : ℝ → ℝ} {act dact : ℝ → ℝ} {dl : ℕ → ℝ → ℝ} {η lam : ℝ}

lemma h1B_eq (u m : ℕ → ℝ) (p : ℕ) :
    h1B C μ ks nz act dact η lam u m p = (∑ k : Fin C.d, C.x (p % C.B) k * u k)
      - η / C.B * ∑ w : Fin (p / C.B), ∑ a : Fin C.B, C.ker a (p % C.B) *
        ((u (C.lay.bIdx (w * C.B + a)) - lam * ∑ w' : Fin w, ∑ r : Fin ((w' + 1) * C.B),
            (∑ s : Fin ((w' + 1) * C.B), coreB C μ ks nz m w' s r * m (C.lay.qIdx s (w * C.B + a)))
              * act (h1B C μ ks nz act dact η lam u m r))
          * dact (h1B C μ ks nz act dact η lam u m (w * C.B + a))) := by
  simpa only [SpanBatch.decay_one, one_mul] using
    SpanBatch.h1_expand (C := C) (c := fun _ => 1) (K := coreB C μ ks nz) (act := act) (dact := dact)
      (η := η) (lam := lam) u m p

lemma h2B_eq (u m : ℕ → ℝ) (p : ℕ) :
    h2B C μ ks nz act dact dl η lam u m p = u (C.lay.fIdx p) - lam * ∑ w : Fin (p / C.B), ∑ s : Fin ((w + 1) * C.B),
      (∑ r : Fin ((w + 1) * C.B), coreB C μ ks nz m w s r * m (C.lay.pIdx r p))
        * d2B C μ ks nz act dact dl η lam u m s := by
  simpa only [SpanBatch.decay_one, one_mul] using
    SpanBatch.h2_eq_delta (C := C) (c := fun _ => 1) (K := coreB C μ ks nz) (act := act) (dact := dact)
      (dl := dl) (η := η) (lam := lam) u m p

/-- The factor Gram blocks read only their own history. -/
lemma gramB_congr (m m' : ℕ → ℝ) {N : ℕ} (hN : N ≤ C.lay.S)
    (h : ∀ b < C.lay.bS N, m b = m' b) : gxB C m N = gxB C m' N ∧ gdB C m N = gdB C m' N := by
  have hgx : gxB C m N = gxB C m' N := by
    ext r s
    simp only [gxB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos_lt_bsz (by omega)) (by omega))
  have hgd : gdB C m N = gdB C m' N := by
    ext r s
    simp only [gdB, Matrix.of_apply]
    have hr := r.isLt
    have hs := s.isLt
    exact h _ (C.lay.lt_bS' (pos2_lt_bsz (by omega)) (by omega))
  exact ⟨hgx, hgd⟩

/-- The core of step w reads the moments below the start of block (w + 1) B only. -/
lemma coreB_congr (m m' : ℕ → ℝ) {w : ℕ} (hw : (w + 1) * C.B ≤ C.lay.S)
    (h : ∀ b < C.lay.bS ((w + 1) * C.B), m b = m' b) :
    coreB C μ ks nz m w = coreB C μ ks nz m' w := by
  obtain ⟨hx, hd⟩ := gramB_congr m m' hw h
  simp only [coreB, hx, hd]

lemma core_causal (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) :
    SpanBatch.Causal C (muCore C μ ks nz) :=
  fun m m' _ hw h => congrArg (fun M => fun i j => M i j) (coreB_congr m m' (Nat.mul_le_mul_right _ hw) h)

/-- h1 of column p < nb reads the G-vars and moments below the start of block p only. -/
lemma h1B_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i < C.lay.bS p, u i = u' i) → (∀ b < C.lay.bS p, m b = m' b) →
      h1B C μ ks nz act dact η lam u m p = h1B C μ ks nz act dact η lam u' m' p :=
  SpanBatch.h1_congr (core_causal C μ ks nz) u u' m m'

lemma h2B_congr2 (u u' m m' : ℕ → ℝ) :
    ∀ p < C.lay.nb, (∀ i ≤ C.lay.fIdx p, u i = u' i) → (∀ b < C.lay.fIdx p, m b = m' b) →
      h2B C μ ks nz act dact dl η lam u m p = h2B C μ ks nz act dact dl η lam u' m' p ∧
        vB C μ ks nz act dact dl η lam u m p = vB C μ ks nz act dact dl η lam u' m' p :=
  SpanBatch.h2_congr (core_causal C μ ks nz) u u' m m'

lemma d2B_congr2 (u u' m m' : ℕ → ℝ) {p : ℕ} (hp : p < C.lay.nb) (hu : ∀ i ≤ C.lay.fIdx p, u i = u' i)
    (hm : ∀ b ≤ C.lay.outIdx p, m b = m' b) :
    d2B C μ ks nz act dact dl η lam u m p = d2B C μ ks nz act dact dl η lam u' m' p :=
  SpanBatch.delta_congr (core_causal C μ ks nz) u u' m m' hp hu hm

end RowFns

section Cols

variable (C : Cfg) (μ : ℝ) (ks : ℕ) (nz : ℝ → ℝ) (act dact : ℝ → ℝ) (dl : ℕ → ℝ → ℝ) (η lam : ℝ)

/-- δx1 of column q = t B + a in terms of the G-vars and moments (the weight of sample a of step t in h1). -/
abbrev dx1B := SpanBatch.dx1 C (fun _ => 1) (muCore C μ ks nz) act dact η lam

lemma h1B_col (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1B C μ ks nz act dact η lam u m (t * C.B + b) = (∑ k : Fin C.d, C.x b k * u k)
      - η / C.B * ∑ w : Fin t, ∑ a : Fin C.B, C.ker a b *
        (dx1B C μ ks nz act dact η lam u m w a * dact (h1B C μ ks nz act dact η lam u m (w * C.B + a))) :=
  SpanBatch.h1_col C (fun _ => 1) (muCore C μ ks nz) act dact η lam u m t hb

lemma h1B_col_succ (u m : ℕ → ℝ) (t : ℕ) {b : ℕ} (hb : b < C.B) :
    h1B C μ ks nz act dact η lam u m ((t + 1) * C.B + b) = h1B C μ ks nz act dact η lam u m (t * C.B + b)
      - η / C.B * ∑ a : Fin C.B, C.ker a b *
        (dx1B C μ ks nz act dact η lam u m t a * dact (h1B C μ ks nz act dact η lam u m (t * C.B + a))) := by
  simpa only [SpanBatch.decay_one, one_mul] using SpanBatch.h1_col_succ C (fun _ => 1) (muCore C μ ks nz) act dact η lam u m t hb

end Cols

end TensorEngine.Programs.GenX.MuonBatch
