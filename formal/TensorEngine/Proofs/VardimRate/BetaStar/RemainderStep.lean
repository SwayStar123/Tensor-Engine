-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.InverseIdentity
import TensorEngine.Proofs.VardimRate.BetaStar.RemainderFit

open MeasureTheory Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar.Program

variable {C : Type} [Fintype C] [Nonempty C] [DecidableEq C] (P : Program C)

/-- The empty prefix fits with zero parameters. -/
theorem fit_empty (n : C → ℕ) (x : P.Sample n) (p : ℕ) (R : ℝ) (K : P.Radii R) (Y : ℝ) :
    Nonempty (P.RawFit n x p K 1 Y 0) := by
  let θ : P.Params := ⟨0, 0, 0⟩
  refine ⟨{ θ := θ
            prefix_bound := ?_
            bound := ?_
            actual_a := ?_
            actual_mu := ?_
            stein := ?_
            first_error := ?_
            g_error := ?_
            h_error := ?_
            padding_h := ?_
            padding_g := ?_ }⟩
  · intro t ht
    exact ⟨fun r _ hr => (Nat.not_lt_zero r.val (hr.trans_le ht)).elim,
      fun r hr => (Nat.not_lt_zero r.val (hr.trans_le ht)).elim⟩
  · exact ⟨fun _ _ => ⟨by simpa [θ] using (K.positive P.T).le,
                       by simpa [θ] using (K.positive P.T).le⟩,
            fun _ => by simpa [θ] using (K.positive P.T).le⟩
  · exact fun t _ ht => (Nat.not_lt_zero t.val ht).elim
  all_goals exact fun t ht => (Nat.not_lt_zero t.val ht).elim

/-- Extend the fit by one query, tracking the fresh, reversed and reused directions. -/
theorem fit_step (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) (s : ℕ) (hs : s < P.T)
    (B : ℝ) (hB : 0 < B) :
    ∃ B' > (0 : ℝ), ∀ n, Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y →
        P.RawFit n x p K B Y s → Nonempty (P.RawFit n x p K B' Y (s+1)) := by
  have hpl : MomentTransfer := pl_average_error
  have hinv := @Queries.inverse_free
  have hstein := P.stein_step p q hp ⟨s, hs⟩
  sorry

/-- The forward induction constructs one causal fit with unnormalized row errors. -/
theorem fit_raw (p q : ℕ) (hp : P.Valid p q) (hD : 1 ≤ P.depth)
    (R : ℝ) (hR : 1 ≤ R) (K : P.Radii R) (M : ℝ) (hM : 0 < M) :
    ∃ B > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.RawFit n x p K B Y P.T) := by
  suffices h : ∀ s ≤ P.T, ∃ B > (0 : ℝ), ∀ (n : C → ℕ), Balanced n R (minDim n) →
      ∀ (x : P.Sample n) (δ Y : ℝ), 0 < δ → δ ≤ 1 → 1 ≤ Y →
        Y ≤ (minDim n : ℝ) ^ exponent P.depth p (P.outDegree p q) →
        P.Good n x p q (K.radius P.T) M δ Y → Nonempty (P.RawFit n x p K B Y s) from
    h P.T le_rfl
  intro s hs
  induction s with
  | zero => exact ⟨1, zero_lt_one, fun n _ x _ Y _ _ _ _ _ => P.fit_empty n x p R K Y⟩
  | succ s ih =>
    obtain ⟨B, hB, h⟩ := ih (Nat.le_of_succ_le hs)
    obtain ⟨B', hB', h'⟩ := P.fit_step p q hp hD R hR K M hM s hs B hB
    refine ⟨B', hB', fun n hn x δ Y hd hd1 hY hYU hg => ?_⟩
    obtain ⟨J⟩ := h n hn x δ Y hd hd1 hY hYU hg
    exact h' n hn x δ Y hd hd1 hY hYU hg J

end TensorEngine.VardimReal.BetaStar.Program
