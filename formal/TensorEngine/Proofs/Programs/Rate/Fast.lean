/- Superpolynomial rates: bad-event probabilities that are O(n⁻ˢ) for every s (`netsor_measurable_master_rate`
   at every polynomial order, gap G5a). They are closed under domination, sums and finite sums, contain the indicator of n < N, and give
   the rate n⁻². -/
import TensorEngine.Proofs.Programs.Rate.Ideal

open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

/-- Rate n⁻ˢ for every s. -/
def FastRate (a : ℕ → ℝ≥0∞) : Prop :=
  ∀ s : ℕ, InvPowRate s a

theorem rateClosed_fastRate : RateClosed FastRate where
  zero s := (rateClosed_invPow s).zero
  mono h hb s := (rateClosed_invPow s).mono h (hb s)
  add ha hb s := (rateClosed_invPow s).add (ha s) (hb s)

namespace FastRate

variable {a b : ℕ → ℝ≥0∞}

lemma mono (h : ∀ n, 1 ≤ n → a n ≤ b n) (hb : FastRate b) : FastRate a := fun s =>
  (hb s).imp fun _ ⟨hC, hb⟩ => ⟨hC, fun n hn => (h n hn).trans (hb n hn)⟩

lemma of_pos (h1 : ∀ n, a n ≤ 1) (h : ∀ s : ℕ, 1 ≤ s → InvPowRate s a) : FastRate a := by
  intro s
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · exact ⟨1, ENNReal.one_ne_top, fun n _ => by simpa using h1 n⟩
  exact h s hs

/-- The indicator of n < N is O(n⁻ˢ) for every s. -/
lemma below (N : ℕ) : FastRate fun n => if n < N then 1 else 0 := fun s => by
  refine ⟨(N : ℝ≥0∞) ^ s, ENNReal.pow_ne_top (ENNReal.natCast_ne_top N), fun n hn => ?_⟩
  dsimp only
  split_ifs with h
  · have hn0 : (n : ℝ≥0∞) ^ s ≠ 0 := pow_ne_zero _ (by exact_mod_cast (show n ≠ 0 by omega))
    rw [ENNReal.le_div_iff_mul_le (Or.inl hn0) (Or.inl (ENNReal.pow_ne_top (ENNReal.natCast_ne_top n))),
      one_mul]
    exact pow_le_pow_left₀ bot_le (by exact_mod_cast h.le) s
  · exact bot_le

lemma invSqRate (h : FastRate a) : InvSqRate a := h 2

end FastRate

end TensorEngine.Rate
