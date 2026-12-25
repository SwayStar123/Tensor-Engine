import TensorEngine.Proofs.Core.Elementary
import TensorEngine.Core.Atan
import Mathlib.Analysis.SpecialFunctions.Trigonometric.ArctanDeriv

/-! Soundness of the atan enclosure (`Core/Atan.lean`): the quadrature's `atan` instruction encloses `Real.arctan`. -/

namespace TensorEngine.Core.Interval

namespace Ival

lemma lt_half_pi_of_cos_pos {θ : ℝ} (h2 : θ ≤ 2) (hc : 0 < Real.cos θ) : θ < Real.pi / 2 := by
  by_contra h
  have := Real.cos_nonpos_of_pi_div_two_le_of_le (not_lt.mp h) (by linarith [Real.pi_gt_three])
  linarith

lemma le_arctan_of_sin_le {θ t : ℝ} (h0 : 0 ≤ θ) (h2 : θ ≤ 2) (hc : 0 < Real.cos θ)
    (h : Real.sin θ ≤ t * Real.cos θ) : θ ≤ Real.arctan t := by
  have ht : Real.tan θ ≤ t := by
    rw [Real.tan_eq_sin_div_cos, div_le_iff₀ hc]
    exact h
  rw [← Real.arctan_tan (by linarith [Real.pi_pos]) (lt_half_pi_of_cos_pos h2 hc)]
  exact Real.arctan_strictMono.monotone ht

lemma arctan_le_of_le_sin {θ t : ℝ} (h0 : 0 ≤ θ) (h2 : θ ≤ 2) (hc : 0 < Real.cos θ)
    (h : t * Real.cos θ ≤ Real.sin θ) : Real.arctan t ≤ θ := by
  have ht : t ≤ Real.tan θ := by
    rw [Real.tan_eq_sin_div_cos, le_div_iff₀ hc]
    exact h
  rw [← Real.arctan_tan (by linarith [Real.pi_pos]) (lt_half_pi_of_cos_pos h2 hc)]
  exact Real.arctan_strictMono.monotone ht

/-- The range and cosine checks shared by both sides: θ = g·2^−P ∈ [0, 2] with cos θ > 0. -/
lemma atan_angle {g : ℤ} (h0 : nonneg g = true) (h2 : leB g (pow2 (P + 1)) = true)
    (hc : (!nonneg (-(sinCosPt g P).2.lo)) = true) :
    (0 : ℝ) ≤ g / 2 ^ P ∧ (g : ℝ) / 2 ^ P ≤ 2 ∧ (0 : ℝ) < (sinCosPt g P).2.lo ∧ 0 < Real.cos (g / 2 ^ P) := by
  rw [nonneg_iff] at h0
  rw [leB_iff, pow2_eq] at h2
  simp only [Bool.not_eq_true', ← Bool.not_eq_true, nonneg_iff, not_le, Left.neg_neg_iff] at hc
  have hP := two_pow_pos P
  have hC : (0 : ℝ) < (sinCosPt g P).2.lo := by exact_mod_cast hc
  refine ⟨div_nonneg (by exact_mod_cast h0) hP.le, ?_, hC,
    lt_of_lt_of_le (div_pos hC (two_pow_pos W)) (memAt_sinCosPt g P).2.1⟩
  rw [div_le_iff₀ hP]
  have : (g : ℝ) ≤ 2 ^ (P + 1) := by exact_mod_cast h2
  rwa [pow_succ, mul_comm] at this

lemma atanBelow_sound {a : ℕ} {g : ℤ} (h : atanBelow a g = true) :
    (g : ℝ) / 2 ^ P ≤ Real.arctan ((a : ℝ) / 2 ^ P) := by
  simp only [atanBelow, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h0, h2⟩, hc⟩, hs⟩ := h
  obtain ⟨a0, a2, hC, hcos⟩ := atan_angle h0 h2 hc
  rw [leB_iff, pow2_eq] at hs
  have hP := two_pow_pos P
  have hW := two_pow_pos W
  obtain ⟨⟨-, s2⟩, ⟨c1, -⟩⟩ := memAt_sinCosPt g P
  have hs' : ((sinCosPt g P).1.hi : ℝ) * 2 ^ P ≤ a * (sinCosPt g P).2.lo := by exact_mod_cast hs
  refine le_arctan_of_sin_le a0 a2 hcos (s2.trans ?_)
  have ht : (0 : ℝ) ≤ (a : ℝ) / 2 ^ P := by positivity
  refine le_trans ?_ (mul_le_mul_of_nonneg_left c1 ht)
  rw [div_mul_div_comm, div_le_div_iff₀ hW (mul_pos hP hW)]
  nlinarith [hs', hW, hP]

lemma atanAbove_sound {a : ℕ} {g : ℤ} (h : atanAbove a g = true) :
    Real.arctan ((a : ℝ) / 2 ^ P) ≤ (g : ℝ) / 2 ^ P := by
  simp only [atanAbove, Bool.and_eq_true] at h
  obtain ⟨⟨⟨h0, h2⟩, hc⟩, hs⟩ := h
  obtain ⟨a0, a2, hC, hcos⟩ := atan_angle h0 h2 hc
  rw [leB_iff, pow2_eq] at hs
  have hP := two_pow_pos P
  have hW := two_pow_pos W
  obtain ⟨⟨s1, -⟩, ⟨-, c2⟩⟩ := memAt_sinCosPt g P
  have hs' : (a : ℝ) * (sinCosPt g P).2.hi ≤ (sinCosPt g P).1.lo * 2 ^ P := by exact_mod_cast hs
  refine arctan_le_of_le_sin a0 a2 hcos (le_trans ?_ s1)
  have ht : (0 : ℝ) ≤ (a : ℝ) / 2 ^ P := by positivity
  refine le_trans (mul_le_mul_of_nonneg_left c2 ht) ?_
  rw [div_mul_div_comm, div_le_div_iff₀ (mul_pos hP hW) hW]
  nlinarith [hs', hW, hP]

lemma half_pi_le : Real.pi / 2 ≤ (halfPiHi : ℝ) / 2 ^ P := by
  have hP := two_pow_pos P
  have h : pi.hi ≤ 2 * halfPiHi := by
    unfold halfPiHi
    omega
  have h' : (pi.hi : ℝ) ≤ 2 * halfPiHi := by exact_mod_cast h
  have hpi := (mem_pi).2
  rw [le_div_iff₀ hP] at hpi ⊢
  linarith

/-- atan at a nonnegative point. -/
lemma mem_atanPos (a : ℕ) : Mem (atanPos a) (Real.arctan ((a : ℝ) / 2 ^ P)) := by
  have ht : (0 : ℝ) ≤ (a : ℝ) / 2 ^ P := by positivity
  constructor
  · show ((if atanBelow a (atanGuess a - 4) then atanGuess a - 4 else 0 : ℤ) : ℝ) / 2 ^ P ≤ _
    split_ifs with h
    · exact atanBelow_sound h
    · simpa using Real.arctan_nonneg.mpr ht
  · show _ ≤ ((if atanAbove a (atanGuess a + 4) then atanGuess a + 4 else halfPiHi : ℤ) : ℝ) / 2 ^ P
    split_ifs with h
    · exact atanAbove_sound h
    · exact (Real.arctan_lt_pi_div_two _).le.trans half_pi_le

lemma mem_atanPt (a : ℤ) : Mem (atanPt a) (Real.arctan ((a : ℝ) / 2 ^ P)) := by
  unfold atanPt
  split_ifs with h
  · rw [nonneg_iff] at h
    have e : ((a.natAbs : ℕ) : ℝ) = a := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_nonneg (by exact_mod_cast h)]
    have := mem_atanPos a.natAbs
    rwa [e] at this
  · rw [nonneg_iff, not_le] at h
    have e : ((a.natAbs : ℕ) : ℝ) = -a := by
      rw [Nat.cast_natAbs, Int.cast_abs, abs_of_neg (by exact_mod_cast h)]
    have := memAt_neg (mem_atanPos a.natAbs)
    rwa [e, neg_div, Real.arctan_neg, neg_neg] at this

/-- **atan**. -/
theorem mem_atan {I : Ival} {x : ℝ} (hx : Mem I x) : Mem (atan I) (Real.arctan x) :=
  ⟨(mem_atanPt I.lo).1.trans (Real.arctan_strictMono.monotone hx.1),
    (Real.arctan_strictMono.monotone hx.2).trans (mem_atanPt I.hi).2⟩

end Ival

end TensorEngine.Core.Interval
