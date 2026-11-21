import TensorEngine.Proofs.Programs.ClipMom.ProfileLip
import TensorEngine.Proofs.VardimPL.LayerCake

open MeasureTheory Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.ClipMom

open VardimReal

variable {I : Type*} {C : Type} {S : I → Spec C} {N : I → C → ℕ} {ν : I → ℝ}
  {F : (t : I) → ProfileRun (S t) (N t)} {Fc : (t : I) → ℝ → ProfileRun (S t) (N t)}
  {T J P : ℕ} {R Λ : ℝ} {D : ℕ → ℝ} {m : ℕ → ℕ}

/-- A single moment table for all profiles and all orders strictly before the current instruction. -/
def PrefixBounds (F : (t : I) → ProfileRun (S t) (N t)) (k : ℕ) (M : ℕ → ℕ → ℝ) : Prop :=
  ∀ t b, b < k → ∀ q, ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W b)) ∂law (S t) (N t) ≤
    ENNReal.ofReal (M b q)

variable (hB : ∀ t, Balanced (N t) R (ν t)) (hJ : ∀ t, (S t).M ≤ J)

include hB hJ

section Clipped

variable (hlip : ∀ t (K : ℝ), 1 ≤ K → (Fc t K).BoundedLip T (Λ * K ^ P))
include hlip

/-- P71 Lemma 7 with the operator-event complement integrated under the Gaussian law. -/
theorem clipped_coordinate_norm {k : ℕ} (hk : k < T) {a : ℕ} (ha : 1 ≤ a) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K → ∀ i : Fin (N t ((S t).outputClass k)),
      eLpNorm (fun W => (Fc t K).col W k i) (2 * a : ℕ) (law (S t) (N t)) ≤
        ENNReal.ofReal (B * K ^ (P * (k + 1))) := by
  let H := Kstar R (J + 1)
  let B := lipMAt H Λ (Real.sqrt R * Λ) k a
  refine ⟨max B 0, le_max_right _ _, fun t K hK i => ?_⟩
  have hΛ : 0 ≤ Λ := by simpa using (hlip t 1 le_rfl).nonneg
  have hpow : 1 ≤ K ^ P := one_le_pow₀ hK
  have hs := lipMAt_mul_le (Kstar_nonneg R (J + 1)) hΛ (mul_nonneg (Real.sqrt_nonneg R) hΛ) hpow k a
  refine ((hlip t K hK).clipped_coordinate_norm_le (hB t) (hJ t) hk ha i).trans (ENNReal.ofReal_le_ofReal ?_)
  calc lipMAt H (Λ * K ^ P) (Real.sqrt R * (Λ * K ^ P)) k a ≤ B * K ^ (P * (k + 1)) := by
        simpa only [B, H, mul_assoc, pow_mul] using hs
    _ ≤ max B 0 * K ^ (P * (k + 1)) :=
      mul_le_mul_of_nonneg_right (le_max_left _ _) (pow_nonneg (zero_le_one.trans hK) _)

/-- Averaging the clipped coordinate estimate preserves its uniform constant. -/
theorem clipped_col_moment {k : ℕ} (hk : k < T) {q : ℕ} (hq : 1 ≤ q) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom (4 * q) ((Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (B * K ^ (4 * q * (P * (k + 1)))) := by
  -- Choose the coordinate constant at order 4q before fixing the profile or clipping level.
  obtain ⟨A, hA, hcoord⟩ := clipped_coordinate_norm hB hJ hlip hk (a := 2 * q) (by omega)
  rw [show 2 * (2 * q) = 4 * q by omega] at hcoord
  refine ⟨A ^ (4 * q), pow_nonneg hA _, fun t K hK => ?_⟩
  let n := N t ((S t).outputClass k)
  let c := A * K ^ (P * (k + 1))
  have hc : 0 ≤ c := mul_nonneg hA (pow_nonneg (zero_le_one.trans hK) _)
  have hn : 0 < n := (hB t).pos _
  have hnℝ : (0 : ℝ) < n := by exact_mod_cast hn
  have hn' : (n : ℝ≥0∞) ≠ 0 := by exact_mod_cast hn.ne'
  have hm := (hlip t K hK).meas k hk
  -- Express the empirical moment as a sum of nonnegative powers divided by the width.
  have hpt (W : WIdx (S t) (N t) → ℝ) :
      ENNReal.ofReal (StableDeg.mom (4 * q) ((Fc t K).col W k)) =
        (∑ i : Fin n, ‖(Fc t K).col W k i‖ₑ ^ (4 * q)) * (n : ℝ≥0∞)⁻¹ := by
    rw [StableDeg.mom, ENNReal.ofReal_div_of_pos hnℝ, ENNReal.ofReal_natCast,
      ENNReal.ofReal_sum_of_nonneg (fun i _ => by positivity), div_eq_mul_inv]
    simp_rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_pow (abs_nonneg _)]
  -- Integrate the finite sum and apply the coordinate moment bound termwise.
  simp_rw [hpt]
  rw [lintegral_mul_const' _ _ (ENNReal.inv_ne_top.2 hn'),
    lintegral_finsetSum _ fun i _ => (hm i).enorm.pow_const _]
  calc
    _ ≤ (∑ _i : Fin n, ENNReal.ofReal c ^ (4 * q)) * (n : ℝ≥0∞)⁻¹ := by
      gcongr with i _
      exact lintegral_enorm_pow_le (hm i) (by omega) (hcoord t K hK i)
    -- All n summands have the same bound, so the positive width cancels.
    _ = ENNReal.ofReal (c ^ (4 * q)) := by
      rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm, ← mul_assoc,
        ENNReal.inv_mul_cancel hn' (ENNReal.natCast_ne_top n), one_mul, ENNReal.ofReal_pow hc]
    _ = _ := by
      dsimp only [c]
      rw [mul_pow, ← pow_mul, Nat.mul_comm (P * (k + 1)) (4 * q)]

end Clipped

variable (hc : ∀ t, (F t).Clipping (Fc t) T Λ P D m)
include hc

/-- P71 Lemma 8 with arbitrary inverse powers of the level and constants uniform over the family. -/
theorem mean_square_col_gap {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (e : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (B / K ^ e) := by
  sorry

/-- P71 (4.21)–(4.28) at one instruction, including the zeroth moment. -/
theorem profile_moment_step {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (q : ℕ) :
    ∃ B : ℝ, ∀ t, ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W k)) ∂law (S t) (N t) ≤
      ENNReal.ofReal B := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · refine ⟨1, fun t => ?_⟩
    have hn : (N t ((S t).outputClass k) : ℝ) ≠ 0 := by exact_mod_cast ((hB t).pos _).ne'
    simp only [StableDeg.mom, pow_zero, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one,
      div_self hn, lintegral_const, measure_univ, le_refl]
  let a := P * (k + 1) + 1
  obtain ⟨B, hB₀, hclip⟩ := clipped_col_moment hB hJ (fun t => (hc t).clipped) hk hq
  obtain ⟨E, hE, hgap⟩ := mean_square_col_gap hB hJ hc hk hM (2 * a * (q + 1))
  refine ⟨1 + 2 ^ (4 * q) * B + 4 * q / 3 * E, fun t => ?_⟩
  let n := N t ((S t).outputClass k)
  have : Nonempty (Fin n) := ⟨⟨0, (hB t).pos _⟩⟩
  have h := adaptive_clipping_closes_moments (μ := law (S t) (N t)) (ι := Fin n)
    (a := a) (P := P * (k + 1)) hq (Nat.succ_pos _) (Nat.le_succ _) hB₀ hE
    (y := fun i W => (F t).col W k i) (z := fun K i W => (Fc t (max K 1)).col W k i)
    ((hc t).meas k hk) (fun K => ((hc t).clipped (max K 1) (le_max_right K 1)).meas k hk)
    (fun K hK => by simpa only [max_eq_left hK, Fintype.card_fin, StableDeg.mom] using hclip t K hK)
    (fun K hK => by
      simpa only [max_eq_left hK, Fintype.card_fin, StableDeg.mom, Pi.sub_apply, sq_abs] using hgap t K hK)
  simpa only [StableDeg.mom, Fintype.card_fin] using h

/-- P71 Proposition 9 (1.1), the finite-width moment estimate for TP3 [A:215-227] and [A:366-379]. -/
theorem profile_moment_tables : ∀ k < T, ∀ q, ∃ B : ℝ, ∀ t,
    ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W k)) ∂law (S t) (N t) ≤ ENNReal.ofReal B := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! M hM using fun b (hb : b < k) => ih b hb (hb.trans hk)
    exact profile_moment_step hB hJ hc hk (M := M) fun t b hb q => hM b hb q t

#print axioms profile_moment_tables

end TensorEngine.Programs.ClipMom
