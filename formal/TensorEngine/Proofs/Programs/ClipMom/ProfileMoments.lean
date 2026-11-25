/- Uniform column moments on balanced profiles by P71 adaptive clipping. -/
import TensorEngine.Proofs.Programs.ClipMom.Gap
import TensorEngine.Proofs.Programs.ClipMom.ProfileLip
import TensorEngine.Proofs.StableDegree.Moments.GVar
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

/-- The coefficient of the inverse clipping power after integration over a balanced profile. -/
def profileGapBound (R : ℝ) (J : ℕ) (Λ : ℝ) (P : ℕ) (D : ℕ → ℝ) (m : ℕ → ℕ)
    (M : ℕ → ℕ → ℝ) (k e : ℕ) : ℝ :=
  let s := P * (2 * k) + e
  let d := |D (2 * s)|
  let a := 2 * (k + 1)
  let U : ℝ := 1 + Kstar R (J + 1) + 2 * Real.sqrt (2 * a)
  R * ((k : ℝ) + 1) * (1 + Λ) ^ (2 * k) * ((k : ℝ) + 1) *
    ((1 + d) * U ^ (2 * a) + d * ∑ b : Fin k, |M b (m (2 * s))|)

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
    let x : Fin n → ℝ := (Fc t K).col W k
    change ENNReal.ofReal ((∑ i : Fin n, |x i| ^ (4 * q)) / (n : ℝ)) =
      (∑ i : Fin n, ‖x i‖ₑ ^ (4 * q)) * (n : ℝ≥0∞)⁻¹
    rw [ENNReal.ofReal_div_of_pos hnℝ, ENNReal.ofReal_natCast n, div_eq_mul_inv,
      ENNReal.ofReal_sum_of_nonneg (fun i _ => pow_nonneg (abs_nonneg (x i)) (4 * q))]
    -- Both sums have the same width factor, so it suffices to identify each coordinate power.
    apply congrArg (fun z : ℝ≥0∞ => z * (n : ℝ≥0∞)⁻¹)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.enorm_eq_ofReal_abs, ENNReal.ofReal_pow (abs_nonneg (x i))]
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

omit hB hJ hc in
private lemma scaled_defect_product_le {K V x d u : ℝ} {s : ℕ} (hK : 0 < K)
    (hV : 1 ≤ V) (hd : 0 ≤ d) (hx : x ^ 4 ≤ d * (1 + u) / K ^ (2 * s)) :
    V * (K ^ s * x ^ 2) ≤ (1 + d) * V ^ 2 + d * u := by
  let z := K ^ s * x ^ 2
  -- Scaling the squared defect consumes exactly the decay of its fourth moment.
  have hz : z ^ 2 ≤ d * (1 + u) := calc
    z ^ 2 = x ^ 4 * K ^ (2 * s) := by
      rw [Nat.mul_comm 2 s, pow_mul K s 2]
      dsimp only [z]
      ring
    _ ≤ _ := (le_div_iff₀ (pow_pos hK _)).mp hx
  have hV₂ : 1 ≤ V ^ 2 := one_le_pow₀ hV
  -- AM–GM separates the operator and defect, and V² absorbs the constant d.
  change V * z ≤ _
  nlinarith only [mul_le_amgm (x := V) (y := z) zero_lt_one, hz,
    mul_le_mul_of_nonneg_left hV₂ hd, sq_nonneg V, sq_nonneg z]

/-- P71 Lemma 8 with the operator and predecessor moment contributions explicit. -/
theorem mean_square_col_gap_le {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (e : ℕ) :
    ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (profileGapBound R J Λ P D m M k e / K ^ e) := by
  let p := P * (2 * k)
  let s := p + e
  let q := m (2 * s)
  let d := |D (2 * s)|
  let a := 2 * (k + 1)
  let U : ℝ := 1 + Kstar R (J + 1) + 2 * Real.sqrt (2 * a)
  let A := R * ((k : ℝ) + 1) * (1 + Λ) ^ (2 * k)
  intro t K hK
  have hK₀ : 0 < K := lt_of_lt_of_le zero_lt_one hK
  have hR := zero_le_one.trans (hB t).R_one_le
  have hΛ : 0 ≤ Λ := by simpa using ((hc t).clipped 1 le_rfl).nonneg
  have hd : 0 ≤ d := abs_nonneg _
  have hA : 0 ≤ A := by
    dsimp only [A]
    positivity
  let c := A * ((k : ℝ) + 1) / K ^ e
  have hc₀ : 0 ≤ c := by
    dsimp only [c]
    positivity
  let moment := fun (b : ℕ) (W : WIdx (S t) (N t) → ℝ) => StableDeg.mom q ((F t).col W b)
  -- Extract the level dependence of the clipped Lipschitz constant.
  have hpow : 1 ≤ K ^ P := one_le_pow₀ hK
  have hbase : 1 + Λ * K ^ P ≤ (1 + Λ) * K ^ P := by
    simpa only [add_mul, one_mul] using add_le_add hpow (le_refl (Λ * K ^ P))
  have hcoef : R * ((k : ℝ) + 1) * (1 + Λ * K ^ P) ^ (2 * k) ≤ A * K ^ p := calc
    _ ≤ R * ((k : ℝ) + 1) * ((1 + Λ) * K ^ P) ^ (2 * k) :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hbase _) (by positivity)
    _ = _ := by simp only [A, p, mul_pow, ← pow_mul, mul_assoc]
  have hpt (W : WIdx (S t) (N t) → ℝ) :
      StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k) ≤
        c * (1 + d) * (1 + opNormMax (S t) (N t) W) ^ (2 * a) +
          ∑ b : Fin k, c * d * moment b W := by
    let V := (1 + opNormMax (S t) (N t) W) ^ a
    let δ := fun l => rowSize (N t) ((S t).inputClass l)
      ((F t).input l ((F t).paddedHistory W l) - (Fc t K).input l ((F t).paddedHistory W l))
    have hV : 1 ≤ V := one_le_pow₀ (by linarith only [opNormMax_nonneg (S t) (N t) W])
    have hV₂ : V ^ 2 = (1 + opNormMax (S t) (N t) W) ^ (2 * a) := by
      rw [Nat.mul_comm 2 a, pow_mul (1 + opNormMax (S t) (N t) W) a 2]
    have hterm (l : ℕ) (hl : l ∈ range (k + 1)) :
        V * (K ^ s * δ l ^ 2) ≤ (1 + d) * V ^ 2 + d * ∑ b : Fin k, moment b W := by
      have hlk : l ≤ k := Nat.lt_succ_iff.mp (mem_range.mp hl)
      -- Each defect reads only a subprefix of the k columns covered by the table.
      have hprefix : (∑ b : Fin l, moment b W) ≤ ∑ b : Fin k, moment b W := by
        rw [Fin.sum_univ_eq_sum_range (fun b => moment b W) l,
          Fin.sum_univ_eq_sum_range (fun b => moment b W) k]
        exact sum_le_sum_of_subset_of_nonneg (range_mono hlk) fun _ _ _ => StableDeg.mom_nonneg _ _
      have hx := (hc t).defect (2 * s) K hK l (hlk.trans_lt hk) W
      change δ l ^ 4 ≤ D (2 * s) / K ^ (2 * s) * (1 + ∑ b : Fin l, moment b W) at hx
      rw [div_mul_eq_mul_div] at hx
      apply scaled_defect_product_le hK₀ hV hd
      refine hx.trans (div_le_div_of_nonneg_right ?_ (pow_nonneg hK₀.le _))
      exact mul_le_mul (le_abs_self _) (add_le_add le_rfl hprefix)
        (add_nonneg zero_le_one (sum_nonneg fun _ _ => StableDeg.mom_nonneg _ _)) hd
    -- Transfer K^p from the pathwise estimate into the scaled defects, leaving K^(-e).
    calc
      _ ≤ R * ((k : ℝ) + 1) * (1 + Λ * K ^ P) ^ (2 * k) * V * ∑ l ∈ range (k + 1), δ l ^ 2 :=
        ((hc t).clipped K hK).col_gap_sq (hc t).toExecutes (hB t) hk W
      _ ≤ A * K ^ p * V * ∑ l ∈ range (k + 1), δ l ^ 2 :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hcoef (zero_le_one.trans hV))
          (sum_nonneg fun _ _ => sq_nonneg _)
      _ = A / K ^ e * ∑ l ∈ range (k + 1), V * (K ^ s * δ l ^ 2) := by
        simp only [← mul_sum, show K ^ s = K ^ p * K ^ e from pow_add K p e]
        rw [div_mul_eq_mul_div, eq_div_iff (pow_pos hK₀ e).ne']
        ring
      _ ≤ A / K ^ e * ∑ _l ∈ range (k + 1), ((1 + d) * V ^ 2 + d * ∑ b : Fin k, moment b W) :=
        mul_le_mul_of_nonneg_left (sum_le_sum hterm) (div_nonneg hA (pow_nonneg hK₀.le _))
      _ = _ := by
        rw [sum_const, card_range, nsmul_eq_mul, Nat.cast_add, Nat.cast_one, hV₂, ← mul_sum]
        dsimp only [c]
        ring
  -- The Gaussian operator bound supplies the same moment constant U at every profile.
  have hJ' : ((S t).M : ℝ) ≤ (J : ℝ) + 1 :=
    (show ((S t).M : ℝ) ≤ (J : ℝ) by exact_mod_cast hJ t).trans (by linarith)
  have hJ₁ : (1 : ℝ) ≤ J + 1 := by linarith [Nat.cast_nonneg (α := ℝ) J]
  have hU : 0 ≤ U := by
    have := Kstar_nonneg R (J + 1)
    dsimp only [U]
    positivity
  have hmeas : Measurable fun W => 1 + opNormMax (S t) (N t) W :=
    measurable_const.add (measurable_opNormMax _ _)
  have hop : ∫⁻ W, ENNReal.ofReal ((1 + opNormMax (S t) (N t) W) ^ (2 * a)) ∂law (S t) (N t) ≤
      ENNReal.ofReal (U ^ (2 * a)) := by
    have ha : 1 ≤ a := by
      dsimp only [a]
      omega
    have hLp := eLpNorm_add_opNormMax_le (S t) (N t) (hB t) hJ' hJ₁ ha zero_le_one
    have hi := lintegral_enorm_pow_le hmeas (show 2 * a ≠ 0 by omega) hLp
    rw [ENNReal.ofReal_pow hU]
    refine (lintegral_congr fun W => ?_).trans_le hi
    have hpos := add_nonneg zero_le_one (opNormMax_nonneg (S t) (N t) W)
    rw [Real.enorm_eq_ofReal hpos, ENNReal.ofReal_pow hpos]
  -- Index the integral bound by Fin k so each table lookup carries its prefix bound.
  have hi : ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
      ENNReal.ofReal (c * (1 + d) * U ^ (2 * a) + ∑ b : Fin k, c * d * |M b q|) :=
    lintegral_ofReal_le (ι := Fin k) (μ := law (S t) (N t)) univ
      (g := fun b => moment b.val) (c := fun _ => c * d) (b := fun b => |M b.val q|)
      (mul_nonneg hc₀ (add_nonneg zero_le_one hd)) (pow_nonneg hU (2 * a))
      (fun _ => mul_nonneg hc₀ hd) (fun _ => abs_nonneg _) (hmeas.pow_const (2 * a))
      (fun b => StableDeg.measurable_mom q (measurable_pi_iff.2 ((hc t).meas b (b.isLt.trans hk))))
      (fun W => pow_nonneg (add_nonneg zero_le_one (opNormMax_nonneg _ _ W)) _)
      (fun _ _ => StableDeg.mom_nonneg _ _) hpt hop
      (fun b _ => (hM t b b.isLt q).trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
  refine hi.trans (ENNReal.ofReal_le_ofReal ?_)
  change _ ≤ A * ((k : ℝ) + 1) * ((1 + d) * U ^ (2 * a) + d * ∑ b : Fin k, |M b q|) / K ^ e
  apply le_of_eq
  rw [← mul_sum]
  dsimp only [c]
  ring

/-- P71 Lemma 8 with arbitrary inverse powers of the level and constants uniform over the family. -/
theorem mean_square_col_gap {k : ℕ} (hk : k < T) {M : ℕ → ℕ → ℝ} (hM : PrefixBounds F k M) (e : ℕ) :
    ∃ B : ℝ, 0 ≤ B ∧ ∀ t (K : ℝ), 1 ≤ K →
      ∫⁻ W, ENNReal.ofReal (StableDeg.mom 2 ((F t).col W k - (Fc t K).col W k)) ∂law (S t) (N t) ≤
        ENNReal.ofReal (B / K ^ e) := by
  let B := profileGapBound R J Λ P D m M k e
  refine ⟨max B 0, le_max_right _ _, fun t K hK => ?_⟩
  exact (mean_square_col_gap_le hB hJ hc hk hM e t K hK).trans (ENNReal.ofReal_le_ofReal
    (div_le_div_of_nonneg_right (le_max_left B 0) (pow_nonneg (zero_le_one.trans hK) e)))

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

/-- P71 Proposition 9 gives one column moment table for the whole family of balanced profiles. -/
theorem profile_moment_tables : ∀ k < T, ∀ q, ∃ B : ℝ, ∀ t,
    ∫⁻ W, ENNReal.ofReal (StableDeg.mom q ((F t).col W k)) ∂law (S t) (N t) ≤ ENNReal.ofReal B := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    choose! M hM using fun b (hb : b < k) => ih b hb (hb.trans hk)
    exact profile_moment_step hB hJ hc hk (M := M) fun t b hb q => hM b hb q t

#print axioms mean_square_col_gap_le
#print axioms profile_moment_tables

end TensorEngine.Programs.ClipMom
