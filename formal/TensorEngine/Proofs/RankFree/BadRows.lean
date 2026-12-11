-- owner: S-G5rf
import TensorEngine.Proofs.RankFree.FrozenStats
import TensorEngine.Proofs.RankFree.GrowthBounds

open MeasureTheory
open scoped Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

variable {M K L : ℕ} (P : Program M K L)

/-- A strictly subcritical mixed power can be absorbed into a pure selected-coordinate
power plus the critical square of the other coordinate. -/
lemma mixed_power_absorb {α : ℝ} (hα₀ : 0 ≤ α) (hα : α < 2) :
    ∃ m : ℕ, ∀ a b : ℝ, 1 ≤ a → 1 ≤ b → a * b ^ α ≤ a ^ m + b ^ 2 := by
  have hd : 0 < 2 - α := sub_pos.mpr hα
  obtain ⟨m, hm⟩ := exists_nat_ge (1 / (2 - α))
  have hm' : 1 ≤ (m : ℝ) * (2 - α) := (div_le_iff₀ hd).1 hm
  refine ⟨m * 2 + 1, fun a b ha hb => ?_⟩
  have ha₀ : 0 ≤ a := zero_le_one.trans ha
  have hb₀ : 0 ≤ b := zero_le_one.trans hb
  by_cases hab : a ^ m ≤ b
  · have he : a ≤ b ^ (2 - α) := by
      calc
        a = a ^ (1 : ℝ) := (Real.rpow_one a).symm
        _ ≤ a ^ ((m : ℝ) * (2 - α)) := Real.rpow_le_rpow_of_exponent_le ha hm'
        _ = (a ^ m) ^ (2 - α) := by rw [Real.rpow_mul ha₀, Real.rpow_natCast]
        _ ≤ b ^ (2 - α) := Real.rpow_le_rpow (pow_nonneg ha₀ _) hab hd.le
    calc
      _ ≤ b ^ (2 - α) * b ^ α := mul_le_mul_of_nonneg_right he (Real.rpow_nonneg hb₀ _)
      _ = b ^ 2 := by
        rw [← Real.rpow_add (zero_lt_one.trans_le hb), sub_add_cancel, Real.rpow_two]
      _ ≤ _ := le_add_of_nonneg_left (pow_nonneg ha₀ _)
  · have hh : b ^ α ≤ b ^ 2 := by
      rw [← Real.rpow_two]
      exact Real.rpow_le_rpow_of_exponent_le hb hα.le
    calc
      _ ≤ a * (a ^ m) ^ 2 :=
        mul_le_mul_of_nonneg_left (hh.trans (pow_le_pow_left₀ hb₀ (le_of_not_ge hab) _)) ha₀
      _ = a ^ (m * 2 + 1) := by rw [← pow_mul, pow_succ']
      _ ≤ _ := le_add_of_nonneg_right (sq_nonneg b)

/-- After taking q-th powers, mixed growth costs a selected polynomial and an unselected square. -/
lemma mixed_power_growth {k d q : ℕ} {S : Set ℕ} {f : Kernel k d} {θ₀ : Row d} (hq : 0 < q)
    (hg : MixedGrowth S q f θ₀) :
    ∃ ρ > 0, ∃ B ≥ 0, ∃ p : ℕ, ∀ u a, ‖a - θ₀‖ ≤ ρ →
      |f (u, a)| ^ q ≤ B * ((1 + ‖mask S u‖) ^ p + (1 + ‖mask Sᶜ u‖) ^ 2) := by
  obtain ⟨ρ, hρ, A, hA, p₁, p₂, α, hα₀, hα, hf⟩ := hg
  have hqr : (0 : ℝ) < q := Nat.cast_pos.mpr hq
  obtain ⟨m, hm⟩ := mixed_power_absorb (mul_nonneg hα₀ hqr.le) ((lt_div_iff₀ hqr).1 hα)
  let D : ℝ := 2 ^ (q - 1)
  have hD : 1 ≤ D := one_le_pow₀ (by norm_num)
  let p := max (p₁ * q) (p₂ * q * m)
  refine ⟨ρ, hρ, 2 * (A ^ q * D ^ 2), by positivity, p, fun u a ha => ?_⟩
  let x := 1 + ‖mask S u‖
  let y := 1 + ‖mask Sᶜ u‖
  have hx : 1 ≤ x := le_add_of_nonneg_right (norm_nonneg _)
  have hy : 1 ≤ y := le_add_of_nonneg_right (norm_nonneg _)
  have hx0 := zero_le_one.trans hx
  have hy0 := zero_le_one.trans hy
  let U := x ^ p₁
  let V := x ^ p₂ * y ^ α
  let W := y ^ (2 / (q : ℝ))
  have hU : 0 ≤ U := pow_nonneg hx0 _
  have hV : 0 ≤ V := mul_nonneg (pow_nonneg hx0 _) (Real.rpow_nonneg hy0 _)
  have hW : 0 ≤ W := Real.rpow_nonneg hy0 _
  have hpow (b : ℝ) : (y ^ b) ^ q = y ^ (b * (q : ℝ)) := by
    rw [← Real.rpow_natCast, Real.rpow_mul hy0]
  have hU' : U ^ q ≤ x ^ p := by
    dsimp only [U]
    rw [← pow_mul]
    exact pow_le_pow_right₀ hx (le_max_left _ _)
  have hV' : V ^ q ≤ x ^ p + y ^ 2 := by
    dsimp only [V]
    rw [mul_pow, ← pow_mul, hpow]
    exact (hm (x ^ (p₂ * q)) y (one_le_pow₀ hx) hy).trans
      (add_le_add (by rw [← pow_mul]; exact pow_le_pow_right₀ hx (le_max_right _ _)) le_rfl)
  have hW' : W ^ q = y ^ 2 := by
    dsimp only [W]
    rw [hpow, div_mul_cancel₀ _ hqr.ne', Real.rpow_two]
  have hh : (U + V + W) ^ q ≤ D ^ 2 * (U ^ q + V ^ q + W ^ q) := by
    calc
      _ ≤ D * ((U + V) ^ q + W ^ q) := add_pow_le (add_nonneg hU hV) hW q
      _ ≤ D * (D * (U ^ q + V ^ q) + D * W ^ q) :=
        mul_le_mul_of_nonneg_left (add_le_add (add_pow_le hU hV q)
          (le_mul_of_one_le_left (pow_nonneg hW _) hD)) (zero_le_one.trans hD)
      _ = _ := by ring
  change |f (u, a)| ^ q ≤ 2 * (A ^ q * D ^ 2) * (x ^ p + y ^ 2)
  calc
    _ ≤ (A * (U + V + W)) ^ q := pow_le_pow_left₀ (abs_nonneg _) (hf u a ha) _
    _ ≤ A ^ q * (D ^ 2 * (U ^ q + V ^ q + W ^ q)) := by
      rw [mul_pow]
      exact mul_le_mul_of_nonneg_left hh (pow_nonneg hA _)
    _ ≤ _ := by
      rw [← mul_assoc, show 2 * (A ^ q * D ^ 2) * (x ^ p + y ^ 2) =
        (A ^ q * D ^ 2) * (2 * (x ^ p + y ^ 2)) by ring]
      exact mul_le_mul_of_nonneg_left (by linarith only [hU', hV', hW']) (by positivity)

/-- L^q error restricted to rows that differ by more than the cutoff. -/
def Program.badRowError {k d n : ℕ} (q : ℕ) (δ : ℝ) (W : Draw M n)
    (a a₀ : Row d) (f : Kernel k d) : ℝ :=
  avg fun i => if δ < ‖P.rows k n W i - P.frozenRows k n W i‖ then
    |f (P.rows k n W i, a) - f (P.frozenRows k n W i, a₀)| ^ q else 0

/-- Fraction of rows whose coupled error exceeds the cutoff. -/
def Program.badRowFraction {k n : ℕ} (δ : ℝ) (W : Draw M n) : ℝ :=
  avg fun i => if δ < ‖P.rows k n W i - P.frozenRows k n W i‖ then 1 else 0

lemma bad_fraction_nonneg {k n : ℕ} (δ : ℝ) (W : Draw M n) :
    0 ≤ P.badRowFraction (k := k) δ W := by
  unfold Program.badRowFraction avg
  refine div_nonneg (Finset.sum_nonneg fun i _ => ?_) (Nat.cast_nonneg _)
  split_ifs <;> positivity

/-- The square-error coupling bounds the fraction outside the row cutoff. -/
lemma bad_fraction_le {k n : ℕ} {δ : ℝ} (hδ : 0 < δ) (W : Draw M n) :
    P.badRowFraction (k := k) δ W ≤
      (avg fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2) / δ ^ 2 := by
  unfold Program.badRowFraction avg
  rw [div_right_comm _ (n : ℝ) (δ ^ 2)]
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
  rw [Finset.sum_div]
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs with hi
  · apply (le_div_iff₀ (sq_pos_of_pos hδ)).2
    rw [one_mul]
    have hn : δ ^ 2 ≤ ‖P.rows k n W i - P.frozenRows k n W i‖ ^ 2 :=
      pow_le_pow_left₀ hδ.le hi.le 2
    exact hn.trans (by simpa [sq_abs, Pi.sub_apply] using
      Stab.norm_pow_le_sum (P.rows k n W i - P.frozenRows k n W i) (m := 2) (by decide))
  · positivity

lemma bad_fraction_rate (mode : Mode) {k : ℕ} {δ : ℝ} (hδ : 0 < δ) (h : P.frozenCv mode.rate k) :
    Conv mode.rate (fun n W => P.badRowFraction (k := k) δ W) 0 := by
  intro ε hε
  refine mode.rate_mono (fun n => measure_mono (fun W hW => ?_))
    (h (ε * δ ^ 2) (by positivity))
  change ε ≤ |P.badRowFraction (k := k) δ W - 0| at hW
  rw [sub_zero, abs_of_nonneg (bad_fraction_nonneg P δ W)] at hW
  have he := (le_div_iff₀ (sq_pos_of_pos hδ)).1 (hW.trans (bad_fraction_le P hδ W))
  exact he.trans (by simp only [sub_zero]; exact le_abs_self _)

/-- Truncating the integrand, rather than the underlying rows, keeps the power
average on the exceptional rows small. -/
lemma avg_restrict_pow_le {n p : ℕ} (s : Fin n → Prop) (u : Row n)
    (hu : ∀ i, 0 ≤ u i) {R : ℝ} (hR : 0 < R) :
    avg (fun i => if s i then u i ^ p else 0) ≤
      R ^ p * avg (fun i => if s i then 1 else 0) + avg (fun i => u i ^ (p + 1)) / R := by
  calc
    _ ≤ avg (fun i => R ^ p * (if s i then 1 else 0) + u i ^ (p + 1) / R) := by
      unfold avg
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg n)
      apply Finset.sum_le_sum
      intro i _
      by_cases hs : s i
      · simp only [ite_eq_left hs, mul_one]
        by_cases hsmall : u i ≤ R
        · exact (pow_le_pow_left₀ (hu i) hsmall _).trans
            (le_add_of_nonneg_right (div_nonneg (pow_nonneg (hu i) _) hR.le))
        · have hh : u i ^ p ≤ u i ^ (p + 1) / R := by
            apply (le_div_iff₀ hR).2
            rw [pow_succ]
            exact mul_le_mul_of_nonneg_left (le_of_not_ge hsmall) (pow_nonneg (hu i) _)
          exact hh.trans (le_add_of_nonneg_left (pow_nonneg hR.le _))
      · simp only [ite_eq_right hs, mul_zero, zero_add]
        exact div_nonneg (pow_nonneg (hu i) _) hR.le
    _ = _ := by
      unfold avg
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_div, add_div]
      simp only [div_eq_mul_inv]
      ring

/-- Uniform control of the next moment transfers a vanishing row fraction to
a vanishing restricted power average, in either rate mode. -/
lemma restricted_pow_rate {M p : ℕ} (mode : Mode)
    (s : ∀ n, Draw M n → Fin n → Prop) (u : ∀ n, Draw M n → Row n)
    (hu : ∀ n W i, 0 ≤ u n W i)
    (hfull : mode.bdd fun n W => avg (fun i => u n W i ^ (p + 1)))
    (hfrac : Conv mode.rate (fun n W => avg fun i => if s n W i then 1 else 0) 0) :
    Conv mode.rate (fun n W => avg fun i => if s n W i then u n W i ^ p else 0) 0 := by
  apply mode.cv_zero_of_cutoff hfull hfrac
  intro B ε hε
  let R := 2 * (|B| + 1) / ε
  have hR : 0 < R := by dsimp [R]; positivity
  let δ := ε / (2 * (R ^ p + 1))
  have hδ : 0 < δ := by dsimp [δ]; positivity
  refine ⟨δ, hδ, fun n W hB hsmall => ?_⟩
  have hfrac_lt : avg (fun i => if s n W i then 1 else 0) < δ :=
    (le_abs_self _).trans_lt hsmall
  have hcoeff : R ^ p * avg (fun i => if s n W i then 1 else 0) < ε / 2 := by
    have hpos : 0 < R ^ p + 1 := by positivity
    calc
      _ < (R ^ p + 1) * δ := by
        have hle := mul_le_mul_of_nonneg_right
          (show R ^ p ≤ R ^ p + 1 by linarith)
          (show 0 ≤ avg (fun i => if s n W i then 1 else 0) by
            unfold avg; apply div_nonneg _ (Nat.cast_nonneg _)
            exact Finset.sum_nonneg fun i _ => by split_ifs <;> positivity)
        exact hle.trans_lt (mul_lt_mul_of_pos_left hfrac_lt hpos)
      _ = ε / 2 := by dsimp [δ]; field_simp
  have hlarge : avg (fun i => u n W i ^ (p + 1)) / R < ε / 2 := by
    refine (div_le_div_of_nonneg_right hB hR.le).trans_lt ?_
    apply (div_lt_iff₀ hR).2
    have he : ε / 2 * R = |B| + 1 := by dsimp [R]; field_simp
    rw [he]
    linarith [le_abs_self B]
  rw [abs_of_nonneg (show 0 ≤ avg (fun i => if s n W i then u n W i ^ p else 0) by
    unfold avg
    exact div_nonneg (Finset.sum_nonneg fun i _ => by
      split_ifs
      · exact pow_nonneg (hu n W i) _
      · exact le_rfl) (Nat.cast_nonneg _))]
  exact (avg_restrict_pow_le (s n W) (u n W) (hu n W) hR).trans_lt (by linarith)

/-- Polynomial growth on the good coordinates and the square-error bound control the bad rows. -/
lemma bad_rows_small_of_fraction (mode : Mode) (S : Set ℕ) {k q d : ℕ}
    (hq : q = 1 ∨ q = 2) (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hg : MixedGrowth S q f θ₀) {δ : ℝ} (hδ : 0 < δ)
    (hfrac : Conv mode.rate (fun n W => P.badRowFraction (k := k) δ W) 0) :
    Conv mode.rate (fun n W => P.badRowError q δ W (θ n W) θ₀ f) 0 := by
  have hq' : 0 < q := by rcases hq with h | h <;> omega
  obtain ⟨ρ, hρ, B, hB, p, hg⟩ := mixed_power_growth hq' hg
  let s (n : ℕ) (W : Draw M n) (i : Fin n) :=
    δ < ‖P.rows k n W i - P.frozenRows k n W i‖
  let u (n : ℕ) (W : Draw M n) (i : Fin n) := 1 + ‖mask S (P.rows k n W i)‖
  let v (n : ℕ) (W : Draw M n) (i : Fin n) := 1 + ‖P.frozenRows k n W i‖
  let Au (n : ℕ) (W : Draw M n) := avg fun i => if s n W i then u n W i ^ p else 0
  let Av (p n : ℕ) (W : Draw M n) := avg fun i => if s n W i then v n W i ^ p else 0
  let D (n : ℕ) (W : Draw M n) := avg fun i => ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2
  have hv (p : ℕ) : mode.bdd (fun n W => avg fun i => v n W i ^ p) := by
    let g (a : Row k) : ℝ := (1 + ‖a‖) ^ p
    have hgm : Measurable g := by dsimp [g]; fun_prop
    have hgp : Measurable.PolyBounded g := ⟨1, p, fun a => by
      simp only [g, abs_of_nonneg (by positivity : 0 ≤ (1 + ‖a‖) ^ p), one_mul, le_rfl]⟩
    have hc := hstats.average g hgm hgp
    apply bdd_of_mode_cv mode
    cases mode with
    | fast => exact hc
    | probability => exact hc.of_subset fun h => Rate.rateIdeal_invSqRate.null h.invSqRate
  have hAu : Conv mode.rate Au 0 :=
    restricted_pow_rate mode s u (fun _ _ _ => by dsimp [u]; positivity)
      (masked_pow_avg_bdd P mode S hmom (p + 1)) hfrac
  have hAv (p : ℕ) : Conv mode.rate (Av p) 0 :=
    restricted_pow_rate mode s v (fun _ _ _ => by dsimp [v]; positivity) (hv (p + 1)) hfrac
  have hsum : Conv mode.rate (fun n W => Au n W + Av p n W + Av 2 n W + D n W) 0 := by
    simpa only [add_zero] using mode.cv_add (mode.cv_add (mode.cv_add hAu (hAv p)) (hAv 2)) hrow
  have hnorm : Conv mode.rate (fun n W => ‖θ n W - θ₀‖) ‖θ₀ - θ₀‖ :=
    mode.cv_map_tuple θ θ₀ hθ _ ((continuous_id.sub continuous_const).norm.continuousAt)
  let C := (2 : ℝ) ^ (q - 1) * B * 3
  have hC : 0 ≤ C := by dsimp [C]; positivity
  have hpoint (n : ℕ) (W : Draw M n) (hθW : ‖θ n W - θ₀‖ ≤ ρ) :
      P.badRowError q δ W (θ n W) θ₀ f ≤ C * (Au n W + Av p n W + Av 2 n W + D n W) := by
    let z (i : Fin n) := ∑ j, (P.rows k n W i j - P.frozenRows k n W i j) ^ 2
    have hz0 (i : Fin n) : 0 ≤ z i := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hh (i : Fin n) :
        (if s n W i then
          |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q else 0) ≤
        C * ((if s n W i then u n W i ^ p else 0) + (if s n W i then v n W i ^ p else 0) +
          (if s n W i then v n W i ^ 2 else 0) + z i) := by
      by_cases hi : s n W i
      · simp only [if_pos hi]
        let a := P.rows k n W i
        let b := P.frozenRows k n W i
        have hv1 : 0 ≤ v n W i := by dsimp [v]; positivity
        have hu1 : 0 ≤ u n W i := by dsimp [u]; positivity
        have hd : ‖a - b‖ ^ 2 ≤ z i := by
          simpa only [z, a, b, Pi.sub_apply, sq_abs] using
            Stab.norm_pow_le_sum (a - b) (m := 2) (by decide)
        have hya : (1 + ‖mask Sᶜ a‖) ^ 2 ≤ 2 * (v n W i ^ 2 + z i) := by
          have ha : ‖mask Sᶜ a‖ ≤ ‖b‖ + ‖a - b‖ := by
            exact (mask_norm_le Sᶜ a).trans (norm_le_insert' a b)
          calc
            _ ≤ (v n W i + ‖a - b‖) ^ 2 :=
              pow_le_pow_left₀ (by positivity) (by dsimp [v, b]; linarith only [ha]) _
            _ ≤ _ := (quad_triangle hv1 (norm_nonneg _)).trans (by linarith only [hd])
        have hb (T : Set ℕ) (m : ℕ) : (1 + ‖mask T b‖) ^ m ≤ v n W i ^ m :=
          pow_le_pow_left₀ (by positivity) (add_le_add (show (1 : ℝ) ≤ 1 from le_rfl) (mask_norm_le T b)) _
        have h1 := (hg a (θ n W) hθW).trans
          (mul_le_mul_of_nonneg_left (add_le_add le_rfl hya) hB)
        have h2 := (hg b θ₀ (by simpa using hρ.le)).trans
          (mul_le_mul_of_nonneg_left (add_le_add (hb S p) (hb Sᶜ 2)) hB)
        calc
          |f (a, θ n W) - f (b, θ₀)| ^ q ≤
              (|f (a, θ n W)| + |f (b, θ₀)|) ^ q :=
            pow_le_pow_left₀ (abs_nonneg _) (by
              simpa only [← sub_eq_add_neg, abs_neg] using abs_add_le (f (a, θ n W)) (-f (b, θ₀))) _
          _ ≤ (2 : ℝ) ^ (q - 1) *
              (|f (a, θ n W)| ^ q + |f (b, θ₀)| ^ q) :=
            add_pow_le (abs_nonneg _) (abs_nonneg _) q
          _ ≤ C * (u n W i ^ p + v n W i ^ p + v n W i ^ 2 + z i) := by
            change |f (a, θ n W)| ^ q ≤ B * (u n W i ^ p + 2 * (v n W i ^ 2 + z i)) at h1
            dsimp [C]
            have hz := hz0 i
            have hx := pow_nonneg hu1 p
            have hy := pow_nonneg hv1 p
            refine (mul_le_mul_of_nonneg_left (add_le_add h1 h2) (by positivity)).trans ?_
            calc
              _ = ((2 : ℝ) ^ (q - 1) * B) *
                  (u n W i ^ p + 2 * (v n W i ^ 2 + z i) + (v n W i ^ p + v n W i ^ 2)) := by ring
              _ ≤ ((2 : ℝ) ^ (q - 1) * B) *
                  (3 * (u n W i ^ p + v n W i ^ p + v n W i ^ 2 + z i)) :=
                mul_le_mul_of_nonneg_left (by linarith only [hx, hy, hz]) (by positivity)
              _ = _ := by ring
      · simp only [if_neg hi, add_zero, zero_add]
        exact mul_nonneg hC (hz0 i)
    have he := div_le_div_of_nonneg_right
      (Finset.sum_le_sum (s := (Finset.univ : Finset (Fin n))) fun i _ => hh i) (Nat.cast_nonneg n)
    simpa only [Program.badRowError, s, Au, Av, D, z, avg, ← Finset.mul_sum,
      Finset.sum_add_distrib, mul_div_assoc, add_div] using he
  intro ε hε
  let η := ε / (C + 1)
  have hη : 0 < η := by dsimp [η]; positivity
  refine mode.rate_mono (fun n => ?_) (mode.rate_add (hnorm ρ hρ) (hsum η hη))
  refine (measure_mono (t := {W | ρ ≤ |‖θ n W - θ₀‖ - ‖θ₀ - θ₀‖|} ∪
      {W | η ≤ |Au n W + Av p n W + Av 2 n W + D n W - 0|}) ?_).trans (measure_union_le _ _)
  intro W hW
  by_contra hn
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, sub_self, norm_zero, sub_zero,
    abs_of_nonneg (norm_nonneg _)] at hn
  have hle := hpoint n W hn.1.le
  have h0 : 0 ≤ P.badRowError q δ W (θ n W) θ₀ f := by
    unfold Program.badRowError avg
    exact div_nonneg (Finset.sum_nonneg fun i _ => by split_ifs <;> positivity) (Nat.cast_nonneg _)
  change ε ≤ |P.badRowError q δ W (θ n W) θ₀ f - 0| at hW
  rw [sub_zero, abs_of_nonneg h0] at hW
  have he : (C + 1) * η = ε := by dsimp [η]; field_simp
  have hh := (le_abs_self _).trans_lt hn.2
  have hlt := mul_lt_mul_of_pos_left hh (show 0 < C + 1 by positivity)
  have hZ : 0 ≤ Au n W + Av p n W + Av 2 n W + D n W := by
    by_contra! hz
    exact (not_le_of_gt (hε.trans_le hW))
      (hle.trans (mul_nonpos_of_nonneg_of_nonpos hC hz.le))
  exact (not_lt_of_ge (hW.trans (hle.trans (mul_le_mul_of_nonneg_right (by linarith) hZ))))
    (hlt.trans_eq he)

lemma bad_rows_small (mode : Mode) (S : Set ℕ) {k q d : ℕ}
    (hq : q = 1 ∨ q = 2) (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hg : MixedGrowth S q f θ₀) {δ : ℝ} (hδ : 0 < δ) :
    Conv mode.rate (fun n W => P.badRowError q δ W (θ n W) θ₀ f) 0 := by
  exact bad_rows_small_of_fraction P mode S hq hstats hrow hmom θ θ₀ hθ f hg hδ
    (bad_fraction_rate P mode hδ hrow)

end TensorEngine.Programs.RankFree
