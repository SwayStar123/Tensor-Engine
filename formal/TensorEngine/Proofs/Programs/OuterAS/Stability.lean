import TensorEngine.Proofs.Programs.OuterAS.Program
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open Finset

noncomputable section

namespace TensorEngine.Programs.OuterAS

open ProgramsAS (l2)
open Limits (PLn PseudoLipschitz)

variable {d j r : ℕ}

/-- Evaluate one outer instruction on matching empirical row indices, including diagonals. -/
abbrev outerColumn (F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ)
    {n : ℕ} (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ) (i : Fin n) : ℝ :=
  Outer.vstat (fun w => F (c, X i, w)) X

variable {F : ((Fin d → ℝ) × ((Fin j → ℝ) × (Fin r → Fin j → ℝ))) → ℝ} {L : ℝ} {p : ℕ}

/-- P73 (5) on bounded rows, in the unnormalized Euclidean norm of the output column. -/
theorem outerColumn_l2_on_ball (hF : PLn F L p) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ {n : ℕ}, 1 ≤ n → ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ)
      (R : ℝ), 1 ≤ R → ‖c‖ ≤ R → ‖c'‖ ≤ R → (∀ i, ‖X i‖ ≤ R) → (∀ i, ‖Y i‖ ≤ R) →
      l2 (outerColumn F c' Y - outerColumn F c X) ≤ C * R ^ p *
        (√n * ‖c' - c‖ + l2 (fun i => ‖Y i - X i‖)) := by
  let A : ℝ := |L| * 3 ^ p
  have hA : 0 ≤ A := mul_nonneg (abs_nonneg L) (by positivity)
  refine ⟨A * (1 + (r : ℝ)), by positivity, ?_⟩
  intro n hn c c' X Y R hR hc hc' hX hY
  have hR0 : 0 ≤ R := zero_le_one.trans hR
  have hn0 : 0 < (n : ℝ) := by exact_mod_cast hn
  have hnr : 0 < (n : ℝ) ^ r := pow_pos hn0 r
  let K := A * R ^ p
  have hK : 0 ≤ K := mul_nonneg hA (pow_nonneg hR0 p)
  let D (i : Fin n) := ‖Y i - X i‖
  let m := (∑ i, D i) / n
  have hm : 0 ≤ m := div_nonneg (sum_nonneg fun _ _ => norm_nonneg _) hn0.le
  let z (a : Fin d → ℝ) (V : Fin n → Fin j → ℝ) (i : Fin n) (β : Fin r → Fin n) :=
    (a, V i, fun l => V (β l))
  -- The product sup norm keeps every sampled tuple in the same ball.
  have hz (a : Fin d → ℝ) (V : Fin n → Fin j → ℝ) (ha : ‖a‖ ≤ R) (hV : ∀ i, ‖V i‖ ≤ R)
      (i : Fin n) (β : Fin r → Fin n) : ‖z a V i β‖ ≤ R := by
    simp only [z, Prod.norm_def]
    exact max_le ha (max_le (hV i) ((pi_norm_le_iff_of_nonneg hR0).2 fun l => hV (β l)))
  have hterm (i : Fin n) (β : Fin r → Fin n) :
      |F (z c' Y i β) - F (z c X i β)| ≤ K * (‖c' - c‖ + D i + ∑ l, D (β l)) := by
    have hw : 1 + ‖z c' Y i β‖ + ‖z c X i β‖ ≤ 3 * R := by
      linarith [hz c' Y hc' hY i β, hz c X hc hX i β]
    have hcoef : |L| * (1 + ‖z c' Y i β‖ + ‖z c X i β‖) ^ p ≤ K := by
      calc _ ≤ |L| * (3 * R) ^ p :=
             mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) (abs_nonneg _)
           _ = K := by rw [mul_pow, ← mul_assoc]
    refine (hF.abs _ _).trans (mul_le_mul hcoef ?_ (norm_nonneg _) hK)
    -- Each matched inner slot contributes its own row difference.
    change max ‖c' - c‖ ‖(Y i - X i, fun l => Y (β l) - X (β l))‖ ≤ _
    have hsum : 0 ≤ ∑ l, D (β l) := sum_nonneg fun _ _ => norm_nonneg _
    have hi : 0 ≤ D i := norm_nonneg _
    refine max_le (by linarith) ?_
    have hj : ‖(Y i - X i, fun l => Y (β l) - X (β l))‖ ≤ D i + ∑ l, D (β l) :=
      Outer.norm_joint_le _ _
    linarith [norm_nonneg (c' - c)]
  -- Each inner index has uniform marginal, even when sampled indices coincide.
  have hrow (i : Fin n) : |(outerColumn F c' Y - outerColumn F c X) i| ≤
      K * (‖c' - c‖ + D i + r * m) := by
    change |(∑ β, F (z c' Y i β)) / (n : ℝ) ^ r - (∑ β, F (z c X i β)) / (n : ℝ) ^ r| ≤ _
    rw [← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hnr]
    refine (div_le_div_of_nonneg_right ((abs_sum_le_sum_abs _ _).trans
      (sum_le_sum fun β _ => hterm i β)) hnr.le).trans_eq ?_
    rw [← mul_sum, mul_div_assoc, sum_add_distrib, add_div, Outer.avg_sum_coord D r hn]
    simp only [sum_const, card_univ, Fintype.card_fun, Fintype.card_fin, nsmul_eq_mul,
      Nat.cast_pow, mul_div_cancel_left₀ _ hnr.ne', m]
  let b := ‖c' - c‖ + r * m
  have hb : 0 ≤ b := add_nonneg (norm_nonneg _) (mul_nonneg (Nat.cast_nonneg r) hm)
  -- Split the constant column from the rowwise gaps, then use Cauchy–Schwarz on their mean.
  have hcol := ProgramsAS.l2_mono (u := outerColumn F c' Y - outerColumn F c X)
    (v := fun i => K * ((fun _ : Fin n => b) + D) i) fun i => by
      simpa only [Pi.add_apply, b, add_right_comm] using hrow i
  rw [ProgramsAS.l2_const_mul, abs_of_nonneg hK] at hcol
  refine hcol.trans ((mul_le_mul_of_nonneg_left
    (ProgramsAS.l2_add_le (fun _ : Fin n => b) D) hK).trans ?_)
  rw [ProgramsAS.l2_const, abs_of_nonneg hb]
  have hmean : √(n : ℝ) * m ≤ l2 D := by
    have h : √(n : ℝ) * |m| ≤ l2 D := ProgramsAS.sqrt_mul_abs_avg_le D
    rwa [abs_of_nonneg hm] at h
  calc K * (√n * b + l2 D) ≤ K * ((1 + (r : ℝ)) * (√n * ‖c' - c‖ + l2 D)) := by
         apply mul_le_mul_of_nonneg_left _ hK
         dsimp only [b]
         nlinarith only [mul_le_mul_of_nonneg_left hmean (Nat.cast_nonneg r),
           mul_nonneg (Nat.cast_nonneg r)
             (mul_nonneg (Real.sqrt_nonneg (n : ℝ)) (norm_nonneg (c' - c)))]
       _ = A * (1 + (r : ℝ)) * R ^ p * (√n * ‖c' - c‖ + l2 D) := by
         dsimp only [K]
         ring

private lemma outerColumn_clip_abs_le {n : ℕ} (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ)
    {H T : ℝ} (hQ : PLn (fun x : (Fin j → ℝ) × (Fin r → Fin j → ℝ) => F (c, x)) H p)
    (hT : 1 ≤ T) (i : Fin n) :
    |(outerColumn F c X - outerColumn F c (fun a => StableDeg.clip T (X a))) i| ≤
      |H| * 2 ^ (p + 2) / T * (1 + ‖X i‖) ^ (p + 2) * Outer.momA (p + 2) X ^ r := by
  let e (w : Fin r → Fin j → ℝ) :=
    F (c, X i, w) - F (c, StableDeg.clip T (X i), fun l => StableDeg.clip T (w l))
  -- Pair the summands before taking the absolute value.
  have he : (outerColumn F c X - outerColumn F c (fun a => StableDeg.clip T (X a))) i =
      Outer.vstat e X := by
    simp only [Pi.sub_apply, outerColumn, Outer.vstat, e, ← sub_div, ← sum_sub_distrib]
  rw [he]
  refine Outer.vstat_abs_le (g := fun u => (1 + ‖u‖) ^ (p + 2)) (fun w => ?_) X
  have h := Outer.clipK_defect hQ hT 1 (X i, w)
  change |e w| ≤ |H| * (1 + 2 * ‖(X i, w)‖) ^ (p + 2) / T ^ 1 at h
  rw [pow_one] at h
  -- The product bound lets the sum over each inner index factor independently.
  have hj := (Outer.one_add_norm_prod_le (X i) w).trans
    (mul_le_mul_of_nonneg_left (Outer.one_add_norm_pi_le w) (by positivity))
  have hw : 1 + 2 * ‖(X i, w)‖ ≤ 2 * ((1 + ‖X i‖) * ∏ l, (1 + ‖w l‖)) := by
    linarith only [hj]
  refine h.trans ((div_le_div_of_nonneg_right
    (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw (p + 2)) (abs_nonneg H))
    (zero_le_one.trans hT)).trans_eq ?_)
  rw [mul_pow, mul_pow, prod_pow]
  ring

/-- Clipping all sampled rows costs arbitrarily little in mean square under one higher moment. -/
theorem outerColumn_clip_ms (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ T ≥ (1 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ), ‖c‖ ≤ B → Outer.momA q X ≤ B →
      Stab.ms (outerColumn F c X - outerColumn F c (fun i => StableDeg.clip T (X i))) < ε := by
  let t := p + 2
  refine ⟨2 * t, ?_⟩
  intro B hB ε hε
  have hB0 : 0 ≤ B := zero_le_one.trans hB
  let H := |L| * (1 + 2 * B) ^ p
  have hH : 0 ≤ H := mul_nonneg (abs_nonneg L) (pow_nonneg (by positivity) p)
  let A := H * 2 ^ t * B ^ r
  let T := max 1 ((A ^ 2 * B + 1) / ε)
  have hT : 1 ≤ T := le_max_left _ _
  have hT0 : 0 < T := lt_of_lt_of_le zero_lt_one hT
  refine ⟨T, hT, ?_⟩
  intro n _hn c X hc hX
  -- Fixing the scalars costs one PL constant uniform on their ball.
  have hQ : PLn (fun x : (Fin j → ℝ) × (Fin r → Fin j → ℝ) => F (c, x)) H p := by
    intro x y
    have hb (z : (Fin j → ℝ) × (Fin r → Fin j → ℝ)) : ‖(c, z)‖ ≤ B + ‖z‖ := by
      rw [Prod.norm_def]
      exact max_le (hc.trans (le_add_of_nonneg_right (norm_nonneg z))) (le_add_of_nonneg_left hB0)
    have hw : 1 + ‖(c, x)‖ + ‖(c, y)‖ ≤ (1 + 2 * B) * (1 + ‖x‖ + ‖y‖) := by
      nlinarith only [hb x, hb y, mul_nonneg hB0 (norm_nonneg x), mul_nonneg hB0 (norm_nonneg y)]
    have hd : ‖(c, x) - (c, y)‖ = ‖x - y‖ := by
      change max ‖c - c‖ ‖x - y‖ = ‖x - y‖
      rw [sub_self, norm_zero, max_eq_right (norm_nonneg _)]
    have h := hF.abs (c, x) (c, y)
    rw [hd] at h
    refine h.trans (mul_le_mul_of_nonneg_right ?_ (norm_nonneg _))
    calc _ ≤ |L| * ((1 + 2 * B) * (1 + ‖x‖ + ‖y‖)) ^ p :=
           mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hw p) (abs_nonneg L)
         _ = H * (1 + ‖x‖ + ‖y‖) ^ p := by rw [mul_pow, ← mul_assoc]
  let Δ := outerColumn F c X - outerColumn F c (fun i => StableDeg.clip T (X i))
  have htB : Outer.momA t X ≤ B := (Outer.momA_mono (show t ≤ 2 * t by omega) X).trans hX
  -- The inner slots use the order-t moment and the squared outer-row error uses order 2t.
  have hrow (i : Fin n) : |Δ i| ≤ A / T * (1 + ‖X i‖) ^ t := by
    calc _ ≤ |H| * 2 ^ t / T * (1 + ‖X i‖) ^ t * Outer.momA t X ^ r :=
           outerColumn_clip_abs_le (F := F) c X hQ hT i
         _ ≤ |H| * 2 ^ t / T * (1 + ‖X i‖) ^ t * B ^ r :=
           mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (Outer.momA_nonneg t X) htB r) (by positivity)
         _ = _ := by
           rw [abs_of_nonneg hH]
           dsimp only [A]
           ring
  have hsq (i : Fin n) : Δ i ^ 2 ≤ (A / T) ^ 2 * (1 + ‖X i‖) ^ (2 * t) := by
    calc Δ i ^ 2 = |Δ i| ^ 2 := (sq_abs _).symm
         _ ≤ (A / T * (1 + ‖X i‖) ^ t) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hrow i) 2
         _ = _ := by ring
  change (∑ i, Δ i ^ 2) / (n : ℝ) < ε
  calc _ ≤ (∑ i, (A / T) ^ 2 * (1 + ‖X i‖) ^ (2 * t)) / n :=
         div_le_div_of_nonneg_right (sum_le_sum fun i _ => hsq i) (Nat.cast_nonneg n)
       _ = (A / T) ^ 2 * Outer.momA (2 * t) X := by
         rw [← mul_sum, mul_div_assoc, Outer.momA]
       _ ≤ (A / T) ^ 2 * B := mul_le_mul_of_nonneg_left hX (sq_nonneg _)
       _ < ε := by
         rw [div_pow, div_mul_eq_mul_div, div_lt_iff₀ (pow_pos hT0 2)]
         have hpay : A ^ 2 * B + 1 ≤ T * ε := (div_le_iff₀ hε).1 (le_max_right _ _)
         have hT2 : T ≤ T ^ 2 := by nlinarith only [mul_nonneg hT0.le (sub_nonneg.mpr hT)]
         calc A ^ 2 * B < T * ε := by linarith only [hpay]
              _ ≤ T ^ 2 * ε := mul_le_mul_of_nonneg_right hT2 hε.le
              _ = ε * T ^ 2 := mul_comm _ _

/-- P73 (5), (27) give a width-independent mean-square modulus on moment-bounded rows. -/
theorem outerColumn_ms_of_moments (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ), ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q X ≤ B → Outer.momA q Y ≤ B →
      ‖c' - c‖ < δ → Stab.ms (fun i => ‖Y i - X i‖) < δ →
      Stab.ms (outerColumn F c' Y - outerColumn F c X) < ε := by
  sorry

variable {M : ℕ} (P : ScalarProgram M d)

/-- P68 (9), R1, tracks every earlier register and G-var in the full row difference. -/
theorem rows_l2_near_reference (K : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      l2 (fun i => ‖P.rows K c' n V i - P.rows K c n W i‖) ≤ C * R ^ D := by
  sorry

/-- P68 (19) supplies the small-neighbourhood estimate used for Gaussian concentration. -/
theorem avg_near_reference (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      |P.avg f c' n V - P.avg f c n W| ≤ C * R ^ D / √n := by
  obtain ⟨C, D, hC, hD, hrows⟩ := rows_l2_near_reference P K
  let A : ℝ := 5 + 2 * C
  have hA : 0 ≤ A := by
    dsimp only [A]
    linarith only [hC]
  refine ⟨max 1 (|L| * A ^ p * C), D * p + D, le_max_left _ _, by omega, ?_⟩
  intro n R c c' W V hR hRn hW hc hX hVW hcc
  let X := P.rows K c n W
  let Y := P.rows K c' n V
  have hgap : l2 (fun i => ‖Y i - X i‖) ≤ C * R ^ D :=
    hrows n R c c' W V hR hRn hW hc hX hVW hcc
  -- The reference radius and the full row error bound the test's PL weight.
  have hRD : R ≤ R ^ D := le_self_pow₀ hR (by omega)
  have hS : 1 + 4 * R + 2 * l2 (fun i => ‖Y i - X i‖) ≤ A * R ^ D := by
    dsimp only [A]
    rw [add_mul, mul_assoc (2 : ℝ) C]
    linarith only [hR.trans hRD, hRD, hgap]
  -- The terminal test ignores the scalar slot, so its scalar difference is zero.
  have htest := ProgramsAS.l2_joint_le (h := fun (_ : Fin d → ℝ) u => f u)
    (m := c) (m' := c) (G := X) (G' := Y) (S := A * R ^ D)
    (abs_nonneg L) (ProgramsAS.jointBound_of_row hf) hc hX
    (by simpa only [sub_self, norm_zero, mul_zero, add_zero] using hS)
  simp only [sub_self, norm_zero, mul_zero, add_zero] at htest
  -- Cauchy–Schwarz converts the column norm to a mean at cost 1/√n.
  change |(∑ i, f (Y i)) / n - (∑ i, f (X i)) / n| ≤ _
  rw [← sub_div, ← sum_sub_distrib]
  refine ProgramsAS.abs_avg_le (v := fun i => f (Y i) - f (X i)) ?_
  have hR0 : 0 ≤ R := zero_le_one.trans hR
  calc
    _ ≤ |L| * (A * R ^ D) ^ p * l2 (fun i => ‖Y i - X i‖) := htest
    _ ≤ |L| * (A * R ^ D) ^ p * (C * R ^ D) := mul_le_mul_of_nonneg_left hgap (by positivity)
    _ = (|L| * A ^ p * C) * R ^ (D * p + D) := by
      rw [mul_pow, pow_add, pow_mul]
      ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (le_max_right _ _) (pow_nonneg hR0 _)

/-- Compare two executions on exactly the same matrices, for arbitrarily slowly varying scalars. -/
theorem rows_ms_of_close_scalars (K : ℕ) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      Stab.ms (fun i => ‖P.rows K c' n W i - P.rows K c n W i‖) < ε := by
  sorry

theorem avg_of_close_scalars (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      |P.avg f c' n W - P.avg f c n W| < ε := by
  -- An order-zero kernel reads the outer row through a norm-nonincreasing projection.
  let F : ((Fin d → ℝ) × Slots K 0) → ℝ := fun x => f x.2.1
  have hF : PLn F |L| p := by
    let proj : ((Fin d → ℝ) × Slots K 0) →+ (Fin (K + K) → ℝ) :=
      (AddMonoidHom.fst _ _).comp (AddMonoidHom.snd _ _)
    exact Limits.PLn.comp_hom (f := f) hf proj fun x => (norm_fst_le x.2).trans (norm_snd_le x)
  obtain ⟨qf, hcol⟩ := outerColumn_ms_of_moments (r := 0) (F := F) hF
  obtain ⟨qr, hrow⟩ := rows_ms_of_close_scalars P K
  -- The common moment order supports both moduli, uniformly in the width.
  refine ⟨max qr qf, ?_⟩
  intro B hB ε hε
  obtain ⟨η, hη, htest⟩ := hcol B hB (ε ^ 2) (sq_pos_of_pos hε)
  obtain ⟨δ, hδ, hrows⟩ := hrow B hB η hη
  refine ⟨δ, hδ, ?_⟩
  intro n hn W c c' hW hc hc' hX hY hcc
  let X := P.rows K c n W
  let Y := P.rows K c' n W
  have hgap : Stab.ms (fun i => ‖Y i - X i‖) < η :=
    hrows hn W c c' hW hc hc' ((Outer.momA_mono (le_max_left qr qf) X).trans hX)
      ((Outer.momA_mono (le_max_left qr qf) Y).trans hY) hcc
  -- The kernel ignores its scalar argument, so both column evaluations can use c.
  have hms := htest hn c c X Y hc hc ((Outer.momA_mono (le_max_right qr qf) X).trans hX)
    ((Outer.momA_mono (le_max_right qr qf) Y).trans hY)
    (by simpa only [sub_self, norm_zero] using hη) hgap
  have heval (Z : Fin n → Fin (K + K) → ℝ) : outerColumn F c Z = fun i => f (Z i) :=
    funext fun i => Outer.vstat_zero (fun _ => f (Z i)) Z
  rw [heval Y, heval X] at hms
  -- The square of the mean test difference is at most its mean square.
  have hs := (InProb.avg_sq_le (fun i => f (Y i) - f (X i))).trans_lt hms
  change |(∑ i, f (Y i)) / n - (∑ i, f (X i)) / n| < ε
  rw [← sub_div, ← sum_sub_distrib]
  simpa only [abs_of_pos hε] using (sq_lt_sq.mp hs)

end TensorEngine.Programs.OuterAS
