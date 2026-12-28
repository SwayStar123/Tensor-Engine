import TensorEngine.Proofs.Programs.NoRank.ScalarTight
import TensorEngine.Proofs.Programs.Outer.ClipDefect
import TensorEngine.Proofs.Programs.OuterAS.Program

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

/-- Outer-column stability on bounded rows, in the unnormalized Euclidean norm of the output column. -/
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
  -- Average the squared bounds with the same real denominator as the row moment.
  calc Stab.ms Δ ≤ (∑ i, (A / T) ^ 2 * (1 + ‖X i‖) ^ (2 * t)) / (n : ℝ) :=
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

/-- Outer-column stability and the row moments give a width-independent mean-square modulus on moment-bounded rows. -/
theorem outerColumn_ms_of_moments (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c c' : Fin d → ℝ) (X Y : Fin n → Fin j → ℝ), ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q X ≤ B → Outer.momA q Y ≤ B →
      ‖c' - c‖ < δ → Stab.ms (fun i => ‖Y i - X i‖) < δ →
      Stab.ms (outerColumn F c' Y - outerColumn F c X) < ε := by
  obtain ⟨q, hclip⟩ := outerColumn_clip_ms hF
  obtain ⟨C, hC, hball⟩ := outerColumn_l2_on_ball hF
  refine ⟨q, ?_⟩
  intro B hB ε hε
  obtain ⟨T, hT, htail⟩ := hclip B hB (ε / 9) (by positivity)
  let R := max B T
  have hR : 1 ≤ R := hB.trans (le_max_left _ _)
  let A := C * R ^ p
  have hA : 0 ≤ A := mul_nonneg hC (pow_nonneg (zero_le_one.trans hR) _)
  -- Control both the scalar gap and the root mean square of the row gaps by s.
  let t := √(ε / 9)
  have ht : 0 < t := Real.sqrt_pos.2 (by positivity)
  let s := t / (2 * (A + 1))
  have hden : 0 < 2 * (A + 1) := by linarith
  have hs : 0 < s := div_pos ht hden
  have hAs : A * (s + s) ≤ t := by
    calc A * (s + s) ≤ (2 * (A + 1)) * s := by nlinarith only [hs]
      _ = t := (mul_comm _ s).trans (div_mul_cancel₀ t hden.ne')
  refine ⟨min s (s ^ 2), lt_min hs (pow_pos hs _), ?_⟩
  intro n hn c c' X Y hc hc' hX hY hcc hXY
  have hnℝ : (0 : ℝ) < n := by exact_mod_cast (show 0 < n by omega)
  have hnroot := Real.sqrt_pos.2 hnℝ
  let Xc := fun i => StableDeg.clip T (X i)
  let Yc := fun i => StableDeg.clip T (Y i)
  let v := outerColumn F c Xc
  let w := outerColumn F c' Yc
  -- Normalizing the Euclidean estimate cancels the width on both sides.
  have scale (u : Fin n → ℝ) : l2 u = √n * √(Stab.ms u) := by
    rw [Stab.ms, Real.sqrt_div' _ hnℝ.le, l2]
    rw [mul_comm (√(n : ℝ)), div_mul_cancel₀ _ hnroot.ne']
  have hgap : l2 (fun i => ‖Yc i - Xc i‖) ≤ √n * s := by
    calc l2 (fun i => ‖Yc i - Xc i‖) ≤ l2 (fun i => ‖Y i - X i‖) := by
          apply ProgramsAS.l2_mono
          intro i
          rw [abs_norm]
          exact StableDeg.clip_sub_le T _ _
      _ ≤ √n * s := by
          rw [scale]
          exact mul_le_mul_of_nonneg_left ((Real.sqrt_lt' hs).2
            (hXY.trans_le (min_le_right _ _))).le hnroot.le
  have hmid : l2 (w - v) ≤ √n * t := calc
    l2 (w - v) ≤ A * (√n * ‖c' - c‖ + l2 (fun i => ‖Yc i - Xc i‖)) :=
      hball hn c c' Xc Yc R hR (hc.trans (le_max_left _ _)) (hc'.trans (le_max_left _ _))
        (fun i => (Limits.norm_clip_le (zero_le_one.trans hT) (X i)).trans (le_max_right _ _))
        (fun i => (Limits.norm_clip_le (zero_le_one.trans hT) (Y i)).trans (le_max_right _ _))
    _ ≤ A * (√n * s + √n * s) := mul_le_mul_of_nonneg_left
      (add_le_add (mul_le_mul_of_nonneg_left (hcc.le.trans (min_le_left _ _)) hnroot.le) hgap) hA
    _ = √n * (A * (s + s)) := by ring
    _ ≤ √n * t := mul_le_mul_of_nonneg_left hAs hnroot.le
  rw [scale] at hmid
  have hroot : √(Stab.ms (w - v)) ≤ t := by
    by_contra! h
    exact (not_lt_of_ge hmid) (mul_lt_mul_of_pos_left h hnroot)
  have hm := pow_le_pow_left₀ (Real.sqrt_nonneg _) hroot 2
  rw [Real.sq_sqrt (Stab.ms_nonneg _), show t ^ 2 = ε / 9 from Real.sq_sqrt (by positivity)] at hm
  -- The two discarded tails and the clipped difference telescope to the full difference.
  let a := outerColumn F c' Y
  let b := outerColumn F c X
  have hy : Stab.ms (a - w) < ε / 9 := htail hn c' Y hc' hY
  have hx : Stab.ms (v - b) < ε / 9 := (Stab.ms_sub_comm v b).trans_lt (htail hn c X hc hX)
  have hsum := InProb.ms_add3_le (a - w) (w - v) (v - b)
  have heq : (fun i => (a - w) i + (w - v) i + (v - b) i) = a - b := by
    funext i
    simp only [Pi.sub_apply]
    ring
  rw [heq] at hsum
  change Stab.ms (a - b) < ε
  linarith only [hsum, hx, hy, hm]

variable {M : ℕ} (P : ScalarProgram M d)

/-- Each half of the row retains its prefix when the next instruction executes. -/
private lemma rows_succ_eq (k n : ℕ) (c : Fin d → ℝ) (W : Idx M n → ℝ) (i : Fin n) :
    let X := P.rows k c n W
    let h := fun a => Outer.vstat (P.kernel c k (X a)) X
    let g := ProgramsAS.opB (P.tr k) (blk W (P.mat k)) (fun a => P.scale k * h a)
    P.rows (k + 1) c n W i =
      Fin.append (Fin.snoc (α := fun _ => ℝ) (fun b : Fin k => X i (Fin.castAdd k b)) (g i))
        (Fin.snoc (α := fun _ => ℝ) (fun b : Fin k => X i (Fin.natAdd k b)) (h i)) := by
  let G := Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n k W
  let X := P.rows k c n W
  let h := fun a => Outer.vstat (P.kernel c k (X a)) X
  let g := ProgramsAS.opB (P.tr k) (blk W (P.mat k)) (fun a => P.scale k * h a)
  have hr : Outer.reg P.order (P.kernel c) G k = h :=
    funext fun a => Outer.reg_of_le P.order (P.kernel c) G le_rfl a
  -- The matrix acts on the scaled register in the orientation of this instruction.
  have hG : Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n (k + 1) W =
      fun a => Fin.snoc (α := fun _ => ℝ) (G a) (g a) := by
    change (fun a => Fin.snoc (α := fun _ => ℝ) (G a) (ProgramsAS.opB (P.tr k) (blk W (P.mat k))
      (GenX.xin (Outer.xO P.order (P.kernel c) P.scale) G k) a)) = _
    rw [Outer.xin_xO P.scale G le_rfl, hr]
  -- Appending the G-var preserves all registers through stage k, including h.
  have hp (b : ℕ) (hb : b ≤ k) : Outer.reg P.order (P.kernel c)
      (Outer.exG P.mat P.tr P.scale P.order (P.kernel c) n (k + 1) W) b =
        Outer.reg P.order (P.kernel c) G b := by
    rw [hG]
    exact Outer.reg_snoc G g b hb
  dsimp only
  funext a
  refine Fin.addCases (fun b => ?_) (fun b => ?_) a
  · simp only [ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_left]
    exact congrFun (congrFun hG i) b
  · simp only [ScalarProgram.rows, Outer.exRows, Outer.row, Fin.append_right]
    rcases Fin.eq_castSucc_or_eq_last b with ⟨b, rfl⟩ | rfl
    · rw [Fin.snoc_castSucc]
      exact congrFun (hp b b.isLt.le) i
    · rw [Fin.snoc_last]
      exact (congrFun (hp k le_rfl) i).trans (congrFun hr i)

/-- Deterministic stability of the executed rows: near a reference draw, the ℓ² row difference of every earlier
register and G-var is at most `C R^D`. -/
theorem rows_l2_near_reference (K : ℕ) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      l2 (fun i => ‖P.rows K c' n V i - P.rows K c n W i‖) ≤ C * R ^ D := by
  induction K with
  | zero =>
    refine ⟨1, 1, le_rfl, le_rfl, ?_⟩
    intro n R c c' W V hR _ _ _ _ _ _
    -- At stage zero there are no coordinates on which the two rows can differ.
    have he (i : Fin n) : P.rows 0 c' n V i = P.rows 0 c n W i := by
      funext b
      exact Fin.elim0 b
    simpa only [he, sub_self, norm_zero, ProgramsAS.l2_const, abs_zero, mul_zero, pow_one,
      one_mul] using (zero_le_one.trans hR)
  | succ k ih =>
    obtain ⟨C, D, hC, hD, hind⟩ := ih
    let F := fun u : (Fin d → ℝ) × Slots k (P.order k) => P.kernel u.1 k u.2.1 u.2.2
    obtain ⟨L, p, hF⟩ := P.regular k
    obtain ⟨H, hH, hball⟩ := outerColumn_l2_on_ball (F := F) hF
    let s := |P.scale k|
    have hs : 0 ≤ s := abs_nonneg _
    let J := 1 + (1 + 9 * s) * H + s
    have hJ : 1 ≤ J := by
      have hprod := mul_nonneg (show 0 ≤ 1 + 9 * s by linarith) hH
      dsimp only [J]
      linarith
    refine ⟨J * (2 * C) ^ (p + 2), D * (p + 2),
      one_le_mul_of_one_le_of_one_le hJ (one_le_pow₀ (by linarith)),
      Nat.one_le_iff_ne_zero.2 (Nat.mul_ne_zero (by omega) (by omega)), ?_⟩
    intro n R c c' W V hR hRn hop hc href hd hcc
    have hn : 1 ≤ n := by
      rcases Nat.eq_zero_or_pos n with hn | hn
      · simp [hn] at hRn
        linarith
      · exact hn
    have hroot : 0 < √(n : ℝ) := lt_of_lt_of_le zero_lt_one (hR.trans hRn)
    let X := P.rows k c n W
    let Y := P.rows k c' n V
    let h := outerColumn F c X
    let h' := outerColumn F c' Y
    let x := fun i => P.scale k * h i
    let x' := fun i => P.scale k * h' i
    let g := ProgramsAS.opB (P.tr k) (blk W (P.mat k)) x
    let g' := ProgramsAS.opB (P.tr k) (blk V (P.mat k)) x'
    -- Split both executions at the same coordinate, in either half of the history.
    have coords (i : Fin n) (Q : ℝ → ℝ → Prop) :
        (∀ b, Q (P.rows (k + 1) c' n V i b) (P.rows (k + 1) c n W i b)) ↔
          (∀ b, Q (Y i b) (X i b)) ∧ Q (g' i) (g i) ∧ Q (h' i) (h i) := by
      rw [rows_succ_eq P k n c' V i, rows_succ_eq P k n c W i]
      rw [Fin.forall_fin_add (m := k + 1) (n := k + 1), Fin.forall_fin_add (m := k) (n := k)]
      simp only [Fin.append_left, Fin.append_right, Fin.forall_fin_succ', Fin.snoc_castSucc,
        Fin.snoc_last]
      constructor
      · rintro ⟨⟨oldG, newG⟩, oldH, newH⟩
        exact ⟨⟨oldG, oldH⟩, newG, newH⟩
      · rintro ⟨⟨oldG, oldH⟩, newG, newH⟩
        exact ⟨⟨oldG, newG⟩, oldH, newH⟩
    have href' (i : Fin n) : (∀ b, ‖X i b‖ ≤ R) ∧ ‖g i‖ ≤ R ∧ ‖h i‖ ≤ R :=
      (coords i (fun _ v => ‖v‖ ≤ R)).1 fun b => (norm_le_pi_norm _ b).trans (href i)
    have hR0 := zero_le_one.trans hR
    have hX (i : Fin n) : ‖X i‖ ≤ R := (pi_norm_le_iff_of_nonneg hR0).2 (href' i).1
    let e := fun i => ‖Y i - X i‖
    let A := C * R ^ D
    have he : l2 e ≤ A := hind n R c c' W V hR hRn hop hc hX hd hcc
    have hRA : R ≤ A := (le_self_pow₀ hR (by omega : D ≠ 0)).trans
      (le_mul_of_one_le_left (pow_nonneg hR0 D) hC)
    -- One common ball contains both prefixes and both scalars.
    let S := 2 * A
    have hAS : A ≤ S := by
      change A ≤ 2 * A
      linarith only [hRA, hR0]
    have hRS := hRA.trans hAS
    have hS := hR.trans hRS
    have hsum : R + A ≤ S := by
      change R + A ≤ 2 * A
      linarith only [hRA]
    have hY (i : Fin n) : ‖Y i‖ ≤ S := by
      have hi : |‖Y i - X i‖| ≤ l2 e := ProgramsAS.abs_le_l2 e i
      rw [abs_norm] at hi
      calc ‖Y i‖ ≤ ‖Y i - X i‖ + ‖X i‖ := by simpa using norm_add_le (Y i - X i) (X i)
        _ ≤ S := by linarith only [hi, he, hX i, hsum]
    have hc' : ‖c'‖ ≤ S := by
      have hδ := (le_mul_of_one_le_left (norm_nonneg (c' - c)) (hR.trans hRn)).trans hcc
      have ht : ‖c'‖ ≤ ‖c' - c‖ + ‖c‖ := by simpa using norm_add_le (c' - c) c
      linarith only [ht, hδ, hc, hRA, hsum]
    let Z := S ^ (p + 2)
    have hAZ : A ≤ Z := hAS.trans (le_self_pow₀ hS (by omega : p + 2 ≠ 0))
    have hRZ : R ^ 2 ≤ Z := (pow_le_pow_left₀ hR0 hRS 2).trans
      (pow_le_pow_right₀ hS (by omega : 2 ≤ p + 2))
    have hreg : l2 (h' - h) ≤ H * Z := calc
      l2 (h' - h) ≤ H * S ^ p * (√n * ‖c' - c‖ + l2 e) :=
        hball hn c c' X Y S hS (hc.trans hRS) hc' (fun i => (hX i).trans hRS) hY
      _ ≤ H * S ^ p * S := mul_le_mul_of_nonneg_left ((add_le_add hcc he).trans hsum)
        (mul_nonneg hH (pow_nonneg (zero_le_one.trans hS) p))
      _ = H * S ^ (p + 1) := by rw [pow_succ, mul_assoc]
      _ ≤ H * Z := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hS (Nat.le_succ _)) hH
    -- The reference register is a coordinate of the enlarged row, so its norm costs only √n R.
    have hx : l2 x ≤ √n * (s * R) := by
      apply ProgramsAS.l2_le_of_abs_le
      intro i
      change |P.scale k * h i| ≤ s * R
      rw [abs_mul]
      exact mul_le_mul_of_nonneg_left (by simpa only [Real.norm_eq_abs] using (href' i).2.2) hs
    have hxR : R / √n * l2 x ≤ s * Z := calc
      R / √n * l2 x ≤ R / √n * (√n * (s * R)) :=
        mul_le_mul_of_nonneg_left hx (div_nonneg hR0 hroot.le)
      _ = s * R ^ 2 := by field_simp [hroot.ne'] <;> ring
      _ ≤ s * Z := mul_le_mul_of_nonneg_left hRZ hs
    have hdx : x' - x = fun i => P.scale k * (h' - h) i :=
      funext fun i => (mul_sub (P.scale k) (h' i) (h i)).symm
    -- Apply the two-draw operator estimate to the scaled register difference.
    have hg : l2 (g' - g) ≤ 9 * (s * (H * Z)) + s * Z := calc
      l2 (g' - g) ≤ 9 * l2 (x' - x) + R / √n * l2 x :=
        ProgramsAS.l2_opB_sub_le (P.tr k) (P.mat k) (NoRank.opOk hop _) hd hRn x x'
      _ ≤ _ := by
        rw [hdx, ProgramsAS.l2_const_mul]
        exact add_le_add (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hreg hs) (by norm_num)) hxR
    -- Add both new columns to the full prefix discrepancy.
    let u := fun i => |(g' - g) i|
    let v := fun i => |(h' - h) i|
    have hrow (i : Fin n) :
        ‖P.rows (k + 1) c' n V i - P.rows (k + 1) c n W i‖ ≤ e i + u i + v i := by
      have he0 : 0 ≤ e i := norm_nonneg _
      have hu0 : 0 ≤ u i := abs_nonneg _
      have hv0 : 0 ≤ v i := abs_nonneg _
      refine (pi_norm_le_iff_of_nonneg (by linarith)).2 ?_
      apply (coords i (fun a b => ‖a - b‖ ≤ e i + u i + v i)).2
      refine ⟨fun b => (norm_le_pi_norm (Y i - X i) b).trans ?_, ?_, ?_⟩
      · change e i ≤ e i + u i + v i
        linarith
      · rw [Real.norm_eq_abs]
        change u i ≤ e i + u i + v i
        linarith
      · rw [Real.norm_eq_abs]
        change v i ≤ e i + u i + v i
        linarith
    have hall : l2 (fun i => ‖P.rows (k + 1) c' n V i - P.rows (k + 1) c n W i‖) ≤
        l2 e + l2 (g' - g) + l2 (h' - h) := calc
      _ ≤ l2 ((e + u) + v) := ProgramsAS.l2_mono fun i => by
        simpa only [abs_norm, Pi.add_apply] using hrow i
      _ ≤ (l2 e + l2 u) + l2 v := (ProgramsAS.l2_add_le _ _).trans
        (add_le_add (ProgramsAS.l2_add_le e u) le_rfl)
      _ = _ := by rw [show l2 u = l2 (g' - g) from ProgramsAS.l2_abs _,
                       show l2 v = l2 (h' - h) from ProgramsAS.l2_abs _]
    have hZ : Z = (2 * C) ^ (p + 2) * R ^ (D * (p + 2)) := by
      change (2 * (C * R ^ D)) ^ (p + 2) = _
      rw [← mul_assoc, mul_pow, pow_mul]
    calc _ ≤ Z + (9 * (s * (H * Z)) + s * Z) + H * Z :=
          hall.trans (add_le_add (add_le_add (he.trans hAZ) hg) hreg)
      _ = J * Z := by
        dsimp only [J]
        ring
      _ = _ := by rw [hZ, mul_assoc]

/-- Execution stability supplies the small-neighbourhood estimate used for Gaussian concentration. -/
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

private lemma forall_row_snoc {n k : ℕ} (order : ℕ → ℕ) (ψ : (Fin d → ℝ) → Outer.Kern order)
    (G : (Fin d → ℝ) → Fin n → Fin k → ℝ) (z : (Fin d → ℝ) → Fin n → ℝ) (i : Fin n)
    (Q : ((Fin d → ℝ) → ℝ) → Prop) :
    (∀ b, Q (fun a => Outer.row order (ψ a)
      (fun j => Fin.snoc (α := fun _ => ℝ) (G a j) (z a j)) (k + 1) le_rfl i b)) ↔
    (∀ b, Q (fun a => Outer.row order (ψ a) (G a) k le_rfl i b)) ∧
      Q (fun a => z a i) ∧ Q (fun a => Outer.reg order (ψ a) (G a) k i) := by
  -- Even the newest register reads only the G-vars before the appended column.
  have hreg (a : Fin d → ℝ) (b : Fin (k + 1)) :
      Outer.reg order (ψ a) (fun j => Fin.snoc (α := fun _ => ℝ) (G a j) (z a j)) b i =
        Outer.reg order (ψ a) (G a) b i :=
    congrFun (Outer.reg_snoc (r := order) (ψ := ψ a) (G a) (z a) b (Nat.lt_succ_iff.mp b.isLt)) i
  -- Split each half of the row into its last coordinate and its prefix.
  rw [Fin.forall_fin_add (m := k + 1) (n := k + 1), Fin.forall_fin_add (m := k) (n := k)]
  simp only [Outer.row, Fin.append_left, Fin.append_right, Fin.castLE_rfl, id_eq, hreg]
  simp only [Fin.forall_iff_castSucc, Fin.snoc_last, Fin.snoc_castSucc, Fin.val_last, Fin.val_castSucc]
  exact ⟨fun ⟨⟨hz, hg⟩, hh, hr⟩ => ⟨⟨hg, hr⟩, hz, hh⟩,
    fun ⟨⟨hg, hr⟩, hz, hh⟩ => ⟨⟨hz, hg⟩, hh, hr⟩⟩

/-- Compare two executions on exactly the same matrices, for arbitrarily slowly varying scalars. -/
theorem rows_ms_of_close_scalars (K : ℕ) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (W : Idx M n → ℝ) (c c' : Fin d → ℝ), W ∉ NoRank.opBad M n → ‖c‖ ≤ B → ‖c'‖ ≤ B →
      Outer.momA q (P.rows K c n W) ≤ B → Outer.momA q (P.rows K c' n W) ≤ B → ‖c' - c‖ < δ →
      Stab.ms (fun i => ‖P.rows K c' n W i - P.rows K c n W i‖) < ε := by
  classical
  induction K with
  | zero =>
    refine ⟨0, fun B _ ε hε => ⟨1, zero_lt_one, ?_⟩⟩
    intro n _ W c c' _ _ _ _ _ _
    have he (i : Fin n) : P.rows 0 c' n W i = P.rows 0 c n W i := by
      funext b
      exact Fin.elim0 b
    simpa only [he, sub_self, norm_zero, zero_pow (by norm_num : 2 ≠ 0), sum_const_zero,
      Stab.ms, zero_div] using hε
  | succ k ih =>
    obtain ⟨q₀, hprefix⟩ := ih
    let F := fun x : (Fin d → ℝ) × Slots k (P.order k) => P.kernel x.1 k x.2.1 x.2.2
    obtain ⟨Lk, pk, hF⟩ := P.regular k
    obtain ⟨q₁, hcolumn⟩ := outerColumn_ms_of_moments (F := F) hF
    -- Choose a single moment order before choosing either modulus.
    refine ⟨max q₀ q₁, ?_⟩
    intro B hB ε hε
    let gain : ℝ := 1 + 8 ^ 2 * P.scale k ^ 2
    have hgain : 0 < gain := by
      dsimp only [gain]
      positivity
    have hhalf : 0 < ε / 2 := half_pos hε
    obtain ⟨ρ, hρ, hregister⟩ := hcolumn B hB ((ε / 2) / gain) (div_pos hhalf hgain)
    obtain ⟨δ, hδ, hstage⟩ := hprefix B hB (min ρ (ε / 2)) (lt_min hρ hhalf)
    refine ⟨min ρ δ, lt_min hρ hδ, ?_⟩
    intro n hn W c c' hW hc hc' hR hR' hcc
    let G (a : Fin d → ℝ) := Outer.exG P.mat P.tr P.scale P.order (P.kernel a) n k W
    let H (a : Fin d → ℝ) := Outer.reg P.order (P.kernel a) (G a) k
    let x (a : Fin d → ℝ) := GenX.xin (Outer.xO P.order (P.kernel a) P.scale) (G a) k
    let z (a : Fin d → ℝ) := ClipMom.act P.mat P.tr W k (x a)
    have hsplit (i : Fin n) (Q : ((Fin d → ℝ) → ℝ) → Prop) :
        (∀ b, Q (fun a => P.rows (k + 1) a n W i b)) ↔
        (∀ b, Q (fun a => P.rows k a n W i b)) ∧ Q (fun a => z a i) ∧ Q (fun a => H a i) :=
      forall_row_snoc P.order P.kernel G z i Q
    -- Restricting to the prefix can only decrease the row norm and its moment.
    have hm (a : Fin d → ℝ) (q : ℕ) (hq : q ≤ max q₀ q₁) :
        Outer.momA q (P.rows k a n W) ≤ Outer.momA (max q₀ q₁) (P.rows (k + 1) a n W) := by
      refine (Outer.momA_mono hq (P.rows k a n W)).trans ?_
      unfold Outer.momA
      refine div_le_div_of_nonneg_right (sum_le_sum fun i _ => ?_) (Nat.cast_nonneg n)
      refine pow_le_pow_left₀ (by positivity) (add_le_add le_rfl ?_) _
      apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
      exact ((hsplit i (fun f => ‖f a‖ ≤ ‖P.rows (k + 1) a n W i‖)).mp
        (norm_le_pi_norm (P.rows (k + 1) a n W i))).1
    let e (i : Fin n) := ‖P.rows k c' n W i - P.rows k c n W i‖
    have hold : Stab.ms e < min ρ (ε / 2) :=
      hstage hn W c c' hW hc hc' ((hm c _ (le_max_left _ _)).trans hR)
        ((hm c' _ (le_max_left _ _)).trans hR') (hcc.trans_le (min_le_right _ _))
    -- The register is the outer column of the prefix, including its diagonal terms.
    have hH (a : Fin d → ℝ) : H a = outerColumn F a (P.rows k a n W) :=
      funext fun i => Outer.reg_of_le P.order (P.kernel a) (G a) le_rfl i
    have hh : Stab.ms (H c' - H c) < (ε / 2) / gain := by
      rw [hH c', hH c]
      exact hregister hn c c' _ _ hc hc' ((hm c _ (le_max_right _ _)).trans hR)
        ((hm c' _ (le_max_right _ _)).trans hR') (hcc.trans_le (min_le_left _ _))
        (hold.trans_le (min_le_left _ _))
    -- Both matrix orientations cost at most 8² in mean square, after scaling the input.
    have hx (a : Fin d → ℝ) : x a = fun i => P.scale k * H a i :=
      Outer.xin_xO P.scale (G a) le_rfl
    have hz : Stab.ms (z c' - z c) ≤ 8 ^ 2 * (P.scale k ^ 2 * Stab.ms (H c' - H c)) := by
      refine (Stab.ms_op_sub_le (P.tr k) (blk W (P.mat k)) (x c') (x c) (NoRank.opOk hW (P.mat k))).trans_eq ?_
      rw [hx c', hx c]
      exact congrArg (fun t : ℝ => 8 ^ 2 * t) (Outer.ms_smul_sub (P.scale k) (H c') (H c))
    -- The squared sup norm is bounded by the sum of the three squared errors.
    let S (i : Fin n) := e i ^ 2 + (z c' i - z c i) ^ 2 + (H c' i - H c i) ^ 2
    have hsq (i : Fin n) : ‖P.rows (k + 1) c' n W i - P.rows (k + 1) c n W i‖ ^ 2 ≤ S i := by
      have he2 := sq_nonneg (e i)
      have hz2 := sq_nonneg (z c' i - z c i)
      have hh2 := sq_nonneg (H c' i - H c i)
      have hS : 0 ≤ S i := add_nonneg (add_nonneg he2 hz2) hh2
      apply (Real.le_sqrt (norm_nonneg _) hS).mp
      apply (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2
      apply (hsplit i (fun f => ‖f c' - f c‖ ≤ √(S i))).2
      refine ⟨fun b => (norm_le_pi_norm (P.rows k c' n W i - P.rows k c n W i) b).trans ?_, ?_, ?_⟩
      · have h : e i ^ 2 ≤ S i :=
          (le_add_of_nonneg_right hz2).trans (le_add_of_nonneg_right hh2)
        exact Real.le_sqrt_of_sq_le h
      · rw [Real.norm_eq_abs]
        exact Real.abs_le_sqrt ((le_add_of_nonneg_left he2).trans (le_add_of_nonneg_right hh2))
      · rw [Real.norm_eq_abs]
        exact Real.abs_le_sqrt (le_add_of_nonneg_left (add_nonneg he2 hz2))
    calc
      Stab.ms (fun i => ‖P.rows (k + 1) c' n W i - P.rows (k + 1) c n W i‖) ≤ (∑ i, S i) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => hsq i) (Nat.cast_nonneg n)
      _ = Stab.ms e + Stab.ms (z c' - z c) + Stab.ms (H c' - H c) := by
        simp only [S, Stab.ms, Pi.sub_apply, sum_add_distrib, add_div]
      _ ≤ Stab.ms e + 8 ^ 2 * (P.scale k ^ 2 * Stab.ms (H c' - H c)) + Stab.ms (H c' - H c) :=
        add_le_add (add_le_add le_rfl hz) le_rfl
      _ = Stab.ms e + Stab.ms (H c' - H c) * gain := by
        dsimp only [gain]
        ring
      _ < ε := by
        linarith only [hold.trans_le (min_le_right _ _), (lt_div_iff₀ hgain).mp hh]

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
