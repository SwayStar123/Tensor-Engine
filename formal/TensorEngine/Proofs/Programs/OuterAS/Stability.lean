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
  sorry

/-- Clipping all sampled rows costs arbitrarily little in mean square under one higher moment. -/
theorem outerColumn_clip_ms (hF : PLn F L p) :
    ∃ q : ℕ, ∀ B ≥ (1 : ℝ), ∀ ε > (0 : ℝ), ∃ T ≥ (1 : ℝ), ∀ {n : ℕ}, 1 ≤ n →
      ∀ (c : Fin d → ℝ) (X : Fin n → Fin j → ℝ), ‖c‖ ≤ B → Outer.momA q X ≤ B →
      Stab.ms (outerColumn F c X - outerColumn F c (fun i => StableDeg.clip T (X i))) < ε := by
  sorry

/-- P73 (5), (27) give a width-independent mean-square modulus on moment-bounded rows. -/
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

/-- P68 (9), R1, tracks every earlier register and G-var in the full row difference. -/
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
    have he : P.rows 0 c' n V = P.rows 0 c n W := Subsingleton.elim _ _
    simpa [he, l2] using (zero_le_one.trans hR)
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

/-- P68 (19) supplies the small-neighbourhood estimate used for Gaussian concentration. -/
theorem avg_near_reference (K : ℕ) {f : (Fin (K + K) → ℝ) → ℝ} (hf : PseudoLipschitz f L p) :
    ∃ (C : ℝ) (D : ℕ), 1 ≤ C ∧ 1 ≤ D ∧ ∀ (n : ℕ) (R : ℝ) (c c' : Fin d → ℝ)
      (W V : Idx M n → ℝ), 1 ≤ R → R ≤ √n → W ∉ NoRank.opBad M n →
      ‖c‖ ≤ R → (∀ i, ‖P.rows K c n W i‖ ≤ R) →
      √(∑ e, (V e - W e) ^ 2) ≤ R → √n * ‖c' - c‖ ≤ R →
      |P.avg f c' n V - P.avg f c n W| ≤ C * R ^ D / √n := by
  sorry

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
  sorry

end TensorEngine.Programs.OuterAS
