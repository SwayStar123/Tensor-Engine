/- Explicit nonrecursive majorants for the finite-program tail constants. -/
import TensorEngine.Proofs.LongTraining.BudgetBounds

noncomputable section

namespace TensorEngine.RatesGen

/-- Both nonnegative tail coefficients are at most a common cap. -/
def RateCap (r : RC) (X : ℝ) : Prop := r.Nn ∧ r.A ≤ X ∧ r.B ≤ X

lemma RateCap.mono {r : RC} {X Y : ℝ} (h : RateCap r X) (hXY : X ≤ Y) : RateCap r Y :=
  ⟨h.1, h.2.1.trans hXY, h.2.2.trans hXY⟩

lemma RateCap.zero {X : ℝ} (hX : 0 ≤ X) : RateCap ⟨0, 0⟩ X :=
  ⟨⟨le_rfl, le_rfl⟩, hX, hX⟩

lemma rate_pow_one_le {M : ℝ} (hM : 16 ≤ M) (e : ℕ) : 1 ≤ M ^ e :=
  one_le_pow₀ (by linarith)

lemma rate_eight_le_sq {M : ℝ} (hM : 16 ≤ M) : 8 ≤ M ^ 2 := by nlinarith

lemma RateCap.rMax {x y : RC} {X : ℝ} (hx : RateCap x X) (hy : RateCap y X) :
    RateCap (rMax x y) X := ⟨rMax_nonneg hx.1, max_le hx.2.1 hy.2.1, max_le hx.2.2 hy.2.2⟩

lemma RateCap.rUnion {x y : RC} {X M : ℝ} (hM : 16 ≤ M)
    (hx : RateCap x X) (hy : RateCap y X) : RateCap (rUnion x y) (M * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  refine ⟨⟨add_nonneg hx.1.1 hy.1.1, add_nonneg hx.1.2 hy.1.2⟩, ?_, ?_⟩
  · exact (add_le_add hx.2.1 hy.2.1).trans (by nlinarith)
  · exact (add_le_add hx.2.2 hy.2.2).trans (by nlinarith)

lemma RateCap.rAdd {x y : RC} {X M : ℝ} (hM : 16 ≤ M)
    (hx : RateCap x X) (hy : RateCap y X) : RateCap (rAdd x y) (M ^ 2 * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  have hM2 := rate_eight_le_sq hM
  refine ⟨rAdd_nonneg hx.1 hy.1, ?_, ?_⟩
  · change 4 * (x.A + y.A) ≤ _
    calc
      _ ≤ 4 * (X + X) := by gcongr; exact hx.2.1; exact hy.2.1
      _ ≤ M ^ 2 * X := by nlinarith
  · change x.B + y.B ≤ _
    exact (add_le_add hx.2.2 hy.2.2).trans (by nlinarith)

lemma RateCap.rScale {x : RC} {X M : ℝ} (hM : 16 ≤ M) (hx : RateCap x X)
    {m : ℕ} (hm : (m : ℝ) ≤ M) : RateCap (rScale m x) (M * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  refine ⟨rScale_nonneg m hx.1, ?_, ?_⟩
  · exact mul_le_mul hm hx.2.1 hx.1.1 (by linarith)
  · exact mul_le_mul hm hx.2.2 hx.1.2 (by linarith)

lemma RateCap.rSum {x : RC} {X M : ℝ} (hM : 16 ≤ M) (hx : RateCap x X)
    {m : ℕ} (hm : (m : ℝ) ≤ M) : RateCap (rSum m x) (M ^ 3 * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  have hM0 : 0 ≤ M := by linarith
  have hM3 : M ≤ M ^ 3 := le_self_pow₀ (by linarith) (by omega)
  refine ⟨rSum_nonneg m hx.1, ?_, ?_⟩
  · exact mul_le_mul (pow_le_pow_left₀ (Nat.cast_nonneg _) hm 3) hx.2.1 hx.1.1 (by positivity)
  · exact mul_le_mul (hm.trans hM3) hx.2.2 hx.1.2 (by positivity)

lemma rate_mul_factor {M : ℝ} (hM : 16 ≤ M) : 4 * ((1 + M ^ 2) ^ 2 + (M ^ 2) ^ 2) ≤ M ^ 6 := by
  let z := M - 16
  have hz : 0 ≤ z := sub_nonneg.mpr hM
  have he : M = z + 16 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [he]
  ring_nf
  positivity

lemma RateCap.rMul {x y : RC} {X M C D : ℝ} (hM : 16 ≤ M)
    (hx : RateCap x X) (hy : RateCap y X) (hC0 : 0 ≤ C) (hC : C ≤ M ^ 2)
    (hD0 : 0 ≤ D) (hD : D ≤ M ^ 2) : RateCap (rMul x y C D) (M ^ 6 * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  have hM0 : 0 ≤ M := by linarith
  have hfactor := rate_mul_factor hM
  have hM6 : 4 ≤ M ^ 6 := by nlinarith [hfactor, sq_nonneg (M ^ 2)]
  refine ⟨rMul_nonneg C D hx.1 hy.1, ?_, ?_⟩
  · change 4 * (x.A * (1 + D) ^ 2 + y.A * C ^ 2) ≤ _
    calc
      _ ≤ 4 * (X * (1 + M ^ 2) ^ 2 + X * (M ^ 2) ^ 2) := by
        gcongr
        · exact hx.2.1
        · exact hy.2.1
      _ = (4 * ((1 + M ^ 2) ^ 2 + (M ^ 2) ^ 2)) * X := by ring
      _ ≤ M ^ 6 * X := mul_le_mul_of_nonneg_right hfactor hX
  · change x.B + 2 * y.B + y.A ≤ _
    calc
      _ ≤ X + 2 * X + X := by gcongr; exact hx.2.2; exact hy.2.2; exact hy.2.1
      _ ≤ M ^ 6 * X := by nlinarith

lemma RateCap.rSqrt {x : RC} {X M lam : ℝ} (hM : 16 ≤ M)
    (hx : RateCap x X) (hlam : 0 < lam) (hl : lam⁻¹ ≤ M) : RateCap (rSqrt x lam) (M ^ 2 * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  have hl0 : 0 ≤ lam⁻¹ := by positivity
  have hM2 : 1 ≤ M ^ 2 := rate_pow_one_le hM 2
  refine ⟨rSqrt_nonneg lam hx.1, ?_, ?_⟩
  · change x.A / lam ^ 2 ≤ _
    rw [div_eq_mul_inv, ← inv_pow, mul_comm (M ^ 2)]
    gcongr
    exact hx.2.1
  · exact hx.2.2.trans (by nlinarith)

lemma RateCap.rInv {x : RC} {X M lam : ℝ} (hM : 16 ≤ M)
    (hx : RateCap x X) (hlam : 0 < lam) (hl : lam⁻¹ ≤ M) : RateCap (rInv x lam) (M ^ 6 * X) := by
  have hX : 0 ≤ X := hx.1.1.trans hx.2.1
  have hl0 : 0 ≤ lam⁻¹ := by positivity
  have hM0 : 0 ≤ M := by linarith
  have hfactor : 4 * M ^ 4 + 2 ≤ M ^ 6 := by
    let z := M - 16
    have hz : 0 ≤ z := sub_nonneg.mpr hM
    have he : M = z + 16 := by dsimp [z]; ring
    apply sub_nonneg.mp
    rw [he]
    ring_nf
    positivity
  have hM24 : M ^ 2 ≤ M ^ 4 := pow_le_pow_right₀ (by linarith) (by omega)
  refine ⟨rInv_nonneg lam hx.1, ?_, ?_⟩
  · change 4 * x.A / lam ^ 4 ≤ _
    rw [div_eq_mul_inv, ← inv_pow]
    calc
      _ ≤ 4 * X * M ^ 4 := by gcongr; exact hx.2.1
      _ ≤ M ^ 6 * X := by nlinarith
  · change 4 * x.A / lam ^ 2 + 2 * x.B ≤ _
    rw [div_eq_mul_inv, ← inv_pow]
    calc
      _ ≤ 4 * X * M ^ 2 + 2 * X := by gcongr; exact hx.2.1; exact hx.2.2
      _ ≤ (4 * M ^ 4 + 2) * X := by nlinarith
      _ ≤ M ^ 6 * X := mul_le_mul_of_nonneg_right hfactor hX

/-- A common cap for the Gaussian moments and regularity factors entering one rate. -/
structure RateCertCap (M : ℝ) (m : ℕ) (c : QC) : Prop where
  L_nonneg : 0 ≤ c.L
  L_le : c.L ≤ M
  exp_le : (16 : ℝ) ^ c.p ≤ M
  moment_p : gm m (4 * c.p) ≤ M
  moment_g : gm m (4 * c.g) ≤ M

lemma RateCertCap.iBd {M : ℝ} {m : ℕ} {c : QC} (h : RateCertCap M m c) : iBd m c ≤ M ^ 2 := by
  have hgm : gm m c.g ≤ M := (gm_mono_right m (by omega : c.g ≤ 4 * c.g)).trans h.moment_g
  dsimp only [TensorEngine.RatesGen.iBd]
  rw [pow_two]
  exact mul_le_mul h.L_le hgm (gm_nonneg _ _) (h.L_nonneg.trans h.L_le)

lemma rate_lln_factor {M : ℝ} (hM : 16 ≤ M) :
    4 * M ^ 2 * (M ^ 2 + 1) ^ 2 + 4 * M ^ 3 ≤ M ^ 8 := by
  let z := M - 16
  have hz : 0 ≤ z := sub_nonneg.mpr hM
  have he : M = z + 16 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [he]
  ring_nf
  positivity

lemma rate_diag_factor {M : ℝ} (hM : 16 ≤ M) :
    4 * M ^ 2 * (M ^ 2 + 1) + 4 * M ^ 7 ≤ M ^ 8 := by
  let z := M - 16
  have hz : 0 ≤ z := sub_nonneg.mpr hM
  have he : M = z + 16 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [he]
  ring_nf
  positivity

lemma rate_b_factor {M : ℝ} (hM : 16 ≤ M) : 3 + M ^ 2 ≤ M ^ 8 := by
  let z := M - 16
  have hz : 0 ≤ z := sub_nonneg.mpr hM
  have he : M = z + 16 := by dsimp [z]; ring
  apply sub_nonneg.mp
  rw [he]
  ring_nf
  positivity

lemma RateCap.rLLN {x : RC} {X M : ℝ} {m : ℕ} {c : QC} (hM : 16 ≤ M)
    (hx : RateCap x X) (hX : 1 ≤ X) (hc : RateCertCap M m c) : RateCap (rLLN m c x) (M ^ 8 * X) := by
  have hM0 : 0 ≤ M := by linarith
  have hX0 : 0 ≤ X := by linarith
  have he2 : (2 : ℝ) ^ c.p ≤ M :=
    (pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 2) (by norm_num : (2 : ℝ) ≤ 16) c.p).trans hc.exp_le
  have he4 : (4 : ℝ) ^ c.p ≤ M :=
    (pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 4) (by norm_num : (4 : ℝ) ≤ 16) c.p).trans hc.exp_le
  have hgp : gm m c.p ≤ M := (gm_mono_right m (by omega : c.p ≤ 4 * c.p)).trans hc.moment_p
  have hg2p : gm m (2 * c.p) ≤ M := (gm_mono_right m (by omega : 2 * c.p ≤ 4 * c.p)).trans hc.moment_p
  have hg2g : gm m (2 * c.g) ≤ M := (gm_mono_right m (by omega : 2 * c.g ≤ 4 * c.g)).trans hc.moment_g
  have hc0 := hc.L_nonneg
  have hxA := hx.1.1
  have hxB := hx.1.2
  have hgp0 := gm_nonneg m c.p
  have hg2p0 := gm_nonneg m (2 * c.p)
  have hg2g0 := gm_nonneg m (2 * c.g)
  have hfac := rate_lln_factor hM
  have hbfac := rate_b_factor hM
  refine ⟨rLLN_nonneg m c hx.1, ?_, ?_⟩
  · change 4 * c.L ^ 2 * (2 ^ c.p * gm m c.p + 1) ^ 2 * x.A + 4 * c.L ^ 2 * gm m (2 * c.g) ≤ _
    calc
      _ ≤ 4 * M ^ 2 * (M * M + 1) ^ 2 * X + 4 * M ^ 2 * M := by gcongr <;> first | exact hc.L_le | exact hx.2.1
      _ ≤ (4 * M ^ 2 * (M ^ 2 + 1) ^ 2 + 4 * M ^ 3) * X := by nlinarith [pow_nonneg hM0 3]
      _ ≤ M ^ 8 * X := mul_le_mul_of_nonneg_right hfac hX0
  · change x.A + 2 * x.B + 4 ^ c.p * gm m (2 * c.p) ≤ _
    calc
      _ ≤ X + 2 * X + M * M := by gcongr <;> first | exact hx.2.1 | exact hx.2.2
      _ ≤ (3 + M ^ 2) * X := by nlinarith [sq_nonneg M]
      _ ≤ M ^ 8 * X := mul_le_mul_of_nonneg_right hbfac hX0

lemma RateCap.rDiag {x : RC} {X M lam : ℝ} {m : ℕ} {c : QC} (hM : 16 ≤ M)
    (hx : RateCap x X) (hX : 1 ≤ X) (hc : RateCertCap M m c)
    (hlam : 0 < lam) (hl : lam⁻¹ ≤ M) : RateCap (rDiag m c x lam) (M ^ 8 * X) := by
  have hM0 : 0 ≤ M := by linarith
  have hX0 : 0 ≤ X := by linarith
  have hl0 : 0 ≤ lam⁻¹ := by positivity
  have he4 : (4 : ℝ) ^ c.p ≤ M :=
    (pow_le_pow_left₀ (by norm_num : (0 : ℝ) ≤ 4) (by norm_num : (4 : ℝ) ≤ 16) c.p).trans hc.exp_le
  have hg2p : gm m (2 * c.p) ≤ M := (gm_mono_right m (by omega : 2 * c.p ≤ 4 * c.p)).trans hc.moment_p
  have hc0 := hc.L_nonneg
  have hxA := hx.1.1
  have hxB := hx.1.2
  have hg2p0 := gm_nonneg m (2 * c.p)
  have hg4p0 := gm_nonneg m (4 * c.p)
  have hg4g0 := gm_nonneg m (4 * c.g)
  have hfac := rate_diag_factor hM
  have hbfac := rate_b_factor hM
  refine ⟨rDiag_nonneg m c lam hx.1, ?_, ?_⟩
  · change 4 * c.L ^ 2 * (4 ^ c.p * gm m (2 * c.p) + 1) * x.A + 4 * c.L ^ 4 * gm m (4 * c.g) / lam ^ 2 ≤ _
    rw [div_eq_mul_inv, ← inv_pow]
    calc
      _ ≤ 4 * M ^ 2 * (M * M + 1) * X + 4 * M ^ 4 * M * M ^ 2 := by gcongr <;> first | exact hx.2.1 | exact hc.L_le | exact hc.moment_g
      _ ≤ (4 * M ^ 2 * (M ^ 2 + 1) + 4 * M ^ 7) * X := by nlinarith [pow_nonneg hM0 7]
      _ ≤ M ^ 8 * X := mul_le_mul_of_nonneg_right hfac hX0
  · change x.A + 2 * x.B + 16 ^ c.p * gm m (4 * c.p) ≤ _
    calc
      _ ≤ X + 2 * X + M * M := by gcongr <;> first | exact hx.2.1 | exact hx.2.2 | exact hc.exp_le | exact hc.moment_p
      _ ≤ (3 + M ^ 2) * X := by nlinarith [sq_nonneg M]
      _ ≤ M ^ 8 * X := mul_le_mul_of_nonneg_right hbfac hX0

lemma RateCap.pow_mono {r : RC} {M X : ℝ} {a b : ℕ} (hM : 16 ≤ M) (hX : 0 ≤ X)
    (hr : RateCap r (M ^ a * X)) (hab : a ≤ b) : RateCap r (M ^ b * X) :=
  hr.mono (mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by linarith) hab) hX)

/-- Cholesky amplification is bounded by a fixed power per revealed column. -/
theorem rChol_cap {g : RC} {M X lam Θ : ℝ} (hM : 16 ≤ M) (hg : RateCap g X)
    (hX : 1 ≤ X) (hlam : 0 < lam) (hl : lam⁻¹ ≤ M) (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ M)
    (j : ℕ) (hj : (j : ℝ) ≤ M) : RateCap (rChol g lam Θ j) (M ^ (32 * j) * X) := by
  have hM0 : 0 ≤ M := by linarith
  have hX0 : 0 ≤ X := by linarith
  have hM2 : M ≤ M ^ 2 := le_self_pow₀ (by linarith) (by omega)
  induction j with
  | zero => exact RateCap.zero (by positivity)
  | succ j ih =>
      have hj' : (j : ℝ) ≤ M := by exact_mod_cast (show (j : ℝ) ≤ M by push_cast at hj; linarith)
      have ih := ih hj'
      let Y := M ^ (32 * j) * X
      change RateCap (rChol g lam Θ j) Y at ih
      have hY0 : 0 ≤ Y := by positivity
      have hY1 : 1 ≤ Y := one_le_mul_of_one_le_of_one_le (rate_pow_one_le hM _) hX
      have hXY : X ≤ Y := by dsimp [Y]; nlinarith [rate_pow_one_le hM (32 * j)]
      have hmul := RateCap.rMul hM ih ih hΘ0 (hΘ.trans hM2) hΘ0 (hΘ.trans hM2)
      have hsum : RateCap (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ)) (M ^ 9 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rSum hM hmul hj'
      have hgg : RateCap g (M ^ 9 * Y) := (hg.mono hXY).mono (by nlinarith [rate_pow_one_le hM 9])
      have hres : RateCap (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) (M ^ 11 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rAdd hM hgg hsum
      have hsqrt : RateCap (rSqrt (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) lam) (M ^ 13 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rSqrt hM hres hlam hl
      have hinv : RateCap (rInv (rSqrt (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) lam) lam) (M ^ 19 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rInv hM hsqrt hlam hl
      have hlast : RateCap (rMul (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ)))
          (rInv (rSqrt (rAdd g (rSum j (rMul (rChol g lam Θ j) (rChol g lam Θ j) Θ Θ))) lam) lam)
          (Θ ^ 2) lam⁻¹) (M ^ 25 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rMul hM (hres.pow_mono hM hY0 (by omega)) hinv
          (sq_nonneg Θ) (pow_le_pow_left₀ hΘ0 hΘ 2) (inv_nonneg.mpr hlam.le) (hl.trans hM2)
      have hprev : RateCap (rChol g lam Θ j) (M ^ 32 * Y) := ih.mono (by nlinarith [rate_pow_one_le hM 32])
      have hfinal := RateCap.rMax hprev (RateCap.rMax (hsqrt.pow_mono hM hY0 (by omega)) (hlast.pow_mono hM hY0 (by omega)))
      have heq : M ^ 32 * Y = M ^ (32 * (j + 1)) * X := by
        dsimp only [Y]
        rw [Nat.mul_add, Nat.mul_one, pow_add]
        ring
      simpa only [rChol, heq] using hfinal

lemma RateCertCap.mono_dim {M : ℝ} {m m' : ℕ} {c : QC} (h : RateCertCap M m' c)
    (hm : m ≤ m') : RateCertCap M m c :=
  ⟨h.L_nonneg, h.L_le, h.exp_le, (gm_mono_left _ hm).trans h.moment_p,
    (gm_mono_left _ hm).trans h.moment_g⟩

/-- The five regularity certificates needed at each finite-program stage. -/
structure RateProgramCap (M : ℝ) (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) (Θ : ℝ) (cm K : ℕ) : Prop where
  gram : ∀ k ≤ K, RateCertCap M (k + 1) (qGram σ cφ Θ cm k)
  res : ∀ k ≤ K, RateCertCap M (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k))
  zd : ∀ k ≤ K, RateCertCap M (k + 1) (qZd σ cφ Θ cm k)
  hs : ∀ k ≤ K, RateCertCap M (k + 1) (qHs σ cφ Θ cm k)
  mom : ∀ k ≤ K, RateCertCap M (k + 1) (qMom σ cφ Θ cm cψ k)

/-- A closed polynomial exponent controls the accumulated parameter tail coefficients. -/
theorem rPar_cap (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) {M lam Θ : ℝ} (cm K : ℕ)
    (hM : 16 ≤ M) (hK : (K : ℝ) ≤ M) (hlam : 0 < lam) (hl : lam⁻¹ ≤ M)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ M) (hdata : RateProgramCap M σ cφ cψ Θ cm K) :
    ∀ k ≤ K, RateCap (rPar σ cφ cψ lam Θ cm k) (M ^ (64 * (K + 1) * k)) := by
  have hM0 : 0 ≤ M := by linarith
  have hM1 : 1 ≤ M := by linarith
  have hM2 : M ≤ M ^ 2 := le_self_pow₀ hM1 (by omega)
  intro k
  induction k with
  | zero => intro _; exact RateCap.zero (by positivity)
  | succ k ih =>
      intro hk
      have hk0 : k ≤ K := by omega
      have ih := ih hk0
      let X := M ^ (64 * (K + 1) * k)
      let Y := M ^ (32 * (K + 1)) * X
      let R := rPar σ cφ cψ lam Θ cm k
      let j := min (k + 1) cm
      let i := min k cm
      let L := rChol (rLLN (k + 1) (qGram σ cφ Θ cm k) R) lam Θ j
      let D := rDiag (k + 1) (qRes σ cφ Θ cm k (qSt σ cφ Θ cm k)) (rUnion R (rScale i L)) lam
      let z := rLLN (k + 1) (qZd σ cφ Θ cm k) R
      let q := rLLN (k + 1) (qHs σ cφ Θ cm k) R
      let m := rLLN (k + 1) (qMom σ cφ Θ cm cψ k) R
      change RateCap R X at ih
      have hX1 : 1 ≤ X := rate_pow_one_le hM _
      have hX0 : 0 ≤ X := by linarith
      have hY1 : 1 ≤ Y := one_le_mul_of_one_le_of_one_le (rate_pow_one_le hM _) hX1
      have hY0 : 0 ≤ Y := by linarith
      have hXY : X ≤ Y := by dsimp [Y]; nlinarith [rate_pow_one_le hM (32 * (K + 1))]
      have hjK : j ≤ K := (Nat.min_le_left _ _).trans hk
      have hiK : i ≤ K := (Nat.min_le_left _ _).trans hk0
      have hjM : (j : ℝ) ≤ M := (show (j : ℝ) ≤ (K : ℝ) by exact_mod_cast hjK).trans hK
      have hiM : (i : ℝ) ≤ M := (show (i : ℝ) ≤ (K : ℝ) by exact_mod_cast hiK).trans hK
      have hg := RateCap.rLLN hM ih hX1 (hdata.gram k hk0)
      have hLraw := rChol_cap hM hg (one_le_mul_of_one_le_of_one_le (rate_pow_one_le hM 8) hX1)
        hlam hl hΘ0 hΘ j hjM
      have hL : RateCap L Y := by
        have hh : RateCap L (M ^ (32 * j + 8) * X) := by
          simpa only [← mul_assoc, ← pow_add] using hLraw
        exact hh.pow_mono hM hX0 (by omega)
      have hR : RateCap R Y := ih.mono hXY
      have hz : RateCap z Y := (RateCap.rLLN hM ih hX1 (hdata.zd k hk0)).pow_mono hM hX0 (by omega)
      have hq : RateCap q Y := (RateCap.rLLN hM ih hX1 (hdata.hs k hk0)).pow_mono hM hX0 (by omega)
      have hm : RateCap m Y := (RateCap.rLLN hM ih hX1 (hdata.mom k hk0)).pow_mono hM hX0 (by omega)
      have hMY : Y ≤ M * Y := by nlinarith
      have hscaledL := RateCap.rScale hM hL hiM
      have hDinput : RateCap (rUnion R (rScale i L)) (M ^ 2 * Y) := by
        simpa only [pow_two, mul_assoc] using RateCap.rUnion hM (hR.mono hMY) hscaledL
      have hD : RateCap D (M ^ 10 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rDiag hM hDinput
          (one_le_mul_of_one_le_of_one_le (rate_pow_one_le hM 2) hY1) (hdata.res k hk0) hlam hl
      have hibd : iBd k (qZd σ cφ Θ cm k) ≤ M ^ 2 := ((hdata.zd k hk0).mono_dim (Nat.le_succ k)).iBd
      have hibd0 : 0 ≤ iBd k (qZd σ cφ Θ cm k) := mul_nonneg (hdata.zd k hk0).L_nonneg (gm_nonneg _ _)
      have hmul := RateCap.rMul hM hL hz hΘ0 (hΘ.trans hM2) hibd0 hibd
      have hsum : RateCap (rSum i (rMul L z Θ (iBd k (qZd σ cφ Θ cm k)))) (M ^ 9 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rSum hM hmul hiM
      have hz9 : RateCap z (M ^ 9 * Y) := hz.mono (by nlinarith [rate_pow_one_le hM 9])
      have hza : RateCap (rAdd z (rSum i (rMul L z Θ (iBd k (qZd σ cφ Θ cm k))))) (M ^ 11 * Y) := by
        simpa only [← mul_assoc, ← pow_add] using RateCap.rAdd hM hz9 hsum
      have hq11 : RateCap q (M ^ 11 * Y) := hq.mono (by nlinarith [rate_pow_one_le hM 11])
      have hqu : RateCap (rUnion q (rAdd z (rSum i (rMul L z Θ (iBd k (qZd σ cφ Θ cm k)))))) (M ^ 12 * Y) := by
        simpa only [← mul_assoc, ← pow_succ'] using RateCap.rUnion hM hq11 hza
      have hL10 : RateCap L (M ^ 10 * Y) := hL.mono (by nlinarith [rate_pow_one_le hM 10])
      have hmax := RateCap.rMax hL10 hD
      have hqun : RateCap (rUnion (rMax L D) (rUnion q (rAdd z (rSum i (rMul L z Θ (iBd k (qZd σ cφ Θ cm k))))))) (M ^ 13 * Y) := by
        simpa only [← mul_assoc, ← pow_succ'] using RateCap.rUnion hM (hmax.pow_mono hM hY0 (by omega)) hqu
      have hscale : RateCap (rScale j (rUnion (rMax L D) (rUnion q (rAdd z (rSum i (rMul L z Θ (iBd k (qZd σ cφ Θ cm k)))))))) (M ^ 14 * Y) := by
        simpa only [← mul_assoc, ← pow_succ'] using RateCap.rScale hM hqun hjM
      have hi := RateCap.rInv hM hL hlam hl
      have hm6 : RateCap m (M ^ 6 * Y) := hm.mono (by nlinarith [rate_pow_one_le hM 6])
      have him : RateCap (rUnion (rInv L lam) m) (M ^ 7 * Y) := by
        simpa only [← mul_assoc, ← pow_succ'] using RateCap.rUnion hM hi hm6
      have hinner := RateCap.rUnion hM hscale (him.pow_mono hM hY0 (show 7 ≤ 14 by omega))
      have hinner15 := hinner
      simp only [← mul_assoc, ← pow_succ'] at hinner15
      have hR15 : RateCap R (M ^ 15 * Y) := hR.mono (by nlinarith [rate_pow_one_le hM 15])
      have hfinal : RateCap (rPar σ cφ cψ lam Θ cm (k + 1)) (M ^ 16 * Y) := by
        simpa only [rPar, ← mul_assoc, ← pow_succ', R, L, D, z, q, m, i, j] using RateCap.rUnion hM hR15 hinner15
      have hnorm : RateCap (rPar σ cφ cψ lam Θ cm (k + 1))
          (M ^ (16 + 32 * (K + 1)) * X) := by
        simpa only [Y, ← mul_assoc, ← pow_add] using hfinal
      have hfinal' := hnorm.pow_mono hM hX0 (show 16 + 32 * (K + 1) ≤ 64 * (K + 1) by omega)
      have heq : M ^ (64 * (K + 1)) * X = M ^ (64 * (K + 1) * (k + 1)) := by
        dsimp only [X]
        rw [Nat.mul_add, Nat.mul_one, pow_add]
        ring
      simpa only [heq] using hfinal'

/-- Explicit upper bound for both tail coefficients of every moment at the final stage. -/
theorem rMom_cap (σ : ℕ → ℝ) (cφ cψ : ℕ → QC) {M lam Θ : ℝ} (cm K : ℕ)
    (hM : 16 ≤ M) (hK : (K : ℝ) ≤ M) (hlam : 0 < lam) (hl : lam⁻¹ ≤ M)
    (hΘ0 : 0 ≤ Θ) (hΘ : Θ ≤ M) (hdata : RateProgramCap M σ cφ cψ Θ cm K) :
    RateCap (rMom σ cφ cψ lam Θ cm K) (M ^ (64 * (K + 1) ^ 2)) := by
  have hR := rPar_cap σ cφ cψ cm K hM hK hlam hl hΘ0 hΘ hdata K le_rfl
  have htop := RateCap.rLLN hM hR (rate_pow_one_le hM _) ((hdata.mom K le_rfl).mono_dim (Nat.le_succ K))
  have htop' : RateCap (rMomTop σ cφ cψ lam Θ cm K) (M ^ (8 + 64 * (K + 1) * K)) := by
    simpa only [rMomTop, ← pow_add] using htop
  apply RateCap.rMax
  · apply hR.mono
    apply pow_le_pow_right₀ (by linarith : 1 ≤ M)
    nlinarith
  · apply htop'.mono
    apply pow_le_pow_right₀ (by linarith : 1 ≤ M)
    nlinarith

/-- An elementary scalar base covering regularity, Gaussian moments and all numerical factors. -/
def rateEnvelopeBase (R : ℝ) (K D : ℕ) : ℝ := 16 + R + 16 ^ D + gm (K + 1) (4 * D)

lemma rateEnvelopeBase_bounds {R : ℝ} (hR : 0 ≤ R) (K D : ℕ) :
    16 ≤ rateEnvelopeBase R K D ∧ R ≤ rateEnvelopeBase R K D ∧
      (16 : ℝ) ^ D ≤ rateEnvelopeBase R K D ∧ gm (K + 1) (4 * D) ≤ rateEnvelopeBase R K D := by
  have he : (0 : ℝ) ≤ 16 ^ D := by positivity
  have hg := gm_nonneg (K + 1) (4 * D)
  dsimp only [rateEnvelopeBase]
  constructor
  · linarith
  constructor
  · linarith
  constructor <;> linarith

/-- Use any elementary majorant for the regularity constants and Gaussian moments. -/
theorem RateCertCap.of_majorants {R M : ℝ} {K D m : ℕ} {c : QC}
    (hR : R ≤ M) (hexp : (16 : ℝ) ^ D ≤ M) (hmom : gm (K + 1) (4 * D) ≤ M)
    (hm : m ≤ K + 1) (hL0 : 0 ≤ c.L) (hL : c.L ≤ R) (hp : c.p ≤ D) (hg : c.g ≤ D) :
    RateCertCap M m c := by
  refine ⟨hL0, hL.trans hR, ?_, ?_, ?_⟩
  · exact (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 16) hp).trans hexp
  · exact ((gm_mono_left _ hm).trans (gm_mono_right _ (Nat.mul_le_mul_left 4 hp))).trans hmom
  · exact ((gm_mono_left _ hm).trans (gm_mono_right _ (Nat.mul_le_mul_left 4 hg))).trans hmom

/-- Turn ordinary uniform coefficient/degree bounds into the cap used by the rate theorem. -/
theorem RateCertCap.of_bounds {R : ℝ} {K D m : ℕ} {c : QC} (hR : 0 ≤ R)
    (hm : m ≤ K + 1) (hL0 : 0 ≤ c.L) (hL : c.L ≤ R) (hp : c.p ≤ D) (hg : c.g ≤ D) :
    RateCertCap (rateEnvelopeBase R K D) m c := by
  have hbase := rateEnvelopeBase_bounds hR K D
  refine ⟨hL0, hL.trans hbase.2.1, ?_, ?_, ?_⟩
  · exact (pow_le_pow_right₀ (by norm_num : (1 : ℝ) ≤ 16) hp).trans hbase.2.2.1
  · exact ((gm_mono_left _ hm).trans (gm_mono_right _ (Nat.mul_le_mul_left 4 hp))).trans hbase.2.2.2
  · exact ((gm_mono_left _ hm).trans (gm_mono_right _ (Nat.mul_le_mul_left 4 hg))).trans hbase.2.2.2

#print axioms rChol_cap
#print axioms rPar_cap
#print axioms rMom_cap

end TensorEngine.RatesGen
