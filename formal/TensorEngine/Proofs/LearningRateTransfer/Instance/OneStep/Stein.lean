import TensorEngine.Proofs.LearningRateTransfer.Instance.OneStep.Coupling

/-! One-step tanh instance: G, J and the row coefficients with the A-Lipschitz bound. -/

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

lemma gaussian_linear_sq (a b : ℝ) :
    (∫ w : ℝ × ℝ, (a * w.1 + b * w.2) ^ 2 ∂columnLaw) = a ^ 2 + b ^ 2 := by
  have hx : MemLp (fun w : ℝ × ℝ => w.1) 2 columnLaw := (memLp_id_gaussianReal 2).comp_fst γ
  have hy : MemLp (fun w : ℝ × ℝ => w.2) 2 columnLaw := (memLp_id_gaussianReal 2).comp_snd γ
  have hc : Integrable (fun w : ℝ × ℝ => w.1 * w.2) columnLaw := hx.integrable_mul hy
  have he : (fun w : ℝ × ℝ => (a * w.1 + b * w.2) ^ 2) =
      (fun w => (a ^ 2 * w.1 ^ 2 + (2 * a * b) * (w.1 * w.2)) + b ^ 2 * w.2 ^ 2) := by
    funext w
    ring
  rw [he, integral_add (f := fun w => a ^ 2 * w.1 ^ 2 + (2 * a * b) * (w.1 * w.2))
    ((hx.integrable_sq.const_mul _).add (hc.const_mul _)) (hy.integrable_sq.const_mul _),
    integral_add (f := fun w => a ^ 2 * w.1 ^ 2) (hx.integrable_sq.const_mul _) (hc.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul,
    integral_fun_fst (μ := γ) (ν := γ) (fun z : ℝ => z ^ 2),
    integral_fun_snd (μ := γ) (ν := γ) (fun z : ℝ => z ^ 2),
    integral_prod_mul (μ := γ) (ν := γ) (fun z : ℝ => z) (fun z : ℝ => z)]
  simp [gaussian_sq]

lemma memLp_G (s : ℝ) : MemLp (G s) 2 columnLaw := by
  have hx : MemLp (fun w : ℝ × ℝ => w.1) 2 columnLaw := (memLp_id_gaussianReal 2).comp_fst γ
  have hy : MemLp (fun w : ℝ × ℝ => w.2) 2 columnLaw := (memLp_id_gaussianReal 2).comp_snd γ
  convert (hx.const_mul (C s / q * Real.sqrt q)).add
    (hy.const_mul (Real.sqrt (Q s - C s ^ 2 / q))) using 1
  funext w
  dsimp [G, H]
  ring

lemma G_increment_sq (s t : ℝ) : (∫ w, (G s w - G t w) ^ 2 ∂columnLaw) ≤ (s - t) ^ 2 := by
  have he : (fun w => G s w - G t w) = fun w : ℝ × ℝ =>
      ((C s - C t) / q * Real.sqrt q) * w.1 +
        (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) * w.2 := by
    funext w
    dsimp [G, H]
    ring
  have hi : (∫ w, (G s w - G t w) ^ 2 ∂columnLaw) =
      ((C s - C t) / q * Real.sqrt q) ^ 2 +
        (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) ^ 2 := by
    calc
      _ = ∫ w : ℝ × ℝ, (((C s - C t) / q * Real.sqrt q) * w.1 +
          (Real.sqrt (Q s - C s ^ 2 / q) - Real.sqrt (Q t - C t ^ 2 / q)) * w.2) ^ 2 ∂columnLaw :=
        integral_congr_ae (Filter.Eventually.of_forall fun w => by rw [congrFun he w])
      _ = _ := gaussian_linear_sq _ _
  rw [hi]
  have ha : ((C s - C t) / q * Real.sqrt q) ^ 2 = (C s - C t) ^ 2 / q := by
    rw [mul_pow, Real.sq_sqrt q_pos.le]
    field_simp [q_pos.ne']
  rw [ha]
  exact cholesky_increment_sq s t

lemma mean_abs_sq_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ]
    {f : Ω → ℝ} (hf : MemLp f 2 μ) : (∫ w, |f w| ∂μ) ^ 2 ≤ ∫ w, f w ^ 2 ∂μ := by
  have h := variance_nonneg (X := fun w => |f w|) (μ := μ)
  rw [variance_eq_sub (X := fun w => |f w|) hf.abs] at h
  simpa only [Pi.pow_apply, sq_abs] using (sub_nonneg.mp h)

lemma G_increment_abs (s t : ℝ) : (∫ w, |G s w - G t w| ∂columnLaw) ≤ |s - t| := by
  have hsq := mean_abs_sq_le ((memLp_G s).sub (memLp_G t))
  have h0 : 0 ≤ ∫ w, |G s w - G t w| ∂columnLaw := integral_nonneg fun w => abs_nonneg _
  change (∫ w, |G s w - G t w| ∂columnLaw) ^ 2 ≤ ∫ w, (G s w - G t w) ^ 2 ∂columnLaw at hsq
  nlinarith [G_increment_sq s t, sq_abs (s - t), abs_nonneg (s - t)]

lemma k_bound (s : ℝ) : |C s + D s| ≤ 2 := by
  have hd : |D s| ≤ 1 := (abs_of_nonneg (D_bounds s).1).trans_le (D_bounds s).2
  exact (abs_add_le _ _).trans (by linarith [C_bound s])

lemma k_lipschitz (s t : ℝ) : |(C s + D s) - (C t + D t)| ≤ 3 * |s - t| := by
  have he : (C s + D s) - (C t + D t) = (C s - C t) + (D s - D t) := by ring
  rw [he]
  exact (abs_add_le _ _).trans (by linarith [C_lipschitz s t, D_lipschitz s t])

lemma J_lipschitz {R s t : ℝ} (ht : |t| ≤ R) : |J s - J t| ≤ (2 + 3 * R) * |s - t| := by
  have he : J s - J t = (s - t) * (C s + D s) + t * ((C s + D s) - (C t + D t)) := by
    dsimp [J]
    ring
  rw [he]
  calc
    _ ≤ |(s - t) * (C s + D s)| + |t * ((C s + D s) - (C t + D t))| := abs_add_le _ _
    _ ≤ |s - t| * 2 + R * (3 * |s - t|) := by
      rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left (k_bound s) (abs_nonneg _))
        (mul_le_mul ht (k_lipschitz s t) (abs_nonneg _) ((abs_nonneg t).trans ht))
    _ = _ := by ring

lemma Hplus_difference (s t : ℝ) (w : (ℝ × ℝ) × ℝ) :
    |Hplus s w - Hplus t w| ≤ |G s w.1 - G t w.1| + |J s - J t| * |w.2| := by
  have he : Hplus s w - Hplus t w =
      (G s w.1 - G t w.1) + (J s - J t) * w.2 * d (H w.1.1) := by
    dsimp [Hplus]
    ring
  rw [he]
  calc
    _ ≤ |G s w.1 - G t w.1| + |(J s - J t) * w.2 * d (H w.1.1)| := abs_add_le _ _
    _ ≤ _ := by
      rw [abs_mul, abs_mul, abs_of_nonneg (d_bounds _).1]
      exact add_le_add_right (mul_le_of_le_one_right (by positivity) (d_bounds _).2) _

lemma integrable_Hplus_difference (s t : ℝ) :
    Integrable (fun w => Hplus s w - Hplus t w) rowLaw := by
  have hg : Integrable (fun w : (ℝ × ℝ) × ℝ => |G s w.1 - G t w.1|) rowLaw :=
    (((memLp_G s).sub (memLp_G t)).integrable one_le_two).abs.comp_fst γ
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => |w.2|) rowLaw :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd (γ.prod γ)
  exact (hg.add (hv.const_mul _)).mono'
    (((continuous_Hplus s).sub (continuous_Hplus t)).measurable.aestronglyMeasurable)
    (Filter.Eventually.of_forall (Hplus_difference s t))

/-- The row increment bound (36) of docs/research/lr_transfer_instance.md. -/
theorem Hplus_increment_abs {R s t : ℝ} (ht : |t| ≤ R) :
    (∫ w, |Hplus s w - Hplus t w| ∂rowLaw) ≤ (3 + 3 * R) * |s - t| := by
  have hg : Integrable (fun w : (ℝ × ℝ) × ℝ => |G s w.1 - G t w.1|) rowLaw :=
    (((memLp_G s).sub (memLp_G t)).integrable one_le_two).abs.comp_fst γ
  have hv : Integrable (fun w : (ℝ × ℝ) × ℝ => |w.2|) rowLaw :=
    ((memLp_id_gaussianReal (μ := 0) (v := 1) 2).integrable one_le_two).abs.comp_snd (γ.prod γ)
  calc
    _ ≤ ∫ w : (ℝ × ℝ) × ℝ, |G s w.1 - G t w.1| + |J s - J t| * |w.2| ∂rowLaw :=
      integral_mono (integrable_Hplus_difference s t).abs (hg.add (hv.const_mul _))
        (Hplus_difference s t)
    _ = (∫ w, |G s w - G t w| ∂columnLaw) + |J s - J t| * (∫ z : ℝ, |z| ∂γ) := by
      rw [integral_add (f := fun w => |G s w.1 - G t w.1|)
        (g := fun w : (ℝ × ℝ) × ℝ => |J s - J t| * |w.2|) hg (hv.const_mul _),
        integral_const_mul |J s - J t| (fun w : (ℝ × ℝ) × ℝ => |w.2|),
        integral_fun_fst (μ := γ.prod γ) (ν := γ) (fun w => |G s w - G t w|),
        integral_fun_snd (μ := γ.prod γ) (ν := γ) (fun z : ℝ => |z|)]
      simp
    _ ≤ |s - t| + |J s - J t| := add_le_add (G_increment_abs s t)
      (mul_le_of_le_one_right (abs_nonneg _) gaussian_abs_le_one)
    _ ≤ _ := by nlinarith [J_lipschitz (s := s) ht]

lemma d_pair_bound (x z : ℝ) : |d x * d z| ≤ 1 := by
  rw [abs_mul, abs_of_nonneg (d_bounds x).1, abs_of_nonneg (d_bounds z).1]
  exact (mul_le_mul_of_nonneg_right (d_bounds x).2 (d_bounds z).1).trans
    (by simpa using (d_bounds z).2)

lemma tanh_pair_bound (x z : ℝ) : |Real.tanh x * Real.tanh z| ≤ 1 := by
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right (Real.abs_tanh_lt_one x).le (abs_nonneg _)).trans
    (by simpa using (Real.abs_tanh_lt_one z).le)

/-- The row derivative correlation in the Stein coefficient. -/
def rowD (s : ℝ) : ℝ := ∫ w, d (H w.1.1) * d (Hplus s w) ∂rowLaw

/-- The row activation correlation in the Stein coefficient. -/
def rowC (s : ℝ) : ℝ := ∫ w, Real.tanh (H w.1.1) * Real.tanh (Hplus s w) ∂rowLaw

lemma integrable_rowD (s : ℝ) : Integrable (fun w => d (H w.1.1) * d (Hplus s w)) rowLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_d.comp (continuous_H.comp (continuous_fst.comp continuous_fst))).mul
      (continuous_d.comp (continuous_Hplus s))).measurable.aestronglyMeasurable)
  exact fun w => d_pair_bound _ _

lemma integrable_rowC (s : ℝ) :
    Integrable (fun w => Real.tanh (H w.1.1) * Real.tanh (Hplus s w)) rowLaw := by
  apply integrable_bounded (B := 1)
    (((continuous_tanh'.comp (continuous_H.comp (continuous_fst.comp continuous_fst))).mul
      (continuous_tanh'.comp (continuous_Hplus s))).measurable.aestronglyMeasurable)
  exact fun w => tanh_pair_bound _ _

lemma rowD_bound (s : ℝ) : |rowD s| ≤ 1 := by
  simpa only [rowD, Real.norm_eq_abs, probReal_univ, mul_one] using
    (norm_integral_le_of_norm_le_const (μ := rowLaw) (f := fun w => d (H w.1.1) * d (Hplus s w))
      (Filter.Eventually.of_forall fun w => d_pair_bound _ _))

lemma weighted_integral_difference {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω}
    {w f g : Ω → ℝ} {act : ℝ → ℝ} {L : ℝ}
    (hw : ∀ x, |w x| ≤ 1) (ha : ∀ x z, |act x - act z| ≤ L * |x - z|)
    (hf : Integrable (fun x => w x * act (f x)) μ) (hg : Integrable (fun x => w x * act (g x)) μ)
    (hd : Integrable (fun x => f x - g x) μ) :
    |(∫ x, w x * act (f x) ∂μ) - (∫ x, w x * act (g x) ∂μ)| ≤ L * ∫ x, |f x - g x| ∂μ := by
  rw [← integral_sub hf hg, ← integral_const_mul]
  apply abs_integral_le_integral_abs.trans
  apply integral_mono (hf.sub hg).abs (hd.abs.const_mul L)
  intro x
  change |w x * act (f x) - w x * act (g x)| ≤ L * |f x - g x|
  rw [← mul_sub, abs_mul]
  exact (mul_le_of_le_one_left (abs_nonneg _) (hw x)).trans (ha _ _)

lemma rowD_difference (s t : ℝ) :
    |rowD s - rowD t| ≤ 2 * ∫ w, |Hplus s w - Hplus t w| ∂rowLaw :=
  weighted_integral_difference (fun w => (abs_of_nonneg (d_bounds _).1).trans_le (d_bounds _).2)
    d_lipschitz (integrable_rowD s) (integrable_rowD t) (integrable_Hplus_difference s t)

lemma rowC_difference (s t : ℝ) :
    |rowC s - rowC t| ≤ ∫ w, |Hplus s w - Hplus t w| ∂rowLaw := by
  simpa only [rowC, one_mul] using weighted_integral_difference (L := 1)
    (fun w : (ℝ × ℝ) × ℝ => (Real.abs_tanh_lt_one (H w.1.1)).le)
    (fun x z => by simpa only [one_mul] using abs_tanh_sub_le x z)
    (integrable_rowC s) (integrable_rowC t) (integrable_Hplus_difference s t)

/-- The coefficient bound (37) of docs/research/lr_transfer_instance.md. -/
theorem A_lipschitz (s t : ℝ) (ht : |t| ≤ 1 / 8) : |A s - A t| ≤ 20 * |s - t| := by
  have he : A s - A t = ((C s + D s) - (C t + D t)) * rowD s +
      (C t + D t) * (rowD s - rowD t) + (rowC s - rowC t) := by
    dsimp [A, rowD, rowC]
    ring
  rw [he]
  calc
    _ ≤ |((C s + D s) - (C t + D t)) * rowD s| +
        |(C t + D t) * (rowD s - rowD t)| + |rowC s - rowC t| :=
      (abs_add_le _ _).trans (add_le_add_left (abs_add_le _ _) _)
    _ ≤ 3 * |s - t| + 5 * (∫ w, |Hplus s w - Hplus t w| ∂rowLaw) := by
      rw [abs_mul, abs_mul]
      have h1 := mul_le_mul (k_lipschitz s t) (rowD_bound s) (abs_nonneg _)
        (by positivity : 0 ≤ 3 * |s - t|)
      have h2 := mul_le_mul (k_bound t) (rowD_difference s t) (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 2)
      nlinarith [rowC_difference s t]
    _ ≤ _ := by nlinarith [Hplus_increment_abs (s := s) ht, abs_nonneg (s - t)]

end TensorEngine.LearningRateTransfer.Instance
