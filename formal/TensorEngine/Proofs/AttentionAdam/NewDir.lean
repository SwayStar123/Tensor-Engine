/- Adam's second update reads a second Gaussian direction.

   For c_r = k_r·ξ on the embedding coordinates (k_1 ≠ 0) and w with ⟨w, k_0⟩ ≠ 0 or ⟨w, k_1⟩ ≠ 0, the map
   y_1 ↦ E[adS(y_0 c_0, y_1 c_1) w·ξ] is not constant for some y_0 (`newDir`). Write w = λ k_1 + (⊥) or, when
   w ⊥ k_1, w = μ u + (⊥) with u = k_0 − ρ k_1 ⊥ k_1 and ℓ = u·ξ, so c_0 = ρ c_1 + ℓ; the ⊥ parts average out
   (`Blocks.integral_mul_perp`). Then one of three sign arguments applies pointwise:
   * ⟨w, k_1⟩ ≠ 0, y_0 = 0: flipping y_1 moves adS(0, y_1 c_1) c_1 by a positive amount (`adS_flip_pos`);
   * ρ = 0, y_0 = 1: c_0 (adS(c_0, c_1) + adS(c_0, −c_1) − 2 adS(c_0, 0)) < 0, the second moment grows with the
     second entry (needs β₁ > 0, `adS_even_neg`);
   * ρ ≠ 0, y_0 = 1: the flip difference ℓ (adS(c_0, c_1) − adS(c_0, −c_1)) has, after the reflection ℓ ↦ −ℓ that
     fixes c_1 (`integral_flip`), the sign of −ρ: the first entry enters the second moment (β₂ > 0, `adS_odd_neg`).
   With β₁ = 0 and ⟨k_0, k_1⟩ = 0 the w ⊥ k_1 direction is genuinely constant in y_1 (heuristic remark: the
   integrand is then odd in ℓ), so β₁ > 0 is not a proof artefact there. -/
import TensorEngine.Proofs.AttentionAdam.PivotWitness

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AttentionAdam.Prog

open GenX Ops

/-! ### Adam's two-entry update -/

section TwoEntry

/-- The denominator of Adam's two-entry update. -/
def adD (a : AdamMlp.Cfg) (x y : ℝ) : ℝ :=
  Real.sqrt (((1 - a.β₂) * a.β₂ * (x * x) + (1 - a.β₂) * (y * y)) / (1 - a.β₂ ^ 2)) + a.ε

lemma adS_two (a : AdamMlp.Cfg) (x y : ℝ) :
    AdamMlp.adS a ![x, y] = ((1 - a.β₁) * a.β₁ * x + (1 - a.β₁) * y) / (1 - a.β₁ ^ 2) / adD a x y := by
  simp only [AdamMlp.adS, Training.adamUpd, AdamMlp.ema, Fin.sum_univ_two, adD]
  norm_num

variable {a : AdamMlp.Cfg}

lemma adD_pos (hε : 0 < a.ε) (x y : ℝ) : 0 < adD a x y := add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) hε

variable (hβ0 : 0 < a.β₂) (hβ1 : a.β₂ < 1)
include hβ0 hβ1

/-- The denominator grows strictly with the second entry's square. -/
lemma adD_lt_snd (x : ℝ) {y y' : ℝ} (h : y * y < y' * y') : adD a x y < adD a x y' := by
  have hb : 0 < 1 - a.β₂ ^ 2 := by nlinarith
  have hn : 0 ≤ (1 - a.β₂) * a.β₂ * (x * x) + (1 - a.β₂) * (y * y) := by
    have := mul_self_nonneg x
    have := mul_self_nonneg y
    have : 0 < 1 - a.β₂ := by linarith
    positivity
  unfold adD
  gcongr

/-- … and with the first entry's square. -/
lemma adD_lt_fst (y : ℝ) {x x' : ℝ} (h : x * x < x' * x') : adD a x y < adD a x' y := by
  have hb : 0 < 1 - a.β₂ ^ 2 := by nlinarith
  have hn : 0 ≤ (1 - a.β₂) * a.β₂ * (x * x) + (1 - a.β₂) * (y * y) := by
    have := mul_self_nonneg x
    have := mul_self_nonneg y
    have : 0 < 1 - a.β₂ := by linarith
    positivity
  unfold adD
  gcongr

variable (hε : 0 < a.ε) (hb1 : a.β₁ < 1)
include hε hb1

/-- **The second entry lowers Adam's update along the first**: x (adS(x, y) + adS(x, −y) − 2 adS(x, 0)) < 0. -/
lemma adS_even_neg (hb0 : 0 < a.β₁) {x y : ℝ} (hx : x ≠ 0) (hy : y ≠ 0) :
    x * (AdamMlp.adS a ![x, y] + AdamMlp.adS a ![x, -y] - 2 * AdamMlp.adS a ![x, 0]) < 0 := by
  have hD0 := adD_pos hε x 0
  have hlt : adD a x 0 < adD a x y := adD_lt_snd hβ0 hβ1 x (by simpa using mul_self_pos.2 hy)
  have hneg : adD a x (-y) = adD a x y := by simp [adD]
  have hC : 0 < 1 - a.β₁ ^ 2 := by nlinarith
  rw [adS_two, adS_two, adS_two, hneg]
  have hD1 : 0 < adD a x y := hD0.trans hlt
  have e : x * (((1 - a.β₁) * a.β₁ * x + (1 - a.β₁) * y) / (1 - a.β₁ ^ 2) / adD a x y
      + ((1 - a.β₁) * a.β₁ * x + (1 - a.β₁) * -y) / (1 - a.β₁ ^ 2) / adD a x y
      - 2 * (((1 - a.β₁) * a.β₁ * x + (1 - a.β₁) * 0) / (1 - a.β₁ ^ 2) / adD a x 0))
      = 2 * ((1 - a.β₁) * a.β₁ * (x * x) / (1 - a.β₁ ^ 2)) * (1 / adD a x y - 1 / adD a x 0) := by
    field_simp
    ring
  rw [e]
  have hx2 := mul_self_pos.2 hx
  have h1 : 0 < 1 - a.β₁ := by linarith
  refine mul_neg_of_pos_of_neg (by positivity) ?_
  rw [sub_neg]
  exact one_div_lt_one_div_of_lt hD0 hlt

/-- **The first entry enters the flip difference with the sign of −ρ**: for ρ ℓ y ≠ 0,
    ρ (ℓ (adS(ρy + ℓ, y) − adS(ρy + ℓ, −y)) − ℓ (adS(ρy − ℓ, y) − adS(ρy − ℓ, −y))) < 0. -/
lemma adS_odd_neg (hb0 : 0 ≤ a.β₁) {ρ l y : ℝ} (h : ρ * l * y ≠ 0) :
    ρ * (l * (AdamMlp.adS a ![ρ * y + l, y] - AdamMlp.adS a ![ρ * y + l, -y])
      + -l * (AdamMlp.adS a ![ρ * y + -l, y] - AdamMlp.adS a ![ρ * y + -l, -y])) < 0 := by
  have hneg : ∀ x, adD a x (-y) = adD a x y := fun x => by simp [adD]
  have hC : 0 < 1 - a.β₁ ^ 2 := by nlinarith
  set Dp := adD a (ρ * y + l) y
  set Dm := adD a (ρ * y + -l) y
  have hp : 0 < Dp := adD_pos hε _ _
  have hm : 0 < Dm := adD_pos hε _ _
  rw [adS_two, adS_two, adS_two, adS_two, hneg, hneg]
  have e : ρ * (l * (((1 - a.β₁) * a.β₁ * (ρ * y + l) + (1 - a.β₁) * y) / (1 - a.β₁ ^ 2) / Dp
      - ((1 - a.β₁) * a.β₁ * (ρ * y + l) + (1 - a.β₁) * -y) / (1 - a.β₁ ^ 2) / Dp)
      + -l * (((1 - a.β₁) * a.β₁ * (ρ * y + -l) + (1 - a.β₁) * y) / (1 - a.β₁ ^ 2) / Dm
      - ((1 - a.β₁) * a.β₁ * (ρ * y + -l) + (1 - a.β₁) * -y) / (1 - a.β₁ ^ 2) / Dm))
      = 2 * ((1 - a.β₁) / (1 - a.β₁ ^ 2)) * ((ρ * l * y) * (Dm - Dp) / (Dp * Dm)) := by
    field_simp
    ring
  rw [e]
  refine mul_neg_of_pos_of_neg (mul_pos two_pos (div_pos (by linarith) hC)) (div_neg_of_neg_of_pos ?_
    (mul_pos hp hm))
  -- (ρy ± ℓ)² differ by 4ρℓy, and the denominator grows with the first entry's square
  rcases lt_or_gt_of_ne h with hz | hz
  · exact mul_neg_of_neg_of_pos hz (sub_pos.2 (adD_lt_fst hβ0 hβ1 y (by nlinarith)))
  · exact mul_neg_of_pos_of_neg hz (sub_neg.2 (adD_lt_fst hβ0 hβ1 y (by nlinarith)))

omit hβ0 hβ1 hb1 in
/-- Flipping the newest of two entries moves Adam's update with its sign: b (adS(x, b) − adS(x, −b)) > 0. -/
lemma adS_flip_two (hb0 : 0 ≤ a.β₁) (x : ℝ) {b : ℝ} (hb : b ≠ 0) (hb1 : a.β₁ < 1) :
    0 < b * (AdamMlp.adS a ![x, b] - AdamMlp.adS a ![x, -b]) := by
  have e : ∀ y, (fun r : Fin (1 + 1) => if (r : ℕ) = 1 then y else ![x, 0] r) = ![x, y] := fun y => by
    funext r
    fin_cases r <;> simp
  simpa only [e] using adS_flip_pos a hb0 hb1 hε ![x, 0] hb

end TwoEntry

/-! ### Gaussian integrals along token directions -/

variable {S d : ℕ} (T : ℕ)

variable (S) in
/-- v·ξ on the embedding coordinates. -/
def eTok (v : Fin d → ℝ) (ξ : Fin (K S d T) → ℝ) : ℝ := ∑ b, v b * ξ ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩

variable (S) in
lemma plx_eTok (v : Fin d → ℝ) : Plx (eTok S T v) :=
  LocPL.finset_sum (F := fun b _ ξ => v b * ξ ⟨_, emb_lt_K T b⟩) _ fun _ _ => (plx_const _).mul (plx_coord _)

lemma eTok_add_smul (v w : Fin d → ℝ) (r : ℝ) (ξ : Fin (K S d T) → ℝ) :
    eTok S T (fun b => v b + r * w b) ξ = eTok S T v ξ + r * eTok S T w ξ := by
  simp only [eTok, add_mul, sum_add_distrib, mul_sum, mul_assoc]

open Matrix in
/-- **The reflection along r ⊥ k preserves the Gaussian**: E[f(k·ξ, r·ξ)] = E[f(k·ξ, −r·ξ)]. -/
lemma integral_flip {k r : Fin d → ℝ} (hkr : ∑ b, k b * r b = 0) (f : (Fin 2 → ℝ) → ℝ) (hf : Measurable f) :
    ∫ ξ, f ![eTok S T k ξ, eTok S T r ξ] ∂(stdPi (K S d T))
      = ∫ ξ, f ![eTok S T k ξ, -eTok S T r ξ] ∂(stdPi (K S d T)) := by
  set e : Fin d → Fin (K S d T) := fun b => ⟨idx (.emb b : Slot S d), emb_lt_K T b⟩
  set P : Matrix (Fin d) (Fin (K S d T)) ℝ := Matrix.of fun b l => if l = e b then 1 else 0
  have hP : ∀ ξ : Fin (K S d T) → ℝ, P *ᵥ ξ = fun b => ξ (e b) := fun ξ => by
    funext b
    simp [P, Matrix.mulVec, dotProduct]
  have hPP : P * P.transpose = 1 := by
    ext b b'
    simp only [P, Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, mul_ite, mul_one, mul_zero,
      Matrix.one_apply]
    rw [sum_eq_single (e b) (fun l _ hl => by simp [hl]) (by simp)]
    simp [(emb_inj (S := S) T).eq_iff, e]
  -- the rows k, ±r have the same Gram matrix
  set M : ℝ → Matrix (Fin 2) (Fin d) ℝ := fun σ => Matrix.of ![k, σ • r]
  have hM : (M 1 * P) * (M 1 * P).transpose = (M (-1) * P) * (M (-1) * P).transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul,
      Matrix.mul_assoc, ← Matrix.mul_assoc P, hPP, Matrix.one_mul]
    have hrk : ∑ b, r b * k b = 0 := by simpa only [mul_comm] using hkr
    ext i j
    fin_cases i <;> fin_cases j <;> simp [M, Matrix.mul_apply, hkr, hrk]
  have h₁ := Blocks.integral_mulVec_stdG (M 1 * P) f hf
  have h₂ := Blocks.integral_mulVec_stdG (M (-1) * P) f hf
  rw [hM, ← h₂] at h₁
  have hv : ∀ σ (ξ : Fin (K S d T) → ℝ), (M σ * P) *ᵥ ξ = ![eTok S T k ξ, σ * eTok S T r ξ] := fun σ ξ => by
    rw [← Matrix.mulVec_mulVec, hP]
    funext i
    fin_cases i <;> simp [M, Matrix.mulVec, dotProduct, eTok, e, mul_sum, mul_assoc]
  simp only [hv, one_mul, neg_one_mul] at h₁
  exact h₁

variable {c : Cfg S d} {T}

lemma plx_adS2 (hc : Reg c) {N : ℕ} {f g : (Fin N → ℝ) → ℝ} (hf : Plx f) (hg : Plx g) :
    Plx fun ξ => AdamMlp.adS c.adam ![f ξ, g ξ] := by
  obtain ⟨L, hL⟩ := adS_pl hc 2
  exact LocPL.comp_pl hL (F := fun i _ ξ => ![f ξ, g ξ] i) fun i => by fin_cases i <;> simpa

lemma continuous_adS2 (hc : Reg c) : Continuous fun v : Fin 2 → ℝ => AdamMlp.adS c.adam v := by
  obtain ⟨L, hL⟩ := adS_pl hc 2
  exact hL.continuous

/-- **Projecting w onto v**: E[f(k·ξ) w·ξ] = λ E[f(k·ξ) v·ξ] when w − λ v ⊥ every k_i. -/
lemma integral_proj {t : ℕ} (k : Fin t → Fin d → ℝ) (f : (Fin t → ℝ) → ℝ) (hf : Measurable f)
    (hF : Plx fun ξ => f fun i => eTok S T (k i) ξ) {v w : Fin d → ℝ} (l : ℝ)
    (h : ∀ i, ∑ b, k i b * (w b - l * v b) = 0) :
    ∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T w ξ ∂(stdPi (K S d T))
      = l * ∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T v ξ ∂(stdPi (K S d T)) := by
  have hw : ∀ ξ, eTok S T w ξ = l * eTok S T v ξ + eTok S T (fun b => w b - l * v b) ξ := fun ξ => by
    simp only [eTok, sub_mul, sum_sub_distrib, mul_sum, mul_assoc]
    ring
  have h0 := Blocks.integral_mul_perp _ (emb_inj (S := S) T) k _ h f hf
  simp only [hw, mul_add]
  rw [integral_add (by simpa only [mul_left_comm] using (integrable_mul_plx hF (plx_eTok S T v)).const_mul l)
    (integrable_mul_plx hF (plx_eTok S T _)), ← integral_const_mul]
  change _ + ∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T (fun b => w b - l * v b) ξ ∂(stdPi (K S d T)) = _
  rw [show (∫ ξ, f (fun i => eTok S T (k i) ξ) * eTok S T (fun b => w b - l * v b) ξ ∂(stdPi (K S d T))) = 0
    from h0, add_zero]
  exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)

lemma plx_neg {N : ℕ} {f : (Fin N → ℝ) → ℝ} (hf : Plx f) : Plx fun e => -f e := by
  simpa only [neg_one_mul] using (plx_const (-1)).mul hf

lemma continuous_vec2 {N : ℕ} {f g : (Fin N → ℝ) → ℝ} (hf : Continuous f) (hg : Continuous g) :
    Continuous fun v => ![f v, g v] :=
  continuous_pi fun i => by fin_cases i <;> simpa

/-- **Adam's second update reads a second direction**: for 0 < β₁ < 1, k_1 ≠ 0 and ⟨w, k_0⟩ ≠ 0 or ⟨w, k_1⟩ ≠ 0,
    y_1 ↦ E[adS(y_0 k_0·ξ, y_1 k_1·ξ) w·ξ] takes two values for some y_0. -/
theorem newDir (hc : Reg c) (hb0 : 0 < c.adam.β₁) (hb1 : c.adam.β₁ < 1) {k0 k1 w : Fin d → ℝ} (hk1 : k1 ≠ 0)
    (hw : ∑ b, w b * k0 b ≠ 0 ∨ ∑ b, w b * k1 b ≠ 0) :
    ∃ y0 y1 y1', ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S T k0 ξ, y1 * eTok S T k1 ξ] * eTok S T w ξ
        ∂(stdPi (K S d T))
      ≠ ∫ ξ, AdamMlp.adS c.adam ![y0 * eTok S T k0 ξ, y1' * eTok S T k1 ξ] * eTok S T w ξ ∂(stdPi (K S d T)) := by
  set c0 := eTok S T k0
  set c1 := eTok S T k1
  set G : ℝ → ℝ → (Fin (K S d T) → ℝ) → ℝ := fun y0 y1 ξ => AdamMlp.adS c.adam ![y0 * c0 ξ, y1 * c1 ξ]
  have hA := continuous_adS2 hc
  have hG : ∀ y0 y1, Plx (G y0 y1) := fun y0 y1 =>
    plx_adS2 hc ((plx_const y0).mul (plx_eTok S T k0)) ((plx_const y1).mul (plx_eTok S T k1))
  have hI : ∀ y0 y1 v, Integrable (fun ξ => G y0 y1 ξ * eTok S T v ξ) (stdPi (K S d T)) := fun _ _ v =>
    integrable_mul_plx (hG _ _) (plx_eTok S T v)
  have hsub : ∀ y0 y1 y1' v, ∫ ξ, G y0 y1 ξ * eTok S T v ξ ∂(stdPi (K S d T))
      - ∫ ξ, G y0 y1' ξ * eTok S T v ξ ∂(stdPi (K S d T))
      = ∫ ξ, (G y0 y1 ξ - G y0 y1' ξ) * eTok S T v ξ ∂(stdPi (K S d T)) := fun y0 y1 y1' v => by
    rw [← integral_sub (hI _ _ _) (hI _ _ _)]
    exact integral_congr_ae (Filter.Eventually.of_forall fun ξ => by ring)
  have hpt : ∀ v v' : Fin d → ℝ, eTok S T v (embPt S T v') = ∑ b, v b * v' b := embPt_tok
  have hkk := sum_mul_self_ne hk1
  by_cases h1 : ∑ b, w b * k1 b = 0
  swap
  · -- ⟨w, k_1⟩ ≠ 0: at y_0 = 0 only c_1 is read; flip y_1
    refine ⟨0, 1, -1, fun h => ?_⟩
    set lam := (∑ b, w b * k1 b) / ∑ b, k1 b * k1 b
    have hproj : ∀ y1, ∫ ξ, G 0 y1 ξ * eTok S T w ξ ∂(stdPi (K S d T))
        = lam * ∫ ξ, G 0 y1 ξ * c1 ξ ∂(stdPi (K S d T)) := fun y1 => by
      have := integral_proj (S := S) (T := T) (k := ![k1]) (f := fun v => AdamMlp.adS c.adam ![0, y1 * v 0])
        (hA.comp (continuous_vec2 continuous_const (continuous_const.mul (continuous_apply 0)))).measurable
        (by simpa using plx_adS2 hc (plx_const 0) ((plx_const y1).mul (plx_eTok S T k1))) lam
        (v := k1) (w := w) fun i => by
          fin_cases i
          simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero, mul_sub, sum_sub_distrib,
            mul_left_comm _ lam, ← mul_sum]
          rw [show lam * ∑ b, k1 b * k1 b = ∑ b, w b * k1 b from div_mul_cancel₀ _ hkk, sub_eq_zero]
          exact sum_congr rfl fun _ _ => mul_comm _ _
      simpa [G] using this
    have hpos : 0 < ∫ ξ, (G 0 1 ξ - G 0 (-1) ξ) * c1 ξ ∂(stdPi (K S d T)) := by
      have hflip : ∀ ξ, (G 0 1 ξ - G 0 (-1) ξ) * c1 ξ
          = c1 ξ * (AdamMlp.adS c.adam ![0, c1 ξ] - AdamMlp.adS c.adam ![0, -c1 ξ]) := fun ξ => by
        simp only [G, zero_mul, one_mul, neg_one_mul]
        ring
      refine integral_plx_pos (((hG 0 1).sub (hG 0 (-1))).mul (plx_eTok S T k1)) (fun ξ => ?_)
        (ξ₀ := embPt S T k1) ?_
      · rw [hflip]
        by_cases h0 : c1 ξ = 0
        · rw [h0, zero_mul]
        · exact (adS_flip_two hc.εpos hb0.le 0 h0 hb1).le
      · rw [hflip]
        exact (adS_flip_two hc.εpos hb0.le 0 (show eTok S T k1 (embPt S T k1) ≠ 0 from (hpt k1 k1).symm ▸ hkk) hb1).ne'
    have hlam : lam ≠ 0 := div_ne_zero h1 hkk
    have := sub_eq_zero.2 h
    rw [hproj, hproj, ← mul_sub, hsub] at this
    exact (mul_ne_zero hlam hpos.ne') this
  -- w ⊥ k_1: project w onto u = k_0 − ρ k_1, so c_0 = ρ c_1 + ℓ with ℓ = u·ξ ⊥ c_1
  have h0 : ∑ b, w b * k0 b ≠ 0 := hw.resolve_right (not_not.2 h1)
  set ρ := (∑ b, k0 b * k1 b) / ∑ b, k1 b * k1 b
  set u : Fin d → ℝ := fun b => k0 b + -ρ * k1 b
  have hu1 : ∑ b, k1 b * u b = 0 := by
    have e : ∑ b, k1 b * u b = ∑ b, k0 b * k1 b - ρ * ∑ b, k1 b * k1 b := by
      simp only [u, mul_sum, ← sum_sub_distrib]
      exact sum_congr rfl fun _ _ => by ring
    rw [e, show ρ * ∑ b, k1 b * k1 b = ∑ b, k0 b * k1 b from div_mul_cancel₀ _ hkk, sub_self]
  have hwu : ∑ b, w b * u b = ∑ b, w b * k0 b := by
    have e : ∑ b, w b * u b = ∑ b, w b * k0 b + -ρ * ∑ b, w b * k1 b := by
      simp only [u, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun _ _ => by ring
    rw [e, h1, mul_zero, add_zero]
  have huu : ∑ b, u b * u b ≠ 0 := fun h => h0 (by
    have hz := (sum_mul_self_eq_zero_iff _ _).1 h
    rw [← hwu]
    exact sum_eq_zero fun b _ => by rw [hz b (mem_univ b), mul_zero])
  set μ := (∑ b, w b * u b) / ∑ b, u b * u b
  have hμ : μ ≠ 0 := div_ne_zero (hwu ▸ h0) huu
  set l := eTok S T u
  have hc0 : ∀ ξ, c0 ξ = ρ * c1 ξ + l ξ := fun ξ => by
    simp only [c0, c1, l, u, eTok_add_smul]
    ring
  have hproj : ∀ y0 y1, ∫ ξ, G y0 y1 ξ * eTok S T w ξ ∂(stdPi (K S d T))
      = μ * ∫ ξ, G y0 y1 ξ * l ξ ∂(stdPi (K S d T)) := fun y0 y1 => by
    have := integral_proj (S := S) (T := T) (k := ![k0, k1]) (f := fun v => AdamMlp.adS c.adam ![y0 * v 0, y1 * v 1])
      (hA.comp (continuous_vec2 (continuous_const.mul (continuous_apply 0))
        (continuous_const.mul (continuous_apply 1)))).measurable (by simpa using hG y0 y1) μ (v := u) (w := w)
      fun i => by
        have hk0u : ∑ b, k0 b * u b = ∑ b, u b * u b := by
          have : ∀ b, k0 b = u b + ρ * k1 b := fun b => by simp only [u]; ring
          simp only [this, add_mul, sum_add_distrib, mul_assoc, ← mul_sum, hu1, mul_zero, add_zero]
        fin_cases i
        · show ∑ b, k0 b * (w b - μ * u b) = 0
          have e : ∑ b, k0 b * (w b - μ * u b) = ∑ b, w b * k0 b - μ * ∑ b, k0 b * u b := by
            simp only [mul_sum, ← sum_sub_distrib]
            exact sum_congr rfl fun _ _ => by ring
          rw [e, hk0u, show μ * ∑ b, u b * u b = ∑ b, w b * u b from div_mul_cancel₀ _ huu, hwu, sub_self]
        · show ∑ b, k1 b * (w b - μ * u b) = 0
          have e : ∑ b, k1 b * (w b - μ * u b) = ∑ b, w b * k1 b - μ * ∑ b, k1 b * u b := by
            simp only [mul_sum, ← sum_sub_distrib]
            exact sum_congr rfl fun _ _ => by ring
          rw [e, h1, hu1, mul_zero, sub_zero]
    simpa [G] using this
  -- a point where ℓ and c_1 are both nonzero
  have hξ₀ : l (embPt S T (fun b => u b + k1 b)) ≠ 0 ∧ c1 (embPt S T (fun b => u b + k1 b)) ≠ 0 := by
    simp only [l, c1, hpt, mul_add, sum_add_distrib]
    rw [hu1, show ∑ b, u b * k1 b = 0 from by rw [← hu1]; exact sum_congr rfl fun _ _ => mul_comm _ _]
    simpa using ⟨huu, hkk⟩
  by_cases hρ : ρ = 0
  · -- ρ = 0, y_0 = 1: c_0 = ℓ, and the second entry lowers the update along c_0
    have hcl : ∀ ξ, c0 ξ = l ξ := fun ξ => by rw [hc0, hρ, zero_mul, zero_add]
    have hE : ∀ ξ, -((G 1 1 ξ - G 1 0 ξ) * l ξ + (G 1 (-1) ξ - G 1 0 ξ) * l ξ)
        = -(l ξ * (AdamMlp.adS c.adam ![l ξ, c1 ξ] + AdamMlp.adS c.adam ![l ξ, -c1 ξ]
          - 2 * AdamMlp.adS c.adam ![l ξ, 0])) := fun ξ => by
      simp only [G, hcl, one_mul, neg_one_mul, zero_mul]
      ring
    have hF := plx_neg ((((hG 1 1).sub (hG 1 0)).mul (plx_eTok S T u)).add (((hG 1 (-1)).sub (hG 1 0)).mul
      (plx_eTok S T u)))
    have hpos := integral_plx_pos hF (fun ξ => by
      rw [hE, neg_nonneg]
      by_cases hl : l ξ = 0
      · rw [hl, zero_mul]
      by_cases hy : c1 ξ = 0
      · have e : AdamMlp.adS c.adam ![l ξ, 0] + AdamMlp.adS c.adam ![l ξ, -0] - 2 * AdamMlp.adS c.adam ![l ξ, 0]
            = 0 := by
          rw [neg_zero]
          ring
        rw [hy, e, mul_zero]
      exact (adS_even_neg hc.β₂pos hc.β₂lt hc.εpos hb1 hb0 hl hy).le) (ξ₀ := embPt S T (fun b => u b + k1 b))
      (by
        rw [hE, neg_ne_zero]
        exact (adS_even_neg hc.β₂pos hc.β₂lt hc.εpos hb1 hb0 hξ₀.1 hξ₀.2).ne)
    by_contra hall
    simp only [not_exists, ne_eq, not_not] at hall
    rw [integral_neg, integral_add (integrable_mul_plx ((hG 1 1).sub (hG 1 0)) (plx_eTok S T u))
      (integrable_mul_plx ((hG 1 (-1)).sub (hG 1 0)) (plx_eTok S T u)), ← hsub, ← hsub] at hpos
    have e1 := hall 1 1 0
    have e2 := hall 1 (-1) 0
    rw [hproj, hproj] at e1 e2
    rw [mul_left_cancel₀ hμ e1, mul_left_cancel₀ hμ e2, sub_self, add_zero, neg_zero] at hpos
    exact lt_irrefl _ hpos
  · -- ρ ≠ 0, y_0 = 1: flip y_1; the reflection ℓ ↦ −ℓ pairs the integrand into the sign of −ρ
    refine ⟨1, 1, -1, fun h => ?_⟩
    set f : (Fin 2 → ℝ) → ℝ := fun v => v 1 * (AdamMlp.adS c.adam ![ρ * v 0 + v 1, v 0]
      - AdamMlp.adS c.adam ![ρ * v 0 + v 1, -v 0])
    have hf : Continuous f := (continuous_apply 1).mul ((hA.comp (continuous_vec2
      ((continuous_const.mul (continuous_apply 0)).add (continuous_apply 1)) (continuous_apply 0))).sub
      (hA.comp (continuous_vec2 ((continuous_const.mul (continuous_apply 0)).add (continuous_apply 1))
        (continuous_apply 0).neg)))
    have hH : ∀ ξ, (G 1 1 ξ - G 1 (-1) ξ) * l ξ = f ![c1 ξ, l ξ] := fun ξ => by
      simp only [G, f, hc0, one_mul, neg_one_mul, Matrix.cons_val_zero, Matrix.cons_val_one]
      ring
    have hfl := integral_flip (S := S) T hu1 f hf.measurable
    have hP : ∀ s : ℝ, Plx fun ξ => f ![c1 ξ, s * l ξ] := fun s => by
      have hl := (plx_const s).mul (plx_eTok S T u)
      have hk := plx_eTok S T k1
      exact hl.mul ((plx_adS2 hc (((plx_const ρ).mul hk).add hl) hk).sub
        (plx_adS2 hc (((plx_const ρ).mul hk).add hl) (plx_neg hk)))
    have hz : ∫ ξ, f ![c1 ξ, l ξ] ∂(stdPi (K S d T)) = 0 := by
      rw [← integral_congr_ae (Filter.Eventually.of_forall hH), ← hsub]
      rw [hproj, hproj] at h
      rw [mul_left_cancel₀ hμ h, sub_self]
    have hpos := integral_plx_pos ((plx_const (-ρ)).mul ((hP 1).add (hP (-1)))) (fun ξ => by
      simp only [one_mul, f, Matrix.cons_val_zero, Matrix.cons_val_one, neg_mul]
      by_cases h0 : ρ * l ξ * c1 ξ = 0
      · rcases mul_eq_zero.1 h0 with h0 | h0
        · rw [(mul_eq_zero.1 h0).resolve_left hρ]
          simp
        · simp [h0]
      · linarith [adS_odd_neg hc.β₂pos hc.β₂lt hc.εpos hb1 hb0.le h0]) (ξ₀ := embPt S T (fun b => u b + k1 b))
      (by
        simp only [one_mul, f, Matrix.cons_val_zero, Matrix.cons_val_one, neg_mul]
        have := adS_odd_neg hc.β₂pos hc.β₂lt hc.εpos hb1 hb0.le
          (mul_ne_zero (mul_ne_zero hρ hξ₀.1) hξ₀.2)
        linarith)
    have hI1 : ∀ s : ℝ, Integrable (fun ξ => f ![c1 ξ, s * l ξ]) (stdPi (K S d T)) := fun s => by
      simpa only [mul_one] using integrable_mul_plx (hP s) (plx_const 1)
    rw [integral_const_mul, integral_add (hI1 1) (hI1 (-1))] at hpos
    simp only [one_mul, neg_one_mul] at hpos
    rw [hz, ← hfl, hz, add_zero, mul_zero] at hpos
    exact lt_irrefl _ hpos

end TensorEngine.Programs.AttentionAdam.Prog
