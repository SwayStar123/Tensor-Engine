/- The R1h rate of the plain MLP at init for positively homogeneous φ (relu, leaky relu, id): G(v) = v G(1) and
   Var φ(Z)² = v² κ exactly, so the mean-square recursion of `Rates/MLP.lean` has the exact gain σ² G(1) and the
   exact conditional variance (constants `homSq`, `homConst`, `homMs` of `HomDefs.lean`). Only homogeneity of φ
   is assumed: it forces φ = a relu(y) − b relu(−y), hence Lipschitz (`hom_lip`). -/
import TensorEngine.Proofs.Rates.MLP
import TensorEngine.Proofs.Rates.HomDefs

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.Rates

open Limits

/-- E (a r² + b (r − p)²) ≤ a S + b B from E r² ≤ S and E (r − p)² ≤ B (lower integrals, r measurable). -/
lemma lintegral_two_le {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    {r : Ω → ℝ} (hr : Measurable r) {p a b S B : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (h1 : ∫⁻ ω, ENNReal.ofReal (r ω ^ 2) ∂μ ≤ ENNReal.ofReal S)
    (h2 : ∫⁻ ω, ENNReal.ofReal ((r ω - p) ^ 2) ∂μ ≤ ENNReal.ofReal B) (hS : 0 ≤ S) (hB : 0 ≤ B) :
    ∫⁻ ω, ENNReal.ofReal (a * r ω ^ 2 + b * (r ω - p) ^ 2) ∂μ ≤ ENNReal.ofReal (a * S + b * B) := by
  calc ∫⁻ ω, ENNReal.ofReal (a * r ω ^ 2 + b * (r ω - p) ^ 2) ∂μ
      = ∫⁻ ω, (ENNReal.ofReal a * ENNReal.ofReal (r ω ^ 2)
          + ENNReal.ofReal b * ENNReal.ofReal ((r ω - p) ^ 2)) ∂μ := by
        refine lintegral_congr fun ω => ?_
        rw [← ENNReal.ofReal_mul ha, ← ENNReal.ofReal_mul hb, ← ENNReal.ofReal_add (by positivity) (by positivity)]
    _ = ENNReal.ofReal a * ∫⁻ ω, ENNReal.ofReal (r ω ^ 2) ∂μ
          + ENNReal.ofReal b * ∫⁻ ω, ENNReal.ofReal ((r ω - p) ^ 2) ∂μ := by
        rw [lintegral_add_left (f := fun ω => ENNReal.ofReal a * ENNReal.ofReal (r ω ^ 2))
          ((ENNReal.measurable_ofReal.comp (hr.pow_const 2)).const_mul _),
          lintegral_const_mul' _ _ ENNReal.ofReal_ne_top, lintegral_const_mul' _ _ ENNReal.ofReal_ne_top]
    _ ≤ ENNReal.ofReal a * ENNReal.ofReal S + ENNReal.ofReal b * ENNReal.ofReal B := by gcongr
    _ = ENNReal.ofReal (a * S + b * B) := by
        rw [← ENNReal.ofReal_mul ha, ← ENNReal.ofReal_mul hb, ← ENNReal.ofReal_add (by positivity) (by positivity)]

/-! ### Exact Gaussian moments of a positively homogeneous φ -/

section Hom

variable {φ : ℝ → ℝ}

/-- Homogeneity gives φ = φ(1) relu(y) − (−φ(−1)) relu(−y), hence a Lipschitz function. -/
lemma hom_lip (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) :
    ∀ y y', |φ y - φ y'| ≤ (|φ 1| + |φ (-1)|) * |y - y'| := by
  have hpos : ∀ y, 0 ≤ y → φ y = y * φ 1 := fun y hy => by simpa using hh y 1 hy
  have hneg : ∀ y, y ≤ 0 → φ y = -y * φ (-1) := fun y hy => by simpa using hh (-y) (-1) (by linarith)
  have h1 := abs_nonneg (φ 1)
  have h2 := abs_nonneg (φ (-1))
  intro y y'
  rcases le_total 0 y with hy | hy <;> rcases le_total 0 y' with hy' | hy'
  · rw [hpos y hy, hpos y' hy', ← sub_mul, abs_mul]
    nlinarith [mul_nonneg h2 (abs_nonneg (y - y'))]
  · rw [hpos y hy, hneg y' hy', abs_of_nonneg (by linarith : 0 ≤ y - y')]
    calc |y * φ 1 - -y' * φ (-1)| ≤ |y * φ 1| + |-y' * φ (-1)| := abs_sub _ _
      _ = y * |φ 1| + -y' * |φ (-1)| := by
        rw [abs_mul, abs_mul, abs_of_nonneg hy, abs_of_nonneg (by linarith : 0 ≤ -y')]
      _ ≤ _ := by nlinarith
  · rw [hneg y hy, hpos y' hy', abs_sub_comm y y', abs_of_nonneg (by linarith : 0 ≤ y' - y), abs_sub_comm]
    calc |y' * φ 1 - -y * φ (-1)| ≤ |y' * φ 1| + |-y * φ (-1)| := abs_sub _ _
      _ = y' * |φ 1| + -y * |φ (-1)| := by
        rw [abs_mul, abs_mul, abs_of_nonneg hy', abs_of_nonneg (by linarith : 0 ≤ -y)]
      _ ≤ _ := by nlinarith
  · rw [hneg y hy, hneg y' hy', ← sub_mul, abs_mul]
    have : |-y - -y'| = |y - y'| := by rw [← abs_neg]; ring_nf
    rw [this]
    nlinarith [mul_nonneg h1 (abs_nonneg (y - y'))]

/-- E f(Z), Z ~ N(0, v), of a measurable f with f (s z) = s^k f z (s ≥ 0): (√v)^k E f(Z), Z ~ N(0, 1). -/
lemma gaussAvg_homog (f : ℝ → ℝ) (hm : Measurable f) (k : ℕ)
    (hf : ∀ s : ℝ, 0 ≤ s → ∀ z, f (s * z) = s ^ k * f z) (v : NNReal) :
    gaussAvg f v = (NNReal.sqrt v : ℝ) ^ k * gaussAvg f 1 := by
  have h1 : gaussAvg f 1 = ∫ z, f z ∂(gaussianReal 0 1) := rfl
  rw [gaussAvg_eq_std f hm v, h1, ← integral_const_mul]
  exact integral_congr_ae (Filter.Eventually.of_forall fun z => hf _ (NNReal.coe_nonneg _) z)

/-- E φ(Z)² = v G(1), Z ~ N(0, v). -/
lemma gaussAvg_hom_sq (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    gaussAvg (fun z => φ z ^ 2) v = v * homG φ := by
  rw [gaussAvg_homog (fun z => φ z ^ 2) ((lip_continuous (hom_lip hh)).measurable.pow_const 2) 2
    (fun s hs z => by simp only [hh s z hs]; ring) v, ← NNReal.coe_pow, NNReal.sq_sqrt]
  rfl

/-- E φ(Z)⁴ = v² (κ + G(1)²), Z ~ N(0, v). -/
lemma gaussAvg_hom_fourth (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    gaussAvg (fun z => φ z ^ 4) v = (v : ℝ) ^ 2 * (homKappa φ + homG φ ^ 2) := by
  rw [gaussAvg_homog (fun z => φ z ^ 4) ((lip_continuous (hom_lip hh)).measurable.pow_const 4) 4
    (fun s hs z => by simp only [hh s z hs]; ring) v, show (4 : ℕ) = 2 * 2 from rfl, pow_mul,
    ← NNReal.coe_pow, NNReal.sq_sqrt]
  simp only [homKappa]
  ring

/-- Var φ(Z)² = v² κ, Z ~ N(0, v). -/
lemma variance_hom (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (v : NNReal) :
    Var[fun y => φ y ^ 2; gaussianReal 0 v] = (v : ℝ) ^ 2 * homKappa φ := by
  have hφ := hom_lip hh
  have hc := lip_continuous hφ
  rw [variance_eq_sub (memLp_two_of_growth (hc.measurable.pow_const 2) (growth_sq (lip_growth' hφ)) v)]
  have h4 : ∫ x, ((fun y => φ y ^ 2) ^ 2) x ∂(gaussianReal 0 v) = gaussAvg (fun z => φ z ^ 4) v := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun y => ?_)
    simp only [Pi.pow_apply]
    ring
  rw [h4, gaussAvg_hom_fourth hh]
  have h2 : ∫ x, (fun y => φ y ^ 2) x ∂(gaussianReal 0 v) = v * homG φ := gaussAvg_hom_sq hh v
  rw [h2]
  ring

lemma homKappa_nonneg (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) : 0 ≤ homKappa φ := by
  have h := variance_hom hh 1
  rw [NNReal.coe_one, one_pow, one_mul] at h
  rw [← h]
  exact variance_nonneg _ _

/-- S_l(n) only grows when n shrinks (κ ≥ 0). -/
lemma homSq_antitone (σ q0 : ℝ) (hκ : 0 ≤ homKappa φ) {n m : ℕ} (hn : 0 < n) (h : n ≤ m) (l : ℕ) :
    homSq σ φ q0 m l ≤ homSq σ φ q0 n l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    have hκm : homKappa φ / (m : ℝ) ≤ homKappa φ / n :=
      div_le_div_of_nonneg_left hκ (by exact_mod_cast hn) (by exact_mod_cast h)
    have hnn := homSq_nonneg σ φ q0 m hκ l
    simp only [homSq]
    calc σ ^ 4 * (homG φ ^ 2 + homKappa φ / m) * homSq σ φ q0 m l
        ≤ σ ^ 4 * (homG φ ^ 2 + homKappa φ / n) * homSq σ φ q0 m l := by gcongr
      _ ≤ _ := by gcongr

/-- C_l(n) only grows when n shrinks. -/
lemma homConst_antitone (σ q0 : ℝ) (hκ : 0 ≤ homKappa φ) {n m : ℕ} (hn : 0 < n) (h : n ≤ m) (l : ℕ) :
    homConst σ φ q0 m l ≤ homConst σ φ q0 n l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    have hS := homSq_antitone σ q0 hκ hn h l
    have hCm := homConst_nonneg σ φ q0 m hκ l
    have hSm := homSq_nonneg σ φ q0 m hκ l
    simp only [homConst]
    gcongr

/-- **The homogeneous constant is antitone in the width:** `homMs`_l(m) ≤ `homMs`_l(n) for m ≥ n ≥ 1. -/
lemma homMs_antitone (σ q0 : ℝ) (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) {n m : ℕ} (hn : 0 < n)
    (h : n ≤ m) (l : ℕ) : homMs σ φ q0 m l ≤ homMs σ φ q0 n l := by
  have hκ := homKappa_nonneg hh
  simp only [homMs]
  gcongr
  · exact homSq_antitone σ q0 hκ hn h l
  · exact homConst_antitone σ q0 hκ hn h l

lemma postKernel_nonneg (σ : ℝ) (φ : ℝ → ℝ) {q0 : ℝ} (hq0 : 0 ≤ q0) : ∀ l, 0 ≤ postKernel σ φ q0 l
  | 0 => hq0
  | _ + 1 => integral_nonneg fun _ => sq_nonneg _

/-- P_(l+1) = σ² G(1) P_l. -/
lemma postKernel_succ_hom (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (σ q0 : ℝ) {P : ℝ} (l : ℕ)
    (hP : 0 ≤ P) (hPl : P = postKernel σ φ q0 l) : postKernel σ φ q0 (l + 1) = σ ^ 2 * homG φ * P := by
  subst hPl
  rw [postKernel_succ, gaussAvg_hom_sq hh, Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hP)]
  ring

/-! ### One layer -/

/-- The mean square of a layer's input is measurable. -/
lemma measurable_ms_post (d0 n : ℕ) (σ : ℝ) (hc : Measurable φ) (x : Fin d0 → ℝ) (l : ℕ) :
    Measurable fun ω => Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) := by
  simp only [Ops.meanSquare_eq]
  exact (Finset.measurable_sum _ fun i _ =>
    ((measurable_pi_apply i).comp (measurable_post d0 n σ hc x l)).pow_const 2).div_const _

/-- **One layer, exact conditional moments.** With r = ms(a^l): E (ms(a^(l+1)) − σ² G(1) p)² is at most
    E (κ σ⁴ r² / n + G(1)² σ⁴ (r − p)²) (the conditional variance κ V²/n and the gain G(1) V, V = σ² r). -/
lemma post_step (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    {n : ℕ} (hn : 0 < n) (l : ℕ) (p : ℝ) :
    ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) ω)
        - σ ^ 2 * homG φ * p) ^ 2) ∂(law d0 n (l + 1))
      ≤ ∫⁻ ω, ENNReal.ofReal (homKappa φ * σ ^ 4 / n * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) ^ 2
          + homG φ ^ 2 * σ ^ 4 * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) - p) ^ 2) ∂(law d0 n l) := by
  have hφ := hom_lip hh
  have hc := lip_continuous hφ
  have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => φ y ^ 2)
    (hc.measurable.pow_const 2) (fun v => memLp_two_of_growth (hc.measurable.pow_const 2)
      (growth_sq (lip_growth' hφ)) v) (σ ^ 2 * homG φ * p)
  have hlhs : ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) ω)
        - σ ^ 2 * homG φ * p) ^ 2) ∂(law d0 n (l + 1))
      = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n - σ ^ 2 * homG φ * p) ^ 2)
        ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
    have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) z)
        = (∑ i, (fun y => φ y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n := by
      intro z
      rw [Ops.meanSquare_eq]
      rfl
    simp_rw [hfun]
    rfl
  rw [hlhs]
  refine hstep.trans (lintegral_mono fun ω => le_of_eq ?_)
  congr 1
  set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
  have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
  have hV : ((σ ^ 2 * r).toNNReal : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
  rw [variance_hom hh, gaussAvg_hom_sq hh, hV]
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp

/-! ### The rate -/

/-- **Second moment of each layer's input, homogeneous φ:** E ms(a^l)² ≤ `homSq`_l. -/
theorem post_sq_hom (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    {n : ℕ} (hn : 0 < n) :
    ∀ l, ∫⁻ ω, ENNReal.ofReal (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) ^ 2) ∂(law d0 n l)
      ≤ ENNReal.ofReal (homSq σ φ (Ops.meanSquare d0 x) n l)
  | 0 => by
      simp only [post, fanIn, homSq, lintegral_const, measure_univ, mul_one, le_refl]
  | l + 1 => by
      have ih := post_sq_hom d0 x σ hh hn l
      have hκ := homKappa_nonneg hh
      have hS := homSq_nonneg σ φ (Ops.meanSquare d0 x) n hκ
      have hc := (lip_continuous (hom_lip hh)).measurable
      have h0 := post_step d0 x σ hh hn l 0
      simp only [mul_zero, sub_zero] at h0
      refine h0.trans ?_
      have := lintegral_two_le (law d0 n l) (measurable_ms_post d0 n σ hc x l) (p := 0)
        (a := homKappa φ * σ ^ 4 / n) (b := homG φ ^ 2 * σ ^ 4) (S := homSq σ φ (Ops.meanSquare d0 x) n l)
        (B := homSq σ φ (Ops.meanSquare d0 x) n l) (by positivity) (by positivity) ih
        (by simpa only [sub_zero] using ih) (hS l) (hS l)
      simp only [sub_zero] at this
      refine this.trans_eq ?_
      congr 1
      simp only [homSq]
      ring

/-- **The mean square of each layer's input, homogeneous φ.** E (ms(a^l) − P_l)² ≤ `homConst`_l / n. -/
theorem post_mse_hom (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    {n : ℕ} (hn : 0 < n) :
    ∀ l, ∫⁻ ω, ENNReal.ofReal ((Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
        - postKernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n l)
      ≤ ENNReal.ofReal (homConst σ φ (Ops.meanSquare d0 x) n l / n)
  | 0 => by
      have h0 : ∀ ω : Space d0 n 0, (Ops.meanSquare (fanIn d0 n 0) (post d0 n σ φ x 0 ω)
          - postKernel σ φ (Ops.meanSquare d0 x) 0) ^ 2 = 0 := fun ω => by
        simp only [post, postKernel, fanIn, sub_self]
        ring
      simp only [h0, ENNReal.ofReal_zero, lintegral_zero]
      exact zero_le
  | l + 1 => by
      have ih := post_mse_hom d0 x σ hh hn l
      have hκ := homKappa_nonneg hh
      have hq00 : 0 ≤ Ops.meanSquare d0 x := Ops.meanSquare_nonneg d0 x
      have hP0 := postKernel_nonneg σ φ hq00 l
      have hS := homSq_nonneg σ φ (Ops.meanSquare d0 x) n hκ
      have hC0 := homConst_nonneg σ φ (Ops.meanSquare d0 x) n hκ
      have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
      have h0 := post_step d0 x σ hh hn l (postKernel σ φ (Ops.meanSquare d0 x) l)
      rw [← postKernel_succ_hom hh σ (Ops.meanSquare d0 x) l hP0 rfl] at h0
      refine h0.trans ((lintegral_two_le (law d0 n l)
        (measurable_ms_post d0 n σ (lip_continuous (hom_lip hh)).measurable x l)
        (a := homKappa φ * σ ^ 4 / n) (b := homG φ ^ 2 * σ ^ 4) (by positivity) (by positivity)
        (post_sq_hom d0 x σ hh hn l) ih (hS l) (div_nonneg (hC0 l) hnpos.le)).trans_eq ?_)
      congr 1
      simp only [homConst]
      field_simp

end Hom

/-- **Mean square of the pre-activations, positively homogeneous φ** (relu, leaky relu, id):
    E (ms(h^(l+1)) − q_l)² ≤ `homMs`_l / n. -/
theorem mlp_init_rate_homogeneous (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ)
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y) (l n : ℕ) (hn : 0 < n) :
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z)
        - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n (l + 1))
      ≤ ENNReal.ofReal (homMs σ φ (Ops.meanSquare d0 x) n l / n) := by
  have hκ := homKappa_nonneg hh
  have hq00 : 0 ≤ Ops.meanSquare d0 x := Ops.meanSquare_nonneg d0 x
  have hP0 := postKernel_nonneg σ φ hq00 l
  have hS := homSq_nonneg σ φ (Ops.meanSquare d0 x) n hκ
  have hC0 := homConst_nonneg σ φ (Ops.meanSquare d0 x) n hκ
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hqP := kernel_eq_postKernel σ φ (Ops.meanSquare d0 x) l
  have hstep := layer_mse (law d0 n l) hn (post d0 n σ φ x l) σ (ψ := fun y => y ^ 2) (by fun_prop)
    (fun v => memLp_two_of_growth (f := fun y : ℝ => y ^ 2) (by fun_prop) (C := 1) (p := 2)
      (fun y => by rw [abs_pow, one_mul]; linarith [sq_nonneg |y|]) v) (kernel σ φ (Ops.meanSquare d0 x) l)
  have hlhs : ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x l z)
        - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2) ∂(law d0 n (l + 1))
      = ∫⁻ z, ENNReal.ofReal (((∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2)
        ∂((law d0 n l).prod (weightLaw n (fanIn d0 n l))) := by
    have hfun : ∀ z : Space d0 n (l + 1), Ops.meanSquare n (pre d0 n σ φ x l z)
        = (∑ i, (fun y : ℝ => y ^ 2) (Ops.linear (σ / Real.sqrt (fanIn d0 n l)) z.2
          (post d0 n σ φ x l z.1) i)) / n := by
      intro z
      rw [Ops.meanSquare_eq]
      rfl
    simp_rw [hfun]
    rfl
  rw [hlhs]
  refine hstep.trans ?_
  have hbound : ∀ ω, Var[fun y : ℝ => y ^ 2; gaussianReal 0
        (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal] / n
      + (gaussAvg (fun y : ℝ => y ^ 2) (σ ^ 2 * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)).toNNReal
          - kernel σ φ (Ops.meanSquare d0 x) l) ^ 2
      = 2 * σ ^ 4 / n * Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω) ^ 2
        + σ ^ 4 * (Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
          - postKernel σ φ (Ops.meanSquare d0 x) l) ^ 2 := by
    intro ω
    set r := Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
    have hr : 0 ≤ r := Ops.meanSquare_nonneg _ _
    have hV : ((σ ^ 2 * r).toNNReal : ℝ) = σ ^ 2 * r := Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hr)
    rw [variance_sq_gaussianReal, gaussAvg_sq, hV, hqP]
    field_simp
  simp_rw [hbound]
  refine (lintegral_two_le (law d0 n l)
    (measurable_ms_post d0 n σ (lip_continuous (hom_lip hh)).measurable x l)
    (a := 2 * σ ^ 4 / n) (b := σ ^ 4) (by positivity) (by positivity)
    (post_sq_hom d0 x σ hh hn l) (post_mse_hom d0 x σ hh hn l) (hS l)
    (div_nonneg (hC0 l) hnpos.le)).trans_eq ?_
  congr 1
  simp only [homMs]
  field_simp

/-- **First layer, any φ** (`pre … 0` does not depend on φ): E (ms(h¹) − q)² ≤ 2 q² / n for q = `kernel` at layer 0
    = σ² ms(x) (the exact χ² variance; the case l = 0 of `mlp_init_rate_homogeneous` at φ = id). -/
theorem first_layer_rate (d0 : ℕ) (x : Fin d0 → ℝ) (σ : ℝ) (φ : ℝ → ℝ) (n : ℕ) (hn : 0 < n) :
    ∫⁻ z, ENNReal.ofReal ((Ops.meanSquare n (pre d0 n σ φ x 0 z)
        - kernel σ φ (Ops.meanSquare d0 x) 0) ^ 2) ∂(law d0 n 1)
      ≤ ENNReal.ofReal ((2 * kernel σ φ (Ops.meanSquare d0 x) 0 ^ 2) / n) := by
  refine (mlp_init_rate_homogeneous d0 x σ id (fun _ _ _ => rfl) 0 n hn).trans_eq ?_
  simp only [homMs, homSq, homConst, add_zero, kernel]
  congr 1
  ring

end TensorEngine.Rates
