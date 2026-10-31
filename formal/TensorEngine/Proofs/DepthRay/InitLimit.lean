/- The stream mean square at init as a joint width-depth limit (S0b, task 45).

   A residual stream whose block k adds c (B_k/√n) y_k(stream), with y_k reading only the blocks before k and the side
   blocks L, ..., L + k (the side block L + k being Gaussian and independent of everything the stream has seen), obeys
   ms(x_{l+1}) = ms(x_l) + c² F(ms x_l) + D_l with F the exact conditional mean of ms(y). D = A + c² B splits into
   A_k = 2c⟨x_k, B_k y_k/√n⟩_n + c²(ms(B_k y_k/√n) − ms y_k), centred given everything but block k (Gaussian row
   moments of `rowA`), and B_k = ms y_k − F(ms x_k), centred given everything but the side block L + k. Resampling a
   block (`resample_map`) turns both into conditional-expectation statements, N_l = Σ_{k<l} D_k is a martingale with
   E N_L² ≤ L (4c²Y(ms u + c²LY) + 2c⁴Y² + c⁴C_v)/n, Kolmogorov (`kolmogorov_orth`) bounds its maximum, and a discrete
   Gronwall argument on [m, ∞) compares ms(x_l) with the Euler iterates `qseq` of q' = c² F(q) (`qseq_euler`: error
   O(1/L) on the ray c = c₀/√L). The generic statement is `stream_ms_init_limit` (with the event that ms(x_l) leaves
   [m, ∞) as an extra term) and `stream_ms_init_limit_gap` (no event term when e^{c²LΛ}t < ms u − m). The instance
   `two_matrix_init_limit` is the engine's two-matrix block relu ∘ W_a ∘ rmsnorm_ε (`yRaw`): F(M) = M/(2(M + ε)),
   Y = 1, C_v = 5/4 from the Gaussian moments E relu(g)² = σ²/2 and E relu(g)⁴ = 3σ⁴/2, and `two_matrix_joint_ray` is
   the joint-ray limit. It verifies the forward α = ½ stream reading (`Rules.PreNorm.valsHalf`: the stream is Θ(1) at
   every depth) as an order-independent width-depth limit at init. -/
import TensorEngine.Proofs.DepthRay.StreamScale
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian

set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

open scoped ENNReal

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx stdG matsLaw)

/-- The Euler recursion q_{l+1} = q_l + c² F(q_l). -/
def qseq (c : ℝ) (F : ℝ → ℝ) (q0 : ℝ) : ℕ → ℝ
  | 0 => q0
  | l + 1 => qseq c F q0 l + c ^ 2 * F (qseq c F q0 l)

lemma le_qseq {c : ℝ} {F : ℝ → ℝ} (hF0 : ∀ M, 0 ≤ F M) (q0 : ℝ) (l : ℕ) : q0 ≤ qseq c F q0 l := by
  induction l with
  | zero => exact le_rfl
  | succ l ih =>
    have := mul_nonneg (sq_nonneg c) (hF0 (qseq c F q0 l))
    simp only [qseq]
    linarith

section Euler

variable {c0 Y Λ m : ℝ} {F : ℝ → ℝ} {q : ℝ → ℝ}

lemma lip_sub (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) {a b : ℝ} (ha : m ≤ a)
    (hb : m ≤ b) : |F a - F b| ≤ Λ * |a - b| := by
  have := hFL.dist_le_mul a ha b hb
  simpa [Real.dist_eq, Real.coe_toNNReal _ hΛ] using this

lemma q_ge (hF0 : ∀ M, 0 ≤ F M) (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t) :
    ∀ t ∈ Set.Icc (0 : ℝ) 1, m ≤ q t := by
  have hqmono : MonotoneOn q (Set.Icc 0 1) := by
    refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc 0 1) ?_ (f' := fun t => c0 ^ 2 * F (q t))
      (fun t ht => ?_) (fun t _ => mul_nonneg (sq_nonneg _) (hF0 _))
    · exact fun t ht => (hq t ht).continuousWithinAt
    · exact (hq t (interior_subset ht)).mono interior_subset
  exact fun t ht => hqm.trans (hqmono ⟨le_rfl, zero_le_one⟩ ht ht.1)

/-- One Euler step on [a, b] ⊆ [0, 1] is exact up to c₀⁴ΛY (b − a)². -/
lemma euler_step (hΛ : 0 ≤ Λ) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t)
    {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) (hb : b ≤ 1) :
    |q b - q a - c0 ^ 2 * (b - a) * F (q a)| ≤ c0 ^ 4 * Λ * Y * (b - a) ^ 2 := by
  have hY : 0 ≤ Y := (hF0 0).trans (hFY 0)
  have hqm' := q_ge hF0 hqm hq
  -- q is c₀²Y-Lipschitz on [0, 1]
  have hlip : ∀ s ∈ Set.Icc (0 : ℝ) 1, ∀ t ∈ Set.Icc (0 : ℝ) 1, |q t - q s| ≤ c0 ^ 2 * Y * |t - s| := by
    intro s hs t ht
    have := (convex_Icc (0 : ℝ) 1).norm_image_sub_le_of_norm_hasDerivWithin_le (f := q)
      (f' := fun t => c0 ^ 2 * F (q t)) (C := c0 ^ 2 * Y) (fun t ht => hq t ht)
      (fun t _ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (mul_nonneg (sq_nonneg _) (hF0 _))]
        exact mul_le_mul_of_nonneg_left (hFY _) (sq_nonneg _)) hs ht
    simpa [Real.norm_eq_abs] using this
  have ha1 : a ∈ Set.Icc (0 : ℝ) 1 := ⟨ha, hab.trans hb⟩
  have hI : Set.Icc a b ⊆ Set.Icc (0 : ℝ) 1 := Set.Icc_subset_Icc ha hb
  set φ : ℝ → ℝ := fun t => q t - c0 ^ 2 * (t - a) * F (q a) with hφ
  have hφd : ∀ t ∈ Set.Icc a b, HasDerivWithinAt φ (c0 ^ 2 * (F (q t) - F (q a))) (Set.Icc a b) t := by
    intro t ht
    have h1 := (hq t (hI ht)).mono hI
    have h2 : HasDerivWithinAt (fun t : ℝ => c0 ^ 2 * (t - a) * F (q a)) (c0 ^ 2 * F (q a)) (Set.Icc a b) t := by
      have := (((hasDerivAt_id t).sub_const a).const_mul (c0 ^ 2)).mul_const (F (q a))
      simpa using this.hasDerivWithinAt
    have := h1.sub h2
    convert this using 1
    ring
  have hbound := (convex_Icc a b).norm_image_sub_le_of_norm_hasDerivWithin_le (f := φ)
    (f' := fun t => c0 ^ 2 * (F (q t) - F (q a))) (C := c0 ^ 4 * Λ * Y * (b - a)) hφd (fun t ht => by
      have h1 := lip_sub hΛ hFL (hqm' t (hI ht)) (hqm' a ha1)
      have h2 := hlip a ha1 t (hI ht)
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (sq_nonneg c0)]
      have hta : |t - a| ≤ b - a := by
        rw [abs_of_nonneg (by linarith [ht.1])]
        linarith [ht.2]
      calc c0 ^ 2 * |F (q t) - F (q a)| ≤ c0 ^ 2 * (Λ * |q t - q a|) := by gcongr
        _ ≤ c0 ^ 2 * (Λ * (c0 ^ 2 * Y * (b - a))) := by
            gcongr
            exact h2.trans (by gcongr)
        _ = _ := by ring) (Set.left_mem_Icc.2 hab) (Set.right_mem_Icc.2 hab)
  simp only [hφ, Real.norm_eq_abs] at hbound
  have e : q b - c0 ^ 2 * (b - a) * F (q a) - (q a - c0 ^ 2 * (a - a) * F (q a)) =
      q b - q a - c0 ^ 2 * (b - a) * F (q a) := by ring
  rw [e, abs_of_nonneg (by linarith : 0 ≤ b - a)] at hbound
  calc _ ≤ _ := hbound
    _ = _ := by ring

/-- The Euler iterates track the ODE solution on the ray c = c₀/√L: error ≤ c₀⁴ΛY e^{c₀²Λ}/L. -/
theorem qseq_euler {L : ℕ} (hL : 0 < L) (hΛ : 0 ≤ Λ) (F : ℝ → ℝ) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) {q : ℝ → ℝ} (hqm : m ≤ q 0)
    (hq : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c0 ^ 2 * F (q t)) (Set.Icc 0 1) t) :
    ∀ l ≤ L, |qseq (c0 / Real.sqrt L) F (q 0) l - q (l / L)| ≤ c0 ^ 4 * Λ * Y * Real.exp (c0 ^ 2 * Λ) / L := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hc : (c0 / Real.sqrt L) ^ 2 = c0 ^ 2 / L := by rw [div_pow, Real.sq_sqrt hL'.le]
  have hY : 0 ≤ Y := (hF0 0).trans (hFY 0)
  set a : ℝ := c0 ^ 2 * Λ / L with ha
  set τ : ℝ := c0 ^ 4 * Λ * Y / L ^ 2 with hτ
  have ha0 : 0 ≤ a := by positivity
  have hτ0 : 0 ≤ τ := by positivity
  have key : ∀ l ≤ L, |qseq (c0 / Real.sqrt L) F (q 0) l - q (l / L)| ≤ τ * l * (1 + a) ^ l := by
    intro l
    induction l with
    | zero => intro _; simp [qseq]
    | succ l ih =>
      intro hl
      have ih' := ih (by omega)
      have hlL : (l : ℝ) / L ≤ ((l + 1 : ℕ) : ℝ) / L := by gcongr; linarith
      have hst := euler_step hΛ hF0 hFY hFL hqm hq (a := (l : ℝ) / L) (b := ((l + 1 : ℕ) : ℝ) / L)
        (by positivity) hlL (by rw [div_le_one hL']; exact_mod_cast hl)
      have hba : ((l + 1 : ℕ) : ℝ) / L - l / L = 1 / L := by
        rw [← sub_div]
        push_cast
        ring_nf
      rw [hba] at hst
      have hmem : (l : ℝ) / L ∈ Set.Icc (0 : ℝ) 1 := ⟨by positivity, by
        rw [div_le_one hL']; exact_mod_cast (by omega : l ≤ L)⟩
      have hs : m ≤ qseq (c0 / Real.sqrt L) F (q 0) l := hqm.trans (le_qseq hF0 _ l)
      have hr := q_ge hF0 hqm hq _ hmem
      have hF := lip_sub hΛ hFL hs hr
      set s := qseq (c0 / Real.sqrt L) F (q 0) l with hs'
      have e : qseq (c0 / Real.sqrt L) F (q 0) (l + 1) - q (((l + 1 : ℕ) : ℝ) / L)
          = (s - q (l / L)) + c0 ^ 2 / L * (F s - F (q (l / L)))
            - (q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))) := by
        simp only [qseq, hc, ← hs']
        ring
      have h1 : |c0 ^ 2 / L * (F s - F (q (l / L)))| ≤ c0 ^ 2 / L * (Λ * |s - q (l / L)|) := by
        rw [abs_mul, abs_of_nonneg (by positivity)]
        gcongr
      have h2 : |q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))| ≤ τ := by
        refine hst.trans (le_of_eq ?_)
        rw [hτ]
        field_simp
      have h3 : (1 : ℝ) ≤ (1 + a) ^ (l + 1) := one_le_pow₀ (by linarith)
      rw [e]
      calc _ ≤ |s - q (l / L)| + |c0 ^ 2 / L * (F s - F (q (l / L)))|
              + |q (((l + 1 : ℕ) : ℝ) / L) - q (l / L) - c0 ^ 2 * (1 / L) * F (q (l / L))| := by
            refine (abs_sub _ _).trans ?_
            gcongr
            exact abs_add_le _ _
        _ ≤ (1 + a) * (τ * l * (1 + a) ^ l) + τ := by
            have : c0 ^ 2 / L * (Λ * |s - q (l / L)|) = a * |s - q (l / L)| := by rw [ha]; ring
            nlinarith [ih', h1, h2, abs_nonneg (s - q (l / L))]
        _ ≤ τ * ((l + 1 : ℕ) : ℝ) * (1 + a) ^ (l + 1) := by
            push_cast
            rw [pow_succ] at h3 ⊢
            nlinarith [mul_nonneg hτ0 (sub_nonneg.2 h3)]
  intro l hl
  have hl' : (l : ℝ) ≤ L := by exact_mod_cast hl
  have h1 : (1 + a) ^ l ≤ Real.exp (c0 ^ 2 * Λ) := by
    calc (1 + a) ^ l ≤ (Real.exp a) ^ l := by
          gcongr
          linarith [Real.add_one_le_exp a]
      _ = Real.exp (l * a) := by rw [← Real.exp_nat_mul]
      _ ≤ Real.exp (c0 ^ 2 * Λ) := by
          apply Real.exp_le_exp.2
          have : (l : ℝ) * a ≤ L * a := by gcongr
          calc _ ≤ (L : ℝ) * a := this
            _ = c0 ^ 2 * Λ := by rw [ha]; field_simp
  calc _ ≤ τ * l * (1 + a) ^ l := key l hl
    _ ≤ τ * L * Real.exp (c0 ^ 2 * Λ) := by gcongr
    _ = _ := by rw [hτ]; field_simp

end Euler


/-- The family with block w replaced by Z. -/
def setBlk {M n : ℕ} (Ws : Idx M n → ℝ) (w : Fin M) (Z : Fin n × Fin n → ℝ) : Idx M n → ℝ :=
  fun p => if p.1 = w then Z (p.2.1, p.2.2) else Ws p

lemma measurable_setBlk {M n : ℕ} (w : Fin M) :
    Measurable fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2 := by
  refine measurable_pi_iff.2 fun p => ?_
  unfold setBlk
  split_ifs
  · exact (measurable_pi_apply _).comp measurable_snd
  · exact (measurable_pi_apply _).comp measurable_fst

lemma setBlk_apply_of_ne {M n : ℕ} (Ws : Idx M n → ℝ) {w : Fin M} (Z : Fin n × Fin n → ℝ) {p : Idx M n}
    (h : p.1 ≠ w) : setBlk Ws w Z p = Ws p := by simp [setBlk, h]

/-- Resampling one block of the iid Gaussian family preserves its law. -/
lemma resample_map {M n : ℕ} (w : Fin M) :
    MeasurePreserving (fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2)
      ((stdG (Idx M n)).prod (stdG (Fin n × Fin n))) (stdG (Idx M n)) := by
  refine ⟨measurable_setBlk w, ?_⟩
  symm
  refine Measure.pi_eq fun s hs => ?_
  rw [Measure.map_apply (measurable_setBlk w) (MeasurableSet.pi Set.countable_univ fun i _ => hs i)]
  have hpre : (fun p : (Idx M n → ℝ) × (Fin n × Fin n → ℝ) => setBlk p.1 w p.2) ⁻¹' Set.pi Set.univ s
      = (Set.pi Set.univ fun p : Idx M n => if p.1 = w then Set.univ else s p) ×ˢ
        Set.pi Set.univ fun q : Fin n × Fin n => s (w, q) := by
    ext ⟨Ws, Z⟩
    simp only [Set.mem_preimage, Set.mem_pi, Set.mem_univ, true_implies, Set.mem_prod, setBlk]
    constructor
    · intro h
      refine ⟨fun p => ?_, fun q => ?_⟩
      · by_cases hp : p.1 = w
        · simp [hp]
        · simpa [hp] using h p
      · simpa using h (w, q)
    · rintro ⟨h1, h2⟩ p
      by_cases hp : p.1 = w
      · have := h2 (p.2.1, p.2.2)
        subst hp
        simpa using this
      · simpa [hp] using h1 p
  rw [hpre, Measure.prod_prod]
  unfold stdG
  rw [Measure.pi_pi, Measure.pi_pi]
  set P : Fin M → ℝ≥0∞ := fun w' => ∏ q : Fin n × Fin n, gaussianReal 0 1 (s (w', q)) with hP
  have hR : ∏ i : Idx M n, gaussianReal 0 1 (s i) = ∏ w', P w' := Fintype.prod_prod_type _
  have hL : ∏ i : Idx M n, gaussianReal 0 1 (if i.1 = w then Set.univ else s i)
      = ∏ w', if w' = w then 1 else P w' := by
    rw [Fintype.prod_prod_type]
    refine Finset.prod_congr rfl fun w' _ => ?_
    by_cases h : w' = w <;> simp [h, hP]
  rw [hR, hL, ← Finset.mul_prod_erase Finset.univ P (Finset.mem_univ w),
    ← Finset.mul_prod_erase Finset.univ (fun w' => if w' = w then 1 else P w') (Finset.mem_univ w)]
  simp only [ite_true, one_mul]
  have : P w = ∏ q : Fin n × Fin n, gaussianReal 0 1 (s (w, q)) := rfl
  rw [← this, mul_comm]
  congr 1
  refine Finset.prod_congr rfl fun w' hw' => ?_
  simp [Finset.ne_of_mem_erase hw']

section Resample

variable {M n : ℕ}

local notation "νI" => stdG (Idx M n)
local notation "γn" => stdG (Fin n × Fin n)

lemma lintegral_resample (w : Fin M) {f : (Idx M n → ℝ) → ℝ≥0∞} (hf : Measurable f) :
    ∫⁻ Ws, f Ws ∂νI = ∫⁻ Ws, ∫⁻ Z, f (setBlk Ws w Z) ∂γn ∂νI := by
  rw [← (resample_map w).lintegral_comp hf]
  exact lintegral_prod (fun a => f (setBlk a.1 w a.2)) (hf.comp (measurable_setBlk w)).aemeasurable

lemma integral_resample (w : Fin M) {f : (Idx M n → ℝ) → ℝ} (hf : Integrable f νI) :
    ∫ Ws, f Ws ∂νI = ∫ Ws, ∫ Z, f (setBlk Ws w Z) ∂γn ∂νI := by
  have hmp := resample_map (M := M) (n := n) w
  have hp := hmp.integrable_comp_of_integrable hf
  have h := integral_map (μ := (stdG (Idx M n)).prod (stdG (Fin n × Fin n))) (measurable_setBlk w).aemeasurable
    (f := f) (by rw [hmp.map_eq]; exact hf.aestronglyMeasurable)
  rw [hmp.map_eq] at h
  rw [h]
  exact integral_prod _ hp

/-- E[h G] = 0 when G ignores block w and h has conditional mean zero given the other blocks. -/
lemma cond_orth (w : Fin M) {h G : (Idx M n → ℝ) → ℝ} (hi : Integrable (fun Ws => h Ws * G Ws) νI)
    (hG : ∀ Ws Z, G (setBlk Ws w Z) = G Ws) (h0 : ∀ Ws, ∫ Z, h (setBlk Ws w Z) ∂γn = 0) :
    ∫ Ws, h Ws * G Ws ∂νI = 0 := by
  rw [integral_resample w hi]
  have : ∀ Ws, ∫ Z, h (setBlk Ws w Z) * G (setBlk Ws w Z) ∂γn = 0 := fun Ws => by
    simp_rw [hG]
    rw [integral_mul_const, h0, zero_mul]
  simp [this]

/-- A nonnegative f whose conditional mean given the other blocks is at most g is integrable with E f ≤ E g. -/
lemma moment_le (w : Fin M) {f g : (Idx M n → ℝ) → ℝ} (hf : Measurable f) (hf0 : ∀ Ws, 0 ≤ f Ws)
    (hg0 : ∀ Ws, 0 ≤ g Ws) (hg : Integrable g νI)
    (hI : ∀ Ws, Integrable (fun Z => f (setBlk Ws w Z)) γn) (hb : ∀ Ws, ∫ Z, f (setBlk Ws w Z) ∂γn ≤ g Ws) :
    Integrable f νI ∧ ∫ Ws, f Ws ∂νI ≤ ∫ Ws, g Ws ∂νI := by
  have hl : ∫⁻ Ws, ENNReal.ofReal (f Ws) ∂νI ≤ ∫⁻ Ws, ENNReal.ofReal (g Ws) ∂νI := by
    rw [lintegral_resample w hf.ennreal_ofReal]
    refine lintegral_mono fun Ws => ?_
    rw [← ofReal_integral_eq_lintegral_ofReal (hI Ws) (Filter.Eventually.of_forall fun Z => hf0 _)]
    exact ENNReal.ofReal_le_ofReal (hb Ws)
  rw [← ofReal_integral_eq_lintegral_ofReal hg (Filter.Eventually.of_forall hg0)] at hl
  have hfin : ∫⁻ Ws, ENNReal.ofReal (f Ws) ∂νI < ⊤ := hl.trans_lt ENNReal.ofReal_lt_top
  have hint : Integrable f νI :=
    ⟨hf.aestronglyMeasurable, (hasFiniteIntegral_iff_ofReal (Filter.Eventually.of_forall hf0)).2 hfin⟩
  refine ⟨hint, ?_⟩
  rw [← ofReal_integral_eq_lintegral_ofReal hint (Filter.Eventually.of_forall hf0)] at hl
  exact (ENNReal.ofReal_le_ofReal_iff (integral_nonneg hg0)).1 hl

end Resample



section Gauss

variable {A : Type*} [Fintype A] [DecidableEq A]

/-- A linear map of the iid N(0, 1) family has a centred Gaussian coordinate law of variance Σ_a coef². -/
lemma map_linear_coord {ι : Type*} [Fintype ι] (L : (A → ℝ) →ₗ[ℝ] (ι → ℝ)) (i : ι) :
    (stdG A).map (fun x => L x i)
      = gaussianReal 0 ⟨∑ a, Programs.coefOf L i a ^ 2, Finset.sum_nonneg fun _ _ => sq_nonneg _⟩ := by
  have hG : HasGaussianLaw (fun x i => L x i) (stdG A) :=
    (IsGaussian.hasGaussianLaw_id (μ := stdG A)).map_fun (LinearMap.toContinuousLinearMap L)
  have hmeas : AEMeasurable (fun x => L x i) (stdG A) :=
    ((continuous_apply i).comp (LinearMap.continuous_of_finiteDimensional L)).measurable.aemeasurable
  rw [(hG.eval i).map_eq_gaussianReal]
  have hmean : (stdG A)[fun x => L x i] = 0 := by
    have : (fun x => L x i) = fun x => ∑ a, Programs.coefOf L i a * x a :=
      funext fun x => Programs.linear_eq_sum L x i
    rw [this, integral_finsetSum _ fun a _ => ((Programs.memLp_coord a).const_mul _).integrable one_le_two]
    refine Finset.sum_eq_zero fun a _ => ?_
    rw [integral_const_mul]
    have h0 : ∫ x : A → ℝ, x a ∂(stdG A) = 0 := by
      have := integral_map (μ := stdG A) (φ := fun x : A → ℝ => x a) (f := id)
        (measurable_pi_apply a).aemeasurable aestronglyMeasurable_id
      rw [Programs.map_coord] at this
      simpa using this.symm
    rw [h0, mul_zero]
  have hvar : Var[fun x => L x i; stdG A] = ∑ a, Programs.coefOf L i a ^ 2 := by
    rw [← covariance_self hmeas, Programs.cov_linear]
    exact Finset.sum_congr rfl fun _ _ => (sq _).symm
  rw [hmean, hvar, Real.toNNReal_of_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
  rfl

end Gauss

section OneDim

variable (σ : NNReal)

lemma integrable_gauss_pow (k : ℕ) : Integrable (fun z : ℝ => z ^ k) (gaussianReal 0 σ) := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have := (memLp_id_gaussianReal (μ := 0) (v := σ) k).integrable_norm_pow hk.ne'
    refine this.mono' (measurable_id.pow_const k).aestronglyMeasurable (Filter.Eventually.of_forall fun z => ?_)
    simp

lemma integral_gauss_pow : ∫ z : ℝ, z ^ 0 ∂gaussianReal 0 σ = 1 ∧ ∫ z : ℝ, z ^ 1 ∂gaussianReal 0 σ = 0 ∧
    ∫ z : ℝ, z ^ 2 ∂gaussianReal 0 σ = σ ∧ ∫ z : ℝ, z ^ 3 ∂gaussianReal 0 σ = 0 ∧
    ∫ z : ℝ, z ^ 4 ∂gaussianReal 0 σ = 3 * (σ : ℝ) ^ 2 := by
  refine ⟨by simp, by simp [integral_id_gaussianReal], integral_sq_gaussianReal_zero σ,
    ?_, Limits.integral_pow_four_gaussianReal σ⟩
  have h := integral_map (μ := gaussianReal 0 σ) (φ := fun z : ℝ => -z) (f := fun z : ℝ => z ^ 3)
    measurable_neg.aemeasurable (by fun_prop)
  rw [gaussianReal_map_neg, neg_zero] at h
  simp only [show ∀ z : ℝ, (-z) ^ 3 = -(z ^ 3) from fun z => by ring, integral_neg] at h
  linarith

/-- E (c₀ + c₁z + c₂z² + c₃z³ + c₄z⁴) = c₀ + c₂σ + 3c₄σ² under N(0, σ). -/
lemma integral_poly (c0 c1 c2 c3 c4 : ℝ) :
    ∫ z : ℝ, (c0 + c1 * z + c2 * z ^ 2 + c3 * z ^ 3 + c4 * z ^ 4) ∂gaussianReal 0 σ
      = c0 + c2 * σ + 3 * c4 * (σ : ℝ) ^ 2 := by
  obtain ⟨h0, h1, h2, h3, h4⟩ := integral_gauss_pow σ
  simp only [pow_zero, pow_one] at h0 h1
  have i1 := (integrable_gauss_pow σ 1).const_mul c1
  have i2 := (integrable_gauss_pow σ 2).const_mul c2
  have i3 := (integrable_gauss_pow σ 3).const_mul c3
  have i4 := (integrable_gauss_pow σ 4).const_mul c4
  simp only [pow_one] at i1
  rw [integral_add ((((integrable_const c0).fun_add i1).fun_add i2).fun_add i3) i4, integral_add (((integrable_const c0).fun_add i1).fun_add i2) i3,
    integral_add ((integrable_const c0).fun_add i1) i2, integral_add (integrable_const c0) i1]
  simp only [integral_const, integral_const_mul, h2, h3, h4]
  rw [integral_const_mul, h1]
  simp
  ring

lemma integrable_poly (c0 c1 c2 c3 c4 : ℝ) :
    Integrable (fun z : ℝ => c0 + c1 * z + c2 * z ^ 2 + c3 * z ^ 3 + c4 * z ^ 4) (gaussianReal 0 σ) := by
  have i1 := (integrable_gauss_pow σ 1).const_mul c1
  simp only [pow_one] at i1
  exact ((((integrable_const c0).fun_add i1).fun_add ((integrable_gauss_pow σ 2).const_mul c2)).fun_add
    ((integrable_gauss_pow σ 3).const_mul c3)).fun_add ((integrable_gauss_pow σ 4).const_mul c4)

end OneDim

section Row

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

lemma ms_nonneg (v : Fin n → ℝ) : 0 ≤ ms v := by
  unfold Programs.Stab.ms
  positivity

/-- The mean square as a variance parameter. -/
def msN (v : Fin n → ℝ) : NNReal := ⟨ms v, ms_nonneg v⟩

@[simp] lemma coe_msN (v : Fin n → ℝ) : (msN v : ℝ) = ms v := rfl

/-- Row i of Z v/√n. -/
def rowg (v : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) (i : Fin n) : ℝ :=
  (∑ j, Z (i, j) * v j) * (1 / Real.sqrt n)

/-- Row i of Z v/√n as a linear map. -/
def rowL (v : Fin n → ℝ) (i : Fin n) : (Fin n × Fin n → ℝ) →ₗ[ℝ] (Unit → ℝ) where
  toFun Z _ := rowg v Z i
  map_add' Z Z' := by
    funext _
    simp [rowg, add_mul, Finset.sum_add_distrib]
  map_smul' r Z := by
    funext _
    simp only [rowg, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    rw [← mul_assoc, Finset.mul_sum]
    simp only [mul_assoc]

lemma coefOf_rowL (v : Fin n → ℝ) (i : Fin n) (a : Fin n × Fin n) :
    Programs.coefOf (rowL v i) () a = if a.1 = i then v a.2 * (1 / Real.sqrt n) else 0 := by
  obtain ⟨i', j⟩ := a
  simp only [Programs.coefOf, rowL, LinearMap.coe_mk, AddHom.coe_mk, rowg]
  by_cases h : i' = i
  · subst h
    simp only [ite_true]
    rw [Finset.sum_eq_single j]
    · simp
    · intro b _ hb
      simp [Prod.ext_iff, hb]
    · simp
  · simp only [h, ↓reduceIte]
    refine mul_eq_zero_of_left (Finset.sum_eq_zero fun b _ => ?_) _
    have : ((i, b) : Fin n × Fin n) ≠ (i', j) := fun he => h (Prod.mk.inj he).1.symm
    simp [this]

lemma sum_coef_rowL (v : Fin n → ℝ) (i : Fin n) :
    ∑ a, Programs.coefOf (rowL v i) () a ^ 2 = ms v := by
  have h : Real.sqrt n ^ 2 = n := Real.sq_sqrt (Nat.cast_nonneg n)
  simp only [coefOf_rowL, Fintype.sum_prod_type]
  rw [Finset.sum_eq_single i]
  · simp only [ite_true, mul_pow, div_pow, one_pow, h, Programs.Stab.ms]
    rw [Finset.sum_div]
    exact Finset.sum_congr rfl fun j _ => by ring
  · intro b _ hb
    simp [hb]
  · simp

lemma rowg_law (v : Fin n → ℝ) (i : Fin n) :
    (stdG (Fin n × Fin n)).map (fun Z => rowg v Z i) = gaussianReal 0 (msN v) := by
  have := map_linear_coord (rowL v i) ()
  simp only [sum_coef_rowL] at this
  exact this

end Row

section RowMoments

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

/-- The centred row statistic a g + b (g² − s). -/
def rowQ (a b s g : ℝ) : ℝ := a * g + b * (g ^ 2 - s)

lemma rowQ_eq (a b s g : ℝ) : rowQ a b s g = -(b * s) + a * g + b * g ^ 2 + 0 * g ^ 3 + 0 * g ^ 4 := by
  unfold rowQ
  ring

lemma rowQ_sq_eq (a b s g : ℝ) : rowQ a b s g ^ 2 = b ^ 2 * s ^ 2 + (-2 * a * b * s) * g
    + (a ^ 2 - 2 * b ^ 2 * s) * g ^ 2 + (2 * a * b) * g ^ 3 + b ^ 2 * g ^ 4 := by
  unfold rowQ
  ring

lemma measurable_rowQ (a b s : ℝ) : Measurable (rowQ a b s) := by
  unfold rowQ
  fun_prop

lemma measurable_rowg (v : Fin n → ℝ) (i : Fin n) : Measurable fun Z : Fin n × Fin n → ℝ => rowg v Z i := by
  unfold rowg
  exact (Finset.measurable_sum _ fun j _ => (measurable_pi_apply (i, j)).mul_const _).mul_const _

lemma integral_rowg (v : Fin n → ℝ) (i : Fin n) {φ : ℝ → ℝ} (hφ : Measurable φ) :
    ∫ Z, φ (rowg v Z i) ∂γn = ∫ z, φ z ∂gaussianReal 0 (msN v) := by
  rw [← rowg_law v i, integral_map (measurable_rowg v i).aemeasurable hφ.aestronglyMeasurable]

lemma integrable_rowg (v : Fin n → ℝ) (i : Fin n) {φ : ℝ → ℝ} (hφ : Measurable φ)
    (h : Integrable φ (gaussianReal 0 (msN v))) : Integrable (fun Z => φ (rowg v Z i)) γn := by
  rw [← rowg_law v i] at h
  exact (integrable_map_measure hφ.aestronglyMeasurable (measurable_rowg v i).aemeasurable).1 h

lemma integral_rowQ (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    ∫ Z, rowQ a b (ms v) (rowg v Z i) ∂γn = 0 := by
  rw [integral_rowg v i (measurable_rowQ a b _)]
  simp only [rowQ_eq]
  rw [integral_poly]
  simp

lemma integrable_rowQ_sq (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    Integrable (fun Z => rowQ a b (ms v) (rowg v Z i) ^ 2) γn := by
  refine integrable_rowg v i ((measurable_rowQ a b _).pow_const 2) ?_
  simp only [rowQ_sq_eq]
  exact integrable_poly _ _ _ _ _ _

lemma integral_rowQ_sq (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    ∫ Z, rowQ a b (ms v) (rowg v Z i) ^ 2 ∂γn = a ^ 2 * ms v + 2 * b ^ 2 * ms v ^ 2 := by
  rw [integral_rowg v i ((measurable_rowQ a b _).pow_const 2)]
  simp only [rowQ_sq_eq]
  rw [integral_poly]
  simp only [coe_msN]
  ring

end RowMoments

section RowSum

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

lemma indep_rowg (v : Fin n → ℝ) {i i' : Fin n} (h : i ≠ i') :
    IndepFun (fun Z => rowg v Z i) (fun Z => rowg v Z i') γn := by
  have := Programs.indepFun_linear (rowL v i) (rowL v i') (fun u u' => by
    cases u
    cases u'
    simp only [coefOf_rowL]
    refine Finset.sum_eq_zero fun a _ => ?_
    by_cases ha : a.1 = i
    · simp [ha, h]
    · simp [ha])
  exact this.comp (φ := fun f : Unit → ℝ => f ()) (ψ := fun f : Unit → ℝ => f ()) (measurable_pi_apply ())
    (measurable_pi_apply ())

lemma memLp_rowQ (v : Fin n → ℝ) (i : Fin n) (a b : ℝ) :
    MemLp (fun Z => rowQ a b (ms v) (rowg v Z i)) 2 γn :=
  (memLp_two_iff_integrable_sq ((measurable_rowQ a b _).comp (measurable_rowg v i)).aestronglyMeasurable).2
    (integrable_rowQ_sq v i a b)

lemma integral_rowQ_cross (v : Fin n → ℝ) {i i' : Fin n} (h : i ≠ i') (a b a' b' : ℝ) :
    ∫ Z, rowQ a b (ms v) (rowg v Z i) * rowQ a' b' (ms v) (rowg v Z i') ∂γn = 0 := by
  have hi := (indep_rowg v h).comp (measurable_rowQ a b (ms v)) (measurable_rowQ a' b' (ms v))
  have := hi.integral_mul_eq_mul_integral
    ((measurable_rowQ a b _).comp (measurable_rowg v i)).aestronglyMeasurable
    ((measurable_rowQ a' b' _).comp (measurable_rowg v i')).aestronglyMeasurable
  simpa [Function.comp_def, integral_rowQ] using this

/-- The branch statistic A = (1/n) Σ_i (2c x_i g_i + c²(g_i² − ms v)), g = Z v/√n. -/
def rowA (c : ℝ) (x v : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) : ℝ :=
  (∑ i, rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i)) / n

lemma integral_rowA (c : ℝ) (x v : Fin n → ℝ) : ∫ Z, rowA c x v Z ∂γn = 0 := by
  unfold rowA
  rw [integral_div, integral_finsetSum _ fun i _ => (memLp_rowQ v i _ _).integrable one_le_two]
  simp [integral_rowQ]

lemma integral_rowA_sq (hn : 0 < n) (c : ℝ) (x v : Fin n → ℝ) :
    ∫ Z, rowA c x v Z ^ 2 ∂γn = (4 * c ^ 2 * ms x * ms v + 2 * c ^ 4 * ms v ^ 2) / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hQ : ∀ i i', Integrable (fun Z => rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i)
      * rowQ (2 * c * x i') (c ^ 2) (ms v) (rowg v Z i')) γn := fun i i' =>
    (memLp_rowQ v i _ _).integrable_mul (memLp_rowQ v i' _ _)
  have e : ∀ Z, rowA c x v Z ^ 2 = (∑ i, ∑ i', rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i)
      * rowQ (2 * c * x i') (c ^ 2) (ms v) (rowg v Z i')) / n ^ 2 := fun Z => by
    unfold rowA
    rw [div_pow, sq, Finset.sum_mul_sum]
  simp_rw [e]
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => hQ i i']
  have h1 : ∀ i, ∫ Z, ∑ i', rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i)
      * rowQ (2 * c * x i') (c ^ 2) (ms v) (rowg v Z i') ∂γn = (2 * c * x i) ^ 2 * ms v + 2 * (c ^ 2) ^ 2 * ms v ^ 2 := by
    intro i
    rw [integral_finsetSum _ fun i' _ => hQ i i', Finset.sum_eq_single i]
    · rw [← integral_rowQ_sq v i]
      exact integral_congr_ae (Filter.Eventually.of_forall fun Z => sq _ |>.symm)
    · intro i' _ hi'
      exact integral_rowQ_cross v (Ne.symm hi') _ _ _ _
    · simp
  simp_rw [h1]
  rw [Finset.sum_add_distrib, ← Finset.sum_mul]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hx : ∑ i, (2 * c * x i) ^ 2 = 4 * c ^ 2 * (n * ms x) := by
    simp only [mul_pow, ← Finset.mul_sum, Programs.Stab.ms]
    field_simp
    ring
  rw [hx]
  field_simp

end RowSum

section RowMean

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

lemma integrable_rowg_id (v : Fin n → ℝ) (i : Fin n) : Integrable (fun Z => rowg v Z i) γn := by
  have := integrable_rowg v i (φ := fun z => z) measurable_id (by simpa using integrable_gauss_pow (msN v) 1)
  exact this

lemma integrable_rowg_sq (v : Fin n → ℝ) (i : Fin n) : Integrable (fun Z => rowg v Z i ^ 2) γn :=
  integrable_rowg v i (φ := fun z => z ^ 2) (measurable_id.pow_const 2) (integrable_gauss_pow (msN v) 2)

/-- E (1/n) Σ_i x_i g_i = 0. -/
lemma integral_rowX (x v : Fin n → ℝ) :
    ∫ Z, (∑ i, x i * rowg v Z i) / n ∂γn = 0 := by
  rw [integral_div, integral_finsetSum _ fun i _ => (integrable_rowg_id v i).const_mul _]
  have : ∀ i, ∫ Z, x i * rowg v Z i ∂γn = 0 := fun i => by
    rw [integral_const_mul, integral_rowg v i (φ := fun z => z) measurable_id]
    simp
  simp [this]

lemma integrable_rowM (v : Fin n → ℝ) : Integrable (fun Z => (∑ i, rowg v Z i ^ 2) / n) γn :=
  (integrable_finsetSum _ fun i _ => integrable_rowg_sq v i).div_const _

/-- E ms(Z v/√n) = ms v. -/
lemma integral_rowM (hn : 0 < n) (v : Fin n → ℝ) : ∫ Z, (∑ i, rowg v Z i ^ 2) / n ∂γn = ms v := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_rowg_sq v i]
  have : ∀ i, ∫ Z, rowg v Z i ^ 2 ∂γn = ms v := fun i => by
    rw [integral_rowg v i (φ := fun z => z ^ 2) (measurable_id.pow_const 2), integral_sq_gaussianReal_zero]
    rfl
  simp only [this, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

end RowMean



section Path

variable {F : ℝ → ℝ} {Λ m c T : ℝ} {Ms N : ℕ → ℝ}

/-- Discrete Gronwall for Ms_{l+1} = Ms_l + c² F(Ms_l) + (N_{l+1} − N_l) against the Euler iterates:
    while Ms stays in [m, ∞) and |N| ≤ T, the deviation is at most (1 + c²Λ)^l T. -/
lemma path_gronwall (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hF0 : ∀ M, 0 ≤ F M)
    (hm0 : m ≤ Ms 0) (hrec : ∀ l, Ms (l + 1) = Ms l + c ^ 2 * F (Ms l) + (N (l + 1) - N l)) (hN0 : N 0 = 0) :
    ∀ j, (∀ k < j, m ≤ Ms k) → (∀ i ≤ j, |N i| ≤ T) →
      |Ms j - qseq c F (Ms 0) j| ≤ (1 + c ^ 2 * Λ) ^ j * T
        ∧ |Ms j - qseq c F (Ms 0) j - N j| ≤ ((1 + c ^ 2 * Λ) ^ j - 1) * T := by
  intro j
  induction j with
  | zero =>
    intro _ hN
    have := (abs_nonneg _).trans (hN 0 le_rfl)
    simp [qseq, hN0, this]
  | succ j ih =>
    intro hM hN
    obtain ⟨he, hd⟩ := ih (fun k hk => hM k (by omega)) (fun i hi => hN i (by omega))
    set a := c ^ 2 * Λ with ha
    have ha0 : 0 ≤ a := by positivity
    have hT : 0 ≤ T := (abs_nonneg _).trans (hN 0 (by omega))
    have hqm : m ≤ qseq c F (Ms 0) j := hm0.trans (le_qseq hF0 _ j)
    have hF := lip_sub hΛ hFL (hM j (by omega)) hqm
    have hrec' : Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)
        = (Ms j - qseq c F (Ms 0) j - N j) + c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j)) := by
      simp only [qseq]
      rw [hrec j]
      ring
    have h1 : |c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j))| ≤ a * ((1 + a) ^ j * T) := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg c)]
      calc c ^ 2 * |F (Ms j) - F (qseq c F (Ms 0) j)| ≤ c ^ 2 * (Λ * |Ms j - qseq c F (Ms 0) j|) := by gcongr
        _ ≤ c ^ 2 * (Λ * ((1 + a) ^ j * T)) := by gcongr
        _ = a * ((1 + a) ^ j * T) := by rw [ha]; ring
    have hd' : |Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)| ≤ ((1 + a) ^ (j + 1) - 1) * T := by
      rw [hrec']
      calc _ ≤ |Ms j - qseq c F (Ms 0) j - N j| + |c ^ 2 * (F (Ms j) - F (qseq c F (Ms 0) j))| := abs_add_le _ _
        _ ≤ ((1 + a) ^ j - 1) * T + a * ((1 + a) ^ j * T) := add_le_add hd h1
        _ = _ := by ring
    refine ⟨?_, hd'⟩
    calc |Ms (j + 1) - qseq c F (Ms 0) (j + 1)|
        = |(Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)) + N (j + 1)| := by ring_nf
      _ ≤ |Ms (j + 1) - qseq c F (Ms 0) (j + 1) - N (j + 1)| + |N (j + 1)| := abs_add_le _ _
      _ ≤ ((1 + a) ^ (j + 1) - 1) * T + T := add_le_add hd' (hN _ le_rfl)
      _ = (1 + a) ^ (j + 1) * T := by ring

lemma pow_le_exp_LΛ {L : ℕ} (hΛ : 0 ≤ Λ) {l : ℕ} (hl : l ≤ L) : (1 + c ^ 2 * Λ) ^ l ≤ Real.exp (c ^ 2 * L * Λ) := by
  have ha : 0 ≤ c ^ 2 * Λ := by positivity
  calc (1 + c ^ 2 * Λ) ^ l ≤ (Real.exp (c ^ 2 * Λ)) ^ l := by
        gcongr
        linarith [Real.add_one_le_exp (c ^ 2 * Λ)]
    _ = Real.exp (l * (c ^ 2 * Λ)) := by rw [← Real.exp_nat_mul]
    _ ≤ Real.exp (c ^ 2 * L * Λ) := by
        apply Real.exp_le_exp.2
        have : (l : ℝ) ≤ L := by exact_mod_cast hl
        nlinarith [mul_le_mul_of_nonneg_right this ha]

/-- While |N| ≤ T on [0, L] with e^{c²LΛ} T < Ms 0 − m, Ms stays above m, within e^{c²LΛ} T of the Euler iterates. -/
lemma path_boot {L : ℕ} (hΛ : 0 ≤ Λ) (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m)) (hF0 : ∀ M, 0 ≤ F M)
    (hrec : ∀ l, Ms (l + 1) = Ms l + c ^ 2 * F (Ms l) + (N (l + 1) - N l)) (hN0 : N 0 = 0)
    (hN : ∀ i ≤ L, |N i| ≤ T) (hgap : Real.exp (c ^ 2 * L * Λ) * T < Ms 0 - m) :
    ∀ l ≤ L, m ≤ Ms l ∧ |Ms l - qseq c F (Ms 0) l| ≤ Real.exp (c ^ 2 * L * Λ) * T := by
  have hT : 0 ≤ T := (abs_nonneg _).trans (hN 0 (Nat.zero_le _))
  have hm0 : m ≤ Ms 0 := by
    have := Real.exp_pos (c ^ 2 * L * Λ)
    nlinarith [mul_nonneg this.le hT]
  have key : ∀ l, l ≤ L → ∀ k < l, m ≤ Ms k := by
    intro l
    induction l using Nat.strong_induction_on with
    | _ l ih =>
      intro hl k hk
      have hb := path_gronwall hΛ hFL hF0 hm0 hrec hN0 k (fun k' hk' => ih k hk (by omega) k' hk')
        (fun i hi => hN i (by omega))
      have h1 : (1 + c ^ 2 * Λ) ^ k * T ≤ Real.exp (c ^ 2 * L * Λ) * T :=
        mul_le_mul_of_nonneg_right (pow_le_exp_LΛ hΛ (by omega)) hT
      have h2 := le_qseq hF0 (Ms 0) (c := c) k
      have := (abs_le.1 hb.1).1
      linarith
  intro l hl
  have hm : ∀ k < l, m ≤ Ms k := key l hl
  have hb := path_gronwall hΛ hFL hF0 hm0 hrec hN0 l hm (fun i hi => hN i (by omega))
  have h1 : (1 + c ^ 2 * Λ) ^ l * T ≤ Real.exp (c ^ 2 * L * Λ) * T :=
    mul_le_mul_of_nonneg_right (pow_le_exp_LΛ hΛ hl) hT
  refine ⟨?_, hb.1.trans h1⟩
  have h2 := le_qseq hF0 (Ms 0) (c := c) l
  have := (abs_le.1 (hb.1.trans h1)).1
  linarith

end Path

lemma integrable_rowA_sq {n : ℕ} (c : ℝ) (x v : Fin n → ℝ) :
    Integrable (fun Z => rowA c x v Z ^ 2) (stdG (Fin n × Fin n)) := by
  have : MemLp (rowA c x v) 2 (stdG (Fin n × Fin n)) := by
    have h := (memLp_finsetSum (f := fun i (Z : Fin n × Fin n → ℝ) =>
      rowQ (2 * c * x i) (c ^ 2) (Programs.Stab.ms v) (rowg v Z i)) Finset.univ
      fun i _ => memLp_rowQ v i _ _).const_mul (1 / (n : ℝ))
    refine h.ae_eq (Filter.Eventually.of_forall fun Z => ?_)
    simp only [rowA, one_div, inv_mul_eq_div]
  exact this.integrable_sq

section Core

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

/-- Coordinates of the blocks < a and of the side blocks L, ..., L + b − 1. -/
def kn (L n a b : ℕ) : Set (Idx (2 * L) n) := {p | (p.1 : ℕ) < a ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) < L + b)}

lemma kn_mono {a b a' b' : ℕ} (ha : a ≤ a') (hb : b ≤ b') : kn L n a b ⊆ kn L n a' b' := fun p hp => by
  simp only [kn, Set.mem_ofPred_eq] at hp ⊢
  omega

/-- y is measurable and causal: y_k sees the blocks < k and the side blocks L, ..., L + k. -/
structure Reg {L n : ℕ} (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) : Prop where
  meas : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2)
  causal : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, (p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k) → Ws p = Ws' p) →
    y k Ws x = y k Ws' x

variable {c : ℝ} {u : Fin n → ℝ} {y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ}

lemma yk_meas' (hy : Reg y) {k : ℕ} (hg : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k)
    (j : Fin n) : Measurable fun Ws => y k Ws (gstream c u y Ws k) j :=
  (measurable_pi_apply j).comp ((hy.meas k).comp (measurable_id.prodMk hg))

lemma bvec_meas' (hy : Reg y) {k : ℕ} (hg : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k)
    (i : Fin n) : Measurable fun Ws => bvec c u y Ws k i := by
  simp only [bvec_apply]
  exact (Finset.measurable_sum _ fun j _ => (wOf_meas i j).mul (yk_meas' hy hg j)).mul measurable_const

lemma gs_meas' (hy : Reg y) (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => gstream c u y Ws k := by
  induction k with
  | zero => exact measurable_const
  | succ k ih =>
    refine measurable_pi_iff.2 fun i => ?_
    simp only [gstream_succ]
    exact ((measurable_pi_apply i).comp ih).add (measurable_const.mul (bvec_meas' hy ih i))

lemma bvec_det' (hy : Reg y) {k : ℕ} (hk : k < L) {Ws Ws' : Idx (2 * L) n → ℝ}
    (hW : ∀ p ∈ kn L n (k + 1) (k + 1), Ws p = Ws' p) (hg : gstream c u y Ws k = gstream c u y Ws' k) :
    bvec c u y Ws k = bvec c u y Ws' k := by
  funext i
  have hyy : y k Ws (gstream c u y Ws k) = y k Ws' (gstream c u y Ws' k) := by
    rw [hg]
    exact hy.causal k Ws Ws' _ fun p hp => hW p (by
      simp only [kn, Set.mem_ofPred_eq]
      omega)
  simp only [bvec_apply, hyy, wOf_apply hk]
  congr 2
  funext j
  rw [hW (⟨k, by omega⟩, i, j) (by simp [kn])]

/-- x_k depends only on the blocks < k and the side blocks L, ..., L + k − 1. -/
lemma gs_det' (hy : Reg y) : ∀ k ≤ L, ∀ Ws Ws' : Idx (2 * L) n → ℝ,
    (∀ p ∈ kn L n k k, Ws p = Ws' p) → gstream c u y Ws k = gstream c u y Ws' k := by
  intro k
  induction k with
  | zero => intro _ _ _ _; rfl
  | succ k ih =>
    intro hk Ws Ws' hW
    have hg : gstream c u y Ws k = gstream c u y Ws' k :=
      ih (by omega) Ws Ws' fun p hp => hW p (kn_mono (Nat.le_succ k) (Nat.le_succ k) hp)
    funext i
    rw [gstream_succ, gstream_succ, congrFun hg i, congrFun (bvec_det' hy (by omega) hW hg) i]

lemma setBlk_agree {Ws : Idx (2 * L) n → ℝ} {w : Fin (2 * L)} (Z : Fin n × Fin n → ℝ) {S : Set (Idx (2 * L) n)}
    (hS : ∀ p ∈ S, p.1 ≠ w) : ∀ p ∈ S, setBlk Ws w Z p = Ws p := fun p hp => setBlk_apply_of_ne Ws Z (hS p hp)

/-- The mean square ms(x_k) of the stream. -/
def Mk (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (gstream c u y Ws k)

/-- The mean square ms(y_k) of the branch input. -/
def Phi (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (y k Ws (gstream c u y Ws k))

/-- The mean square ms(B_k y_k/√n) of the branch. -/
def Msb (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := ms (bvec c u y Ws k)

/-- The part 2cX_k + c²(ms b_k − ms y_k) of the increment, centred given the blocks before block k. -/
def Aterm (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ :=
  2 * c * xcross c u y Ws k + c ^ 2 * (Msb c u y Ws k - Phi c u y Ws k)

/-- The part ms(y_k) − F(ms x_k) of the increment, centred given the side blocks before L + k. -/
def Bterm (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := Phi c u y Ws k - F (Mk c u y Ws k)

/-- ms(x_{k+1}) = ms(x_k) + c² F(ms x_k) + A_k + c² B_k. -/
lemma Mk_succ (F : ℝ → ℝ) (Ws : Idx (2 * L) n → ℝ) (k : ℕ) :
    Mk c u y Ws (k + 1) = Mk c u y Ws k + c ^ 2 * F (Mk c u y Ws k)
      + (Aterm c u y Ws k + c ^ 2 * Bterm F c u y Ws k) := by
  simp only [Mk, Aterm, Bterm, Msb, Phi, ms_succ]
  ring

section Resample

variable (hy : Reg y) {k : ℕ} (hk : k < L)
include hy hk

/-- Resampling block k leaves x_k and y_k unchanged. -/
lemma gs_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    gstream c u y (setBlk Ws ⟨k, by omega⟩ Z) k = gstream c u y Ws k :=
  gs_det' hy k hk.le _ _ (setBlk_agree Z fun p hp => by
    simp only [kn, Set.mem_ofPred_eq] at hp
    intro h
    have : (p.1 : ℕ) = k := by rw [h]
    omega)

lemma y_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (x : Fin n → ℝ) :
    y k (setBlk Ws ⟨k, by omega⟩ Z) x = y k Ws x :=
  hy.causal k _ _ x fun p hp => setBlk_apply_of_ne _ Z fun h => by
    have : (p.1 : ℕ) = k := by rw [h]
    omega

lemma bvec_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (i : Fin n) :
    bvec c u y (setBlk Ws ⟨k, by omega⟩ Z) k i = rowg (y k Ws (gstream c u y Ws k)) Z i := by
  simp only [bvec_apply, wOf_apply hk, gs_setBlk_blk hy hk, y_setBlk_blk hy hk, rowg]
  simp [setBlk]

lemma Aterm_setBlk (hn : 0 < n) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Aterm c u y (setBlk Ws ⟨k, by omega⟩ Z) k
      = rowA c (gstream c u y Ws k) (y k Ws (gstream c u y Ws k)) Z := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  set x := gstream c u y Ws k
  set v := y k Ws x
  have e : ∑ i, rowQ (2 * c * x i) (c ^ 2) (ms v) (rowg v Z i) = 2 * c * ∑ i, x i * rowg v Z i
      + c ^ 2 * ∑ i, rowg v Z i ^ 2 - c ^ 2 * n * ms v := by
    simp only [rowQ, mul_sub, Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : ∀ i, 2 * c * x i * rowg v Z i = 2 * c * (x i * rowg v Z i) := fun i => by ring
    simp only [this]
    ring
  simp only [Aterm, xcross, Msb, Phi, rowA, Programs.Stab.ms, bvec_setBlk_blk hy hk, gs_setBlk_blk hy hk,
    y_setBlk_blk hy hk] at e ⊢
  rw [e]
  field_simp
  ring

lemma Msb_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Msb c u y (setBlk Ws ⟨k, by omega⟩ Z) k = (∑ i, rowg (y k Ws (gstream c u y Ws k)) Z i ^ 2) / n := by
  simp only [Msb, Programs.Stab.ms, bvec_setBlk_blk hy hk]

lemma xcross_setBlk_blk (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    xcross c u y (setBlk Ws ⟨k, by omega⟩ Z) k
      = (∑ i, gstream c u y Ws k i * rowg (y k Ws (gstream c u y Ws k)) Z i) / n := by
  simp only [xcross, bvec_setBlk_blk hy hk, gs_setBlk_blk hy hk]

/-- Resampling side block L + k leaves x_k unchanged. -/
lemma gs_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    gstream c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k = gstream c u y Ws k :=
  gs_det' hy k hk.le _ _ (setBlk_agree Z fun p hp => by
    simp only [kn, Set.mem_ofPred_eq] at hp
    intro h
    have : (p.1 : ℕ) = L + k := by rw [h]
    omega)

lemma Mk_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Mk c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k = Mk c u y Ws k := by
  simp only [Mk, gs_setBlk_side hy hk]

lemma Phi_setBlk_side (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) :
    Phi c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k
      = ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) := by
  simp only [Phi, gs_setBlk_side hy hk]

end Resample


/-- Hypotheses on the side branch (generic init-limit theorem). -/
structure Side {L n : ℕ} (Y Cv : ℝ) (F : ℝ → ℝ)
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ) : Prop where
  reg : Reg y
  fm : Measurable F
  f0 : ∀ M, 0 ≤ F M
  fY : ∀ M, F M ≤ Y
  hint : ∀ k (hk : k < L) Ws x, Integrable
    (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2) (stdG (Fin n × Fin n))
  hmean : ∀ k (hk : k < L) Ws x,
    ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ∂(stdG (Fin n × Fin n)) = F (ms x)
  hvar : ∀ k (hk : k < L) Ws x,
    ∫ Z, (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - F (ms x)) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Cv / n
  hsq : ∀ k (hk : k < L) Ws x,
    ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Y ^ 2

section Moments

variable {Y Cv : ℝ} {F : ℝ → ℝ} (hs : Side Y Cv F y) (hn : 0 < n)

local notation "νI" => stdG (Idx (2 * L) n)
local notation "γn" => stdG (Fin n × Fin n)

include hs in
lemma Phi_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Phi c u y Ws k := by
  unfold Phi Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => (yk_meas' hs.reg (gs_meas' hs.reg k) j).pow_const 2).div_const _

include hs in
lemma Mk_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Mk c u y Ws k := by
  unfold Mk Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (gs_meas' hs.reg k)).pow_const 2).div_const _

include hs in
lemma Msb_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Msb c u y Ws k := by
  unfold Msb Programs.Stab.ms
  exact (Finset.measurable_sum _ fun j _ => (bvec_meas' hs.reg (gs_meas' hs.reg k) j).pow_const 2).div_const _

include hs in
lemma xcross_meas'' {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => xcross c u y Ws k := by
  unfold xcross
  exact (Finset.measurable_sum _ fun j _ => ((measurable_pi_apply j).comp (gs_meas' hs.reg k)).mul
    (bvec_meas' hs.reg (gs_meas' hs.reg k) j)).div_const _

include hs in
lemma Aterm_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Aterm c u y Ws k := by
  unfold Aterm
  exact (measurable_const.mul (xcross_meas'' hs)).add (measurable_const.mul ((Msb_meas hs).sub (Phi_meas hs k)))

include hs in
lemma Bterm_meas (k : ℕ) : Measurable fun Ws : Idx (2 * L) n → ℝ => Bterm F c u y Ws k :=
  (Phi_meas hs k).sub (hs.fm.comp (Mk_meas hs k))

include hs in
/-- Z ↦ ms(y_k) with the side block resampled is measurable. -/
lemma msy_meas (k : ℕ) (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) :
    Measurable fun Z : Fin n × Fin n → ℝ => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) := by
  unfold Programs.Stab.ms
  refine (Finset.measurable_sum _ fun j _ => ?_).div_const _
  exact ((measurable_pi_apply j).comp ((hs.reg.meas k).comp
    (((measurable_setBlk _).comp (measurable_const.prodMk measurable_id)).prodMk measurable_const))).pow_const 2

include hs in
lemma msy_integrable (k : ℕ) (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (x : Fin n → ℝ) :
    Integrable (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x)) γn := by
  refine ((integrable_const (1 : ℝ)).fun_add (hs.hint k hk Ws x)).mono' (msy_meas hs k hk Ws x).aestronglyMeasurable
    (Filter.Eventually.of_forall fun Z => ?_)
  rw [Real.norm_eq_abs, abs_of_nonneg (ms_nonneg _)]
  nlinarith [sq_nonneg (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - 1)]

variable (hY : 0 ≤ Y)

include hs hY in
lemma Phi_moment {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Phi c u y Ws k) νI ∧ ∫ Ws, Phi c u y Ws k ∂νI ≤ Y := by
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Phi c u y Ws k) (g := fun _ => Y)
    (Phi_meas hs k) (fun Ws => ms_nonneg _) (fun _ => hY) (integrable_const _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact msy_integrable hs k hk Ws _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      rw [hs.hmean k hk Ws]
      exact hs.fY _)
  simpa using this

include hs in
lemma Phi_sq_moment {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Phi c u y Ws k ^ 2) νI ∧ ∫ Ws, Phi c u y Ws k ^ 2 ∂νI ≤ Y ^ 2 := by
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Phi c u y Ws k ^ 2) (g := fun _ => Y ^ 2)
    ((Phi_meas hs k).pow_const 2) (fun Ws => sq_nonneg _) (fun _ => sq_nonneg _) (integrable_const _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact hs.hint k hk Ws _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk]
      exact hs.hsq k hk Ws _)
  simpa using this

omit hY in
lemma abs_xcross_le (Ws : Idx (2 * L) n → ℝ) (k : ℕ) :
    |xcross c u y Ws k| ≤ (Mk c u y Ws k + Msb c u y Ws k) / 2 := by
  unfold xcross Mk Msb Programs.Stab.ms
  have h : |∑ i, gstream c u y Ws k i * bvec c u y Ws k i|
      ≤ ((∑ i, gstream c u y Ws k i ^ 2) + ∑ i, bvec c u y Ws k i ^ 2) / 2 := by
    rw [← Finset.sum_add_distrib, Finset.sum_div]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [abs_mul]
    nlinarith [sq_abs (gstream c u y Ws k i), sq_abs (bvec c u y Ws k i),
      sq_nonneg (|gstream c u y Ws k i| - |bvec c u y Ws k i|)]
  rw [abs_div, Nat.abs_cast, ← add_div, div_div, mul_comm, ← div_div]
  exact div_le_div_of_nonneg_right h (Nat.cast_nonneg n)

include hs hY in
/-- E ms(x_k) ≤ ms(u) + k c² Y: the stream keeps its mean square up to the drift of the branches. -/
lemma Mk_moment (hn : 0 < n) : ∀ k ≤ L, Integrable (fun Ws => Mk c u y Ws k) νI
    ∧ ∫ Ws, Mk c u y Ws k ∂νI ≤ ms u + k * (c ^ 2 * Y) := by
  intro k
  induction k with
  | zero => intro _; simp [Mk, gstream]
  | succ k ih =>
    intro hk
    have hk' : k < L := by omega
    obtain ⟨hI, hE⟩ := ih hk'.le
    obtain ⟨hPI, hPE⟩ := Phi_moment hs hY (c := c) (u := u) hk'
    have hB := moment_le (⟨k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Msb c u y Ws k)
      (g := fun Ws => Phi c u y Ws k) (Msb_meas hs) (fun Ws => ms_nonneg _) (fun Ws => ms_nonneg _) hPI
      (fun Ws => by
        simp only [Msb_setBlk_blk hs.reg hk']
        exact integrable_rowM _)
      (fun Ws => by
        simp only [Msb_setBlk_blk hs.reg hk']
        rw [integral_rowM hn]
        rfl)
    have hXI : Integrable (fun Ws => xcross c u y Ws k) νI :=
      ((hI.fun_add hB.1).div_const 2).mono' (xcross_meas'' hs).aestronglyMeasurable
        (Filter.Eventually.of_forall fun Ws => by
          rw [Real.norm_eq_abs]
          exact abs_xcross_le Ws k)
    have hX0 : ∫ Ws, xcross c u y Ws k ∂νI = 0 := by
      have := cond_orth (⟨k, by omega⟩ : Fin (2 * L)) (h := fun Ws => xcross c u y Ws k) (G := fun _ => 1)
        (by simpa using hXI) (fun _ _ => rfl) (fun Ws => by
          simp only [xcross_setBlk_blk hs.reg hk']
          exact integral_rowX _ _)
      simpa using this
    have e : ∀ Ws, Mk c u y Ws (k + 1) = Mk c u y Ws k + 2 * c * xcross c u y Ws k + c ^ 2 * Msb c u y Ws k := by
      intro Ws
      simp only [Mk, Msb, ms_succ]
    simp only [e]
    refine ⟨(hI.fun_add (hXI.const_mul _)).fun_add (hB.1.const_mul _), ?_⟩
    rw [integral_add (hI.fun_add (hXI.const_mul _)) (hB.1.const_mul _), integral_add hI (hXI.const_mul _),
      integral_const_mul, integral_const_mul, hX0]
    have := hB.2
    push_cast
    nlinarith [sq_nonneg c, mul_le_mul_of_nonneg_left (hB.2.trans hPE) (sq_nonneg c)]

include hs hY in
lemma MkPhi_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Mk c u y Ws k * Phi c u y Ws k) νI
      ∧ ∫ Ws, Mk c u y Ws k * Phi c u y Ws k ∂νI ≤ Y * ∫ Ws, Mk c u y Ws k ∂νI := by
  have hM := Mk_moment hs hY hn (c := c) (u := u) k hk.le
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Mk c u y Ws k * Phi c u y Ws k)
    (g := fun Ws => Y * Mk c u y Ws k) ((Mk_meas hs k).mul (Phi_meas hs k))
    (fun Ws => mul_nonneg (ms_nonneg _) (ms_nonneg _)) (fun Ws => mul_nonneg hY (ms_nonneg _))
    (hM.1.const_mul _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      exact (msy_integrable hs k hk Ws _).const_mul _)
    (fun Ws => by
      simp only [Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      rw [integral_const_mul, hs.hmean k hk Ws]
      have := hs.fY (ms (gstream c u y Ws k))
      have := ms_nonneg (gstream c u y Ws k)
      unfold Mk
      nlinarith)
  simpa [integral_const_mul] using this

include hs hY in
lemma Aterm_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Aterm c u y Ws k ^ 2) νI ∧ ∫ Ws, Aterm c u y Ws k ^ 2 ∂νI
      ≤ (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) / n := by
  obtain ⟨hMI, hME⟩ := Mk_moment hs hY hn (c := c) (u := u) k hk.le
  obtain ⟨hPI, hPE⟩ := MkPhi_moment hs hY hn (c := c) (u := u) hk
  obtain ⟨hQI, hQE⟩ := Phi_sq_moment hs (c := c) (u := u) hk
  have hg : Integrable (fun Ws => (4 * c ^ 2 * (Mk c u y Ws k * Phi c u y Ws k)
      + 2 * c ^ 4 * Phi c u y Ws k ^ 2) / n) νI :=
    ((hPI.const_mul _).fun_add (hQI.const_mul _)).div_const _
  have := moment_le (⟨k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Aterm c u y Ws k ^ 2)
    (g := fun Ws => (4 * c ^ 2 * (Mk c u y Ws k * Phi c u y Ws k) + 2 * c ^ 4 * Phi c u y Ws k ^ 2) / n)
    ((Aterm_meas hs).pow_const 2) (fun Ws => sq_nonneg _)
    (fun Ws => by
      have := mul_nonneg (ms_nonneg (gstream c u y Ws k)) (ms_nonneg (y k Ws (gstream c u y Ws k)))
      unfold Mk Phi
      positivity)
    hg
    (fun Ws => by
      simp only [Aterm_setBlk hs.reg hk hn]
      exact integrable_rowA_sq _ _ _)
    (fun Ws => by
      simp only [Aterm_setBlk hs.reg hk hn]
      rw [integral_rowA_sq hn]
      refine le_of_eq ?_
      simp only [Mk, Phi]
      ring)
  refine ⟨this.1, this.2.trans ?_⟩
  rw [integral_div, integral_add (hPI.const_mul _) (hQI.const_mul _), integral_const_mul, integral_const_mul]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  refine div_le_div_of_nonneg_right ?_ hn'.le
  have h1 : 4 * c ^ 2 * ∫ Ws, Mk c u y Ws k * Phi c u y Ws k ∂νI ≤ 4 * c ^ 2 * (Y * (ms u + k * (c ^ 2 * Y))) :=
    mul_le_mul_of_nonneg_left (hPE.trans (mul_le_mul_of_nonneg_left hME hY)) (by positivity)
  nlinarith [mul_le_mul_of_nonneg_left hQE (by positivity : 0 ≤ 2 * c ^ 4)]

variable (hCv : 0 ≤ Cv)

include hs hCv in
lemma Bterm_moment (hn : 0 < n) {k : ℕ} (hk : k < L) :
    Integrable (fun Ws => Bterm F c u y Ws k ^ 2) νI ∧ ∫ Ws, Bterm F c u y Ws k ^ 2 ∂νI ≤ Cv / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have := moment_le (⟨L + k, by omega⟩ : Fin (2 * L)) (f := fun Ws => Bterm F c u y Ws k ^ 2) (g := fun _ => Cv / n)
    ((Bterm_meas hs k).pow_const 2) (fun Ws => sq_nonneg _) (fun _ => by positivity) (integrable_const _)
    (fun Ws => by
      have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k ^ 2
          = (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 := fun Z => by
        simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
        rfl
      simp only [e]
      have hm : Measurable fun Z : Fin n × Fin n → ℝ =>
          (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 :=
        ((msy_meas hs k hk Ws _).sub measurable_const).pow_const 2
      refine (((hs.hint k hk Ws (gstream c u y Ws k)).const_mul 2).fun_add
        (integrable_const (2 * F (ms (gstream c u y Ws k)) ^ 2))).mono' hm.aestronglyMeasurable
        (Filter.Eventually.of_forall fun Z => ?_)
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      nlinarith [sq_nonneg (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k))
        + F (ms (gstream c u y Ws k)))])
    (fun Ws => by
      have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k ^ 2
          = (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k))) ^ 2 := fun Z => by
        simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
        rfl
      simp only [e]
      exact hs.hvar k hk Ws _)
  simpa using this


include hs in
lemma Aterm_det {k : ℕ} (hk : k < L) : Det (kn L n (k + 1) (k + 1)) fun Ws => Aterm c u y Ws k := by
  intro Ws Ws' hW
  have hg := gs_det' (c := c) (u := u) hs.reg k hk.le Ws Ws' fun p hp =>
    hW p (kn_mono (Nat.le_succ k) (Nat.le_succ k) hp)
  have hb := bvec_det' hs.reg hk hW hg
  have hy' : y k Ws (gstream c u y Ws' k) = y k Ws' (gstream c u y Ws' k) :=
    hs.reg.causal k Ws Ws' _ fun p hp => hW p (by
      simp only [kn, Set.mem_ofPred_eq]
      omega)
  simp only [Aterm, xcross, Msb, Phi, hg, hb, hy']

include hs in
lemma Bterm_det {k : ℕ} (hk : k < L) : Det (kn L n k (k + 1)) fun Ws => Bterm F c u y Ws k := by
  intro Ws Ws' hW
  have hg := gs_det' (c := c) (u := u) hs.reg k hk.le Ws Ws' fun p hp =>
    hW p (kn_mono le_rfl (Nat.le_succ k) hp)
  have hy' : y k Ws (gstream c u y Ws' k) = y k Ws' (gstream c u y Ws' k) :=
    hs.reg.causal k Ws Ws' _ fun p hp => hW p (by
      simp only [kn, Set.mem_ofPred_eq]
      omega)
  simp only [Bterm, Phi, Mk, hg, hy']

include hs hY in
lemma Aterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Aterm c u y Ws k) 2 νI :=
  (memLp_two_iff_integrable_sq (Aterm_meas hs).aestronglyMeasurable).2 (Aterm_moment hs hY hn hk).1

include hs hCv in
lemma Bterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Bterm F c u y Ws k) 2 νI :=
  (memLp_two_iff_integrable_sq (Bterm_meas hs k).aestronglyMeasurable).2 (Bterm_moment hs hCv hn hk).1

include hs hY in
/-- A_k is orthogonal to every L² function of the blocks < k and the side blocks ≤ L + k. -/
lemma Aterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k (k + 1)) G) (hG : MemLp G 2 νI) :
    ∫ Ws, Aterm c u y Ws k * G Ws ∂νI = 0 := by
  refine cond_orth (⟨k, by omega⟩ : Fin (2 * L)) ((Aterm_memLp hs hY hn hk).integrable_mul hG)
    (fun Ws Z => hGd _ _ (setBlk_agree Z fun p hp h => ?_)) (fun Ws => ?_)
  · simp only [kn, Set.mem_ofPred_eq] at hp
    have : (p.1 : ℕ) = k := by rw [h]
    omega
  · simp only [Aterm_setBlk hs.reg hk hn]
    exact integral_rowA _ _ _

include hs hCv in
/-- B_k is orthogonal to every L² function of the blocks < k and the side blocks < L + k. -/
lemma Bterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k k) G) (hG : MemLp G 2 νI) :
    ∫ Ws, Bterm F c u y Ws k * G Ws ∂νI = 0 := by
  refine cond_orth (⟨L + k, by omega⟩ : Fin (2 * L)) ((Bterm_memLp hs hCv hn hk).integrable_mul hG)
    (fun Ws Z => hGd _ _ (setBlk_agree Z fun p hp h => ?_)) (fun Ws => ?_)
  · simp only [kn, Set.mem_ofPred_eq] at hp
    have : (p.1 : ℕ) = L + k := by rw [h]
    omega
  · have e : ∀ Z, Bterm F c u y (setBlk Ws ⟨L + k, by omega⟩ Z) k
        = ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) (gstream c u y Ws k)) - F (ms (gstream c u y Ws k)) := fun Z => by
      simp only [Bterm, Phi_setBlk_side hs.reg hk, Mk_setBlk_side hs.reg hk]
      rfl
    simp only [e]
    rw [integral_sub (msy_integrable hs k hk Ws _) (integrable_const _), hs.hmean k hk Ws]
    simp


/-- The increment D_k = A_k + c² B_k of ms(x_{k+1}) − ms(x_k) − c² F(ms x_k). -/
def Dterm (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (k : ℕ) : ℝ := Aterm c u y Ws k + c ^ 2 * Bterm F c u y Ws k

/-- N_l = Σ_{k<l} D_k. -/
def Nsum (F : ℝ → ℝ) (c : ℝ) (u : Fin n → ℝ) (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (Ws : Idx (2 * L) n → ℝ) (l : ℕ) : ℝ := ∑ k ∈ Finset.range l, Dterm F c u y Ws k

include hs in
lemma Dterm_meas {k : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws k :=
  (Aterm_meas hs).add (measurable_const.mul (Bterm_meas hs k))

include hs in
lemma Dterm_det {k : ℕ} (hk : k < L) : Det (kn L n (k + 1) (k + 1)) fun Ws => Dterm F c u y Ws k := fun Ws Ws' hW => by
  simp only [Dterm, Aterm_det hs hk Ws Ws' hW,
    Bterm_det (F := F) hs hk Ws Ws' fun p hp => hW p (kn_mono (Nat.le_succ k) le_rfl hp)]

include hs hY hCv in
lemma Dterm_memLp (hn : 0 < n) {k : ℕ} (hk : k < L) : MemLp (fun Ws => Dterm F c u y Ws k) 2 νI :=
  (Aterm_memLp hs hY hn hk (c := c) (u := u)).add ((Bterm_memLp hs hCv hn hk (c := c) (u := u)).const_mul _)

include hs hY hCv in
lemma Dterm_orth (hn : 0 < n) {k : ℕ} (hk : k < L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n k k) G) (hG : MemLp G 2 νI) : ∫ Ws, Dterm F c u y Ws k * G Ws ∂νI = 0 := by
  have h1 := Aterm_orth hs hY hn hk (c := c) (u := u) (hGd.mono (kn_mono le_rfl (Nat.le_succ k))) hG
  have h2 := Bterm_orth hs hCv hn hk (c := c) (u := u) hGd hG
  have i1 : Integrable (fun Ws => Aterm c u y Ws k * G Ws) νI :=
    (Aterm_memLp hs hY hn hk (c := c) (u := u)).integrable_mul hG
  have i2 : Integrable (fun Ws => c ^ 2 * Bterm F c u y Ws k * G Ws) νI :=
    ((Bterm_memLp hs hCv hn hk (c := c) (u := u)).const_mul (c ^ 2)).integrable_mul hG
  simp only [Dterm, add_mul]
  rw [integral_add i1 i2]
  have : ∫ Ws, c ^ 2 * Bterm F c u y Ws k * G Ws ∂νI = c ^ 2 * ∫ Ws, Bterm F c u y Ws k * G Ws ∂νI := by
    rw [← integral_const_mul]
    exact integral_congr_ae (Filter.Eventually.of_forall fun Ws => by ring)
  rw [h1, this, h2]
  simp

include hs hY hCv in
lemma Dterm_sq (hn : 0 < n) {k : ℕ} (hk : k < L) :
    ∫ Ws, Dterm F c u y Ws k ^ 2 ∂νI ≤
      ((4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) + c ^ 4 * Cv) / n := by
  obtain ⟨iA, hA⟩ := Aterm_moment hs hY hn (c := c) (u := u) hk
  obtain ⟨iB, hB⟩ := Bterm_moment hs hCv hn (c := c) (u := u) hk
  have hAB := Aterm_orth hs hY hn hk (c := c) (u := u) (G := fun Ws => Bterm F c u y Ws k)
    (Bterm_det hs hk) (Bterm_memLp hs hCv hn hk (c := c) (u := u))
  have iAB : Integrable (fun Ws => Aterm c u y Ws k * Bterm F c u y Ws k) νI :=
    (Aterm_memLp hs hY hn hk (c := c) (u := u)).integrable_mul (Bterm_memLp hs hCv hn hk (c := c) (u := u))
  have e : ∀ Ws, Dterm F c u y Ws k ^ 2 = Aterm c u y Ws k ^ 2 + (2 * c ^ 2) * (Aterm c u y Ws k * Bterm F c u y Ws k)
      + c ^ 4 * Bterm F c u y Ws k ^ 2 := fun Ws => by
    simp only [Dterm]
    ring
  simp only [e]
  rw [integral_add (iA.fun_add (iAB.const_mul _)) (iB.const_mul _), integral_add iA (iAB.const_mul _),
    integral_const_mul, integral_const_mul, hAB]
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have : c ^ 4 * ∫ Ws, Bterm F c u y Ws k ^ 2 ∂νI ≤ c ^ 4 * (Cv / n) :=
    mul_le_mul_of_nonneg_left hB (by positivity)
  have e2 : (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n
      = (4 * c ^ 2 * Y * (ms u + k * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) / n + c ^ 4 * (Cv / n) := by
    field_simp
  rw [e2]
  linarith


include hs in
lemma Nsum_meas {l : ℕ} : Measurable fun Ws : Idx (2 * L) n → ℝ => Nsum F c u y Ws l :=
  Finset.measurable_sum _ fun _ _ => Dterm_meas hs

include hs in
lemma Nsum_det {l : ℕ} (hl : l ≤ L) : Det (kn L n l l) fun Ws => Nsum F c u y Ws l := fun w w' hw =>
  Finset.sum_congr rfl fun k hk => by
    have hk' := Finset.mem_range.1 hk
    exact Dterm_det hs (lt_of_lt_of_le hk' hl) w w' fun p hp => hw p (kn_mono hk' hk' hp)

include hs hY hCv in
lemma Nsum_memLp (hn : 0 < n) {l : ℕ} (hl : l ≤ L) : MemLp (fun Ws => Nsum F c u y Ws l) 2 νI :=
  memLp_finsetSum (f := fun k (Ws : Idx (2 * L) n → ℝ) => Dterm F c u y Ws k) _ fun _ hk =>
    Dterm_memLp hs hY hCv hn (lt_of_lt_of_le (Finset.mem_range.1 hk) hl)

include hs hY hCv in
/-- The increments of N are orthogonal to every L² function of the coordinates revealed before step l. -/
lemma Nsum_orth (hn : 0 < n) {l : ℕ} (hl : l ≤ L) {G : (Idx (2 * L) n → ℝ) → ℝ}
    (hGd : Det (kn L n l l) G) (hG : MemLp G 2 νI) :
    ∫ Ws, (Nsum F c u y Ws L - Nsum F c u y Ws l) * G Ws ∂νI = 0 := by
  have e : ∀ Ws : Idx (2 * L) n → ℝ, Nsum F c u y Ws L - Nsum F c u y Ws l
      = ∑ k ∈ Finset.Ico l L, Dterm F c u y Ws k := fun Ws =>
    (Finset.sum_Ico_eq_sub (fun k => Dterm F c u y Ws k) hl).symm
  simp_rw [e, Finset.sum_mul]
  rw [integral_finsetSum]
  · refine Finset.sum_eq_zero fun k hk => ?_
    have hk' := Finset.mem_Ico.1 hk
    exact Dterm_orth hs hY hCv hn hk'.2 (hGd.mono (kn_mono hk'.1 hk'.1)) hG
  · intro k hk
    have hk' := Finset.mem_Ico.1 hk
    exact (Dterm_memLp hs hY hCv hn hk'.2 (c := c) (u := u)).integrable_mul hG

include hs hY hCv in
/-- E N_l² ≤ l (4c²Y(ms u + L c²Y) + 2c⁴Y² + c⁴Cv)/n. -/
lemma Nsum_sq_le (hn : 0 < n) : ∀ l ≤ L, ∫ Ws, Nsum F c u y Ws l ^ 2 ∂νI
    ≤ l * ((4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n) := by
  intro l
  induction l with
  | zero => intro _; simp [Nsum]
  | succ l ih =>
    intro hl
    have hl' : l < L := by omega
    have hN := Nsum_memLp hs hY hCv hn hl'.le (c := c) (u := u)
    have hD := Dterm_memLp hs hY hCv hn hl' (c := c) (u := u)
    have e : ∀ Ws : Idx (2 * L) n → ℝ, Nsum F c u y Ws (l + 1) ^ 2 = Nsum F c u y Ws l ^ 2
        + 2 * (Dterm F c u y Ws l * Nsum F c u y Ws l) + Dterm F c u y Ws l ^ 2 := fun Ws => by
      rw [Nsum, Finset.sum_range_succ, ← Nsum]
      ring
    simp_rw [e]
    have i1 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Nsum F c u y Ws l ^ 2) νI := hN.integrable_sq
    have i2 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws l * Nsum F c u y Ws l) νI :=
      hD.integrable_mul hN
    have i3 : Integrable (fun Ws : Idx (2 * L) n → ℝ => Dterm F c u y Ws l ^ 2) νI := hD.integrable_sq
    rw [integral_add (i1.fun_add (i2.const_mul 2)) i3, integral_add i1 (i2.const_mul 2), integral_const_mul,
      Dterm_orth hs hY hCv hn hl' (Nsum_det hs hl'.le) hN]
    have h1 := Dterm_sq hs hY hCv hn hl' (c := c) (u := u)
    have hl'' : (l : ℝ) ≤ L := by exact_mod_cast hl'.le
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    have h2 : ((4 * c ^ 2 * Y * (ms u + l * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2) + c ^ 4 * Cv) / n
        ≤ (4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n := by
      refine div_le_div_of_nonneg_right ?_ hn'.le
      have : 0 ≤ c ^ 2 * Y := by positivity
      nlinarith [mul_le_mul_of_nonneg_right hl'' this, mul_nonneg (mul_nonneg (by positivity : (0:ℝ) ≤ 4 * c ^ 2) hY)
        (mul_nonneg (sub_nonneg.2 hl'') this)]
    push_cast
    nlinarith [ih hl'.le]


include hs hY hCv in
/-- Kolmogorov for the martingale of the mean-square deviations: P(∃ l ≤ L, t ≤ |N_l|) ≤ bracket/(n t²). -/
lemma Nsum_tail (hn : 0 < n) {t : ℝ} (ht : 0 < t) :
    νI {Ws | ∃ l ≤ L, t ≤ |Nsum F c u y Ws l|} ≤ ENNReal.ofReal ((4 * c ^ 2 * L * Y * (ms u + c ^ 2 * L * Y)
      + 2 * c ^ 4 * L * Y ^ 2 + c ^ 4 * L * Cv) / (n * t ^ 2)) := by
  have hK := kolmogorov_orth (fun l => kn L n l l) (fun l Ws => Nsum F c u y Ws l) L
    (fun j l hjl _ => kn_mono hjl hjl) (fun l _ => Nsum_meas hs) (fun l hl => Nsum_det hs hl)
    (fun l hl => Nsum_memLp hs hY hCv hn hl) (fun l hl G hGd _ hG => Nsum_orth hs hY hCv hn hl hGd hG) ht
  refine hK.trans (ENNReal.ofReal_le_ofReal ?_)
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  calc _ ≤ (L * ((4 * c ^ 2 * Y * (ms u + L * (c ^ 2 * Y)) + 2 * c ^ 4 * Y ^ 2 + c ^ 4 * Cv) / n)) / t ^ 2 :=
        div_le_div_of_nonneg_right (Nsum_sq_le hs hY hCv hn L le_rfl) (sq_nonneg t)
    _ = _ := by
        field_simp

lemma Nsum_zero : Nsum F c u y Ws 0 = 0 := by simp [Nsum]

lemma Nsum_succ (l : ℕ) : Nsum F c u y Ws (l + 1) - Nsum F c u y Ws l = Dterm F c u y Ws l := by
  simp [Nsum, Finset.sum_range_succ]

end Moments


section Main

/-- Mean square of the pre-norm-type stream at init on the joint width-depth ray (generic form): with c² L fixed, the
    deviation of ms(x_l) from the Euler iterates q_l of q' = c² F(q) exceeds e^{c²LΛ} t on the event that ms(x_l) stays
    above m only with probability O(1/(n t²)), uniformly in L (engine: forward α = ½ stream reading of
    `Rules.PreNorm.valsHalf`, order-independent width-depth limit). -/
theorem stream_ms_init_limit (hn : 0 < n) {c Y Cv Λ m t : ℝ} (ht : 0 < t) (hY : 0 ≤ Y) (hCv : 0 ≤ Cv) (hΛ : 0 ≤ Λ)
    (u : Fin n → ℝ) (hmu : m ≤ ms u) (F : ℝ → ℝ) (hFm : Measurable F) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m))
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hym : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2))
    (hyc : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, ((p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k)) →
      Ws p = Ws' p) → y k Ws x = y k Ws' x)
    (hint : ∀ k (hk : k < L) Ws x, Integrable
      (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2) (stdG (Fin n × Fin n)))
    (hmean : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ∂(stdG (Fin n × Fin n)) = F (ms x))
    (hvar : ∀ k (hk : k < L) Ws x,
      ∫ Z, (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - F (ms x)) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Cv / n)
    (hsq : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Y ^ 2) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L,
        Real.exp (c ^ 2 * L * Λ) * t < |ms (gstream c u y Ws l) - qseq c F (ms u) l|}
      ≤ ENNReal.ofReal ((4 * c ^ 2 * L * Y * (ms u + c ^ 2 * L * Y) + 2 * c ^ 4 * L * Y ^ 2
            + c ^ 4 * L * Cv) / (n * t ^ 2))
        + matsLaw (2 * L) n {Ws | ∃ l ≤ L, ms (gstream c u y Ws l) < m} := by
  have hs : Side Y Cv F y := ⟨⟨hym, hyc⟩, hFm, hF0, hFY, hint, hmean, hvar, hsq⟩
  have hT := Nsum_tail hs hY hCv hn (c := c) (u := u) ht
  have hsub : {Ws : Idx (2 * L) n → ℝ | ∃ l ≤ L,
        Real.exp (c ^ 2 * L * Λ) * t < |ms (gstream c u y Ws l) - qseq c F (ms u) l|}
      ⊆ {Ws | ∃ l ≤ L, t ≤ |Nsum F c u y Ws l|} ∪ {Ws | ∃ l ≤ L, ms (gstream c u y Ws l) < m} := by
    rintro Ws ⟨l, hl, hlt⟩
    by_contra hcon
    simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_exists, not_and, not_le, not_lt] at hcon
    obtain ⟨h1, h2⟩ := hcon
    have hb := path_gronwall (Ms := fun k => ms (gstream c u y Ws k)) (N := fun k => Nsum F c u y Ws k) (c := c)
      (T := t) hΛ hFL hF0 hmu (fun k => by
        rw [Nsum_succ]
        exact Mk_succ F Ws k) Nsum_zero l (fun k hk => h2 k (by omega)) (fun i hi => (h1 i (by omega)).le)
    have := mul_le_mul_of_nonneg_right (pow_le_exp_LΛ (c := c) (L := L) hΛ hl) ht.le
    exact absurd hlt (not_lt.2 (hb.1.trans this))
  exact (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add hT le_rfl))

/-- The same without the event term: if the Gronwall factor times t is below the gap ms u − m, ms(x_l) cannot
    leave [m, ∞) before the martingale N does. -/
theorem stream_ms_init_limit_gap (hn : 0 < n) {c Y Cv Λ m t : ℝ} (ht : 0 < t) (hY : 0 ≤ Y) (hCv : 0 ≤ Cv)
    (hΛ : 0 ≤ Λ) (u : Fin n → ℝ) (hgap : Real.exp (c ^ 2 * L * Λ) * t < ms u - m) (F : ℝ → ℝ)
    (hFm : Measurable F) (hF0 : ∀ M, 0 ≤ F M) (hFY : ∀ M, F M ≤ Y)
    (hFL : LipschitzOnWith (Real.toNNReal Λ) F (Set.Ici m))
    (y : ℕ → (Idx (2 * L) n → ℝ) → (Fin n → ℝ) → Fin n → ℝ)
    (hym : ∀ k, Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => y k p.1 p.2))
    (hyc : ∀ k Ws Ws' x, (∀ p : Idx (2 * L) n, ((p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k)) →
      Ws p = Ws' p) → y k Ws x = y k Ws' x)
    (hint : ∀ k (hk : k < L) Ws x, Integrable
      (fun Z => ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2) (stdG (Fin n × Fin n)))
    (hmean : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ∂(stdG (Fin n × Fin n)) = F (ms x))
    (hvar : ∀ k (hk : k < L) Ws x,
      ∫ Z, (ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) - F (ms x)) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Cv / n)
    (hsq : ∀ k (hk : k < L) Ws x,
      ∫ Z, ms (y k (setBlk Ws ⟨L + k, by omega⟩ Z) x) ^ 2 ∂(stdG (Fin n × Fin n)) ≤ Y ^ 2) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L,
        Real.exp (c ^ 2 * L * Λ) * t < |ms (gstream c u y Ws l) - qseq c F (ms u) l|}
      ≤ ENNReal.ofReal ((4 * c ^ 2 * L * Y * (ms u + c ^ 2 * L * Y) + 2 * c ^ 4 * L * Y ^ 2
            + c ^ 4 * L * Cv) / (n * t ^ 2)) := by
  have hs : Side Y Cv F y := ⟨⟨hym, hyc⟩, hFm, hF0, hFY, hint, hmean, hvar, hsq⟩
  refine (measure_mono ?_).trans (Nsum_tail hs hY hCv hn (c := c) (u := u) ht)
  rintro Ws ⟨l, hl, hlt⟩
  by_contra hcon
  simp only [Set.mem_ofPred_eq, not_exists, not_and, not_le] at hcon
  have hb := path_boot (Ms := fun k => ms (gstream c u y Ws k)) (N := fun k => Nsum F c u y Ws k) (c := c)
    (T := t) hΛ hFL hF0 (fun k => by
      rw [Nsum_succ]
      exact Mk_succ F Ws k) Nsum_zero (fun i hi => (hcon i hi).le) hgap l hl
  exact absurd hlt (not_lt.2 hb.2)

end Main

end Core

section ReluMoments

variable (σ : NNReal)

lemma relu_sq_le (z : ℝ) : Ops.relu z ^ 2 ≤ z ^ 2 := by
  simp only [Ops.relu_real]
  rcases le_total z 0 with h | h
  · rw [max_eq_right h]
    nlinarith [sq_nonneg z]
  · rw [max_eq_left h]

lemma relu_pow_four_le (z : ℝ) : Ops.relu z ^ 4 ≤ z ^ 4 := by
  have := relu_sq_le z
  have h0 : 0 ≤ Ops.relu z ^ 2 := sq_nonneg _
  calc Ops.relu z ^ 4 = (Ops.relu z ^ 2) ^ 2 := by ring
    _ ≤ (z ^ 2) ^ 2 := by gcongr
    _ = z ^ 4 := by ring

lemma relu_pow_four_add (z : ℝ) : Ops.relu z ^ 4 + Ops.relu (-z) ^ 4 = z ^ 4 := by
  simp only [Ops.relu_real]
  rcases le_total 0 z with h | h
  · simp [max_eq_left h, max_eq_right (neg_nonpos.mpr h)]
  · simp [max_eq_right h, max_eq_left (neg_nonneg.mpr h)]
    ring

lemma integrable_relu_sq : Integrable (fun z : ℝ => Ops.relu z ^ 2) (gaussianReal 0 σ) :=
  (integrable_gauss_pow σ 2).mono' (measurable_relu.pow_const 2).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
      exact relu_sq_le z)

lemma integrable_relu_four : Integrable (fun z : ℝ => Ops.relu z ^ 4) (gaussianReal 0 σ) :=
  (integrable_gauss_pow σ 4).mono' (measurable_relu.pow_const 4).aestronglyMeasurable
    (Filter.Eventually.of_forall fun z => by
      rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
      exact relu_pow_four_le z)

lemma gauss_relu_four : ∫ z, Ops.relu z ^ 4 ∂gaussianReal 0 σ = 3 / 2 * (σ : ℝ) ^ 2 := by
  have hneg : ∫ z, Ops.relu (-z) ^ 4 ∂gaussianReal 0 σ = ∫ z, Ops.relu z ^ 4 ∂gaussianReal 0 σ := by
    have := integral_map (μ := gaussianReal 0 σ) (φ := fun z : ℝ => -z) (f := fun z : ℝ => Ops.relu z ^ 4)
      measurable_neg.aemeasurable (measurable_relu.pow_const 4).aestronglyMeasurable
    rw [gaussianReal_map_neg, neg_zero] at this
    exact this.symm
  have hneg' : Integrable (fun z : ℝ => Ops.relu (-z) ^ 4) (gaussianReal 0 σ) := by
    refine (integrable_gauss_pow σ 4).mono' ((measurable_relu.comp measurable_neg).pow_const 4).aestronglyMeasurable
      (Filter.Eventually.of_forall fun z => ?_)
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have := relu_pow_four_le (-z)
    rwa [neg_pow, show ((-1 : ℝ) ^ 4) = 1 by norm_num, one_mul] at this
  have hsum : ∫ z, (Ops.relu z ^ 4 + Ops.relu (-z) ^ 4) ∂gaussianReal 0 σ = 3 * (σ : ℝ) ^ 2 := by
    simp_rw [relu_pow_four_add]
    exact (integral_gauss_pow σ).2.2.2.2
  rw [integral_add (integrable_relu_four σ) hneg', hneg] at hsum
  linarith

end ReluMoments

section ReluRow

variable {n : ℕ}

local notation "ms" => Programs.Stab.ms
local notation "γn" => stdG (Fin n × Fin n)

/-- ms(relu(Z r/√n)). -/
def reluM (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) : ℝ := (∑ i, Ops.relu (rowg r Z i) ^ 2) / n

/-- relu(g)² − ms r/2, the centred row statistic of the relu branch. -/
def reluA (r : Fin n → ℝ) (g : ℝ) : ℝ := Ops.relu g ^ 2 - ms r / 2

lemma measurable_reluA (r : Fin n → ℝ) : Measurable (reluA r) := by
  unfold reluA
  exact (measurable_relu.pow_const 2).sub measurable_const

lemma integral_relu_row (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, Ops.relu (rowg r Z i) ^ 2 ∂γn = ms r / 2 := by
  rw [integral_rowg r i (φ := fun z => Ops.relu z ^ 2) (measurable_relu.pow_const 2), gaussian_relu_sq]
  simp only [coe_msN]
  ring

lemma integral_relu_row_four (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, Ops.relu (rowg r Z i) ^ 4 ∂γn = 3 / 2 * ms r ^ 2 := by
  rw [integral_rowg r i (φ := fun z => Ops.relu z ^ 4) (measurable_relu.pow_const 4), gauss_relu_four]
  simp only [coe_msN]

lemma integrable_relu_row (r : Fin n → ℝ) (i : Fin n) :
    Integrable (fun Z => Ops.relu (rowg r Z i) ^ 2) γn :=
  integrable_rowg r i (φ := fun z => Ops.relu z ^ 2) (measurable_relu.pow_const 2) (integrable_relu_sq _)

lemma integral_reluA (r : Fin n → ℝ) (i : Fin n) : ∫ Z, reluA r (rowg r Z i) ∂γn = 0 := by
  unfold reluA
  rw [integral_sub (integrable_relu_row r i) (integrable_const _), integral_relu_row r i]
  simp

lemma integrable_reluA_sq (r : Fin n → ℝ) (i : Fin n) :
    Integrable (fun Z => reluA r (rowg r Z i) ^ 2) γn := by
  refine integrable_rowg r i ((measurable_reluA r).pow_const 2) ?_
  have e : (fun z : ℝ => reluA r z ^ 2) = fun z => Ops.relu z ^ 4 - ms r * Ops.relu z ^ 2 + (ms r / 2) ^ 2 := by
    funext z
    unfold reluA
    ring
  rw [e]
  have h1 : Integrable (fun z : ℝ => Ops.relu z ^ 4 - ms r * Ops.relu z ^ 2) (gaussianReal 0 (msN r)) :=
    (integrable_relu_four _).sub ((integrable_relu_sq _).const_mul _)
  exact h1.fun_add (integrable_const _)

lemma integral_reluA_sq (r : Fin n → ℝ) (i : Fin n) :
    ∫ Z, reluA r (rowg r Z i) ^ 2 ∂γn = 5 / 4 * ms r ^ 2 := by
  have e : ∀ Z, reluA r (rowg r Z i) ^ 2
      = Ops.relu (rowg r Z i) ^ 4 - ms r * Ops.relu (rowg r Z i) ^ 2 + (ms r / 2) ^ 2 := fun Z => by
    unfold reluA
    ring
  simp only [e]
  have i4 : Integrable (fun Z => Ops.relu (rowg r Z i) ^ 4) γn :=
    integrable_rowg r i (φ := fun z => Ops.relu z ^ 4) (measurable_relu.pow_const 4) (integrable_relu_four _)
  have i5 : Integrable (fun Z => Ops.relu (rowg r Z i) ^ 4 - ms r * Ops.relu (rowg r Z i) ^ 2) γn :=
    i4.sub ((integrable_relu_row r i).const_mul _)
  rw [integral_add i5 (integrable_const _),
    integral_sub i4 ((integrable_relu_row r i).const_mul _), integral_const_mul, integral_relu_row r i,
    integral_relu_row_four r i]
  simp
  ring

lemma integral_reluA_cross (r : Fin n → ℝ) {i i' : Fin n} (h : i ≠ i') :
    ∫ Z, reluA r (rowg r Z i) * reluA r (rowg r Z i') ∂γn = 0 := by
  have hi := (indep_rowg r h).comp (measurable_reluA r) (measurable_reluA r)
  have := hi.integral_mul_eq_mul_integral
    ((measurable_reluA r).comp (measurable_rowg r i)).aestronglyMeasurable
    ((measurable_reluA r).comp (measurable_rowg r i')).aestronglyMeasurable
  simpa [Function.comp_def, integral_reluA] using this

lemma memLp_reluA (r : Fin n → ℝ) (i : Fin n) : MemLp (fun Z => reluA r (rowg r Z i)) 2 γn :=
  (memLp_two_iff_integrable_sq ((measurable_reluA r).comp (measurable_rowg r i)).aestronglyMeasurable).2
    (integrable_reluA_sq r i)

lemma reluM_sub (hn : 0 < n) (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) :
    reluM r Z - ms r / 2 = (∑ i, reluA r (rowg r Z i)) / n := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  unfold reluM reluA
  rw [Finset.sum_sub_distrib]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

lemma integrable_reluM (r : Fin n → ℝ) : Integrable (reluM r) γn :=
  (integrable_finsetSum _ fun i _ => integrable_relu_row r i).div_const _

/-- E ms(relu(Z r/√n)) = ms r / 2. -/
lemma integral_reluM (hn : 0 < n) (r : Fin n → ℝ) : ∫ Z, reluM r Z ∂γn = ms r / 2 := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  unfold reluM
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_relu_row r i]
  simp only [integral_relu_row r, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- Var ms(relu(Z r/√n)) = 5 (ms r)²/(4n). -/
lemma integral_reluM_var (hn : 0 < n) (r : Fin n → ℝ) :
    ∫ Z, (reluM r Z - ms r / 2) ^ 2 ∂γn = 5 / 4 * ms r ^ 2 / n := by
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hQ : ∀ i i', Integrable (fun Z => reluA r (rowg r Z i) * reluA r (rowg r Z i')) γn := fun i i' =>
    (memLp_reluA r i).integrable_mul (memLp_reluA r i')
  have e : ∀ Z, (reluM r Z - ms r / 2) ^ 2
      = (∑ i, ∑ i', reluA r (rowg r Z i) * reluA r (rowg r Z i')) / n ^ 2 := fun Z => by
    rw [reluM_sub hn, div_pow, sq, Finset.sum_mul_sum]
  simp_rw [e]
  rw [integral_div, integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => hQ i i']
  have h1 : ∀ i, ∫ Z, ∑ i', reluA r (rowg r Z i) * reluA r (rowg r Z i') ∂γn = 5 / 4 * ms r ^ 2 := by
    intro i
    rw [integral_finsetSum _ fun i' _ => hQ i i', Finset.sum_eq_single i]
    · rw [← integral_reluA_sq r i]
      exact integral_congr_ae (Filter.Eventually.of_forall fun Z => (sq _).symm)
    · intro i' _ hi'
      exact integral_reluA_cross r (Ne.symm hi')
    · simp
  simp only [h1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

lemma integrable_reluM_var (hn : 0 < n) (r : Fin n → ℝ) :
    Integrable (fun Z => (reluM r Z - ms r / 2) ^ 2) γn := by
  have : MemLp (fun Z => reluM r Z - ms r / 2) 2 γn := by
    have h := (memLp_finsetSum (f := fun i (Z : Fin n × Fin n → ℝ) => reluA r (rowg r Z i)) Finset.univ
      fun i _ => memLp_reluA r i).const_mul (1 / (n : ℝ))
    refine h.ae_eq (Filter.Eventually.of_forall fun Z => ?_)
    simp only [reluM_sub hn, one_div, inv_mul_eq_div]
  exact this.integrable_sq

lemma reluM_sq_eq (r : Fin n → ℝ) (Z : Fin n × Fin n → ℝ) :
    reluM r Z ^ 2 = (reluM r Z - ms r / 2) ^ 2 + ms r * reluM r Z - (ms r / 2) ^ 2 := by ring

lemma integrable_reluM_sq (hn : 0 < n) (r : Fin n → ℝ) : Integrable (fun Z => reluM r Z ^ 2) γn := by
  simp only [reluM_sq_eq]
  exact ((integrable_reluM_var hn r).fun_add ((integrable_reluM r).const_mul _)).sub (integrable_const _)

lemma integral_reluM_sq (hn : 0 < n) (r : Fin n → ℝ) :
    ∫ Z, reluM r Z ^ 2 ∂γn = 5 / 4 * ms r ^ 2 / n + ms r ^ 2 / 4 := by
  simp only [reluM_sq_eq]
  have i1 : Integrable (fun Z => (reluM r Z - ms r / 2) ^ 2 + ms r * reluM r Z) γn :=
    (integrable_reluM_var hn r).fun_add ((integrable_reluM r).const_mul _)
  have i2 : Integrable (fun Z => ms r * reluM r Z) γn := (integrable_reluM r).const_mul _
  rw [integral_sub i1 (integrable_const _), integral_add (integrable_reluM_var hn r) i2, integral_reluM_var hn r,
    integral_const_mul, integral_reluM hn r]
  simp
  ring

end ReluRow

section Instance

variable {L n : ℕ}

local notation "ms" => Programs.Stab.ms

/-- The drift of the relu block on rmsnorm_ε: F(M) = M⁺ / (2 (M⁺ + ε)). -/
def reluF (ε M : ℝ) : ℝ := max M 0 / (2 * (max M 0 + ε))

lemma reluF_nonneg {ε : ℝ} (hε : 0 ≤ ε) (M : ℝ) : 0 ≤ reluF ε M := by
  unfold reluF
  have := le_max_right M 0
  positivity

lemma reluF_le {ε : ℝ} (hε : 0 ≤ ε) (M : ℝ) : reluF ε M ≤ 1 / 2 := by
  unfold reluF
  have h0 := le_max_right M 0
  rcases h0.eq_or_lt with h | h
  · rw [← h]
    simp
  · rw [div_le_iff₀ (by positivity)]
    linarith

lemma measurable_reluF (ε : ℝ) : Measurable (reluF ε) := by
  unfold reluF
  exact (measurable_id.max measurable_const).div ((measurable_id.max measurable_const).add_const ε |>.const_mul 2)

lemma reluF_lip {ε m : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) :
    LipschitzOnWith (Real.toNNReal (1 / (8 * m))) (reluF ε) (Set.Ici m) := by
  refine LipschitzOnWith.of_dist_le_mul fun a ha b hb => ?_
  have ha' : m ≤ a := ha
  have hb' : m ≤ b := hb
  rw [Real.coe_toNNReal _ (by positivity), Real.dist_eq, Real.dist_eq]
  simp only [reluF, max_eq_left (hm.le.trans ha'), max_eq_left (hm.le.trans hb')]
  have hA : 0 < a + ε := by linarith
  have hB : 0 < b + ε := by linarith
  have e : a / (2 * (a + ε)) - b / (2 * (b + ε)) = ε * (a - b) / (2 * ((a + ε) * (b + ε))) := by
    field_simp
    ring
  rw [e, abs_div, abs_mul, abs_of_nonneg hε, abs_of_pos (by positivity : 0 < 2 * ((a + ε) * (b + ε)))]
  rw [div_le_iff₀ (by positivity)]
  have h4 : 4 * m * ε ≤ (a + ε) * (b + ε) := by
    have h1 : (m + ε) * (m + ε) ≤ (a + ε) * (b + ε) := mul_le_mul (by linarith) (by linarith) (by linarith) hA.le
    nlinarith [sq_nonneg (m - ε)]
  have h5 := mul_le_mul_of_nonneg_right (by linarith : 8 * m * ε ≤ 2 * ((a + ε) * (b + ε))) (abs_nonneg (a - b))
  calc ε * |a - b| = 1 / (8 * m) * (8 * m * ε * |a - b|) := by field_simp
    _ ≤ 1 / (8 * m) * (2 * ((a + ε) * (b + ε)) * |a - b|) := by gcongr
    _ = _ := by ring

lemma ms_rmsnorm {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : ms (Ops.rmsnorm ε x) = ms x / (ms x + ε) := by
  have h0 : 0 ≤ ms x + ε := add_nonneg (ms_nonneg x) hε
  have e : ∀ i, Ops.rmsnorm ε x i = x i / Real.sqrt (ms x + ε) := fun i => by
    rw [Ops.rmsnorm_apply, Ops.meanSquare_eq]
    rfl
  have h1 : ms (Ops.rmsnorm ε x) = (∑ i, x i ^ 2 / (ms x + ε)) / n := by
    show (∑ i, Ops.rmsnorm ε x i ^ 2) / n = _
    simp only [e, div_pow, Real.sq_sqrt h0]
  rw [h1, ← Finset.sum_div, div_div, mul_comm, ← div_div]
  rfl

lemma ms_rmsnorm_le {ε : ℝ} (hε : 0 ≤ ε) (hn : 0 < n) (x : Fin n → ℝ) : ms (Ops.rmsnorm ε x) ≤ 1 := by
  have := sum_rmsnorm_sq_le hn hε x
  unfold Programs.Stab.ms
  rw [div_le_one (by exact_mod_cast hn)]
  exact this

/-- F(ms x) = ms(rmsnorm_ε x)/2. -/
lemma reluF_ms {ε : ℝ} (hε : 0 ≤ ε) (x : Fin n → ℝ) : reluF ε (ms x) = ms (Ops.rmsnorm ε x) / 2 := by
  rw [ms_rmsnorm hε, reluF, max_eq_left (ms_nonneg x)]
  rw [div_div, mul_comm, ← div_div]

lemma yRaw_setBlk (ε : ℝ) {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ) (x : Fin n → ℝ) :
    yRaw ε k (setBlk Ws ⟨L + k, by omega⟩ Z) x = fun i => Ops.relu (rowg (Ops.rmsnorm ε x) Z i) := by
  funext i
  have hw : ∀ i j, wOf (setBlk Ws ⟨L + k, by omega⟩ Z) (L + k) i j = Z (i, j) := fun i j => by
    simp [wOf, show L + k < 2 * L by omega, Programs.blk, setBlk]
  simp only [yRaw, Ops.relu_real, Ops.linear_apply, hw, rowg]

lemma ms_yRaw_setBlk (ε : ℝ) {k : ℕ} (hk : k < L) (Ws : Idx (2 * L) n → ℝ) (Z : Fin n × Fin n → ℝ)
    (x : Fin n → ℝ) : ms (yRaw ε k (setBlk Ws ⟨L + k, by omega⟩ Z) x) = reluM (Ops.rmsnorm ε x) Z := by
  rw [yRaw_setBlk ε hk]
  rfl

lemma yRaw_meas (ε : ℝ) (k : ℕ) :
    Measurable (fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => yRaw ε k p.1 p.2) := by
  have hw : ∀ i j, Measurable fun p : (Idx (2 * L) n → ℝ) × (Fin n → ℝ) => wOf p.1 (L + k) i j :=
    fun i j => (wOf_meas i j).comp measurable_fst
  refine measurable_pi_iff.2 fun i => ?_
  simp only [yRaw, Ops.relu_real, Ops.linear_apply, Ops.rmsnorm_apply, Ops.meanSquare_eq]
  fun_prop

lemma yRaw_causal (ε : ℝ) (k : ℕ) (Ws Ws' : Idx (2 * L) n → ℝ) (x : Fin n → ℝ)
    (h : ∀ p : Idx (2 * L) n, (p.1 : ℕ) < k ∨ (L ≤ (p.1 : ℕ) ∧ (p.1 : ℕ) ≤ L + k) → Ws p = Ws' p) :
    yRaw ε k Ws x = yRaw ε k Ws' x := by
  have hw : wOf Ws (L + k) = wOf Ws' (L + k) := by
    funext i j
    by_cases hk : L + k < 2 * L
    · simp only [wOf, hk, dite_true, Programs.blk]
      exact h _ (Or.inr ⟨by simp, by simp⟩)
    · simp [wOf, hk]
  unfold yRaw
  rw [hw]

/-- The relu ∘ W_a ∘ rmsnorm_ε branch satisfies the side hypotheses of the generic init limit, with
    F = `reluF ε`, Y = 1 (n ≥ 2) and C_v = 5/4. -/
theorem two_matrix_init_limit (hn : 2 ≤ n) {ε c m t : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (ht : 0 < t)
    (u : Fin n → ℝ) (hgap : Real.exp (c ^ 2 * L * (1 / (8 * m))) * t < ms u - m) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, Real.exp (c ^ 2 * L * (1 / (8 * m))) * t
        < |ms (gstream c u (yRaw ε) Ws l) - qseq c (reluF ε) (ms u) l|}
      ≤ ENNReal.ofReal ((4 * c ^ 2 * L * (ms u + c ^ 2 * L) + 2 * c ^ 4 * L + 5 / 4 * c ^ 4 * L) / (n * t ^ 2)) := by
  have hn0 : 0 < n := by omega
  have hn' : (2 : ℝ) ≤ n := by exact_mod_cast hn
  have h := stream_ms_init_limit_gap hn0 (c := c) (Y := 1) (Cv := 5 / 4) (Λ := 1 / (8 * m)) (m := m) (t := t) ht
    zero_le_one (by norm_num) (by positivity) u hgap (reluF ε) (measurable_reluF ε) (reluF_nonneg hε) (fun M => (reluF_le hε M).trans (by norm_num))
    (reluF_lip hε hm) (yRaw ε) (yRaw_meas ε) (yRaw_causal ε)
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      exact integrable_reluM_sq hn0 _)
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [integral_reluM hn0, reluF_ms hε])
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [reluF_ms hε, integral_reluM_var hn0]
      have h1 := ms_rmsnorm_le hε hn0 x
      have h2 := ms_nonneg (Ops.rmsnorm ε x)
      have : ms (Ops.rmsnorm ε x) ^ 2 ≤ 1 := by nlinarith
      exact div_le_div_of_nonneg_right (by linarith) (by positivity))
    (fun k hk Ws x => by
      simp only [ms_yRaw_setBlk ε hk]
      rw [integral_reluM_sq hn0]
      have h1 := ms_rmsnorm_le hε hn0 x
      have h2 := ms_nonneg (Ops.rmsnorm ε x)
      have h3 : ms (Ops.rmsnorm ε x) ^ 2 ≤ 1 := by nlinarith
      have h4 : 5 / 4 * ms (Ops.rmsnorm ε x) ^ 2 / n ≤ 5 / 8 := by
        rw [div_le_iff₀ (by positivity)]
        nlinarith
      nlinarith)
  convert h using 3
  ring

/-- Joint width-depth limit of the stream mean square at init on the ray c = c₀/√L: with q the solution of
    q' = c₀² F(q), q(0) = ms u, the deviation of ms(x_l) from q(l/L) stays below δ for all l ≤ L with probability
    1 − O(1/(n δ²)), uniformly in L ≥ 2E/δ. -/
theorem two_matrix_joint_ray (hn : 2 ≤ n) (hL : 0 < L) {ε c₀ m δ : ℝ} (hε : 0 ≤ ε) (hm : 0 < m) (hδ : 0 < δ)
    (u : Fin n → ℝ) (hδu : δ < ms u - m) {q : ℝ → ℝ} (hq0 : q 0 = ms u)
    (hq : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt q (c₀ ^ 2 * reluF ε (q s)) (Set.Icc 0 1) s)
    (hLδ : 2 * (c₀ ^ 4 * (1 / (8 * m)) * (1 / 2) * Real.exp (c₀ ^ 2 * (1 / (8 * m)))) ≤ δ * L) :
    matsLaw (2 * L) n {Ws | ∃ l ≤ L, δ < |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L)|}
      ≤ ENNReal.ofReal (4 * Real.exp (2 * (c₀ ^ 2 * (1 / (8 * m)))) *
          (4 * c₀ ^ 2 * (ms u + c₀ ^ 2) + 4 * c₀ ^ 4) / (n * δ ^ 2)) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hc2 : (c₀ / Real.sqrt L) ^ 2 * L = c₀ ^ 2 := by
    rw [div_pow, Real.sq_sqrt hL'.le]
    field_simp
  set Λ : ℝ := 1 / (8 * m) with hΛ
  have hΛ0 : 0 ≤ Λ := by positivity
  set E : ℝ := c₀ ^ 4 * Λ * (1 / 2) * Real.exp (c₀ ^ 2 * Λ) with hE
  have hE0 : 0 ≤ E := by positivity
  have hexp : Real.exp ((c₀ / Real.sqrt L) ^ 2 * L * Λ) = Real.exp (c₀ ^ 2 * Λ) := by rw [hc2]
  have hEL : E / L ≤ δ / 2 := by
    rw [div_le_iff₀ hL']
    linarith
  set t : ℝ := (δ - E / L) / Real.exp (c₀ ^ 2 * Λ) with ht
  have hexp0 := Real.exp_pos (c₀ ^ 2 * Λ)
  have htpos : 0 < t := div_pos (by linarith) hexp0
  have hgap : Real.exp ((c₀ / Real.sqrt L) ^ 2 * L * Λ) * t < ms u - m := by
    rw [hexp, ht, mul_div_cancel₀ _ hexp0.ne']
    have : 0 ≤ E / L := by positivity
    linarith
  have hmain := two_matrix_init_limit hn (L := L) (c := c₀ / Real.sqrt L) hε hm htpos u hgap
  have heuler := qseq_euler hL hΛ0 (Y := 1 / 2) (m := m) (c0 := c₀) (reluF ε) (reluF_nonneg hε) (reluF_le hε)
    (reluF_lip hε hm) (q := q) (by rw [hq0]; linarith) hq
  refine (measure_mono ?_).trans (hmain.trans (ENNReal.ofReal_le_ofReal ?_))
  · rintro Ws ⟨l, hl, hlt⟩
    refine ⟨l, hl, ?_⟩
    have h1 := heuler l hl
    rw [hq0] at h1
    have h2 : c₀ ^ 4 * Λ * (1 / 2) * Real.exp (c₀ ^ 2 * Λ) / L = E / L := by rw [hE]
    rw [h2] at h1
    rw [hexp, ht, mul_div_cancel₀ _ hexp0.ne']
    have h3 := abs_sub_abs_le_abs_sub (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L))
      (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l)
    have h4 : |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - q (l / L)|
        ≤ |ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l) - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l|
          + |qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l - q (l / L)| := by
      have := abs_add_le (ms (gstream (c₀ / Real.sqrt L) u (yRaw ε) Ws l)
        - qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l) (qseq (c₀ / Real.sqrt L) (reluF ε) (ms u) l - q (l / L))
      rwa [sub_add_sub_cancel] at this
    linarith
  · have hn1 : (0 : ℝ) < n := by exact_mod_cast (by omega : 0 < n)
    have hL1 : (1 : ℝ) ≤ L := by exact_mod_cast hL
    have hA2 : (c₀ / Real.sqrt L) ^ 2 = c₀ ^ 2 / L := by rw [div_pow, Real.sq_sqrt hL'.le]
    have hA4 : (c₀ / Real.sqrt L) ^ 4 * L ≤ c₀ ^ 4 := by
      have : (c₀ / Real.sqrt L) ^ 4 * L = c₀ ^ 4 / L := by
        rw [show (c₀ / Real.sqrt L) ^ 4 = ((c₀ / Real.sqrt L) ^ 2) ^ 2 by ring, hA2]
        field_simp
      rw [this, div_le_iff₀ hL']
      nlinarith [pow_nonneg (sq_nonneg c₀) 2]
    have hms := ms_nonneg u
    set B : ℝ := 4 * c₀ ^ 2 * (ms u + c₀ ^ 2) + 4 * c₀ ^ 4 with hB
    have hB0 : 0 ≤ B := by positivity
    have hN : 4 * (c₀ / Real.sqrt L) ^ 2 * L * (ms u + (c₀ / Real.sqrt L) ^ 2 * L)
        + 2 * (c₀ / Real.sqrt L) ^ 4 * L + 5 / 4 * (c₀ / Real.sqrt L) ^ 4 * L ≤ B := by
      have e : 4 * (c₀ / Real.sqrt L) ^ 2 * L * (ms u + (c₀ / Real.sqrt L) ^ 2 * L)
          = 4 * ((c₀ / Real.sqrt L) ^ 2 * L) * (ms u + (c₀ / Real.sqrt L) ^ 2 * L) := by ring
      rw [e, hc2]
      nlinarith [hA4, pow_nonneg (sq_nonneg c₀) 2, mul_nonneg (pow_nonneg (sq_nonneg (c₀ / Real.sqrt L)) 2) hL'.le]
    have hδt : δ ≤ 2 * Real.exp (c₀ ^ 2 * Λ) * t := by
      have : 2 * Real.exp (c₀ ^ 2 * Λ) * t = 2 * (δ - E / L) := by
        rw [ht]
        field_simp
      linarith
    have hexp2 : Real.exp (2 * (c₀ ^ 2 * Λ)) = Real.exp (c₀ ^ 2 * Λ) ^ 2 := by
      rw [two_mul, Real.exp_add]
      ring
    rw [hexp2]
    calc _ ≤ B / (n * t ^ 2) := div_le_div_of_nonneg_right hN (by positivity)
      _ ≤ _ := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        have : δ ^ 2 ≤ (2 * Real.exp (c₀ ^ 2 * Λ) * t) ^ 2 := pow_le_pow_left₀ hδ.le hδt 2
        nlinarith [mul_nonneg hB0 hn1.le, mul_le_mul_of_nonneg_left this (mul_nonneg hB0 hn1.le)]

end Instance

end TensorEngine.DepthRay
