/- TP3's modes for unbounded Borel tests of square NETSOR⊤ (any transposes), with the limit row law μ_K.

   * [X:50-71]: linearly bounded Borel nonlinearities and quadratically bounded Borel tests
     (`netsor_measurable_quad_modes`). If every scaled matrix has operator norm ≤ t ≥ 1, each instruction obeys
     ‖g‖² ≤ (σt)²‖x‖², and the linear bound gives n + Σ_i‖row_i‖₂² ≤ n Π_k(1 + 2(σ_k c_k t)²) (`sumSq_le`). Some
     norm exceeds t ≥ 8 with probability ≤ 81 M e^(−t²/8) (`opBad_le`). Slicing at the least level t = 8 + j
     (`lintegral_le_of_layers`) bounds every moment of (1/n)Σ_i(1 + ‖row_i‖)² uniformly in n (`envelope_moments`).
   * The PL case of [X:79-85]: pseudo-Lipschitz nonlinearities and every Borel polynomially bounded test
     (`netsor_pl_poly_modes`). The PL master bounds the moments of every (1/n)Σ_i(1 + ‖row_i‖)^p.

   [X:79-85] with Borel polynomially bounded nonlinearities remains TP3's open conjecture: neither argument bounds
   the higher row moments there. -/
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.ProgramsModes.Mean
import TensorEngine.Proofs.ProgramsModes.Measurable

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.ProgramsModes

open Programs Programs.Stab

/-- A covering sequence of events E_j on which Z ≤ b_j bounds ∫ Z by the b_j and the probabilities of the gaps. -/
lemma lintegral_le_of_layers {Ω : Type*} [MeasurableSpace Ω] (P : Measure Ω) [IsProbabilityMeasure P]
    (Z : Ω → ℝ≥0∞) {E : ℕ → Set Ω} (hE : ∀ j, MeasurableSet (E j)) (hcover : ∀ ω, ∃ j, ω ∈ E j)
    (b : ℕ → ℝ≥0∞) (hb : ∀ j, ∀ ω ∈ E j, Z ω ≤ b j) :
    ∫⁻ ω, Z ω ∂P ≤ b 0 + ∑' j, b (j + 1) * P (E j)ᶜ := by
  classical
  have hpt (ω : Ω) : Z ω ≤ b 0 + ∑' j, (E j)ᶜ.indicator (fun _ => b (j + 1)) ω := by
    -- The first level containing ω bounds Z; a later first level is one term of the sum.
    obtain ⟨J, hJ⟩ : ∃ J, Nat.find (hcover ω) = J := ⟨_, rfl⟩
    have hmem := Nat.find_spec (hcover ω)
    rw [hJ] at hmem
    rcases J with _ | j
    · exact (hb 0 ω hmem).trans le_self_add
    · have hout : ω ∉ E j := Nat.find_min (hcover ω) (by omega)
      refine (hb (j + 1) ω hmem).trans (le_add_left (le_trans ?_ (ENNReal.le_tsum j)))
      rw [Set.indicator_of_mem hout]
  have hind (j : ℕ) : Measurable ((E j)ᶜ.indicator fun _ : Ω => b (j + 1)) :=
    measurable_const.indicator (hE j).compl
  calc
    ∫⁻ ω, Z ω ∂P ≤ ∫⁻ ω, b 0 + ∑' j, (E j)ᶜ.indicator (fun _ => b (j + 1)) ω ∂P := lintegral_mono hpt
    _ = _ := by
      rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
        lintegral_tsum fun j => (hind j).aemeasurable]
      simp only [lintegral_indicator_const (hE _).compl]

/-- ‖u‖² ≤ Σ_l u_l² for the sup norm. -/
lemma norm_sq_le_sum_sq {k : ℕ} (u : Fin k → ℝ) : ‖u‖ ^ 2 ≤ ∑ l, u l ^ 2 := by
  have hs : 0 ≤ ∑ l, u l ^ 2 := sum_nonneg fun l _ => sq_nonneg _
  have h : ‖u‖ ≤ √(∑ l, u l ^ 2) := (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).2 fun l =>
    (Real.norm_eq_abs _).trans_le (Real.abs_le_sqrt (single_le_sum (fun j _ => sq_nonneg (u j)) (mem_univ l)))
  calc ‖u‖ ^ 2 ≤ √(∑ l, u l ^ 2) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) h 2
    _ = _ := Real.sq_sqrt hs

/-- An instruction with scaled matrix norm ≤ t multiplies the squared norm by at most (s t)². -/
lemma sum_sq_lin_le (b : Bool) {n : ℕ} (W : Fin n → Fin n → ℝ) (s : ℝ) (x : Fin n → ℝ) {t : ℝ}
    (h : OpNormLe (fun i j => W i j / √n) t) :
    ∑ i, ((if b then Ops.linearT (s / √n) W x else Ops.linear (s / √n) W x) i) ^ 2 ≤
      (s * t) ^ 2 * ∑ j, x j ^ 2 := by
  rw [mul_pow, mul_assoc]
  cases b
  · have he (i : Fin n) : Ops.linear (s / √n) W x i = s * ∑ j, W i j / √n * x j := by
      simp only [Ops.linear_apply, mul_sum, sum_mul]
      exact sum_congr rfl fun j _ => by ring
    simp only [Bool.false_eq_true, ite_false, he, mul_pow, ← mul_sum]
    exact mul_le_mul_of_nonneg_left (h x) (sq_nonneg s)
  · have he (j : Fin n) : Ops.linearT (s / √n) W x j = s * ∑ i, W i j / √n * x i := by
      simp only [Ops.linearT_apply, mul_sum, sum_mul]
      exact sum_congr rfl fun i _ => by ring
    simp only [ite_true, he, mul_pow, ← mul_sum]
    exact mul_le_mul_of_nonneg_left (opNormLe_transpose h x) (sq_nonneg s)

/-- Every-power mean convergence of a nonnegative variable bounds each of its moments eventually. -/
lemma moments_of_meanPower {A : ℕ → Type*} [∀ n, MeasurableSpace (A n)] {μ : ∀ n, Measure (A n)}
    [∀ n, IsProbabilityMeasure (μ n)] {Y : ∀ n, A n → ℝ} (hY : ∀ n a, 0 ≤ Y n a) (hYm : ∀ n, Measurable (Y n))
    {c : ℝ} (h : ∀ r : ℕ, 1 ≤ r → MeanPower μ Y c r) (q : ℕ) :
    ∃ H : ℝ, ∀ᶠ n in atTop, Integrable (fun a => Y n a ^ q) (μ n) ∧ ∫ a, Y n a ^ q ∂μ n ≤ H := by
  rcases Nat.eq_zero_or_pos q with rfl | hq
  · exact ⟨1, Eventually.of_forall fun n => by simp⟩
  obtain ⟨hi, hlim⟩ := h q hq
  have hdom (n : ℕ) (a : A n) : Y n a ^ q ≤ 2 ^ (q - 1) * (|Y n a - c| ^ q + |c| ^ q) :=
    (pow_le_pow_left₀ (hY n a) ((le_abs_self _).trans (by linarith [abs_sub_abs_le_abs_sub (Y n a) c])) q).trans
      (add_pow_le (abs_nonneg _) (abs_nonneg _) q)
  refine ⟨2 ^ (q - 1) * (1 + |c| ^ q), ?_⟩
  filter_upwards [hi, hlim.eventually_lt_const zero_lt_one] with n hin hle
  have hint : Integrable (fun a => 2 ^ (q - 1) * (|Y n a - c| ^ q + |c| ^ q)) (μ n) :=
    (hin.add (integrable_const _)).const_mul _
  refine ⟨hint.mono' ((hYm n).pow_const q).aestronglyMeasurable (ae_of_all _ fun a => ?_), ?_⟩
  · rw [Real.norm_of_nonneg (pow_nonneg (hY n a) q)]
    exact hdom n a
  calc
    ∫ a, Y n a ^ q ∂μ n ≤ ∫ a, 2 ^ (q - 1) * (|Y n a - c| ^ q + |c| ^ q) ∂μ n :=
      integral_mono_of_nonneg (ae_of_all _ fun a => pow_nonneg (hY n a) q) hint (ae_of_all _ (hdom n))
    _ = 2 ^ (q - 1) * ((∫ a, |Y n a - c| ^ q ∂μ n) + |c| ^ q) := by
      rw [integral_const_mul, integral_add hin (integrable_const _), integral_const, probReal_univ, one_smul]
    _ ≤ _ := by gcongr

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- With linearly bounded φ and every scaled matrix of norm ≤ t, n + Σ_i‖row_i‖₂² ≤ n Π_k(1 + 2(σ_k c_k t)²). -/
lemma sumSq_le {c : ℕ → ℝ} (hc : ∀ k u, |φ k u| ≤ c k * (1 + ‖u‖)) {n : ℕ} {Ws : Idx M n → ℝ} {t : ℝ}
    (ht : ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t) :
    ∀ k, (n : ℝ) + ∑ i, ∑ l, gvarsT mat tr σ φ n k Ws i l ^ 2 ≤
      n * ∏ j ∈ range k, (1 + 2 * (σ j * c j * t) ^ 2)
  | 0 => by simp
  | k + 1 => by
    set S := ∑ i, ∑ l, gvarsT mat tr σ φ n k Ws i l ^ 2
    set x := fun j => φ k (gvarsT mat tr σ φ n k Ws j)
    -- x_j² ≤ c²(1 + ‖u_j‖)² ≤ 2c²(1 + Σ_l u_jl²).
    have hx : ∑ j, x j ^ 2 ≤ 2 * c k ^ 2 * (n + S) := by
      calc
        ∑ j, x j ^ 2 ≤ ∑ j, 2 * c k ^ 2 * (1 + ∑ l, gvarsT mat tr σ φ n k Ws j l ^ 2) := by
          refine sum_le_sum fun j _ => ?_
          set u := gvarsT mat tr σ φ n k Ws j
          have h1 : x j ^ 2 ≤ (c k * (1 + ‖u‖)) ^ 2 := by
            rw [← sq_abs]
            exact pow_le_pow_left₀ (abs_nonneg _) (hc k u) 2
          nlinarith [mul_nonneg (sq_nonneg (c k)) (sq_nonneg (‖u‖ - 1)),
            mul_nonneg (sq_nonneg (c k)) (sub_nonneg.2 (norm_sq_le_sum_sq u))]
        _ = _ := by
          rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
    -- The new column is the last coordinate of each row.
    have hcol : ∑ i, ∑ l, gvarsT mat tr σ φ n (k + 1) Ws i l ^ 2 = S + ∑ i,
        ((if tr k then Ops.linearT (σ k / √n) (blk Ws (mat k)) x
          else Ops.linear (σ k / √n) (blk Ws (mat k)) x) i) ^ 2 := by
      simp only [gvarsT, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, sum_add_distrib, S, x]
    have hlin := sum_sq_lin_le (tr k) (blk Ws (mat k)) (σ k) x (ht (mat k))
    rw [hcol, prod_range_succ]
    calc
      (n : ℝ) + (S + _) ≤ n + (S + (σ k * t) ^ 2 * (2 * c k ^ 2 * (n + S))) := by
        gcongr
        exact hlin.trans (mul_le_mul_of_nonneg_left hx (sq_nonneg _))
      _ = (n + S) * (1 + 2 * (σ k * c k * t) ^ 2) := by ring
      _ ≤ (n * ∏ j ∈ range k, (1 + 2 * (σ j * c j * t) ^ 2)) * (1 + 2 * (σ k * c k * t) ^ 2) :=
        mul_le_mul_of_nonneg_right (sumSq_le hc ht k) (by positivity)
      _ = _ := by ring

/-- The average of (1 + ‖row‖)² is at most 2Π_k(1 + 2(σ_k c_k)²) t^(2K) when every scaled matrix has norm ≤ t ≥ 1. -/
lemma envelope_le {c : ℕ → ℝ} (hc : ∀ k u, |φ k u| ≤ c k * (1 + ‖u‖)) {n K : ℕ} {Ws : Idx M n → ℝ} {t : ℝ}
    (ht1 : 1 ≤ t) (ht : ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t) :
    (∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2) / (n : ℝ) ≤
      2 * (∏ j ∈ range K, (1 + 2 * (σ j * c j) ^ 2)) * t ^ (2 * K) := by
  have ht2 : 1 ≤ t ^ 2 := by nlinarith
  have hprod : ∏ j ∈ range K, (1 + 2 * (σ j * c j * t) ^ 2) ≤
      (∏ j ∈ range K, (1 + 2 * (σ j * c j) ^ 2)) * t ^ (2 * K) := by
    calc
      ∏ j ∈ range K, (1 + 2 * (σ j * c j * t) ^ 2) ≤ ∏ j ∈ range K, ((1 + 2 * (σ j * c j) ^ 2) * t ^ 2) :=
        prod_le_prod₀ (fun j _ => by positivity) fun j _ => by
          rw [mul_pow (σ j * c j) t 2]
          nlinarith [sq_nonneg (σ j * c j)]
      _ = _ := by rw [prod_mul_distrib, prod_const, card_range, ← pow_mul]
  have hsum : ∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2 ≤
      2 * (n + ∑ i, ∑ l, gvarsT mat tr σ φ n K Ws i l ^ 2) := by
    calc
      ∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2 ≤
          ∑ i : Fin n, 2 * (1 + ∑ l, gvarsT mat tr σ φ n K Ws i l ^ 2) :=
        sum_le_sum fun i _ => by
          nlinarith [norm_sq_le_sum_sq (gvarsT mat tr σ φ n K Ws i), sq_nonneg (‖gvarsT mat tr σ φ n K Ws i‖ - 1)]
      _ = _ := by rw [← mul_sum, sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp only [Nat.cast_zero, div_zero]
    positivity
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [div_le_iff₀ hn']
  calc
    _ ≤ 2 * ((n : ℝ) * ∏ j ∈ range K, (1 + 2 * (σ j * c j * t) ^ 2)) :=
      hsum.trans (mul_le_mul_of_nonneg_left (sumSq_le hc ht K) zero_le_two)
    _ ≤ 2 * ((n : ℝ) * ((∏ j ∈ range K, (1 + 2 * (σ j * c j) ^ 2)) * t ^ (2 * K))) := by gcongr
    _ = _ := by ring

/-- Some scaled matrix has norm > t ≥ 8 with probability ≤ 81 M e^(−t²/8) at every width n ≥ 1. -/
lemma opBad_le {n : ℕ} (hn : 1 ≤ n) {t : ℝ} (ht : 8 ≤ t) :
    matsLaw M n {Ws | ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t}ᶜ ≤
      ENNReal.ofReal (M * (81 * Real.exp (-(t ^ 2 / 8)))) := by
  have hone (w : Fin M) : matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / √n) t} ≤
      ENNReal.ofReal (81 * Real.exp (-(t ^ 2 / 8))) := by
    have hexp : Real.exp (-((t / 2 * √n) ^ 2) / 2) = Real.exp (-(t ^ 2 / 8)) ^ n := by
      rw [← Real.exp_nat_mul, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
      congr 1
      ring
    have h := opNorm_bad_le_of_tail (matsLaw M n) w (t := t / 2) (δ := Real.exp (-(t ^ 2 / 8)) ^ n)
      (by linarith) (by positivity) fun u v huv => by
        rw [← hexp]
        exact bilinear_tail w u v huv (by positivity)
    rw [show 2 * (t / 2) = t by ring] at h
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
    rw [← mul_pow]
    -- The base is below 81 e^(−8) < 1, so its n-th power is at most itself.
    have hb : 81 * Real.exp (-(t ^ 2 / 8)) ≤ 1 := by
      refine le_trans ?_ eighty_one_exp_lt_one.le
      gcongr
      nlinarith
    exact pow_le_of_le_one (by positivity) hb (by omega)
  have hset : {Ws : Idx M n → ℝ | ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t}ᶜ =
      ⋃ w, {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / √n) t} := by
    ext Ws
    simp
  rw [hset]
  refine (measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun w _ => hone w).trans_eq ?_)
  rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
    ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]

lemma isClosed_opGood (n : ℕ) (t : ℝ) :
    IsClosed {Ws : Idx M n → ℝ | ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t} := by
  simp only [OpNormLe, blk, Set.ofPred_forall]
  exact isClosed_iInter fun w => isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const

/-- Every matrix tuple has scaled operator norms ≤ 8 + j for some j (Frobenius). -/
lemma exists_opGood {n : ℕ} (Ws : Idx M n → ℝ) : ∃ j : ℕ, ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) (8 + j) := by
  set F := √(∑ w, ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2)
  refine ⟨⌈F⌉₊, fun w => opNormLe_of_sum_sq_le ?_⟩
  have hw : ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2 ≤ F ^ 2 := by
    rw [Real.sq_sqrt (by positivity)]
    exact single_le_sum (f := fun w => ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2) (fun _ _ => by positivity) (mem_univ w)
  exact hw.trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) ((Nat.le_ceil F).trans (by linarith)) 2)

/-- Every moment of (1/n)Σ_i(1 + ‖row_i‖)² is bounded uniformly in n ≥ 1 for linearly bounded φ (TP3 [X:54-70]). -/
theorem envelope_moments {c : ℕ → ℝ} (hc : ∀ k u, |φ k u| ≤ c k * (1 + ‖u‖)) (K q : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ n, 1 ≤ n →
      ∫⁻ Ws, ENNReal.ofReal (((∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2) / (n : ℝ)) ^ q) ∂matsLaw M n ≤
        ENNReal.ofReal H := by
  set C₀ := 2 * ∏ j ∈ range K, (1 + 2 * (σ j * c j) ^ 2)
  have hC₀ : 0 ≤ C₀ := by positivity
  let b (j : ℕ) : ℝ := (C₀ * (8 + j) ^ (2 * K)) ^ q
  let a (j : ℕ) : ℝ := b (j + 1) * (M * (81 * Real.exp (-((8 + j : ℝ) ^ 2 / 8))))
  have ha0 (j : ℕ) : 0 ≤ a j := by positivity
  -- The Gaussian tail beats the polynomial growth of the level bounds.
  have hsum : Summable a := by
    have hs := (summable_nat_add_iff 9).2 (Real.summable_pow_mul_exp_neg_nat_mul (2 * K * q) one_pos)
    refine (hs.mul_left (C₀ ^ q * M * 81 * Real.exp 1)).of_nonneg_of_le ha0 fun j => ?_
    have he : Real.exp (-((8 + j : ℝ) ^ 2 / 8)) ≤ Real.exp 1 * Real.exp (-1 * ((j + 9 : ℕ) : ℝ)) := by
      rw [← Real.exp_add]
      gcongr
      push_cast
      nlinarith [sq_nonneg (j : ℝ)]
    have hb : b (j + 1) = C₀ ^ q * ((j + 9 : ℕ) : ℝ) ^ (2 * K * q) := by
      simp only [b, mul_pow, ← pow_mul]
      push_cast
      ring_nf
    calc
      a j = C₀ ^ q * ((j + 9 : ℕ) : ℝ) ^ (2 * K * q) * (M * 81) * Real.exp (-((8 + j : ℝ) ^ 2 / 8)) := by
        simp only [a, hb]
        ring
      _ ≤ C₀ ^ q * ((j + 9 : ℕ) : ℝ) ^ (2 * K * q) * (M * 81) * (Real.exp 1 * Real.exp (-1 * ((j + 9 : ℕ) : ℝ))) := by
        gcongr
      _ = _ := by ring
  refine ⟨b 0 + ∑' j, a j, add_nonneg (by positivity) (tsum_nonneg ha0), fun n hn => ?_⟩
  have := lintegral_le_of_layers (matsLaw M n)
    (fun Ws => ENNReal.ofReal (((∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2) / (n : ℝ)) ^ q))
    (fun j => (isClosed_opGood (M := M) n (8 + j)).measurableSet) exists_opGood (fun j => ENNReal.ofReal (b j))
    fun j Ws hWs => ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (by positivity)
      (envelope_le (mat := mat) (tr := tr) (σ := σ) (K := K) hc
        (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]) hWs) q)
  refine this.trans ?_
  rw [ENNReal.ofReal_add (by positivity) (tsum_nonneg ha0), ENNReal.ofReal_tsum_of_nonneg ha0 hsum]
  gcongr with j
  rw [ENNReal.ofReal_mul (by positivity)]
  gcongr
  exact opBad_le hn (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)])

variable (mat tr σ) (hφm : ∀ k, Measurable (φ k)) (K : ℕ)

/-- For linearly bounded Borel φ the second envelope has bounded average moments. -/
theorem polyRowMoments_two {c : ℕ → ℝ} (hc : ∀ k u, |φ k u| ≤ c k * (1 + ‖u‖)) :
    (measurableRowModel mat tr σ hφm K).PolyRowMoments 2 := by
  set D := measurableRowModel mat tr σ hφm K
  have hY (n : ℕ) : Measurable (D.average (fun u => (1 + ‖u‖) ^ 2) n) :=
    D.measurable_average (by fun_prop) n (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K)
  have hmom (q : ℕ) : ∃ H : ℝ, ∀ n, 1 ≤ n → Integrable (fun Ws => D.average (fun u => (1 + ‖u‖) ^ 2) n Ws ^ q)
      (D.law n) ∧ ∫ Ws, D.average (fun u => (1 + ‖u‖) ^ 2) n Ws ^ q ∂D.law n ≤ H := by
    obtain ⟨H, hH, hle⟩ := envelope_moments (mat := mat) (tr := tr) (σ := σ) hc K q
    exact ⟨H, fun n hn => VardimReal.integrable_integral_le ((hY n).pow_const q)
      (fun Ws => pow_nonneg (div_nonneg (sum_nonneg fun i _ => by positivity) (Nat.cast_nonneg _)) q) hH (hle n hn)⟩
  refine ⟨fun n i => ?_, fun q => (hmom q).imp fun H h => (eventually_ge_atTop 1).mono h⟩
  -- One envelope term is at most n times the average.
  have hn : 1 ≤ n := Nat.one_le_iff_ne_zero.2 fun h => (h ▸ i).elim0
  obtain ⟨H, hH⟩ := hmom 1
  have hm : Measurable fun Ws => (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2 :=
    (by fun_prop : Measurable fun u : Fin K → ℝ => (1 + ‖u‖) ^ 2).comp
      ((measurable_pi_apply i).comp (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K))
  refine ((hH n hn).1.const_mul n).mono' hm.aestronglyMeasurable (ae_of_all _ fun Ws => ?_)
  rw [Real.norm_of_nonneg (by positivity), pow_one]
  change _ ≤ (n : ℝ) * ((∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2) / n)
  rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.2 (by omega))]
  exact single_le_sum (f := fun i => (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ 2) (fun _ _ => by positivity) (mem_univ i)

/-- **TP3 [X:50-71]**: for linearly bounded Borel nonlinearities, every quadratically bounded Borel test has the full
    row modes with the limit law μ_K (two-sided bounds; TP3 [X:40] is one-sided, 9a#11). -/
theorem netsor_measurable_quad_modes.{u} (hφ : ∀ k, ∃ C, ∀ u, |φ k u| ≤ C * (1 + ‖u‖)) :
    RowModel.Modes.{u} (measurableRowModel mat tr σ hφm K) {f | Measurable f ∧ ∃ C, ∀ x, |f x| ≤ C * (1 + ‖x‖ ^ 2)} := by
  choose c hc using hφ
  refine measurable_modes_of_moments mat tr σ hφm (fun k => ⟨c k, 1, by simpa using hc k⟩) K
    ⟨fun f hf => hf.1, fun f ⟨_, _, hf⟩ ⟨C, hC⟩ => ⟨hf.continuous.measurable, C, fun x => (hC x).trans
      (le_mul_of_one_le_right ((abs_nonneg _).trans (hC 0)) (by nlinarith [norm_nonneg x]))⟩⟩ ?_
  rintro f ⟨-, C, hC⟩
  have hC0 : 0 ≤ C := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans (hC 0)) (by positivity)
  refine ⟨2, C, polyRowMoments_two mat tr σ hφm K hc, fun x => (hC x).trans (mul_le_mul_of_nonneg_left ?_ hC0)⟩
  nlinarith [norm_nonneg x]

/-- For pseudo-Lipschitz φ the PL master bounds the average moments of every envelope (1 + ‖u‖)^p. -/
theorem polyRowMoments_of_pl (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) (p : ℕ) :
    (measurableRowModel mat tr σ hφm K).PolyRowMoments p := by
  set D := measurableRowModel mat tr σ hφm K
  obtain ⟨L, r, he⟩ : (fun u : Fin K → ℝ => (1 + ‖u‖) ^ p) ∈ plTests K := by
    rcases p with _ | p
    · exact ⟨0, 0, fun u v => by simp⟩
    · exact ⟨_, _, Limits.pseudoLipschitz_one_add_norm_pow p⟩
  let E := momentFreeRowModel mat tr σ φ K
  have : ∀ n, IsProbabilityMeasure (E.law n) := E.law_prob
  have hY (n : ℕ) (Ws : Idx M n → ℝ) : 0 ≤ E.average (fun u => (1 + ‖u‖) ^ p) n Ws :=
    div_nonneg (sum_nonneg fun i _ => by positivity) (Nat.cast_nonneg _)
  have hm (n : ℕ) : Measurable (E.average (fun u => (1 + ‖u‖) ^ p) n) :=
    E.measurable_average (by fun_prop) n (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K)
  exact ⟨integrable_row (mat := mat) (tr := tr) (σ := σ) (K := K) hφ _ ⟨L, r, he⟩,
    moments_of_meanPower (μ := E.law) hY hm (master_lr (mat := mat) (tr := tr) (σ := σ) hφ he).2⟩

/-- **TP3 [X:79-85] for pseudo-Lipschitz nonlinearities**: every Borel polynomially bounded test has the full row
    modes with the limit law μ_K. -/
theorem netsor_pl_poly_modes.{u} (hφ : ∀ k, ∃ (L : ℝ) (p : ℕ), Limits.PseudoLipschitz (φ k) L p) :
    RowModel.Modes.{u} (measurableRowModel mat tr σ hφm K)
      {f | Measurable f ∧ Programs.Measurable.PolyBounded f} := by
  refine measurable_modes_of_moments mat tr σ hφm
    (fun k => (hφ k).elim fun _ h => h.elim fun _ h => Programs.Measurable.PolyBounded.of_pseudoLipschitz h) K ⟨fun f hf => hf.1, fun f ⟨_, _, hf⟩ _ =>
      ⟨hf.continuous.measurable, Programs.Measurable.PolyBounded.of_pseudoLipschitz hf⟩⟩ ?_
  rintro f ⟨-, B, p, hb⟩
  exact ⟨p, B, polyRowMoments_of_pl mat tr σ hφm K hφ p, hb⟩

end TensorEngine.ProgramsModes
