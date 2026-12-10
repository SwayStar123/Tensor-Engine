/- TP3's conjecture `conj:NetsorTMeanConvergence` [X:80] for square NETSOR⊤ with Borel polynomially bounded φ:
   every Borel polynomially bounded test has the modes of [X:11-32], [X:89-96], [X:103-116].

   Where every scaled matrix has operator norm ≤ t ≥ 1, n + Σ_i‖row_i‖² ≤ C tᵃ nᵇ (`sumSq_le_poly`), so
   the Gaussian operator-norm tails bound E Y^q by H nᶜ for the average envelope Y = (1/n)Σ_i(1 + ‖row_i‖)^p
   (`envelope_moments_poly`). Off the master theorem's deviation event Y is within 1 of its limit; on it, of
   probability O(n⁻ᶜ), Y^q ≤ nᶜ + Y^(2q)/nᶜ. So every moment of Y is bounded uniformly in n
   (`polyRowMoments`). -/
import TensorEngine.Proofs.DepthRay.AvgEvent
import TensorEngine.Proofs.Programs.Measurable.PLLimit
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
    ∫⁻ ω, Z ω ∂P ≤ ∫⁻ ω, b 0 + ∑' j, (E j)ᶜ.indicator (fun _ => b (j + 1)) ω ∂P :=
      lintegral_mono hpt
    _ = _ := by
      rw [lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
        lintegral_tsum fun j => (hind j).aemeasurable]
      simp only [lintegral_indicator_const (hE _).compl]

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

variable {M : ℕ} {mat : ℕ → Fin M} {tr : ℕ → Bool} {σ : ℕ → ℝ}
  {φ : (k : ℕ) → (Fin k → ℝ) → ℝ}

/-- Some scaled matrix has norm > t ≥ 8 with probability ≤ 81 M e^(−t²/8) at every width n ≥ 1. -/
lemma opBad_le {n : ℕ} (hn : 1 ≤ n) {t : ℝ} (ht : 8 ≤ t) :
    matsLaw M n {Ws | ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t}ᶜ ≤
      ENNReal.ofReal (M * (81 * Real.exp (-(t ^ 2 / 8)))) := by
  have hone (w : Fin M) : matsLaw M n {Ws | ¬ OpNormLe (fun i j => blk Ws w i j / √n) t} ≤
      ENNReal.ofReal (81 * Real.exp (-(t ^ 2 / 8))) := by
    have h := DepthRay.opNorm_bad_le_net M w n (a := 1 / 4) (t := t / 2) (by norm_num) (by norm_num) (by linarith)
    have he : (1 + 2 / (1 / 4 : ℝ)) ^ 2 * Real.exp (-((t / 2) ^ 2 / 2)) = 81 * Real.exp (-(t ^ 2 / 8)) := by
      rw [show (t / 2) ^ 2 / 2 = t ^ 2 / 8 by ring]
      norm_num
    rw [show t / 2 / (1 - 2 * (1 / 4)) = t by ring, he] at h
    refine h.trans (ENNReal.ofReal_le_ofReal ?_)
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

/-- The event that every scaled matrix has operator norm ≤ t is closed. -/
lemma isClosed_opGood (n : ℕ) (t : ℝ) :
    IsClosed {Ws : Idx M n → ℝ | ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t} := by
  simp only [OpNormLe, blk, Set.ofPred_forall]
  exact isClosed_iInter fun w => isClosed_iInter fun v => isClosed_le (by fun_prop) continuous_const

/-- Every matrix tuple has scaled operator norms ≤ 8 + j for some j (Frobenius). -/
lemma exists_opGood {n : ℕ} (Ws : Idx M n → ℝ) :
    ∃ j : ℕ, ∀ w, OpNormLe (fun i j => blk Ws w i j / √n) (8 + j) := by
  set F := √(∑ w, ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2)
  refine ⟨⌈F⌉₊, fun w => opNormLe_of_sum_sq_le ?_⟩
  have hw : ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2 ≤ F ^ 2 := by
    rw [Real.sq_sqrt (by positivity)]
    exact single_le_sum (f := fun w => ∑ i, ∑ j, (blk Ws w i j / √n) ^ 2) (fun _ _ => by positivity) (mem_univ w)
  exact hw.trans (pow_le_pow_left₀ (Real.sqrt_nonneg _) ((Nat.le_ceil F).trans (by linarith)) 2)

/-- A variable ≤ G(8 + j)^r where every scaled matrix has norm ≤ 8 + j has integral ≤ G H, H fixed by M, r. -/
lemma exists_lintegral_le_of_opGood (M r : ℕ) : ∃ H : ℝ, 0 ≤ H ∧ ∀ n, 1 ≤ n →
    ∀ (Z : (Idx M n → ℝ) → ℝ) (G : ℝ), 0 ≤ G →
      (∀ (j : ℕ) Ws, (∀ w, OpNormLe (fun i j => blk Ws w i j / √n) (8 + j)) → Z Ws ≤ G * (8 + j) ^ r) →
      ∫⁻ Ws, ENNReal.ofReal (Z Ws) ∂matsLaw M n ≤ ENNReal.ofReal (G * H) := by
  set a : ℕ → ℝ := fun j => (9 + j : ℝ) ^ r * (M * (81 * Real.exp (-((8 + j : ℝ) ^ 2 / 8)))) with ha
  have ha0 (j : ℕ) : 0 ≤ a j := by positivity
  -- The Gaussian tail beats the polynomial growth of the level bounds.
  have hsum : Summable a := by
    have hs := (summable_nat_add_iff 9).2 (Real.summable_pow_mul_exp_neg_nat_mul r one_pos)
    refine (hs.mul_left (M * 81 * Real.exp 1)).of_nonneg_of_le ha0 fun j => ?_
    have he : Real.exp (-((8 + j : ℝ) ^ 2 / 8)) ≤ Real.exp 1 * Real.exp (-1 * ((j + 9 : ℕ) : ℝ)) := by
      rw [← Real.exp_add]
      gcongr
      push_cast
      nlinarith [sq_nonneg (j : ℝ)]
    calc
      a j = ((j + 9 : ℕ) : ℝ) ^ r * (M * 81) * Real.exp (-((8 + j : ℝ) ^ 2 / 8)) := by
        simp only [ha]
        push_cast
        ring
      _ ≤ ((j + 9 : ℕ) : ℝ) ^ r * (M * 81) * (Real.exp 1 * Real.exp (-1 * ((j + 9 : ℕ) : ℝ))) := by gcongr
      _ = _ := by ring
  refine ⟨8 ^ r + ∑' j, a j, add_nonneg (by positivity) (tsum_nonneg ha0), fun n hn Z G hG hZ => ?_⟩
  have hGa (j : ℕ) : 0 ≤ G * a j := mul_nonneg hG (ha0 j)
  refine (lintegral_le_of_layers (matsLaw M n) _ (fun j => (isClosed_opGood (M := M) n (8 + j)).measurableSet)
    exists_opGood (fun j => ENNReal.ofReal (G * (8 + j) ^ r))
    fun j Ws hWs => ENNReal.ofReal_le_ofReal (hZ j Ws hWs)).trans ?_
  rw [mul_add, ← tsum_mul_left, ENNReal.ofReal_add (by positivity) (tsum_nonneg hGa),
    ENNReal.ofReal_tsum_of_nonneg hGa (hsum.mul_left G)]
  refine add_le_add (le_of_eq (by simp)) (ENNReal.tsum_le_tsum fun j => ?_)
  have he : G * a j = G * (8 + ((j + 1 : ℕ) : ℝ)) ^ r * (M * (81 * Real.exp (-((8 + j : ℝ) ^ 2 / 8)))) := by
    simp only [ha]
    push_cast
    ring
  rw [he, ENNReal.ofReal_mul (p := G * (8 + ((j + 1 : ℕ) : ℝ)) ^ r) (by positivity)]
  gcongr
  exact opBad_le hn (by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)])

/-- One row's squared norm is at most the array's sum of squares. -/
lemma norm_row_sq_le {n K : ℕ} (G : Fin n → Fin K → ℝ) (i : Fin n) :
    ‖G i‖ ^ 2 ≤ ∑ i, ∑ l, G i l ^ 2 :=
  (Stab.norm_sq_le_sum_sq (G i)).trans
    (single_le_sum (f := fun i => ∑ l, G i l ^ 2) (fun _ _ => by positivity) (mem_univ i))

/-- For polynomially bounded φ, n + Σ_i‖row_i‖² ≤ C tᵃ nᵇ where all scaled matrix norms are ≤ t ≥ 1. -/
lemma sumSq_le_poly (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k)) :
    ∀ k, ∃ (C : ℝ) (a b : ℕ), 0 ≤ C ∧ ∀ n, 1 ≤ n → ∀ t : ℝ, 1 ≤ t → ∀ Ws : Idx M n → ℝ,
      (∀ w, OpNormLe (fun i j => blk Ws w i j / √n) t) →
        (n : ℝ) + ∑ i, ∑ l, gvarsT mat tr σ φ n k Ws i l ^ 2 ≤ C * t ^ a * n ^ b
  | 0 => ⟨1, 0, 1, zero_le_one, fun n _ t _ Ws _ => by simp⟩
  | k + 1 => by
    obtain ⟨C, a, b, hC, ih⟩ := sumSq_le_poly hφ k
    obtain ⟨B, p, hB⟩ := hφ k
    refine ⟨(1 + σ k ^ 2 * B ^ 2 * 2 ^ p) * C ^ (p + 1), 2 + a * (p + 1), b * (p + 1),
      mul_nonneg (by positivity) (pow_nonneg hC _), fun n hn t ht1 Ws ht => ?_⟩
    set S := ∑ i, ∑ l, gvarsT mat tr σ φ n k Ws i l ^ 2
    set R := (n : ℝ) + S with hR
    set x := fun j => φ k (gvarsT mat tr σ φ n k Ws j)
    have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
    have hS0 : 0 ≤ S := by positivity
    -- x_j² ≤ B²(1 + ‖u_j‖)^(2p) ≤ B²(2R)^p, as (1 + ‖u‖)² ≤ 2(1 + ‖u‖²) ≤ 2R.
    have hx : ∑ j, x j ^ 2 ≤ n * (B ^ 2 * (2 * R) ^ p) := by
      calc
        ∑ j, x j ^ 2 ≤ ∑ _j : Fin n, B ^ 2 * (2 * R) ^ p := sum_le_sum fun j _ => by
          set u := gvarsT mat tr σ φ n k Ws j
          have hu := norm_row_sq_le (gvarsT mat tr σ φ n k Ws) j
          calc
            x j ^ 2 ≤ (B * (1 + ‖u‖) ^ p) ^ 2 := by
              rw [← sq_abs]
              exact pow_le_pow_left₀ (abs_nonneg _) (hB u) 2
            _ = B ^ 2 * ((1 + ‖u‖) ^ 2) ^ p := by rw [mul_pow, ← pow_mul, ← pow_mul, mul_comm p 2]
            _ ≤ B ^ 2 * (2 * R) ^ p := by
              gcongr
              nlinarith [sq_nonneg (‖u‖ - 1)]
        _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    -- The new column is the last coordinate of each row.
    have hcol : ∑ i, ∑ l, gvarsT mat tr σ φ n (k + 1) Ws i l ^ 2 = S + ∑ i,
        ((if tr k then Ops.linearT (σ k / √n) (blk Ws (mat k)) x
          else Ops.linear (σ k / √n) (blk Ws (mat k)) x) i) ^ 2 := by
      simp only [gvarsT, Fin.sum_univ_castSucc, Fin.snoc_castSucc, Fin.snoc_last, sum_add_distrib, S, x]
    have hlin := sum_sq_lin_le (tr k) (blk Ws (mat k)) (σ k) x (ht (mat k))
    have hR1 : 1 ≤ R := by linarith
    have hRt : R ≤ t ^ 2 * R ^ (p + 1) :=
      (le_self_pow₀ hR1 (by omega)).trans (le_mul_of_one_le_left (by positivity) (one_le_pow₀ ht1))
    have hRC : R ≤ C * t ^ a * n ^ b := ih n hn t ht1 Ws ht
    rw [hcol]
    calc
      (n : ℝ) + (S + _) ≤ R + (σ k * t) ^ 2 * (R * (B ^ 2 * (2 * R) ^ p)) := by
        have := hlin.trans (mul_le_mul_of_nonneg_left
          (hx.trans (mul_le_mul_of_nonneg_right (show (n : ℝ) ≤ R by linarith) (by positivity)))
          (sq_nonneg (σ k * t)))
        linarith
      _ = R + σ k ^ 2 * B ^ 2 * 2 ^ p * t ^ 2 * R ^ (p + 1) := by
        rw [mul_pow 2 R p, pow_succ R p]
        ring
      _ ≤ (1 + σ k ^ 2 * B ^ 2 * 2 ^ p) * t ^ 2 * R ^ (p + 1) := by nlinarith [hRt]
      _ ≤ (1 + σ k ^ 2 * B ^ 2 * 2 ^ p) * t ^ 2 * (C * t ^ a * n ^ b) ^ (p + 1) :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith) hRC _) (by positivity)
      _ = _ := by ring

/-- Each envelope term is ≤ (2(n + Σ_i‖row_i‖²))^p, hence so is their average. -/
lemma average_le {n : ℕ} (hn : 1 ≤ n) (K p : ℕ) (Ws : Idx M n → ℝ) :
    (∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p) / n ≤
      (2 * ((n : ℝ) + ∑ i, ∑ l, gvarsT mat tr σ φ n K Ws i l ^ 2)) ^ p := by
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast hn
  rw [div_le_iff₀ (by linarith)]
  calc
    ∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p ≤
        ∑ _i : Fin n, (2 * ((n : ℝ) + ∑ i, ∑ l, gvarsT mat tr σ φ n K Ws i l ^ 2)) ^ p :=
      sum_le_sum fun i _ => pow_le_pow_left₀ (by positivity) (by
        nlinarith [norm_row_sq_le (gvarsT mat tr σ φ n K Ws) i, sq_nonneg (‖gvarsT mat tr σ φ n K Ws i‖ - 1)]) p
    _ = _ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

variable (mat tr σ) (hφm : ∀ k, Measurable (φ k)) (hφ : ∀ k, Programs.Measurable.PolyBounded (φ k)) (K : ℕ)

include hφ in
/-- Each moment of the average envelope (1/n)Σ_i(1 + ‖row_i‖)^p grows at most polynomially in n. -/
lemma envelope_moments_poly (p q : ℕ) : ∃ (H : ℝ) (c : ℕ), 0 ≤ H ∧ ∀ n, 1 ≤ n →
    ∫⁻ Ws, ENNReal.ofReal (((∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p) / n) ^ q) ∂matsLaw M n ≤
      ENNReal.ofReal (n ^ c * H) := by
  obtain ⟨C, a, b, hC, hS⟩ := sumSq_le_poly (mat := mat) (tr := tr) (σ := σ) hφ K
  obtain ⟨H, hH, hle⟩ := exists_lintegral_le_of_opGood M (a * (p * q))
  refine ⟨(2 * C) ^ (p * q) * H, b * (p * q), mul_nonneg (pow_nonneg (by linarith) _) hH, fun n hn => ?_⟩
  refine (hle n hn _ ((2 * C) ^ (p * q) * n ^ (b * (p * q))) (mul_nonneg (pow_nonneg (by linarith) _)
    (by positivity)) fun j Ws hj => ?_).trans_eq (congrArg ENNReal.ofReal (by ring))
  have ht : (1 : ℝ) ≤ 8 + j := by linarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
  calc
    _ ≤ ((2 * (C * (8 + j) ^ a * n ^ b)) ^ p) ^ q :=
      pow_le_pow_left₀ (div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg _))
        ((average_le hn K p Ws).trans (pow_le_pow_left₀ (by positivity) (by linarith [hS n hn _ ht Ws hj]) p)) q
    _ = _ := by ring

include hφ in
/-- For Borel polynomially bounded φ every envelope (1 + ‖u‖)^p has bounded average moments. -/
theorem polyRowMoments (p : ℕ) : (measurableRowModel mat tr σ hφm K).PolyRowMoments p := by
  set D := measurableRowModel mat tr σ hφm K
  have : ∀ n, IsProbabilityMeasure (D.law n) := D.law_prob
  set f : (Fin K → ℝ) → ℝ := fun u => (1 + ‖u‖) ^ p
  set c := ∫ u, f u ∂(Programs.Measurable.limLaw mat tr σ φ 1 K)
  have hfm : Measurable f := by fun_prop
  have hY0 (n : ℕ) (Ws : Idx M n → ℝ) : 0 ≤ D.average f n Ws :=
    div_nonneg (sum_nonneg fun i _ => by positivity) (Nat.cast_nonneg _)
  have hYm (n : ℕ) : Measurable (D.average f n) :=
    D.measurable_average hfm n (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K)
  have hmom (q : ℕ) : ∃ H : ℝ, ∀ n, 1 ≤ n →
      Integrable (fun Ws => D.average f n Ws ^ q) (D.law n) ∧ ∫ Ws, D.average f n Ws ^ q ∂D.law n ≤ H := by
    obtain ⟨H₂, b, hH₂, hle⟩ := envelope_moments_poly mat tr σ hφ K p (2 * q)
    obtain ⟨C, hC, hr⟩ := Programs.Measurable.netsor_measurable_master_rate hφm hφ hfm
      ⟨1, p, fun u => (abs_of_nonneg (by positivity : (0 : ℝ) ≤ (1 + ‖u‖) ^ p)).trans_le
        (one_mul _).symm.le⟩
      one_pos b
    refine ⟨(|c| + 1) ^ q + C.toReal + H₂, fun n hn => VardimReal.integrable_integral_le ((hYm n).pow_const q)
      (fun Ws => pow_nonneg (hY0 n Ws) q) (by positivity) ?_⟩
    -- Off the deviation event Y ≤ |c| + 1; on it Y^q ≤ L + Y^(2q)/L with L = nᵇ.
    set L : ℝ := (n : ℝ) ^ b
    have hL : 0 < L := pow_pos (by exact_mod_cast hn) b
    have hL0 : ENNReal.ofReal L ≠ 0 := (ENNReal.ofReal_pos.2 hL).ne'
    set dev := {Ws : Idx M n → ℝ | 1 ≤ |D.average f n Ws - c|}
    have hdev : MeasurableSet dev := measurableSet_le measurable_const ((hYm n).sub measurable_const).abs
    have hpt (Ws : Idx M n → ℝ) : ENNReal.ofReal (D.average f n Ws ^ q) ≤
        ENNReal.ofReal ((|c| + 1) ^ q) + dev.indicator (fun _ => ENNReal.ofReal L) Ws +
          (ENNReal.ofReal L)⁻¹ * ENNReal.ofReal (D.average f n Ws ^ (2 * q)) := by
      have hz0 : 0 ≤ D.average f n Ws ^ q := pow_nonneg (hY0 n Ws) q
      by_cases h : Ws ∈ dev
      · rw [Set.indicator_of_mem h, ← ENNReal.ofReal_inv_of_pos hL, ← ENNReal.ofReal_mul (inv_nonneg.2 hL.le),
          add_assoc, ← ENNReal.ofReal_add hL.le (mul_nonneg (inv_nonneg.2 hL.le) (pow_nonneg (hY0 n Ws) _))]
        refine le_add_left (ENNReal.ofReal_le_ofReal ?_)
        rw [pow_mul']
        rcases le_total (D.average f n Ws ^ q) L with hz | hz
        · exact hz.trans (le_add_of_nonneg_right (by positivity))
        · have h1 : 1 ≤ L⁻¹ * D.average f n Ws ^ q := by
            rw [inv_mul_eq_div]
            exact (one_le_div hL).2 hz
          have h2 := le_mul_of_one_le_left hz0 h1
          rw [mul_assoc, ← sq] at h2
          linarith
      · have h' : |D.average f n Ws - c| < 1 := not_le.1 h
        refine le_add_right (le_add_right (ENNReal.ofReal_le_ofReal (pow_le_pow_left₀ (hY0 n Ws) ?_ q)))
        linarith [le_abs_self (D.average f n Ws - c), le_abs_self c]
    have hdevle : D.law n dev ≤ C / (n : ℝ≥0∞) ^ b := hr n hn
    have hL' : ENNReal.ofReal L = (n : ℝ≥0∞) ^ b := by
      rw [ENNReal.ofReal_pow (Nat.cast_nonneg n), ENNReal.ofReal_natCast]
    calc
      ∫⁻ Ws, ENNReal.ofReal (D.average f n Ws ^ q) ∂D.law n ≤
          ∫⁻ Ws, ENNReal.ofReal ((|c| + 1) ^ q) + dev.indicator (fun _ => ENNReal.ofReal L) Ws +
            (ENNReal.ofReal L)⁻¹ * ENNReal.ofReal (D.average f n Ws ^ (2 * q)) ∂D.law n :=
        lintegral_mono hpt
      _ = ENNReal.ofReal ((|c| + 1) ^ q) + ENNReal.ofReal L * D.law n dev +
          (ENNReal.ofReal L)⁻¹ * ∫⁻ Ws, ENNReal.ofReal (D.average f n Ws ^ (2 * q)) ∂D.law n := by
        rw [lintegral_add_left ((measurable_const.indicator hdev).const_add _),
          lintegral_add_left measurable_const, lintegral_const, measure_univ, mul_one,
          lintegral_indicator_const hdev, lintegral_const_mul' _ _ (ENNReal.inv_ne_top.2 hL0)]
      _ ≤ ENNReal.ofReal ((|c| + 1) ^ q) + C + ENNReal.ofReal H₂ := by
        refine add_le_add (add_le_add le_rfl ((mul_le_mul_right hdevle _).trans_eq ?_))
          ((mul_le_mul_right (hle n hn) _).trans_eq ?_)
        · rw [hL', ENNReal.mul_div_cancel (by simp [show n ≠ 0 by omega]) (by simp)]
        · rw [ENNReal.ofReal_mul (by positivity), ENNReal.inv_mul_cancel_left hL0 ENNReal.ofReal_ne_top]
      _ = _ := by
        rw [ENNReal.ofReal_add (add_nonneg (by positivity) ENNReal.toReal_nonneg) hH₂,
          ENNReal.ofReal_add (by positivity) ENNReal.toReal_nonneg, ENNReal.ofReal_toReal hC]
  refine ⟨fun n i => ?_, fun q => (hmom q).imp fun H h => (eventually_ge_atTop 1).mono h⟩
  -- One envelope term is at most n times the average.
  have hn : 1 ≤ n := Nat.one_le_iff_ne_zero.2 fun h => (h ▸ i).elim0
  obtain ⟨H, hH⟩ := hmom 1
  have hm : Measurable fun Ws => (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p :=
    hfm.comp ((measurable_pi_apply i).comp (measurable_gvarsT (mat := mat) (tr := tr) (σ := σ) hφm (n := n) K))
  refine ((hH n hn).1.const_mul n).mono' hm.aestronglyMeasurable (ae_of_all _ fun Ws => ?_)
  rw [Real.norm_of_nonneg (by positivity), pow_one]
  change _ ≤ (n : ℝ) * ((∑ i, (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p) / n)
  rw [mul_div_cancel₀ _ (Nat.cast_ne_zero.2 (by omega))]
  exact single_le_sum (f := fun i => (1 + ‖gvarsT mat tr σ φ n K Ws i‖) ^ p) (fun _ _ => by positivity)
    (mem_univ i)

include hφ in
/-- **TP3's conjecture [X:80]** for square NETSOR⊤: with Borel polynomially bounded φ, every Borel polynomially
    bounded test has all modes of [X:11-32], [X:89-96], [X:103-116]. -/
theorem netsor_measurable_modes.{u} :
    RowModel.Modes.{u} (measurableRowModel mat tr σ hφm K)
      {f | Measurable f ∧ Programs.Measurable.PolyBounded f} := by
  refine measurable_modes_of_moments mat tr σ hφm hφ K ⟨fun f hf => hf.1, fun f ⟨_, _, hf⟩ _ =>
    ⟨hf.continuous.measurable, Programs.Measurable.PolyBounded.of_pseudoLipschitz hf⟩⟩ ?_
  rintro f ⟨-, B, p, hb⟩
  exact ⟨p, B, polyRowMoments mat tr σ hφm hφ K p, hb⟩

end TensorEngine.ProgramsModes
