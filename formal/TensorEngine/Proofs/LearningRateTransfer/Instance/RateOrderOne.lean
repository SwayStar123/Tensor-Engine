import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer
import TensorEngine.Proofs.LearningRateTransfer.RateMonotone
import TensorEngine.Proofs.LearningRateTransfer.Instance.RatePivots

/-! An O_P(n^(-1/3)) rate for every argmin selector of the executed one-step tanh loss at target 1 on [1, 5]: the
    output is η-Lipschitz on the good initialization event (`initialGood`), the n^(-1/2) rate holds with one constant
    on [1, 5] (`order_one_pivots`, `executed_rate_of_abs_le`), and a net of spacing ∝ ε gives
    P(sup |F_n − f| ≥ ε) ≤ P(bad) + O(1/(n ε³)); the window's separation turns this into the selector rate. -/

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open TrainBounds LearningRateTransferOneStep

/-- The executed one-step output is the step map of the learning-rate-free Gaussian initialization. -/
lemma executedOutput_eq_stepOutput (act dact dl : ℝ → ℝ) {n : ℕ} (Ws : Idx (tK 1 + 1) n → ℝ) (η : ℝ) :
    executedOutput act dact dl 1 1 n Ws η = stepOutput act dact dl (blk Ws 0)
      (fun i => ![gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ i, 0]) (initialV Ws) η := by
  have h0 (i : Fin n) : tRw act dact dl η 1 Ws i 0 = gaussianColumn Ws ⟨1, by unfold tK bsz; omega⟩ i :=
    congrFun (tG_zero_eq_gaussianColumn act dact dl η 1 n Ws) i
  have h1 (i : Fin n) : tRw act dact dl η 1 Ws i 1 = initialV Ws i :=
    congrFun (tG_one_eq_gaussianColumn act dact dl η 1 n Ws) i
  simp only [executedOutput, tState, stepOutput, h0, h1]

/-- On the good initialization event the executed one-step output is η-Lipschitz with a width-free constant. -/
theorem executed_lipschitz_of_initialGood {act dact dl : ℝ → ℝ} {κ b : ℝ} (hκ : 0 ≤ κ)
    (ha : ∀ x y, |act x - act y| ≤ κ * |x - y|) (hab : ∀ x, |act x| ≤ κ) (hdb : ∀ x, |dact x| ≤ κ)
    (hl : ∀ x y, |dl x - dl y| ≤ κ * |x - y|) (hl0 : |dl 0| ≤ κ) {n : ℕ} (hn : 0 < n)
    {Ws : Idx (tK 1 + 1) n → ℝ} (hgood : initialGood Ws) (η ζ : ℝ) (hζ : |ζ| ≤ b) :
    |executedOutput act dact dl 1 1 n Ws η - executedOutput act dact dl 1 1 n Ws ζ| ≤
      Real.sqrt (modulusSq κ (κ * (1 + κ * Real.sqrt 2)) 8 2 b) * |η - ζ| := by
  rw [executedOutput_eq_stepOutput, executedOutput_eq_stepOutput]
  exact step_output_lipschitz hκ (mul_nonneg hκ (add_nonneg zero_le_one (mul_nonneg hκ (Real.sqrt_nonneg 2))))
    (by norm_num) ha hab hdb hn _ _ _ hgood.1 hgood.2
    (initial_derivative_bound hκ (by norm_num) hab hl hl0 hn _ _ _ hgood.2) η ζ hζ

/-- One constant bounds every regularity quantity of tanh, its derivative and the target-one loss derivative. -/
lemma tanh_constants : ∃ κ : ℝ, 0 ≤ κ ∧
    (∀ x z, |Real.tanh x - Real.tanh z| ≤ κ * |x - z|) ∧
    (∀ x z, |(1 - Real.tanh x ^ 2) - (1 - Real.tanh z ^ 2)| ≤ κ * |x - z|) ∧
    (∀ x z : ℝ, |(x - 1) - (z - 1)| ≤ κ * |x - z|) ∧
    (∀ x, |Real.tanh x| ≤ κ) ∧ (∀ x, |1 - Real.tanh x ^ 2| ≤ κ) ∧ |(0 : ℝ) - 1| ≤ κ := by
  obtain ⟨Ka, -, ha⟩ := lip_tanh
  obtain ⟨Kd, -, hd⟩ := lip_dtanh
  have h1 : 1 ≤ max 1 (max Ka Kd) := le_max_left _ _
  refine ⟨max 1 (max Ka Kd), zero_le_one.trans h1,
    fun x z => (ha x z).trans (mul_le_mul_of_nonneg_right ((le_max_left _ _).trans (le_max_right _ _))
      (abs_nonneg _)),
    fun x z => (hd x z).trans (mul_le_mul_of_nonneg_right ((le_max_right _ _).trans (le_max_right _ _))
      (abs_nonneg _)),
    fun x z => ?_, fun x => (Real.abs_tanh_lt_one x).le.trans h1, fun x => ?_, ?_⟩
  · rw [sub_sub_sub_cancel_right]
    exact le_mul_of_one_le_left (abs_nonneg _) h1
  · rw [abs_of_nonneg (sub_nonneg.mpr (tanh_sq_le_one x))]
    linarith [sq_nonneg (Real.tanh x)]
  · rw [zero_sub, abs_neg, abs_one]
    exact h1

/-- A compact interval has an r-net of at most (b − a)/r + 1 points. -/
lemma interval_net {a b r : ℝ} (hab : a ≤ b) (hr : 0 < r) : ∃ N : Finset ℝ, (N.card : ℝ) ≤ (b - a) / r + 1 ∧
    (∀ ζ ∈ N, ζ ∈ Icc a b) ∧ ∀ η ∈ Icc a b, ∃ ζ ∈ N, |η - ζ| ≤ r := by
  have hL : 0 ≤ (b - a) / r := div_nonneg (by linarith) hr.le
  refine ⟨(Finset.range (⌊(b - a) / r⌋₊ + 1)).image fun k : ℕ => a + k * r, ?_, ?_, ?_⟩
  · refine (Nat.cast_le.mpr Finset.card_image_le).trans ?_
    rw [Finset.card_range, Nat.cast_add, Nat.cast_one]
    linarith [Nat.floor_le hL]
  · intro ζ hζ
    obtain ⟨k, hk, rfl⟩ := Finset.mem_image.mp hζ
    have hk' : (k : ℝ) ≤ (b - a) / r :=
      (Nat.cast_le.mpr (Nat.lt_succ_iff.mp (Finset.mem_range.mp hk))).trans (Nat.floor_le hL)
    rw [le_div_iff₀ hr] at hk'
    constructor <;> nlinarith [k.cast_nonneg (α := ℝ)]
  · intro η hη
    have hx : 0 ≤ (η - a) / r := div_nonneg (by linarith [hη.1]) hr.le
    have hmem : ⌊(η - a) / r⌋₊ ∈ Finset.range (⌊(b - a) / r⌋₊ + 1) :=
      Finset.mem_range.mpr (Nat.lt_succ_of_le (Nat.floor_le_floor
        (div_le_div_of_nonneg_right (by linarith [hη.2]) hr.le)))
    refine ⟨a + ⌊(η - a) / r⌋₊ * r, Finset.mem_image.mpr ⟨_, hmem, rfl⟩, ?_⟩
    have h1 := Nat.floor_le hx
    have h2 := Nat.lt_floor_add_one ((η - a) / r)
    rw [le_div_iff₀ hr] at h1
    rw [div_lt_iff₀ hr] at h2
    rw [abs_le]
    constructor <;> nlinarith

/-- The executed output is ε-uniformly close to its limit on [1, 5] outside the bad initialization event and an
    event of probability (16 C/ε + 1)(4 A/(n ε²) + B/n), one constant triple for every width and accuracy. -/
theorem order_one_uniform_deviation : ∃ C A B : ℝ, ∀ n : ℕ, 1 ≤ n → ∀ ε > 0,
    matsLaw (tK 1 + 1) n {Ws | ∃ η ∈ Icc (1 : ℝ) 5,
      ε ≤ |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws η -
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η|} ≤
      matsLaw (tK 1 + 1) n {Ws | ¬ initialGood Ws} +
        ENNReal.ofReal ((16 * C / ε + 1) * (4 * A / (n * ε ^ 2) + B / n)) := by
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_constants
  obtain ⟨lam, hlam, hpiv⟩ := order_one_pivots
  let C := Real.sqrt (modulusSq κ (κ * (1 + κ * Real.sqrt 2)) 8 2 5) + 1
  have hC : 0 < C := by positivity
  have hF (n : ℕ) (hn : 0 < n) (Ws : Idx (tK 1 + 1) n → ℝ) (hgood : initialGood Ws) (η ζ : ℝ)
      (hζ : ζ ∈ Icc (1 : ℝ) 5) :
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws η -
        executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws ζ| ≤ C * |η - ζ| :=
    (executed_lipschitz_of_initialGood hκ ha hab hdb hl hl0 hn hgood η ζ
      (abs_le.mpr ⟨by linarith [hζ.1], hζ.2⟩)).trans
      (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right zero_le_one) (abs_nonneg _))
  have hE : Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws : Idx (tK 1 + 1) n → ℝ | 0 < n ∧ initialGood Ws}ᶜ)
      atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (initialGood_bad_limit 1)
      (Eventually.of_forall fun _ => zero_le) (eventually_atTop.mpr ⟨1, fun n hn => measure_mono ?_⟩)
    intro Ws hWs hgood
    exact hWs ⟨hn, hgood⟩
  have hf := limit_lipschitz_of_high_probability (matsLaw (tK 1 + 1))
    (executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1)
    (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1) (Icc 1 5)
    (fun n => {Ws | 0 < n ∧ initialGood Ws}) C (fun n Ws hWs η _ ζ hζ => hF n hWs.1 Ws hWs.2 η ζ hζ) hE
    (fun _ _ => tExec_out_limit_free ⟨κ, hκ, ha⟩ ⟨κ, hκ, hd⟩ hdb ⟨κ, hκ, hl⟩ le_rfl)
  let A := (trainingRate κ lam 5 1).A
  let B := (trainingRate κ lam 5 1).B
  refine ⟨C, A, B, fun n hn ε hε => ?_⟩
  obtain ⟨N, hcard, hN, hcover⟩ := interval_net (by norm_num : (1 : ℝ) ≤ 5) (div_pos hε (by positivity : 0 < 4 * C))
  have hsplit : ε = ε / 2 + 2 * C * (ε / (4 * C)) := by
    field_simp
    ring
  have hsub := uniform_bad_subset_net_bad
    (executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n)
    (limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1) (Icc 1 5) N
    {Ws | initialGood Ws} C (ε / (4 * C)) (ε / 2) hC.le hN hcover
    (fun Ws hgood η _ ζ hζ => hF n hn Ws hgood η ζ hζ) hf
  rw [← hsplit] at hsub
  have hx : (A / (n * (ε / 2) ^ 2) + B / n) = 4 * A / (n * ε ^ 2) + B / n := by
    field_simp
    ring
  have hcard' : ((N.card : ℝ)) ≤ 16 * C / ε + 1 := by
    refine hcard.trans (le_of_eq ?_)
    field_simp
    ring
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add le_rfl ?_))
  have hset : {Ws : Idx (tK 1 + 1) n → ℝ | ∃ ζ ∈ N, ε / 2 ≤
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws ζ -
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ζ|} =
      ⋃ ζ ∈ N, {Ws | ε / 2 ≤
      |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws ζ -
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ζ|} := by
    ext Ws
    simp
  rw [hset]
  refine (measure_biUnion_finset_le _ _).trans ((Finset.sum_le_sum fun ζ hζ =>
    executed_rate_of_abs_le (b := 5) ha hd hl (hab 0) hdb hl0
      (by rw [abs_of_pos (by linarith [(hN ζ hζ).1]), abs_of_pos (by norm_num : (0 : ℝ) < 5)]; exact (hN ζ hζ).2)
      hlam (hpiv ζ (hN ζ hζ)) le_rfl n hn (ε / 2) (by positivity)).trans ?_)
  rw [Finset.sum_const, nsmul_eq_mul, hx, ENNReal.ofReal_mul (by positivity)]
  exact mul_le_mul_left (by rw [← ENNReal.ofReal_natCast]; exact ENNReal.ofReal_le_ofReal hcard') _

/-- Uniform ε-closeness on [1, 5] with 2ε below the coarse gap puts every argmin within 2048 ε of the root. -/
lemma argmin_close {Fn f : ℝ → ℝ} {ηStar x ε : ℝ} (hStar : ηStar ∈ Icc (1 : ℝ) 5) (hroot : f ηStar = 1)
    (hwide : ∀ η ∈ Icc (1 : ℝ) 5, min (1 / 20) (1 / 1024 * |η - ηStar|) ≤ |f η - 1|)
    (harg : IsArgminOn (fun η => (Fn η - 1) ^ 2 / 2) 1 5 x) (hε : 2 * ε ≤ 1 / 20)
    (hclose : ∀ η ∈ Icc (1 : ℝ) 5, |Fn η - f η| < ε) : |x - ηStar| < 2048 * ε := by
  have hle : |Fn x - 1| ≤ |Fn ηStar - 1| := by
    have h := harg.2 ηStar hStar
    exact sq_le_sq.mp (by simp only at h; linarith)
  have h1 := hclose x harg.1
  have h2 := hclose ηStar hStar
  rw [hroot] at h2
  have hfx : |f x - 1| < 2 * ε := by
    calc |f x - 1| ≤ |f x - Fn x| + |Fn x - 1| := abs_sub_le _ _ _
      _ < 2 * ε := by
        rw [abs_sub_comm] at h1
        linarith
  have hm := (hwide x harg.1).trans_lt hfx
  rw [min_lt_iff] at hm
  rcases hm with h | h
  · linarith
  · linarith

/-- **Order-one argmin rate.** Given the certified window, the limit output at target 1 has a unique root η* on
    [1, 5], η* ∈ (3, 5), and every argmin selector of the executed post-step loss on [1, 5] satisfies
    limsup_n P(n^(1/3) |η̂_n − η*| ≥ t) ≤ K/t³ for every t > 0, with one constant K: η̂_n − η* = O_P(n^(-1/3)). -/
theorem tanh_one_step_order_one_argmin_rate (w : OrderOneWindow 1 3 5 (1 / 20) (1 / 1024)) :
    ∃ ηStar ∈ Ioo (3 : ℝ) 5,
      limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 ηStar = 1 ∧
      (∀ η ∈ Icc (1 : ℝ) 5,
        limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η = 1 → η = ηStar) ∧
      ∃ K : ℝ, ∀ eta : ∀ n, (Idx (tK 1 + 1) n → ℝ) → ℝ,
        (∀ n Ws, IsArgminOn (executedSquaredLoss Real.tanh (fun x => 1 - Real.tanh x ^ 2)
          (fun f => f - 1) 1 1 1 n Ws) 1 5 (eta n Ws)) →
        ∀ t > 0, limsup (fun n => matsLaw (tK 1 + 1) n
          {Ws | t ≤ (n : ℝ) ^ ((1 : ℝ) / 3) * |eta n Ws - ηStar|}) atTop ≤ ENNReal.ofReal (K / t ^ 3) := by
  obtain ⟨ηStar, hStar, hroot, -, -, hwide, huniq, -⟩ := order_one_window_root_selector w
  obtain ⟨C, A, B, hdev⟩ := order_one_uniform_deviation
  refine ⟨ηStar, hStar, hroot, huniq, 64 * C * A * 2048 ^ 3, fun eta harg t ht => ?_⟩
  have hStar' : ηStar ∈ Icc (1 : ℝ) 5 := ⟨by linarith [hStar.1], hStar.2.le⟩
  let s : ℕ → ℝ := fun n => (n : ℝ) ^ ((1 : ℝ) / 3)
  let ε : ℕ → ℝ := fun n => t / (2048 * s n)
  have hs : Tendsto s atTop atTop := (tendsto_rpow_atTop (by norm_num)).comp tendsto_natCast_atTop_atTop
  have hs_pos (n : ℕ) (hn : 1 ≤ n) : 0 < s n := Real.rpow_pos_of_pos (by exact_mod_cast hn) _
  have hs_cube (n : ℕ) : s n ^ 3 = n := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (Nat.cast_nonneg n)]
    norm_num
  let h : ℕ → ℝ := fun n => (16 * C / ε n + 1) * (4 * A / (n * ε n ^ 2) + B / n)
  have hlim : Tendsto h atTop (𝓝 (64 * C * A * 2048 ^ 3 / t ^ 3)) := by
    have hu := tendsto_inv_atTop_zero.comp hs
    have hpoly : Tendsto (fun n => 64 * C * A * 2048 ^ 3 / t ^ 3 + 16 * C * 2048 * B / t * (s n)⁻¹ ^ 2 +
        4 * A * 2048 ^ 2 / t ^ 2 * (s n)⁻¹ + B * (s n)⁻¹ ^ 3) atTop
        (𝓝 (64 * C * A * 2048 ^ 3 / t ^ 3 + 16 * C * 2048 * B / t * 0 ^ 2 + 4 * A * 2048 ^ 2 / t ^ 2 * 0 +
          B * 0 ^ 3)) :=
      ((tendsto_const_nhds.add ((hu.pow 2).const_mul _)).add (hu.const_mul _)).add ((hu.pow 3).const_mul _)
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, add_zero] at hpoly
    refine hpoly.congr' (eventually_atTop.mpr ⟨1, fun n hn => ?_⟩)
    have hsn := (hs_pos n hn).ne'
    simp only [h, ε, ← hs_cube n]
    field_simp
    ring
  have hg : Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | ¬ initialGood Ws} + ENNReal.ofReal (h n)) atTop
      (𝓝 (ENNReal.ofReal (64 * C * A * 2048 ^ 3 / t ^ 3))) := by
    simpa using (initialGood_bad_limit 1).add ((ENNReal.continuous_ofReal.tendsto _).comp hlim)
  rw [← hg.limsup_eq]
  refine limsup_le_limsup (eventually_atTop.mpr ?_)
  obtain ⟨n₀, hn₀⟩ := eventually_atTop.mp (hs.eventually_ge_atTop (40 * t / 2048))
  refine ⟨max 1 n₀, fun n hn => ?_⟩
  have hn1 : 1 ≤ n := (le_max_left _ _).trans hn
  have hsn := hs_pos n hn1
  have hden : 0 < 2048 * s n := mul_pos (by norm_num) hsn
  have hεpos : 0 < ε n := div_pos ht hden
  have hε : 2 * ε n ≤ 1 / 20 := by
    have hbig := hn₀ n ((le_max_right _ _).trans hn)
    have : ε n ≤ 1 / 40 := by
      rw [div_le_iff₀ hden]
      linarith
    linarith
  refine (measure_mono fun Ws hWs => ?_).trans (hdev n hn1 (ε n) hεpos)
  by_contra hfar
  simp only [mem_ofPred_eq, not_exists, not_and, not_le] at hfar
  have hclose := argmin_close hStar' hroot hwide (harg n Ws) hε hfar
  have : s n * |eta n Ws - ηStar| < t := by
    calc s n * |eta n Ws - ηStar| < s n * (2048 * ε n) := mul_lt_mul_of_pos_left hclose hsn
      _ = t := by
        simp only [ε]
        field_simp
  exact absurd hWs (not_le.mpr this)

end TensorEngine.LearningRateTransfer.Instance

#print axioms TensorEngine.LearningRateTransfer.Instance.order_one_uniform_deviation
#print axioms TensorEngine.LearningRateTransfer.Instance.tanh_one_step_order_one_argmin_rate
