import TensorEngine.Proofs.LearningRateTransfer.TrainTransfer
import TensorEngine.Proofs.LearningRateTransfer.Instance.RatePivots
import TensorEngine.Proofs.LearningRateTransfer.RateMonotone

/-! An O_P(n^(-1/3)) rate for every argmin selector of the executed one-step tanh loss at target 1 on [1, 5]: the
    output is η-Lipschitz on the good initialization event (`initialGood`), the n^(-1/2) rate holds with one constant
    on [1, 5] (`order_one_pivots`), and a net of spacing ∝ ε gives P(sup |F_n − f| ≥ ε) ≤ P(bad) + O(1/(n ε³))
    (`executed_uniform_rate_on_event`); the window's separation turns this into the selector rate. -/

open MeasureTheory Set Filter Topology
open TensorEngine.Programs TensorEngine.Programs.GenX

noncomputable section

namespace TensorEngine.LearningRateTransfer.Instance

open TrainBounds LearningRateTransferOneStep

/-- The bad initialization event vanishes, and outside it the executed output is ε-uniformly close to its limit on
    [1, 5] except on an event of probability (16 C/ε + 1)(4 A/(n ε²) + B/n), one constant triple for every width and
    accuracy. -/
theorem order_one_uniform_deviation :
    Tendsto (fun n => matsLaw (tK 1 + 1) n {Ws | ¬ initialGood Ws}) atTop (𝓝 0) ∧
    ∃ C A B : ℝ, ∀ n : ℕ, 1 ≤ n → ∀ ε > 0,
      matsLaw (tK 1 + 1) n {Ws | ∃ η ∈ Icc (1 : ℝ) 5,
        ε ≤ |executedOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 n Ws η -
          limitingOutput Real.tanh (fun x => 1 - Real.tanh x ^ 2) (fun f => f - 1) 1 1 η|} ≤
        matsLaw (tK 1 + 1) n {Ws | ¬ initialGood Ws} +
          ENNReal.ofReal ((16 * C / ε + 1) * (4 * A / (n * ε ^ 2) + B / n)) := by
  obtain ⟨κ, hκ, ha, hd, hl, hab, hdb, hl0⟩ := tanh_regular 1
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
  refine ⟨initialGood_bad_limit 1, C, A, B, fun n hn ε hε => ?_⟩
  obtain ⟨N, hcard, hN, hcover⟩ := interval_net (by norm_num : (1 : ℝ) ≤ 5) (div_pos hε (by positivity : 0 < 4 * C))
  have hsplit : ε = ε / 2 + 2 * C * (ε / (4 * C)) := by
    field_simp
    ring
  have hx : (A / (n * (ε / 2) ^ 2) + B / n) = 4 * A / (n * ε ^ 2) + B / n := by
    field_simp
    ring
  have hcard' : ((N.card : ℝ)) ≤ 16 * C / ε + 1 := by
    refine hcard.trans (le_of_eq ?_)
    field_simp
    ring
  have hrate := executed_uniform_rate_on_event (b := 5) ha hd hl (hab 0) hdb hl0 hlam le_rfl (Icc 1 5) N
    (fun ζ hζ => abs_le_abs_of_nonneg (by linarith [(hN ζ hζ).1]) (hN ζ hζ).2) (fun ζ hζ => hpiv ζ (hN ζ hζ)) n hn
    {Ws | initialGood Ws} C (ε / (4 * C)) (ε / 2) (by positivity) hC.le hN hcover
    (fun Ws hgood η _ ζ hζ => hF n hn Ws hgood η ζ hζ) hf
  rw [← hsplit, hx] at hrate
  refine hrate.trans (add_le_add le_rfl ?_)
  have hc : (N.card : ENNReal) ≤ ENNReal.ofReal (16 * C / ε + 1) := by
    rw [← ENNReal.ofReal_natCast]
    exact ENNReal.ofReal_le_ofReal hcard'
  rw [ENNReal.ofReal_mul (by positivity)]
  exact mul_le_mul_left hc _

/-- Uniform ε-closeness on [1, 5] with 2ε below the coarse gap puts every argmin within 2048 ε of the root. -/
lemma argmin_close {Fn f : ℝ → ℝ} {ηStar x ε : ℝ} (hStar : ηStar ∈ Icc (1 : ℝ) 5) (hroot : f ηStar = 1)
    (hwide : ∀ η ∈ Icc (1 : ℝ) 5, min (1 / 20) (1 / 1024 * |η - ηStar|) ≤ |f η - 1|)
    (harg : IsArgminOn (fun η => (Fn η - 1) ^ 2 / 2) 1 5 x) (hε : 2 * ε ≤ 1 / 20)
    (hclose : ∀ η ∈ Icc (1 : ℝ) 5, |Fn η - f η| < ε) : |x - ηStar| < 2048 * ε := by
  have hle : |Fn x - 1| ≤ |Fn ηStar - 1| := by
    have h := harg.2 ηStar hStar
    simp only at h
    exact sq_le_sq.mp (by linarith)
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
  rcases hm with h | h <;> linarith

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
  obtain ⟨hbad, C, A, B, hdev⟩ := order_one_uniform_deviation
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
    simpa using hbad.add ((ENNReal.continuous_ofReal.tendsto _).comp hlim)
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

