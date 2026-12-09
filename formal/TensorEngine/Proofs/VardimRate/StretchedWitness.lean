/- P444 §4 item 4, necessity (A Thm 1.6, B Thm T1.B2): the witnesses W1 (one MatMul of the ones vector, test `x` or
   `|x|^(pψ+1)`) and W2 (`g² = B |A 1|^(p+1)`, test `min(|x|, 1)`) deviate with probability at least
   `exp (-a n^β)` for every `a > 0` at a small enough tolerance (Mills ratio, one big jump), so under the product
   coupling the second Borel–Cantelli lemma forces `Σ exp (-a w^β) < ∞`. A subsequence with bounded `w` keeps
   `n_{c₀}` bounded, where W1 deviates by 1 with probability bounded below, so a.s. convergence also forces
   `w → ∞`. -/
import TensorEngine.Proofs.VardimRate.SlowMin
import TensorEngine.Proofs.VardimRate.StretchedSchedule

open MeasureTheory ProbabilityTheory Filter Finset
open scoped NNReal ENNReal Topology

noncomputable section

namespace TensorEngine.VardimReal

variable {C : Type}

/-- For large `n`, an `L²` i.i.d. average stays above its mean minus `t` with probability at least `1 / 2`. -/
private lemma iid_average_ge_half {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) (hf : Measurable f) (h2 : MemLp f 2 μ) {t : ℝ} (ht : 0 < t) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      (1 / 2 : ℝ≥0∞) ≤ (Measure.pi fun _ : Fin n => μ) {x | (∫ y, f y ∂μ) - t ≤ (∑ i, f (x i)) / n} := by
  let M : ℝ := ((4 * ((1 : ℕ) : ℝ)) ^ (2 * 1) * ∫ y, |f y| ^ (2 * 1) ∂μ) / t ^ (2 * 1)
  obtain ⟨K, hK⟩ := exists_nat_gt (2 * M)
  refine ⟨K + 1, fun n hn => ?_⟩
  have hn_pos : 0 < n := by omega
  have hnR : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
  let B : Set (Fin n → Ω) := {x | (∫ y, f y ∂μ) - t ≤ (∑ i, f (x i)) / n}
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((Finset.measurable_sum Finset.univ fun i _ => hf.comp (measurable_pi_apply i)).div_const _)
  have h2' : MemLp f (2 * ((1 : ℕ) : ℝ≥0∞)) μ := by
    simpa only [Nat.cast_one, mul_one] using h2
  -- Falling below `E f - t` forces the absolute deviation from `E f` to be at least `t`.
  have hsub : Bᶜ ⊆ {x : Fin n → Ω | t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|} := by
    intro x hx
    change ¬ (∫ y, f y ∂μ) - t ≤ (∑ i, f (x i)) / n at hx
    have hlt : (∑ i, f (x i)) / n < (∫ y, f y ∂μ) - t := not_le.1 hx
    change t ≤ |(∑ i, f (x i)) / n - ∫ y, f y ∂μ|
    rw [abs_sub_comm]
    exact le_trans (by linarith) (le_abs_self _)
  have hM_le : M / (n : ℝ) ≤ 1 / 2 := by
    have h2Mn : 2 * M ≤ (n : ℝ) := hK.le.trans (by exact_mod_cast (show K ≤ n by omega))
    rw [div_le_iff₀ hnR]
    linarith
  have hhalf : ENNReal.ofReal (1 / 2) = 1 / 2 := by
    rw [ENNReal.ofReal_div_of_pos zero_lt_two, ENNReal.ofReal_one, ENNReal.ofReal_eq_ofNat.2 rfl]
  have htail : (Measure.pi fun _ : Fin n => μ) Bᶜ ≤ 1 / 2 := by
    refine (measure_mono hsub).trans
      ((Forward.iid_average_tail_even μ f one_pos hf h2' ht hn_pos).trans ?_)
    rw [pow_one, ← div_div, ← hhalf]
    exact ENNReal.ofReal_le_ofReal hM_le
  have hadd : (1 / 2 : ℝ≥0∞) + 1 / 2 = 1 := by
    rw [← hhalf, ← ENNReal.ofReal_add (by positivity) (by positivity), add_halves, ENNReal.ofReal_one]
  have hle : (1 / 2 : ℝ≥0∞) + (Measure.pi fun _ : Fin n => μ) Bᶜ ≤
      (Measure.pi fun _ : Fin n => μ) B + (Measure.pi fun _ : Fin n => μ) Bᶜ := by
    calc
      (1 / 2 : ℝ≥0∞) + (Measure.pi fun _ : Fin n => μ) Bᶜ ≤ 1 / 2 + 1 / 2 := add_le_add le_rfl htail
      _ = 1 := hadd
      _ = (Measure.pi fun _ : Fin n => μ) B + (Measure.pi fun _ : Fin n => μ) Bᶜ :=
        (prob_add_prob_compl hB).symm
  exact ENNReal.le_of_add_le_add_right (measure_ne_top _ _) hle

/-- One big jump: off an event of probability at most one half the other coordinates keep the i.i.d. average near
    its mean, so one coordinate above `2 n t` lifts the average by `t`. -/
theorem iid_average_big_jump {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (f : Ω → ℝ) (hf : Measurable f) (h2 : MemLp f 2 μ) {t : ℝ} (ht : 0 < t) :
    ∃ N : ℕ, ∀ n : ℕ, N ≤ n →
      μ {x | 2 * n * t ≤ f x} / 2 ≤ (Measure.pi fun _ : Fin n => μ) {x | (∫ y, f y ∂μ) + t ≤ (∑ i, f (x i)) / n} := by
  let m : ℝ := ∫ y, f y ∂μ
  obtain ⟨N₁, hN₁⟩ := iid_average_ge_half μ f hf h2 (half_pos ht)
  obtain ⟨K, hK⟩ := exists_nat_gt (2 * |m| / t)
  refine ⟨max N₁ K + 2, fun n hn => ?_⟩
  -- Split coordinate 0 from the remaining `k = n - 1` coordinates.
  obtain ⟨k, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  have hk_pos : 0 < k := by omega
  have hkR : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk_pos
  have hnR : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := by positivity
  let A : Set Ω := {y | 2 * ((k + 1 : ℕ) : ℝ) * t ≤ f y}
  let B : Set (Fin k → Ω) := {z | m - t / 2 ≤ (∑ i : Fin k, f (z i)) / k}
  have hA : MeasurableSet A := measurableSet_le measurable_const hf
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((Finset.measurable_sum Finset.univ fun i _ => hf.comp (measurable_pi_apply i)).div_const _)
  have hB_half : (1 / 2 : ℝ≥0∞) ≤ (Measure.pi fun _ : Fin k => μ) B := by
    have hkN₁ : N₁ ≤ k := by
      have := le_max_left N₁ K
      omega
    exact hN₁ k hkN₁
  let e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => Ω) 0
  have hmp : MeasurePreserving e (Measure.pi fun _ : Fin (k + 1) => μ)
      (μ.prod (Measure.pi fun _ : Fin k => μ)) :=
    measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => μ) 0
  -- A jump of `2 (k + 1) t` in coordinate 0 offsets both the `-t/2` slack and the mean `m`.
  have hinc : e ⁻¹' (A ×ˢ B) ⊆ {x : Fin (k + 1) → Ω | m + t ≤ (∑ i, f (x i)) / ((k + 1 : ℕ) : ℝ)} := by
    intro x hx
    have hex : e x = (x 0, Fin.removeNth 0 x) := rfl
    rw [Set.mem_preimage, hex, Set.mem_prod, Fin.removeNth_zero] at hx
    have hx0 : 2 * ((k + 1 : ℕ) : ℝ) * t ≤ f (x 0) := hx.1
    have hxt : m - t / 2 ≤ (∑ i : Fin k, f (x i.succ)) / k := hx.2
    have htail_sum : (k : ℝ) * (m - t / 2) ≤ ∑ i : Fin k, f (x i.succ) := by
      rwa [le_div_iff₀ hkR, mul_comm] at hxt
    have hkK_nat : K ≤ k := by
      have := le_max_right N₁ K
      omega
    have hkK : 2 * |m| / t ≤ (k : ℝ) := hK.le.trans (by exact_mod_cast hkK_nat)
    have hm_bound : 2 * |m| ≤ (k : ℝ) * t := (div_le_iff₀ ht).1 hkK
    have hm_le : m ≤ (k : ℝ) * t / 2 := by linarith [le_abs_self m]
    change m + t ≤ (∑ i : Fin (k + 1), f (x i)) / ((k + 1 : ℕ) : ℝ)
    rw [le_div_iff₀ hnR, Fin.sum_univ_succ]
    push_cast at hx0 ⊢
    nlinarith
  calc
    μ A / 2 = μ A * (1 / 2) := by rw [div_eq_mul_inv, one_div]
    _ ≤ μ A * (Measure.pi fun _ : Fin k => μ) B := mul_le_mul' le_rfl hB_half
    _ = (μ.prod (Measure.pi fun _ : Fin k => μ)) (A ×ˢ B) := (Measure.prod_prod A B).symm
    _ = (Measure.pi fun _ : Fin (k + 1) => μ) (e ⁻¹' (A ×ˢ B)) :=
      (hmp.measure_preimage (hA.prod hB).nullMeasurableSet).symm
    _ ≤ _ := measure_mono hinc

/-- P444 W1: one forward MatMul of the ones vector inside class `c₀`; its rows are i.i.d. `N(0, 1)`. -/
def onesSpec (c₀ : C) : Spec C where
  M := 1
  source := fun _ => c₀
  target := fun _ => c₀
  mat := fun _ => 0
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun _ _ _ => 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => c₀

/-- P444 W2: `g¹ = A 1`, then `g² = B |g¹|^(p+1)`, both matrices inside class `c₀`. -/
def jumpSpec (c₀ : C) (p : ℕ) : Spec C where
  M := 2
  source := fun _ => c₀
  target := fun _ => c₀
  mat := fun k => if k = 0 then 0 else 1
  tr := fun _ => false
  σ := fun _ => 1
  φ := fun k _ u => if h : 0 < k then |u ⟨0, h⟩| ^ (p + 1) else 1
  ψ := fun _ _ _ => 0
  momentClass := fun _ => c₀

/-- Coordinate power `|u j| ^ (p + 1)` is pseudo-Lipschitz of degree `p` with constant `p + 1`. -/
private lemma pseudoLipschitz_abs_coord_pow {k : ℕ} (j : Fin k) (p : ℕ) :
    Limits.PseudoLipschitz (fun u : Fin k → ℝ => |u j| ^ (p + 1)) (p + 1) p := by
  intro u v
  have h := abs_pow_sub_pow_le |u j| |v j| (p + 1)
  simp only [Nat.add_sub_cancel, abs_abs] at h
  have hd : |(|u j| - |v j|)| ≤ ‖u - v‖ :=
    (abs_abs_sub_abs_le_abs_sub (u j) (v j)).trans
      (by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u - v) j)
  have hm : max |u j| |v j| ≤ 1 + ‖u‖ + ‖v‖ := by
    have hu : |u j| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u j
    have hv : |v j| ≤ ‖v‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm v j
    exact max_le (by linarith [norm_nonneg v]) (by linarith [norm_nonneg u])
  have hmp : max |u j| |v j| ^ p ≤ (1 + ‖u‖ + ‖v‖) ^ p :=
    pow_le_pow_left₀ (le_max_of_le_left (abs_nonneg _)) hm p
  calc
    |(|u j| ^ (p + 1) - |v j| ^ (p + 1))|
        ≤ |(|u j| - |v j|)| * ↑(p + 1) * max |u j| |v j| ^ p := h
    _ ≤ ‖u - v‖ * ↑(p + 1) * (1 + ‖u‖ + ‖v‖) ^ p :=
      mul_le_mul (mul_le_mul_of_nonneg_right hd (by positivity)) hmp
        (pow_nonneg (le_max_of_le_left (abs_nonneg _)) p) (by positivity)
    _ = ((p : ℝ) + 1) * (1 + ‖u‖ + ‖v‖) ^ p * ‖u - v‖ := by
      push_cast
      ring

/-- Truncated coordinate magnitude `min |u j| 1` is 1-Lipschitz (degree 0). -/
private lemma pseudoLipschitz_min_abs_coord {k : ℕ} (j : Fin k) :
    Limits.PseudoLipschitz (fun u : Fin k → ℝ => min |u j| 1) 1 0 := by
  intro u v
  simp only [pow_zero, mul_one, one_mul]
  calc
    |(min |u j| 1 - min |v j| 1)| ≤ max |(|u j| - |v j|)| |1 - 1| :=
      abs_min_sub_min_le_max |u j| 1 |v j| 1
    _ = |(|u j| - |v j|)| := by
      rw [sub_self, abs_zero, max_eq_left (abs_nonneg _)]
    _ ≤ |u j - v j| := abs_abs_sub_abs_le_abs_sub (u j) (v j)
    _ ≤ ‖u - v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u - v) j

variable [Fintype C] in
theorem onesSpec_program (c₀ : C) (p : ℕ) : PLProgram (onesSpec c₀) 1 0 p ∧ (onesSpec c₀).Forward 1 := by
  refine ⟨⟨le_rfl, fun _ _ _ _ _ => rfl, fun _ _ u v => ?_⟩, fun _ _ => rfl⟩
  simp only [onesSpec, sub_self, abs_zero, zero_mul, le_refl]

variable [Fintype C] in
theorem jumpSpec_program (c₀ : C) (p : ℕ) : PLProgram (jumpSpec c₀ p) 2 (p + 1) p ∧ (jumpSpec c₀ p).Forward 2 := by
  refine ⟨⟨by positivity, fun _ _ _ _ _ => rfl, fun k _ u v => ?_⟩, fun _ _ => rfl⟩
  by_cases hk : 0 < k
  · simpa only [jumpSpec, dif_pos hk, one_mul] using pseudoLipschitz_abs_coord_pow ⟨0, hk⟩ p u v
  · simp only [jumpSpec, dif_neg hk, mul_one, sub_self, abs_zero]
    positivity

variable [Fintype C] [Nonempty C] [DecidableEq C]

/-- Absorbing the Mills prefactor yields `exp (-t^2) ≤ P(|Z| ≥ t) / 4` for large `t`. -/
private lemma stdGaussian_abs_tail_exp_sq :
    ∃ T₀ : ℝ, 1 ≤ T₀ ∧ ∀ t : ℝ, T₀ ≤ t →
      ENNReal.ofReal (Real.exp (-(t ^ 2))) ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 4 := by
  let C₀ : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi)
  have hC₀ : 0 < C₀ := by
    dsimp only [C₀]
    positivity
  let T₀ : ℝ := max 1 (8 / C₀)
  refine ⟨T₀, le_max_left _ _, fun t ht => ?_⟩
  have ht1 : 1 ≤ t := (le_max_left _ _).trans ht
  have ht0 : 0 < t := zero_lt_one.trans_le ht1
  have h8 : 8 / C₀ ≤ t := (le_max_right _ _).trans ht
  have hpre : t ≤ (C₀ / 4) * Real.exp (t ^ 2 / 2) := by
    have h1 : t ^ 2 / 2 ≤ Real.exp (t ^ 2 / 2) := by
      linarith [Real.add_one_le_exp (t ^ 2 / 2)]
    have h2 : 8 ≤ C₀ * t := by linarith [(div_le_iff₀ hC₀).1 h8]
    calc
      t = (8 * t) / 8 := by ring
      _ ≤ ((C₀ * t) * t) / 8 := by gcongr
      _ = (C₀ / 4) * (t ^ 2 / 2) := by ring
      _ ≤ (C₀ / 4) * Real.exp (t ^ 2 / 2) := mul_le_mul_of_nonneg_left h1 (by positivity)
  have hexp_le : Real.exp (-(t ^ 2)) ≤ (C₀ * Real.exp (-t ^ 2 / 2) / t) / 4 := by
    have hmul : Real.exp (-(t ^ 2)) * Real.exp (t ^ 2 / 2) = Real.exp (-t ^ 2 / 2) := by
      rw [← Real.exp_add]
      congr 1
      ring
    rw [le_div_iff₀ (by norm_num : (0 : ℝ) < 4), le_div_iff₀ ht0]
    calc
      Real.exp (-(t ^ 2)) * 4 * t
          ≤ Real.exp (-(t ^ 2)) * 4 * ((C₀ / 4) * Real.exp (t ^ 2 / 2)) :=
        mul_le_mul_of_nonneg_left hpre (by positivity)
      _ = C₀ * (Real.exp (-(t ^ 2)) * Real.exp (t ^ 2 / 2)) := by ring
      _ = C₀ * Real.exp (-t ^ 2 / 2) := by rw [hmul]
  calc
    ENNReal.ofReal (Real.exp (-(t ^ 2)))
        ≤ ENNReal.ofReal ((C₀ * Real.exp (-t ^ 2 / 2) / t) / 4) := ENNReal.ofReal_le_ofReal hexp_le
    _ = ENNReal.ofReal (C₀ * Real.exp (-t ^ 2 / 2) / t) / 4 := by
      rw [ENNReal.ofReal_div_of_pos (by norm_num : (0 : ℝ) < 4), ENNReal.ofReal_eq_ofNat.2 rfl]
    _ ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 4 :=
      ENNReal.div_le_div_right (VardimRate.stdGaussian_abs_tail_lower t ht1) 4

omit [Fintype C] [Nonempty C] in
/-- The executed output rows of W1 inside class `c₀` are i.i.d. `N(0, 1)`. -/
theorem onesSpec_row_law (c₀ : C) (n : C → ℕ) (hn : 0 < n c₀) :
    MeasurePreserving (fun (W : WIdx (onesSpec c₀) n → ℝ) (i : Fin (n c₀)) =>
      history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0)
      (law (onesSpec c₀) n) (Programs.stdPi (n c₀)) := by
  let g : Fin (n c₀) × Fin (n c₀) → WIdx (onesSpec c₀) n := fun p => ⟨(⟨0, Nat.one_pos⟩ : Fin 1), p⟩
  have hg : Function.Injective g := fun _ _ h => eq_of_heq (Sigma.mk.inj h).2
  have hsel : MeasurePreserving (fun (W : WIdx (onesSpec c₀) n → ℝ) p => W (g p))
      (law (onesSpec c₀) n) (Programs.stdG (Fin (n c₀) × Fin (n c₀))) :=
    ⟨measurable_pi_iff.2 fun p => measurable_pi_apply (g p), Programs.stdG_map_comp hg⟩
  have heq : (fun (W : WIdx (onesSpec c₀) n → ℝ) (i : Fin (n c₀)) =>
      history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0) =
      (fun z : Fin (n c₀) × Fin (n c₀) → ℝ =>
        Ops.linear (1 / Real.sqrt (n c₀)) (fun i l => z (i, l)) (fun _ => 1)) ∘
      (fun W p => W (g p)) := by
    funext W i
    simp only [history, Spec.outputClass, onesSpec, Bool.false_eq_true, if_false]
    rw [if_pos trivial]
    change execute (onesSpec c₀) n W 1 (Fin.last 0) i = _
    rw [execute, Fin.snoc_last]
    simp only [next, factor, matrix, input, onesSpec, Bool.false_eq_true, if_false, mul_one]
    exact Programs.eg_of_lt _ i
  rw [heq]
  exact (GaussianInputs.onesBlock_law (n c₀) (n c₀) hn).comp hsel

omit [Fintype C] [Nonempty C] in
/-- The linear class average of W1 has law `N(0, 1 / n_{c₀})`. -/
theorem onesSpec_avg_law (c₀ : C) (n : C → ℕ) (hn : 0 < n c₀) :
    MeasurePreserving (fun W : WIdx (onesSpec c₀) n → ℝ =>
      empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0))
      (law (onesSpec c₀) n) (gaussianReal 0 ((n c₀ : ℝ)⁻¹).toNNReal) := by
  have hsum : MeasurePreserving (fun x : Fin (n c₀) → ℝ => ∑ i : Fin (n c₀), x i * (n c₀ : ℝ)⁻¹)
      (Programs.stdPi (n c₀)) (gaussianReal 0 ((n c₀ : ℝ)⁻¹).toNNReal) := by
    have hvar : (∑ _i : Fin (n c₀), ((n c₀ : ℝ)⁻¹) ^ 2) = (n c₀ : ℝ)⁻¹ := by
      have hm : (n c₀ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, pow_two]
      rw [← mul_assoc, mul_inv_cancel₀ hm, one_mul]
    exact ⟨by fun_prop, (Programs.Stab.map_sum_gaussian fun _ : Fin (n c₀) => (n c₀ : ℝ)⁻¹).trans (by rw [hvar])⟩
  have heq : (fun W : WIdx (onesSpec c₀) n → ℝ =>
      empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0)) =
      (fun x : Fin (n c₀) → ℝ => ∑ i : Fin (n c₀), x i * (n c₀ : ℝ)⁻¹) ∘
      (fun W i => history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0) := by
    funext W
    simp only [Function.comp_apply, empiricalAverage, div_eq_mul_inv, Finset.sum_mul]
  rw [heq]
  exact hsum.comp (onesSpec_row_law c₀ n hn)

omit [Fintype C] [Nonempty C] in
/-- Exact Gaussian tail identity for W1 with the linear test. -/
theorem onesSpec_linear_tail_eq (c₀ : C) (n : C → ℕ) (hn : 0 < n c₀) (ε : ℝ) :
    law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|} =
      gaussianReal 0 1 {z : ℝ | ε * Real.sqrt (n c₀) ≤ |z|} := by
  have hlim : (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0) = 0 := by
    simpa only [Spec.outputClass, onesSpec, Bool.false_eq_true, if_false] using
      VardimRate.first_output_realLimit_coord (onesSpec c₀) (fun _ : C => (1 : ℝ))
  simp only [hlim, sub_zero]
  let B : Set ℝ := {x : ℝ | ε ≤ |x|}
  have hB : MeasurableSet B := measurableSet_le measurable_const measurable_id.abs
  have hm0 : (0 : ℝ) < (n c₀ : ℝ) := by exact_mod_cast hn
  have hscale : (NNReal.sqrt ((n c₀ : ℝ)⁻¹).toNNReal : ℝ) = (Real.sqrt (n c₀))⁻¹ := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (inv_nonneg.mpr hm0.le), Real.sqrt_inv]
  calc
    law (onesSpec c₀) n {W | ε ≤ |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0)|} =
        gaussianReal 0 ((n c₀ : ℝ)⁻¹).toNNReal B :=
      (onesSpec_avg_law c₀ n hn).measure_preimage hB.nullMeasurableSet
    _ = gaussianReal 0 1 ((fun z : ℝ => (NNReal.sqrt ((n c₀ : ℝ)⁻¹).toNNReal : ℝ) * z) ⁻¹' B) := by
      rw [Limits.gaussianReal_eq_map_sqrt ((n c₀ : ℝ)⁻¹).toNNReal,
        Measure.map_apply (measurable_const_mul _) hB]
    _ = gaussianReal 0 1 {z : ℝ | ε * Real.sqrt (n c₀) ≤ |z|} := by
      congr 1
      ext z
      change ε ≤ |(NNReal.sqrt ((n c₀ : ℝ)⁻¹).toNNReal : ℝ) * z| ↔ ε * Real.sqrt (n c₀) ≤ |z|
      rw [hscale, abs_mul, abs_of_nonneg (inv_nonneg.mpr (Real.sqrt_nonneg _)), ← div_eq_inv_mul,
        le_div_iff₀ (Real.sqrt_pos.2 hm0)]

omit [Fintype C] [Nonempty C] in
/-- While `n c₀ ≤ M`, W1 with the linear test deviates by at least `1` with probability bounded away from zero. -/
theorem onesSpec_bounded_lower (c₀ : C) (M : ℕ) :
    ∃ δ > (0 : ℝ), ∀ n : C → ℕ, 0 < n c₀ → n c₀ ≤ M →
      ENNReal.ofReal δ ≤ law (onesSpec c₀) n {W | (1 : ℝ) ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|} := by
  let t : ℝ := max 1 (Real.sqrt M)
  have ht1 : 1 ≤ t := le_max_left _ _
  have ht0 : 0 < t := zero_lt_one.trans_le ht1
  let δ : ℝ := 2 * Real.exp (-(3 : ℝ) / 2) / Real.sqrt (2 * Real.pi) * Real.exp (-t ^ 2 / 2) / t
  have hδ : 0 < δ := by
    have hpi : 0 < Real.pi := Real.pi_pos
    dsimp only [δ]
    positivity
  refine ⟨δ, hδ, fun n hn hle => ?_⟩
  rw [onesSpec_linear_tail_eq c₀ n hn 1]
  refine (VardimRate.stdGaussian_abs_tail_lower t ht1).trans (measure_mono fun z hz => ?_)
  change 1 * Real.sqrt (n c₀) ≤ |z|
  rw [one_mul]
  have hsqrt : Real.sqrt (n c₀) ≤ t :=
    (Real.sqrt_le_sqrt (by exact_mod_cast hle)).trans (le_max_right _ _)
  exact hsqrt.trans hz

/-- W1's single reference Cholesky factor entry is `1`. -/
private lemma refFactor_onesSpec (c₀ : C) :
    Forward.refFactor (onesSpec c₀) 1 1 0 0 = 1 := by
  change Programs.limStage (onesSpec c₀).mat (fun _ => 1) (Forward.rowGate (onesSpec c₀) 1) 1 (Fin.last 0) 0 = 1
  rw [Programs.limStage]
  beta_reduce
  rw [Fin.lastCases_last]
  change Programs.cholRec (onesSpec c₀).mat (Forward.refGram (onesSpec c₀) 1 0) 0 0 = 1
  rw [Programs.cholRec_diag]
  simp only [Fin.sum_univ_zero, sub_zero]
  have hg : Forward.refGram (onesSpec c₀) 1 0 0 0 = 1 := by
    unfold Forward.refGram Programs.limGram
    have hpt (ξ : Fin 0 → ℝ) :
        Programs.inp (fun _ => 1) (Forward.rowGate (onesSpec c₀) 1) 0 0
          (Programs.mv (Forward.refFactor (onesSpec c₀) 1 0) ξ) = 1 := by
      simp only [Programs.inp, dif_pos le_rfl, one_mul, Forward.rowGate, if_pos Nat.zero_lt_one,
        Spec.rowInput, onesSpec, mul_one]
    simp_rw [hpt, mul_one]
    rw [integral_const, probReal_univ, one_smul]
  rw [hg, Real.sqrt_one]

/-- W1 with the linear test: the class average is `N(0, 1/n_{c₀})`, so for every `a > 0` some tolerance deviates
    with probability at least `exp (-a n_{c₀})` (Mills ratio). -/
theorem onesSpec_linear_lower (c₀ : C) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * n c₀))) ≤ law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|} := by
  obtain ⟨T₀, hT₀1, htail⟩ := stdGaussian_abs_tail_exp_sq
  let ε : ℝ := Real.sqrt a
  have hε : 0 < ε := Real.sqrt_pos.2 ha
  obtain ⟨N, hN⟩ := exists_nat_gt (T₀ ^ 2 / a)
  refine ⟨ε, hε, N + 1, fun n hn hnc => ?_⟩
  have hm0 : (0 : ℝ) < (n c₀ : ℝ) := by exact_mod_cast hn c₀
  have ht : T₀ ≤ ε * Real.sqrt (n c₀) := by
    have hsq : T₀ ^ 2 ≤ (ε * Real.sqrt (n c₀)) ^ 2 := by
      have hmN : T₀ ^ 2 / a ≤ (n c₀ : ℝ) := hN.le.trans (by exact_mod_cast (show N ≤ n c₀ by omega))
      dsimp only [ε]
      rw [mul_pow, Real.sq_sqrt ha.le, Real.sq_sqrt hm0.le]
      exact (div_le_iff₀' ha).1 hmN
    calc
      T₀ = Real.sqrt (T₀ ^ 2) := (Real.sqrt_sq (zero_le_one.trans hT₀1)).symm
      _ ≤ Real.sqrt ((ε * Real.sqrt (n c₀)) ^ 2) := Real.sqrt_le_sqrt hsq
      _ = ε * Real.sqrt (n c₀) := Real.sqrt_sq (by positivity)
  have heq : (ε * Real.sqrt (n c₀)) ^ 2 = a * (n c₀ : ℝ) := by
    dsimp only [ε]
    rw [mul_pow, Real.sq_sqrt ha.le, Real.sq_sqrt hm0.le]
  have h14 : (1 : ℝ≥0∞) ≤ 4 := by
    calc
      (1 : ℝ≥0∞) = ENNReal.ofReal 1 := ENNReal.ofReal_one.symm
      _ ≤ ENNReal.ofReal 4 := ENNReal.ofReal_le_ofReal (by norm_num)
      _ = 4 := ENNReal.ofReal_eq_ofNat.2 rfl
  rw [onesSpec_linear_tail_eq c₀ n (hn c₀) ε, ← heq]
  calc
    ENNReal.ofReal (Real.exp (-((ε * Real.sqrt (n c₀)) ^ 2)))
        ≤ gaussianReal 0 1 {z : ℝ | ε * Real.sqrt (n c₀) ≤ |z|} / 4 := htail _ ht
    _ ≤ gaussianReal 0 1 {z : ℝ | ε * Real.sqrt (n c₀) ≤ |z|} / 1 := ENNReal.div_le_div_left h14 _
    _ = gaussianReal 0 1 {z : ℝ | ε * Real.sqrt (n c₀) ≤ |z|} := div_one _

/-- W1 with the test `|x|^q`, `q ≥ 2`: one big jump `|g_1|^q ≥ 2 n ε` deviates with probability at least
    `exp (-a n_{c₀}^(2/q))` for every `a > 0` at a small enough `ε`. -/
theorem onesSpec_power_lower (c₀ : C) {q : ℕ} (hq : 2 ≤ q) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * (n c₀ : ℝ) ^ (2 / (q : ℝ))))) ≤ law (onesSpec c₀) n {W | ε ≤
        |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => |u 0| ^ q) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => |u 0| ^ q)|} := by
  obtain ⟨T₀, hT₀1, htail⟩ := stdGaussian_abs_tail_exp_sq
  let ε : ℝ := a ^ ((q : ℝ) / 2) / 2
  have hε : 0 < ε := by
    dsimp only [ε]
    positivity
  -- Identify the unit-ratio limit as `E |Z|^q` via W1's unit reference factor.
  have hlim : (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => |u 0| ^ q) =
      ∫ z : ℝ, |z| ^ q ∂gaussianReal 0 1 := by
    obtain ⟨q', rfl⟩ : ∃ q', q = q' + 1 := ⟨q - 1, by omega⟩
    rw [forward_realLimit_eq (onesSpec c₀) (onesSpec_program c₀ 0).1 (onesSpec_program c₀ 0).2 c₀
      (fun u => |u 0| ^ (q' + 1)) (pseudoLipschitz_abs_coord_pow (0 : Fin 1) q') (fun _ => 1)
      (fun _ => zero_lt_one)]
    unfold Forward.referenceMean Forward.classTest
    have hpt (ξ : Fin 1 → ℝ) :
        |(if (onesSpec c₀).outputClass (0 : Fin 1) = c₀ then
          Programs.mv (Forward.refFactor (onesSpec c₀) 1 1) ξ 0 else 0)| ^ (q' + 1) =
        |ξ 0| ^ (q' + 1) := by
      simp only [Programs.mv, Fin.sum_univ_one, refFactor_onesSpec, one_mul]
      simp only [Spec.outputClass, onesSpec, Bool.false_eq_true, if_false]
      rw [if_pos trivial]
    simp_rw [hpt]
    exact Programs.integral_stdPi_coord (0 : Fin 1) (continuous_abs.pow (q' + 1)).measurable
  -- Apply the one-big-jump lower bound to `|Z|^q` under `N(0, 1)`.
  have hf_meas : Measurable (fun z : ℝ => |z| ^ q) := (continuous_abs.pow q).measurable
  have hf_mem : MemLp (fun z : ℝ => |z| ^ q) 2 (gaussianReal 0 1) :=
    Limits.memLp_two_of_growth hf_meas (C := 1) (p := q) (fun z => by
      rw [abs_of_nonneg (pow_nonneg (abs_nonneg z) q), one_mul]
      linarith) 1
  obtain ⟨N₁, hN₁⟩ := iid_average_big_jump (gaussianReal 0 1) (fun z => |z| ^ q) hf_meas hf_mem hε
  obtain ⟨N₂, hN₂⟩ := exists_nat_gt (T₀ ^ q / (2 * ε))
  refine ⟨ε, hε, max N₁ (N₂ + 1), fun n hn hnc => ?_⟩
  rw [hlim]
  let m : ℕ := n c₀
  have hm0 : 0 < m := hn c₀
  have hmN₁ : N₁ ≤ m := (le_max_left _ _).trans hnc
  have hmN₂_nat : N₂ ≤ m := by
    have := (le_max_right N₁ (N₂ + 1)).trans hnc
    omega
  have hmN₂ : T₀ ^ q / (2 * ε) ≤ (m : ℝ) := hN₂.le.trans (by exact_mod_cast hmN₂_nat)
  let t : ℝ := (2 * (m : ℝ) * ε) ^ ((q : ℝ)⁻¹)
  have htq : t ^ q = 2 * (m : ℝ) * ε :=
    Real.rpow_inv_natCast_pow (by positivity) (by omega : q ≠ 0)
  have hT₀t : T₀ ≤ t := by
    have hle : T₀ ^ q ≤ 2 * (m : ℝ) * ε := by
      have := (div_le_iff₀ (by positivity : 0 < 2 * ε)).1 hmN₂
      linarith
    calc
      T₀ = (T₀ ^ q) ^ ((q : ℝ)⁻¹) :=
        (Real.pow_rpow_inv_natCast (zero_le_one.trans hT₀1) (by omega : q ≠ 0)).symm
      _ ≤ (2 * (m : ℝ) * ε) ^ ((q : ℝ)⁻¹) := Real.rpow_le_rpow (by positivity) hle (by positivity)
  have ht2 : t ^ 2 = a * (m : ℝ) ^ (2 / (q : ℝ)) := by
    have hq0 : (q : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
    have h2ε : 2 * (m : ℝ) * ε = (m : ℝ) * a ^ ((q : ℝ) / 2) := by
      dsimp only [ε]
      ring
    have hq2 : (q : ℝ)⁻¹ * 2 = 2 / (q : ℝ) := by ring
    have hexp : ((q : ℝ) / 2) * (2 / (q : ℝ)) = 1 := by
      rw [div_mul_div_comm, mul_comm (q : ℝ) 2]
      exact div_self (mul_ne_zero two_ne_zero hq0)
    calc
      t ^ 2 = ((2 * (m : ℝ) * ε) ^ ((q : ℝ)⁻¹)) ^ (2 : ℝ) := (Real.rpow_two t).symm
      _ = (2 * (m : ℝ) * ε) ^ ((q : ℝ)⁻¹ * 2) := (Real.rpow_mul (by positivity) _ _).symm
      _ = ((m : ℝ) * a ^ ((q : ℝ) / 2)) ^ (2 / (q : ℝ)) := by rw [h2ε, hq2]
      _ = (m : ℝ) ^ (2 / (q : ℝ)) * (a ^ ((q : ℝ) / 2)) ^ (2 / (q : ℝ)) :=
        Real.mul_rpow (Nat.cast_nonneg m) (by positivity)
      _ = (m : ℝ) ^ (2 / (q : ℝ)) * a ^ (((q : ℝ) / 2) * (2 / (q : ℝ))) := by
        rw [← Real.rpow_mul ha.le]
      _ = a * (m : ℝ) ^ (2 / (q : ℝ)) := by rw [hexp, Real.rpow_one, mul_comm]
  let E : Set (Fin m → ℝ) := {x | (∫ z, |z| ^ q ∂gaussianReal 0 1) + ε ≤ (∑ i, |x i| ^ q) / m}
  have hE : MeasurableSet E := measurableSet_le measurable_const
    ((Finset.measurable_sum Finset.univ fun i _ => hf_meas.comp (measurable_pi_apply i)).div_const _)
  have hsub_z : {z : ℝ | t ≤ |z|} ⊆ {z : ℝ | 2 * (m : ℝ) * ε ≤ |z| ^ q} := by
    intro z hz
    change 2 * (m : ℝ) * ε ≤ |z| ^ q
    rw [← htq]
    exact pow_le_pow_left₀ (Real.rpow_nonneg (mul_nonneg (mul_nonneg zero_le_two (Nat.cast_nonneg m)) hε.le) _) hz q
  have h24 : (2 : ℝ≥0∞) ≤ 4 := by
    calc
      (2 : ℝ≥0∞) = ENNReal.ofReal 2 := (ENNReal.ofReal_eq_ofNat.2 rfl).symm
      _ ≤ ENNReal.ofReal 4 := ENNReal.ofReal_le_ofReal (by norm_num)
      _ = 4 := ENNReal.ofReal_eq_ofNat.2 rfl
  have hpre : (fun (W : WIdx (onesSpec c₀) n → ℝ) (i : Fin m) =>
      history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0) ⁻¹' E ⊆
      {W | ε ≤ |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => |u 0| ^ q) -
        ∫ z, |z| ^ q ∂gaussianReal 0 1|} := by
    intro W hW
    change (∫ z, |z| ^ q ∂gaussianReal 0 1) + ε ≤
      empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => |u 0| ^ q) at hW
    change ε ≤ |empiricalAverage (onesSpec c₀) n (execute (onesSpec c₀) n W 1) c₀ (fun u => |u 0| ^ q) -
      ∫ z, |z| ^ q ∂gaussianReal 0 1|
    exact le_trans (by linarith) (le_abs_self _)
  calc
    ENNReal.ofReal (Real.exp (-(a * (m : ℝ) ^ (2 / (q : ℝ)))))
        = ENNReal.ofReal (Real.exp (-(t ^ 2))) := by rw [ht2]
    _ ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 4 := htail t hT₀t
    _ ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 2 := ENNReal.div_le_div_left h24 _
    _ ≤ gaussianReal 0 1 {z : ℝ | 2 * (m : ℝ) * ε ≤ |z| ^ q} / 2 :=
      ENNReal.div_le_div_right (measure_mono hsub_z) 2
    _ ≤ Programs.stdPi m E := hN₁ m hmN₁
    _ = law (onesSpec c₀) n ((fun W (i : Fin m) =>
        history (onesSpec c₀) c₀ (execute (onesSpec c₀) n W 1) i 0) ⁻¹' E) :=
      ((onesSpec_row_law c₀ n hm0).measure_preimage hE.nullMeasurableSet).symm
    _ ≤ _ := measure_mono hpre

/-- Splitting an `m × 2` i.i.d. standard Gaussian array into its two columns preserves product measure. -/
private lemma splitCols_measurePreserving (m : ℕ) :
    MeasurePreserving (fun X : Fin m → Fin 2 → ℝ => (fun i => X i 0, fun i => X i 1))
      (Limits.weightLaw m 2) ((Programs.stdPi m).prod (Programs.stdPi m)) :=
  (measurePreserving_arrowProdEquivProdArrow ℝ ℝ (Fin m)
    (fun _ => gaussianReal 0 1) (fun _ => gaussianReal 0 1)).comp
    (measurePreserving_pi (fun _ : Fin m => Programs.stdPi 2)
      (fun _ => (gaussianReal 0 1).prod (gaussianReal 0 1))
      (fun _ => measurePreserving_finTwoArrow (gaussianReal 0 1)))

private lemma jumpSpec_rowGate_zero (c₀ : C) (p : ℕ) (u : Fin 0 → ℝ) :
    Forward.rowGate (jumpSpec c₀ p) 2 0 u = 1 := by
  simp only [Forward.rowGate, if_pos (show 0 < 2 by omega), Spec.rowInput, jumpSpec,
    dif_neg (lt_irrefl 0), mul_one]

private lemma jumpSpec_rowGate_one (c₀ : C) (p : ℕ) (u : Fin 1 → ℝ) :
    Forward.rowGate (jumpSpec c₀ p) 2 1 u = |u 0| ^ (p + 1) := by
  unfold Forward.rowGate Spec.rowInput
  rw [if_pos (show 1 < 2 by omega)]
  simp [jumpSpec, Spec.outputClass, Spec.inputClass]

/-- W2's reference mean is `E min(√q₁ |Z|, 1)` with `q₁ = E |Z|^(2p + 2)`. -/
private lemma jumpSpec_referenceMean (c₀ : C) (p : ℕ) :
    Forward.referenceMean (T := 2) (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1) =
      ∫ z : ℝ, min (Real.sqrt (∫ y : ℝ, |y| ^ (2 * p + 2) ∂gaussianReal 0 1) * |z|) 1
        ∂gaussianReal 0 1 := by
  set S := jumpSpec c₀ p with hS
  have hmat01 : S.mat 0 ≠ S.mat 1 := fun h => Nat.zero_ne_one (congrArg Fin.val h)
  have hinp0 (u : Fin 0 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 0 0 u = 1 := by
    simp only [hS, Programs.inp, dif_pos le_rfl, one_mul, jumpSpec_rowGate_zero]
  have hinp1 (u : Fin 1 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 1 1 u = |u 0| ^ (p + 1) := by
    simp only [hS, Programs.inp, dif_pos le_rfl, one_mul, Fin.castLE_refl, jumpSpec_rowGate_one]
  -- Stage 1 has reference factor `1`.
  have href1 : Forward.refFactor S 2 1 0 0 = 1 := by
    change Programs.limStage S.mat (fun _ => 1) (Forward.rowGate S 2) 1 (Fin.last 0) 0 = 1
    rw [Programs.limStage]
    beta_reduce
    rw [Fin.lastCases_last]
    change Programs.cholRec S.mat (Forward.refGram S 2 0) 0 0 = 1
    rw [Programs.cholRec_diag]
    simp only [Fin.sum_univ_zero, sub_zero]
    have hg0 : Forward.refGram S 2 0 0 0 = 1 := by
      unfold Forward.refGram Programs.limGram
      simp_rw [hinp0, mul_one]
      rw [integral_const, probReal_univ, one_smul]
    rw [hg0, Real.sqrt_one]
  -- Stage 1's Gram entry is `q₁ = E |Z|^(2p + 2)`.
  have hg1 : Forward.refGram S 2 1 1 1 = ∫ y : ℝ, |y| ^ (2 * p + 2) ∂gaussianReal 0 1 := by
    unfold Forward.refGram Programs.limGram
    have hpt (ξ : Fin 1 → ℝ) :
        Programs.inp (fun _ => 1) (Forward.rowGate S 2) 1 1 (Programs.mv (Forward.refFactor S 2 1) ξ) *
        Programs.inp (fun _ => 1) (Forward.rowGate S 2) 1 1 (Programs.mv (Forward.refFactor S 2 1) ξ) =
        |ξ 0| ^ (2 * p + 2) := by
      simp only [hinp1, Programs.mv, Fin.sum_univ_one, href1, one_mul, ← pow_add]
      congr 1
      omega
    simp_rw [hpt]
    exact Programs.integral_stdPi_coord (0 : Fin 1) (continuous_abs.pow (2 * p + 2)).measurable
  -- Instructions 0 and 1 use distinct matrices, so row 1 of `refFactor` is `(0, √q₁)`.
  have href2_10 : Forward.refFactor S 2 2 1 0 = 0 := by
    change Programs.limStage S.mat (fun _ => 1) (Forward.rowGate S 2) 2 (Fin.last 1) 0 = 0
    rw [Programs.limStage]
    beta_reduce
    rw [Fin.lastCases_last]
    change Programs.cholRec S.mat (Forward.refGram S 2 1) 1 0 = 0
    exact Programs.cholRec_lt_ne S.mat (Forward.refGram S 2 1) Nat.zero_lt_one hmat01
  have href2_11 : Forward.refFactor S 2 2 1 1 =
      Real.sqrt (∫ y : ℝ, |y| ^ (2 * p + 2) ∂gaussianReal 0 1) := by
    change Programs.limStage S.mat (fun _ => 1) (Forward.rowGate S 2) 2 (Fin.last 1) (Fin.last 1) = _
    rw [Programs.limStage]
    beta_reduce
    rw [Fin.lastCases_last]
    change Programs.cholRec S.mat (Forward.refGram S 2 1) 1 1 = _
    rw [Programs.cholRec_diag, Fin.sum_univ_one]
    change Real.sqrt (Forward.refGram S 2 1 1 1 -
      if S.mat 0 = S.mat 1 then Programs.cholRec S.mat (Forward.refGram S 2 1) 1 0 ^ 2 else 0) = _
    rw [if_neg hmat01, sub_zero, hg1]
  unfold Forward.referenceMean Forward.classTest
  have hoc : S.outputClass ((1 : Fin 2) : ℕ) = c₀ := by
    simp only [Spec.outputClass, S, jumpSpec, Bool.false_eq_true, if_false]
  have hpt (ξ : Fin 2 → ℝ) :
      min |(if S.outputClass ((1 : Fin 2) : ℕ) = c₀ then
        Programs.mv (Forward.refFactor S 2 2) ξ 1 else 0)| 1 =
      min (Real.sqrt (∫ y : ℝ, |y| ^ (2 * p + 2) ∂gaussianReal 0 1) * |ξ 1|) 1 := by
    simp only [if_pos hoc, Programs.mv, Fin.sum_univ_two, href2_10, href2_11, zero_mul, zero_add,
      abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
  simp_rw [hpt]
  exact Programs.integral_stdPi_coord (1 : Fin 2)
    ((continuous_const.mul continuous_abs).min continuous_const).measurable

/-- In innovation coordinates, W2's resampled class average reads column 0 only through its `(2p + 2)`-th moment. -/
private lemma jumpSpec_linearAverage_eq (c₀ : C) (p : ℕ) (n : C → ℕ) (hn : ∀ c, 0 < n c)
    (E : Forward.Seeds n 2) :
    Forward.linearAverage n c₀ (Forward.classTest (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1))
      (Forward.sampleFactor (jumpSpec c₀ p) n 2 2 E) E =
    (∑ i : Fin (n c₀), min (Real.sqrt ((∑ j : Fin (n c₀),
      |Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ j) 0| ^ (2 * p + 2)) / n c₀) *
      |Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ i) 1|) 1) / n c₀ := by
  set S := jumpSpec c₀ p with hS
  have hP := (jumpSpec_program c₀ p).1
  have hf := (jumpSpec_program c₀ p).2
  have hmat01 : S.mat 0 ≠ S.mat 1 := fun h => Nat.zero_ne_one (congrArg Fin.val h)
  have hinp0 (u : Fin 0 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 0 0 u = 1 := by
    simp only [hS, Programs.inp, dif_pos le_rfl, one_mul, jumpSpec_rowGate_zero]
  have hinp1 (u : Fin 1 → ℝ) : Programs.inp (fun _ => 1) (Forward.rowGate S 2) 1 1 u = |u 0| ^ (p + 1) := by
    simp only [hS, Programs.inp, dif_pos le_rfl, one_mul, Fin.castLE_refl, jumpSpec_rowGate_one]
  -- Stage 1 has sample factor `1`.
  have hsf1 : Forward.sampleFactor S n 2 1 E 0 0 = 1 := by
    change Programs.cholRec S.mat (Forward.sampleGram S n 2 1 E) 0 0 = 1
    rw [Programs.cholRec_diag, Fin.sum_univ_zero, sub_zero,
      Forward.sampleGram_succ S n E (k := 0) le_rfl le_rfl,
      Forward.sampleGram_eq_linearAverage S hf (k := 0) (by omega : 0 < 2) le_rfl le_rfl rfl n hn E,
      Forward.gramTest_freeze S hP.momentFree]
    have havg : Forward.linearAverage n (S.inputClass 0) (Forward.gramTest S 2 0 0 0)
        (Forward.sampleFactor S n 2 0 E) E = 1 := by
      unfold Forward.linearAverage Forward.gramTest
      simp only [hinp0, mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      exact div_self (Nat.cast_ne_zero.mpr (hn (S.inputClass 0)).ne')
    rw [havg, Real.sqrt_one]
  -- Stage 2 uses a fresh matrix, so row 1 of `sampleFactor` is `(0, √q̂)`.
  have hsf2_10 : Forward.sampleFactor S n 2 2 E 1 0 = 0 := by
    change Programs.cholRec S.mat (Forward.sampleGram S n 2 2 E) 1 0 = 0
    exact Programs.cholRec_lt_ne S.mat (Forward.sampleGram S n 2 2 E) Nat.zero_lt_one hmat01
  have hsf2_11 : Forward.sampleFactor S n 2 2 E 1 1 =
      Real.sqrt ((∑ j : Fin (n c₀),
        |Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ j) 0| ^ (2 * p + 2)) / n c₀) := by
    change Programs.cholRec S.mat (Forward.sampleGram S n 2 2 E) 1 1 = _
    rw [Programs.cholRec_diag, Fin.sum_univ_one]
    change Real.sqrt (Forward.sampleGram S n 2 2 E 1 1 -
      if S.mat 0 = S.mat 1 then Programs.cholRec S.mat (Forward.sampleGram S n 2 2 E) 1 0 ^ 2 else 0) = _
    rw [if_neg hmat01, sub_zero,
      Forward.sampleGram_succ S n E (k := 1) le_rfl le_rfl,
      Forward.sampleGram_eq_linearAverage S hf (k := 1) (by omega : 1 < 2) le_rfl le_rfl rfl n hn E,
      Forward.gramTest_freeze S hP.momentFree]
    congr 1
    have hic : S.inputClass 1 = c₀ := by
      simp only [Spec.inputClass, S, jumpSpec, Bool.false_eq_true, if_false]
    rw [hic]
    unfold Forward.linearAverage
    apply congrArg (fun x : ℝ => x / n c₀)
    refine Finset.sum_congr rfl fun j _ => ?_
    have hexp : p + 1 + (p + 1) = 2 * p + 2 := by omega
    simp only [Forward.gramTest, hinp1, Programs.mv, Fin.sum_univ_one, hsf1, one_mul, ← pow_add, hexp]
    rfl
  unfold Forward.linearAverage Forward.classTest
  apply congrArg (fun x : ℝ => x / n c₀)
  refine Finset.sum_congr rfl fun i _ => ?_
  have hoc : S.outputClass ((1 : Fin 2) : ℕ) = c₀ := by
    simp only [Spec.outputClass, S, jumpSpec, Bool.false_eq_true, if_false]
  simp only [if_pos hoc, Programs.mv, Fin.sum_univ_two, hsf2_10, hsf2_11, zero_mul, zero_add,
    abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]

/-- `Q ↦ E min(√Q |Z|, 1)` is strictly increasing on `[0, ∞)`. -/
private lemma jumpSpec_mean_strictMono {Q₁ Q₂ : ℝ} (hQ₁ : 0 ≤ Q₁) (hlt : Q₁ < Q₂) :
    ∫ z : ℝ, min (Real.sqrt Q₁ * |z|) 1 ∂gaussianReal 0 1 <
      ∫ z : ℝ, min (Real.sqrt Q₂ * |z|) 1 ∂gaussianReal 0 1 := by
  have hQ₂ : 0 < Q₂ := lt_of_le_of_lt hQ₁ hlt
  have hs : Real.sqrt Q₁ < Real.sqrt Q₂ := Real.sqrt_lt_sqrt hQ₁ hlt
  have hs2 : 0 < Real.sqrt Q₂ := Real.sqrt_pos.2 hQ₂
  let f₁ (z : ℝ) : ℝ := min (Real.sqrt Q₁ * |z|) 1
  let f₂ (z : ℝ) : ℝ := min (Real.sqrt Q₂ * |z|) 1
  have hf₁_cont : Continuous f₁ := (continuous_const.mul continuous_abs).min continuous_const
  have hf₂_cont : Continuous f₂ := (continuous_const.mul continuous_abs).min continuous_const
  have hf₁_int : Integrable f₁ (gaussianReal 0 1) :=
    (integrable_const (1 : ℝ)).mono' hf₁_cont.aestronglyMeasurable (ae_of_all _ fun z => by
      dsimp only [f₁]
      rw [Real.norm_eq_abs, abs_of_nonneg (le_min (mul_nonneg (Real.sqrt_nonneg _) (abs_nonneg z)) zero_le_one)]
      exact min_le_right _ _)
  have hf₂_int : Integrable f₂ (gaussianReal 0 1) :=
    (integrable_const (1 : ℝ)).mono' hf₂_cont.aestronglyMeasurable (ae_of_all _ fun z => by
      dsimp only [f₂]
      rw [Real.norm_eq_abs, abs_of_nonneg (le_min (mul_nonneg (Real.sqrt_nonneg _) (abs_nonneg z)) zero_le_one)]
      exact min_le_right _ _)
  let d (z : ℝ) : ℝ := f₂ z - f₁ z
  have hd_nonneg : 0 ≤ d := fun z =>
    sub_nonneg.2 (min_le_min_right 1 (mul_le_mul_of_nonneg_right hs.le (abs_nonneg z)))
  have hd_cont : Continuous d := hf₂_cont.sub hf₁_cont
  have hd_int : Integrable d (gaussianReal 0 1) := hf₂_int.sub hf₁_int
  -- The difference is strictly positive at `z₀ = 1 / (2 √Q₂)` and hence on a nonempty open set.
  let z₀ : ℝ := (2 * Real.sqrt Q₂)⁻¹
  have hz₀ : 0 < z₀ := by
    dsimp only [z₀]
    positivity
  have hval2 : Real.sqrt Q₂ * |z₀| = 1 / 2 := by
    rw [abs_of_pos hz₀]
    dsimp only [z₀]
    rw [mul_inv_rev, ← mul_assoc, mul_inv_cancel₀ hs2.ne', one_mul, one_div]
  have hf₂z : f₂ z₀ = 1 / 2 := by
    dsimp only [f₂]
    rw [hval2]
    exact min_eq_left (by norm_num)
  have hd_pos : 0 < d z₀ := by
    have hltz : f₁ z₀ < f₂ z₀ := calc
      f₁ z₀ ≤ Real.sqrt Q₁ * |z₀| := min_le_left _ _
      _ < Real.sqrt Q₂ * |z₀| := mul_lt_mul_of_pos_right hs (by rwa [abs_of_pos hz₀])
      _ = f₂ z₀ := by rw [hval2, hf₂z]
    exact sub_pos.2 hltz
  haveI : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun V hV hne h0 => (hV.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  have hU_pos : 0 < gaussianReal 0 1 {z : ℝ | 0 < d z} :=
    (isOpen_Ioi.preimage hd_cont).measure_pos (gaussianReal 0 1) ⟨z₀, hd_pos⟩
  have hsupp_pos : 0 < gaussianReal 0 1 (Function.support d) :=
    lt_of_lt_of_le hU_pos (measure_mono fun _ hz => ne_of_gt hz)
  have hint_pos : 0 < ∫ z, d z ∂gaussianReal 0 1 :=
    (integral_pos_iff_support_of_nonneg hd_nonneg hd_int).2 hsupp_pos
  rw [show (∫ z, d z ∂gaussianReal 0 1) = (∫ z, f₂ z ∂gaussianReal 0 1) - ∫ z, f₁ z ∂gaussianReal 0 1 from
    integral_sub hf₂_int hf₁_int] at hint_pos
  linarith

/-- W2: one big jump in `|g¹|^(2p+2)` raises the variance `q̂` of the rows of `g²` and so the mean of `min(|g²|, 1)`;
    for every `a > 0` some tolerance deviates with probability at least `exp (-a n_{c₀}^(1/(p+1)))`. -/
theorem jumpSpec_lower (c₀ : C) (p : ℕ) {a : ℝ} (ha : 0 < a) :
    ∃ ε > (0 : ℝ), ∃ N : ℕ, ∀ n : C → ℕ, (∀ c, 0 < n c) → N ≤ n c₀ →
      ENNReal.ofReal (Real.exp (-(a * (n c₀ : ℝ) ^ (1 / ((p : ℝ) + 1))))) ≤ law (jumpSpec c₀ p) n {W | ε ≤
        |empiricalAverage (jumpSpec c₀ p) n (execute (jumpSpec c₀ p) n W 2) c₀ (fun u => min |u 1| 1) -
          (jumpSpec c₀ p).realLimit (T := 2) (fun _ => 1) c₀ (fun u => min |u 1| 1)|} := by
  obtain ⟨T₀, hT₀1, htail⟩ := stdGaussian_abs_tail_exp_sq
  let r : ℕ := 2 * p + 2
  let q₁ : ℝ := ∫ y : ℝ, |y| ^ r ∂gaussianReal 0 1
  have hq₁ : 0 ≤ q₁ := integral_nonneg fun y => pow_nonneg (abs_nonneg y) r
  let δ : ℝ := a ^ (p + 1) / 2
  have hδ : 0 < δ := by
    dsimp only [δ]
    positivity
  let h (Q : ℝ) : ℝ := ∫ z : ℝ, min (Real.sqrt Q * |z|) 1 ∂gaussianReal 0 1
  have hh_lt : h q₁ < h (q₁ + δ) := jumpSpec_mean_strictMono hq₁ (lt_add_of_pos_right q₁ hδ)
  let ε : ℝ := (h (q₁ + δ) - h q₁) / 2
  have hε : 0 < ε := by
    dsimp only [ε]
    linarith
  have hlim : (jumpSpec c₀ p).realLimit (T := 2) (fun _ => 1) c₀ (fun u => min |u 1| 1) = h q₁ := by
    rw [forward_realLimit_eq (jumpSpec c₀ p) (jumpSpec_program c₀ p).1 (jumpSpec_program c₀ p).2 c₀
      (fun u => min |u 1| 1) (pseudoLipschitz_min_abs_coord (1 : Fin 2)) (fun _ => 1)
      (fun _ => zero_lt_one)]
    exact jumpSpec_referenceMean c₀ p
  -- Column 0 gets a big jump in `|z|^(2p + 2)`, while column 1 keeps the truncated mean above `h(q₁ + δ) - ε`.
  have hf_meas : Measurable (fun z : ℝ => |z| ^ r) := (continuous_abs.pow r).measurable
  have hf_mem : MemLp (fun z : ℝ => |z| ^ r) 2 (gaussianReal 0 1) :=
    Limits.memLp_two_of_growth hf_meas (C := 1) (p := r) (fun z => by
      rw [abs_of_nonneg (pow_nonneg (abs_nonneg z) r), one_mul]
      linarith) 1
  let g (z : ℝ) : ℝ := min (Real.sqrt (q₁ + δ) * |z|) 1
  have hg_meas : Measurable g := ((continuous_const.mul continuous_abs).min continuous_const).measurable
  have hg_mem : MemLp g 2 (gaussianReal 0 1) :=
    Limits.memLp_two_of_growth hg_meas (C := 1) (p := 0) (fun z => by
      dsimp only [g]
      rw [abs_of_nonneg (le_min (mul_nonneg (Real.sqrt_nonneg _) (abs_nonneg z)) zero_le_one),
        pow_zero, one_mul]
      linarith [min_le_right (Real.sqrt (q₁ + δ) * |z|) (1 : ℝ)]) 1
  obtain ⟨N₁, hN₁⟩ := iid_average_big_jump (gaussianReal 0 1) (fun z => |z| ^ r) hf_meas hf_mem hδ
  obtain ⟨N₂, hN₂⟩ := iid_average_ge_half (gaussianReal 0 1) g hg_meas hg_mem hε
  obtain ⟨N₃, hN₃⟩ := exists_nat_gt (T₀ ^ r / (2 * δ))
  refine ⟨ε, hε, max N₁ (max N₂ (N₃ + 1)), fun n hn hnc => ?_⟩
  rw [hlim, Forward.executed_deviation_eq (jumpSpec c₀ p) (jumpSpec_program c₀ p).1.toMeas
    (jumpSpec_program c₀ p).2 c₀ (fun u => min |u 1| 1)
    (pseudoLipschitz_min_abs_coord (1 : Fin 2)).continuous.measurable n hn ε (h q₁)]
  let m : ℕ := n c₀
  have hmN₁ : N₁ ≤ m := (le_max_left _ _).trans hnc
  have hmN₂ : N₂ ≤ m := ((le_max_left _ _).trans (le_max_right _ _)).trans hnc
  have hmN₃_nat : N₃ ≤ m := by
    have := ((le_max_right N₂ (N₃ + 1)).trans (le_max_right N₁ _)).trans hnc
    omega
  have hmN₃ : T₀ ^ r / (2 * δ) ≤ (m : ℝ) := hN₃.le.trans (by exact_mod_cast hmN₃_nat)
  let t : ℝ := (2 * (m : ℝ) * δ) ^ ((r : ℝ)⁻¹)
  have htr : t ^ r = 2 * (m : ℝ) * δ :=
    Real.rpow_inv_natCast_pow (by positivity) (show r ≠ 0 from Nat.succ_ne_zero _)
  have hT₀t : T₀ ≤ t := by
    have hle : T₀ ^ r ≤ 2 * (m : ℝ) * δ := by
      have := (div_le_iff₀ (by positivity : 0 < 2 * δ)).1 hmN₃
      linarith
    calc
      T₀ = (T₀ ^ r) ^ ((r : ℝ)⁻¹) :=
        (Real.pow_rpow_inv_natCast (zero_le_one.trans hT₀1) (show r ≠ 0 from Nat.succ_ne_zero _)).symm
      _ ≤ (2 * (m : ℝ) * δ) ^ ((r : ℝ)⁻¹) := Real.rpow_le_rpow (by positivity) hle (by positivity)
  have ht2 : t ^ 2 = a * (m : ℝ) ^ (1 / ((p : ℝ) + 1)) := by
    have hp1 : (0 : ℝ) < (p : ℝ) + 1 := by positivity
    have hr_cast : (r : ℝ) = 2 * ((p : ℝ) + 1) := by
      dsimp only [r]
      push_cast
      ring
    have hr_ne : (r : ℝ) ≠ 0 := by
      rw [hr_cast]
      positivity
    have hr2 : (r : ℝ)⁻¹ * 2 = 1 / ((p : ℝ) + 1) := by
      rw [eq_div_iff hp1.ne']
      calc
        (r : ℝ)⁻¹ * 2 * ((p : ℝ) + 1) = (r : ℝ)⁻¹ * (2 * ((p : ℝ) + 1)) := by ring
        _ = (r : ℝ)⁻¹ * (r : ℝ) := by rw [hr_cast]
        _ = 1 := inv_mul_cancel₀ hr_ne
    have h2δ : 2 * (m : ℝ) * δ = (m : ℝ) * a ^ (p + 1) := by
      dsimp only [δ]
      ring
    have hexp : ((p + 1 : ℕ) : ℝ) * (1 / ((p : ℝ) + 1)) = 1 := by
      rw [Nat.cast_add_one, one_div, mul_inv_cancel₀ hp1.ne']
    calc
      t ^ 2 = ((2 * (m : ℝ) * δ) ^ ((r : ℝ)⁻¹)) ^ (2 : ℝ) := (Real.rpow_two t).symm
      _ = (2 * (m : ℝ) * δ) ^ ((r : ℝ)⁻¹ * 2) := (Real.rpow_mul (by positivity) _ _).symm
      _ = ((m : ℝ) * a ^ (p + 1)) ^ (1 / ((p : ℝ) + 1)) := by rw [h2δ, hr2]
      _ = (m : ℝ) ^ (1 / ((p : ℝ) + 1)) * (a ^ (p + 1)) ^ (1 / ((p : ℝ) + 1)) :=
        Real.mul_rpow (Nat.cast_nonneg m) (by positivity)
      _ = (m : ℝ) ^ (1 / ((p : ℝ) + 1)) * (a ^ ((p + 1 : ℕ) : ℝ)) ^ (1 / ((p : ℝ) + 1)) := by
        rw [Real.rpow_natCast]
      _ = (m : ℝ) ^ (1 / ((p : ℝ) + 1)) * a ^ (((p + 1 : ℕ) : ℝ) * (1 / ((p : ℝ) + 1))) := by
        rw [← Real.rpow_mul ha.le]
      _ = a * (m : ℝ) ^ (1 / ((p : ℝ) + 1)) := by rw [hexp, Real.rpow_one, mul_comm]
  -- Independence of the two columns lets us multiply the probabilities of the two column events.
  let A : Set (Fin m → ℝ) := {x | q₁ + δ ≤ (∑ i, |x i| ^ r) / m}
  let B : Set (Fin m → ℝ) := {y | h (q₁ + δ) - ε ≤ (∑ i, g (y i)) / m}
  have hA : MeasurableSet A := measurableSet_le measurable_const
    ((Finset.measurable_sum Finset.univ fun i _ => hf_meas.comp (measurable_pi_apply i)).div_const _)
  have hB : MeasurableSet B := measurableSet_le measurable_const
    ((Finset.measurable_sum Finset.univ fun i _ => hg_meas.comp (measurable_pi_apply i)).div_const _)
  let proj : Forward.Seeds n 2 → (Fin m → ℝ) × (Fin m → ℝ) := fun E =>
    (fun i => Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ i) 0,
     fun i => Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ i) 1)
  have hmp : MeasurePreserving proj (Limits.weightLaw (Forward.outerWidth n) 2)
      ((Programs.stdPi m).prod (Programs.stdPi m)) :=
    (splitCols_measurePreserving m).comp (Forward.classPrefix_measurePreserving (T := 2) le_rfl n c₀)
  have hinc : proj ⁻¹' (A ×ˢ B) ⊆ {E : Forward.Seeds n 2 | ε ≤
      ‖Forward.linearAverage n c₀ (Forward.classTest (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1))
        (Forward.sampleFactor (jumpSpec c₀ p) n 2 2 E) E - h q₁‖} := by
    intro E hE
    rw [Set.mem_preimage, Set.mem_prod] at hE
    have hq_le : q₁ + δ ≤ (∑ j : Fin m,
        |Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ j) 0| ^ r) / m := hE.1
    have hcol1 : h (q₁ + δ) - ε ≤ (∑ i : Fin m,
        g (Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ i) 1)) / m := hE.2
    have havg_le : (∑ i : Fin m, g (Forward.prefixRows (n := n) 2 E (Forward.rowIndex n c₀ i) 1)) / m ≤
        Forward.linearAverage n c₀ (Forward.classTest (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1))
          (Forward.sampleFactor (jumpSpec c₀ p) n 2 2 E) E := by
      rw [jumpSpec_linearAverage_eq c₀ p n hn E]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg m)
      exact min_le_min_right 1 (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hq_le) (abs_nonneg _))
    change ε ≤ ‖Forward.linearAverage n c₀ (Forward.classTest (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1))
      (Forward.sampleFactor (jumpSpec c₀ p) n 2 2 E) E - h q₁‖
    rw [Real.norm_eq_abs]
    have hdiff : ε ≤ Forward.linearAverage n c₀ (Forward.classTest (jumpSpec c₀ p) c₀ (fun u => min |u 1| 1))
        (Forward.sampleFactor (jumpSpec c₀ p) n 2 2 E) E - h q₁ := by
      dsimp only [ε] at hcol1 ⊢
      linarith
    exact hdiff.trans (le_abs_self _)
  have hsub_z : {z : ℝ | t ≤ |z|} ⊆ {z : ℝ | 2 * (m : ℝ) * δ ≤ |z| ^ r} := by
    intro z hz
    change 2 * (m : ℝ) * δ ≤ |z| ^ r
    rw [← htr]
    exact pow_le_pow_left₀ (Real.rpow_nonneg (mul_nonneg (mul_nonneg zero_le_two (Nat.cast_nonneg m)) hδ.le) _) hz r
  have hdiv4 (x : ℝ≥0∞) : x / 4 = (x / 2) * (1 / 2) := by
    have h4 : (2 : ℝ≥0∞) * 2 = 4 := by
      rw [← ENNReal.ofReal_eq_ofNat.2 (rfl : (2 : ℝ) = 2), ← ENNReal.ofReal_mul zero_le_two]
      exact ENNReal.ofReal_eq_ofNat.2 (by norm_num)
    have h20 : (2 : ℝ≥0∞) ≠ 0 := by
      rw [← ENNReal.ofReal_eq_ofNat.2 (rfl : (2 : ℝ) = 2)]
      exact (ENNReal.ofReal_pos.2 zero_lt_two).ne'
    calc
      x / 4 = x * ((2 : ℝ≥0∞) * 2)⁻¹ := by rw [div_eq_mul_inv, h4]
      _ = x * ((2 : ℝ≥0∞)⁻¹ * 2⁻¹) := by rw [ENNReal.mul_inv (Or.inl h20) (Or.inr h20)]
      _ = (x / 2) * (1 / 2) := by rw [div_eq_mul_inv, one_div, mul_assoc]
  calc
    ENNReal.ofReal (Real.exp (-(a * (m : ℝ) ^ (1 / ((p : ℝ) + 1)))))
        = ENNReal.ofReal (Real.exp (-(t ^ 2))) := by rw [ht2]
    _ ≤ gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 4 := htail t hT₀t
    _ = (gaussianReal 0 1 {z : ℝ | t ≤ |z|} / 2) * (1 / 2) := hdiv4 _
    _ ≤ (gaussianReal 0 1 {z : ℝ | 2 * (m : ℝ) * δ ≤ |z| ^ r} / 2) * (1 / 2) :=
      mul_le_mul' (ENNReal.div_le_div_right (measure_mono hsub_z) 2) le_rfl
    _ ≤ Programs.stdPi m A * Programs.stdPi m B := mul_le_mul' (hN₁ m hmN₁) (hN₂ m hmN₂)
    _ = ((Programs.stdPi m).prod (Programs.stdPi m)) (A ×ˢ B) := (Measure.prod_prod A B).symm
    _ = Limits.weightLaw (Forward.outerWidth n) 2 (proj ⁻¹' (A ×ˢ B)) :=
      (hmp.measure_preimage (hA.prod hB).nullMeasurableSet).symm
    _ ≤ _ := measure_mono hinc

/-- Specialising an all-couplings a.s. convergence hypothesis to the independent product yields complete
    convergence via the second Borel–Cantelli lemma. -/
theorem complete_of_ae_all_couplings {α : ℕ → Type} [∀ m, MeasurableSpace (α m)]
    (ν : ∀ m, Measure (α m)) [∀ m, IsProbabilityMeasure (ν m)]
    {X : ∀ m, α m → ℝ} (hX : ∀ m, Measurable (X m)) {ℓ : ℝ}
    (h : ∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → α m),
      (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = ν m) →
      ∀ᵐ ω ∂μ, Tendsto (fun m => X m (W m ω)) atTop (𝓝 ℓ)) :
    ∀ ε > (0 : ℝ), (∑' m, ν m {x | ε ≤ |X m x - ℓ|}) ≠ ∞ :=
  (ProgramsAS.ae_tendsto_product_iff hX).1
    (h (Measure.infinitePi ν) (fun m ω => ω m) (fun m => measurable_pi_apply m)
      (fun m => Measure.infinitePi_map_eval ν m))

omit [DecidableEq C] in
/-- Ratio-schedule necessity: if a summable mass sequence `bad₁` stays bounded away from zero on bounded widths
    `n m c₀`, and for every `a' > 0` some summable mass sequence `bad` dominates `exp (-a' (n m c₀)^β)` for large
    `n m c₀`, then `exp (-a w^β)` is summable for every `a > 0`. -/
theorem summable_exp_rpow_of_lower {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c) (n : ℕ → C → ℕ) {w : ℕ → ℝ}
    (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) (c₀ : C)
    {β a : ℝ} (hβ : 0 < β) (ha : 0 < a) {bad₁ : (C → ℕ) → ℝ≥0∞}
    (hbdd : ∀ M : ℕ, ∃ δ > (0 : ℝ), ∀ k : C → ℕ,
      0 < k c₀ → k c₀ ≤ M → ENNReal.ofReal δ ≤ bad₁ k)
    (hfin₁ : (∑' m, bad₁ (n m)) ≠ ∞)
    (hlow : ∀ a' > (0 : ℝ), ∃ (bad : (C → ℕ) → ℝ≥0∞) (N : ℕ), (∑' m, bad (n m)) ≠ ∞ ∧
      ∀ k : C → ℕ, (∀ c, 0 < k c) → N ≤ k c₀ →
        ENNReal.ofReal (Real.exp (-(a' * (k c₀ : ℝ) ^ β))) ≤ bad k) :
    Summable fun m => Real.exp (-(a * w m ^ β)) := by
  obtain ⟨_, _, _, hbal⟩ := eventually_balanced_minDim hρ hn
  -- Summability of `bad₁` together with `hbdd` forces `n m c₀ → ∞`.
  have hnc_top : Tendsto (fun m => n m c₀) atTop atTop := by
    rw [Filter.tendsto_atTop]
    intro M
    obtain ⟨δ, hδ, hM⟩ := hbdd M
    have hsmall : ∀ᶠ m in atTop, bad₁ (n m) < ENNReal.ofReal δ :=
      (ENNReal.tendsto_atTop_zero_of_tsum_ne_top hfin₁).eventually (Iio_mem_nhds (ENNReal.ofReal_pos.2 hδ))
    filter_upwards [hbal, hsmall] with m hmbal hmsmall
    by_contra! hlt
    exact not_lt_of_ge (hM (n m) (hmbal.1.pos c₀) hlt.le) hmsmall
  -- Scale `a` by `(2 ρ c₀)^β` so `a' (n m c₀)^β ≤ a w m ^ β` once `n m c₀ / w m < 2 ρ c₀`.
  have h2ρ : 0 < 2 * ρ c₀ := mul_pos zero_lt_two (hρ c₀)
  let a' : ℝ := a / (2 * ρ c₀) ^ β
  have ha' : 0 < a' := div_pos ha (Real.rpow_pos_of_pos h2ρ β)
  obtain ⟨bad, N, hfin, hN⟩ := hlow a' ha'
  have hrat : ∀ᶠ m in atTop, (n m c₀ : ℝ) / w m < 2 * ρ c₀ :=
    (hn c₀).eventually (Iio_mem_nhds (by linarith [hρ c₀]))
  obtain ⟨N₀, hN₀⟩ := eventually_atTop.1 (hbal.and (hrat.and (hnc_top.eventually_ge_atTop N)))
  refine (summable_nat_add_iff N₀).1 (Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le)
    (fun m => ?_) ((summable_nat_add_iff N₀).2 (ENNReal.summable_toReal hfin)))
  obtain ⟨hmbal, hmrat, hmN⟩ := hN₀ (m + N₀) (Nat.le_add_left N₀ m)
  have hle : (n (m + N₀) c₀ : ℝ) ≤ 2 * ρ c₀ * w (m + N₀) :=
    ((div_lt_iff₀ hmbal.2.1).1 hmrat).le
  have hcancel : a' * (2 * ρ c₀) ^ β = a :=
    div_mul_cancel₀ a (Real.rpow_pos_of_pos h2ρ β).ne'
  have hexp : Real.exp (-(a * w (m + N₀) ^ β)) ≤
      Real.exp (-(a' * (n (m + N₀) c₀ : ℝ) ^ β)) := by
    refine Real.exp_le_exp.2 (neg_le_neg ?_)
    calc
      a' * (n (m + N₀) c₀ : ℝ) ^ β ≤ a' * (2 * ρ c₀ * w (m + N₀)) ^ β :=
        mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (Nat.cast_nonneg _) hle hβ.le) ha'.le
      _ = a' * ((2 * ρ c₀) ^ β * w (m + N₀) ^ β) := by
        rw [Real.mul_rpow h2ρ.le hmbal.2.1.le]
      _ = a * w (m + N₀) ^ β := by rw [← mul_assoc, hcancel]
  exact hexp.trans
    ((ENNReal.ofReal_le_iff_le_toReal (ENNReal.ne_top_of_tsum_ne_top hfin (m + N₀))).1
      (hN (n (m + N₀)) hmbal.1.pos hmN))

/-- P444 §4 item 4, the iff (A Thm 1.6, B Thm T1.B2 (3), T1(c)): on a ratio schedule, every forward moment-free
    program of at most `D ≥ 1` MatMuls with gates of degree `p`, under every test of degree `pψ` and every coupling,
    converges a.s. iff `Σ exp (-a w^β) < ∞` for every `a > 0`, `β` the sharp forward exponent at `D`. Necessity
    uses W1 or W2 under the product coupling. -/
theorem vardim_forward_stretched_iff (D p pψ : ℕ) (hD : 1 ≤ D) {ρ : C → ℝ} (hρ : ∀ c, 0 < ρ c)
    (n : ℕ → C → ℕ) {w : ℕ → ℝ} (hn : ∀ c, Tendsto (fun m => (n m c : ℝ) / w m) atTop (𝓝 (ρ c))) :
    (∀ a > (0 : ℝ), Summable fun m => Real.exp (-(a * w m ^ forwardExponent D p pψ))) ↔
      ∀ (S : Spec C) (T : ℕ), T ≤ D → ∀ L : ℝ, PLProgram S T L p → S.Forward T →
        ∀ (ψ : (Fin T → ℝ) → ℝ) (Lψ : ℝ), Limits.PseudoLipschitz ψ Lψ pψ → ∀ (c : C)
        {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ),
        (∀ m, Measurable (W m)) → (∀ m, μ.map (W m) = law S (n m)) →
        ∀ᵐ ω ∂μ, Tendsto (fun m => empiricalAverage S (n m) (execute S (n m) (W m ω) T) c ψ) atTop
          (𝓝 (S.realLimit (fun _ => 1) c ψ)) := by
  constructor
  · -- Sufficiency: summability at `β_D` forces `w ≥ 1` eventually, hence summability at every `β_T ≥ β_D`.
    intro hw S T hTD L P hf ψ Lψ hψ c Ω _ μ W hW hlaw
    refine vardim_forward_stretched_as_of_ratio S P hf c ψ hψ hρ n hn (fun a ha => ?_) μ W hW hlaw
    let βD : ℝ := forwardExponent D p pψ
    let βT : ℝ := forwardExponent T p pψ
    have hβD : 0 < βD := forwardExponent_pos D p pψ
    have hβle : βD ≤ βT := forwardExponent_anti hTD p pψ
    obtain ⟨_, _, _, hbal⟩ := eventually_balanced_minDim hρ hn
    have hsmall : ∀ᶠ m in atTop, Real.exp (-(1 * w m ^ βD)) < Real.exp (-1) :=
      (hw 1 zero_lt_one).tendsto_atTop_zero.eventually (Iio_mem_nhds (Real.exp_pos (-1)))
    have hw1 : ∀ᶠ m in atTop, 1 ≤ w m := by
      filter_upwards [hbal, hsmall] with m hm hexp
      have hgt : 1 < w m ^ βD := by
        have := Real.exp_lt_exp.1 hexp
        linarith
      by_contra! hlt
      linarith [Real.rpow_le_one hm.2.1.le hlt.le hβD.le]
    obtain ⟨N, hN⟩ := eventually_atTop.1 hw1
    refine (summable_nat_add_iff N).1 (Summable.of_nonneg_of_le (fun _ => (Real.exp_pos _).le)
      (fun m => ?_) ((summable_nat_add_iff N).2 (hw a ha)))
    refine Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left ?_ ha.le))
    exact Real.rpow_le_rpow_of_exponent_le (hN (m + N) (Nat.le_add_left N m)) hβle
  · -- Necessity: instantiate the hypothesis with the independent product coupling on W1 or W2.
    intro hAS
    let c₀ : C := Classical.arbitrary C
    have hsum_of : ∀ (S : Spec C) (T : ℕ), T ≤ D → ∀ (L : ℝ), PLProgram S T L p → S.Forward T →
        ∀ (ψ : (Fin T → ℝ) → ℝ) (Lψ : ℝ), Limits.PseudoLipschitz ψ Lψ pψ → ∀ ε > (0 : ℝ),
        (∑' m, law S (n m) {W | ε ≤ |empiricalAverage S (n m) (execute S (n m) W T) c₀ ψ -
          S.realLimit (fun _ => 1) c₀ ψ|}) ≠ ∞ := fun S T hTD L P hf ψ Lψ hψ =>
      complete_of_ae_all_couplings (fun m => law S (n m))
        (fun m => (continuous_empiricalAverage S (N := n m) P hψ.continuous c₀).measurable)
        (hAS S T hTD L P hf ψ Lψ hψ c₀)
    have hlin_pl : Limits.PseudoLipschitz (fun u : Fin 1 → ℝ => u 0) 1 pψ := fun u v => by
      have h1 : (1 : ℝ) ≤ (1 + ‖u‖ + ‖v‖) ^ pψ :=
        one_le_pow₀ (by linarith [norm_nonneg u, norm_nonneg v])
      calc
        |u 0 - v 0| ≤ ‖u - v‖ := by simpa only [Real.norm_eq_abs, Pi.sub_apply] using norm_le_pi_norm (u - v) 0
        _ = 1 * 1 * ‖u - v‖ := by ring
        _ ≤ 1 * (1 + ‖u‖ + ‖v‖) ^ pψ * ‖u - v‖ := by gcongr
    have hbad1_fin : (∑' m, law (onesSpec c₀) (n m) {W | (1 : ℝ) ≤
        |empiricalAverage (onesSpec c₀) (n m) (execute (onesSpec c₀) (n m) W 1) c₀ (fun u => u 0) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|}) ≠ ∞ :=
      hsum_of (onesSpec c₀) 1 hD 0 (onesSpec_program c₀ p).1 (onesSpec_program c₀ p).2
        (fun u => u 0) 1 hlin_pl 1 zero_lt_one
    -- Match `forwardExponent D p pψ` with the lower bound of the appropriate witness.
    intro a ha
    let β : ℝ := forwardExponent D p pψ
    refine summable_exp_rpow_of_lower hρ n hn c₀ (β := β) (forwardExponent_pos D p pψ) ha
      (onesSpec_bounded_lower c₀) hbad1_fin fun a' ha' => ?_
    have hpower (hpψ1 : 1 ≤ pψ) (hβeq : β = 2 / ((pψ + 1 : ℕ) : ℝ)) :
        ∃ (bad : (C → ℕ) → ℝ≥0∞) (N : ℕ), (∑' m, bad (n m)) ≠ ∞ ∧
          ∀ k : C → ℕ, (∀ c, 0 < k c) → N ≤ k c₀ →
            ENNReal.ofReal (Real.exp (-(a' * (k c₀ : ℝ) ^ β))) ≤ bad k := by
      obtain ⟨ε, hε, N, hlow⟩ := onesSpec_power_lower c₀ (q := pψ + 1) (by omega) ha'
      refine ⟨fun k => law (onesSpec c₀) k {W | ε ≤
        |empiricalAverage (onesSpec c₀) k (execute (onesSpec c₀) k W 1) c₀ (fun u => |u 0| ^ (pψ + 1)) -
          (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => |u 0| ^ (pψ + 1))|}, N,
        hsum_of (onesSpec c₀) 1 hD 0 (onesSpec_program c₀ p).1 (onesSpec_program c₀ p).2
          (fun u => |u 0| ^ (pψ + 1)) (pψ + 1) (pseudoLipschitz_abs_coord_pow (0 : Fin 1) pψ) ε hε,
        fun k hk hNk => ?_⟩
      rw [hβeq]
      exact hlow k hk hNk
    by_cases hD1 : D ≤ 1
    · by_cases hpψ : pψ = 0
      · have hβeq : β = 1 := by
          simp only [β, forwardExponent, if_pos hD1, hpψ, Nat.cast_zero, zero_add, div_one]
          exact min_eq_left (by norm_num)
        obtain ⟨ε, hε, N, hlow⟩ := onesSpec_linear_lower c₀ ha'
        refine ⟨fun k => law (onesSpec c₀) k {W | ε ≤
          |empiricalAverage (onesSpec c₀) k (execute (onesSpec c₀) k W 1) c₀ (fun u => u 0) -
            (onesSpec c₀).realLimit (T := 1) (fun _ => 1) c₀ (fun u => u 0)|}, N,
          hsum_of (onesSpec c₀) 1 hD 0 (onesSpec_program c₀ p).1 (onesSpec_program c₀ p).2
            (fun u => u 0) 1 hlin_pl ε hε, fun k hk hNk => ?_⟩
        rw [hβeq, Real.rpow_one]
        exact hlow k hk hNk
      · have hpψ1 : 1 ≤ pψ := Nat.pos_of_ne_zero hpψ
        have h2le1 : 2 / ((pψ : ℝ) + 1) ≤ 1 := by
          rw [div_le_iff₀ (by positivity)]
          have : (1 : ℝ) ≤ (pψ : ℝ) := by exact_mod_cast hpψ1
          linarith
        exact hpower hpψ1 (by simp only [β, forwardExponent, if_pos hD1, min_eq_right h2le1, Nat.cast_add_one])
    · have h1p : 1 / ((p : ℝ) + 1) ≤ 1 := by
        rw [div_le_iff₀ (by positivity)]
        linarith [Nat.cast_nonneg (α := ℝ) p]
      by_cases hcmp : 1 / ((p : ℝ) + 1) ≤ 2 / ((pψ : ℝ) + 1)
      · have hβeq : β = 1 / ((p : ℝ) + 1) := by
          simp only [β, forwardExponent, if_neg hD1, min_eq_left hcmp, min_eq_right h1p]
        obtain ⟨ε, hε, N, hlow⟩ := jumpSpec_lower c₀ p ha'
        refine ⟨fun k => law (jumpSpec c₀ p) k {W | ε ≤
          |empiricalAverage (jumpSpec c₀ p) k (execute (jumpSpec c₀ p) k W 2) c₀ (fun u => min |u 1| 1) -
            (jumpSpec c₀ p).realLimit (T := 2) (fun _ => 1) c₀ (fun u => min |u 1| 1)|}, N,
          hsum_of (jumpSpec c₀ p) 2 (by omega) (p + 1) (jumpSpec_program c₀ p).1
            (jumpSpec_program c₀ p).2 (fun u => min |u 1| 1) 1
            ((pseudoLipschitz_min_abs_coord (1 : Fin 2)).mono (by simp) (Nat.zero_le pψ)) ε hε,
          fun k hk hNk => ?_⟩
        rw [hβeq]
        exact hlow k hk hNk
      · have hlt : 2 / ((pψ : ℝ) + 1) < 1 / ((p : ℝ) + 1) := lt_of_not_ge hcmp
        have h2le1 : 2 / ((pψ : ℝ) + 1) ≤ 1 := hlt.le.trans h1p
        have hpψ1 : 1 ≤ pψ := by
          by_contra h0
          have hz : pψ = 0 := by omega
          rw [hz, Nat.cast_zero, zero_add, div_one] at h2le1
          linarith
        exact hpower hpψ1 (by
          simp only [β, forwardExponent, if_neg hD1, min_eq_right hlt.le, min_eq_right h2le1,
            Nat.cast_add_one])

end TensorEngine.VardimReal
