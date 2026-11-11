import TensorEngine.Proofs.AttnBall.Query.Perp

/-! The keys: iid centred Gaussian rows through the uniform-gain RMS norm, and the spread of the projected keys. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-! ### The keys: iid centred Gaussian rows through the uniform-gain RMS norm -/

/-- The RMS norm with a uniform gain is odd. -/
theorem rmsnormGain_neg {d : ℕ} (eps γ : ℝ) (x : Fin d → ℝ) :
    Ops.rmsnormGain eps (fun _ => γ) (fun c => -x c) = fun c => -Ops.rmsnormGain eps (fun _ => γ) x c := by
  funext c
  have hms : meanSquare d (fun c => -x c) = meanSquare d x := by
    rw [meanSquare_eq, meanSquare_eq]
    simp
  rw [rmsnormGain_apply, rmsnormGain_apply, hms]
  ring

/-- A normalised key's component orthogonal to the raw query q. -/
noncomputable def keyPerp {d : ℕ} (eps γ : ℝ) (q x : Fin d → ℝ) : Fin d → ℝ :=
  perp q (Ops.rmsnormGain eps (fun _ => γ) x)

theorem keyPerp_neg {d : ℕ} (eps γ : ℝ) (q x : Fin d → ℝ) :
    keyPerp eps γ q (fun c => -x c) = fun c => -keyPerp eps γ q x c := by
  rw [keyPerp, rmsnormGain_neg, perp_neg]
  rfl

theorem sum_perp_sq_le {d : ℕ} (x v : Fin d → ℝ) : ∑ c, perp x v c ^ 2 ≤ ∑ c, v c ^ 2 := by
  rw [perp_sq]
  exact sub_le_self _ (div_nonneg (sq_nonneg _) (Finset.sum_nonneg fun _ _ => sq_nonneg _))

theorem keyPerp_sq_le {d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q x : Fin d → ℝ) (c : Fin d) :
    keyPerp eps γ q x c ^ 2 ≤ d * γ ^ 2 := by
  have h1 : keyPerp eps γ q x c ^ 2 ≤ ∑ c, keyPerp eps γ q x c ^ 2 :=
    Finset.single_le_sum (f := fun c => keyPerp eps γ q x c ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ c)
  have h2 := sum_perp_sq_le q (Ops.rmsnormGain eps (fun _ => γ) x)
  have h3 := meanSquare_rmsnormGain_le d eps γ heps x
  have hd : (0 : ℝ) < d := by exact_mod_cast Fin.pos c
  rw [meanSquare_eq, div_le_iff₀ hd] at h3
  simp only [keyPerp] at h1 ⊢
  linarith

theorem measurable_rmsnormGain_apply {d : ℕ} (eps γ : ℝ) (c : Fin d) :
    Measurable fun x : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) x c :=
  (measurable_pi_apply c).comp (measurable_rmsnormGain d eps γ)

theorem measurable_perp {α : Type*} [MeasurableSpace α] {d : ℕ} {x v : α → Fin d → ℝ}
    (hx : ∀ c, Measurable fun a => x a c) (hv : ∀ c, Measurable fun a => v a c) (c : Fin d) :
    Measurable fun a => perp (x a) (v a) c := by
  simp only [perp]
  refine (hv c).sub (((Finset.measurable_sum _ fun i _ => (hv i).mul (hx i)).div
    (Finset.measurable_sum _ fun i _ => (hx i).pow_const 2)).mul (hx c))

theorem measurable_keyPerp {d : ℕ} (eps γ : ℝ) (q : Fin d → ℝ) (c : Fin d) :
    Measurable fun x : Fin d → ℝ => keyPerp eps γ q x c := by
  show Measurable fun x => perp q (Ops.rmsnormGain eps (fun _ => γ) x) c
  exact measurable_perp (x := fun _ => q) (v := fun x => Ops.rmsnormGain eps (fun _ => γ) x)
    (fun _ => measurable_const) (measurable_rmsnormGain_apply eps γ) c

section Keys

variable {d : ℕ} (v : NNReal)

theorem map_neg_row :
    (Measure.pi fun _ : Fin d => gaussianReal 0 v).map (fun x c => -x c)
      = Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have h := Measure.pi_map_pi (μ := fun _ : Fin d => gaussianReal 0 v) (f := fun _ (x : ℝ) => -x)
    (fun _ => measurable_neg.aemeasurable)
  refine h.trans ?_
  congr 1
  funext i
  simp [gaussianReal_map_neg]

/-- Negating key j preserves the iid law of the keys. -/
theorem map_flipKey {K : ℕ} (j : Fin K) :
    (Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v).map
        (fun k i => if i = j then (fun c => -k i c) else k i)
      = Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v := by
  have hneg : Measurable fun (x : Fin d → ℝ) c => -x c := by fun_prop
  have h := Measure.pi_map_pi (μ := fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v)
    (f := fun i (x : Fin d → ℝ) => if i = j then (fun c => -x c) else x)
    (fun i => by
      by_cases hi : i = j
      · simpa [hi] using hneg.aemeasurable
      · simpa [hi] using aemeasurable_id')
  refine h.trans ?_
  congr 1
  funext i
  by_cases hi : i = j
  · simp only [hi, ite_true]
    exact map_neg_row v
  · simp [hi]

/-- E |perp_q(k̂)|^2 over one key row: d m - m |q|^2/|q|^2 with m = (1/d) Σ_c E k̂_c^2. -/
theorem keyPerp_energy (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)
      = (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
        - (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
          / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  set y := fun x : Fin d → ℝ => Ops.rmsnormGain eps (fun _ => γ) x
  have hy : ∀ c, Measurable fun x => y x c := measurable_rmsnormGain_apply eps γ
  have hbound : ∀ x c, |y x c| ≤ Real.sqrt (d * γ ^ 2) := fun x c =>
    Real.abs_le_sqrt (rmsnormGain_sq_le d eps γ heps x c)
  have hint : ∀ c c', Integrable (fun x => y x c * y x c') μ := fun c c' =>
    Integrable.of_bound ((hy c).mul (hy c')).aestronglyMeasurable (Real.sqrt (d * γ ^ 2) * Real.sqrt (d * γ ^ 2))
      (ae_of_all _ fun x => by
        rw [Real.norm_eq_abs, abs_mul]
        exact mul_le_mul (hbound x c) (hbound x c') (abs_nonneg _) (Real.sqrt_nonneg _))
  have hint2 : ∀ c, Integrable (fun x => y x c ^ 2) μ := fun c => by simpa [sq] using hint c c
  set m := ∑ c, ∫ x, y x c ^ 2 ∂μ
  have hpt : ∀ x, ∑ c, keyPerp eps γ q x c ^ 2
      = ∑ c, y x c ^ 2 - (∑ i, ∑ i', q i * q i' * (y x i * y x i')) / ∑ i, q i ^ 2 := by
    intro x
    rw [keyPerp, perp_sq]
    congr 2
    rw [sq, Finset.sum_mul_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun i' _ => by ring
  simp_rw [hpt]
  rw [integral_sub (integrable_finsetSum _ fun c _ => hint2 c)
      ((integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ =>
        (hint i i').const_mul (q i * q i')).div_const _),
    integral_finsetSum _ fun c _ => hint2 c, integral_div,
    integral_finsetSum _ fun i _ => integrable_finsetSum _ fun i' _ => (hint i i').const_mul (q i * q i')]
  simp_rw [integral_finsetSum _ fun i' _ => (hint _ i').const_mul _, integral_const_mul]
  have hiso : ∀ i i', ∫ x, y x i * y x i' ∂μ = if i = i' then m / d else 0 := fun i i' =>
    rms_gaussian_row_isotropy v eps γ i i'
  simp_rw [hiso, mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  rw [← Finset.sum_mul, show (∑ c, ∫ x, y x c ^ 2 ∂μ) = m from rfl]
  simp_rw [← sq]
  ring

variable {K : ℕ}

/-- The iid law of K key rows. -/
noncomputable abbrev keyLaw (d K : ℕ) (v : NNReal) : Measure (Fin K → Fin d → ℝ) :=
  Measure.pi fun _ : Fin K => Measure.pi fun _ : Fin d => gaussianReal 0 v

theorem integrable_keyPerp_mul (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) (j l : Fin K) (c : Fin d) :
    Integrable (fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c)
      (keyLaw d K v) := by
  have hm : ∀ j, Measurable fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c := fun j =>
    (measurable_keyPerp eps γ q c).comp (measurable_pi_apply j)
  have hb : ∀ x, |keyPerp eps γ q x c| ≤ Real.sqrt (d * γ ^ 2) := fun x =>
    Real.abs_le_sqrt (keyPerp_sq_le eps γ heps q x c)
  exact Integrable.of_bound ((hm j).mul (hm l)).aestronglyMeasurable
    (Real.sqrt (d * γ ^ 2) * Real.sqrt (d * γ ^ 2)) (ae_of_all _ fun k => by
      rw [Real.norm_eq_abs, abs_mul]
      exact mul_le_mul (hb _) (hb _) (abs_nonneg _) (Real.sqrt_nonneg _))

/-- Distinct keys are uncorrelated after the norm and the projection: negating key j negates its term. -/
theorem keyPerp_cross (eps γ : ℝ) (q : Fin d → ℝ) {j l : Fin K} (hjl : j ≠ l) (c : Fin d) :
    ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v) = 0 := by
  set R := fun (k : Fin K → Fin d → ℝ) i => if i = j then (fun c => -k i c) else k i
  have hR : Measurable R := by
    refine measurable_pi_iff.2 fun i => ?_
    by_cases hi : i = j
    · simp only [R, hi, ite_true]
      fun_prop
    · simpa [R, hi] using measurable_pi_apply i
  have hF : Measurable fun k : Fin K → Fin d → ℝ => keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c :=
    ((measurable_keyPerp eps γ q c).comp (measurable_pi_apply j)).mul
      ((measurable_keyPerp eps γ q c).comp (measurable_pi_apply l))
  have h := integral_map (μ := keyLaw d K v) hR.aemeasurable hF.aestronglyMeasurable
  rw [keyLaw, map_flipKey] at h
  have hflip : ∀ k : Fin K → Fin d → ℝ, keyPerp eps γ q (R k j) c * keyPerp eps γ q (R k l) c
      = -(keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c) := by
    intro k
    simp only [R, ite_true, Ne.symm hjl, ite_false, keyPerp_neg]
    ring
  simp_rw [hflip, integral_neg] at h
  change ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v)
      = -∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v) at h
  linarith

/-- The projected-key energy of each key is that of one row. -/
theorem keyPerp_marginal (eps γ : ℝ) (q : Fin d → ℝ) (j : Fin K) :
    ∫ k, ∑ c, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v)
      = ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  have hF : Measurable fun x : Fin d → ℝ => ∑ c, keyPerp eps γ q x c ^ 2 :=
    Finset.measurable_sum _ fun c _ => (measurable_keyPerp eps γ q c).pow_const 2
  have h := integral_map (μ := keyLaw d K v) (measurable_pi_apply j).aemeasurable hF.aestronglyMeasurable
  rw [keyLaw, (measurePreserving_eval _ j).map_eq] at h
  exact h.symm

/-- E Σ_c (Σ_j w_jc)^2 = Σ_j E |w_j|^2 for the projected normalised keys w_j. -/
theorem keyPerp_sum_sq (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ k, ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2 ∂(keyLaw d K v)
      = ∑ j : Fin K, ∫ k, ∑ c, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v) := by
  have hexp : ∀ k : Fin K → Fin d → ℝ, ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2
      = ∑ c, ∑ j, ∑ l, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c := fun k =>
    Finset.sum_congr rfl fun c _ => by rw [sq, Finset.sum_mul_sum]
  simp_rw [hexp]
  rw [integral_finsetSum _ fun c _ => integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l c]
  simp_rw [integral_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l _]
  simp_rw [integral_finsetSum _ fun l _ => integrable_keyPerp_mul v eps γ heps q _ l _]
  have hdiag : ∀ c j, ∑ l, ∫ k, keyPerp eps γ q (k j) c * keyPerp eps γ q (k l) c ∂(keyLaw d K v)
      = ∫ k, keyPerp eps γ q (k j) c ^ 2 ∂(keyLaw d K v) := by
    intro c j
    rw [Finset.sum_eq_single j (fun l _ hl => keyPerp_cross v eps γ q (Ne.symm hl) c) (by simp)]
    simp_rw [sq]
  simp_rw [hdiag]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [integral_finsetSum _ fun c _ => by simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c]

end Keys


/-! ### The spread of the projected keys -/

/-- The centred spread: Σ_c Σ_j (v_jc - mean_c)^2 = Σ_j |v_j|^2 - Σ_c (Σ_j v_jc)^2 / K. -/
theorem spread_decomp {K d : ℕ} (v : Fin K → Fin d → ℝ) (hK : 0 < K) :
    (∑ c, ∑ j, (v j c - (∑ i, v i c) / K) ^ 2) = (∑ j, ∑ c, v j c ^ 2) - (∑ c, (∑ j, v j c) ^ 2) / K := by
  have hKr : (K : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hK)
  have hc : ∀ c : Fin d, (∑ j, (v j c - (∑ i, v i c) / K) ^ 2) = (∑ j, v j c ^ 2) - (∑ j, v j c) ^ 2 / K := by
    intro c
    generalize hS : (∑ j, v j c) = S
    simp_rw [sub_sq]
    simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [show (∑ x, 2 * v x c * (S / K)) = 2 * S * (S / K) by
      rw [← Finset.sum_mul]
      rw [show (∑ i, 2 * v i c) = 2 * S by rw [← Finset.mul_sum, hS]]]
    field_simp
    ring
  simp_rw [hc]
  rw [Finset.sum_sub_distrib, Finset.sum_comm]
  simp only [Finset.sum_div]

theorem integrable_spread (v : NNReal) {K d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    Integrable (fun k : Fin K → Fin d → ℝ => ∑ j, ∑ c, keyPerp eps γ q (k j) c ^ 2) (keyLaw d K v) ∧
      Integrable (fun k : Fin K → Fin d → ℝ => ∑ c, (∑ j, keyPerp eps γ q (k j) c) ^ 2) (keyLaw d K v) := by
  refine ⟨integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun c _ => by
    simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c, integrable_finsetSum _ fun c _ => ?_⟩
  simp_rw [sq, Finset.sum_mul_sum]
  exact integrable_finsetSum _ fun j _ => integrable_finsetSum _ fun l _ =>
    integrable_keyPerp_mul v eps γ heps q j l c

/-- E over K + 1 iid keys of the centred spread of perp_q(k̂_j): K E_x |perp_q(k̂(x))|^2. -/
theorem keys_spread (v : NNReal) {K d : ℕ} (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    ∫ k, ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
        ∂(keyLaw d (K + 1) v)
      = K * ∫ x, ∑ c, keyPerp eps γ q x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  simp_rw [spread_decomp _ (Nat.succ_pos K)]
  obtain ⟨hint, hint2⟩ := integrable_spread v (K := K + 1) eps γ heps q
  have hint1 : ∀ j, Integrable (fun k : Fin (K + 1) → Fin d → ℝ => ∑ c, keyPerp eps γ q (k j) c ^ 2)
      (keyLaw d (K + 1) v) := fun j =>
    integrable_finsetSum _ fun c _ => by simpa [sq] using integrable_keyPerp_mul v eps γ heps q j j c
  rw [integral_sub hint (hint2.div_const _), integral_finsetSum _ fun j _ => hint1 j, integral_div,
    keyPerp_sum_sq v eps γ heps q]
  simp_rw [keyPerp_marginal v eps γ q]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  push_cast
  field_simp
  ring

/-- With m the mean square of one normalised key row (m = (1/d) Σ_c E k̂_c^2), the projected spread over K + 1
    keys has expectation at least K (d - 1) m. -/
theorem keys_spread_ge (v : NNReal) {K d : ℕ} (hd : 0 < d) (eps γ : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ) :
    K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2
        ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v)) / d)
      ≤ ∫ k, ∑ c, ∑ j, (keyPerp eps γ q (k j) c - (∑ i, keyPerp eps γ q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2
        ∂(keyLaw d (K + 1) v) := by
  rw [keys_spread v eps γ heps q, keyPerp_energy v eps γ heps q]
  set m := (∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γ) x c ^ 2 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v))
  have hm : 0 ≤ m := Finset.sum_nonneg fun c _ => integral_nonneg fun x => sq_nonneg _
  have hdR : (0 : ℝ) < d := by exact_mod_cast hd
  have hr : (∑ i, q i ^ 2) / (∑ i, q i ^ 2) ≤ 1 := div_self_le_one _
  have hK : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have h1 : m / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2) ≤ m / d :=
    mul_le_of_le_one_right (div_nonneg hm hdR.le) hr
  have h2 : (d - 1) * (m / d) = m - m / d := by field_simp
  calc K * (d - 1) * (m / d) = K * (m - m / d) := by rw [mul_assoc, h2]
    _ ≤ K * (m - m / d * ((∑ i, q i ^ 2) / ∑ i, q i ^ 2)) :=
        mul_le_mul_of_nonneg_left (by linarith) hK

end TensorEngine.AttnQuery
