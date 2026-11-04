/- A quantitative Gaussian boundary event for a nonzero two-step witness. -/
import TensorEngine.Proofs.BlockDepthTwo.Init
import TensorEngine.Proofs.DepthRay.AvgEvent
import TensorEngine.Proofs.DepthRay.ReluTail
import TensorEngine.Proofs.DepthRay.SuffixBound

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.BlockDepthTwo

open Programs (Idx matsLaw stdG mv)
open Programs.Stab (ms)

variable {M n L : ℕ}

/-- Either orientation of one raw Gaussian matrix has the same product law. -/
lemma gaussian_oriented_matrix_law (a : Fin M) (t : Bool) :
    (matsLaw M n).map (fun W i j => W (gindex a t i j)) = DepthRay.νb n := by
  have hinj : Function.Injective (fun ij : Fin n × Fin n => gindex a t ij.1 ij.2) := by
    cases t <;> intro x y h <;> simpa [gindex, Prod.ext_iff, and_comm] using h
  have hP : matsLaw M n = Measure.infinitePi (fun _ : Idx M n => gaussianReal 0 1) :=
    (Measure.infinitePi_eq_pi _).symm
  have h2 := Measure.map_infinitePi_infinitePi_of_inj (P := fun _ : Idx M n => gaussianReal 0 1)
    (f := fun ij : Fin n × Fin n => gindex a t ij.1 ij.2) hinj
  have h3 := Measure.infinitePi_map_curry (ι := Fin n) (κ := Fin n) (X := ℝ)
    (fun _ _ => gaussianReal 0 1)
  have h4 : (fun W : Idx M n → ℝ => fun i j => W (gindex a t i j)) =
      (MeasurableEquiv.curry (Fin n) (Fin n) ℝ) ∘
        (fun (W : Idx M n → ℝ) (ij : Fin n × Fin n) => W (gindex a t ij.1 ij.2)) := rfl
  rw [h4, ← Measure.map_map (MeasurableEquiv.curry (Fin n) (Fin n) ℝ).measurable
    (by fun_prop), hP, h2, h3, DepthRay.νb, Measure.infinitePi_eq_pi]
  congr 1
  funext i
  exact Measure.infinitePi_eq_pi _

/-- A fixed vector's Gaussian image retains half its energy except with exponentially small probability. -/
lemma lowerTail_linear_sq (hn : 0 < n) (u : Vec n) (hu : 0 < ms u) :
    DepthRay.νb n {W | 2 * ms (mv (fun i j => W i j / Real.sqrt n) u) ≤ ms u}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) := by
  set μ := DepthRay.νb n
  let : IsProbabilityMeasure μ := by dsimp [μ, DepthRay.νb]; infer_instance
  set s := ms u with hsdef
  set c : Fin n → ℝ := fun j => u j / Real.sqrt n with hcdef
  have hc : ∑ j, c j ^ 2 = s := by
    simp only [hcdef, div_pow, Real.sq_sqrt (Nat.cast_nonneg n), hsdef, ms, ← sum_div]
  set Y : Fin n → (Mat n → ℝ) := fun r W => (∑ j, W r j * c j) ^ 2 with hY
  have hYm : ∀ r, Measurable (Y r) := fun r => by simp only [hY]; fun_prop
  have hind : iIndepFun Y μ :=
    iIndepFun_pi (X := fun _ (z : Fin n → ℝ) => (∑ j, z j * c j) ^ 2)
      fun _ => (by fun_prop : Measurable fun z : Fin n → ℝ => (∑ j, z j * c j) ^ 2).aemeasurable
  have hlinear : ∀ (W : Mat n) (r : Fin n), mv (fun i j => W i j / Real.sqrt n) u r = ∑ j, W r j * c j := by
    intro W r
    apply sum_congr rfl
    intro j _
    dsimp [c]
    ring
  have hset : {W : Mat n | 2 * ms (mv (fun i j => W i j / Real.sqrt n) u) ≤ ms u} =
      {W | (∑ r, Y r) W ≤ n * s / 2} := by
    ext W
    simp only [Set.mem_ofPred_eq, ms, hlinear, hY, Finset.sum_apply]
    change 2 * ((∑ i, (∑ j, W i j * c j) ^ 2) / n) ≤ s ↔ _
    have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
    constructor
    · intro h
      have h' := (div_le_iff₀ hn').mp
        (show (∑ i, (∑ j, W i j * c j) ^ 2) / n ≤ s / 2 by linarith)
      nlinarith
    · intro h
      have h' := (div_le_iff₀ hn').mpr
        (show (∑ i, (∑ j, W i j * c j) ^ 2) ≤ s / 2 * n by nlinarith)
      linarith
  rw [hset]
  have hint : Integrable (fun W => Real.exp (-1 / (2 * s) * (∑ r, Y r) W)) μ :=
    (integrable_const (1 : ℝ)).mono' (by fun_prop) (Filter.Eventually.of_forall fun W => by
      have h0 : 0 ≤ (∑ r, Y r) W := by
        simp only [Finset.sum_apply, hY]
        exact sum_nonneg fun r _ => sq_nonneg _
      rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
      apply Real.exp_le_one_iff.mpr
      exact mul_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg (by norm_num) (by positivity)) h0)
  have hch := measure_le_le_exp_mul_mgf (μ := μ) (X := ∑ r, Y r) (n * s / 2)
    (t := -1 / (2 * s)) (div_nonpos_of_nonpos_of_nonneg (by norm_num) (by positivity)) hint
  rw [hind.mgf_sum hYm] at hch
  have hmgf : ∀ r, mgf (Y r) μ (-1 / (2 * s)) = 1 / Real.sqrt 2 := by
    intro r
    have e : ∀ W : Mat n, Real.exp (-1 / (2 * s) * Y r W) =
        (fun z : ℝ => Real.exp (-((1 / (2 * s)) * z ^ 2))) (∑ j, W r j * c j) := fun W => by
      simp only [hY]
      congr 1
      ring
    unfold mgf
    simp_rw [e]
    refine (DepthRay.integral_row r c (f := fun z : ℝ => Real.exp (-((1 / (2 * s)) * z ^ 2)))
      (by fun_prop)).trans ?_
    rw [hc, ActLower.integral_exp_neg_mul_sq _ (by positivity)]
    have he : 1 + 2 * (1 / (2 * s)) * ((s.toNNReal : NNReal) : ℝ) = 2 := by
      rw [Real.coe_toNNReal _ hu.le]
      field_simp
      norm_num
    rw [he]
  simp only [hmgf, prod_const, card_univ, Fintype.card_fin] at hch
  have hinv : 1 / Real.sqrt 2 ≤ (23 : ℝ) / 32 := by
    have hroot : (7 : ℝ) / 5 ≤ Real.sqrt 2 := Real.le_sqrt_of_sq_le (by norm_num)
    rw [div_le_div_iff₀ (by positivity) (by norm_num)]
    nlinarith
  have hbase : Real.exp (1 / 4) * (1 / Real.sqrt 2) ≤ Real.exp (-1 / 32) := by
    have hexp : (23 : ℝ) / 32 ≤ Real.exp (-9 / 32) := by linarith [Real.add_one_le_exp (-9 / 32 : ℝ)]
    calc Real.exp (1 / 4) * (1 / Real.sqrt 2) ≤ Real.exp (1 / 4) * Real.exp (-9 / 32) := by gcongr; exact hinv.trans hexp
      _ = Real.exp (-1 / 32) := by rw [← Real.exp_add]; norm_num
  have hexp : Real.exp (-(-1 / (2 * s)) * (n * s / 2)) = Real.exp (1 / 4) ^ n := by
    rw [← Real.exp_nat_mul]
    congr 1
    field_simp
    norm_num
  rw [← ofReal_measureReal]
  apply ENNReal.ofReal_le_ofReal
  refine hch.trans ?_
  rw [hexp, show -(n : ℝ) / 32 = (n : ℕ) * (-1 / 32) by ring, Real.exp_nat_mul, ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) hbase n

/-- Uniform exponential lower tail for a fixed boundary vector and either matrix orientation. -/
theorem gaussian_boundary_energy_lowerTail (hn : 0 < n) (a : Fin M) (t : Bool)
    (u : Vec n) (hu : 0 < ms u) :
    matsLaw M n {W | 2 * ms (mv (fun i j => W (gindex a t i j) / Real.sqrt n) u) ≤ ms u}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) := by
  let E : Set (Mat n) := {W | 2 * ms (mv (fun i j => W i j / Real.sqrt n) u) ≤ ms u}
  change matsLaw M n ((fun W i j => W (gindex a t i j)) ⁻¹' E) ≤ _
  have hm : Measurable (fun W : Idx M n → ℝ => fun i j : Fin n => W (gindex a t i j)) :=
    Measurable.of_eval fun i => Measurable.of_eval fun j => measurable_pi_apply _
  refine (Measure.le_map_apply hm.aemeasurable E).trans ?_
  rw [gaussian_oriented_matrix_law]
  exact lowerTail_linear_sq hn u hu

/-- The fixed-boundary Gaussian contraction has a width-inverse square-tail bound. -/
theorem gaussian_boundary_corr_tail (hn : 0 < n) (a b : Fin M) (hab : a ≠ b)
    (u v : Vec n) {ε : ℝ} (hε : 0 < ε) :
    matsLaw M n {W | ε ≤ |corr (fun i j => W (a, i, j) / Real.sqrt n)
      (fun i j => W (b, i, j) / Real.sqrt n) u v|}
      ≤ ENNReal.ofReal (ms u * ms v / n / ε ^ 2) := by
  simp_rw [corr_normalized hn]
  have hm := gCorr_moment_of_memLp hn a b hab (fun _ => u) (fun _ => v)
    (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) (fun _ => measurable_const)
    (fun _ => measurable_const) (fun _ _ => memLp_const _)
  have he : (∫ W, gCorr a b W u v ^ 2 ∂matsLaw M n) = ms u * ms v / n := by
    simpa using hm.2
  have hmk := mul_meas_ge_le_integral_of_nonneg (μ := matsLaw M n)
    (f := fun W => gCorr a b W u v ^ 2) (Filter.Eventually.of_forall fun _ => sq_nonneg _)
    hm.1.integrable_sq (ε ^ 2)
  have hs : {W : Idx M n → ℝ | ε ≤ |gCorr a b W u v|} =
      {W | ε ^ 2 ≤ gCorr a b W u v ^ 2} := by
    ext W
    simpa only [sq_abs, Set.mem_ofPred_eq] using (sq_le_sq₀ hε.le (abs_nonneg (gCorr a b W u v))).symm
  rw [hs, ← ofReal_measureReal]
  apply ENNReal.ofReal_le_ofReal
  apply (le_div_iff₀ (sq_pos_of_pos hε)).mpr
  rw [mul_comm]
  exact hmk.trans_eq he

/-- Initial boundary data for every block, before any training-dependent signal is introduced. -/
def boundaryEvent (R ε : ℝ) (u v : Vec n) (W : Idx (2 * L) n → ℝ) : Prop :=
  (∀ k, Programs.Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n) R) ∧
  ∀ l < L, ms u ≤ 2 * ms (mv (gaussA W l) u) ∧
    ms v ≤ 2 * ms (mv (trans (gaussB W l)) v) ∧
    |corr (gaussA W l) (gaussB W l) u v| ≤ ε

lemma boundary_layer_bad_le (hn : 0 < n) (u v : Vec n) (hu : 0 < ms u) (hv : 0 < ms v)
    {ε : ℝ} (hε : 0 < ε) {l : ℕ} (hl : l < L) :
    matsLaw (2 * L) n {W | ¬ (ms u ≤ 2 * ms (mv (gaussA W l) u) ∧
      ms v ≤ 2 * ms (mv (trans (gaussB W l)) v) ∧ |corr (gaussA W l) (gaussB W l) u v| ≤ ε)}
      ≤ ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) +
        (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) + ENNReal.ofReal (ms u * ms v / n / ε ^ 2)) := by
  let a : Fin (2 * L) := ⟨2 * l, by omega⟩
  let b : Fin (2 * L) := ⟨2 * l + 1, by omega⟩
  have hA (W : Idx (2 * L) n → ℝ) : gaussA W l = fun i j => W (a, i, j) / Real.sqrt n := by
    funext i j
    simp only [gaussA, DepthRay.wOf_apply' (by omega : 2 * l < 2 * L)]
    rfl
  have hB (W : Idx (2 * L) n → ℝ) : gaussB W l = fun i j => W (b, i, j) / Real.sqrt n := by
    funext i j
    simp only [gaussB, DepthRay.wOf_apply' (by omega : 2 * l + 1 < 2 * L)]
    rfl
  have hsub : {W : Idx (2 * L) n → ℝ | ¬ (ms u ≤ 2 * ms (mv (gaussA W l) u) ∧
      ms v ≤ 2 * ms (mv (trans (gaussB W l)) v) ∧ |corr (gaussA W l) (gaussB W l) u v| ≤ ε)} ⊆
      {W | 2 * ms (mv (gaussA W l) u) ≤ ms u} ∪
        ({W | 2 * ms (mv (trans (gaussB W l)) v) ≤ ms v} ∪
          {W | ε ≤ |corr (gaussA W l) (gaussB W l) u v|}) := by
    intro W hW
    by_cases hx : ms u ≤ 2 * ms (mv (gaussA W l) u)
    · by_cases hd : ms v ≤ 2 * ms (mv (trans (gaussB W l)) v)
      · exact Or.inr (Or.inr (not_le.mp (fun he => hW ⟨hx, hd, he⟩)).le)
      · exact Or.inr (Or.inl (not_le.mp hd).le)
    · exact Or.inl (not_le.mp hx).le
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · simpa only [hA, gindex, Bool.false_eq_true, ↓reduceIte] using
      gaussian_boundary_energy_lowerTail hn a false u hu
  · refine (measure_union_le _ _).trans (add_le_add ?_ ?_)
    · simp_rw [hB]
      change matsLaw (2 * L) n {W | 2 * ms (mv (fun i j => W (b, j, i) / Real.sqrt n) v) ≤ ms v} ≤ _
      simpa only [gindex, ↓reduceIte] using gaussian_boundary_energy_lowerTail hn b true v hv
    · simp_rw [hA, hB]
      apply gaussian_boundary_corr_tail hn a b _ u v hε
      intro hab
      have hh := congrArg Fin.val hab
      change 2 * l = 2 * l + 1 at hh
      omega

/-- Every premise is an initial Gaussian event; its failure is O(L/n) plus exponential tails. -/
theorem probability_boundaryEvent_compl_le (hn : 0 < n) (u v : Vec n)
    (hu : 0 < ms u) (hv : 0 < ms v) {ε anet t : ℝ} (hε : 0 < ε)
    (hnet : 0 < anet) (hnet2 : 2 * anet < 1) (ht : 0 ≤ t) :
    matsLaw (2 * L) n {W | ¬ boundaryEvent (t / (1 - 2 * anet)) ε u v W}
      ≤ ENNReal.ofReal (2 * (L : ℝ) * ((1 + 2 / anet) ^ 2 * Real.exp (-(t ^ 2 / 2))) ^ n) +
        L • (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) +
          (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) + ENNReal.ofReal (ms u * ms v / n / ε ^ 2))) := by
  let Bad : Fin L → Set (Idx (2 * L) n → ℝ) := fun l => {W | ¬
    (ms u ≤ 2 * ms (mv (gaussA W l) u) ∧ ms v ≤ 2 * ms (mv (trans (gaussB W l)) v) ∧
      |corr (gaussA W l) (gaussB W l) u v| ≤ ε)}
  have hsub : {W : Idx (2 * L) n → ℝ | ¬ boundaryEvent (t / (1 - 2 * anet)) ε u v W} ⊆
      {W | ¬ ∀ k, Programs.Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n)
        (t / (1 - 2 * anet))} ∪ ⋃ l : Fin L, Bad l := by
    intro W hW
    by_cases hop : ∀ k, Programs.Stab.OpNormLe (fun i j => DepthRay.wOf W k i j / Real.sqrt n)
        (t / (1 - 2 * anet))
    · apply Or.inr
      by_contra hbad
      simp only [Set.mem_iUnion, not_exists] at hbad
      apply hW
      refine ⟨hop, fun l hl => ?_⟩
      exact not_not.mp (hbad ⟨l, hl⟩)
    · exact Or.inl hop
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans (add_le_add ?_ ?_))
  · simpa only [Nat.cast_mul, Nat.cast_ofNat] using DepthRay.event_compl_le (2 * L) n hnet hnet2 ht
  · refine (measure_iUnion_fintype_le _ Bad).trans ?_
    calc ∑ l, matsLaw (2 * L) n (Bad l) ≤ ∑ _l : Fin L,
        (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) +
          (ENNReal.ofReal (Real.exp (-(n : ℝ) / 32)) + ENNReal.ofReal (ms u * ms v / n / ε ^ 2))) :=
          Finset.sum_le_sum fun l _ => boundary_layer_bad_le hn u v hu hv hε l.isLt
      _ = _ := by simp

lemma exp_neg_le_div (x : ℝ) (hx : 0 < x) : Real.exp (-x) ≤ 1 / x := by
  rw [Real.exp_neg, one_div]
  apply inv_anti₀ hx
  linarith [Real.add_one_le_exp x]

lemma boundary_operator_base : (81 : ℝ) * Real.exp (-8) ≤ Real.exp (-1) := by
  have he : (81 : ℝ) ≤ Real.exp 7 := by
    calc (81 : ℝ) ≤ 2 ^ 7 := by norm_num
      _ ≤ Real.exp 1 ^ 7 := pow_le_pow_left₀ (by norm_num) (by linarith [Real.add_one_le_exp (1 : ℝ)]) 7
      _ = Real.exp 7 := by rw [← Real.exp_nat_mul]; norm_num
  calc (81 : ℝ) * Real.exp (-8) ≤ Real.exp 7 * Real.exp (-8) := mul_le_mul_of_nonneg_right he (Real.exp_pos _).le
    _ = Real.exp (-1) := by rw [← Real.exp_add]; norm_num

/-- A concrete joint ray at operator radius eight; neither width nor depth is held fixed. -/
theorem probability_boundaryEvent_square_ray (hL : 0 < L) (u v : Vec (L ^ 2))
    (hu : ms u = 1) (hv : ms v = 1) {ε : ℝ} (hε : 0 < ε) :
    matsLaw (2 * L) (L ^ 2) {W | ¬ boundaryEvent 8 ε u v W}
      ≤ ENNReal.ofReal ((66 + 1 / ε ^ 2) / L) := by
  have hn : 0 < L ^ 2 := pow_pos hL 2
  have hLr : (0 : ℝ) < L := Nat.cast_pos.mpr hL
  have hLne : (L : ℝ) ≠ 0 := hLr.ne'
  have hbase := probability_boundaryEvent_compl_le (L := L) hn u v (by rw [hu]; norm_num)
    (by rw [hv]; norm_num) hε (anet := 1 / 4) (t := 4) (by norm_num) (by norm_num) (by norm_num)
  norm_num only [show (4 : ℝ) / (1 - 2 * (1 / 4)) = 8 by norm_num,
    show ((1 : ℝ) + 2 / (1 / 4)) ^ 2 = 81 by norm_num,
    show -((4 : ℝ) ^ 2 / 2) = -8 by norm_num, hu, hv, one_mul, Nat.cast_pow] at hbase
  have hop : 2 * (L : ℝ) * (81 * Real.exp (-8)) ^ (L ^ 2) ≤ 2 / L := by
    calc 2 * (L : ℝ) * (81 * Real.exp (-8)) ^ (L ^ 2)
        ≤ 2 * (L : ℝ) * Real.exp (-1) ^ (L ^ 2) := by gcongr; exact boundary_operator_base
      _ = 2 * (L : ℝ) * Real.exp (-((L : ℝ) ^ 2)) := by rw [← Real.exp_nat_mul]; simp
      _ ≤ 2 * (L : ℝ) * (1 / (L : ℝ) ^ 2) :=
        mul_le_mul_of_nonneg_left (exp_neg_le_div _ (sq_pos_of_pos hLr)) (by positivity)
      _ = 2 / L := by field_simp
  have henergy : (L : ℝ) * Real.exp (-((L : ℝ) ^ 2) / 32) ≤ 32 / L := by
    have h := exp_neg_le_div ((L : ℝ) ^ 2 / 32) (by positivity)
    calc (L : ℝ) * Real.exp (-((L : ℝ) ^ 2) / 32)
        = (L : ℝ) * Real.exp (-((L : ℝ) ^ 2 / 32)) := by congr 2; ring
      _ ≤ (L : ℝ) * (1 / ((L : ℝ) ^ 2 / 32)) := mul_le_mul_of_nonneg_left h hLr.le
      _ = 32 / L := by field_simp
  have he0 : 0 ≤ Real.exp (-((L : ℝ) ^ 2) / 32) := (Real.exp_pos _).le
  have hc0 : 0 ≤ 1 / (L : ℝ) ^ 2 / ε ^ 2 := by positivity
  have heq : L • (ENNReal.ofReal (Real.exp (-((L : ℝ) ^ 2) / 32)) +
      (ENNReal.ofReal (Real.exp (-((L : ℝ) ^ 2) / 32)) +
        ENNReal.ofReal (1 / (L : ℝ) ^ 2 / ε ^ 2))) =
      ENNReal.ofReal ((L : ℝ) * (2 * Real.exp (-((L : ℝ) ^ 2) / 32) + 1 / (L : ℝ) ^ 2 / ε ^ 2)) := by
    rw [nsmul_eq_mul, ← ENNReal.ofReal_add he0 hc0, ← ENNReal.ofReal_add he0 (add_nonneg he0 hc0),
      ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul hLr.le]
    congr 1
    ring
  rw [heq] at hbase
  refine hbase.trans ?_
  rw [← ENNReal.ofReal_add (by positivity) (by positivity)]
  apply ENNReal.ofReal_le_ofReal
  have hec : (L : ℝ) * (1 / (L : ℝ) ^ 2 / ε ^ 2) = 1 / ε ^ 2 / L := by field_simp
  have heall : (66 + 1 / ε ^ 2) / (L : ℝ) = 2 / L + 2 * (32 / L) + 1 / ε ^ 2 / L := by ring
  rw [heall]
  nlinarith

/-- The initial event holds with probability tending to one on the growing square ray. -/
theorem probability_boundaryEvent_square_ray_tendsto
    (u v : (L : ℕ) → Vec (L ^ 2)) (hu : ∀ L, 0 < L → ms (u L) = 1)
    (hv : ∀ L, 0 < L → ms (v L) = 1) {ε : ℝ} (hε : 0 < ε) :
    Filter.Tendsto (fun L => matsLaw (2 * L) (L ^ 2) {W | ¬ boundaryEvent 8 ε (u L) (v L) W})
      Filter.atTop (nhds 0) := by
  have ht : Filter.Tendsto (fun L : ℕ => ENNReal.ofReal ((66 + 1 / ε ^ 2) / (L : ℝ)))
      Filter.atTop (nhds 0) := by
    simpa using ENNReal.tendsto_ofReal
      (tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop (R := ℝ)))
  apply tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Filter.Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [Filter.eventually_ge_atTop 1] with L hL
  have hp : 0 < L := by omega
  exact probability_boundaryEvent_square_ray hp (u L) (v L) (hu L hp) (hv L hp) hε

end TensorEngine.BlockDepthTwo

#print axioms TensorEngine.BlockDepthTwo.gaussian_boundary_energy_lowerTail
#print axioms TensorEngine.BlockDepthTwo.gaussian_boundary_corr_tail

#print axioms TensorEngine.BlockDepthTwo.probability_boundaryEvent_compl_le

#print axioms TensorEngine.BlockDepthTwo.probability_boundaryEvent_square_ray

#print axioms TensorEngine.BlockDepthTwo.probability_boundaryEvent_square_ray_tendsto
