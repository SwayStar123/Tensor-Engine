/- The per-token step-0 backward band of a Gaussian weight used once: W0 iid N(0, 1) (n_out × n_in), token q's input
   h_q(θ) and backward signal g_q = F_q(W0 h_q(θ), θ), θ independent of W0. For fixed θ, a reflection takes
   u = h_q / ‖h_q‖ to the first basis vector; ‖W0ᵀ g‖² = (g · W0 u)² + ‖P W0ᵀ g‖² (Parseval); g sees W0 only through
   the column W0 u, and given it ‖P W0ᵀ g‖² is ‖g‖² χ²_{n_in − 1} (`chi_band`, Fubini over the other rotated rows);
   (g · W0 u)² ≤ ‖g‖² χ²_{n_out} (Cauchy–Schwarz). Laurent–Massart tails, Tonelli over θ, a union over the Q tokens. -/
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.Gaussian.Basic
import TensorEngine.Proofs.TransposeBounds.GramNet

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.TransposeBounds

/-- An orthonormal basis of ℝ^(m+1) whose first vector is a given unit vector (a reflection of the standard basis). -/
private lemma exists_basis_first {m : ℕ} (v : Fin (m + 1) → ℝ) (hv : ∑ j, v j ^ 2 = 1) :
    ∃ b : OrthonormalBasis (Fin (m + 1)) ℝ (EuclideanSpace ℝ (Fin (m + 1))), ∀ j, b 0 j = v j := by
  let e := EuclideanSpace.basisFun (Fin (m + 1)) ℝ
  have hn : ‖e 0‖ = ‖WithLp.toLp 2 v‖ := by
    rw [e.orthonormal.1 0, EuclideanSpace.norm_eq]
    simp [hv]
  refine ⟨e.map (Submodule.reflection (ℝ ∙ (e 0 - WithLp.toLp 2 v))ᗮ), fun j => ?_⟩
  rw [OrthonormalBasis.map_apply, Submodule.reflection_sub hn]

private lemma repr_eq_sum {d : ℕ} (b : OrthonormalBasis (Fin d) ℝ (EuclideanSpace ℝ (Fin d))) (x : Fin d → ℝ)
    (k : Fin d) : b.repr (WithLp.toLp 2 x) k = ∑ j, b k j * x j := by
  rw [OrthonormalBasis.repr_apply_apply, PiLp.inner_apply]
  simp [mul_comm]

/-- The rotated table split into its first and remaining transposed rows: `(W u, (k ↦ W b_k)_{k ≥ 1})`. -/
private def splitRot {N m : ℕ} (b : OrthonormalBasis (Fin (m + 1)) ℝ (EuclideanSpace ℝ (Fin (m + 1))))
    (W : Fin N → Fin (m + 1) → ℝ) : (Fin N → ℝ) × (Fin m → Fin N → ℝ) :=
  (fun i => ∑ j, b 0 j * W i j, fun l i => ∑ j, b l.succ j * W i j)

private lemma splitRot_mp {N m : ℕ} (b : OrthonormalBasis (Fin (m + 1)) ℝ (EuclideanSpace ℝ (Fin (m + 1)))) :
    MeasurePreserving (splitRot (N := N) b) (Limits.weightLaw N (m + 1))
      ((Measure.pi fun _ : Fin N => gaussianReal 0 1).prod (Limits.weightLaw m N)) := by
  have hrow : MeasurePreserving (fun r : Fin (m + 1) → ℝ => fun k => ∑ j, b k j * r j)
      (Measure.pi fun _ => gaussianReal 0 1) (Measure.pi fun _ => gaussianReal 0 1) := by
    refine ⟨by fun_prop, ?_⟩
    have h := pi_map_repr b
    simp_rw [funext fun r : Fin (m + 1) → ℝ => funext (repr_eq_sum b r)] at h
    exact h
  have hrot : MeasurePreserving (fun W : Fin N → Fin (m + 1) → ℝ => fun i k => ∑ j, b k j * W i j)
      (Limits.weightLaw N (m + 1)) (Limits.weightLaw N (m + 1)) :=
    measurePreserving_pi _ _ fun _ => hrow
  have htr : MeasurePreserving (fun W : Fin N → Fin (m + 1) → ℝ => fun j i => W i j)
      (Limits.weightLaw N (m + 1)) (Limits.weightLaw (m + 1) N) :=
    ⟨by fun_prop, GaussianCond.law_map_transpose N (m + 1) 1⟩
  have hcut := measurePreserving_piFinSuccAbove (fun _ : Fin (m + 1) => Measure.pi fun _ : Fin N => gaussianReal 0 1) 0
  have h := hcut.comp (htr.comp hrot)
  convert h using 1
  · funext W
    simp [splitRot, MeasurableEquiv.piFinSuccAbove_apply, Fin.insertNthEquiv]
    rfl
  · rfl

/-- Parseval in the rotated basis: `‖Wᵀ g‖² = (g · W u)² + Σ_{k ≥ 1} (g · W b_k)²`. -/
private lemma splitRot_sq {N m : ℕ} (b : OrthonormalBasis (Fin (m + 1)) ℝ (EuclideanSpace ℝ (Fin (m + 1))))
    (W : Fin N → Fin (m + 1) → ℝ) (g : Fin N → ℝ) :
    ∑ j, (∑ i, W i j * g i) ^ 2
      = (∑ i, (splitRot b W).1 i * g i) ^ 2 + ∑ l, (∑ i, (splitRot b W).2 l i * g i) ^ 2 := by
  set x : Fin (m + 1) → ℝ := fun j => ∑ i, W i j * g i
  have hp : ∑ j, x j ^ 2 = ∑ k, (b.repr (WithLp.toLp 2 x) k) ^ 2 := by
    rw [← EuclideanSpace.real_norm_sq_eq, b.repr.norm_map, EuclideanSpace.real_norm_sq_eq]
  have hk : ∀ k, b.repr (WithLp.toLp 2 x) k = ∑ i, (∑ j, b k j * W i j) * g i := by
    intro k
    rw [repr_eq_sum]
    simp only [x, Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  show ∑ j, x j ^ 2 = _
  rw [hp, Fin.sum_univ_succ]
  simp only [hk, splitRot]

/-- `chi_band` with `P = I`: given `g`, `Σ_l (Σ_i ξ_li g_i)²` is `‖g‖² χ²_m`. -/
private lemma fresh_band {m N : ℕ} (g : Fin N → ℝ) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw m N {ξ | ∑ l, (∑ i, ξ l i * g i) ^ 2 < ((m : ℝ) - 2 * √(m * u)) * ∑ i, g i ^ 2 ∨
      ((m : ℝ) + 2 * √(m * u) + 2 * u) * ∑ i, g i ^ 2 < ∑ l, (∑ i, ξ l i * g i) ^ 2}
      ≤ ENNReal.ofReal (2 * Real.exp (-u)) := by
  have h := chi_band (d := m) (D := m) (fun i j : Fin m => if i = j then (1 : ℝ) else 0)
    (fun i j => by simp [eq_comm]) (fun i j => by simp) (by simp) hu g
  simpa using h

/-- One token, fixed unit direction `v`, signal `g = G(W v)`: outside probability `3 e^{−u}`,
`(m − 2√(m u)) ‖g‖² ≤ ‖Wᵀ g‖² ≤ (m + 2√(m u) + 2u + N + 2√(N u) + 2u) ‖g‖²` (`n_in = m + 1`). -/
private theorem token_band {N m : ℕ} (v : Fin (m + 1) → ℝ) (hv : ∑ j, v j ^ 2 = 1)
    (G : (Fin N → ℝ) → Fin N → ℝ) (hG : Measurable G) {u : ℝ} (hu : 0 ≤ u) :
    Limits.weightLaw N (m + 1) {W | ¬ (((m : ℝ) - 2 * √(m * u)) * ∑ i, G (fun i => ∑ j, W i j * v j) i ^ 2
        ≤ ∑ j, (∑ i, W i j * G (fun i => ∑ j, W i j * v j) i) ^ 2 ∧
      ∑ j, (∑ i, W i j * G (fun i => ∑ j, W i j * v j) i) ^ 2
        ≤ ((m : ℝ) + 2 * √(m * u) + 2 * u + ((N : ℝ) + 2 * √(N * u) + 2 * u)) *
          ∑ i, G (fun i => ∑ j, W i j * v j) i ^ 2)}
      ≤ ENNReal.ofReal (3 * Real.exp (-u)) := by
  obtain ⟨b, hb⟩ := exists_basis_first v hv
  have : IsProbabilityMeasure (Limits.weightLaw m N) := by unfold Limits.weightLaw; infer_instance
  set S3 : Set ((Fin N → ℝ) × (Fin m → Fin N → ℝ)) := {x | (N : ℝ) + 2 * √(N * u) + 2 * u < ∑ i, x.1 i ^ 2}
  set S12 : Set ((Fin N → ℝ) × (Fin m → Fin N → ℝ)) :=
    {x | ∑ l, (∑ i, x.2 l i * G x.1 i) ^ 2 < ((m : ℝ) - 2 * √(m * u)) * ∑ i, G x.1 i ^ 2 ∨
      ((m : ℝ) + 2 * √(m * u) + 2 * u) * ∑ i, G x.1 i ^ 2 < ∑ l, (∑ i, x.2 l i * G x.1 i) ^ 2}
  have hgi : ∀ i, Measurable fun x : (Fin N → ℝ) × (Fin m → Fin N → ℝ) => G x.1 i :=
    fun i => (measurable_pi_apply i).comp (hG.comp measurable_fst)
  have hS3 : MeasurableSet S3 := measurableSet_lt measurable_const (by fun_prop)
  have hS12 : MeasurableSet S12 := by
    have h1 : Measurable fun x : (Fin N → ℝ) × (Fin m → Fin N → ℝ) => ∑ l, (∑ i, x.2 l i * G x.1 i) ^ 2 := by
      fun_prop
    have h2 : Measurable fun x : (Fin N → ℝ) × (Fin m → Fin N → ℝ) => ∑ i, G x.1 i ^ 2 := by fun_prop
    exact (measurableSet_lt h1 (h2.const_mul _)).union (measurableSet_lt (h2.const_mul _) h1)
  refine (measure_mono (t := splitRot b ⁻¹' (S3 ∪ S12)) fun W hW => ?_).trans ?_
  · by_contra hn
    simp only [Set.mem_preimage, Set.mem_union, not_or, S3, S12, Set.mem_ofPred_eq, not_lt] at hn
    obtain ⟨hz, hlo, hhi⟩ := hn
    have hzv : (fun i => ∑ j, W i j * v j) = (splitRot b W).1 := by
      funext i
      simp only [splitRot, hb]
      exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
    apply hW
    rw [hzv, splitRot_sq]
    set g := G (splitRot b W).1
    set z := (splitRot b W).1
    have hcs : (∑ i, z i * g i) ^ 2 ≤ (∑ i, z i ^ 2) * ∑ i, g i ^ 2 := Finset.sum_mul_sq_le_sq_mul_sq _ _ _
    have hs : 0 ≤ ∑ i, g i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg (g i)
    constructor
    · nlinarith [sq_nonneg (∑ i, z i * g i)]
    · nlinarith [mul_le_mul_of_nonneg_right hz hs]
  rw [(splitRot_mp b).measure_preimage (hS3.union hS12).nullMeasurableSet]
  calc _ ≤ _ := measure_union_le _ _
    _ ≤ ENNReal.ofReal (Real.exp (-u)) + ENNReal.ofReal (2 * Real.exp (-u)) := by
        refine add_le_add ?_ ?_
        · have : S3 = {z : Fin N → ℝ | (N : ℝ) + 2 * √(N * u) + 2 * u < ∑ i, z i ^ 2} ×ˢ Set.univ := by
            ext x
            simp [S3]
          rw [this, Measure.prod_prod, measure_univ, mul_one]
          exact chi_sq_upper N hu
        · rw [Measure.prod_apply hS12]
          calc _ ≤ ∫⁻ _, ENNReal.ofReal (2 * Real.exp (-u)) ∂(Measure.pi fun _ : Fin N => gaussianReal 0 1) :=
                lintegral_mono fun z => fresh_band (G z) hu
            _ = _ := by simp
    _ = ENNReal.ofReal (3 * Real.exp (-u)) := by
        rw [← ENNReal.ofReal_add (Real.exp_pos _).le (by positivity)]
        ring_nf

/-- **Per-token step-0 backward band.** Q tokens, inputs `h_q(θ)` and signals `g_q = F_q(W h_q(θ), θ)` with θ
independent of W: outside probability `3 Q e^{−u}`, every token has
`(1 − ε) n_in ‖g‖² ≤ ‖Wᵀ g‖² ≤ (1 + ε + (1 + ε) ρ) n_in ‖g‖²` (ρ = n_out / n_in) once ε covers the
Laurent–Massart deviations of `χ²_{n_in − 1}` and `χ²_{n_out}` at `u`. -/
theorem per_token_band {n_out n_in Q : ℕ} {Θ : Type*} [MeasurableSpace Θ] (ν : Measure Θ) [IsProbabilityMeasure ν]
    (h : Fin Q → Θ → Fin n_in → ℝ) (hh : ∀ q, Measurable (h q))
    (F : Fin Q → (Fin n_out → ℝ) → Θ → Fin n_out → ℝ) (hF : ∀ q, Measurable (Function.uncurry (F q)))
    {u ε : ℝ} (hu : 0 ≤ u)
    (hlo : (1 - ε) * n_in ≤ ((n_in : ℝ) - 1) - 2 * √(((n_in : ℝ) - 1) * u))
    (hhi : ((n_in : ℝ) - 1) + 2 * √(((n_in : ℝ) - 1) * u) + 2 * u ≤ (1 + ε) * n_in)
    (hout : (n_out : ℝ) + 2 * √(n_out * u) + 2 * u ≤ (1 + ε) * n_out) :
    ((Limits.weightLaw n_out n_in).prod ν) {p | ∃ q, ¬ ((1 - ε) * n_in *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2
        ≤ ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2 ∧
      ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2
        ≤ (1 + ε + (1 + ε) * (n_out / n_in)) * n_in *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2)}
      ≤ ENNReal.ofReal (3 * Q * Real.exp (-u)) := by
  obtain _ | m := n_in
  · simp only [Nat.cast_zero, mul_zero, zero_sub, neg_mul, one_mul] at hlo
    nlinarith [Real.sqrt_nonneg (-u)]
  have hcast : ((m + 1 : ℕ) : ℝ) - 1 = m := by push_cast; ring
  rw [hcast] at hlo hhi
  have : IsProbabilityMeasure (Limits.weightLaw n_out (m + 1)) := by unfold Limits.weightLaw; infer_instance
  rw [Set.ofPred_exists]
  refine (measure_iUnion_fintype_le _ _).trans ?_
  calc ∑ q, _ ≤ ∑ _ : Fin Q, ENNReal.ofReal (3 * Real.exp (-u)) := Finset.sum_le_sum fun q _ => ?_
    _ = ENNReal.ofReal (3 * Q * Real.exp (-u)) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← ENNReal.ofReal_natCast,
          ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
        ring_nf
  have hg : Measurable fun p : (Fin n_out → Fin (m + 1) → ℝ) × Θ =>
      F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 := by
    have hin : Measurable fun p : (Fin n_out → Fin (m + 1) → ℝ) × Θ => fun i => ∑ j, p.1 i j * h q p.2 j :=
      measurable_pi_iff.2 fun i => Finset.measurable_sum _ fun j _ =>
        ((measurable_pi_apply j).comp ((measurable_pi_apply i).comp measurable_fst)).mul
          ((measurable_pi_apply j).comp ((hh q).comp measurable_snd))
    exact (hF q).comp (hin.prodMk measurable_snd)
  have hgi : ∀ i, Measurable fun p : (Fin n_out → Fin (m + 1) → ℝ) × Θ =>
      F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i := fun i => (measurable_pi_apply i).comp hg
  have hS : MeasurableSet {p : (Fin n_out → Fin (m + 1) → ℝ) × Θ | ¬ ((1 - ε) * ((m + 1 : ℕ) : ℝ) *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2
        ≤ ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2 ∧
      ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2
        ≤ (1 + ε + (1 + ε) * (n_out / ((m + 1 : ℕ) : ℝ))) * ((m + 1 : ℕ) : ℝ) *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2)} := by
    have hs : Measurable fun p : (Fin n_out → Fin (m + 1) → ℝ) × Θ =>
        ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2 := by fun_prop
    have ht : Measurable fun p : (Fin n_out → Fin (m + 1) → ℝ) × Θ =>
        ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2 := by fun_prop
    exact ((measurableSet_le (hs.const_mul _) ht).inter (measurableSet_le ht (hs.const_mul _))).compl
  rw [Measure.prod_apply_symm hS]
  calc _ ≤ ∫⁻ _, ENNReal.ofReal (3 * Real.exp (-u)) ∂ν := lintegral_mono fun θ => ?_
    _ = _ := by simp
  set x := h q θ
  set r := √(∑ j, x j ^ 2)
  have hx0 : 0 ≤ ∑ j, x j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  obtain ⟨v, hv, hxv⟩ : ∃ v : Fin (m + 1) → ℝ, ∑ j, v j ^ 2 = 1 ∧ ∀ j, x j = r * v j := by
    by_cases hr : r = 0
    · refine ⟨fun j => if j = 0 then 1 else 0, by simp, fun j => ?_⟩
      rw [hr, zero_mul]
      have h0 : ∑ j, x j ^ 2 = 0 := (Real.sqrt_eq_zero hx0).1 hr
      exact pow_eq_zero_iff two_ne_zero |>.1
        ((Finset.sum_eq_zero_iff_of_nonneg fun j _ => sq_nonneg (x j)).1 h0 j (Finset.mem_univ j))
    · have hrp : 0 < r := lt_of_le_of_ne (Real.sqrt_nonneg _) (Ne.symm hr)
      refine ⟨fun j => x j / r, ?_, fun j => by field_simp⟩
      simp only [div_pow, Real.sq_sqrt hx0, r, ← Finset.sum_div]
      exact div_self (fun h0 => hr (by simp [r, h0]))
  have hG : Measurable fun z : Fin n_out → ℝ => F q (r • z) θ :=
    (hF q).comp ((measurable_id.const_smul r).prodMk measurable_const)
  refine (measure_mono fun W hW => ?_).trans (token_band v hv _ hG hu)
  have hz : (fun i => ∑ j, W i j * x j) = r • fun i => ∑ j, W i j * v j := by
    funext i
    simp only [Pi.smul_apply, smul_eq_mul, Finset.mul_sum, hxv]
    exact Finset.sum_congr rfl fun j _ => by ring
  simp only [Set.mem_preimage, Set.mem_ofPred_eq] at hW ⊢
  intro hb
  apply hW
  rw [show h q θ = x from rfl, hz]
  set g := F q (r • fun i => ∑ j, W i j * v j) θ
  have hs : 0 ≤ ∑ i, g i ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg (g i)
  have hup : (1 + ε + (1 + ε) * (n_out / ((m + 1 : ℕ) : ℝ))) * ((m + 1 : ℕ) : ℝ)
      = (1 + ε) * ((m + 1 : ℕ) : ℝ) + (1 + ε) * n_out := by field_simp
  rw [hup]
  constructor
  · exact (mul_le_mul_of_nonneg_right hlo hs).trans hb.1
  · exact hb.2.trans (mul_le_mul_of_nonneg_right (by linarith) hs)

/-- The release reading's tail: `3 · 2¹⁸ · e^{−27.4} ≤ 10⁻⁶`. -/
private lemma release_tail : 3 * ((2 ^ 18 : ℕ) : ℝ) * Real.exp (-(137 / 5)) ≤ 1 / 1000000 := by
  have he : (2.7182818283 : ℝ) ^ 27 * (1 + 2 / 5 + (2 / 5) ^ 2 / 2) ≤ Real.exp (137 / 5) := by
    have h27 : Real.exp 1 ^ 27 * Real.exp (2 / 5) = Real.exp (137 / 5) := by
      rw [← Real.exp_nat_mul, ← Real.exp_add]
      norm_num
    rw [← h27]
    exact mul_le_mul (pow_le_pow_left₀ (by norm_num) Real.exp_one_gt_d9.le 27)
      (Real.quadratic_le_exp_of_nonneg (by norm_num)) (by norm_num) (by positivity)
  rw [Real.exp_neg, ← div_eq_mul_inv, div_le_div_iff₀ (Real.exp_pos _) (by norm_num)]
  push_cast
  nlinarith

/-- The release reading's deviations: at `n_in = 4096`, `u = 27.4`, `ε = 0.177`, every `n_out ≥ 4096` meets
`per_token_band`'s three hypotheses. -/
private lemma release_hyps {n_out : ℕ} (hn : 4096 ≤ n_out) :
    (1 - 177 / 1000) * ((4096 : ℕ) : ℝ) ≤ (((4096 : ℕ) : ℝ) - 1) - 2 * √((((4096 : ℕ) : ℝ) - 1) * (137 / 5)) ∧
    (((4096 : ℕ) : ℝ) - 1) + 2 * √((((4096 : ℕ) : ℝ) - 1) * (137 / 5)) + 2 * (137 / 5)
      ≤ (1 + 177 / 1000) * ((4096 : ℕ) : ℝ) ∧
    (n_out : ℝ) + 2 * √(n_out * (137 / 5)) + 2 * (137 / 5) ≤ (1 + 177 / 1000) * n_out := by
  have hin : √((((4096 : ℕ) : ℝ) - 1) * (137 / 5)) ≤ 33497 / 100 :=
    Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have hu : √(137 / 5 : ℝ) ≤ 523451 / 100000 := Real.sqrt_le_iff.2 ⟨by norm_num, by norm_num⟩
  have hx : (64 : ℝ) ≤ √(n_out : ℝ) := by
    rw [show (64 : ℝ) = √4096 by rw [show (4096 : ℝ) = 64 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]]
    exact Real.sqrt_le_sqrt (by exact_mod_cast hn)
  have hx2 : √(n_out : ℝ) ^ 2 = n_out := Real.sq_sqrt (Nat.cast_nonneg _)
  refine ⟨by norm_num at hin ⊢; linarith, by norm_num at hin ⊢; linarith, ?_⟩
  rw [Real.sqrt_mul (Nat.cast_nonneg _)]
  have hs := Real.sqrt_nonneg (137 / 5 : ℝ)
  nlinarith [mul_nonneg (sub_nonneg.2 hx) (by positivity : (0 : ℝ) ≤ 177 / 1000 * √(n_out : ℝ) + 85898 / 100000),
    mul_le_mul_of_nonneg_left hu (by positivity : (0 : ℝ) ≤ √(n_out : ℝ))]

/-- **Release reading.** At `n_in = 4096`, `Q = 2¹⁸` tokens and any `n_out ≥ 4096` (ρ ≥ 1; e.g. ρ = 1, ρ ≈ 8/3),
outside probability `10⁻⁶` every token has `0.823 ≤ R_q ≤ 1.177 (1 + ρ)`. -/
theorem per_token_release {n_out : ℕ} (hn : 4096 ≤ n_out) {Θ : Type*} [MeasurableSpace Θ] (ν : Measure Θ)
    [IsProbabilityMeasure ν] (h : Fin (2 ^ 18) → Θ → Fin 4096 → ℝ) (hh : ∀ q, Measurable (h q))
    (F : Fin (2 ^ 18) → (Fin n_out → ℝ) → Θ → Fin n_out → ℝ) (hF : ∀ q, Measurable (Function.uncurry (F q))) :
    ((Limits.weightLaw n_out 4096).prod ν) {p | ∃ q, ¬ ((1 - 177 / 1000) * ((4096 : ℕ) : ℝ) *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2
        ≤ ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2 ∧
      ∑ j, (∑ i, p.1 i j * F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i) ^ 2
        ≤ (1 + 177 / 1000 + (1 + 177 / 1000) * (n_out / ((4096 : ℕ) : ℝ))) * ((4096 : ℕ) : ℝ) *
          ∑ i, F q (fun i => ∑ j, p.1 i j * h q p.2 j) p.2 i ^ 2)}
      ≤ ENNReal.ofReal (1 / 1000000) := by
  obtain ⟨hlo, hhi, hout⟩ := release_hyps hn
  exact (per_token_band ν h hh F hF (by norm_num) hlo hhi hout).trans (ENNReal.ofReal_le_ofReal release_tail)

/-- The witness's token inputs: `h_q(θ) = (1 + q / 4096 + θ²) e_{q mod 4096}`, spanning ℝ⁴⁰⁹⁶ and random. -/
def witH (q : Fin (2 ^ 18)) (θ : ℝ) : Fin 4096 → ℝ :=
  fun j => if (j : ℕ) = q % 4096 then 1 + (q : ℝ) / 4096 + θ ^ 2 else 0

/-- The witness's backward signals: `g_q = (z_i³ + q θ)_i`, nonlinear in `z = W h_q` and in θ ~ N(0, 1). -/
def witF (q : Fin (2 ^ 18)) (z : Fin 10923 → ℝ) (θ : ℝ) : Fin 10923 → ℝ := fun i => z i ^ 3 + (q : ℝ) * θ

/-- Nondegeneracy: `per_token_band`'s hypotheses hold jointly at `n_out = 10923`, `n_in = 4096` (ρ ≈ 8/3),
`Q = 2¹⁸` tokens whose inputs span ℝ⁴⁰⁹⁶ and depend on the θ the signals also read, signals nonconstant in `W h_q`
and in θ, failure probability `3 Q e^{−u} < 1`; the conclusion then bounds the failure event by `10⁻⁶`. -/
theorem per_token_witness :
    (∀ q, Measurable (witH q)) ∧
    (∀ j : Fin 4096, ∃ q, ∀ θ, witH q θ j ≠ 0 ∧ ∀ k, k ≠ j → witH q θ k = 0) ∧ witH 0 0 ≠ witH 0 1 ∧
    (∀ q, Measurable (Function.uncurry (witF q))) ∧ witF 0 0 0 ≠ witF 0 1 0 ∧ witF 1 0 0 ≠ witF 1 0 1 ∧
    (1 - 177 / 1000) * ((4096 : ℕ) : ℝ) ≤ (((4096 : ℕ) : ℝ) - 1) - 2 * √((((4096 : ℕ) : ℝ) - 1) * (137 / 5)) ∧
    (((4096 : ℕ) : ℝ) - 1) + 2 * √((((4096 : ℕ) : ℝ) - 1) * (137 / 5)) + 2 * (137 / 5)
      ≤ (1 + 177 / 1000) * ((4096 : ℕ) : ℝ) ∧
    ((10923 : ℕ) : ℝ) + 2 * √((10923 : ℕ) * (137 / 5)) + 2 * (137 / 5) ≤ (1 + 177 / 1000) * (10923 : ℕ) ∧
    3 * ((2 ^ 18 : ℕ) : ℝ) * Real.exp (-(137 / 5)) < 1 ∧
    ((Limits.weightLaw 10923 4096).prod (gaussianReal 0 1)) {p | ∃ q, ¬ ((1 - 177 / 1000) * ((4096 : ℕ) : ℝ) *
          ∑ i, witF q (fun i => ∑ j, p.1 i j * witH q p.2 j) p.2 i ^ 2
        ≤ ∑ j, (∑ i, p.1 i j * witF q (fun i => ∑ j, p.1 i j * witH q p.2 j) p.2 i) ^ 2 ∧
      ∑ j, (∑ i, p.1 i j * witF q (fun i => ∑ j, p.1 i j * witH q p.2 j) p.2 i) ^ 2
        ≤ (1 + 177 / 1000 + (1 + 177 / 1000) * (((10923 : ℕ) : ℝ) / ((4096 : ℕ) : ℝ))) * ((4096 : ℕ) : ℝ) *
          ∑ i, witF q (fun i => ∑ j, p.1 i j * witH q p.2 j) p.2 i ^ 2)}
      ≤ ENNReal.ofReal (1 / 1000000) := by
  have hH : ∀ q, Measurable (witH q) := fun q => measurable_pi_iff.2 fun j => by
    by_cases hj : (j : ℕ) = q % 4096
    · simp only [witH, hj, ite_true]
      fun_prop
    · simp only [witH, hj, ite_false]
      exact measurable_const
  have hF : ∀ q, Measurable (Function.uncurry (witF q)) := fun q => by
    unfold witF Function.uncurry
    fun_prop
  obtain ⟨hlo, hhi, hout⟩ := release_hyps (n_out := 10923) (by norm_num)
  refine ⟨hH, fun j => ⟨⟨j, j.2.trans (by norm_num)⟩, fun θ => ⟨?_, fun k hk => ?_⟩⟩, fun he => ?_, hF,
    fun he => ?_, fun he => ?_, hlo, hhi, hout, release_tail.trans_lt (by norm_num),
    per_token_release (by norm_num) _ witH hH witF hF⟩
  · simp only [witH, Nat.mod_eq_of_lt j.2, ite_true]
    positivity
  · simp only [witH, Nat.mod_eq_of_lt j.2]
    exact ite_eq_right_iff.2 fun h => absurd (Fin.ext h) hk
  · have := congrFun he 0
    norm_num [witH] at this
  · have := congrFun he 0
    norm_num [witF] at this
  · have := congrFun he 0
    norm_num [witF] at this

end TensorEngine.TransposeBounds
