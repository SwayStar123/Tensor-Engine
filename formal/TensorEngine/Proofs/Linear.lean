/- Proofs of the generated claim statements of area Linear (`TensorEngine/Generated/Linear.lean`, generated
   from `tensor_engine/claims/linear.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Linear.lean` checks they use no
   `sorry`. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttnCalc2.Grown
import TensorEngine.Proofs.Common
import TensorEngine.Proofs.LinearRows

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops

/-- Vector independence gives the pairwise product independence `second_moment_random_weights` uses: if the
    vector (W_j)_j is independent of the vector (x_j)_j, then W_j W_j' is independent of x_j x_j'. -/
theorem indepFun_pair_products {Ω : Type*} [MeasureSpace Ω] {n : ℕ} (W x : Fin n → Ω → ℝ)
    (h : IndepFun (fun ω j => W j ω) (fun ω j => x j ω)) (j j' : Fin n) :
    IndepFun (fun ω => W j ω * W j' ω) (fun ω => x j ω * x j' ω) :=
  h.comp (φ := fun y : Fin n → ℝ => y j * y j') (ψ := fun y : Fin n → ℝ => y j * y j') (by fun_prop)
    (by fun_prop)

theorem linear_init_forward_scaling_holds : linear_init_forward_scaling := by
  intro N f σ ξ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

/-- The same second moment under the weaker pairwise hypothesis (each product W_ij W_ij' independent of
    x_j x_j'), which is all the proof uses; `linear_init_forward` states the vector form. -/
theorem linear_init_forward_pairwise {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → Ω → ℝ) (i : Fin m)
    (hW : ∀ j, MemLp (W i j) 2) (hx : ∀ j, MemLp (x j) 2)
    (horth : ∀ j j', j ≠ j' → ∫ ω, W i j ω * W i j' ω = 0) (hvar : ∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2)
    (hind : ∀ j j', IndepFun (fun ω => W i j ω * W i j' ω) (fun ω => x j ω * x j' ω)) :
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) (fun j => x j ω) i) ^ 2
      = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2) := by
  simp only [linear_apply]
  have h := second_moment_random_weights s (W i) x hW hx horth hvar hind
  calc ∫ ω, ((∑ j, W i j ω * x j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ j, W i j ω * x j ω) ^ 2 := by
        congr 1; ext ω; ring
    _ = k ^ 2 * (s ^ 2 * ∑ j, ∫ ω, (x j ω) ^ 2) := by rw [integral_const_mul, h]

theorem linear_init_forward_identity_holds : linear_init_forward_identity := by
  intro Ω _ _ m n k s W x i hW hx horth hvar hind
  exact linear_init_forward_pairwise m n k s W x i hW hx horth hvar (indepFun_pair_products (W i) x hind)

/-- The round-1 statement (fixed input, independent mean-zero entries) as a corollary. -/
theorem linear_init_forward_independent {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)]
    (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (x : Fin n → ℝ) (i : Fin m)
    (hL2 : ∀ j, MemLp (W i j) 2) (hind : iIndepFun (W i)) (hmean : ∀ j, ∫ ω, W i j ω = 0)
    (hvar : ∀ j, ∫ ω, (W i j ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.linear k (fun i' j => W i' j ω) x i) ^ 2 = k ^ 2 * (s ^ 2 * ∑ j, x j ^ 2) := by
  have h := linear_init_forward_identity_holds m n k s W (fun j _ => x j) i hL2 (fun j => memLp_const (x j))
    (uncorrelated_of_iIndepFun (W i) hL2 hind hmean) hvar (indepFun_const_right _ x)
  simpa using h

/-! ### Init coherence: the input carries the weights' own row -/

theorem linear_init_coherent_scaling_holds : linear_init_coherent_scaling := by
  intro N f σ ξ κ hN
  rw [rpow_sq_eq hN]
  simp only [← Real.rpow_add hN]
  congr 1; ring

/-- A weight in L⁴ has its square in L². -/
theorem memLp_two_sq_of_memLp_four {Ω : Type*} [MeasureSpace Ω] {w : Ω → ℝ} (hw : MemLp w 4) :
    MemLp (fun ω => w ω ^ 2) 2 := by
  have hm : AEStronglyMeasurable (fun ω => w ω ^ 2) := hw.aestronglyMeasurable.pow 2
  rw [memLp_two_iff_integrable_sq hm]
  have h4 : MemLp w ((4 : ℕ) : ENNReal) := by simpa using hw
  have hi := h4.integrable_norm_pow (by norm_num)
  refine hi.congr (Filter.Eventually.of_forall fun ω => ?_)
  simp only [Real.norm_eq_abs]
  rw [show (4 : ℕ) = 2 * 2 from rfl, pow_mul, sq_abs, ← pow_mul]

theorem linear_init_coherent_identity_holds : linear_init_coherent_identity := by
  intro Ω _ _ m n k c s m4 W z i hW4 hz horth hvar h4 hm4 hzm hind
  have hW2 : ∀ j, MemLp (W i j) 2 := fun j => (hW4 j).mono_exponent (by norm_num)
  have hsq : ∀ j, MemLp (fun ω => W i j ω ^ 2) 2 := fun j => memLp_two_sq_of_memLp_four (hW4 j)
  have hind1 : ∀ j, IndepFun (fun ω => W i j ω) (fun ω => z j ω) := fun j =>
    hind.comp (φ := fun y : Fin n → ℝ => y j) (ψ := fun y : Fin n → ℝ => y j) (by fun_prop) (by fun_prop)
  have hind3 : ∀ j j', IndepFun (fun ω => W i j ω ^ 2 * W i j' ω) (fun ω => z j' ω) := fun j j' =>
    hind.comp (φ := fun y : Fin n → ℝ => y j ^ 2 * y j') (ψ := fun y : Fin n → ℝ => y j') (by fun_prop)
      (by fun_prop)
  have hpair := indepFun_pair_products (W i) z hind
  -- E[W_j z_j'] = 0 and E[W_j² W_j' z_j'] = 0: the remainder has mean zero and is independent of the row
  have hWz : ∀ j, ∫ ω, W i j ω * z j ω = 0 := fun j => by
    rw [(hind1 j).integral_fun_mul_eq_mul_integral (hW2 j).aestronglyMeasurable (hz j).aestronglyMeasurable,
      hzm j, mul_zero]
  have hcross_int : ∀ j j', Integrable (fun ω => W i j ω ^ 2 * W i j' ω) := fun j j' =>
    (hsq j).integrable_mul (hW2 j')
  have hcross : ∀ j j', ∫ ω, (W i j ω ^ 2 * W i j' ω) * z j' ω = 0 := fun j j' => by
    rw [(hind3 j j').integral_fun_mul_eq_mul_integral (hcross_int j j').aestronglyMeasurable
      (hz j').aestronglyMeasurable, hzm j', mul_zero]
  -- the terms Y_j = c W_j² + W_j z_j of the sum
  set Y : Fin n → Ω → ℝ := fun j ω => c * W i j ω ^ 2 + W i j ω * z j ω with hY
  have hrow : ∀ ω, (∑ j, W i j ω * (c * W i j ω + z j ω)) = ∑ j, Y j ω := fun ω =>
    Finset.sum_congr rfl fun j _ => by simp only [hY]; ring
  have hA : ∀ j, Integrable (fun ω => c * W i j ω ^ 2) := fun j => (hW2 j).integrable_sq.const_mul c
  have hB : ∀ j, Integrable (fun ω => W i j ω * z j ω) := fun j => (hW2 j).integrable_mul (hz j)
  have hYint : ∀ j, Integrable (Y j) := fun j => (hA j).add (hB j)
  refine ⟨?_, ?_⟩
  · simp only [linear_apply, hrow]
    rw [integral_mul_const, integral_finsetSum _ fun j _ => hYint j]
    have hYmean : ∀ j, ∫ ω, Y j ω = c * s ^ 2 := fun j => by
      simp only [hY]
      rw [integral_add (hA j) (hB j), integral_const_mul, hvar j, hWz j, add_zero]
    simp only [hYmean, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  · -- E[Y_j Y_j'] = c² E[W_j² W_j'²] + c E[W_j² W_j' z_j'] + c E[W_j'² W_j z_j] + E[W_j W_j'] E[z_j z_j']
    have hprod_int : ∀ j j', Integrable (fun ω => (W i j ω * W i j' ω) * (z j ω * z j' ω)) := fun j j' =>
      (hpair j j').integrable_mul ((hW2 j).integrable_mul (hW2 j')) ((hz j).integrable_mul (hz j'))
    have hc_int : ∀ j j', Integrable (fun ω => (W i j ω ^ 2 * W i j' ω) * z j' ω) := fun j j' =>
      (hind3 j j').integrable_mul (hcross_int j j') ((hz j').integrable one_le_two)
    have hsq_int : ∀ j j', Integrable (fun ω => W i j ω ^ 2 * W i j' ω ^ 2) := fun j j' =>
      (hsq j).integrable_mul (hsq j')
    have hpair_val : ∀ j j', ∫ ω, Y j ω * Y j' ω
        = c ^ 2 * (∫ ω, W i j ω ^ 2 * W i j' ω ^ 2)
          + (∫ ω, W i j ω * W i j' ω) * ∫ ω, z j ω * z j' ω := by
      intro j j'
      have e : ∀ ω, Y j ω * Y j' ω
          = c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2) + c * ((W i j ω ^ 2 * W i j' ω) * z j' ω)
            + c * ((W i j' ω ^ 2 * W i j ω) * z j ω) + (W i j ω * W i j' ω) * (z j ω * z j' ω) := fun ω => by
        simp only [hY]; ring
      simp_rw [e]
      have i1 : Integrable (fun ω => c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2)) := (hsq_int j j').const_mul _
      have i2 : Integrable (fun ω => c * ((W i j ω ^ 2 * W i j' ω) * z j' ω)) := (hc_int j j').const_mul _
      have i3 : Integrable (fun ω => c * ((W i j' ω ^ 2 * W i j ω) * z j ω)) := (hc_int j' j).const_mul _
      have i12 : Integrable (fun ω => c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2)
          + c * ((W i j ω ^ 2 * W i j' ω) * z j' ω)) := i1.add i2
      have i123 : Integrable (fun ω => c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2)
          + c * ((W i j ω ^ 2 * W i j' ω) * z j' ω) + c * ((W i j' ω ^ 2 * W i j ω) * z j ω)) := i12.add i3
      rw [integral_add i123 (hprod_int j j'), integral_add i12 i3, integral_add i1 i2,
        integral_const_mul, integral_const_mul, integral_const_mul, hcross j j', hcross j' j,
        ← (hpair j j').integral_fun_mul_eq_mul_integral ((hW2 j).integrable_mul (hW2 j')).aestronglyMeasurable
          ((hz j).integrable_mul (hz j')).aestronglyMeasurable]
      ring
    have hdiag : ∀ j, ∫ ω, Y j ω * Y j ω = c ^ 2 * m4 + s ^ 2 * ∫ ω, (z j ω) ^ 2 := fun j => by
      rw [hpair_val j j]
      have e1 : ∫ ω, W i j ω ^ 2 * W i j ω ^ 2 = m4 := by
        rw [← hm4 j]; congr 1; ext ω; ring
      have e2 : ∫ ω, W i j ω * W i j ω = s ^ 2 := by rw [← hvar j]; congr 1; ext ω; ring
      have e3 : ∫ ω, z j ω * z j ω = ∫ ω, (z j ω) ^ 2 := by congr 1; ext ω; ring
      rw [e1, e2, e3]
    have hoff : ∀ j j', j ≠ j' → ∫ ω, Y j ω * Y j' ω = c ^ 2 * s ^ 4 := fun j j' h => by
      rw [hpair_val j j', h4 j j' h, horth j j' h, zero_mul, add_zero]
    have hYY : ∀ j j', Integrable (fun ω => Y j ω * Y j' ω) := fun j j' => by
      have e : (fun ω => Y j ω * Y j' ω)
          = fun ω => c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2) + c * ((W i j ω ^ 2 * W i j' ω) * z j' ω)
            + c * ((W i j' ω ^ 2 * W i j ω) * z j ω) + (W i j ω * W i j' ω) * (z j ω * z j' ω) := by
        ext ω; simp only [hY]; ring
      rw [e]
      have i1 : Integrable (fun ω => c ^ 2 * (W i j ω ^ 2 * W i j' ω ^ 2)) := (hsq_int j j').const_mul _
      have i2 : Integrable (fun ω => c * ((W i j ω ^ 2 * W i j' ω) * z j' ω)) := (hc_int j j').const_mul _
      have i3 : Integrable (fun ω => c * ((W i j' ω ^ 2 * W i j ω) * z j ω)) := (hc_int j' j).const_mul _
      exact ((i1.add i2).add i3).add (hprod_int j j')
    have hsum : ∫ ω, (∑ j, Y j ω) ^ 2
        = c ^ 2 * ((n : ℝ) * m4 + (n : ℝ) * ((n : ℝ) - 1) * s ^ 4) + s ^ 2 * ∑ j, ∫ ω, (z j ω) ^ 2 := by
      rw [integral_sq_sum Y hYY]
      have hsplit : ∀ j j', ∫ ω, Y j ω * Y j' ω
          = (if j = j' then 0 else c ^ 2 * s ^ 4) + (if j = j' then ∫ ω, Y j ω * Y j ω else 0) := by
        intro j j'
        split_ifs with h
        · subst h; ring
        · rw [hoff j j' h]; ring
      rw [Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun j' _ => hsplit j j']
      simp only [Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
      rw [sum_offdiag (fun _ _ => c ^ 2 * s ^ 4)]
      simp only [hdiag, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← Finset.mul_sum]
      ring
    simp only [linear_apply, hrow]
    calc ∫ ω, ((∑ j, Y j ω) * k) ^ 2 = ∫ ω, k ^ 2 * (∑ j, Y j ω) ^ 2 := by
          congr 1; ext ω; ring
      _ = _ := by rw [integral_const_mul, hsum]

/-! ### Zero init: the grown weight acts like an update -/

theorem linear_zero_init_grown_scaling_holds : linear_zero_init_grown_scaling := by
  intro N f α ξ κ hN
  rw [rpow_sq_eq hN]
  simp only [← Real.rpow_add hN]
  congr 1; ring

theorem linear_zero_init_grown_identity_holds : linear_zero_init_grown_identity := by
  refine ⟨fun m n T k x i => ?_, ?_⟩
  swap
  · -- random history over the steps (round 3, `Proofs/AttnCalc2/Grown.lean`)
    intro Ω _ _ T c μ σ ξ hL2 horth hmean hvar
    exact AttnCalc2.combo_mean_plus_noise c μ σ ξ hL2 horth hmean hvar
  refine ⟨fun dW => ?_, fun a xs => ?_, fun a c => ?_, fun u v => ?_,
    fun u v => AttnCalc2.grown_same_direction k u v x i, fun a b i' j => AttnCalc2.sign_rank_one (a i') (b j),
    AttnCalc2.sign_inner_self x⟩
  rotate_left 3
  · -- rank-one steps: exact norm, triangle bound, incoherent and aligned histories (round 3)
    have hA : ∀ i', Ops.linear k (fun i'' j => ∑ s, u s i'' * v s j) x i'
        = ∑ s, (k * ∑ j, v s j * x j) * u s i' := fun i' => AttnCalc2.grown_apply k u v x i'
    simp only [hA]
    exact ⟨AttnCalc2.sq_norm_combo _ u, AttnCalc2.combo_le _ u, AttnCalc2.combo_incoherent _ u,
      fun u0 h => AttnCalc2.combo_aligned _ u u0 h⟩
  · simp only [linear_apply]
    rw [← Finset.sum_mul, Finset.sum_comm]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by rw [Finset.sum_mul]
  · simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun j _ => by ring
  · simp only [linear_apply, Finset.sum_mul, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun s _ => by ring

/-! ### Backward of the linear map -/

/-- The exact adjoint identity: `linearT` is the transpose of `linear`. -/
theorem linear_adjoint {m n : ℕ} (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) (x : Fin n → ℝ) :
    ∑ i, g i * Ops.linear k W x i = ∑ j, Ops.linearT k W g j * x j := by
  simp only [linear_apply, linearT_apply]
  calc ∑ i, g i * ((∑ j, W i j * x j) * k)
      = ∑ i, ∑ j, g i * W i j * x j * k := by
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.sum_mul, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
    _ = ∑ j, ∑ i, g i * W i j * x j * k := Finset.sum_comm
    _ = ∑ j, (∑ i, g i * W i j) * k * x j := by
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.sum_mul, Finset.sum_mul]
        exact Finset.sum_congr rfl fun i _ => by ring

theorem linear_backward_adjoint_identity_holds : linear_backward_adjoint_identity := by
  intro m n k W g x v
  refine ⟨linear_adjoint k W g x, ?_⟩
  -- t ↦ <g, linear (x + t v)> is affine in t, with slope <g, linear v> = <linearT g, v>
  have hrow : ∀ (i : Fin m) (t : ℝ), ∑ j, W i j * (x j + t * v j)
      = ∑ j, W i j * x j + t * ∑ j, W i j * v j := by
    intro i t
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hlin : ∀ t : ℝ, ∑ i, g i * Ops.linear k W (fun j => x j + t * v j) i
      = ∑ i, g i * Ops.linear k W x i + t * ∑ i, g i * Ops.linear k W v i := by
    intro t
    simp only [linear_apply, hrow]
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  simp_rw [hlin]
  rw [← linear_adjoint k W g v]
  simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (∑ i, g i * Ops.linear k W v i)).const_add
    (∑ i, g i * Ops.linear k W x i)

theorem linear_backward_random_scaling_holds : linear_backward_random_scaling := by
  intro N f σ γ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem linear_backward_random_identity_holds : linear_backward_random_identity := by
  intro Ω _ _ m n k s W g j hW hg horth hvar hind
  simp only [linearT_apply]
  have h := second_moment_random_weights s (fun i => W i j) g hW hg horth hvar
    (indepFun_pair_products (fun i => W i j) g hind)
  calc ∫ ω, ((∑ i, g i ω * W i j ω) * k) ^ 2
      = ∫ ω, k ^ 2 * (∑ i, W i j ω * g i ω) ^ 2 := by
        congr 1; ext ω
        rw [show (∑ i, g i ω * W i j ω) = ∑ i, W i j ω * g i ω from
          Finset.sum_congr rfl fun i _ => mul_comm _ _]
        ring
    _ = k ^ 2 * (s ^ 2 * ∑ i, ∫ ω, (g i ω) ^ 2) := by rw [integral_const_mul, h]

/-- The round-1 statement (fixed incoming gradient, independent mean-zero entries) as a corollary. -/
theorem linear_backward_random_independent {Ω : Type*} [MeasureSpace Ω]
    [IsProbabilityMeasure (volume : Measure Ω)]
    (m n : ℕ) (k s : ℝ) (W : Fin m → Fin n → Ω → ℝ) (g : Fin m → ℝ) (j : Fin n)
    (hL2 : ∀ i, MemLp (W i j) 2) (hind : iIndepFun (fun i => W i j)) (hmean : ∀ i, ∫ ω, W i j ω = 0)
    (hvar : ∀ i, ∫ ω, (W i j ω) ^ 2 = s ^ 2) :
    ∫ ω, (Ops.linearT k (fun i' j' => W i' j' ω) g j) ^ 2 = k ^ 2 * (s ^ 2 * ∑ i, g i ^ 2) := by
  have h := linear_backward_random_identity_holds m n k s W (fun i _ => g i) j hL2 (fun i => memLp_const (g i))
    (uncorrelated_of_iIndepFun (fun i => W i j) hL2 hind hmean) hvar
    (indepFun_const_right _ g)
  simpa using h

theorem linear_backward_aligned_scaling_holds : linear_backward_aligned_scaling := by
  intro N f γ υ κ hN
  rw [rpow_sq_eq hN]
  simp only [← Real.rpow_add hN]
  congr 1; ring

/-- Frobenius: ||linearT k W g||^2 <= k^2 ||W||_F^2 ||g||^2 for every W (Cauchy-Schwarz per column). -/
theorem linearT_sq_sum_le (m n : ℕ) (k : ℝ) (W : Fin m → Fin n → ℝ) (g : Fin m → ℝ) :
    ∑ j, Ops.linearT k W g j ^ 2 ≤ k ^ 2 * ((∑ i, ∑ j, W i j ^ 2) * ∑ i, g i ^ 2) := by
  calc ∑ j, Ops.linearT k W g j ^ 2 ≤ ∑ j, k ^ 2 * ((∑ i, W i j ^ 2) * ∑ i, g i ^ 2) := by
        refine Finset.sum_le_sum fun j _ => ?_
        rw [linearT_apply, mul_pow, mul_comm ((∑ i, g i * W i j) ^ 2), mul_comm (∑ i, W i j ^ 2)]
        exact mul_le_mul_of_nonneg_left (Finset.sum_mul_sq_le_sq_mul_sq _ _ _) (sq_nonneg k)
    _ = k ^ 2 * ((∑ i, ∑ j, W i j ^ 2) * ∑ i, g i ^ 2) := by
        rw [← Finset.mul_sum, ← Finset.sum_mul, Finset.sum_comm]

theorem linear_backward_aligned_identity_holds : linear_backward_aligned_identity := by
  refine ⟨?_, fun m n k W g => ?_⟩
  swap
  · -- the Frobenius bound in mean squares: the fan_out gain
    rcases Nat.eq_zero_or_pos m with rfl | hm
    · simp [linearT_apply]
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp
    have hm' : (0 : ℝ) < m := by exact_mod_cast hm
    have hn' : (0 : ℝ) < n := by exact_mod_cast hn
    calc (∑ j, Ops.linearT k W g j ^ 2) / n ≤ k ^ 2 * ((∑ i, ∑ j, W i j ^ 2) * ∑ i, g i ^ 2) / n :=
          div_le_div_of_nonneg_right (linearT_sq_sum_le m n k W g) hn'.le
      _ = _ := by rw [show (2 : ℝ) * 1 = 2 by norm_num, Real.rpow_two]; field_simp
  intro m n k a g x c j
  have key : ∀ b : Fin m → ℝ, (∑ i, g i * (b i * x j)) * k = k * (x j * ∑ i, b i * g i) := by
    intro b
    rw [Finset.mul_sum, Finset.mul_sum, Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring
  constructor
  · simp only [linearT_apply]
    exact key a
  · simp only [linearT_apply]
    rw [show (∑ i, g i * (c * g i * x j)) = ∑ i, g i * ((c * g i) * x j) from rfl, key (fun i => c * g i)]
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_congr rfl fun i _ => by ring

/-! ### One-hot inputs: a column lookup -/

/-- The executed linear map of a one-hot input selects one column of the weights. -/
theorem linear_single {m n : ℕ} (k : ℝ) (w : Fin m → Fin n → ℝ) (J : Fin n) (i : Fin m) :
    Ops.linear k w (Pi.single J (1 : ℝ)) i = k * w i J := by
  simp only [linear_apply]
  rw [Finset.sum_eq_single J]
  · simp [mul_comm]
  · intro j _ hj
    simp [Pi.single_eq_of_ne hj]
  · intro h
    exact absurd (Finset.mem_univ J) h

theorem linear_lookup_scaling_holds : linear_lookup_scaling := by
  intro N f σ κ hN
  simp only [rpow_sq_eq hN, ← Real.rpow_add hN]
  congr 1; ring

theorem linear_lookup_identity_holds : linear_lookup_identity := by
  intro m n k W dW a J i
  have hsq : (∑ j, (Pi.single J (1 : ℝ) : Fin n → ℝ) j ^ 2) = 1 := by
    rw [Finset.sum_eq_single J]
    · simp
    · intro j _ hj
      simp [Pi.single_eq_of_ne hj]
    · intro h
      exact absurd (Finset.mem_univ J) h
  refine ⟨linear_single k W J i, linear_single k (fun i' j => W i' j + dW i' j) J i, ?_, ?_, ?_, hsq, ?_⟩
  · rw [linear_single]
    simp
  · intro j hj
    simp [Pi.single_eq_of_ne hj]
  · rw [linear_single]
    simp
  · rw [hsq]

end TensorEngine
