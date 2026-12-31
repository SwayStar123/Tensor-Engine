/- Proofs of the generated claim statements of area Calculus (`TensorEngine/Generated/Calculus.lean`, generated
   from `tensor_engine/claims/calculus.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Calculus.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Calculus
import TensorEngine.Proofs.AttnCalc.NewtonSchulz
import TensorEngine.Proofs.AttnCalc.Rotated
import TensorEngine.Proofs.Calculus.AdamExecuted
import TensorEngine.Proofs.Calculus.Gram
import TensorEngine.Proofs.Calculus.Moments
import TensorEngine.Proofs.Calculus.Tangent

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops Matrix Polynomial




/-! ### Frobenius norms -/

theorem entry_frobenius_identity_holds : entry_frobenius_identity := by
  intro m n G ρ h
  rw [h, Real.sqrt_mul (by positivity), Real.sqrt_sq_eq_abs]

theorem entry_frobenius_scaling_holds : entry_frobenius_scaling := by
  intro N g fi fo hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring

/-! ### Semi-orthogonal matrices -/


theorem spectral_entry_scale_identity_holds : spectral_entry_scale_identity := by
  have hP : (fun t : ℝ => 3.4445 * t + -4.7750 * t ^ 3 + 2.0315 * t ^ 5) = Updates.nsPoly := rfl
  refine ⟨fun m n r U V σ hU hV => ?_, fun k t h0 h1 => ?_, fun k tmin t hmin hk ht h1 => ?_,
    fun m n r k eps tmin U s V hU hV hs heps hmin hk => ?_,
    fun r s smax eps tmin hs hmax ht i hi => AttnCalc.ns_normalisation s hs smax eps tmin hmax ht i hi⟩
  · have h := frob_sq_semi U V σ hU hV
    refine ⟨h, fun s hs => ?_⟩
    rw [h]
    simp [hs]
  · -- the executed quintic's orbit (round 3, `Proofs/AttnCalc/NewtonSchulz.lean`)
    rw [hP, show (3.4445 : ℝ) = 34445 / 10000 by norm_num]
    exact AttnCalc.ns_orbit k t h0 h1
  · rw [hP]
    exact AttnCalc.ns_band_steps k tmin t hmin hk ht h1
  · exact AttnCalc.ns_executed_frobenius m n r k eps tmin U s V hU hV hs heps hmin hk

theorem spectral_entry_scale_scaling_holds : spectral_entry_scale_scaling := by
  intro N s r fi fo hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN, ← Real.rpow_sub hN, Real.sqrt_eq_rpow,
    ← Real.rpow_mul hN.le]
  congr 1
  ring



/-- One block's steepest descent in the RMS to RMS ball (the first conjunct of `dual_step_identity`). -/
theorem dual_block_step (m n r : ℕ) (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ) (s : Fin r → ℝ)
    (hm : 0 < m) (hn : 0 < n) (hU : Matrix.transpose U * U = 1) (hV : Matrix.transpose V * V = 1) :
    (∀ x : Fin n → ℝ,
      (∑ i, ((Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)).mulVec x i) ^ 2) / m ≤ (∑ j, x j ^ 2) / n) ∧
    (∀ y : Fin r → ℝ,
      (∑ i, ((Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)).mulVec (V.mulVec y) i) ^ 2) / m
        = (∑ j, (V.mulVec y j) ^ 2) / n) ∧
    ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j
        * (Real.sqrt ((m : ℝ) / n) • (U * Matrix.transpose V)) i j
      = Real.sqrt ((m : ℝ) / n) * ∑ k, s k ∧
    ∀ D : Matrix (Fin m) (Fin n) ℝ, (∀ k, 0 ≤ s k) →
      (∀ x : Fin n → ℝ, (∑ i, (D.mulVec x i) ^ 2) / m ≤ (∑ j, x j ^ 2) / n) →
      ∑ i, ∑ j, (U * Matrix.diagonal s * Matrix.transpose V) i j * D i j
        ≤ Real.sqrt ((m : ℝ) / n) * ∑ k, s k := by
  have hc : Real.sqrt ((m : ℝ) / n) ^ 2 = (m : ℝ) / n := Real.sq_sqrt (by positivity)
  have hcpos : 0 < Real.sqrt ((m : ℝ) / n) := Real.sqrt_pos.2 (by positivity)
  have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hmpos : (0 : ℝ) < m := by exact_mod_cast hm
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have hvec : ∀ y : Fin r → ℝ, (U * Vᵀ).mulVec (V.mulVec y) = U.mulVec y := fun y => by
    have h : Vᵀ.mulVec (V.mulVec y) = y := by rw [Matrix.mulVec_mulVec, hV, Matrix.one_mulVec]
    rw [← Matrix.mulVec_mulVec, h]
  refine ⟨fun x => ?_, fun y => ?_, ?_, fun D hs hD => ?_⟩
  · simp only [Matrix.smul_mulVec, ← Matrix.mulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_pow]
    rw [← Finset.mul_sum, hc, sum_sq_mulVec_semi U hU]
    have := sum_sq_transpose_mulVec_le V hV x
    rw [div_le_div_iff₀ hmpos hnpos]
    generalize ∑ k, (Vᵀ.mulVec x k) ^ 2 = S at this ⊢
    have e : (m : ℝ) / n * S * n = m * S := by field_simp
    rw [e]
    nlinarith
  · simp only [Matrix.smul_mulVec, hvec, Pi.smul_apply, smul_eq_mul, mul_pow]
    rw [← Finset.mul_sum, hc, sum_sq_mulVec_semi U hU, sum_sq_mulVec_semi V hV]
    field_simp
  · exact pair_spectral U V s _ hU hV
  · refine spectral_holder U V s _ hU hV hs hcpos.le D fun x => ?_
    have h := hD x
    rw [div_le_div_iff₀ hmpos hnpos] at h
    rw [hc, div_mul_eq_mul_div, le_div_iff₀ hnpos]
    linarith

theorem dual_step_identity_holds : dual_step_identity :=
  ⟨fun m n r U V s hm hn hU hV => dual_block_step m n r U V s hm hn hU hV,
   fun B m n r U V s hr hd =>
    have hb := fun b => dual_block_step (m b) (n b) (r b) (U b) (V b) (s b) (hr b).1 (hr b).2 (hd b).1 (hd b).2
    ⟨fun b x => (hb b).1 x, Finset.sum_congr rfl fun b _ => (hb b).2.2.1,
      fun D hs hD => Finset.sum_le_sum fun b _ => (hb b).2.2.2 (D b) (hs b) (hD b)⟩⟩

theorem dual_step_scaling_holds : dual_step_scaling := by
  intro N fo fi hN
  rw [← Real.rpow_sub hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring



theorem max_norm_step_identity_holds : max_norm_step_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro m n M c hM
    refine ⟨fun j => ?_, fun i => ?_⟩
    · have hx : ∑ j', (Pi.single j (1 : ℝ) : Fin n → ℝ) j' ^ 2 = 1 := by
        rw [Finset.sum_eq_single j (fun b _ hb => by simp [hb]) (by simp)]
        simp
      have hv : ∀ i, M.mulVec (Pi.single j 1) i = M i j := fun i => by
        simp [Matrix.mulVec, dotProduct, Pi.single_apply, mul_ite, Finset.sum_ite_eq']
      simpa [hv, hx] using hM (Pi.single j 1)
    · set r := ∑ j, M i j ^ 2 with hr
      have hv : M.mulVec (fun j => M i j) i = r := by simp [Matrix.mulVec, dotProduct, hr, sq]
      have hone : r ^ 2 ≤ ∑ i', (M.mulVec (fun j => M i j) i') ^ 2 := by
        rw [← hv]
        exact Finset.single_le_sum (f := fun i' => (M.mulVec (fun j => M i j) i') ^ 2)
          (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
      have h : ∑ i', (M.mulVec (fun j => M i j) i') ^ 2 ≤ c ^ 2 * r := hM _
      have hr0 : 0 ≤ r := Finset.sum_nonneg fun _ _ => sq_nonneg _
      nlinarith [hone, h, sq_nonneg c, hr0]
  · intro m n M b hb x
    refine (sum_sq_mulVec_le_frob M x).trans (mul_le_mul_of_nonneg_right ?_ (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    rw [Finset.sum_comm]
    exact sum_le_sqrt_mul_sq _ b hb
  · intro m n M b hb x
    exact (sum_sq_mulVec_le_frob M x).trans
      (mul_le_mul_of_nonneg_right (sum_le_sqrt_mul_sq _ b hb) (Finset.sum_nonneg fun _ _ => sq_nonneg _))
  · intro m n M a ha j
    exact sum_le_sqrt_mul_sq _ a fun i => ha i j
  · intro m n M b hb j
    exact sum_le_sqrt_mul_sq _ b fun i => (Finset.single_le_sum (f := fun j' => M i j' ^ 2)
      (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans (hb i)
  · intro m n M i j
    exact Finset.single_le_sum (f := fun i' => M i' j ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i)
  · intro m n w e he M
    exact ⟨fun c hM x => submatrix_op_le e he M c hM x,
      fun b hb => submatrix_rows_le e he M b hb, fun b hb j' => hb (e j'), fun a ha i j' => ha i (e j'),
      pad_bounds e he M⟩
  · intro m n b hm hn _
    exact witness_columns m n b hm hn
  · intro m n b hn _
    exact witness_rows m n b hn
  · intro m n a _ hn _
    exact witness_ones m n a hn
  · intro m n i j a _
    exact witness_single m n i j a
  · intro K m n w e he G nrm d X hG hd hX
    exact sum_parts w e he G nrm d X hG hd hX
  · intro m n r U V s a D ha hU hV hs hD
    refine (spectral_holder U V s a⁻¹ hU hV hs (inv_nonneg.2 ha.le) D fun x => ?_).trans_eq (inv_mul_eq_div a _)
    have h := hD x
    rw [inv_pow, ← div_eq_inv_mul, le_div_iff₀ (pow_pos ha 2)]
    linarith
  · intro m n H D a ha hD
    exact pair_le_cols H D a ha hD
  · intro m n H D a ha hD
    exact pair_le_rows H D a ha hD
  · intro m n H D hD
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    calc H i j * D i j ≤ |H i j * D i j| := le_abs_self _
      _ = |H i j| * |D i j| := abs_mul _ _
      _ ≤ |H i j| := mul_le_of_le_one_right (abs_nonneg _) (hD i j)
  · intro K m n nrm k C γ G D P hP hhom hnn hPD hk hopt hC s hs
    exact max_norm_rescale nrm k C γ G D P hP hhom hnn hPD hk hopt hC s hs
  · intro m n X L r eps γ hr heps hL hγ
    exact damped_rows X L r eps γ hr heps hL hγ
  · intro m n X L r eps γ hr heps hL hγ
    exact damped_cols X L r eps γ hr heps hL hγ

theorem max_norm_step_scaling_holds : max_norm_step_scaling := by
  intro N s hN
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring


/-- `tangent_duality`: every executed normal vector is orthogonal to tangent `A`, the executed projections are tangent
(the Stiefel one solved in `WᵀW`'s eigenbasis), the executed LMOs attain the dual norms inside their balls and bound
the pairing over them, and so the certificate `⟨G, A⟩ ≤ ⟨X, lmo X⟩` holds for `X = G + N`, `⟨N, A⟩ = 0`. -/
theorem tangent_duality_identity_holds : tangent_duality_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro m n W A S hS hT
    exact pair_normal_zero W A S hS hT
  · intro m n W A S hS h
    exact tangent_of_solve W A S hS h
  · intro m n W A c h
    exact pair_sphere_zero W A c h
  · intro m n W A hW i
    have e : ∑ j, W i j * ((∑ j', W i j' * A i j') / (∑ j', W i j' ^ 2) * W i j)
        = (∑ j', W i j' * A i j') / (∑ j', W i j' ^ 2) * ∑ j, W i j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp only [mul_sub, Finset.sum_sub_distrib]
    rw [e, div_mul_cancel₀ _ (hW i), sub_self]
  · intro m n W A S hS hT
    have h := pair_normal_zero Wᵀ Aᵀ S hS (by simpa only [Matrix.transpose_transpose] using hT)
    rw [show Wᵀ * S = (S * W)ᵀ by rw [Matrix.transpose_mul, hS]] at h
    simp only [Matrix.transpose_apply] at h
    rwa [Finset.sum_comm] at h
  · intro m n W A c h
    simp only [Matrix.mul_diagonal]
    rw [Finset.sum_comm]
    exact Finset.sum_eq_zero fun j _ => by
      rw [show ∑ i, W i j * c j * A i j = c j * ∑ i, W i j * A i j by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring, h j, mul_zero]
  · intro m n W A c h
    have e : ∑ i, ∑ j, (c • W) i j * A i j = c * ∑ i, ∑ j, W i j * A i j := by
      simp only [Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [e, h, mul_zero]
  · intro m n W A hW
    have e : ∑ i, ∑ j, W i j * (A i j - (∑ i', ∑ j', W i' j' * A i' j') / (∑ i', ∑ j', W i' j' ^ 2) * W i j)
        = ∑ i, ∑ j, W i j * A i j
          - (∑ i', ∑ j', W i' j' * A i' j') / (∑ i', ∑ j', W i' j' ^ 2) * ∑ i, ∑ j, W i j ^ 2 := by
      simp only [mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
      congr 1
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [e, div_mul_cancel₀ _ hW, sub_self]
  · intro m n W A V d S hV hW hd hS
    have hM : (Wᵀ * A + Aᵀ * W)ᵀ = Wᵀ * A + Aᵀ * W := by
      rw [Matrix.transpose_add, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose,
        Matrix.transpose_transpose, add_comm]
    obtain ⟨hsym, hsol, huniq⟩ := lyapunov_solve V (Wᵀ * A + Aᵀ * W) (Wᵀ * W) d hV hM hW hd
    subst hS
    exact ⟨hsym, hsol, tangent_of_solve W A _ hsym hsol, huniq⟩
  · intro m n X B r hr hB
    exact pair_le_rows_ball X B r hr hB
  · intro m n X B r hr hB
    exact pair_le_cols_ball X B r hr hB
  · intro m n X B r hB
    exact pair_le_entries_ball X B r hB
  · intro m n X L r hL
    exact lmo_rows_attain X L r hL
  · intro m n X L r hL
    exact lmo_cols_attain X L r hL
  · intro m n X L r hr hL
    exact lmo_entries_attain X L r hr hL
  · intro m n q U V s r hr hU hV hs
    exact ⟨pair_spectral U V s r hU hV, op_spectral_le U V r hU hV, fun D hD => spectral_holder U V s r hU hV hs hr D hD⟩
  · intro m n A G N X r hr hX hN hB L hL
    exact cert_normal A G N X L hX hN ((pair_le_rows_ball X A r hr hB).trans (lmo_rows_attain X L r hL).1.ge)
  · intro m n A G N X r hr hX hN hB L hL
    exact cert_normal A G N X L hX hN ((pair_le_cols_ball X A r hr hB).trans (lmo_cols_attain X L r hL).1.ge)
  · intro m n A G N X r hr hX hN hB L hL
    exact cert_normal A G N X L hX hN ((pair_le_entries_ball X A r hB).trans (lmo_entries_attain X L r hr hL).1.ge)
  · intro m n A G N X r hr hX hN hB q U V s hU hV hs hXs
    exact cert_normal A G N X _ hX hN (dom_spectral A X U V s r hr hU hV hs hXs hB)

theorem flat_singular_value_identity_holds : flat_singular_value_identity := by
  intro m n r U V s hr hU hV
  rw [frob_sq_semi U V _ hU hV]
  have hr' : (r : ℝ) ≠ 0 := by exact_mod_cast hr.ne'
  have : (∑ k : Fin r, s ^ 2) / r = s ^ 2 := by
    simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    field_simp
  rw [this, Real.sqrt_sq_eq_abs]

theorem flat_singular_value_scaling_holds : flat_singular_value_scaling := by
  intro N Fr r hN
  rw [rpow_sq_eq hN, ← Real.rpow_sub hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring

/-! ### Kronecker -/

theorem gram_eigenvalue_identity_holds : gram_eigenvalue_identity := by
  intro m n r U V σ hU hV
  constructor
  · have : (U * diagonal σ * Vᵀ) * (U * diagonal σ * Vᵀ)ᵀ * U
        = U * diagonal σ * (Vᵀ * V) * diagonal σ * (Uᵀ * U) := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.diagonal_transpose, Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    rw [this, hV, hU, Matrix.mul_one, Matrix.mul_one, Matrix.mul_assoc, Matrix.diagonal_mul_diagonal]
    congr 2
    ext k
    simp [sq]
  · have : (U * diagonal σ * Vᵀ)ᵀ * (U * diagonal σ * Vᵀ) * V
        = V * diagonal σ * (Uᵀ * U) * diagonal σ * (Vᵀ * V) := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, Matrix.diagonal_transpose, Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    rw [this, hV, hU, Matrix.mul_one, Matrix.mul_one, Matrix.mul_assoc, Matrix.diagonal_mul_diagonal]
    congr 2
    ext k
    simp [sq]

theorem gram_eigenvalue_scaling_holds : gram_eigenvalue_scaling := by
  intro N s hN
  rw [rpow_sq_eq hN]

theorem kronecker_rank_one_identity_holds : kronecker_rank_one_identity := by
  intro m n a b ha hb G lam hG hlam
  subst hG
  have hl : lam = (a ⬝ᵥ a) * (b ⬝ᵥ b) := by rw [hlam, frob_rank_one]
  have hsa : 0 ≤ a ⬝ᵥ a := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hsb : 0 ≤ b ⬝ᵥ b := Finset.sum_nonneg fun i _ => mul_self_nonneg _
  have hsa' : a ⬝ᵥ a ≠ 0 := fun h => ha (dotProduct_self_eq_zero.mp h)
  have hsb' : b ⬝ᵥ b ≠ 0 := fun h => hb (dotProduct_self_eq_zero.mp h)
  have hlpos : 0 < lam := by
    rw [hl]; exact mul_pos (lt_of_le_of_ne hsa (Ne.symm hsa')) (lt_of_le_of_ne hsb (Ne.symm hsb'))
  have part1 : ∀ f h : ℝ → ℝ,
      cfc f (vecMulVec a b * (vecMulVec a b)ᵀ) * vecMulVec a b * cfc h ((vecMulVec a b)ᵀ * vecMulVec a b)
        = (f lam * h lam) • vecMulVec a b := by
    intro f h
    rw [cfc_gram_apply a b ha hb f, Matrix.smul_mul, cfc_gram_apply_right a b ha hb h, smul_smul, ← hl]
  refine ⟨part1, fun ε eL eR hε => ?_⟩
  rw [part1, ← Real.rpow_add (by linarith)]
  congr 2
  ring

theorem kronecker_rank_one_scaling_holds : kronecker_rank_one_scaling := by
  intro N g ℓ e hN
  rw [← Real.rpow_mul hN.le, ← Real.rpow_add hN]
  congr 1
  ring

theorem kronecker_singular_map_identity_holds : kronecker_singular_map_identity := by
  intro m n r U V σ eL eR hU hV hσ
  have key : ∀ x : ℝ, 0 < x → (x ^ 2) ^ (-eL) * x * (x ^ 2) ^ (-eR) = x ^ (1 - 2 * eL - 2 * eR) := by
    intro x hx
    rw [← Real.rpow_natCast x 2, ← Real.rpow_mul hx.le, ← Real.rpow_mul hx.le,
      show x ^ (1 - 2 * eL - 2 * eR) = x ^ ((2 : ℝ) * (-eL)) * x ^ (1 : ℝ) * x ^ ((2 : ℝ) * (-eR)) by
        rw [← Real.rpow_add hx, ← Real.rpow_add hx]; congr 1; ring,
      Real.rpow_one]
    push_cast
    ring
  have : (U * diagonal (fun k => (σ k ^ 2) ^ (-eL)) * Uᵀ) * (U * diagonal σ * Vᵀ)
        * (V * diagonal (fun k => (σ k ^ 2) ^ (-eR)) * Vᵀ)
      = U * (diagonal (fun k => (σ k ^ 2) ^ (-eL)) * (Uᵀ * U) * diagonal σ * (Vᵀ * V)
          * diagonal (fun k => (σ k ^ 2) ^ (-eR))) * Vᵀ := by
    simp only [Matrix.mul_assoc]
  rw [this, hU, hV, Matrix.mul_one, Matrix.mul_one, Matrix.diagonal_mul_diagonal,
    Matrix.diagonal_mul_diagonal]
  congr 2
  ext k
  simp only [Matrix.diagonal_apply]
  split_ifs with h
  · exact key _ (hσ k)
  · rfl

theorem kronecker_singular_map_scaling_holds : kronecker_singular_map_scaling := by
  intro N s ℓ e hN
  rw [← Real.rpow_mul hN.le, ← Real.rpow_add hN]
  congr 1
  ring


/-! ### Exponential moving sums (SGD momentum, Adam / Lion moments) -/


theorem sgd_momentum_identity_holds : sgd_momentum_identity := by
  intro b g m hm0 hrec t
  have := ema_closed b 1 g m hm0 (fun t => by rw [hrec t, one_mul]) t
  rw [this, one_mul]

theorem sgd_momentum_scaling_holds : sgd_momentum_scaling := by
  intro b N γ hN g m m' hm0 hm0' hrec hrec' t
  have := ema_scale b 1 (N ^ γ) g m m' hm0 hm0' (fun t => by rw [hrec t, one_mul])
    (fun t => by rw [hrec' t, one_mul]) t
  rw [this, one_mul]

/-! ### Adam -/


/-- Gradients with s ≤ |g_t| ≤ K s keep Adam's bias-corrected second-moment root in [s, K s]. -/
theorem adam_root_band (K s b2 : ℝ) (hK : 0 < K) (hb2 : 0 ≤ b2) (hb2' : b2 < 1) (g v : ℕ → ℝ) (hv0 : v 0 = 0)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) (hg : ∀ t, s ≤ |g t| ∧ |g t| ≤ K * s) (n : ℕ) :
    s ≤ Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) ∧ Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) ≤ K * s := by
  have p2 := AttnCalc2.one_sub_pow_pos b2 hb2 hb2' n
  have hKs : 0 ≤ K * s := (abs_nonneg _).trans (hg 0).2
  have hs : 0 ≤ s := nonneg_of_mul_nonneg_right hKs hK
  have hg2 : ∀ t, s ^ 2 ≤ g t ^ 2 ∧ g t ^ 2 ≤ (K * s) ^ 2 := fun t => by
    rw [← sq_abs (g t)]
    exact ⟨pow_le_pow_left₀ hs (hg t).1 2, pow_le_pow_left₀ (abs_nonneg _) (hg t).2 2⟩
  have ev := AttnCalc2.ema_envelope b2 hb2 hb2'.le (fun t => g t ^ 2) v (s ^ 2) ((K * s) ^ 2) hv0 hv hg2 (n + 1)
  have vlo : s ^ 2 ≤ v (n + 1) / (1 - b2 ^ (n + 1)) := by rw [le_div_iff₀ p2]; linarith [ev.1]
  have vhi : v (n + 1) / (1 - b2 ^ (n + 1)) ≤ (K * s) ^ 2 := by rw [div_le_iff₀ p2]; linarith [ev.2]
  constructor
  · rw [← Real.sqrt_sq hs]
    exact Real.sqrt_le_sqrt vlo
  · rw [← Real.sqrt_sq hKs]
    exact Real.sqrt_le_sqrt vhi

theorem adam_damping_identity_holds : adam_damping_identity := by
  refine ⟨?_, ?_, ?_, adamUpdate_scale_damping, adamStep_scale, adamUpdate_small_gradient,
    fun K s hK _ b2 hb2 hb2' g v hv0 hv hg n => adam_root_band K s b2 hK hb2 hb2' g v hv0 hv hg n⟩
  · intro b2 c g v v' hv0 hv0' hv hv' t
    rw [second_moment_scale b2 c g v v' hv0 hv0' hv hv' t, mul_div_assoc]
  · intro b2 m n c e g R R' C C' hR0 hR0' hC0 hC0' hR hR' hC hC' t i j
    have hr : ∀ i, R' t i = c ^ 2 * R t i := fun i =>
      block_ema_scale b2 (c ^ 2) (fun t => ∑ j, (g t i j ^ 2 + e)) (fun t => ∑ j, ((c * g t i j) ^ 2 + c ^ 2 * e))
        (fun t => R t i) (fun t => R' t i) (hR0 i) (hR0' i)
        (fun t => sum_sq_add_scale _ _ c e) (fun t => hR t i) (fun t => hR' t i) t
    have hc' : ∀ j, C' t j = c ^ 2 * C t j := fun j =>
      block_ema_scale b2 (c ^ 2) (fun t => ∑ i, (g t i j ^ 2 + e)) (fun t => ∑ i, ((c * g t i j) ^ 2 + c ^ 2 * e))
        (fun t => C t j) (fun t => C' t j) (hC0 j) (hC0' j)
        (fun t => sum_sq_add_scale _ (fun i => g t i j) c e) (fun t => hC t j) (fun t => hC' t j) t
    have hs : ∑ k, R' t k = c ^ 2 * ∑ k, R t k := by simp [hr, Finset.mul_sum]
    rw [hr i, hc' j, hs]
    by_cases h : c ^ 2 = 0
    · simp [h]
    · field_simp
  · intro b2 m n c e g v v' w w' hv0 hv0' hw0 hw0' hv hv' hw hw' t
    refine ⟨fun i => ?_, fun j => ?_⟩
    · rw [block_ema_scale b2 (c ^ 2) (fun t => (∑ j, (g t i j ^ 2 + e)) / n)
        (fun t => (∑ j, ((c * g t i j) ^ 2 + c ^ 2 * e)) / n) (fun t => v t i) (fun t => v' t i)
        (hv0 i) (hv0' i) (fun t => by rw [sum_sq_add_scale, mul_div_assoc]) (fun t => hv t i)
        (fun t => hv' t i) t, mul_div_assoc]
    · rw [block_ema_scale b2 (c ^ 2) (fun t => (∑ i, (g t i j ^ 2 + e)) / m)
        (fun t => (∑ i, ((c * g t i j) ^ 2 + c ^ 2 * e)) / m) (fun t => w t j) (fun t => w' t j)
        (hw0 j) (hw0' j) (fun t => by rw [sum_sq_add_scale _ (fun i => g t i j), mul_div_assoc])
        (fun t => hw t j) (fun t => hw' t j) t, mul_div_assoc]

theorem adam_damping_scaling_holds : adam_damping_scaling := by
  intro b2 hb2 hb2' N γ hN g v v' hv0 hv0' hv hv' t
  have hc : 0 < N ^ γ := Real.rpow_pos_of_pos hN γ
  rw [second_moment_scale b2 (N ^ γ) g v v' hv0 hv0' hv hv' t, mul_div_assoc, sqrt_sq_mul hc, one_mul]

theorem adam_step_bound_scaling_holds : adam_step_bound_scaling := by
  intro b1 b2 ε hb1 hb1' hb2 hb2' _hK N γ hN g m v m' v' hm0 hv0 hm hv hm0' hv0' hm' hv' n
  have hc : 0 < N ^ γ := Real.rpow_pos_of_pos hN γ
  have e1 : m' (n + 1) = N ^ γ * m (n + 1) :=
    ema_scale b1 (1 - b1) (N ^ γ) g m m' hm0 hm0' hm hm' (n + 1)
  have e2 := second_moment_scale b2 (N ^ γ) g v v' hv0 hv0' hv hv' (n + 1)
  have e3 : v' (n + 1) / (1 - b2 ^ (n + 1)) = (N ^ γ) ^ 2 * (v (n + 1) / (1 - b2 ^ (n + 1))) := by
    rw [e2, mul_div_assoc]
  have e4 : m' (n + 1) / (1 - b1 ^ (n + 1)) = N ^ γ * (m (n + 1) / (1 - b1 ^ (n + 1))) := by
    rw [e1, mul_div_assoc]
  rw [e3, e4, sqrt_sq_mul hc, ← mul_add, zero_mul, Real.rpow_zero, one_mul, mul_div_mul_left _ _ hc.ne']


/-- Adam's bias-corrected first moment is at most B times the root of the bias-corrected second (the step bound
    without ε; `adam_step_bound`'s B, 1 at b₁ = b₂ = 0), with B ≥ 0. -/
theorem adam_hat_le_bound_mul_root {b1 b2 : ℝ} (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2n : 0 ≤ b2) (hb2' : b2 < 1)
    (hK : 0 < b2 ∨ b1 = 0) (g m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * g t) (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) (n : ℕ) :
    0 ≤ (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
          * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k ∧
      |m (n + 1) / (1 - b1 ^ (n + 1))|
        ≤ ((1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
            * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k)
          * Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) := by
  by_cases hb2 : 0 < b2
  swap
  · -- b2 = 0 forces b1 = 0 (sign descent): the step is g / (|g| + ε), at most 1 = the bound
    have hb2z : b2 = 0 := le_antisymm (not_lt.mp hb2) hb2n
    have hb1z : b1 = 0 := hK.resolve_left hb2
    subst hb2z hb1z
    have h0 : (0 : ℝ) ^ (n + 1) = 0 := zero_pow (Nat.succ_ne_zero n)
    have hS : ∑ k ∈ Finset.range (n + 1), ((0 : ℝ) / Real.sqrt 0) ^ k = 1 := by
      simp [Finset.sum_range_succ']
    have hm1 : m (n + 1) = g n := by rw [hm n]; simp
    have hv1 : v (n + 1) = g n ^ 2 := by rw [hv n]; simp
    rw [hm1, hv1, h0, hS]
    simp only [sub_zero, div_one, Real.sqrt_sq_eq_abs, Real.sqrt_one, mul_one, one_mul]
    exact ⟨zero_le_one, le_rfl⟩
  set t := n + 1 with ht
  have h1b2 : 0 < 1 - b2 := by linarith
  have h1b1 : 0 < 1 - b1 := by linarith
  have hA : 0 < 1 - b1 ^ t := by
    have : b1 ^ t < 1 := pow_lt_one₀ hb1 hb1' (by omega)
    linarith
  have hB : 0 < 1 - b2 ^ t := by
    have : b2 ^ t < 1 := pow_lt_one₀ hb2.le hb2' (by omega)
    linarith
  have hv_closed := ema_closed b2 (1 - b2) (fun j => g j ^ 2) v hv0 hv t
  have hvnn : 0 ≤ v t := by
    rw [hv_closed]
    exact mul_nonneg h1b2.le (Finset.sum_nonneg fun j _ => mul_nonneg (pow_nonneg hb2.le _) (sq_nonneg _))
  have hm_bound := adam_abs_m_le b1 b2 hb1 hb1' hb2 hb2' g m v hm0 hv0 hm hv t
  set S := ∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k with hS
  have hSnn : 0 ≤ S := Finset.sum_nonneg fun k _ => pow_nonneg (div_nonneg hb1 (Real.sqrt_nonneg _)) _
  set d := Real.sqrt (v t / (1 - b2 ^ t)) with hd
  have hdnn : 0 ≤ d := Real.sqrt_nonneg _
  have hroot : Real.sqrt ((1 - b2 ^ t) / (1 - b2)) * d = Real.sqrt (v t / (1 - b2)) := by
    rw [hd, ← Real.sqrt_mul (div_nonneg hB.le h1b2.le)]
    congr 1
    field_simp
  set B := (1 - b1) / (1 - b1 ^ t) * Real.sqrt ((1 - b2 ^ t) / (1 - b2)) * S with hBdef
  have hBnn : 0 ≤ B := by positivity
  refine ⟨hBnn, ?_⟩
  rw [abs_div, abs_of_pos hA, div_le_iff₀ hA]
  calc |m t| ≤ (1 - b1) * S * Real.sqrt (v t / (1 - b2)) := hm_bound
    _ = (1 - b1) * S * (Real.sqrt ((1 - b2 ^ t) / (1 - b2)) * d) := by rw [hroot]
    _ = B * d * (1 - b1 ^ t) := by rw [hBdef]; field_simp

theorem adam_step_bound_identity_holds : adam_step_bound_identity := by
  refine ⟨?_, fun b1 b2 h0 h2 h2' hsq n => AttnCalc2.adam_bound_uniform b1 b2 h0 h2 h2' hsq n, ?_, ?_⟩
  rotate_left
  · -- constant gradient and same-sign gradients (round 3, `Proofs/AttnCalc2/AdamTwoSided.lean`)
    intro b1 b2 ε hb1 hb1' hb2 hb2' _hK g m v hm0 hv0 hm hv n
    exact AttnCalc2.adam_constant b1 b2 ε hb1 hb1' hb2 hb2' g m v hm0 hv0 hm hv n
  · intro K hK b1 b2 ε hb1 hb1' hb2 hb2' _hK hε g m v hm0 hv0 hm hv gmin gmax hpos hmax heps hg n
    obtain ⟨hlo, hhi⟩ := AttnCalc2.adam_same_sign b1 b2 ε hb1 hb1' hb2 hb2' hε g m v hm0 hv0 hm hv gmin gmax hpos hg n
    have hle : gmin ≤ gmax := (hg 0).1.trans (hg 0).2
    refine ⟨le_trans ?_ hlo, hhi.trans ?_⟩
    · rw [div_le_div_iff₀ (by positivity) (by linarith)]
      nlinarith
    · rw [div_le_iff₀ (by linarith)]
      nlinarith [mul_nonneg hK.le hε]
  intro b1 b2 ε hb1 hb1' hb2n hb2' hK hε g m v hm0 hv0 hm hv n
  obtain ⟨hBnn, hx⟩ := adam_hat_le_bound_mul_root hb1 hb1' hb2n hb2' hK g m v hm0 hv0 hm hv n
  set d := Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) with hd
  have hdnn : 0 ≤ d := Real.sqrt_nonneg _
  set B := (1 - b1) / (1 - b1 ^ (n + 1)) * Real.sqrt ((1 - b2 ^ (n + 1)) / (1 - b2))
    * ∑ k ∈ Finset.range (n + 1), (b1 / Real.sqrt b2) ^ k with hBdef
  rcases eq_or_lt_of_le (add_nonneg hdnn hε) with h0 | hpos
  · rw [← h0, div_zero]; exact hBnn
  · rw [div_le_iff₀ hpos]
    nlinarith [mul_nonneg hBnn hε]


/-- Shampoo's step on gradients diagonal in a common basis is Adam with ε inside the root (the executed
    (L̂ + εI)^(-1/4) M̂ (R̂ + εI)^(-1/4), entry by entry), bounded by the same B. -/
theorem shampoo_step_bound_identity_holds : shampoo_step_bound_identity := by
  intro b1 b2 ε hb1 hb1' hb2n hb2' hK hε g m v hm0 hv0 hm hv n
  obtain ⟨hBnn, hx⟩ := adam_hat_le_bound_mul_root hb1 hb1' hb2n hb2' hK g m v hm0 hv0 hm hv n
  have hD : Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1))) ≤ Real.sqrt (v (n + 1) / (1 - b2 ^ (n + 1)) + ε) :=
    Real.sqrt_le_sqrt (le_add_of_nonneg_right hε)
  rcases (Real.sqrt_nonneg (v (n + 1) / (1 - b2 ^ (n + 1)) + ε)).eq_or_lt with h0 | hpos
  · rw [← h0, div_zero]
    exact hBnn
  · rw [div_le_iff₀ hpos]
    exact hx.trans (mul_le_mul_of_nonneg_left hD hBnn)

/-! ### Sign descent -/

theorem sign_step_identity_holds : sign_step_identity := by
  constructor
  · intro x hx
    rcases lt_or_gt_of_ne hx with h | h
    · simp [sign_neg h]
    · simp [sign_pos h]
  · intro x c hc
    rw [sign_mul, sign_pos hc, one_mul]

theorem sign_step_scaling_holds : sign_step_scaling := by
  intro b1 b2 N γ hN g m m' hm0 hm0' hm hm' t
  have hc : 0 < N ^ γ := Real.rpow_pos_of_pos hN γ
  have e1 : m' t = N ^ γ * m t := ema_scale b2 (1 - b2) (N ^ γ) g m m' hm0 hm0' hm hm' t
  have : b1 * m' t + (1 - b1) * (N ^ γ * g t) = N ^ γ * (b1 * m t + (1 - b1) * g t) := by rw [e1]; ring
  rw [this, sign_mul, sign_pos hc, one_mul, zero_mul, Real.rpow_zero, one_mul]

/-! ### Damping -/

theorem orthogonal_damping_identity_holds : orthogonal_damping_identity := by
  intro m n G c ε hc i j
  have : ∑ i', ∑ j', (c * G i' j') ^ 2 = c ^ 2 * ∑ i', ∑ j', G i' j' ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [this, sqrt_sq_mul hc, ← mul_add, mul_div_mul_left _ _ hc.ne']

theorem orthogonal_damping_scaling_holds : orthogonal_damping_scaling := by
  intro N Fr x ε₀ hN
  rw [one_mul]
  ring

theorem kronecker_damping_identity_holds : kronecker_damping_identity := by
  intro c lam ε e hz
  rw [← mul_add, Real.mul_rpow (sq_nonneg c) hz.le]

theorem kronecker_damping_scaling_holds : kronecker_damping_scaling := by
  intro N ℓ x ε₀ hN
  rw [one_mul]
  ring


/-! ### Grafting -/

theorem graft_norm_identity_holds : graft_norm_identity := by
  intro m n A B hB'
  rcases hB' with hB | hA
  swap
  · simp only [hA, Real.sqrt_zero, zero_div, zero_mul]
    simp
  have hBnn : 0 ≤ ∑ i, ∑ j, B i j ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hAnn : 0 ≤ ∑ i, ∑ j, A i j ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => sq_nonneg _
  have hBpos : 0 < ∑ i, ∑ j, B i j ^ 2 := lt_of_le_of_ne hBnn (Ne.symm hB)
  have h : ∑ i, ∑ j, (Real.sqrt (∑ i', ∑ j', A i' j' ^ 2) / Real.sqrt (∑ i', ∑ j', B i' j' ^ 2) * B i j) ^ 2
      = ∑ i, ∑ j, A i j ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum, div_pow, Real.sq_sqrt hBnn, Real.sq_sqrt hAnn]
    field_simp
  rw [h]

theorem graft_norm_scaling_holds : graft_norm_scaling := by
  intro N s fi fo hN
  have h1 : N ^ fo * N ^ fi ≠ 0 := (mul_pos (Real.rpow_pos_of_pos hN _) (Real.rpow_pos_of_pos hN _)).ne'
  rw [mul_div_cancel_left₀ _ h1, rpow_sq_eq hN, one_mul, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring


/-! ### SOAP on a rank-one gradient -/

lemma rot_vec {p : ℕ} (Q : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ) (hQ : Qᵀ * Q = 1) (a : Fin (p + 1) → ℝ)
    (s : ℝ) (h : ∀ k, a k = s * Q k 0) (i : Fin (p + 1)) :
    ∑ k, Q k i * a k = if i = 0 then s else 0 := by
  have : ∑ k, Q k i * a k = s * (Qᵀ * Q) i 0 := by
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Finset.mul_sum, h]
    exact Finset.sum_congr rfl fun k _ => by ring
  rw [this, hQ, Matrix.one_apply]
  split_ifs <;> simp

theorem rotated_rank_one_identity_holds : rotated_rank_one_identity := by
  refine ⟨?_, fun m n G QL QR hL hR eps heps => AttnCalc.rotated_count G QL QR hL hR eps heps,
    fun m n a b QL QR hL hR => AttnCalc.rotated_rank_one_any_bases a b QL QR hL hR,
    fun m n a b ha QL hL hcol => AttnCalc.rotated_one_sided a b ha QL hL hcol⟩
  intro m n a b ha hb QL QR hQL hQR hL hR G hG
  subst hG
  have sa : 0 < Real.sqrt (a ⬝ᵥ a) := by
    refine Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) ?_)
    exact Ne.symm fun h => ha (dotProduct_self_eq_zero.mp h)
  have sb : 0 < Real.sqrt (b ⬝ᵥ b) := by
    refine Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) ?_)
    exact Ne.symm fun h => hb (dotProduct_self_eq_zero.mp h)
  have haq : ∀ k, a k = Real.sqrt (a ⬝ᵥ a) * QL k 0 := by
    intro k; rw [hL k]; field_simp
  have hbq : ∀ l, b l = Real.sqrt (b ⬝ᵥ b) * QR l 0 := by
    intro l; rw [hR l]; field_simp
  have h1 : ∀ i j, (QLᵀ * vecMulVec a b * QR) i j
      = (∑ k, QL k i * a k) * (∑ l, QR l j * b l) := by
    intro i j
    rw [Matrix.mul_vecMulVec, Matrix.vecMulVec_mul]
    simp only [Matrix.vecMulVec_apply, Matrix.mulVec, Matrix.vecMul, dotProduct, Matrix.transpose_apply]
    congr 1
    exact Finset.sum_congr rfl fun l _ => by ring
  have part1 : ∀ i j, (QLᵀ * vecMulVec a b * QR) i j
      = if i = 0 ∧ j = 0 then Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b) else 0 := by
    intro i j
    rw [h1, rot_vec QL hQL a _ haq i, rot_vec QR hQR b _ hbq j]
    by_cases hi : i = 0 <;> by_cases hj : j = 0 <;> simp [hi, hj]
  have part2 : ∀ i j, ((SignType.sign ((QLᵀ * vecMulVec a b * QR) i j) : SignType) : ℝ)
      = if i = 0 ∧ j = 0 then 1 else 0 := by
    intro i j
    rw [part1]
    by_cases h : i = 0 ∧ j = 0
    · simp [h, sign_pos (mul_pos sa sb)]
    · simp [h]
  refine ⟨part1, part2, fun i j => ?_⟩
  have hM : (Matrix.of fun k l => ((SignType.sign ((QLᵀ * vecMulVec a b * QR) k l) : SignType) : ℝ))
      = Matrix.of (fun k l => if k = 0 ∧ l = 0 then (1 : ℝ) else 0) := by
    ext k l
    simp only [Matrix.of_apply]
    exact part2 k l
  rw [hM, ← hL i, ← hR j]
  simp [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, ite_and, mul_ite, ite_mul]

theorem rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one_holds :
    rotated_rank_one_own_eigenbasis_sign_step_is_unit_rank_one :=
  fun m n a b ha hb QL QR hQL hQR hL hR G hG =>
    (rotated_rank_one_identity_holds.1 m n a b ha hb QL QR hQL hQR hL hR G hG).2.2

/-! ### SOAP's damping on a rank-one gradient (two-sided and one-sided) -/

theorem rotated_damping_scaling_holds : rotated_damping_scaling := by
  intro N α β fo fi hN
  have h : ∀ f x : ℝ, Real.sqrt (N ^ f * (N ^ x) ^ 2) = N ^ (f / 2 + x) := by
    intro f x
    rw [rpow_sq_eq hN, ← Real.rpow_add hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
    congr 1; ring
  rw [h, h, ← Real.rpow_add hN]
  congr 1; ring

theorem rotated_damping_identity_holds : rotated_damping_identity := by
  refine ⟨?_, ?_, ?_⟩
  rotate_left
  · -- while the bases are fixed: every slot's Adam step obeys `adam_step_bound`; orthogonal bases keep the Frobenius norm
    intro b1 b2 ε hb1 hb1' hb2 hb2' hK hε m n G Mo V hM0 hV0 QL QR hL hR hMo hV k
    set M : ℕ → Matrix (Fin m) (Fin n) ℝ := fun t => QLᵀ * Mo t * QR with hMdef
    have hM0' : M 0 = 0 := by simp [hMdef, hM0]
    have hM : ∀ t i j, M (t + 1) i j = b1 * M t i j + (1 - b1) * (QLᵀ * G t * QR) i j := by
      intro t i j
      have : M (t + 1) = b1 • M t + (1 - b1) • (QLᵀ * G t * QR) := by
        simp only [hMdef, hMo t, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul]
      rw [this]
      simp
    rw [AttnCalc.frob_rot QL QR _ hL hR]
    have hB := adam_step_bound_identity_holds.1 b1 b2 ε hb1 hb1' hb2 hb2' hK hε
    have hcell : ∀ a c, ((M (k + 1) a c / (1 - b1 ^ (k + 1)))
        / (Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) + ε)) ^ 2
        ≤ ((1 - b1) / (1 - b1 ^ (k + 1)) * Real.sqrt ((1 - b2 ^ (k + 1)) / (1 - b2))
            * ∑ l ∈ Finset.range (k + 1), (b1 / Real.sqrt b2) ^ l) ^ 2 := by
      intro a c
      have h := hB (fun t => (QLᵀ * G t * QR) a c) (fun t => M t a c) (fun t => V t a c) (by simp [hM0'])
        (by simp [hV0]) (fun t => hM t a c) (fun t => hV t a c) k
      have hden : 0 ≤ Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) + ε :=
        add_nonneg (Real.sqrt_nonneg _) hε
      rw [← sq_abs, abs_div, abs_of_nonneg hden]
      exact pow_le_pow_left₀ (by positivity) h 2
    refine (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hcell i j).trans (le_of_eq ?_)
    simp [Finset.sum_const]
    ring
  · -- b1 = 0, bases changing every step: m is the current gradient and v ≥ (1 - b2) R² in the current bases
    intro b2 ε hb2 hb2' hε m n G V hV0 QL QR hL hR hV k
    rw [AttnCalc.frob_rot (QL k) (QR k) _ (hL k) (hR k)]
    have hden : 0 < 1 - b2 ^ (k + 1) := AttnCalc2.one_sub_pow_pos b2 hb2 hb2' k
    have h1b : 0 < 1 - b2 := by linarith
    have hVnn : ∀ t a c, 0 ≤ V t a c := by
      intro t a c
      induction t with
      | zero => simp [hV0]
      | succ t ih =>
        rw [hV t a c]
        exact add_nonneg (mul_nonneg hb2 ih) (mul_nonneg h1b.le (sq_nonneg _))
    have hcell : ∀ a c, (((QL k)ᵀ * G k * QR k) a c
          / (Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) + ε)) ^ 2 ≤ (1 - b2 ^ (k + 1)) / (1 - b2) := by
      intro a c
      set x := ((QL k)ᵀ * G k * QR k) a c with hx
      have hlow : (1 - b2) * x ^ 2 ≤ V (k + 1) a c := by
        rw [hV k a c]
        have := mul_nonneg hb2 (hVnn k a c)
        linarith
      by_cases hx0 : x = 0
      · rw [hx0, zero_div, sq, mul_zero]
        exact div_nonneg hden.le h1b.le
      · have hxpos : 0 < x ^ 2 := by positivity
        have hvpos : 0 < V (k + 1) a c := lt_of_lt_of_le (mul_pos h1b hxpos) hlow
        set s := Real.sqrt (V (k + 1) a c / (1 - b2 ^ (k + 1))) with hs
        have hspos : 0 < s := Real.sqrt_pos.mpr (div_pos hvpos hden)
        have hd : 0 < s + ε := by linarith
        have hs2 : s ^ 2 = V (k + 1) a c / (1 - b2 ^ (k + 1)) := Real.sq_sqrt (div_pos hvpos hden).le
        have h1 : s ^ 2 ≤ (s + ε) ^ 2 := pow_le_pow_left₀ hspos.le (le_add_of_nonneg_right hε) 2
        rw [hs2, div_le_iff₀ hden] at h1
        rw [div_pow, div_le_div_iff₀ (pow_pos hd 2) h1b]
        nlinarith
    refine (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hcell i j).trans (le_of_eq ?_)
    simp [Finset.sum_const]
    ring
  intro m n a b ha hb ε hε QL QR hQL hQR hL hR G hG
  obtain ⟨part1, -, -⟩ := rotated_rank_one_identity_holds.1 m n a b ha hb QL QR hQL hQR hL hR G hG
  subst hG
  have sa : 0 < Real.sqrt (a ⬝ᵥ a) := by
    refine Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) ?_)
    exact Ne.symm fun h => ha (dotProduct_self_eq_zero.mp h)
  have sb : 0 < Real.sqrt (b ⬝ᵥ b) := by
    refine Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun i _ => mul_self_nonneg _) ?_)
    exact Ne.symm fun h => hb (dotProduct_self_eq_zero.mp h)
  have haq : ∀ k, a k = Real.sqrt (a ⬝ᵥ a) * QL k 0 := by
    intro k; rw [hL k]; field_simp
  refine ⟨fun i j => ?_, fun i j => ?_⟩
  · -- two-sided: the damped Adam ratio on the single rotated entry |a||b|
    have hM : (Matrix.of fun k l => (QLᵀ * vecMulVec a b * QR) k l
          / (Real.sqrt ((QLᵀ * vecMulVec a b * QR) k l ^ 2) + ε))
        = Matrix.of (fun k l => if k = 0 ∧ l = 0 then
            Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b) / (Real.sqrt (a ⬝ᵥ a) * Real.sqrt (b ⬝ᵥ b) + ε)
          else 0) := by
      ext k l
      simp only [Matrix.of_apply, part1]
      split_ifs
      · rw [Real.sqrt_sq (by positivity)]
      · simp
    rw [hM, ← hL i, ← hR j]
    simp [Matrix.mul_apply, Matrix.transpose_apply, Matrix.of_apply, ite_and, mul_ite, ite_mul]
    ring
  · -- one-sided (left): the rotated gradient is the single row |a| b
    have hrot : ∀ k l, (QLᵀ * vecMulVec a b) k l = (if k = 0 then Real.sqrt (a ⬝ᵥ a) else 0) * b l := by
      intro k l
      rw [Matrix.mul_vecMulVec, Matrix.vecMulVec_apply, ← rot_vec QL hQL a _ haq k]
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    have hM : (Matrix.of fun k l => (QLᵀ * vecMulVec a b) k l
          / (Real.sqrt ((QLᵀ * vecMulVec a b) k l ^ 2) + ε))
        = Matrix.of (fun k l => if k = 0 then
            Real.sqrt (a ⬝ᵥ a) * b l / (Real.sqrt (a ⬝ᵥ a) * |b l| + ε) else 0) := by
      ext k l
      simp only [Matrix.of_apply, hrot]
      split_ifs
      · rw [Real.sqrt_sq_eq_abs, abs_mul, abs_of_pos sa]
      · simp
    rw [hM, ← hL i]
    simp [Matrix.mul_apply, Matrix.of_apply, mul_ite]

end TensorEngine
