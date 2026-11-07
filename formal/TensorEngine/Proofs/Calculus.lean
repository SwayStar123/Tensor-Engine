/- Proofs of the generated claim statements of area Calculus (`TensorEngine/Generated/Calculus.lean`, generated
   from `tensor_engine/claims/calculus.py`). One `<claim>_identity_holds` (and `<claim>_scaling_holds`
   when the claim has an exponent reading) per claim; `TensorEngine/Axioms/Calculus.lean` checks they use no
   `sorry`. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Basic.Real.Sign
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Generated.Calculus
import TensorEngine.Proofs.Calculus.AdamExecuted
import TensorEngine.Proofs.AttnCalc.NewtonSchulz
import TensorEngine.Proofs.AttnCalc.Rotated

open MeasureTheory ProbabilityTheory

namespace TensorEngine

open Ops Matrix Polynomial


/-- For a self-adjoint `A` with `A * A = lam • A`, `lam ≠ 0`, `cfc f A` is affine in `A`. -/
lemma cfc_of_quadratic {m : ℕ} [Nonempty (Fin m)] (A : Matrix (Fin m) (Fin m) ℝ) (hA : IsSelfAdjoint A)
    (lam : ℝ) (hlam : lam ≠ 0) (hq : A * A = lam • A) (f : ℝ → ℝ) :
    cfc f A = f 0 • (1 : Matrix (Fin m) (Fin m) ℝ) + ((f lam - f 0) / lam) • A := by
  have hspec : ∀ x ∈ spectrum ℝ A, x * (x - lam) = 0 := by
    intro x hx
    have h := spectrum.subset_polynomial_aeval A (X * (X - C lam) : ℝ[X]) ⟨x, hx, rfl⟩
    have hz : aeval A (X * (X - C lam) : ℝ[X]) = 0 := by
      simp [hq, mul_sub, Algebra.algebraMap_eq_smul_one]
    rw [hz, spectrum.zero_eq] at h
    simpa using h
  set q : ℝ[X] := C (f 0) + C ((f lam - f 0) / lam) * X with hqdef
  have hcongr : cfc f A = cfc (fun x => q.eval x) A := by
    apply cfc_congr'
    intro x hx
    have h := hspec x hx
    rcases mul_eq_zero.mp h with h0 | h1
    · subst h0; simp [hqdef]
    · have : x = lam := by linarith
      subst this
      simp [hqdef]
      field_simp
      ring
  have hpoly := cfc_polynomial q A hA
  rw [hcongr, hpoly]
  simp [hqdef, Algebra.algebraMap_eq_smul_one]


/-- `(a bᵀ)(b aᵀ) = |b|² a aᵀ` and `(a bᵀ)(b aᵀ)(a bᵀ) = |a|²|b|² a bᵀ`. -/
lemma gram_rank_one {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    vecMulVec a b * (vecMulVec a b)ᵀ = vecMulVec a ((b ⬝ᵥ b) • a) := by
  rw [Matrix.transpose_vecMulVec, Matrix.vecMulVec_mul_vecMulVec]

lemma gram_mul_self {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    (vecMulVec a b * (vecMulVec a b)ᵀ) * (vecMulVec a b * (vecMulVec a b)ᵀ)
      = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • (vecMulVec a b * (vecMulVec a b)ᵀ) := by
  rw [gram_rank_one, Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
  ext i j
  simp [Matrix.vecMulVec_apply, smul_eq_mul]
  ring

lemma gram_mul_G {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    (vecMulVec a b * (vecMulVec a b)ᵀ) * vecMulVec a b = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  rw [gram_rank_one, Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
  ext i j
  simp [Matrix.vecMulVec_apply, smul_eq_mul]
  ring


lemma frob_rank_one {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) :
    ∑ i, ∑ j, (vecMulVec a b i j) ^ 2 = (a ⬝ᵥ a) * (b ⬝ᵥ b) := by
  simp only [vecMulVec_apply, dotProduct, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

lemma cfc_gram_apply {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (f : ℝ → ℝ) :
    cfc f (vecMulVec a b * (vecMulVec a b)ᵀ) * vecMulVec a b = f ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  have hsa : a ⬝ᵥ a ≠ 0 := fun h => ha (dotProduct_self_eq_zero.mp h)
  have hsb : b ⬝ᵥ b ≠ 0 := fun h => hb (dotProduct_self_eq_zero.mp h)
  have : Nonempty (Fin m) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact ha (Subsingleton.elim _ _)
  have hsa' : IsSelfAdjoint (vecMulVec a b * (vecMulVec a b)ᵀ) := by
    show star _ = _
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_mul,
      Matrix.transpose_transpose]
  rw [cfc_of_quadratic _ hsa' _ (mul_ne_zero hsa hsb) (gram_mul_self a b), Matrix.add_mul, Matrix.smul_mul,
    Matrix.smul_mul, Matrix.one_mul, gram_mul_G, smul_smul]
  rw [← add_smul]
  congr 1
  field_simp
  ring


lemma cfc_gram_apply_right {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) (ha : a ≠ 0) (hb : b ≠ 0) (f : ℝ → ℝ) :
    vecMulVec a b * cfc f ((vecMulVec a b)ᵀ * vecMulVec a b) = f ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
  have hsa : a ⬝ᵥ a ≠ 0 := fun h => ha (dotProduct_self_eq_zero.mp h)
  have hsb : b ⬝ᵥ b ≠ 0 := fun h => hb (dotProduct_self_eq_zero.mp h)
  have : Nonempty (Fin n) := by
    by_contra h
    rw [not_nonempty_iff] at h
    exact hb (Subsingleton.elim _ _)
  have hT : (vecMulVec a b)ᵀ * vecMulVec a b = vecMulVec b a * (vecMulVec b a)ᵀ := by
    rw [Matrix.transpose_vecMulVec, Matrix.transpose_vecMulVec]
  have hsa' : IsSelfAdjoint (vecMulVec b a * (vecMulVec b a)ᵀ) := by
    show star _ = _
    rw [Matrix.star_eq_conjTranspose, Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_mul,
      Matrix.transpose_transpose]
  have hGA : vecMulVec a b * (vecMulVec b a * (vecMulVec b a)ᵀ)
      = ((a ⬝ᵥ a) * (b ⬝ᵥ b)) • vecMulVec a b := by
    rw [Matrix.transpose_vecMulVec, ← Matrix.mul_assoc, Matrix.vecMulVec_mul_vecMulVec,
      Matrix.vecMulVec_mul_vecMulVec, smul_dotProduct, smul_eq_mul]
    ext i j
    simp [Matrix.vecMulVec_apply, smul_eq_mul]
    ring
  rw [hT, cfc_of_quadratic _ hsa' ((b ⬝ᵥ b) * (a ⬝ᵥ a)) (mul_ne_zero hsb hsa) (gram_mul_self b a),
    Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, Matrix.mul_one, hGA, smul_smul]
  rw [mul_comm (b ⬝ᵥ b) (a ⬝ᵥ a), ← add_smul]
  congr 1
  field_simp
  ring


/-! ### Frobenius norms -/

theorem rank_one_frobenius_identity_holds : rank_one_frobenius_identity := by
  intro m n a b α β ha hb
  simp only [Matrix.vecMulVec_apply, mul_pow]
  rw [← Finset.sum_mul_sum, ha, hb]
  ring

theorem rank_one_frobenius_scaling_holds : rank_one_frobenius_scaling := by
  intro N g fi fo hN
  rw [rpow_sq_eq hN, ← Real.rpow_add hN, ← Real.rpow_add hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring

/-! ### Semi-orthogonal matrices -/

/-- `‖U diag(σ) Vᵀ‖_F² = Σ σ_k²` for `U`, `V` with orthonormal columns. -/
lemma frob_sq_semi {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (σ : Fin r → ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    ∑ i, ∑ j, (U * diagonal σ * Vᵀ) i j ^ 2 = ∑ k, σ k ^ 2 := by
  set Q := U * diagonal σ * Vᵀ with hQ
  have h1 : ∑ i, ∑ j, Q i j ^ 2 = trace (Q * Qᵀ) := by
    simp [Matrix.trace, Matrix.mul_apply, sq]
  have h2 : Q * Qᵀ = U * (diagonal σ * diagonal σ) * Uᵀ := by
    have : Q * Qᵀ = U * diagonal σ * (Vᵀ * V) * diagonal σ * Uᵀ := by
      rw [hQ, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.diagonal_transpose,
        Matrix.transpose_transpose]
      simp only [Matrix.mul_assoc]
    rw [this, hV, Matrix.mul_one, Matrix.mul_assoc U, Matrix.mul_assoc U, Matrix.mul_assoc]
  have h3 : trace (U * (diagonal σ * diagonal σ) * Uᵀ) = trace (diagonal σ * diagonal σ) := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc (diagonal σ * diagonal σ) Uᵀ U, hU, Matrix.mul_one]
  rw [h1, h2, h3, Matrix.diagonal_mul_diagonal, Matrix.trace_diagonal]
  exact Finset.sum_congr rfl fun k _ => by ring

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

/-- `‖A y‖² = ‖y‖²` for `A` with orthonormal columns. -/
lemma sum_sq_mulVec_semi {m r : ℕ} (A : Matrix (Fin m) (Fin r) ℝ) (hA : Aᵀ * A = 1) (y : Fin r → ℝ) :
    ∑ i, (A.mulVec y i) ^ 2 = ∑ k, y k ^ 2 := by
  have h : ∑ i, (A.mulVec y i) ^ 2 = (A.mulVec y) ⬝ᵥ (A.mulVec y) := by simp [dotProduct, sq]
  have h2 : ∑ k, y k ^ 2 = y ⬝ᵥ y := by simp [dotProduct, sq]
  rw [h, h2, Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hA,
    Matrix.one_mulVec]

/-- Bessel: `‖Vᵀ x‖² ≤ ‖x‖²` for `V` with orthonormal columns. -/
lemma sum_sq_transpose_mulVec_le {n r : ℕ} (V : Matrix (Fin n) (Fin r) ℝ) (hV : Vᵀ * V = 1)
    (x : Fin n → ℝ) : ∑ k, (Vᵀ.mulVec x k) ^ 2 ≤ ∑ j, x j ^ 2 := by
  set z := Vᵀ.mulVec x with hz
  have h1 : ∑ j, x j * (V.mulVec z j) = ∑ k, z k ^ 2 := by
    have : x ⬝ᵥ V.mulVec z = z ⬝ᵥ z := by
      rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose]
    simpa [dotProduct, sq] using this
  have h2 := sum_sq_mulVec_semi V hV z
  have h3 : 0 ≤ ∑ j, (x j - V.mulVec z j) ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have h4 : ∑ j, (x j - V.mulVec z j) ^ 2
      = ∑ j, x j ^ 2 - 2 * ∑ j, x j * (V.mulVec z j) + ∑ j, (V.mulVec z j) ^ 2 := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  linarith

/-- Hölder for the spectral ball of radius `c`: `⟨U diag s Vᵀ, D⟩ ≤ c Σ s` when `‖D x‖ ≤ c ‖x‖`. -/
lemma spectral_holder {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (s : Fin r → ℝ) (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (hs : ∀ k, 0 ≤ s k) (hc : 0 ≤ c)
    (D : Matrix (Fin m) (Fin n) ℝ)
    (hD : ∀ x : Fin n → ℝ, ∑ i, (D.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2) :
    ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * D i j ≤ c * ∑ k, s k := by
  have hent : ∀ i j, (U * diagonal s * Vᵀ) i j = ∑ k, s k * (U i k * V j k) := fun i j => by
    rw [Matrix.mul_apply]
    refine Finset.sum_congr rfl fun k _ => ?_
    simp [Matrix.mul_diagonal]
    ring
  have hcol : ∀ (A : Matrix (Fin m) (Fin r) ℝ) (k : Fin r), Aᵀ * A = 1 → ∑ i, A i k ^ 2 = 1 := by
    intro A k hA
    have := congrFun (congrFun hA k) k
    simpa [Matrix.mul_apply, sq] using this
  have hcolV : ∀ k, ∑ j, V j k ^ 2 = 1 := fun k => by
    have := congrFun (congrFun hV k) k
    simpa [Matrix.mul_apply, sq] using this
  have key : ∀ k, ∑ i, U i k * (D.mulVec (fun j => V j k)) i ≤ c := by
    intro k
    have hw' : ∑ i, (D.mulVec (fun j => V j k) i) ^ 2 ≤ c ^ 2 := by
      simpa [hcolV k] using hD (fun j => V j k)
    have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => U i k) (fun i => D.mulVec (fun j => V j k) i)
    rw [hcol U k hU, one_mul] at cs
    exact (abs_le_of_sq_le_sq' (cs.trans hw') hc).2
  calc ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * D i j
      = ∑ k, s k * ∑ i, U i k * (D.mulVec (fun j => V j k)) i := by
        simp only [hent, Finset.sum_mul]
        calc ∑ i, ∑ j, ∑ k, s k * (U i k * V j k) * D i j
            = ∑ i, ∑ k, ∑ j, s k * (U i k * V j k) * D i j :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = ∑ k, ∑ i, ∑ j, s k * (U i k * V j k) * D i j := Finset.sum_comm
          _ = _ := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
            exact Finset.sum_congr rfl fun j _ => by ring
    _ ≤ ∑ k, s k * c := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (key k) (hs k)
    _ = c * ∑ k, s k := by rw [← Finset.sum_mul, mul_comm]

/-- Spectral LMO: attains the nuclear norm at radius `c`. -/
lemma pair_spectral {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (s : Fin r → ℝ) (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) :
    ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (c • (U * Vᵀ)) i j = c * ∑ k, s k := by
  simp only [Matrix.smul_apply, smul_eq_mul]
  have h1 : ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (c * (U * Vᵀ) i j)
      = c * ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (U * Vᵀ) i j := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h2 : ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (U * Vᵀ) i j
      = trace ((U * diagonal s * Vᵀ) * (U * Vᵀ)ᵀ) := by
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have h3 : (U * diagonal s * Vᵀ) * (U * Vᵀ)ᵀ = U * diagonal s * Uᵀ := by
    rw [Matrix.transpose_mul, Matrix.transpose_transpose]
    calc U * diagonal s * Vᵀ * (V * Uᵀ) = U * diagonal s * (Vᵀ * V) * Uᵀ := by
          simp only [Matrix.mul_assoc]
      _ = _ := by rw [hV, Matrix.mul_one]
  rw [h1, h2, h3, Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc, hU, Matrix.mul_one,
    Matrix.trace_diagonal]

lemma op_spectral_le {m n r : ℕ} (U : Matrix (Fin m) (Fin r) ℝ) (V : Matrix (Fin n) (Fin r) ℝ)
    (c : ℝ) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1) (x : Fin n → ℝ) :
    ∑ i, ((c • (U * Vᵀ)).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2 := by
  simp only [Matrix.smul_mulVec, ← Matrix.mulVec_mulVec, Pi.smul_apply, smul_eq_mul, mul_pow]
  rw [← Finset.mul_sum, sum_sq_mulVec_semi U hU]
  exact mul_le_mul_of_nonneg_left (sum_sq_transpose_mulVec_le V hV x) (sq_nonneg c)


theorem dual_step_identity_holds : dual_step_identity := by
  intro m n r U V s hm hn hU hV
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

theorem dual_step_scaling_holds : dual_step_scaling := by
  intro N fo fi hN
  rw [← Real.rpow_sub hN, Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring

/-- `‖M x‖² ≤ ‖M‖_F² ‖x‖²` (Cauchy-Schwarz on each row). -/
lemma sum_sq_mulVec_le_frob {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ) :
    ∑ i, (M.mulVec x i) ^ 2 ≤ (∑ i, ∑ j, M i j ^ 2) * ∑ j, x j ^ 2 := by
  rw [Finset.sum_mul]
  exact Finset.sum_le_sum fun i _ => by
    simpa [Matrix.mulVec, dotProduct] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => M i j) x

/-- `∑ over k indices of a bound a²` is `(√k a)²`. -/
lemma sum_le_sqrt_mul_sq {k : ℕ} (f : Fin k → ℝ) (a : ℝ) (h : ∀ i, f i ≤ a ^ 2) :
    ∑ i, f i ≤ (Real.sqrt k * a) ^ 2 := by
  rw [mul_pow, Real.sq_sqrt (Nat.cast_nonneg k)]
  calc ∑ i, f i ≤ ∑ _i : Fin k, a ^ 2 := Finset.sum_le_sum fun i _ => h i
    _ = k * a ^ 2 := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]

/-- The pairing over the columns of a matrix supported on `e`'s range is the pairing of the restrictions. -/
lemma pair_restrict {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (G X : Matrix (Fin m) (Fin n) ℝ) (hG : ∀ i j, j ∉ Set.range e → G i j = 0) :
    ∑ i, ∑ j, G i j * X i j
      = ∑ i, ∑ j', (G.submatrix id e) i j' * (X.submatrix id e) i j' := by
  refine Finset.sum_congr rfl fun i _ => ?_
  symm
  exact Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hG i j hj, zero_mul]) (fun j' => rfl)

lemma sum_parts {K m n : ℕ} (w : Fin K → ℕ) (e : ∀ k, Fin (w k) → Fin n)
    (he : ∀ k, Function.Injective (e k)) (G : Fin K → Matrix (Fin m) (Fin n) ℝ)
    (nrm : ∀ k, Matrix (Fin m) (Fin (w k)) ℝ → ℝ) (d : Fin K → ℝ) (X : Matrix (Fin m) (Fin n) ℝ)
    (hG : ∀ k i j, j ∉ Set.range (e k) → G k i j = 0)
    (hd : ∀ k (Z : Matrix (Fin m) (Fin (w k)) ℝ), nrm k Z ≤ 1 →
      ∑ i, ∑ j, ((G k).submatrix id (e k)) i j * Z i j ≤ d k)
    (hX : ∀ k, nrm k (X.submatrix id (e k)) ≤ 1) :
    ∑ i, ∑ j, (∑ k, G k i j) * X i j ≤ ∑ k, d k := by
  calc ∑ i, ∑ j, (∑ k, G k i j) * X i j = ∑ k, ∑ i, ∑ j, G k i j * X i j := by
        simp only [Finset.sum_mul]
        calc ∑ i, ∑ j, ∑ k, G k i j * X i j = ∑ i, ∑ k, ∑ j, G k i j * X i j :=
              Finset.sum_congr rfl fun i _ => Finset.sum_comm
          _ = _ := Finset.sum_comm
    _ ≤ ∑ k, d k := Finset.sum_le_sum fun k _ => by
        rw [pair_restrict (e k) (he k) (G k) X (hG k)]
        exact hd k _ (hX k)

/-- Cauchy-Schwarz at a scale: `a ‖d‖ ≤ 1` gives `⟨h, d⟩ ≤ ‖h‖ / a`. -/
lemma dot_le_scaled {k : ℕ} (h d : Fin k → ℝ) (a : ℝ) (ha : 0 < a) (hd : a ^ 2 * ∑ i, d i ^ 2 ≤ 1) :
    ∑ i, h i * d i ≤ Real.sqrt (∑ i, h i ^ 2) / a := by
  refine (Real.sum_mul_le_sqrt_mul_sqrt Finset.univ h d).trans ?_
  rw [le_div_iff₀ ha, mul_assoc, mul_comm _ a]
  refine mul_le_of_le_one_right (Real.sqrt_nonneg _) ?_
  rw [← Real.sqrt_sq ha.le, ← Real.sqrt_mul (sq_nonneg _), Real.sqrt_le_one]
  exact hd

lemma pair_le_cols {m n : ℕ} (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (ha : 0 < a)
    (hD : ∀ j, a ^ 2 * ∑ i, D i j ^ 2 ≤ 1) :
    ∑ i, ∑ j, H i j * D i j ≤ (∑ j, Real.sqrt (∑ i, H i j ^ 2)) / a := by
  rw [Finset.sum_comm, Finset.sum_div]
  exact Finset.sum_le_sum fun j _ => dot_le_scaled (fun i => H i j) (fun i => D i j) a ha (hD j)

lemma pair_le_rows {m n : ℕ} (H D : Matrix (Fin m) (Fin n) ℝ) (a : ℝ) (ha : 0 < a)
    (hD : ∀ i, a ^ 2 * ∑ j, D i j ^ 2 ≤ 1) :
    ∑ i, ∑ j, H i j * D i j ≤ (∑ i, Real.sqrt (∑ j, H i j ^ 2)) / a := by
  rw [Finset.sum_div]
  exact Finset.sum_le_sum fun i _ => dot_le_scaled (fun j => H i j) (fun j => D i j) a ha (hD i)

/-- The rescaled step: in `P` (a set closed under nonnegative scaling: all matrices, or a tangent space), in every
ball, and, for `D` a `(1 - γ)`-maximiser over `P` in its own ball, within `max 1 C` of that (`C ≤ 1`: no loss). -/
lemma max_norm_rescale {K m n : ℕ} (nrm : Fin K → Matrix (Fin m) (Fin n) ℝ → ℝ) (k : Fin K) (C γ : ℝ)
    (G D : Matrix (Fin m) (Fin n) ℝ) (P : Matrix (Fin m) (Fin n) ℝ → Prop)
    (hP : ∀ (t : ℝ) X, P X → 0 ≤ t → P (t • X))
    (hhom : ∀ j (t : ℝ) X, 0 ≤ t → nrm j (t • X) = t * nrm j X) (hnn : ∀ j X, 0 ≤ nrm j X)
    (hPD : P D) (hk : nrm k D ≤ 1)
    (hopt : ∀ X, P X → nrm k X ≤ 1 → (1 - γ) * ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j)
    (hC : ∀ j X, P X → nrm j X ≤ C * nrm k X) (s : ℝ)
    (hs : s = max 1 (Finset.univ.sup' ⟨k, Finset.mem_univ k⟩ fun j => nrm j D)) :
    P (s⁻¹ • D) ∧ (∀ j, nrm j (s⁻¹ • D) ≤ 1) ∧
    (∀ X, P X → (∀ j, nrm j X ≤ 1) →
      (1 - γ) * (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ ∑ i, ∑ j, G i j * (s⁻¹ • D) i j) ∧
    (C ≤ 1 → s = 1 ∧ (∀ j, nrm j D ≤ 1) ∧
      ∀ X, P X → (∀ j, nrm j X ≤ 1) → (1 - γ) * ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j) := by
  have hspos : 0 < s := by rw [hs]; exact lt_of_lt_of_le one_pos (le_max_left _ _)
  have hjD : ∀ j, nrm j D ≤ C * nrm k D := fun j => hC j D hPD
  have hCk : C * nrm k D ≤ max 1 C := by
    rcases le_or_gt 0 C with h | h
    · exact (mul_le_of_le_one_right h hk).trans (le_max_right _ _)
    · exact (mul_nonpos_of_nonpos_of_nonneg h.le (hnn k D) |>.trans (by norm_num)).trans (le_max_left _ _)
  have hsM : s ≤ max 1 C := by
    rw [hs]
    exact max_le (le_max_left _ _) (Finset.sup'_le _ _ fun j _ => (hjD j).trans hCk)
  have hsup : ∀ j, nrm j D ≤ s := fun j => by
    rw [hs]; exact (Finset.le_sup' (fun j => nrm j D) (Finset.mem_univ j)).trans (le_max_right _ _)
  refine ⟨hP _ D hPD (inv_nonneg.2 hspos.le), fun j => ?_, fun X hXP hX => ?_, fun hC1 => ?_⟩
  · rw [hhom j _ D (inv_nonneg.2 hspos.le)]
    calc s⁻¹ * nrm j D ≤ s⁻¹ * s := mul_le_mul_of_nonneg_left (hsup j) (inv_nonneg.2 hspos.le)
      _ = 1 := inv_mul_cancel₀ hspos.ne'
  · have hMpos : 0 < max 1 C := lt_of_lt_of_le one_pos (le_max_left _ _)
    have hv : 0 ≤ ∑ i, ∑ j, G i j * D i j := by
      have h0 := hopt 0 (by simpa using hP 0 D hPD le_rfl) (by
        have := hhom k 0 D le_rfl
        rw [zero_smul, zero_mul] at this
        rw [this]; exact zero_le_one)
      simpa using h0
    have hx := hopt X hXP (hX k)
    have e : ∑ i, ∑ j, G i j * (s⁻¹ • D) i j = s⁻¹ * ∑ i, ∑ j, G i j * D i j := by
      simp only [Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
    rw [e, ← div_eq_inv_mul]
    calc (1 - γ) * (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ (∑ i, ∑ j, G i j * D i j) / max 1 C :=
          div_le_div_of_nonneg_right hx hMpos.le
      _ ≤ (∑ i, ∑ j, G i j * D i j) / s := div_le_div_of_nonneg_left hv hspos hsM
  · have hD1 : ∀ j, nrm j D ≤ 1 := fun j => by
      refine (hjD j).trans ?_
      rcases le_or_gt 0 C with h | h
      · exact (mul_le_of_le_one_right h hk).trans hC1
      · exact (mul_nonpos_of_nonpos_of_nonneg h.le (hnn k D)).trans zero_le_one
    refine ⟨?_, hD1, fun X hXP hX => hopt X hXP (hX k)⟩
    rw [hs]
    exact max_eq_left (Finset.sup'_le _ _ fun j _ => hD1 j)

/-- The case `P = True`, `γ = 0` of `max_norm_rescale`: the plain step of an exact maximiser. -/
example {K m n : ℕ} (nrm : Fin K → Matrix (Fin m) (Fin n) ℝ → ℝ) (k : Fin K) (C : ℝ) (G D : Matrix (Fin m) (Fin n) ℝ)
    (hhom : ∀ j (t : ℝ) X, 0 ≤ t → nrm j (t • X) = t * nrm j X) (hnn : ∀ j X, 0 ≤ nrm j X) (hk : nrm k D ≤ 1)
    (hopt : ∀ X, nrm k X ≤ 1 → ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j)
    (hC : ∀ j X, nrm j X ≤ C * nrm k X) (s : ℝ)
    (hs : s = max 1 (Finset.univ.sup' ⟨k, Finset.mem_univ k⟩ fun j => nrm j D)) :
    (∀ j, nrm j (s⁻¹ • D) ≤ 1) ∧
    (∀ X, (∀ j, nrm j X ≤ 1) → (∑ i, ∑ j, G i j * X i j) / max 1 C ≤ ∑ i, ∑ j, G i j * (s⁻¹ • D) i j) ∧
    (C ≤ 1 → s = 1 ∧ (∀ j, nrm j D ≤ 1) ∧
      ∀ X, (∀ j, nrm j X ≤ 1) → ∑ i, ∑ j, G i j * X i j ≤ ∑ i, ∑ j, G i j * D i j) := by
  obtain ⟨_, h1, h2, h3⟩ := max_norm_rescale nrm k C 0 G D (fun _ => True) (fun _ _ _ _ => trivial) hhom hnn
    trivial hk (fun X _ hX => by simpa using hopt X hX) (fun j X _ => hC j X) s hs
  refine ⟨h1, fun X hX => by simpa using h2 X trivial hX, fun h => ?_⟩
  obtain ⟨e, d, o⟩ := h3 h
  exact ⟨e, d, fun X hX => by simpa using o X trivial hX⟩

lemma pair_le_rows_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hB : ∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ i, Real.sqrt (∑ j, X i j ^ 2) := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  have hX : 0 ≤ ∑ j, X i j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
  have cs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun j => X i j) (fun j => B i j)
  calc ∑ j, X i j * B i j ≤ |∑ j, X i j * B i j| := le_abs_self _
    _ = Real.sqrt ((∑ j, X i j * B i j) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt ((∑ j, X i j ^ 2) * r ^ 2) :=
        Real.sqrt_le_sqrt (cs.trans (mul_le_mul_of_nonneg_left (hB i) hX))
    _ = r * Real.sqrt (∑ j, X i j ^ 2) := by
        rw [Real.sqrt_mul hX, Real.sqrt_sq hr, mul_comm]

/-- A vector's damped normalisation: its pairing and its norm. -/
lemma damped_vec {k : ℕ} (f : Fin k → ℝ) (r eps : ℝ) (heps : 0 ≤ eps) :
    ∑ j, f j * (r * (f j / (Real.sqrt (∑ j', f j' ^ 2) + eps)))
        = r * (Real.sqrt (∑ j, f j ^ 2) ^ 2 / (Real.sqrt (∑ j, f j ^ 2) + eps)) ∧
      ∑ j, (r * (f j / (Real.sqrt (∑ j', f j' ^ 2) + eps))) ^ 2 ≤ r ^ 2 := by
  set N := Real.sqrt (∑ j, f j ^ 2)
  have hN0 : 0 ≤ N := Real.sqrt_nonneg _
  have hsq : N ^ 2 = ∑ j, f j ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
  constructor
  · have : ∑ j, f j * (r * (f j / (N + eps))) = r / (N + eps) * ∑ j, f j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [this, ← hsq]
    ring
  · have : ∑ j, (r * (f j / (N + eps))) ^ 2 = r ^ 2 * (N ^ 2 / (N + eps) ^ 2) := by
      rw [hsq, Finset.sum_div, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by rw [mul_pow, div_pow]
    rw [this]
    refine mul_le_of_le_one_right (sq_nonneg r) (div_le_one_of_le₀ ?_ (sq_nonneg _))
    exact pow_le_pow_left₀ hN0 (by linarith) 2

/-- A damped line's share: `N² / (N + eps) = N - eps · N / (N + eps)`, and `0 ≤ eps · N / (N + eps) ≤ N`. -/
lemma damped_share (N eps : ℝ) (hN : 0 ≤ N) (heps : 0 ≤ eps) :
    N ^ 2 / (N + eps) = N - eps * (N / (N + eps)) ∧ 0 ≤ eps * (N / (N + eps)) ∧ eps * (N / (N + eps)) ≤ N := by
  have e : N ^ 2 / (N + eps) = N - eps * (N / (N + eps)) := by
    rcases (add_nonneg hN heps).eq_or_lt with h | h
    · have hN0 : N = 0 := by linarith
      simp [hN0]
    · field_simp
      ring
  refine ⟨e, by positivity, ?_⟩
  have : 0 ≤ N ^ 2 / (N + eps) := by positivity
  linarith

/-- The own step of a row ball damped by `eps`: in the ball, `⟨X, L⟩ = (1 - γ) r Σ N_i` exactly, a
`(1 - γ)`-maximiser over the ball, `γ ≤ k eps / Σ N_i` (`k` nonzero rows) and `γ ≤ eps / (μ + eps)` when every
nonzero row has norm at least `μ`, with the maximiser at that bound too. -/
lemma damped_rows {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r eps γ : ℝ) (hr : 0 ≤ r) (heps : 0 ≤ eps)
    (hL : ∀ i j, L i j = r * (X i j / (Real.sqrt (∑ j', X i j' ^ 2) + eps)))
    (hγ : γ = eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      / (∑ i, Real.sqrt (∑ j, X i j ^ 2))) :
    (∀ i, ∑ j, L i j ^ 2 ≤ r ^ 2) ∧
    ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) ∧
    (∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
      (1 - γ) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j) ∧
    γ ≤ eps * ((Finset.univ.filter (fun i => ∑ j, X i j ^ 2 ≠ 0)).card : ℝ) / (∑ i, Real.sqrt (∑ j, X i j ^ 2)) ∧
    ∀ μ : ℝ, 0 < μ → (∀ i, ∑ j, X i j ^ 2 = 0 ∨ μ ≤ Real.sqrt (∑ j, X i j ^ 2)) → γ ≤ eps / (μ + eps) ∧
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
        (1 - eps / (μ + eps)) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := by
  have h : ∀ i, ∑ j, X i j * L i j = r * (Real.sqrt (∑ j, X i j ^ 2) ^ 2 / (Real.sqrt (∑ j, X i j ^ 2) + eps)) ∧
      ∑ j, L i j ^ 2 ≤ r ^ 2 := fun i => by
    simp only [hL]
    exact damped_vec (fun j => X i j) r eps heps
  have hN : ∀ i, 0 ≤ Real.sqrt (∑ j, X i j ^ 2) := fun i => Real.sqrt_nonneg _
  have hsh := fun i => damped_share _ eps (hN i) heps
  have hS : 0 ≤ ∑ i, Real.sqrt (∑ j, X i j ^ 2) := Finset.sum_nonneg fun i _ => hN i
  have hT : eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      = ∑ i, eps * (Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps)) := Finset.mul_sum _ _ _
  have hTS : eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))
      ≤ ∑ i, Real.sqrt (∑ j, X i j ^ 2) := by
    rw [hT]
    exact Finset.sum_le_sum fun i _ => (hsh i).2.2
  have hT0 : 0 ≤ eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps)) := by
    rw [hT]
    exact Finset.sum_nonneg fun i _ => (hsh i).2.1
  have hpair : ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) := by
    have e : ∑ i, ∑ j, X i j * L i j = r * (∑ i, Real.sqrt (∑ j, X i j ^ 2)
        - eps * (∑ i, Real.sqrt (∑ j, X i j ^ 2) / (Real.sqrt (∑ j, X i j ^ 2) + eps))) := by
      rw [hT, ← Finset.sum_sub_distrib, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [(h i).1, (hsh i).1]
    rw [e, hγ]
    rcases hS.eq_or_lt with h0 | h0
    · rw [← h0, div_zero, le_antisymm (h0 ▸ hTS) hT0]
      ring
    · field_simp
  have hγ1 : γ ≤ 1 := by
    rw [hγ]
    exact div_le_one_of_le₀ hTS hS
  have hmax : ∀ γ' : ℝ, γ' ≤ 1 → (1 - γ') * (r * (∑ i, Real.sqrt (∑ j, X i j ^ 2))) ≤ ∑ i, ∑ j, X i j * L i j →
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ i, ∑ j, B i j ^ 2 ≤ r ^ 2) →
        (1 - γ') * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := fun γ' h1 hle B hB =>
    (mul_le_mul_of_nonneg_left (pair_le_rows_ball X B r hr hB) (by linarith)).trans hle
  refine ⟨fun i => (h i).2, hpair, hmax γ hγ1 hpair.ge, ?_, fun μ hμ hX => ?_⟩
  · rw [hγ]
    refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ heps) hS
    rw [Finset.natCast_card_filter]
    refine Finset.sum_le_sum fun i _ => ?_
    split_ifs with hi
    · exact div_le_one_of_le₀ (by linarith) (add_nonneg (hN i) heps)
    · rw [not_not.1 hi, Real.sqrt_zero, zero_div]
  · have hb : γ ≤ eps / (μ + eps) := by
      rw [hγ]
      rcases hS.eq_or_lt with h0 | h0
      · rw [← h0, div_zero]
        positivity
      rw [div_le_iff₀ h0, div_mul_eq_mul_div, le_div_iff₀ (by positivity), hT, Finset.sum_mul, Finset.mul_sum]
      refine Finset.sum_le_sum fun i _ => ?_
      rcases hX i with hz | hle
      · rw [hz, Real.sqrt_zero]
        simp
      · have hNp : 0 < Real.sqrt (∑ j, X i j ^ 2) := hμ.trans_le hle
        rw [mul_div_assoc', div_mul_eq_mul_div, div_le_iff₀ (by positivity)]
        nlinarith [mul_le_mul_of_nonneg_left hle (mul_nonneg heps hNp.le)]
    refine ⟨hb, hmax _ (div_le_one_of_le₀ (by linarith) (by positivity)) ?_⟩
    rw [hpair]
    exact mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hr hS)

/-- The columns twin of `damped_rows`, on the transpose. -/
lemma damped_cols {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r eps γ : ℝ) (hr : 0 ≤ r) (heps : 0 ≤ eps)
    (hL : ∀ i j, L i j = r * (X i j / (Real.sqrt (∑ i', X i' j ^ 2) + eps)))
    (hγ : γ = eps * (∑ j, Real.sqrt (∑ i, X i j ^ 2) / (Real.sqrt (∑ i, X i j ^ 2) + eps))
      / (∑ j, Real.sqrt (∑ i, X i j ^ 2))) :
    (∀ j, ∑ i, L i j ^ 2 ≤ r ^ 2) ∧
    ∑ i, ∑ j, X i j * L i j = (1 - γ) * (r * (∑ j, Real.sqrt (∑ i, X i j ^ 2))) ∧
    (∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) →
      (1 - γ) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j) ∧
    γ ≤ eps * ((Finset.univ.filter (fun j => ∑ i, X i j ^ 2 ≠ 0)).card : ℝ) / (∑ j, Real.sqrt (∑ i, X i j ^ 2)) ∧
    ∀ μ : ℝ, 0 < μ → (∀ j, ∑ i, X i j ^ 2 = 0 ∨ μ ≤ Real.sqrt (∑ i, X i j ^ 2)) → γ ≤ eps / (μ + eps) ∧
      ∀ B : Matrix (Fin m) (Fin n) ℝ, (∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) →
        (1 - eps / (μ + eps)) * (∑ i, ∑ j, X i j * B i j) ≤ ∑ i, ∑ j, X i j * L i j := by
  have hp : ∀ Y : Matrix (Fin m) (Fin n) ℝ, ∑ j, ∑ i, Xᵀ j i * Yᵀ j i = ∑ i, ∑ j, X i j * Y i j := fun Y => by
    simp only [Matrix.transpose_apply]
    exact Finset.sum_comm
  obtain ⟨h1, h2, h3, h4, h5⟩ := damped_rows Xᵀ Lᵀ r eps γ hr heps (fun j i => hL i j) hγ
  rw [hp] at h2 h3 h5
  refine ⟨h1, h2, fun B hB => ?_, h4, fun μ hμ hX => ?_⟩
  · have := h3 Bᵀ hB
    rwa [hp] at this
  · obtain ⟨hb, hm⟩ := h5 μ hμ hX
    refine ⟨hb, fun B hB => ?_⟩
    have := hm Bᵀ hB
    rwa [hp] at this

/-- Restricting to columns `e` does not raise the operator norm. -/
lemma submatrix_op_le {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (M : Matrix (Fin m) (Fin n) ℝ) (c : ℝ) (hM : ∀ x : Fin n → ℝ, ∑ i, (M.mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2)
    (x : Fin w → ℝ) :
    ∑ i, ((M.submatrix id e).mulVec x i) ^ 2 ≤ c ^ 2 * ∑ j, x j ^ 2 := by
  have hx : ∀ j ∉ Set.range e, Function.extend e x 0 j = 0 := fun j hj => by
    rw [Function.extend_apply' _ _ _ (by simpa [Set.mem_range] using hj)]; rfl
  have hv : ∀ i, (M.mulVec (Function.extend e x 0)) i = ((M.submatrix id e).mulVec x) i := fun i => by
    simp only [Matrix.mulVec, dotProduct]
    symm
    exact Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hx j hj, mul_zero])
      (fun j' => by simp [he.extend_apply])
  have hn : ∑ j, x j ^ 2 = ∑ j, Function.extend e x 0 j ^ 2 :=
    Fintype.sum_of_injective e he _ _ (fun j hj => by rw [hx j hj]; ring) (fun j' => by simp [he.extend_apply])
  rw [hn]
  simpa only [hv] using hM (Function.extend e x 0)

lemma sum_comp_le {n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e) (f : Fin n → ℝ)
    (hf : ∀ j, 0 ≤ f j) : ∑ j', f (e j') ≤ ∑ j, f j := by
  rw [← Finset.sum_image (f := f) (fun a _ b _ h => he h)]
  exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) (fun j _ _ => hf j)

lemma submatrix_rows_le {m n w : ℕ} (e : Fin w → Fin n) (he : Function.Injective e)
    (M : Matrix (Fin m) (Fin n) ℝ) (b : ℝ) (hM : ∀ i, ∑ j, M i j ^ 2 ≤ b ^ 2) :
    ∀ i, ∑ j', (M.submatrix id e) i j' ^ 2 ≤ b ^ 2 := fun i =>
  (sum_comp_le e he (fun j => M i j ^ 2) fun _ => sq_nonneg _).trans (hM i)

/-- The witnesses: equal columns attain `op = √n · column`. -/
lemma witness_columns (m n : ℕ) (b : ℝ) (hm : 0 < m) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ j, ∑ i, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt n * b) ^ 2 * ∑ j, x j ^ 2 := by
  refine ⟨Matrix.of fun i _ => if i = ⟨0, hm⟩ then b else 0, fun _ => 1, fun j => ?_,
    fun h => absurd (congrFun h ⟨0, hn⟩) (by simp), ?_⟩
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
    ring

/-- Constant rows `b e₀ᵀ` attain `op = √m · row` and column `√m · row`. -/
lemma witness_rows (m n : ℕ) (b : ℝ) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i, ∑ j, M i j ^ 2 = b ^ 2) ∧ x ≠ 0 ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt m * b) ^ 2 * ∑ j, x j ^ 2 ∧
      ∃ j, ∑ i, M i j ^ 2 = (Real.sqrt m * b) ^ 2 := by
  refine ⟨Matrix.of fun _ j => if j = ⟨0, hn⟩ then b else 0, Pi.single ⟨0, hn⟩ 1, fun i => ?_,
    fun h => absurd (congrFun h ⟨0, hn⟩) (by simp), ?_, ⟨0, hn⟩, ?_⟩
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, mul_pow, Real.sq_sqrt (Nat.cast_nonneg m), Pi.single_apply]
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg m)]

lemma witness_ones (m n : ℕ) (a : ℝ) (hn : 0 < n) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), (∀ i j, M i j = a) ∧ x ≠ 0 ∧
      (∀ j, ∑ i, M i j ^ 2 = (Real.sqrt m * a) ^ 2) ∧ (∀ i, ∑ j, M i j ^ 2 = (Real.sqrt n * a) ^ 2) ∧
      ∑ i, (M.mulVec x i) ^ 2 = (Real.sqrt ((m : ℝ) * n) * a) ^ 2 * ∑ j, x j ^ 2 := by
  refine ⟨Matrix.of fun _ _ => a, fun _ => 1, fun _ _ => rfl, fun h => absurd (congrFun h ⟨0, hn⟩) (by simp),
    fun j => ?_, fun i => ?_, ?_⟩
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg m)]
  · simp [mul_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  · simp [Matrix.mulVec, dotProduct, mul_pow]
    ring

lemma witness_single (m n : ℕ) (i : Fin m) (j : Fin n) (a : ℝ) :
    ∃ (M : Matrix (Fin m) (Fin n) ℝ) (x : Fin n → ℝ), M i j = a ∧ (∀ i' j', M i' j' ^ 2 ≤ a ^ 2) ∧
      ∑ i', M i' j ^ 2 = a ^ 2 ∧ ∑ j', M i j' ^ 2 = a ^ 2 ∧ x ≠ 0 ∧
      ∑ i', (M.mulVec x i') ^ 2 = a ^ 2 * ∑ j', x j' ^ 2 := by
  refine ⟨Matrix.of fun i' j' => if i' = i ∧ j' = j then a else 0, Pi.single j 1, by simp, fun i' j' => ?_,
    ?_, ?_, fun h => absurd (congrFun h j) (by simp), ?_⟩
  · by_cases h : i' = i ∧ j' = j <;> simp [h, sq_nonneg]
  · simp [Finset.sum_ite_eq']
  · simp [Finset.sum_ite_eq']
  · simp [Matrix.mulVec, dotProduct, Pi.single_apply, Finset.sum_ite_eq']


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
      fun b hb => submatrix_rows_le e he M b hb, fun b hb j' => hb (e j'), fun a ha i j' => ha i (e j')⟩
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

/-- Tangency kills a Stiefel normal vector: `⟨W S, A⟩ = 0` for symmetric `S` and `Wᵀ A + Aᵀ W = 0`. -/
lemma pair_normal_zero {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
    (hS : Sᵀ = S) (hT : Wᵀ * A + Aᵀ * W = 0) : ∑ i, ∑ j, (W * S) i j * A i j = 0 := by
  have hpair : ∑ i, ∑ j, (W * S) i j * A i j = trace (W * S * Aᵀ) := by
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
  have h1 : trace (W * S * Aᵀ) = trace (S * (Aᵀ * W)) := by
    rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc]
  have h2 : trace (W * S * Aᵀ) = trace (S * (Wᵀ * A)) := by
    rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hS,
      Matrix.trace_mul_comm, Matrix.mul_assoc]
  have h3 : trace (S * (Wᵀ * A)) + trace (S * (Aᵀ * W)) = 0 := by
    rw [← Matrix.trace_add, ← Matrix.mul_add, hT, Matrix.mul_zero, Matrix.trace_zero]
  rw [hpair]
  linarith

/-- Tangency kills a per-row sphere's normal vector: `⟨diag c W, A⟩ = 0` when `⟨w_i, a_i⟩ = 0`. -/
lemma pair_sphere_zero {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (c : Fin m → ℝ)
    (h : ∀ i, ∑ j, W i j * A i j = 0) : ∑ i, ∑ j, (diagonal c * W) i j * A i j = 0 := by
  simp only [Matrix.diagonal_mul]
  exact Finset.sum_eq_zero fun i _ => by
    rw [show ∑ j, c i * W i j * A i j = c i * ∑ j, W i j * A i j by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring, h i, mul_zero]

lemma pair_add_left {m n : ℕ} (G N A : Matrix (Fin m) (Fin n) ℝ) :
    ∑ i, ∑ j, (G + N) i j * A i j = ∑ i, ∑ j, G i j * A i j + ∑ i, ∑ j, N i j * A i j := by
  simp only [Matrix.add_apply, add_mul, Finset.sum_add_distrib]

/-- The executed projection is tangent: `A - W S` for symmetric `S` solving the Lyapunov equation. -/
lemma tangent_of_solve {m n : ℕ} (W A : Matrix (Fin m) (Fin n) ℝ) (S : Matrix (Fin n) (Fin n) ℝ)
    (hS : Sᵀ = S) (h : Wᵀ * W * S + S * (Wᵀ * W) = Wᵀ * A + Aᵀ * W) :
    Wᵀ * (A - W * S) + (A - W * S)ᵀ * W = 0 := by
  have e : Wᵀ * (A - W * S) + (A - W * S)ᵀ * W
      = (Wᵀ * A + Aᵀ * W) - (Wᵀ * W * S + S * (Wᵀ * W)) := by
    rw [Matrix.transpose_sub, Matrix.transpose_mul, hS, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc S,
      ← Matrix.mul_assoc Wᵀ W S]
    abel
  rw [e, h, sub_self]

lemma pair_le_cols_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hB : ∀ j, ∑ i, B i j ^ 2 ≤ r ^ 2) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ j, Real.sqrt (∑ i, X i j ^ 2) := by
  have := pair_le_rows_ball Xᵀ Bᵀ r hr hB
  simpa only [Matrix.transpose_apply, Finset.sum_comm (f := fun j i => X i j * B i j)] using this

lemma pair_le_entries_ball {m n : ℕ} (X B : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hB : ∀ i j, |B i j| ≤ r) :
    ∑ i, ∑ j, X i j * B i j ≤ r * ∑ i, ∑ j, |X i j| := by
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  calc X i j * B i j ≤ |X i j * B i j| := le_abs_self _
    _ = |X i j| * |B i j| := abs_mul _ _
    _ ≤ |X i j| * r := mul_le_mul_of_nonneg_left (hB i j) (abs_nonneg _)
    _ = r * |X i j| := mul_comm _ _

/-- The LMO of a vector: its normalisation (0 for the zero vector) attains the norm, inside the ball. -/
lemma lmo_vec {k : ℕ} (f : Fin k → ℝ) (r : ℝ) :
    ∑ j, f j * (r * (f j / Real.sqrt (∑ j', f j' ^ 2))) = r * Real.sqrt (∑ j, f j ^ 2) ∧
    ∑ j, (r * (f j / Real.sqrt (∑ j', f j' ^ 2))) ^ 2 ≤ r ^ 2 := by
  set N := ∑ j, f j ^ 2 with hN
  have hN0 : 0 ≤ N := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases hN0.eq_or_lt with h | h
  · have hf : ∀ j, f j = 0 := fun j => by
      have := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg (f j))).1 h.symm j (Finset.mem_univ j)
      exact pow_eq_zero_iff (two_ne_zero) |>.1 this
    simp [hf, ← h, sq_nonneg]
  · have hs : 0 < Real.sqrt N := Real.sqrt_pos.2 h
    have hsq : Real.sqrt N ^ 2 = N := Real.sq_sqrt hN0
    constructor
    · have : ∑ j, f j * (r * (f j / Real.sqrt N)) = r / Real.sqrt N * N := by
        rw [hN, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [this]
      calc r / Real.sqrt N * N = r / Real.sqrt N * Real.sqrt N ^ 2 := by rw [hsq]
        _ = r * Real.sqrt N := by field_simp
    · have : ∑ j, (r * (f j / Real.sqrt N)) ^ 2 = r ^ 2 / Real.sqrt N ^ 2 * N := by
        rw [hN, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring
      rw [this, hsq]
      field_simp
      exact le_rfl

lemma sign_mul_self_abs (x : ℝ) : x * ((SignType.sign x : SignType) : ℝ) = |x| := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h, abs_of_neg h]
  · simp [h]
  · simp [sign_pos h, abs_of_pos h]

lemma abs_sign_le (x : ℝ) : |((SignType.sign x : SignType) : ℝ)| ≤ 1 := by
  rcases lt_trichotomy x 0 with h | h | h
  · simp [sign_neg h]
  · simp [h]
  · simp [sign_pos h]

lemma lmo_rows_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ)
    (hL : ∀ i j, L i j = r * (X i j / Real.sqrt (∑ j', X i j' ^ 2))) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ i, Real.sqrt (∑ j, X i j ^ 2) ∧ ∀ i, ∑ j, L i j ^ 2 ≤ r ^ 2 := by
  have h : ∀ i, ∑ j, X i j * L i j = r * Real.sqrt (∑ j, X i j ^ 2) ∧ ∑ j, L i j ^ 2 ≤ r ^ 2 := fun i => by
    simp only [hL]
    exact lmo_vec (fun j => X i j) r
  exact ⟨by rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => (h i).1, fun i => (h i).2⟩

lemma lmo_cols_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ)
    (hL : ∀ i j, L i j = r * (X i j / Real.sqrt (∑ i', X i' j ^ 2))) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ j, Real.sqrt (∑ i, X i j ^ 2) ∧ ∀ j, ∑ i, L i j ^ 2 ≤ r ^ 2 := by
  have h : ∀ j, ∑ i, X i j * L i j = r * Real.sqrt (∑ i, X i j ^ 2) ∧ ∑ i, L i j ^ 2 ≤ r ^ 2 := fun j => by
    simp only [hL]
    exact lmo_vec (fun i => X i j) r
  refine ⟨?_, fun j => (h j).2⟩
  rw [Finset.sum_comm, Finset.mul_sum]
  exact Finset.sum_congr rfl fun j _ => (h j).1

lemma lmo_entries_attain {m n : ℕ} (X L : Matrix (Fin m) (Fin n) ℝ) (r : ℝ) (hr : 0 ≤ r)
    (hL : ∀ i j, L i j = r * ((SignType.sign (X i j) : SignType) : ℝ)) :
    ∑ i, ∑ j, X i j * L i j = r * ∑ i, ∑ j, |X i j| ∧ ∀ i j, |L i j| ≤ r := by
  refine ⟨?_, fun i j => ?_⟩
  · rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hL, ← sign_mul_self_abs (X i j)]
    ring
  · rw [hL, abs_mul, abs_of_nonneg hr]
    exact mul_le_of_le_one_right hr (abs_sign_le _)

/-- The solve of `tangent.normal`: `S = V (VᵀMV ⊘ (d_i + d_j)) Vᵀ` solves `Q S + S Q = M` for `Q = V diag d Vᵀ`. -/
lemma lyapunov_solve {n : ℕ} (V M Q : Matrix (Fin n) (Fin n) ℝ) (d : Fin n → ℝ) (hV : Vᵀ * V = 1) (hM : Mᵀ = M)
    (hQ : Q = V * diagonal d * Vᵀ) (hd : ∀ i j, d i + d j ≠ 0) :
    let T : Matrix (Fin n) (Fin n) ℝ := Matrix.of fun i j => (Vᵀ * M * V) i j / (d i + d j)
    (V * T * Vᵀ)ᵀ = V * T * Vᵀ ∧ Q * (V * T * Vᵀ) + (V * T * Vᵀ) * Q = M ∧
      ∀ S', Q * S' + S' * Q = M → S' = V * T * Vᵀ := by
  intro T
  have hV' : V * Vᵀ = 1 := mul_eq_one_comm.1 hV
  have hDT : ∀ (T' : Matrix (Fin n) (Fin n) ℝ), diagonal d * T' + T' * diagonal d
      = Matrix.of fun i j => (d i + d j) * T' i j := fun T' => by
    ext i j
    simp [Matrix.diagonal_mul, Matrix.mul_diagonal]
    ring
  have hT : diagonal d * T + T * diagonal d = Vᵀ * M * V := by
    rw [hDT]
    ext i j
    simp only [T, Matrix.of_apply]
    field_simp [hd i j]
  have hTs : Tᵀ = T := by
    ext i j
    have h : (Vᵀ * M * V)ᵀ = Vᵀ * M * V := by
      rw [Matrix.transpose_mul, Matrix.transpose_mul, hM, Matrix.transpose_transpose, Matrix.mul_assoc]
    have := congrFun (congrFun h i) j
    simp only [Matrix.transpose_apply] at this
    simp only [T, Matrix.transpose_apply, Matrix.of_apply]
    rw [this, add_comm (d j)]
  refine ⟨?_, ?_, fun S' hS' => ?_⟩
  · rw [Matrix.transpose_mul, Matrix.transpose_mul, hTs, Matrix.transpose_transpose, Matrix.mul_assoc]
  · have : Q * (V * T * Vᵀ) + (V * T * Vᵀ) * Q = V * (diagonal d * T + T * diagonal d) * Vᵀ := by
      rw [hQ]
      calc V * diagonal d * Vᵀ * (V * T * Vᵀ) + V * T * Vᵀ * (V * diagonal d * Vᵀ)
          = V * diagonal d * (Vᵀ * V) * T * Vᵀ + V * T * (Vᵀ * V) * diagonal d * Vᵀ := by
            simp only [Matrix.mul_assoc]
        _ = _ := by
          rw [hV, Matrix.mul_one, Matrix.mul_one, Matrix.mul_add, Matrix.add_mul]
          simp only [Matrix.mul_assoc]
    rw [this, hT]
    calc V * (Vᵀ * M * V) * Vᵀ = (V * Vᵀ) * M * (V * Vᵀ) := by simp only [Matrix.mul_assoc]
      _ = M := by rw [hV', Matrix.one_mul, Matrix.mul_one]
  · have h1 : Vᵀ * (Q * S' + S' * Q) * V = diagonal d * (Vᵀ * S' * V) + (Vᵀ * S' * V) * diagonal d := by
      rw [hQ]
      calc Vᵀ * (V * diagonal d * Vᵀ * S' + S' * (V * diagonal d * Vᵀ)) * V
          = (Vᵀ * V) * diagonal d * Vᵀ * S' * V + Vᵀ * S' * V * diagonal d * (Vᵀ * V) := by
            simp only [Matrix.mul_add, Matrix.add_mul, Matrix.mul_assoc]
        _ = _ := by
          rw [hV, Matrix.one_mul, Matrix.mul_one]
          simp only [Matrix.mul_assoc]
    rw [hS', hDT] at h1
    have h2 : Vᵀ * S' * V = T := by
      ext i j
      have := congrFun (congrFun h1 i) j
      simp only [Matrix.of_apply] at this
      simp only [T, Matrix.of_apply]
      field_simp [hd i j]
      linarith
    calc S' = (V * Vᵀ) * S' * (V * Vᵀ) := by rw [hV', Matrix.one_mul, Matrix.mul_one]
      _ = V * (Vᵀ * S' * V) * Vᵀ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [h2]

/-- A normal vector `N` (`⟨N, A⟩ = 0`) does not change the pairing with `A`; so the dual value of `X = G + N` bounds
`⟨G, A⟩`. -/
lemma cert_normal {m n : ℕ} (A G N X L : Matrix (Fin m) (Fin n) ℝ) (hX : X = G + N)
    (hN : ∑ i, ∑ j, N i j * A i j = 0) (hdom : ∑ i, ∑ j, X i j * A i j ≤ ∑ i, ∑ j, X i j * L i j) :
    ∑ i, ∑ j, G i j * A i j ≤ ∑ i, ∑ j, X i j * L i j := by
  rw [hX, pair_add_left, hN, add_zero] at hdom
  rwa [hX]

lemma dom_spectral {m n q : ℕ} (A X : Matrix (Fin m) (Fin n) ℝ) (U : Matrix (Fin m) (Fin q) ℝ)
    (V : Matrix (Fin n) (Fin q) ℝ) (s : Fin q → ℝ) (r : ℝ) (hr : 0 ≤ r) (hU : Uᵀ * U = 1) (hV : Vᵀ * V = 1)
    (hs : ∀ k, 0 ≤ s k) (hX : X = U * diagonal s * Vᵀ)
    (hA : ∀ x : Fin n → ℝ, ∑ i, (A.mulVec x i) ^ 2 ≤ r ^ 2 * ∑ j, x j ^ 2) :
    ∑ i, ∑ j, X i j * A i j ≤ ∑ i, ∑ j, X i j * (r • (U * Vᵀ)) i j := by
  rw [hX, pair_spectral U V s r hU hV]
  exact spectral_holder U V s r hU hV hs hr A hA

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

/-- Closed form of a zero-initialised exponential moving sum `m_{t+1} = β m_t + w x_t`. -/
lemma ema_closed (β w : ℝ) (x m : ℕ → ℝ) (h0 : m 0 = 0) (hrec : ∀ t, m (t + 1) = β * m t + w * x t) :
    ∀ t, m t = w * ∑ j ∈ Finset.range t, β ^ (t - 1 - j) * x j := by
  intro t
  induction t with
  | zero => simp [h0]
  | succ t ih =>
    have hs : ∑ j ∈ Finset.range t, β ^ (t + 1 - 1 - j) * x j
        = β * ∑ j ∈ Finset.range t, β ^ (t - 1 - j) * x j := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j hj => ?_
      have hj' := Finset.mem_range.mp hj
      have : t + 1 - 1 - j = (t - 1 - j) + 1 := by omega
      rw [this, pow_succ]
      ring
    rw [hrec, ih, Finset.sum_range_succ, hs]
    simp
    ring

/-- Scaling every input of a zero-initialised exponential moving sum by `c` scales the sum by `c`. -/
lemma ema_scale (β w c : ℝ) (x m m' : ℕ → ℝ) (h0 : m 0 = 0) (h0' : m' 0 = 0)
    (hrec : ∀ t, m (t + 1) = β * m t + w * x t)
    (hrec' : ∀ t, m' (t + 1) = β * m' t + w * (c * x t)) : ∀ t, m' t = c * m t := by
  intro t
  induction t with
  | zero => simp [h0, h0']
  | succ t ih =>
    rw [hrec', hrec, ih]
    ring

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

lemma sqrt_sq_mul {c : ℝ} (hc : 0 < c) (y : ℝ) : Real.sqrt (c ^ 2 * y) = c * Real.sqrt y := by
  rw [Real.sqrt_mul (sq_nonneg c), Real.sqrt_sq hc.le]

/-- The second moment of scaled gradients is scaled by `c²`. -/
lemma second_moment_scale (b2 c : ℝ) (g v v' : ℕ → ℝ) (hv0 : v 0 = 0) (hv0' : v' 0 = 0)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2)
    (hv' : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * (c * g t) ^ 2) : ∀ t, v' t = c ^ 2 * v t :=
  ema_scale b2 (1 - b2) (c ^ 2) (fun t => g t ^ 2) v v' hv0 hv0' hv (fun t => by rw [hv' t, mul_pow])

/-- Scaling a block's gradients by `c` and `e` by `c ^ 2` scales the block sum of `g ^ 2 + e` by `c ^ 2`. -/
lemma sum_sq_add_scale {ι : Type*} (s : Finset ι) (f : ι → ℝ) (c e : ℝ) :
    ∑ j ∈ s, ((c * f j) ^ 2 + c ^ 2 * e) = c ^ 2 * ∑ j ∈ s, (f j ^ 2 + e) := by
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl (fun _ _ => by ring)

/-- The block EMAs of `g ^ 2 + e` scale by `c ^ 2` (`x` the block's input, scaled the same way). -/
lemma block_ema_scale (b2 c2 : ℝ) (x x' : ℕ → ℝ) (v v' : ℕ → ℝ) (h0 : v 0 = 0) (h0' : v' 0 = 0)
    (hx : ∀ t, x' t = c2 * x t)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * x t)
    (hv' : ∀ t, v' (t + 1) = b2 * v' t + (1 - b2) * x' t) : ∀ t, v' t = c2 * v t :=
  ema_scale b2 (1 - b2) c2 x v v' h0 h0' hv (fun t => by rw [hv', hx])

theorem adam_damping_identity_holds : adam_damping_identity := by
  refine ⟨?_, ?_, ?_, adamUpdate_scale_damping, adamStep_scale, adamUpdate_small_gradient⟩
  · intro b2 hb2 hb2' c hc g v v' hv0 hv0' hv hv' t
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
  intro b1 b2 ε hb1 hb1' hb2 hb2' N γ hN g m v m' v' hm0 hv0 hm hv hm0' hv0' hm' hv' n
  have hc : 0 < N ^ γ := Real.rpow_pos_of_pos hN γ
  have e1 : m' (n + 1) = N ^ γ * m (n + 1) :=
    ema_scale b1 (1 - b1) (N ^ γ) g m m' hm0 hm0' hm hm' (n + 1)
  have e2 := second_moment_scale b2 (N ^ γ) g v v' hv0 hv0' hv hv' (n + 1)
  have e3 : v' (n + 1) / (1 - b2 ^ (n + 1)) = (N ^ γ) ^ 2 * (v (n + 1) / (1 - b2 ^ (n + 1))) := by
    rw [e2, mul_div_assoc]
  have e4 : m' (n + 1) / (1 - b1 ^ (n + 1)) = N ^ γ * (m (n + 1) / (1 - b1 ^ (n + 1))) := by
    rw [e1, mul_div_assoc]
  rw [e3, e4, sqrt_sq_mul hc, ← mul_add, zero_mul, Real.rpow_zero, one_mul, mul_div_mul_left _ _ hc.ne']

/-- Each term of `m_t = (1 - b1) Σ_j b1^(t-1-j) g_j` is dominated by the second moment's. -/
lemma adam_abs_m_le (b1 b2 : ℝ) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (g m v : ℕ → ℝ) (hm0 : m 0 = 0) (hv0 : v 0 = 0)
    (hm : ∀ t, m (t + 1) = b1 * m t + (1 - b1) * g t)
    (hv : ∀ t, v (t + 1) = b2 * v t + (1 - b2) * g t ^ 2) (t : ℕ) :
    |m t| ≤ (1 - b1) * (∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) * Real.sqrt (v t / (1 - b2)) := by
  have hm_closed := ema_closed b1 (1 - b1) g m hm0 hm t
  have hv_closed := ema_closed b2 (1 - b2) (fun j => g j ^ 2) v hv0 hv t
  set V : ℝ := ∑ j ∈ Finset.range t, b2 ^ (t - 1 - j) * g j ^ 2 with hV
  have h1b2 : 0 < 1 - b2 := by linarith
  have h1b1 : 0 < 1 - b1 := by linarith
  have hvV : v t / (1 - b2) = V := by rw [hv_closed]; field_simp
  rw [hvV]
  have hsb2 : 0 < Real.sqrt b2 := Real.sqrt_pos.mpr hb2
  -- every single term is at most the whole sum
  have hterm : ∀ j ∈ Finset.range t, |g j| ≤ Real.sqrt V / Real.sqrt b2 ^ (t - 1 - j) := by
    intro j hj
    have hpos : 0 < Real.sqrt b2 ^ (t - 1 - j) := pow_pos hsb2 _
    rw [le_div_iff₀ hpos, mul_comm]
    have hsq : (Real.sqrt b2 ^ (t - 1 - j) * |g j|) ^ 2 ≤ V := by
      rw [mul_pow, sq_abs, ← pow_mul, mul_comm (t - 1 - j) 2, pow_mul, Real.sq_sqrt hb2.le]
      exact Finset.single_le_sum (f := fun j => b2 ^ (t - 1 - j) * g j ^ 2)
        (fun i _ => mul_nonneg (pow_nonneg hb2.le _) (sq_nonneg _)) hj
    exact le_trans (le_abs_self _) (Real.abs_le_sqrt hsq)
  rw [hm_closed, abs_mul, abs_of_pos h1b1]
  have hsum : |∑ j ∈ Finset.range t, b1 ^ (t - 1 - j) * g j|
      ≤ Real.sqrt V * ∑ j ∈ Finset.range t, (b1 / Real.sqrt b2) ^ (t - 1 - j) := by
    refine le_trans (Finset.abs_sum_le_sum_abs _ _) ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j hj => ?_
    rw [abs_mul, abs_of_nonneg (pow_nonneg hb1 _), div_pow, ← mul_div_assoc, mul_comm (Real.sqrt V),
      mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (hterm j hj) (pow_nonneg hb1 _)
  rw [Finset.sum_range_reflect (fun k => (b1 / Real.sqrt b2) ^ k) t] at hsum
  calc (1 - b1) * |∑ j ∈ Finset.range t, b1 ^ (t - 1 - j) * g j|
      ≤ (1 - b1) * (Real.sqrt V * ∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) :=
        mul_le_mul_of_nonneg_left hsum h1b1.le
    _ = (1 - b1) * (∑ k ∈ Finset.range t, (b1 / Real.sqrt b2) ^ k) * Real.sqrt V := by ring

theorem adam_step_bound_identity_holds : adam_step_bound_identity := by
  refine ⟨?_, fun b1 b2 h0 h2 h2' hsq n => AttnCalc2.adam_bound_uniform b1 b2 h0 h2 h2' hsq n, ?_, ?_⟩
  rotate_left
  · -- constant gradient and same-sign gradients (round 3, `Proofs/AttnCalc2/AdamTwoSided.lean`)
    intro b1 b2 ε hb1 hb1' hb2 hb2' g m v hm0 hv0 hm hv n
    exact AttnCalc2.adam_constant b1 b2 ε hb1 hb1' hb2 hb2' g m v hm0 hv0 hm hv n
  · intro b1 b2 ε hb1 hb1' hb2 hb2' hε g m v hm0 hv0 hm hv gmin gmax hpos hg n
    exact AttnCalc2.adam_same_sign b1 b2 ε hb1 hb1' hb2 hb2' hε g m v hm0 hv0 hm hv gmin gmax hpos hg n
  intro b1 b2 ε hb1 hb1' hb2 hb2' hε g m v hm0 hv0 hm hv n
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
  have hx : |m t / (1 - b1 ^ t)| ≤ B * d := by
    rw [abs_div, abs_of_pos hA, div_le_iff₀ hA]
    calc |m t| ≤ (1 - b1) * S * Real.sqrt (v t / (1 - b2)) := hm_bound
      _ = (1 - b1) * S * (Real.sqrt ((1 - b2 ^ t) / (1 - b2)) * d) := by rw [hroot]
      _ = B * d * (1 - b1 ^ t) := by rw [hBdef]; field_simp
  rcases eq_or_lt_of_le (add_nonneg hdnn hε) with h0 | hpos
  · rw [← h0, div_zero]; exact hBnn
  · rw [div_le_iff₀ hpos]
    nlinarith [mul_nonneg hBnn hε]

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
  intro m n G c ε hc hε i j
  have : ∑ i', ∑ j', (c * G i' j') ^ 2 = c ^ 2 * ∑ i', ∑ j', G i' j' ^ 2 := by
    simp only [mul_pow, ← Finset.mul_sum]
  rw [this, sqrt_sq_mul hc, ← mul_add, mul_div_mul_left _ _ hc.ne']

theorem orthogonal_damping_scaling_holds : orthogonal_damping_scaling := by
  intro N Fr x ε₀ hN
  rw [one_mul]
  ring

theorem kronecker_damping_identity_holds : kronecker_damping_identity := by
  intro c lam ε e hc hlam hε
  rw [← mul_add, Real.mul_rpow (sq_nonneg c) (add_nonneg hlam hε)]

theorem kronecker_damping_scaling_holds : kronecker_damping_scaling := by
  intro N ℓ x ε₀ hN
  rw [one_mul]
  ring


/-! ### Grafting -/

theorem graft_norm_identity_holds : graft_norm_identity := by
  intro m n A B hB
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
