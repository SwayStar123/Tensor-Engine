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
  · simp only [Matrix.smul_apply, smul_eq_mul]
    have h1 : ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (Real.sqrt ((m : ℝ) / n) * (U * Vᵀ) i j)
        = Real.sqrt ((m : ℝ) / n) * ∑ i, ∑ j, (U * diagonal s * Vᵀ) i j * (U * Vᵀ) i j := by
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
  · set c := Real.sqrt ((m : ℝ) / n) with hcdef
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
      have hw := hD (fun j => V j k)
      rw [hcolV k, div_le_div_iff₀ hmpos hnpos, one_mul] at hw
      have hw' : ∑ i, (D.mulVec (fun j => V j k) i) ^ 2 ≤ c ^ 2 := by
        rw [hc]
        calc _ ≤ (m : ℝ) / n := by rw [le_div_iff₀ hnpos]; linarith
          _ = _ := rfl
      have hpt : ∀ i, 2 * c * (U i k * D.mulVec (fun j => V j k) i)
          ≤ c ^ 2 * U i k ^ 2 + D.mulVec (fun j => V j k) i ^ 2 := fun i => by
        nlinarith [sq_nonneg (c * U i k - D.mulVec (fun j => V j k) i)]
      have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hpt i
      rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hcol U k hU] at hsum
      nlinarith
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

theorem max_norm_step_identity_holds : max_norm_step_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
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
  · intro K m n H D d hk
    calc ∑ i, ∑ j, (∑ k, H k i j) * D i j = ∑ k, ∑ i, ∑ j, H k i j * D i j := by
          simp only [Finset.sum_mul]
          calc ∑ i, ∑ j, ∑ k, H k i j * D i j = ∑ i, ∑ k, ∑ j, H k i j * D i j :=
                Finset.sum_congr rfl fun i _ => Finset.sum_comm
            _ = _ := Finset.sum_comm
      _ ≤ ∑ k, d k := Finset.sum_le_sum fun k _ => hk k
  · intro m n H D hD
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun j _ => ?_
    refine (Real.sum_mul_le_sqrt_mul_sqrt Finset.univ (fun i => H i j) (fun i => D i j)).trans ?_
    exact mul_le_of_le_one_right (Real.sqrt_nonneg _) ((Real.sqrt_le_sqrt (hD j)).trans_eq Real.sqrt_one)
  · intro m n H D hD
    refine Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_
    calc H i j * D i j ≤ |H i j * D i j| := le_abs_self _
      _ = |H i j| * |D i j| := abs_mul _ _
      _ ≤ |H i j| := mul_le_of_le_one_right (abs_nonneg _) (hD i j)
  · intro K n k C s v opt hk hC hs hn hmax hv hopt
    have hspos : 0 < s := by linarith
    have hM : s ≤ max 1 C := by
      rcases hmax with h | ⟨j, h⟩
      · rw [h]
        exact le_max_left _ _
      · have := hC j
        rw [hk, mul_one] at this
        rw [h]
        exact this.trans (le_max_right _ _)
    have hMpos : 0 < max 1 C := lt_of_lt_of_le one_pos (le_max_left _ _)
    refine ⟨fun j => (div_le_one hspos).mpr (hn j), ?_⟩
    rw [div_le_div_iff₀ hMpos hspos]
    nlinarith [mul_le_mul_of_nonneg_right hopt hspos.le, mul_le_mul_of_nonneg_left hM hv]

theorem max_norm_step_scaling_holds : max_norm_step_scaling := by
  intro N s hN
  rw [Real.sqrt_eq_rpow, ← Real.rpow_mul hN.le]
  congr 1
  ring

/-- `tangent_duality`: tangency kills the multiplier, the executed projections are tangent, the pairing is
transpose-invariant, and the row / entry LMOs' dual values bound the pairing over their balls. -/
theorem tangent_duality_identity_holds : tangent_duality_identity := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro m n W A G S hS hT
    have hpair : ∀ X : Matrix (Fin m) (Fin n) ℝ, ∑ i, ∑ j, X i j * A i j = trace (X * Aᵀ) := fun X => by
      simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.transpose_apply]
    have h1 : trace (W * S * Aᵀ) = trace (S * (Aᵀ * W)) := by
      rw [Matrix.mul_assoc, Matrix.trace_mul_comm, Matrix.mul_assoc]
    have h2 : trace (W * S * Aᵀ) = trace (S * (Wᵀ * A)) := by
      rw [← Matrix.trace_transpose, Matrix.transpose_mul, Matrix.transpose_mul, Matrix.transpose_transpose, hS,
        Matrix.trace_mul_comm, Matrix.mul_assoc]
    have h3 : trace (S * (Wᵀ * A)) + trace (S * (Aᵀ * W)) = 0 := by
      rw [← Matrix.trace_add, ← Matrix.mul_add, hT, Matrix.mul_zero, Matrix.trace_zero]
    rw [hpair (G - W * S), hpair G, Matrix.sub_mul, Matrix.trace_sub]
    linarith
  · intro m n W A S hS h
    have e : Wᵀ * (A - W * S) + (A - W * S)ᵀ * W
        = (Wᵀ * A + Aᵀ * W) - (Wᵀ * W * S + S * (Wᵀ * W)) := by
      rw [Matrix.transpose_sub, Matrix.transpose_mul, hS, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_assoc S,
        ← Matrix.mul_assoc Wᵀ W S]
      abel
    rw [e, h, sub_self]
  · intro m n W A G c h
    simp only [Matrix.sub_apply, Matrix.diagonal_mul, sub_mul, Finset.sum_sub_distrib]
    have hz : ∑ i, ∑ j, c i * W i j * A i j = 0 := Finset.sum_eq_zero fun i _ => by
      rw [show ∑ j, c i * W i j * A i j = c i * ∑ j, W i j * A i j by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun j _ => by ring, h i, mul_zero]
    rw [hz, sub_zero]
  · intro m n W A hW i
    have e : ∑ j, W i j * ((∑ j', W i j' * A i j') / (∑ j', W i j' ^ 2) * W i j)
        = (∑ j', W i j' * A i j') / (∑ j', W i j' ^ 2) * ∑ j, W i j ^ 2 := by
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp only [mul_sub, Finset.sum_sub_distrib]
    rw [e, div_mul_cancel₀ _ (hW i), sub_self]
  · intro m n X A
    simp only [Matrix.transpose_apply]
    exact Finset.sum_comm
  · intro m n X B r hr hB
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
  · intro m n X B r hB
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    calc X i j * B i j ≤ |X i j * B i j| := le_abs_self _
      _ = |X i j| * |B i j| := abs_mul _ _
      _ ≤ |X i j| * r := mul_le_mul_of_nonneg_left (hB i j) (abs_nonneg _)
      _ = r * |X i j| := mul_comm _ _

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

theorem adam_damping_identity_holds : adam_damping_identity := by
  intro b2 hb2 hb2' c hc g v v' hv0 hv0' hv hv' t
  rw [second_moment_scale b2 c g v v' hv0 hv0' hv hv' t, mul_div_assoc]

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
