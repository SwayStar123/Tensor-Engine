/- Helper lemmas of area Pairing (namespace `TensorEngine.Pairing`, so they cannot clash with other areas'
   helpers): double sums over matrix entries, the damped elementwise pairing g * g / (|g| + eps), Frobenius inner
   products of rotated / SVD-form matrices, positive-definite pairing, the clamped damped inverse root (Shampoo),
   Newton-Schulz of zero, and the second moment of a sum of pairwise independent terms. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Data.Finset.Basic
import Mathlib.LinearAlgebra.Matrix.BilinearForm
import Mathlib.MeasureTheory.Measure.MeasureSpaceDef
import Mathlib.Basic.Real.Sign
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FieldSimp
import TensorEngine.Proofs.UpdatesBasic

open MeasureTheory ProbabilityTheory Matrix

namespace TensorEngine.Pairing

variable {m n : ℕ}

/-! ### Double sums over entries -/

lemma exists_ne_of_ne_zero {G : Fin m → Fin n → ℝ} (h : G ≠ 0) : ∃ i j, G i j ≠ 0 := by
  by_contra hc
  push Not at hc
  exact h (funext fun i => funext fun j => hc i j)

lemma dsum_pos {f : Fin m → Fin n → ℝ} (h0 : ∀ i j, 0 ≤ f i j) (h : ∃ i j, 0 < f i j) :
    0 < ∑ i, ∑ j, f i j := by
  obtain ⟨i, j, hij⟩ := h
  refine Finset.sum_pos' (fun i _ => Finset.sum_nonneg fun j _ => h0 i j) ⟨i, Finset.mem_univ _, ?_⟩
  exact Finset.sum_pos' (fun j _ => h0 i j) ⟨j, Finset.mem_univ _, hij⟩

lemma dsum_sq_pos {G : Fin m → Fin n → ℝ} (h : G ≠ 0) : 0 < ∑ i, ∑ j, G i j ^ 2 := by
  obtain ⟨i, j, hij⟩ := exists_ne_of_ne_zero h
  exact dsum_pos (fun i j => sq_nonneg _) ⟨i, j, by positivity⟩

/-- ||G||_F² ≤ ||G||_1². -/
lemma l1_sq_ge (G : Fin m → Fin n → ℝ) : ∑ i, ∑ j, G i j ^ 2 ≤ (∑ i, ∑ j, |G i j|) ^ 2 := by
  calc ∑ i, ∑ j, G i j ^ 2 = ∑ i, ∑ j, |G i j| ^ 2 := by simp only [sq_abs]
    _ ≤ ∑ i, (∑ j, |G i j|) ^ 2 :=
        Finset.sum_le_sum fun i _ => Finset.sum_sq_le_sq_sum_of_nonneg fun j _ => abs_nonneg _
    _ ≤ (∑ i, ∑ j, |G i j|) ^ 2 :=
        Finset.sum_sq_le_sq_sum_of_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _

/-- ||G||_F ≤ ||G||_1. -/
lemma sqrt_dsum_sq_le (G : Fin m → Fin n → ℝ) : Real.sqrt (∑ i, ∑ j, G i j ^ 2) ≤ ∑ i, ∑ j, |G i j| := by
  rw [Real.sqrt_le_left (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => abs_nonneg _)]
  exact l1_sq_ge G

lemma le_sqrt_sum_sq {r : ℕ} (s : Fin r → ℝ) (k : Fin r) : s k ≤ Real.sqrt (∑ k', s k' ^ 2) :=
  (le_abs_self _).trans (Real.abs_le_sqrt
    (Finset.single_le_sum (f := fun k' => s k' ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ k)))

/-- ||s||_2 ≤ ||s||_1 for s ≥ 0. -/
lemma sqrt_sum_sq_le_sum {r : ℕ} (s : Fin r → ℝ) (hs : ∀ k, 0 ≤ s k) :
    Real.sqrt (∑ k, s k ^ 2) ≤ ∑ k, s k := by
  rw [Real.sqrt_le_left (Finset.sum_nonneg fun k _ => hs k)]
  exact Finset.sum_sq_le_sq_sum_of_nonneg fun k _ => hs k

/-! ### Signs -/

lemma mul_real_sign' (r : ℝ) : r * Real.sign r = |r| := by
  rcases lt_trichotomy r 0 with h | h | h
  · rw [Real.sign_of_neg h, abs_of_neg h]; ring
  · rw [h, Real.sign_zero]; simp
  · rw [Real.sign_of_pos h, abs_of_pos h]; ring

lemma real_sign_mul_pos {g c : ℝ} (hc : 0 < c) : Real.sign (g * c) = Real.sign g := by
  rcases lt_trichotomy g 0 with h | h | h
  · rw [Real.sign_of_neg h, Real.sign_of_neg (mul_neg_of_neg_of_pos h hc)]
  · rw [h, zero_mul]
  · rw [Real.sign_of_pos h, Real.sign_of_pos (mul_pos h hc)]

/-! ### The damped elementwise pairing g * (g / (|g| + ε)) (Adam step 1, SOAP step 1) -/

variable {ε : ℝ}

lemma damped_pair_nonneg (g : ℝ) (hε : 0 ≤ ε) : 0 ≤ g * (g / (|g| + ε)) := by
  rw [← mul_div_assoc]
  exact div_nonneg (mul_self_nonneg g) (by positivity)

lemma damped_pair_pos {g : ℝ} (hg : g ≠ 0) (hε : 0 ≤ ε) : 0 < g * (g / (|g| + ε)) := by
  rw [← mul_div_assoc]
  have : 0 < |g| := abs_pos.2 hg
  exact div_pos (mul_self_pos.2 hg) (by linarith)

/-- Tangent bound of g² / (|g| + ε) at slope l, charging ε only on a nonzero entry: summed and optimised over l it
gives the Cauchy-Schwarz bound ‖G‖₁² / (‖G‖₁ + nnz ε). -/
lemma damped_pair_tangent (g l : ℝ) (hε : 0 ≤ ε) :
    2 * l * |g| - l ^ 2 * (|g| + (if g = 0 then (0 : ℝ) else 1) * ε) ≤ g * (g / (|g| + ε)) := by
  by_cases hg : g = 0
  · simp [hg]
  · have hd : 0 < |g| + ε := by have := abs_pos.2 hg; linarith
    simp only [hg, ↓reduceIte, one_mul]
    rw [← mul_div_assoc, le_div_iff₀ hd, ← abs_mul_abs_self g]
    nlinarith [sq_nonneg (|g| - l * (|g| + ε))]

/-- g² / (|g| + ε) ≥ |g| - ε. -/
lemma damped_pair_ge (g : ℝ) (hε : 0 ≤ ε) : |g| - ε ≤ g * (g / (|g| + ε)) := by
  rcases (add_nonneg (abs_nonneg g) hε).lt_or_eq with hd | hd
  · rw [← mul_div_assoc, le_div_iff₀ hd]
    nlinarith [sq_abs g, sq_nonneg ε]
  · have hg : |g| = 0 := by linarith [abs_nonneg g]
    have he : ε = 0 := by linarith [abs_nonneg g]
    rw [hg, he, abs_eq_zero.mp hg]
    simp

lemma damped_pair_half {g : ℝ} (hg : g ≠ 0) (hε : 0 ≤ ε) (hεg : ε ≤ |g|) :
    1 / 2 ≤ |g / (|g| + ε)| ∧ |g| / 2 ≤ g * (g / (|g| + ε)) := by
  have hpos : 0 < |g| := abs_pos.2 hg
  have hd : 0 < |g| + ε := by linarith
  refine ⟨?_, ?_⟩
  · rw [abs_div, abs_of_pos hd, le_div_iff₀ hd]
    linarith
  · rw [← mul_div_assoc, le_div_iff₀ hd]
    nlinarith [sq_abs g]

/-! ### Frobenius inner products -/

/-- <X, Y>_F = trace (Xᵀ Y). -/
lemma frob_eq_trace {p q : ℕ} (X Y : Matrix (Fin p) (Fin q) ℝ) :
    ∑ i, ∑ j, X i j * Y i j = trace (X.transpose * Y) := by
  simp only [trace, diag, Matrix.mul_apply, transpose_apply]
  exact Finset.sum_comm

/-- <G, A X Bᵀ>_F = <Aᵀ G B, X>_F. -/
lemma frob_conj {p q k l : ℕ} (G : Matrix (Fin p) (Fin q) ℝ) (A : Matrix (Fin p) (Fin k) ℝ)
    (X : Matrix (Fin k) (Fin l) ℝ) (B : Matrix (Fin q) (Fin l) ℝ) :
    ∑ i, ∑ j, G i j * (A * X * B.transpose) i j = ∑ a, ∑ b, (A.transpose * G * B) a b * X a b := by
  rw [frob_eq_trace, frob_eq_trace, ← Matrix.mul_assoc, ← Matrix.mul_assoc, trace_mul_comm,
    ← Matrix.mul_assoc, ← Matrix.mul_assoc]
  congr 2
  rw [transpose_mul, transpose_mul, transpose_transpose, Matrix.mul_assoc]

/-- ||Aᵀ G B||_F = ||G||_F for orthogonal A, B. -/
lemma frob_sq_conj {p q : ℕ} {A : Matrix (Fin p) (Fin p) ℝ} {B : Matrix (Fin q) (Fin q) ℝ}
    (hA : A.transpose * A = 1) (hB : B.transpose * B = 1) (G : Matrix (Fin p) (Fin q) ℝ) :
    ∑ i, ∑ j, (A.transpose * G * B) i j ^ 2 = ∑ i, ∑ j, G i j ^ 2 := by
  have hA' : A * A.transpose = 1 := mul_eq_one_comm.mp hA
  have hB' : B * B.transpose = 1 := mul_eq_one_comm.mp hB
  simp only [sq]
  rw [frob_eq_trace, frob_eq_trace]
  calc trace ((A.transpose * G * B).transpose * (A.transpose * G * B))
      = trace (B.transpose * (G.transpose * G * B)) := by
        congr 1
        rw [transpose_mul, transpose_mul, transpose_transpose]
        simp only [Matrix.mul_assoc]
        rw [← Matrix.mul_assoc A, hA', Matrix.one_mul]
    _ = trace (G.transpose * G) := by
        rw [trace_mul_comm, Matrix.mul_assoc, hB', Matrix.mul_one]

/-- <U D_s Vᵀ, U D_d Vᵀ>_F = Σ s d for orthonormal columns. -/
lemma frob_inner_svd {p q r : ℕ} {U : Matrix (Fin p) (Fin r) ℝ} {V : Matrix (Fin q) (Fin r) ℝ}
    (hU : U.transpose * U = 1) (hV : V.transpose * V = 1) (s d : Fin r → ℝ) :
    ∑ i, ∑ j, (U * diagonal s * V.transpose) i j * (U * diagonal d * V.transpose) i j = ∑ k, s k * d k := by
  rw [frob_eq_trace, Updates.svd_transpose, Updates.svd_mul hU, trace_mul_comm, ← Matrix.mul_assoc, hV,
    Matrix.one_mul, trace_diagonal]

/-! ### Positive-definite preconditioners -/

/-- <G, A G B>_F > 0 for positive-definite A, B and G ≠ 0. -/
lemma posDef_pairing {A : Matrix (Fin m) (Fin m) ℝ} {B : Matrix (Fin n) (Fin n) ℝ} {G : Matrix (Fin m) (Fin n) ℝ}
    (hA : A.PosDef) (hB : B.PosDef) (hG : G ≠ 0) : 0 < ∑ i, ∑ j, G i j * (A * G * B) i j := by
  have hK : (Matrix.kroneckerMap (· * ·) A B.transpose).PosDef := hA.kronecker hB.transpose
  set v : Fin m × Fin n → ℝ := fun p => G p.1 p.2 with hv
  have hv0 : v ≠ 0 := by
    intro h
    apply hG
    funext i j
    exact congrFun h (i, j)
  have hpos := hK.dotProduct_mulVec_pos hv0
  have heq : star v ⬝ᵥ (Matrix.kroneckerMap (· * ·) A B.transpose *ᵥ v)
      = ∑ i, ∑ j, G i j * (A * G * B) i j := by
    simp only [star_trivial, dotProduct, mulVec, Fintype.sum_prod_type, hv, kroneckerMap_apply,
      transpose_apply, Matrix.mul_apply]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun l _ => ?_
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun k _ => by ring
  rwa [heq] at hpos

open scoped MatrixOrder in
/-- Shampoo's executed damped inverse root, eigenvalues clamped below at ε then raised to -e
    (`calculus.Kronecker.inverse_root`), as the continuous functional calculus: positive definite for ε > 0. -/
lemma cfc_damped_root_posDef {p q : ℕ} (G : Matrix (Fin p) (Fin q) ℝ) (hε : 0 < ε) (e : ℝ) :
    (cfc (fun x => (max (x + ε) ε) ^ (-e)) (G * G.transpose)).PosDef := by
  have hsa : IsSelfAdjoint (G * G.transpose) := by
    have := isHermitian_mul_conjTranspose_self G
    rwa [conjTranspose_eq_transpose_of_trivial] at this
  have hcont : Continuous fun x : ℝ => (max (x + ε) ε) ^ (-e) :=
    ((continuous_id.add continuous_const).max continuous_const).rpow_const fun x =>
      Or.inl (ne_of_gt (lt_of_lt_of_le hε (le_max_right _ _)))
  rw [← isStrictlyPositive_iff_posDef, cfc_isStrictlyPositive_iff _ _ hcont.continuousOn hsa]
  intro x _
  exact Real.rpow_pos_of_pos (lt_of_lt_of_le hε (le_max_right _ _)) _

/-! ### Newton-Schulz of zero -/

lemma orthogonalise_zero (steps : ℕ) (eps : ℝ) :
    Ops.orthogonalise steps eps (fun (_ : Fin m) (_ : Fin n) => (0 : ℝ)) = fun _ _ => 0 := by
  have hstep : ∀ {p q : ℕ}, Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC (0 : Matrix (Fin p) (Fin q) ℝ) = 0 := by
    intro p q
    simp [Ops.nsStepMatrix]
  have hiter : ∀ {p q : ℕ} (k : ℕ),
      (Ops.nsStepMatrix Ops.nsA Ops.nsB Ops.nsC)^[k] (0 : Matrix (Fin p) (Fin q) ℝ) = 0 :=
    fun k => Function.iterate_fixed hstep k
  have h := Ops.orthogonalise_eq (m := m) (n := n) steps eps (fun _ _ => 0)
  have h0 : Matrix.of (fun (_ : Fin m) (_ : Fin n) => (0 : ℝ)) = 0 := rfl
  rw [h0, smul_zero] at h
  split_ifs at h
  · rw [transpose_zero, hiter, transpose_zero] at h
    funext i j
    exact congrFun (congrFun h i) j
  · rw [hiter] at h
    funext i j
    exact congrFun (congrFun h i) j

/-! ### Sphere steps -/

/-- Σ Σ (c f - g) = c Σ Σ f - Σ Σ g. -/
lemma dsum_smul_sub (f g : Fin m → Fin n → ℝ) (c : ℝ) :
    ∑ i, ∑ j, (c * f i j - g i j) = c * ∑ i, ∑ j, f i j - ∑ i, ∑ j, g i j := by
  simp only [Finset.sum_sub_distrib, Finset.mul_sum]

/-- ||W - e u||² = ||W||² - 2 e <W, u> + e² ||u||². -/
lemma dsum_quad (W u : Fin m → Fin n → ℝ) (e : ℝ) :
    ∑ i, ∑ j, (W i j - e * u i j) ^ 2
      = ∑ i, ∑ j, W i j ^ 2 - 2 * e * ∑ i, ∑ j, W i j * u i j + e ^ 2 * ∑ i, ∑ j, u i j ^ 2 := by
  rw [show ∑ i, ∑ j, (W i j - e * u i j) ^ 2
      = ∑ i, ∑ j, (W i j ^ 2 - 2 * e * (W i j * u i j) + e ^ 2 * u i j ^ 2) from
    Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring]
  simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- The executed retraction path e ↦ (ρ / ||W - e u||) (W - e u), entrywise, has derivative
    (<W, u> / ρ²) W - u at e = 0 (ρ = ||W|| > 0). -/
lemma retract_hasDerivAt (W u : Fin m → Fin n → ℝ) (hS : 0 < ∑ i, ∑ j, W i j ^ 2) (i : Fin m) (j : Fin n) :
    HasDerivAt (fun e : ℝ => Real.sqrt (∑ i', ∑ j', W i' j' ^ 2)
        / Real.sqrt (∑ i', ∑ j', (W i' j' - e * u i' j') ^ 2) * (W i j - e * u i j))
      ((∑ i', ∑ j', W i' j' * u i' j') / (∑ i', ∑ j', W i' j' ^ 2) * W i j - u i j) 0 := by
  set S0 := ∑ i', ∑ j', W i' j' ^ 2 with hS0
  set a := ∑ i', ∑ j', W i' j' * u i' j' with ha
  set b := ∑ i', ∑ j', u i' j' ^ 2 with hb
  have hfun : (fun e : ℝ => Real.sqrt S0 / Real.sqrt (∑ i', ∑ j', (W i' j' - e * u i' j') ^ 2) * (W i j - e * u i j))
      = fun e : ℝ => Real.sqrt S0 / Real.sqrt (S0 - 2 * e * a + e ^ 2 * b) * (W i j - e * u i j) := by
    funext e
    rw [dsum_quad]
  rw [hfun]
  have hq : HasDerivAt (fun e : ℝ => S0 - 2 * e * a + e ^ 2 * b) (-(2 * a)) 0 := by
    have h := (((hasDerivAt_id (0 : ℝ)).const_mul (2 * a)).neg.add
      ((hasDerivAt_pow 2 (0 : ℝ)).mul_const b)).const_add S0
    convert h using 1
    · funext e
      simp only [Pi.add_apply, Pi.neg_apply, id]
      ring
    · simp
  have hq0 : S0 - 2 * 0 * a + (0 : ℝ) ^ 2 * b = S0 := by ring
  have hsq0 : Real.sqrt (S0 - 2 * 0 * a + (0 : ℝ) ^ 2 * b) ≠ 0 := by
    rw [hq0]; exact (Real.sqrt_pos.2 hS).ne'
  have hN := hq.sqrt (by rw [hq0]; exact hS.ne')
  have hD := (hasDerivAt_const (0 : ℝ) (Real.sqrt S0)).div hN hsq0
  have hL : HasDerivAt (fun e : ℝ => W i j - e * u i j) (-(u i j)) 0 := by
    have := ((hasDerivAt_id (0 : ℝ)).mul_const (u i j)).const_sub (W i j)
    simpa using this
  refine (hD.mul hL).congr_deriv ?_
  simp only [Pi.div_apply, hq0]
  have hρ : Real.sqrt S0 ≠ 0 := (Real.sqrt_pos.2 hS).ne'
  have hρ2 : Real.sqrt S0 ^ 2 = S0 := Real.sq_sqrt hS.le
  field_simp
  rw [hρ2]
  ring

/-! ### Second moment of a sum of pairwise independent terms -/

section Probability

variable {Ω : Type*} [MeasureSpace Ω]

lemma indep_products {a b : ℕ} {X Y : Ω → (Fin a → ℝ) × (Fin b → ℝ)} (h : IndepFun X Y) (i : Fin a) (j : Fin b) :
    IndepFun (fun ω => (X ω).1 i * (X ω).2 j) (fun ω => (Y ω).1 i * (Y ω).2 j) := by
  have hf : Measurable fun v : (Fin a → ℝ) × (Fin b → ℝ) => v.1 i * v.2 j :=
    ((measurable_pi_apply i).comp measurable_fst).mul ((measurable_pi_apply j).comp measurable_snd)
  exact h.comp hf hf

/-- E(Σ_p Z_p)² = P s + P (P - 1) μ² for pairwise independent Z_p with mean μ and second moment s. -/
lemma pairwise_sum_sq {P : ℕ} (Z : Fin P → Ω → ℝ) (μ s : ℝ) (hind : ∀ p q, p ≠ q → IndepFun (Z p) (Z q))
    (hL2 : ∀ p, MemLp (Z p) 2) (hmean : ∀ p, ∫ ω, Z p ω = μ) (hsq : ∀ p, ∫ ω, Z p ω ^ 2 = s) :
    ∫ ω, (∑ p, Z p ω) ^ 2 = (P : ℝ) * s + (P : ℝ) * ((P : ℝ) - 1) * μ ^ 2 := by
  have hcross : ∀ p q, ∫ ω, Z p ω * Z q ω = μ ^ 2 + if p = q then s - μ ^ 2 else 0 := by
    intro p q
    split_ifs with h
    · subst h
      rw [← hsq p]
      simp [sq]
    · rw [(hind p q h).integral_fun_mul_eq_mul_integral (hL2 p).aestronglyMeasurable
        (hL2 q).aestronglyMeasurable, hmean p, hmean q, sq, add_zero]
  have hint : ∀ p q, Integrable (fun ω => Z p ω * Z q ω) := fun p q => (hL2 p).integrable_mul (hL2 q)
  calc ∫ ω, (∑ p, Z p ω) ^ 2 = ∫ ω, ∑ p, ∑ q, Z p ω * Z q ω := by
        congr 1
        ext ω
        rw [sq, Finset.sum_mul_sum]
    _ = ∑ p, ∑ q, ∫ ω, Z p ω * Z q ω := by
        rw [integral_finsetSum _ fun p _ => integrable_finsetSum _ fun q _ => hint p q]
        exact Finset.sum_congr rfl fun p _ => integral_finsetSum _ fun q _ => hint p q
    _ = (P : ℝ) * s + (P : ℝ) * ((P : ℝ) - 1) * μ ^ 2 := by
        simp only [hcross, Finset.sum_add_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

end Probability

end TensorEngine.Pairing
