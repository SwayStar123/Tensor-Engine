/- Signed row and column permutations: they preserve the iid Gaussian matrix law (so a function's mean is the mean
   of its pullback) and commute with the executed Newton-Schulz map. -/
import TensorEngine.OpsReal.Updates
import TensorEngine.Proofs.PostFilter.CoordShift

open MeasureTheory ProbabilityTheory

noncomputable section

namespace TensorEngine.PostFilter

section Law

variable {ι : Type*} [Fintype ι]

/-- x ↦ (k ↦ c_k x_(e k)), c_k = ±1, preserves iid centred Gaussian coordinates. -/
lemma map_signed_perm (v : NNReal) (e : Equiv.Perm ι) {c : ι → ℝ} (hc : ∀ k, c k = 1 ∨ c k = -1) :
    (Measure.pi fun _ : ι => gaussianReal 0 v).map (fun x k => c k * x (e k)) =
      Measure.pi fun _ : ι => gaussianReal 0 v := by
  refine (Measure.pi_eq fun s hs => ?_).symm
  have hT : Measurable fun (x : ι → ℝ) k => c k * x (e k) := by fun_prop
  rw [Measure.map_apply hT (MeasurableSet.univ_pi hs)]
  have hpre : (fun (x : ι → ℝ) k => c k * x (e k)) ⁻¹' Set.univ.pi s =
      Set.univ.pi fun j => (fun y : ℝ => c (e.symm j) * y) ⁻¹' s (e.symm j) := by
    ext x
    simp only [Set.mem_preimage, Set.mem_univ_pi]
    constructor
    · intro h j
      simpa using h (e.symm j)
    · intro h k
      simpa using h (e k)
  rw [hpre, Measure.pi_pi, ← Equiv.prod_comp e.symm fun k => gaussianReal 0 v (s k)]
  refine Finset.prod_congr rfl fun j _ => ?_
  rw [← Measure.map_apply (measurable_const_mul _) (hs _), gaussianReal_map_const_mul]
  rcases hc (e.symm j) with h | h <;> simp [h]

end Law

section Matrix

variable {m n : ℕ}

/-- g ↦ P g R for signed permutations P, R. -/
def signedPerm (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n)) (a : Fin m → ℝ) (b : Fin n → ℝ)
    (g : Fin m → Fin n → ℝ) : Fin m → Fin n → ℝ := fun i j => a i * b j * g (σ i) (τ j)

lemma sign_mul_sign {x y : ℝ} (hx : x = 1 ∨ x = -1) (hy : y = 1 ∨ y = -1) : x * y = 1 ∨ x * y = -1 := by
  rcases hx with h | h <;> rcases hy with h' | h' <;> simp [h, h']

lemma integral_signedPerm (v : NNReal) (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n)) {a : Fin m → ℝ}
    {b : Fin n → ℝ} (ha : ∀ i, a i = 1 ∨ a i = -1) (hb : ∀ j, b j = 1 ∨ b j = -1)
    {F : (Fin m → Fin n → ℝ) → ℝ} (hF : Measurable F) :
    ∫ g, F (signedPerm σ τ a b g) ∂(Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 v) =
      ∫ g, F g ∂(Measure.pi fun _ : Fin m => Measure.pi fun _ : Fin n => gaussianReal 0 v) := by
  have hc : Measurable (MeasurableEquiv.curry (Fin m) (Fin n) ℝ) := MeasurableEquiv.measurable _
  simp_rw [matrix_gaussian_eq_curry, integral_map_equiv]
  have hT : Measurable fun (x : Fin m × Fin n → ℝ) k => a k.1 * b k.2 * x ((σ.prodCongr τ) k) := by fun_prop
  have h := map_signed_perm v (σ.prodCongr τ) (c := fun k => a k.1 * b k.2)
    (fun k => sign_mul_sign (ha k.1) (hb k.2))
  conv_rhs => rw [← h]
  refine Eq.trans ?_ (integral_map hT.aemeasurable (hF.comp hc).aestronglyMeasurable).symm
  rfl

end Matrix

section NewtonSchulz

open Ops Matrix

variable {p q : ℕ}

/-- The signed permutation matrix with a_i at (i, σ i). -/
def signedMatrix (σ : Equiv.Perm (Fin p)) (a : Fin p → ℝ) : Matrix (Fin p) (Fin p) ℝ :=
  Matrix.of fun i k => if σ i = k then a i else 0

lemma signedMatrix_transpose_mul (σ : Equiv.Perm (Fin p)) {a : Fin p → ℝ} (ha : ∀ i, a i = 1 ∨ a i = -1) :
    (signedMatrix σ a).transpose * signedMatrix σ a = 1 := by
  ext k k'
  simp only [Matrix.mul_apply, Matrix.transpose_apply, signedMatrix, Matrix.of_apply, Matrix.one_apply]
  rw [Finset.sum_eq_single (σ.symm k)]
  · have h : a (σ.symm k) * a (σ.symm k) = 1 := by rcases ha (σ.symm k) with h | h <;> simp [h]
    by_cases hk : k = k'
    · subst hk
      simp [h]
    · simp [hk]
  · intro i _ hi
    have : σ i ≠ k := fun h => hi (by rw [← h, Equiv.symm_apply_apply])
    simp [this]
  · simp

lemma signedMatrix_mul_apply (σ : Equiv.Perm (Fin p)) (τ : Equiv.Perm (Fin q)) (a : Fin p → ℝ) (b : Fin q → ℝ)
    (M : Matrix (Fin p) (Fin q) ℝ) (i : Fin p) (j : Fin q) :
    (signedMatrix σ a * M * (signedMatrix τ b).transpose) i j = a i * b j * M (σ i) (τ j) := by
  simp only [Matrix.mul_apply, Matrix.transpose_apply, signedMatrix, Matrix.of_apply, ite_mul, zero_mul,
    mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  ring

lemma nsStepMatrix_conj (a b c : ℝ) {P : Matrix (Fin p) (Fin p) ℝ} {R : Matrix (Fin q) (Fin q) ℝ}
    (hP : P.transpose * P = 1) (hR : R * R.transpose = 1) (X : Matrix (Fin p) (Fin q) ℝ) :
    nsStepMatrix a b c (P * X * R) = P * nsStepMatrix a b c X * R := by
  have hS : (P * X * R) * (P * X * R).transpose = P * (X * X.transpose) * P.transpose := by
    rw [Matrix.transpose_mul, Matrix.transpose_mul]
    calc P * X * R * (R.transpose * (X.transpose * P.transpose))
        = P * X * (R * R.transpose) * X.transpose * P.transpose := by simp only [Matrix.mul_assoc]
      _ = P * (X * X.transpose) * P.transpose := by rw [hR, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have hSS : ∀ A B : Matrix (Fin p) (Fin p) ℝ, P * A * P.transpose * (P * B * P.transpose) =
      P * (A * B) * P.transpose := fun A B => by
    calc P * A * P.transpose * (P * B * P.transpose)
        = P * A * (P.transpose * P) * B * P.transpose := by simp only [Matrix.mul_assoc]
      _ = P * (A * B) * P.transpose := by rw [hP, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  have hX : ∀ A : Matrix (Fin p) (Fin p) ℝ, P * A * P.transpose * (P * X * R) = P * (A * X) * R := fun A => by
    calc P * A * P.transpose * (P * X * R)
        = P * A * (P.transpose * P) * X * R := by simp only [Matrix.mul_assoc]
      _ = P * (A * X) * R := by rw [hP, Matrix.mul_one]; simp only [Matrix.mul_assoc]
  simp only [nsStepMatrix, hS]
  rw [show c • (P * (X * X.transpose) * P.transpose) = P * (c • (X * X.transpose)) * P.transpose by simp,
    hSS, show b • (P * (X * X.transpose) * P.transpose) = P * (b • (X * X.transpose)) * P.transpose by simp,
    ← Matrix.add_mul, ← Matrix.mul_add, hX]
  simp [Matrix.mul_add, Matrix.add_mul]

lemma nsStepMatrix_iterate_conj (a b c : ℝ) {P : Matrix (Fin p) (Fin p) ℝ} {R : Matrix (Fin q) (Fin q) ℝ}
    (hP : P.transpose * P = 1) (hR : R * R.transpose = 1) (k : ℕ) (X : Matrix (Fin p) (Fin q) ℝ) :
    (nsStepMatrix a b c)^[k] (P * X * R) = P * (nsStepMatrix a b c)^[k] X * R := by
  induction k with
  | zero => rfl
  | succ k ih => rw [Function.iterate_succ_apply', Function.iterate_succ_apply', ih, nsStepMatrix_conj a b c hP hR]

lemma orthogonalise_signedPerm {m n : ℕ} (steps : ℕ) (eps : ℝ) (σ : Equiv.Perm (Fin m)) (τ : Equiv.Perm (Fin n))
    {a : Fin m → ℝ} {b : Fin n → ℝ} (ha : ∀ i, a i = 1 ∨ a i = -1) (hb : ∀ j, b j = 1 ∨ b j = -1)
    (g : Fin m → Fin n → ℝ) :
    orthogonalise steps eps (signedPerm σ τ a b g) = signedPerm σ τ a b (orthogonalise steps eps g) := by
  set P := signedMatrix σ a
  set R := (signedMatrix τ b).transpose
  have hP : P.transpose * P = 1 := signedMatrix_transpose_mul σ ha
  have hR : R * R.transpose = 1 := by
    simp only [R, Matrix.transpose_transpose]
    exact signedMatrix_transpose_mul τ hb
  have hRt : R.transpose.transpose * R.transpose = 1 := by rwa [Matrix.transpose_transpose]
  have hPt : P.transpose * P.transpose.transpose = 1 := by rwa [Matrix.transpose_transpose]
  have hof : ∀ M : Fin m → Fin n → ℝ, Matrix.of (signedPerm σ τ a b M) = P * Matrix.of M * R := fun M => by
    ext i j
    exact (signedMatrix_mul_apply σ τ a b (Matrix.of M) i j).symm
  have hfrob : ∑ i, ∑ j, signedPerm σ τ a b g i j ^ 2 = ∑ i, ∑ j, g i j ^ 2 := by
    have hsq : ∀ i j, signedPerm σ τ a b g i j ^ 2 = g (σ i) (τ j) ^ 2 := fun i j => by
      have h1 : a i ^ 2 = 1 := by rcases ha i with h | h <;> simp [h]
      have h2 : b j ^ 2 = 1 := by rcases hb j with h | h <;> simp [h]
      simp only [signedPerm, mul_pow, h1, h2, one_mul]
    simp only [hsq]
    rw [← Equiv.sum_comp σ fun i => ∑ j, g i j ^ 2]
    exact Finset.sum_congr rfl fun i _ => Equiv.sum_comp τ fun j => g (σ i) j ^ 2
  have key : Matrix.of (orthogonalise steps eps (signedPerm σ τ a b g)) =
      P * Matrix.of (orthogonalise steps eps g) * R := by
    rw [orthogonalise_eq, orthogonalise_eq, hfrob, hof]
    have hc : ∀ c : ℝ, c • (P * Matrix.of g * R) = P * (c • Matrix.of g) * R := fun c => by
      rw [Matrix.mul_smul, Matrix.smul_mul]
    rw [hc]
    split_ifs
    · have ht : ∀ X : Matrix (Fin m) (Fin n) ℝ, (P * X * R).transpose = R.transpose * X.transpose * P.transpose :=
        fun X => by simp only [Matrix.transpose_mul, Matrix.mul_assoc]
      rw [ht, nsStepMatrix_iterate_conj _ _ _ hRt hPt]
      simp only [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.mul_assoc]
    · rw [nsStepMatrix_iterate_conj _ _ _ hP hR]
  funext i j
  have h := congrFun (congrFun key i) j
  rw [← hof] at h
  exact h

end NewtonSchulz

end TensorEngine.PostFilter
