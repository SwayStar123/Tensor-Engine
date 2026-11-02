import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.SpecialFunctions.Artanh
import TensorEngine.Proofs.UniformInTime.Core
import TensorEngine.Proofs.Programs.General.X.MlpDefs

/-! Deterministic estimates for the executed μP tanh network with a single unit input. -/

open scoped BigOperators Matrix.Norms.L2Operator
open TensorEngine.Programs.GenX

namespace TensorEngine.UniformInTime.Tanh

noncomputable section

/-- The tanh derivative, written without a reciprocal hyperbolic function. -/
def D (x : ℝ) : ℝ := 1 - Real.tanh x ^ 2

lemma D_interval (x : ℝ) : 0 ≤ D x ∧ D x ≤ 1 := by
  have h := (Real.tanh_sq_lt_one x).le
  constructor <;> dsimp [D] <;> nlinarith [sq_nonneg (Real.tanh x)]

lemma tanh_deriv (x : ℝ) : HasDerivAt Real.tanh (D x) x := by
  have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x)
    (ne_of_gt (Real.cosh_pos x))
  convert h using 1
  · funext z
    exact Real.tanh_eq_sinh_div_cosh z
  dsimp [D]
  rw [Real.tanh_eq_sinh_div_cosh]
  field_simp [ne_of_gt (Real.cosh_pos x)]

lemma tanh_sub_le (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| := by
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (s := Set.univ) (f := Real.tanh) (f' := D) (C := 1)
    (fun t _ => (tanh_deriv t).hasDerivWithinAt)
    (fun t _ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (D_interval t).1]
      exact (D_interval t).2)
    convex_univ (Set.mem_univ y) (Set.mem_univ x)
  simpa only [Real.norm_eq_abs, one_mul] using h

lemma D_sub_le (x y : ℝ) : |D x - D y| ≤ 2 * |x - y| := by
  have he : D x - D y = -(Real.tanh x - Real.tanh y) * (Real.tanh x + Real.tanh y) := by
    dsimp [D]
    ring
  rw [he, abs_mul, abs_neg]
  have hb : |Real.tanh x + Real.tanh y| ≤ 2 :=
    (abs_add_le _ _).trans (by linarith [Real.abs_tanh_lt_one x, Real.abs_tanh_lt_one y])
  calc
    _ ≤ |x - y| * 2 := mul_le_mul (tanh_sub_le x y) hb (abs_nonneg _) (abs_nonneg _)
    _ = _ := by ring

/-- The activation satisfies the fixed-time program's Lipschitz hypothesis. -/
theorem tanh_lip : Lip Real.tanh := ⟨1, by norm_num, by simpa using tanh_sub_le⟩

/-- The derivative satisfies the fixed-time program's Lipschitz hypothesis. -/
theorem D_lip : Lip D := ⟨2, by norm_num, D_sub_le⟩

/-- The derivative is bounded by the fixed-time program's unit envelope. -/
theorem D_bounds (x : ℝ) : |D x| ≤ 1 := by
  rw [abs_of_nonneg (D_interval x).1]
  exact (D_interval x).2

/-- Squared-loss differentiation satisfies the fixed-time program's Lipschitz hypothesis. -/
theorem loss_lip (y : ℝ) : Lip (fun f => f - y) := by
  refine ⟨1, by norm_num, ?_⟩
  intro x z
  simp

lemma D_fourth (x y : ℝ) : (D x - D y) ^ 4 ≤ 4 * (x - y) ^ 2 := by
  have hsmall : |D x - D y| ≤ 1 := by
    rw [abs_le]
    have := D_interval x
    have := D_interval y
    constructor <;> linarith
  have hlarge := D_sub_le x y
  have hs : (D x - D y) ^ 2 ≤ 1 := (sq_le_one_iff_abs_le_one _).mpr hsmall
  have hl : (D x - D y) ^ 2 ≤ (2 * |x - y|) ^ 2 :=
    by simpa only [sq_abs] using (sq_le_sq₀ (abs_nonneg _) (by positivity)).mpr hlarge
  nlinarith [sq_nonneg (D x - D y), sq_abs (x - y)]

variable {n : ℕ}

/-- Euclidean coordinates for the normalized vector norm. -/
def normalized (w : Fin n → ℝ) : EuclideanSpace ℝ (Fin n) :=
  (Real.sqrt n)⁻¹ • WithLp.toLp 2 w

/-- The normalized second norm. -/
def norm₂ (w : Fin n → ℝ) : ℝ := ‖normalized w‖

/-- The normalized fourth norm. -/
def norm₄ (w : Fin n → ℝ) : ℝ := Real.sqrt (norm₂ (fun i => w i ^ 2))

lemma norm₂_sq (w : Fin n → ℝ) : norm₂ w ^ 2 = (∑ i, w i ^ 2) / n := by
  rw [norm₂, normalized, norm_smul, mul_pow, Real.norm_eq_abs, sq_abs,
    inv_pow, Real.sq_sqrt (Nat.cast_nonneg n), EuclideanSpace.real_norm_sq_eq]
  simp [div_eq_mul_inv, mul_comm]

lemma norm₂_nonneg (w : Fin n → ℝ) : 0 ≤ norm₂ w := norm_nonneg _

lemma norm₂_neg (w : Fin n → ℝ) : norm₂ (-w) = norm₂ w := by
  simp [norm₂, normalized]

lemma norm₄_neg (w : Fin n → ℝ) : norm₄ (-w) = norm₄ w := by
  simp [norm₄]

lemma norm₂_add (v w : Fin n → ℝ) : norm₂ (v + w) ≤ norm₂ v + norm₂ w := by
  have he : normalized (v + w) = normalized v + normalized w := by
    ext i
    simp [normalized]
  simpa only [norm₂, he] using norm_add_le (normalized v) (normalized w)

lemma norm₂_le_of_sq (v w : Fin n → ℝ) (h : ∀ i, v i ^ 2 ≤ w i ^ 2) :
    norm₂ v ≤ norm₂ w := by
  have hh : norm₂ v ^ 2 ≤ norm₂ w ^ 2 := by
    rw [norm₂_sq, norm₂_sq]
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => h i) (Nat.cast_nonneg n)
  nlinarith [norm₂_nonneg v, norm₂_nonneg w]

lemma norm₂_const (hn : 0 < n) (c : ℝ) : norm₂ (fun _ : Fin n => c) = |c| := by
  have h := norm₂_sq (fun _ : Fin n => c)
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  simp [hn'] at h
  nlinarith [norm₂_nonneg (fun _ : Fin n => c), abs_nonneg c, sq_abs c]

lemma norm₂_le_const (hn : 0 < n) {v : Fin n → ℝ} {K : ℝ} (h : ∀ i, |v i| ≤ K) : norm₂ v ≤ K := by
  have hK : 0 ≤ K := (abs_nonneg _).trans (h ⟨0, hn⟩)
  calc norm₂ v ≤ norm₂ (fun _ : Fin n => K) :=
        norm₂_le_of_sq _ _ fun i => sq_le_sq' (abs_le.mp (h i)).1 (abs_le.mp (h i)).2
    _ = K := by rw [norm₂_const hn, abs_of_nonneg hK]

lemma normalized_smul (s : ℝ) (v : Fin n → ℝ) : normalized (s • v) = s • normalized v := by
  ext i
  simp [normalized, mul_left_comm]

lemma norm₂_smul (s : ℝ) (v : Fin n → ℝ) : norm₂ (s • v) = |s| * norm₂ v := by
  simp only [norm₂, normalized_smul, norm_smul, Real.norm_eq_abs]

/-- Normalized Cauchy–Schwarz in ℓ¹ form. -/
lemma l1_le (v w : Fin n → ℝ) : (∑ i, |v i * w i|) / n ≤ norm₂ v * norm₂ w := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => |v i|) (fun i => |w i|)
  simp only [sq_abs, ← abs_mul] at hcs
  apply (pow_le_pow_iff_left₀ (by positivity) (mul_nonneg (norm₂_nonneg _) (norm₂_nonneg _))
    two_ne_zero).mp
  rw [mul_pow, norm₂_sq, norm₂_sq, div_pow, div_mul_div_comm, ← sq]
  exact div_le_div_of_nonneg_right hcs (by positivity)

lemma inner_le (v w : Fin n → ℝ) : (∑ i, v i * w i) / n ≤ norm₂ v * norm₂ w :=
  (div_le_div_of_nonneg_right (Finset.sum_le_sum fun _ _ => le_abs_self _) (Nat.cast_nonneg n)).trans
    (l1_le v w)

private lemma norm₄_sq (w : Fin n → ℝ) : norm₄ w ^ 2 = norm₂ (fun i => w i ^ 2) :=
  Real.sq_sqrt (norm₂_nonneg _)

private lemma norm₂_mul (v w : Fin n → ℝ) :
    norm₂ (fun i => v i * w i) ≤ norm₄ v * norm₄ w := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
    (fun i => v i ^ 2) (fun i => w i ^ 2)
  have hcs' := div_le_div_of_nonneg_right hcs (sq_nonneg (n : ℝ))
  have he : norm₂ (fun i => v i * w i) ^ 4 ≤
      (norm₂ (fun i => v i ^ 2) * norm₂ (fun i => w i ^ 2)) ^ 2 := by
    rw [show (4 : ℕ) = 2 * 2 by norm_num, pow_mul, norm₂_sq, div_pow, mul_pow,
      norm₂_sq, norm₂_sq, ← mul_div_mul_comm]
    simpa only [mul_pow, pow_mul, ← pow_two] using hcs'
  have he' : (norm₂ (fun i => v i * w i) ^ 2) ^ 2 ≤
      ((norm₄ v * norm₄ w) ^ 2) ^ 2 := by
    simpa only [mul_pow, norm₄_sq, ← pow_mul] using he
  have hp := Real.sqrt_nonneg (norm₂ (fun i => v i ^ 2))
  have hq := Real.sqrt_nonneg (norm₂ (fun i => w i ^ 2))
  have hs : norm₂ (fun i => v i * w i) ^ 2 ≤ (norm₄ v * norm₄ w) ^ 2 :=
    (sq_le_sq₀ (sq_nonneg _) (sq_nonneg _)).mp he'
  exact (sq_le_sq₀ (norm₂_nonneg _) (mul_nonneg hp hq)).mp hs

private lemma norm₂_le_norm₄ (hn : 0 < n) (v : Fin n → ℝ) : norm₂ v ≤ norm₄ v := by
  have he : norm₄ (fun _ : Fin n => (1 : ℝ)) = 1 := by
    simp [norm₄, norm₂_const hn]
  simpa [he] using norm₂_mul v (fun _ => 1)

lemma norm₂_mul_D (v w : Fin n → ℝ) :
    norm₂ (fun i => v i * D (w i)) ≤ norm₂ v := by
  apply norm₂_le_of_sq
  intro i
  have hb := D_interval (w i)
  have hs : D (w i) ^ 2 ≤ 1 := by nlinarith
  nlinarith [mul_nonneg (sq_nonneg (v i)) (sub_nonneg.mpr hs)]

lemma norm₂_tanh (hn : 0 < n) (w : Fin n → ℝ) :
    norm₂ (fun i => Real.tanh (w i)) ≤ 1 := by
  have h := norm₂_le_of_sq (fun i => Real.tanh (w i)) (fun _ => 1)
    (fun i => by simpa using (Real.tanh_sq_lt_one (w i)).le)
  simpa [norm₂_const hn] using h

lemma norm₂_tanh_sub (w w' : Fin n → ℝ) :
    norm₂ (fun i => Real.tanh (w i) - Real.tanh (w' i)) ≤ norm₂ (w - w') := by
  apply norm₂_le_of_sq
  intro i
  simpa only [sq_abs, Pi.sub_apply] using
    (sq_le_sq₀ (abs_nonneg _) (abs_nonneg _)).mpr (tanh_sub_le (w i) (w' i))

/-- Fourth-power control of e by δ gives the normalized Hölder estimate; the fourth norm avoids any
    maximum-coordinate bound. -/
lemma holder (v e δ : Fin n → ℝ) (he : ∀ i, e i ^ 4 ≤ 4 * δ i ^ 2) :
    norm₂ (fun i => v i * e i) ≤ norm₄ v * Real.sqrt (2 * norm₂ δ) := by
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun i => v i ^ 2) (fun i => e i ^ 2)
  have he4 : ∑ i, (e i ^ 2) ^ 2 ≤ 4 * ∑ i, δ i ^ 2 := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => by
      rw [← pow_mul]
      exact he i
  have hN := norm₂_nonneg (fun i => v i ^ 2)
  have hδ := norm₂_nonneg δ
  rw [norm₄, ← Real.sqrt_mul hN, Real.le_sqrt (norm₂_nonneg _) (by positivity)]
  apply (pow_le_pow_iff_left₀ (sq_nonneg _) (by positivity) two_ne_zero).mp
  rw [mul_pow, mul_pow, norm₂_sq, norm₂_sq, norm₂_sq, div_pow]
  calc (∑ i, (v i * e i) ^ 2) ^ 2 / (n : ℝ) ^ 2
      ≤ (∑ i, (v i ^ 2) ^ 2) * (4 * ∑ i, δ i ^ 2) / (n : ℝ) ^ 2 := by
        refine div_le_div_of_nonneg_right ?_ (by positivity)
        simp only [mul_pow] at hcs ⊢
        exact hcs.trans (mul_le_mul_of_nonneg_left he4 (by positivity))
    _ = _ := by ring

/-- The Hilbert space uses normalized vector coordinates and unscaled matrix coordinates. -/
abbrev State (n : ℕ) := EuclideanSpace ℝ (Fin n ⊕ ((Fin n × Fin n) ⊕ Fin n))

/-- Embed the note's three parameter blocks into Euclidean space. -/
def pack (u : Fin n → ℝ) (A : Matrix (Fin n) (Fin n) ℝ) (a : Fin n → ℝ) : State n :=
  WithLp.toLp 2 (Sum.elim (fun i => u i / Real.sqrt n)
    (Sum.elim (fun ij => A ij.1 ij.2) (fun i => a i / Real.sqrt n)))

def u (θ : State n) (i : Fin n) : ℝ := Real.sqrt n * θ (Sum.inl i)

def A (θ : State n) : Matrix (Fin n) (Fin n) ℝ := fun i j => θ (Sum.inr (Sum.inl (i, j)))

def a (θ : State n) (i : Fin n) : ℝ := Real.sqrt n * θ (Sum.inr (Sum.inr i))

def x (θ : State n) (i : Fin n) : ℝ := Real.tanh (u θ i)

def h (θ : State n) (i : Fin n) : ℝ := ∑ j, A θ i j * x θ j

def z (θ : State n) (i : Fin n) : ℝ := Real.tanh (h θ i)

def out (θ : State n) : ℝ := (∑ i, a θ i * z θ i) / n

def p (θ : State n) (i : Fin n) : ℝ := a θ i * D (h θ i)

def b (θ : State n) (j : Fin n) : ℝ := ∑ i, A θ i j * p θ i

def c (θ : State n) (j : Fin n) : ℝ := D (u θ j) * b θ j

/-- The three blocks of the gradient in the note's Hilbert norm. -/
def G (θ : State n) : State n :=
  pack (c θ) (fun i j => p θ i * x θ j / n) (z θ)

private lemma pack_coords (hn : 0 < n) (θ : State n) : pack (u θ) (A θ) (a θ) = θ := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  ext i
  rcases i with i | (ij | i) <;> simp [pack, u, A, a, hs]

/-- Backpropagation is the gradient in the concrete Hilbert space. -/
theorem hasGradientAt_out (hn : 0 < n) (θ : State n) : HasGradientAt out (G θ) θ := by
  let du (j : Fin n) := Real.sqrt n • (EuclideanSpace.proj (𝕜 := ℝ) (Sum.inl j) : State n →L[ℝ] ℝ)
  let da (i : Fin n) := Real.sqrt n •
    (EuclideanSpace.proj (𝕜 := ℝ) (Sum.inr (Sum.inr i)) : State n →L[ℝ] ℝ)
  let dA (i j : Fin n) :=
    (EuclideanSpace.proj (𝕜 := ℝ) (Sum.inr (Sum.inl (i, j))) : State n →L[ℝ] ℝ)
  have hu (j : Fin n) : HasFDerivAt (fun θ => u θ j) (du j) θ := by
    exact (EuclideanSpace.proj (𝕜 := ℝ) (Sum.inl j) : State n →L[ℝ] ℝ).hasFDerivAt.const_mul (Real.sqrt n)
  have ha (i : Fin n) : HasFDerivAt (fun θ => a θ i) (da i) θ := by
    exact (EuclideanSpace.proj (𝕜 := ℝ) (Sum.inr (Sum.inr i)) : State n →L[ℝ] ℝ).hasFDerivAt.const_mul (Real.sqrt n)
  have hA (i j : Fin n) : HasFDerivAt (fun θ => A θ i j) (dA i j) θ :=
    (dA i j).hasFDerivAt
  have hx (j : Fin n) : HasFDerivAt (fun θ => x θ j) (D (u θ j) • du j) θ :=
    (tanh_deriv _).comp_hasFDerivAt θ (hu j)
  let dh (i : Fin n) := ∑ j, (x θ j • dA i j + A θ i j • (D (u θ j) • du j))
  have hh (i : Fin n) : HasFDerivAt (fun θ => h θ i) (dh i) θ := by
    simpa only [dh, h, Pi.mul_apply, add_comm] using HasFDerivAt.fun_sum (u := Finset.univ)
      (fun j _ => (hA i j).mul (hx j))
  have hz (i : Fin n) : HasFDerivAt (fun θ => z θ i) (D (h θ i) • dh i) θ :=
    (tanh_deriv _).comp_hasFDerivAt θ (hh i)
  have hf := (HasFDerivAt.fun_sum (u := Finset.univ)
    (fun i _ => (ha i).mul (hz i))).mul_const (1 / (n : ℝ))
  apply hasGradientAt_iff_hasFDerivAt.mpr
  convert hf using 1
  · funext v
    simp [out, div_eq_mul_inv]
  · ext v
    simp [G, pack, InnerProductSpace.toDual_apply_apply, PiLp.inner_apply,
      Fintype.sum_sum_type, Fintype.sum_prod_type, du, da, dA, dh,
      smul_eq_mul, div_eq_mul_inv, c, b, p, A]
    simp only [Finset.sum_add_distrib, Finset.mul_sum, Finset.sum_mul]
    have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
    have hs2 : Real.sqrt n ^ 2 = (n : ℝ) := Real.sq_sqrt (Nat.cast_nonneg n)
    rw [← hs2]
    simp only [Real.sqrt_sq (Real.sqrt_nonneg _)]
    simp only [mul_assoc, mul_left_comm, mul_comm]
    ring_nf
    simp only [Finset.mul_sum, Finset.sum_add_distrib]
    ring_nf
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    have hcoef : Real.sqrt n * (Real.sqrt n)⁻¹ ^ 2 = (Real.sqrt n)⁻¹ := by
      field_simp [hs]
    simp only [mul_assoc, mul_left_comm, mul_comm, hcoef]
    ring_nf
    simp only [hcoef]
    ring

private lemma coords_pack (hn : 0 < n) (v : Fin n → ℝ)
    (M : Matrix (Fin n) (Fin n) ℝ) (w : Fin n → ℝ) :
    u (pack v M w) = v ∧ A (pack v M w) = M ∧ a (pack v M w) = w := by
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  constructor
  · funext i
    simp [u, pack, mul_div_cancel₀, hs]
  constructor
  · rfl
  · funext i
    simp [a, pack, mul_div_cancel₀, hs]

/-- Frobenius norm on the hidden matrix block. -/
def frob (M : Matrix (Fin n) (Fin n) ℝ) : ℝ :=
  ‖(WithLp.toLp 2 (fun ij : Fin n × Fin n => M ij.1 ij.2) : EuclideanSpace ℝ _)‖

/-- The Euclidean realization has exactly the norm used in the note. -/
theorem norm_pack_sq (v : Fin n → ℝ) (M : Matrix (Fin n) (Fin n) ℝ) (w : Fin n → ℝ) :
    ‖pack v M w‖ ^ 2 = norm₂ v ^ 2 + frob M ^ 2 + norm₂ w ^ 2 := by
  rw [EuclideanSpace.real_norm_sq_eq, norm₂_sq, norm₂_sq]
  have hf := EuclideanSpace.real_norm_sq_eq
    (WithLp.toLp 2 (fun ij : Fin n × Fin n => M ij.1 ij.2) : EuclideanSpace ℝ _)
  dsimp [frob]
  rw [hf]
  simp [pack, Fintype.sum_sum_type, div_pow, Real.sq_sqrt (Nat.cast_nonneg n),
    Finset.sum_div, add_assoc]

lemma frob_sq (M : Matrix (Fin n) (Fin n) ℝ) :
    frob M ^ 2 = ∑ i, ∑ j, M i j ^ 2 := by
  simp [frob, EuclideanSpace.real_norm_sq_eq, Fintype.sum_prod_type]

lemma op_le_frob (M : Matrix (Fin n) (Fin n) ℝ) : ‖M‖ ≤ frob M := by
  change ‖Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M‖ ≤ frob M
  refine (Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M).opNorm_le_bound
    (show 0 ≤ frob M from norm_nonneg _) ?_
  intro v
  have hs : ‖Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M v‖ ^ 2 ≤ frob M ^ 2 * ‖v‖ ^ 2 := by
    rw [EuclideanSpace.real_norm_sq_eq, frob_sq, EuclideanSpace.real_norm_sq_eq]
    change (∑ i, (∑ j, M i j * v j) ^ 2) ≤ _
    calc
      _ ≤ ∑ i, (∑ j, M i j ^ 2) * (∑ j, v j ^ 2) := by
        exact Finset.sum_le_sum fun i _ => Finset.sum_mul_sq_le_sq_mul_sq _ _ _
      _ = _ := (Finset.sum_mul ..).symm
  apply (sq_le_sq₀ (norm_nonneg _) (mul_nonneg (show 0 ≤ frob M from norm_nonneg _) (norm_nonneg v))).mp
  simpa only [mul_pow] using hs

lemma transpose_norm (M : Matrix (Fin n) (Fin n) ℝ) : ‖M.transpose‖ = ‖M‖ := by
  simpa only [Matrix.conjTranspose_eq_transpose_of_trivial] using Matrix.l2_opNorm_conjTranspose M

lemma norm₂_mat (M : Matrix (Fin n) (Fin n) ℝ) (v : Fin n → ℝ) :
    norm₂ (fun i => ∑ j, M i j * v j) ≤ ‖M‖ * norm₂ v := by
  have he : normalized (fun i => ∑ j, M i j * v j) =
      Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M (normalized v) := by
    ext i
    simp [normalized, Matrix.toEuclideanCLM_toLp, Matrix.mulVec, dotProduct,
      Finset.mul_sum, mul_assoc, mul_comm]
  change ‖normalized _‖ ≤ _
  rw [he]
  exact (Matrix.toEuclideanCLM (n := Fin n) (𝕜 := ℝ) M).le_opNorm (normalized v)

lemma rank_one_norm (v w : Fin n → ℝ) :
    frob (fun i j => v i * w j / n) = norm₂ v * norm₂ w := by
  have he : frob (fun i j => v i * w j / n) ^ 2 = (norm₂ v * norm₂ w) ^ 2 := by
    rw [frob_sq (fun i j => v i * w j / (n : ℝ)), mul_pow, norm₂_sq, norm₂_sq]
    simp only [mul_pow, div_eq_mul_inv,
      Finset.mul_sum, Finset.sum_mul]
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    ring
  exact (sq_eq_sq₀ (norm_nonneg _) (mul_nonneg (norm₂_nonneg _) (norm₂_nonneg _))).mp he

lemma frob_add (M N : Matrix (Fin n) (Fin n) ℝ) :
    frob (M + N) ≤ frob M + frob N := by
  exact norm_add_le (WithLp.toLp 2 (fun ij : Fin n × Fin n => M ij.1 ij.2))
    (WithLp.toLp 2 (fun ij : Fin n × Fin n => N ij.1 ij.2))

lemma frob_neg (M : Matrix (Fin n) (Fin n) ℝ) : frob (-M) = frob M := by
  have h : (WithLp.toLp 2 fun ij : Fin n × Fin n => (-M) ij.1 ij.2 : EuclideanSpace ℝ _) =
      -WithLp.toLp 2 fun ij : Fin n × Fin n => M ij.1 ij.2 := rfl
  rw [frob, frob, h, norm_neg]

private lemma component_bounds (hn : 0 < n) (θ θ₀ : State n) :
    norm₂ (u θ - u θ₀) ≤ ‖θ - θ₀‖ ∧ frob (A θ - A θ₀) ≤ ‖θ - θ₀‖ ∧
      norm₂ (a θ - a θ₀) ≤ ‖θ - θ₀‖ := by
  have he : pack (u θ - u θ₀) (A θ - A θ₀) (a θ - a θ₀) = θ - θ₀ := by
    have hu : u (θ - θ₀) = u θ - u θ₀ := by
      funext i
      simp [u, mul_sub]
    have ha : a (θ - θ₀) = a θ - a θ₀ := by
      funext i
      simp [a, mul_sub]
    have hM : A (θ - θ₀) = A θ - A θ₀ := by
      ext i j
      rfl
    simpa only [hu, ha, hM] using pack_coords hn (θ - θ₀)
  have hh := norm_pack_sq (u θ - u θ₀) (A θ - A θ₀) (a θ - a θ₀)
  rw [he] at hh
  have hf : 0 ≤ frob (A θ - A θ₀) := norm_nonneg _
  have hu := norm₂_nonneg (u θ - u θ₀)
  have ha := norm₂_nonneg (a θ - a θ₀)
  refine ⟨?_, ?_, ?_⟩ <;> nlinarith [norm_nonneg (θ - θ₀)]

private lemma frob_transpose (M : Matrix (Fin n) (Fin n) ℝ) : frob M.transpose = frob M := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  change frob M.transpose ^ 2 = frob M ^ 2
  rw [frob_sq, frob_sq, Finset.sum_comm]
  rfl

private lemma mat_difference (M N : Matrix (Fin n) (Fin n) ℝ) (v w : Fin n → ℝ) :
    norm₂ (fun i => (∑ j, M i j * v j) - ∑ j, N i j * w j) ≤
      frob (M - N) * norm₂ v + ‖N‖ * norm₂ (v - w) := by
  have he : (fun i => (∑ j, M i j * v j) - ∑ j, N i j * w j) =
      (fun i => ∑ j, (M - N) i j * v j) + (fun i => ∑ j, N i j * (v - w) j) := by
    funext i
    simp only [Pi.add_apply, Pi.sub_apply, Matrix.sub_apply, ← Finset.sum_add_distrib,
      ← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    ring
  rw [he]
  calc
    _ ≤ norm₂ (fun i => ∑ j, (M - N) i j * v j) + norm₂ (fun i => ∑ j, N i j * (v - w) j) :=
      norm₂_add _ _
    _ ≤ ‖M - N‖ * norm₂ v + ‖N‖ * norm₂ (v - w) :=
      add_le_add (norm₂_mat _ _) (norm₂_mat _ _)
    _ ≤ _ := add_le_add (mul_le_mul_of_nonneg_right (op_le_frob _) (norm₂_nonneg _)) le_rfl

private lemma product_D_difference (v v' w w' : Fin n → ℝ) :
    norm₂ (fun i => v i * D (w i) - v' i * D (w' i)) ≤
      norm₂ (v - v') + norm₄ v' * Real.sqrt (2 * norm₂ (w - w')) := by
  have he : (fun i => v i * D (w i) - v' i * D (w' i)) =
      (fun i => (v - v') i * D (w i)) + (fun i => v' i * (D (w i) - D (w' i))) := by
    funext i
    simp only [Pi.add_apply, Pi.sub_apply]
    ring
  rw [he]
  calc
    _ ≤ norm₂ (fun i => (v - v') i * D (w i)) +
        norm₂ (fun i => v' i * (D (w i) - D (w' i))) := norm₂_add _ _
    _ ≤ norm₂ (v - v') + norm₄ v' * norm₄ (fun i => D (w i) - D (w' i)) :=
      add_le_add (norm₂_mul_D _ _) (norm₂_mul _ _)
    _ ≤ _ := add_le_add le_rfl (mul_le_mul_of_nonneg_left (derivative_holder _ _)
      (Real.sqrt_nonneg _))

private lemma rank_difference (v v' w w' : Fin n → ℝ) :
    frob (fun i j => v i * w j / n - v' i * w' j / n) ≤
      norm₂ (v - v') * norm₂ w + norm₂ v' * norm₂ (w - w') := by
  have he : (fun i j => v i * w j / n - v' i * w' j / n) =
      (fun i j => (v - v') i * w j / n) + (fun i j => v' i * (w - w') j / n) := by
    funext i j
    simp only [Pi.add_apply, Pi.sub_apply]
    ring
  rw [he]
  exact (frob_add _ _).trans_eq (by rw [rank_one_norm, rank_one_norm])

private lemma gradient_sq (θ : State n) :
    ‖G θ‖ ^ 2 = norm₂ (c θ) ^ 2 + (norm₂ (p θ) * norm₂ (x θ)) ^ 2 + norm₂ (z θ) ^ 2 := by
  rw [G, norm_pack_sq (c θ) (fun i j => p θ i * x θ j / (n : ℝ)) (z θ), rank_one_norm]

private lemma gradient_difference_sq (θ θ₀ : State n) :
    ‖G θ - G θ₀‖ ^ 2 = norm₂ (c θ - c θ₀) ^ 2 +
      frob (fun i j => p θ i * x θ j / n - p θ₀ i * x θ₀ j / n) ^ 2 +
      norm₂ (z θ - z θ₀) ^ 2 := by
  have he : G θ - G θ₀ = pack (c θ - c θ₀)
      (fun i j => p θ i * x θ j / n - p θ₀ i * x θ₀ j / n) (z θ - z θ₀) := by
    ext i
    rcases i with i | (ij | i) <;> simp [G, pack, sub_div]
  rw [he, norm_pack_sq (c θ - c θ₀)
    (fun i j => p θ i * x θ j / (n : ℝ) - p θ₀ i * x θ₀ j / n) (z θ - z θ₀)]

/-- Upper event bounds imply a dimension-independent gradient bound and Hölder modulus. -/
theorem gradient_estimates (hn : 0 < n) (θ₀ θ : State n)
    (hA : ‖A θ₀‖ ≤ 8) (ha : norm₄ (a θ₀) ≤ 2) (hb : norm₄ (b θ₀) ≤ 16)
    (hr : ‖θ - θ₀‖ ≤ 1) :
    ‖G θ‖ ≤ 28 ∧ ‖G θ - G θ₀‖ ≤ 128 * Real.sqrt ‖θ - θ₀‖ := by
  let s := ‖θ - θ₀‖
  have hs : 0 ≤ s := norm_nonneg _
  have hs1 : s ≤ 1 := hr
  have hcomp := component_bounds hn θ θ₀
  have ha₀ : norm₂ (a θ₀) ≤ 2 := (norm₂_le_norm₄ hn _).trans ha
  have haθ : norm₂ (a θ) ≤ 3 := by
    have he : a θ = (a θ - a θ₀) + a θ₀ := by abel
    have hh := norm₂_add (a θ - a θ₀) (a θ₀)
    rw [← he] at hh
    linarith [hcomp.2.2]
  have hAθ : ‖A θ‖ ≤ 9 := by
    have hh := norm_le_norm_sub_add (A θ) (A θ₀)
    have hM := (op_le_frob (A θ - A θ₀)).trans hcomp.2.1
    linarith
  have hpθ : norm₂ (p θ) ≤ 3 := (norm₂_mul_D (a θ) (h θ)).trans haθ
  have hp₀ : norm₂ (p θ₀) ≤ 2 := (norm₂_mul_D (a θ₀) (h θ₀)).trans ha₀
  have hxθ : norm₂ (x θ) ≤ 1 := norm₂_tanh hn _
  have hzθ : norm₂ (z θ) ≤ 1 := norm₂_tanh hn _
  have hbθ : norm₂ (b θ) ≤ 27 := by
    have hh := norm₂_mat (A θ).transpose (p θ)
    rw [transpose_norm] at hh
    exact hh.trans (by nlinarith [norm₂_nonneg (p θ), norm_nonneg (A θ)])
  have hcθ : norm₂ (c θ) ≤ 27 := by
    have hh := norm₂_mul_D (b θ) (u θ)
    change norm₂ (fun i => D (u θ i) * b θ i) ≤ 27
    simpa only [mul_comm] using hh.trans hbθ
  have hdx : norm₂ (x θ - x θ₀) ≤ s := (norm₂_tanh_sub _ _).trans hcomp.1
  have hdh : norm₂ (h θ - h θ₀) ≤ 9 * s := by
    have hh := mat_difference (A θ) (A θ₀) (x θ) (x θ₀)
    exact hh.trans (by nlinarith [hcomp.2.1, norm₂_nonneg (x θ), norm₂_nonneg (x θ - x θ₀),
      (show 0 ≤ frob (A θ - A θ₀) from norm_nonneg _)])
  have hdz : norm₂ (z θ - z θ₀) ≤ 9 * s := (norm₂_tanh_sub _ _).trans hdh
  have hroot : s ≤ Real.sqrt s := by nlinarith [Real.sq_sqrt hs, Real.sqrt_nonneg s]
  have hrh : Real.sqrt (2 * norm₂ (h θ - h θ₀)) ≤ 5 * Real.sqrt s := by
    have he := Real.sq_sqrt (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (norm₂_nonneg (h θ - h θ₀)))
    nlinarith [Real.sqrt_nonneg (2 * norm₂ (h θ - h θ₀)), Real.sqrt_nonneg s, Real.sq_sqrt hs]
  have hru : Real.sqrt (2 * norm₂ (u θ - u θ₀)) ≤ (3 / 2) * Real.sqrt s := by
    have he := Real.sq_sqrt (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) (norm₂_nonneg (u θ - u θ₀)))
    nlinarith [hcomp.1, Real.sqrt_nonneg (2 * norm₂ (u θ - u θ₀)),
      Real.sqrt_nonneg s, Real.sq_sqrt hs]
  have hdp : norm₂ (p θ - p θ₀) ≤ 11 * Real.sqrt s := by
    have hh := product_D_difference (a θ) (a θ₀) (h θ) (h θ₀)
    have hm := mul_le_mul ha hrh (Real.sqrt_nonneg _) (by norm_num : (0 : ℝ) ≤ 2)
    exact hh.trans (by linarith [hcomp.2.2])
  have hdb : norm₂ (b θ - b θ₀) ≤ 91 * Real.sqrt s := by
    have hh := mat_difference (A θ).transpose (A θ₀).transpose (p θ) (p θ₀)
    rw [transpose_norm, ← Matrix.transpose_sub, frob_transpose] at hh
    apply hh.trans
    nlinarith [hcomp.2.1, norm₂_nonneg (p θ), norm₂_nonneg (p θ - p θ₀),
      Real.sqrt_nonneg s, (show 0 ≤ frob (A θ - A θ₀) from norm_nonneg _)]
  have hdc : norm₂ (c θ - c θ₀) ≤ 115 * Real.sqrt s := by
    have hh := product_D_difference (b θ) (b θ₀) (u θ) (u θ₀)
    have hm := mul_le_mul hb hru (Real.sqrt_nonneg _) (by norm_num : (0 : ℝ) ≤ 16)
    change norm₂ (fun i => D (u θ i) * b θ i - D (u θ₀ i) * b θ₀ i) ≤ _
    simpa only [mul_comm] using hh.trans (by linarith)
  have hdM : frob (fun i j => p θ i * x θ j / n - p θ₀ i * x θ₀ j / n) ≤ 13 * Real.sqrt s := by
    have hh := rank_difference (p θ) (p θ₀) (x θ) (x θ₀)
    apply hh.trans
    nlinarith [norm₂_nonneg (p θ - p θ₀), norm₂_nonneg (x θ),
      norm₂_nonneg (x θ - x θ₀), Real.sqrt_nonneg s]
  constructor
  · have he := gradient_sq θ
    have hpx : norm₂ (p θ) * norm₂ (x θ) ≤ 3 := by
      nlinarith [norm₂_nonneg (p θ), norm₂_nonneg (x θ)]
    nlinarith [norm₂_nonneg (c θ), norm₂_nonneg (z θ),
      mul_nonneg (norm₂_nonneg (p θ)) (norm₂_nonneg (x θ)), norm_nonneg (G θ)]
  · have he := gradient_difference_sq θ θ₀
    have hdz' : norm₂ (z θ - z θ₀) ≤ 9 * Real.sqrt s := by linarith
    have hc' := (sq_le_sq₀ (norm₂_nonneg _) (by positivity)).mpr hdc
    have hM' := (sq_le_sq₀ (show 0 ≤ frob _ from norm_nonneg _) (by positivity)).mpr hdM
    have hz' := (sq_le_sq₀ (norm₂_nonneg _) (by positivity)).mpr hdz'
    nlinarith only [he, hc', hM', hz', norm_nonneg (G θ - G θ₀), Real.sqrt_nonneg s]

/-- The actual weight arrays consumed by the executed MLP. -/
structure Weights (n : ℕ) where
  U : Fin n → Fin 2 → ℝ
  W : Fin n → Fin n → ℝ
  v : Fin n → ℝ

/-- The training input has Euclidean norm one. -/
def input : Fin 2 → ℝ := ![1, 0]

/-- One executed squared-loss SGD step, with learning rate η n on every weight. -/
def step (η y : ℝ) (w : Weights n) : Weights n where
  U := netStepU Real.tanh D (fun f => f - y) η w.W w.U w.v input
  W := netStepW Real.tanh D (fun f => f - y) η w.W w.U w.v input
  v := netStepV Real.tanh (fun f => f - y) η w.W w.U w.v input

/-- Finite iteration of the executed step. -/
def run (η y : ℝ) (w : Weights n) (t : ℕ) : Weights n := (step η y)^[t] w

/-- The coordinate change from executed weights to the note's parameters. -/
def coordinates (w : Weights n) : State n :=
  pack (netH1 w.U input) (fun i j => w.W i j / Real.sqrt n) w.v

lemma forward_coordinates (hn : 0 < n) (w : Weights n) :
    (∀ i, u (coordinates w) i = w.U i 0) ∧
    (∀ i j, A (coordinates w) i j = w.W i j / Real.sqrt n) ∧
    (∀ i, a (coordinates w) i = w.v i) ∧
    (∀ i, h (coordinates w) i = netH2 Real.tanh w.W w.U input i) ∧
    out (coordinates w) = netOut Real.tanh w.W w.U w.v input := by
  have hc := coords_pack hn (netH1 w.U input) (fun i j => w.W i j / Real.sqrt n) w.v
  have hu : netH1 w.U input = fun i => w.U i 0 := by
    funext i
    simp [netH1, input, Fin.sum_univ_two]
  have hh (i : Fin n) : h (coordinates w) i = netH2 Real.tanh w.W w.U input i := by
    simp only [h, coordinates, hc.2.1, x, hc.1, netH2, TensorEngine.Ops.linear_apply]
    simp [div_eq_mul_inv, Finset.mul_sum, mul_left_comm, mul_comm]
  refine ⟨?_, ?_, ?_, hh, ?_⟩
  · intro i
    exact congrFun (hc.1.trans hu) i
  · intro i j
    exact congrFun (congrFun hc.2.1 i) j
  · intro i
    exact congrFun hc.2.2 i
  · simp only [out, z, hh, show a (coordinates w) = w.v from hc.2.2, netOut, TensorEngine.Ops.linear_apply]
    ring

/-- The executed step is the exact gradient step in the note's coordinates. -/
theorem executed_step (hn : 0 < n) (η y : ℝ) (w : Weights n) :
    coordinates (step η y w) = coordinates w -
      (η * (out (coordinates w) - y)) • G (coordinates w) := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have hs : Real.sqrt n ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (Nat.cast_pos.mpr hn))
  have hs2 : Real.sqrt n ^ 2 = (n : ℝ) := Real.sq_sqrt (Nat.cast_nonneg n)
  have hf := forward_coordinates hn w
  have h1 (U : Fin n → Fin 2 → ℝ) (i : Fin n) : netH1 U input i = U i 0 := by
    simp [netH1, input, Fin.sum_univ_two]
  have hd (i : Fin n) : netDelta2 Real.tanh D (fun f => f - y) w.W w.U w.v input i =
      (out (coordinates w) - y) * p (coordinates w) i := by
    simp only [netDelta2, p, hf.2.2.1, hf.2.2.2.1, hf.2.2.2.2]
    ring
  have hb (j : Fin n) : netDx1 Real.tanh D (fun f => f - y) w.W w.U w.v input j =
      (out (coordinates w) - y) * b (coordinates w) j := by
    simp only [netDx1, TensorEngine.Ops.linearT_apply, hd, b, hf.2.1]
    rw [Finset.mul_sum, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro i _
    ring
  ext j
  rcases j with j | (⟨i,j⟩ | j)
  · change netH1 (step η y w).U input j / Real.sqrt n =
      netH1 w.U input j / Real.sqrt n -
        (η * (out (coordinates w) - y)) * (c (coordinates w) j / Real.sqrt n)
    rw [h1, h1]
    simp only [step, netStepU, netGradU, hb, show input 0 = 1 from rfl,
      h1, c, hf.1, mul_one]
    field_simp [hn', hs]
  · change (step η y w).W i j / Real.sqrt n = w.W i j / Real.sqrt n -
      (η * (out (coordinates w) - y)) * (p (coordinates w) i * x (coordinates w) j / n)
    simp only [step, netStepW, netGradW, hd, x, hf.1, h1]
    field_simp [hn', hs]
    ring_nf
    simp only [hs2]
  · change (step η y w).v j / Real.sqrt n = w.v j / Real.sqrt n -
      (η * (out (coordinates w) - y)) * (z (coordinates w) j / Real.sqrt n)
    simp only [step, netStepV, netGradV, z, hf.2.2.2.1, hf.2.2.2.2]
    field_simp [hn', hs]

/-- The deterministic initial-weight event; its probability is outside this file. -/
structure Event (θ₀ : State n) : Prop where
  operator : ‖A θ₀‖ ≤ 8
  readout : norm₄ (a θ₀) ≤ 2
  backward : norm₄ (b θ₀) ≤ 16
  secondFeature : (2 ^ 14 : ℝ)⁻¹ ≤ norm₂ (z θ₀) ^ 2
  output : |out θ₀| ≤ (2 ^ 79 : ℝ)⁻¹

/-- The radius certified by the deterministic event. -/
def radius : ℝ := (2 ^ 56 : ℝ)⁻¹

/-- The uniform lower alignment constant. -/
def kernel : ℝ := (2 ^ 15 : ℝ)⁻¹

/-- The event supplies alignment on the entire certified ball. -/
theorem event_alignment (hn : 0 < n) (θ₀ : State n) (hE : Event θ₀)
    (θ θ' : State n) (hθ : θ ∈ Metric.closedBall θ₀ radius)
    (hθ' : θ' ∈ Metric.closedBall θ₀ radius) :
    kernel ≤ inner ℝ (G θ) (G θ') := by
  have hr : radius ≤ 1 := by norm_num [radius]
  have hd : ‖θ - θ₀‖ ≤ radius := by simpa [dist_eq_norm] using Metric.mem_closedBall.mp hθ
  have hd' : ‖θ' - θ₀‖ ≤ radius := by simpa [dist_eq_norm] using Metric.mem_closedBall.mp hθ'
  have hG₀ : ‖G θ₀‖ ≤ 28 := (gradient_estimates hn θ₀ θ₀ hE.operator hE.readout hE.backward (by simp)).1
  have hδ (v : State n) (hv : ‖v - θ₀‖ ≤ radius) : ‖G v - G θ₀‖ ≤ (2 ^ 21 : ℝ)⁻¹ := by
    have hh := (gradient_estimates hn θ₀ v hE.operator hE.readout hE.backward (hv.trans hr)).2
    have hs : Real.sqrt ‖v - θ₀‖ ≤ (2 ^ 28 : ℝ)⁻¹ := by
      apply (Real.sqrt_le_iff).mpr
      constructor
      · positivity
      · norm_num [radius] at hv ⊢
        exact hv
    exact hh.trans (by
      norm_num at hs ⊢
      linarith)
  have hlo : (2 ^ 14 : ℝ)⁻¹ ≤ ‖G θ₀‖ ^ 2 := by
    have he := gradient_sq θ₀
    nlinarith [hE.secondFeature, sq_nonneg (norm₂ (c θ₀)),
      sq_nonneg (norm₂ (p θ₀) * norm₂ (x θ₀))]
  have hid : inner ℝ (G θ) (G θ') = ‖G θ₀‖ ^ 2 +
      inner ℝ (G θ - G θ₀) (G θ₀) + inner ℝ (G θ₀) (G θ' - G θ₀) +
      inner ℝ (G θ - G θ₀) (G θ' - G θ₀) := by
    simp only [inner_sub_left, inner_sub_right, real_inner_self_eq_norm_sq]
    ring
  have h1 := neg_le_of_abs_le (abs_real_inner_le_norm (G θ - G θ₀) (G θ₀))
  have h2 := neg_le_of_abs_le (abs_real_inner_le_norm (G θ₀) (G θ' - G θ₀))
  have h3 := neg_le_of_abs_le (abs_real_inner_le_norm (G θ - G θ₀) (G θ' - G θ₀))
  have hm1 := mul_le_mul (hδ θ hd) hG₀ (norm_nonneg _) (by positivity : (0 : ℝ) ≤ (2 ^ 21 : ℝ)⁻¹)
  have hm2 := mul_le_mul hG₀ (hδ θ' hd') (norm_nonneg _) (by norm_num : (0 : ℝ) ≤ 28)
  have hm3 := mul_le_mul (hδ θ hd) (hδ θ' hd') (norm_nonneg _)
    (by positivity : (0 : ℝ) ≤ (2 ^ 21 : ℝ)⁻¹)
  norm_num [kernel] at *
  linarith

/-- The deterministic event certifies every residual of the executed network. -/
theorem deterministic_residual (hn : 0 < n) (w : Weights n) (hE : Event (coordinates w))
    (η y : ℝ) (hη : 0 < η) (hstep : η ≤ 1 / 784) (hy : |y| ≤ (2 ^ 79 : ℝ)⁻¹) :
    (∀ t, coordinates (run η y w t) ∈ Metric.closedBall (coordinates w) radius) ∧
    (∀ t, |netOut Real.tanh (run η y w t).W (run η y w t).U (run η y w t).v input - y| ≤
      (2 ^ 78 : ℝ)⁻¹ * (1 - η * kernel) ^ t) := by
  let θ (t : ℕ) := coordinates (run η y w t)
  have hzero : θ 0 = coordinates w := rfl
  have hR : 0 ≤ radius := by norm_num [radius]
  have hk : 0 < kernel := by norm_num [kernel]
  have hB (v : State n) (hv : v ∈ Metric.closedBall (θ 0) radius) : ‖G v‖ ≤ 28 := by
    apply (gradient_estimates hn (coordinates w) v hE.operator hE.readout hE.backward _).1
    exact (show ‖v - coordinates w‖ ≤ radius from by simpa [dist_eq_norm, hzero] using hv).trans (by norm_num [radius])
  have hinit : |out (θ 0) - y| ≤ radius * kernel / (2 * 28) := by
    have hh := (abs_sub (out (coordinates w)) y).trans (add_le_add hE.output hy)
    norm_num [radius, kernel] at *
    exact hh.trans (by norm_num)
  have hθ (t : ℕ) : θ (t + 1) = θ t - (η * (out (θ t) - y)) • G (θ t) := by
    exact (congrArg coordinates (Function.iterate_succ_apply' (step η y) t w)).trans
      (executed_step hn η y (run η y w t))
  have hc := residual_contraction out G θ y radius 28 kernel η hR hk hη
    (by
      norm_num at hstep ⊢
      exact hstep) (fun v _ => (hasGradientAt_out hn v).hasFDerivAt)
    hB (fun v hv v' hv' => event_alignment hn (coordinates w) hE v v' hv hv') hinit hθ
  refine ⟨hc.1, ?_⟩
  intro t
  have hh : |out (θ 0) - y| ≤ (2 ^ 78 : ℝ)⁻¹ := by
    exact ((abs_sub _ _).trans (add_le_add hE.output hy)).trans (by norm_num)
  have hq : 0 ≤ 1 - η * kernel := by
    norm_num [kernel] at *
    linarith
  have ht := (hc.2.2.1 t).trans (mul_le_mul_of_nonneg_right hh (pow_nonneg hq t))
  simpa only [θ, (forward_coordinates hn (run η y w t)).2.2.2.2] using ht

/-- A width-two event witness has nonzero gradients in all three parameter blocks. -/
theorem event_nonempty : ∃ (w : Weights 2), Event (coordinates w) ∧
    (∃ i, c (coordinates w) i ≠ 0) ∧
    (∃ i j, p (coordinates w) i * x (coordinates w) j / 2 ≠ 0) ∧
    (∃ i, z (coordinates w) i ≠ 0) := by
  let v₀ := Real.artanh (1 / 2)
  have ht : Real.tanh v₀ = 1 / 2 := Real.tanh_artanh (by norm_num)
  have hv : 0 < v₀ := Real.artanh_pos (by norm_num)
  have hv1 : v₀ ≤ 1 := by
    have he : v₀ = (1 / 2 : ℝ) * Real.log 3 := by
      dsimp [v₀]
      rw [Real.artanh_eq_half_log (by norm_num)]
      norm_num
    rw [he]
    have hh := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 3)
    linarith
  let a₀ : Fin 2 → ℝ := ![1, -1]
  let M : Matrix (Fin 2) (Fin 2) ℝ := fun i j => if i = j then 2 * v₀ else 0
  let w : Weights 2 := ⟨fun _ => ![v₀, 0], fun i j => Real.sqrt 2 * M i j, a₀⟩
  have hc : coordinates w = pack (fun _ => v₀) M a₀ := by
    have hs : Real.sqrt 2 ≠ 0 := by positivity
    simp only [coordinates, w]
    congr 1
    · funext i
      simp [netH1, TensorEngine.Ops.linear_apply, input, Fin.sum_univ_two]
    · funext i j
      field_simp
      norm_num
      ring
  have hh := coords_pack (by norm_num : 0 < 2) (fun _ : Fin 2 => v₀) M a₀
  rw [← hc] at hh
  have hx : x (coordinates w) = fun _ => (1 / 2 : ℝ) := by
    funext i
    simp [x, hh.1, ht]
  have hhidden : h (coordinates w) = fun _ => v₀ := by
    funext i
    simp [h, hh.2.1, hx, M]
    ring
  have hz : z (coordinates w) = fun _ => (1 / 2 : ℝ) := by
    funext i
    simp [z, hhidden, ht]
  have hp : p (coordinates w) = fun i => (3 / 4 : ℝ) * a₀ i := by
    funext i
    simp [p, hh.2.2, D, hhidden, ht]
    ring
  have hb : b (coordinates w) = fun i => (3 / 2 * v₀) * a₀ i := by
    funext i
    simp [b, hh.2.1, hp, M]
    ring
  have ha2 (i : Fin 2) : a₀ i ^ 2 = 1 := by fin_cases i <;> norm_num [a₀]
  have hb2 : (fun i => b (coordinates w) i ^ 2) = fun _ => (3 / 2 * v₀) ^ 2 := by
    funext i
    simp [hb, mul_pow, ha2]
  refine ⟨w, ⟨?_, ?_, ?_, ?_, ?_⟩, ?_, ?_, ?_⟩
  · apply (op_le_frob _).trans
    rw [hh.2.1]
    have he := frob_sq M
    norm_num [M, Fin.sum_univ_two] at he
    have hsq : v₀ ^ 2 ≤ 1 := by nlinarith
    nlinarith [show 0 ≤ frob M from norm_nonneg _]
  · have he : (fun i => a (coordinates w) i ^ 2) = fun _ => (1 : ℝ) := by
      funext i
      rw [hh.2.2, ha2]
    norm_num [norm₄, he, norm₂_const (by norm_num : 0 < 2)]
  · rw [norm₄, hb2, norm₂_const (by norm_num : 0 < 2), abs_of_nonneg (sq_nonneg _),
      Real.sqrt_sq_eq_abs, abs_of_pos (by positivity : 0 < 3 / 2 * v₀)]
    linarith
  · norm_num [hz, norm₂_const (by norm_num : 0 < 2)]
  · norm_num [out, hh.2.2, hz, a₀, Fin.sum_univ_two]
  · refine ⟨0, ?_⟩
    simp [c, hh.1, D, ht, hb, a₀, ne_of_gt hv]
    norm_num
  · refine ⟨0, 0, ?_⟩
    norm_num [hp, hx, a₀]
  · refine ⟨0, ?_⟩
    norm_num [hz]

end

end TensorEngine.UniformInTime.Tanh
