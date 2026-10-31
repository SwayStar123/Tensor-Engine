/- The inputs of the last block as functions of the prefix row (task 41): X_j b = (√n)⁻¹ · `inpFn b (R_j)` with
   `inpFn b r = σ_(K0+b) φ_(K0+b) (r padded)` pseudo-Lipschitz in r (layeredness). Gives the Gram matrix of X as a row
   average of PL test functions, and the bound Σ_j ‖X_j‖³ ≤ C n^(-1/2) · avg (1 + ‖R_j‖)^e. -/
import TensorEngine.Proofs.Programs.Master
import TensorEngine.Proofs.Programs.Univ.Layered.Block
import TensorEngine.Proofs.Programs.Univ.Layered.Decomp

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.Univ

open Limits (PseudoLipschitz)

variable {M : ℕ} {mat : ℕ → Fin M} {σ : ℕ → ℝ} {φ : (k : ℕ) → (Fin k → ℝ) → ℝ} {K0 B : ℕ} {m : Fin M}

lemma ext_sub (K0 k : ℕ) (r r' : Fin K0 → ℝ) : ext K0 k (r - r') = ext K0 k r - ext K0 k r' := by
  funext s
  simp only [ext, Pi.sub_apply]
  split_ifs <;> simp

lemma norm_ext_le (K0 k : ℕ) (r : Fin K0 → ℝ) : ‖ext K0 k r‖ ≤ ‖r‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun s => ?_
  simp only [ext]
  split_ifs with h
  · exact norm_le_pi_norm r _
  · simp

lemma pl_ext {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) (K0 : ℕ) :
    PseudoLipschitz (fun r : Fin K0 → ℝ => f (ext K0 k r)) |L| p := by
  intro r r'
  have h := hf.abs_const (ext K0 k r) (ext K0 k r')
  rw [← ext_sub] at h
  refine h.trans ?_
  have h1 := norm_ext_le K0 k r
  have h2 := norm_ext_le K0 k r'
  have h3 := norm_ext_le K0 k (r - r')
  gcongr

lemma pl_const_mul {k : ℕ} {f : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (c : ℝ) (hf : PseudoLipschitz f L p) :
    PseudoLipschitz (fun u => c * f u) (|c| * |L|) p := by
  intro u u'
  rw [← mul_sub, abs_mul]
  calc |c| * |f u - f u'| ≤ |c| * (|L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖) :=
        mul_le_mul_of_nonneg_left (hf.abs_const u u') (abs_nonneg _)
    _ = |c| * |L| * (1 + ‖u‖ + ‖u'‖) ^ p * ‖u - u'‖ := by ring

variable (σ φ) in
/-- The input of use b as a function of the prefix row r: σ_k φ_k (r padded), k = K0 + b. -/
def inpFn (K0 b : ℕ) (r : Fin K0 → ℝ) : ℝ := σ (K0 + b) * φ (K0 + b) (ext K0 (K0 + b) r)

lemma pl_inpFn (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (K0 b : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (inpFn σ φ K0 b) L p := by
  obtain ⟨L, p, h⟩ := hφ (K0 + b)
  exact ⟨_, p, pl_const_mul (σ (K0 + b)) (pl_ext h K0)⟩

lemma exists_inpFn_growth (hφ : ∀ k, ∃ L p, PseudoLipschitz (φ k) L p) (K0 B : ℕ) :
    ∃ (G : ℝ) (q : ℕ), 0 ≤ G ∧ ∀ (b : Fin B) (r : Fin K0 → ℝ), |inpFn σ φ K0 b r| ≤ G * (1 + ‖r‖) ^ q := by
  choose L p hLp using fun b : Fin B => pl_inpFn (σ := σ) hφ K0 b
  refine ⟨∑ b : Fin B, (|inpFn σ φ K0 b 0| + |L b|), ∑ b : Fin B, (p b + 1), by positivity, fun b r => ?_⟩
  refine ((hLp b).growth r).trans ?_
  have hp : (1 + ‖r‖) ^ (p b + 1) ≤ (1 + ‖r‖) ^ (∑ b : Fin B, (p b + 1)) :=
    pow_le_pow_right₀ (by linarith [norm_nonneg r])
      (Finset.single_le_sum (f := fun b : Fin B => p b + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ b))
  have hg : |inpFn σ φ K0 b 0| + |L b| ≤ ∑ b : Fin B, (|inpFn σ φ K0 b 0| + |L b|) :=
    Finset.single_le_sum (f := fun b : Fin B => |inpFn σ φ K0 b 0| + |L b|) (fun _ _ => by positivity) (Finset.mem_univ b)
  exact mul_le_mul hg hp (by positivity) (le_trans (by positivity) hg)

lemma inpX_eq_inpFn (hB : IsBlock mat φ K0 B m) (n : ℕ) (Ws : Idx M n → ℝ) (j : Fin n) (b : Fin B) :
    inpX mat σ φ K0 B n Ws j b = (Real.sqrt n)⁻¹ * inpFn σ φ K0 b (gvarsR mat σ φ n K0 Ws j) := by
  simp only [inpX, inpFn]
  rw [phi_eq_ext hB b]
  ring

/-- The Gram matrix of the block inputs is a row average of products of prefix functions. -/
lemma gram_inpX (hB : IsBlock mat φ K0 B m) (n : ℕ) (Ws : Idx M n → ℝ) (a d : Fin B) :
    gram (inpX mat σ φ K0 B n Ws) a d
      = (∑ j, inpFn σ φ K0 a (gvarsR mat σ φ n K0 Ws j) * inpFn σ φ K0 d (gvarsR mat σ φ n K0 Ws j)) / n := by
  simp only [gram, inpX_eq_inpFn hB]
  have : (Real.sqrt n)⁻¹ * (Real.sqrt n)⁻¹ = (n : ℝ)⁻¹ := by
    rw [← mul_inv, Real.mul_self_sqrt (Nat.cast_nonneg n)]
  rw [div_eq_inv_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← this]
  ring

/-- Σ_j ‖X_j‖^e ≤ (B G)^e n^(-e/2) Σ_j (1 + ‖R_j‖)^(e q + 1). -/
lemma pow_sum_le (hB : IsBlock mat φ K0 B m) {G : ℝ} {q : ℕ} (hG : 0 ≤ G)
    (hGq : ∀ (b : Fin B) (r : Fin K0 → ℝ), |inpFn σ φ K0 b r| ≤ G * (1 + ‖r‖) ^ q) (e n : ℕ)
    (Ws : Idx M n → ℝ) :
    ∑ j, ‖inpX mat σ φ K0 B n Ws j‖ ^ e
      ≤ (B * G) ^ e * ((Real.sqrt n)⁻¹ ^ e * ∑ j, (1 + ‖gvarsR mat σ φ n K0 Ws j‖) ^ (e * q + 1)) := by
  set s := (Real.sqrt n)⁻¹ with hs
  have hs0 : 0 ≤ s := by positivity
  have hj : ∀ j, ‖inpX mat σ φ K0 B n Ws j‖ ^ e
      ≤ (s * (B * G)) ^ e * (1 + ‖gvarsR mat σ φ n K0 Ws j‖) ^ (e * q + 1) := by
    intro j
    set R := gvarsR mat σ φ n K0 Ws j
    have h1 : ‖inpX mat σ φ K0 B n Ws j‖ ≤ s * (B * G) * (1 + ‖R‖) ^ q := by
      refine (norm_le_sum_abs _).trans ?_
      calc ∑ b, |inpX mat σ φ K0 B n Ws j b| ≤ ∑ _b : Fin B, s * (G * (1 + ‖R‖) ^ q) :=
            Finset.sum_le_sum fun b _ => by
              rw [inpX_eq_inpFn hB, abs_mul, abs_of_nonneg hs0]
              exact mul_le_mul_of_nonneg_left (hGq b R) hs0
        _ = s * (B * G) * (1 + ‖R‖) ^ q := by simp; ring
    calc ‖inpX mat σ φ K0 B n Ws j‖ ^ e ≤ (s * (B * G) * (1 + ‖R‖) ^ q) ^ e :=
          pow_le_pow_left₀ (norm_nonneg _) h1 e
      _ = (s * (B * G)) ^ e * (1 + ‖R‖) ^ (e * q) := by rw [mul_pow, ← pow_mul, mul_comm q e]
      _ ≤ (s * (B * G)) ^ e * (1 + ‖R‖) ^ (e * q + 1) := by
          gcongr
          · linarith [norm_nonneg R]
          · omega
  calc ∑ j, ‖inpX mat σ φ K0 B n Ws j‖ ^ e
      ≤ ∑ j, (s * (B * G)) ^ e * (1 + ‖gvarsR mat σ φ n K0 Ws j‖) ^ (e * q + 1) :=
        Finset.sum_le_sum fun j _ => hj j
    _ = _ := by
        rw [← Finset.mul_sum]
        ring

lemma inv_sqrt_sq (n : ℕ) : (Real.sqrt n)⁻¹ ^ 2 = (n : ℝ)⁻¹ := by
  rw [inv_pow, Real.sq_sqrt (Nat.cast_nonneg n)]

/-- Σ_j ‖X_j‖³ ≤ (B G)³ n^(-1/2) · avg (1 + ‖R_j‖)^(3q+1). -/
lemma cube_le (hB : IsBlock mat φ K0 B m) {G : ℝ} {q : ℕ} (hG : 0 ≤ G)
    (hGq : ∀ (b : Fin B) (r : Fin K0 → ℝ), |inpFn σ φ K0 b r| ≤ G * (1 + ‖r‖) ^ q) (n : ℕ)
    (Ws : Idx M n → ℝ) :
    ∑ j, ‖inpX mat σ φ K0 B n Ws j‖ ^ 3
      ≤ (B * G) ^ 3 * ((Real.sqrt n)⁻¹ * ((∑ j, (1 + ‖gvarsR mat σ φ n K0 Ws j‖) ^ (3 * q + 1)) / n)) := by
  refine (pow_sum_le hB hG hGq 3 n Ws).trans (le_of_eq ?_)
  have h3 : (Real.sqrt n)⁻¹ ^ 3 = (Real.sqrt n)⁻¹ * (n : ℝ)⁻¹ := by
    rw [pow_succ, inv_sqrt_sq]
    ring
  rw [h3, div_eq_inv_mul]
  ring

/-- Σ_j ‖X_j‖² ≤ (B G)² · avg (1 + ‖R_j‖)^(2q+1). -/
lemma sq_le (hB : IsBlock mat φ K0 B m) {G : ℝ} {q : ℕ} (hG : 0 ≤ G)
    (hGq : ∀ (b : Fin B) (r : Fin K0 → ℝ), |inpFn σ φ K0 b r| ≤ G * (1 + ‖r‖) ^ q) (n : ℕ)
    (Ws : Idx M n → ℝ) :
    ∑ j, ‖inpX mat σ φ K0 B n Ws j‖ ^ 2
      ≤ (B * G) ^ 2 * ((∑ j, (1 + ‖gvarsR mat σ φ n K0 Ws j‖) ^ (2 * q + 1)) / n) := by
  refine (pow_sum_le hB hG hGq 2 n Ws).trans (le_of_eq ?_)
  rw [inv_sqrt_sq, div_eq_inv_mul]

end TensorEngine.Programs.Univ
