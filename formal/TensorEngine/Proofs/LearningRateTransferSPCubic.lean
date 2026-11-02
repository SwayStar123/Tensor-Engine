/- The exact cubic after one full SP step, for arbitrary finite weights. -/
import TensorEngine.Proofs.LearningRateTransferSP
import Mathlib.Topology.Order.IntermediateValue
import TensorEngine.Proofs.Programs.Stability.Basic

open Finset

noncomputable section

namespace TensorEngine.LearningRateTransfer.SP

variable {n : ℕ}

def forward (A : Fin n → Fin n → ℝ) (u : Fin n → ℝ) (i : Fin n) : ℝ := ∑ j, A i j * u j

def backward (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) (j : Fin n) : ℝ := ∑ i, v i * A i j

def normSq (u : Fin n → ℝ) : ℝ := ∑ i, u i ^ 2

def firstCoefficient (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  normSq (forward A u) + normSq u * normSq v + normSq (backward A v)

def secondCoefficient (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) : ℝ :=
  output A u v * (normSq u + normSq v) + ∑ i, forward A u i * forward A (backward A v) i

lemma dot_backward (hn : 0 < n) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    ∑ j, u j * backward A v j = output A u v := by
  rw [output_eq hn]
  simp only [backward]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro i _
  apply Finset.sum_congr rfl
  intro j _
  ring

lemma dot_forward_backward (A : Fin n → Fin n → ℝ) (v : Fin n → ℝ) :
    ∑ i, v i * forward A (backward A v) i = normSq (backward A v) := by
  simp only [forward, normSq]
  simp_rw [Finset.mul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro j _
  calc
    (∑ i, v i * (A i j * backward A v j)) = (∑ i, v i * A i j) * backward A v j := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = backward A v j ^ 2 := by simp [backward, pow_two]

/-- Unlike the frozen-endpoint model, the fully trained SP network has quadratic and cubic terms. -/
theorem stepOutput_cubic (hn : 0 < n) (y η : ℝ) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ) :
    stepOutput y η A u v = output A u v
      - η * (output A u v - y) * firstCoefficient A u v
      + η ^ 2 * (output A u v - y) ^ 2 * secondCoefficient A u v
      - η ^ 3 * (output A u v - y) ^ 3 * output A u v ^ 2 := by
  rw [stepOutput_eq hn, output_eq hn]
  set s := η * (output A u v - y)
  change (∑ i, (v i - s * forward A u i) *
      ∑ j, (A i j - s * v i * u j) * (u j - s * backward A v j)) = _
  have hinner (i : Fin n) :
      (∑ j, (A i j - s * v i * u j) * (u j - s * backward A v j))
        = forward A u i - s * forward A (backward A v) i
          - s * v i * normSq u + s ^ 2 * v i * output A u v := by
    have he (j : Fin n) : (A i j - s * v i * u j) * (u j - s * backward A v j)
        = A i j * u j - s * (A i j * backward A v j)
          - s * v i * u j ^ 2 + s ^ 2 * v i * (u j * backward A v j) := by ring
    simp_rw [he]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum, dot_backward hn A u v]
    rfl
  simp_rw [hinner]
  have he (i : Fin n) :
      (v i - s * forward A u i) *
        (forward A u i - s * forward A (backward A v) i
          - s * v i * normSq u + s ^ 2 * v i * output A u v)
      = (1 + s ^ 2 * normSq u - s ^ 3 * output A u v) * (v i * forward A u i)
        - s * (v i * forward A (backward A v) i)
        - s * forward A u i ^ 2 + s ^ 2 * (forward A u i * forward A (backward A v) i)
        + (s ^ 2 * output A u v - s * normSq u) * v i ^ 2 := by ring
  simp_rw [he]
  rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib,
    Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum,
    ← Finset.mul_sum, ← Finset.mul_sum]
  have hout : (∑ i, v i * forward A u i) = output A u v := (output_eq hn A u v).symm
  rw [hout, dot_forward_backward]
  change (1 + s ^ 2 * normSq u - s ^ 3 * output A u v) * output A u v
      - s * normSq (backward A v) - s * normSq (forward A u)
      + s ^ 2 * (∑ i, forward A u i * forward A (backward A v) i)
      + (s ^ 2 * output A u v - s * normSq u) * normSq v = _
  unfold firstCoefficient secondCoefficient
  dsimp [s]
  ring

/-- A finite-network certificate for a zero-loss minimizer away from zero.
    Its coefficient conditions are the ones left to verify on a Gaussian event. -/
theorem exists_large_argmin (hn : 1000 ≤ n) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (hf : output A u v ∈ Set.Icc (1 : ℝ) 3)
    (hfirst : firstCoefficient A u v ∈ Set.Icc (n : ℝ) (3 * n))
    (hsecond : secondCoefficient A u v ∈ Set.Icc ((9 / 10 : ℝ) * n) (4 * n)) :
    ∃ η ∈ Set.Icc (1 / 100 : ℝ) 2, loss (-1) η A u v = 0 ∧
      ∀ η', loss (-1) η A u v ≤ loss (-1) η' A u v := by
  have hnpos : 0 < n := by omega
  have hnR : (1000 : ℝ) ≤ n := by exact_mod_cast hn
  set f := output A u v
  set a := firstCoefficient A u v
  set b := secondCoefficient A u v
  let R (η : ℝ) := 1 - η * a + η ^ 2 * (f + 1) * b - η ^ 3 * (f + 1) ^ 2 * f ^ 2
  have hflo : 1 ≤ f := hf.1
  have hfhi : f ≤ 3 := hf.2
  have halo : (n : ℝ) ≤ a := hfirst.1
  have hahi : a ≤ 3 * n := hfirst.2
  have hblo : (9 / 10 : ℝ) * n ≤ b := hsecond.1
  have hbhi : b ≤ 4 * n := hsecond.2
  have hbpos : 0 ≤ b := by linarith
  have hmulhi : (f + 1) * b ≤ 16 * n := by
    calc (f + 1) * b ≤ 4 * (4 * n) := mul_le_mul (by linarith) hbhi hbpos (by norm_num)
         _ = 16 * n := by ring
  have hmullo : (9 / 5 : ℝ) * n ≤ (f + 1) * b := by
    calc (9 / 5 : ℝ) * n = 2 * ((9 / 10 : ℝ) * n) := by ring
         _ ≤ (f + 1) * b := mul_le_mul (by linarith) hblo (by positivity) (by linarith)
  have hcub : (f + 1) ^ 2 * f ^ 2 ≤ 144 := by
    have h1 : (f + 1) ^ 2 ≤ 16 := by nlinarith
    have h2 : f ^ 2 ≤ 9 := by nlinarith
    nlinarith [mul_le_mul h1 h2 (sq_nonneg f) (by norm_num : (0 : ℝ) ≤ 16)]
  have hlo : R (1 / 100) < 0 := by
    dsimp [R]
    nlinarith [mul_nonneg (sq_nonneg (f + 1)) (sq_nonneg f)]
  have hhi : 0 < R 2 := by
    dsimp [R]
    nlinarith
  have hc : Continuous R := by
    dsimp [R]
    fun_prop
  have hz := intermediate_value_Icc (by norm_num : (1 / 100 : ℝ) ≤ 2) hc.continuousOn
    (show (0 : ℝ) ∈ Set.Icc (R (1 / 100)) (R 2) from ⟨hlo.le, hhi.le⟩)
  obtain ⟨η, hη, he⟩ := hz
  have ho : stepOutput (-1) η A u v + 1 = (f + 1) * R η := by
    rw [stepOutput_cubic hnpos]
    dsimp [R, f, a, b]
    ring
  have hl : loss (-1) η A u v = 0 := by
    unfold loss
    rw [sub_neg_eq_add, ho, he, mul_zero]
    norm_num
  refine ⟨η, hη, hl, fun η' => ?_⟩
  rw [hl]
  exact div_nonneg (sq_nonneg _) (by norm_num)

/-- Elementary norm conditions sufficient for the coefficient certificate. -/
theorem coefficient_bounds (hn : 1000000 ≤ n) (A : Fin n → Fin n → ℝ) (u v : Fin n → ℝ)
    (hA : Programs.Stab.OpNormLe A 8)
    (hf : output A u v ∈ Set.Icc (1 : ℝ) 3)
    (hu : normSq u ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n))
    (hv : normSq v ∈ Set.Icc (99 / 100 : ℝ) (101 / 100 : ℝ))
    (ha : normSq (forward A u) ∈ Set.Icc ((99 / 100 : ℝ) * n) ((101 / 100 : ℝ) * n)) :
    firstCoefficient A u v ∈ Set.Icc (n : ℝ) (3 * n) ∧
    secondCoefficient A u v ∈ Set.Icc ((9 / 10 : ℝ) * n) (4 * n) := by
  have hnR : (1000000 : ℝ) ≤ n := by exact_mod_cast hn
  have hnv : 0 ≤ normSq v := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hnu : 0 ≤ normSq u := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hnb : 0 ≤ normSq (backward A v) := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hna : 0 ≤ normSq (forward A u) := Finset.sum_nonneg fun i _ => sq_nonneg _
  have hb : normSq (backward A v) ≤ 64 * normSq v := by
    have h := Programs.Stab.opNormLe_transpose hA v
    simpa only [normSq, backward, mul_comm, show (8 : ℝ) ^ 2 = 64 by norm_num] using h
  have hb65 : normSq (backward A v) ≤ 65 := by linarith [hv.2]
  have hab : normSq (forward A (backward A v)) ≤ 4160 := by
    have h := hA (backward A v)
    change normSq (forward A (backward A v)) ≤ 8 ^ 2 * normSq (backward A v) at h
    nlinarith
  set cross := ∑ i, forward A u i * forward A (backward A v) i
  have hcrosssq : cross ^ 2 ≤ normSq (forward A u) * normSq (forward A (backward A v)) :=
    Finset.sum_mul_sq_le_sq_mul_sq _ _ _
  have hcrosssq' : cross ^ 2 ≤ (4202 : ℝ) * n := by
    have hm := mul_le_mul ha.2 hab
      (show 0 ≤ normSq (forward A (backward A v)) from Finset.sum_nonneg fun i _ => sq_nonneg _)
      (by positivity : (0 : ℝ) ≤ (101 / 100 : ℝ) * n)
    nlinarith
  have hcrosslo : -(2 / 25 : ℝ) * n ≤ cross := by nlinarith
  have hcrosshi : cross ≤ (2 / 25 : ℝ) * n := by nlinarith
  have hmullo : (9801 / 10000 : ℝ) * n ≤ normSq u * normSq v := by
    have h := mul_le_mul hu.1 hv.1 (by norm_num : (0 : ℝ) ≤ 99 / 100) hnu
    nlinarith
  have hmulhi : normSq u * normSq v ≤ (10201 / 10000 : ℝ) * n := by
    have h := mul_le_mul hu.2 hv.2 hnv (by positivity : (0 : ℝ) ≤ (101 / 100 : ℝ) * n)
    nlinarith
  have hslo : (99 / 100 : ℝ) * n ≤ output A u v * (normSq u + normSq v) := by
    have h := mul_le_mul hf.1 (show (99 / 100 : ℝ) * n ≤ normSq u + normSq v by linarith [hu.1])
      (by positivity : (0 : ℝ) ≤ (99 / 100 : ℝ) * n) (by linarith [hf.1])
    nlinarith
  have hshi : output A u v * (normSq u + normSq v) ≤ (303 / 100 : ℝ) * n + 303 / 100 := by
    have h := mul_le_mul hf.2
      (show normSq u + normSq v ≤ (101 / 100 : ℝ) * n + 101 / 100 by linarith [hu.2, hv.2])
      (add_nonneg hnu hnv) (by norm_num : (0 : ℝ) ≤ 3)
    nlinarith
  constructor
  · change (n : ℝ) ≤ normSq (forward A u) + normSq u * normSq v + normSq (backward A v) ∧
      normSq (forward A u) + normSq u * normSq v + normSq (backward A v) ≤ 3 * n
    constructor <;> nlinarith [ha.1, ha.2]
  · change (9 / 10 : ℝ) * n ≤ output A u v * (normSq u + normSq v) + cross ∧
      output A u v * (normSq u + normSq v) + cross ≤ 4 * n
    constructor <;> linarith

end TensorEngine.LearningRateTransfer.SP

#print axioms TensorEngine.LearningRateTransfer.SP.stepOutput_cubic

#print axioms TensorEngine.LearningRateTransfer.SP.exists_large_argmin

#print axioms TensorEngine.LearningRateTransfer.SP.coefficient_bounds
