/- Exact finite-width algebra of one SGD step of the one-hidden-layer network (`Training/Defs.lean`).

   * `gradV_hasDerivAt`, `gradU_hasDerivAt`: the backward map is the gradient of ℓ ∘ f (coordinate
     derivatives; φ differentiable everywhere with derivative φ', ℓ differentiable at f).
   * `hidAfter_eq`: h̄'_i = h̄_i − lrU χ m (⟨ξ, ξ̄⟩/d) v_i φ'(h_i)  (every width, every weight value).
   * `outAfter_eq`: f' = m Σ_i (v_i − lrV χ m φ(h_i)) φ(h̄'_i).
   * μP (m = 1/n, lrU = lrV = η n): h̄' − h̄ = −η χ (⟨ξ,ξ̄⟩/d) v ⊙ φ'(h) (Θ(1) per coordinate) and
     f' = (1/n) Σ_i stepMap(χ, row i) (`outAfter_mup`); NTK (m = 1/√n, lr = η): the same change times n^(-1/2)
     (`featureChange_ntk`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.Training.Defs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.Training

variable {n d : ℕ}

lemma inv_sqrt_mul_self (d : ℕ) : (1 / Real.sqrt d) * (1 / Real.sqrt d) = 1 / d := by
  rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]

lemma out_eq (φ : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ) :
    out φ m U v ξ = (∑ i, v i * φ (hid U ξ i)) * m := by
  simp [out, Ops.linear_apply]

lemma hid_apply (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) (i : Fin n) :
    hid U ξ i = (∑ j, U i j * ξ j) * (1 / Real.sqrt d) := by
  simp [hid, Ops.linear_apply]

/-! ### The backward map is the gradient -/

/-- ∂(ℓ ∘ f)/∂v_i = χ m φ(h_i) = `gradV` (χ = ℓ'(f)). -/
theorem gradV_hasDerivAt (φ : ℝ → ℝ) (ℓ dloss : ℝ → ℝ) (m : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) (hℓ : HasDerivAt ℓ (dloss (out φ m U v ξ)) (out φ m U v ξ)) (i : Fin n) :
    HasDerivAt (fun t => ℓ (out φ m U (fun k => v k + if k = i then t else 0) ξ))
      (gradV φ m (chi φ dloss m U v ξ) U ξ i) 0 := by
  have hf : (fun t => out φ m U (fun k => v k + if k = i then t else 0) ξ)
      = fun t => out φ m U v ξ + t * (φ (hid U ξ i) * m) := by
    funext t
    simp only [out_eq, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true]
    ring
  have hin : HasDerivAt (fun t => out φ m U (fun k => v k + if k = i then t else 0) ξ)
      (φ (hid U ξ i) * m) 0 := by
    rw [hf]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (φ (hid U ξ i) * m)).const_add (out φ m U v ξ)
  have hy : out φ m U v ξ = (fun t => out φ m U (fun k => v k + if k = i then t else 0) ξ) 0 := by simp
  have h := hℓ.comp_of_eq 0 hin hy
  simp only [gradV, chi]
  exact h.congr_deriv (by ring)

lemma hid_perturb (U : Fin n → Fin d → ℝ) (ξ : Fin d → ℝ) (i k : Fin n) (j : Fin d) (t : ℝ) :
    hid (fun k' l => U k' l + if k' = i ∧ l = j then t else 0) ξ k
      = hid U ξ k + if k = i then t * (ξ j * (1 / Real.sqrt d)) else 0 := by
  rw [hid_apply, hid_apply]
  by_cases hk : k = i
  · simp only [hk, true_and, ite_true, add_mul, Finset.sum_add_distrib, ite_mul, zero_mul,
      Finset.sum_ite_eq', Finset.mem_univ]
    ring
  · simp [hk]

/-- ∂(ℓ ∘ f)/∂U_ij = χ m v_i φ'(h_i) ξ_j / √d = `gradU` (φ differentiable with derivative φ'). -/
theorem gradU_hasDerivAt (φ φ' : ℝ → ℝ) (hφ : ∀ x, HasDerivAt φ (φ' x) x) (ℓ dloss : ℝ → ℝ) (m : ℝ)
    (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ) (ξ : Fin d → ℝ)
    (hℓ : HasDerivAt ℓ (dloss (out φ m U v ξ)) (out φ m U v ξ)) (i : Fin n) (j : Fin d) :
    HasDerivAt (fun t => ℓ (out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ))
      (gradU φ' m (chi φ dloss m U v ξ) U v ξ i j) 0 := by
  set c := ξ j * (1 / Real.sqrt d)
  have hf : (fun t => out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ)
      = fun t => (∑ k, v k * φ (hid U ξ k + if k = i then t * c else 0)) * m := by
    funext t
    rw [out_eq]
    simp only [hid_perturb]
    rfl
  have hterm : ∀ k ∈ (Finset.univ : Finset (Fin n)),
      HasDerivAt (fun t => v k * φ (hid U ξ k + if k = i then t * c else 0))
        (if k = i then v k * (φ' (hid U ξ k) * c) else 0) 0 := by
    intro k _
    by_cases hk : k = i
    · simp only [hk, ite_true]
      have hlin : HasDerivAt (fun t : ℝ => hid U ξ i + t * c) c 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const c).const_add (hid U ξ i)
      have hy : hid U ξ i = (fun t : ℝ => hid U ξ i + t * c) 0 := by simp
      have hc := (hφ (hid U ξ i)).comp_of_eq 0 hlin hy
      exact hc.const_mul (v i)
    · simp only [hk, ite_false, add_zero]
      exact hasDerivAt_const _ _
  have hsum := (HasDerivAt.fun_sum hterm).mul_const m
  simp only [Finset.sum_ite_eq', Finset.mem_univ, ite_true] at hsum
  have hin : HasDerivAt (fun t => out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ)
      (v i * (φ' (hid U ξ i) * c) * m) 0 := by
    rw [hf]
    exact hsum
  have hy : out φ m U v ξ
      = (fun t => out φ m (fun k l => U k l + if k = i ∧ l = j then t else 0) v ξ) 0 := by simp
  have h := hℓ.comp_of_eq 0 hin hy
  simp only [gradU, chi]
  exact h.congr_deriv (by simp only [c]; ring)

/-! ### The step, exactly -/

/-- h̄'_i = h̄_i − lrU χ m (⟨ξ, ξ̄⟩/d) v_i φ'(h_i), at every width. -/
theorem hidAfter_eq (φ φ' dloss : ℝ → ℝ) (m lrU : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ) (i : Fin n) :
    hidAfter φ φ' dloss m lrU U v ξ ξ' i
      = hid U ξ' i - lrU * chi φ dloss m U v ξ * m * gram ξ ξ' * (v i * φ' (hid U ξ i)) := by
  set χ := chi φ dloss m U v ξ
  set a := lrU * (χ * m * v i * φ' (hid U ξ i)) * (1 / Real.sqrt d)
  have hs : ∑ j, (U i j - lrU * gradU φ' m χ U v ξ i j) * ξ' j
      = ∑ j, U i j * ξ' j - a * ∑ j, ξ j * ξ' j := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [gradU, a]
    ring
  simp only [hidAfter]
  rw [hid_apply, hid_apply]
  simp only [stepU]
  rw [hs, gram]
  have h2 := inv_sqrt_mul_self d
  simp only [a]
  rw [sub_mul, div_eq_mul_one_div (∑ j, ξ j * ξ' j) (d : ℝ), ← h2]
  ring

/-- f' = m Σ_i (v_i − lrV χ m φ(h_i)) φ(h̄_i − lrU χ m (⟨ξ,ξ̄⟩/d) v_i φ'(h_i)), at every width. -/
theorem outAfter_eq (φ φ' dloss : ℝ → ℝ) (m lrU lrV : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ) :
    outAfter φ φ' dloss m lrU lrV U v ξ ξ'
      = (∑ i, (v i - lrV * chi φ dloss m U v ξ * m * φ (hid U ξ i))
          * φ (hid U ξ' i - lrU * chi φ dloss m U v ξ * m * gram ξ ξ' * (v i * φ' (hid U ξ i)))) * m := by
  rw [outAfter, out_eq]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := hidAfter_eq φ φ' dloss m lrU U v ξ ξ' i
  simp only [hidAfter] at h
  rw [h]
  simp only [stepV, gradV]
  ring_nf

/-! ### Rows of the array -/

lemma hid_Ue (E : Fin n → Fin (d + 1) → ℝ) (ξ : Fin d → ℝ) (i : Fin n) : hid (Ue E) ξ i = hrow ξ (E i) := by
  rw [hid_apply]
  rfl

lemma ve_apply (E : Fin n → Fin (d + 1) → ℝ) (i : Fin n) : ve E i = vrow (E i) := rfl

/-- The output at init, μP readout m = 1/n: f = (1/n) Σ_i v_i φ(h_i). -/
theorem out_mup (φ : ℝ → ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ : Fin d → ℝ) :
    out φ (1 / n) (Ue E) (ve E) ξ = (∑ i, vrow (E i) * φ (hrow ξ (E i))) / n := by
  rw [out_eq]
  simp only [hid_Ue, ve_apply]
  ring

/-- μP step (m = 1/n, lrU = lrV = η n): the output after the step is the row average of `stepMap` at the
    random χ: f' = (1/n) Σ_i (v_i − η χ φ(h_i)) φ(h̄_i − η χ (⟨ξ,ξ̄⟩/d) v_i φ'(h_i)). -/
theorem outAfter_mup (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ) :
    outAfter φ φ' dloss (1 / n) (η * n) (η * n) (Ue E) (ve E) ξ ξ'
      = (∑ i, stepMap φ φ' η (chi φ dloss (1 / n) (Ue E) (ve E) ξ) ξ ξ' (E i)) / n := by
  rw [outAfter_eq]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    simp
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  have hc : η * n * chi φ dloss (1 / n) (Ue E) (ve E) ξ * (1 / n)
      = η * chi φ dloss (1 / n) (Ue E) (ve E) ξ := by field_simp
  rw [hc, ← div_eq_mul_one_div]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [stepMap, hid_Ue, ve_apply]

/-- μP feature change per coordinate: h̄'_i − h̄_i = −η χ (⟨ξ,ξ̄⟩/d) v_i φ'(h_i) (no width factor: Θ(1)). -/
theorem featureChange_mup (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ)
    (i : Fin n) :
    hidAfter φ φ' dloss (1 / n) (η * n) (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i
      = -(η * chi φ dloss (1 / n) (Ue E) (ve E) ξ * gram ξ ξ') * (vrow (E i) * φ' (hrow ξ (E i))) := by
  rw [hidAfter_eq]
  simp only [hid_Ue, ve_apply]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn
    exact i.elim0
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  field_simp
  ring

/-- NTK step (m = 1/√n, lrU = η): the same feature change carries a factor n^(-1/2). -/
theorem featureChange_ntk (φ φ' dloss : ℝ → ℝ) (η : ℝ) (E : Fin n → Fin (d + 1) → ℝ) (ξ ξ' : Fin d → ℝ)
    (i : Fin n) :
    hidAfter φ φ' dloss (1 / Real.sqrt n) η (Ue E) (ve E) ξ ξ' i - hid (Ue E) ξ' i
      = -(η * chi φ dloss (1 / Real.sqrt n) (Ue E) (ve E) ξ * gram ξ ξ') * (1 / Real.sqrt n)
          * (vrow (E i) * φ' (hrow ξ (E i))) := by
  rw [hidAfter_eq]
  simp only [hid_Ue, ve_apply]
  ring

end TensorEngine.Programs.Training
