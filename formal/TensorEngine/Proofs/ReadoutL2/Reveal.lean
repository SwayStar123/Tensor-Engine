/- One SGD step's transcript determines the reader's norm (gpt-6-pro p24, Prop 3.1), on the executed step
   (`Training.outAfter`): an algebraic identity, not a theorem about conditional laws.

   Network with φ = id (so φ' = 1), any input ξ ∈ ℝ^d, any loss derivative ℓ', μP multiplier m = 1/n and learning
   rates lrU = η_u n, lrV = η_v n. With h = hid U ξ, h̄ = hid U ξ̄, χ = ℓ'(f_0(ξ)), g = ⟨ξ, ξ̄⟩/d, Q(w) = (1/n) Σ w_i²:
     f_1(ξ̄) = f_0(ξ̄) − η_u χ g Q(v) − η_v χ (1/n) Σ_i h_i h̄_i + η_u η_v χ² g f_0(ξ)   (`reveal_out_one`).
   So on the training input, (f_0, f_1) and the base (U, ξ) determine Q(v) whenever η_u χ ‖ξ‖²/d ≠ 0
   (`reveal_norm`): given U, the reader v lies on the sphere {Q(v) = q} ∩ the hyperplane {Σ v_i h_i = n f_0}.
   With η_u = 0 the step reveals nothing beyond f_0 (`reveal_none`). Witness: `reveal_witness`. -/
import TensorEngine.Proofs.Programs.Training.Step

open Finset

noncomputable section

namespace TensorEngine.ReadoutL2

open Programs.Training

variable {n d : ℕ}

/-- Normalised squared norm Q(w) = (1/n) Σ_i w_i². -/
def qn (w : Fin n → ℝ) : ℝ := (∑ i, w i ^ 2) / n

/-- **One executed SGD step of the linear-feature network (p24 (3.1)).** -/
theorem reveal_out_one (hn : n ≠ 0) (dloss : ℝ → ℝ) (ηu ηv : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ ξ' : Fin d → ℝ) :
    outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) U v ξ ξ'
      = out id (1 / n) U v ξ' - ηu * chi id dloss (1 / n) U v ξ * gram ξ ξ' * qn v
        - ηv * chi id dloss (1 / n) U v ξ * ((∑ i, hid U ξ i * hid U ξ' i) / n)
        + ηu * ηv * chi id dloss (1 / n) U v ξ ^ 2 * gram ξ ξ' * out id (1 / n) U v ξ := by
  have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast hn
  rw [outAfter_eq, out_eq, out_eq, qn]
  simp only [id, mul_one, Finset.sum_mul, Finset.mul_sum, Finset.sum_div, ← Finset.sum_sub_distrib,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  field_simp
  ring

/-- **The transcript reveals Q(v) (p24 (3.2)):** for η_u χ ‖ξ‖²/d ≠ 0,
    Q(v) = (f_0 − η_v χ Q(h) + η_u η_v χ² (‖ξ‖²/d) f_0 − f_1) / (η_u χ ‖ξ‖²/d). -/
theorem reveal_norm (hn : n ≠ 0) (dloss : ℝ → ℝ) (ηu ηv : ℝ) (U : Fin n → Fin d → ℝ) (v : Fin n → ℝ)
    (ξ : Fin d → ℝ) (hne : ηu * chi id dloss (1 / n) U v ξ * gram ξ ξ ≠ 0) :
    qn v = (out id (1 / n) U v ξ - ηv * chi id dloss (1 / n) U v ξ * qn (hid U ξ)
        + ηu * ηv * chi id dloss (1 / n) U v ξ ^ 2 * gram ξ ξ * out id (1 / n) U v ξ
        - outAfter id (fun _ => 1) dloss (1 / n) (ηu * n) (ηv * n) U v ξ ξ)
      / (ηu * chi id dloss (1 / n) U v ξ * gram ξ ξ) := by
  rw [eq_div_iff hne, reveal_out_one hn]
  unfold qn
  simp only [← sq]
  ring

/-- **No reveal without an input-weight step:** at η_u = 0, readers with the same f_0 have the same f_1. -/
theorem reveal_none (dloss : ℝ → ℝ) (ηv : ℝ) (U : Fin n → Fin d → ℝ) {v v' : Fin n → ℝ} (ξ : Fin d → ℝ)
    (h0 : out id (1 / n) U v ξ = out id (1 / n) U v' ξ) :
    outAfter id (fun _ => 1) dloss (1 / n) 0 (ηv * n) U v ξ ξ
      = outAfter id (fun _ => 1) dloss (1 / n) 0 (ηv * n) U v' ξ ξ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp [outAfter_eq]
  have h := reveal_out_one hn.ne' dloss 0 ηv U v ξ ξ
  have h' := reveal_out_one hn.ne' dloss 0 ηv U v' ξ ξ
  simp only [zero_mul] at h h'
  rw [h, h', chi, chi, h0]

/-- Witness: d = 1, ξ = 1, U = (1, 1)ᵀ, ℓ' = id; readers v = (1, 1) and v' = (2, 0) give the same f_0 = 1, but
    for η_u ≠ 0 different f_1. -/
theorem reveal_witness {ηu : ℝ} (hηu : ηu ≠ 0) (ηv : ℝ) :
    out id (1 / 2) (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![1, 1] ![1]
        = out id (1 / 2) (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![2, 0] ![1] ∧
      outAfter id (fun _ => 1) id (1 / 2) (ηu * 2) (ηv * 2) (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![1, 1] ![1] ![1]
        ≠ outAfter id (fun _ => 1) id (1 / 2) (ηu * 2) (ηv * 2) (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![2, 0] ![1] ![1] := by
  have h1 := reveal_out_one (n := 2) two_ne_zero id ηu ηv (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![1, 1] ![1] ![1]
  have h2 := reveal_out_one (n := 2) two_ne_zero id ηu ηv (![![1], ![1]] : Fin 2 → Fin 1 → ℝ) ![2, 0] ![1] ![1]
  simp only [Nat.cast_ofNat] at h1 h2
  refine ⟨by norm_num [out_eq, hid_apply, Fin.sum_univ_two], fun h => hηu ?_⟩
  rw [h1, h2] at h
  simp [chi, out_eq, hid_apply, gram, qn, Fin.sum_univ_two] at h
  linarith

end TensorEngine.ReadoutL2
