/- Row inputs and empirical Gram-Schmidt projections. -/
import TensorEngine.Proofs.Programs.GS

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-- The input vectors x̃^a of a stage-k array of G-vars (0 for a > k). -/
def xin {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) : Fin n → ℝ := fun j => inp σ φ k a (G j)

/-- Euclidean-unit (or zero) Gram-Schmidt directions q_s = dir_s / √n. -/
def qd {k : ℕ} (G : Fin n → Fin k → ℝ) (s : ℕ) : Fin n → ℝ :=
  (Real.sqrt n)⁻¹ • gsDir mat (xin σ φ G) s

/-- Π_w = I − Σ_{s<k, mat s = w} q_s q_sᵀ. -/
def piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (w : Fin M) (l j : Fin n) : ℝ :=
  (if l = j then 1 else 0) - ∑ s : Fin k, if mat s = w then qd mat σ φ G s l * qd mat σ φ G s j else 0

lemma inp_snoc {k a : ℕ} (ha : a ≤ k) (u : Fin k → ℝ) (z : ℝ) :
    inp σ φ (k + 1) a (Fin.snoc (α := fun _ => ℝ) u z) = inp σ φ k a u := by
  unfold inp
  rw [dif_pos (ha.trans (Nat.le_succ k)), dif_pos ha]
  congr 2
  funext i
  have : (Fin.castLE (ha.trans (Nat.le_succ k)) i : Fin (k + 1)) = Fin.castSucc (Fin.castLE ha i) :=
    Fin.ext rfl
  rw [this, Fin.snoc_castSucc]

lemma inp_self (k : ℕ) (u : Fin k → ℝ) : inp σ φ k k u = σ k * φ k u := by
  unfold inp
  rw [dif_pos le_rfl]
  rfl

lemma xin_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {a : ℕ} (ha : a ≤ k) :
    xin σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) a = xin σ φ G a := by
  funext j
  exact inp_snoc σ φ ha (G j) (z j)

lemma empGram_eq_ip {k : ℕ} (G : Fin n → Fin k → ℝ) :
    empGram σ φ G = fun a b => ip (xin σ φ G a) (xin σ φ G b) := rfl

lemma qd_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {s : ℕ} (hs : s ≤ k) :
    qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s := by
  unfold qd
  rw [(gs_congr mat (x := xin σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)))
    (x' := xin σ φ G) s fun a ha => xin_snoc σ φ G z (ha.trans hs)).1]

/-- q_kᵀ Π_(mat k) = q_kᵀ: the k-th direction is orthogonal to the earlier directions of its matrix. -/
lemma qd_piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (j : Fin n) :
    ∑ l, qd mat σ φ G k l * piPerp mat σ φ G (mat k) l j = qd mat σ φ G k j := by
  have h0 : ∑ l, qd mat σ φ G k l * ∑ s : Fin k,
      (if mat s = mat k then qd mat σ φ G s l * qd mat σ φ G s j else 0) = 0 := by
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun s _ => ?_
    by_cases hm : mat (s : ℕ) = mat k
    · simp only [hm, ite_true]
      rw [show ∑ l, qd mat σ φ G k l * (qd mat σ φ G s l * qd mat σ φ G s j)
          = (∑ l, qd mat σ φ G k l * qd mat σ φ G s l) * qd mat σ φ G s j by
        rw [sum_mul]; exact sum_congr rfl fun l _ => by ring]
      rw [qd, qd, sum_smul_mul_smul, (gs_orth mat (xin σ φ G) k s s.isLt hm).2, zero_mul]
    · simp [hm]
  simp only [piPerp, mul_sub, sum_sub_distrib, h0, sub_zero, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true]

/-- Directions and projections at stage k + 1 after appending a coordinate. -/
lemma piPerp_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (w : Fin M) (l j : Fin n) :
    piPerp mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) w l j
      = piPerp mat σ φ G w l j - (if mat k = w then qd mat σ φ G k l * qd mat σ φ G k j else 0) := by
  have : ∀ s : Fin k, qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s :=
    fun s => qd_snoc mat σ φ G z s.isLt.le
  simp only [piPerp, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, this,
    qd_snoc mat σ φ G z le_rfl]
  ring

section

variable {φ} (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_inp (k a : ℕ) : Measurable (inp σ φ k a) := by
  by_cases h : a ≤ k
  · have : inp σ φ k a = fun u => σ a * φ a (fun i => u (Fin.castLE h i)) := by
      funext u
      simp only [inp, dif_pos h]
    rw [this]
    exact measurable_const.mul ((hφ a).comp (measurable_pi_iff.2 fun i => measurable_pi_apply _))
  · have : inp σ φ k a = fun _ => 0 := by
      funext u
      simp only [inp, dif_neg h]
    rw [this]
    exact measurable_const

end

end TensorEngine.Programs
