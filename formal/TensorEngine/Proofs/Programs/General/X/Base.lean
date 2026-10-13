/- General NETSOR⊤ with an abstract input map (namespace `GenX`): the input x̃^a of instruction a may be ANY
   measurable function of the whole array of the G-vars before a (not only of each row), e.g. a nonlinearity
   whose coefficients are scalar moments (1/n) Σ_i ψ(g_i) of earlier G-vars (NETSOR⊤+). The input of a reads
   the first a G-vars only, so it does not change when later G-vars are appended (`xin_snoc`); measurability
   (`Meas`) is the only assumption. This file: the input map, the Gram-Schmidt directions, the projections, the
   executed program. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.Answers
import TensorEngine.Proofs.Programs.Transpose.ResampleTLaw

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

/-- An input map: from the array of the first a G-vars (n rows) to the σ-scaled input vector x̃^a. -/
abbrev InMap : Type := ∀ {n : ℕ} (a : ℕ), (Fin n → Fin a → ℝ) → Fin n → ℝ

/-- Every input is a measurable function of the array. -/
def Meas (X : InMap) : Prop := ∀ (n a : ℕ), Measurable (X (n := n) a)

variable {M : ℕ} {n : ℕ}

/-- The input vectors of a stage-k array (0 for a > k). -/
def xin (X : InMap) {k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) : Fin n → ℝ :=
  if h : a ≤ k then X a (fun i b => G i (Fin.castLE h b)) else 0

/-- Euclidean-unit (or zero) Gram-Schmidt directions within the classes of the class map c. -/
def qd {N : ℕ} (c : ℕ → Fin N) (X : InMap) {k : ℕ} (G : Fin n → Fin k → ℝ) (s : ℕ) : Fin n → ℝ :=
  (Real.sqrt n)⁻¹ • gsDir c (xin X G) s

/-- Π_w = I − Σ_(s<k, class w) q_s q_sᵀ. -/
def piPerp {N : ℕ} (c : ℕ → Fin N) (X : InMap) {k : ℕ} (G : Fin n → Fin k → ℝ) (w : Fin N) (l j : Fin n) : ℝ :=
  (if l = j then 1 else 0) - ∑ s : Fin k, if c s = w then qd c X G s l * qd c X G s j else 0

/-- The empirical Gram matrix of the inputs, ⟨x̃^a, x̃^b⟩_n. -/
def empGram (X : InMap) {k : ℕ} (G : Fin n → Fin k → ℝ) (a b : ℕ) : ℝ := ip (xin X G a) (xin X G b)

/-- The executed program: g^k = (1/√n) W x̃^k (`Ops.linear`), or (1/√n) Wᵀ x̃^k (`Ops.linearT`) for a
    transposed use, x̃^k = X k (g^0, ..., g^(k-1)). -/
def gvarsT (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) (n : ℕ) : (k : ℕ) → (Idx M n → ℝ) → Fin n → Fin k → ℝ
  | 0 => fun _ _ => Fin.elim0
  | k + 1 => fun Ws i => Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n k Ws i)
      ((if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)
        else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (xin X (gvarsT mat tr X n k Ws) k)) i)

section Lemmas

variable {N : ℕ} (c : ℕ → Fin N) (X : InMap)

lemma empGram_eq_ip {k : ℕ} (G : Fin n → Fin k → ℝ) :
    empGram X G = fun a b => ip (xin X G a) (xin X G b) := rfl

lemma xin_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {a : ℕ} (ha : a ≤ k) :
    xin X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) a = xin X G a := by
  unfold xin
  rw [dif_pos (ha.trans (Nat.le_succ k)), dif_pos ha]
  congr 1
  funext i b
  have : (Fin.castLE (ha.trans (Nat.le_succ k)) b : Fin (k + 1)) = Fin.castSucc (Fin.castLE ha b) := rfl
  rw [this]
  exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ _

lemma qd_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) {s : ℕ} (hs : s ≤ k) :
    qd c X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd c X G s := by
  unfold qd
  rw [(gs_congr c (x := xin X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)))
    (x' := xin X G) s fun a ha => xin_snoc X G z (ha.trans hs)).1]

lemma qd_piPerp {k : ℕ} (G : Fin n → Fin k → ℝ) (j : Fin n) :
    ∑ l, qd c X G k l * piPerp c X G (c k) l j = qd c X G k j := by
  have h0 : ∑ l, qd c X G k l * ∑ s : Fin k,
      (if c s = c k then qd c X G s l * qd c X G s j else 0) = 0 := by
    simp_rw [mul_sum]
    rw [sum_comm]
    refine sum_eq_zero fun s _ => ?_
    by_cases hm : c (s : ℕ) = c k
    · simp only [hm, ite_true]
      rw [show ∑ l, qd c X G k l * (qd c X G s l * qd c X G s j)
          = (∑ l, qd c X G k l * qd c X G s l) * qd c X G s j by
        rw [sum_mul]; exact sum_congr rfl fun l _ => by ring]
      rw [qd, qd, sum_smul_mul_smul, (gs_orth c (xin X G) k s s.isLt hm).2, zero_mul]
    · simp [hm]
  simp only [piPerp, mul_sub, sum_sub_distrib, h0, sub_zero, mul_ite, mul_one, mul_zero,
    sum_ite_eq', mem_univ, ite_true]

lemma piPerp_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) (w : Fin N) (l j : Fin n) :
    piPerp c X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) w l j
      = piPerp c X G w l j - (if c k = w then qd c X G k l * qd c X G k j else 0) := by
  have : ∀ s : Fin k, qd c X (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd c X G s :=
    fun s => qd_snoc c X G z s.isLt.le
  simp only [piPerp, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, this, qd_snoc c X G z le_rfl]
  ring

variable {X}

lemma measurable_xin_of (hXm : Meas X) {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (a : ℕ) : Measurable fun ω => xin X (G ω) a := by
  unfold xin
  by_cases h : a ≤ k
  · simp only [dif_pos h]
    refine (hXm n a).comp ?_
    rw [measurable_pi_iff]
    intro i
    rw [measurable_pi_iff]
    intro b
    exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp hG)
  · simp only [dif_neg h]
    exact measurable_const

lemma measurable_qd_of (hXm : Meas X) {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (s : ℕ) : Measurable fun ω => qd c X (G ω) s := by
  unfold qd
  exact measurable_vec_smul measurable_const (measurable_gsDir c (x := fun ω => xin X (G ω))
    (fun a => measurable_xin_of hXm hG a) s)

end Lemmas

end TensorEngine.Programs.GenX
