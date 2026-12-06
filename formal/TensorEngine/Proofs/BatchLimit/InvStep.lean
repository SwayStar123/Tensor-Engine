/- One executed batch SGD step preserves the invariant of `Inv.lean` (`tInv_succ`), hence the program is T executed
   steps (`tState_out`). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.BatchLimit.Inv

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (n_ne_zero_of momF)

/-! ### Algebra of the step (the constants n, √n, 1/B cancel) -/

lemma alg_U {B n : ℕ} (hn : (n : ℝ) ≠ 0) (η : ℝ) (D A g : Fin B → ℝ) :
    η * n * (1 / (B : ℝ)) * ∑ b, (1 / (n : ℝ) * D b * A b) * g b
      = η * ((1 / (B : ℝ)) * ∑ b, g b * (D b * A b)) := by
  have : ∑ b, (1 / (n : ℝ) * D b * A b) * g b = (1 / (n : ℝ)) * ∑ b, g b * (D b * A b) := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun b _ => by ring
  rw [this]
  field_simp

lemma alg_V {B n : ℕ} (hn : (n : ℝ) ≠ 0) (η : ℝ) (dl h : Fin B → ℝ) :
    η * n * (1 / (B : ℝ)) * ∑ b, dl b * (1 / (n : ℝ)) * h b = η * ((1 / (B : ℝ)) * ∑ b, dl b * h b) := by
  have : ∑ b, dl b * (1 / (n : ℝ)) * h b = (1 / (n : ℝ)) * ∑ b, dl b * h b := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun b _ => by ring
  rw [this]
  field_simp

lemma alg_W {B n : ℕ} (hn : (n : ℝ) ≠ 0) (hr : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ)) (η : ℝ)
    (S δ : Fin B → ℝ) :
    (η * n * (1 / (B : ℝ)) * ∑ b, (1 / (n : ℝ) * δ b * (1 / Real.sqrt n)) * S b) * (1 / Real.sqrt n)
      = η * ((1 / (B : ℝ)) * ∑ b, (S b / n) * δ b) := by
  have : ∑ b, (1 / (n : ℝ) * δ b * (1 / Real.sqrt n)) * S b * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ∑ b, (S b / n) * δ b := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    linear_combination (1 / (n : ℝ) * δ b * S b) * hr
  calc (η * n * (1 / (B : ℝ)) * ∑ b, (1 / (n : ℝ) * δ b * (1 / Real.sqrt n)) * S b) * (1 / Real.sqrt n)
      = η * n * (1 / (B : ℝ)) * ∑ b, (1 / (n : ℝ) * δ b * (1 / Real.sqrt n)) * S b * (1 / Real.sqrt n) := by
        rw [mul_assoc _ (∑ b, _), Finset.sum_mul]
    _ = η * n * (1 / (B : ℝ)) * ((1 / (n : ℝ)) * ∑ b, (S b / n) * δ b) := by rw [this]
    _ = η * ((1 / (B : ℝ)) * ∑ b, (S b / n) * δ b) := by field_simp

lemma alg_WT {B n : ℕ} (hn : (n : ℝ) ≠ 0) (hr : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ)) (η : ℝ)
    (y : Fin n → ℝ) (dd : Fin B → Fin n → ℝ) (p : Fin B → ℝ) :
    (η * n * (1 / (B : ℝ)) * ∑ b, p b * ∑ l, y l * (1 / (n : ℝ) * dd b l * (1 / Real.sqrt n))) * (1 / Real.sqrt n)
      = η * ((1 / (B : ℝ)) * ∑ b, ((∑ l, dd b l * y l) / n) * p b) := by
  have h1 : ∀ b, ∑ l, y l * (1 / (n : ℝ) * dd b l * (1 / Real.sqrt n))
      = (1 / (n : ℝ) * (1 / Real.sqrt n)) * ∑ l, dd b l * y l := fun b => by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun l _ => by ring
  simp_rw [h1]
  have : ∑ b, p b * ((1 / (n : ℝ) * (1 / Real.sqrt n)) * ∑ l, dd b l * y l) * (1 / Real.sqrt n)
      = (1 / (n : ℝ)) * ∑ b, ((∑ l, dd b l * y l) / n) * p b := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun b _ => ?_
    linear_combination (1 / (n : ℝ) * p b * ∑ l, dd b l * y l) * hr
  calc (η * n * (1 / (B : ℝ)) * ∑ b, p b * ((1 / (n : ℝ) * (1 / Real.sqrt n)) * ∑ l, dd b l * y l))
        * (1 / Real.sqrt n)
      = η * n * (1 / (B : ℝ)) * ∑ b, p b * ((1 / (n : ℝ) * (1 / Real.sqrt n)) * ∑ l, dd b l * y l)
        * (1 / Real.sqrt n) := by
        rw [mul_assoc _ (∑ b, _), Finset.sum_mul]
    _ = η * n * (1 / (B : ℝ)) * ((1 / (n : ℝ)) * ∑ b, ((∑ l, dd b l * y l) / n) * p b) := by rw [this]
    _ = η * ((1 / (B : ℝ)) * ∑ b, ((∑ l, dd b l * y l) / n) * p b) := by field_simp

namespace Cfg

variable (c : Cfg)

lemma fin_lt_P (b : Fin c.B) : (b : ℕ) < c.P := lt_of_lt_of_le b.isLt (Nat.le_add_right _ _)

section StepEqs

variable {n : ℕ} (W : Fin n → Fin n → ℝ) (U : Fin n → Fin c.d → ℝ) (v : Fin n → ℝ)

lemma stepU_eq (i : Fin n) (j : Fin c.d) :
    c.stepU W U v i j = U i j - (c.η * n * (1 / (c.B : ℝ))) * ∑ b : Fin c.B,
      (1 / (n : ℝ) * netDx1 c.act c.dact (c.dl b) W U v (c.inp b) i * c.dact (netH1 U (c.inp b) i)) * c.inp b j := by
  simp only [stepU, meanGradU, batchMean, netGradU]
  ring

lemma stepW_eq (i j : Fin n) :
    c.stepW W U v i j = W i j - (c.η * n * (1 / (c.B : ℝ))) * ∑ b : Fin c.B,
      (1 / (n : ℝ) * netDelta2 c.act c.dact (c.dl b) W U v (c.inp b) i * (1 / Real.sqrt n))
        * c.act (netH1 U (c.inp b) j) := by
  simp only [stepW, meanGradW, batchMean, netGradW]
  have : ∀ b : Fin c.B, 1 / (n : ℝ) * netDelta2 c.act c.dact (c.dl b) W U v (c.inp b) i
      * c.act (netH1 U (c.inp b) j) * (1 / Real.sqrt n)
      = (1 / (n : ℝ) * netDelta2 c.act c.dact (c.dl b) W U v (c.inp b) i * (1 / Real.sqrt n))
        * c.act (netH1 U (c.inp b) j) := fun b => by ring
  simp only [this]
  ring

lemma stepV_eq (i : Fin n) :
    c.stepV W U v i = v i - (c.η * n * (1 / (c.B : ℝ))) * ∑ b : Fin c.B,
      netGradV c.act (c.dl b) W U v (c.inp b) i := by
  simp only [stepV, meanGradV, batchMean]
  ring

end StepEqs

/-- The summand of the first-layer recursion (a named function so that splitting the sum stays short). -/
def g1 (u m : ℕ → ℝ) (b r : ℕ) : ℝ := c.wt (c.ex r) * (c.gram (c.ex r) b *
  ((u (c.bIdx r) - c.η * ∑ q ∈ Finset.range (c.cut r), c.wt (c.ex q) * (m (c.qIdx q r) * c.act (c.h1F u m q)))
    * c.dact (c.h1F u m r)))

lemma h1F_range' (u m : ℕ → ℝ) (s : ℕ) :
    c.h1F u m s = (∑ j : Fin c.d, c.X (c.ex s) j * u j)
      - c.η * ∑ r ∈ Finset.range (c.cut s), c.g1 u m (c.ex s) r := c.h1F_range u m s

variable {c} {n : ℕ} {Ws : Idx (c.K + 1) n → ℝ}

/-- The first layer after one step. -/
lemma tInv_h1_succ {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) (i : Fin n) :
    netH1 (c.tState Ws (t + 1)).1 (c.inp b) i = c.h1F (c.tRw Ws i) (c.tMo Ws) ((t + 1) * c.P + b) := by
  have hn := n_ne_zero_of i
  show netH1 (c.stepU (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2) (c.inp b) i = _
  rw [netH1_apply]
  simp_rw [c.stepU_eq]
  have hU : ∑ j, (c.tState Ws t).1 i j * c.inp b j = netH1 (c.tState Ws t).1 (c.inp b) i :=
    (netH1_apply _ _ _).symm
  have hgram : ∀ b' : ℕ, ∑ j, c.inp b' j * c.inp b j = c.gram b' b := fun _ => rfl
  rw [sum_step1, hU, hI.1 b hb i]
  simp_rw [hgram]
  have e := c.h1F_range' (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)
  rw [c.cut_add hb, c.ex_add hb] at e
  have hsm : (t + 1) * c.P = t * c.P + c.P := Nat.succ_mul t c.P
  rw [c.h1F_range' (c.tRw Ws i) (c.tMo Ws) ((t + 1) * c.P + b), c.cut_add (t := t + 1) hb, c.ex_add hb, hsm,
    Finset.sum_range_add, e]
  have hG : ∀ b' ∈ Finset.range c.P, c.g1 (c.tRw Ws i) (c.tMo Ws) b (t * c.P + b')
      = c.wt b' * (c.gram b' b * (netDx1 c.act c.dact (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1
          (c.tState Ws t).2.2 (c.inp b') i * c.dact (netH1 (c.tState Ws t).1 (c.inp b') i))) := by
    intro b' hb'
    have hb'P : b' < c.P := Finset.mem_range.1 hb'
    unfold g1
    rw [c.ex_add hb'P, c.cut_add hb'P]
    by_cases hbB : b' < c.B
    · rw [tInv_dx1 ht hI hb'P hbB i, hI.1 b' hb'P i]
    · simp only [c.wt_of_ge (not_lt.1 hbB), zero_mul]
  rw [Finset.sum_congr rfl hG, c.sum_range_wt (fun b' => c.gram b' b * (netDx1 c.act c.dact (c.dl b')
    (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b') i
      * c.dact (netH1 (c.tState Ws t).1 (c.inp b') i)))]
  rw [alg_U hn c.η (fun b' : Fin c.B => netDx1 c.act c.dact (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1
    (c.tState Ws t).2.2 (c.inp b') i) (fun b' : Fin c.B => c.dact (netH1 (c.tState Ws t).1 (c.inp b') i))
    (fun b' : Fin c.B => c.gram b' b)]
  ring

/-- The readout weights after one step. -/
lemma tInv_v_succ {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) {b : ℕ} (hb : b < c.P) (i : Fin n) :
    (c.tState Ws (t + 1)).2.2 i = c.vF (c.tRw Ws i) (c.tMo Ws) ((t + 1) * c.P + b) := by
  have hn := n_ne_zero_of i
  show c.stepV (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 i = _
  have e := c.vF_range (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)
  rw [c.cut_add hb] at e
  have hsm : (t + 1) * c.P = t * c.P + c.P := Nat.succ_mul t c.P
  rw [c.vF_range (c.tRw Ws i) (c.tMo Ws) ((t + 1) * c.P + b), c.cut_add (t := t + 1) hb, hsm,
    Finset.sum_range_add, c.stepV_eq, hI.2.1 b hb i, e]
  have hG : ∀ b' ∈ Finset.range c.P, c.wt (c.ex (t * c.P + b')) * (c.dl (c.ex (t * c.P + b'))
        (c.tMo Ws (c.outIdx (t * c.P + b'))) * c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b')))
      = c.wt b' * (c.dl b' (c.tMo Ws (c.outIdx (t * c.P + b')))
        * c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b'))) := fun b' hb' => by
    rw [c.ex_add (Finset.mem_range.1 hb')]
  rw [Finset.sum_congr rfl hG, c.sum_range_wt (fun b' => c.dl b' (c.tMo Ws (c.outIdx (t * c.P + b')))
    * c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b')))]
  have hgrad : ∀ b' : Fin c.B, netGradV c.act (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1
      (c.tState Ws t).2.2 (c.inp b') i
      = c.dl b' (c.tMo Ws (c.outIdx (t * c.P + b'))) * (1 / (n : ℝ))
        * c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b')) := by
    intro b'
    unfold netGradV
    rw [tInv_out ht.le hI (c.fin_lt_P b'), tInv_h2 ht.le hI (c.fin_lt_P b') i]
  simp_rw [hgrad]
  rw [alg_V hn c.η (fun b' : Fin c.B => c.dl b' (c.tMo Ws (c.outIdx (t * c.P + b'))))
    (fun b' : Fin c.B => c.act (c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b')))]
  ring

/-- W applied to a vector after one step. -/
lemma tInv_W_succ {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, (c.tState Ws (t + 1)).2.1 i j * x j) * (1 / Real.sqrt n)
      = (∑ j, blk Ws 0 i j * x j) * (1 / Real.sqrt n)
        - c.η * ∑ r ∈ Finset.range ((t + 1) * c.P), c.wt (c.ex r) *
            (((∑ j, c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) r) * x j) / n) * c.d2F (c.tRw Ws i) (c.tMo Ws) r) := by
  have hn := n_ne_zero_of i
  have hr := inv_sqrt_mul_inv_sqrt n
  show (∑ j, c.stepW (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 i j * x j) * (1 / Real.sqrt n) = _
  simp_rw [c.stepW_eq]
  rw [sum_step1, sub_mul, hI.2.2.1 x i]
  have hsm : (t + 1) * c.P = t * c.P + c.P := Nat.succ_mul t c.P
  rw [hsm, Finset.sum_range_add]
  have hG : ∀ b' ∈ Finset.range c.P, c.wt (c.ex (t * c.P + b')) * (((∑ j, c.act (c.h1F (c.tRw Ws j) (c.tMo Ws)
        (t * c.P + b')) * x j) / n) * c.d2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b'))
      = c.wt b' * (((∑ j, c.act (netH1 (c.tState Ws t).1 (c.inp b') j) * x j) / n)
        * netDelta2 c.act c.dact (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2
          (c.inp b') i) := by
    intro b' hb'
    have hbP := Finset.mem_range.1 hb'
    rw [c.ex_add hbP, tInv_delta2 ht.le hI hbP i]
    simp_rw [hI.1 b' hbP]
  rw [Finset.sum_congr rfl hG, c.sum_range_wt (fun b' => ((∑ j, c.act (netH1 (c.tState Ws t).1 (c.inp b') j)
    * x j) / n) * netDelta2 c.act c.dact (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2
      (c.inp b') i)]
  rw [alg_W hn hr c.η (fun b : Fin c.B => ∑ j, c.act (netH1 (c.tState Ws t).1 (c.inp b) j) * x j)
    (fun b : Fin c.B => netDelta2 c.act c.dact (c.dl b) (c.tState Ws t).2.1 (c.tState Ws t).1
      (c.tState Ws t).2.2 (c.inp b) i)]
  ring

/-- W transposed applied to a vector after one step. -/
lemma tInv_WT_succ {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) (y : Fin n → ℝ) (j : Fin n) :
    (∑ l, y l * (c.tState Ws (t + 1)).2.1 l j) * (1 / Real.sqrt n)
      = (∑ l, y l * blk Ws 0 l j) * (1 / Real.sqrt n)
        - c.η * ∑ r ∈ Finset.range ((t + 1) * c.P), c.wt (c.ex r) *
            (((∑ l, c.d2F (c.tRw Ws l) (c.tMo Ws) r * y l) / n) * c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) r)) := by
  have hn := n_ne_zero_of j
  have hr := inv_sqrt_mul_inv_sqrt n
  show (∑ l, y l * c.stepW (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 l j) * (1 / Real.sqrt n) = _
  simp_rw [c.stepW_eq]
  rw [sum_step2, sub_mul, hI.2.2.2 y j]
  have hsm : (t + 1) * c.P = t * c.P + c.P := Nat.succ_mul t c.P
  rw [hsm, Finset.sum_range_add]
  have hG : ∀ b' ∈ Finset.range c.P, c.wt (c.ex (t * c.P + b')) * (((∑ l, c.d2F (c.tRw Ws l) (c.tMo Ws)
        (t * c.P + b') * y l) / n) * c.act (c.h1F (c.tRw Ws j) (c.tMo Ws) (t * c.P + b')))
      = c.wt b' * (((∑ l, netDelta2 c.act c.dact (c.dl b') (c.tState Ws t).2.1 (c.tState Ws t).1
          (c.tState Ws t).2.2 (c.inp b') l * y l) / n) * c.act (netH1 (c.tState Ws t).1 (c.inp b') j)) := by
    intro b' hb'
    have hbP := Finset.mem_range.1 hb'
    rw [c.ex_add hbP, hI.1 b' hbP j]
    simp_rw [tInv_delta2 ht.le hI hbP]
  rw [Finset.sum_congr rfl hG, c.sum_range_wt (fun b' => ((∑ l, netDelta2 c.act c.dact (c.dl b')
    (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b') l * y l) / n)
      * c.act (netH1 (c.tState Ws t).1 (c.inp b') j))]
  rw [alg_WT hn hr c.η y (fun (b : Fin c.B) l => netDelta2 c.act c.dact (c.dl b) (c.tState Ws t).2.1
    (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b) l)
    (fun b : Fin c.B => c.act (netH1 (c.tState Ws t).1 (c.inp b) j))]
  ring

/-- One executed step preserves the invariant. -/
theorem tInv_succ {t : ℕ} (ht : t < c.T) (hI : c.tInv Ws t) : c.tInv Ws (t + 1) :=
  ⟨fun b hb i => tInv_h1_succ ht hI hb i, fun b hb i => tInv_v_succ ht hI hb i,
    fun x i => tInv_W_succ ht hI x i, fun y j => tInv_WT_succ ht hI y j⟩

variable (c Ws)

theorem tInv_all : ∀ t ≤ c.T, c.tInv Ws t
  | 0, _ => c.tInv_zero Ws
  | t + 1, h => tInv_succ (Nat.lt_of_succ_le h) (tInv_all t (Nat.le_of_succ_le h))

/-- **The batch program is T executed batch SGD steps**: after t ≤ T steps the executed network's output on the
    example b < B + E (a batch or an evaluation input) is the program moment f_(tP+b), its first and second layers
    are h1 and h2 there, its readout weights are v there. -/
theorem tState_out {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    netOut c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      = momF c.tPsi (c.tG Ws) (c.outIdx (t * c.P + b)) ∧
    (∀ i, netH1 (c.tState Ws t).1 (c.inp b) i = c.h1F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
    (∀ i, netH2 c.act (c.tState Ws t).2.1 (c.tState Ws t).1 (c.inp b) i
      = c.h2F (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) ∧
    (∀ i, (c.tState Ws t).2.2 i = c.vF (c.tRw Ws i) (c.tMo Ws) (t * c.P + b)) := by
  have hI := c.tInv_all Ws t ht
  exact ⟨tInv_out ht hI hb, hI.1 b hb, tInv_h2 ht hI hb, hI.2.1 b hb⟩

end Cfg

end TensorEngine.BatchLimit
