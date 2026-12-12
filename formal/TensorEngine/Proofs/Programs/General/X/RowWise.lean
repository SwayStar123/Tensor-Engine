/- A NETSOR⊤ program read row by row as a GenX program: the input map `rowX`, x̃^a_j = σ_a φ_a(g_j^(<a)), and the
   identity of the executed programs (`gvarsT_eq_rowX`). Every moment-free resampling law is `GenX.resampleGen_law` at
   `rowX`. -/
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.General.X.Base
import TensorEngine.Proofs.Programs.Transpose.Defs

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- The row-wise input map x̃^a_j = σ_a φ_a(g_j^(<a)). -/
def rowX : GenX.InMap := fun a G j => σ a * φ a (G j)

variable {σ φ} in
lemma xin_rowX {n k : ℕ} (G : Fin n → Fin k → ℝ) (a : ℕ) : GenX.xin (rowX σ φ) G a = fun i => inp σ φ k a (G i) := by
  unfold GenX.xin inp rowX
  split_ifs <;> rfl

variable {σ φ} in
lemma meas_rowX (hφ : ∀ a, Measurable (φ a)) : GenX.Meas (rowX σ φ) := fun _ a =>
  measurable_pi_iff.2 fun j => measurable_const.mul ((hφ a).comp (measurable_pi_apply j))

/-- The executed program is the row-wise GenX program. -/
theorem gvarsT_eq_rowX (n : ℕ) : ∀ k, gvarsT mat tr σ φ n k = GenX.gvarsT mat tr (rowX σ φ) n k
  | 0 => rfl
  | k + 1 => by
      funext Ws i
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr σ φ n k Ws i) _ = Fin.snoc (α := fun _ => ℝ) _ _
      rw [gvarsT_eq_rowX n k]
      congr 1
      have hx : GenX.xin (rowX σ φ) (GenX.gvarsT mat tr (rowX σ φ) n k Ws) k
          = fun j => σ k * φ k (GenX.gvarsT mat tr (rowX σ φ) n k Ws j) := by
        rw [xin_rowX]
        simp [inp]
      rw [hx]
      by_cases ht : tr k
      · simp only [ht, if_true, Ops.linearT_apply, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring
      · simp only [ht, Bool.false_eq_true, if_false, Ops.linear_apply, Finset.sum_mul]
        exact Finset.sum_congr rfl fun j _ => by ring

lemma gvarsT_false (n : ℕ) : ∀ k, gvarsT mat (fun _ => false) σ φ n k = gvarsR mat σ φ n k
  | 0 => rfl
  | k + 1 => by
      have ih := gvarsT_false n k
      funext Ws i
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat (fun _ => false) σ φ n k Ws i)
        ((if false = true then Ops.linearT (σ k / Real.sqrt n) (blk Ws (mat k))
            (fun j => φ k (gvarsT mat (fun _ => false) σ φ n k Ws j))
          else Ops.linear (σ k / Real.sqrt n) (blk Ws (mat k))
            (fun j => φ k (gvarsT mat (fun _ => false) σ φ n k Ws j))) i) = _
      rw [ih]
      rfl

section

variable {mat tr σ φ} {n : ℕ} (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_gvarsT : ∀ k, Measurable (gvarsT mat tr σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvarsT k
      rw [measurable_pi_iff]
      intro i
      have hlin : Measurable fun W : Idx M n → ℝ =>
          (if tr k then Ops.linearT (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))
            else Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))) i := by
        by_cases h : tr k = true
        · simp only [h, ite_true, Ops.linearT_apply, blk]
          exact (Finset.measurable_sum (f := fun j (W : Idx M n → ℝ) => φ k (gvarsT mat tr σ φ n k W j)
            * W (mat k, j, i)) _ fun j _ => ((hφ k).comp ((measurable_pi_apply j).comp ih)).mul
              (measurable_pi_apply _)).mul_const _
        · have h' : tr k = false := by simpa using h
          simp only [h', Bool.false_eq_true, ite_false, Ops.linear_apply, blk]
          exact (Finset.measurable_sum (f := fun j (W : Idx M n → ℝ) => W (mat k, i, j)
            * φ k (gvarsT mat tr σ φ n k W j)) _ fun j _ => (measurable_pi_apply _).mul
              ((hφ k).comp ((measurable_pi_apply j).comp ih))).mul_const _
      have hfst : Measurable fun W : Idx M n → ℝ => gvarsT mat tr σ φ n k W i := (measurable_pi_apply i).comp ih
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hlin)

variable (mat σ) in
lemma measurable_gvarsR (k : ℕ) : Measurable (gvarsR mat σ φ n k) := by
  rw [← gvarsT_false]
  exact measurable_gvarsT hφ k

end

end TensorEngine.Programs
