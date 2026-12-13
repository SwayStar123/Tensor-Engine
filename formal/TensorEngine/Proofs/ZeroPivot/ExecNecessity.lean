import TensorEngine.Proofs.ZeroPivot.ExecCount
import TensorEngine.Proofs.ZeroPivot.ExecSpan
import TensorEngine.Proofs.ZeroPivot.ExecGram
import TensorEngine.Proofs.ZeroPivot.ExecPopPD

open Finset MeasureTheory

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs

variable {M L K : ℕ} {P : Program M L}

/-- The executed input at a zero pivot satisfies its limit relation. -/
def Program.ExactAt (P : Program M L) {n K : ℕ} (G : Fin n → Row K) (k : ℕ) : Prop :=
  GenX.xin P.X G k = ∑ a ∈ P.same k, P.coef k a • GenX.xin P.X G a

/-- Few violating rows, a Gram lower bound and a fourth-moment bound force exactness at a zero-scale step. -/
lemma exactAt_of_few_violations (h : Standing P K) {k : ℕ} (hk : k < K) {n : ℕ} (W : Idx M n → ℝ)
    {lam M₄ : ℝ} (hn : 0 < n) (hlam : 0 < lam)
    (hex : ∀ r < k, P.pivot r = 0 → P.ExactAt (P.run n K W) r)
    (hnrm : gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.run n K W)) k = 0)
    (hG : ∀ v : ℕ → ℝ, (lam / 2) * ∑ a ∈ P.same k, v a ^ 2 ≤
      (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ P.same k, v a * eg (P.run n K W i) a) ^ 2)
    (h4 : (n : ℝ)⁻¹ * ∑ i, (∑ a ∈ P.same k, eg (P.run n K W i) a ^ 2) ^ 2 ≤ M₄)
    (hV : ((univ.filter fun i : Fin n => eg (P.run n K W i) k ≠ P.regressed k (P.run n K W i)).card : ℝ) /
      n * M₄ < lam ^ 2 / 4) :
    P.ExactAt (P.run n K W) k := by
  classical
  obtain ⟨b, hb⟩ := exists_exec_comb h hk (P.run n K W) hex hnrm
  have hrow (i : Fin n) : eg (P.run n K W i) k = ∑ a ∈ P.same k, b a * eg (P.run n K W i) a :=
    run_coord_of_comb h W hk b hb i
  have hviol (i : Fin n) : (eg (P.run n K W i) k ≠ P.regressed k (P.run n K W i)) ↔
      ∑ a ∈ P.same k, (b a - P.coef k a) * eg (P.run n K W i) a ≠ 0 := by
    unfold Program.regressed
    rw [hrow i]
    simp only [sub_mul, Finset.sum_sub_distrib]
    exact sub_ne_zero.symm
  have hz := sum_sq_eq_zero_of_few_violations (P.same k) (fun i a => eg (P.run n K W i) a)
    (fun a => b a - P.coef k a) hn hlam
    (hG _) h4 (by simpa only [hviol] using hV)
  have hb0 : ∀ a ∈ P.same k, b a = P.coef k a := fun a ha => by
    have := (Finset.sum_eq_zero_iff_of_nonneg fun _ _ => sq_nonneg _).1 hz a ha
    exact sub_eq_zero.1 (pow_eq_zero_iff (two_ne_zero) |>.1 this)
  unfold Program.ExactAt
  rw [hb]
  exact Finset.sum_congr rfl fun a ha => by rw [hb0 a ha]

end TensorEngine.BorelFeedback
