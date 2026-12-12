-- owner: S-G5sq
import TensorEngine.Proofs.BorelFeedback.ZeroStep
import Mathlib.Analysis.Matrix.Normed
import TensorEngine.Proofs.Programs.Measurable.BasisEvent

open Finset MeasureTheory
open scoped Matrix Matrix.Norms.Elementwise

noncomputable section

namespace TensorEngine.BorelFeedback

open TensorEngine.Programs
open TensorEngine.Programs.Measurable

variable {M L k n : ℕ} {P : Program M L}

/-- The fresh-column correlations are bounded by the two empirical scalar energies. -/
lemma abs_ip_le_mean_energy (x z : Row n) : |ip x z| ≤ (ip x x + ip z z)/2 := by
  simp only [ip, abs_div, abs_of_nonneg (Nat.cast_nonneg n : 0 ≤ (n : ℝ))]
  have hs : abs (∑ i, x i * z i) ≤ ((∑ i,x i*x i) + (∑ i,z i*z i))/2 := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ i, ((x i)^2+(z i)^2)/2 := by
        apply sum_le_sum
        intro i _
        rw [abs_mul]
        nlinarith [sq_nonneg (|x i| - |z i|),sq_abs (x i),sq_abs (z i)]
      _ = _ := by simp only [← Finset.sum_div,Finset.sum_add_distrib,sq]
  exact (div_le_div_of_nonneg_right hs (Nat.cast_nonneg n)).trans_eq (by ring)

/-- A bounded inverse and bounded input and noise energies bound retained projection coefficients. -/
lemma fresh_projection_coeff_le (x : ℕ → Row n) (S : Finset ℕ) (e : Row n)
    {B C D : ℝ} (hB : 0 ≤ B) (hC : 0 ≤ C) (hD : 0 ≤ D)
    (hInv : ‖(gramOn x S)⁻¹‖ ≤ B)
    (hX : ∀ j ∈ S, ip (x j) (x j) ≤ C) (hE : ip e e ≤ D) :
    ∀ j ∈ S, |solveOn x S (fun t => ip (x t) e) j| ≤ (S.card:ℝ)*B*((C+D)/2) := by
  classical
  intro j hj
  rw [solveOn,solveMat,dite_eq_left hj]
  change |∑ i : S, (gramOn x S)⁻¹ ⟨j,hj⟩ i * ip (x i.val) e| ≤ _
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  calc
    _ ≤ ∑ _ : S, B*((C+D)/2) := by
      apply sum_le_sum
      intro i _
      rw [abs_mul]
      have he : |(gramOn x S)⁻¹ ⟨j,hj⟩ i| ≤ ‖(gramOn x S)⁻¹‖ := by
        simpa only [Real.norm_eq_abs] using
          Matrix.norm_entry_le_entrywise_sup_norm (gramOn x S)⁻¹ (i := ⟨j,hj⟩) (j := i)
      exact mul_le_mul (he.trans hInv)
        ((abs_ip_le_mean_energy (x i.val) e).trans (by linarith [hX i.val i.property]))
        (abs_nonneg _) hB
    _ = _ := by simp [nsmul_eq_mul,mul_assoc]

/-- Deterministic retained regression and the fresh projection bound a new dead-coordinate error. -/
lemma dead_zero_pointwise (E : Fin n → Row (k+1)) (i : Fin n)
    {η R C H : ℝ} (hη : 0 ≤ η) (hR : 1 ≤ R) (hC : 0 ≤ C) (hH : 0 ≤ H) (p : ℕ)
    (hspanX : ∀ j < k, cls P.mat P.tr j = cls P.mat P.tr k →
      ∃ b : ℕ → ℝ, GenX.xin P.X (P.resampled (initCol E)) j =
        ∑ a ∈ P.same k, b a • GenX.xin P.X (P.resampled (initCol E)) a)
    (hspanU : ∀ j < k, cls P.mat P.tr j = oppClass P.mat P.tr k → j ∉ P.opposite k →
      ∃ b : ℕ → ℝ, GenX.xin P.X (P.resampled (initCol E)) j =
        ∑ a ∈ P.opposite k with a < j, b a • GenX.xin P.X (P.resampled (initCol E)) a)
    (hGX : IsUnit (gramOn (GenX.xin P.X (P.resampled (initCol E))) (P.same k)).det)
    (hGU : IsUnit (gramOn (GenX.xin P.X (P.resampled (initCol E))) (P.opposite k)).det)
    (hY : ∀ j ∈ P.same k, |GenX.colOf (P.resampled (initCol E)) j i| ≤ R)
    (hx : ∀ j ∈ P.opposite k, |GenX.xin P.X (P.resampled (initCol E)) j i| ≤ C*R^p)
    (hc : ∀ j ∈ P.same k, |cReg (GenX.xin P.X (P.resampled (initCol E))) (P.same k) k j-P.coef k j| ≤ η)
    (hd : ∀ j ∈ P.opposite k, |dReg (GenX.xin P.X (P.resampled (initCol E)))
      (GenX.colOf (P.resampled (initCol E))) (P.same k) (P.opposite k) k j| ≤ η)
    (hq : gsNrm (cls P.mat P.tr) (GenX.xin P.X (P.resampled (initCol E))) k ≤ η)
    (hproj : ∀ j ∈ P.opposite k,
      |solveOn (GenX.xin P.X (P.resampled (initCol E))) (P.opposite k)
        (fun a => ip (GenX.xin P.X (P.resampled (initCol E)) a) (fun i => E i (Fin.last k))) j| ≤ H) :
    |P.resampled E i (Fin.last k) -
      ∑ j ∈ P.same k, P.coef k j*GenX.colOf (P.resampled (initCol E)) j i| ≤
      η * (((P.same k).card+(P.opposite k).card*C*(1+H))*R^(p+1)+|E i (Fin.last k)|) := by
  let G := P.resampled (initCol E)
  let x := GenX.xin P.X G
  let y := GenX.colOf G
  let e : Row n := fun j => E j (Fin.last k)
  let a := cReg x (P.same k) k
  let b := dReg x y (P.same k) (P.opposite k) k
  let c := solveOn x (P.opposite k) (fun j => ip (x j) e)
  let s := gsNrm (cls P.mat P.tr) x k
  have hs₀ : 0 ≤ s := Real.sqrt_nonneg _
  have hν := Programs.Measurable.resGen_basis_event P.mat P.tr P.X E (G := G) rfl
    (fun j hj => (mem_retained_iff.1 hj).imp_right And.left)
    (fun j hj => (mem_retained_iff.1 hj).imp_right And.left) hspanX hspanU hGX hGU
  have hEq : P.resampled E i (Fin.last k) - (∑ j ∈ P.same k, P.coef k j * y j i) =
      (∑ j ∈ P.same k, (a j-P.coef k j)*y j i) +
      (∑ j ∈ P.opposite k, b j*x j i) + s*(e i-∑ j ∈ P.opposite k, c j*x j i) := by
    have hrow := congrFun hν i
    simp only [GenX.colOf, Program.resampled, Nat.lt_succ_self, Fin.last, dite_eq_left,
      Pi.add_apply, Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul] at hrow
    have hG : P.resampled E i (Fin.last k) =
        (∑ j ∈ P.same k, a j*y j i) + (∑ j ∈ P.opposite k, b j*x j i) +
          s*(e i-∑ j ∈ P.opposite k, c j*x j i) := hrow
    rw [hG]
    simp only [sub_mul,Finset.sum_sub_distrib]
    ring
  have hSum {S : Finset ℕ} {a b : ℕ → ℝ} {A B : ℝ} (hA : 0 ≤ A)
      (ha : ∀ j ∈ S, |a j| ≤ A) (hb : ∀ j ∈ S, |b j| ≤ B) :
      |∑ j ∈ S, a j*b j| ≤ (S.card:ℝ)*(A*B) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    calc
      _ ≤ ∑ j ∈ S, A*B := by
        apply Finset.sum_le_sum
        intro j hj
        rw [abs_mul]
        exact mul_le_mul (ha j hj) (hb j hj) (abs_nonneg _) hA
      _ = _ := by rw [sum_const,nsmul_eq_mul]
  have ha := hSum hη hc hY
  have hb := hSum hη hd hx
  have hC' := hSum hH hproj hx
  have hsc : |s*(e i-∑ j ∈ P.opposite k, c j*x j i)| ≤
      η*(|e i| + ((P.opposite k).card:ℝ)*(H*(C*R^p))) := by
    rw [abs_mul,abs_of_nonneg hs₀]
    exact mul_le_mul hq ((abs_sub _ _).trans (add_le_add le_rfl hC')) (abs_nonneg _) hη
  have hR' : R ≤ R^(p+1) := by
    simpa only [pow_one] using pow_le_pow_right₀ hR (show 1 ≤ p+1 by omega)
  have hRp : R^p ≤ R^(p+1) := pow_le_pow_right₀ hR (Nat.le_succ _)
  rw [hEq]
  refine ((abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans (add_le_add ha hb)) hsc)).trans ?_
  nlinarith [mul_le_mul_of_nonneg_left hR' (by positivity : 0 ≤ (P.same k).card*η),
    mul_le_mul_of_nonneg_left hRp (by positivity : 0 ≤ (P.opposite k).card*η*C),
    mul_le_mul_of_nonneg_left hRp (by positivity : 0 ≤ η*(P.opposite k).card*H*C)]

end TensorEngine.BorelFeedback
