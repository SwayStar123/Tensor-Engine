-- owner: S-G9
import TensorEngine.Proofs.VardimRate.BetaStar.MomentError
import TensorEngine.Proofs.VardimRate.BetaStar.Conditioning

open Finset
open scoped InnerProductSpace

noncomputable section

namespace TensorEngine.VardimReal.BetaStar

/-- The Euclidean norm of a plain finite real row. -/
def rowL2 {N : ℕ} (f : Fin N → ℝ) : ℝ := ‖(WithLp.toLp 2 f : Vec (Fin N))‖

theorem rowL2_nonneg {N : ℕ} (f : Fin N → ℝ) : 0 ≤ rowL2 f := norm_nonneg _

theorem rowL2_sq {N : ℕ} (f : Fin N → ℝ) : rowL2 f^2 = ∑ i, f i^2 := by
  simp only [rowL2,PiLp.norm_sq_eq_of_L2,PiLp.toLp_apply,Real.norm_eq_abs,sq_abs]

/-- An ambient fitted error bounds the Euclidean norm on any one of its class blocks. -/
theorem class_rowL2_le {C : Type} [Fintype C] (n : C → ℕ) (c : C) (v : Vec (Program.Coord n)) :
    rowL2 (fun i : Fin (n c) => v.ofLp ⟨c,i⟩) ≤ ‖v‖ := by
  classical
  apply le_of_sq_le_sq _ (norm_nonneg _)
  rw [rowL2_sq,PiLp.norm_sq_eq_of_L2,Fintype.sum_sigma]
  simp only [Real.norm_eq_abs, sq_abs]
  exact single_le_sum (f := fun b : C => ∑ i : Fin (n b), v.ofLp ⟨b,i⟩^2)
    (fun _ _ => sum_nonneg fun _ _ => sq_nonneg _) (mem_univ c)

theorem rowL2_abs {N : ℕ} (f : Fin N → ℝ) : rowL2 (fun i => |f i|) = rowL2 f := by
  apply le_antisymm <;> apply le_of_sq_le_sq _ (rowL2_nonneg _)
  all_goals simp only [rowL2_sq,sq_abs,le_rfl]

theorem sum_abs_pow_le_rowL2 {N : ℕ} (f : Fin N → ℝ) (r : ℕ) (hr : 2 ≤ r) :
    (∑ i, |f i| ^r) ≤ rowL2 f^r := by
  have he (i : Fin N) : |f i| ≤ rowL2 f := by
    simpa only [Real.norm_eq_abs,rowL2] using PiLp.norm_apply_le (WithLp.toLp 2 f) i
  calc
    _ = ∑ i, |f i| ^2*|f i| ^(r-2) := by simp only [← pow_add,Nat.add_sub_of_le hr]
    _ ≤ ∑ i, |f i| ^2*rowL2 f^(r-2) := sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (he i) _) (sq_nonneg _)
    _ = _ := by simp only [sq_abs,← sum_mul,← rowL2_sq,← pow_add,Nat.add_sub_of_le hr]

/-- Cauchy–Schwarz on a nonnegative empirical product, with no normalization. -/
theorem abs_product_sum_le {N : ℕ} (x y : Fin N → ℝ) :
    (∑ i, |x i| *|y i|) ≤ rowL2 x*rowL2 y := by
  let u : Vec (Fin N) := WithLp.toLp 2 fun i => |x i|
  let v : Vec (Fin N) := WithLp.toLp 2 fun i => |y i|
  have h₁ : (∑ i, |x i| *|y i|) = ⟪u,v⟫_ℝ := by
    simp only [u,v,PiLp.inner_apply,RCLike.inner_apply,conj_trivial,WithLp.ofLp_toLp,mul_comm]
  rw [h₁]
  exact (real_inner_le_norm u v).trans_eq (congrArg₂ (· * ·) (rowL2_abs x) (rowL2_abs y))

/-- A pointwise dominant sum of absolute errors controls the total Euclidean error. -/
theorem rowL2_le_sum_of_pointwise {N d : ℕ} {H : Fin N → ℝ} (e : Fin N → Fin d → ℝ) {B : ℝ} (hB : 0 ≤ B)
    (h : ∀ i, |H i| ≤ B*∑ j, |e i j|) :
    rowL2 H ≤ B*∑ j, rowL2 (fun i => e i j) := by
  have hP : rowL2 H ≤ rowL2 (fun i => B*∑ j, |e i j|) := by
    apply le_of_sq_le_sq _ (rowL2_nonneg _)
    simp only [rowL2_sq]
    exact sum_le_sum fun i _ => by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (h i) 2
  let v (j : Fin d) : Vec (Fin N) := WithLp.toLp 2 fun i => |e i j|
  have hS : (WithLp.toLp 2 (fun i => B*∑ j, |e i j|) : Vec (Fin N)) = B • ∑ j, v j := by
    ext i
    simp only [PiLp.toLp_apply,PiLp.smul_apply,smul_eq_mul,v,WithLp.ofLp_sum,Finset.sum_apply]
  refine hP.trans ?_
  rw [rowL2,hS,norm_smul,Real.norm_eq_abs,abs_of_nonneg hB]
  apply mul_le_mul_of_nonneg_left _ hB
  refine (norm_sum_le _ _).trans_eq ?_
  exact sum_congr rfl fun j _ => rowL2_abs (fun i => e i j)

/-- Lipschitz gates create only the linear weighted cross term. -/
theorem weighted_lipschitz_error {N d : ℕ} (f : (Fin d → ℝ) → ℝ) {L : ℝ} (hL : 0 ≤ L)
    (hf : Limits.PseudoLipschitz f L 0) (g e : Fin N → Fin d → ℝ) (w : Fin N → ℝ) :
    (∑ i, |w i| *|f (g i+e i)-f (g i)|) ≤
      L*rowL2 w*∑ j, rowL2 (fun i => e i j) := by
  have h (i : Fin N) : |f (g i+e i)-f (g i)| ≤ L*∑ j, |e i j| := by
    have he := hf (g i+e i) (g i)
    simp only [pow_zero,mul_one,add_sub_cancel_left] at he
    exact he.trans (mul_le_mul_of_nonneg_left (Limits.pi_norm_le_sum_abs _) hL)
  calc
    _ ≤ ∑ i, |w i| *(L*∑ j, |e i j|) :=
      sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (abs_nonneg _)
    _ = L*(∑ j : Fin d, ∑ i : Fin N, |w i| * |e i j|) := by
      have hS : (∑ i : Fin N, ∑ j : Fin d, |w i| * |e i j|) =
          ∑ j : Fin d, ∑ i : Fin N, |w i| * |e i j| := Finset.sum_comm
      rw [← hS,mul_sum]
      exact sum_congr rfl fun i _ => by rw [← mul_sum]; ring
    _ ≤ L*(∑ j, rowL2 w*rowL2 (fun i => e i j)) :=
      mul_le_mul_of_nonneg_left (sum_le_sum fun j _ => abs_product_sum_le w (fun i => e i j)) hL
    _ = _ := by rw [← mul_sum,← mul_assoc]

/-- The weighted PL cross term separates the bounded bulk from the small error-only contribution. -/
theorem weighted_pl_error {N d p : ℕ} (hp : 1 ≤ p) {L : ℝ} (hL : 0 ≤ L)
    {f : (Fin d → ℝ) → ℝ} (hf : Limits.PseudoLipschitz f L p)
    (g e : Fin N → Fin d → ℝ) (w : Fin N → ℝ) (M : ℝ) (hM : 0 ≤ M)
    (hw : ∀ i, |w i| ≤ M) :
    (∑ i, |w i| *|f (g i+e i)-f (g i)|) ≤
      (6:ℝ)^p*L*(rowL2 (fun i => |w i| *(1+∑ j, |g i j| ^p)) *
        (∑ j, rowL2 (fun i => e i j)) +
        2*d*M*(∑ j, rowL2 (fun i => e i j)^(p+1))) := by
  let a := (6:ℝ)^p*L
  let u (i : Fin N) := |w i| *(1+∑ j, |g i j| ^p)
  let e₁ (j : Fin d) := rowL2 (fun i => e i j)
  let e₂ (j : Fin d) := e₁ j^(p+1)
  have ha : 0 ≤ a := by unfold a; positivity
  have hsum (j : Fin d) : (∑ i, |e i j| ^(p+1)) ≤ e₂ j :=
    sum_abs_pow_le_rowL2 _ (p+1) (by omega)
  have he (i : Fin N) (j l : Fin d) : |e i j| *|e i l| ^p ≤ |e i j| ^(p+1)+|e i l| ^(p+1) := by
    rcases le_total |e i j| |e i l| with h|h
    · refine (mul_le_mul_of_nonneg_right h (by positivity)).trans ?_
      rw [← pow_succ']
      exact le_add_of_nonneg_left (by positivity)
    · refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) h _) (abs_nonneg _)).trans ?_
      rw [← pow_succ']
      exact le_add_of_nonneg_right (by positivity)
  have hbulk : (∑ j, ∑ i, u i*|e i j|) ≤ rowL2 u * ∑ j, e₁ j := by
    rw [mul_sum]
    have hu (i : Fin N) : 0 ≤ u i := by unfold u; positivity
    refine sum_le_sum fun j _ => ?_
    have hh := abs_product_sum_le u (fun i => e i j)
    simpa only [abs_of_nonneg (hu _), e₁] using hh
  have hsmall : (∑ j, ∑ l, ∑ i, |w i| *(|e i j| *|e i l| ^p)) ≤ 2*d*M*∑ j, e₂ j := by
    calc
      _ ≤ ∑ j, ∑ l, M*(e₂ j+e₂ l) := by
        refine sum_le_sum fun j _ => sum_le_sum fun l _ => ?_
        calc
          _ ≤ ∑ i, M*(|e i j| ^(p+1)+|e i l| ^(p+1)) := sum_le_sum fun i _ =>
            mul_le_mul (hw i) (he i j l) (by positivity) hM
          _ ≤ _ := by
            rw [← mul_sum,sum_add_distrib]
            exact mul_le_mul_of_nonneg_left (add_le_add (hsum j) (hsum l)) hM
      _ = _ := by
        simp only [mul_add,sum_add_distrib,sum_const,card_univ,Fintype.card_fin,nsmul_eq_mul,← mul_sum]
        ring
  refine (sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (pl_pointwise_error hL hf _ _) (abs_nonneg _)).trans ?_
  have hSplit :
      (∑ i, |w i| *(a*(∑ j, |e i j|)*(1+(∑ j, |g i j| ^p)+(∑ j, |e i j| ^p)))) =
      a*((∑ j, ∑ i, u i*|e i j|)+(∑ j, ∑ l, ∑ i, |w i| *(|e i j| *|e i l| ^p))) := by
    have hpoint (i : Fin N) :
        |w i| *(a*(∑ j, |e i j|)*(1+(∑ j, |g i j| ^p)+(∑ j, |e i j| ^p))) =
        a*((∑ j, u i*|e i j|) + ∑ j, ∑ l, |w i| *(|e i j| *|e i l| ^p)) := by
      have hE (j : Fin d) :
          (∑ l : Fin d, |w i| *(|e i j| *|e i l| ^p)) =
          (|w i| *|e i j|)*(∑ l, |e i l| ^p) := by
        rw [mul_sum]
        exact sum_congr rfl fun l _ => by ring
      simp_rw [hE,← sum_mul,← mul_sum,u]
      ring
    have he : (∑ i, ∑ j : Fin d, ∑ l : Fin d, |w i| *(|e i j| *|e i l| ^p)) =
        ∑ j : Fin d, ∑ l : Fin d, ∑ i, |w i| *(|e i j| *|e i l| ^p) := by
      rw [sum_comm]
      exact sum_congr rfl fun j _ => sum_comm
    have hs : (∑ i : Fin N, ∑ j : Fin d, u i*|e i j|) =
        ∑ j : Fin d, ∑ i : Fin N, u i*|e i j| := Finset.sum_comm
    calc
      _ = ∑ i, a*((∑ j, u i*|e i j|) + ∑ j, ∑ l, |w i| *(|e i j| *|e i l| ^p)) :=
        sum_congr rfl fun i _ => hpoint i
      _ = _ := by rw [← mul_sum,sum_add_distrib,hs,he]
  rw [hSplit]
  exact mul_le_mul_of_nonneg_left (add_le_add hbulk hsmall) ha

end TensorEngine.VardimReal.BetaStar
