import TensorEngine.Proofs.BorelFeedback.VarDim.PositivePolynomial
import TensorEngine.Proofs.BorelFeedback.VarDim.SignCube

open Finset Filter
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.SignCube

open Programs

def scale (n : ℕ) := (√(n:ℝ))⁻¹

def block (n : ℕ) (x : Cube (Fin n)) := scale n * ∑ i, pm (x i)

def moment (k n : ℕ) := av (fun x => block n x ^ k)

private lemma block_toggle (n : ℕ) (i : Fin n) (x : Cube (Fin n)) :
    block n (toggle i x) = -2 * scale n * pm (x i) + block n x := by
  have he (j : Fin n) :
      pm (toggle i x j) = pm (x j) + if j = i then -2 * pm (x i) else 0 := by
    by_cases h : j = i
    · subst j
      rw [toggle_sign,ite_eq_left rfl]
      ring
    · simp [toggle,h]
  simp only [block,he,Finset.sum_add_distrib,Finset.sum_ite_eq',Finset.mem_univ,ite_true]
  ring

private lemma moment_one (n : ℕ) : moment 1 n = 0 := by
  have h (i : Fin n) : av (fun x : Cube (Fin n) => pm (x i)) = 0 := by
    have hh := av_toggle i (fun x => pm (x i))
    simp only [toggle_sign,av,Finset.sum_neg_distrib,mul_neg] at hh
    unfold av
    linarith
  simp only [moment,pow_one,block,av_scale,av_sum,h,Finset.sum_const_zero,mul_zero]

/-- Difference quotient of a power after toggling a sign. -/
private lemma toggle_binomial (x z r : ℝ) (hz : z*z = 1) (p : ℕ) :
    (r/2)*(z*x^p + -z*(-2*r*z+x)^p) =
      ∑ j ∈ Finset.range p, ((-2*r)^j * (p.choose (j+1):ℝ)) *
        (r^2*z^j*x^(p-1-j)) := by
  rw [add_pow,Finset.sum_range_succ']
  simp only [pow_zero,Nat.sub_zero,Nat.choose_zero_right,Nat.cast_one,one_mul,mul_one]
  rw [show ∀ y : ℝ, (r/2)*(z*x^p + -z*(y+x^p)) = (-(r/2)*z)*y from fun y => by ring,
    Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [show p-(j+1) = p-1-j by omega,mul_pow,pow_succ,pow_succ]
  linear_combination -(r / 2) * (-2*r)^(j+1) * z^j * x^(p-1-j) * (p.choose (j+1):ℝ) * hz

private lemma signs_power (z : Bool) (k : ℕ) : pm z ^ k = if Even k then 1 else pm z := by
  rcases Nat.even_or_odd k with h|h
  · rw [ite_eq_left h]
    cases z <;> simp [pm,h.neg_one_pow]
  · rw [ite_eq_right (Nat.not_even_iff_odd.mpr h)]
    cases z <;> simp [pm,h.neg_one_pow]

private lemma normalized_signs {n : ℕ} (hn : 0 < n) (x : Cube (Fin n)) (k : ℕ) :
    ∑ i, scale n ^ 2 * pm (x i) ^ k = if Even k then 1 else scale n * block n x := by
  by_cases hk : Even k
  · have hn' := Nat.cast_pos (α := ℝ) |>.2 hn
    simp [signs_power,hk,scale,Real.sq_sqrt hn'.le,hn'.ne']
  · simp only [signs_power,hk,ite_false,← Finset.mul_sum,block,sq,mul_assoc]

private def contribution (p j n : ℕ) :=
  (-2*scale n)^j * (p.choose (j+1):ℝ) *
    (if Even j then moment (p-1-j) n else scale n * moment (p-1-j+1) n)

/-- Pairing with a flipped sign gives the Gaussian moment recurrence plus lower-degree errors. -/
private lemma recursion (p : ℕ) {n : ℕ} (hn : 0 < n) :
    moment (p+1) n = ∑ j ∈ Finset.range p, contribution p j n := by
  let C (j) := (-2*scale n)^j * (p.choose (j+1):ℝ)
  let F (i : Fin n) (x : Cube (Fin n)) := pm (x i) * block n x ^ p
  let H (j : ℕ) (x : Cube (Fin n)) :=
    (if Even j then 1 else scale n * block n x) * block n x ^ (p-1-j)
  have he (x : Cube (Fin n)) :
      ∑ i, (scale n/2) * (F i x + F i (toggle i x)) =
        ∑ j ∈ Finset.range p, C j * H j x := by
    have h (i : Fin n) : (scale n/2) * (F i x + F i (toggle i x)) =
        ∑ j ∈ Finset.range p, C j * (scale n ^ 2 * pm (x i) ^ j * block n x ^ (p-1-j)) := by
      unfold F
      rw [toggle_sign,block_toggle]
      exact toggle_binomial _ _ _ (pm_square _) _
    simp_rw [h]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.mul_sum,← Finset.sum_mul,normalized_signs hn]
  have hE := congrArg av (funext he)
  have hpair (i : Fin n) :
      av (fun x => scale n/2 * (F i x + F i (toggle i x))) = scale n * av (F i) := by
    rw [av_scale,av_add,av_toggle i (F i)]
    ring
  have hterm (j) : av (fun x => C j * H j x) = contribution p j n := by
    rw [av_scale]
    by_cases hj : Even j
    · simp only [H,hj,ite_true,one_mul,contribution,C,moment]
    · simp only [H,hj,ite_false,contribution,C,moment,mul_assoc]
      rw [av_scale]
      simp only [pow_succ']
  rw [av_sum,av_sum] at hE
  simp_rw [hpair,hterm] at hE
  rw [← Finset.mul_sum,← av_sum,← av_scale] at hE
  refine Eq.trans ?_ hE
  unfold moment
  apply congrArg av
  funext x
  simp only [F,← Finset.sum_mul,← mul_assoc]
  rw [pow_succ']
  rfl

lemma moment_limit (k : ℕ) : Tendsto (moment k) atTop (𝓝 (normalMoment k)) := by
  have hs : Tendsto scale atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp (Real.tendsto_sqrt_atTop.comp tendsto_natCast_atTop_atTop)
  induction k using Nat.strong_induction_on with
  | h k ih =>
    match k with
    | 0 =>
      unfold moment
      simp only [moment,pow_zero,av_const,normalMoment_zero]
      exact tendsto_const_nhds
    | 1 =>
      simp only [show moment 1 = fun _ => 0 from funext moment_one,normalMoment_one]
      exact tendsto_const_nhds
    | p+2 =>
      let limit (j : ℕ) := if j = 0 then ((p:ℝ)+1) * normalMoment p else 0
      have ht (j) (hj : j ∈ Finset.range (p+1)) :
          Tendsto (contribution (p+1) j) atTop (𝓝 (limit j)) := by
        unfold contribution
        by_cases h : j = 0
        · subst j
          simpa [contribution,limit] using (ih p (by omega)).const_mul ((p:ℝ)+1)
        have h₀ := ((hs.const_mul (-2)).pow j).mul_const (((p+1).choose (j+1)):ℝ)
        by_cases he : Even j
        · have hb := ih (p+1-1-j) (by omega)
          simpa only [contribution,limit,h,he,ite_true,ite_false,mul_zero,zero_mul,zero_pow h]
            using h₀.mul hb
        · have hb := hs.mul (ih (p+1-1-j+1) (by omega))
          simpa only [contribution,limit,h,he,ite_true,ite_false,mul_zero,zero_mul,zero_pow h]
            using h₀.mul hb
      have hsum : ∑ j ∈ Finset.range (p+1), limit j = normalMoment (p+2) := by
        simp [limit,normalMoment_step]
      have h := tendsto_finsetSum (Finset.range (p+1)) ht
      rw [hsum] at h
      exact h.congr' ((eventually_gt_atTop 0).mono fun n hn => (recursion (p+1) hn).symm)

end TensorEngine.BorelFeedback.VarDim.SignCube
