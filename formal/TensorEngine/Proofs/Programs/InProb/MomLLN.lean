/- The law of large numbers for functions of (empirical moments, G-var row) of a NETSOR⊤+ program
   (`lln_mom`): for h jointly pseudo-Lipschitz, (1/n) Σ_i h(m̂, g_i) → E h(m*, Z) in probability, m̂ the empirical
   moments (`momF`), m* the stored limit moments, Z the limit row map. From the master theorem
   (`netsorGenM_master_deg`, `netsorGenM_moments_lt_deg`) under `RankStableG`: the moments enter through a Lipschitz
   perturbation |h(m̂, g) − h(m*, g)| ≤ ‖m̂ − m*‖ · (polynomial in ‖g‖), whose average is bounded in probability. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.InProb.Prob
import TensorEngine.Proofs.Programs.General.X.MRowCvp
import TensorEngine.Proofs.Programs.Degenerate.Cvp

open MeasureTheory ProbabilityTheory Filter Finset Topology

noncomputable section

namespace TensorEngine.Programs.InProb

open Stab GenX Limits

/-! ### Norms of appended vectors -/

lemma norm_append_le {p q : ℕ} (a : Fin p → ℝ) (u : Fin q → ℝ) : ‖Fin.append a u‖ ≤ ‖a‖ + ‖u‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i
  · rw [Fin.append_left]
    exact (norm_le_pi_norm a j).trans (le_add_of_nonneg_right (norm_nonneg u))
  · rw [Fin.append_right]
    exact (norm_le_pi_norm u j).trans (le_add_of_nonneg_left (norm_nonneg a))

lemma append_sub {p q : ℕ} (a a' : Fin p → ℝ) (u u' : Fin q → ℝ) :
    Fin.append a u - Fin.append a' u' = Fin.append (a - a') (u - u') := by
  funext i
  refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp

lemma norm_le_sum_abs {K : ℕ} (v : Fin K → ℝ) : ‖v‖ ≤ ∑ b, |v b| :=
  (pi_norm_le_iff_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)).2 fun b => by
    rw [Real.norm_eq_abs]
    exact single_le_sum (f := fun b => |v b|) (fun _ _ => abs_nonneg _) (mem_univ b)

variable {M : ℕ}

/-! ### The LLN with empirical moments -/

section LLN

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (hφ : JointPL φ) (hψ : JointPL ψ)

include hφ hψ in
/-- **LLN for jointly pseudo-Lipschitz functions of (empirical moments, row).** -/
theorem lln_mom (K : ℕ) (hRS : GenX.RankStableG mat tr σ φ ψ K) (h : (Fin (K + K) → ℝ) → ℝ) {L : ℝ} {p : ℕ}
    (hh : PseudoLipschitz h L p) :
    ToConst (M := M) (fun n Ws => (∑ i, h (Fin.append (fun b : Fin K => GenX.momF ψ (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws) b)
        (GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws i))) / n)
      (∫ ξ, h (Fin.append (fun b : Fin K => GenX.pg (GenX.thetaStarG mat tr σ φ ψ K K) 4 b b)
        (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ)) ∂(stdPi K)) := by
  set ms : Fin K → ℝ := fun b => GenX.pg (GenX.thetaStarG mat tr σ φ ψ K K) 4 b b with hms
  set G := fun n (Ws : Idx M n → ℝ) => GenX.gvarsT mat tr (GenX.xM σ φ ψ) n K Ws
  set mo := fun n (Ws : Idx M n → ℝ) => fun b : Fin K => GenX.momF ψ (G n Ws) b
  -- (1) the average at the limit moments converges
  have hf : PseudoLipschitz (fun u : Fin K → ℝ => h (Fin.append ms u)) (|L| * (1 + 2 * ‖ms‖) ^ p) p := by
    intro u u'
    have h1 := hh.abs_const (Fin.append ms u) (Fin.append ms u')
    have hd : ‖Fin.append ms u - Fin.append ms u'‖ ≤ ‖u - u'‖ := by
      rw [append_sub, sub_self]
      exact (norm_append_le _ _).trans (by simp)
    have hs : 1 + ‖Fin.append ms u‖ + ‖Fin.append ms u'‖ ≤ (1 + 2 * ‖ms‖) * (1 + ‖u‖ + ‖u'‖) := by
      have := norm_append_le ms u
      have := norm_append_le ms u'
      have := norm_nonneg ms
      have := norm_nonneg u
      have := norm_nonneg u'
      nlinarith
    calc _ ≤ _ := h1
      _ ≤ |L| * ((1 + 2 * ‖ms‖) * (1 + ‖u‖ + ‖u'‖)) ^ p * ‖u - u'‖ := by
          gcongr
      _ = _ := by rw [mul_pow]; ring
  have h1 : ToConst (M := M) (fun n Ws => (∑ i, h (Fin.append ms (G n Ws i))) / n)
      (∫ ξ, h (Fin.append ms (GenX.zG mat tr σ φ K (GenX.thetaStarG mat tr σ φ ψ K K) ξ)) ∂(stdPi K)) :=
    fun ε hε => netsorGenM_master_deg mat tr σ hφ hψ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) _ _ _ hf ε hε
  refine ToConst.of_toZero h1 ?_
  -- (2) the moments converge
  have hmo : ToZero (M := M) fun n Ws => ‖mo n Ws - ms‖ := by
    refine toZero_of_le (fun n Ws => ?_) (toZero_sum (Finset.univ : Finset (Fin K))
      (Y := fun b n Ws => |mo n Ws b - ms b|) fun b _ => fun ε hε => ?_)
    · rw [abs_of_nonneg (norm_nonneg _)]
      refine (norm_le_sum_abs _).trans (le_of_eq ?_)
      rw [abs_of_nonneg (sum_nonneg fun _ _ => abs_nonneg _)]
      rfl
    · refine tendsto_measure_zero_of_subset' (fun n Ws (hw : ε ≤ |(|mo n Ws b - ms b|)|) => ?_)
        (netsorGenM_moments_lt_deg mat tr σ hφ hψ K (pivotsOK_of_rankStable mat tr σ hRS K) b.isLt ε hε)
      show ε ≤ |GenX.momF ψ (G n Ws) b - GenX.pg (GenX.thetaStarG mat tr σ φ ψ K K) 4 b b|
      rwa [abs_abs] at hw
  -- (3) the weight average is bounded in probability
  have hw1 : PseudoLipschitz (fun u : Fin K → ℝ => (1 + ‖u‖) ^ (p + 1)) (p + 1) p :=
    pseudoLipschitz_one_add_norm_pow p
  have hW : BddInProb (M := M) fun n Ws => (∑ i, (1 + ‖G n Ws i‖) ^ (p + 1)) / n :=
    bddInProb_of_tendsto _ fun ε hε => netsorGenM_master_deg mat tr σ hφ hψ le_rfl (pivotsOK_of_rankStable mat tr σ hRS K) _ _ _ hw1 ε hε
  have hA : BddInProb (M := M) fun n Ws => (1 + ‖mo n Ws‖ + ‖ms‖) ^ p := by
    refine bddInProb_pow ?_ (fun n Ws => by positivity) p
    refine bddInProb_of_le (fun n Ws => ?_) (bddInProb_add (bddInProb_const (1 + 2 * ‖ms‖))
      (bddInProb_of_tendsto 0 fun ε hε => toZero_of_le (fun n Ws => by rw [sub_zero]) hmo ε hε))
    have := norm_sub_norm_le (mo n Ws) ms
    show 1 + ‖mo n Ws‖ + ‖ms‖ ≤ 1 + 2 * ‖ms‖ + ‖mo n Ws - ms‖
    linarith
  have hZ := bddInProb_const_mul (bddInProb_mul hA hW (fun n Ws => by positivity)
    (fun n Ws => div_nonneg (sum_nonneg fun _ _ => by positivity) (Nat.cast_nonneg _))) (by positivity : (0 : ℝ) ≤ |L| * 2 ^ p)
  refine toZero_of_le_mul hmo hZ fun n Ws => ?_
  -- the deterministic bound
  rw [abs_of_nonneg (norm_nonneg _), ← sub_div, ← sum_sub_distrib, abs_div, Nat.abs_cast]
  rcases Nat.eq_zero_or_pos n with hn | hn
  · subst hn; simp
  have hnpos : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [div_le_iff₀ hnpos]
  refine (abs_sum_le_sum_abs _ _).trans ?_
  have hterm : ∀ i, |h (Fin.append (mo n Ws) (G n Ws i)) - h (Fin.append ms (G n Ws i))|
      ≤ ‖mo n Ws - ms‖ * (|L| * 2 ^ p * ((1 + ‖mo n Ws‖ + ‖ms‖) ^ p * (1 + ‖G n Ws i‖) ^ (p + 1))) := by
    intro i
    have h2 := hh.abs_const (Fin.append (mo n Ws) (G n Ws i)) (Fin.append ms (G n Ws i))
    have hd : ‖Fin.append (mo n Ws) (G n Ws i) - Fin.append ms (G n Ws i)‖ ≤ ‖mo n Ws - ms‖ := by
      rw [append_sub, sub_self]
      exact (norm_append_le _ _).trans (by simp)
    set g := ‖G n Ws i‖
    set a := ‖mo n Ws‖
    set b := ‖ms‖
    have hg := norm_nonneg (G n Ws i)
    have ha := norm_nonneg (mo n Ws)
    have hb := norm_nonneg ms
    have hs : 1 + ‖Fin.append (mo n Ws) (G n Ws i)‖ + ‖Fin.append ms (G n Ws i)‖ ≤ (1 + a + b) * (2 * (1 + g)) := by
      have := norm_append_le (mo n Ws) (G n Ws i)
      have := norm_append_le ms (G n Ws i)
      nlinarith
    have hpow : (1 + ‖Fin.append (mo n Ws) (G n Ws i)‖ + ‖Fin.append ms (G n Ws i)‖) ^ p
        ≤ 2 ^ p * ((1 + a + b) ^ p * (1 + g) ^ (p + 1)) := by
      refine (pow_le_pow_left₀ (by positivity) hs p).trans ?_
      rw [mul_pow, mul_pow]
      have : (1 + g) ^ p ≤ (1 + g) ^ (p + 1) := pow_le_pow_right₀ (by linarith) (Nat.le_succ p)
      have h0 : 0 ≤ (1 + a + b) ^ p := by positivity
      have h2p : (0 : ℝ) ≤ 2 ^ p := by positivity
      nlinarith [mul_le_mul_of_nonneg_left this (mul_nonneg h0 h2p)]
    calc _ ≤ |L| * (1 + ‖Fin.append (mo n Ws) (G n Ws i)‖ + ‖Fin.append ms (G n Ws i)‖) ^ p
          * ‖Fin.append (mo n Ws) (G n Ws i) - Fin.append ms (G n Ws i)‖ := h2
      _ ≤ |L| * (2 ^ p * ((1 + a + b) ^ p * (1 + g) ^ (p + 1))) * ‖mo n Ws - ms‖ := by
          gcongr
      _ = _ := by ring
  refine (sum_le_sum fun i _ => hterm i).trans (le_of_eq ?_)
  rw [← mul_sum, ← mul_sum, ← mul_sum]
  field_simp

end LLN

end TensorEngine.Programs.InProb
