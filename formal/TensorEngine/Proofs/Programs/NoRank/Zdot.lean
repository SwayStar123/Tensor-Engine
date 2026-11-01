/- Bounded moments of a NETSOR⊤+ program reduced to its Ż terms.

   By the exact split g^k = Σ_{s ≤ k} L_ks a_s + Σ_{t < k, cls t = opp k} ⟨a_t, x̃^k⟩_n q_t (`GenX.newCoord_eq_zdot`),
   the pivot-free part has bounded moments once ⟨x̃^k, x̃^k⟩_n does (L_ks² ≤ ⟨x̃^k, x̃^k⟩_n; the executed answers have
   the resampled answers' law, `StableDeg.tight_ansR_iff`). So bounded input mean squares and `ZdotMom` (every moment
   of every Ż term ⟨a_t, x̃^k⟩_n q_t of the executed program bounded in probability) give `MomBdd`
   (`momBdd_of_zdotMom`). `ZdotMom` follows from `StableDeg.gvar_mom_bdd`'s direction hypothesis (`zdotMom_of_dir`)
   and holds when no matrix is used in both orientations (`zdotMom_of_oneOrientation`); unlike the direction bound
   it does not fail on normalised vanishing residuals (spiky q_t with a vanishing coefficient). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.NoRank.Forward
import TensorEngine.Proofs.Programs.NoRank.ZdotSplit

open MeasureTheory ProbabilityTheory Filter Topology Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open StableDeg (mom)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap)

/-- The Ż term ⟨a_t, x̃^k⟩_n q_t of the stage-K executed program (answers `ansR`, inputs, directions). -/
def zdot (n K : ℕ) (Ws : Idx M n → ℝ) (k t : ℕ) : Fin n → ℝ :=
  ip (GenX.colOf (GenX.ansR mat tr X K Ws) t) (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k) •
    gsDir (cls mat tr) (GenX.xin X (GenX.gvarsT mat tr X n K Ws)) t

/-- Every moment of every Ż term of the stage-K executed program is bounded in probability. -/
def ZdotMom (K : ℕ) : Prop :=
  ∀ k < K, ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ r : ℕ,
    Stab.BddInProb fun n Ws => mom (2 * r) (zdot mat tr X n K Ws k t)

/-- The 2r-th moment of g^k is at most the pivot-free part (through ⟨x̃^k, x̃^k⟩_n and the answers) plus the Ż
    terms. -/
lemma mom_gvar_le_zdot {n K k : ℕ} (hk : k < K) (Ws : Idx M n → ℝ) {r : ℕ} (hr : 1 ≤ r) :
    mom (2 * r) (fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩) ≤ ((k : ℝ) + 1) ^ (2 * r) *
      (((k : ℝ) + 1) ^ (2 * r) * (ip (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k)
        (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k) ^ r *
          ∑ s ∈ range (k + 1), mom (2 * r) (GenX.colOf (GenX.ansR mat tr X K Ws) s)) +
        ∑ t ∈ range k, if cls mat tr t = oppClass mat tr k then mom (2 * r) (zdot mat tr X n K Ws k t) else 0) := by
  have hk1 : k + 1 ≤ K := hk
  set G := GenX.gvarsT mat tr X n k Ws
  set a := GenX.colOf (GenX.ansR mat tr X (k + 1) Ws)
  have hcol : (fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩) = GenX.newCoord mat tr X G a := by
    rw [← GenX.gvarsT_last_eq_newCoord]
    funext i
    exact congrFun (congrFun (GenX.gvarsT_restrictD mat tr X hk1 Ws) i) (Fin.last k)
  have hxk : GenX.xin X (GenX.gvarsT mat tr X n K Ws) k = GenX.xin X G k :=
    GenX.xin_gvarsT_stage mat tr X le_rfl hk.le Ws
  have hdir : ∀ t ≤ k, gsDir (cls mat tr) (GenX.xin X (GenX.gvarsT mat tr X n K Ws)) t
      = gsDir (cls mat tr) (GenX.xin X G) t := fun t ht =>
    (gs_congr (cls mat tr) (x := GenX.xin X (GenX.gvarsT mat tr X n K Ws)) (x' := GenX.xin X G) t
      fun b (hb : b ≤ t) => GenX.xin_gvarsT_stage mat tr X (hb.trans ht) hk.le Ws).1
  have ha : ∀ s ≤ k, GenX.colOf (GenX.ansR mat tr X K Ws) s = a s := fun s hs =>
    GenX.colOf_ansR_stage mat tr X Ws (Nat.lt_succ_of_le hs) hk1
  set P := ip (GenX.xin X G k) (GenX.xin X G k)
  -- the pivot-free part
  have hfree : mom (2 * r) (∑ s : Fin (k + 1), cholRec (cls mat tr) (GenX.empGram X G) k s • a s)
      ≤ ((k : ℝ) + 1) ^ (2 * r) * (P ^ r * ∑ s ∈ range (k + 1), mom (2 * r) (a s)) := by
    refine (StableDeg.mom_sum_le _ _ hr).trans ?_
    rw [card_univ, Fintype.card_fin, Nat.cast_add, Nat.cast_one,
      Fin.sum_univ_eq_sum_range (fun s => mom (2 * r) (cholRec (cls mat tr) (GenX.empGram X G) k s • a s)),
      Finset.mul_sum _ _ (P ^ r)]
    refine mul_le_mul_of_nonneg_left (sum_le_sum fun s hs => ?_) (by positivity)
    rw [StableDeg.mom_smul, pow_mul, sq_abs]
    exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (sq_nonneg _)
      (StableDeg.cholRec_sq_le (cls mat tr) (GenX.xin X G) (Nat.lt_succ_iff.1 (mem_range.1 hs))) r)
      (StableDeg.mom_nonneg _ _)
  -- the Ż terms
  have hz : ∀ t ∈ range k, mom (2 * r) (if cls mat tr t = oppClass mat tr k then
      ip (a t) (GenX.xin X G k) • gsDir (cls mat tr) (GenX.xin X G) t else 0)
        = if cls mat tr t = oppClass mat tr k then mom (2 * r) (zdot mat tr X n K Ws k t) else 0 := by
    intro t ht
    have htk := mem_range.1 ht
    split_ifs
    · rw [zdot, ha t htk.le, hxk, hdir t htk.le]
    · exact StableDeg.mom_zero_of_ne (by omega)
  rw [hcol, GenX.newCoord_eq_zdot mat tr X G a fun t ht hc s hs hcs => GenX.dot_ansR_qd mat tr X Ws hc ht hs hcs]
  refine (StableDeg.mom_add_sum_le _ _ _ hr).trans ?_
  have hsa : ∑ s ∈ range (k + 1), mom (2 * r) (GenX.colOf (GenX.ansR mat tr X K Ws) s)
      = ∑ s ∈ range (k + 1), mom (2 * r) (a s) :=
    sum_congr rfl fun s hs => by rw [ha s (Nat.lt_succ_iff.1 (mem_range.1 hs))]
  rw [card_range, sum_congr rfl hz, hxk, hsa]
  exact mul_le_mul_of_nonneg_left (add_le_add hfree le_rfl) (by positivity)

/-- The input mean square of use k, read from the stage-K program. -/
lemma tight_ip_xin {K k : ℕ} (hk : k < K)
    (hin : Stab.BddInProb fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k)) :
    Stab.BddInProb fun n Ws => ip (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k)
      (GenX.xin X (GenX.gvarsT mat tr X n K Ws) k) := by
  refine hin.mono (Eventually.of_forall fun n Ws => le_of_eq ?_)
  rw [GenX.xin_gvarsT_stage mat tr X le_rfl hk.le Ws]
  simp [ip, Stab.ms, sq]

section Prob

variable {X} (hX : GenX.Meas X)
include hX

/-- Every moment of an executed answer is bounded in probability (exact resampling, `StableDeg.tight_mom_ans`). -/
lemma tight_mom_ansR {m s : ℕ} (hs : s < m) (r : ℕ) :
    Stab.BddInProb fun _ Ws => mom (2 * r) (GenX.colOf (GenX.ansR mat tr X m Ws) s) := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => StableDeg.mom_zero_exp_le _)
  exact (StableDeg.tight_ansR_iff mat tr hX (f := fun n A => mom (2 * r) (GenX.colOf A s))
    fun _ => StableDeg.measurable_mom _ (GenX.measurable_colOf_of measurable_id s)).2
    (StableDeg.tight_mom_ans mat tr hX hs hr)

/-- **Bounded moments from the Ż terms.** Any measurable input map: bounded input mean squares and `ZdotMom` give
    bounded moments of every order of the stage-K executed G-vars. No pivot or rank hypothesis. -/
theorem momBdd_of_zdotMom (K : ℕ)
    (hin : ∀ k < K, Stab.BddInProb fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k))
    (hZ : ZdotMom mat tr X K) : MomBdd fun n Ws => GenX.gvarsT mat tr X n K Ws := by
  refine momBdd_of_cols mat tr le_rfl X fun c _ r => ?_
  obtain ⟨k, hk⟩ := c
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => StableDeg.mom_zero_exp_le _)
  have hzt : ∀ t ∈ range k, Stab.BddInProb fun n Ws =>
      if cls mat tr t = oppClass mat tr k then mom (2 * r) (zdot mat tr X n K Ws k t) else 0 := by
    intro t ht
    by_cases hc : cls mat tr t = oppClass mat tr k
    · simp only [hc, ite_true]
      exact hZ k hk t (mem_range.1 ht) hc r
    · simp only [hc, ite_false]
      exact tight_const 0
  refine Tight.mono (Eventually.of_forall fun n Ws => mom_gvar_le_zdot mat tr X hk Ws hr) ?_
  refine (tight_const _).mul (((tight_const _).mul (((tight_ip_xin mat tr X hk (hin k hk)).pow
    (fun n Ws => ip_self_nonneg _) r).mul (Tight.sum _ fun s hs => tight_mom_ansR mat tr hX
      ((mem_range.1 hs).trans_le hk) r) fun n Ws => sum_nonneg fun s _ => StableDeg.mom_nonneg _ _) ?_).add
        (Tight.sum _ hzt)) ?_
  · exact fun n Ws => mul_nonneg (pow_nonneg (ip_self_nonneg _) r) (sum_nonneg fun s _ => StableDeg.mom_nonneg _ _)
  · intro n Ws
    refine add_nonneg (mul_nonneg (by positivity) (mul_nonneg (pow_nonneg (ip_self_nonneg _) r)
      (sum_nonneg fun s _ => StableDeg.mom_nonneg _ _))) (sum_nonneg fun t _ => ?_)
    split_ifs
    · exact StableDeg.mom_nonneg _ _
    · exact le_rfl

/-- `ZdotMom` is weaker than `StableDeg.gvar_mom_bdd`'s hypotheses: bounded input mean squares and bounded moments
    of the opposite-class directions give it (|⟨a_t, x̃^k⟩_n|² ≤ ⟨a_t, a_t⟩_n ⟨x̃^k, x̃^k⟩_n). -/
theorem zdotMom_of_dir (K : ℕ)
    (hin : ∀ k < K, Stab.BddInProb fun n Ws => Stab.ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k))
    (hdir : ∀ k < K, ∀ t < k, cls mat tr t = oppClass mat tr k → ∀ r : ℕ, Stab.BddInProb fun n Ws =>
      mom (2 * r) (gsDir (cls mat tr) (GenX.xin X (GenX.gvarsT mat tr X n K Ws)) t)) :
    ZdotMom mat tr X K := by
  intro k hk t ht hc r
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · exact (tight_const 1).mono (Eventually.of_forall fun n Ws => StableDeg.mom_zero_exp_le _)
  refine Tight.mono (Eventually.of_forall fun n Ws => ?_)
    (((tight_mom_ansR mat tr hX (ht.trans hk) r).mul ((tight_ip_xin mat tr X hk (hin k hk)).pow
      (fun n Ws => ip_self_nonneg _) r) fun n Ws => pow_nonneg (ip_self_nonneg _) r).mul (hdir k hk t ht hc r)
      fun n Ws => StableDeg.mom_nonneg _ _)
  set a := GenX.colOf (GenX.ansR mat tr X K Ws) t
  set x := GenX.xin X (GenX.gvarsT mat tr X n K Ws) k
  rw [zdot, StableDeg.mom_smul, pow_mul, sq_abs]
  refine mul_le_mul_of_nonneg_right ?_ (StableDeg.mom_nonneg _ _)
  calc (ip a x ^ 2) ^ r ≤ (ip a a * ip x x) ^ r :=
        pow_le_pow_left₀ (sq_nonneg _) (StableDeg.ip_sq_le a x) r
    _ = ip a a ^ r * ip x x ^ r := mul_pow _ _ _
    _ ≤ mom (2 * r) a * ip x x ^ r :=
        mul_le_mul_of_nonneg_right (StableDeg.ip_pow_le_mom a hr) (pow_nonneg (ip_self_nonneg _) r)

end Prob

/-- No matrix used in both orientations before K: there are no Ż terms. -/
lemma zdotMom_of_oneOrientation {K : ℕ} (hone : ∀ u j, u < j → j < K → mat u = mat j → tr u = tr j) :
    ZdotMom mat tr X K := fun k hk t ht hc => by
  obtain ⟨hm, hne⟩ := (GenX.cls_eq_opp_iff mat tr).1 hc
  exact absurd (hone t k ht hk hm) hne

end TensorEngine.Programs.NoRank
