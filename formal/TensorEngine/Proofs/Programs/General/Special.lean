/- General NETSOR⊤: the earlier stages as special cases.
   * No transposes (`tr ≡ false`): the general limit row map is the stage-2 limit `mv (limStage k) ξ`
     (`zG_false`), so stage 2's `NonDegenerate` implies `NonDegenerateG` and the limits coincide
     (`netsorGen_reduces_to_reuse`).
   * Class `FwdThenBwd`: wherever both master theorems apply, their limits coincide (`netsorGen_agrees_fwdThenBwd`,
     by uniqueness of limits in probability). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.General.RowCvp

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-! ### Uniqueness of limits in probability -/

lemma limit_unique {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    [∀ n, IsProbabilityMeasure (μ n)] {X : ∀ n, Ω n → ℝ} {a b : ℝ}
    (ha : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |X n ω - a|}) atTop (𝓝 0))
    (hb : ∀ ε > 0, Tendsto (fun n => μ n {ω | ε ≤ |X n ω - b|}) atTop (𝓝 0)) : a = b := by
  by_contra hne
  have hε : 0 < |a - b| / 2 := by
    have := abs_pos.2 (sub_ne_zero.2 hne)
    linarith
  have hsum := (ha _ hε).add (hb _ hε)
  rw [add_zero] at hsum
  have hle : ∀ n, (1 : ENNReal) ≤ μ n {ω | |a - b| / 2 ≤ |X n ω - a|} + μ n {ω | |a - b| / 2 ≤ |X n ω - b|} := by
    intro n
    calc (1 : ENNReal) = μ n Set.univ := measure_univ.symm
      _ ≤ μ n ({ω | |a - b| / 2 ≤ |X n ω - a|} ∪ {ω | |a - b| / 2 ≤ |X n ω - b|}) := by
          refine measure_mono fun ω _ => ?_
          by_contra hc
          simp only [Set.mem_union, Set.mem_setOf_eq, not_or, not_le] at hc
          have := abs_sub_le a (X n ω) b
          rw [abs_sub_comm a (X n ω)] at this
          linarith [hc.1, hc.2]
      _ ≤ _ := measure_union_le _ _
  have := ge_of_tendsto' hsum hle
  exact absurd this (by norm_num)

/-! ### No transposes -/

section NoTranspose

lemma cls_false_iff {s t : ℕ} : cls mat (fun _ => false) s = cls mat (fun _ => false) t ↔ mat s = mat t := by
  rw [cls_eq_iff]
  simp

lemma not_opp_false (s t : ℕ) : ¬ cls mat (fun _ => false) t = oppClass mat (fun _ => false) s := by
  rw [cls_eq_opp_iff]
  simp

/-- `cholRec` depends on the class map only through which instructions share a class. -/
lemma cholRec_classmap {N N' : ℕ} (c : ℕ → Fin N) (c' : ℕ → Fin N') (hc : ∀ s t, c s = c t ↔ c' s = c' t)
    (Γ : ℕ → ℕ → ℝ) : ∀ k s, cholRec c Γ k s = cholRec c' Γ k s := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ihk =>
  intro s
  induction s using Nat.strong_induction_on with
  | _ s ihs =>
  rcases lt_trichotomy s k with h | rfl | h
  · by_cases hm : c s = c k
    · rw [cholRec_lt_same c Γ h hm, cholRec_lt_same c' Γ h ((hc s k).1 hm), ihk s h s]
      congr 2
      refine sum_congr rfl fun t _ => ?_
      by_cases ht : c t = c k
      · rw [if_pos ht, if_pos ((hc t k).1 ht), ihk s h t, ihs t t.isLt]
      · rw [if_neg ht, if_neg (fun h' => ht ((hc t k).2 h'))]
    · rw [cholRec_lt_ne c Γ h hm, cholRec_lt_ne c' Γ h (fun h' => hm ((hc s k).2 h'))]
  · rw [cholRec_diag, cholRec_diag]
    congr 2
    refine sum_congr rfl fun t _ => ?_
    by_cases ht : c t = c s
    · rw [if_pos ht, if_pos ((hc t s).1 ht), ihs t t.isLt]
    · rw [if_neg ht, if_neg (fun h' => ht ((hc t s).2 h'))]
  · rw [cholRec_gt c Γ h, cholRec_gt c' Γ h]

lemma cholRec_false (Γ : ℕ → ℕ → ℝ) (k s : ℕ) :
    cholRec (cls mat (fun _ => false)) Γ k s = cholRec mat Γ k s :=
  cholRec_classmap _ _ (fun s t => cls_false_iff mat) Γ k s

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

/-- The stored rows of the limit parameters are the rows computed at their own stage. -/
lemma pg_thetaStarG (K : ℕ) : ∀ k, ∀ s < k, ∀ t (ht : t ≤ s) (q : Fin 4),
    pg (thetaStarG mat tr σ φ K k) q s t
      = newRowStar mat tr σ φ K s (thetaStarG mat tr σ φ K s) ⟨t, Nat.lt_succ_of_le ht⟩ q
  | 0, s, hs, _, _, _ => absurd hs (Nat.not_lt_zero s)
  | k + 1, s, hs, t, ht, q => by
      show pg (growP (thetaStarG mat tr σ φ K k) (newRowStar mat tr σ φ K k (thetaStarG mat tr σ φ K k))) q s t = _
      rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
      · rw [pg_growP_old _ _ q hs' (lt_of_le_of_lt ht hs')]
        exact pg_thetaStarG K k s hs' t ht q
      · exact pg_growP_new _ _ q _

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

/-- **Without transposes the general limit is the stage-2 limit**: under stage 2's `NonDegenerate … K`, the limit
    row map at every stage k ≤ K is the linear map `mv (limStage k)`. -/
theorem zG_false {K : ℕ} (hND : NonDegenerate mat σ φ K) :
    ∀ k, k ≤ K → ∀ ξ, zG mat (fun _ => false) σ φ k (thetaStarG mat (fun _ => false) σ φ K k) ξ
      = mv (limStage mat σ φ k) ξ := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro hk ξ
  cases k with
  | zero => exact funext fun c => c.elim0
  | succ k =>
      have hφc : ∀ m, Continuous (φ m) := fun m => by
        obtain ⟨L', p', h'⟩ := hφ m
        exact h'.continuous
      have hkK : k < K := Nat.lt_of_succ_le hk
      -- the limit Gram matrices agree up to stage k
      have hgram : ∀ u ≤ k, gramG mat (fun _ => false) σ φ u (thetaStarG mat (fun _ => false) σ φ K u)
          = limGram σ φ (limStage mat σ φ u) := by
        intro u hu
        funext a b
        unfold gramG limGram
        simp_rw [ih u (Nat.lt_succ_of_le hu) (hu.trans (Nat.le_of_succ_le hk))]
      -- stored pivots and inverse pivots
      have hpiv : ∀ s < k, mat s = mat k →
          pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 3 s s
            * pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 0 s s = 1 := by
        intro s hs hm
        rw [pg_thetaStarG mat _ σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl,
          pg_thetaStarG mat _ σ φ K (k + 1) s (hs.trans (Nat.lt_succ_self k)) s le_rfl]
        have hU : usedLater mat K s := usedLater_of mat hs hkK hm.symm
        show (if (s : ℕ) = s ∧ usedLater mat K s then
            (cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ s
              (thetaStarG mat (fun _ => false) σ φ K s)) s s)⁻¹ else 0)
          * cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ s
              (thetaStarG mat (fun _ => false) σ φ K s)) s s = 1
        rw [if_pos ⟨rfl, hU⟩, hgram s hs.le, cholRec_false]
        have hne : cholRec mat (limGram σ φ (limStage mat σ φ s)) s s ≠ 0 := by
          rw [cholRec_congr mat s (fun c d hc hd => (limGram_stage mat σ φ hφc hs.le hc hd).symm) s]
          exact hND k s hs hkK hm
        exact inv_mul_cancel₀ hne
      have hrow : ∀ t (ht : t ≤ k), pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 0 k t
          = cholRec mat (limGram σ φ (limStage mat σ φ k)) k t := by
        intro t ht
        rw [pg_thetaStarG mat _ σ φ K (k + 1) k (Nat.lt_succ_self k) t ht]
        show cholRec (cls mat (fun _ => false)) (gramG mat (fun _ => false) σ φ k
          (thetaStarG mat (fun _ => false) σ φ K k)) k t = _
        rw [hgram k le_rfl, cholRec_false]
      have hrest : restP (thetaStarG mat (fun _ => false) σ φ K (k + 1)) = thetaStarG mat (fun _ => false) σ φ K k :=
        restP_growP _ _
      funext c
      refine Fin.lastCases ?_ (fun c' => ?_) c
      · -- the new coordinate
        have haR : ∀ (m k' : ℕ) (θ : ParG m) (S : Fin k' → Fin 2 → ℝ) (e : ℕ → ℝ) (s : ℕ),
            aRow mat (fun _ => false) θ S e s = e s := by
          intro m k' θ S e s
          simp only [aRow, not_opp_false, ↓reduceIte, sum_const_zero, sub_zero]
        show stG mat (fun _ => false) σ φ (k + 1) (thetaStarG mat (fun _ => false) σ φ K (k + 1)) ξ (Fin.last k) 0
          = mv (limStage mat σ φ (k + 1)) ξ (Fin.last k)
        simp only [stG, Fin.snoc_last, Matrix.cons_val_zero]
        unfold newG
        simp only [not_opp_false, ↓reduceIte, sum_const_zero, add_zero, haR]
        simp only [mv, limStage, Fin.lastCases_last]
        rw [Fin.sum_univ_castSucc, eg_last, hrow k le_rfl]
        congr 1
        refine sum_congr rfl fun s _ => ?_
        simp only [Fin.coe_castSucc]
        by_cases hm : mat s = mat k
        · rw [if_pos ((cls_false_iff mat).2 hm), hrow s s.isLt.le]
          unfold gamRow
          simp only [haR, not_opp_false, ↓reduceIte, sum_const_zero, add_zero]
          rw [← mul_assoc (pg (thetaStarG mat (fun _ => false) σ φ K (k + 1)) 3 s s),
            hpiv s s.isLt hm, one_mul]
          rw [show eg ξ (s : ℕ) = ξ (Fin.castSucc s) from eg_of_lt ξ (Fin.castSucc s)]
        · rw [if_neg (fun h => hm ((cls_false_iff mat).1 h)), cholRec_lt_ne mat _ s.isLt hm, zero_mul]
      · show stG mat (fun _ => false) σ φ (k + 1) (thetaStarG mat (fun _ => false) σ φ K (k + 1)) ξ
            (Fin.castSucc c') 0 = _
        simp only [stG, Fin.snoc_castSucc]
        rw [mv_limStage_castSucc mat σ φ k ξ c', hrest]
        exact congrFun (ih k (Nat.lt_succ_self k) (Nat.le_of_succ_le hk) (Fin.init ξ)) c'

lemma gramG_false {K : ℕ} (hND : NonDegenerate mat σ φ K) {u : ℕ} (hu : u ≤ K) :
    gramG mat (fun _ => false) σ φ u (thetaStarG mat (fun _ => false) σ φ K u) = limGram σ φ (limStage mat σ φ u) := by
  funext a b
  unfold gramG limGram
  simp_rw [zG_false mat σ φ hφ hND u hu]

/-- **Stage 2 is a special case of the general theorem.** Without transposes: stage 2's nondegeneracy implies
    `NonDegenerateG`, the executed programs coincide, and the general limit is the stage-2 limit (for every test
    function), so `netsorGen_master` restricted to `tr ≡ false` is `netsor_master_reuse`. -/
theorem netsorGen_reduces_to_reuse {K : ℕ} (hND : NonDegenerate mat σ φ K) :
    NonDegenerateG mat (fun _ => false) σ φ K ∧
    (∀ n, gvarsT mat (fun _ => false) σ φ n K = gvarsR mat σ φ n K) ∧
    ∀ ψ : (Fin K → ℝ) → ℝ, ∫ ξ, ψ (zG mat (fun _ => false) σ φ K (thetaStarG mat (fun _ => false) σ φ K K) ξ)
        ∂(stdPi K) = ∫ ξ, ψ (mv (limStage mat σ φ K) ξ) ∂(stdPi K) := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  refine ⟨fun u j huj hjK hm => ?_, fun n => gvarsT_false mat σ φ n K, fun ψ => ?_⟩
  · rw [gramG_false mat σ φ hφ hND (huj.trans hjK).le, cholRec_false,
      cholRec_congr mat u (fun c d hc hd => (limGram_stage mat σ φ hφc huj.le hc hd).symm) u]
    exact hND j u huj hjK hm
  · simp_rw [zG_false mat σ φ hφ hND K le_rfl]

end NoTranspose

/-! ### One forward and one backward use per matrix -/

/-- **Stage 3 agrees with the general theorem.** For a program of class `FwdThenBwd` where both nondegeneracy
    hypotheses hold, the general limit equals the stage-3 limit for every pseudo-Lipschitz test function
    (both are limits in probability of the same averages). -/
theorem netsorGen_agrees_fwdThenBwd (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {K : ℕ}
    (hFB : FwdThenBwd mat tr K) (hNDT : NonDegenerateT mat tr σ φ K) (hNDG : NonDegenerateG mat tr σ φ K)
    (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ) (hψ : PseudoLipschitz ψ L p) :
    ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)
      = ∫ ξ, ψ (phiT mat σ φ K (thetaStar mat tr σ φ K) ξ) ∂(stdPi K) :=
  limit_unique (μ := fun n => matsLaw M n) (X := fun n Ws => (∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n)
    (netsorGen_master mat tr σ φ hφ K hNDG ψ L p hψ)
    (fun ε hε => netsorT_master mat tr σ φ hφ K hFB hNDT ψ L p hψ ε hε)

end TensorEngine.Programs
