/- Degenerate NETSOR⊤+ programs, part 1: the empirical pivot of the row map with the empirical parameters has the law
   of the executed program's (`rowPivot_measure`, from the exact resampling), and the pivot hypothesis of the
   stage-wise convergence theorem (`PivotsOK`: every pivot a later use divides by is nonzero in the limit or zero at
   finite width with probability → 1). The convergence theorems (`thetaHatGM_cvp_deg`, `netsorGenM_master_deg`,
   `netsorGenM_moments_deg`) are the instances I = `ProbRate` of `Rate/Master.lean`. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Defs
import TensorEngine.Proofs.Programs.General.X.MRowAlg
import TensorEngine.Proofs.Programs.Resampling.Arrays

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### The empirical pivot: stages and law -/

/-- The first c columns of the stage-k executed array are the stage-c executed array. -/
lemma gvarsT_restrictD (X : InMap) {n c k : ℕ} (h : c ≤ k) (Ws : Idx M n → ℝ) :
    (fun i (b : Fin c) => gvarsT mat tr X n k Ws i (Fin.castLE h b)) = gvarsT mat tr X n c Ws := by
  induction k, h using Nat.le_induction with
  | base => rfl
  | succ k hk ih =>
      funext i b
      have hb : (Fin.castLE (Nat.le_succ_of_le hk) b : Fin (k + 1)) = Fin.castSucc (Fin.castLE hk b) := rfl
      rw [hb]
      show Fin.snoc (α := fun _ => ℝ) (gvarsT mat tr X n k Ws i) _ (Fin.castSucc (Fin.castLE hk b)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih i) b

lemma xin_gvarsT_stage (X : InMap) {n a c k : ℕ} (ha : a ≤ c) (h : c ≤ k) (Ws : Idx M n → ℝ) :
    xin X (gvarsT mat tr X n k Ws) a = xin X (gvarsT mat tr X n c Ws) a := by
  unfold xin
  rw [dif_pos (ha.trans h), dif_pos ha, ← gvarsT_restrictD mat tr X h Ws]
  rfl

/-- The pivot of u read from the stage-k Gram matrix (u ≤ k) is the empirical pivot of u. -/
lemma empPivot_stage {n u k : ℕ} (h : u ≤ k) (Ws : Idx M n → ℝ) :
    cholRec (cls mat tr) (empGram (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws)) u u
      = empPivot mat tr σ φ ψ n u Ws := by
  unfold empPivot
  refine cholRec_congr (cls mat tr) u (fun c d hc hd => ?_) u
  unfold empGram
  rw [xin_gvarsT_stage mat tr _ hc h, xin_gvarsT_stage mat tr _ hd h]

/-- The hypothesis of the stage-wise theorem: every pivot before k0 that a later use (before K) of the same matrix
    divides by is nonzero in the limit, or zero at finite width with probability → 1. -/
def PivotsOK (K k0 : ℕ) : Prop :=
  ∀ u j, u < j → j < K → u < k0 → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 ∨
      Tendsto (fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}) atTop (𝓝 0)

variable {φ ψ}

/-- The empirical pivot of u in the row map with the empirical parameters (stage k ≥ u) has the law of the
    executed program's empirical pivot. -/
lemma rowPivot_measure (hφ : JointPL φ) (hψ : JointPL ψ) {K k u n : ℕ} (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n k {E | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0} := by
  have hX := meas_xM σ hφ hψ
  set S : Set (Fin n → Fin k → ℝ) := {G | cholRec (cls mat tr) (empGram (xM σ φ ψ) G) u u ≠ 0} with hS
  have hSm : MeasurableSet S := by
    refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
    refine measurable_cholRec (cls mat tr) (Γ := fun G : Fin n → Fin k → ℝ => empGram (xM σ φ ψ) G)
      (fun a b => ?_) u u
    show Measurable fun G : Fin n → Fin k → ℝ => ip (xin (xM σ φ ψ) G a) (xin (xM σ φ ψ) G b)
    unfold ip
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
      ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
  have hset : {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
      (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0}
      = resGen mat tr (xM σ φ ψ) k ⁻¹' S := by
    ext E
    have hinv := rowInv_all mat tr σ φ ψ (n := n) (K := K) k hk E
    simp only [Set.mem_setOf_eq, Set.mem_preimage, hS]
    rw [empGramM_eq σ φ ψ _ _ hinv.2.2.2.2.2.2, hinv.1]
  rw [hset, ← Measure.map_apply (measurable_resGen mat tr _ hX k) hSm, ← resampleGen_law mat tr _ hX k,
    Measure.map_apply (measurable_gvarsTM mat tr σ hX k) hSm]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, hS, Set.mem_setOf_eq]
  rw [empPivot_stage mat tr σ φ ψ hu Ws]

/-- The same event read through the first k columns of a stage-(k + 1) array. -/
lemma rowPivot_measure_init (hφ : JointPL φ) (hψ : JointPL ψ) {K k u n : ℕ} (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0} := by
  have hX := meas_xM σ hφ hψ
  set S : Set (Fin n → Fin k → ℝ) := {G | cholRec (cls mat tr) (empGram (xM σ φ ψ) G) u u ≠ 0} with hS
  have hset : {E : Fin n → Fin (k + 1) → ℝ | cholRec (cls mat tr) (empGramM σ φ
      (thetaHatG mat tr σ φ ψ K k (initCol E))
      (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}
      = initCol ⁻¹' {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0} := rfl
  have hmeas : MeasurableSet {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ
      (thetaHatG mat tr σ φ ψ K k E) (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0} := by
    have hSm : MeasurableSet S := by
      refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
      refine measurable_cholRec (cls mat tr) (Γ := fun G : Fin n → Fin k → ℝ => empGram (xM σ φ ψ) G)
        (fun a b => ?_) u u
      show Measurable fun G : Fin n → Fin k → ℝ => ip (xin (xM σ φ ψ) G a) (xin (xM σ φ ψ) G b)
      unfold ip
      refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
      exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
        ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
    have hset' : {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0}
        = resGen mat tr (xM σ φ ψ) k ⁻¹' S := by
      ext E
      have hinv := rowInv_all mat tr σ φ ψ (n := n) (K := K) k hk E
      simp only [Set.mem_setOf_eq, Set.mem_preimage, hS]
      rw [empGramM_eq σ φ ψ _ _ hinv.2.2.2.2.2.2, hinv.1]
    rw [hset']
    exact (measurable_resGen mat tr _ hX k) hSm
  rw [hset, ← Measure.map_apply (measurable_initCol n k) hmeas, weightLaw_map_initCol]
  exact rowPivot_measure mat tr σ hφ hψ hk hu

/-! ### Pivot hypotheses -/

lemma pivotsOK_of_rankStable {K : ℕ} (h : RankStableG mat tr σ φ ψ K) (k0 : ℕ) : PivotsOK mat tr σ φ ψ K k0 := by
  intro u j huj hjK _ hm
  by_cases h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0
  · exact Or.inr (h u j huj hjK hm h0)
  · exact Or.inl h0

lemma rankStable_of_nonDegenerate {K : ℕ} (h : NonDegenerateG mat tr σ φ ψ K) : RankStableG mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => absurd h0 (h u j huj hjK hm)

end TensorEngine.Programs.GenX
