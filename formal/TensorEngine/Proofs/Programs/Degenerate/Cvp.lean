/- Degenerate NETSOR⊤+ programs, part 1: the empirical parameters converge to the limit parameters when every
   pivot the proof divides by is nonzero in the limit OR zero at finite width with probability → 1
   (`thetaHatGM_cvp_deg`, a copy of `thetaHatGM_cvp` with `cholRec_cvp_deg`); the master theorem and the moment
   convergence follow as in round 2 (`netsorGenM_master_deg`, `netsorGenM_moments_deg`). The hypothesis is stated
   per stage (pivots of uses before k0) so that the theorem can be applied stage by stage
   (`Degenerate/Exact.lean`). The empirical pivot of the row map with the empirical parameters has the law of the
   executed program's (`rowPivot_measure`, from the exact resampling). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Chol
import TensorEngine.Proofs.Programs.Degenerate.Defs
import TensorEngine.Proofs.Programs.General.X.MRowCvp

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
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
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
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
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

/-! ### Convergence of the parameters with zero pivots -/

section Lim

variable (hφ : JointPL φ) (hψ : JointPL ψ)
include hφ hψ

omit hφ hψ in
lemma pivotsOK_of_rankStable {K : ℕ} (h : RankStableG mat tr σ φ ψ K) (k0 : ℕ) : PivotsOK mat tr σ φ ψ K k0 := by
  intro u j huj hjK _ hm
  by_cases h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0
  · exact Or.inr (h u j huj hjK hm h0)
  · exact Or.inl h0

omit hφ hψ in
lemma rankStable_of_nonDegenerate {K : ℕ} (h : NonDegenerateG mat tr σ φ ψ K) : RankStableG mat tr σ φ ψ K :=
  fun u j huj hjK hm h0 => absurd h0 (h u j huj hjK hm)

set_option maxHeartbeats 4000000 in
/-- **Convergence of the parameters, zero pivots allowed** (stage-wise): under `PivotsOK K k0`, every empirical
    parameter up to stage k0 ≤ K converges in probability to the limit parameter. -/
theorem thetaHatGM_cvp_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ k, k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q)
  | 0, _, s, _, _ => s.elim0
  | k + 1, hk, s, t, q => by
      have ih := thetaHatGM_cvp_deg hk0 hOK k (Nat.le_of_succ_le hk)
      have hkK : k < K := lt_of_lt_of_le (Nat.lt_of_succ_le hk) hk0
      have hkk0 : k < k0 := Nat.lt_of_succ_le hk
      have tr' : ∀ {X : ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ},
          CvP (fun n => Limits.weightLaw n k) X c →
          CvP (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) c := fun h =>
        CvP.transport (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
          (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h
      have hθk := cvp_norm_parGM (θ := fun n (E : Fin n → Fin k → ℝ) => thetaHatG mat tr σ φ ψ K k E) ih
      have hθk1 := cvp_norm_parGM
        (θ := fun n (E : Fin n → Fin (k + 1) → ℝ) => thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun s t q => tr' (X := fun n E' => thetaHatG mat tr σ φ ψ K k E' s t q) (ih s t q))
      set θs := thetaStarG mat tr σ φ ψ K k with hθs
      -- averages over the rows at stage k
      have avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocPL F θs →
          CvP (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
            (∫ ξ, F θs ξ ∂(stdPi k)) := by
        intro F hF
        exact tr' (X := fun n E' => (∑ i, F (thetaHatG mat tr σ φ ψ K k E') (E' i)) / n)
          (lln_param hF (fun n E => thetaHatG mat tr σ φ ψ K k E) hθk)
      have hP := fun q s t => locPL_pgM (m := k) θs q s t
      have hS := locPL_stGM mat tr σ φ hφ k θs
      have hev : ∀ s, LocPL (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) θs := fun s => locPL_eg s
      have hzG : ∀ a, LocPL (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θs := fun a =>
        locPL_inp_zGM mat tr σ φ hφ θs a
      -- the Gram matrix and the Cholesky row
      have hΓ : ∀ a b, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) a b)
          (gramG mat tr σ φ k θs a b) := fun a b =>
        avg_k (F := fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e))
          ((hzG a).mul (hzG b))
      -- the pivots: nonzero in the limit, or zero at finite width with probability → 1
      have hpivOK : ∀ u ≤ k, (∃ j, u < j ∧ j < K ∧ mat u = mat j) →
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 ∨
          Tendsto (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
            (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
              (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0})
            atTop (𝓝 0) := by
        intro u hu ⟨j, huj, hjK, hm⟩
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramGM_stage mat tr σ (GramCont.of_jointPL hφ) hu hc hd) u]
        rcases hOK u j huj hjK (lt_of_le_of_lt hu hkk0) hm with h | h
        · exact Or.inl h
        · refine Or.inr ?_
          simp_rw [rowPivot_measure_init mat tr σ hφ hψ hkK.le hu]
          exact h
      have hpiv : ∀ u < k, cls mat tr u = cls mat tr k →
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 ∨
          Tendsto (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
            (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
              (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0})
            atTop (𝓝 0) := fun u hu hc =>
        hpivOK u hu.le ⟨k, hu, hkK, ((cls_eq_iff mat tr).1 hc).1⟩
      have hL : ∀ t, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k t)
          (cholRec (cls mat tr) (gramG mat tr σ φ k θs) k t) :=
        cholRec_cvp_deg (cls mat tr) _ _ hΓ k hpiv
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · -- the new row
        have e1 : ∀ n (E : Fin n → Fin (k + 1) → ℝ), thetaHatG mat tr σ φ ψ K (k + 1) E (Fin.last k) t q
            = newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t q := fun n E =>
          growP_lastM _ _ t q
        have e2 : thetaStarG mat tr σ φ ψ K (k + 1) (Fin.last k) t q = newRowStar mat tr σ φ ψ K k θs t q :=
          growP_lastM _ _ t q
        refine CvP.congr (fun n E => (e1 n E).symm) ?_
        rw [e2]
        fin_cases q
        · exact hL t
        · show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
              (∑ i, sg (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) 1 t
                * E i (Fin.last k)) / n else 0) 0
          by_cases hc : cls mat tr t = oppClass mat tr k
          · simp only [hc, if_true]
            have hSi : ∀ (s : Fin k) (q : Fin 2), LocPL (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
                stG mat tr σ φ k θ (Fin.init e) s q) θs := fun s q =>
              (hS s q).comp_lip (g := id) rfl (fun a b => le_rfl)
                (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (fun a b => norm_init_sub_le a b)
                (fun a => norm_init_le a)
            have hF : LocPL (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
                sg (stG mat tr σ φ k θ (Fin.init e)) 1 t * e (Fin.last k)) θs :=
              (locPL_sg hSi 1 t).mul (LocPL.of_pl (pseudoLipschitz_coord _))
            have hcf : Continuous fun u => sg (stG mat tr σ φ k θs u) 1 t :=
              (locPL_sg hS 1 t).continuous_at₀
            have h := lln_param hF (fun n E => thetaHatG mat tr σ φ ψ K k (initCol E)) hθk1
            rw [integral_init_mul_last hcf] at h
            exact h
          · simp only [hc, if_false]
            exact CvP.const 0
        · show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
              (∑ i, aRow mat tr (thetaHatG mat tr σ φ ψ K k (initCol E))
                  (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))
                  (eg (Fin.init (E i))) t
                * inpM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E)) k k
                    (zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) / n
              - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
                  cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
                    (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k u
                    * ((∑ i, aRow mat tr (thetaHatG mat tr σ φ ψ K k (initCol E))
                        (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))
                        (eg (Fin.init (E i))) t
                      * sg (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) 1 u) / n)
                else 0
            else 0) _
          by_cases hc : cls mat tr t = oppClass mat tr k
          · simp only [newRowStar, hc, if_true]
            have hA : LocPL (fun (θ : ParG k) (e : Fin k → ℝ) => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t) θs :=
              locPL_aRowM mat tr (P := id) hP hS hev t
            refine (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
              * inpM σ φ θ k k (zG mat tr σ φ k θ e)) (hA.mul (hzG k))).sub (CvP.finset_sum _ fun u _ => ?_)
            by_cases hu : cls mat tr u = cls mat tr k
            · simp only [hu, if_true]
              exact (hL u).mul (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
                * sg (stG mat tr σ φ k θ e) 1 u) (hA.mul (locPL_sg hS 1 u)))
            · simp only [hu, if_false]
              exact CvP.const 0
          · simp only [newRowStar, hc, if_false]
            exact CvP.const 0
        · show CvP _ (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
              (cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
                (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k k)⁻¹
              else 0) _
          by_cases hu : (t : ℕ) = k ∧ usedLater mat K k
          · simp only [newRowStar, hu, and_self, if_true]
            obtain ⟨j, hj, hm⟩ := hu.2
            exact inv_pivot_cvp_deg (hL k)
              (hpivOK k le_rfl ⟨j, (Finset.mem_Ioo.1 hj).1, (Finset.mem_Ioo.1 hj).2, hm.symm⟩)
          · simp only [newRowStar, hu, if_false]
            exact CvP.const 0
        · show CvP _ (fun n E => if (t : ℕ) = k then
              (∑ i, ψ k (fun b : Fin k => pg (thetaHatG mat tr σ φ ψ K k (initCol E)) 4 b b)
                (zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) / n
              else 0) _
          by_cases hu : (t : ℕ) = k
          · simp only [newRowStar, hu, if_true]
            exact avg_k (F := fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e))
              (locPL_mom_zGM mat tr σ φ hφ hψ θs)
          · simp only [newRowStar, hu, if_false]
            exact CvP.const 0
      · refine Fin.lastCases ?_ (fun t' => ?_) t
        · refine CvP.congr (fun n E => (growP_padM _ _ s' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_padM _ _ s' q]
          exact CvP.const 0
        · refine CvP.congr (fun n E => (growP_oldM _ _ s' t' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.castSucc t') q = θs s' t' q from
            growP_oldM _ _ s' t' q]
          exact tr' (X := fun n E' => thetaHatG mat tr σ φ ψ K k E' s' t' q) (ih s' t' q)

/-- **Master theorem for NETSOR⊤+ programs, zero pivots allowed** (any stage k0 ≤ K, under `PivotsOK K k0`). -/
theorem netsorGenM_master_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|}) atTop (𝓝 0) := by
  intro f L p hf ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp_deg mat tr σ hφ hψ hk0 hOK k0 le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hlln := lln_param (locPL_comp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K k0) hf)
    (fun n E => thetaHatG mat tr σ φ ψ K k0 E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)
  have hS : MeasurableSet {G : Fin n → Fin k0 → ℝ | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin k0 → ℝ) => f (G i))
      _ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n k0) {G | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX k0) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX k0, Measure.map_apply (measurable_resGen mat tr _ hX k0) hS]
  simp only [Set.preimage_setOf_eq, (rowInv_all mat tr σ φ ψ (n := n) (K := K) k0 hk0 _).1]

/-- The moments of the earlier stages (b < K) converge in probability (under `PivotsOK K K`). -/
theorem netsorGenM_moments_lt_deg (K : ℕ) (hOK : PivotsOK mat tr σ φ ψ K K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp_deg mat tr σ hφ hψ le_rfl hOK K le_rfl ⟨b, hb⟩ ⟨b, hb⟩ 4 ε hε
  have hpg : ∀ θ : ParG K, pg θ 4 b b = θ ⟨b, hb⟩ ⟨b, hb⟩ 4 := fun θ => by
    unfold pg
    rw [dif_pos hb, dif_pos hb]
  refine hθ.congr' (Eventually.of_forall fun n => ?_)
  set c := pg (thetaStarG mat tr σ φ ψ K K) 4 b b with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G b - c|} :=
    measurableSet_le measurable_const (((measurable_momF (measurable_of_jointPL hψ) b).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G b - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_resGenM mat tr σ φ ψ K _ hb, hpg]
  rw [hc, hpg]

/-- The moment of the last stage converges in probability (under `PivotsOK K K`). -/
theorem netsorGenM_moment_top_deg (K : ℕ) (hOK : PivotsOK mat tr σ φ ψ K K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp_deg mat tr σ hφ hψ le_rfl hOK K le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hlln := lln_param (locPL_mom_zGM mat tr σ φ hφ hψ (thetaStarG mat tr σ φ ψ K K))
    (fun n E => thetaHatG mat tr σ φ ψ K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
    (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K) with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G K - c|} :=
    measurableSet_le measurable_const (((measurable_momF (measurable_of_jointPL hψ) K).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G K - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_top_resGenM mat tr σ φ ψ K]

/-- **The moments of a NETSOR⊤+ program converge in probability, zero pivots allowed** (under `PivotsOK K K`). -/
theorem netsorGenM_moments_deg (K : ℕ) (hOK : PivotsOK mat tr σ φ ψ K K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) := by
  rcases hb.lt_or_eq with h | rfl
  · have := netsorGenM_moments_lt_deg mat tr σ hφ hψ K hOK h
    rwa [momStar_eq mat tr σ φ ψ h] at this
  · exact netsorGenM_moment_top_deg mat tr σ hφ hψ b hOK

end Lim

end TensorEngine.Programs.GenX
