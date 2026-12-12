/- NETSOR⊤+ master theorem and moment convergence with bad events in a rate ideal I (`thetaHatGM_cvI_deg`,
   `netsorGenM_master_I`, `netsorGenM_moments_I`, under `RankStableI` / `PivotsOKI`). The exact law identities
   (`rowPivot_measure_init`, `resampleGen_law`, `rowInv_all`, `momF_resGenM`) give EQUAL probabilities at every
   width, so they rewrite the probability sequence inside I. The in-probability theorems
   (`thetaHatGM_cvp_deg`, `netsorGenM_master_deg`, `netsorGenM_moments_deg`) are the instances I = `ProbRate`, at the
   end. -/
import TensorEngine.Proofs.Programs.Degenerate.Cvp

open MeasureTheory ProbabilityTheory Finset Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Rate

open Limits (PseudoLipschitz)
open Programs.GenX
open Programs (cls cholRec matsLaw stdPi LocPL Idx initCol measurable_initCol weightLaw_map_initCol eg locPL_eg cholRec_congr oppClass sg locPL_sg pseudoLipschitz_coord integral_init_mul_last usedLater norm_init_sub_le norm_init_le)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  {I : (ℕ → ℝ≥0∞) → Prop}

/-- Rank stability with rate I: every use u of a matrix used again before K whose limit pivot is zero has a nonzero
    empirical pivot only on events whose probabilities lie in I. `RankStableI ProbRate` is `RankStableG`. -/
def RankStableI (I : (ℕ → ℝ≥0∞) → Prop) {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K : ℕ) : Prop :=
  ∀ u j, u < j → j < K → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0 →
      I fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}

/-- Every pivot before k0 that a later use (before K) of the same matrix divides by is nonzero in the limit, or
    nonzero at finite width only on events in I. -/
def PivotsOKI (I : (ℕ → ℝ≥0∞) → Prop) (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (K k0 : ℕ) : Prop :=
  ∀ u j, u < j → j < K → u < k0 → mat u = mat j →
    cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u ≠ 0 ∨
      I fun n => matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0}

lemma pivotsOKI_of_rankStableI {K : ℕ} (h : RankStableI I mat tr σ φ ψ K) (k0 : ℕ) :
    PivotsOKI I mat tr σ φ ψ K k0 := by
  intro u j huj hjK _ hm
  by_cases h0 : cholRec (cls mat tr) (gramG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u)) u u = 0
  · exact Or.inr (h u j huj hjK hm h0)
  · exact Or.inl h0

section Lim

variable {s : ℕ} (hI : RateIdeal I s) (hφ : JointPL φ) (hψ : JointPL ψ)
include hI hφ hψ

set_option maxHeartbeats 1000000 in
/-- **Convergence of the parameters with bad events in I, zero pivots allowed** (stage-wise): under `PivotsOKI I K k0`,
    every empirical parameter up to stage k0 ≤ K converges to the limit parameter. -/
theorem thetaHatGM_cvI_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOKI I mat tr σ φ ψ K k0) :
    ∀ k, k ≤ k0 → ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q)
  | 0, _, s, _, _ => s.elim0
  | k + 1, hk, s, t, q => by
      have ih := thetaHatGM_cvI_deg hk0 hOK k (Nat.le_of_succ_le hk)
      have hkK : k < K := lt_of_lt_of_le (Nat.lt_of_succ_le hk) hk0
      have hkk0 : k < k0 := Nat.lt_of_succ_le hk
      have tr' : ∀ {X : ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ},
          CvI I (fun n => Limits.weightLaw n k) X c →
          CvI I (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) c := fun h =>
        CvI.transport hI (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
          (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h
      have hθk := cvI_norm_parGM hI (θ := fun n (E : Fin n → Fin k → ℝ) => thetaHatG mat tr σ φ ψ K k E) ih
      have hθk1 := cvI_norm_parGM hI
        (θ := fun n (E : Fin n → Fin (k + 1) → ℝ) => thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun s t q => tr' (X := fun n E' => thetaHatG mat tr σ φ ψ K k E' s t q) (ih s t q))
      set θs := thetaStarG mat tr σ φ ψ K k with hθs
      -- averages over the rows at stage k
      have avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocPL F θs →
          CvI I (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
            (∫ ξ, F θs ξ ∂(stdPi k)) := by
        intro F hF
        exact tr' (X := fun n E' => (∑ i, F (thetaHatG mat tr σ φ ψ K k E') (E' i)) / n)
          (lln_param_I hI hF (fun n E => thetaHatG mat tr σ φ ψ K k E) hθk)
      have hP := fun q s t => locPL_pgM (m := k) θs q s t
      have hS := locPL_stGM mat tr σ φ hφ k θs
      have hev : ∀ s, LocPL (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) θs := fun s => locPL_eg s
      have hzG : ∀ a, LocPL (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θs := fun a =>
        locPL_inp_zGM mat tr σ φ hφ θs a
      -- the Gram matrix and the Cholesky row
      have hΓ : ∀ a b, CvI I (fun n => Limits.weightLaw n (k + 1))
          (fun n E => empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) a b)
          (gramG mat tr σ φ k θs a b) := fun a b =>
        avg_k (F := fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e))
          ((hzG a).mul (hzG b))
      -- the pivots: nonzero in the limit, or nonzero at finite width only on events in I
      have hpivOK : ∀ u ≤ k, (∃ j, u < j ∧ j < K ∧ mat u = mat j) →
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 ∨
          I (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
            (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
              (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}) := by
        intro u hu ⟨j, huj, hjK, hm⟩
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramGM_stage mat tr σ hφ hu hc hd) u]
        rcases hOK u j huj hjK (lt_of_le_of_lt hu hkk0) hm with h | h
        · exact Or.inl h
        · refine Or.inr ?_
          simp_rw [rowPivot_measure_init mat tr σ hφ hψ hkK.le hu]
          exact h
      have hpiv : ∀ u < k, cls mat tr u = cls mat tr k →
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 ∨
          I (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
            (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
              (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}) := fun u hu hc =>
        hpivOK u hu.le ⟨k, hu, hkK, ((cls_eq_iff mat tr).1 hc).1⟩
      have hL : ∀ t, CvI I (fun n => Limits.weightLaw n (k + 1))
          (fun n E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k t)
          (cholRec (cls mat tr) (gramG mat tr σ φ k θs) k t) :=
        cholRec_cvI_deg (cls mat tr) hI _ _ hΓ k hpiv
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · -- the new row
        have e1 : ∀ n (E : Fin n → Fin (k + 1) → ℝ), thetaHatG mat tr σ φ ψ K (k + 1) E (Fin.last k) t q
            = newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t q := fun n E =>
          growP_lastM _ _ t q
        have e2 : thetaStarG mat tr σ φ ψ K (k + 1) (Fin.last k) t q = newRowStar mat tr σ φ ψ K k θs t q :=
          growP_lastM _ _ t q
        refine CvI.congr (fun n E => (e1 n E).symm) ?_
        rw [e2]
        fin_cases q
        · exact hL t
        · show CvI I _ (fun n E => if cls mat tr t = oppClass mat tr k then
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
            have h := lln_param_I hI hF (fun n E => thetaHatG mat tr σ φ ψ K k (initCol E)) hθk1
            rw [integral_init_mul_last hcf] at h
            exact h
          · simp only [hc, if_false]
            exact CvI.const hI 0
        · show CvI I _ (fun n E => if cls mat tr t = oppClass mat tr k then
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
            refine CvI.sub hI (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
              * inpM σ φ θ k k (zG mat tr σ φ k θ e)) (hA.mul (hzG k))) (CvI.finset_sum hI _ fun u _ => ?_)
            by_cases hu : cls mat tr u = cls mat tr k
            · simp only [hu, if_true]
              exact CvI.mul hI (hL u) (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
                * sg (stG mat tr σ φ k θ e) 1 u) (hA.mul (locPL_sg hS 1 u)))
            · simp only [hu, if_false]
              exact CvI.const hI 0
          · simp only [newRowStar, hc, if_false]
            exact CvI.const hI 0
        · show CvI I _ (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
              (cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
                (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k k)⁻¹
              else 0) _
          by_cases hu : (t : ℕ) = k ∧ usedLater mat K k
          · simp only [newRowStar, hu, and_self, if_true]
            obtain ⟨j, hj, hm⟩ := hu.2
            exact inv_pivot_cvI_deg hI (hL k)
              (hpivOK k le_rfl ⟨j, (Finset.mem_Ioo.1 hj).1, (Finset.mem_Ioo.1 hj).2, hm.symm⟩)
          · simp only [newRowStar, hu, if_false]
            exact CvI.const hI 0
        · show CvI I _ (fun n E => if (t : ℕ) = k then
              (∑ i, ψ k (fun b : Fin k => pg (thetaHatG mat tr σ φ ψ K k (initCol E)) 4 b b)
                (zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) / n
              else 0) _
          by_cases hu : (t : ℕ) = k
          · simp only [newRowStar, hu, if_true]
            exact avg_k (F := fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e))
              (locPL_mom_zGM mat tr σ φ hφ hψ θs)
          · simp only [newRowStar, hu, if_false]
            exact CvI.const hI 0
      · refine Fin.lastCases ?_ (fun t' => ?_) t
        · refine CvI.congr (fun n E => (growP_padM _ _ s' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_padM _ _ s' q]
          exact CvI.const hI 0
        · refine CvI.congr (fun n E => (growP_oldM _ _ s' t' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.castSucc t') q = θs s' t' q from
            growP_oldM _ _ s' t' q]
          exact tr' (X := fun n E' => thetaHatG mat tr σ φ ψ K k E' s' t' q) (ih s' t' q)


/-- **Master theorem for NETSOR⊤+ programs with bad events in I** (any stage k0 ≤ K, under `PivotsOKI I K k0`). -/
theorem netsorGenM_master_I {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOKI I mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      I fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|} := by
  intro f L p hf ε hε
  have hX := meas_xM σ hφ hψ
  have hθ := thetaHatGM_cvI_deg mat tr σ hI hφ hψ hk0 hOK k0 le_rfl
  have hnorm := cvI_norm_parGM hI hθ
  have hlln := lln_param_I hI (locPL_comp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K k0) hf)
    (fun n E => thetaHatG mat tr σ φ ψ K k0 E) hnorm ε hε
  convert hlln using 1
  funext n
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

/-- The moments of the earlier stages (b < K) converge with bad events in I (under `PivotsOKI I K K`). -/
theorem netsorGenM_moments_lt_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|} := by
  intro ε hε
  have hX := meas_xM σ hφ hψ
  have hθ := thetaHatGM_cvI_deg mat tr σ hI hφ hψ le_rfl hOK K le_rfl ⟨b, hb⟩ ⟨b, hb⟩ 4 ε hε
  have hpg : ∀ θ : ParG K, pg θ 4 b b = θ ⟨b, hb⟩ ⟨b, hb⟩ 4 := fun θ => by
    unfold pg
    rw [dif_pos hb, dif_pos hb]
  convert hθ using 1
  funext n
  set c := pg (thetaStarG mat tr σ φ ψ K K) 4 b b with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G b - c|} :=
    measurableSet_le measurable_const (((measurable_momF hψ b).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G b - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_resGenM mat tr σ φ ψ K _ hb, hpg]
  rw [hc, hpg]

/-- The moment of the last stage converges with bad events in I (under `PivotsOKI I K K`). -/
theorem netsorGenM_moment_top_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|} := by
  intro ε hε
  have hX := meas_xM σ hφ hψ
  have hθ := thetaHatGM_cvI_deg mat tr σ hI hφ hψ le_rfl hOK K le_rfl
  have hnorm := cvI_norm_parGM hI hθ
  have hlln := lln_param_I hI (locPL_mom_zGM mat tr σ φ hφ hψ (thetaStarG mat tr σ φ ψ K K))
    (fun n E => thetaHatG mat tr σ φ ψ K K E) hnorm ε hε
  convert hlln using 1
  funext n
  set c := ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
    (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K) with hc
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |momF ψ G K - c|} :=
    measurableSet_le measurable_const (((measurable_momF hψ K).sub_const _).abs)
  have h1 : matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |momF ψ G K - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, momF_top_resGenM mat tr σ φ ψ K]

/-- **The moments of a NETSOR⊤+ program with bad events in I** (under `PivotsOKI I K K`). -/
theorem netsorGenM_moments_I (K : ℕ) (hOK : PivotsOKI I mat tr σ φ ψ K K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, I fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|} := by
  rcases hb.lt_or_eq with h | rfl
  · have := netsorGenM_moments_lt_I mat tr σ hI hφ hψ K hOK h
    rwa [momStar_eq mat tr σ φ ψ h] at this
  · exact netsorGenM_moment_top_I mat tr σ hI hφ hψ b hOK

end Lim

/-- If pivot failures decay at every polynomial order, so do all fixed-threshold test deviations. -/
theorem netsorGenM_master_fast (hφ : JointPL φ) (hψ : JointPL ψ) {K k0 : ℕ} (hk0 : k0 ≤ K)
    (hOK : PivotsOKI FastRate mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      FastRate fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|} := by
  intro f L p hf ε hε s
  rcases Nat.eq_zero_or_pos s with rfl | hs
  · refine ⟨1, ENNReal.one_ne_top, fun n _ => ?_⟩
    rw [pow_zero, div_one]
    exact prob_le_one
  refine netsorGenM_master_I mat tr σ (rateIdeal_invPow hs) hφ hψ hk0 ?_ f L p hf ε hε
  intro u j huj hjK hu hm
  exact (hOK u j huj hjK hu hm).imp_right fun h => h s

end TensorEngine.Rate

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)
open Rate (rateIdeal_probRate)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
  (hφ : JointPL φ) (hψ : JointPL ψ)
include hφ hψ

/-- **Convergence of the parameters, zero pivots allowed** (stage-wise): under `PivotsOK K k0`, every empirical
    parameter up to stage k0 ≤ K converges in probability to the limit parameter. -/
theorem thetaHatGM_cvp_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ k, k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q) :=
  Rate.thetaHatGM_cvI_deg mat tr σ rateIdeal_probRate hφ hψ hk0 hOK

/-- **Master theorem for NETSOR⊤+ programs, zero pivots allowed** (any stage k0 ≤ K, under `PivotsOK K k0`). -/
theorem netsorGenM_master_deg {K k0 : ℕ} (hk0 : k0 ≤ K) (hOK : PivotsOK mat tr σ φ ψ K k0) :
    ∀ (f : (Fin k0 → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n k0 Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ k0 (thetaStarG mat tr σ φ ψ K k0) ξ) ∂(stdPi k0)|}) atTop (𝓝 0) :=
  Rate.netsorGenM_master_I mat tr σ rateIdeal_probRate hφ hψ hk0 hOK

/-- **The moments of a NETSOR⊤+ program converge in probability, zero pivots allowed** (under `PivotsOK K K`). -/
theorem netsorGenM_moments_deg (K : ℕ) (hOK : PivotsOK mat tr σ φ ψ K K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) :=
  Rate.netsorGenM_moments_I mat tr σ rateIdeal_probRate hφ hψ K hOK hb

end TensorEngine.Programs.GenX
