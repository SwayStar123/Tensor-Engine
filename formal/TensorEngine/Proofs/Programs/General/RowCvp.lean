/- General NETSOR⊤, part (II): the empirical parameters converge in probability to the limit parameters
   (`thetaHatG_cvp`, under `NonDegenerateG`), and the master theorem for general NETSOR⊤ (`netsorGen_master`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.LawG
import TensorEngine.Proofs.Programs.General.RowAlg
import TensorEngine.Proofs.Programs.General.RowLoc
import TensorEngine.Proofs.Programs.General.X.RowWise
import TensorEngine.Proofs.Programs.Rate.Param

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

/-- Entrywise convergence in probability of parameter arrays gives convergence in norm. -/
lemma cvp_norm_parG {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {k : ℕ}
    {θ : ∀ n, Ω n → ParG k} {θ₀ : ParG k} (h : ∀ s t q, CvP μ (fun n ω => θ n ω s t q) (θ₀ s t q)) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) atTop (𝓝 0) := by
  intro δ hδ
  have hsub : ∀ n, {ω | δ ≤ ‖θ n ω - θ₀‖}
      ⊆ ⋃ p : Fin k × Fin k × Fin 4, {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hc
    have : ‖θ n ω - θ₀‖ < δ := by
      refine (pi_norm_lt_iff hδ).2 fun s => (pi_norm_lt_iff hδ).2 fun t => (pi_norm_lt_iff hδ).2 fun q => ?_
      rw [Real.norm_eq_abs]
      exact hc (s, t, q)
    exact absurd hω (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ p : Fin k × Fin k × Fin 4,
      μ n {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}) atTop (𝓝 0) := by
    have := tendsto_finset_sum (Finset.univ : Finset (Fin k × Fin k × Fin 4)) fun p _ => h p.1 p.2.1 p.2.2 δ hδ
    simpa using this
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le)
    (fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _))

/-! ### Structure of the parameter arrays -/

section Struct

variable {K : ℕ}

lemma growP_last {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (t : Fin (k + 1)) (q : Fin 4) :
    growP θ r (Fin.last k) t q = r t q := by
  simp only [growP, Fin.snoc_last]

lemma growP_old {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (s t : Fin k) (q : Fin 4) :
    growP θ r (Fin.castSucc s) (Fin.castSucc t) q = θ s t q := by
  simp only [growP, Fin.snoc_castSucc]

lemma growP_pad {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 4 → ℝ) (s : Fin k) (q : Fin 4) :
    growP θ r (Fin.castSucc s) (Fin.last k) q = 0 := by
  simp only [growP, Fin.snoc_castSucc, Fin.snoc_last]
  rfl

lemma init_zG {k : ℕ} (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) :
    Fin.init (zG mat tr σ φ (k + 1) θ e) = zG mat tr σ φ k (restP θ) (Fin.init e) := by
  funext c
  simp only [Fin.init, zG, stG, Fin.snoc_castSucc]

end Struct

section Lim

variable (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p)
include hφ

lemma continuous_zG {k : ℕ} (θ₀ : ParG k) : Continuous (zG mat tr σ φ k θ₀) :=
  continuous_pi fun j => (locPL_stG mat tr σ φ hφ k θ₀ j 0).continuous_at₀

lemma gramG_succ {K k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    gramG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ K (k + 1)) a b
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ K k) a b := by
  have hφc : ∀ m, Continuous (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous
  unfold gramG
  have hrest : restP (thetaStarG mat tr σ φ K (k + 1)) = thetaStarG mat tr σ φ K k := restP_growP _ _
  have hfun : ∀ ξ : Fin (k + 1) → ℝ, inp σ φ (k + 1) a (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ K (k + 1)) ξ)
      * inp σ φ (k + 1) b (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ K (k + 1)) ξ)
      = (fun η => inp σ φ k a (zG mat tr σ φ k (thetaStarG mat tr σ φ K k) η)
          * inp σ φ k b (zG mat tr σ φ k (thetaStarG mat tr σ φ K k) η)) (Fin.init ξ) := by
    intro ξ
    simp only [inp_init σ φ ha, inp_init σ φ hb, init_zG, hrest]
  simp_rw [hfun]
  have hc : Continuous fun η => inp σ φ k a (zG mat tr σ φ k (thetaStarG mat tr σ φ K k) η)
      * inp σ φ k b (zG mat tr σ φ k (thetaStarG mat tr σ φ K k) η) :=
    ((continuous_inp σ φ hφc k a).comp (continuous_zG mat tr σ φ hφ _)).mul
      ((continuous_inp σ φ hφc k b).comp (continuous_zG mat tr σ φ hφ _))
  rw [← integral_map (measurable_init k).aemeasurable hc.aestronglyMeasurable, stdPi_map_init]

lemma gramG_stage {K j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ K k) a b = gramG mat tr σ φ j (thetaStarG mat tr σ φ K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih => rw [gramG_succ mat tr σ φ hφ (ha.trans hjk) (hb.trans hjk), ih]

set_option maxHeartbeats 2000000 in
/-- **Convergence of the parameters.** Under `NonDegenerateG … K`, every empirical parameter up to stage K
    converges in probability to the limit parameter. -/
theorem thetaHatG_cvp {K : ℕ} (hND : NonDegenerateG mat tr σ φ K) :
    ∀ k, k ≤ K → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ K k E s t q) (thetaStarG mat tr σ φ K k s t q)
  | 0, _, s, _, _ => s.elim0
  | k + 1, hk, s, t, q => by
      have ih := thetaHatG_cvp hND k (Nat.le_of_succ_le hk)
      have hkK : k < K := Nat.lt_of_succ_le hk
      have tr' : ∀ {X : ∀ n, (Fin n → Fin k → ℝ) → ℝ} {c : ℝ},
          CvP (fun n => Limits.weightLaw n k) X c →
          CvP (fun n => Limits.weightLaw n (k + 1)) (fun n E => X n (initCol E)) c := fun h =>
        CvP.transport (μ' := fun n => Limits.weightLaw n (k + 1)) (f := fun n => initCol)
          (fun n => measurable_initCol n k) (fun n => weightLaw_map_initCol n k) h
      have hθk := cvp_norm_parG (θ := fun n (E : Fin n → Fin k → ℝ) => thetaHatG mat tr σ φ K k E) ih
      have hθk1 := cvp_norm_parG (θ := fun n (E : Fin n → Fin (k + 1) → ℝ) => thetaHatG mat tr σ φ K k (initCol E))
        (fun s t q => tr' (X := fun n E' => thetaHatG mat tr σ φ K k E' s t q) (ih s t q))
      set θs := thetaStarG mat tr σ φ K k with hθs
      -- averages over the rows at stage k
      have avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocPL F θs →
          CvP (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i))) / n)
            (∫ ξ, F θs ξ ∂(stdPi k)) := by
        intro F hF
        exact tr' (X := fun n E' => (∑ i, F (thetaHatG mat tr σ φ K k E') (E' i)) / n)
          (lln_param hF (fun n E => thetaHatG mat tr σ φ K k E) hθk)
      have hP := fun q s t => locPL_pg (m := k) θs q s t
      have hS := locPL_stG mat tr σ φ hφ k θs
      have hev : ∀ s, LocPL (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) θs := fun s => locPL_eg s
      have hzG : ∀ a, LocPL (fun θ e => inp σ φ k a (zG mat tr σ φ k θ e)) θs := fun a => by
        obtain ⟨La, pa, hxa⟩ := pseudoLipschitz_inp (σ := σ) hφ k a
        exact locPL_comp_zG mat tr σ φ hφ θs hxa
      -- the Gram matrix and the Cholesky row
      have hΓ : ∀ a b, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => empGram σ φ (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E))
            (Fin.init (E i))) a b) (gramG mat tr σ φ k θs a b) := fun a b =>
        avg_k (F := fun θ e => inp σ φ k a (zG mat tr σ φ k θ e) * inp σ φ k b (zG mat tr σ φ k θ e))
          ((hzG a).mul (hzG b))
      have hpiv : ∀ u < k, cls mat tr u = cls mat tr k → cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 := by
        intro u hu hc
        have hnd := hND u k hu hkK ((cls_eq_iff mat tr).1 hc).1
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramG_stage mat tr σ φ hφ hu.le hc hd) u]
        exact hnd
      have hL : ∀ t, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k
            (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))) k t)
          (cholRec (cls mat tr) (gramG mat tr σ φ k θs) k t) :=
        cholRec_cvp (cls mat tr) _ _ hΓ k hpiv
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · -- the new row
        have e1 : ∀ n (E : Fin n → Fin (k + 1) → ℝ), thetaHatG mat tr σ φ K (k + 1) E (Fin.last k) t q
            = newRowHat mat tr σ φ K k (thetaHatG mat tr σ φ K k (initCol E)) E t q := fun n E =>
          growP_last _ _ t q
        have e2 : thetaStarG mat tr σ φ K (k + 1) (Fin.last k) t q = newRowStar mat tr σ φ K k θs t q :=
          growP_last _ _ t q
        refine CvP.congr (fun n E => (e1 n E).symm) ?_
        rw [e2]
        fin_cases q
        · exact hL t
        · show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
              (∑ i, sg (stG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i))) 1 t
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
            have h := lln_param hF (fun n E => thetaHatG mat tr σ φ K k (initCol E)) hθk1
            rw [integral_init_mul_last hcf] at h
            exact h
          · simp only [hc, if_false]
            exact CvP.const 0
        · show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
              (∑ i, aRow mat tr (thetaHatG mat tr σ φ K k (initCol E))
                  (stG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))
                  (eg (Fin.init (E i))) t
                * inp σ φ k k (zG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))) / n
              - ∑ u : Fin k, if cls mat tr u = cls mat tr k then
                  cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k
                    (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))) k u
                    * ((∑ i, aRow mat tr (thetaHatG mat tr σ φ K k (initCol E))
                        (stG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))
                        (eg (Fin.init (E i))) t
                      * sg (stG mat tr σ φ k (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i))) 1 u) / n)
                else 0
            else 0) _
          by_cases hc : cls mat tr t = oppClass mat tr k
          · simp only [newRowStar, hc, if_true]
            have hA : LocPL (fun (θ : ParG k) (e : Fin k → ℝ) => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t) θs :=
              locPL_aRow mat tr (P := id) hP hS hev t
            refine (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
              * inp σ φ k k (zG mat tr σ φ k θ e)) (hA.mul (hzG k))).sub (CvP.finset_sum _ fun u _ => ?_)
            by_cases hu : cls mat tr u = cls mat tr k
            · simp only [hu, if_true]
              exact (hL u).mul (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
                * sg (stG mat tr σ φ k θ e) 1 u) (hA.mul (locPL_sg hS 1 u)))
            · simp only [hu, if_false]
              exact CvP.const 0
          · simp only [newRowStar, hc, if_false]
            exact CvP.const 0
        · show CvP _ (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
              (cholRec (cls mat tr) (empGram σ φ (fun i => zG mat tr σ φ k
                (thetaHatG mat tr σ φ K k (initCol E)) (Fin.init (E i)))) k k)⁻¹ else 0) _
          by_cases hu : (t : ℕ) = k ∧ usedLater mat K k
          · simp only [newRowStar, hu, and_self, if_true]
            obtain ⟨j, hj, hm⟩ := hu.2
            have hne := hND k j (Finset.mem_Ioo.1 hj).1 (Finset.mem_Ioo.1 hj).2 hm.symm
            exact (hL k).comp (fun x => x⁻¹) (continuousAt_inv₀ hne)
          · simp only [newRowStar, hu, if_false]
            exact CvP.const 0
      · refine Fin.lastCases ?_ (fun t' => ?_) t
        · refine CvP.congr (fun n E => (growP_pad _ _ s' q).symm) ?_
          rw [show thetaStarG mat tr σ φ K (k + 1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_pad _ _ s' q]
          exact CvP.const 0
        · refine CvP.congr (fun n E => (growP_old _ _ s' t' q).symm) ?_
          rw [show thetaStarG mat tr σ φ K (k + 1) (Fin.castSucc s') (Fin.castSucc t') q = θs s' t' q from
            growP_old _ _ s' t' q]
          exact tr' (X := fun n E' => thetaHatG mat tr σ φ K k E' s' t' q) (ih s' t' q)

/-- **Master theorem for general NETSOR⊤ programs** (any number of forward and transposed uses of each
    matrix, in any order), in probability, under `NonDegenerateG … K`. -/
theorem netsorGen_master (K : ℕ) (hND : NonDegenerateG mat tr σ φ K) :
    ∀ (ψ : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz ψ L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n
          - ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ψ L p hψ ε hε
  have hmeas : ∀ m, Measurable (φ m) := fun m => by
    obtain ⟨L', p', h'⟩ := hφ m
    exact h'.continuous.measurable
  have hθ := thetaHatG_cvp mat tr σ φ hφ hND K le_rfl
  have hnorm := cvp_norm_parG hθ
  have hlln := lln_param (locPL_comp_zG mat tr σ φ hφ (thetaStarG mat tr σ φ K K) hψ)
    (fun n E => thetaHatG mat tr σ φ K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, ψ (zG mat tr σ φ K (thetaStarG mat tr σ φ K K) ξ) ∂(stdPi K)
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin K → ℝ) => ψ (G i))
      _ fun i _ => hψ.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, ψ (gvarsT mat tr σ φ n K Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr σ φ n K) {G | ε ≤ |(∑ i, ψ (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsT hmeas K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr σ φ hmeas K,
    Measure.map_apply (measurable_resGen mat tr σ φ hmeas K) hS]
  simp only [Set.preimage_setOf_eq, resGen_eq_rowmap]

end Lim

end TensorEngine.Programs
