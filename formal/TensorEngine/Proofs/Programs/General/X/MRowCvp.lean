/- NETSOR⊤+ (programs with scalar moments), part (II): the empirical parameters, including the stored moments,
   converge in probability to the limit parameters (`thetaHatGM_cvp`, under `NonDegenerateG`); the master theorem
   for NETSOR⊤+ (`netsorGenM_master`) and the convergence of the moments of the executed program
   (`netsorGenM_moments`). (Copy of `General/RowCvp.lean` with the moment slot.) -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.General.X.MRowAlg
import TensorEngine.Proofs.Programs.General.X.MRowLoc

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- Entrywise convergence in probability of parameter arrays gives convergence in norm. -/
lemma cvp_norm_parGM {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)} {k : ℕ}
    {θ : ∀ n, Ω n → ParG k} {θ₀ : ParG k} (h : ∀ s t q, CvP μ (fun n ω => θ n ω s t q) (θ₀ s t q)) :
    ∀ δ > 0, Tendsto (fun n => μ n {ω | δ ≤ ‖θ n ω - θ₀‖}) atTop (𝓝 0) := by
  intro δ hδ
  have hsub : ∀ n, {ω | δ ≤ ‖θ n ω - θ₀‖}
      ⊆ ⋃ p : Fin k × Fin k × Fin 5, {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|} := by
    intro n ω hω
    by_contra hc
    simp only [Set.mem_iUnion, Set.mem_setOf_eq, not_exists, not_le] at hc
    have : ‖θ n ω - θ₀‖ < δ := by
      refine (pi_norm_lt_iff hδ).2 fun s => (pi_norm_lt_iff hδ).2 fun t => (pi_norm_lt_iff hδ).2 fun q => ?_
      rw [Real.norm_eq_abs]
      exact hc (s, t, q)
    exact absurd hω (not_le.mpr this)
  have hsum : Tendsto (fun n => ∑ p : Fin k × Fin k × Fin 5,
      μ n {ω | δ ≤ |θ n ω p.1 p.2.1 p.2.2 - θ₀ p.1 p.2.1 p.2.2|}) atTop (𝓝 0) := by
    have := tendsto_finset_sum (Finset.univ : Finset (Fin k × Fin k × Fin 5)) fun p _ => h p.1 p.2.1 p.2.2 δ hδ
    simpa using this
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le)
    (fun n => (measure_mono (hsub n)).trans (measure_iUnion_fintype_le _ _))

/-! ### Structure of the parameter arrays -/

section Struct

lemma growP_lastM {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 5 → ℝ) (t : Fin (k + 1)) (q : Fin 5) :
    growP θ r (Fin.last k) t q = r t q := by
  simp only [growP, Fin.snoc_last]

lemma growP_oldM {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 5 → ℝ) (s t : Fin k) (q : Fin 5) :
    growP θ r (Fin.castSucc s) (Fin.castSucc t) q = θ s t q := by
  simp only [growP, Fin.snoc_castSucc]

lemma growP_padM {k : ℕ} (θ : ParG k) (r : Fin (k + 1) → Fin 5 → ℝ) (s : Fin k) (q : Fin 5) :
    growP θ r (Fin.castSucc s) (Fin.last k) q = 0 := by
  simp only [growP, Fin.snoc_castSucc, Fin.snoc_last]
  rfl

lemma init_zGM {k : ℕ} (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) :
    Fin.init (zG mat tr σ φ (k + 1) θ e) = zG mat tr σ φ k (restP θ) (Fin.init e) := by
  funext c
  simp only [Fin.init, zG, stG, Fin.snoc_castSucc]

lemma inpM_init {m m' k a : ℕ} (θ : ParG m) (θ' : ParG m') (hθ : ∀ b < a, pg θ 4 b b = pg θ' 4 b b)
    (ha : a ≤ k) (u : Fin (k + 1) → ℝ) : inpM σ φ θ (k + 1) a u = inpM σ φ θ' k a (Fin.init u) := by
  unfold inpM
  rw [dif_pos (ha.trans (Nat.le_succ k)), dif_pos ha]
  congr 2
  funext b
  exact hθ b b.isLt

/-- The limit parameters of the earlier stages are kept. -/
lemma pg_thetaStarGM_stage {K j k : ℕ} (hjk : j ≤ k) (q : Fin 5) {s t : ℕ} (hs : s < j) (ht : t < j) :
    pg (thetaStarG mat tr σ φ ψ K k) q s t = pg (thetaStarG mat tr σ φ ψ K j) q s t := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih =>
      show pg (growP (thetaStarG mat tr σ φ ψ K k) _) q s t = _
      rw [pg_growP_old _ _ q (lt_of_lt_of_le hs hjk) (lt_of_lt_of_le ht hjk), ih]

/-- The limit of moment b: the Gaussian expectation of ψ_b at the earlier limit moments, under the stage-b limit
    law of the G-vars. -/
lemma momStar_eq {K k b : ℕ} (hb : b < k) :
    pg (thetaStarG mat tr σ φ ψ K k) 4 b b
      = ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
          (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b) := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hb) 4 (Nat.lt_succ_self b) (Nat.lt_succ_self b)]
  show pg (growP (thetaStarG mat tr σ φ ψ K b) _) 4 b b = _
  rw [pg_growP_new _ _ 4 (Nat.lt_succ_self b)]
  show (if b = b then _ else 0) = _
  rw [if_pos rfl]

end Struct

/-- The stage-j Gram integrands (j < k), at the limit parameters of stage j, are continuous. -/
def GramCont {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
    (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
    (K k : ℕ) : Prop :=
  ∀ j < k, ∀ a b : ℕ, Continuous fun η : Fin j → ℝ =>
    inpM σ φ (thetaStarG mat tr σ φ ψ K j) j a (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K j) j b (zG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) η)

section Stage

variable {φ} {ψ}

lemma gramGM_succ {K k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k)
    (hc : Continuous fun η : Fin k → ℝ =>
      inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
        * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)) :
    gramG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) a b
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b := by
  unfold gramG
  have hrest : restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k := restP_growP _ _
  have hθ : ∀ a' ≤ k, ∀ c < a', pg (thetaStarG mat tr σ φ ψ K (k + 1)) 4 c c = pg (thetaStarG mat tr σ φ ψ K k) 4 c c :=
    fun a' ha' c hc => pg_growP_old _ _ 4 (lt_of_lt_of_le hc ha') (lt_of_lt_of_le hc ha')
  have hfun : ∀ ξ : Fin (k + 1) → ℝ,
      inpM σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) (k + 1) a (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) ξ)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) (k + 1) b
          (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) ξ)
      = (fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
          * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η))
          (Fin.init ξ) := by
    intro ξ
    simp only [inpM_init σ φ _ _ (hθ a ha) ha, inpM_init σ φ _ _ (hθ b hb) hb, init_zGM, hrest]
  simp_rw [hfun]
  rw [← integral_map (measurable_init k).aemeasurable hc.aestronglyMeasurable, stdPi_map_init]

lemma gramGM_stage {K j k : ℕ} (hGC : GramCont mat tr σ φ ψ K k) (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j)
    (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b
      = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih =>
      rw [gramGM_succ mat tr σ (ha.trans hjk) (hb.trans hjk) (hGC k (Nat.lt_succ_self k) a b),
        ih fun j hj => hGC j (hj.trans (Nat.lt_succ_self k))]

end Stage

section OfJointPL

variable {mat tr σ} {φ} {ψ} (hφ : JointPL φ)
include hφ

/-- Under `JointPL φ` every stage Gram integrand is continuous. -/
lemma GramCont.of_jointPL {K k : ℕ} : GramCont mat tr σ φ ψ K k := fun j _ a b =>
  (locPL_inp_zGM mat tr σ φ hφ _ a).continuous_at₀.mul (locPL_inp_zGM mat tr σ φ hφ _ b).continuous_at₀

end OfJointPL

section Lim

variable {φ} {ψ}
variable (hφ : JointPL φ) (hψ : JointPL ψ)
include hφ

lemma continuous_zGM {k : ℕ} (θ₀ : ParG k) : Continuous (zG mat tr σ φ k θ₀) :=
  continuous_pi fun j => (locPL_stGM mat tr σ φ hφ k θ₀ j 0).continuous_at₀

include hψ

set_option maxHeartbeats 4000000 in
/-- **Convergence of the parameters, including the moments.** Under `NonDegenerateG … K`, every empirical
    parameter up to stage K converges in probability to the limit parameter. -/
theorem thetaHatGM_cvp {K : ℕ} (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ k, k ≤ K → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q) (thetaStarG mat tr σ φ ψ K k s t q)
  | 0, _, s, _, _ => s.elim0
  | k + 1, hk, s, t, q => by
      have ih := thetaHatGM_cvp hND k (Nat.le_of_succ_le hk)
      have hkK : k < K := Nat.lt_of_succ_le hk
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
      have hpiv : ∀ u < k, cls mat tr u = cls mat tr k → cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 := by
        intro u hu hc
        have hnd := hND u k hu hkK ((cls_eq_iff mat tr).1 hc).1
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramGM_stage mat tr σ (GramCont.of_jointPL hφ) hu.le hc hd) u]
        exact hnd
      have hL : ∀ t, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k t)
          (cholRec (cls mat tr) (gramG mat tr σ φ k θs) k t) :=
        cholRec_cvp (cls mat tr) _ _ hΓ k hpiv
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
            have hne := hND k j (Finset.mem_Ioo.1 hj).1 (Finset.mem_Ioo.1 hj).2 hm.symm
            exact (hL k).comp (fun x => x⁻¹) (continuousAt_inv₀ hne)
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

omit hφ hψ in
lemma measurable_gvarsTM (hX : Meas (xM σ φ ψ)) {n : ℕ} (k : ℕ) :
    Measurable (gvarsT mat tr (xM σ φ ψ) (M := M) n k) := by
  have e : gvarsT mat tr (xM σ φ ψ) (M := M) n k
      = Fprog mat tr (xM σ φ ψ) k ∘ ansR mat tr (xM σ φ ψ) (M := M) (n := n) k :=
    funext fun W => (gvarsT_eq_Fprog mat tr (xM σ φ ψ) W k).1
  rw [e]
  exact (measurable_Fprog mat tr _ hX k).comp (measurable_ansR mat tr _ hX k)

/-- **Master theorem for NETSOR⊤+ programs** (scalar moments of earlier G-vars entering later nonlinearities as
    coefficients; any number of forward and transposed uses of each matrix, in any order), in probability, under
    `NonDegenerateG … K`. -/
theorem netsorGenM_master (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ) (p : ℕ), PseudoLipschitz f L p → ∀ ε > 0,
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro f L p hf ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp mat tr σ hφ hψ hND K le_rfl
  have hnorm := cvp_norm_parGM hθ
  have hlln := lln_param (locPL_comp_zGM mat tr σ φ hφ (thetaStarG mat tr σ φ ψ K K) hf)
    (fun n E => thetaHatG mat tr σ φ ψ K K E) hnorm ε hε
  refine hlln.congr' (Eventually.of_forall fun n => ?_)
  set c := ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)
  have hS : MeasurableSet {G : Fin n → Fin K → ℝ | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    measurableSet_le measurable_const ((((Finset.measurable_sum (f := fun i (G : Fin n → Fin K → ℝ) => f (G i))
      _ fun i _ => hf.continuous.measurable.comp (measurable_pi_apply i))).div_const _).sub_const _).abs
  have h1 : matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n - c|}
      = (matsLaw M n).map (gvarsT mat tr (xM σ φ ψ) n K) {G | ε ≤ |(∑ i, f (G i)) / n - c|} :=
    (Measure.map_apply (measurable_gvarsTM mat tr σ hX K) hS).symm
  beta_reduce
  rw [h1, resampleGen_law mat tr _ hX K, Measure.map_apply (measurable_resGen mat tr _ hX K) hS]
  simp only [Set.preimage_setOf_eq, resGenM_eq_rowmap]

/-- The moments of the earlier stages (b < K) converge in probability to the stored limit moments. -/
theorem netsorGenM_moments_lt (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) {b : ℕ} (hb : b < K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - pg (thetaStarG mat tr σ φ ψ K K) 4 b b|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp mat tr σ hφ hψ hND K le_rfl ⟨b, hb⟩ ⟨b, hb⟩ 4 ε hε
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

/-- The moment of the last stage (b = K, a function of all K G-vars and of the earlier moments) converges in
    probability. -/
theorem netsorGenM_moment_top (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) K
        - ∫ ξ, ψ K (fun c : Fin K => pg (thetaStarG mat tr σ φ ψ K K) 4 c c)
            (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0) := by
  intro ε hε
  have hX := meas_xM σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)
  have hθ := thetaHatGM_cvp mat tr σ hφ hψ hND K le_rfl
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

/-- **The moments of a NETSOR⊤+ program converge in probability** (every moment up to the last stage K): the
    limit of moment b is the Gaussian expectation of ψ_b at the earlier limit moments under the stage-b limit law
    of the G-vars. Under `NonDegenerateG … K`. -/
theorem netsorGenM_moments (K : ℕ) (hND : NonDegenerateG mat tr σ φ ψ K) {b : ℕ} (hb : b ≤ K) :
    ∀ ε > 0, Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
        - ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
            (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)|}) atTop (𝓝 0) := by
  rcases hb.lt_or_eq with h | rfl
  · have := netsorGenM_moments_lt mat tr σ hφ hψ K hND h
    rwa [momStar_eq mat tr σ φ ψ h] at this
  · exact netsorGenM_moment_top mat tr σ hφ hψ b hND

end Lim

end TensorEngine.Programs.GenX
