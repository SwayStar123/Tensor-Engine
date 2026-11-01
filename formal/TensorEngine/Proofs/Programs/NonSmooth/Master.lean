/- The master theorem for NETSOR⊤+ programs with piecewise pseudo-Lipschitz nonlinearities (relu', products with
   relu', steps of steps, ...): the empirical parameters, including the moments, converge in probability to the
   limit parameters (`thetaHatPW_cvp`), hence every pseudo-Lipschitz average of the G-vars and every moment
   converges (`netsorPW_master`, `netsorPW_moments`), under rank stability (`PivotsOK`, implied by `RankStableG`
   and `NonDegenerateG`) and the no-atom hypothesis `KinksOK`
   (every kink of every nonlinearity has no atom at 0 in the limit). (Copy of `Degenerate/Cvp.lean` with LocReg
   and `lln_param_reg` in place of LocPL and `lln_param`; exact resampling and the row-map identity are reused
   unchanged: they need measurability only. The copy can be removed by deriving the moment master theorem from
   the piecewise one: a jointly pseudo-Lipschitz φ is a piecewise expression without steps.) -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.NonSmooth.RowReg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}

/-! ### Measurability -/

lemma measurable_momF_pw (hψ : PWF eψ) {n a : ℕ} :
    ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF (pwFun eψ) G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have e : (fun G : Fin n → Fin a → ℝ => momF (pwFun eψ) G b) = fun G => if h : b ≤ a then
      (∑ i, pwFun eψ b (fun c : Fin b => momF (pwFun eψ) G c) (fun c => G i (Fin.castLE h c))) / n else 0 := by
    funext G
    rw [momF_eq]
  rw [e]
  by_cases h : b ≤ a
  · simp only [dif_pos h]
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => momF (pwFun eψ) G c) :=
      measurable_pi_iff.2 fun c => ih c c.isLt
    have hr : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => G i (Fin.castLE h c)) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp (measurable_pi_apply i)
    exact (measurable_pwFun_joint hψ b).comp (hm.prodMk hr)
  · simp only [dif_neg h]
    exact measurable_const

lemma meas_xM_pw (hφ : PWF eφ) (hψ : PWF eψ) : Meas (xM σ (pwFun eφ) (pwFun eψ)) := by
  intro n a
  rw [measurable_pi_iff]
  intro j
  have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun b : Fin a => momF (pwFun eψ) G b) :=
    measurable_pi_iff.2 fun b => measurable_momF_pw hψ b
  exact measurable_const.mul ((measurable_pwFun_joint hφ a).comp (hm.prodMk (measurable_pi_apply j)))

lemma measurable_inp_zG (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (a : ℕ) :
    Measurable fun ξ => inpM σ (pwFun eφ) θ k a (zG mat tr σ (pwFun eφ) k θ ξ) := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [dif_pos h]
    exact measurable_const.mul ((measurable_pwFun hφ a _).comp (measurable_pi_iff.2 fun c =>
      measurable_stG mat tr σ (pwFun eφ) (measurable_pwFun hφ) k θ _ 0))
  · simp only [dif_neg h]
    exact measurable_const

/-- E[f(ξ_(<k)) ξ_k] = 0 under N(0, I_(k+1)), f measurable. -/
lemma integral_init_mul_last_meas {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : Measurable f) :
    ∫ ξ, f (Fin.init ξ) * ξ (Fin.last k) ∂(stdPi (k + 1)) = 0 := by
  rw [← (Programs.measurePreserving_snocRow k).map_eq]
  have hc : Measurable fun ξ : Fin (k + 1) → ℝ => f (Fin.init ξ) * ξ (Fin.last k) :=
    (hf.comp (Programs.measurable_init k)).mul (measurable_pi_apply _)
  rw [integral_map (Programs.measurePreserving_snocRow k).measurable.aemeasurable hc.aestronglyMeasurable]
  simp only [Fin.init_snoc, Fin.snoc_last]
  rw [integral_prod_mul (f := f) (g := fun z : ℝ => z)]
  simp

/-! ### Stages of the limit -/

lemma gramPW_succ (hφ : PWF eφ) {K k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    gramG mat tr σ (pwFun eφ) (k + 1) (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) a b
      = gramG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a b := by
  unfold gramG
  set φ := pwFun eφ
  set ψ := pwFun eψ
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
  have hc : Measurable fun η => inpM σ φ (thetaStarG mat tr σ φ ψ K k) k a
        (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η)
      * inpM σ φ (thetaStarG mat tr σ φ ψ K k) k b (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) η) :=
    (measurable_inp_zG mat tr σ hφ _ a).mul (measurable_inp_zG mat tr σ hφ _ b)
  rw [← integral_map (Programs.measurable_init k).aemeasurable hc.aestronglyMeasurable, Programs.stdPi_map_init]

lemma gramPW_stage (hφ : PWF eφ) {K j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a b
      = gramG mat tr σ (pwFun eφ) j (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih => rw [gramPW_succ mat tr σ hφ (ha.trans hjk) (hb.trans hjk), ih]

/-- The no-atom condition of an expression evaluated at the limit point of instruction a, lifted to every later
    stage k ≥ a (marginals of the limit row map). -/
lemma kink_lift (hφ : PWF eφ) {K a : ℕ} {ex : PExpr (a + a)} (hex : ex.WF)
    (h0 : ex.NoKinkAtom (stdPi a) (limPt mat tr σ eφ eψ K a)) :
    ∀ k (h : a ≤ k), ex.NoKinkAtom (stdPi k)
      (ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a h) := by
  intro k h
  induction k, h using Nat.le_induction with
  | base =>
      have e : ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) a le_rfl
          = limPt mat tr σ eφ eψ K a := by
        funext ξ
        simp [ptAt, limPt]
      rw [e]
      exact h0
  | succ k hak ih =>
      have e : ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1)) a (hak.trans (Nat.le_succ k))
          = ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a hak ∘ fun e => Fin.init e := by
        funext e
        rw [Function.comp_apply, ptAt_restP mat tr σ _ a hak e]
        exact congrArg (fun θ => ptAt mat tr σ eφ θ a hak (Fin.init e))
          (show restP (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K (k + 1))
            = thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k from restP_growP _ _)
      rw [e]
      exact (PExpr.noKinkAtom_comp (Programs.measurable_init k) (Programs.stdPi_map_init k)
        (measurable_ptAt mat tr σ hφ _ a hak) ex hex).2 ih

lemma kinkAt_star (hφ : PWF eφ) {K : ℕ} (hKO : KinksOK mat tr σ eφ eψ K) {k : ℕ} (hk : k ≤ K) :
    KinkAt mat tr σ eφ k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) := fun a ha =>
  kink_lift mat tr σ hφ (hφ a) (hKO.1 a (lt_of_lt_of_le ha hk)) k ha.le

/-! ### The empirical pivot (law), for piecewise nonlinearities -/

lemma rowPivot_measure_pw (hφ : PWF eφ) (hψ : PWF eψ) {K k u n : ℕ} (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n k {E | cholRec (cls mat tr) (empGramM σ (pwFun eφ)
        (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E)
        (fun i => zG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E) (E i))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ (pwFun eφ) (pwFun eψ) n u Ws ≠ 0} := by
  have hX := meas_xM_pw σ hφ hψ
  set S : Set (Fin n → Fin k → ℝ) := {G | cholRec (cls mat tr) (empGram (xM σ (pwFun eφ) (pwFun eψ)) G) u u ≠ 0}
    with hS
  have hSm : MeasurableSet S := by
    refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
    refine measurable_cholRec (cls mat tr)
      (Γ := fun G : Fin n → Fin k → ℝ => empGram (xM σ (pwFun eφ) (pwFun eψ)) G) (fun a b => ?_) u u
    show Measurable fun G : Fin n → Fin k → ℝ =>
      ip (xin (xM σ (pwFun eφ) (pwFun eψ)) G a) (xin (xM σ (pwFun eφ) (pwFun eψ)) G b)
    unfold ip
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
      ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
  have hset : {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ (pwFun eφ)
      (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E)
      (fun i => zG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E) (E i))) u u ≠ 0}
      = resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) k ⁻¹' S := by
    ext E
    have hinv := rowInv_all mat tr σ (pwFun eφ) (pwFun eψ) (n := n) (K := K) k hk E
    simp only [Set.mem_setOf_eq, Set.mem_preimage, hS]
    rw [empGramM_eq σ (pwFun eφ) (pwFun eψ) _ _ hinv.2.2.2.2.2.2, hinv.1]
  rw [hset, ← Measure.map_apply (measurable_resGen mat tr _ hX k) hSm, ← resampleGen_law mat tr _ hX k,
    Measure.map_apply (measurable_gvarsTM mat tr σ hX k) hSm]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, hS, Set.mem_setOf_eq]
  rw [empPivot_stage mat tr σ (pwFun eφ) (pwFun eψ) hu Ws]

lemma rowPivot_measure_init_pw (hφ : PWF eφ) (hψ : PWF eψ) {K k u n : ℕ} (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr) (empGramM σ (pwFun eφ)
        (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E))
        (fun i => zG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E))
          (Fin.init (E i)))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ (pwFun eφ) (pwFun eψ) n u Ws ≠ 0} := by
  have hX := meas_xM_pw σ hφ hψ
  set A : Set (Fin n → Fin k → ℝ) := {E | cholRec (cls mat tr) (empGramM σ (pwFun eφ)
      (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E)
      (fun i => zG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E) (E i))) u u ≠ 0} with hA
  have hset : {E : Fin n → Fin (k + 1) → ℝ | cholRec (cls mat tr) (empGramM σ (pwFun eφ)
      (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E))
      (fun i => zG mat tr σ (pwFun eφ) k (thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k (initCol E))
        (Fin.init (E i)))) u u ≠ 0} = initCol ⁻¹' A := rfl
  have hmeas : MeasurableSet A := by
    set S : Set (Fin n → Fin k → ℝ) := {G | cholRec (cls mat tr) (empGram (xM σ (pwFun eφ) (pwFun eψ)) G) u u ≠ 0}
      with hS
    have hSm : MeasurableSet S := by
      refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
      refine measurable_cholRec (cls mat tr)
        (Γ := fun G : Fin n → Fin k → ℝ => empGram (xM σ (pwFun eφ) (pwFun eψ)) G) (fun a b => ?_) u u
      show Measurable fun G : Fin n → Fin k → ℝ =>
        ip (xin (xM σ (pwFun eφ) (pwFun eψ)) G a) (xin (xM σ (pwFun eφ) (pwFun eψ)) G b)
      unfold ip
      refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
      exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
        ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
    have hset' : A = resGen mat tr (xM σ (pwFun eφ) (pwFun eψ)) k ⁻¹' S := by
      ext E
      have hinv := rowInv_all mat tr σ (pwFun eφ) (pwFun eψ) (n := n) (K := K) k hk E
      simp only [hA, Set.mem_setOf_eq, Set.mem_preimage, hS]
      rw [empGramM_eq σ (pwFun eφ) (pwFun eψ) _ _ hinv.2.2.2.2.2.2, hinv.1]
    rw [hset']
    exact (measurable_resGen mat tr _ hX k) hSm
  rw [hset, ← Measure.map_apply (measurable_initCol n k) hmeas, weightLaw_map_initCol]
  exact rowPivot_measure_pw mat tr σ hφ hψ hk hu

/-! ### Convergence of the parameters -/

variable (hφ : PWF eφ) (hψ : PWF eψ)
include hφ hψ

set_option maxHeartbeats 4000000 in
/-- **Convergence of the parameters, including the moments**, for piecewise nonlinearities. Under
    `PivotsOK … K k0` (the pivots before k0; implied by `RankStableG`, hence by `NonDegenerateG`) and
    `KinksOK … K`, every empirical parameter up to stage min(K, k0) converges in probability to the limit
    parameter. -/
theorem thetaHatPW_cvp {K k0 : ℕ} (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K k0)
    (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ k, k ≤ K → k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E s t q)
      (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k s t q)
  | 0, _, _, s, _, _ => s.elim0
  | k + 1, hk, hk0, s, t, q => by
      have ih := thetaHatPW_cvp hOK hKO k (Nat.le_of_succ_le hk) (Nat.le_of_succ_le hk0)
      have hkK : k < K := Nat.lt_of_succ_le hk
      set φ := pwFun eφ with hφdef
      set ψ := pwFun eψ with hψdef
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
      have hK : KinkAt mat tr σ eφ k θs := kinkAt_star mat tr σ hφ hKO hkK.le
      -- averages over the rows at stage k
      have avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocReg F θs →
          CvP (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
            (∫ ξ, F θs ξ ∂(stdPi k)) := by
        intro F hF
        exact tr' (X := fun n E' => (∑ i, F (thetaHatG mat tr σ φ ψ K k E') (E' i)) / n)
          (lln_param_reg hF (fun n E => thetaHatG mat tr σ φ ψ K k E) hθk)
      have hP := fun q s t => locReg_pgM (m := k) θs q s t
      have hS := locReg_stGM mat tr σ hφ k θs hK
      have hev : ∀ s, LocReg (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) θs := fun s => locReg_eg s
      have hzG : ∀ a, LocReg (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θs := fun a =>
        locReg_inp_zGM mat tr σ hφ θs hK a fun h =>
          kink_lift mat tr σ hφ (hφ a) (hKO.1 a (lt_of_le_of_lt h hkK)) k h
      -- the Gram matrix and the Cholesky row
      have hΓ : ∀ a b, CvP (fun n => Limits.weightLaw n (k + 1))
          (fun n E => empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
            (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) a b)
          (gramG mat tr σ φ k θs a b) := fun a b =>
        avg_k (F := fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e) * inpM σ φ θ k b (zG mat tr σ φ k θ e))
          ((hzG a).mul (hzG b))
      have hpivOK : ∀ u ≤ k, (∃ j, u < j ∧ j < K ∧ mat u = mat j) →
          cholRec (cls mat tr) (gramG mat tr σ φ k θs) u u ≠ 0 ∨
          Tendsto (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
            (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
              (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0})
            atTop (𝓝 0) := by
        intro u hu ⟨j, huj, hjK, hm⟩
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramPW_stage mat tr σ hφ hu hc hd) u]
        rcases hOK u j huj hjK (lt_of_le_of_lt hu (Nat.lt_of_succ_le hk0)) hm with h | h
        · exact Or.inl h
        · refine Or.inr ?_
          have hm' := fun n => rowPivot_measure_init_pw (n := n) mat tr σ hφ hψ hkK.le hu
          simp only [← hφdef, ← hψdef] at hm'
          simp_rw [hm']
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
            have hSi : ∀ (s : Fin k) (q : Fin 2), LocReg (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
                stG mat tr σ φ k θ (Fin.init e) s q) θs := fun s q =>
              (hS s q).comp_map (g := id) rfl (fun a b => le_rfl)
                (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (Programs.measurable_init k)
                (fun a => Programs.norm_init_le a) (Programs.stdPi_map_init k)
            have hF : LocReg (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
                sg (stG mat tr σ φ k θ (Fin.init e)) 1 t * e (Fin.last k)) θs :=
              (locReg_sg hSi 1 t).mul (LocReg.of_pl (pseudoLipschitz_coord _))
            have hcf : Measurable fun u => sg (stG mat tr σ φ k θs u) 1 t := (locReg_sg hS 1 t).1
            have h := lln_param_reg hF (fun n E => thetaHatG mat tr σ φ ψ K k (initCol E)) hθk1
            rw [integral_init_mul_last_meas hcf] at h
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
            have hA : LocReg (fun (θ : ParG k) (e : Fin k → ℝ) => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t) θs :=
              locReg_aRow mat tr (P := id) hP hS hev t
            refine (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
              * inpM σ φ θ k k (zG mat tr σ φ k θ e)) (hA.mul (hzG k))).sub
              (CvP.finset_sum _ fun u _ => ?_)
            by_cases hu : cls mat tr u = cls mat tr k
            · simp only [hu, if_true]
              exact (hL u).mul (avg_k (F := fun θ e => aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t
                * sg (stG mat tr σ φ k θ e) 1 u) (hA.mul (locReg_sg hS 1 u)))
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
              (locReg_mom_zGM mat tr σ hφ hψ θs hK (hKO.2 k hkK.le))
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

end TensorEngine.Programs.GenX.NonSmooth
