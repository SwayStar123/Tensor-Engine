/- Convergence in probability of the empirical parameters (`thetaHatA_cvp`, `thetaHatPW_cvp`) for NETSOR⊤+
   programs in class 𝒜 (in particular piecewise pseudo-Lipschitz programs): under rank stability (`PivotsOK`,
   implied by `RankStableG` and `NonDegenerateG`) and `ClassA` (or `KinksOK`), every empirical parameter up to
   stage min(K, k0), including the moments, converges in probability to the limit parameter. Exact resampling and
   the row-map identity are reused unchanged (they need measurability only). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.NonSmooth.RegLLN
import TensorEngine.Proofs.Programs.NonSmooth.RowReg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-! ### Measurability -/

lemma measurable_momF_A {ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hψ : ∀ b, Measurable (stacked (ψ b))) {n a : ℕ} :
    ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have e : (fun G : Fin n → Fin a → ℝ => momF ψ G b) = fun G => if h : b ≤ a then
      (∑ i, ψ b (fun c : Fin b => momF ψ G c) (fun c => G i (Fin.castLE h c))) / n else 0 := by
    funext G
    rw [momF_eq]
  rw [e]
  by_cases h : b ≤ a
  · simp only [dif_pos h]
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => momF ψ G c) :=
      measurable_pi_iff.2 fun c => ih c c.isLt
    have hr : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => G i (Fin.castLE h c)) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp (measurable_pi_apply i)
    exact (measurable_of_stacked_joint (hψ b)).comp (hm.prodMk hr)
  · simp only [dif_neg h]
    exact measurable_const

lemma meas_xM_A {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) :
    Meas (xM σ φ ψ) := by
  intro n a
  rw [measurable_pi_iff]
  intro j
  have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun b : Fin a => momF ψ G b) :=
    measurable_pi_iff.2 fun b => measurable_momF_A hψ b
  exact measurable_const.mul ((measurable_of_stacked_joint (hφ a)).comp (hm.prodMk (measurable_pi_apply j)))

lemma measurable_inp_zGA {φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) {k : ℕ} (θ : ParG k) (a : ℕ) :
    Measurable fun ξ => inpM σ φ θ k a (zG mat tr σ φ k θ ξ) := by
  unfold inpM
  by_cases h : a ≤ k
  · simp only [dif_pos h]
    exact measurable_const.mul ((measurable_of_stacked_right (hφ a) _).comp (measurable_pi_iff.2 fun _ =>
      measurable_stG mat tr σ φ (fun b m => measurable_of_stacked_right (hφ b) m) k θ _ 0))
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

lemma gramA_succ {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    {K k a b : ℕ} (ha : a ≤ k) (hb : b ≤ k) :
    gramG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) a b
      = gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b := by
  unfold gramG
  have hrest : restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k := restP_growP _ _
  have hθ : ∀ a' ≤ k, ∀ c < a', pg (thetaStarG mat tr σ φ ψ K (k + 1)) 4 c c
      = pg (thetaStarG mat tr σ φ ψ K k) 4 c c :=
    fun _ ha' c hc => pg_growP_old _ _ 4 (lt_of_lt_of_le hc ha') (lt_of_lt_of_le hc ha')
  have hfun : ∀ ξ : Fin (k + 1) → ℝ,
      inpM σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) (k + 1) a
          (zG mat tr σ φ (k + 1) (thetaStarG mat tr σ φ ψ K (k + 1)) ξ)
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
    (measurable_inp_zGA mat tr σ hφ _ a).mul (measurable_inp_zGA mat tr σ hφ _ b)
  rw [← integral_map (Programs.measurable_init k).aemeasurable hc.aestronglyMeasurable, Programs.stdPi_map_init]

lemma gramA_stage {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hφ : ∀ a, Measurable (stacked (φ a)))
    {K j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b
      = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih => rw [gramA_succ mat tr σ hφ (ha.trans hjk) (hb.trans hjk), ih]

/-- `RegAt` at the stage-a limit point transfers to every later stage k ≥ a (marginals of the limit row map). -/
lemma regAt_lift {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K a : ℕ} {f : (Fin (a + a) → ℝ) → ℝ} :
    ∀ k (h : a ≤ k), RegAt f (ptAtA mat tr σ φ (thetaStarG mat tr σ φ ψ K k) a h) ↔
      RegAt f (limPtA mat tr σ φ ψ K a) := by
  intro k h
  induction k, h using Nat.le_induction with
  | base =>
      have e : ptAtA mat tr σ φ (thetaStarG mat tr σ φ ψ K a) a le_rfl = limPtA mat tr σ φ ψ K a := by
        funext ξ
        simp [ptAtA, limPtA]
      rw [e]
  | succ k hak ih =>
      have e : ptAtA mat tr σ φ (thetaStarG mat tr σ φ ψ K (k + 1)) a (hak.trans (Nat.le_succ k))
          = ptAtA mat tr σ φ (thetaStarG mat tr σ φ ψ K k) a hak ∘ fun e => Fin.init e := by
        funext e
        rw [Function.comp_apply, ptAtA_restP mat tr σ _ a hak e]
        exact congrArg (fun θ => ptAtA mat tr σ φ θ a hak (Fin.init e))
          (show restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k from restP_growP _ _)
      rw [e]
      exact (and_congr Iff.rfl (ae_init_iff (P := fun η => ContinuousAt f
        (ptAtA mat tr σ φ (thetaStarG mat tr σ φ ψ K k) a hak η)))).trans ih

lemma contAt_star {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K : ℕ} (hA : ClassA mat tr σ φ ψ K)
    {k : ℕ} (hk : k ≤ K) : ContAt mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) := fun a ha =>
  (regAt_lift mat tr σ k ha.le).2 (hA.2.2.1 a (lt_of_lt_of_le ha hk))

/-! ### The empirical pivot (law) -/

private lemma rowPivot_preimage_A {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) {K k u n : ℕ} (hk : k ≤ K) :
    MeasurableSet {G : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGram (xM σ φ ψ) G) u u ≠ 0} ∧
    {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0}
      = resGen mat tr (xM σ φ ψ) k ⁻¹'
        {G : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGram (xM σ φ ψ) G) u u ≠ 0} := by
  have hX := meas_xM_A σ hφ hψ
  refine ⟨?_, ?_⟩
  · refine (measurableSet_singleton (0 : ℝ)).compl.preimage ?_
    refine measurable_cholRec (cls mat tr) (Γ := fun G : Fin n → Fin k → ℝ => empGram (xM σ φ ψ) G)
      (fun a b => ?_) u u
    show Measurable fun G : Fin n → Fin k → ℝ => ip (xin (xM σ φ ψ) G a) (xin (xM σ φ ψ) G b)
    unfold ip
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id a)).mul
      ((measurable_pi_apply i).comp (measurable_xin_of hX measurable_id b))
  · ext E
    have hinv := rowInv_all mat tr σ φ ψ (n := n) (K := K) k hk E
    simp only [Set.mem_setOf_eq, Set.mem_preimage]
    rw [empGramM_eq σ φ ψ _ _ hinv.2.2.2.2.2.2, hinv.1]

lemma rowPivot_measure_A {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) {K k u n : ℕ}
    (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n k {E | cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0} := by
  have hX := meas_xM_A σ hφ hψ
  obtain ⟨hSm, hset⟩ := rowPivot_preimage_A mat tr σ hφ hψ (n := n) (u := u) hk
  rw [hset, ← Measure.map_apply (measurable_resGen mat tr _ hX k) hSm, ← resampleGen_law mat tr _ hX k,
    Measure.map_apply (measurable_gvarsTM mat tr σ hX k) hSm]
  congr 1
  ext Ws
  simp only [Set.mem_preimage, Set.mem_setOf_eq]
  rw [empPivot_stage mat tr σ φ ψ hu Ws]

lemma rowPivot_measure_init_A {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) {K k u n : ℕ}
    (hk : k ≤ K) (hu : u ≤ k) :
    Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr) (empGramM σ φ
        (thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}
      = matsLaw M n {Ws | empPivot mat tr σ φ ψ n u Ws ≠ 0} := by
  have hX := meas_xM_A σ hφ hψ
  obtain ⟨hSm, hset'⟩ := rowPivot_preimage_A mat tr σ hφ hψ (n := n) (u := u) hk
  have hmeas : MeasurableSet {E : Fin n → Fin k → ℝ | cholRec (cls mat tr)
      (empGramM σ φ (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0} := by
    rw [hset']
    exact (measurable_resGen mat tr _ hX k) hSm
  have hset : {E : Fin n → Fin (k + 1) → ℝ | cholRec (cls mat tr) (empGramM σ φ
      (thetaHatG mat tr σ φ ψ K k (initCol E))
      (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0}
      = initCol ⁻¹' {E : Fin n → Fin k → ℝ | cholRec (cls mat tr) (empGramM σ φ
        (thetaHatG mat tr σ φ ψ K k E)
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k E) (E i))) u u ≠ 0} := rfl
  rw [hset, ← Measure.map_apply (measurable_initCol n k) hmeas, weightLaw_map_initCol]
  exact rowPivot_measure_A mat tr σ hφ hψ hk hu

/-! ### Convergence of the parameters -/

private lemma cvp_newRow_h {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k : ℕ}
    (hθk1 : ∀ δ > 0, Tendsto (fun n => Limits.weightLaw n (k + 1)
      {E | δ ≤ ‖thetaHatG mat tr σ φ ψ K k (initCol E) - thetaStarG mat tr σ φ ψ K k‖}) atTop (𝓝 0))
    (hS : ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ φ k θ e s q) (thetaStarG mat tr σ φ ψ K k))
    (t : Fin (k + 1)) :
    CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t 1)
      (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t 1) := by
  set θs := thetaStarG mat tr σ φ ψ K k
  show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
      (∑ i, sg (stG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) 1 t
        * E i (Fin.last k)) / n else 0) 0
  by_cases hc : cls mat tr t = oppClass mat tr k
  · simp only [hc, if_true]
    have hSi : ∀ (s : Fin k) (q : Fin 2), LocReg (fun (θ : ParG k) (e : Fin (k + 1) → ℝ) =>
        stG mat tr σ φ k θ (Fin.init e) s q) θs := fun s q =>
      (hS s q).comp_map (g := id) rfl (fun _ _ => le_rfl)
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

private lemma cvp_newRow_c {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k : ℕ}
    (avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocReg F (thetaStarG mat tr σ φ ψ K k) →
      CvP (fun n => Limits.weightLaw n (k + 1))
        (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
        (∫ ξ, F (thetaStarG mat tr σ φ ψ K k) ξ ∂(stdPi k)))
    (hP : ∀ q s t, LocReg (fun (θ : ParG k) (_ : Fin k → ℝ) => pg θ q s t) (thetaStarG mat tr σ φ ψ K k))
    (hS : ∀ (s : Fin k) (q : Fin 2),
      LocReg (fun θ e => stG mat tr σ φ k θ e s q) (thetaStarG mat tr σ φ ψ K k))
    (hev : ∀ s, LocReg (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) (thetaStarG mat tr σ φ ψ K k))
    (hzG : ∀ a, LocReg (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) (thetaStarG mat tr σ φ ψ K k))
    (hL : ∀ t : ℕ, CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k t)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t))
    (t : Fin (k + 1)) :
    CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t 2)
      (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t 2) := by
  set θs := thetaStarG mat tr σ φ ψ K k
  show CvP _ (fun n E => if cls mat tr t = oppClass mat tr k then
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
    have hA : LocReg (fun (θ : ParG k) (e : Fin k → ℝ) =>
        aRow mat tr θ (stG mat tr σ φ k θ e) (eg e) t) θs :=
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

private lemma cvp_newRow_lam {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k : ℕ}
    (hL : ∀ t : ℕ, CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => cholRec (cls mat tr) (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
        (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) k t)
      (cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) k t))
    (hpivOK : ∀ u ≤ k, (∃ j, u < j ∧ j < K ∧ mat u = mat j) →
      cholRec (cls mat tr) (gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) u u ≠ 0 ∨
      Tendsto (fun n => Limits.weightLaw n (k + 1) {E | cholRec (cls mat tr)
        (empGramM σ φ (thetaHatG mat tr σ φ ψ K k (initCol E))
          (fun i => zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) u u ≠ 0})
        atTop (𝓝 0))
    (t : Fin (k + 1)) :
    CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t 3)
      (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t 3) := by
  show CvP _ (fun n E => if (t : ℕ) = k ∧ usedLater mat K k then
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

private lemma cvp_newRow_mom {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k : ℕ}
    (avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocReg F (thetaStarG mat tr σ φ ψ K k) →
      CvP (fun n => Limits.weightLaw n (k + 1))
        (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
        (∫ ξ, F (thetaStarG mat tr σ φ ψ K k) ξ ∂(stdPi k)))
    (hmom : LocReg (fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e))
      (thetaStarG mat tr σ φ ψ K k))
    (t : Fin (k + 1)) :
    CvP (fun n => Limits.weightLaw n (k + 1))
      (fun n E => newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t 4)
      (newRowStar mat tr σ φ ψ K k (thetaStarG mat tr σ φ ψ K k) t 4) := by
  show CvP _ (fun n E => if (t : ℕ) = k then
      (∑ i, ψ k (fun b : Fin k => pg (thetaHatG mat tr σ φ ψ K k (initCol E)) 4 b b)
        (zG mat tr σ φ k (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i)))) / n
      else 0) _
  by_cases hu : (t : ℕ) = k
  · simp only [newRowStar, hu, if_true]
    exact avg_k (F := fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e)) hmom
  · simp only [newRowStar, hu, if_false]
    exact CvP.const 0

/-- **Convergence of the parameters, including the moments**, for class-𝒜 programs. Under `PivotsOK … K k0`
    (implied by `RankStableG`, hence by `NonDegenerateG`) and `ClassA … K`, every empirical parameter up to stage
    min(K, k0) converges in probability to the limit parameter. -/
theorem thetaHatA_cvp {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} {K k0 : ℕ}
    (hOK : PivotsOK mat tr σ φ ψ K k0) (hA : ClassA mat tr σ φ ψ K) :
    ∀ k, k ≤ K → k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ φ ψ K k E s t q)
      (thetaStarG mat tr σ φ ψ K k s t q)
  | 0, _, _, s, _, _ => s.elim0
  | k + 1, hk, hk0, s, t, q => by
      have ih := thetaHatA_cvp hOK hA k (Nat.le_of_succ_le hk) (Nat.le_of_succ_le hk0)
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
      set θs := thetaStarG mat tr σ φ ψ K k
      have hC : ContAt mat tr σ φ k θs := contAt_star mat tr σ hA hkK.le
      have avg_k : ∀ {F : ParG k → (Fin k → ℝ) → ℝ}, LocReg F θs →
          CvP (fun n => Limits.weightLaw n (k + 1))
            (fun n E => (∑ i, F (thetaHatG mat tr σ φ ψ K k (initCol E)) (Fin.init (E i))) / n)
            (∫ ξ, F θs ξ ∂(stdPi k)) := fun {F} hF =>
        tr' (X := fun n E' => (∑ i, F (thetaHatG mat tr σ φ ψ K k E') (E' i)) / n)
          (lln_param_reg hF (fun n E => thetaHatG mat tr σ φ ψ K k E) hθk)
      have hP := fun q s t => locReg_pgM (m := k) θs q s t
      have hS := locReg_stGA mat tr σ hA.1 k θs hC
      have hev : ∀ s, LocReg (fun (_ : ParG k) (e : Fin k → ℝ) => eg e s) θs := fun s => locReg_eg s
      have hzG : ∀ a, LocReg (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θs := fun a =>
        locReg_inp_zGA mat tr σ hA.1 θs hC a fun h =>
          (regAt_lift mat tr σ k h).2 (hA.2.2.1 a (lt_of_le_of_lt h hkK))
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
        rw [cholRec_congr (cls mat tr) u (fun c d hc hd => gramA_stage mat tr σ hA.1 hu hc hd) u]
        rcases hOK u j huj hjK (lt_of_le_of_lt hu (Nat.lt_of_succ_le hk0)) hm with h | h
        · exact Or.inl h
        · refine Or.inr ?_
          have hm' := fun n => rowPivot_measure_init_A (n := n) mat tr σ hA.1 hA.2.1 hkK.le hu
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
      · have e1 : ∀ n (E : Fin n → Fin (k + 1) → ℝ), thetaHatG mat tr σ φ ψ K (k + 1) E (Fin.last k) t q
            = newRowHat mat tr σ φ ψ K k (thetaHatG mat tr σ φ ψ K k (initCol E)) E t q := fun _ _ =>
          growP_lastM _ _ t q
        have e2 : thetaStarG mat tr σ φ ψ K (k + 1) (Fin.last k) t q = newRowStar mat tr σ φ ψ K k θs t q :=
          growP_lastM _ _ t q
        refine CvP.congr (fun n E => (e1 n E).symm) ?_
        rw [e2]
        fin_cases q
        · exact hL t
        · exact cvp_newRow_h mat tr σ hθk1 hS t
        · exact cvp_newRow_c mat tr σ avg_k hP hS hev hzG hL t
        · exact cvp_newRow_lam mat tr σ hL hpivOK t
        · exact cvp_newRow_mom mat tr σ avg_k
            (locReg_mom_zGA mat tr σ hA.1 hA.2.1 θs hC (hA.2.2.2 k hkK.le)) t
      · refine Fin.lastCases ?_ (fun t' => ?_) t
        · refine CvP.congr (fun n E => (growP_padM _ _ s' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.last k) q = 0 from growP_padM _ _ s' q]
          exact CvP.const 0
        · refine CvP.congr (fun n E => (growP_oldM _ _ s' t' q).symm) ?_
          rw [show thetaStarG mat tr σ φ ψ K (k + 1) (Fin.castSucc s') (Fin.castSucc t') q = θs s' t' q from
            growP_oldM _ _ s' t' q]
          exact tr' (X := fun n E' => thetaHatG mat tr σ φ ψ K k E' s' t' q) (ih s' t' q)

/-! ### Piecewise corollaries -/

variable {eφ eψ : (a : ℕ) → PExpr (a + a)}

lemma measurable_momF_pw (hψ : PWF eψ) {n a : ℕ} :
    ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF (pwFun eψ) G b :=
  measurable_momF_A fun b => by
    rw [stacked_pwFun]
    exact PExpr.measurable_eval (eψ b) (hψ b)

lemma meas_xM_pw (hφ : PWF eφ) (hψ : PWF eψ) : Meas (xM σ (pwFun eφ) (pwFun eψ)) :=
  meas_xM_A σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a))
    (fun b => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eψ b) (hψ b))

lemma measurable_inp_zG (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (a : ℕ) :
    Measurable fun ξ => inpM σ (pwFun eφ) θ k a (zG mat tr σ (pwFun eφ) k θ ξ) :=
  measurable_inp_zGA mat tr σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a)) θ a

lemma gramPW_stage (hφ : PWF eφ) {K j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ (pwFun eφ) k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a b
      = gramG mat tr σ (pwFun eφ) j (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K j) a b :=
  gramA_stage mat tr σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a)) hjk ha hb

/-- The no-atom condition of an expression evaluated at the limit point of instruction a is the same at every later
    stage k ≥ a (marginals of the limit row map). -/
lemma kink_lift (hφ : PWF eφ) {K a : ℕ} {ex : PExpr (a + a)} (hex : ex.WF) :
    ∀ k (h : a ≤ k), ex.NoKinkAtom (stdPi k)
      (ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) a h)
      ↔ ex.NoKinkAtom (stdPi a) (limPt mat tr σ eφ eψ K a) := by
  intro k h
  induction k, h using Nat.le_induction with
  | base =>
      have e : ptAt mat tr σ eφ (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K a) a le_rfl
          = limPt mat tr σ eφ eψ K a := by
        funext ξ
        simp [ptAt, limPt]
      rw [e]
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
        (measurable_ptAt mat tr σ hφ _ a hak) ex hex).trans ih

lemma kinkAt_star (hφ : PWF eφ) {K : ℕ} (hKO : KinksOK mat tr σ eφ eψ K) {k : ℕ} (hk : k ≤ K) :
    KinkAt mat tr σ eφ k (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k) := fun a ha =>
  (kink_lift mat tr σ hφ (hφ a) k ha.le).2 (hKO.1 a (lt_of_lt_of_le ha hk))

/-- **Convergence of the parameters, including the moments**, for piecewise nonlinearities (corollary of
    `thetaHatA_cvp`). -/
theorem thetaHatPW_cvp (hφ : PWF eφ) (hψ : PWF eψ) {K k0 : ℕ}
    (hOK : PivotsOK mat tr σ (pwFun eφ) (pwFun eψ) K k0) (hKO : KinksOK mat tr σ eφ eψ K) :
    ∀ k, k ≤ K → k ≤ k0 → ∀ s t q, CvP (fun n => Limits.weightLaw n k)
      (fun n E => thetaHatG mat tr σ (pwFun eφ) (pwFun eψ) K k E s t q)
      (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K k s t q) :=
  thetaHatA_cvp mat tr σ hOK (classA_of_pw mat tr σ hφ hψ hKO)

end TensorEngine.Programs.GenX.NonSmooth
