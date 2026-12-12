/- Borel input maps, invariant Gram entries and regularity on longer prefixes. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.Cvp
import TensorEngine.Proofs.Programs.NonSmooth.RowReg

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)

/-! ### Measurability -/

lemma meas_xM_A {φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ}
    (hφ : ∀ a, Measurable (stacked (φ a))) (hψ : ∀ b, Measurable (stacked (ψ b))) :
    Meas (xM σ φ ψ) :=
  meas_xM_of_meas σ (fun a => measurable_of_stacked_joint (hφ a))
    (fun a => measurable_of_stacked_joint (hψ a))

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

/-! ### Piecewise corollaries -/

variable {eφ eψ : (a : ℕ) → PExpr (a + a)}

lemma meas_xM_pw (hφ : PWF eφ) (hψ : PWF eψ) : Meas (xM σ (pwFun eφ) (pwFun eψ)) :=
  meas_xM_A σ
    (fun a => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eφ a) (hφ a))
    (fun b => by
      rw [stacked_pwFun]
      exact PExpr.measurable_eval (eψ b) (hψ b))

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


end TensorEngine.Programs.GenX.NonSmooth
