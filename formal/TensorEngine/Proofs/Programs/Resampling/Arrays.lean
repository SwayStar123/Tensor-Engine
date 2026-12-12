/- Parameter blocks and prefix Gram identities. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MRowBasic
import TensorEngine.Proofs.Programs.General.X.MRowLoc
import TensorEngine.Proofs.Programs.Kernel

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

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

/-- Product whose Gaussian expectation is the starred Gram entry at stage k. -/
def gramIntegrand (K k a b : ℕ) (η : Fin k → ℝ) : ℝ :=
  let θ := thetaStarG mat tr σ φ ψ K k
  let z := zG mat tr σ φ k θ η
  inpM σ φ θ k a z * inpM σ φ θ k b z

/-- Continuity of the Gram integrands before stage k. -/
def GramCont (K k : ℕ) : Prop :=
  ∀ j < k, ∀ a b, Continuous (gramIntegrand mat tr σ φ ψ K j a b)

section Lim

variable {φ} {ψ}
variable (hφ : JointPL φ) (hψ : JointPL ψ)
include hφ

lemma continuous_zGM {k : ℕ} (θ₀ : ParG k) : Continuous (zG mat tr σ φ k θ₀) :=
  continuous_pi fun j => (locPL_stGM mat tr σ φ hφ k θ₀ j 0).continuous_at₀

omit hφ in
/-- Later Gaussian coordinates do not change a Gram entry of the prefix. -/
lemma gramGM_stage_of_meas {K j k a b : ℕ} (hjk : j ≤ k) (ha : a ≤ j) (hb : b ≤ j)
    (hm : ∀ i < k, Measurable (gramIntegrand mat tr σ φ ψ K i a b)) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b =
      gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b := by
  induction k, hjk using Nat.le_induction with
  | base => rfl
  | succ k hjk ih =>
    refine Eq.trans ?_ (ih fun i hi => hm i (hi.trans (Nat.lt_succ_self k)))
    have hrest : restP (thetaStarG mat tr σ φ ψ K (k + 1)) = thetaStarG mat tr σ φ ψ K k :=
      restP_growP _ _
    have hθ : ∀ a' ≤ k, ∀ c < a', pg (thetaStarG mat tr σ φ ψ K (k + 1)) 4 c c =
        pg (thetaStarG mat tr σ φ ψ K k) 4 c c :=
      fun _ h c hc => pg_growP_old _ _ 4 (hc.trans_le h) (hc.trans_le h)
    have hfun : gramIntegrand mat tr σ φ ψ K (k + 1) a b =
        fun ξ => gramIntegrand mat tr σ φ ψ K k a b (Fin.init ξ) := by
      funext ξ
      simp only [gramIntegrand, inpM_init σ φ _ _ (hθ a (ha.trans hjk)) (ha.trans hjk),
        inpM_init σ φ _ _ (hθ b (hb.trans hjk)) (hb.trans hjk), init_zGM, hrest]
    change (∫ ξ, gramIntegrand mat tr σ φ ψ K (k + 1) a b ξ ∂stdPi (k + 1)) = _
    rw [hfun, ← integral_map (measurable_init k).aemeasurable
      (hm k (Nat.lt_succ_self k)).aestronglyMeasurable, stdPi_map_init]
    rfl

omit hφ in
lemma gramGM_stage_of_cont {K j k : ℕ} (hGC : GramCont mat tr σ φ ψ K k) (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j)
    (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b
      = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b :=
  gramGM_stage_of_meas mat tr σ hjk ha hb fun i hi => (hGC i hi a b).measurable

lemma gramCont_of_jointPL {K k : ℕ} : GramCont mat tr σ φ ψ K k := fun j _ a b =>
  (locPL_inp_zGM mat tr σ φ hφ _ a).continuous_at₀.mul (locPL_inp_zGM mat tr σ φ hφ _ b).continuous_at₀

lemma gramGM_stage {K j k : ℕ} (hjk : j ≤ k) {a b : ℕ} (ha : a ≤ j) (hb : b ≤ j) :
    gramG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) a b
      = gramG mat tr σ φ j (thetaStarG mat tr σ φ ψ K j) a b :=
  gramGM_stage_of_cont mat tr σ (gramCont_of_jointPL mat tr σ hφ) hjk ha hb

end Lim

end TensorEngine.Programs.GenX
