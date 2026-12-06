/- Observables of the original layout used by the ReLU claims. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.BatchLimit.InvStep
import TensorEngine.Proofs.Programs.Degenerate.FrozenDefs

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX
open Limits (PseudoLipschitz)

namespace Cfg

variable (c : Cfg)

/-- The limit of the average (1/n) Σ_i f(g^0_i, ..., g^(K-1)_i): the Gaussian expectation of f over the limit row map. -/
def avgLim (f : (Fin c.K → ℝ) → ℝ) : ℝ :=
  ∫ ξ, f (zG c.tMat c.tTr (fun _ => 1) c.tPhi c.K
    (thetaStarG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K c.K) ξ) ∂(stdPi c.K)

/-- The limit m*_b of the moment b of the program (the output f_s at b = outIdx s). -/
def momLim (b : ℕ) : ℝ := momStar c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K b

/-- The empirical average of f over the n rows of the program's array. -/
def avgEmp {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) (f : (Fin c.K → ℝ) → ℝ) : ℝ := (∑ i, f (c.tG Ws i)) / n

variable {c}

/-- The executed outputs converge when the program's moments do: the output is a moment (`tState_out`). -/
lemma out_of_moments (hm : ∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) := fun ε hε => by
  have hk : c.outIdx (t * c.P + b) < c.K := c.outIdx_lt_K (c.sub_lt_nb ht hb)
  refine (hm _ hk.le ε hε).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_ofPred_eq]
  rw [(c.tState_out Ws ht hb).1]

end Cfg

namespace Cfg

variable (c : Cfg)

/-- The limit row at the horizon K: the limit row map Z = `zG K θ*` at ξ ~ N(0, I_K). -/
def zRow (ξ : Fin c.K → ℝ) : Fin c.K → ℝ :=
  zG c.tMat c.tTr (fun _ => 1) c.tPhi c.K (thetaStarG c.tMat c.tTr (fun _ => 1) c.tPhi c.tPsi c.K c.K) ξ

/-- The limit moments, by index (0 beyond K). -/
def mStar : ℕ → ℝ := eg fun b : Fin c.K => c.momLim b

variable {c}

lemma bS_lt_K {s : ℕ} (hs : s < c.nb) : c.bS s < c.K := by
  have := c.idx_lt_K (p := 0) (by unfold bsz; omega) hs
  unfold bS
  omega

lemma h1F_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.h1F (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.h1F (c.tRw Ws i) (c.tMo Ws) s :=
  c.h1F_congr2 _ _ _ _ s hs (fun _ _ => rfl) (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (bS_lt_K hs)))

lemma h2F_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.h2F (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.h2F (c.tRw Ws i) (c.tMo Ws) s :=
  (c.h2F_congr2 _ _ _ _ s hs (fun _ _ => rfl)
    (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (c.fIdx_lt_K hs)))).1

lemma vF_tMo_eq {n : ℕ} (Ws : Idx (c.K + 1) n → ℝ) {s : ℕ} (hs : s < c.nb) (i : Fin n) :
    c.vF (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) s = c.vF (c.tRw Ws i) (c.tMo Ws) s :=
  (c.h2F_congr2 _ _ _ _ s hs (fun _ _ => rfl)
    (fun b hb => eg_mom (fun b => momF c.tPsi (c.tG Ws) b) (hb.trans (c.fIdx_lt_K hs)))).2

/-- Averages of φ of a trained quantity X converge when those of φ(Q) at the executed rows and the empirical moments
    do, X being Q at the executed rows and moments (`tState_out`). -/
lemma trained_congr {φ : ℝ → ℝ} {Q : (ℕ → ℝ) → (ℕ → ℝ) → ℝ} {X : (n : ℕ) → (Idx (c.K + 1) n → ℝ) → Fin n → ℝ} {L : ℝ}
    (hX : ∀ n Ws i, X n Ws i = Q (c.tRw Ws i) (c.tMo Ws))
    (hQ : ∀ n (Ws : Idx (c.K + 1) n → ℝ) i,
      Q (c.tRw Ws i) (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b) = Q (c.tRw Ws i) (c.tMo Ws))
    (h : ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (Q (c.tRw Ws i)
        (eg fun b : Fin c.K => momF c.tPsi (c.tG Ws) b))) / n - L|}) atTop (𝓝 0)) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |(∑ i, φ (X n Ws i)) / n - L|}) atTop (𝓝 0) :=
  fun ε hε => (h ε hε).congr' (Eventually.of_forall fun n => by
    congr 1
    ext Ws
    simp only [Set.mem_ofPred_eq, hX, hQ])

end Cfg

end TensorEngine.BatchLimit
