/- The batch program's limit with no nondegeneracy hypothesis: `netsorGenM_master_frozen` applied to the batch
   program (`limit_free`), and the executed network's outputs along training (`exec_out_limit_free`). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.BatchLimit.InvStep
import TensorEngine.Proofs.BatchLimit.Stab
import TensorEngine.Proofs.Programs.Degenerate.Frozen

open Filter Topology

noncomputable section

namespace TensorEngine.BatchLimit

open TensorEngine.Programs
open TensorEngine.Programs.GenX (xM momF gvarsT zG thetaStarG momStar Lip)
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

/-- **T batch SGD steps of the MLP: the limit without nondegeneracy hypotheses.** -/
theorem limit_free {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
    (hl : ∀ b, Lip (c.dl b)) :
    (∀ (f : (Fin c.K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |c.avgEmp Ws f - c.avgLim f|}) atTop (𝓝 0)) ∧
    (∀ b ≤ c.K, ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n
      {Ws | ε ≤ |momF c.tPsi (c.tG Ws) b - c.momLim b|}) atTop (𝓝 0)) := by
  have h := Programs.GenX.netsorGenM_master_frozen c.tMat c.tTr (fun _ => 1)
    (K := c.K)
    (fun k _ => msStab_tPhi ha hd hB (fun b => (hl b).continuous) _)
    (fun b _ => avgStab_tPsi ha hd hB (fun b => (hl b).continuous) _)
  exact ⟨h.1, fun b hb ε hε => h.2 b hb ε hε⟩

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

/-- **The executed network's output on the example b < B + E (a batch input or an evaluation input) after t ≤ T
    batch SGD steps converges in probability** to the limit moment of the program. The output is a moment, so no
    degree restriction. -/
theorem exec_out_limit_free {B : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hB : ∀ x, |c.dact x| ≤ B)
    (hl : ∀ b, Lip (c.dl b)) {t : ℕ} (ht : t ≤ c.T) {b : ℕ} (hb : b < c.P) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => matsLaw (c.K + 1) n {Ws | ε ≤ |netOut c.act
        (c.tState Ws t).2.1 (c.tState Ws t).1 (c.tState Ws t).2.2 (c.inp b)
      - c.momLim (c.outIdx (t * c.P + b))|}) atTop (𝓝 0) :=
  out_of_moments (limit_free ha hd hB hl).2 ht hb

end Cfg

end TensorEngine.BatchLimit
