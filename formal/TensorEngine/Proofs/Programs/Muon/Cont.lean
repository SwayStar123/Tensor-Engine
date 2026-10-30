/- Continuity of Muon's core R_w in the moments: Newton–Schulz (`nsCore`, iterated) is a polynomial in the Gram
   matrices and the core, so the core is continuous wherever the normalisation map nz is continuous at τ
   (`continuousAt_coreIter`). The executed nz(τ) = 1/(√τ + ε0) is continuous everywhere for ε0 > 0 and at every
   τ > 0 for ε0 ≥ 0 (`continuousAt_nzExec`). -/
import Mathlib.Topology.Instances.Matrix
import TensorEngine.Proofs.Programs.General.RowBasic
import TensorEngine.Proofs.Programs.Muon.Core

open Matrix Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.Muon

variable {K : ℕ}

/-- Newton–Schulz on the core, as a map of the triple (P, Q, R). -/
lemma continuous_nsCore (a b c : ℝ) :
    Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ =>
      nsCore a b c x.1 x.2.1 x.2.2 := by
  have hP : Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ
      × Matrix (Fin K) (Fin K) ℝ => x.1 := continuous_fst
  have hQ : Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ
      × Matrix (Fin K) (Fin K) ℝ => x.2.1 := continuous_fst.comp continuous_snd
  have hR : Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ
      × Matrix (Fin K) (Fin K) ℝ => x.2.2 := continuous_snd.comp continuous_snd
  have hS := ((hR.matrix_mul hQ).matrix_mul hR.matrix_transpose).matrix_mul hP
  unfold nsCore
  exact (hR.const_smul a).add (((hS.const_smul b).add ((hS.const_smul c).matrix_mul hS)).matrix_mul hR)

lemma continuous_nsIter (a b c : ℝ) (k : ℕ) :
    Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ =>
      (nsCore a b c x.1 x.2.1)^[k] x.2.2 := by
  induction k with
  | zero => exact continuous_snd.comp continuous_snd
  | succ k ih =>
      have hstep : Continuous fun x : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ
          × Matrix (Fin K) (Fin K) ℝ => (x.1, x.2.1, nsCore a b c x.1 x.2.1 x.2.2) :=
        continuous_fst.prodMk ((continuous_fst.comp continuous_snd).prodMk (continuous_nsCore a b c))
      simp only [Function.iterate_succ_apply]
      exact ih.comp hstep

/-- The core is continuous in the Gram matrices wherever nz is continuous at τ. -/
lemma continuousAt_coreIter {X : Type*} [TopologicalSpace X] (ks : ℕ) {nz : ℝ → ℝ}
    {P Q : X → Matrix (Fin K) (Fin K) ℝ} (hP : Continuous P) (hQ : Continuous Q) (C : Matrix (Fin K) (Fin K) ℝ)
    {x0 : X} (hnz : ContinuousAt nz (gramTr (P x0) (Q x0) C)) :
    ContinuousAt (fun x => coreIter ks nz (P x) (Q x) C) x0 := by
  unfold coreIter
  have hτ : Continuous fun x => gramTr (P x) (Q x) C := by
    unfold gramTr
    exact (((continuous_const.matrix_mul hP).matrix_mul continuous_const).matrix_mul hQ).matrix_trace
  have hs : ContinuousAt (fun x => nz (gramTr (P x) (Q x) C) • C) x0 :=
    (ContinuousAt.comp (f := fun x => gramTr (P x) (Q x) C) hnz hτ.continuousAt).smul continuousAt_const
  exact ContinuousAt.comp (x := x0)
    (g := fun y : Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ × Matrix (Fin K) (Fin K) ℝ =>
      (nsCore Ops.nsA Ops.nsB Ops.nsC y.1 y.2.1)^[ks] y.2.2)
    (f := fun x => (P x, Q x, nz (gramTr (P x) (Q x) C) • C))
    (continuous_nsIter _ _ _ ks).continuousAt (hP.continuousAt.prodMk (hQ.continuousAt.prodMk hs))

/-- A sum of core entries times moments, with Gram matrices continuous in the moments: a coefficient continuous at
    m0 when nz is continuous at τ(m0). -/
lemma continuousAt_coreIterSum {k : ℕ} (ks : ℕ) {nz : ℝ → ℝ} {P Q : (Fin k → ℝ) → Matrix (Fin K) (Fin K) ℝ}
    (hP : Continuous P) (hQ : Continuous Q) (C : Matrix (Fin K) (Fin K) ℝ) {m0 : Fin k → ℝ}
    (hnz : ContinuousAt nz (gramTr (P m0) (Q m0) C)) (i j : Fin K → Fin K) (idx : Fin K → ℕ) :
    ContinuousAt (fun m => ∑ s, coreIter ks nz (P m) (Q m) C (i s) (j s) * eg m (idx s)) m0 :=
  tendsto_finset_sum _ fun s _ =>
    ((continuous_apply (j s)).continuousAt.comp ((continuous_apply (i s)).continuousAt.comp
      (continuousAt_coreIter ks hP hQ C hnz))).mul (continuous_eg _).continuousAt

/-- The executed normalisation is continuous at τ when ε0 > 0, or when τ > 0 and ε0 ≥ 0. -/
lemma continuousAt_nzExec {ε0 τ : ℝ} (hε : 0 ≤ ε0) (h : 0 < ε0 ∨ 0 < τ) : ContinuousAt (nzExec ε0) τ := by
  have hpos : Real.sqrt τ + ε0 ≠ 0 := by
    rcases h with h | h
    · exact (add_pos_of_nonneg_of_pos (Real.sqrt_nonneg τ) h).ne'
    · exact (add_pos_of_pos_of_nonneg (Real.sqrt_pos.mpr h) hε).ne'
  exact ((Real.continuous_sqrt.add continuous_const).continuousAt).inv₀ hpos

end TensorEngine.Programs.GenX.Muon
