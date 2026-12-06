/- The executed SGD state is the span execution with zero-loss evaluation samples. -/
import TensorEngine.Proofs.BatchLimit.Prog
import TensorEngine.Proofs.Programs.Restrict
import TensorEngine.Proofs.SpanBatch.Limit
import TensorEngine.Proofs.SpanBatch.Trained

open Finset Filter Topology MeasureTheory

noncomputable section

namespace TensorEngine.BatchLimit.Cfg

open Programs
open Programs.GenX (Lip zG thetaStarG)
open Programs.GenX.SpanBatch

variable (c : Cfg)

/-- The span program treats evaluation inputs as samples with zero loss. -/
abbrev spanCfg : Programs.GenX.SpanBatch.Cfg := ⟨c.T, c.P, c.d, c.inp⟩

def spanDL (b : ℕ) : ℝ → ℝ := if b < c.B then c.dl b else fun _ => 0

def spanRate : ℝ := c.η * (c.P : ℝ) / c.B

def spanLR : ℝ := c.η / c.B

theorem spanCfg_le : c.K + 1 ≤ c.spanCfg.lay.tK + 1 := by
  change c.d + 1 + (2 * c.N + 3) * c.nb + 1 ≤ c.d + 1 + (4 * c.N + 3) * c.nb + 1
  gcongr <;> omega

local notation "SGD" => LinearFilter.sgd c.spanLR
local notation "F" => LinearFilter.mat SGD
local notation "FORM" => LinearFilter.span SGD c.spanCfg.B
local notation "CORE" => spanCore c.spanCfg FORM
local notation "D" => (fun t => MatMap.SpanForm.c (FORM t))

variable {n : ℕ} (Ws : Idx (c.spanCfg.lay.tK + 1) n → ℝ)

private lemma span_init {k : ℕ} (hk : k ≤ c.d) (i : Fin n) :
    row c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws i k =
        c.tRw (resWs c.spanCfg_le Ws) i k := by
  have he : c.spanCfg.lay.e = c.d + 1 := rfl
  have he' : c.spanCfg.lay.e ≤ c.spanCfg.lay.tK := by simp [Programs.GenX.SpanBatch.Lay.tK]
  have hk' : k < c.spanCfg.lay.tK := by omega
  have hc : ¬ c.spanCfg.lay.isW k := by unfold Programs.GenX.SpanBatch.Lay.isW; omega
  have htr : c.spanCfg.lay.tTr k = false := by unfold Programs.GenX.SpanBatch.Lay.tTr; simp; omega
  have hmat : c.spanCfg.lay.tMat k = ⟨k + 1, by omega⟩ := by
    unfold Programs.GenX.SpanBatch.Lay.tMat
    rw [if_neg hc]
    exact Fin.ext (by simp; omega)
  rw [c.tRw_init _ hk]
  simp only [eg, dif_pos hk']
  rw [rows_col c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws hk' i, htr, hmat]
  simp only [Bool.false_eq_true, if_false, Ops.linear_apply]
  have hphi : ∀ m u : Fin k → ℝ, phi c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) k m u = 1 := by
    intro m u
    unfold phi
    rw [if_neg (by omega), if_neg (by omega)]
  simp only [hphi, mul_one, blk]
  rfl

private lemma sum_training (f : ℕ → ℝ) (hz : ∀ b ≥ c.B, f b = 0) :
    (∑ b : Fin c.P, f b) = ∑ b : Fin c.B, f b := by
  rw [Fin.sum_univ_eq_sum_range f, Fin.sum_univ_eq_sum_range f, P, Finset.sum_range_add]
  simp [hz]

/-- At every width the two encodings yield the same weights from the same initial arrays. -/
theorem state_span (t : ℕ) :
    let S := state c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws F t
    (S.1, S.2.1, S.2.2.1) = c.tState (resWs c.spanCfg_le Ws) t := by
  induction t with
  | zero =>
    change _ = (_, _, _)
    simp only [state, tState]
    apply Prod.ext
    · funext i j
      exact c.span_init Ws j.isLt.le i
    · exact Prod.ext rfl (funext fun i => c.span_init Ws le_rfl i)
  | succ t ih =>
    let S := state c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws F t
    let V := c.tState (resWs c.spanCfg_le Ws) t
    have hu : S.1 = V.1 := congrArg Prod.fst ih
    have hw : S.2.1 = V.2.1 := congrArg (fun (W : Weights n c.d) => W.2.1) ih
    have hv : S.2.2.1 = V.2.2 := congrArg (fun (W : Weights n c.d) => W.2.2) ih
    have hP : (c.P : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by unfold P; have := c.hB; omega)
    have hUw (i : Fin n) (j : Fin c.d) :
      Programs.GenX.SpanBatch.bStepU c.spanCfg c.act c.dact c.spanDL c.spanRate V.2.1 V.1 V.2.2 i j
        = c.stepU V.2.1 V.1 V.2.2 i j := by
      unfold Programs.GenX.SpanBatch.bStepU BatchLimit.meanGradU stepU batchMean
      change V.1 i j - c.spanRate * n * (1 / (c.P : ℝ) * ∑ b : Fin c.P,
        netGradU c.act c.dact (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i j) = _
      rw [c.sum_training (fun b => netGradU c.act c.dact (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i j)
        (fun b hb => by simp [spanDL, not_lt.mpr hb, netGradU, netDx1, netDelta2, Ops.linearT_apply])]
      simp [spanDL, Fin.isLt, meanGradU, meanGradV, batchMean]
      unfold spanRate
      field_simp
    have hVw (i : Fin n) :
      Programs.GenX.SpanBatch.bStepV c.spanCfg c.act c.spanDL c.spanRate V.2.1 V.1 V.2.2 i
        = c.stepV V.2.1 V.1 V.2.2 i := by
      unfold Programs.GenX.SpanBatch.bStepV BatchLimit.meanGradV stepV batchMean
      change V.2.2 i - c.spanRate * n * (1 / (c.P : ℝ) * ∑ b : Fin c.P,
        netGradV c.act (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i) = _
      rw [c.sum_training (fun b => netGradV c.act (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i)
        (fun b hb => by simp [spanDL, not_lt.mpr hb, netGradV])]
      simp [spanDL, Fin.isLt, meanGradU, meanGradV, batchMean]
      unfold spanRate
      field_simp
    have hWw (i j : Fin n) :
      V.2.1 i j - c.spanLR / Real.sqrt n * gradient c.spanCfg c.act c.dact c.spanDL V.2.1 V.1 V.2.2 i j
        = c.stepW V.2.1 V.1 V.2.2 i j := by
      unfold gradient stepW meanGradW batchMean
      change V.2.1 i j - c.spanLR / Real.sqrt n * (∑ b : Fin c.P,
        netDelta2 c.act c.dact (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i * c.act (netH1 V.1 (c.inp b) j)) = _
      rw [c.sum_training (fun b => netDelta2 c.act c.dact (c.spanDL b) V.2.1 V.1 V.2.2 (c.inp b) i * c.act (netH1 V.1 (c.inp b) j))
        (fun b hb => by simp [spanDL, not_lt.mpr hb, netDelta2])]
      simp only [spanDL, Fin.isLt, if_true, spanLR, netGradW, Finset.mul_sum]
      congr 1
      refine Finset.sum_congr rfl fun b _ => ?_
      have hn : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Fin.pos i).ne'
      field_simp [hn] <;> ring
    rw [state, tState]
    let G : Fin (t + 1) → Fin n → Fin n → ℝ :=
      fun s => if s.val = t then gradient c.spanCfg c.act c.dact c.spanDL S.2.1 S.1 S.2.2.1 else S.2.2.2 s
    have hg : F n t S.2.1 G =
        fun i j => S.2.1 i j - c.spanLR / Real.sqrt n * gradient c.spanCfg c.act c.dact c.spanDL S.2.1 S.1 S.2.2.1 i j := by
      funext i j
      simp only [LinearFilter.sgd_mat_apply, G, Fin.val_last, if_true]
    change (Programs.GenX.SpanBatch.bStepU c.spanCfg c.act c.dact c.spanDL c.spanRate S.2.1 S.1 S.2.2.1,
      F n t S.2.1 G, Programs.GenX.SpanBatch.bStepV c.spanCfg c.act c.spanDL c.spanRate S.2.1 S.1 S.2.2.1) =
      (c.stepU V.2.1 V.1 V.2.2, c.stepW V.2.1 V.1 V.2.2, c.stepV V.2.1 V.1 V.2.2)
    rw [hg, hu, hw, hv]
    apply Prod.ext
    · funext i j
      exact hUw i j
    · apply Prod.ext
      · funext i j
        exact hWw i j
      · funext i
        exact hVw i

open Programs.InProb

lemma spanDL_cont (hl : ∀ b, Lip (c.dl b)) (b : ℕ) : Continuous (c.spanDL b) := by
  by_cases hb : b < c.B
  · simpa only [spanDL, if_pos hb] using (hl b).continuous
  · simpa only [spanDL, if_neg hb] using (continuous_const : Continuous fun _ : ℝ => (0 : ℝ))

/-- The legacy executed weights under the common initialization. -/
def spanWeights {n : ℕ} (Ws : Idx (c.spanCfg.lay.tK + 1) n → ℝ) (t : ℕ) : Weights n c.d :=
  c.tState (resWs c.spanCfg_le Ws) t

/-- Executed SGD output on a batch or evaluation input. -/
def spanOutput (t b : ℕ) : RV (c.spanCfg.lay.tK + 1) :=
  fun _ Ws =>
    let S := c.spanWeights Ws t
    netOut c.act S.2.1 S.1 S.2.2 (c.inp b)

/-- Limit of the output moment in the span program. -/
def spanOutputStar (t b : ℕ) : ℝ :=
  limitMoment c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1)
    (c.spanCfg.lay.outIdx (t * c.P + b))

/-- The empirical Gram and output moments of the SGD span program. -/
def spanMoment (j : ℕ) : RV (c.spanCfg.lay.tK + 1) :=
  fun _ Ws => moments c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws j

/-- The corresponding limiting moments. -/
def spanMomentStar (j : ℕ) : ℝ :=
  limitMoment c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) j

/-- Empirical test average over the span G-variable rows. -/
def spanRowAverage (f : (Fin c.spanCfg.lay.tK → ℝ) → ℝ) : RV (c.spanCfg.lay.tK + 1) :=
  fun n Ws => (∑ i, f (rows c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) Ws i)) / n

/-- Gaussian row-law integral of the same test. -/
def spanRowAverageStar (f : (Fin c.spanCfg.lay.tK → ℝ) → ℝ) : ℝ :=
  let L := c.spanCfg.lay
  let Φ := phi c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1)
  let Ψ := psi c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1)
  ∫ ξ, f (zG L.tMat L.tTr (fun _ => 1) Φ L.tK
    (thetaStarG L.tMat L.tTr (fun _ => 1) Φ Ψ L.tK L.tK) ξ) ∂(stdPi L.tK)

/-- A trained coordinate: first layer, second layer, or readout. -/
def spanTrainedCoord (t b : ℕ) (k : Fin 3) {n : ℕ} (Ws : Idx (c.spanCfg.lay.tK + 1) n → ℝ) (i : Fin n) : ℝ :=
  let S := c.spanWeights Ws t
  ![netH1 S.1 (c.inp b) i, netH2 c.act S.2.1 S.1 (c.inp b) i, S.2.2 i] k

/-- The empirical average of a trained-coordinate test. -/
def spanAverage (t b : ℕ) (k : Fin 3) (f : ℝ → ℝ) : RV (c.spanCfg.lay.tK + 1) :=
  fun n Ws => (∑ i, f (c.spanTrainedCoord t b k Ws i)) / n

/-- The Gaussian expectation of the same test. -/
def spanAverageStar (t b : ℕ) (k : Fin 3) (f : ℝ → ℝ) : ℝ :=
  trainedLimit c.spanCfg D CORE c.act c.dact c.spanDL c.spanRate (-1) k t b f

variable {c} {Bd : ℝ} (ha : Lip c.act) (hd : Lip c.dact) (hdB : ∀ x, |c.dact x| ≤ Bd)
  (hl : ∀ b, Lip (c.dl b))
include ha hd hdB hl

theorem span_moments_limit (j : ℕ) (hj : j < c.spanCfg.lay.tK) :
    ToConst (c.spanMoment j) (c.spanMomentStar j) :=
  (frozen_limit (C := c.spanCfg) (c := D) (K := CORE) (η := c.spanRate) (lam := -1)
    ha hd hdB (c.spanDL_cont hl) (fun _ _ _ _ _ _ => continuousAt_const)).1 j hj

theorem span_rows_limit {f : (Fin c.spanCfg.lay.tK → ℝ) → ℝ} {L : ℝ}
    (hf : Limits.PseudoLipschitz f L 1) : ToConst (c.spanRowAverage f) (c.spanRowAverageStar f) :=
  (frozen_limit (C := c.spanCfg) (c := D) (K := CORE) (η := c.spanRate) (lam := -1)
    ha hd hdB (c.spanDL_cont hl) (fun _ _ _ _ _ _ => continuousAt_const)).2 f L hf

theorem span_output_limit {t b : ℕ} (ht : t ≤ c.T) (hb : b < c.P) :
    ToConst (c.spanOutput t b) (c.spanOutputStar t b) := by
  have hP : 0 < c.P := c.hB.trans_le (Nat.le_add_right _ _)
  have h := output_limit FORM (η := c.spanRate) ha hd hdB (c.spanDL_cont hl) hP
    (fun _ _ _ _ => continuousAt_const) ht hb
  refine toConst_congr ?_ h
  intro n hn Ws
  exact congrArg (fun S : Weights n c.d => netOut c.act S.2.1 S.1 S.2.2 (c.inp b)) (c.state_span Ws t).symm

theorem span_average_limit {t b : ℕ} (ht : t ≤ c.T) (hb : b < c.P) (k : Fin 3) {f : ℝ → ℝ} (hf : Lip f) :
    ToConst (c.spanAverage t b k f) (c.spanAverageStar t b k f) := by
  apply trained_avg (C := c.spanCfg) (dec := D) (K := CORE) (η := c.spanRate) (lam := -1)
    ha hd hdB (c.spanDL_cont hl) (spanCore_causal c.spanCfg FORM)
    (fun _ _ _ _ _ _ => continuousAt_const) (fun _ _ _ _ => continuousAt_const) ht hb k hf
  intro n Ws i
  have he := c.state_span Ws t
  obtain ⟨-, h1, h2, hv⟩ := state_out (Ws := Ws) (spanCore_causal c.spanCfg FORM)
    (readsSpan_of_form c.spanCfg FORM (act := c.act) (dact := c.dact) (dl := c.spanDL) (η := c.spanRate)) ht hb
  unfold spanTrainedCoord spanWeights
  rw [← he]
  fin_cases k
  · exact h1 i
  · exact h2 i
  · exact hv i

end TensorEngine.BatchLimit.Cfg
