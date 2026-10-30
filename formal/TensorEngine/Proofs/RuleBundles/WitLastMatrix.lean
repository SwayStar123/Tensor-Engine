/- NON-VACUITY WITNESS for `ResidualBase.ofLastMatrix` with the propagated changes ending in the same matrix (and so for
   `residual_claims_last_matrix`) on the growing depth ray of `WitResidual` (L = ⌈N⌉ + 1 blocks, width 1, multiplier
   k = N^-1).

   The law: two fair coins per block, W_l = coin (l, false) and f_l = coin (l, true). Block l reads the residual
   stream: its input w_l = 1 + k Σ_{l'<l} B_l' (`rl_stream`; = Π_{l'<l} (1 + k W_l')) and its branch is B_l = W_l w_l;
   its input's change dw_l = k Σ_{l'<l} ΔB_l' + f_l (`rl_dstream`) and its propagated change ΔB_l = W_l dw_l, NONZERO
   (the start's and the shared / local changes are 0). The pairs (B_l', w_l) and (ΔB_l', dw_l) for l' < l depend on
   W_l' and the earlier W's, so the branches are not independent of each other; W_l mean zero and independent of the
   pair is what kills the cross terms (`rl_agree`: the pair never reads W_l's coin). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.LastMatrix
import TensorEngine.Proofs.RuleBundles.WitResidual

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

/-- The coins: (l, false) the last matrix of block l, (l, true) the change of its input. -/
abbrev rlI (N : ℝ) := Fin (rsL N) × Bool
abbrev rlΩ (N : ℝ) : Type := rlI N → Bool

noncomputable instance (N : ℝ) : MeasureSpace (rlΩ N) := ⟨coins (rlI N)⟩
instance (N : ℝ) : IsProbabilityMeasure (volume : Measure (rlΩ N)) :=
  inferInstanceAs (IsProbabilityMeasure (coins (rlI N)))

/-- Block i's last matrix W_i and the fresh part f_i of its input's change (0 past the last block). -/
noncomputable def rlW (N : ℝ) (i : ℕ) (ω : rlΩ N) : ℝ := if h : i < rsL N then coin (⟨i, h⟩, false) ω else 0
noncomputable def rlf (N : ℝ) (i : ℕ) (ω : rlΩ N) : ℝ := if h : i < rsL N then coin (⟨i, h⟩, true) ω else 0

/-- Block k's input, the residual stream before it: Π_{i<k} (1 + N^-1 W_i). -/
noncomputable def rlw (N : ℝ) (k : ℕ) (ω : rlΩ N) : ℝ := ∏ i ∈ Finset.range k, (1 + N ^ (-1 : ℝ) * rlW N i ω)

/-- The stream's change before block k: S_(k+1) = S_k + N^-1 W_k (S_k + f_k). -/
noncomputable def rlS (N : ℝ) : ℕ → rlΩ N → ℝ
  | 0, _ => 0
  | k + 1, ω => rlS N k ω + N ^ (-1 : ℝ) * (rlW N k ω * (rlS N k ω + rlf N k ω))

/-- The input is the residual stream: w_k = 1 + N^-1 Σ_{i<k} W_i w_i. -/
theorem rl_stream (N : ℝ) (k : ℕ) (ω : rlΩ N) :
    rlw N k ω = 1 + N ^ (-1 : ℝ) * ∑ i ∈ Finset.range k, rlW N i ω * rlw N i ω := by
  induction k with
  | zero => simp [rlw]
  | succ k ih =>
    have e : rlw N (k + 1) ω = rlw N k ω * (1 + N ^ (-1 : ℝ) * rlW N k ω) := Finset.prod_range_succ _ _
    rw [e, Finset.sum_range_succ]
    linear_combination ih

/-- The input's change less its fresh part is the stream's change: S_k = N^-1 Σ_{i<k} W_i (S_i + f_i). -/
theorem rl_dstream (N : ℝ) (k : ℕ) (ω : rlΩ N) :
    rlS N k ω = N ^ (-1 : ℝ) * ∑ i ∈ Finset.range k, rlW N i ω * (rlS N i ω + rlf N i ω) := by
  induction k with
  | zero => simp [rlS]
  | succ k ih =>
    rw [rlS, Finset.sum_range_succ]
    linear_combination ih

/-- The witness's stack: start 1, branches W_l w_l, propagated changes W_l dw_l, multiplier N^-1. -/
noncomputable def rlData : ResData rlΩ rsn rsL where
  X := fun _ _ _ => 1
  B := fun N l ω _ => rlW N l ω * rlw N l ω
  DX := fun _ _ _ _ => 0
  DB := fun c N l ω _ => if c = 2 then rlW N l ω * (rlS N l ω + rlf N l ω) else 0
  kf := fun N => N ^ (-1 : ℝ)

theorem rlW_fin {N : ℝ} (l : Fin (rsL N)) (ω : rlΩ N) : rlW N l ω = coin (l, false) ω := by
  simp [rlW, l.isLt]

/-- Draws agreeing off W_l's coin give the same W_i (i ≠ l), f_i, and the same stream and change up to block l. -/
theorem rl_agree {N : ℝ} (l : Fin (rsL N)) {ω ω' : rlΩ N} (h : ∀ c ∈ Finset.univ.erase (l, false), ω c = ω' c) :
    (∀ i : ℕ, i ≠ l → rlW N i ω = rlW N i ω') ∧ (∀ i, rlf N i ω = rlf N i ω') ∧
      ∀ k : ℕ, k ≤ l → rlw N k ω = rlw N k ω' ∧ rlS N k ω = rlS N k ω' := by
  have hW : ∀ i : ℕ, i ≠ l → rlW N i ω = rlW N i ω' := fun i hi => by
    unfold rlW
    split_ifs with h'
    · rw [coin, coin, h _ (Finset.mem_erase.2 ⟨fun e => hi (congrArg (fun c => (c.1 : ℕ)) e), Finset.mem_univ _⟩)]
    · rfl
  have hf : ∀ i, rlf N i ω = rlf N i ω' := fun i => by
    unfold rlf
    split_ifs with h'
    · rw [coin, coin, h _ (Finset.mem_erase.2 ⟨by simp, Finset.mem_univ _⟩)]
    · rfl
  refine ⟨hW, hf, fun k hk => ⟨Finset.prod_congr rfl fun i hi => ?_, ?_⟩⟩
  · rw [hW i (by have := Finset.mem_range.1 hi; omega)]
  · induction k with
    | zero => rfl
    | succ k ih => rw [rlS, rlS, ih (by omega), hW k (by omega), hf k]

/-- W_l's coin is disjoint from any coins other than (l, false). -/
theorem rl_indep {N : ℝ} {β : Type} [MeasurableSpace β] (l : Fin (rsL N)) (G : rlΩ N → β)
    (hG : ∀ ω ω', (∀ c ∈ Finset.univ.erase (l, false), ω c = ω' c) → G ω = G ω') :
    IndepFun (fun ω (_ : Fin (rsn N)) (_ : Fin 1) => coin (l, false) ω) G (coins (rlI N)) :=
  indep_of_dep {(l, false)} _ (Finset.disjoint_singleton_left.2 (by simp)) _ G
    (fun ω ω' h => by simp [coin, h (l, false) (Finset.mem_singleton_self _)]) hG

/-- **The witness**: the last-matrix base bundle with the deep readings. -/
noncomputable def rlWitness : ResidualReal rsA rsr (Deep.depth (-1)) (Deep.depth 1) Deep.ods rlΩ rsn rsL :=
  have hDB : ∀ N (l : Fin (rsL N)) ω (i : Fin (rsn N)),
      rlData.DB 2 N l ω i = ∑ c : Fin 1, coin (l, false) ω * (rlS N l ω + rlf N l ω) := fun N l ω i => by
    simp [rlData, rlW_fin]
  (ResidualBase.ofLastMatrix (m := fun _ => 1) rlData sizeTheta_rsL rsBase.hk2 (fun N i => MemLp.of_discrete)
    (fun N l i => MemLp.of_discrete) (fun c N i => MemLp.of_discrete) (fun c N l i => MemLp.of_discrete)
    (fun N l ω i c => coin (l, false) ω) (fun N l ω c => rlw N l ω) (fun N l ω i => by simp [rlData, rlW_fin])
    (fun N l i c => MemLp.of_discrete) (fun N l c => MemLp.of_discrete) (fun N l i c => integral_coin _)
    (fun N l => rl_indep l _ fun ω ω' h => by simp [rlData, ((rl_agree l h).2.2 l le_rfl).1])
    (fun N l l' h => rl_indep l _ fun ω ω' hω => by
      obtain ⟨hW, -, hk⟩ := rl_agree l hω
      simp [rlData, hW l' (Fin.val_ne_of_ne h.ne), (hk l' (le_of_lt h)).1, (hk l le_rfl).1])).toDeep
    fun N => cross_zero_of_last_matrices (rlData.DB 2 N) (fun l ω i c => coin (l, false) ω)
      (fun l ω c => rlS N l ω + rlf N l ω) (hDB N) (fun l i => MemLp.of_discrete) (fun l c => MemLp.of_discrete)
      (fun l i c => MemLp.of_discrete) (fun l i c => integral_coin _)
      (fun l l' h => rl_indep l _ fun ω ω' hω => by
        obtain ⟨hW, hf, hk⟩ := rl_agree l hω
        simp [rlData, hW l' (Fin.val_ne_of_ne h.ne), hf, (hk l' (le_of_lt h)).2, (hk l le_rfl).2])

/-- The derived bundle holds for the witness. -/
theorem rlWitness_claims :
    ResidualClaims rsA rsr rlData.qx rlData.qb rlData.qz (Deep.depth (-1)) (Deep.depth 1) Deep.ods :=
  rlWitness.claims

end TensorEngine.Rules.Bundles
