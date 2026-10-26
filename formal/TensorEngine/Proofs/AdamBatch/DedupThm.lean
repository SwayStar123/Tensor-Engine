/- Expanded batches, tanh with the logistic loss: a signed expanded batch (repeated, antipodal and zero inputs, signed
   labels consistent on each class) trains exactly like the distinct batch with labels κ_u and weights B' m_u / B
   (`dedup_tanh_weighted`); a batch in which every distinct sample is repeated m times trains exactly like the distinct
   batch itself (`dedup_tanh_repeat`), so the infinite-width limit of `adam_batch_tanh_dependent` holds for it although
   its input Gram matrix is singular. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.Dedup
import TensorEngine.Proofs.AdamBatch.SepThm
import TensorEngine.Proofs.Programs.Signs

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open InProb
open GenX (ylogistic)

variable {d : ℕ}

/-- Tanh with a logistic derivative whose contribution is multiplied by the
    sample's normalized multiplicity. -/
def weightedTanhCfg (B : ℕ) (hB : 0 < B) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ)
    (weight : ℕ → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d where
  B := B
  Bpos := hB
  xs := xs
  act := Real.tanh
  dact := fun x => 1 - Real.tanh x ^ 2
  dl := fun b f => weight b * ylogistic (ys b) f
  η := η
  β₁ := β₁
  β₂ := β₂
  ε := ε

/-- The signed expanded batch: sample b has the input s_b x_(σ b) and the label y_b. -/
abbrev expCfg {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (s ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d :=
  tanhCfg B hB ys (fun b j => s b * xs (σ b) j) η β₁ β₂ ε

/-- **A signed expanded tanh / logistic batch deduplicates to the distinct batch with labels κ_u and normalised
    multiplicity weights B' m_u / B** (s_b ∈ {1, −1, 0}; signed labels s_b y_b = κ_(σ b) when s_b ≠ 0; m_u the number of
    samples of class u with s_b ≠ 0): the exact finite-width identity behind weighted Adam; no Gram or limit
    hypothesis. -/
theorem dedup_tanh_weighted {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ)
    (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
    (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) :
    Dedup (expCfg hB σ s ys xs η β₁ β₂ ε) (weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε)
      σ s where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := agg_fibers s (fun b => ylogistic (ys b)) (fun u => ylogistic (κ u)) hmap
    (fun b hb h0 f => by rw [GenX.ylogistic_smul, hκ b hb h0]) hfiber
  act_s := fun b hb z => GenX.tanh_sign (hsgn b hb) z
  dact_s := fun b hb h0 z => GenX.dtanh_sign (hsgn b hb) h0 z
  xs := fun _ _ => rfl

/-- Every step of weighted Adam on the distinct samples is exactly every step on the signed expanded batch, at every
    width and from every initial state. -/
theorem tanh_weighted_run_eq {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B') (σ mult : ℕ → ℕ) (s ys κ : ℕ → ℝ)
    (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
    (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) {n : ℕ} (S : Net n d) (t : ℕ) :
    run (weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε) S t =
      run (expCfg hB σ s ys xs η β₁ β₂ ε) S t :=
  (dedup_tanh_weighted hB hB' σ mult s ys κ xs η β₁ β₂ ε hmap hsgn hκ hfiber).run_eq S t

/-- The m-fold repetition of a tanh / logistic batch is deduplicated, along b ↦ b / m, to the batch itself. -/
theorem dedup_tanh_repeat {B' m : ℕ} (hm : 0 < m) (hB' : 0 < B') (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Dedup (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
      (tanhCfg B' hB' ys xs η β₁ β₂ ε) (fun b => b / m) (fun _ => 1) where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  agg := agg_rep hm (fun b => ylogistic (ys b))
  act_s := fun _ _ z => by simp [tanhCfg]
  dact_s := fun _ _ _ z => by simp [tanhCfg]
  xs := fun b _ => by funext j; simp [tanhCfg]

section Limit

variable {B' m : ℕ} (hm : 0 < m) (hB' : 0 < B') {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ} (T : ℕ)
  (hys : ∀ b < B', ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hx : SignDistinct B' xs)
include hm hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

/-- **Repeating every sample of a tanh / logistic batch of sign-distinct inputs m times leaves the infinite-width limit
    unchanged**: the executed output of the repeated batch (input Gram matrix singular for m ≥ 2) on x_b after t ≤ T μP
    Adam steps converges in probability to the limit of the distinct batch at the class b / m. -/
theorem tanh_repeat_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < m * B') :
    ToConst (M := K (m * B') d T + 1)
      (fun n Ws => BatchLimit.netOut Real.tanh
        (run (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
          (init (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε) T Ws) t).W
        (run (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
          (init (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε) T Ws) t).U
        (run (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
          (init (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε) T Ws) t).v
        (xs (b / m)))
      (∫ ξ, vv (tanhCfg B' hB' ys xs η β₁ β₂ ε)
          (uStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
            (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ)
          (zStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
            (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ) t
        * Real.tanh (h2 (tanhCfg B' hB' ys xs η β₁ β₂ ε)
          (uStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
            (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ)
          (zStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
            (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ) t (b / m))
        ∂(stdPi (K B' d T))) := by
  have hreg := reg_tanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hp := sep_pivots_tanhCfg (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx
  have hRS := rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (hp t ht b hb).2)
  have hb' : b / m < B' := (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb)
  have hD := dedup_tanh_repeat hm hB' ys xs η β₁ β₂ ε
  have hle : B' ≤ m * B' := Nat.le_mul_of_pos_left B' hm
  have h := hD.toConst hle T t hb (by simp) (adam_out_limit hreg hRS ht hb')
  rwa [one_mul] at h

/-- **Every degree-one pseudo-Lipschitz empirical average of the executed repeated-batch quantities has the
    distinct-batch limit.** The selected sample `u` in the distinct batch is represented by sample `m * u` in the
    repeated batch. -/
theorem tanh_repeat_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ)
    (hsel : ∀ e, (sel e).2.1 ≤ T) (hselB : ∀ e, (sel e).2.2 < B')
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : Limits.PseudoLipschitz f L 1) :
    ToConst (M := K (m * B') d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ
        (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
        T Ws (sel e).1 (sel e).2.1 (m * (sel e).2.2) i) / n)
      (∫ ξ, f (fun e => trainQ (tanhCfg B' hB' ys xs η β₁ β₂ ε) (sel e).1 (sel e).2.1 (sel e).2.2
        (uStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
          (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ)
        (zStar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T (Fstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T)
          (Gstar (tanhCfg B' hB' ys xs η β₁ β₂ ε) T) ξ)) ∂(stdPi (K B' d T))) := by
  let c := tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε
  let c' := tanhCfg B' hB' ys xs η β₁ β₂ ε
  have hreg := reg_tanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hp := sep_pivots_tanhCfg (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx
  have hRS := rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (hp t ht b hb).2)
  have hD : Dedup c c' (fun b => b / m) (fun _ => 1) := dedup_tanh_repeat hm hB' ys xs η β₁ β₂ ε
  have hle : B' ≤ m * B' := Nat.le_mul_of_pos_left B' hm
  let F : ∀ n, (ℕ → Net n d) → ℝ := fun n S =>
    (∑ i, f fun e => netQState c' (S (sel e).2.1) (sel e).1 (sel e).2.2 i) / n
  have hlim : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (fun t => run c' (init c' T Ws) t))
      (∫ ξ, f (fun e => trainQ c' (sel e).1 (sel e).2.1 (sel e).2.2
        (uStar c' T (Fstar c' T) (Gstar c' T) ξ) (zStar c' T (Fstar c' T) (Gstar c' T) ξ)) ∂(stdPi (K c'.B d T))) := by
    simpa [F, netQ, c'] using adam_net_avg_limit hreg hRS sel hsel hselB hf
  have htransfer := hD.trajectory_toConst hle T F hlim
  refine fun δ hδ => (htransfer δ hδ).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  simp only [Set.mem_setOf_eq, F, c, c']
  have havg : (∑ i, f fun e => netQState c'
      (run c (init c T Ws) (sel e).2.1) (sel e).1 (sel e).2.2 i) / n =
      (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (m * (sel e).2.2) i) / n := by
    congr 2
    funext i
    congr 1
    funext e
    unfold netQ
    have hs : (m * (sel e).2.2) / m = (sel e).2.2 := by
      rw [Nat.mul_comm]
      exact Nat.mul_div_left _ hm
    have hq := hD.netQState_eq (run c (init c T Ws) (sel e).2.1) ((Nat.mul_lt_mul_left hm).2 (hselB e)) 1
      (fun _ f => by simp [c, c', tanhCfg, hs]) (sel e).1 i
    beta_reduce at hq
    rw [qCoef_one, qIdx_one, one_mul, hs] at hq
    exact hq.symm
  rw [havg]
  rfl

end Limit

end TensorEngine.Programs.AdamBatch
