/- Repeated inputs, tanh with the logistic loss: a batch in which every distinct sample is repeated m times trains exactly
   like the batch of the distinct samples (`Dedup`, with B'/B · m = 1 the aggregated loss derivative is the sample's own),
   so the infinite-width limit of `adam_batch_tanh_gram` holds for it although its input Gram matrix is singular. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AdamBatch.Dedup
import TensorEngine.Proofs.AdamBatch.GramThm

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open InProb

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

/-- An expanded tanh/logistic batch deduplicates to the distinct batch with
    normalized multiplicity weights. This is the exact finite-width identity
    underlying weighted Adam; no Gram or limit hypothesis is needed. -/
theorem dedup_tanh_weighted {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B')
    (σ mult : ℕ → ℕ) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ)
    (hmap : ∀ b < B, σ b < B')
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) :
    Dedup
      (tanhCfg B hB (fun b => ys (σ b)) (fun b => xs (σ b)) η β₁ β₂ ε)
      (weightedTanhCfg B' hB' ys xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε) σ where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  maps := hmap
  xs := fun _ _ => rfl
  dl := by
    intro u hu f
    simp only [weightedTanhCfg, tanhCfg]
    rw [Finset.sum_congr rfl (fun b hb => by rw [(Finset.mem_filter.1 hb).2]),
      Finset.sum_const, nsmul_eq_mul, hfiber u hu]
    ring

/-- Every step of weighted Adam on the distinct samples is exactly every step
    on the expanded batch, at every width and from every initial state. -/
theorem tanh_weighted_run_eq {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B')
    (σ mult : ℕ → ℕ) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ)
    (hmap : ∀ b < B, σ b < B')
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u)
    {n : ℕ} (S : Net n d) (t : ℕ) :
    run (weightedTanhCfg B' hB' ys xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε) S t =
      run (tanhCfg B hB (fun b => ys (σ b)) (fun b => xs (σ b)) η β₁ β₂ ε) S t :=
  (dedup_tanh_weighted hB hB' σ mult ys xs η β₁ β₂ ε hmap hfiber).run_eq S t

/-- The samples with σ b = u for σ b = b / m: the m consecutive indices u m, ..., u m + m − 1. -/
lemma card_fiber_div {m B' u : ℕ} (hm : 0 < m) (hu : u < B') :
    ((range (m * B')).filter (fun b => b / m = u)).card = m := by
  have : (range (m * B')).filter (fun b => b / m = u) = Finset.Ico (u * m) (u * m + m) := by
    ext b
    simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]
    have key : b / m = u ↔ u * m ≤ b ∧ b < u * m + m := by
      rw [le_antisymm_iff, Nat.le_div_iff_mul_le hm, ← Nat.lt_succ_iff, Nat.div_lt_iff_lt_mul hm]
      rw [Nat.succ_mul]
      exact And.comm
    constructor
    · rintro ⟨_, h⟩
      exact key.1 h
    · rintro ⟨h1, h2⟩
      refine ⟨?_, key.2 ⟨h1, h2⟩⟩
      have : u * m + m ≤ B' * m := by
        have := Nat.mul_le_mul_right m (Nat.succ_le_of_lt hu)
        rwa [Nat.succ_mul] at this
      rw [mul_comm m B']
      omega
  rw [this, Nat.card_Ico, Nat.add_sub_cancel_left]

/-- The m-fold repetition of a tanh / logistic batch is deduplicated, along b ↦ b / m, to the batch itself. -/
theorem dedup_tanh_repeat {B' m : ℕ} (hm : 0 < m) (hB' : 0 < B') (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Dedup (tanhCfg (m * B') (Nat.mul_pos hm hB') (fun b => ys (b / m)) (fun b => xs (b / m)) η β₁ β₂ ε)
      (tanhCfg B' hB' ys xs η β₁ β₂ ε) (fun b => b / m) where
  act := rfl
  dact := rfl
  η := rfl
  β₁ := rfl
  β₂ := rfl
  ε := rfl
  maps := fun b hb => (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb)
  xs := fun b _ => rfl
  dl := by
    intro u hu f
    have hu' : u < B' := hu
    simp only [tanhCfg]
    rw [Finset.sum_congr rfl (fun b hb => by rw [(Finset.mem_filter.1 hb).2]), Finset.sum_const, nsmul_eq_mul,
      card_fiber_div hm hu']
    have hm' : (m : ℝ) ≠ 0 := by exact_mod_cast hm.ne'
    have hB'' : (B' : ℝ) ≠ 0 := by exact_mod_cast hB'.ne'
    push_cast
    field_simp

section Limit

variable {B' m : ℕ} (hm : 0 < m) (hB' : 0 < B') {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ} (T : ℕ)
  (hys : ∀ b < B', ys b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hK : (Matrix.of fun a b : Fin B' => ∑ j, xs a j * xs b j).det ≠ 0)
include hm hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK

/-- **Repeating every sample of a nonsingular-Gram tanh / logistic batch m times leaves the infinite-width limit
    unchanged**: the executed output of the repeated batch (input Gram matrix singular for m ≥ 2) on x_b after t ≤ T μP
    Adam steps converges in probability to the limit of the distinct batch at the class b / m. -/
theorem tanh_repeat_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < m * B') :
    ToConst (M := K (m * B') d T + 1)
      (fun n Ws => bOut Real.tanh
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
  have hp := gram_pivots_tanhCfg (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK
  have hRS := rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (hp t ht b hb).2)
  have hb' : b / m < B' := (Nat.div_lt_iff_lt_mul hm).2 (by rw [mul_comm]; exact hb)
  have hD := dedup_tanh_repeat hm hB' ys xs η β₁ β₂ ε
  have hle : B' ≤ m * B' := Nat.le_mul_of_pos_left B' hm
  exact hD.toConst hle T t hb (adam_out_limit hreg hRS ht hb')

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
  have hp := gram_pivots_tanhCfg (hB := hB') (ys := ys) (xs := xs) (η := η) (β₁ := β₁) T hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK
  have hRS := rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (hp t ht b hb).2)
  have hD : Dedup c c' (fun b => b / m) := dedup_tanh_repeat hm hB' ys xs η β₁ β₂ ε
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
    simpa only [hs] using hD.netQState_eq (run c (init c T Ws) (sel e).2.1)
      ((Nat.mul_lt_mul_left hm).2 (hselB e)) (by simp [c, c', tanhCfg, hs]) (sel e).1 i
  rw [havg]
  rfl

end Limit

end TensorEngine.Programs.AdamBatch
