/- Signed expanded batches, tanh with the logistic loss: B' distinct samples with nonzero inputs, pairwise distinct up
   to sign (`SignDistinct`; any rank, B' > d allowed), and B samples with inputs s_b x_(σ b) (copies, antipodal copies,
   zero inputs) whose signed labels s_b y_b agree on each class (κ_u), class u with m_u ≥ 1 samples of nonzero sign.
   The expanded batch trains exactly like the distinct batch with labels κ_u and loss derivatives weighted by B' m_u / B
   (`tanh_weighted_run_eq`); that weighted configuration is regular, its loss derivatives never vanish, so `sep_pivots`
   gives all its pivots, and its limit transfers to the expanded batch: the output of sample b is s_b times its class's
   (`weighted_out_limit`), its other quantities are fixed multiples of its class's (`weighted_avg_limit`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.AdamBatch.DedupThm

set_option linter.deprecated false
set_option linter.unusedSectionVars false

open Finset MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.AdamBatch

open GenX Limits InProb

variable {d : ℕ}

section Cfg

variable {B : ℕ} {hB : 0 < B} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {w : ℕ → ℝ} {η β₁ β₂ ε : ℝ}

lemma reg_weightedTanhCfg (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) :
    Reg (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) where
  act := (reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε).act
  dact := (reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε).dact
  dl := fun b _ => by
    obtain ⟨L, hL0, hL⟩ := lip_ylogistic (ys b)
    refine ⟨|w b| * L, by positivity, fun f f' => ?_⟩
    show |w b * ylogistic (ys b) f - w b * ylogistic (ys b) f'| ≤ _
    rw [← mul_sub, abs_mul, mul_assoc]
    exact mul_le_mul_of_nonneg_left (hL f f') (abs_nonneg _)
  actB := (reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε).actB
  dactB := (reg_tanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε).dactB
  β₂pos := hβ₂
  β₂lt := hβ₂'
  εpos := hε

variable (T : ℕ) (hys : ∀ b < B, ys b ≠ 0) (hw : ∀ b < B, w b ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε)
  (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hx : SignDistinct B xs)
include hys hw hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

/-- **Nonzero weights, sign-distinct nonzero inputs: all pivots of the weighted tanh / logistic configuration are
    nonzero.** -/
lemma sep_pivots_weightedTanhCfg : ∀ t ≤ T, ∀ b < B,
    pPiv (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T) (fI B d t b) ∧
    pPiv (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T) (bI B d t b) := by
  obtain ⟨-, hd, hd2, -, -⟩ := tanh_logistic_T_hyps
  have hreg := reg_weightedTanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (w := w) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact sep_pivots hreg (outerPL_star T hreg).1 (outerPL_star T hreg).2 (ridgeSep_tanh xs hx) hasDerivAt_tanh hη
    hd hd2
    (fun _ _ b hb => mul_ne_zero (hw b hb) (ylogistic_ne_zero (hys b hb) _)) hβ₁ hβ₁'

lemma rankStable_weightedTanhCfg : RankStableG (aMat B d T) (aTr d) (fun _ => 1)
    (idealPhi (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T))
    (idealPsi (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)) (K B d T) := by
  have hreg := reg_weightedTanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (w := w) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (sep_pivots_weightedTanhCfg T hys hw hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx t ht b hb).2)

end Cfg

/-! ### The expanded batch -/

/-- Rescaling the coordinates of the argument keeps a function pseudo-Lipschitz (a diagonal `mv`). -/
lemma pl_scale {D : ℕ} {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) (s : Fin D → ℝ) :
    ∃ L', PseudoLipschitz (fun q => f fun e => s e * q e) L' 1 := by
  have e : (fun q => f (mv (fun a b => if a = b then s a else 0) q)) = fun q => f fun e => s e * q e := by
    funext q
    congr 1
    funext a
    simp [mv]
  exact ⟨_, e ▸ Programs.PseudoLipschitz.comp_mv hf (fun a b => if a = b then s a else 0)⟩

section Expanded

/-- The distinct batch with labels κ_u and loss derivatives weighted by B' m_u / B. -/
abbrev wCfg (B : ℕ) {B' : ℕ} (hB' : 0 < B') (mult : ℕ → ℕ) (κ : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Cfg d :=
  weightedTanhCfg B' hB' κ xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε

/-- The factor of a selectable quantity of sample b of the signed expanded batch (`qCoef`): s_b for h1, tanh(h1), h2;
    1 for v; s_b / w for δh2 (w = B' m_u / B the class weight); ℓ'_b(0) tanh'(0) for the δh2 of a zero sample. -/
def sCoef (B B' : ℕ) (σ mult : ℕ → ℕ) (s ys : ℕ → ℝ) (b : ℕ) : Fin 5 → ℝ :=
  qCoef (s b) ((B' : ℝ) * mult (σ b) / B)⁻¹ (GenX.ylogistic (ys b) 0 * (1 - Real.tanh 0 ^ 2))

variable {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B')
include hB hB'
lemma weight_ne_zero {mult : ℕ → ℕ} {u : ℕ} (hmult : 0 < mult u) : (B' : ℝ) * mult u / B ≠ 0 := by
  have : (0 : ℝ) < B := by exact_mod_cast hB
  have : (0 : ℝ) < B' := by exact_mod_cast hB'
  have : (0 : ℝ) < mult u := by exact_mod_cast hmult
  positivity

/-- The loss derivative of a nonzero-sign sample at s_b f is s_b / w times its class's weighted one at f. -/
lemma dl_signed {σ mult : ℕ → ℕ} {s ys κ : ℕ → ℝ} (hmap : ∀ b < B, σ b < B')
    (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0) (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
    (hmult : ∀ u < B', 0 < mult u) {b : ℕ} (hb : b < B) (h0 : s b ≠ 0) (f : ℝ) :
    GenX.ylogistic (ys b) (s b * f)
      = s b * ((B' : ℝ) * mult (σ b) / B)⁻¹ * ((B' : ℝ) * mult (σ b) / B * GenX.ylogistic (κ (σ b)) f) := by
  have hw := weight_ne_zero hB hB' (hmult _ (hmap b hb))
  have hss : s b * s b = 1 := by rcases hsgn b hb with h | h | h <;> simp_all
  have e := GenX.ylogistic_smul (s b) (ys b) f
  rw [hκ b hb h0] at e
  rw [← e]
  calc GenX.ylogistic (ys b) (s b * f)
      = (s b * s b) * (((B' : ℝ) * mult (σ b) / B)⁻¹ * ((B' : ℝ) * mult (σ b) / B))
        * GenX.ylogistic (ys b) (s b * f) := by rw [hss, inv_mul_cancel₀ hw]; ring
    _ = _ := by ring

variable {σ mult : ℕ → ℕ} {s ys κ : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}
  (T : ℕ) (hmap : ∀ b < B, σ b < B') (hsgn : ∀ b < B, s b = 1 ∨ s b = -1 ∨ s b = 0)
  (hκ : ∀ b < B, s b ≠ 0 → s b * ys b = κ (σ b))
  (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u ∧ s b ≠ 0).card = mult u) (hmult : ∀ u < B', 0 < mult u)
  (hκ0 : ∀ u < B', κ u ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hx : SignDistinct B' xs)
include hmap hsgn hκ hfiber hmult hκ0 hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

lemma rankStable_wCfg : RankStableG (aMat B' d T) (aTr d) (fun _ => 1)
    (idealPhi (wCfg B hB' mult κ xs η β₁ β₂ ε) (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
      (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T))
    (idealPsi (wCfg B hB' mult κ xs η β₁ β₂ ε) (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
      (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)) (K B' d T) :=
  rankStable_weightedTanhCfg T hκ0 (fun u hu => weight_ne_zero hB hB' (hmult u hu)) hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx

/-- **Signed expanded batches: the executed output converges to s_b times the weighted limit.** On sample b (input
    s_b x_(σ b)) after t ≤ T μP Adam steps it converges in probability to s_b E[v*_t tanh(h2*_(t,σ b))] of the weighted
    distinct batch. -/
theorem weighted_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < B) :
    ToConst (M := K B d T + 1)
      (fun n Ws => BatchLimit.netOut Real.tanh
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).W
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).U
        (run (expCfg hB σ s ys xs η β₁ β₂ ε) (init (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws) t).v
        (fun j => s b * xs (σ b) j))
      (s b * ∫ ξ, vv (wCfg B hB' mult κ xs η β₁ β₂ ε)
          (uStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ) t
        * Real.tanh (h2 (wCfg B hB' mult κ xs η β₁ β₂ ε)
          (uStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ) t (σ b))
        ∂(stdPi (K B' d T))) := by
  have hreg := reg_weightedTanhCfg (B := B') (hB := hB') (ys := κ) (xs := xs)
    (w := fun u => (B' : ℝ) * mult u / B) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hRS := rankStable_wCfg hB hB' T hmap hsgn hκ hfiber hmult hκ0 hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx
  have hD := dedup_tanh_weighted hB hB' σ mult s ys κ xs η β₁ β₂ ε hmap hsgn hκ hfiber
  exact hD.toConst (le_of_fibers hfiber hmult) T t hb (adam_out_limit hreg hRS ht (hmap b hb))

/-- **Signed expanded batches: every degree-one pseudo-Lipschitz average of the executed quantities converges** to the
    weighted distinct batch's limit expectation: the quantity k of sample b is `sCoef` times the quantity `qIdx (s b) k`
    of its class σ b (the δh2 of a zero sample is ℓ'_b(0) tanh'(0) times v). -/
theorem weighted_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ)
    (hsel : ∀ e, (sel e).2.1 ≤ T) (hselB : ∀ e, (sel e).2.2 < B)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ (expCfg hB σ s ys xs η β₁ β₂ ε) T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => sCoef B B' σ mult s ys (sel e).2.2 (sel e).1
          * trainQ (wCfg B hB' mult κ xs η β₁ β₂ ε) (qIdx (s (sel e).2.2) (sel e).1) (sel e).2.1 (σ (sel e).2.2)
          (uStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult κ xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult κ xs η β₁ β₂ ε) T) ξ)) ∂(stdPi (K B' d T))) := by
  let c := expCfg hB σ s ys xs η β₁ β₂ ε
  let c' := wCfg B hB' mult κ xs η β₁ β₂ ε
  let sc : Fin D → ℝ := fun e => sCoef B B' σ mult s ys (sel e).2.2 (sel e).1
  have hreg := reg_weightedTanhCfg (B := B') (hB := hB') (ys := κ) (xs := xs)
    (w := fun u => (B' : ℝ) * mult u / B) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hRS := rankStable_wCfg hB hB' T hmap hsgn hκ hfiber hmult hκ0 hβ₂ hβ₂' hε hη hβ₁ hβ₁' hx
  have hD : Dedup c c' σ s := dedup_tanh_weighted hB hB' σ mult s ys κ xs η β₁ β₂ ε hmap hsgn hκ hfiber
  obtain ⟨L', hf'⟩ := pl_scale hf sc
  let sel' : Fin D → Fin 5 × ℕ × ℕ := fun e => (qIdx (s (sel e).2.2) (sel e).1, (sel e).2.1, σ (sel e).2.2)
  let F : ∀ n, (ℕ → Net n d) → ℝ := fun n S =>
    (∑ i, f fun e => sc e * netQState c' (S (sel e).2.1) (qIdx (s (sel e).2.2) (sel e).1) (σ (sel e).2.2) i) / n
  have hlim : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (fun t => run c' (init c' T Ws) t))
      (∫ ξ, f (fun e => sc e * trainQ c' (qIdx (s (sel e).2.2) (sel e).1) (sel e).2.1 (σ (sel e).2.2)
        (uStar c' T (Fstar c' T) (Gstar c' T) ξ) (zStar c' T (Fstar c' T) (Gstar c' T) ξ)) ∂(stdPi (K c'.B d T))) := by
    simpa [F, netQ, sel'] using adam_net_avg_limit hreg hRS sel' (fun e => hsel e)
      (fun e => hmap _ (hselB e)) hf'
  have htransfer := hD.trajectory_toConst (le_of_fibers hfiber hmult) T F hlim
  refine fun δ hδ => (htransfer δ hδ).congr' (Eventually.of_forall fun n => ?_)
  congr 1
  ext Ws
  have havg : F n (fun t => run c (init c T Ws) t) =
      (∑ i, f fun e => netQ c T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n := by
    simp only [F, netQ]
    congr 2
    funext i
    congr 1
    funext e
    have hb := hselB e
    exact (hD.netQState_eq _ hb _ (dl_signed hB hB' hmap hsgn hκ hmult hb)
      (sel e).1 i).symm
  simp only [Set.mem_setOf_eq, havg]
  rfl

end Expanded

end TensorEngine.Programs.AdamBatch
