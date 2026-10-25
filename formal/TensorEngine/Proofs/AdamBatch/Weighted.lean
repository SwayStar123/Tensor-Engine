/- Unequal multiplicities, tanh with the logistic loss: B' distinct samples with a nonsingular input Gram matrix,
   sample u repeated m_u ≥ 1 times (B = Σ m_u). The expanded batch trains exactly like the distinct batch with loss
   derivatives weighted by B' m_u / B (`tanh_weighted_run_eq`); that weighted configuration is regular, its loss
   derivatives never vanish, so `gram_pivots` gives all its pivots and its limit transfers to the expanded batch. -/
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
  (hK : (Matrix.of fun a b : Fin B => ∑ j, xs a j * xs b j).det ≠ 0)
include hys hw hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK

/-- **Nonzero weights, nonsingular Gram matrix: all pivots of the weighted tanh / logistic configuration are
    nonzero.** -/
lemma gram_pivots_weightedTanhCfg : ∀ t ≤ T, ∀ b < B,
    pPiv (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T) (fI B d t b) ∧
    pPiv (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T) (bI B d t b) := by
  obtain ⟨-, hd, hd2, -, -⟩ := tanh_logistic_T_hyps
  have hreg := reg_weightedTanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (w := w) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact gram_pivots hreg (outerPL_star T hreg).1 (outerPL_star T hreg).2 hK hasDerivAt_tanh hη hd hd2
    (fun b hb f => mul_ne_zero (hw b hb) (ylogistic_ne_zero (hys b hb) f)) hβ₁ hβ₁'

lemma rankStable_weightedTanhCfg : RankStableG (aMat B d T) (aTr d) (fun _ => 1)
    (idealPhi (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T))
    (idealPsi (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) (Fstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)
      (Gstar (weightedTanhCfg B hB ys xs w η β₁ β₂ ε) T)) (K B d T) := by
  have hreg := reg_weightedTanhCfg (B := B) (hB := hB) (ys := ys) (xs := xs) (w := w) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  exact rankStable_of_pivots hreg T (outerPL_star T hreg).1 (outerPL_star T hreg).2
    (fun t ht b hb => (gram_pivots_weightedTanhCfg T hys hw hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK t ht b hb).2)

end Cfg

/-! ### The expanded batch -/

/-- Every class has a sample: the distinct batch is no larger than the expanded one. -/
lemma le_of_fibers {B B' : ℕ} {σ mult : ℕ → ℕ}
    (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) (hmult : ∀ u < B', 0 < mult u) :
    B' ≤ B := by
  have h := card_le_card_of_surjOn σ (s := range B) (t := range B') fun u hu => by
    have hu' := mem_range.1 hu
    obtain ⟨b, hb⟩ := card_pos.1 ((hfiber u hu').symm ▸ hmult u hu')
    exact ⟨b, (mem_filter.1 hb).1, (mem_filter.1 hb).2⟩
  simpa using h

/-- The δh2 coordinate of a selectable quantity divided by the class weight w (the other four are unscaled). -/
def dScale (w : ℝ) (k : Fin 5) : ℝ := if k = 4 then w⁻¹ else 1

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

/-- The expanded batch: sample b < B has the input and label of its class σ b. -/
abbrev expCfg {B : ℕ} (hB : 0 < B) (σ : ℕ → ℕ) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) : Cfg d :=
  tanhCfg B hB (fun b => ys (σ b)) (fun b => xs (σ b)) η β₁ β₂ ε

/-- The distinct batch with loss derivatives weighted by B' m_u / B. -/
abbrev wCfg (B : ℕ) {B' : ℕ} (hB' : 0 < B') (mult : ℕ → ℕ) (ys : ℕ → ℝ) (xs : ℕ → Fin d → ℝ) (η β₁ β₂ ε : ℝ) :
    Cfg d :=
  weightedTanhCfg B' hB' ys xs (fun u => (B' : ℝ) * mult u / B) η β₁ β₂ ε

variable {B B' : ℕ} (hB : 0 < B) (hB' : 0 < B')
include hB hB'
lemma weight_ne_zero {mult : ℕ → ℕ} {u : ℕ} (hmult : 0 < mult u) : (B' : ℝ) * mult u / B ≠ 0 := by
  have : (0 : ℝ) < B := by exact_mod_cast hB
  have : (0 : ℝ) < B' := by exact_mod_cast hB'
  have : (0 : ℝ) < mult u := by exact_mod_cast hmult
  positivity

variable {σ mult : ℕ → ℕ} {ys : ℕ → ℝ} {xs : ℕ → Fin d → ℝ} {η β₁ β₂ ε : ℝ}

/-- The weighted class's quantities are the expanded sample's, with δh2 multiplied by the class weight. -/
lemma wCfg_netQState {n : ℕ} (S : Net n d) {b : ℕ} (hw : (B' : ℝ) * mult (σ b) / B ≠ 0) (k : Fin 5) (i : Fin n) :
    dScale ((B' : ℝ) * mult (σ b) / B) k * netQState (wCfg B hB' mult ys xs η β₁ β₂ ε) S k (σ b) i =
      netQState (expCfg hB σ ys xs η β₁ β₂ ε) S k b i := by
  have hm : (mult (σ b) : ℝ) ≠ 0 := fun h => hw (by simp [h])
  fin_cases k <;> simp [dScale, netQState, weightedTanhCfg, tanhCfg, bDelta2_apply]
  field_simp

variable (T : ℕ) (hmap : ∀ b < B, σ b < B')
  (hfiber : ∀ u < B', ((range B).filter fun b => σ b = u).card = mult u) (hmult : ∀ u < B', 0 < mult u)
  (hys : ∀ u < B', ys u ≠ 0) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (hε : 0 < ε) (hη : η ≠ 0)
  (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1)
  (hK : (Matrix.of fun a b : Fin B' => ∑ j, xs a j * xs b j).det ≠ 0)
include hmap hfiber hmult hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK

lemma rankStable_wCfg : RankStableG (aMat B' d T) (aTr d) (fun _ => 1)
    (idealPhi (wCfg B hB' mult ys xs η β₁ β₂ ε) (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
      (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T))
    (idealPsi (wCfg B hB' mult ys xs η β₁ β₂ ε) (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
      (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)) (K B' d T) :=
  rankStable_weightedTanhCfg T hys
    (fun u hu => weight_ne_zero hB hB' (hmult u hu))
    hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK

/-- **Unequal multiplicities: the executed output of the expanded batch converges to the weighted limit.** On x_b after
    t ≤ T μP Adam steps it converges in probability to E[v*_t tanh(h2*_(t,σ b))] of the weighted distinct batch. -/
theorem weighted_out_limit {t b : ℕ} (ht : t ≤ T) (hb : b < B) :
    ToConst (M := K B d T + 1)
      (fun n Ws => bOut Real.tanh
        (run (expCfg hB σ ys xs η β₁ β₂ ε) (init (expCfg hB σ ys xs η β₁ β₂ ε) T Ws) t).W
        (run (expCfg hB σ ys xs η β₁ β₂ ε) (init (expCfg hB σ ys xs η β₁ β₂ ε) T Ws) t).U
        (run (expCfg hB σ ys xs η β₁ β₂ ε) (init (expCfg hB σ ys xs η β₁ β₂ ε) T Ws) t).v (xs (σ b)))
      (∫ ξ, vv (wCfg B hB' mult ys xs η β₁ β₂ ε)
          (uStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ) t
        * Real.tanh (h2 (wCfg B hB' mult ys xs η β₁ β₂ ε)
          (uStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ) t (σ b))
        ∂(stdPi (K B' d T))) := by
  have hreg := reg_weightedTanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs)
    (w := fun u => (B' : ℝ) * mult u / B) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hRS := rankStable_wCfg hB hB' T hmap hfiber hmult hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK
  have hD := dedup_tanh_weighted hB hB' σ mult ys xs η β₁ β₂ ε hmap hfiber
  exact hD.toConst (le_of_fibers hfiber hmult) T t hb (adam_out_limit hreg hRS ht (hmap b hb))

/-- **Unequal multiplicities: every degree-one pseudo-Lipschitz average of the expanded batch's executed quantities
    converges** to the weighted distinct batch's limit expectation at the class σ b, with the δh2 coordinate divided by
    the class weight B' m_u / B (the expanded sample's loss derivative is unweighted). -/
theorem weighted_avg_limit {D : ℕ} (sel : Fin D → Fin 5 × ℕ × ℕ)
    (hsel : ∀ e, (sel e).2.1 ≤ T) (hselB : ∀ e, (sel e).2.2 < B)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    ToConst (M := K B d T + 1)
      (fun n Ws => (∑ i, f fun e => netQ (expCfg hB σ ys xs η β₁ β₂ ε) T Ws (sel e).1 (sel e).2.1 (sel e).2.2 i) / n)
      (∫ ξ, f (fun e => dScale ((B' : ℝ) * mult (σ (sel e).2.2) / B) (sel e).1
          * trainQ (wCfg B hB' mult ys xs η β₁ β₂ ε) (sel e).1 (sel e).2.1 (σ (sel e).2.2)
          (uStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ)
          (zStar (wCfg B hB' mult ys xs η β₁ β₂ ε) T (Fstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T)
            (Gstar (wCfg B hB' mult ys xs η β₁ β₂ ε) T) ξ)) ∂(stdPi (K B' d T))) := by
  let c := expCfg hB σ ys xs η β₁ β₂ ε
  let c' := wCfg B hB' mult ys xs η β₁ β₂ ε
  let s : Fin D → ℝ := fun e => dScale ((B' : ℝ) * mult (σ (sel e).2.2) / B) (sel e).1
  have hreg := reg_weightedTanhCfg (B := B') (hB := hB') (ys := ys) (xs := xs)
    (w := fun u => (B' : ℝ) * mult u / B) (η := η) (β₁ := β₁) hβ₂ hβ₂' hε
  have hRS := rankStable_wCfg hB hB' T hmap hfiber hmult hys hβ₂ hβ₂' hε hη hβ₁ hβ₁' hK
  have hD : Dedup c c' σ := dedup_tanh_weighted hB hB' σ mult ys xs η β₁ β₂ ε hmap hfiber
  obtain ⟨L', hf'⟩ := pl_scale hf s
  let sel' : Fin D → Fin 5 × ℕ × ℕ := fun e => ((sel e).1, (sel e).2.1, σ (sel e).2.2)
  let F : ∀ n, (ℕ → Net n d) → ℝ := fun n S =>
    (∑ i, f fun e => s e * netQState c' (S (sel e).2.1) (sel e).1 (σ (sel e).2.2) i) / n
  have hlim : ToConst (M := K c'.B d T + 1) (fun n Ws => F n (fun t => run c' (init c' T Ws) t))
      (∫ ξ, f (fun e => s e * trainQ c' (sel e).1 (sel e).2.1 (σ (sel e).2.2)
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
    exact wCfg_netQState hB hB' _ (weight_ne_zero hB hB' (hmult _ (hmap _ (hselB e)))) _ i
  simp only [Set.mem_setOf_eq, havg]
  rfl

end Expanded

/-! ### Non-vacuity: unequal multiplicities -/

/-- Three samples in two classes of sizes 2 and 1 (σ = 0, 0, 1): the fiber hypotheses hold with unequal
    multiplicities. -/
theorem weighted_fiber_witness :
    let σ : ℕ → ℕ := fun b => if b < 2 then 0 else 1
    let mult : ℕ → ℕ := fun u => if u = 0 then 2 else 1
    (∀ b < 3, σ b < 2) ∧ (∀ u < 2, ((range 3).filter fun b => σ b = u).card = mult u) ∧ (∀ u < 2, 0 < mult u) ∧
      mult 0 ≠ mult 1 := by
  decide

end TensorEngine.Programs.AdamBatch
