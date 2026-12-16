/- P483 §14.1: the induction record on the fitted parameters of every prefix, with relative errors ε(refocusSum +
floorScale). -/
import TensorEngine.Proofs.DyckTracking.Feature

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- The fitted shift and scale of the step from prefix `k`, at relative accuracy `ε` of the size-controlled constant. -/
structure StepRecord (B : ℝ) (c : ℕ) (ε ρ : ℝ) (t : ℕ) (y : Sample U K R k) : Prop where
  slope : |slopeHat y t - slope U k t y.i.val| ≤ B * ρ ^ c * ε * span y.i k t
  scale : |scaleHat y ^ 2 - pivot U y.i.val k| ≤ B * ρ ^ c * ε
  pos : 0 < scaleHat y ↔ 0 < pivot U y.i.val k
  slope_ctl : |slopeHat y t| ≤ B * ρ ^ c
  scale_ctl : scaleHat y ≤ B * ρ ^ c
  scale_inv : 0 < scaleHat y → (B * ρ ^ c)⁻¹ ≤ scaleHat y
  gram : |empiricalD y t - pop y.i (fun u => feature U k t (thetaStar U y.i.val k) u ^ 2)| ≤ B * ρ ^ c * ε
  fourth : emp y (U.skeleton.outputClass k) (fun u => (feature U k t (thetaHat y) u ^ 2) ^ 2) ≤ B * ρ ^ c

/-- The step record weakens in the tolerance. -/
lemma StepRecord.mono {B ε ε' ρ : ℝ} {c t : ℕ} {y : Sample U K R k} (hB : 0 ≤ B) (hρ : 0 ≤ ρ) (he : ε ≤ ε')
    (h : StepRecord B c ε ρ t y) : StepRecord B c ε' ρ t y := by
  have hc : 0 ≤ B * ρ ^ c := by positivity
  have hs := (span_pos y.i k t).le
  exact { h with
    slope := h.slope.trans (by gcongr)
    scale := h.scale.trans (by gcongr)
    gram := h.gram.trans (by gcongr) }

/-- The record at every prefix of a sample, along the links `tt`, with its own constants at each step. -/
def Record (B : ℕ → ℝ) (c : ℕ → ℕ) (ε ρ : ℝ) (tt : ℕ → ℕ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => StepRecord (B k) (c k) ε ρ (tt k) x.prev ∧ Record B c ε ρ tt x.prev

lemma Record.step {B : ℕ → ℝ} {c : ℕ → ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} {x : Sample U K R (k+1)}
    (h : Record B c ε ρ tt x) : StepRecord (B k) (c k) ε ρ (tt k) x.prev := h.1

lemma Record.prev {B : ℕ → ℝ} {c : ℕ → ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} {x : Sample U K R (k+1)}
    (h : Record B c ε ρ tt x) : Record B c ε ρ tt x.prev := h.2

/-- The record weakens in the tolerance. -/
lemma Record.mono {B : ℕ → ℝ} {c : ℕ → ℕ} {ε ε' ρ : ℝ} {tt : ℕ → ℕ} (hB : ∀ j, 0 ≤ B j) (hρ : 0 ≤ ρ) (he : ε ≤ ε') :
    ∀ {k} (x : Sample U K R k), Record B c ε ρ tt x → Record B c ε' ρ tt x
  | 0, _, _ => trivial
  | k+1, x, h => ⟨(h.1).mono (hB k) hρ he, Record.mono hB hρ he x.prev h.2⟩

/-- The record only reads the constants of the steps the sample covers. -/
lemma Record.congr {B B' : ℕ → ℝ} {c c' : ℕ → ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} :
    ∀ {k} (x : Sample U K R k), (∀ j < k, B j = B' j ∧ c j = c' j) → Record B c ε ρ tt x → Record B' c' ε ρ tt x
  | 0, _, _, _ => trivial
  | k+1, x, hj, hr => by
    obtain ⟨hB, hc⟩ := hj k (Nat.lt_succ_self k)
    exact ⟨by rw [← hB, ← hc]; exact hr.1,
      Record.congr x.prev (fun j hj' => hj j (hj'.trans (Nat.lt_succ_self k))) hr.2⟩

end TensorEngine.DyckTracking
