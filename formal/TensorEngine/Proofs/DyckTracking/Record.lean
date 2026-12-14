/- P483 §14.1: the induction record on the fitted parameters of every prefix, with relative errors ε(refocusSum + floorScale). -/
import TensorEngine.Proofs.DyckTracking.Telescope
import TensorEngine.Proofs.DyckTracking.Leverage

open Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k : ℕ} {R : ℝ} {U : Usage C M}

omit [DecidableEq C] in
/-- P483 (59): the Stein factor carries the input floor to the output floor. -/
lemma edgeRatio_mul_floor (i : Region U K R) (k : ℕ) :
    U.edgeRatio k i.val * floorScale i (U.skeleton.inputClass k) = floorScale i (U.skeleton.outputClass k) := by
  have hi := width_pos i (U.skeleton.inputClass k)
  have ho := width_pos i (U.skeleton.outputClass k)
  have hl : (0 : ℝ) ≤ least i := Nat.cast_nonneg _
  unfold Usage.edgeRatio floorScale
  rw [← sqrt_mul (by positivity)]
  congr 1
  change (width i (U.skeleton.inputClass k) : ℝ) / width i (U.skeleton.outputClass k) *
    (least i / width i (U.skeleton.inputClass k)) = _
  field_simp

/-- The fitted shift and scale of the step from prefix `k`, at relative accuracy `ε` of the size-controlled constant. -/
structure StepRecord (B : ℝ) (c dm : ℕ) (ε ρ : ℝ) (t : ℕ) (y : Sample U K R k) : Prop where
  slope : |slopeHat y t - slope U k t y.i.val| ≤ B * ρ ^ c * ε * span y.i k t
  scale : |scaleHat y ^ 2 - pivot U y.i.val k| ≤ B * ρ ^ c * ε
  pos : 0 < scaleHat y ↔ 0 < pivot U y.i.val k
  slope_ctl : |slopeHat y t| ≤ B * ρ ^ c
  scale_ctl : scaleHat y ≤ B * ρ ^ c
  scale_inv : 0 < scaleHat y → (B * ρ ^ c)⁻¹ ≤ scaleHat y
  gram : |empiricalD y t - pop y.i (fun u => feature U k t u ^ 2)| ≤ B * ρ ^ c * ε
  fourth : emp y (U.skeleton.outputClass k) (fun u => (feature U k t u ^ 2) ^ 2) ≤ B * ρ ^ c
  moments : ∀ d ≤ dm, emp y (U.skeleton.outputClass k) (DyckTracking.energy U (U.skeleton.outputClass k) d) ≤ B * ρ ^ c

/-- The record gives leverage at most one half once the Gram value stays above half its population floor. -/
lemma StepRecord.half {B ε ρ l : ℝ} {c dm t : ℕ} {y : Sample U K R k} (h : StepRecord B c dm ε ρ t y)
    (hl : 0 < l) (hp : l ≤ pop y.i fun u => feature U k t u ^ 2) (hε : B * ρ ^ c * ε ≤ l / 2)
    (hw : 4 * (B * ρ ^ c) ≤ (l / 2) ^ 2 * width y.i (U.skeleton.outputClass k)) (j) : proj y t j j ≤ 1 / 2 :=
  proj_half_of (half_pos hl) (by linarith [(abs_le.mp h.gram).1]) h.fourth hw j

/-- Larger constants keep the record: the controlled size `B ρ ^ c` only grows. -/
lemma StepRecord.mono {B B' ε ρ : ℝ} {c c' dm t : ℕ} {y : Sample U K R k} (h : StepRecord B c dm ε ρ t y)
    (hB : 0 < B) (hε : 0 ≤ ε) (hρ : 1 ≤ ρ) (hBB : B ≤ B') (hcc : c ≤ c') : StepRecord B' c' dm ε ρ t y := by
  have hm : B * ρ ^ c ≤ B' * ρ ^ c' := mul_le_mul hBB (pow_le_pow_right₀ hρ hcc) (by positivity) (hB.le.trans hBB)
  have h0 : 0 < B * ρ ^ c := by positivity
  have hmε : B * ρ ^ c * ε ≤ B' * ρ ^ c' * ε := mul_le_mul_of_nonneg_right hm hε
  exact { slope := h.slope.trans (mul_le_mul_of_nonneg_right hmε (span_pos _ _ _).le)
          scale := h.scale.trans hmε
          pos := h.pos
          slope_ctl := h.slope_ctl.trans hm
          scale_ctl := h.scale_ctl.trans hm
          scale_inv := fun hs => (inv_anti₀ h0 hm).trans (h.scale_inv hs)
          gram := h.gram.trans hmε
          fourth := h.fourth.trans hm
          moments := fun d hd => (h.moments d hd).trans hm }

/-- The record at every prefix of a sample, along the links `tt`, with its own constants at each step. -/
def Record (B : ℕ → ℝ) (c : ℕ → ℕ) (dm : ℕ) (ε ρ : ℝ) (tt : ℕ → ℕ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | k+1, x => StepRecord (B k) (c k) dm ε ρ (tt k) x.prev ∧ Record B c dm ε ρ tt x.prev

/-- The initial record is empty. -/
lemma record_zero {B : ℕ → ℝ} {c : ℕ → ℕ} {dm : ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} (x : Sample U K R 0) :
    Record B c dm ε ρ tt x := trivial

lemma Record.step {B : ℕ → ℝ} {c : ℕ → ℕ} {dm : ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} {x : Sample U K R (k+1)}
    (h : Record B c dm ε ρ tt x) : StepRecord (B k) (c k) dm ε ρ (tt k) x.prev := h.1

lemma Record.prev {B : ℕ → ℝ} {c : ℕ → ℕ} {dm : ℕ} {ε ρ : ℝ} {tt : ℕ → ℕ} {x : Sample U K R (k+1)}
    (h : Record B c dm ε ρ tt x) : Record B c dm ε ρ tt x.prev := h.2

/-- Uniform constants through the first `n` steps keep every prefix record up to length `n`. -/
lemma Record.mono {B : ℕ → ℝ} {c : ℕ → ℕ} {dm : ℕ} {ε ρ B' : ℝ} {c' : ℕ} {tt : ℕ → ℕ} {n : ℕ}
    (hB : ∀ j < n, 0 < B j ∧ B j ≤ B') (hc : ∀ j < n, c j ≤ c') (hε : 0 ≤ ε) (hρ : 1 ≤ ρ) :
    ∀ {k} (x : Sample U K R k), k ≤ n → Record B c dm ε ρ tt x → Record (fun _ => B') (fun _ => c') dm ε ρ tt x
  | 0, _, _, _ => trivial
  | k+1, x, hk, h => ⟨h.1.mono (hB k hk).1 hε hρ (hB k hk).2 (hc k hk),
      Record.mono hB hc hε hρ x.prev (Nat.le_of_succ_le hk) h.2⟩

end TensorEngine.DyckTracking
