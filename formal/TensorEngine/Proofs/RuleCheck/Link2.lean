/- The link from the proven claim identity claims.RESIDUAL_FORWARD to the per-op forward theorem `hid` hypothesis for the
   residual stack: the bound is on the real second moment of the executable op. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Linarith.NNRealPreprocessor
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.Norm
import TensorEngine.Proofs.RuleCheck.Forward
import TensorEngine.Proofs.RuleCheck.Forward2
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- The residual stack of L blocks, L of order N^depth (`SizeTheta`), with uncorrelated mean-zero branches, from claims.RESIDUAL_FORWARD:
    E[out²] = x0² + a² Σ_l E[b_l²] (the branches' mean second moment has the branch's scale), under the depth
    requirement the rule records. -/
theorem forward_residual_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run {} = .ok (ts, s')) (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (L : ℝ → ℕ) (a x0 : ℝ → ℝ) (b : ∀ N, Fin (L N) → Ω N → ℝ) (hb2 : ∀ N l, MemLp (b N l) 2)
    (horth : ∀ N l l', l ≠ l' → ∫ ω, b N l ω * b N l' ω = 0) (hb0 : ∀ N l, ∫ ω, b N l ω = 0)
    (hL : SizeTheta A r L d) (hx : Upper A r (fun N => x0 N ^ 2) x)
    (hy : Upper A r (fun N => (∑ l, ∫ ω, (b N l ω) ^ 2) / L N) y) (hk2 : Upper A r (fun N => a N ^ 2) k) :
    ∃ m, maxList ts = some m ∧
      Upper A r (fun N => ∫ ω, (Ops.residualStack (a N) (x0 N) (fun l => b N l ω)) ^ 2) m := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hL.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r L d N := fun N hN => (hL.ratio_pos hN).le
  refine forward_residual_sound hr op hk hn x y k d rest p ctx hu hf hd ts s' h hreq _ _ _ _ (fun N => N ^ val A r d) hx hy
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2) (fun N _ => rfl)
    ⟨fun N _ => sq_nonneg _, fun N _ => div_nonneg (Finset.sum_nonneg fun l _ =>
      integral_nonneg fun ω => sq_nonneg _) (Nat.cast_nonneg _),
      fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩ (fun N hN => ?_)
  have hLpos : (0 : ℝ) < L N := count_pos_c hL N hN
  have hP : (0 : ℝ) < N ^ val A r d := Real.rpow_pos_of_pos (by linarith) _
  rw [residual_forward_identity_holds (L N) (a N) (x0 N) (b N) (hb2 N) (horth N) (hb0 N)]
  unfold sizeRatio
  field_simp

end TensorEngine.Rules
