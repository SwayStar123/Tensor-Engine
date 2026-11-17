/- More links from the proven claim identities to the per-op forward theorems: the `hid` hypothesis discharged by
   `<claim>_identity_holds` at every N, so the bound is on the real second moment of the executable op: RMS norm
   (claims.RMS_NORM_OUTPUT), ReLU of a Gaussian (claims.ACT_RELU_FORWARD), a learned gain (claims.GAIN_FORWARD), a
   sum of orthogonal parts (claims.ADD_FORWARD), a product of independent factors (claims.MUL_FORWARD), and the
   residual stack (claims.RESIDUAL_FORWARD). -/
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

/-- RMS norm with a uniform gain, from claims.RMS_NORM_OUTPUT: ms(rmsnormGain eps g x) ≤ g² for every input. -/
theorem forward_norm_rms_of_claim (op : OpInfo) (hk : op.kind = "norm") (hl : op.normKind ≠ "l2") (x σ : Exp)
    (rest : List Exp) (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (n : ℝ → ℕ) (eps gv : ℝ → ℝ) (xv : ∀ N, Fin (n N) → ℝ) (heps : ∀ N, 0 ≤ eps N)
    (hg : Upper A r (fun N => gv N ^ 2) σ) :
    ∃ m, maxList ts = some m ∧
      Upper A r (fun N => Ops.meanSquare (n N) (Ops.rmsnormGain (eps N) (fun _ => gv N) (xv N))) m :=
  forward_norm_rms_sound op hk hl x σ rest μ g ctx s ts s' h _ (fun N => gv N ^ 2) hg (fun N _ => sq_nonneg _) 1
    (fun N _ => by rw [one_mul]; exact (rms_norm_output_identity_holds (n N) (eps N) (gv N) (xv N) (heps N)).2)

/-- ReLU of a Gaussian pre-activation N(0, v), from claims.ACT_RELU_FORWARD: E[relu(z)²] = v/2. -/
theorem forward_act_relu_of_claim (op : OpInfo) (hk : op.kind = "act") (hf : op.fn = "relu") (x : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) p ctx).run s = .ok (ts, s')) (v : ℝ → NNReal)
    (hx : Upper A r (fun N => (v N : ℝ)) x) :
    ∃ m, maxList ts = some m ∧ Upper A r (fun N => ∫ z, (Ops.relu z) ^ 2 ∂(gaussianReal 0 (v N))) m :=
  forward_act_relu_sound op hk hf x rest p ctx s ts s' h _ _ hx (fun N _ => (v N).2) 1
    (fun N _ => by
      rw [act_relu_forward_identity_holds.2 (v N)]
      have := (v N).2
      nlinarith)

/-- A learned gain with squared entries ≤ hi, from claims.GAIN_FORWARD: ms(x w) ≤ hi ms(x). -/
theorem forward_gain_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "gain") (x σ : Exp) (rest : List Exp)
    (μ g : Option Exp) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: rest) (some ⟨some σ, μ, g⟩) ctx).run s = .ok (ts, s'))
    (n : ℝ → ℕ) (hi : ℝ → ℝ) (w xv : ∀ N, Fin (n N) → ℝ) (hw2 : ∀ N i, w N i ^ 2 ≤ hi N)
    (hhi : Upper A r hi σ) (h0 : Nonneg hi) (hx : Upper A r (fun N => Ops.meanSquare (n N) (xv N)) x) :
    ∃ m, maxList ts = some m ∧
      Upper A r (fun N => Ops.meanSquare (n N) (fun i => Ops.gainMul (xv N i) (w N i))) m := by
  refine forward_gain_sound hr op hk x σ rest μ g ctx s ts s' h _ _ hi hx hhi ⟨fun N _ => ?_, h0⟩ 1 (fun N _ => ?_)
  · exact Ops.meanSquare_nonneg _ _
  · rw [one_mul]
    exact (gain_forward_identity_holds (n N) 0 (hi N) (w N) (xv N)).2.2.2 (hw2 N)

/-- A sum of two orthogonal parts (E[XY] = 0), from claims.ADD_FORWARD: E[(X + Y)²] = E[X²] + E[Y²]. -/
theorem forward_add_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "add") (x y : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (X Y : ∀ N, Ω N → ℝ) (hX : ∀ N, MemLp (X N) 2) (hY : ∀ N, MemLp (Y N) 2) (horth : ∀ N, ∫ ω, X N ω * Y N ω = 0)
    (hx : Upper A r (fun N => ∫ ω, (X N ω) ^ 2) x) (hy : Upper A r (fun N => ∫ ω, (Y N ω) ^ 2) y) :
    ∃ m, maxList ts = some m ∧ Upper A r (fun N => ∫ ω, (Ops.biasAdd (X N ω) (Y N ω)) ^ 2) m :=
  forward_add_sound hr op hk x y rest p ctx s ts s' h _ _ _ hx hy
    ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => integral_nonneg fun ω => sq_nonneg _⟩ 1
    (fun N _ => by rw [one_mul]; exact le_of_eq ((add_forward_identity_holds (X N) (Y N) 0).1 (hX N) (hY N) (horth N)))

/-- A product of independent factors, from claims.MUL_FORWARD: E[(XY)²] = E[X²] E[Y²]. -/
theorem forward_mul_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "mul") (x y : Exp)
    (rest : List Exp) (p : Option ParamScales) (ctx : Ctx) (s : Effects) (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run s = .ok (ts, s'))
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (X Y : ∀ N, Ω N → ℝ) (hX : ∀ N, MemLp (X N) 2) (hY : ∀ N, MemLp (Y N) 2) (hind : ∀ N, IndepFun (X N) (Y N))
    (hx : Upper A r (fun N => ∫ ω, (X N ω) ^ 2) x) (hy : Upper A r (fun N => ∫ ω, (Y N ω) ^ 2) y) :
    ∃ m, maxList ts = some m ∧ Upper A r (fun N => ∫ ω, (Ops.mulElem (X N ω) (Y N ω)) ^ 2) m :=
  forward_mul_sound hr op hk x y rest p ctx s ts s' h _ _ _ hx hy
    ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => integral_nonneg fun ω => sq_nonneg _⟩
    (fun N _ => mul_forward_identity_holds (X N) (Y N) (hX N) (hY N) (hind N))

/-- The residual stack of L blocks, L of order N^depth (`SizeTheta`), from a random start x0 with writes orthogonal
    to it and to each other, from claims.RESIDUAL_FORWARD (claims.RESIDUAL_UNCORRELATED_WRITES reads the same
    identity): E[out²] = E[x0²] + a² Σ_l E[b_l²] (the branches' mean second moment has the branch's scale), under the
    depth requirement the rule records. -/
theorem forward_residual_of_claim (hr : ∀ a, 0 ≤ r a) (op : OpInfo) (hk : op.kind = "residual")
    (hn : op.normalized = false) (x y k d : Exp) (rest : List Exp) (p : Option ParamScales) (ctx : Ctx)
    (hu : op.outputName ∉ ctx.assumptions.depthTied) (hf : ctx.factor = some k) (hd : op.depth = some d)
    (ts : List Exp) (s' : Effects)
    (h : (forwardPrim op (x :: y :: rest) p ctx).run {} = .ok (ts, s')) (hreq : ∀ b ∈ s'.requires, b.1.le b.2 = true)
    (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (L : ℝ → ℕ) (a : ℝ → ℝ) (x0 : ∀ N, Ω N → ℝ) (b : ∀ N, Fin (L N) → Ω N → ℝ) (hx2 : ∀ N, MemLp (x0 N) 2)
    (hb2 : ∀ N l, MemLp (b N l) 2) (horthX : ∀ N l, ∫ ω, x0 N ω * b N l ω = 0)
    (horth : ∀ N l l', l ≠ l' → ∫ ω, b N l ω * b N l' ω = 0)
    (hL : SizeTheta A r L d) (hx : Upper A r (fun N => ∫ ω, (x0 N ω) ^ 2) x)
    (hy : Upper A r (fun N => (∑ l, ∫ ω, (b N l ω) ^ 2) / L N) y) (hk2 : Upper A r (fun N => a N ^ 2) k) :
    ∃ m, maxList ts = some m ∧
      Upper A r (fun N => ∫ ω, (Ops.residualStack (a N) (x0 N ω) (fun l => b N l ω)) ^ 2) m := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hL.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r L d N := fun N hN => (hL.ratio_pos hN).le
  refine forward_residual_sound hr op hk hn x y k d rest p ctx hu hf hd ts s' h hreq _ _ _ _ (fun N => N ^ val A r d) hx hy
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2) (fun N _ => rfl)
    ⟨fun N _ => integral_nonneg fun ω => sq_nonneg _, fun N _ => div_nonneg (Finset.sum_nonneg fun l _ =>
      integral_nonneg fun ω => sq_nonneg _) (Nat.cast_nonneg _),
      fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩ (fun N hN => ?_)
  have hLpos : (0 : ℝ) < L N := count_pos_c hL N hN
  have hP : (0 : ℝ) < N ^ val A r d := Real.rpow_pos_of_pos (by linarith) _
  rw [residual_forward_identity_holds (L N) (a N) (x0 N) (b N) (hx2 N) (hb2 N) (horthX N) (horth N)]
  unfold sizeRatio
  field_simp

end TensorEngine.Rules
