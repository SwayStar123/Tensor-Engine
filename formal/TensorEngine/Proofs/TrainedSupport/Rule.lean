/- The two attained orders on the shipped mul backward readings. The
   multipliers here rescale rows of one run, not the optimizer trajectory. -/
import TensorEngine.Proofs.TrainedSupport.Block
import TensorEngine.Proofs.AdamNet.ProductRule

open MeasureTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet.Net.Gated

open TensorEngine.Rules Exp

variable {Tag Mat Vec : Type} [Fintype Tag] [Fintype Vec] [Fintype Mat]
  {net : Net Tag Mat Vec} {T t : ℕ} (B : net.Gated T) (A : Finset String) (r : String → ℝ)

def Attained (t : ℕ) (e : RE Tag Vec) (g b m : Exp) : Prop :=
  ∃ c C : ℝ, 0 < c ∧ ∀ᶠ n in atTop, ∀ i : Fin n, ∀ N : ℝ, 1 ≤ N →
    let energy := ∫ W, Ops.mulElem (N ^ val A r g * net.trained T t (B.dy.row B.i).expr W i)
      (N ^ val A r b * net.trained T t e W i) ^ 2 ∂matsLaw (net.nMat T) n
    c * N ^ (2 * val A r m) ≤ energy ∧ energy ≤ C * N ^ (2 * val A r m)

variable (hp : net.Poly) (hw : net.WF) (ht : t ≤ T)
include hp hw ht

private lemma attained {g b m : Exp} {e : RE Tag Vec}
    (he : e ∈ [B.lin.expr, RE.lip Ops.silu (B.act.row B.i).expr])
    (h : net.ProductScale A r T t (B.dy.row B.i).expr e g b m) :
    B.Attained A r t e g b m := by
  obtain ⟨C, hC⟩ := h.1
  obtain ⟨c, hc, h⟩ := h.2.mpr (B.support hp hw ht e he)
  exact ⟨c, C, hc, h.mono fun n hn i N hN => ⟨hn i N hN, hC n i N hN⟩⟩

/-- Neither a moment assumption nor a conditional GIA credit. The core
    must still verify the graph-to-IR and scaling hypotheses at every use. -/
theorem rule (op : OpInfo) (hk : op.kind = "mul") (g x y : Exp) (p : Option ParamScales)
    (factor : Option Exp) (a : Assumptions) (s : Effects) :
    ∃ mx my, (ruleBackward op [x, y] g p factor a).run s = .ok ([some mx, some my], s) ∧
      B.Attained A r t B.lin.expr g y mx ∧
      B.Attained A r t (.lip Ops.silu (B.act.row B.i).expr) g x my := by
  have ha : (RE.lip Ops.silu (B.act.row B.i).expr).Poly := ⟨⟨3 / 2, by norm_num, silu_lipschitz⟩, (B.act.row B.i).poly⟩
  obtain ⟨mx, my, h, h₁, h₂⟩ := mul_backward_rule A r hp hw ht (B.dy.row B.i).poly ha B.lin.poly
    op hk g x y p factor a s
  exact ⟨mx, my, h, B.attained A r hp hw ht (by simp) h₁, B.attained A r hp hw ht (by simp) h₂⟩

end TensorEngine.Programs.AdamNet.Net.Gated
