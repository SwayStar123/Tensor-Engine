/- The network as a program: its program `Cfg.ofNet` (scale `NormNet.sN ε_norm`, regular iff ε_norm > 0 and its Adam
   part is) and the executed network's state `init` from the program's Gaussian arrays (matrix 0 is W, matrices 1 and
   2 the row sums that give U's column 0 and v). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.Layout
import TensorEngine.Proofs.NormAdam.NetRun
import TensorEngine.Proofs.NormAdam.Run
import TensorEngine.Proofs.NormLimit.ScaleFn

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX

/-- The network's program: s = `NormNet.sN ε_norm`. -/
@[coe] def Cfg.ofNet (c : NormAdam.Cfg) : Cfg := ⟨c, NormNet.sN c.εNorm⟩

instance : Coe NormAdam.Cfg Cfg := ⟨Cfg.ofNet⟩

@[simp] lemma Cfg.ofNet_toCfg (c : NormAdam.Cfg) : (c : Cfg).toCfg = c := rfl
@[simp] lemma Cfg.ofNet_scale (c : NormAdam.Cfg) : (c : Cfg).scale = NormNet.sN c.εNorm := rfl

abbrev Net := TensorEngine.Programs.NormAdam.Net
abbrev x0 := TensorEngine.Programs.NormAdam.x0
abbrev run := TensorEngine.Programs.NormAdam.run

variable (c : NormAdam.Cfg) (T : ℕ) {n : ℕ}

/-- The network's weights from the program's arrays: U = [row sum of matrix 1, 0], W = matrix 0, v = row sum of
    matrix 2. -/
def initUWv (Ws : Idx (K T + 1) n → ℝ) : (Fin n → Fin 2 → ℝ) × (Fin n → Fin n → ℝ) × (Fin n → ℝ) :=
  (fun i => ![Ops.linear (1 / Real.sqrt n) (blk Ws ⟨1, by unfold K; omega⟩) (fun _ => 1) i, 0], blk Ws 0,
    fun i => Ops.linear (1 / Real.sqrt n) (blk Ws ⟨2, by unfold K; omega⟩) (fun _ => 1) i)

/-- The executed network read from the program's arrays: gain γ, Adam moments 0. -/
def init (Ws : Idx (K T + 1) n → ℝ) : Net n := NormAdam.netState c (initUWv T Ws)

/-! ### Regularity of the network's program -/

lemma sN_pos {ε : ℝ} (hε : 0 < ε) (m : ℝ) : 0 < NormNet.sN ε m :=
  one_div_pos.2 (Real.sqrt_pos.2 (add_pos_of_nonneg_of_pos (le_max_right _ _) hε))

/-- The network's program is regular iff its Adam part is and ε_norm > 0. -/
lemma reg_ofNet_iff {c : NormAdam.Cfg} : Reg c ↔ AdamMlp.Reg c.adam ∧ 0 < c.εNorm := by
  refine ⟨fun hc => ⟨hc.adam, ?_⟩, fun ⟨hc, hε⟩ =>
    ⟨hc.act, hc.dact, hc.dl, hc.actB, hc.dactB, hc.β₂pos, hc.β₂lt, hc.εpos, NormNet.sN_lip hε, sN_pos hε⟩⟩
  have h := hc.scalePos 0
  simp only [Cfg.ofNet_scale, NormNet.sN, max_self, zero_add, one_div, inv_pos] at h
  exact Real.sqrt_pos.1 h

/-- The network's program is act-generically regular when its Adam part is and ε_norm > 0. -/
lemma regA_ofNet {c : NormAdam.Cfg} (hc : AdamMlp.RegA c.adam) (hε : 0 < c.εNorm) : RegA c :=
  ⟨hc.act, hc.dl, hc.β₂pos, hc.β₂lt, hc.εpos, NormNet.sN_lip hε, sN_pos hε⟩

/-- The network's program has the executed scale at every state. -/
lemma scaleOK_ofNet (c : NormAdam.Cfg) (S : Net n) : AsNet.ScaleOK (c : Cfg) S := by
  show NormNet.sN c.εNorm _ = _
  exact NormNet.sN_of_nonneg _ (Ops.meanSquare_nonneg n _)

end TensorEngine.Programs.NormAdamExec
