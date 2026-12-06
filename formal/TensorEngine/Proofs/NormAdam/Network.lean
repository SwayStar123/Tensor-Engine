/- The network as a program: its program `Cfg.ofNet` (scale `NormNet.sN ε_norm`, regular iff ε_norm > 0 and its Adam
   part is), the executed network's state `init` from the program's Gaussian arrays and its Adam run. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.NormAdam.IdealPL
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

variable (c : Cfg)

/-! ### The executed network and its Adam run -/

abbrev Net := TensorEngine.Programs.NormAdam.Net
abbrev x0 := TensorEngine.Programs.NormAdam.x0
abbrev run := TensorEngine.Programs.NormAdam.run

variable (T : ℕ) {n : ℕ}

section Arrays

variable [AdamMlp.Plan c.adam]

abbrev aG (Ws : Idx (K T + 1) n → ℝ) : Fin n → Fin (K T) → ℝ := GenX.gvarsT (aMat T) aTr (Xexec c) n (K T) Ws
abbrev aA (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i => eg (aG c T Ws i)
abbrev aZ (Ws : Idx (K T + 1) n → ℝ) : Fin n → ℕ → ℝ := fun i e => execZ c (aA c T Ws) e i

end Arrays

def init (Ws : Idx (K T + 1) n → ℝ) : Net n :=
  NormAdam.netState c.toCfg (fun i => ![aA c T Ws i 0, 0], blk Ws 0, fun i => aA c T Ws i 1)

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

end TensorEngine.Programs.NormAdamExec
