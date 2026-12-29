/- The point-to-network tie (O34): at every LP point `y`, the network the engine's rules describe there (each weight
   its base constant times n^(σ_y + α_y + its fixed factor)) is `compile`'s program at x* run with its base constants
   moved by `gaugeGain` (`compile_sound`, `CompileSound` at `y`), the program `ub_lift` lifts (`gaugeGain_bwdClass`). -/
import TensorEngine.Proofs.Core.NetsorTermPasses

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Solver TensorEngine.Rules TensorEngine.Core.Cert

variable {c : Cert} {p : Prog}

/-- The move `gaugeGain` is the abc rescaling with draws unscaled (τ = 1) and rates kept (η' = η) in `BwdClass`, the
    class `ub_lift` lifts over, and its model is `CompileSound`'s (`modelAt`). -/
theorem gaugeGain_bwdClass (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) :
    BwdClass μ (fun n => (modelAt c p μ y n).κ) (fun _ => μ.η) (fun _ _ => 1) (gaugeGain c p y) where
  pos n q := Real.rpow_pos_of_pos (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _
  κ _ _ := mul_one _
  η _ _ := by simp [modelAt]

/-- **The forward mask at every LP point.** Scaling the base constants as the compiler does gives
    exactly the product of the marked row's gauge factors, at every draw and width. -/
theorem limitOps_modelAt (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true)
    (μ : Model) (y : ℕ → ℝ) :
    ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r ∧
      r.expr.init p.zeroVec = .g j ∧ j < p.forward ∧ ∀ (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
      p.val p.zeroVec (modelAt c p μ y n) W g.out false x =
        p.atInit.gainK (gaugeGain c p y n) j * p.val p.zeroVec μ W g.out false x := by
  obtain ⟨-, -, g, r, j, hg, hf, he, hj, -, hh⟩ := limitOps_row hc hi
  refine ⟨g, r, j, hg, hf, he, hj, fun n W x => ?_⟩
  have hv : ∀ (ν : Model) (V : Idx (p.matrices ν) n → ℝ),
      p.val p.zeroVec ν V g.out false x = p.ev p.zeroVec ν V (.g j) x := by
    intro ν V
    rw [Prog.val_forward V _ x hf, ← p.ev_init ν V r.expr, he]
  exact (hv (modelAt c p μ y n) W).trans
    ((Prog.ev_gainK (μ := μ) (compile_wf hc) ((gaugeGain_bwdClass c p μ y).pos n) W j hj hh x).trans
      (congrArg (_ * ·) (hv μ W).symm))

end TensorEngine.Core.Netsor
