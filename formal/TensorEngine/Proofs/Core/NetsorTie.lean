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
  η _ _ := by simp

/-- **The forward mask at every LP point.** The matrix law at the compiler's moved
    constants needs no pin. Homogeneous chains also have a pointwise product gain. -/
theorem limitOps_modelAt (hc : compile c = .ok p) {i : ℕ} (hi : (limitOps c .forward)[i]? = some true) :
    ∃ g r j, c.ops[i]? = some g ∧
      p.rows.find? (fun row => row.tensor == g.out && !row.backward) = some r ∧
      r.expr.init p.zeroVec = .g j ∧ j < p.forward ∧
      (∀ (μ : Model) (y : ℕ → ℝ), μ.Proved c → ∀ n, p.forwardLaw (modelAt c p μ y n) (fun _ => 1) n j g.out) ∧
      (p.atInit.scales j = true → ∀ (μ : Model) (y : ℕ → ℝ) (n : ℕ)
          (W : Idx (p.matrices μ) n → ℝ) (x : Fin n),
        p.val p.zeroVec (modelAt c p μ y n) W g.out false x =
          p.atInit.gainK (gaugeGain c p y n) j * p.val p.zeroVec μ W g.out false x) := by
  obtain ⟨g, r, j, hg, hf, he, hj, -, law, -⟩ := limitOps_gauge hc hi
  refine ⟨g, r, j, hg, hf, he, hj, fun μ y hμ n =>
    law (modelAt c p μ y n) (Model.Proved.loss hc hμ).1 _ n, fun hh μ y n W x => ?_⟩
  have hv : ∀ (ν : Model) (V : Idx (p.matrices ν) n → ℝ),
      p.val p.zeroVec ν V g.out false x = p.ev p.zeroVec ν V (.g j) x := by
    intro ν V
    rw [Prog.val_forward V _ x hf, ← p.ev_init ν V r.expr, he]
  exact (hv (modelAt c p μ y n) W).trans
    ((Prog.ev_gainK (μ := μ) (compile_wf hc) ((gaugeGain_bwdClass c p μ y).pos n) W j hj hh x).trans
      (congrArg (_ * ·) (hv μ W).symm))

/-- At each op where `restsOn` may replace forward premises, the valued term itself
    applies a fresh Gaussian matrix at every LP point. Its input is the compiled
    instruction's input at that point, not a homogeneity approximation. -/
theorem withLimit_forward {i : ℕ} (hi : (withLimit c).1.limit.mask.getD i false = true) :
    ∃ p g j, compile c = .ok p ∧ c.ops[i]? = some g ∧ j < p.forward ∧
      ∀ μ : Model, μ.Proved c → ∀ (y : ℕ → ℝ) (n : ℕ), 0 < n →
        ∃ (t : _root_.TensorEngine.Core.Term.Valued) (m sc : ℕ) (e : Expr) (hm : m < p.matrices μ),
          termOf g = some t ∧ p.instrs[j]? = some ⟨m, false, sc, e, false⟩ ∧
          FreshRow (n := n) ⟨m, hm⟩ ((modelAt c p μ y n).κ sc / Real.sqrt n)
            (fun W => p.ev p.zeroVec (modelAt c p μ y n) W e)
            (fun W x => t.eval (envOf c p μ y W g t) (outCoord c g t x)) := by
  have h := withLimit_limit hi
  cases hc : compile c with
  | error why => simp [limitOps, hc, List.getElem?_replicate] at h
  | ok p =>
    obtain ⟨g, r, j, hg, hr, -, hj, hlaw, -⟩ := limitOps_modelAt hc h
    refine ⟨p, g, j, rfl, hg, hj, fun μ hμ y n hn => ?_⟩
    have ha := List.any_eq_true.mpr ⟨r, List.mem_of_find?_eq_some hr, List.find?_some hr⟩
    have eq (W : Idx (p.matrices μ) n → ℝ) (x : Fin n) :=
      (compile_sound hc μ y n hn W).1 _ (List.mem_of_getElem? hg) x ha
    obtain ⟨t, ht, -⟩ := eq 0 ⟨0, hn⟩
    obtain ⟨m, sc, e, hm, he, law⟩ := hlaw μ y hμ n
    have one (W : Idx (p.matrices (modelAt c p μ y n)) n → ℝ) : scaleDraw (fun _ => 1) W = W := by
      funext a
      simp [scaleDraw]
    simp only [one, one_mul] at law
    refine ⟨t, m, sc, e, hm, ht, he, law.measurable, law.independent, fun W => ?_⟩
    refine Eq.trans ?_ (law.linear W)
    funext x
    obtain ⟨u, hu, hx⟩ := eq W x
    obtain rfl := Option.some.inj (ht.symm.trans hu)
    exact hx.symm

end TensorEngine.Core.Netsor
