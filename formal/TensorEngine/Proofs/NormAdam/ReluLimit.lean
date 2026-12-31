/- The infinite-width limit of T executed μP Adam steps of the relu RMS-normalised MLP with a trained gain.

   For relu (act = relu, act' = 1[· > 0] = step(var 0), ℓ'(f*_t) ≠ 0, η ≠ 0 or η_G ≠ 0, γ ≠ 0, 0 ≤ β₁ < 1) the no-atom
   hypothesis `KinkFree` of the act-generic limit (`norm_adam_pw_out_limit`, `norm_adam_pw_eps0_limit`) is the theorem
   `norm_adam_relu_nullTop` (`kinkFree_step_iff`), for every program scale; so the limit holds with no atom
   hypothesis (only those ranges, which include ℓ' ≠ 0 at the limit outputs), for ε_norm > 0 (`norm_adam_relu_limit`) and for every
   ε_norm ≥ 0 (`norm_adam_relu_eps0_limit`: relu meets the half-line bound with y₀ = m = 1, and the no-atom
   hypothesis holds for every clipped program `clip c δ`, δ > 0). -/
import TensorEngine.Proofs.NormAdam.Eps0
import TensorEngine.Proofs.NormAdam.ReluNull

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth Limits InProb

/-- relu is the unit step in the no-atom condition: `KinkFree` of e = step(var 0) is `NullTop`. -/
lemma kinkFree_step_iff {p : Cfg} {T : ℕ} :
    KinkFree p T (.step (.var 0)) (Fstar p T) (Gstar p T) ↔ NullTop p T := by
  unfold KinkFree NullTop
  simp only [AdamMlp.noKink_step_var, Matrix.cons_val_zero]

/-- The conclusion of the limit at ε_norm > 0: the output after t ≤ T steps and every degree-1 pseudo-Lipschitz
    average of the trained quantities converge in probability to their limits over the limit rows. -/
def NetLimits (c : NormAdam.Cfg) (T : ℕ) : Prop :=
  (∀ t ≤ T, CvP (matsLaw (K T + 1)) (fun _ Ws => NormAdam.outN c (run c (init c T Ws) t))
    (∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
      * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
        ∂(stdPi (K T)))) ∧
  ∀ {D : ℕ} (sel : Fin D → Fin 6 × ℕ), (∀ d, (sel d).2 ≤ T) →
    ∀ {f : (Fin D → ℝ) → ℝ} {L : ℝ}, PseudoLipschitz f L 1 →
    CvP (matsLaw (K T + 1)) (fun n Ws => (∑ i, f fun d => netQ c T Ws (sel d).1 (sel d).2 i) / n)
      (∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T)))

/-- The Adam part of the relu network is regular. -/
lemma relu_regA {c : NormAdam.Cfg} (hact : c.act = Ops.relu) (hdl : Lip c.dl) (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1)
    (hε : 0 < c.εAdam) : AdamMlp.RegA c.adam :=
  ⟨by
    rw [NormAdam.Cfg.adam_act, hact]
    exact lip_relu, hdl, hβ₂, hβ₂', hε⟩

/-- relu with the logistic loss, gain initial value γ and learning rate ηG. -/
def reluCfg (η β₁ β₂ εA εN γ ηG : ℝ) : NormAdam.Cfg := ⟨Ops.relu, heav, dlogistic, η, β₁, β₂, εA, εN, γ, ηG⟩

/-- relu with the logistic loss meets the function hypotheses of `norm_adam_relu_limit` (ℓ' = `dlogistic` is Lipschitz
    and never 0). -/
lemma reluCfg_hyps (η β₁ β₂ εA εN γ ηG : ℝ) :
    (reluCfg η β₁ β₂ εA εN γ ηG).act = Ops.relu ∧ (reluCfg η β₁ β₂ εA εN γ ηG).dact = heav ∧
      Lip (reluCfg η β₁ β₂ εA εN γ ηG).dl ∧ ∀ f, (reluCfg η β₁ β₂ εA εN γ ηG).dl f ≠ 0 :=
  ⟨rfl, rfl, lip_dlogistic, dlogistic_ne_zero⟩

variable (c : NormAdam.Cfg) (T : ℕ) (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hdl : Lip c.dl)
  (hη : c.η ≠ 0 ∨ c.ηG ≠ 0) (hγ : c.γ ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1)
  (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.εAdam)

include hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε

/-- **The relu network's limit at ε_norm > 0**, when ℓ'(f*_t) ≠ 0 at the limit outputs (t < T). -/
theorem norm_adam_relu_limit (hne : ∀ t < T, c.dl (outStar c T (Fstar c T) (Gstar c T) t) ≠ 0)
    (hεN : 0 < c.εNorm) : NetLimits c T := by
  have hc := relu_regA hact hdl hβ₂ hβ₂' hε
  have hb : ∃ B, ∀ x, |c.dact x| ≤ B := ⟨1, fun x => hdact ▸ abs_heav_le x⟩
  have hk : KinkFree (c : Cfg) T (.step (.var 0)) (Fstar c T) (Gstar c T) :=
    kinkFree_step_iff.2 (norm_adam_relu_nullTop (c : Cfg) T (regA_ofNet hc hεN) hact hdact hne hη hγ hβ0 hβ1)
  exact ⟨fun t ht => norm_adam_pw_out_limit (e := .step (.var 0)) hc hb trivial (eval_step_var hdact) hεN hk ht,
    fun sel hsel f L hf => norm_adam_pw_net_avg_limit (e := .step (.var 0)) hc hb trivial (eval_step_var hdact) hεN hk sel hsel hf⟩

/-- **The relu network's limit at every ε_norm ≥ 0** (ε_norm = 0 included), when ℓ'(f*_t) ≠ 0 at the limit outputs
    of the clipped programs `clip c δ` for all small floors 0 < δ ≤ δ₁ (the programs the no-atom argument runs on). -/
theorem norm_adam_relu_eps0_limit
    (hne : ∃ δ₁, 0 < δ₁ ∧ ∀ δ, 0 < δ → δ ≤ δ₁ → ∀ t < T,
      c.dl (outStar (clip c δ) T (Fstar (clip c δ) T) (Gstar (clip c δ) T) t) ≠ 0) (hεN : 0 ≤ c.εNorm) :
    ∃ δ₀, 0 < δ₀ ∧ ∀ δ, 0 < δ → δ ≤ δ₀ → Eps0Limit c T δ := by
  obtain ⟨δ₁, hδ₁, hne⟩ := hne
  have hc := relu_regA hact hdl hβ₂ hβ₂' hε
  refine norm_adam_pw_eps0_limit (e := .step (.var 0)) hc ⟨1, fun x => hdact ▸ abs_heav_le x⟩ trivial (eval_step_var hdact) hεN
    ⟨1, 1, one_pos, Or.inl fun y hy => ?_⟩ T
    ⟨δ₁, hδ₁, fun δ hδ hδ1 => kinkFree_step_iff.2
      (norm_adam_relu_nullTop (clip c δ) T (reg_clip hc hεN hδ) hact hdact (hne δ hδ hδ1) hη hγ hβ0 hβ1)⟩
  rw [hact, Ops.relu_real]
  exact hy.trans ((le_max_left y 0).trans (le_abs_self _))

end TensorEngine.Programs.NormAdamExec
