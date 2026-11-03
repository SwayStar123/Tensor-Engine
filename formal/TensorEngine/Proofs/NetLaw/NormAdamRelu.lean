/- The iid network law for T executed μP Adam steps of the relu RMS-normalised MLP with a trained gain, from the limit of
   `norm_adam_relu_limit` (`NetLaw/NormAdam.lean`, `out_netLaw` / `avg_netLaw`): relu' = heav is measurable, not
   Lipschitz, so the measurability hypotheses of the transport are used. -/
import TensorEngine.Proofs.NetLaw.NormAdam
import TensorEngine.Proofs.NormAdam.ReluLimit

open MeasureTheory Filter Topology

noncomputable section

namespace TensorEngine.Programs.NormAdamExec

open GenX GenX.NonSmooth Limits InProb

/-- relu, relu' = heav and a Lipschitz ℓ' are measurable. -/
lemma relu_measurable {c : NormAdam.Cfg} (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hdl : Lip c.dl) :
    Measurable c.act ∧ Measurable c.dact ∧ Measurable c.dl :=
  ⟨by rw [hact]; exact (Lip.continuous lip_relu).measurable, by rw [hdact]; exact measurable_heav,
    (Lip.continuous hdl).measurable⟩

variable {c : NormAdam.Cfg} {T : ℕ} (hact : c.act = Ops.relu) (hdact : c.dact = heav) (hdl : Lip c.dl)
  (hne : ∀ t < T, c.dl (outStar c T (Fstar c T) (Gstar c T) t) ≠ 0) (hη : c.η ≠ 0 ∨ c.ηG ≠ 0) (hγ : c.γ ≠ 0)
  (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) (hβ₂ : 0 < c.β₂) (hβ₂' : c.β₂ < 1) (hε : 0 < c.εAdam) (hεN : 0 < c.εNorm)

include hact hdact hdl hne hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hεN

/-- **iid network law, relu, ε_norm > 0**: the executed output after t ≤ T steps converges in probability to
    E[v*_t relu(h2*_t)]. -/
theorem norm_adam_relu_out_netLaw {t : ℕ} (ht : t ≤ T) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤ |NormAdam.outN c (run c (NormAdam.netState c θ) t)
      - ∫ ξ, vv c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t
        * c.act (h2 c (uStar c T (Fstar c T) (Gstar c T) ξ) (zStar c T (Fstar c T) (Gstar c T) ξ) t)
          ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  have ⟨ha, hd, hl⟩ := relu_measurable hact hdact hdl
  out_netLaw ha hd hl
    ((norm_adam_relu_limit c T hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hne hεN).1 t ht)

/-- **iid network law, relu, ε_norm > 0**: every degree-1 pseudo-Lipschitz average of the trained quantities
    converges in probability. -/
theorem norm_adam_relu_avg_netLaw {D : ℕ} (sel : Fin D → Fin 6 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) : ∀ ε : ℝ, 0 < ε →
    Tendsto (fun n => netLawD 2 n {θ | ε ≤
      |(∑ i, f fun d => stateQ c (run c (NormAdam.netState c θ) (sel d).2) (sel d).1 i) / n
      - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  have ⟨ha, hd, hl⟩ := relu_measurable hact hdact hdl
  avg_netLaw ha hd hl sel hf.continuous
    ((norm_adam_relu_limit c T hact hdact hdl hη hγ hβ0 hβ1 hβ₂ hβ₂' hε hne hεN).2 sel hsel hf)

end TensorEngine.Programs.NormAdamExec
