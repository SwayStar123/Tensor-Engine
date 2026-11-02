/- The degree-p limits of the executed Adam network under the network's own iid N(0, 1) initialization
   (`adam_net_avg_all_degrees` of `StableDegree/AdamAll.lean` for `netLawD 2`): the degree-p convergence statement
   `ConvDeg` is, for each pseudo-Lipschitz test function, the program-array convergence that `avg_netLaw` reads off
   for the network (`stateQ` of `run` from `networkState`); nothing about degree 1 is used. -/
import TensorEngine.Proofs.NetLaw.Adam
import TensorEngine.Proofs.StableDegree.AdamAll

open Filter Topology

noncomputable section

namespace TensorEngine.Programs.StableDeg

open AdamMlp GenX Limits

variable {c : Cfg} {T : ℕ}

/-- **Degree-p program-array convergence of the trained quantities transports to the iid network law.** -/
theorem convDeg_netLaw (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) {p : ℕ}
    (h : ConvDeg p (fun _ Ws i d => netQ c T Ws (sel d).1 (sel d).2 i)
      (fun ξ d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
        (zStar c T (Fstar c T) (Gstar c T) ξ))) (f : (Fin D → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
        - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  avg_netLaw (Lip.continuous hc.act).measurable (Lip.continuous hc.dact).measurable
    (Lip.continuous hc.dl).measurable sel hf.continuous (h f L hf)

/-- **The executed Adam network from iid weights, every degree** (`adam_net_avg_all_degrees` under `netLawD 2`):
    same hypotheses (`Reg c`, nonzero limit pivots before every selected h2_t, t ≥ 1). -/
theorem adam_net_avg_all_degrees_network_law (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ)
    (hsel : ∀ d, (sel d).2 ≤ T)
    (hpiv : ∀ d, (sel d).1 = 2 → ∀ s < (sel d).2, cholRec (cls (aMat T) aTr) (GenX.gramG (aMat T) aTr (fun _ => 1)
        (idealPhi c (Fstar c T) (Gstar c T)) (bI s) (pTh c T (Fstar c T) (Gstar c T) (bI s))) (bI s) (bI s) ≠ 0)
    (p : ℕ) (f : (Fin D → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
        - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  convDeg_netLaw hc sel (adam_net_avg_all_degrees hc sel hsel hpiv p) f L hf

/-- No pivot hypothesis for selections without h2_t, t ≥ 1. -/
theorem adam_net_avg_all_degrees_no_pivot_network_law (hc : Reg c) {D : ℕ} (sel : Fin D → Fin 5 × ℕ)
    (hsel : ∀ d, (sel d).2 ≤ T) (hk : ∀ d, (sel d).1 = 2 → (sel d).2 = 0) (p : ℕ) (f : (Fin D → ℝ) → ℝ) (L : ℝ)
    (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
        - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  convDeg_netLaw hc sel (adam_net_avg_all_degrees_no_pivot hc sel hsel hk p) f L hf

/-- **The class of activations of `adam_net_avg_all_degrees_class`, iid network law.** -/
theorem adam_net_avg_all_degrees_class_network_law (hc : Reg c) (hη : c.η ≠ 0) (hinj : Function.Injective c.act)
    (hdact : ∀ x, c.dact x ≠ 0) (hdact2 : ∃ y1 y2, c.dact y1 ≠ c.dact y2)
    (hdl : ∀ t < T, c.dl (fLim c T (Fstar c T) (Gstar c T) t) ≠ 0) (hβ0 : 0 ≤ c.β₁) (hβ1 : c.β₁ < 1) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (p : ℕ) (f : (Fin D → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ c (run c (networkState θ) (sel d).2) (sel d).1 i) / n
        - ∫ ξ, f (fun d => trainQ c (sel d).1 (sel d).2 (uStar c T (Fstar c T) (Gstar c T) ξ)
          (zStar c T (Fstar c T) (Gstar c T) ξ)) ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  convDeg_netLaw hc sel (adam_net_avg_all_degrees_class hc hη hinj hdact hdact2 hdl hβ0 hβ1 sel hsel p) f L hf

/-- **tanh with the logistic loss, iid network law, every selection and degree.** -/
theorem adam_tanh_all_degrees_network_law (η β₁ β₂ e0 : ℝ) (T : ℕ) (hβ₂ : 0 < β₂) (hβ₂' : β₂ < 1) (he : 0 < e0)
    (hη : η ≠ 0) (hβ₁ : 0 ≤ β₁) (hβ₁' : β₁ < 1) {D : ℕ} (sel : Fin D → Fin 5 × ℕ) (hsel : ∀ d, (sel d).2 ≤ T)
    (p : ℕ) (f : (Fin D → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L p) :
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => netLawD 2 n
      {θ | ε ≤ |(∑ i, f fun d => stateQ (tanhCfg η β₁ β₂ e0) (run (tanhCfg η β₁ β₂ e0)
            (networkState θ) (sel d).2) (sel d).1 i) / n
        - ∫ ξ, f (fun d => trainQ (tanhCfg η β₁ β₂ e0) (sel d).1 (sel d).2
          (uStar (tanhCfg η β₁ β₂ e0) T (Fstar (tanhCfg η β₁ β₂ e0) T) (Gstar (tanhCfg η β₁ β₂ e0) T) ξ)
          (zStar (tanhCfg η β₁ β₂ e0) T (Fstar (tanhCfg η β₁ β₂ e0) T) (Gstar (tanhCfg η β₁ β₂ e0) T) ξ))
          ∂(stdPi (K T))|}) atTop (𝓝 0) :=
  convDeg_netLaw (reg_tanhCfg hβ₂ hβ₂' he) sel (adam_tanh_all_degrees η β₁ β₂ e0 T hβ₂ hβ₂' he hη hβ₁ hβ₁' sel hsel p)
    f L hf

end TensorEngine.Programs.StableDeg
