import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledAdmission
import TensorEngine.Proofs.BorelFeedback.VarDim.ControlledTransfer

open Set Filter MeasureTheory Finset
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.CtrlData

open Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {b : Coefficients L} {v : Convention} {D : WindowFamily C L}

lemma terminal (h : CtrlData P b K) (hD : Rate.RateClosed D.rate) (hk : k ≤ K)
    (hs : FamilyInvariant (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k)
    (c : C) {f : Row k × Row L → ℝ} (hf : CtrlTest P b (P.classTest c f)) :
    FamilyTerminalRows (P := P) (p := unitScales) (v := v) D (ctrlPolicy b) c f := by
  obtain ⟨⟨S,hS⟩,hr,ht⟩ := hs
  exact family_terminal_of_local hD ht (h.local_rows hD hk S hS hr c hf id (fun _ _ => rfl))

lemma seeds (h : CtrlData P b K) (hD : Rate.RateClosed D.rate) (hk : k < K)
    (hs : FamilyInvariant (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) k) :
    FamilySeedRates P v unitScales D (ctrlPolicy b) k := by
  intro t ht ε hε
  have ht' := h.terminal hD hk.le hs t.1 (h.seed hk t ht)
  have he (u : Row k) (θ : Row L) : t.2 (P.mask t.1 u,θ) = t.2 (u,θ) :=
    congrFun (seed_class_mask t ht) (u,θ)
  simpa only [FamilyTerminalRows,Program.realLimit,he] using ht' ε hε

lemma moments_transfer (h : CtrlData P b K) (hD : Rate.RateClosed D.rate) (hk : k < K)
    (S : WindowSupportFor (D := D) P v unitScales (ctrlPolicy b) (k+1))
    (hr : ReconstructionFor (D := D) P v unitScales (ctrlPolicy b) S)
    (ht : FamilyReducedRates (D := D) P v unitScales ctrlGrowth (ctrlPolicy b) (k+1)) :
    MomentTransfers P v unitScales (ctrlPolicy b) D k := by
  intro j hj ψ hψ
  let c := P.momentClass j
  let f (x : Row (k+1) × Row L) := ψ (GenX.restrRow hj.le x.1,prior j x.2)
  have hf : CtrlTest P b (P.classTest c f) := by
    have hh := h.tests.2 j
    rw [hψ] at hh
    have he (d : ℕ) (hjd : P.time j = d) : CtrlTest P b
        (P.classTest c (fun x : Row d × Row L => ψ (GenX.restrRow hjd.le x.1,prior j x.2))) := by
      subst d
      exact hh
    exact he _ hj
  exact h.local_rows hD hk S hr ht c hf _ (fun t u => embed_scalarBefore h.core.causal hk j hj t _ u 0)

end TensorEngine.BorelFeedback.VarDim.CtrlData
