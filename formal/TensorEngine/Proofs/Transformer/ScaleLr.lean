/- The base lr scale η of `Cfg.scaleLr` in the executed transformer (task 44, B6): the IR of the scaled config is the
   scaled IR (`tfNet_scaleLr`), the limit own-update constants `ownLim` are nonnegative, and a positive summed constant
   gives `ConvergesPos` under the network's own law. -/
import TensorEngine.Proofs.Transformer.Limit
import TensorEngine.Proofs.Transformer.InitPos
import TensorEngine.Proofs.AdamNet.VecPos

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet InProb

variable {c : Cfg}

/-- **The IR of the scaled config is the scaled IR**: only the lrs change, every group's by the factor η. -/
theorem tfNet_scaleLr (c : Cfg) (η : ℝ) : tfNet (c.scaleLr η) = (tfNet c).scaleLr η := by
  have h1 : ins (c.scaleLr η) = ins c := by
    funext a
    cases a <;> rfl
  have h2 : mgrad (c.scaleLr η) = mgrad c := by
    funext a
    cases a <;> rfl
  have h3 : vgrad (c.scaleLr η) = vgrad c := by
    funext a
    cases a <;> rfl
  have h4 : veps (c.scaleLr η) = veps c := by
    funext a
    cases a <;> rfl
  have h5 : ∀ v, (c.scaleLr η).lr (Vec.group (c.scaleLr η) v) = η * c.lr (Vec.group c v) := by
    intro v
    cases v <;> rfl
  unfold tfNet Net.scaleLr
  simp only [h1, h2, h3, h4, h5]
  congr 1
  funext v
  cases v <;> rfl

/-- Regularity does not involve the lrs. -/
lemma Reg.scaleLr (hc : Reg c) (η : ℝ) : Reg (c.scaleLr η) :=
  ⟨hc.dl, hc.act, hc.dact, hc.dactB, hc.εN, hc.β₂pos, hc.β₂lt, hc.eps⟩

lemma ownLim_nonneg (T t : ℕ) (g : Group c.L c.H) (p : Fin c.S) : 0 ≤ ownLim c T t g p := by
  cases g with
  | readout => exact div_nonneg (sum_nonneg fun o _ => sq_nonneg _) (Nat.cast_nonneg _)
  | mat m => exact integral_nonneg fun ξ => sq_nonneg _
  | embed => exact integral_nonneg fun ξ => sq_nonneg _
  | gainA l => exact integral_nonneg fun ξ => sq_nonneg _
  | gainM l => exact integral_nonneg fun ξ => sq_nonneg _
  | gainF => exact integral_nonneg fun ξ => sq_nonneg _

/-- **A positive summed limit gives convergence in probability to a positive constant under the network's law**
    (`own_program` transported by `cvP_of_toConst`). -/
theorem convergesPos_of_ownLim (hc : Reg c) {T t : ℕ} (ht : t + 1 ≤ T) (g : Group c.L c.H)
    (hpos : 0 < ∑ p, ownLim c T t g p) : ConvergesPos c (ownMs c g t) :=
  ⟨_, hpos, cvP_of_toConst c T (Φ := fun _ Ws => ∑ p, Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p))
    (fun _ => Finset.measurable_sum _ fun p _ => measurable_own hc g p _) (fun _ _ => rfl)
    (toConst_comp_pi (X := fun p _ Ws => Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p))
      (a := fun p => ownLim c T t g p) (fun p => own_program hc ht g p) (fun v => ∑ p, v p)
      (continuous_finsetSum _ fun p _ => continuous_apply p).continuousAt)⟩

end TensorEngine.Programs.Transformer
