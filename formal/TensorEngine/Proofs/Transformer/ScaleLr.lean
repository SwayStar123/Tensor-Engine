/- The base lr scale η of `Cfg.scaleLr` in the executed transformer: the forward network of the scaled config is the
   scaled forward network (`tfF_scaleLr`, `FNet.net_scaleLr`), the limit own-update constants `ownLim` are
   nonnegative, and a positive summed constant gives `ConvergesPos` under the network's own law. -/
import TensorEngine.Proofs.Transformer.Limit

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamNet

/-- The generated network of a scaled forward network is the scaled generated network. -/
lemma FNet.net_scaleLr {Tag Mat Vec : Type} [Fintype Tag] [DecidableEq Tag] [DecidableEq Vec] [DecidableEq Mat]
    (F : FNet Tag Mat Vec) (η : ℝ) : (F.scaleLr η).net = F.net.scaleLr η := by
  have hg : (F.scaleLr η).grk = F.grk := by
    funext a
    rcases a with (a | a | a) | a <;> rfl
  have hi : (F.scaleLr η).gins = F.gins := by
    funext a
    rcases a with (a | a | a) | a <;> rfl
  have hm : (F.scaleLr η).gmgrad = F.gmgrad := rfl
  have hv : (F.scaleLr η).gvgrad = F.gvgrad := rfl
  unfold FNet.net Net.scaleLr
  simp only [hg, hi, hm, hv]
  rfl

end TensorEngine.Programs.AdamNet

namespace TensorEngine.Programs.Transformer

open AdamNet InProb

variable {c : Cfg}

/-- **The forward network of the scaled config is the scaled forward network**: only the lrs change, every
    group's by the factor η. -/
theorem tfF_scaleLr (c : Cfg) (η : ℝ) : tfF (c.scaleLr η) = (tfF c).scaleLr η := by
  have h1 : tfFins (c.scaleLr η) = tfFins c := by
    funext a
    cases a <;> rfl
  have h2 : (fun v => (c.scaleLr η).lr (Vec.group (c.scaleLr η) v)) = fun v => η * c.lr (Vec.group c v) := by
    funext v
    cases v <;> rfl
  have h3 : tfFveps (c.scaleLr η) = tfFveps c := by
    funext v
    cases v <;> rfl
  simp only [tfF, FNet.scaleLr, h1, h2, h3]
  congr 1
  funext v
  cases v <;> rfl

/-- Regularity does not involve the lrs. -/
lemma Reg.scaleLr (hc : Reg c) (η : ℝ) : Reg (c.scaleLr η) :=
  ⟨hc.dl, hc.act, hc.dact, hc.dactB, hc.εN, hc.β₂pos, hc.β₂lt, hc.eps⟩

lemma ownLimOf_nonneg (N : Net (tfF c).GTag (Mat c.L c.H) (Vec c.L c.d c.O)) (T t : ℕ) (g : Group c.L c.H)
    (p : Fin c.S) : 0 ≤ ownLimOf c N T t g p := by
  cases g with
  | readout => exact div_nonneg (sum_nonneg fun o _ => sq_nonneg _) (Nat.cast_nonneg _)
  | mat m => exact integral_nonneg fun ξ => sq_nonneg _
  | embed => exact integral_nonneg fun ξ => sq_nonneg _
  | gainA l => exact integral_nonneg fun ξ => sq_nonneg _
  | gainM l => exact integral_nonneg fun ξ => sq_nonneg _
  | gainF => exact integral_nonneg fun ξ => sq_nonneg _

/-- **The limit own update of the scaled config is that of the scaled network** (`tfF_scaleLr`). -/
lemma ownLim_scaleLr (η : ℝ) (T t : ℕ) (g : Group c.L c.H) (p : Fin c.S) :
    ownLim (c.scaleLr η) T t g p = ownLimOf c ((tfF c).net.scaleLr η) T t g p := by
  refine Eq.trans ?_ (congrArg (fun N => ownLimOf c N T t g p) (FNet.net_scaleLr (tfF c) η))
  dsimp only [ownLim]
  unfold ownLimOf
  rcases g with _ | m | _ | _ | _ | _
  all_goals dsimp only [matInRE]
  all_goals generalize hF : tfF (c.scaleLr η) = F'
  all_goals rw [tfF_scaleLr] at hF
  all_goals subst hF
  · rfl
  · cases m <;> rfl
  all_goals rfl

/-- **A positive summed limit gives convergence in probability to a positive constant under the network's law**
    (`own_program` transported by `cvP_of_toConst`). -/
theorem convergesPos_of_ownLim (hc : Reg c) {T t : ℕ} (ht : t + 1 ≤ T) (g : Group c.L c.H)
    (hpos : 0 < ∑ p, ownLim c T t g p) : ConvergesPos c (ownMs c g t) :=
  ⟨_, hpos, cvP_of_toConst c T (Φ := fun _ Ws => ∑ p, Stab.ms ((runW c T Ws t).own (runW c T Ws (t + 1)) g p))
    (fun _ => Finset.measurable_sum _ fun p _ => measurable_own hc g p _) (fun _ _ => rfl)
    (GenX.cvp_comp_vec (fun p => own_program hc ht g p) (c := fun v => ∑ p, v p)
      (continuous_finsetSum _ fun p _ => continuous_apply p).continuousAt)⟩

end TensorEngine.Programs.Transformer
