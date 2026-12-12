import TensorEngine.Proofs.ParamControlled.ExtStageRegularity
import TensorEngine.Proofs.ParamControlled.OffRankPrefix

open Filter MeasureTheory ProbabilityTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M l : ℕ} (e : ExtSpec M l)

/-- Empirical parameters on the full resampled array. -/
abbrev terminalHat (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin e.K → ℝ) :=
  thetaHatG e.mat e.tr e.σ (e.atParam θ).φ (e.atParam θ).ψ e.K e.K E

/-- The resampled moment at the terminal stage. -/
abbrev terminalMoment := prefixMoment e e.K

/-- The terminal parameter array carried with the external parameter and last moment. -/
abbrev TerminalParam := (ParG e.K × (Fin l → ℝ)) × ℝ

/-- Populate the augmented terminal parameter from resampled columns. -/
abbrev terminalParam (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin e.K → ℝ) : TerminalParam e :=
  ((terminalHat e θ n E, θ), terminalMoment e θ n E)

/-- The starred value of the augmented terminal parameter. -/
abbrev terminalCenter : TerminalParam e :=
  ((e.limit.star e.K, e.center), e.limit.mstar e.K)

/-- Read the stored moments and append the separately carried terminal one. -/
def terminalMoments (v : TerminalParam e) : Fin (e.K+1) → ℝ :=
  Fin.snoc (fun b => pg v.1.1 4 b b) v.2

lemma terminalMoments_center : terminalMoments e (terminalCenter e) = fun b : Fin (e.K+1) => e.limit.mstar b := by
  funext b
  refine Fin.lastCases ?_ (fun j => ?_) b
  · simp [terminalMoments]
  · simp only [terminalMoments, Fin.snoc_castSucc, Fin.val_castSucc]
    exact pg_star4_eq e.mat e.tr e.σ e.limit.φ e.limit.ψ j.isLt

lemma terminalMoments_eq (θ : Fin l → ℝ) (n : ℕ) (E : Fin n → Fin e.K → ℝ) :
    terminalMoments e (terminalParam e θ n E) =
      fun b : Fin (e.K+1) => momF (e.atParam θ).ψ (resGen e.mat e.tr (xM e.σ (e.atParam θ).φ (e.atParam θ).ψ) e.K E) b := by
  let p := e.atParam θ
  have hv := rowInv_all e.mat e.tr e.σ p.φ p.ψ e.K le_rfl E
  funext b
  refine Fin.lastCases ?_ (fun j => ?_) b
  · simp only [terminalMoments, Fin.snoc_last] <;> rfl
  · rw [hv.1]
    simp only [terminalMoments, Fin.snoc_castSucc, Fin.val_castSucc]
    exact hv.2.2.2.2.2.2 j j.isLt

lemma terminalMoments_lip (v w : TerminalParam e) :
    ‖terminalMoments e v - terminalMoments e w‖ ≤ ‖v-w‖ := by
  apply (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2
  intro b
  refine Fin.lastCases ?_ (fun j => ?_) b
  · simp only [Pi.sub_apply, terminalMoments, Fin.snoc_last]
    exact norm_snd_le (v-w)
  · simp only [Pi.sub_apply, terminalMoments, Fin.snoc_castSucc]
    rw [Real.norm_eq_abs]
    exact ((pg_lipM 4 j j v.1.1 w.1.1).trans (norm_fst_le (v.1-w.1))).trans (norm_fst_le (v-w))

/-- Clip the read moments and covariate, ignoring the padding coordinate of the row. -/
def clippedReadout (f : e.Test) (δ : ℝ) (θ : Fin l → ℝ)
    (m u : Fin (e.K+1) → ℝ) : ℝ :=
  f (clampBox (fun b => e.limit.mstar b) δ m, clampBox e.center δ θ) (Fin.init u)

/-- The clipping of all read moments, including the terminal one, makes the test globally bounded in the parameters. -/
lemma clippedReadout_reg (f : e.Test) (hf : e.LocalTest f)
    {δ : ℝ} (hδ : 0 < δ) {C : ℝ} {p : ℕ} (hC : 0 ≤ C)
    (hg : ∀ (x : (Fin (e.K+1) → ℝ) × (Fin l → ℝ)) u,
      ‖x - ((fun b : Fin (e.K+1) => e.limit.mstar b), e.center)‖ ≤ δ →
      |f x u| ≤ C * (1 + ‖u‖)^p) :
    Measurable (covStack (clippedReadout e f δ)) ∧
    RegAt (covStack (clippedReadout e f δ))
      (fun ξ => Fin.append e.center (Fin.append (fun b => e.limit.mstar b)
        (Fin.snoc (e.limit.row e.K ξ) 0))) := by
  let a := e.K+1
  let m₀ : Fin a → ℝ := fun b => e.limit.mstar b
  let W (v : Fin (l+(a+a)) → ℝ) := fun i => v (Fin.castAdd (a+a) i)
  let M (v : Fin (l+(a+a)) → ℝ) := fun j => v (Fin.natAdd l (Fin.castAdd a j))
  let U (v : Fin (l+(a+a)) → ℝ) := fun j => v (Fin.natAdd l (Fin.natAdd a (Fin.castSucc j)))
  let unpack (v : Fin (l+(a+a)) → ℝ) :=
    ((clampBox m₀ δ (M v), clampBox e.center δ (W v)), U v)
  have hW : Continuous W := continuous_pi fun _ => continuous_apply _
  have hM : Continuous M := continuous_pi fun _ => continuous_apply _
  have hU : Continuous U := continuous_pi fun _ => continuous_apply _
  have hUnpack : Continuous unpack := ((continuous_clampBox m₀ δ).comp hM |>.prodMk
    ((continuous_clampBox e.center δ).comp hW)).prodMk hU
  refine ⟨hf.measurable.comp hUnpack.measurable, ⟨C,p,hC,?_⟩, ?_⟩
  · intro v
    change |f (unpack v).1 (U v)| ≤ C * (1+‖v‖)^p
    have hdist : ‖(unpack v).1 - (m₀, e.center)‖ ≤ δ :=
      max_le (clampBox_dist_le m₀ _ hδ.le) (clampBox_dist_le e.center _ hδ.le)
    have hu : ‖U v‖ ≤ ‖v‖ :=
      (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun i =>
        norm_le_pi_norm v (Fin.natAdd l (Fin.natAdd a (Fin.castSucc i)))
    exact (hg (unpack v).1 (U v) hdist).trans (by gcongr)
  · filter_upwards [hf.continuous] with ξ hξ
    have h0 := clampBox_eq (m₀ := m₀) (m := m₀) (δ := δ) (by simpa using hδ.le)
    have h1 := clampBox_eq (m₀ := e.center) (m := e.center) (δ := δ) (by simpa using hδ.le)
    have heq : unpack (Fin.append e.center (Fin.append m₀ (Fin.snoc (e.limit.row e.K ξ) 0))) =
        ((m₀, e.center), e.limit.row e.K ξ) := by
      simp only [unpack, W, M, U, h0, h1, Fin.append_left, Fin.append_right, Fin.snoc_castSucc]
    exact hξ.comp_of_eq hUnpack.continuousAt heq

/-- Evaluate the clipped readout on the row generated by the augmented parameter. -/
def clippedTerminal (r δ : ℝ) (f : e.Test) (v : TerminalParam e) (ξ : Fin e.K → ℝ) : ℝ :=
  f (clampBox (fun b => e.limit.mstar b) δ (terminalMoments e v), clampBox e.center δ v.1.2)
    (zG e.mat e.tr e.σ (e.atParam (clampBox e.center r v.1.2)).φ e.K v.1.1 ξ)

lemma clippedTerminal_locReg (r δ : ℝ) (f : e.Test)
    (reg : ExtStageLocReg e r e.K)
    (hm : Measurable (covStack (clippedReadout e f δ)))
    (hc : RegAt (covStack (clippedReadout e f δ))
      (fun ξ => Fin.append e.center (Fin.append (fun b => e.limit.mstar b)
        (Fin.snoc (e.limit.row e.K ξ) 0))))
    (hr : 0 < r) :
    LocReg (clippedTerminal e r δ f) (terminalCenter e) := by
  let v₀ := terminalCenter e
  let U (v : TerminalParam e) (ξ : Fin e.K → ℝ) : Fin (e.K+1) → ℝ :=
    Fin.snoc (α := fun _ => ℝ) (zG e.mat e.tr e.σ (e.atParam (clampBox e.center r v.1.2)).φ e.K v.1.1 ξ) 0
  have hTheta (j : Fin l) : LocReg (fun (v : TerminalParam e) (_ : Fin e.K → ℝ) => v.1.2 j) v₀ :=
    LocReg.param fun v w => ((norm_le_pi_norm (v.1.2-w.1.2) j).trans
      (norm_snd_le (v.1-w.1))).trans (norm_fst_le (v-w))
  have hM (j : Fin (e.K+1)) :
      LocReg (fun (v : TerminalParam e) (_ : Fin e.K → ℝ) => terminalMoments e v j) v₀ :=
    LocReg.param fun v w => (norm_le_pi_norm (terminalMoments e v - terminalMoments e w) j).trans
      (terminalMoments_lip e v w)
  have hU (j : Fin (e.K+1)) : LocReg (fun v ξ => U v ξ j) v₀ := by
    refine Fin.lastCases ?_ (fun b => ?_) j
    · simpa only [U, Fin.snoc_last] using (LocReg.const (Θ := TerminalParam e) (K := e.K) (θ₀ := v₀) 0)
    · simp only [U, Fin.snoc_castSucc]
      exact (reg.state b 0).comp_map (g := Prod.fst) rfl (fun v w => norm_fst_le (v-w))
        (r := id) measurable_id (fun _ => le_rfl) Measure.map_id
  have h0 : clampBox e.center r e.center = e.center := clampBox_eq (by simpa using hr.le)
  have hc' : RegAt (covStack (clippedReadout e f δ)) (fun ξ => Fin.append v₀.1.2
      (Fin.append (terminalMoments e v₀) (U v₀ ξ))) := by
    simp only [U, v₀, terminalCenter, h0, terminalMoments_center]
    exact hc
  unfold clippedTerminal
  have hl := locReg_covApp hm hTheta hM hU hc'
  simp only [clippedReadout, U, Fin.init_snoc] at hl
  exact hl

end TensorEngine.Programs.GenX.ParamControlled
