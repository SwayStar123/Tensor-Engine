-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.StageAverages
import TensorEngine.Proofs.Programs.NonSmooth.Reg

open Filter MeasureTheory Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {M : ℕ} {p : Spec M} {I : (ℕ → ℝ≥0∞) → Prop}

/-- Assemble convergence stage by stage from the independent new-row slots. -/
lemma thetaHatA_cvI (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hP : p.pivots I k) :
    ∀ k' ≤ k, StageCvI p I k' := by
  intro k' hk'
  induction k' with
  | zero => intro s; exact s.elim0
  | succ a ih =>
    have ha : a < p.K := hk'.trans hk
    have h := ih (Nat.le_of_succ_le hk')
    have hOK : p.pivots I (a+1) :=
      fun u j hu hj hua hm => hP u j hu hj (hua.trans_le hk') hm
    refine stageCvI_grow p I hI h fun q => ?_
    fin_cases q
    · exact stageSlot_zero p hI hA ha hOK h
    · exact stageSlot_noise p hI hA ha h
    · exact stageSlot_transpose p hI hA ha h (stageGram_cholesky p hI hA ha hOK h)
    · exact stageSlot_inverse p hI hA ha hOK h
    · exact stageSlot_moment p hI hA ha h

lemma cvI_rows_of_resample (hA : p.Global) {k : ℕ} {F : ∀ n, (Fin n → Fin k → ℝ) → ℝ}
    (hF : ∀ n, Measurable (F n)) {c : ℝ}
    (h : CvI I (fun n => Limits.weightLaw n k)
      (fun n E => F n (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k E)) c) :
    CvI I (matsLaw M) (fun n W => F n (p.rows k n W)) c := by
  intro ε hε
  have hX := meas_xM_A p.σ hA.1 hA.2.1
  have heq (n : ℕ) : matsLaw M n {W | ε ≤ |F n (p.rows k n W) - c|} =
      Limits.weightLaw n k {E | ε ≤ |F n (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k E) - c|} := by
    let A := {G | ε ≤ |F n G - c|}
    have hAm : MeasurableSet A := measurableSet_le measurable_const ((hF n).sub_const c).abs
    calc
      _ = ((matsLaw M n).map (p.rows k n)) A :=
        (Measure.map_apply (measurable_gvarsTM p.mat p.tr p.σ hX k) hAm).symm
      _ = ((Limits.weightLaw n k).map (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k)) A :=
        congrArg (fun μ : Measure _ => μ A) (resampleGen_law p.mat p.tr _ hX k)
      _ = _ := Measure.map_apply (measurable_resGen p.mat p.tr _ hX k) hAm
  simpa only [heq] using h ε hε

private lemma resampled_mom_lt {n k b : ℕ} (hk : k ≤ p.K) (hb : b < k) (E : Fin n → Fin k → ℝ) :
    momF p.ψ (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k E) b =
      pg (thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E) 4 b b := by
  have h := rowInv_all p.mat p.tr p.σ p.φ p.ψ (K := p.K) k hk E
  rw [h.1, h.2.2.2.2.2.2 b hb]

private lemma resampled_mom_top_cvI (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ}
    (hk : k ≤ p.K) (hθ : StageCvI p I k) :
    CvI I (fun n => Limits.weightLaw n k)
      (fun _ E => momF p.ψ (resGen p.mat p.tr (xM p.σ p.φ p.ψ) k E) k) (p.mstar k) := by
  have hreg := locReg_mom_zGA p.mat p.tr p.σ hA.1 hA.2.1 (p.star k)
    (contAt_star p.mat p.tr p.σ hA hk) (hA.2.2.2 k hk)
  have h := lln_param_reg_I hI hreg (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E)
    (cvI_norm_parGM hI hθ)
  refine h.congr (fun n E => ?_)
  symm
  have hrow := rowInv_all p.mat p.tr p.σ p.φ p.ψ (K := p.K) k hk E
  rw [hrow.1, momF_eq, dif_pos le_rfl]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  funext b
  exact (hrow.2.2.2.2.2.2 b b.isLt).symm

/-- Stagewise moment readout from convergence of its resampled parameter array. -/
lemma moment_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E s t q) (p.star k s t q)) :
    ∀ b ≤ k, CvI I (matsLaw M) (p.moment k b) (p.mstar b) := by
  intro b hb
  refine cvI_rows_of_resample hA (fun _ => measurable_momF_A hA.2.1 b) ?_
  rcases hb.lt_or_eq with hlt | rfl
  · let j : Fin k := ⟨b, hlt⟩
    have hlim : p.star k j j 4 = p.mstar b := by
      calc
        _ = pg (p.star k) 4 b b := by simp only [pg, dite_eq_left hlt, j]
        _ = _ := momStar_eq p.mat p.tr p.σ p.φ p.ψ (K := p.K) hlt
    refine ((hθ j j 4).congr_lim hlim).congr fun n E => ?_
    rw [resampled_mom_lt (p := p) hk hlt E]
    simp only [pg, dite_eq_left hlt] <;> rfl
  · exact resampled_mom_top_cvI hI hA hk hθ

/-- Row readout by transport of the regular LLN. -/
lemma row_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global) {k : ℕ} (hk : k ≤ p.K)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n k)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E s t q) (p.star k s t q))
    (f : (Fin k → ℝ) → ℝ) (hm : Measurable f) (hr : RegAt f (p.row k)) :
    CvI I (matsLaw M) (fun n W => (∑ i, f (p.rows k n W i)) / n)
      (∫ ξ, f (p.row k ξ) ∂(stdPi k)) := by
  have hC := contAt_star p.mat p.tr p.σ hA hk
  obtain ⟨⟨_, _, _, hb⟩, hc⟩ := hr
  have hreg : LocReg (fun θ e => f (zG p.mat p.tr p.σ p.φ k θ e)) (p.star k) :=
    LocReg.comp_cont hm hb (F := fun j θ e => stG p.mat p.tr p.σ p.φ k θ e j 0)
      (fun j => locReg_stGA p.mat p.tr p.σ hA.1 k _ hC j 0) hc
  have h := lln_param_reg_I hI hreg (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k E)
    (cvI_norm_parGM hI hθ)
  refine cvI_rows_of_resample hA (fun n =>
    (Finset.measurable_sum (f := fun i (G : Fin n → Fin k → ℝ) => f (G i)) _ fun i _ =>
      hm.comp (measurable_pi_apply i)).div_const _) (h.congr fun n E => ?_)
  rw [(rowInv_all p.mat p.tr p.σ p.φ p.ψ (K := p.K) k hk E).1]

/-- The moment-reading readout uses ParG K × ℝ, adding the final moment to the stored ones. -/
lemma readout_cvI_of_theta (hI : RateIdeal I 2) (hA : p.Global)
    (hθ : ∀ s t q, CvI I (fun n => Limits.weightLaw n p.K)
      (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K p.K E s t q) (p.star p.K s t q))
    (f : p.Test) (hf : p.GlobalTest f) :
    CvI I (matsLaw M) (p.average f) (p.expect f) := by
  let Params := ParG p.K × ℝ
  let v₀ : Params := (p.star p.K, p.mstar p.K)
  let F (v : Params) (ξ : Fin p.K → ℝ) :=
    Fin.append (Fin.snoc (fun b : Fin p.K => pg v.1 4 b b) v.2) (zG p.mat p.tr p.σ p.φ p.K v.1 ξ)
  let G (w : Fin ((p.K+1)+p.K) → ℝ) :=
    f (fun b => w (Fin.castAdd p.K b)) (fun j => w (Fin.natAdd (p.K+1) j))
  let split (w : Fin ((p.K+1)+p.K) → ℝ) : (Fin (p.K+1) → ℝ) × (Fin p.K → ℝ) :=
    (fun b => w (Fin.castAdd p.K b), fun j => w (Fin.natAdd (p.K+1) j))
  have hsplit : Continuous split :=
    (continuous_pi fun b => continuous_apply (Fin.castAdd p.K b)).prodMk
      (continuous_pi fun j => continuous_apply (Fin.natAdd (p.K+1) j))
  have hGm : Measurable G := hf.1.comp hsplit.measurable
  obtain ⟨⟨C, r, hC, hbound⟩, hcts⟩ := hf.2
  have hGb (w : Fin ((p.K+1)+p.K) → ℝ) : |G w| ≤ C * (1 + ‖w‖)^r := by
    have hpos : 0 ≤ 1 + ‖split w‖ := by positivity
    refine (hbound (split w)).trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ hpos (add_le_add le_rfl ?_) r) hC)
    exact norm_prod_le_iff.2
      ⟨(pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun b => norm_le_pi_norm w (Fin.castAdd p.K b),
       (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun j => norm_le_pi_norm w (Fin.natAdd (p.K+1) j)⟩
  have hM : Fin.snoc (fun b : Fin p.K => pg (p.star p.K) 4 b b) (p.mstar p.K) =
      fun b : Fin (p.K+1) => p.mstar b := by
    funext b
    refine Fin.lastCases (by simp) (fun j => ?_) b
    rw [Fin.snoc_castSucc]
    exact momStar_eq p.mat p.tr p.σ p.φ p.ψ j.isLt
  have hcenter (ξ : Fin p.K → ℝ) : split (F v₀ ξ) = ((fun b : Fin (p.K+1) => p.mstar b), p.row p.K ξ) := by
    change split (Fin.append (Fin.snoc (fun b : Fin p.K => pg (p.star p.K) 4 b b) (p.mstar p.K))
      (p.row p.K ξ)) = _
    rw [hM]
    simp only [split, Fin.append_left, Fin.append_right]
  have hGc : ∀ᵐ ξ ∂(stdPi p.K), ContinuousAt G (F v₀ ξ) := by
    filter_upwards [hcts] with ξ hξ
    have hh : ContinuousAt (Function.uncurry f) (split (F v₀ ξ)) := by rw [hcenter]; exact hξ
    exact hh.comp (x := F v₀ ξ) hsplit.continuousAt
  have lift {H : ParG p.K → (Fin p.K → ℝ) → ℝ} (hH : LocReg H (p.star p.K)) :
      LocReg (fun (v : Params) ξ => H v.1 ξ) v₀ :=
    hH.comp_map (g := Prod.fst) rfl (fun a b => norm_fst_le (a-b))
      measurable_id (fun _ => le_rfl) Measure.map_id
  have hCoord (i : Fin ((p.K+1)+p.K)) : LocReg (fun v ξ => F v ξ i) v₀ := by
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i
    · refine Fin.lastCases ?_ (fun b => ?_) j
      · simpa only [F, Fin.append_left, Fin.snoc_last] using
          (LocReg.param (θ₀ := v₀) (K := p.K) (f := Prod.snd) fun a b => by
            rw [← Real.norm_eq_abs]; exact norm_snd_le (a-b))
      · simp only [F, Fin.append_left, Fin.snoc_castSucc]
        exact lift (locReg_pgM _ 4 b b)
    · simp only [F, Fin.append_right, zG]
      exact lift (locReg_stGA p.mat p.tr p.σ hA.1 p.K _ (contAt_star p.mat p.tr p.σ hA le_rfl) j 0)
  have hReg := LocReg.comp_cont hGm hGb hCoord hGc
  let θ (n : ℕ) (E : Fin n → Fin p.K → ℝ) := thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K p.K E
  let m (n : ℕ) (E : Fin n → Fin p.K → ℝ) := momF p.ψ (resGen p.mat p.tr (xM p.σ p.φ p.ψ) p.K E) p.K
  have hm := resampled_mom_top_cvI hI hA le_rfl hθ
  have hclose : ∀ ε > 0, I fun n => Limits.weightLaw n p.K {E | ε ≤ ‖(θ n E, m n E) - v₀‖} := by
    intro ε hε
    refine hI.mono (fun n => (measure_mono fun E hE => ?_).trans (measure_union_le _ _))
      (hI.add (cvI_norm_parGM hI hθ ε hε) (hm ε hε))
    change ε ≤ max ‖θ n E - p.star p.K‖ |m n E - p.mstar p.K| at hE
    exact le_max_iff.mp hE
  have h := lln_param_reg_I hI hReg (fun n E => (θ n E, m n E)) hclose
  have hex : (∫ ξ, G (F v₀ ξ) ∂(stdPi p.K)) = p.expect f := by
    apply integral_congr_ae
    exact Eventually.of_forall fun ξ => congrArg (Function.uncurry f) (hcenter ξ)
  let observe (n : ℕ) (Y : Fin n → Fin p.K → ℝ) :=
    (∑ i, f (fun b : Fin (p.K+1) => momF p.ψ Y b) (Y i)) / n
  have ho (n : ℕ) : Measurable (observe n) := by
    have hm : Measurable (fun Y : Fin n → Fin p.K → ℝ => fun b : Fin (p.K+1) => momF p.ψ Y b) :=
      measurable_pi_iff.2 fun b => measurable_momF_A hA.2.1 b
    unfold observe
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    exact hf.1.comp (hm.prodMk (measurable_pi_apply i))
  refine cvI_rows_of_resample hA ho ((h.congr_lim hex).congr fun n E => ?_)
  let Y := resGen p.mat p.tr (xM p.σ p.φ p.ψ) p.K E
  have hrow := (rowInv_all p.mat p.tr p.σ p.φ p.ψ (K := p.K) p.K le_rfl E).1
  have hMom : Fin.snoc (fun b : Fin p.K => pg (θ n E) 4 b b) (m n E) =
      fun b : Fin (p.K+1) => momF p.ψ Y b := by
    funext b
    refine Fin.lastCases (by simp only [Fin.snoc_last, Fin.val_last, m, Y]) (fun j => ?_) b
    rw [Fin.snoc_castSucc]
    exact (resampled_mom_lt (p := p) le_rfl j.isLt E).symm
  unfold observe
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  change G (Fin.append (Fin.snoc (fun b => pg (θ n E) 4 b b) (m n E))
    (zG p.mat p.tr p.σ p.φ p.K (θ n E) (E i))) =
      f (fun b : Fin (p.K+1) => momF p.ψ Y b) (Y i)
  rw [hMom]
  simp only [G, Fin.append_left, Fin.append_right]
  exact congrArg (f _) (congrFun hrow i).symm

/-- P447b Thm 2.2a, packaged as GlobalStage plus convergence of the resampled parameters. -/
theorem global_stage_rate (hI : RateIdeal I 2) :
    GlobalStage I ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots I k →
      ∀ k' ≤ k, ∀ s t q, CvI I (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) := by
  refine ⟨?_, fun _ hA _ hk hP => thetaHatA_cvI hI hA hk hP⟩
  intro M p hA k hk hP
  have hθ := thetaHatA_cvI hI hA hk hP k le_rfl
  refine ⟨moment_cvI_of_theta hI hA hk hθ, row_cvI_of_theta hI hA hk hθ, ?_⟩
  rintro rfl
  exact readout_cvI_of_theta hI hA hθ

/-- P447b Thm 1.4, the probability instance (including the m_K-reading tests). -/
theorem global_stage_prob :
    GlobalStage ProbRate ∧ (∀ {M : ℕ} (p : Spec M), p.Global → ∀ k ≤ p.K, p.pivots ProbRate k →
      ∀ k' ≤ k, ∀ s t q, CvI ProbRate (fun n => Limits.weightLaw n k')
        (fun _ E => thetaHatG p.mat p.tr p.σ p.φ p.ψ p.K k' E s t q) (p.star k' s t q)) :=
  global_stage_rate rateIdeal_probRate

#print axioms global_stage_rate
#print axioms global_stage_prob

end TensorEngine.Programs.GenX.ParamControlled
