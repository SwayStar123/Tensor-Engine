import TensorEngine.Proofs.BorelFeedback.VarDim.DecoderExecution
import TensorEngine.Proofs.BorelFeedback.VarDim.DecoderRates
import TensorEngine.Proofs.LearningRateTransfer.Instance.Window.Mixture

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward VardimRate

private def badInput (N : ℕ) : Set (Row N × Row N) :=
  Prod.fst ⁻¹' {u | |winAvg N u| ≤ (2:ℝ)⁻¹ ^ N} ∪
  Prod.snd ⁻¹' {v | (driftBase/2)/logScale N ≤ |winAvg N v|} ∪
  Prod.snd ⁻¹' {v | winAvg N (fun i => |v i|) < 4*driftBase/2}

private lemma badInput_vanishes :
    Tendsto (fun n => ((stdPi n).prod (stdPi n)) (badInput n)) atTop (𝓝 0) := by
  have ht := (decoder_switch.add decoder_mean_lln).add decoder_abs_lln
  simp only [add_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le) (Eventually.of_forall fun n => ?_)
  let μ := stdPi n
  have hf (s : Set (Row n)) : (μ.prod μ) (Prod.fst ⁻¹' s) ≤ μ s := by
    refine (Measure.le_map_apply measurable_fst.aemeasurable _).trans_eq ?_
    rw [Measure.map_fst_prod,measure_univ,one_smul]
  have hs (s : Set (Row n)) : (μ.prod μ) (Prod.snd ⁻¹' s) ≤ μ s := by
    refine (Measure.le_map_apply measurable_snd.aemeasurable _).trans_eq ?_
    rw [Measure.map_snd_prod,measure_univ,one_smul]
  exact (measure_union_le _ _).trans (add_le_add
    ((measure_union_le _ _).trans (add_le_add (hf _) (hs _))) (hs _))

private lemma aligned_shift (D : Decoder76) (hD : GoodDecoder76 D)
    {N m : ℕ} (hm : 0 < m) (he : N = m^2)
    (hL : 12 * logScale N ≤ √(m:ℝ) * ((driftBase/2) / logScale N)) :
    ∀ᵐ u ∂(stdPi N).prod (stdPi N), u ∉ badInput N → 12 * logScale N ≤ shift76 D m u := by
  have hN : 0 < N := by
    rw [he]
    positivity
  have hgood := hD.2.2.2.2.2.2.2.2.2 N hN
  filter_upwards [hgood] with x hx
  intro hg
  have ha : (2:ℝ)⁻¹ ^ N < |winAvg N x.1| := lt_of_not_ge (fun h => hg (.inl (.inl h)))
  have hb : |winAvg N x.2| < (driftBase/2)/logScale N := lt_of_not_ge (fun h => hg (.inl (.inr h)))
  have hc : 4*driftBase/2 ≤ winAvg N (fun i => |x.2 i|) := le_of_not_gt (fun h => hg (.inr h))
  obtain ⟨hamp,_,hsin⟩ := hx ha
  have hl := logScale_pos N
  have hpt (i : Fin N) : x.2 i + |x.2 i| * ((1/2)/logScale N) ≤ x.2 i * steer76 D x i := by
    let s := Real.sin (x.1 i / D.frequency (decoderInput76 D x.1 x.2))
    have hh : 1/2 < s * Real.sign (x.2 i) := hsin i
    have hsign : |x.2 i| * Real.sign (x.2 i) = x.2 i := by
      rcases lt_trichotomy (x.2 i) 0 with h|h|h
      · simp [Real.sign_of_neg h,abs_of_neg h]
      · simp [h]
      · simp [Real.sign_of_pos h,abs_of_pos h]
    have hm := mul_le_mul_of_nonneg_left hh.le (abs_nonneg (x.2 i))
    rw [mul_comm s,← mul_assoc,hsign] at hm
    change x.2 i + _ ≤ x.2 i * (1 + D.amplitude (decoderInput76 D x.1 x.2) * s)
    rw [hamp]
    change _ ≤ x.2 i * (1 + (logScale N)⁻¹ * s)
    rw [div_eq_mul_inv (1/2:ℝ) (logScale N)]
    linarith [mul_le_mul_of_nonneg_right hm (inv_nonneg.2 hl.le)]
  have hsum : winAvg N x.2 + winAvg N (fun i => |x.2 i|) * ((1/2)/logScale N) ≤
      winAvg N (fun i => x.2 i * steer76 D x i) := by
    have h := Finset.sum_le_sum (s := Finset.univ) fun i _ => hpt i
    rw [Finset.sum_add_distrib,← Finset.sum_mul] at h
    simp only [winAvg_self]
    rw [mul_assoc,← mul_add]
    exact mul_le_mul_of_nonneg_left h (by positivity)
  have hlo : (driftBase/2)/logScale N ≤ winAvg N (fun i => x.2 i * steer76 D x i) := by
    refine le_trans ?_ hsum
    have h₁ := (abs_lt.1 hb).1
    have h₂ := mul_le_mul_of_nonneg_right hc (by positivity : 0 ≤ (1/2)/logScale N)
    simp only [div_eq_mul_inv] at h₁ h₂ ⊢
    linarith only [h₁,h₂]
  have hs : √(N:ℝ)/√(m:ℝ) = √(m:ℝ) := by
    rw [he,Nat.cast_pow,Real.sqrt_sq (by positivity),div_eq_iff (by positivity : √(m:ℝ) ≠ 0),
      Real.mul_self_sqrt (by positivity)]
  unfold shift76
  rw [hs]
  exact hL.trans (mul_le_mul_of_nonneg_left hlo (by positivity))

private def rareOutput (D : Decoder76) (n : PosProfile (Fin 2)) : Set (Draw 2 n) :=
  {W | ∃ i : Fin (n.1 1),
    (program76 D).run .input n 3 W (Fin.castLE (le_outerWidth n.1 1) i) 2 < 4*logScale (Width n)}

private lemma rareOutput_bound (D : Decoder76) (hD : GoodDecoder76 D) {n : PosProfile (Fin 2)}
    (hn : n.1 0 = Width n) (he : Width n = (n.1 1)^2)
    (hL : 12 * logScale (Width n) ≤ √(n.1 1:ℝ) * ((driftBase/2) / logScale (Width n))) :
    matsLaw 2 (Width n) (rareOutput D n) ≤
      ((stdPi (Width n)).prod (stdPi (Width n))) (badInput (Width n)) +
      ENNReal.ofReal (1/(Width n:ℝ)) := by
  let N := Width n
  let m := n.1 1
  let v := unitWindow N m
  let μ := matsLaw 2 N
  let X := pairedRows v
  let s := 4 * logScale N
  have hs : 0 ≤ s := mul_nonneg (by norm_num) (logScale_pos _).le
  have hm : 0 < m := n.2 _
  have hmN : m ≤ N := le_outerWidth n.1 _
  have hv : ∑ i, v i^2 = 1 := unitWindow_sq hm hmN
  have hx : μ.map X = (stdPi N).prod (stdPi N) := paired_rows_law v hv
  have ha : ∀ᵐ W ∂μ, X W ∉ badInput N → 12 * logScale N ≤ shift76 D m (X W) := by
    apply ae_of_ae_map (measurable_pairedRows v).aemeasurable
      (p := fun u => u ∉ badInput N → 12 * logScale N ≤ shift76 D m u)
    rw [paired_rows_law v hv]
    exact aligned_shift D hD hm he hL
  let T (i : Fin m) : Set (PairedDraw N) := {W |
    residualRead (steer76 D) (Fin.castLE hmN i) (X W,blk (restMap 0 v W) 0) ≤ -(2*s)}
  have hb : μ (⋃ i, T i) ≤ ENNReal.ofReal (1/(N:ℝ)) := by
    refine (measure_iUnion_fintype_le _ T).trans ?_
    refine (Finset.sum_le_sum (s := Finset.univ) (fun i _ =>
      residual_tail v hv (steer_meas hD N) (steer_bound hD) (Fin.castLE hmN i) hs)).trans ?_
    rw [Finset.sum_const,Finset.card_univ,Fintype.card_fin,nsmul_eq_mul]
    exact decoder_gaussian_bound N m hmN (hm.trans_le hmN)
  have hc : μ (X ⁻¹' badInput N) ≤ ((stdPi N).prod (stdPi N)) (badInput N) :=
    (Measure.le_map_apply (measurable_pairedRows v).aemeasurable _).trans_eq (congrArg (· (badInput N)) hx)
  refine (measure_mono_ae ?_).trans ((measure_union_le _ _).trans (add_le_add hc hb))
  filter_upwards [ha] with W hW
  rintro ⟨i,hi⟩
  by_cases h : X W ∈ badInput N
  · exact Or.inl h
  refine Or.inr (Set.mem_iUnion.2 ⟨i,?_⟩)
  have h' := return_execution D n hn W i
  change _ < 4 * logScale N at hi
  rw [h'] at hi
  change shift76 D m (X W) + residualRead (steer76 D) (Fin.castLE hmN i)
    (X W,blk (restMap 0 v W) 0) < _ at hi
  change residualRead (steer76 D) (Fin.castLE hmN i) (X W,blk (restMap 0 v W) 0) ≤ -(2*(4*logScale N))
  linarith [hW h]

private lemma width76_top : Tendsto (fun j => Width (profile76 j)) atTop atTop := by
  apply tendsto_atTop_mono _ (tendsto_add_atTop_nat 1)
  intro j
  rw [← (profile76_dims j).2.1]
  exact le_outerWidth _ _

private lemma rareOutput_vanishes (D : Decoder76) (hD : GoodDecoder76 D) :
    Tendsto (fun j => let n := profile76 j
      matsLaw 2 (Width n) (rareOutput D n)) atTop (𝓝 0) := by
  have ht := (badInput_vanishes.comp width76_top).add (ENNReal.tendsto_ofReal
    ((tendsto_const_div_atTop_nhds_zero_nat (1:ℝ)).comp width76_top))
  simp only [ENNReal.ofReal_zero,add_zero] at ht
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds ht
    (Eventually.of_forall fun _ => bot_le) ?_
  filter_upwards [(tendsto_add_atTop_nat 1).eventually (logScale_drift (half_pos driftBase_pos))]
    with j hj
  obtain ⟨h0,h1,h2⟩ := profile76_dims j
  apply rareOutput_bound D hD h0
  · rw [h1,h2]
  · rw [h1,h2]
    exact hj

private lemma winAvg_lb {m N : ℕ} (hm : 0 < m) (hmN : m ≤ N)
    (g : Row N) {B : ℝ} (h : ∀ i : Fin m, B ≤ g (Fin.castLE hmN i)) :
    B ≤ winAvg m g := by
  rw [winAvg_eq hmN]
  have hp := Nat.cast_pos (α := ℝ) |>.2 hm
  refine le_trans ?_ (mul_le_mul_of_nonneg_left (Finset.sum_le_sum
    (s := Finset.univ) (fun i _ => h i)) (inv_nonneg.2 hp.le))
  simp [hp.ne']

/-- The cross correction dominates a diverging active-window absolute Gaussian mean. -/
lemma decoder76_drift (D : Decoder76) (h : GoodDecoder76 D) :
    let P := program76 D
    (∀ B : ℝ, Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | P.average .input n 1 (fun x : Row 3 × Row 4 => x.1 2) W ≤ B}) atTop (𝓝 0)) ∧
      (∀ ε > (0 : ℝ), Tendsto (fun j => let n := profile76 j
        matsLaw 2 (Width n) {W | ε ≤
          |P.average .input n 1 (fun x : Row 3 × Row 4 => Real.tanh (x.1 2)) W - 1|}) atTop (𝓝 0)) := by
  intro P
  have ht := (logScale_top.comp width76_top).const_mul_atTop (by norm_num : (0:ℝ) < 4)
  have he (n : PosProfile (Fin 2)) (W : Draw 2 n) (hw : W ∉ rareOutput D n) (i : Fin (n.1 1)) :
      4*logScale (Width n) ≤ P.run .input n 3 W (Fin.castLE (le_outerWidth n.1 1) i) 2 :=
    le_of_not_gt fun h => hw ⟨i,h⟩
  constructor
  · intro B
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (rareOutput_vanishes D h)
      (Eventually.of_forall fun _ => bot_le) ?_
    filter_upwards [ht.eventually_gt_atTop B] with j hj
    let n := profile76 j
    apply measure_mono
    intro W hW
    by_contra hw
    change winAvg (n.1 1) (fun i => P.run .input n 3 W i 2) ≤ B at hW
    exact (not_le_of_gt hj) ((winAvg_lb (n.2 1) (le_outerWidth n.1 1)
      (fun i => P.run .input n 3 W i 2) (he n W hw)).trans hW)
  · intro ε hε
    have hu := (Real.tendsto_exp_atBot.comp
      (tendsto_neg_atTop_atBot.comp (ht.const_mul_atTop (by norm_num : (0:ℝ) < 2)))).const_mul 2
    rw [mul_zero] at hu
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds (rareOutput_vanishes D h)
      (Eventually.of_forall fun _ => bot_le) ?_
    filter_upwards [hu.eventually (gt_mem_nhds hε)] with j hj
    let n := profile76 j
    let δ := 2 * Real.exp (-(2 * (4*logScale (Width n))))
    change δ < ε at hj
    apply measure_mono
    intro W hW
    by_contra hw
    let g (i : Fin (Width n)) := Real.tanh (P.run .input n 3 W i 2)
    change ε ≤ |winAvg (n.1 1) g - 1| at hW
    have hlo : 1-δ ≤ winAvg (n.1 1) g := by
      apply winAvg_lb (n.2 1) (le_outerWidth n.1 1)
      intro i
      have hh := he n W hw i
      have hd := LearningRateTransfer.Instance.Window.one_sub_tanh_le
        (P.run .input n 3 W (Fin.castLE (le_outerWidth n.1 1) i) 2)
      have hh' : 1 - g (Fin.castLE (le_outerWidth n.1 1) i) ≤ δ := by
        refine hd.trans ?_
        apply mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 ?_) (by norm_num)
        linarith
      linarith
    have hhi : -1 ≤ winAvg (n.1 1) (fun i => -g i) := by
      apply winAvg_lb (n.2 1) (le_outerWidth n.1 1)
      intro i
      exact neg_le_neg ((le_abs_self _).trans (Real.abs_tanh_lt_one _).le)
    have hneg : winAvg (n.1 1) (fun i => -g i) = -winAvg (n.1 1) g := by
      simp only [winAvg_eq (le_outerWidth n.1 1),Finset.sum_neg_distrib,mul_neg]
    rw [hneg] at hhi
    exact (not_lt_of_ge hW) (abs_lt.2 ⟨by linarith,by linarith⟩)

#print axioms decoder76_drift

end TensorEngine.BorelFeedback.VarDim
