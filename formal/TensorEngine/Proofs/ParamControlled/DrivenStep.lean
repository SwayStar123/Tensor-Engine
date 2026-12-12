-- owner: S-G5b
import TensorEngine.Proofs.ParamControlled.DrivenSplit
import TensorEngine.Proofs.Programs.Stability.OpNorm
import TensorEngine.Proofs.Programs.Stability.Perturb
import TensorEngine.Proofs.StableDegree.Domination
import TensorEngine.Proofs.Programs.NoRank.Zdot

open MeasureTheory ProbabilityTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open Rate NonSmooth

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]
  {M l : ℕ} (e : ExtSpec M l) (W : Coupling M Ω P) (Θ : ℕ → Ω → Fin l → ℝ)

/-- The empty prefix, with a parameter-only initial moment. -/
lemma driven_stage_zero (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center) (S : Set ℕ) :
    DrivenStage e W Θ S 0 := by
  let f (θ : Fin l → ℝ) := e.ψ 0 (0, θ) 0
  have hct : ContinuousAt f e.center := by
    obtain ⟨ξ, hξ⟩ := (he.moments 0 (Nat.zero_le _)).continuous.exists
    have hc : ((fun b : Fin 0 => e.limit.mstar b) : Fin 0 → ℝ) = 0 := Subsingleton.elim _ _
    have hz : e.limit.row 0 ξ = 0 := Subsingleton.elim _ _
    rw [hc, hz] at hξ
    have happ : Continuous fun θ : Fin l → ℝ => (((0 : Fin 0 → ℝ), θ), (0 : Fin 0 → ℝ)) :=
      (continuous_const.prodMk continuous_id).prodMk continuous_const
    exact hξ.comp (x := e.center) happ.continuousAt
  have hlim : e.limit.mstar 0 = f e.center := by
    unfold Spec.mstar momStar
    have heq : (fun ξ : Fin 0 → ℝ =>
        e.limit.ψ 0 (fun b : Fin 0 => pg (e.limit.star 0) 4 b b) (e.limit.row 0 ξ)) =
        fun _ => f e.center := by
      funext ξ
      change e.ψ 0 ((fun b : Fin 0 => pg (e.limit.star 0) 4 b b), e.center) (e.limit.row 0 ξ) = _
      rw [Subsingleton.elim (e.limit.row 0 ξ) 0,
        Subsingleton.elim (fun b : Fin 0 => pg (e.limit.star 0) 4 b b) 0]
    rw [heq]
    simp
  refine ⟨?_, ?_, fun j => j.elim0⟩
  · intro b hb
    have hb0 : b = 0 := Nat.eq_zero_of_le_zero hb
    subst b
    intro ε hε
    obtain ⟨δ, hδ, hsmall⟩ := Metric.continuousAt_iff.1 hct ε hε
    refine rateIdeal_probRate.mono_eventually (fun n => prob_le_one)
      ((eventually_ge_atTop (1 : ℕ)).mono fun n hn => measure_mono fun ω hω => ?_) (hΘ δ hδ)
    have hn' : (n : ℝ) ≠ 0 := by exact_mod_cast (Nat.ne_of_gt hn)
    have heq : (e.atParam (Θ n ω)).moment 0 0 n (W.weights n ω) = f (Θ n ω) := by
      unfold Spec.moment
      rw [momF_eq, dif_pos le_rfl]
      have hterm (i : Fin n) : (e.atParam (Θ n ω)).ψ 0
          (fun b : Fin 0 => momF (e.atParam (Θ n ω)).ψ ((e.atParam (Θ n ω)).rows 0 n (W.weights n ω)) b)
          (fun j : Fin 0 => (e.atParam (Θ n ω)).rows 0 n (W.weights n ω) i (Fin.castLE le_rfl j)) = f (Θ n ω) :=
        congrArg₂ (fun m u => e.ψ 0 (m, Θ n ω) u) (Subsingleton.elim _ _) (Subsingleton.elim _ _)
      simp_rw [hterm]
      simp [Finset.sum_const, nsmul_eq_mul, hn']
    by_contra hnot
    have hδ' : dist (Θ n ω) e.center < δ := by simpa only [dist_eq_norm] using lt_of_not_ge hnot
    have : |f (Θ n ω) - f e.center| < ε := by simpa only [Real.dist_eq] using hsmall hδ'
    exact (not_le_of_gt this) (by simpa only [Set.mem_ofPred_eq, heq, hlim] using hω)
  · refine (CvI.const rateIdeal_probRate 0).congr fun n ω => ?_
    have hvec (i : Fin n) : (e.atParam (Θ n ω)).rows 0 n (W.weights n ω) i -
        e.limit.frozenRows 0 n (W.weights n ω) i = 0 := Subsingleton.elim _ _
    simp only [hvec, norm_zero, zero_pow two_ne_zero, Finset.sum_const_zero, zero_div]

/-- Pathwise propagation by the same matrix and orientation, valid without resampling. -/
lemma propagate_driven_input {a : ℕ} (ha : a < e.K)
    (hx : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
        ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
        xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
          (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0) :
    CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0 := by
  let B (n : ℕ) := {ω | ¬ Stab.OpNormLe (fun i j => blk (W.weights n ω) (e.mat a) i j / Real.sqrt n) 8}
  have hB : ProbRate fun n => P (B n) := by
    refine rateIdeal_probRate.mono (fun n => ?_) (Stab.opNormBoundC_eight M (e.mat a))
    let A := {X : Idx M n → ℝ | ¬ Stab.OpNormLe (fun i j => blk X (e.mat a) i j / Real.sqrt n) 8}
    have hm := Measure.le_map_apply (μ := P) (W.measurable n).aemeasurable A
    rw [W.marginal n] at hm
    exact hm
  have hh := (CvI.const (μ := fun _ => P) rateIdeal_probRate ((8 : ℝ)^2)).mul rateIdeal_probRate hx
  rw [mul_zero] at hh
  refine CvI.of_dom rateIdeal_probRate hB hh fun n ω hω => ?_
  rw [abs_of_nonneg (by positivity)]
  let X : InMap := fun {d} => xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ (n := d)
  let X' : InMap := fun {d} => xM e.σ
    (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ (n := d)
  have hnorm : Stab.OpNormLe (fun i j => blk (W.weights n ω) (e.mat a) i j / Real.sqrt n) 8 :=
    not_not.mp hω
  have hle (i : Fin n) :
      gvarsT e.mat e.tr X n (a+1) (W.weights n ω) i (Fin.last a) = _ := Stab.gvars_col e.mat e.tr X (W.weights n ω) (Nat.lt_succ_self a) i
  have hle' (i : Fin n) :
      gvarsT e.mat e.tr X' n (a+1) (W.weights n ω) i (Fin.last a) = _ := Stab.gvars_col e.mat e.tr X' (W.weights n ω) (Nat.lt_succ_self a) i
  change (∑ i, |gvarsT e.mat e.tr X n (a+1) (W.weights n ω) i (Fin.last a) -
    gvarsT e.mat e.tr X' n (a+1) (W.weights n ω) i (Fin.last a)|^2) / n ≤ _
  simp only [sq_abs]
  simp_rw [hle, hle']
  simpa only [Stab.ms, Pi.sub_apply, sq_abs] using Stab.ms_op_sub_le (e.tr a)
    (blk (W.weights n ω) (e.mat a))
    (xin X (gvarsT e.mat e.tr X n a (W.weights n ω)) a)
    (xin X' (gvarsT e.mat e.tr X' n a (W.weights n ω)) a) hnorm


/-- Mean-square discrepancy of the two executed inputs on the shared width draw. -/
abbrev DrivenInputClose (a : ℕ) :=
  CvI ProbRate (fun _ => P) (fun n ω =>
    (∑ i, |xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ)
      ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) a i -
      xin (xM e.σ (phiFrozen e.mat e.tr e.σ e.limit.φ e.limit.ψ e.K) e.limit.ψ)
        (e.limit.frozenRows a n (W.weights n ω)) a i|^2) / n) 0

/-- The input mean-square error differs from the scalar map error by σ². -/
lemma scale_driven_input {a : ℕ} (ha : a < e.K)
    (h : CvI ProbRate (fun _ => P) (fun n ω => (∑ i,
      readError 2 (e.φ a) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center)
        (drivenRows e W Θ a) (drivenFrozen e W a) n ω i) / n) 0) :
    DrivenInputClose e W Θ a := by
  have hv := (CvI.const (μ := fun _ => P) rateIdeal_probRate (|e.σ a|^2)).mul rateIdeal_probRate h
  rw [mul_zero] at hv
  refine hv.congr fun n ω => ?_
  rw [← mul_div_assoc, Finset.mul_sum]
  congr 1
  apply Finset.sum_congr rfl
  intro i _
  rw [xin_xM _ _ _ _ le_rfl, xin_xM _ _ _ _ le_rfl]
  simp only [readError, drivenParams, drivenRows, drivenFrozen, ExtSpec.atParam, phiFrozen, if_pos ha,
    Fin.castLE_refl, ← mul_sub, abs_mul, mul_pow]

lemma driven_input_close (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {S : Set ℕ} {a : ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hi : Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a)) :
    DrivenInputClose e W Θ a :=
  scale_driven_input e W Θ ha (driven_raw_input_close e W Θ he hΘ ha h hi)

/-- Combine old-prefix and last-coordinate estimates using the finite sup norm. -/
lemma driven_grow_close {a : ℕ} {S : Set ℕ} (ha : a < e.K) (h : DrivenStage e W Θ S a)
    (hlast : CvI ProbRate (fun _ => P) (fun n ω =>
      (∑ i, |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a) -
        e.limit.frozenRows (a+1) n (W.weights n ω) i (Fin.last a)|^2) / n) 0) :
    RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)) := by
  have hh := h.2.1.add rateIdeal_probRate hlast
  rw [add_zero] at hh
  refine CvI.zero_of_abs_le rateIdeal_probRate hh fun n ω => ?_
  rw [abs_of_nonneg (by positivity), ← add_div, ← Finset.sum_add_distrib]
  refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
  let g := (e.atParam (Θ n ω)).rows a n (W.weights n ω) i -
    e.limit.frozenRows a n (W.weights n ω) i
  let v := (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i -
    e.limit.frozenRows (a+1) n (W.weights n ω) i
  have hv (j : Fin a) : v j.castSucc = g j := by
    change (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i j.castSucc -
        e.limit.frozenRows (a+1) n (W.weights n ω) i j.castSucc = g j
    simp only [Spec.rows, Spec.frozenRows, gvarsT, Fin.snoc_castSucc] <;> rfl
  have hn : ‖v‖ ≤ max ‖g‖ |v (Fin.last a)| := by
    refine (pi_norm_le_iff_of_nonneg (le_max_of_le_left (norm_nonneg _))).2 fun j => ?_
    refine Fin.lastCases ?_ (fun b => ?_) j
    · rw [Real.norm_eq_abs]
      exact le_max_right _ _
    · rw [hv]
      exact (norm_le_pi_norm g b).trans (le_max_left _ _)
  change ‖v‖^2 ≤ ‖g‖^2 + |v (Fin.last a)|^2
  refine (pow_le_pow_left₀ (norm_nonneg _) hn 2).trans ?_
  rcases le_total ‖g‖ |v (Fin.last a)| with h1 | h2
  · rw [max_eq_right h1]
    exact le_add_of_nonneg_left (sq_nonneg _)
  · rw [max_eq_left h2]
    exact le_add_of_nonneg_right (sq_nonneg _)

private lemma prefixFree_rows {S : Set ℕ} (hf : PrefixFree e S) {a : ℕ} (ha : a < e.K) (haS : a ∈ S)
    (θ : Fin l → ℝ) {n k : ℕ} (hk : k ≤ a+1) (X : Idx M n → ℝ) :
    (e.atParam θ).rows k n X = e.limit.rows k n X := by
  refine StableDeg.gvarsT_congr_X e.mat e.tr _ _ n X k fun b hb G i => ?_
  have he := hf a ha haS b (Nat.lt_succ_iff.mp (hb.trans_le hk)) θ n G i
  simpa only [Stab.xin_self, ExtSpec.limit, ExtSpec.atParam] using he

private lemma cholRec_congr_class {N : ℕ} (cl : ℕ → Fin N) {Γ Γ' : ℕ → ℕ → ℝ} {c : Fin N}
    (hΓ : ∀ a b, cl a = c → cl b = c → Γ a b = Γ' a b) :
    ∀ a, cl a = c → ∀ b, cholRec cl Γ a b = cholRec cl Γ' a b := by
  intro a
  induction a using Nat.strong_induction_on with
  | _ a iha =>
    intro ha b
    induction b using Nat.strong_induction_on with
    | _ b ihb =>
      rcases lt_trichotomy b a with h | rfl | h
      · by_cases hc : cl b = cl a
        · rw [cholRec_lt_same _ _ h hc, cholRec_lt_same _ _ h hc,
            hΓ a b ha (hc.trans ha), iha b h (hc.trans ha) b]
          congr 2
          exact Finset.sum_congr rfl fun t _ => by
            rw [iha b h (hc.trans ha), ihb t t.isLt]
        · rw [cholRec_lt_ne _ _ h hc, cholRec_lt_ne _ _ h hc]
      · rw [cholRec_diag, cholRec_diag, hΓ b b ha ha]
        congr 2
        exact Finset.sum_congr rfl fun t _ => by rw [ihb t t.isLt]
      · rw [cholRec_gt _ _ h, cholRec_gt _ _ h]

private lemma width_preimage (n : ℕ) {T : Set (Idx M n → ℝ)} (hm : MeasurableSet T) :
    P (W.weights n ⁻¹' T) = matsLaw M n T := by
  rw [← Measure.map_apply (W.measurable n) hm, W.marginal n]

private lemma cvI_of_widths {Y : ∀ n, (Idx M n → ℝ) → ℝ} {c : ℝ}
    (hm : ∀ n, Measurable (Y n)) (h : CvI ProbRate (fun _ => P) (fun n ω => Y n (W.weights n ω)) c) :
    CvI ProbRate (matsLaw M) Y c := by
  intro ε hε
  have he (n : ℕ) : P {ω | ε ≤ |Y n (W.weights n ω) - c|} = matsLaw M n {X | ε ≤ |Y n X - c|} :=
    width_preimage W n (measurableSet_le measurable_const ((hm n).sub_const _).abs)
  simpa only [he] using h ε hε

private lemma tight_of_widths {Y : ∀ n, (Idx M n → ℝ) → ℝ} (hm : ∀ n, Measurable (Y n))
    (h : Tight (fun _ => P) (fun n ω => Y n (W.weights n ω))) : Tight (matsLaw M) Y := by
  intro ε hε
  obtain ⟨B, hB⟩ := h ε hε
  refine ⟨B, hB.mono fun n hn => ?_⟩
  have he : P {ω | B < Y n (W.weights n ω)} = matsLaw M n {X | B < Y n X} :=
    width_preimage W n (measurableSet_lt measurable_const (hm n))
  exact he ▸ hn

private lemma tight_off_tail {Y Z : ∀ n, Ω → ℝ} {E : ℕ → Set Ω}
    (hE : ProbRate (fun n => P (E n))) (hZ : Tight (fun _ => P) Z)
    (hle : ∀ n ω, ω ∉ E n → Y n ω ≤ Z n ω) : Tight (fun _ => P) Y := by
  intro ε hε
  obtain ⟨B, hB⟩ := hZ (ε/2) (ENNReal.half_pos hε.ne')
  refine ⟨B, ?_⟩
  filter_upwards [hB, ENNReal.tendsto_nhds_zero.1 hE _ (ENNReal.half_pos hε.ne')] with n hB₀ hE₀
  refine (measure_mono (t := E n ∪ {ω | B < Z n ω}) ?_).trans
    ((measure_union_le _ _).trans ((add_le_add hE₀ hB₀).trans (ENNReal.add_halves ε).le))
  intro ω hω
  by_cases he : ω ∈ E n
  · exact Or.inl he
  · exact Or.inr ((show B < Y n ω from hω).trans_le (hle n ω he))

private lemma maskedNorm_restrict_le (S : Set ℕ) {b a : ℕ} (h : b ≤ a) (u : Fin a → ℝ) :
    maskedNorm S (restrRow h u) ≤ maskedNorm S u := by
  classical
  unfold maskedNorm restrRow
  exact norm_comp_castLE_le h (fun j : Fin a => if (j : ℕ) ∈ S then u j else 0)

private lemma maskedNorm_le (S : Set ℕ) {a : ℕ} (u : Fin a → ℝ) : maskedNorm S u ≤ ‖u‖ := by
  classical
  unfold maskedNorm
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => ?_
  split_ifs
  · exact norm_le_pi_norm u j
  · simp

private def scaledPrefixInput {a t : ℕ} (h : t ≤ a)
    (m : (Fin a → ℝ) × (Fin l → ℝ)) (u : Fin a → ℝ) : ℝ :=
  e.σ t * e.φ t (restrRow h m.1, m.2) (restrRow h u)

private lemma scaledPrefixInput_local {a t : ℕ} (ht : t ≤ a) (htu : t < e.K) (he : ExtLocal e) :
    LocalRegAt (scaledPrefixInput e ht) ((fun b => e.limit.mstar b), e.center) (e.limit.row a) := by
  let z (x : ((Fin a → ℝ) × (Fin l → ℝ)) × (Fin a → ℝ)) :=
    ((restrRow ht x.1.1, x.1.2), restrRow ht x.2)
  have hr : Continuous (restrRow ht : (Fin a → ℝ) → (Fin t → ℝ)) :=
    continuous_pi fun j => continuous_apply (Fin.castLE ht j)
  have hz : Continuous z :=
    ((hr.comp (continuous_fst.comp continuous_fst)).prodMk (continuous_snd.comp continuous_fst)).prodMk
      (hr.comp continuous_snd)
  have hA := he.inputs t htu
  obtain ⟨δ, hδ, C, q, hC, hg⟩ := hA.growth
  refine ⟨measurable_const.mul (hA.measurable.comp hz.measurable), ?_, δ, hδ, |e.σ t| * C, q, by positivity, ?_⟩
  · have hrow (ξ : Fin a → ℝ) : restrRow ht (e.limit.row a ξ) = e.limit.row t (restrRow ht ξ) :=
      funext fun j => zG_stage e.mat e.tr e.σ e.limit.φ e.limit.ψ ht ξ j
    have hae : ∀ᵐ ξ ∂(stdPi a), ContinuousAt (Function.uncurry (e.φ t))
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t (restrRow ht ξ)) :=
      ae_of_ae_map (p := fun ξ => ContinuousAt (Function.uncurry (e.φ t))
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t ξ))
        (measurable_restrRow ht).aemeasurable (by rw [stdPi_map_restr]; exact hA.continuous)
    filter_upwards [hae] with ξ hξ
    let c : (Fin a → ℝ) × (Fin l → ℝ) := ((fun b => e.limit.mstar b), e.center)
    have hpt : z (c, e.limit.row a ξ) =
        (((fun b : Fin t => e.limit.mstar b), e.center), e.limit.row t (restrRow ht ξ)) := by
      dsimp only [z, c]
      rw [hrow] <;> rfl
    have hh : ContinuousAt (Function.uncurry (e.φ t)) (z (c, e.limit.row a ξ)) := by rw [hpt]; exact hξ
    exact continuousAt_const.mul (hh.comp (x := (c, e.limit.row a ξ)) hz.continuousAt)
  · intro m u hm
    have hn : ‖(restrRow ht m.1, m.2) - ((fun b : Fin t => e.limit.mstar b), e.center)‖ ≤ δ :=
      norm_prod_le_iff.2
        ⟨(norm_comp_castLE_le ht (m.1 - fun b : Fin a => e.limit.mstar b)).trans ((norm_fst_le _).trans hm),
         (norm_snd_le (m - ((fun b : Fin a => e.limit.mstar b), e.center))).trans hm⟩
    rw [scaledPrefixInput, abs_mul, mul_assoc]
    refine mul_le_mul_of_nonneg_left ((hg _ _ hn).trans ?_) (abs_nonneg _)
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
      (add_le_add le_rfl (norm_comp_castLE_le ht u)) q) hC

private lemma scaledPrefixInput_pure {S : Set ℕ} {a t : ℕ} (ht : t ≤ a)
    (h : PureGrowth (e.φ t) ((fun b => e.limit.mstar b), e.center) S) :
    PureGrowth (scaledPrefixInput e ht) ((fun b => e.limit.mstar b), e.center) S := by
  obtain ⟨δ, hδ, C, q, hC, hg⟩ := h
  refine ⟨δ, hδ, |e.σ t| * C, q, by positivity, ?_⟩
  intro m u hm
  have hn : ‖(restrRow ht m.1, m.2) - ((fun b : Fin t => e.limit.mstar b), e.center)‖ ≤ δ :=
    norm_prod_le_iff.2
      ⟨(norm_comp_castLE_le ht (m.1 - fun b : Fin a => e.limit.mstar b)).trans ((norm_fst_le _).trans hm),
       (norm_snd_le (m - ((fun b : Fin a => e.limit.mstar b), e.center))).trans hm⟩
  rw [scaledPrefixInput, abs_mul, mul_assoc]
  refine mul_le_mul_of_nonneg_left ((hg _ _ hn).trans ?_) (abs_nonneg _)
  have hnonneg : 0 ≤ 1 + maskedNorm S (restrRow ht u) := by
    unfold maskedNorm
    positivity
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hnonneg
    (add_le_add le_rfl (maskedNorm_restrict_le S ht u)) q) hC

set_option maxHeartbeats 1800000 in
/-- Exact resampling of the parameter-free selected prefix supplies the new tight coordinate. -/
lemma driven_grow_tight (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hf : PrefixFree e S) (hS : DrivenOpp e W Θ S) (hx : DrivenInputClose e W Θ a) :
    MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)) := by
  intro j hj r
  by_cases hj' : (j : ℕ) < a
  · let b : Fin a := ⟨j, hj'⟩
    have heq (n : ℕ) (ω : Ω) (i : Fin n) :
        (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i j =
          (e.atParam (Θ n ω)).rows a n (W.weights n ω) i b :=
      congrFun (congrFun (gvarsT_restrictD e.mat e.tr _ (Nat.le_succ a) (W.weights n ω)) i) b
    exact (h.2.2 b hj r).mono (Eventually.of_forall fun n ω => by simp_rw [heq]; exact le_rfl)
  have hj0 : j = Fin.last a := Fin.ext (by simpa using show (j : ℕ) = a by omega)
  subst j
  let p := e.limit
  let X : InMap := fun {d} => xM p.σ p.φ p.ψ (n := d)
  let Y (n : ℕ) (w : Idx M n → ℝ) (t : ℕ) := xin X (p.rows a n w) t
  let Cl := cls e.mat e.tr
  let c := oppClass e.mat e.tr a
  let Γ (n : ℕ) (w : Idx M n → ℝ) := empGram X (p.rows a n w)
  let Γ₀ := gramG p.mat p.tr p.σ p.φ a (p.star a)
  have hφ (t : ℕ) : Measurable (Function.uncurry (p.φ t)) :=
    (he.measPhi t).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hψ (t : ℕ) : Measurable (Function.uncurry (p.ψ t)) :=
    (he.measPsi t).comp ((measurable_fst.prodMk measurable_const).prodMk measurable_snd)
  have hX : Meas X := meas_xM_of_meas p.σ hφ hψ
  have hφs (t : ℕ) : Measurable (stacked (p.φ t)) := by
    let split (v : Fin (t+t) → ℝ) : (Fin t → ℝ) × (Fin t → ℝ) :=
      (fun i => v (Fin.castAdd t i), fun j => v (Fin.natAdd t j))
    have hs : Measurable split :=
      (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd t i)).prodMk
        (measurable_pi_iff.2 fun j => measurable_pi_apply (Fin.natAdd t j))
    change Measurable (Function.uncurry (p.φ t) ∘ split)
    exact (hφ t).comp hs
  have hY (n t : ℕ) : Measurable fun w => Y n w t :=
    measurable_xin_of hX (measurable_gvarsTM p.mat p.tr p.σ hX a) t
  have hΓ (n i j : ℕ) : Measurable fun w => Γ n w i j :=
    measurable_empGram_of _ hX (measurable_gvarsTM p.mat p.tr p.σ hX a) i j
  have hpivm (n t : ℕ) : Measurable fun w => p.pivot n t w :=
    measurable_cholRec Cl (Γ := fun w => empGram X (p.rows t n w))
      (fun i j => measurable_empGram_of _ hX (measurable_gvarsTM p.mat p.tr p.σ hX t) i j) t t
  have hrow (k : ℕ) (hk : k ≤ a+1) (n : ℕ) (ω : Ω) :
      (e.atParam (Θ n ω)).rows k n (W.weights n ω) = p.rows k n (W.weights n ω) :=
    prefixFree_rows e hf ha hj (Θ n ω) hk (W.weights n ω)
  have hxEq {t : ℕ} (ht : t ≤ a) (n : ℕ) (ω : Ω) :
      xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ) (drivenRows e W Θ a n ω) t =
        Y n (W.weights n ω) t := by
    change xin _ ((e.atParam (Θ n ω)).rows a n (W.weights n ω)) t = _
    rw [hrow a (Nat.le_succ a)]
    unfold Y xin
    rw [dif_pos ht, dif_pos ht]
    funext i
    simpa only [Stab.xin_self] using hf a ha hj t ht (Θ n ω) n
      (fun l (j : Fin t) => p.rows a n (W.weights n ω) l (Fin.castLE ht j)) i
  have hxObs {t : ℕ} (ht : t ≤ a) (n : ℕ) (ω : Ω) (i : Fin n) :
      scaledPrefixInput e ht (drivenParams e W Θ a n ω) (drivenRows e W Θ a n ω i) =
        Y n (W.weights n ω) t := by
    have hh := congrFun (hxEq ht n ω) i
    rw [xin_xM _ _ _ _ ht] at hh
    exact hh
  have hxStar {t : ℕ} (ht : t ≤ a) (ξ : Fin a → ℝ) :
      scaledPrefixInput e ht ((fun b => p.mstar b), e.center) (p.row a ξ) =
        inpM p.σ p.φ (p.star a) a t (p.row a ξ) := by
    have hM : (fun b : Fin t => pg (p.star a) 4 b b) = fun b : Fin t => p.mstar b :=
      funext fun b => pg_star4_eq p.mat p.tr p.σ p.φ p.ψ (b.isLt.trans_le ht)
    rw [inpM, dif_pos ht, hM] <;> rfl
  have hfree (t : ℕ) (ht : t < a) (hc : Cl t = c) :
      (p.pivotStar t ≠ 0 ∨ ProbRate (fun n => matsLaw M n {w | p.pivot n t w ≠ 0})) ∧
      PureGrowth (e.φ t) ((fun b => p.mstar b), e.center) S := by
    obtain ⟨hp, hg⟩ := hS a ha hj t ht hc
    refine ⟨hp.imp id fun h => ?_, hg⟩
    have he (n : ℕ) : P {ω | (e.atParam (Θ n ω)).pivot n t (W.weights n ω) ≠ 0} =
        matsLaw M n {w | p.pivot n t w ≠ 0} := by
      have hp (ω : Ω) : (e.atParam (Θ n ω)).pivot n t (W.weights n ω) =
          p.pivot n t (W.weights n ω) := by
        change cholRec Cl (empGram _ ((e.atParam (Θ n ω)).rows t n (W.weights n ω))) t t = _
        rw [hrow t (ht.le.trans (Nat.le_succ a))]
        refine cholRec_congr Cl t (fun i j hi hj' => ?_) t
        unfold empGram
        have hXin (b : ℕ) (hb : b ≤ t) :
            xin (xM e.σ (e.atParam (Θ n ω)).φ (e.atParam (Θ n ω)).ψ) (p.rows t n (W.weights n ω)) b =
              xin X (p.rows t n (W.weights n ω)) b := by
          unfold xin
          rw [dif_pos hb, dif_pos hb]
          funext i
          simpa only [Stab.xin_self] using hf a ha hj b (hb.trans ht.le) (Θ n ω) n
            (fun q (l : Fin b) => p.rows t n (W.weights n ω) q (Fin.castLE hb l)) i
        rw [hXin i hi, hXin j hj']
      simp_rw [hp]
      exact width_preimage W n ((measurableSet_singleton 0).compl.preimage (hpivm n t))
    simpa only [he] using h
  have hpure (t : ℕ) (ht : t ≤ a) (hc : Cl t = c) :
      PureGrowth (scaledPrefixInput e ht) ((fun b => p.mstar b), e.center) S := by
    have hta : t < a := ht.lt_of_ne fun h => cls_ne_opp e.mat e.tr a (h ▸ hc)
    exact scaledPrefixInput_pure e ht (hfree t hta hc).2
  have hA := extLocal_freeze e he
  have hF := coupled_frozen_readout e W hA (frozen_readout p hA ha.le)
  have hnear := driven_params_close e W Θ hΘ h
  have hGram {i j : ℕ} (hi : i ≤ a) (hj' : j ≤ a) (hci : Cl i = c) (hcj : Cl j = c) :
      CvI ProbRate (matsLaw M) (fun n w => Γ n w i j) (Γ₀ i j) := by
    let f := fun m u => scaledPrefixInput e hi m u * scaledPrefixInput e hj' m u
    have h₁ := scaledPrefixInput_local e hi (hi.trans_lt ha) he
    have h₂ := scaledPrefixInput_local e hj' (hj'.trans_lt ha) he
    obtain ⟨δ₁, hδ₁, C₁, d₁, hC₁, hb₁⟩ := hpure i hi hci
    obtain ⟨δ₂, hδ₂, C₂, d₂, hC₂, hb₂⟩ := hpure j hj' hcj
    let δ := min δ₁ δ₂
    have hδ : 0 < δ := lt_min hδ₁ hδ₂
    let C := C₁*C₂
    have hC : 0 ≤ C := mul_nonneg hC₁ hC₂
    have hB (m u) (hm : ‖m - ((fun b => p.mstar b), e.center)‖ ≤ δ) :
        |f m u| ≤ C*(1+maskedNorm S u)^(d₁+d₂) := by
      unfold f C
      rw [abs_mul, pow_add]
      exact (mul_le_mul (hb₁ m u (hm.trans (min_le_left _ _)))
        (hb₂ m u (hm.trans (min_le_right _ _))) (abs_nonneg _) (by positivity)).trans_eq (by ring)
    have hLoc : LocalRegAt f ((fun b => p.mstar b), e.center) (p.row a) := by
      refine ⟨h₁.measurable.mul h₂.measurable, ?_, δ, hδ, C, d₁+d₂, hC, ?_⟩
      · filter_upwards [h₁.continuous, h₂.continuous] with ξ hξ hη
        exact hξ.mul hη
      · intro m u hm
        exact (hB _ _ hm).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
          (add_le_add le_rfl (maskedNorm_le S u)) _) hC)
    have hadm : Admissible S 1 f ((fun b => p.mstar b), e.center) (p.row a) := by
      refine ⟨hLoc, δ, hδ, C, 0, d₁+d₂, 0, hC, le_rfl, by norm_num, ?_⟩
      intro m u hm
      apply (hB _ _ hm).trans
      refine mul_le_mul_of_nonneg_left ?_ hC
      have hn : 0 ≤ 1 + maskedNorm Sᶜ u := add_nonneg zero_le_one (norm_nonneg _)
      have h0 : 0 ≤ Real.rpow (1 + maskedNorm Sᶜ u) 0 := Real.rpow_nonneg hn _
      have h2 : 0 ≤ Real.rpow (1 + maskedNorm Sᶜ u) (2 / (↑(1 : ℕ) : ℝ)) :=
        Real.rpow_nonneg hn _
      rw [pow_zero, one_mul]
      linarith
    have hh := admissible_average_cvI hadm hF (limit_row_integrable e ha.le hA) hnear h.2.1 h.2.2
    have hlim : (∫ ξ, f ((fun b => p.mstar b), e.center) (p.row a ξ) ∂(stdPi a)) = Γ₀ i j := by
      apply integral_congr_ae
      exact Eventually.of_forall fun ξ => congrArg₂ (· * ·) (hxStar hi ξ) (hxStar hj' ξ)
    refine cvI_of_widths W (fun n => hΓ n i j) ((hh.congr_lim hlim).congr fun n ω => ?_)
    unfold Γ empGram ip f
    exact congrArg (· / (n : ℝ)) (Finset.sum_congr rfl fun t _ =>
      congrArg₂ (· * ·) (hxObs hi n ω t) (hxObs hj' n ω t))
  have hpiv_eq (t : ℕ) (ht : t ≤ a) (n : ℕ) (w : Idx M n → ℝ) :
      cholRec Cl (Γ n w) t t = p.pivot n t w :=
    empPivot_stage p.mat p.tr p.σ p.φ p.ψ ht w
  have hpiv₀_eq (t : ℕ) (ht : t ≤ a) : cholRec Cl Γ₀ t t = p.pivotStar t := by
    exact cholRec_congr Cl t (fun i j hi hj' => gramA_stage p.mat p.tr p.σ hφs ht hi hj') t
  have hInv (t : ℕ) (ht : t < a) (hc : Cl t = c) :
      Stab.BddInProb (fun n w => (p.pivot n t w)⁻¹) := by
    let restrictClass (Q : ℕ → ℕ → ℝ) (i j : ℕ) :=
      if i ≤ a ∧ j ≤ a ∧ Cl i = c ∧ Cl j = c then Q i j else 0
    have hΓc (n : ℕ) (w : Idx M n → ℝ) {i j : ℕ} (hi : Cl i = c) (hj' : Cl j = c) :
        restrictClass (Γ n w) i j = Γ n w i j := by
      by_cases hil : i ≤ a
      · by_cases hjl : j ≤ a
        · simp [restrictClass, hil, hjl, hi, hj']
        · simp [restrictClass, hjl, Γ, empGram, ip, xin, hil]
      · simp [restrictClass, hil, Γ, empGram, ip, xin]
    have hΓ₀c {i j : ℕ} (hi : Cl i = c) (hj' : Cl j = c) : restrictClass Γ₀ i j = Γ₀ i j := by
      by_cases hil : i ≤ a
      · by_cases hjl : j ≤ a
        · simp [restrictClass, hil, hjl, hi, hj']
        · simp [restrictClass, hjl, Γ₀, gramG, inpM, hil]
      · simp [restrictClass, hil, Γ₀, gramG, inpM]
    have hpiv (b : ℕ) (hb : b ≤ a) (hbc : Cl b = c) (n : ℕ) (w : Idx M n → ℝ) :
        cholRec Cl (restrictClass (Γ n w)) b b = p.pivot n b w :=
      (cholRec_congr_class Cl (fun _ _ hi hj' => hΓc n w hi hj') b hbc b).trans (hpiv_eq b hb n w)
    have hpiv₀ (b : ℕ) (hb : b ≤ a) (hbc : Cl b = c) :
        cholRec Cl (restrictClass Γ₀) b b = p.pivotStar b :=
      (cholRec_congr_class Cl (fun _ _ hi hj' => hΓ₀c hi hj') b hbc b).trans (hpiv₀_eq b hb)
    have hgram (i j : ℕ) :
        CvI ProbRate (matsLaw M) (fun n w => restrictClass (Γ n w) i j) (restrictClass Γ₀ i j) := by
      by_cases hh : i ≤ a ∧ j ≤ a ∧ Cl i = c ∧ Cl j = c
      · simpa only [restrictClass, if_pos hh] using hGram hh.1 hh.2.1 hh.2.2.1 hh.2.2.2
      · simpa only [restrictClass, if_neg hh] using (CvI.const (μ := matsLaw M) rateIdeal_probRate 0)
    have hpC := cholRec_cvI_deg Cl rateIdeal_probRate _ _ hgram t (fun s hs hcs => by
      have hsc := hcs.trans hc
      rw [hpiv₀ s ((hs.trans ht).le) hsc]
      simpa only [hpiv s ((hs.trans ht).le) hsc] using (hfree s (hs.trans ht) hsc).1) t
    have hP : CvI ProbRate (matsLaw M) (fun n w => p.pivot n t w) (p.pivotStar t) :=
      (hpC.congr (hpiv t ht.le hc)).congr_lim (hpiv₀ t ht.le hc)
    exact Stab.bddInProb_of_tendsto _ (inv_pivot_cvI_deg rateIdeal_probRate hP (hfree t ht hc).1)
  have hMom (t : ℕ) (ht : t < a) (hc : Cl t = c) (q : ℕ) :
      Stab.BddInProb (fun n w => StableDeg.mom q (Y n w t)) := by
    obtain ⟨δ, hδ, C, d, hC, hb⟩ := hpure t ht.le hc
    have hT := (tight_add_one_masked_pow h.2.2 (d*q)).const_mul (a := C^q) (by positivity)
    have hz : Tight (fun _ => P) (fun n ω => StableDeg.mom q (Y n (W.weights n ω) t)) := by
      refine tight_off_tail (E := fun n => {ω | δ ≤ ‖drivenParams e W Θ a n ω -
        ((fun b : Fin a => p.mstar b),e.center)‖}) (hnear δ hδ) hT fun n ω hn => ?_
      unfold StableDeg.mom
      rw [← mul_div_assoc, Finset.mul_sum]
      refine div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => ?_) (Nat.cast_nonneg _)
      rw [← hxObs ht.le n ω i]
      have hh := hb (drivenParams e W Θ a n ω) (drivenRows e W Θ a n ω i) (lt_of_not_ge hn).le
      exact (pow_le_pow_left₀ (abs_nonneg _) hh q).trans_eq (by rw [mul_pow, ← pow_mul])
    exact tight_of_widths W (fun n => StableDeg.measurable_mom _ (hY n t)) hz
  have hIP : Stab.BddInProb (fun n w => ip (Y n w a) (Y n w a)) := by
    let X' : InMap := fun {d} => xM p.σ (phiFrozen p.mat p.tr p.σ p.φ p.ψ p.K) p.ψ (n := d)
    let Z (n : ℕ) (w : Idx M n → ℝ) := xin X' (p.frozenRows a n w) a
    let g (u : Fin a → ℝ) := p.σ a * p.frozen a u
    have hp : PB g := by
      obtain ⟨δ, hδ, C, q, hC, hgr⟩ := (hA.input a ha).growth
      have hG : PB (p.frozen a) := by
        have heq : p.frozen a = p.φ a (fun b => p.mstar b) := funext fun _ => ite_eq_left ha
        rw [heq]
        exact ⟨(hφ a).comp (measurable_const.prodMk measurable_id), C, q, hC,
          fun u => hgr _ _ (by simpa only [sub_self, norm_zero] using hδ.le)⟩
      exact (PB.const _).mul hG
    have hZ : Tight (fun _ => P) (fun n ω => Stab.ms (Z n (W.weights n ω))) := by
      have hB := tight_of_cvI_prob (hF _ (hp.mul hp))
      refine hB.mono (Eventually.of_forall fun n ω => le_of_eq ?_)
      unfold Stab.ms Z
      congr 1
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [xin_xM _ _ _ _ le_rfl]
      simp [g, Spec.frozen, phiFrozen, ha, Fin.castLE_refl, pow_two]
    have herr : Tight (fun _ => P) (fun n ω => Stab.ms (Y n (W.weights n ω) a - Z n (W.weights n ω))) := by
      have hh := tight_of_cvI_prob hx
      refine hh.mono (Eventually.of_forall fun n ω => le_of_eq ?_)
      have he := hxEq (t := a) le_rfl n ω
      simp only [Stab.ms, Pi.sub_apply, ← he, sq_abs, Z, X', drivenRows, drivenFrozen, p]
    have hS : Tight (fun _ => P) (fun n ω => ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a)) := by
      refine ((herr.add hZ).const_mul (a := 2) (by norm_num)).mono (Eventually.of_forall fun n ω => ?_)
      have h := Stab.ms_add_le (Y n (W.weights n ω) a - Z n (W.weights n ω)) (Z n (W.weights n ω))
      rw [sub_add_cancel] at h
      change ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a) ≤ _
      rw [show ip (Y n (W.weights n ω) a) (Y n (W.weights n ω) a) = Stab.ms (Y n (W.weights n ω) a) by
        simp [ip, Stab.ms, sq]]
      linarith
    exact tight_of_widths W (fun n => measurable_ip (hY n a) (hY n a)) hS
  let Xfull (n : ℕ) (w : Idx M n → ℝ) := xin X (p.rows (a+1) n w)
  have heq (n : ℕ) (w : Idx M n → ℝ) {t : ℕ} (ht : t ≤ a) : Xfull n w t = Y n w t :=
    xin_gvarsT_stage p.mat p.tr X ht (Nat.le_succ a) w
  have hdir (t : ℕ) (ht : t < a) (hc : Cl t = c) (q : ℕ) :
      Stab.BddInProb (fun n w => StableDeg.mom (2*q) (gsDir Cl (Xfull n w) t)) := by
    refine StableDeg.gsDir_mom_bdd Cl t q (fun b hb hbc => ?_) (fun b hb hbc => ?_)
    · have h := hMom b (hb.trans_lt ht) (hbc.trans hc)
      refine ⟨(h (2*q)).mono (Eventually.of_forall fun n w => by rw [heq n w (hb.trans ht.le)]), ?_⟩
      refine (h 2).mono (Eventually.of_forall fun n w => le_of_eq ?_)
      simp [heq n w (hb.trans ht.le), ip, StableDeg.mom, sq_abs, sq]
    · refine (hInv b (hb.trans_lt ht) (hbc.trans hc)).mono (Eventually.of_forall fun n w => le_of_eq ?_)
      have hgs := (gs_chol Cl (Xfull n w) b).2
      rw [hgs]
      exact congrArg Inv.inv (empPivot_stage p.mat p.tr p.σ p.φ p.ψ (hb.trans (ht.le.trans (Nat.le_succ a))) w)
  have hxFull : Stab.BddInProb (fun n w => ip (Xfull n w a) (Xfull n w a)) :=
    hIP.mono (Eventually.of_forall fun n w => by rw [heq n w le_rfl])
  have hNew := StableDeg.gvar_mom_bdd p.mat p.tr hX (K := a+1) (Nat.lt_succ_self a) (r+1)
    hxFull (fun t ht hc => hdir t ht hc (r+1))
  have hLift : Tight (fun _ => P) (fun n ω => StableDeg.mom (2*(r+1))
      (fun i => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a))) := by
    intro ε hε
    obtain ⟨B, hB⟩ := hNew ε hε
    refine ⟨B, hB.mono fun n hn => ?_⟩
    have hm : Measurable fun w : Idx M n → ℝ => StableDeg.mom (2*(r+1))
        (fun i => p.rows (a+1) n w i (Fin.last a)) :=
      StableDeg.measurable_mom _ (measurable_pi_iff.2 fun i =>
        (measurable_pi_apply _).comp ((measurable_pi_apply i).comp (measurable_gvarsTM p.mat p.tr p.σ hX (a+1))))
    rw [show (fun ω => StableDeg.mom (2*(r+1)) (fun i =>
        (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a))) =
        fun ω => StableDeg.mom (2*(r+1)) (fun i => p.rows (a+1) n (W.weights n ω) i (Fin.last a)) from
        funext fun ω => by rw [hrow (a+1) le_rfl]]
    exact (width_preimage W n (measurableSet_lt measurable_const hm)).le.trans hn
  refine ((tight_const (μ := fun _ => P) 1).add hLift).mono (Eventually.of_forall fun n ω => ?_)
  let x (i : Fin n) := |(e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω) i (Fin.last a)|
  have hpow (i : Fin n) : x i^r ≤ 1+x i^(2*(r+1)) := by
    by_cases hx : x i ≤ 1
    · exact (pow_le_one₀ (abs_nonneg _) hx).trans (le_add_of_nonneg_right (by positivity))
    · exact (pow_le_pow_right₀ (le_of_not_ge hx) (by omega)).trans (le_add_of_nonneg_left zero_le_one)
  calc
    _ ≤ (∑ i, (1+x i^(2*(r+1)))) / (n : ℝ) :=
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hpow i) (Nat.cast_nonneg _)
    _ = (n : ℝ) / n + (∑ i, x i^(2*(r+1))) / n := by
      rw [Finset.sum_add_distrib, add_div]
      simp
    _ ≤ _ := add_le_add (div_self_le_one _) le_rfl

/-- Finite-dimensional parameter convergence follows from the moment and external tails. -/
private lemma driven_params_close_of_moments (hΘ : ParamCvI ProbRate P Θ e.center) {a : ℕ}
    (h : ∀ b < a, CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment a b n (W.weights n ω)) (e.limit.mstar b)) :
    ParamClose (fun _ => P) (drivenParams e W Θ a) ((fun b => e.limit.mstar b), e.center) := by
  have hm := CvI.norm_pi rateIdeal_probRate fun b : Fin a => h b b.isLt
  intro ε hε
  refine rateIdeal_probRate.mono (fun n => (measure_mono fun ω hω => ?_).trans (measure_union_le _ _))
    (rateIdeal_probRate.add (hm ε hε) (hΘ ε hε))
  have heω : ε ≤ ‖drivenParams e W Θ a n ω - ((fun b : Fin a => e.limit.mstar b), e.center)‖ := hω
  rw [Prod.norm_def, le_max_iff] at heω
  simpa only [drivenParams, Prod.fst_sub, Prod.snd_sub, Set.mem_union, Set.mem_ofPred_eq, sub_zero,
    abs_of_nonneg (norm_nonneg _)] using heω

/-- Use the enlarged prefix in the mixed-growth split for the next moment. -/
lemma driven_grow_moments (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    {a : ℕ} (ha : a < e.K) {S : Set ℕ} (h : DrivenStage e W Θ S a)
    (hc : RowsClose (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω))
      (fun n ω => e.limit.frozenRows (a+1) n (W.weights n ω)))
    (ht : MaskedMomBdd (fun _ => P) S (fun n ω => (e.atParam (Θ n ω)).rows (a+1) n (W.weights n ω)))
    (hm : Admissible S 1 (e.ψ (a+1)) ((fun c => e.limit.mstar c), e.center) (e.limit.row (a+1))) :
    ∀ b ≤ a+1, CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment (a+1) b n (W.weights n ω)) (e.limit.mstar b) := by
  have hprev (b : ℕ) (hb : b ≤ a) :
      CvI ProbRate (fun _ => P) (fun n ω => (e.atParam (Θ n ω)).moment (a+1) b n (W.weights n ω))
        (e.limit.mstar b) := by
    refine (h.1 b hb).congr fun n ω => ?_
    let p := e.atParam (Θ n ω)
    have hc := momF_restrict p.ψ (p.rows (a+1) n (W.weights n ω)) (Nat.le_succ a) b hb
    have hrows : (fun i (c : Fin a) => p.rows (a+1) n (W.weights n ω) i
        (Fin.castLE (Nat.le_succ a) c)) = p.rows a n (W.weights n ω) :=
      gvarsT_restrictD e.mat e.tr (xM e.σ p.φ p.ψ) (Nat.le_succ a) (W.weights n ω)
    rwa [hrows] at hc
  intro b hb
  rcases Nat.lt_succ_iff_lt_or_eq.mp (Nat.lt_succ_of_le hb) with hlt | rfl
  · exact hprev b (Nat.lt_succ_iff.mp hlt)
  let c : (Fin (a+1) → ℝ) × (Fin l → ℝ) := ((fun b => e.limit.mstar b), e.center)
  let f := e.ψ (a+1)
  let g := f c
  have hg : NonSmooth.PB g := by
    obtain ⟨δ, hδ, C, r, hC, hb⟩ := hm.1.growth
    refine ⟨hm.1.measurable.comp (measurable_const.prodMk measurable_id), C, r, hC, fun u => hb c u ?_⟩
    change ‖c - c‖ ≤ δ
    simpa only [sub_self, norm_zero] using hδ.le
  have hA := extLocal_freeze e he
  have hF := coupled_frozen_readout e W hA (frozen_readout e.limit hA ha)
  have hnear := driven_params_close_of_moments e W Θ hΘ
    (fun b hb => hprev b (Nat.lt_succ_iff.mp hb))
  have herr := goodBad_split_mixed (Or.inl rfl) hm hF (limit_row_integrable e ha hA) hnear hc ht
  let B (n : ℕ) (ω : Ω) := (∑ i, g (drivenFrozen e W (a+1) n ω i)) / n
  have hB : CvI ProbRate (fun _ => P) B (e.limit.mstar (a+1)) := by
    refine (hF g hg).congr_lim ?_
    unfold Spec.mstar momStar
    congr 1
    funext ξ
    have hmc : (fun b : Fin (a+1) => pg (e.limit.star (a+1)) 4 b b) =
        (fun b : Fin (a+1) => e.limit.mstar b) :=
      funext fun b => pg_star4_eq e.mat e.tr e.σ e.limit.φ e.limit.ψ b.isLt
    rw [hmc] <;> rfl
  have hd : CvI ProbRate (fun _ => P)
      (fun n ω => (e.atParam (Θ n ω)).moment (a+1) (a+1) n (W.weights n ω) - B n ω) 0 := by
    refine CvI.zero_of_abs_le rateIdeal_probRate herr fun n ω => ?_
    unfold Spec.moment
    rw [momF_eq, dif_pos le_rfl]
    let D (i : Fin n) := f (drivenParams e W Θ (a+1) n ω) (drivenRows e W Θ (a+1) n ω i) -
      g (drivenFrozen e W (a+1) n ω i)
    have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
    unfold B
    rw [← sub_div, abs_div, abs_of_nonneg hn, ← Finset.sum_sub_distrib]
    simp only [readError, pow_one]
    change |∑ i, D i| / n ≤ (∑ i, |D i|) / n
    exact div_le_div_of_nonneg_right (Finset.abs_sum_le_sum_abs D Finset.univ) hn
  have hh := hd.add rateIdeal_probRate hB
  rw [zero_add] at hh
  exact hh.congr fun n ω => sub_add_cancel _ _

/-- One mixed stage: input L² via the split, controlled-coordinate moments via the needed directions. -/
lemma driven_stage_succ (he : ExtLocal e) (hΘ : ParamCvI ProbRate P Θ e.center)
    (S : Set ℕ) (hS : DrivenOpp e W Θ S)
    (hf : PrefixFree e S)
    (hi : ∀ a < e.K, Admissible S 2 (e.φ a) ((fun b => e.limit.mstar b), e.center) (e.limit.row a))
    (hm : ∀ b ≤ e.K, Admissible S 1 (e.ψ b) ((fun c => e.limit.mstar c), e.center) (e.limit.row b))
    {a : ℕ} (ha : a < e.K) (hstage : DrivenStage e W Θ S a) : DrivenStage e W Θ S (a+1) := by
  have hx := driven_input_close e W Θ he hΘ ha hstage (hi a ha)
  have hc := driven_grow_close e W Θ ha hstage (propagate_driven_input e W Θ ha hx)
  have ht := driven_grow_tight e W Θ he hΘ ha hstage hf hS hx
  exact ⟨driven_grow_moments e W Θ he hΘ ha hstage hc ht (hm (a+1) ha), hc, ht⟩

end TensorEngine.Programs.GenX.ParamControlled
