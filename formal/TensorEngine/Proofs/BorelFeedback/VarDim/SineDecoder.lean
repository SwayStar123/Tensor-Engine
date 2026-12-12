import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Analysis.Complex.ExponentialBounds
import TensorEngine.Proofs.BorelFeedback.CodeDecode
import TensorEngine.Proofs.BorelFeedback.VarDim.SineAlignment
import TensorEngine.Proofs.Programs.Measurable.Design

open Set Filter MeasureTheory ProbabilityTheory
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable

/-- The paired encoder, amplitude and frequency are the only nonexplicit kernels in CE 7.6. -/
structure Decoder76 where
  paired : ℝ → ℝ → ℝ
  amplitude : Row 2 → ℝ
  frequency : Row 2 → ℝ

/-- Moments of the paired encoder and the independent noise mean at a finite Gaussian sample. -/
def decoderInput76 (D : Decoder76) {n : ℕ} (u v : Row n) : Row 2 :=
  ![winAvg n (fun i => D.paired (u i) (v i)), winAvg n u]

/-- The scalar gate is locally continuous at its frozen pair, but can align sines with every sample sign. -/
def GoodDecoder76 (D : Decoder76) : Prop :=
  Measurable (fun uv : ℝ × ℝ => D.paired uv.1 uv.2) ∧
  (∀ u v, 0 ≤ D.paired u v ∧ D.paired u v ≤ 1) ∧
  Measurable D.amplitude ∧ Measurable D.frequency ∧
  (∀ t, 0 ≤ D.amplitude t ∧ D.amplitude t ≤ 1 ∧ 0 ≤ D.frequency t ∧ D.frequency t ≤ 1) ∧
  let t₀ : Row 2 := ![∫ u, ∫ v, D.paired u v ∂gaussianReal 0 1 ∂gaussianReal 0 1, 0]
  D.amplitude t₀ = 0 ∧ D.frequency t₀ = 0 ∧ ContinuousAt D.amplitude t₀ ∧ ContinuousAt D.frequency t₀ ∧
    ∀ n : ℕ, 1 ≤ n → ∀ᵐ uv ∂(stdPi n).prod (stdPi n),
      |(decoderInput76 D uv.1 uv.2) 1| > (2 : ℝ)⁻¹ ^ n →
      let t := decoderInput76 D uv.1 uv.2
      D.amplitude t = (Real.log (n+2))⁻¹ ∧ 0 < D.frequency t ∧
        ∀ i, Real.sin (uv.1 i / D.frequency t) * Real.sign (uv.2 i) > 1/2

private def decodeReal (x : ℝ) := Real.tan ((x-1/2)*Real.pi)

private lemma decodeReal_squash (x : ℝ) : decodeReal (squash x) = x := by
  unfold decodeReal squash
  rw [add_sub_cancel_left,div_mul_cancel₀ _ Real.pi_ne_zero,Real.tan_arctan]

private lemma sorted_code {n : ℕ} (u : Row n) (hu : Function.Injective u) :
    ∃ x : SortedSample n, codeAverage x = winAvg n (independentMoment ∘ u) ∧
      ∃ e : Equiv.Perm (Fin n), ∀ i, decodeReal (x.val i) = u (e i) := by
  let v := squash ∘ u
  let e := Tuple.sort v
  have hv : Function.Injective v := fun i j h => hu (by
    simpa only [v,Function.comp_apply,decodeReal_squash] using congrArg decodeReal h)
  have he : StrictMono (v ∘ e) := (Tuple.monotone_sort v).strictMono_of_injective (hv.comp e.injective)
  have hm (i) : v (e i) ∈ Set.Ioo 0 1 := by
    let a := u (e i)
    have h₁ := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.arctan_lt_pi_div_two a)
    have h₂ := (div_lt_div_iff_of_pos_right Real.pi_pos).2 (Real.neg_pi_div_two_lt_arctan a)
    have hp : Real.pi / 2 / Real.pi = 1/2 := by field_simp [Real.pi_ne_zero]
    rw [hp] at h₁
    rw [neg_div,hp] at h₂
    change 1/2 + Real.arctan a / Real.pi ∈ Set.Ioo 0 1
    exact ⟨by linarith,by linarith⟩
  refine ⟨⟨v ∘ e,hm,he⟩,?_,e,fun i => decodeReal_squash _⟩
  rw [winAvg_self,← div_eq_inv_mul]
  exact congrArg (· / (n:ℝ)) (Equiv.sum_comp e (independentMoment ∘ u))

private def possible (t : Row 2) (a : ℕ × ℕ) :=
  0 < a.1 ∧ a.1 < a.2 ∧ (2 : ℝ)⁻¹ ^ a.1 < |t 1| ∧
    ∃ x : SortedSample a.1, codeAverage x = t 0 ∧
      ∀ i, 1/2 < Real.sin (decodeReal (x.val i) * a.2)

private lemma possible_measurable (a : ℕ × ℕ) : MeasurableSet {t | possible t a} := by
  by_cases hn : 0 < a.1
  · obtain ⟨_,hR,g,hg,hg'⟩ := (code_decoding code_independent).1 a.1 hn
    let S := Set.range (@codeAverage a.1)
    let T := {x : S | ∀ i, 1/2 < Real.sin (decodeReal ((g x).val i) * a.2)}
    have hm : Measurable decodeReal := by
      unfold decodeReal
      simp only [Real.tan_eq_sin_div_cos]
      fun_prop
    have hT : MeasurableSet T := by
      simp only [T,Set.ofPred_forall]
      exact MeasurableSet.iInter fun i => measurableSet_lt measurable_const
        (Real.continuous_sin.measurable.comp ((hm.comp
          ((measurable_pi_apply i).comp (measurable_subtype_coe.comp hg))).mul_const _))
    have he : {t | possible t a} = {t : Row 2 | a.1 < a.2} ∩
        {t | (2 : ℝ)⁻¹ ^ a.1 < |t 1|} ∩ ((fun t : Row 2 => t 0) ⁻¹' (Subtype.val '' T)) := by
      ext t
      constructor
      · rintro ⟨_,h,ht,x,hx,hs⟩
        refine ⟨⟨h,ht⟩,⟨codeAverage x,Set.mem_range_self x⟩,?_,hx⟩
        have hge : g ⟨codeAverage x,Set.mem_range_self x⟩ = x :=
          code_average_injective code_independent _ hn (hg' _)
        unfold T
        simp only [Set.mem_ofPred_eq,hge]
        exact hs
      · rintro ⟨⟨h,ht⟩,x,hx,he⟩
        exact ⟨hn,h,ht,g x,(hg' x).trans he,hx⟩
    rw [he]
    exact ((MeasurableSet.const _).inter (measurableSet_lt measurable_const
      (measurable_pi_apply 1).abs)).inter
        (((MeasurableEmbedding.subtype_coe hR).measurableSet_image.2 hT).preimage (measurable_pi_apply 0))
  · simp [possible,hn]

private lemma select_possible :
    ∃ pick : Row 2 → ℕ × ℕ, Measurable pick ∧
      ∀ t, if ∃ a, possible t a then possible t (pick t) else pick t = (0,0) := by
  let e (k : ℕ) := (Encodable.decode k).getD ((0,0) : ℕ × ℕ)
  let p (t : Row 2) (k : ℕ) := possible t (e k) ∨ (¬ ∃ a, possible t a) ∧ e k = (0,0)
  have hex (t) : ∃ k, p t k := by
    by_cases h : ∃ a, possible t a
    · obtain ⟨a,ha⟩ := h
      obtain ⟨k,hk⟩ := Encodable.surjective_decode_getD (ℕ × ℕ) (0,0) a
      exact ⟨k,Or.inl ((show e k = a from hk).symm ▸ ha)⟩
    · obtain ⟨k,hk⟩ := Encodable.surjective_decode_getD (ℕ × ℕ) (0,0) (0,0)
      exact ⟨k,Or.inr ⟨h,hk⟩⟩
  have hm (k) : MeasurableSet {t | p t k} := by
    have h : MeasurableSet {t | ∃ a, possible t a} := by
      rw [Set.ofPred_exists]
      exact MeasurableSet.iUnion possible_measurable
    exact (possible_measurable _).union (h.compl.inter (MeasurableSet.const _))
  refine ⟨fun t => e (Nat.find (hex t)),(measurable_of_countable e).comp (measurable_find hex hm),?_⟩
  intro t
  rcases Nat.find_spec (hex t) with h | ⟨h,he⟩
  · rw [ite_eq_left (show ∃ a, possible t a from ⟨_,h⟩)]
    exact h
  · rw [ite_eq_right h]
    exact he

private def amplitudeAt (n : ℕ) : ℝ := if n = 0 then 0 else (Real.log (n+2))⁻¹

private lemma amplitudeAt_limit : Tendsto amplitudeAt atTop (𝓝 0) := by
  have ht := tendsto_inv_atTop_zero.comp
    (Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ 2 tendsto_natCast_atTop_atTop))
  refine ht.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  exact (ite_eq_right hn.ne').symm

private lemma selected_continuous {pick : Row 2 → ℕ × ℕ}
    (hp : ∀ t, if ∃ a, possible t a then possible t (pick t) else pick t = (0,0))
    {g : ℕ → ℝ} (hg : Tendsto g atTop (𝓝 0)) (hg0 : g 0 = 0)
    {i : ℕ × ℕ → ℕ} (hi : ∀ a, a.1 ≤ i a) (hi0 : i (0,0) = 0) {t : Row 2} (ht : t 1 = 0) :
    g (i (pick t)) = 0 ∧ ContinuousAt (fun x => g (i (pick x))) t := by
  have hzero : ¬ ∃ a, possible t a := by
    rintro ⟨a,_,_,ha,_⟩
    rw [ht,abs_zero] at ha
    exact (not_lt_of_ge (by positivity)) ha
  have h := hp t
  rw [ite_eq_right hzero] at h
  have he : g (i (pick t)) = 0 := by rw [h,hi0,hg0]
  refine ⟨he,?_⟩
  change Tendsto _ _ (𝓝 (g (i (pick t))))
  rw [he]
  apply Metric.tendsto_nhds.2
  intro ε hε
  obtain ⟨N,hN⟩ := eventually_atTop.1 (Metric.tendsto_nhds.1 hg ε hε)
  have hs : ∀ᶠ u in 𝓝 t, |u 1| < (2:ℝ)⁻¹ ^ N :=
    ((continuous_apply (1 : Fin 2)).abs.tendsto t).eventually
      (gt_mem_nhds (by
        rw [ht,abs_zero]
        positivity))
  filter_upwards [hs] with u hu
  have h := hp u
  split at h
  · apply hN
    apply le_trans _ (hi _)
    by_contra! hlt
    exact (not_lt_of_ge (pow_le_pow_of_le_one (by norm_num : 0 ≤ (2:ℝ)⁻¹)
      (by norm_num) hlt.le)) (h.2.2.1.trans hu)
  · simp [h,hi0,hg0,hε]

-- The code needs only the signed input: the steering test is odd in its first argument.
set_option maxHeartbeats 800000 in
lemma decoder76_exists : ∃ D : Decoder76, GoodDecoder76 D := by
  obtain ⟨pick,hm,hp⟩ := select_possible
  let D : Decoder76 := {
    paired := fun u v => independentMoment (u * Real.sign v)
    amplitude := fun t => amplitudeAt (pick t).1
    frequency := fun t => ((pick t).2:ℝ)⁻¹ }
  have hb (n : ℕ) : 0 ≤ amplitudeAt n ∧ amplitudeAt n ≤ 1 := by
    by_cases hn : n = 0
    · simp [amplitudeAt,hn]
    have hn' : 1 ≤ (n:ℝ) := by exact_mod_cast (Nat.one_le_iff_ne_zero.2 hn)
    have hlog : 1 ≤ Real.log (n+2) :=
      (Real.le_log_iff_exp_le (by positivity)).2 (Real.exp_one_lt_three.le.trans (by linarith))
    rw [amplitudeAt,ite_eq_right hn]
    exact ⟨inv_nonneg.mpr (zero_le_one.trans hlog),inv_le_one_of_one_le₀ hlog⟩
  have hf (n : ℕ) : 0 ≤ (n:ℝ)⁻¹ ∧ (n:ℝ)⁻¹ ≤ 1 := by
    by_cases hn : n = 0
    · simp [hn]
    exact ⟨by positivity,inv_le_one_of_one_le₀ (by exact_mod_cast Nat.one_le_iff_ne_zero.2 hn)⟩
  refine ⟨D,?_,fun u v => code_bounded _,(measurable_of_countable amplitudeAt).comp
    (measurable_fst.comp hm),(measurable_of_countable (fun n : ℕ => (n:ℝ)⁻¹)).comp (measurable_snd.comp hm),
    fun t => ⟨(hb _).1,(hb _).2,hf _⟩,?_⟩
  · have hsign : Measurable Real.sign := by
      unfold Real.sign
      exact Measurable.ite (measurableSet_lt measurable_id measurable_const) measurable_const
        (Measurable.ite (measurableSet_lt measurable_const measurable_id) measurable_const measurable_const)
    exact code_borel.comp (measurable_fst.mul (hsign.comp measurable_snd))
  intro t₀
  have ha := selected_continuous hp amplitudeAt_limit (by simp [amplitudeAt])
    (i := Prod.fst) (fun _ => le_rfl) rfl (t := t₀) rfl
  have hfreq (t : Row 2) : (pick t).1 ≤ (pick t).2 := by
    have h := hp t
    split at h
    · exact h.2.1.le
    · simp [h]
  have hzero : (pick t₀).2 = 0 := by
    have h := hp t₀
    split at h
    · have hlt := h.2.2.1
      rw [show t₀ 1 = 0 from rfl,abs_zero] at hlt
      exact (not_lt_of_ge (by positivity) hlt).elim
    · simp [h]
  have hlim : Tendsto (fun n : ℕ => (n:ℝ)⁻¹) atTop (𝓝 0) :=
    tendsto_inv_atTop_zero.comp tendsto_natCast_atTop_atTop
  have hi := selected_continuous hp (g := fun n => (n:ℝ)⁻¹) hlim (by simp)
    (i := fun a => max a.1 a.2) (fun _ => le_max_left _ _) rfl (t := t₀) rfl
  have he : D.frequency = (fun t => ((max (pick t).1 (pick t).2 : ℕ):ℝ)⁻¹) := by
    funext t
    rw [max_eq_right (hfreq t)]
  have hb₀ : D.frequency t₀ = 0 := by
    change ((pick t₀).2:ℝ)⁻¹ = 0
    simp [hzero]
  refine ⟨ha.1,hb₀,ha.2,he.symm ▸ hi.2,?_⟩
  intro n hn
  filter_upwards [signed_sine_sample hn] with z hz
  let y (i : Fin n) := z.1 i * Real.sign (z.2 i)
  let t := decoderInput76 D z.1 z.2
  intro ht
  change (2:ℝ)⁻¹ ^ n < |t 1| at ht
  obtain ⟨x,hx,e,hdec⟩ := sorted_code y hz.1
  change codeAverage x = t 0 at hx
  obtain ⟨k,hk,hgood⟩ := hz.2
  have hpos : possible t (n,k) := by
    refine ⟨hn,hk,ht,x,hx,fun i => ?_⟩
    rw [hdec]
    exact hgood (e i)
  have hpt := hp t
  rw [ite_eq_left (show ∃ a, possible t a from ⟨_,hpos⟩)] at hpt
  obtain ⟨hm,hk',_,x',hx',hgood'⟩ := hpt
  have hn' : (pick t).1 = n := by
    by_contra hne
    exact Set.disjoint_left.1 ((code_decoding code_independent).2 _ _ hm hn hne)
      (show t 0 ∈ Set.range (@codeAverage (pick t).1) from ⟨x',hx'⟩) ⟨x,hx⟩
  have hgood'' : ∀ i, 1/2 < Real.sin (decodeReal (x.val i) * (pick t).2) := by
    have hex : ∃ u : SortedSample (pick t).1, codeAverage u = t 0 ∧
        ∀ i, 1/2 < Real.sin (decodeReal (u.val i) * (pick t).2) := ⟨x',hx',hgood'⟩
    rw [hn'] at hex
    obtain ⟨u,hu,h⟩ := hex
    rw [code_average_injective code_independent n hn (hx.trans hu.symm)]
    exact h
  change amplitudeAt (pick t).1 = _ ∧ 0 < ((pick t).2:ℝ)⁻¹ ∧
    ∀ i, 1/2 < Real.sin (z.1 i / ((pick t).2:ℝ)⁻¹) * Real.sign (z.2 i)
  refine ⟨?_,inv_pos.2 (Nat.cast_pos.2 (hm.trans hk')),?_⟩
  · rw [amplitudeAt,hn',ite_eq_right (by omega : n ≠ 0)]
  · intro i
    have hh := hgood'' (e.symm i)
    rw [hdec,e.apply_symm_apply] at hh
    unfold y at hh
    rw [div_inv_eq_mul]
    rcases Real.sign_apply_eq (z.2 i) with h|h|h <;> simp [h] at hh ⊢ <;> exact hh

#print axioms decoder76_exists

end TensorEngine.BorelFeedback.VarDim
