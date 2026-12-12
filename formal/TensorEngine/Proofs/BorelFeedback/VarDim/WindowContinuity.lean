import TensorEngine.Proofs.RankFree.Continuity
import TensorEngine.Proofs.BorelFeedback.VarDim.PopulationWindowEvidence
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowEnvelope

open Set Filter MeasureTheory
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

set_option maxHeartbeats 800000

open Programs Programs.Measurable

variable {k L d : ℕ} {μ : Measure (Row k)} {θ : Row L} {f : Row k × Row L → ℝ}

/-- With polynomial moments, the two growth radii and the exceptional-set conventions coincide. -/
lemma hcont_iff_rankFree (hμ : PolyMoments μ) :
    HCont d μ θ f ↔ Programs.RankFree.HCont d f μ θ := by
  constructor
  · rintro ⟨hm,r,hr,A,D,hD,hb,hg,N,hN,h₀,ho⟩
    have hA : 0 ≤ A := by simpa using (abs_nonneg _).trans (hg 0 θ (by simpa using hr.le))
    obtain ⟨_,_,hd⟩ := hD.bound
    refine ⟨hm,⟨r,hr,A,hA,hg⟩,r,hr,A,hA,D,?_,hD.vanishes,?_⟩
    · exact fun s hs => ⟨(hd s hs.1 hs.2).1,
        fun u => ⟨((hd s hs.1 hs.2).2 u).1, hb s hs.1 hs.2 u⟩⟩
    · have h' : ∀ᵐ u ∂μ, u ∉ N := ae_iff.2 (by simpa using h₀)
      exact h'.mono fun u hu s hs => ho s hs.1 hs.2 u hu
  · rintro ⟨hm,⟨r,hr,A,_,hg⟩,s,hs,B,_,D,hd,ht,ho⟩
    obtain ⟨N,hsub,hN,h₀⟩ := exists_measurable_superset_of_null (ae_iff.mp ho)
    have hD : Envelope μ (min r s) D := by
      refine ⟨lt_min hr hs,⟨B,d,fun t ht ht' => hd t ⟨ht,le_trans ht' (min_le_right _ _)⟩⟩,?_,ht⟩
      intro t ht ht'
      obtain ⟨hmeas,hb⟩ := hd t ⟨ht,le_trans ht' (min_le_right _ _)⟩
      apply ((hμ d).const_mul B).mono' hmeas.aestronglyMeasurable
      exact ae_of_all _ fun u => (Real.norm_of_nonneg (hb u).1).trans_le (hb u).2
    refine ⟨hm,min r s,lt_min hr hs,max A B,D,hD,?_,?_,N,hN,h₀,?_⟩
    · exact fun t ht ht' u => ((hd t ⟨ht,le_trans ht' (min_le_right _ _)⟩).2 u).2.trans
        (mul_le_mul_of_nonneg_right (le_max_right _ _) (by positivity))
    · exact fun u t h => (hg u t (le_trans h (min_le_left _ _))).trans
        (mul_le_mul_of_nonneg_right (le_max_left _ _) (by positivity))
    · intro t ht ht' u hu v a hv ha
      by_contra hn
      exact hu (hsub (show ¬ ∀ z ∈ Set.Ioc 0 s, ∀ w b, ‖w-u‖ ≤ z → ‖b-θ‖ ≤ z →
        |f (w,b)-f (u,θ)| ≤ D z u from fun h =>
          hn (h t ⟨ht,le_trans ht' (min_le_right _ _)⟩ v a hv ha)))

lemma HCont.h1 (h : HCont d μ θ f) : H1 μ θ f := by
  obtain ⟨hm,r,hr,A,D,hD,_,hg,N,hN,h₀,ho⟩ := h
  exact ⟨⟨hm,r,hr,A,d,hg⟩,r,D,hD,N,hN,h₀,
    fun s hs hsr u hu t ht => ho s hs hsr u hu u t (by simpa using hs.le) ht⟩

/-- A local Lipschitz bound with a polynomial weight gives the same degree for both envelopes. -/
lemma hcont_weighted (hμ : PolyMoments μ) (hm : Measurable f) {A : ℝ} (hA : 0 ≤ A)
    (hg : ∀ u t, ‖t-θ‖ ≤ 1 → |f (u,t)| ≤ A*(1+‖u‖)^d)
    (ho : ∀ r : ℝ, 0 < r → r ≤ 1 → ∀ u v t, ‖v-u‖ ≤ r → ‖t-θ‖ ≤ r →
      |f (v,t)-f (u,θ)| ≤ r*(A*(1+‖u‖)^d)) : HCont d μ θ f := by
  have hb (r : ℝ) (hr : r ≤ 1) (u : Row k) : r*(A*(1+‖u‖)^d) ≤ A*(1+‖u‖)^d :=
    mul_le_of_le_one_left (by positivity) hr
  refine ⟨hm,1,one_pos,A,fun r u => r*(A*(1+‖u‖)^d),
    ⟨one_pos,⟨A,d,?_⟩,fun r _ _ => ((hμ d).const_mul A).const_mul r,?_⟩,
    fun r _ => hb r,hg,∅,MeasurableSet.empty,measure_empty,fun r hr hr' u _ => ho r hr hr' u⟩
  · intro r hr hr'
    exact ⟨by fun_prop, fun u => ⟨by positivity, hb r hr' u⟩⟩
  · simp only [integral_const_mul]
    simpa only [zero_mul,id_eq] using (tendsto_id.mono_left nhdsWithin_le_nhds :
      Tendsto (fun r : ℝ => r) (𝓝[Set.Ioi 0] 0) (𝓝 0)).mul_const (A * ∫ u, (1+‖u‖)^d ∂μ)

lemma hcont_const (μ : Measure (Row k)) (θ : Row L) (c : ℝ) (d : ℕ) :
    HCont d μ θ (fun _ => c) := by
  refine ⟨measurable_const,1,one_pos,|c|,_,zeroEnvelope μ one_pos,
    fun _ _ _ _ => by positivity,fun u _ _ => ?_,∅,MeasurableSet.empty,measure_empty,?_⟩
  · exact le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (by simp))
  · intros
    simp

lemma hcont_coord (μ : Measure (Row k)) [IsProbabilityMeasure μ] (θ : Row L) (i : Fin k)
    (hd : 1 ≤ d) : HCont d μ θ (fun x => x.1 i) := by
  have hw (u : Row k) : 1+‖u‖ ≤ 1*(1+‖u‖)^d := by
    rw [one_mul]
    simpa only [pow_one] using pow_le_pow_right₀ (show 1 ≤ 1+‖u‖ by simp) hd
  refine ⟨(measurable_pi_apply i).comp measurable_fst,1,one_pos,1,fun r _ => r,
    ⟨one_pos,⟨1,0,fun r hr hr' => ⟨measurable_const,fun _ => ⟨hr.le, by simpa using hr'⟩⟩⟩,
      fun _ _ _ => integrable_const _,?_⟩,fun r _ hr u => hr.trans ((by simp : 1 ≤ 1+‖u‖).trans (hw u)),
    ?_,∅,MeasurableSet.empty,measure_empty,?_⟩
  · simp only [integral_const,probReal_univ,one_smul]
    exact nhdsWithin_le_nhds
  · intro u _ _
    rw [← Real.norm_eq_abs]
    exact (norm_le_pi_norm u i).trans ((le_add_of_nonneg_left zero_le_one).trans (hw u))
  · intro r _ _ u _ v _ hv _
    simpa only [Pi.sub_apply,Real.norm_eq_abs] using (norm_le_pi_norm (v-u) i).trans hv

/-- Joint oscillation pulls back to arbitrary free zero coordinates, with no row cutoff. -/
lemma HCont.osc {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K : ℕ}
    {P : Program C M L} {p : Scales} {dead : Set ℕ}
    (h : HCont d (P.pop p k).law (P.pop p k).θ f)
    (hB : P.jointBorel K) (hg : ∀ a < K, PolyBounded (P.freeze p a)) (hk : k ≤ K)
    (hz : ∀ j < k, P.pivot p j = 0 → j ∈ dead) :
    P.osc p dead (fun j _ => P.coef p j) f := by
  let S := P.pos p k
  let T := P.deadAt p dead k
  let B := P.frozenEmbed p k
  let A := P.surrogate p dead k
  let E (u : Row (Fintype.card ↑S)) (v : Row (Fintype.card ↑T)) :=
    P.embed p dead (fun j _ => P.coef p j) k (P.pop p k).θ u v
  have hE (u v) (i : Fin k) : E u v i = if i ∈ S then picked S u i else picked T v i := by
    by_cases hi : i ∈ S
    · simp only [E,Program.embed, rebuildRow,show i ∈ P.pos p k from hi,hi,ite_true]
      rfl
    have hp : P.pivot p i = 0 := le_antisymm
      (le_of_not_gt fun h => hi (Finset.mem_filter.2 ⟨Finset.mem_univ _,h⟩))
      (integral_nonneg fun _ => sq_nonneg _)
    have ht : i ∈ T := Finset.mem_filter.2 ⟨Finset.mem_univ _,hp,hz _ i.isLt hp⟩
    simp only [E,Program.embed, rebuildRow,show i ∉ P.pos p k from hi,hi,ite_false,
      show i ∈ P.deadAt p dead k from ht,ite_true]
    rfl
  have he (u) : E u (A u) = B u :=
    hybrid_window_embed_at_center (b := fun j _ => P.coef p j)
      (fun _ _ _ _ _ => rfl) hk (fun _ _ _ _ _ _ => rfl) u
  have hM : Measurable B := measurable_frozenEmbed
  have hp := scaled_reduced_frozen_pushforward hB hg hk
  obtain ⟨L₀,hL,hb⟩ := scaled_frozen_embed_bound (P := P) (p := p) (k := k)
  obtain ⟨hm,r₀,hr₀,C₀,D,hD,hDb,hg',N,hmN,hN,ho⟩ := h
  have hC : 0 ≤ C₀ := by
    simpa using (abs_nonneg _).trans (hg' 0 (P.pop p k).θ (by simpa using hr₀.le))
  have hD' : Envelope (P.reducedLaw p k) r₀ (fun r u => D r (B u)) := by
    obtain ⟨_,_,hd⟩ := hD.bound
    refine ⟨hr₀,⟨C₀*L₀^d,d,?_⟩,?_,?_⟩
    · intro r hr hr'
      refine ⟨(hd r hr hr').1.comp hM,fun u => ⟨((hd r hr hr').2 _).1,(hDb r hr hr' _).trans ?_⟩⟩
      rw [mul_assoc, ← mul_pow]
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (by
          rw [mul_add,mul_one]
          exact add_le_add hL (hb u)) _) hC
    · intro r hr hr'
      have hi := hD.integrable r hr hr'
      rw [← hp] at hi
      exact hi.comp_measurable hM
    · apply hD.vanishes.congr'
      filter_upwards [self_mem_nhdsWithin, nhdsWithin_le_nhds (Iic_mem_nhds hr₀)] with r hr hr'
      rw [← hp,integral_map hM.aemeasurable (hd r hr hr').1.aestronglyMeasurable]
  refine ⟨hm,r₀,C₀,d,B ⁻¹' N,_,⟨?_,hD',hmN.preimage hM,?_,?_,?_⟩⟩
  · change Measurable (fun x : (Row (Fintype.card ↑S) × Row (Fintype.card ↑T)) × Row L =>
      f (E x.1.1 x.1.2,x.2))
    have hme : Measurable (fun x : (Row (Fintype.card ↑S) × Row (Fintype.card ↑T)) × Row L =>
        E x.1.1 x.1.2) := by
      apply measurable_pi_iff.2
      intro i
      simp only [hE,picked]
      split_ifs <;> fun_prop
    exact hm.comp (hme.prodMk measurable_snd)
  · rw [← Measure.map_apply hM hmN, show (P.reducedLaw p k).map B = _ from hp,hN]
  · intro u v t ht
    apply (hg' (E u v) t ht).trans
    have hn : ‖E u v‖ ≤ ‖u‖ + ‖v‖ := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => ?_
      rw [hE]
      split
      · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_right (norm_nonneg v))
      · exact (norm_picked_le_reduced _ _ _).trans (le_add_of_nonneg_left (norm_nonneg u))
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) _) hC
  · intro r hr hr' u hu v t hv ht
    change |f (E u v,t) - f (E u (A u),(P.pop p k).θ)| ≤ D r (B u)
    rw [he]
    refine ho r hr hr' (B u) hu (E u v) t ?_ ht
    rw [← he]
    refine (pi_norm_le_iff_of_nonneg hr.le).2 fun i => ?_
    rw [Pi.sub_apply,hE,hE]
    split
    · simpa using hr.le
    · have hsub : picked T v i - picked T (A u) i = picked T (v-A u) i := by
        unfold picked
        split_ifs <;> simp
      rw [hsub]
      exact (norm_picked_le_reduced _ _ _).trans hv

/-- Feedback through a Lipschitz scalar coefficient preserves linear row growth. -/
lemma hcont_affine_coord (hμ : PolyMoments μ) (θ : Row L) (a : ℝ) (i : Fin k)
    {g : Row L → ℝ} (hm : Measurable g) (hl : ∀ t, |g t - g θ| ≤ ‖t-θ‖) :
    HCont 1 μ θ (fun x => a + g x.2 * x.1 i) := by
  let A := 1 + |a| + |g θ|
  have hA : 1 ≤ A := by
    unfold A
    linarith [abs_nonneg a,abs_nonneg (g θ)]
  have hb (t) (ht : ‖t-θ‖ ≤ 1) : |g t| ≤ A := by
    have hh := abs_add_le (g t-g θ) (g θ)
    rw [sub_add_cancel] at hh
    unfold A
    linarith [hl t,abs_nonneg a]
  have hi (u : Row k) : |u i| ≤ ‖u‖ := by simpa only [Real.norm_eq_abs] using norm_le_pi_norm u i
  apply hcont_weighted hμ (by fun_prop) (zero_le_one.trans hA)
  · intro u t ht
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,pow_one,mul_add,mul_one]
    exact add_le_add (by
      unfold A
      linarith [abs_nonneg (g θ)])
      (mul_le_mul (hb _ ht) (hi _) (abs_nonneg _) (zero_le_one.trans hA))
  · intro r hr hr' u v t hv ht
    have hv' : |v i - u i| ≤ r := (hi (v-u)).trans hv
    rw [show a + g t * v i - (a + g θ * u i) =
      g t * (v i-u i) + (g t-g θ) * u i by ring]
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul,abs_mul,pow_one]
    calc
      _ ≤ A*r + r*‖u‖ := add_le_add
        (mul_le_mul (hb _ (ht.trans hr')) hv' (abs_nonneg _) (zero_le_one.trans hA))
        (mul_le_mul ((hl t).trans ht) (hi _) (abs_nonneg _) hr.le)
      _ ≤ _ := by nlinarith [mul_le_mul_of_nonneg_right hA (mul_nonneg hr.le (norm_nonneg u))]

private lemma controlled_radial (A : ℝ) (p : ℕ) :
    Controlled (fun u : Row k => A * (1+‖u‖)^p) := by
  refine (controlled_const A).mul ?_
  induction p with
  | zero => simpa only [pow_zero] using (controlled_const (k := k) 1)
  | succ p ih =>
    simp only [pow_succ]
    exact ih.mul ((controlled_const 1).add controlled_norm)

/-- Polynomial H1 envelopes are also admissible in the controlled window calculus. -/
lemma hctrl_of_h1 (h : H1 μ θ f) : HCtrl μ θ f := by
  obtain ⟨⟨hm,r,hr,A,p,hg⟩,s,D,hD,N,hN,h₀,ho⟩ := h
  obtain ⟨B,q,hb⟩ := hD.bound
  have ha (u : Row k) : 0 ≤ A*(1+‖u‖)^p :=
    (abs_nonneg _).trans (hg u θ (by simpa using hr.le))
  have hB (u : Row k) : 0 ≤ B*(1+‖u‖)^q :=
    ((hb s hD.positive le_rfl).2 u).1.trans ((hb s hD.positive le_rfl).2 u).2
  refine ⟨hm,min r s,lt_min hr hD.positive,_,(controlled_radial A p).add (controlled_radial B q),
    fun u t ht => (hg u t (ht.trans (min_le_left _ _))).trans (le_add_of_nonneg_right (hB u)),D,
    ?_,hD.vanishes,N,hN,h₀,fun δ hδ hδ' => ho δ hδ (hδ'.trans (min_le_right _ _))⟩
  intro δ hδ hδ'
  have hs := hδ'.trans (min_le_right _ _)
  obtain ⟨hd,hb'⟩ := hb δ hδ hs
  exact ⟨hd,hD.integrable δ hδ hs,fun u => ⟨(hb' u).1,
    (hb' u).2.trans (le_add_of_nonneg_left (ha u))⟩⟩

end TensorEngine.BorelFeedback.VarDim
