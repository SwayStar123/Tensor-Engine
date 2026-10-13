/- Multi-query attention with a fixed number G of key heads: G key readouts, each shared by n query heads (m = G n heads),
   the keys' dimensions fixed. The head average converges in probability to the AVERAGE of the G conditional limits at
   the G executed key arrays, a random variable with variance Var(h)/G for G independent keys (so a deterministic limit
   needs G -> infinity, i.e. a number of key heads that grows with the width, as grouped-query attention with a fixed
   group size). The Chebyshev rate is G B² / (n ε²). -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.FixedKV

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

/-- Selecting coordinates (injectively) of an iid product measure gives the iid product measure. -/
lemma pi_map_inj {ι κ : Type*} [Fintype ι] [Fintype κ] {α : Type*} [MeasurableSpace α] (μ : Measure α)
    [IsProbabilityMeasure μ] {e : κ → ι} (he : Function.Injective e) :
    (Measure.pi fun _ : ι => μ).map (fun x k => x (e k)) = Measure.pi fun _ : κ => μ := by
  have hind : iIndepFun (fun k (x : ι → α) => x (e k)) (Measure.pi fun _ : ι => μ) :=
    (iIndepFun_pi (X := fun _ (y : α) => y) (μ := fun _ : ι => μ) (fun _ => aemeasurable_id)).precomp he
  rw [(iIndepFun_iff_map_fun_eq_pi_map (fun k => (measurable_pi_apply (e k)).aemeasurable)).1 hind]
  congr 1
  funext k
  exact (measurePreserving_eval (fun _ : ι => μ) (e k)).map_eq

variable (dh : ℕ) (hdh : 2 ≤ dh) (G n : ℕ)

/-- The weights: G key readouts and the dense matrices of the G n heads' block program. -/
abbrev mqaGLaw : Measure ((Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ)) :=
  (Measure.pi fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh))).prod (denseLaw (attnWit dh hdh) (G * n))

/-- The head average: head (g, i) (the i-th head of key group g) with the keys of group g. -/
def mqaGAvg (S : MqaStat dh) (w : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ)) : ℝ :=
  (∑ j : Fin (G * n), S (mqaK dh (G * n) (w.1 (finProdFinEquiv.symm j).1)) (bvars (attnWit dh hdh) (G * n) w.2 6 j)) / (G * n : ℕ)

/-- The conditional limit: the average over the G key groups of the Gaussian expectation at the group's executed keys. -/
def mqaGLim (S : MqaStat dh) (w : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ)) : ℝ :=
  (∑ g : Fin G, mqaLimG dh S (G * n) (w.1 g)) / G

section Main

variable {dh : ℕ} (hdh : 2 ≤ dh) {G n : ℕ}

lemma mqaGAvg_eq (hn : 0 < G * n) (S : MqaStat dh)
    (w : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ)) :
    mqaGAvg dh hdh G n S w = (∑ g : Fin G, ∑ i : Fin n, flatS S (mqaKrows hdh (w.1 g))
      (attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))) / (G * n : ℕ) := by
  unfold mqaGAvg
  congr 1
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun i _ => ?_
  simp only [Equiv.symm_apply_apply]
  unfold flatS
  have h1 : bvars (attnWit dh hdh) (G * n) w.2 6 (finProdFinEquiv (g, i))
      = fun t c => attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)) (finProdFinEquiv (t, c)) := by
    funext t c
    exact attnWit_bvars dh hdh (G * n) hn w.2 _ t c
  have h2 : mqaK dh (G * n) (w.1 g) = fun p c => mqaKrows hdh (w.1 g) (p, c) := by
    funext p c
    exact mqaK_eq hdh hn (w.1 g) p c
  rw [h1, h2]

lemma mqaGLim_eq (hn : 0 < G * n) (S : MqaStat dh)
    (w : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ)) :
    mqaGLim dh hdh G n S w = (∑ g : Fin G, condMean (flatS S) (mqaKrows hdh (w.1 g))) / G := by
  unfold mqaGLim
  congr 1
  exact Finset.sum_congr rfl fun g _ => mqaLimG_eq hdh S hn (w.1 g)

/-- One key group: the average over its n heads is within ε of the conditional mean at its keys, up to Chebyshev. -/
lemma group_bound (hG : 0 < G) (hn : 0 < n) (S : MqaStat dh)
    (hS : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => S x.1 x.2)) {B : ℝ}
    (hB : ∀ K r, |S K r| ≤ B) (g : Fin G) {ε : ℝ} (hε : 0 < ε) :
    mqaGLaw dh hdh G n {w | ε ≤ |(∑ i : Fin n, flatS S (mqaKrows hdh (w.1 g))
        (attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))) / n - condMean (flatS S) (mqaKrows hdh (w.1 g))|}
      ≤ ENNReal.ofReal (B ^ 2 / (n * ε ^ 2)) := by
  have hGn : 0 < G * n := Nat.mul_pos hG hn
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (stdG (Fin dh × Fin (G * n * dh))) := by unfold stdG; infer_instance
  haveI : IsProbabilityMeasure (denseLaw (attnWit dh hdh) (G * n)) := denseLaw_prob _ _
  have hF : Measurable (Function.uncurry (flatS S)) := by
    have hK : Measurable (fun x : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) => fun (p : Fin 2) (c : Fin dh) => x.1 (p, c)) :=
      measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp measurable_fst
    have hr : Measurable (fun x : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) =>
        fun (t : Fin 6) (c : Fin dh) => x.2 (finProdFinEquiv (t, c))) :=
      measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp measurable_snd
    exact hS.comp (hK.prodMk hr)
  let Φ : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ) →
      (Fin 2 × Fin dh → ℝ) × (Fin n → Fin (6 * dh) → ℝ) :=
    fun w => (mqaKrows hdh (w.1 g), fun i => attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))
  have hΦ : Measurable Φ := by
    refine Measurable.prodMk ?_ ?_
    · exact (measurable_mqaKrows hdh).comp ((measurable_pi_apply g).comp measurable_fst)
    · exact measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp ((measurable_attnRows dh hdh (G * n)).comp measurable_snd)
  have hlaw : (mqaGLaw dh hdh G n).map Φ = (stdG (Fin 2 × Fin dh)).prod (Limits.weightLaw n (6 * dh)) := by
    have hk : (Measure.pi fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh))).map
        (fun x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ) => mqaKrows hdh (x g)) = stdG (Fin 2 × Fin dh) := by
      have h1 := (measurePreserving_eval (fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh))) g).map_eq
      have h2 : (fun x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ) => mqaKrows hdh (x g))
          = (mqaKrows hdh) ∘ (fun x => x g) := rfl
      rw [h2, ← Measure.map_map (measurable_mqaKrows hdh) (measurable_pi_apply g)]
      have h3 : (Measure.pi fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh))).map (fun x => x g)
          = stdG (Fin dh × Fin (G * n * dh)) := h1
      rw [show (fun x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ) => x g) = Function.eval g from rfl] at h3 ⊢
      rw [h3]
      exact mqaKrows_law hdh hGn
    have hr : (denseLaw (attnWit dh hdh) (G * n)).map
        (fun W i => attnRows dh hdh (G * n) W (finProdFinEquiv (g, i))) = Limits.weightLaw n (6 * dh) := by
      have h2 : (fun W : DIdx (attnWit dh hdh) (G * n) → ℝ => fun i : Fin n => attnRows dh hdh (G * n) W (finProdFinEquiv (g, i)))
          = (fun (E : Fin (G * n) → Fin (6 * dh) → ℝ) (i : Fin n) => E (finProdFinEquiv (g, i))) ∘ attnRows dh hdh (G * n) := rfl
      rw [h2, ← Measure.map_map (measurable_pi_iff.2 fun i => measurable_pi_apply _) (measurable_attnRows dh hdh (G * n)),
        attnRows_law dh hdh (G * n) hGn]
      exact pi_map_inj (Measure.pi fun _ : Fin (6 * dh) => gaussianReal 0 1)
        (e := fun i : Fin n => finProdFinEquiv (g, i))
        (fun a b h => (Prod.mk.inj (finProdFinEquiv.injective h)).2)
    have := Measure.map_prod_map (Measure.pi fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh)))
      (denseLaw (attnWit dh hdh) (G * n))
      (f := fun x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ) => mqaKrows hdh (x g))
      (g := fun W : DIdx (attnWit dh hdh) (G * n) → ℝ => fun i : Fin n => attnRows dh hdh (G * n) W (finProdFinEquiv (g, i)))
      ((measurable_mqaKrows hdh).comp (measurable_pi_apply g))
      (measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_attnRows dh hdh (G * n)))
    rw [hk, hr] at this
    exact this.symm
  have := Measure.le_map_apply (μ := mqaGLaw dh hdh G n) hΦ.aemeasurable
    {x : (Fin 2 × Fin dh → ℝ) × (Fin n → Fin (6 * dh) → ℝ) |
      ε ≤ |(∑ i, flatS S x.1 (x.2 i)) / n - condMean (flatS S) x.1|}
  rw [hlaw] at this
  exact le_trans (le_of_eq rfl) (this.trans (cond_lln (stdG (Fin 2 × Fin dh)) hF (B := B) (fun κ ξ => hB _ _) hn hε))

/-- **Conditional limit of multi-query attention with G key heads.** For a fixed number G of key heads, each shared by
    n query heads (G n heads in all), the average over the heads of any bounded measurable statistic of (the executed
    block rows of head j, the keys of its key group) converges in probability, as n → ∞, to the AVERAGE over the G key
    groups of the Gaussian expectation over one head's row at the group's executed keys: a RANDOM limit (for τ ≠ 0 and
    the head-weight statistic it is not a constant, `mqaG_no_deterministic_limit`), Chebyshev rate G B² / (n ε²). -/
theorem mqaG_cvp (hG : 0 < G) (S : MqaStat dh)
    (hS : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => S x.1 x.2)) {B : ℝ}
    (hB : ∀ K r, |S K r| ≤ B) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun n => mqaGLaw dh hdh G n {w | ε ≤ |mqaGAvg dh hdh G n S w - mqaGLim dh hdh G n S w|}) atTop (𝓝 0) := by
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (g := fun _ => (0 : ENNReal)) (h := fun n : ℕ => (G : ENNReal) * ENNReal.ofReal (B ^ 2 / (n * ε ^ 2))) ?_
    (Eventually.of_forall fun n => zero_le) ?_
  · have h0 : Tendsto (fun n : ℕ => ENNReal.ofReal (B ^ 2 / (n * ε ^ 2))) atTop (𝓝 0) := by
      rw [← ENNReal.ofReal_zero]
      refine ENNReal.tendsto_ofReal ?_
      have : Tendsto (fun n : ℕ => B ^ 2 / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
        tendsto_const_div_atTop_nhds_zero_nat _
      refine this.congr fun n => ?_
      rw [div_div, mul_comm (ε ^ 2)]
    simpa using ENNReal.Tendsto.const_mul h0 (Or.inr (ENNReal.natCast_ne_top G))
  · filter_upwards [eventually_gt_atTop 0] with n hn
    have hGn : 0 < G * n := Nat.mul_pos hG hn
    have hsub : {w | ε ≤ |mqaGAvg dh hdh G n S w - mqaGLim dh hdh G n S w|}
        ⊆ ⋃ g : Fin G, {w | ε ≤ |(∑ i : Fin n, flatS S (mqaKrows hdh (w.1 g))
            (attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))) / n - condMean (flatS S) (mqaKrows hdh (w.1 g))|} := by
      intro w hw
      simp only [Set.mem_setOf_eq, Set.mem_iUnion] at hw ⊢
      by_contra hcon
      push_neg at hcon
      rw [mqaGAvg_eq hdh hGn S w, mqaGLim_eq hdh hGn S w] at hw
      set f : Fin G → ℝ := fun g => (∑ i : Fin n, flatS S (mqaKrows hdh (w.1 g))
        (attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))) / n with hf
      set cm : Fin G → ℝ := fun g => condMean (flatS S) (mqaKrows hdh (w.1 g)) with hcm
      have hn0 : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
      have hG0 : (0 : ℝ) < G := by exact_mod_cast hG
      have e : (∑ g : Fin G, ∑ i : Fin n, flatS S (mqaKrows hdh (w.1 g))
            (attnRows dh hdh (G * n) w.2 (finProdFinEquiv (g, i)))) / ((G * n : ℕ) : ℝ)
          - (∑ g : Fin G, cm g) / G = (∑ g : Fin G, (f g - cm g)) / G := by
        rw [Finset.sum_sub_distrib]
        simp only [hf]
        rw [← Finset.sum_div]
        push_cast
        field_simp
      rw [e, abs_div, abs_of_pos hG0, le_div_iff₀ hG0] at hw
      have h1 : |∑ g : Fin G, (f g - cm g)| ≤ ∑ g : Fin G, |f g - cm g| := Finset.abs_sum_le_sum_abs _ _
      have h2 : ∑ g : Fin G, |f g - cm g| < ∑ _g : Fin G, ε :=
        Finset.sum_lt_sum_of_nonempty (Finset.univ_nonempty_iff.2 ⟨⟨0, hG⟩⟩) fun g _ => hcon g
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
      linarith
    refine (measure_mono hsub).trans ((measure_iUnion_fintype_le _ _).trans ?_)
    calc ∑ g : Fin G, mqaGLaw dh hdh G n _ ≤ ∑ _g : Fin G, ENNReal.ofReal (B ^ 2 / (n * ε ^ 2)) :=
          Finset.sum_le_sum fun g _ => group_bound hdh hG hn S hS hB g hε
      _ = (G : ENNReal) * ENNReal.ofReal (B ^ 2 / (n * ε ^ 2)) := by simp

end Main

section NonDet

variable {dh : ℕ} (hdh : 2 ≤ dh) {G n : ℕ}

/-- The limit as a function of the key arrays of the G key groups. -/
def condLam (dh : ℕ) (τ : ℝ) (G : ℕ) (κ : Fin G → (Fin 2 × Fin dh → ℝ)) : ℝ :=
  (∑ g : Fin G, condMean (mqaF dh τ) (κ g)) / G

lemma continuous_condLam (τ : ℝ) : Continuous (condLam dh τ G) := by
  unfold condLam
  exact (continuous_finset_sum _ fun g _ => (continuous_condMean (dh := dh) τ).comp (continuous_apply g)).div_const _

/-- The key arrays of the G groups are iid N(0, 1) arrays. -/
lemma mqaG_keys_law (hn : 0 < G * n) :
    (Measure.pi fun _ : Fin G => stdG (Fin dh × Fin (G * n * dh))).map
      (fun (x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) g => mqaKrows hdh (x g))
      = Measure.pi fun _ : Fin G => stdG (Fin 2 × Fin dh) := by
  haveI : IsProbabilityMeasure (stdG (Fin dh × Fin (G * n * dh))) := by unfold stdG; infer_instance
  rw [Measure.pi_map_pi (fun g => (measurable_mqaKrows hdh).aemeasurable)]
  congr 1
  funext g
  exact mqaKrows_law hdh hn

lemma mqaGLaw_lim_set (hG : 0 < G) (hn : 0 < n) (τ : ℝ) (c ε : ℝ) :
    mqaGLaw dh hdh G n {w | ε ≤ |mqaGLim dh hdh G n (mqaStat dh τ) w - c|}
      = (Measure.pi fun _ : Fin G => stdG (Fin 2 × Fin dh)) {κ | ε ≤ |condLam dh τ G κ - c|} := by
  have hGn : 0 < G * n := Nat.mul_pos hG hn
  haveI : IsProbabilityMeasure (denseLaw (attnWit dh hdh) (G * n)) := denseLaw_prob _ _
  have hS : MeasurableSet {κ : Fin G → (Fin 2 × Fin dh → ℝ) | ε ≤ |condLam dh τ G κ - c|} :=
    measurableSet_le measurable_const (((continuous_condLam (dh := dh) (G := G) τ).sub continuous_const).abs.measurable)
  have hΨ : Measurable (fun (x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) g => mqaKrows hdh (x g)) :=
    measurable_pi_iff.2 fun g => (measurable_mqaKrows hdh).comp (measurable_pi_apply g)
  have hset : {w : (Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) × (DIdx (attnWit dh hdh) (G * n) → ℝ) |
        ε ≤ |mqaGLim dh hdh G n (mqaStat dh τ) w - c|}
      = ((fun (x : Fin G → (Fin dh × Fin (G * n * dh) → ℝ)) g => mqaKrows hdh (x g)) ⁻¹'
          {κ | ε ≤ |condLam dh τ G κ - c|}) ×ˢ Set.univ := by
    ext w
    simp only [Set.mem_setOf_eq, Set.mem_prod, Set.mem_preimage, Set.mem_univ, and_true]
    rw [mqaGLim_eq hdh hGn, flatS_mqaStat]
    rfl
  rw [hset, Measure.prod_prod, measure_univ, mul_one, ← mqaG_keys_law hdh hGn,
    Measure.map_apply hΨ hS]

/-- **No deterministic limit for a fixed number of key heads**: for τ ≠ 0 the head average of multi-query attention with
    G key heads does not converge in probability to any constant (the limit is the non-constant random variable
    `condLam`, the average of G iid copies of the conditional mean). -/
theorem mqaG_no_deterministic_limit (hG : 0 < G) {τ : ℝ} (hτ : τ ≠ 0) :
    ¬ ∃ c : ℝ, ∀ ε > 0, Tendsto (fun n => mqaGLaw dh hdh G n
      {w | ε ≤ |mqaGAvg dh hdh G n (mqaStat dh τ) w - c|}) atTop (𝓝 0) := by
  rintro ⟨c, hc⟩
  set ν := Measure.pi fun _ : Fin G => stdG (Fin 2 × Fin dh)
  have hnull : ∀ ε > 0, ν {κ | 2 * ε ≤ |condLam dh τ G κ - c|} = 0 := by
    intro ε hε
    have h1 := mqaG_cvp hdh hG (mqaStat dh τ) (measurable_mqaStat τ) (mqaStat_bound τ) hε
    have h2 := hc ε hε
    have hbound : ∀ᶠ n in atTop, ν {κ | 2 * ε ≤ |condLam dh τ G κ - c|}
        ≤ mqaGLaw dh hdh G n {w | ε ≤ |mqaGAvg dh hdh G n (mqaStat dh τ) w - mqaGLim dh hdh G n (mqaStat dh τ) w|}
          + mqaGLaw dh hdh G n {w | ε ≤ |mqaGAvg dh hdh G n (mqaStat dh τ) w - c|} := by
      filter_upwards [eventually_gt_atTop 0] with n hn
      rw [← mqaGLaw_lim_set hdh hG hn τ c (2 * ε)]
      refine le_trans (measure_mono ?_) (measure_union_le _ _)
      intro w hw
      simp only [Set.mem_setOf_eq, Set.mem_union] at hw ⊢
      by_contra hcon
      push_neg at hcon
      have h3 := abs_sub_le (mqaGLim dh hdh G n (mqaStat dh τ) w) (mqaGAvg dh hdh G n (mqaStat dh τ) w) c
      have h4 := abs_sub_comm (mqaGLim dh hdh G n (mqaStat dh τ) w) (mqaGAvg dh hdh G n (mqaStat dh τ) w)
      linarith [hcon.1, hcon.2]
    have hlim := le_of_tendsto_of_tendsto tendsto_const_nhds (h1.add h2) hbound
    simpa using hlim
  have hae : ∀ᵐ κ ∂ν, condLam dh τ G κ = c := by
    have hunion : {κ : Fin G → (Fin 2 × Fin dh → ℝ) | ¬ condLam dh τ G κ = c}
        ⊆ ⋃ k : ℕ, {κ | 2 * (1 / (2 * ((k : ℝ) + 1))) ≤ |condLam dh τ G κ - c|} := by
      intro κ hκ
      simp only [Set.mem_setOf_eq, Set.mem_iUnion] at hκ ⊢
      have hpos : 0 < |condLam dh τ G κ - c| := abs_pos.2 (sub_ne_zero.2 hκ)
      obtain ⟨k, hk⟩ := exists_nat_one_div_lt hpos
      exact ⟨k, by
        have : 2 * (1 / (2 * ((k : ℝ) + 1))) = 1 / ((k : ℝ) + 1) := by field_simp
        rw [this]
        exact hk.le⟩
    rw [ae_iff]
    refine measure_mono_null hunion (measure_iUnion_null fun k => hnull _ ?_)
    positivity
  haveI : (stdG (Fin 2 × Fin dh)).IsOpenPosMeasure := openPos_stdG _
  haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
  have hνpos : ν.IsOpenPosMeasure := by
    haveI : ∀ _i : Fin G, (stdG (Fin 2 × Fin dh)).IsOpenPosMeasure := fun _ => openPos_stdG _
    exact MeasureTheory.Measure.pi.isOpenPosMeasure (μ := fun _ : Fin G => stdG (Fin 2 × Fin dh))
  have h := (Continuous.ae_eq_iff_eq ν (continuous_condLam (dh := dh) (G := G) τ) (continuous_const (y := c))).1 hae
  have h0 := congrFun h 0
  have h1 := congrFun h (fun _ => mqaK0 dh hdh)
  have hz : condLam dh τ G 0 = 0 := by
    unfold condLam
    simp [condMean_zero]
  have hp : 0 < condLam dh τ G (fun _ => mqaK0 dh hdh) := by
    unfold condLam
    have := condMean_pos hdh hτ
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hG0 : (0 : ℝ) < G := by exact_mod_cast hG
    positivity
  rw [hz] at h0
  rw [h1, ← h0] at hp
  exact lt_irrefl _ hp

end NonDet

end TensorEngine.Blocks
