/- Multi-query attention at initialisation: the keys (and values) are FIXED-dimensional random vectors shared by
   all m query heads, so a head statistic converges to a RANDOM limit G(K) (conditional on the keys), not to a
   deterministic one: the block master theorem's deterministic limit does not apply, and `cond_lln` gives the
   conditional limit. Witness: two positions with the deterministic orthogonal inputs of `AttnWitness`, a dense
   query matrix, a key readout W_K (dh x m dh) shared by every head. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Blocks.AttnWitness
import TensorEngine.Proofs.Blocks.CondLLN

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs
open Limits (PseudoLipschitz)

variable (dh m : ℕ)

/-- The input of position p < 2: √dh in channel p of every block (flat, `Fin (m dh)`). -/
def mqaX (p : Fin 2) : Fin (m * dh) → ℝ :=
  fun i => if ((finProdFinEquiv.symm i).2 : ℕ) = p then Real.sqrt dh else 0

/-- The shared key readout: `Ops.linear (1/√(m dh)) W_K x_p`, a vector of dh channels. -/
def mqaK (Wk : Fin dh × Fin (m * dh) → ℝ) (p : Fin 2) : Fin dh → ℝ :=
  Ops.linear (1 / Real.sqrt ((m * dh : ℕ) : ℝ)) (fun (i : Fin dh) (j : Fin (m * dh)) => Wk (i, j)) (mqaX dh m p)

variable {dh m}

/-- The weights of the key readout that K_p[c] is a normalised sum of (m of them). -/
def mqaT (hdh : 2 ≤ dh) (i : Fin 2 × Fin dh) : Finset (Fin dh × Fin (m * dh)) :=
  Finset.univ.image fun j' : Fin m => (i.2, finProdFinEquiv (j', (⟨i.1, by omega⟩ : Fin dh)))

lemma mqaT_card (hdh : 2 ≤ dh) (i : Fin 2 × Fin dh) : (mqaT (m := m) hdh i).card = m := by
  unfold mqaT
  rw [Finset.card_image_of_injective _ (fun a b h => by
    have h2 := (Prod.mk.inj h).2
    have := finProdFinEquiv.injective h2
    exact (Prod.mk.inj this).1)]
  simp

lemma mqaT_disjoint (hdh : 2 ≤ dh) (i i' : Fin 2 × Fin dh) (h : i ≠ i') :
    Disjoint (mqaT (m := m) hdh i) (mqaT (m := m) hdh i') := by
  rw [Finset.disjoint_left]
  intro a ha ha'
  unfold mqaT at ha ha'
  obtain ⟨j1, _, rfl⟩ := Finset.mem_image.1 ha
  obtain ⟨j2, _, h2⟩ := Finset.mem_image.1 ha'
  obtain ⟨hc, he⟩ := Prod.mk.inj h2
  have := finProdFinEquiv.injective he
  obtain ⟨_, hp⟩ := Prod.mk.inj this
  apply h
  refine Prod.ext ?_ hc.symm
  have : (i'.1 : ℕ) = i.1 := Fin.mk.inj hp
  exact Fin.ext this.symm

/-- The key array: K_p[c] as a normalised sum of the weights `mqaT`. -/
def mqaKrows (hdh : 2 ≤ dh) (Wk : Fin dh × Fin (m * dh) → ℝ) : Fin 2 × Fin dh → ℝ :=
  fun i => (∑ a ∈ mqaT hdh i, Wk a) / Real.sqrt m

lemma mqaK_eq (hdh : 2 ≤ dh) (hm : 0 < m) (Wk : Fin dh × Fin (m * dh) → ℝ) (p : Fin 2) (c : Fin dh) :
    mqaK dh m Wk p c = mqaKrows hdh Wk (p, c) := by
  unfold mqaK mqaKrows
  rw [Ops.linear_apply]
  rw [← finProdFinEquiv.sum_comp, Fintype.sum_prod_type]
  have hx : ∀ (j' : Fin m) (c' : Fin dh), mqaX dh m p (finProdFinEquiv (j', c'))
      = if (c' : ℕ) = p then Real.sqrt dh else 0 := by
    intro j' c'
    simp [mqaX]
  simp_rw [hx]
  have hs : ∀ j' : Fin m, ∑ c' : Fin dh, Wk (c, finProdFinEquiv (j', c')) * (if (c' : ℕ) = p then Real.sqrt dh else 0)
      = Wk (c, finProdFinEquiv (j', (⟨p, by omega⟩ : Fin dh))) * Real.sqrt dh := by
    intro j'
    rw [Finset.sum_eq_single (⟨p, by omega⟩ : Fin dh)]
    · simp
    · intro c' _ hc'
      have : (c' : ℕ) ≠ p := fun h => hc' (Fin.ext h)
      simp [this]
    · intro h
      exact absurd (Finset.mem_univ _) h
  simp_rw [hs]
  unfold mqaT
  rw [Finset.sum_image (fun a _ b _ h => by
    have h2 := (Prod.mk.inj h).2
    have := finProdFinEquiv.injective h2
    exact (Prod.mk.inj this).1)]
  simp only
  rw [← Finset.sum_mul]
  have hdh' : (0 : ℝ) < dh := by exact_mod_cast (by omega : 0 < dh)
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  push_cast
  rw [Real.sqrt_mul hm'.le]
  have h1 : 0 < Real.sqrt dh := Real.sqrt_pos.2 hdh'
  have h2 : 0 < Real.sqrt m := Real.sqrt_pos.2 hm'
  field_simp

/-- The key array of the readout is an iid N(0, 1) array: 2 positions x dh channels. -/
theorem mqaKrows_law (hdh : 2 ≤ dh) (hm : 0 < m) :
    (stdG (Fin dh × Fin (m * dh))).map (mqaKrows hdh) = stdG (Fin 2 × Fin dh) :=
  map_sel_sum (A := Fin dh × Fin (m * dh)) (ι := Fin 2 × Fin dh) m hm (mqaT hdh) (mqaT_card hdh) (mqaT_disjoint hdh)

lemma measurable_mqaKrows (hdh : 2 ≤ dh) : Measurable (mqaKrows (m := m) hdh) :=
  measurable_pi_iff.2 fun i => (Finset.measurable_sum _ fun a _ => measurable_pi_apply a).div_const _

/-- The executed head weight: second position, first key, with the executed ops. -/
def mqaW (τ : ℝ) (r : Fin 6 → Fin dh → ℝ) (K : Fin 2 → Fin dh → ℝ) : ℝ :=
  Ops.causalSoftmax (Ops.contract τ ![r 0, r 1] ![K 0, K 1]) 1 0

lemma mqaW_eq (τ : ℝ) (r : Fin 6 → Fin dh → ℝ) (K : Fin 2 → Fin dh → ℝ) :
    mqaW τ r K = Ops.causalSoftmaxRow (1 : Fin 2) (fun k => (∑ c, r 1 c * K k c) * τ) 0 := by
  unfold mqaW
  have h : Ops.contract τ ![r 0, r 1] ![K 0, K 1] 1 = fun k => (∑ c, r 1 c * K k c) * τ := by
    funext k
    rw [Ops.contract_apply]
    fin_cases k <;> rfl
  simp only [Ops.causalSoftmax]
  rw [h]

/-- The statistic as a function of the key array κ and one head's row ξ (6 vectors of dh channels, flat). -/
def mqaF (dh : ℕ) (τ : ℝ) (κ : Fin 2 × Fin dh → ℝ) (ξ : Fin (6 * dh) → ℝ) : ℝ :=
  (Ops.causalSoftmaxRow (1 : Fin 2) (fun k => (∑ c, ξ (finProdFinEquiv ((1 : Fin 6), c)) * κ (k, c)) * τ) 0 - 1 / 2) ^ 2

lemma mqaW_sq (τ : ℝ) (κ : Fin 2 × Fin dh → ℝ) (ξ : Fin (6 * dh) → ℝ) :
    (mqaW τ (fun t c => ξ (finProdFinEquiv (t, c))) (fun p c => κ (p, c)) - 1 / 2) ^ 2 = mqaF dh τ κ ξ := by
  rw [mqaW_eq]
  rfl

lemma softmax2 (s : Fin 2 → ℝ) :
    Ops.causalSoftmaxRow (1 : Fin 2) s 0 = Real.exp (s 0) / (Real.exp (s 0) + Real.exp (s 1)) := by
  rw [Ops.causalSoftmaxRow_eq]
  have h1 : ((0 : Fin 2) ≤ 1) := by decide
  simp only [h1, if_true, Fin.sum_univ_two]
  simp

lemma softmax2_mem (s : Fin 2 → ℝ) : 0 ≤ Ops.causalSoftmaxRow (1 : Fin 2) s 0 ∧ Ops.causalSoftmaxRow (1 : Fin 2) s 0 ≤ 1 := by
  rw [softmax2]
  have h0 := Real.exp_pos (s 0)
  have h1 := Real.exp_pos (s 1)
  exact ⟨by positivity, (div_le_one (by positivity)).2 (by linarith)⟩

lemma mqaF_bound (τ : ℝ) (κ : Fin 2 × Fin dh → ℝ) (ξ : Fin (6 * dh) → ℝ) : |mqaF dh τ κ ξ| ≤ 1 := by
  unfold mqaF
  obtain ⟨h0, h1⟩ := softmax2_mem (fun k => (∑ c, ξ (finProdFinEquiv ((1 : Fin 6), c)) * κ (k, c)) * τ)
  rw [abs_of_nonneg (sq_nonneg _)]
  nlinarith

lemma continuous_softmax2 : Continuous fun s : Fin 2 → ℝ => Ops.causalSoftmaxRow (1 : Fin 2) s 0 := by
  refine (LipschitzWith.of_dist_le_mul (K := 2) fun u u' => ?_).continuous
  rw [Real.dist_eq, dist_eq_norm]
  exact AttnNet.softmaxRow_lip 1 0 u' u

lemma continuous_mqaF (τ : ℝ) : Continuous (fun x : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) => mqaF dh τ x.1 x.2) := by
  unfold mqaF
  refine Continuous.pow (Continuous.sub (continuous_softmax2.comp ?_) continuous_const) 2
  refine continuous_pi fun k => ?_
  refine Continuous.mul (continuous_finset_sum _ fun c _ => Continuous.mul ?_ ?_) continuous_const
  · exact (continuous_apply _).comp continuous_snd
  · exact (continuous_apply _).comp continuous_fst

/-- The weights of the multi-query layer: the key readout and the dense matrices of the heads' block program. -/
abbrev mqaLaw (dh : ℕ) (hdh : 2 ≤ dh) (m : ℕ) : Measure ((Fin dh × Fin (m * dh) → ℝ) × (DIdx (attnWit dh hdh) m → ℝ)) :=
  (stdG (Fin dh × Fin (m * dh))).prod (denseLaw (attnWit dh hdh) m)

/-- A statistic of the shared key array (position, channel) and one head's block rows (vector, channel). -/
abbrev MqaStat (dh : ℕ) := (Fin 2 → Fin dh → ℝ) → (Fin 6 → Fin dh → ℝ) → ℝ

/-- The statistic on the flat arrays (key array indexed by (position, channel), head row by the flat coordinate). -/
def flatS {dh : ℕ} (S : MqaStat dh) (κ : Fin 2 × Fin dh → ℝ) (ξ : Fin (6 * dh) → ℝ) : ℝ :=
  S (fun p c => κ (p, c)) (fun t c => ξ (finProdFinEquiv (t, c)))

/-- The executed head average of a statistic: the average over the m heads of the statistic of head j's block rows
    (the executed block program) and the SHARED key array of the readout. -/
def mqaAvgG (dh : ℕ) (hdh : 2 ≤ dh) (S : MqaStat dh) (m : ℕ)
    (w : (Fin dh × Fin (m * dh) → ℝ) × (DIdx (attnWit dh hdh) m → ℝ)) : ℝ :=
  (∑ j, S (mqaK dh m w.1) (bvars (attnWit dh hdh) m w.2 6 j)) / m

/-- The conditional limit: the Gaussian expectation over one head's row, at the executed keys. -/
def mqaLimG (dh : ℕ) (S : MqaStat dh) (m : ℕ) (Wk : Fin dh × Fin (m * dh) → ℝ) : ℝ :=
  ∫ ξ, S (mqaK dh m Wk) (fun t c => ξ (finProdFinEquiv (t, c))) ∂(stdPi (6 * dh))

lemma mqaLaw_map (hdh : 2 ≤ dh) (hm : 0 < m) :
    (mqaLaw dh hdh m).map (fun w => (mqaKrows hdh w.1, attnRows dh hdh m w.2))
      = (stdG (Fin 2 × Fin dh)).prod (Limits.weightLaw m (6 * dh)) := by
  haveI : IsProbabilityMeasure (denseLaw (attnWit dh hdh) m) := denseLaw_prob _ m
  have h := Measure.map_prod_map (stdG (Fin dh × Fin (m * dh))) (denseLaw (attnWit dh hdh) m)
    (measurable_mqaKrows hdh) (measurable_attnRows dh hdh m)
  rw [mqaKrows_law hdh hm, attnRows_law dh hdh m hm] at h
  exact h.symm

lemma mqaAvgG_eq (hdh : 2 ≤ dh) (S : MqaStat dh) (hm : 0 < m)
    (w : (Fin dh × Fin (m * dh) → ℝ) × (DIdx (attnWit dh hdh) m → ℝ)) :
    mqaAvgG dh hdh S m w = (∑ j, flatS S (mqaKrows hdh w.1) (attnRows dh hdh m w.2 j)) / m := by
  unfold mqaAvgG flatS
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  have h1 : bvars (attnWit dh hdh) m w.2 6 j = fun t c => attnRows dh hdh m w.2 j (finProdFinEquiv (t, c)) := by
    funext t c
    exact attnWit_bvars dh hdh m hm w.2 j t c
  have h2 : mqaK dh m w.1 = fun p c => mqaKrows hdh w.1 (p, c) := by
    funext p c
    exact mqaK_eq hdh hm w.1 p c
  rw [h1, h2]

lemma mqaLimG_eq (hdh : 2 ≤ dh) (S : MqaStat dh) (hm : 0 < m) (Wk : Fin dh × Fin (m * dh) → ℝ) :
    mqaLimG dh S m Wk = condMean (flatS S) (mqaKrows hdh Wk) := by
  unfold mqaLimG condMean flatS
  have h2 : mqaK dh m Wk = fun p c => mqaKrows hdh Wk (p, c) := by
    funext p c
    exact mqaK_eq hdh hm Wk p c
  rw [h2]

/-- **Conditional limit of the multi-query head average, for every bounded measurable statistic.** The average over
    the m query heads of any bounded measurable statistic of (the executed block rows of head j, the shared key
    array of the readout) converges in probability to the Gaussian expectation over ONE head's row AT THE EXECUTED
    KEYS, with Chebyshev's rate B² / (m ε²) uniformly. -/
theorem mqa_cvp_bounded (hdh : 2 ≤ dh) (S : MqaStat dh)
    (hS : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => S x.1 x.2)) {B : ℝ}
    (hB : ∀ K r, |S K r| ≤ B) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m => mqaLaw dh hdh m {w | ε ≤ |mqaAvgG dh hdh S m w - mqaLimG dh S m w.1|}) atTop (𝓝 0) := by
  have hF : Measurable (Function.uncurry (flatS S)) := by
    have hK : Measurable (fun x : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) => fun (p : Fin 2) (c : Fin dh) => x.1 (p, c)) :=
      measurable_pi_iff.2 fun p => measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp measurable_fst
    have hr : Measurable (fun x : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) =>
        fun (t : Fin 6) (c : Fin dh) => x.2 (finProdFinEquiv (t, c))) :=
      measurable_pi_iff.2 fun t => measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp measurable_snd
    exact hS.comp (hK.prodMk hr)
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
    (g := fun _ => (0 : ENNReal)) (h := fun m : ℕ => ENNReal.ofReal (B ^ 2 / (m * ε ^ 2))) ?_
    (Eventually.of_forall fun n => zero_le) ?_
  · rw [← ENNReal.ofReal_zero]
    refine ENNReal.tendsto_ofReal ?_
    have : Tendsto (fun n : ℕ => B ^ 2 / ε ^ 2 / (n : ℝ)) atTop (𝓝 0) :=
      tendsto_const_div_atTop_nhds_zero_nat _
    refine this.congr fun n => ?_
    rw [div_div, mul_comm (ε ^ 2)]
  · filter_upwards [eventually_gt_atTop 0] with m hm
    haveI : IsProbabilityMeasure (stdG (Fin 2 × Fin dh)) := by unfold stdG; infer_instance
    have hΦ : Measurable (fun w : (Fin dh × Fin (m * dh) → ℝ) × (DIdx (attnWit dh hdh) m → ℝ) =>
        (mqaKrows hdh w.1, attnRows dh hdh m w.2)) :=
      ((measurable_mqaKrows hdh).comp measurable_fst).prodMk ((measurable_attnRows dh hdh m).comp measurable_snd)
    have := Measure.le_map_apply (μ := mqaLaw dh hdh m) hΦ.aemeasurable
      {x : (Fin 2 × Fin dh → ℝ) × (Fin m → Fin (6 * dh) → ℝ) |
        ε ≤ |(∑ j, flatS S x.1 (x.2 j)) / m - condMean (flatS S) x.1|}
    rw [mqaLaw_map hdh hm] at this
    refine le_trans (le_of_eq ?_) (this.trans (cond_lln (stdG (Fin 2 × Fin dh)) hF (B := B)
      (fun κ ξ => hB _ _) hm hε))
    congr 1
    ext w
    simp only [Set.mem_setOf_eq, Set.mem_preimage]
    rw [mqaAvgG_eq hdh S hm w, mqaLimG_eq hdh S hm w.1]

/-! ### The head-weight statistic -/

/-- The witness statistic: (w − 1/2)², w the executed second-position softmax weight of head j on key 0. -/
def mqaStat (dh : ℕ) (τ : ℝ) : MqaStat dh := fun K r => (mqaW τ r K - 1 / 2) ^ 2

lemma flatS_mqaStat (τ : ℝ) : flatS (mqaStat dh τ) = mqaF dh τ := by
  funext κ ξ
  exact mqaW_sq τ κ ξ

lemma measurable_mqaStat (τ : ℝ) :
    Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => mqaStat dh τ x.1 x.2) := by
  have h : (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => mqaStat dh τ x.1 x.2)
      = fun x => mqaF dh τ (fun i => x.1 i.1 i.2)
          (fun i => x.2 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2) := by
    funext x
    have e1 : (fun (t : Fin 6) (c : Fin dh) =>
        (fun i : Fin (6 * dh) => x.2 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2) (finProdFinEquiv (t, c)))
        = x.2 := by
      funext t c
      simp only [Equiv.symm_apply_apply]
    have e2 : (fun (p : Fin 2) (c : Fin dh) => (fun i : Fin 2 × Fin dh => x.1 i.1 i.2) (p, c)) = x.1 := rfl
    have := mqaW_sq τ (fun i : Fin 2 × Fin dh => x.1 i.1 i.2)
      (fun i : Fin (6 * dh) => x.2 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2)
    rw [e1, e2] at this
    exact this
  rw [h]
  have hK : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) => fun i : Fin 2 × Fin dh => x.1 i.1 i.2) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp ((measurable_pi_apply _).comp measurable_fst)
  have hr : Measurable (fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) =>
      fun i : Fin (6 * dh) => x.2 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2) :=
    measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp ((measurable_pi_apply _).comp measurable_snd)
  have hc : Measurable (fun y : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) => mqaF dh τ y.1 y.2) :=
    (continuous_mqaF τ).measurable
  exact Measurable.comp (g := fun y : (Fin 2 × Fin dh → ℝ) × (Fin (6 * dh) → ℝ) => mqaF dh τ y.1 y.2)
    (f := fun x : (Fin 2 → Fin dh → ℝ) × (Fin 6 → Fin dh → ℝ) =>
      ((fun i : Fin 2 × Fin dh => x.1 i.1 i.2),
       (fun i : Fin (6 * dh) => x.2 (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2))) hc (hK.prodMk hr)

lemma mqaStat_bound (τ : ℝ) (K : Fin 2 → Fin dh → ℝ) (r : Fin 6 → Fin dh → ℝ) : |mqaStat dh τ K r| ≤ 1 := by
  have := mqaF_bound τ (fun i => K i.1 i.2) (fun i => r (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2)
  rw [← mqaW_sq] at this
  simp only [Equiv.symm_apply_apply] at this
  exact this

/-- **Conditional limit of the multi-query head weights**: the case S = (w − 1/2)² of `mqa_cvp_bounded`. -/
theorem mqa_cvp (hdh : 2 ≤ dh) (τ : ℝ) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m => mqaLaw dh hdh m {w | ε ≤ |mqaAvgG dh hdh (mqaStat dh τ) m w - mqaLimG dh (mqaStat dh τ) m w.1|})
      atTop (𝓝 0) :=
  mqa_cvp_bounded hdh (mqaStat dh τ) (measurable_mqaStat τ) (mqaStat_bound τ) hε

lemma mqaLim_eq (hdh : 2 ≤ dh) (τ : ℝ) (hm : 0 < m) (Wk : Fin dh × Fin (m * dh) → ℝ) :
    mqaLimG dh (mqaStat dh τ) m Wk = condMean (mqaF dh τ) (mqaKrows hdh Wk) := by
  rw [mqaLimG_eq hdh _ hm, flatS_mqaStat]

/-! ### The conditional limit is genuinely random -/

lemma continuous_condMean (τ : ℝ) : Continuous (condMean (mqaF dh τ)) := by
  unfold condMean
  refine continuous_of_dominated (bound := fun _ => (1 : ℝ)) (fun κ => ?_) (fun κ => ?_) (integrable_const _)
    (Eventually.of_forall fun ξ => ?_)
  · exact ((continuous_mqaF τ).comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
  · exact Eventually.of_forall fun ξ => by rw [Real.norm_eq_abs]; exact mqaF_bound τ κ ξ
  · have h := (continuous_mqaF (dh := dh) τ).comp (continuous_id.prodMk (continuous_const (y := ξ)))
    exact h

lemma condMean_zero (τ : ℝ) : condMean (mqaF dh τ) 0 = 0 := by
  unfold condMean
  have : ∀ ξ : Fin (6 * dh) → ℝ, mqaF dh τ 0 ξ = 0 := by
    intro ξ
    unfold mqaF
    rw [softmax2]
    simp only [Pi.zero_apply, mul_zero, Finset.sum_const_zero, zero_mul, Real.exp_zero]
    norm_num
  simp [this]

/-- Keys with K_0 = e_0 and K_1 = 0. -/
def mqaK0 (dh : ℕ) (hdh : 2 ≤ dh) : Fin 2 × Fin dh → ℝ :=
  fun i => if i.1 = 0 ∧ (i.2 : ℕ) = 0 then 1 else 0

lemma continuous_mqaF_right (τ : ℝ) (κ : Fin 2 × Fin dh → ℝ) : Continuous (mqaF dh τ κ) := by
  unfold mqaF
  refine Continuous.pow (Continuous.sub (continuous_softmax2.comp ?_) continuous_const) 2
  refine continuous_pi fun k => ?_
  refine Continuous.mul (continuous_finset_sum _ fun c _ => Continuous.mul ?_ continuous_const) continuous_const
  exact continuous_apply _

/-- The probe row: the flat array of `attnR0` (query 1 and key 2 aligned in channel 0). -/
def mqaX0 (dh : ℕ) (hdh : 2 ≤ dh) : Fin (6 * dh) → ℝ :=
  fun i => attnR0 dh hdh (finProdFinEquiv.symm i).1 (finProdFinEquiv.symm i).2

lemma mqaX0_scores (hdh : 2 ≤ dh) (k : Fin 2) :
    (∑ c, mqaX0 dh hdh (finProdFinEquiv ((1 : Fin 6), c)) * mqaK0 dh hdh (k, c)) = if k = 0 then 1 else 0 := by
  simp only [mqaX0, Equiv.symm_apply_apply]
  rw [Finset.sum_eq_single (⟨0, by omega⟩ : Fin dh)]
  · fin_cases k
    · simp [attnR0, mqaK0]
    · simp [attnR0, mqaK0]
  · intro c _ hc
    have : (c : ℕ) ≠ 0 := fun h => hc (Fin.ext h)
    simp [attnR0, mqaK0, this]
  · intro h
    exact absurd (Finset.mem_univ _) h

lemma mqaF_probe (hdh : 2 ≤ dh) (τ : ℝ) :
    mqaF dh τ (mqaK0 dh hdh) (mqaX0 dh hdh) = (Real.exp τ / (Real.exp τ + 1) - 1 / 2) ^ 2 := by
  unfold mqaF
  rw [softmax2]
  simp only [mqaX0_scores]
  simp

lemma probe_ne (τ : ℝ) (hτ : τ ≠ 0) : (Real.exp τ / (Real.exp τ + 1) - 1 / 2) ^ 2 ≠ 0 := by
  have hpos : 0 < Real.exp τ + 1 := by positivity
  have : Real.exp τ / (Real.exp τ + 1) - 1 / 2 = (Real.exp τ - 1) / (2 * (Real.exp τ + 1)) := by
    field_simp
    ring
  rw [this]
  have h1 : Real.exp τ - 1 ≠ 0 := by
    intro h
    have : Real.exp τ = Real.exp 0 := by rw [Real.exp_zero]; linarith
    exact hτ (Real.exp_injective this)
  positivity

lemma condMean_pos (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) : 0 < condMean (mqaF dh τ) (mqaK0 dh hdh) := by
  unfold condMean
  have := openPos_stdPi (6 * dh)
  have hc : Continuous (mqaF dh τ (mqaK0 dh hdh)) := continuous_mqaF_right τ _
  have hi : Integrable (mqaF dh τ (mqaK0 dh hdh)) (stdPi (6 * dh)) :=
    (MemLp.of_bound (p := 2) hc.aestronglyMeasurable 1 (Eventually.of_forall fun ξ => by
      rw [Real.norm_eq_abs]; exact mqaF_bound τ _ ξ)).integrable (by norm_num)
  have hne : mqaF dh τ (mqaK0 dh hdh) (mqaX0 dh hdh) ≠ 0 := by
    rw [mqaF_probe]
    exact probe_ne τ hτ
  exact integral_pos_of_integrable_nonneg_nonzero (μ := stdPi (6 * dh)) (x := mqaX0 dh hdh) hc hi
    (fun ξ => sq_nonneg _) hne

lemma openPos_stdG (A : Type*) [Fintype A] : (stdG A).IsOpenPosMeasure := by
  haveI : (gaussianReal 0 1).IsOpenPosMeasure :=
    ⟨fun U hU hne h0 => (hU.measure_ne_zero volume hne) (gaussianReal_absolutelyContinuous' 0 one_ne_zero h0)⟩
  unfold stdG
  infer_instance

/-- **The conditional limit is not a.e. constant** for τ ≠ 0: it vanishes at the keys K_0 = K_1 = 0 (all scores 0,
    uniform attention) and is positive at K_0 = e_0, K_1 = 0, and it is continuous. -/
theorem condMean_not_ae_const (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    ¬ ∃ c : ℝ, ∀ᵐ κ ∂(stdG (Fin 2 × Fin dh)), condMean (mqaF dh τ) κ = c := by
  rintro ⟨c, hc⟩
  haveI := openPos_stdG (Fin 2 × Fin dh)
  have h := (Continuous.ae_eq_iff_eq (stdG (Fin 2 × Fin dh)) (continuous_condMean (dh := dh) τ)
    (continuous_const (y := c))).1 hc
  have h0 := congrFun h 0
  have h1 := congrFun h (mqaK0 dh hdh)
  rw [condMean_zero] at h0
  have := condMean_pos hdh hτ
  rw [h1, ← h0] at this
  exact lt_irrefl _ this

/-- The set of weights where the conditional limit is `ε` away from `c` is a cylinder over the key law. -/
lemma mqaLaw_lim_set (hdh : 2 ≤ dh) (hm : 0 < m) (τ : ℝ) (c ε : ℝ) :
    mqaLaw dh hdh m {w | ε ≤ |mqaLimG dh (mqaStat dh τ) m w.1 - c|}
      = (stdG (Fin 2 × Fin dh)) {κ | ε ≤ |condMean (mqaF dh τ) κ - c|} := by
  haveI : IsProbabilityMeasure (denseLaw (attnWit dh hdh) m) := denseLaw_prob _ m
  have hS : MeasurableSet {κ : Fin 2 × Fin dh → ℝ | ε ≤ |condMean (mqaF dh τ) κ - c|} :=
    measurableSet_le measurable_const (((continuous_condMean (dh := dh) τ).sub continuous_const).abs.measurable)
  have hset : {w : (Fin dh × Fin (m * dh) → ℝ) × (DIdx (attnWit dh hdh) m → ℝ) | ε ≤ |mqaLimG dh (mqaStat dh τ) m w.1 - c|}
      = (mqaKrows hdh ⁻¹' {κ | ε ≤ |condMean (mqaF dh τ) κ - c|}) ×ˢ Set.univ := by
    ext w
    simp only [Set.mem_setOf_eq, Set.mem_prod, Set.mem_preimage, Set.mem_univ, and_true]
    rw [mqaLim_eq hdh τ hm]
  rw [hset, Measure.prod_prod, measure_univ, mul_one, ← mqaKrows_law hdh hm,
    Measure.map_apply (measurable_mqaKrows hdh) hS]

/-- **No deterministic limit**: for τ ≠ 0 the head average of the multi-query layer does not converge in
    probability to any constant c (the limit is the non-constant random variable `condMean`). So the deterministic
    limit of `block_master_free` genuinely fails when the keys are fixed-dimensional and shared. -/
theorem mqa_no_deterministic_limit (hdh : 2 ≤ dh) {τ : ℝ} (hτ : τ ≠ 0) :
    ¬ ∃ c : ℝ, ∀ ε > 0, Tendsto (fun m => mqaLaw dh hdh m {w | ε ≤ |mqaAvgG dh hdh (mqaStat dh τ) m w - c|}) atTop (𝓝 0) := by
  rintro ⟨c, hc⟩
  refine condMean_not_ae_const hdh hτ ⟨c, ?_⟩
  have hnull : ∀ ε > 0, (stdG (Fin 2 × Fin dh)) {κ | 2 * ε ≤ |condMean (mqaF dh τ) κ - c|} = 0 := by
    intro ε hε
    have h1 := mqa_cvp (dh := dh) hdh τ hε
    have h2 := hc ε hε
    have hbound : ∀ᶠ m in atTop,
        (stdG (Fin 2 × Fin dh)) {κ | 2 * ε ≤ |condMean (mqaF dh τ) κ - c|}
          ≤ mqaLaw dh hdh m {w | ε ≤ |mqaAvgG dh hdh (mqaStat dh τ) m w - mqaLimG dh (mqaStat dh τ) m w.1|}
            + mqaLaw dh hdh m {w | ε ≤ |mqaAvgG dh hdh (mqaStat dh τ) m w - c|} := by
      filter_upwards [eventually_gt_atTop 0] with m hm
      rw [← mqaLaw_lim_set hdh hm τ c (2 * ε)]
      refine le_trans (measure_mono ?_) (measure_union_le _ _)
      intro w hw
      simp only [Set.mem_setOf_eq, Set.mem_union] at hw ⊢
      by_contra hcon
      push_neg at hcon
      have h3 := abs_sub_le (mqaLimG dh (mqaStat dh τ) m w.1) (mqaAvgG dh hdh (mqaStat dh τ) m w) c
      have h4 := abs_sub_comm (mqaLimG dh (mqaStat dh τ) m w.1) (mqaAvgG dh hdh (mqaStat dh τ) m w)
      linarith [hcon.1, hcon.2]
    have hlim := le_of_tendsto_of_tendsto tendsto_const_nhds (h1.add h2) hbound
    simpa using hlim
  have hunion : {κ : Fin 2 × Fin dh → ℝ | ¬ condMean (mqaF dh τ) κ = c}
      ⊆ ⋃ n : ℕ, {κ | 2 * (1 / (2 * ((n : ℝ) + 1))) ≤ |condMean (mqaF dh τ) κ - c|} := by
    intro κ hκ
    simp only [Set.mem_setOf_eq, Set.mem_iUnion] at hκ ⊢
    have hpos : 0 < |condMean (mqaF dh τ) κ - c| := abs_pos.2 (sub_ne_zero.2 hκ)
    obtain ⟨n, hn⟩ := exists_nat_one_div_lt hpos
    exact ⟨n, by
      have : 2 * (1 / (2 * ((n : ℝ) + 1))) = 1 / ((n : ℝ) + 1) := by field_simp
      rw [this]
      exact hn.le⟩
  rw [ae_iff]
  refine measure_mono_null hunion (measure_iUnion_null fun n => hnull _ ?_)
  positivity

end TensorEngine.Blocks
