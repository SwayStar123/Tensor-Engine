import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.AdamPositions.Model
import TensorEngine.Proofs.AttnBall.Query.Keys
import TensorEngine.Proofs.SoftmaxMeasurable

/-! The query's E[1 / (ms(q) + eps)] bound, the probability cotangent, and the assembly over the executed chain. -/

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-! ### The query: E[1 / (ms(q) + eps)] >= 1 / (v + eps) -/

theorem ofReal_integral_le_lintegral {α : Type*} [MeasurableSpace α] {μ : Measure α} {f : α → ℝ}
    (hf : Integrable f μ) : ENNReal.ofReal (∫ x, f x ∂μ) ≤ ∫⁻ x, ENNReal.ofReal (f x) ∂μ := by
  rw [integral_eq_lintegral_pos_part_sub_lintegral_neg_part hf]
  exact (ENNReal.ofReal_le_ofReal (sub_le_self _ ENNReal.toReal_nonneg)).trans ENNReal.ofReal_toReal_le

theorem integral_meanSquare_gaussian {d : ℕ} (hd : 0 < d) (v : NNReal) :
    Integrable (fun q : Fin d → ℝ => meanSquare d q) (Measure.pi fun _ : Fin d => gaussianReal 0 v) ∧
      ∫ q, meanSquare d q ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) = v := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  have hsq : Integrable (fun x : ℝ => x ^ 2) (gaussianReal 0 v) := by
    simpa using (memLp_id_gaussianReal (μ := 0) (v := v) 2).integrable_sq
  have hcoord : ∀ c : Fin d, Integrable (fun q : Fin d → ℝ => q c ^ 2) μ := fun c =>
    (measurePreserving_eval (fun _ : Fin d => gaussianReal 0 v) c).integrable_comp_of_integrable hsq
  have hval : ∀ c : Fin d, ∫ q, q c ^ 2 ∂μ = v := by
    intro c
    have h := integral_map (μ := μ) (measurable_pi_apply c).aemeasurable
      (f := fun x : ℝ => x ^ 2) (by fun_prop)
    rw [(measurePreserving_eval _ c).map_eq] at h
    rw [← h]
    have hv := variance_eq_integral (μ := gaussianReal 0 v) (X := fun x : ℝ => x) measurable_id.aemeasurable
    rw [variance_fun_id_gaussianReal, integral_id_gaussianReal] at hv
    simpa using hv.symm
  have hms : (fun q : Fin d → ℝ => meanSquare d q) = fun q : Fin d → ℝ => (∑ c, q c ^ 2) / d := by
    funext q
    rw [meanSquare_eq]
  rw [hms]
  refine ⟨(integrable_finsetSum _ fun c _ => hcoord c).div_const _, ?_⟩
  rw [integral_div, integral_finsetSum _ fun c _ => hcoord c]
  simp_rw [hval]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (d : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  field_simp

/-- An iid centred Gaussian row with v > 0 is almost surely nonzero. -/
theorem ae_ne_zero_gaussian {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) :
    ∀ᵐ z ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v), z ≠ 0 := by
  have hnull : (Measure.pi fun _ : Fin d => gaussianReal 0 v) {z | z = 0} = 0 := by
    rw [show {z : Fin d → ℝ | z = 0} = ({0} : Set (Fin d → ℝ)) by ext z; simp]
    rw [Measure.pi_singleton]
    have hn : (gaussianReal 0 v) {0} = 0 :=
      @measure_singleton _ _ _ (nullSingletonClass_gaussianReal (ne_of_gt hv)) 0
    simp [hn, hd.ne']
  rw [ae_iff]
  simpa only [not_ne_iff] using hnull

theorem sum_sq_pos {d : ℕ} {q : Fin d → ℝ} (hq : q ≠ 0) : 0 < ∑ i, q i ^ 2 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.mp hq
  exact lt_of_lt_of_le (sq_pos_of_ne_zero hi)
    (Finset.single_le_sum (f := fun i => q i ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ i))

/-- Jensen through a supporting line: if α + β x <= φ x for every x > 0, then for a Gaussian query
    E[φ(ms(q) + eps)] >= α + β (v + eps). -/
theorem lintegral_supporting_line {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps α β : ℝ) (heps : 0 ≤ eps)
    (φ : ℝ → ℝ) (hφ : ∀ x, 0 < x → α + β * x ≤ φ x) :
    ENNReal.ofReal (α + β * (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (φ (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  set μ := Measure.pi fun _ : Fin d => gaussianReal 0 v
  obtain ⟨hint, hmean⟩ := integral_meanSquare_gaussian hd v
  have hI : Integrable (fun q => α + β * (meanSquare d q + eps)) μ :=
    (integrable_const _).add ((hint.add (integrable_const eps)).const_mul β)
  have hval : ∫ q, α + β * (meanSquare d q + eps) ∂μ = α + β * (v + eps) := by
    have h2 : Integrable (fun q => meanSquare d q + eps) μ := hint.add (integrable_const eps)
    rw [integral_add (f := fun _ => α) (g := fun q => β * (meanSquare d q + eps)) (integrable_const _)
      (h2.const_mul β), integral_const_mul, integral_add (f := fun q => meanSquare d q) (g := fun _ => eps)
      hint (integrable_const eps), hmean]
    simp
  calc ENNReal.ofReal (α + β * (v + eps)) = ENNReal.ofReal (∫ q, α + β * (meanSquare d q + eps) ∂μ) := by
        rw [hval]
    _ ≤ ∫⁻ q, ENNReal.ofReal (α + β * (meanSquare d q + eps)) ∂μ := ofReal_integral_le_lintegral hI
    _ ≤ _ := by
        refine lintegral_mono_ae ((ae_ne_zero_gaussian hd v hv).mono fun q hq => ENNReal.ofReal_le_ofReal ?_)
        refine hφ _ ?_
        rw [meanSquare_eq]
        have := sum_sq_pos hq
        have : (0 : ℝ) < d := by exact_mod_cast hd
        positivity

/-- E[C / (ms(q) + eps)] >= C / (v + eps): the tangent line of 1/x at a = v + eps. -/
theorem inv_meanSquare_lower {d : ℕ} (hd : 0 < d) (v : NNReal) (hv : 0 < v) (eps C : ℝ) (heps : 0 ≤ eps)
    (hC : 0 ≤ C) :
    ENNReal.ofReal (C / (v + eps)) ≤
      ∫⁻ q, ENNReal.ofReal (C / (meanSquare d q + eps)) ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := by
  have ha : (0 : ℝ) < v + eps := by positivity
  have h := lintegral_supporting_line hd v hv eps (2 * C / (v + eps)) (-(C / (v + eps) ^ 2)) heps
    (fun x => C / x) fun x hx => by
      have key : 0 ≤ C * (x - (v + eps)) ^ 2 / (x * (v + eps) ^ 2) := by positivity
      have expand : C * (x - (v + eps)) ^ 2 / (x * (v + eps) ^ 2)
          = C / x - (2 * C / (v + eps) + -(C / (v + eps) ^ 2) * x) := by
        field_simp
        ring
      linarith
  refine le_trans (le_of_eq ?_) h
  congr 1
  field_simp
  ring

/-! ### The probability cotangent: an independent centred Gaussian -/

/-- For a fixed matrix M and standard Gaussian g: E[c Σ_c (Σ_l M_cl g_l)^2] = c Σ_cl M_cl^2 (as lintegrals). -/
theorem lintegral_sq_lin {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {d T : ℕ}
    {g : Fin T → Ω → ℝ} (hg : AdamPositions.StdNoise g) (M : Fin d → Fin T → ℝ) (c0 : ℝ) (hc0 : 0 ≤ c0) :
    ∫⁻ ω, ENNReal.ofReal (c0 * ∑ c, (∑ l, M c l * g l ω) ^ 2)
      = ENNReal.ofReal (c0 * ∑ c, ∑ l, M c l ^ 2) := by
  have hint : ∀ c, Integrable (fun ω => AdamPositions.lin (M c) g ω ^ 2) :=
    fun c => (hg.memLp_lin (M c)).integrable_sq
  change ∫⁻ ω, ENNReal.ofReal (c0 * ∑ c, AdamPositions.lin (M c) g ω ^ 2) = _
  rw [← ofReal_integral_eq_lintegral_ofReal
    ((integrable_finsetSum _ fun c _ => hint c).const_mul c0)
    (ae_of_all _ fun ω => mul_nonneg hc0 (Finset.sum_nonneg fun _ _ => sq_nonneg _))]
  congr 1
  rw [integral_const_mul, integral_finsetSum _ fun c _ => hint c]
  congr 1
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [hg.integral_sq_lin]
  simp_rw [sq]

end TensorEngine.AttnQuery

open MeasureTheory ProbabilityTheory

namespace TensorEngine.AttnQuery

open Ops

/-! ### Assembly over the executed chain -/

theorem perp_mul {d : ℕ} (x v : Fin d → ℝ) (γ : ℝ) (c : Fin d) :
    perp x (fun i => v i * γ) c = perp x v c * γ := by
  simp only [perp]
  rw [show (∑ i, v i * γ * x i) = (∑ i, v i * x i) * γ by
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun i _ => by ring]
  ring

/-- The executed qk-normed scores of one query against T keys. -/
noncomputable def scores {d T : ℕ} (eps f γq γk : ℝ) (q : Fin d → ℝ) (k : Fin T → Fin d → ℝ) : Fin T → ℝ :=
  Ops.contract f (fun _ : Fin 1 => Ops.rmsnormGain eps (fun _ => γq) q)
    (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0

/-- `queryMatrix` of the last query row against K + 1 keys, as a function of the raw query and keys. -/
noncomputable def lastRowMatrix {d K : ℕ} (eps f sigma γq γk : ℝ) (q : Fin d → ℝ) (k : Fin (K + 1) → Fin d → ℝ) :
    Fin d → Fin (K + 1) → ℝ :=
  queryMatrix sigma f (Fin.last K) (scores eps f γq γk q k) (fun j => keyPerp eps γk q (k j))

theorem measurable_lastRowMatrix {α : Type*} [MeasurableSpace α] {d K : ℕ} (eps f sigma γq γk : ℝ)
    {q : α → Fin d → ℝ} {k : α → Fin (K + 1) → Fin d → ℝ} (hq : ∀ i, Measurable fun a => q a i)
    (hk : ∀ j i, Measurable fun a => k a j i) (c : Fin d) (l : Fin (K + 1)) :
    Measurable fun a => lastRowMatrix eps f sigma γq γk (q a) (k a) c l := by
  have hqn : ∀ i, Measurable fun a => Ops.rmsnormGain eps (fun _ => γq) (q a) i := fun i =>
    (measurable_rmsnormGain_apply eps γq i).comp (measurable_pi_iff.2 hq)
  have hkn : ∀ j i, Measurable fun a => Ops.rmsnormGain eps (fun _ => γk) (k a j) i := fun j i =>
    (measurable_rmsnormGain_apply eps γk i).comp (measurable_pi_iff.2 (hk j))
  have hz : ∀ j, Measurable fun a => scores eps f γq γk (q a) (k a) j := fun j => by
    simp only [scores, contract_apply]
    exact (Finset.measurable_sum _ fun i _ => (hqn i).mul (hkn j i)).mul_const f
  have hw : ∀ j, Measurable fun a => keyPerp eps γk (q a) (k a j) c := fun j =>
    measurable_perp (x := q) (v := fun a => Ops.rmsnormGain eps (fun _ => γk) (k a j)) hq (hkn j) c
  simp only [lastRowMatrix, queryMatrix]
  exact ((measurable_causalSoftmaxBackRow (Fin.last K) hz hw l).const_mul f).const_mul sigma

/-- Pointwise: the executed delta keeps the q-tangent part, linear in the cotangent's noise a with matrix
    `lastRowMatrix`: γq^2/(ms(q)+eps) Σ_c (Σ_l M_cl a_l)^2 <= |delta|^2. -/
theorem tangent_energy_le {d K : ℕ} (eps f sigma γq γk : ℝ) (heps : 0 ≤ eps) (q : Fin d → ℝ)
    (k : Fin (K + 1) → Fin d → ℝ) (a : Fin (K + 1) → ℝ) :
    γq ^ 2 / (meanSquare d q + eps) * ∑ c, (∑ l, lastRowMatrix eps f sigma γq γk q k c l * a l) ^ 2
      ≤ ∑ c, Ops.rmsnormGainVjp eps (fun _ => γq)
          (Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
              (scores eps f γq γk q k) (fun j => sigma * a j))
            (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0) q c ^ 2 := by
  have h := rmsnormVjp_perp_sq eps heps (fun i =>
    Ops.contractBackA f (fun _ : Fin 1 => Ops.causalSoftmaxBackRow (Fin.last K)
        (scores eps f γq γk q k) (fun j => sigma * a j))
      (fun j => Ops.rmsnormGain eps (fun _ => γk) (k j)) 0 i * γq) q
  simp only [perp_mul, perp_contractBack] at h
  refine le_trans (le_of_eq ?_) h
  simp only [lastRowMatrix, keyPerp, mul_pow, ← Finset.sum_mul]
  ring

theorem measurable_lastRowMatrix_triple {Ω : Type*} [MeasurableSpace Ω] {d K : ℕ} (eps f sigma γq γk : ℝ)
    (c : Fin d) (l : Fin (K + 1)) :
    Measurable fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) =>
      lastRowMatrix eps f sigma γq γk w.1 w.2.1 c l :=
  measurable_lastRowMatrix eps f sigma γq γk
    (q := fun w : (Fin d → ℝ) × ((Fin (K + 1) → Fin d → ℝ) × Ω) => w.1) (k := fun w => w.2.1)
    (fun i => (measurable_pi_apply i).comp measurable_fst) (fun j i => by fun_prop) c l

theorem measurable_meanSquare_fst {α : Type*} [MeasurableSpace α] {d : ℕ} :
    Measurable fun w : (Fin d → ℝ) × α => meanSquare d w.1 := by
  simp only [meanSquare_eq]
  exact (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp measurable_fst).pow_const 2).div_const _

/-- Tonelli over μ × (ν × ρ), iterated. -/
theorem lintegral_prod_prod {α β γ : Type*} [MeasurableSpace α] [MeasurableSpace β] [MeasurableSpace γ]
    (μ : Measure α) (ν : Measure β) (ρ : Measure γ) [SFinite ν] [SFinite ρ] (F : α × (β × γ) → ENNReal)
    (hF : Measurable F) :
    ∫⁻ q, ∫⁻ k, ∫⁻ ω, F (q, (k, ω)) ∂ρ ∂ν ∂μ = ∫⁻ w, F w ∂(μ.prod (ν.prod ρ)) := by
  rw [lintegral_prod _ hF.aemeasurable]
  refine lintegral_congr fun q => ?_
  exact (lintegral_prod (fun y => F (q, y)) (hF.comp measurable_prodMk_left).aemeasurable).symm

/-- E_k[C S] >= C K (d - 1) mk for the projected spread S over K + 1 iid keys. -/
theorem lintegral_spread_lower (vk : NNReal) {K d : ℕ} (hd : 0 < d) (eps γk : ℝ) (heps : 0 ≤ eps)
    (q : Fin d → ℝ) (C : ℝ) (hC : 0 ≤ C) :
    ENNReal.ofReal (C * (K * (d - 1) * ((∑ c, ∫ x, Ops.rmsnormGain eps (fun _ => γk) x c ^ 2
        ∂(Measure.pi fun _ : Fin d => gaussianReal 0 vk)) / d)))
      ≤ ∫⁻ k, ENNReal.ofReal (C *
          ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
        ∂(keyLaw d (K + 1) vk) := by
  obtain ⟨hA, hB⟩ := integrable_spread vk (K := K + 1) eps γk heps q
  have hS : Integrable (fun k : Fin (K + 1) → Fin d → ℝ =>
      ∑ c, ∑ j, (keyPerp eps γk q (k j) c - (∑ i, keyPerp eps γk q (k i) c) / ((K + 1 : ℕ) : ℝ)) ^ 2)
      (keyLaw d (K + 1) vk) := by
    simp_rw [spread_decomp _ (Nat.succ_pos K)]
    exact hA.sub (hB.div_const _)
  refine le_trans (ENNReal.ofReal_le_ofReal ?_) (ofReal_integral_le_lintegral (hS.const_mul C))
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (keys_spread_ge vk hd eps γk heps q) hC

end TensorEngine.AttnQuery
