import TensorEngine.Proofs.AttnBall.Query.InvMeanSquare
import TensorEngine.Proofs.AttnBall.Query.Keys
import TensorEngine.Proofs.SoftmaxMeasurable

/-! Assembly over the executed chain. -/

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
