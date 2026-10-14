/- The Gaussian attention witness, part 9a: second moments behind the probability of the witness's event, with realistic
   constants. Everything is an EXACT second moment computed with `glin` (the second moment of a Gaussian linear form whose
   coefficients do not depend on it), then Markov's inequality; no operator-norm bound enters, so the constants are the true
   ones up to small factors:
   * `ho_sq`: the residual's cross term ⟨h, o⟩ = Σ_i h_i (res_i - h_i) has E[⟨h, o⟩²] ≤ T d³ / N² (d = d_model): ⟨h, o⟩ is a
     linear form in W_o's array with coefficients N^(-1/2) h_i Z_j; E[h_i² v_{s,j}²] ≤ d/N is `glin` in W_v's array with
     the coefficients N^(-1/2) h_i xh_{s,l}; and Z_j² ≤ Σ_s v_{s,j}² (Jensen, attention weights at most 1);
   * Markov for the scores: P(|S| > 1) ≤ E S² ≤ κ² D d² / N². -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussFwd

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

theorem iV_inj (N : ℝ) (j : Fin (nn N)) : Function.Injective (iV N j) := by
  intro a b h; simpa [iV] using h

theorem iO_inj' (N : ℝ) : Function.Injective (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) := by
  intro a b h
  simp only [iO, Sum.inr.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
  exact Prod.ext h.1 h.2

/-- Markov's inequality for a nonnegative integrable function. -/
theorem markov_real {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ} (hf0 : ∀ ω, 0 ≤ f ω)
    (hI : Integrable f μ) {c : ℝ} (hc : 0 < c) : μ.real {ω | c ≤ f ω} ≤ (∫ ω, f ω ∂μ) / c := by
  have h := mul_meas_ge_le_integral_of_nonneg (ae_of_all _ hf0) hI c
  rw [le_div_iff₀ hc, mul_comm]
  exact h

theorem res_rep (N : ℝ) (ω : Om N) (i : Fin (nn N)) :
    (net N ω).res i = (net N ω).h (qpos N) i + ∑ j, ((Real.sqrt N)⁻¹ * (net N ω).Z j) * ω (iO N i j) := by
  simp only [Inst.res, Inst.o, linear_apply, net_Wo, net_ko, net_qr, mul_one, Zo, iO]
  congr 1
  rw [Finset.sum_congr rfl fun j _ => ?_]
  ring

theorem v_rep (N : ℝ) (ω : Om N) (s : Fin (T N)) (j : Fin (nn N)) :
    (net N ω).v s j = ∑ l, (Real.sqrt N)⁻¹ * (net N ω).xh s l * ω (iV N j l) := by
  simp only [Inst.v, linear_apply, net_Wv, net_kv, mul_one, Zv, iV]
  exact Finset.sum_congr rfl fun l _ => by ring

/-- A coordinate of the embedding output at the query position is a coordinate of the draw: standard Gaussian. -/
theorem hi_sq (N : ℝ) (i : Fin (nn N)) :
    Integrable (fun ω : Om N => ((net N ω).h (qpos N) i) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, ((net N ω).h (qpos N) i) ^ 2 ∂(gaussPi (Idx N)) = 1 := by
  have e : (fun ω : Om N => ((net N ω).h (qpos N) i) ^ 2)
      = fun ω => (ω (Sum.inl (i, (⟨(qpos N).1, (qpos N).2⟩ : Fin (V N))))) ^ 2 := funext fun ω => by
    rw [h_eq]; rfl
  rw [e]
  exact ⟨(memLp_coord _).integrable_sq, integral_coord_sq _⟩

section Res

variable (N : ℝ)

/-- **A value coordinate times an embedding coordinate**: E[(h_i v_{s,j})²] ≤ d/N (`glin` in W_v's array, with the
    coefficients N^(-1/2) h_i xh_{s,l}, which depend on the embedding only). -/
theorem hv_sq (hN : 0 < N) (i j : Fin (nn N)) (s : Fin (T N)) :
    Integrable (fun ω : Om N => ((net N ω).h (qpos N) i * (net N ω).v s j) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, ((net N ω).h (qpos N) i * (net N ω).v s j) ^ 2 ∂(gaussPi (Idx N)) ≤ N⁻¹ * nn N := by
  let c : Fin (nn N) → Om N → ℝ := fun l ω => (Real.sqrt N)⁻¹ * (net N ω).h (qpos N) i * (net N ω).xh s l
  have hcm : ∀ l, Measurable (c l) := fun l => by
    simp only [c]; fun_prop
  have hdom : ∀ l ω, c l ω ^ 2 ≤ N⁻¹ * (nn N : ℝ) * ((net N ω).h (qpos N) i) ^ 2 := fun l ω => by
    simp only [c]
    have hx := xh_sq_le N ω s l
    have : ((Real.sqrt N)⁻¹ * (net N ω).h (qpos N) i * (net N ω).xh s l) ^ 2
        = N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * ((net N ω).xh s l) ^ 2 := by
      rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN.le]
    rw [this]
    have h0 : 0 ≤ N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 := by positivity
    calc N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * ((net N ω).xh s l) ^ 2
        ≤ N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * (nn N : ℝ) := mul_le_mul_of_nonneg_left hx h0
      _ = N⁻¹ * (nn N : ℝ) * ((net N ω).h (qpos N) i) ^ 2 := by ring
  have hint : ∀ l, Integrable (fun ω => c l ω ^ 2) (gaussPi (Idx N)) := fun l =>
    Integrable.mono' (((hi_sq N i).1).const_mul (N⁻¹ * (nn N : ℝ))) ((hcm l).pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hdom l ω)
  have hL2 : ∀ l, MemLp (c l) 2 (gaussPi (Idx N)) := fun l => memLp2_of_sq (hcm l) (hint l)
  have hdep : ∀ l (x y : Om N), (∀ t, t ∉ Set.range (iV N j) → x t = y t) → c l x = c l y := by
    intro l x y hxy
    have hE : AgE N x y := fun a b => hxy (Sum.inl (a, b)) (by simp [iV])
    simp only [c, h_dep hE, xh_dep hE]
  obtain ⟨hI, hEq⟩ := glin (iV N j) (iV_inj N j) c hcm hL2 hdep
  have hrep : (fun ω : Om N => ((net N ω).h (qpos N) i * (net N ω).v s j) ^ 2)
      = fun ω => (∑ l, c l ω * ω (iV N j l)) ^ 2 := by
    funext ω
    rw [v_rep N ω s j, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun l _ => by simp only [c]; ring
  rw [hrep]
  refine ⟨hI, hEq ▸ ?_⟩
  rw [← integral_finset_sum _ fun l _ => hint l]
  have hsum : ∀ ω : Om N, ∑ l, c l ω ^ 2 ≤ N⁻¹ * (nn N : ℝ) * ((net N ω).h (qpos N) i) ^ 2 := by
    intro ω
    have e : ∀ l, c l ω ^ 2 = N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * ((net N ω).xh s l) ^ 2 := fun l => by
      simp only [c]; rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN.le]
    simp_rw [e]
    rw [← Finset.mul_sum]
    have h0 : 0 ≤ N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 := by positivity
    calc N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * ∑ l, ((net N ω).xh s l) ^ 2
        ≤ N⁻¹ * ((net N ω).h (qpos N) i) ^ 2 * (nn N : ℝ) := mul_le_mul_of_nonneg_left (xh_sumsq_le N ω s) h0
      _ = N⁻¹ * (nn N : ℝ) * ((net N ω).h (qpos N) i) ^ 2 := by ring
  calc ∫ ω, ∑ l, c l ω ^ 2 ∂(gaussPi (Idx N))
      ≤ ∫ ω, N⁻¹ * (nn N : ℝ) * ((net N ω).h (qpos N) i) ^ 2 ∂(gaussPi (Idx N)) :=
        integral_mono (integrable_finset_sum _ fun l _ => hint l) ((hi_sq N i).1.const_mul _) hsum
    _ = N⁻¹ * (nn N : ℝ) := by rw [integral_const_mul, (hi_sq N i).2, mul_one]

/-- ⟨h, o⟩, the cross term of the residual sum res = h + o (h the embedding output at the query position). -/
noncomputable def ho (ω : Om N) : ℝ :=
  ∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i)

theorem Z_sq_le_sum_v (ω : Om N) (j : Fin (nn N)) : ((net N ω).Z j) ^ 2 ≤ ∑ s, ((net N ω).v s j) ^ 2 := by
  have h := attend_jensen (fun s => (net N ω).P (headOf j) s) (fun s => (net N ω).v s j)
    (fun s => P_nonneg N ω _ s) (P_sum N ω _)
  refine h.trans (Finset.sum_le_sum fun s _ => ?_)
  exact mul_le_of_le_one_left (sq_nonneg _) (P_le_one N ω _ s)

/-- **The residual's cross term**: E[⟨h, o⟩²] ≤ T d³ / N² (d = d_model), exactly the second moment of a Gaussian linear form
    in W_o's array, bounded with `hv_sq`. -/
theorem ho_sq (hN : 0 < N) :
    Integrable (fun ω : Om N => (ho N ω) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, (ho N ω) ^ 2 ∂(gaussPi (Idx N)) ≤ (T N : ℝ) * (nn N : ℝ) ^ 3 / N ^ 2 := by
  let c : Fin (nn N) × Fin (nn N) → Om N → ℝ := fun a ω =>
    (Real.sqrt N)⁻¹ * (net N ω).h (qpos N) a.1 * (net N ω).Z a.2
  have hcm : ∀ a, Measurable (c a) := fun a => by
    simp only [c]; fun_prop
  have hdom : ∀ a ω, c a ω ^ 2 ≤ N⁻¹ * ∑ s, ((net N ω).h (qpos N) a.1 * (net N ω).v s a.2) ^ 2 := by
    intro a ω
    simp only [c]
    rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN.le]
    have hZ := Z_sq_le_sum_v N ω a.2
    have e : N⁻¹ * ∑ s, ((net N ω).h (qpos N) a.1 * (net N ω).v s a.2) ^ 2
        = N⁻¹ * ((net N ω).h (qpos N) a.1) ^ 2 * ∑ s, ((net N ω).v s a.2) ^ 2 := by
      simp_rw [mul_pow]
      rw [← Finset.mul_sum]
      ring
    rw [e]
    exact mul_le_mul_of_nonneg_left hZ (by positivity)
  have hint : ∀ a, Integrable (fun ω => c a ω ^ 2) (gaussPi (Idx N)) := fun a =>
    Integrable.mono' ((integrable_finset_sum _ fun s _ => (hv_sq N hN a.1 a.2 s).1).const_mul N⁻¹)
      ((hcm a).pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hdom a ω)
  have hL2 : ∀ a, MemLp (c a) 2 (gaussPi (Idx N)) := fun a => memLp2_of_sq (hcm a) (hint a)
  have hdep : ∀ a (x y : Om N), (∀ t, t ∉ Set.range (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) → x t = y t) →
      c a x = c a y := by
    intro a x y hxy
    have hE : AgE N x y := fun u v => hxy (Sum.inl (u, v)) (by simp [iO])
    have hQ : AgQ N x y := fun u v => hxy (Sum.inr (Sum.inl (u, v))) (by simp [iO])
    have hK : AgK N x y := fun u v => hxy (Sum.inr (Sum.inr (Sum.inl (u, v)))) (by simp [iO])
    have hV : AgV N x y := fun u v => hxy (Sum.inr (Sum.inr (Sum.inr (Sum.inl (u, v))))) (by simp [iO])
    simp only [c, h_dep hE, Z_dep hE hQ hK hV]
  obtain ⟨hI, hEq⟩ := glin (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) (iO_inj' N) c hcm hL2 hdep
  have hform : ∀ ω : Om N, ∑ a, c a ω * ω (iO N a.1 a.2) = ho N ω := by
    intro ω
    unfold ho
    rw [Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hres : (net N ω).res i - (net N ω).h (qpos N) i
        = ∑ j, ((Real.sqrt N)⁻¹ * (net N ω).Z j) * ω (iO N i j) := by
      rw [res_rep]; ring
    rw [hres, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by simp only [c]; ring
  have e : (fun x : Om N => (∑ a, c a x * x (iO N a.1 a.2)) ^ 2) = fun ω => (ho N ω) ^ 2 := by
    funext ω; rw [hform]
  rw [e] at hI hEq
  refine ⟨hI, ?_⟩
  rw [hEq]
  have hb : ∀ a : Fin (nn N) × Fin (nn N), ∫ ω : Om N, c a ω ^ 2 ∂(gaussPi (Idx N))
      ≤ N⁻¹ * ((T N : ℝ) * (N⁻¹ * (nn N : ℝ))) := by
    intro a
    calc ∫ ω : Om N, c a ω ^ 2 ∂(gaussPi (Idx N))
        ≤ ∫ ω : Om N, N⁻¹ * ∑ s, ((net N ω).h (qpos N) a.1 * (net N ω).v s a.2) ^ 2 ∂(gaussPi (Idx N)) :=
          integral_mono (hint a) ((integrable_finset_sum _ fun s _ => (hv_sq N hN a.1 a.2 s).1).const_mul _)
            (fun ω => hdom a ω)
      _ = N⁻¹ * ∑ s, ∫ ω : Om N, ((net N ω).h (qpos N) a.1 * (net N ω).v s a.2) ^ 2 ∂(gaussPi (Idx N)) := by
          rw [integral_const_mul, integral_finset_sum _ fun s _ => (hv_sq N hN a.1 a.2 s).1]
      _ ≤ N⁻¹ * ∑ _s : Fin (T N), N⁻¹ * (nn N : ℝ) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s _ => (hv_sq N hN a.1 a.2 s).2) (inv_nonneg.2 hN.le)
      _ = N⁻¹ * ((T N : ℝ) * (N⁻¹ * (nn N : ℝ))) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  calc ∑ a : Fin (nn N) × Fin (nn N), ∫ ω : Om N, c a ω ^ 2 ∂(gaussPi (Idx N))
      ≤ ∑ _a : Fin (nn N) × Fin (nn N), N⁻¹ * ((T N : ℝ) * (N⁻¹ * (nn N : ℝ))) := Finset.sum_le_sum fun a _ => hb a
    _ = (T N : ℝ) * (nn N : ℝ) ^ 3 / N ^ 2 := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin, nsmul_eq_mul]
        push_cast
        field_simp

/-- The scores of one head and key exceed 1 in modulus with probability at most E S² ≤ κ² D d² / N². -/
theorem score_tail (hN : 0 < N) (hd : Fin (H N)) (s : Fin (T N)) :
    (gaussPi (Idx N)).real {ω : Om N | 1 ≤ ((net N ω).S hd s) ^ 2}
      ≤ (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by
  have h := markov_real (μ := gaussPi (Idx N)) (f := fun ω : Om N => ((net N ω).S hd s) ^ 2) (fun ω => sq_nonneg _)
    (S_sq N hN hd s).1 (c := 1) one_pos
  rw [div_one] at h
  exact h.trans (S_sq N hN hd s).2

end Res

end TensorEngine.Rules.TrainedAttn.Gw
