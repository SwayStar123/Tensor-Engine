/- The Gaussian attention witness, part 5: the base point's forward claims (the CLT steps). The query, the scores and the
   logits are linear forms in one Gaussian array whose coefficients do not depend on it (`glin`), so their second
   moments are the sums of the coefficients' second moments, with no independence between the coefficient vectors and no
   Gaussian fourth moment: E[q_i²] ≤ n/N, E[S²] ≤ κ² D n²/N², E[ms(logits)] ≤ n/N². -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussBounds
import TensorEngine.Proofs.TrainedAttention.GaussLin

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

/-! ### coordinate maps of the arrays -/

def iQ (N : ℝ) (i j : Fin (nn N)) : Idx N := Sum.inr (Sum.inl (i, j))
def iK (N : ℝ) (i j : Fin (nn N)) : Idx N := Sum.inr (Sum.inr (Sum.inl (i, j)))
def iV (N : ℝ) (i j : Fin (nn N)) : Idx N := Sum.inr (Sum.inr (Sum.inr (Sum.inl (i, j))))
def iO (N : ℝ) (i j : Fin (nn N)) : Idx N := Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inl (i, j)))))
def iU (N : ℝ) (i : Fin (V N)) (j : Fin (nn N)) : Idx N := Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inr (i, j)))))

theorem iQ_inj (N : ℝ) (i : Fin (nn N)) : Function.Injective (iQ N i) := by
  intro a b h; simpa [iQ] using h
theorem iU_inj (N : ℝ) (i : Fin (V N)) : Function.Injective (iU N i) := by
  intro a b h; simpa [iU] using h

/-- Two draws agree on an array. -/
def AgE (N : ℝ) (x y : Om N) : Prop := ∀ i j, Ze N i j x = Ze N i j y
def AgQ (N : ℝ) (x y : Om N) : Prop := ∀ i j, Zq N i j x = Zq N i j y
def AgK (N : ℝ) (x y : Om N) : Prop := ∀ i j, Zk N i j x = Zk N i j y
def AgV (N : ℝ) (x y : Om N) : Prop := ∀ i j, Zv N i j x = Zv N i j y
def AgO (N : ℝ) (x y : Om N) : Prop := ∀ i j, Zo N i j x = Zo N i j y

section Dep

variable {N : ℝ} {x y : Om N}

theorem h_dep (hE : AgE N x y) (s : Fin (T N)) : (net N x).h s = (net N y).h s := by
  funext i; rw [h_eq, h_eq, hE]

theorem xh_dep (hE : AgE N x y) (s : Fin (T N)) : (net N x).xh s = (net N y).xh s := by
  simp only [Inst.xh, h_dep hE s]
  rfl

theorem q_dep (hE : AgE N x y) (hQ : AgQ N x y) : (net N x).q = (net N y).q := by
  have hQ' : ∀ i j, Zq N i j x = Zq N i j y := hQ
  funext i
  simp only [Inst.q, linear_apply, net_Wq, net_kq, net_qr, xh_dep hE, hQ']

theorem k_dep (hE : AgE N x y) (hK : AgK N x y) (s : Fin (T N)) : (net N x).k s = (net N y).k s := by
  have hK' : ∀ i j, Zk N i j x = Zk N i j y := hK
  funext i
  simp only [Inst.k, linear_apply, net_Wk, net_kk, xh_dep hE, hK']

theorem v_dep (hE : AgE N x y) (hV : AgV N x y) (s : Fin (T N)) : (net N x).v s = (net N y).v s := by
  have hV' : ∀ i j, Zv N i j x = Zv N i j y := hV
  funext i
  simp only [Inst.v, linear_apply, net_Wv, net_kv, xh_dep hE, hV']

theorem S_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hd : Fin (H N)) (s : Fin (T N)) :
    (net N x).S hd s = (net N y).S hd s := by
  simp only [Inst.S, q_dep hE hQ, k_dep hE hK, net_κ]

theorem P_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hd : Fin (H N)) (s : Fin (T N)) :
    (net N x).P hd s = (net N y).P hd s := by
  simp only [Inst.P, S_dep hE hQ hK, net_qr]

theorem Z_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hV : AgV N x y) :
    (net N x).Z = (net N y).Z := by
  funext i
  simp only [Inst.Z, P_dep hE hQ hK, v_dep hE hV]

theorem o_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hV : AgV N x y) (hO : AgO N x y) :
    (net N x).o = (net N y).o := by
  have hO' : ∀ i j, Zo N i j x = Zo N i j y := hO
  funext i
  simp only [Inst.o, linear_apply, net_Wo, net_ko, Z_dep hE hQ hK hV, hO']

theorem res_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hV : AgV N x y) (hO : AgO N x y) :
    (net N x).res = (net N y).res := by
  funext i
  simp only [Inst.res, net_qr, h_dep hE, o_dep hE hQ hK hV hO]

theorem y_dep (hE : AgE N x y) (hQ : AgQ N x y) (hK : AgK N x y) (hV : AgV N x y) (hO : AgO N x y) :
    (net N x).y = (net N y).y := by
  simp only [Inst.y, res_dep hE hQ hK hV hO]
  rfl

end Dep

/-! ### small measure-theoretic helpers -/

theorem integral_le_const {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {f : Ω → ℝ}
    (hf : Integrable f μ) (C : ℝ) (h : ∀ ω, f ω ≤ C) : ∫ ω, f ω ∂μ ≤ C := by
  calc ∫ ω, f ω ∂μ ≤ ∫ _ω, C ∂μ := integral_mono hf (integrable_const C) h
    _ = C := by simp

theorem integrable_of_abs_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {f : Ω → ℝ}
    (hf : Measurable f) (C : ℝ) (h : ∀ ω, |f ω| ≤ C) : Integrable f μ :=
  Integrable.of_bound hf.aestronglyMeasurable C (ae_of_all _ fun ω => by simpa using h ω)

theorem memLp2_of_abs_le {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} [IsProbabilityMeasure μ] {f : Ω → ℝ}
    (hf : Measurable f) (C : ℝ) (h : ∀ ω, |f ω| ≤ C) : MemLp f 2 μ :=
  MemLp.of_bound hf.aestronglyMeasurable C (ae_of_all _ fun ω => by simpa using h ω)

theorem memLp2_of_sq {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {f : Ω → ℝ} (hf : Measurable f)
    (h : Integrable (fun ω => f ω ^ 2) μ) : MemLp f 2 μ :=
  (memLp_two_iff_integrable_sq hf.aestronglyMeasurable).2 h

theorem abs_le_of_sq_le {a b : ℝ} (h : a ^ 2 ≤ b) : |a| ≤ Real.sqrt b := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt h

/-! ### the query -/

section Clt

variable (N : ℝ)

/-- The query row is a linear form in row i of the Gaussian W_q with coefficients (√N)⁻¹ xh. -/
theorem q_rep (ω : Om N) (i : Fin (nn N)) :
    (net N ω).q i = ∑ j, ((Real.sqrt N)⁻¹ * (net N ω).xh (qpos N) j) * ω (iQ N i j) := by
  simp only [Inst.q, linear_apply, net_Wq, net_kq, net_qr, mul_one, Zq, iQ]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **The query**: E[q_i²] ≤ n / N (and q_i is in L²). -/
theorem q_sq (hN : 0 < N) (i : Fin (nn N)) :
    Integrable (fun ω : Om N => ((net N ω).q i) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, ((net N ω).q i) ^ 2 ∂(gaussPi (Idx N)) ≤ N⁻¹ * nn N := by
  let qr : Fin (T N) := qpos N
  let c : Fin (nn N) → Om N → ℝ := fun j ω => (Real.sqrt N)⁻¹ * (net N ω).xh qr j
  have hcm : ∀ j, Measurable (c j) := fun j => measurable_const.mul (meas_xh N qr j)
  have hbd : ∀ j ω, |c j ω| ≤ (Real.sqrt N)⁻¹ * Real.sqrt (nn N) := fun j ω => by
    simp only [c, abs_mul, abs_inv, Real.sqrt_nonneg, abs_of_nonneg]
    exact mul_le_mul_of_nonneg_left (abs_le_of_sq_le (xh_sq_le N ω qr j)) (inv_nonneg.2 (Real.sqrt_nonneg _))
  have hL2 : ∀ j, MemLp (c j) 2 (gaussPi (Idx N)) := fun j => memLp2_of_abs_le (hcm j) _ (hbd j)
  have hdep : ∀ j (x y : Om N), (∀ s, s ∉ Set.range (iQ N i) → x s = y s) → c j x = c j y := by
    intro j x y hxy
    have hE : AgE N x y := fun a b => hxy (Sum.inl (a, b)) (by simp [iQ])
    simp only [c, xh_dep hE]
  obtain ⟨hI, hEq⟩ := glin (iQ N i) (iQ_inj N i) c hcm hL2 hdep
  have hrep : (fun ω : Om N => ((net N ω).q i) ^ 2) = fun ω => (∑ j, c j ω * ω (iQ N i j)) ^ 2 := by
    funext ω; rw [q_rep N ω i]
  rw [hrep]
  refine ⟨hI, hEq ▸ ?_⟩
  have hint : ∀ j, Integrable (fun ω => c j ω ^ 2) (gaussPi (Idx N)) := fun j =>
    integrable_of_abs_le ((hcm j).pow_const 2) (((Real.sqrt N)⁻¹ * Real.sqrt (nn N)) ^ 2) fun ω => by
      rw [abs_of_nonneg (sq_nonneg _)]
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hbd j ω) 2
  rw [← integral_finset_sum _ fun j _ => hint j]
  refine integral_le_const (integrable_finset_sum _ fun j _ => hint j) _ fun ω => ?_
  simp only [c, mul_pow, inv_pow, Real.sq_sqrt hN.le, ← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (xh_sumsq_le N ω qr) (inv_nonneg.2 hN.le)

/-! ### the scores -/

/-- The score of head hd against key s is a linear form in the Gaussian W_k with coefficients κ (√N)⁻¹ q_i xh_s,l. -/
theorem S_rep (ω : Om N) (hd : Fin (H N)) (s : Fin (T N)) :
    (net N ω).S hd s = ∑ a : Fin (D N) × Fin (nn N),
      ((1 / (D N : ℝ)) * (Real.sqrt N)⁻¹ * (net N ω).q (hc hd a.1) * (net N ω).xh s a.2) *
        ω (iK N (hc hd a.1) a.2) := by
  simp only [Inst.S, headDot, net_κ, Inst.k, linear_apply, net_Wk, net_kk, mul_one, Zk, iK]
  rw [Fintype.sum_prod_type, Finset.mul_sum]
  refine Finset.sum_congr rfl fun o _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum]
  exact Finset.sum_congr rfl fun l _ => by ring

/-- **The scores**: E[S²] ≤ κ² D n² / N² (n = d_model), with no independence between q and k beyond the array of k. -/
theorem S_sq (hN : 0 < N) (hd : Fin (H N)) (s : Fin (T N)) :
    Integrable (fun ω : Om N => ((net N ω).S hd s) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, ((net N ω).S hd s) ^ 2 ∂(gaussPi (Idx N))
        ≤ (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by
  set κ : ℝ := 1 / (D N : ℝ) with hκ
  let c : Fin (D N) × Fin (nn N) → Om N → ℝ := fun a ω =>
    κ * (Real.sqrt N)⁻¹ * (net N ω).q (hc hd a.1) * (net N ω).xh s a.2
  have hcm : ∀ a, Measurable (c a) := fun a => by
    simp only [c]; fun_prop
  -- c_a² is dominated by κ² N⁻¹ n q²
  have hdom : ∀ a ω, c a ω ^ 2 ≤ κ ^ 2 * N⁻¹ * (nn N : ℝ) * ((net N ω).q (hc hd a.1)) ^ 2 := fun a ω => by
    simp only [c]
    have hx := xh_sq_le N ω s a.2
    have : (κ * (Real.sqrt N)⁻¹ * (net N ω).q (hc hd a.1) * (net N ω).xh s a.2) ^ 2
        = κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd a.1)) ^ 2 * ((net N ω).xh s a.2) ^ 2 := by
      rw [mul_pow, mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN.le]
    rw [this]
    have h0 : 0 ≤ κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd a.1)) ^ 2 := by positivity
    calc κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd a.1)) ^ 2 * ((net N ω).xh s a.2) ^ 2
        ≤ κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd a.1)) ^ 2 * (nn N : ℝ) := mul_le_mul_of_nonneg_left hx h0
      _ = κ ^ 2 * N⁻¹ * (nn N : ℝ) * ((net N ω).q (hc hd a.1)) ^ 2 := by ring
  have hint : ∀ a, Integrable (fun ω => c a ω ^ 2) (gaussPi (Idx N)) := fun a =>
    Integrable.mono' (((q_sq N hN (hc hd a.1)).1).const_mul (κ ^ 2 * N⁻¹ * (nn N : ℝ)))
      ((hcm a).pow_const 2).aestronglyMeasurable
      (ae_of_all _ fun ω => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hdom a ω)
  have hL2 : ∀ a, MemLp (c a) 2 (gaussPi (Idx N)) := fun a => memLp2_of_sq (hcm a) (hint a)
  have hdep : ∀ a (x y : Om N), (∀ t, t ∉ Set.range (fun a : Fin (D N) × Fin (nn N) => iK N (hc hd a.1) a.2) →
      x t = y t) → c a x = c a y := by
    intro a x y hxy
    have hE : AgE N x y := fun u v => hxy (Sum.inl (u, v)) (by simp [iK])
    have hQ : AgQ N x y := fun u v => hxy (Sum.inr (Sum.inl (u, v))) (by simp [iK])
    simp only [c, q_dep hE hQ, xh_dep hE]
  have hinj : Function.Injective (fun a : Fin (D N) × Fin (nn N) => iK N (hc hd a.1) a.2) := by
    intro a b h
    simp only [iK, Sum.inr.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
    obtain ⟨h1, h2⟩ := h
    have h3 := (finProdFinEquiv (m := H N) (n := D N)).injective (show finProdFinEquiv (hd, a.1) = finProdFinEquiv (hd, b.1) from h1)
    exact Prod.ext (Prod.mk.inj h3).2 h2
  obtain ⟨hI, hEq⟩ := glin (fun a : Fin (D N) × Fin (nn N) => iK N (hc hd a.1) a.2) hinj c hcm hL2 hdep
  have hrep : (fun ω : Om N => ((net N ω).S hd s) ^ 2) = fun ω => (∑ a, c a ω * ω (iK N (hc hd a.1) a.2)) ^ 2 := by
    funext ω; rw [S_rep N ω hd s]
  rw [hrep]
  refine ⟨hI, hEq ▸ ?_⟩
  rw [← integral_finset_sum _ fun a _ => hint a]
  have hsum : ∀ ω : Om N, ∑ a, c a ω ^ 2 ≤ κ ^ 2 * N⁻¹ * (nn N : ℝ) * ∑ o : Fin (D N), ((net N ω).q (hc hd o)) ^ 2 := by
    intro ω
    rw [Fintype.sum_prod_type]
    calc ∑ o : Fin (D N), ∑ l : Fin (nn N), c (o, l) ω ^ 2
        = ∑ o : Fin (D N), κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd o)) ^ 2 * ∑ l, ((net N ω).xh s l) ^ 2 := by
          refine Finset.sum_congr rfl fun o _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun l _ => ?_
          simp only [c]
          rw [mul_pow, mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN.le]
      _ ≤ ∑ o : Fin (D N), κ ^ 2 * N⁻¹ * ((net N ω).q (hc hd o)) ^ 2 * (nn N : ℝ) :=
          Finset.sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (xh_sumsq_le N ω s) (by positivity)
      _ = κ ^ 2 * N⁻¹ * (nn N : ℝ) * ∑ o : Fin (D N), ((net N ω).q (hc hd o)) ^ 2 := by
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun o _ => by ring
  have hqi : ∀ o : Fin (D N), Integrable (fun ω : Om N => ((net N ω).q (hc hd o)) ^ 2) (gaussPi (Idx N)) :=
    fun o => (q_sq N hN (hc hd o)).1
  calc ∫ ω, ∑ a, c a ω ^ 2 ∂(gaussPi (Idx N))
      ≤ ∫ ω, κ ^ 2 * N⁻¹ * (nn N : ℝ) * ∑ o : Fin (D N), ((net N ω).q (hc hd o)) ^ 2 ∂(gaussPi (Idx N)) :=
        integral_mono (integrable_finset_sum _ fun a _ => hint a)
          ((integrable_finset_sum _ fun o _ => hqi o).const_mul _) hsum
    _ = κ ^ 2 * N⁻¹ * (nn N : ℝ) * ∑ o : Fin (D N), ∫ ω, ((net N ω).q (hc hd o)) ^ 2 ∂(gaussPi (Idx N)) := by
        rw [integral_const_mul, integral_finset_sum _ fun o _ => hqi o]
    _ ≤ κ ^ 2 * N⁻¹ * (nn N : ℝ) * ∑ _o : Fin (D N), N⁻¹ * (nn N : ℝ) :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun o _ => (q_sq N hN (hc hd o)).2) (by positivity)
    _ = κ ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp

/-! ### the logits -/

theorem lg_rep (ω : Om N) (v : Fin (V N)) :
    (net N ω).lg v = ∑ i, (N⁻¹ * (net N ω).y i) * ω (iU N v i) := by
  simp only [Inst.lg, linear_apply, net_Wu, net_ku, mul_one, Zu, iU]
  exact Finset.sum_congr rfl fun j _ => by ring

/-- **The logits**: E[lg_v²] ≤ n / N². -/
theorem lg_sq (hN : 0 < N) (v : Fin (V N)) :
    Integrable (fun ω : Om N => ((net N ω).lg v) ^ 2) (gaussPi (Idx N)) ∧
      ∫ ω : Om N, ((net N ω).lg v) ^ 2 ∂(gaussPi (Idx N)) ≤ (N ^ 2)⁻¹ * nn N := by
  let c : Fin (nn N) → Om N → ℝ := fun i ω => N⁻¹ * (net N ω).y i
  have hcm : ∀ i, Measurable (c i) := fun i => measurable_const.mul (meas_y N i)
  have hbd : ∀ i ω, |c i ω| ≤ N⁻¹ * Real.sqrt (nn N) := fun i ω => by
    simp only [c, abs_mul, abs_inv]
    rw [abs_of_pos hN]
    exact mul_le_mul_of_nonneg_left (abs_le_of_sq_le (y_sq_le N ω i)) (inv_nonneg.2 hN.le)
  have hL2 : ∀ i, MemLp (c i) 2 (gaussPi (Idx N)) := fun i => memLp2_of_abs_le (hcm i) _ (hbd i)
  have hdep : ∀ i (x y : Om N), (∀ t, t ∉ Set.range (iU N v) → x t = y t) → c i x = c i y := by
    intro i x y hxy
    have hE : AgE N x y := fun a b => hxy (Sum.inl (a, b)) (by simp [iU])
    have hQ : AgQ N x y := fun a b => hxy (Sum.inr (Sum.inl (a, b))) (by simp [iU])
    have hK : AgK N x y := fun a b => hxy (Sum.inr (Sum.inr (Sum.inl (a, b)))) (by simp [iU])
    have hV : AgV N x y := fun a b => hxy (Sum.inr (Sum.inr (Sum.inr (Sum.inl (a, b))))) (by simp [iU])
    have hO : AgO N x y := fun a b => hxy (Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inl (a, b)))))) (by simp [iU])
    simp only [c, y_dep hE hQ hK hV hO]
  obtain ⟨hI, hEq⟩ := glin (iU N v) (iU_inj N v) c hcm hL2 hdep
  have hrep : (fun ω : Om N => ((net N ω).lg v) ^ 2) = fun ω => (∑ i, c i ω * ω (iU N v i)) ^ 2 := by
    funext ω; rw [lg_rep N ω v]
  rw [hrep]
  refine ⟨hI, hEq ▸ ?_⟩
  have hint : ∀ i, Integrable (fun ω => c i ω ^ 2) (gaussPi (Idx N)) := fun i =>
    integrable_of_abs_le ((hcm i).pow_const 2) ((N⁻¹ * Real.sqrt (nn N)) ^ 2) fun ω => by
      rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) (hbd i ω) 2
  rw [← integral_finset_sum _ fun i _ => hint i]
  refine integral_le_const (integrable_finset_sum _ fun i _ => hint i) _ fun ω => ?_
  simp only [c, mul_pow, inv_pow, ← Finset.mul_sum]
  exact mul_le_mul_of_nonneg_left (y_sumsq_le N ω) (inv_nonneg.2 (sq_nonneg _))

end Clt

end TensorEngine.Rules.TrainedAttn.Gw
