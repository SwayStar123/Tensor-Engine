/- Gaussian instantiation of the conditional score claim (`contract_init_forward`): the self score (and any score) of
   Gaussian query and key projections of a random input.

   * `gaussian_row_moments`: for a fixed input u, the row y = Ops.linear k W u of a Gaussian weight matrix (iid N(0, 1)
     entries) has coordinates in L² with second-moment matrix k² |u|² I (the coordinates are iid N(0, k² |u|²)).
   * `contract_init_forward_gaussian`: the claim for q = W_q x_i, k = W_k x_j with W_q, W_k independent Gaussian matrices
     and an arbitrary random input x (in the product space): E[S_ij²] = factor² d kq² kk² E[|x_i|² |x_j|²]. The pair
     i = j is the self score.
   * `contract_init_forward_gaussian_scale`: an input with a Gaussian scale, x_t = ξ u_t, ξ ~ N(0, 1): E[S_ij²] =
     3 factor² d kq² kk² |u_i|² |u_j|², three times the value the unconditional-independence formula gives
     (factor² d kq² kk² E|x_i|² E|x_j|²).
   * `contract_gaussian_rows_not_independent`: in that setting the query row and the key row are NOT independent (their
     squared coordinates are correlated through the shared scale), so the round-1 hypothesis fails here while the
     conditional claim holds. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttnCond.Contract
import TensorEngine.Proofs.ElementwiseBasic
import TensorEngine.Proofs.Limits.Gaussian

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine

open Ops

/-- Coordinate c of N(0, v)^m is in L². -/
theorem memLp_eval_gaussianPi {m : ℕ} (v : NNReal) (c : Fin m) :
    MemLp (fun z : Fin m → ℝ => z c) 2 (Measure.pi fun _ : Fin m => gaussianReal 0 v) := by
  have hl := (measurePreserving_eval (fun _ : Fin m => gaussianReal 0 v) c).hasLaw
  have h := memLp_id_gaussianReal (μ := 0) (v := v) 2
  have := (memLp_map_measure_iff (aestronglyMeasurable_id) hl.aemeasurable).1
    (by rw [hl.map_eq]; simpa using h)
  simpa [Function.comp_def] using this

/-- **The rows of a Gaussian projection of a fixed input**: coordinates in L², second-moment matrix k² |u|² I. -/
theorem gaussian_row_moments (d n : ℕ) (k : ℝ) (u : Fin n → ℝ) (c c' : Fin d) :
    MemLp (fun W : Fin d → Fin n → ℝ => Ops.linear k W u c) 2 (Limits.weightLaw d n) ∧
      ∫ W, Ops.linear k W u c * Ops.linear k W u c' ∂(Limits.weightLaw d n)
        = if c = c' then k ^ 2 * ∑ l, u l ^ 2 else 0 := by
  set v : NNReal := (k ^ 2 * ∑ l, u l ^ 2).toNNReal with hvdef
  have hv : (v : ℝ) = k ^ 2 * ∑ l, u l ^ 2 := Real.coe_toNNReal _ (by positivity)
  have hmap := Limits.map_linear_gaussian (m := d) k u
  rw [← hvdef] at hmap
  have hmeas : Measurable (fun W : Fin d → Fin n → ℝ => Ops.linear k W u) := by
    have : (fun W : Fin d → Fin n → ℝ => Ops.linear k W u) = fun W i => (∑ j, W i j * u j) * k := by
      funext W i; simp [linear_apply]
    rw [this]; fun_prop
  have hL2 : ∀ c, MemLp (fun W : Fin d → Fin n → ℝ => Ops.linear k W u c) 2 (Limits.weightLaw d n) := by
    intro c
    have h := (memLp_map_measure_iff (g := fun z : Fin d → ℝ => z c) (p := 2)
      (measurable_pi_apply c).aestronglyMeasurable hmeas.aemeasurable).1
      (by rw [hmap]; exact memLp_eval_gaussianPi v c)
    simpa [Function.comp_def] using h
  refine ⟨hL2 c, ?_⟩
  have hint := integral_map (μ := Limits.weightLaw d n) hmeas.aemeasurable
    (f := fun y : Fin d → ℝ => y c * y c')
    ((measurable_pi_apply c).mul (measurable_pi_apply c')).aestronglyMeasurable
  rw [hmap] at hint
  have e : ∫ W, Ops.linear k W u c * Ops.linear k W u c' ∂(Limits.weightLaw d n)
      = ∫ z, z c * z c' ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) := hint.symm
  rw [e]
  by_cases hcc : c = c'
  · subst hcc
    simp only [if_true]
    rw [integral_comp_eval (μ := fun _ : Fin d => gaussianReal 0 v) (i := c)
      (f := fun x : ℝ => x * x) (by fun_prop)]
    simp only [← sq]
    rw [integral_sq_gaussianReal_zero, hv]
  · simp only [hcc, if_false]
    have hind : IndepFun (fun z : Fin d → ℝ => z c) (fun z : Fin d → ℝ => z c')
        (Measure.pi fun _ : Fin d => gaussianReal 0 v) :=
      (iIndepFun_pi (μ := fun _ : Fin d => gaussianReal 0 v) (X := fun _ => id)
        (fun _ => aemeasurable_id)).indepFun hcc
    have h2 := hind.integral_mul_eq_mul_integral (memLp_eval_gaussianPi v c).aestronglyMeasurable
      (memLp_eval_gaussianPi v c').aestronglyMeasurable
    have hm0 : ∀ c0 : Fin d, ∫ z : Fin d → ℝ, z c0 ∂(Measure.pi fun _ : Fin d => gaussianReal 0 v) = 0 := by
      intro c0
      rw [integral_comp_eval (μ := fun _ : Fin d => gaussianReal 0 v) (i := c0) (f := fun x : ℝ => x)
        aestronglyMeasurable_id]
      exact integral_id_gaussianReal
    simpa [hm0] using h2

/-- **Gaussian query and key projections of a random input, conditionally on the input.** -/
theorem contract_init_forward_gaussian {X : Type*} [MeasurableSpace X] (μX : Measure X) [IsProbabilityMeasure μX]
    (T n d : ℕ) (kq kk factor : ℝ) (inp : X → Fin T → Fin n → ℝ) (hm : ∀ t j, Measurable fun x => inp x t j)
    (i j : Fin T) (hint : Integrable (fun x => (∑ l, inp x i l ^ 2) * ∑ l, inp x j l ^ 2) μX) :
    Integrable (fun z : X × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ) =>
        (Ops.contract factor (fun t c => Ops.linear kq z.2.1 (inp z.1 t) c)
          (fun t c => Ops.linear kk z.2.2 (inp z.1 t) c) i j) ^ 2)
        (μX.prod ((Limits.weightLaw d n).prod (Limits.weightLaw d n))) ∧
      ∫ z : X × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ),
          (Ops.contract factor (fun t c => Ops.linear kq z.2.1 (inp z.1 t) c)
            (fun t c => Ops.linear kk z.2.2 (inp z.1 t) c) i j) ^ 2
          ∂(μX.prod ((Limits.weightLaw d n).prod (Limits.weightLaw d n)))
        = factor ^ 2 * ((d : ℝ) * (kq ^ 2 * kk ^ 2 * ∫ x, (∑ l, inp x i l ^ 2) * ∑ l, inp x j l ^ 2 ∂μX)) := by
  have : IsProbabilityMeasure (Limits.weightLaw d n) := by unfold Limits.weightLaw; infer_instance
  have hlin : ∀ (k0 : ℝ) (t : Fin T) (c : Fin d),
      Measurable fun z : X × (Fin d → Fin n → ℝ) => Ops.linear k0 z.2 (inp z.1 t) c := by
    intro k0 t c
    have : (fun z : X × (Fin d → Fin n → ℝ) => Ops.linear k0 z.2 (inp z.1 t) c)
        = fun z => (∑ l, z.2 c l * inp z.1 t l) * k0 := by
      funext z; simp [linear_apply]
    rw [this]
    exact (Finset.measurable_sum _ fun l _ =>
      ((measurable_pi_apply l).comp ((measurable_pi_apply c).comp measurable_snd)).mul
        ((hm t l).comp measurable_fst)).mul_const _
  have hsa : ∀ x, (kq * Real.sqrt (∑ l, inp x i l ^ 2)) ^ 2 = kq ^ 2 * ∑ l, inp x i l ^ 2 := fun x => by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have hsb : ∀ x, (kk * Real.sqrt (∑ l, inp x j l ^ 2)) ^ 2 = kk ^ 2 * ∑ l, inp x j l ^ 2 := fun x => by
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have hmain := AttnCond.contract_init_forward_conditional μX (Limits.weightLaw d n) (Limits.weightLaw d n)
    T T d factor (fun x => kq * Real.sqrt (∑ l, inp x i l ^ 2)) (fun x => kk * Real.sqrt (∑ l, inp x j l ^ 2))
    (fun x p t c => Ops.linear kq p (inp x t) c) (fun x p t c => Ops.linear kk p (inp x t) c) i j
    (fun c => hlin kq i c) (fun c => hlin kk j c)
    (fun x c => (gaussian_row_moments d n kq (inp x i) c c).1)
    (fun x c => (gaussian_row_moments d n kk (inp x j) c c).1)
    (fun x c c' => by rw [(gaussian_row_moments d n kq (inp x i) c c').2, hsa])
    (fun x => by
      have hb : ∀ c : Fin d, ∫ w, Ops.linear kk w (inp x j) c ^ 2 ∂(Limits.weightLaw d n)
          = kk ^ 2 * ∑ l, inp x j l ^ 2 := fun c => by
        have := (gaussian_row_moments d n kk (inp x j) c c).2
        simpa [sq] using this
      simp only [hb, hsb, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul])
    (by
      have : (fun x => (kq * Real.sqrt (∑ l, inp x i l ^ 2)) ^ 2 * (kk * Real.sqrt (∑ l, inp x j l ^ 2)) ^ 2)
          = fun x => kq ^ 2 * kk ^ 2 * ((∑ l, inp x i l ^ 2) * ∑ l, inp x j l ^ 2) := by
        funext x; rw [hsa, hsb]; ring
      rw [this]
      exact hint.const_mul _)
  refine ⟨hmain.1, ?_⟩
  rw [hmain.2.1]
  congr 2
  simp_rw [hsa, hsb]
  rw [← integral_const_mul]
  congr 1
  funext x
  ring

/-- The conditional claim for scalars (d = 1, one query, one key): E[U² V²] = E_x[su(x)² sv(x)²] when, given x,
    U and V are independent with second moments su(x)², sv(x)². -/
theorem scalar_conditional_moment {X P Q : Type*} [MeasurableSpace X] [MeasurableSpace P] [MeasurableSpace Q]
    (μX : Measure X) (μP : Measure P) (μQ : Measure Q)
    [IsProbabilityMeasure μX] [IsProbabilityMeasure μP] [IsProbabilityMeasure μQ]
    (U : X → P → ℝ) (V : X → Q → ℝ) (su sv : X → ℝ)
    (hUm : Measurable fun z : X × P => U z.1 z.2) (hVm : Measurable fun z : X × Q => V z.1 z.2)
    (hU2 : ∀ x, MemLp (U x) 2 μP) (hV2 : ∀ x, MemLp (V x) 2 μQ)
    (hu : ∀ x, ∫ p, U x p ^ 2 ∂μP = su x ^ 2) (hv : ∀ x, ∫ w, V x w ^ 2 ∂μQ = sv x ^ 2)
    (hint : Integrable (fun x => su x ^ 2 * sv x ^ 2) μX) :
    ∫ z : X × P × Q, (U z.1 z.2.1) ^ 2 * (V z.1 z.2.2) ^ 2 ∂(μX.prod (μP.prod μQ))
      = ∫ x, su x ^ 2 * sv x ^ 2 ∂μX := by
  have h := AttnCond.contract_init_forward_conditional μX μP μQ 1 1 1 1 su sv
    (fun x p _ _ => U x p) (fun x w _ _ => V x w) 0 0 (fun _ => hUm) (fun _ => hVm) (fun x _ => hU2 x)
    (fun x _ => hV2 x)
    (fun x c c' => by
      have : c = c' := Subsingleton.elim c c'
      simp [this, sq, hu x] at *
      simpa [sq] using hu x)
    (fun x => by simpa [sq] using hv x) hint
  have := h.2.1
  simpa [Ops.contract_apply, mul_pow] using this

/-- **A Gaussian input scale: the conditional claim holds and the unconditional formula is off by the factor 3.**
    Input of token t: ξ u_t with ξ ~ N(0, 1) (one scale shared by every token), u fixed. -/
theorem contract_init_forward_gaussian_scale (T n d : ℕ) (kq kk factor : ℝ) (u : Fin T → Fin n → ℝ)
    (i j : Fin T) :
    ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ),
        (Ops.contract factor (fun t c => Ops.linear kq z.2.1 (fun l => z.1 * u t l) c)
          (fun t c => Ops.linear kk z.2.2 (fun l => z.1 * u t l) c) i j) ^ 2
        ∂((gaussianReal 0 1).prod ((Limits.weightLaw d n).prod (Limits.weightLaw d n)))
      = 3 * (factor ^ 2 * ((d : ℝ) * (kq ^ 2 * kk ^ 2 * ((∑ l, u i l ^ 2) * ∑ l, u j l ^ 2)))) := by
  have h4 : ∫ ξ : ℝ, ξ ^ 4 ∂(gaussianReal 0 1) = 3 := by
    have := Limits.integral_pow_four_gaussianReal 1
    simpa using this
  have hint4 : Integrable (fun ξ : ℝ => ξ ^ 4) (gaussianReal 0 1) :=
    (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun ξ => by simp [Even.pow_abs (by decide : Even 4)])
  have hexp : ∀ (ξ : ℝ) (t : Fin T), ∑ l, (ξ * u t l) ^ 2 = ξ ^ 2 * ∑ l, u t l ^ 2 := fun ξ t => by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
  have hmain := (contract_init_forward_gaussian (gaussianReal 0 1) T n d kq kk factor
    (fun ξ t l => ξ * u t l) (fun t l => by fun_prop) i j (by
      simp_rw [hexp]
      have : (fun x : ℝ => (x ^ 2 * ∑ l, u i l ^ 2) * (x ^ 2 * ∑ l, u j l ^ 2))
          = fun x => ((∑ l, u i l ^ 2) * ∑ l, u j l ^ 2) * x ^ 4 := by funext x; ring
      rw [this]
      exact hint4.const_mul _)).2
  rw [hmain]
  simp_rw [hexp]
  have : (fun x : ℝ => (x ^ 2 * ∑ l, u i l ^ 2) * (x ^ 2 * ∑ l, u j l ^ 2))
      = fun x => ((∑ l, u i l ^ 2) * ∑ l, u j l ^ 2) * x ^ 4 := by funext x; ring
  rw [this, integral_const_mul, h4]
  ring

/-- **The old hypothesis fails there**: with a Gaussian input scale ξ shared by the query and key rows, coordinate c of
    the query row W_q (ξ u_i) and coordinate c of the key row W_k (ξ u_j) are not independent (their squares are
    correlated through ξ²), so the unconditional claim cannot be applied to the self score. -/
theorem contract_gaussian_rows_not_independent (T n d : ℕ) (kq kk : ℝ) (u : Fin T → Fin n → ℝ) (i j : Fin T)
    (c : Fin d) (hne : kq ^ 2 * kk ^ 2 * ((∑ l, u i l ^ 2) * ∑ l, u j l ^ 2) ≠ 0) :
    ¬ IndepFun (fun z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ) => Ops.linear kq z.2.1 (fun l => z.1 * u i l) c)
        (fun z => Ops.linear kk z.2.2 (fun l => z.1 * u j l) c)
        ((gaussianReal 0 1).prod ((Limits.weightLaw d n).prod (Limits.weightLaw d n))) := by
  intro hind
  set α : ℝ := ∑ l, u i l ^ 2 with hα
  set β : ℝ := ∑ l, u j l ^ 2 with hβ
  set μ := (gaussianReal 0 1).prod ((Limits.weightLaw d n).prod (Limits.weightLaw d n)) with hμ
  have : IsProbabilityMeasure (Limits.weightLaw d n) := by unfold Limits.weightLaw; infer_instance
  have h2 : ∫ ξ : ℝ, ξ ^ 2 ∂(gaussianReal 0 1) = 1 := by
    have := integral_sq_gaussianReal_zero 1
    simpa using this
  have h4 : ∫ ξ : ℝ, ξ ^ 4 ∂(gaussianReal 0 1) = 3 := by
    have := Limits.integral_pow_four_gaussianReal 1
    simpa using this
  have hint2 : Integrable (fun ξ : ℝ => ξ ^ 2) (gaussianReal 0 1) :=
    (Limits.integrable_abs_pow_gaussian 2 1).congr (ae_of_all _ fun ξ => by simp [Even.pow_abs (by decide : Even 2)])
  have hint4 : Integrable (fun ξ : ℝ => ξ ^ 4) (gaussianReal 0 1) :=
    (Limits.integrable_abs_pow_gaussian 4 1).congr (ae_of_all _ fun ξ => by simp [Even.pow_abs (by decide : Even 4)])
  have hexp : ∀ (ξ : ℝ) (t : Fin T), ∑ l, (ξ * u t l) ^ 2 = ξ ^ 2 * ∑ l, u t l ^ 2 := fun ξ t => by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun l _ => by ring
  -- the row functions
  let U : ℝ → (Fin d → Fin n → ℝ) → ℝ := fun ξ p => Ops.linear kq p (fun l => ξ * u i l) c
  let V : ℝ → (Fin d → Fin n → ℝ) → ℝ := fun ξ w => Ops.linear kk w (fun l => ξ * u j l) c
  have hlin : ∀ (k0 : ℝ) (t : Fin T), Measurable fun z : ℝ × (Fin d → Fin n → ℝ) =>
      Ops.linear k0 z.2 (fun l => z.1 * u t l) c := by
    intro k0 t
    have : (fun z : ℝ × (Fin d → Fin n → ℝ) => Ops.linear k0 z.2 (fun l => z.1 * u t l) c)
        = fun z => (∑ l, z.2 c l * (z.1 * u t l)) * k0 := by
      funext z; simp [linear_apply]
    rw [this]
    exact (Finset.measurable_sum _ fun l _ =>
      ((measurable_pi_apply l).comp ((measurable_pi_apply c).comp measurable_snd)).mul
        (measurable_fst.mul_const _)).mul_const _
  have hUsq : ∀ ξ : ℝ, ∫ p, U ξ p ^ 2 ∂(Limits.weightLaw d n) = (kq * Real.sqrt (ξ ^ 2 * α)) ^ 2 := by
    intro ξ
    have := (gaussian_row_moments d n kq (fun l => ξ * u i l) c c).2
    simp only [if_true, ← sq] at this
    simp only [U, this, hexp]
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have hVsq : ∀ ξ : ℝ, ∫ w, V ξ w ^ 2 ∂(Limits.weightLaw d n) = (kk * Real.sqrt (ξ ^ 2 * β)) ^ 2 := by
    intro ξ
    have := (gaussian_row_moments d n kk (fun l => ξ * u j l) c c).2
    simp only [if_true, ← sq] at this
    simp only [V, this, hexp]
    rw [mul_pow, Real.sq_sqrt (by positivity)]
  have hsu : ∀ ξ : ℝ, (kq * Real.sqrt (ξ ^ 2 * α)) ^ 2 = kq ^ 2 * α * ξ ^ 2 := fun ξ => by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hsv : ∀ ξ : ℝ, (kk * Real.sqrt (ξ ^ 2 * β)) ^ 2 = kk ^ 2 * β * ξ ^ 2 := fun ξ => by
    rw [mul_pow, Real.sq_sqrt (by positivity)]; ring
  have hUm : Measurable fun z : ℝ × (Fin d → Fin n → ℝ) => U z.1 z.2 := hlin kq i
  have hVm : Measurable fun z : ℝ × (Fin d → Fin n → ℝ) => V z.1 z.2 := hlin kk j
  have hU2 : ∀ ξ, MemLp (U ξ) 2 (Limits.weightLaw d n) := fun ξ =>
    (gaussian_row_moments d n kq (fun l => ξ * u i l) c c).1
  have hV2 : ∀ ξ, MemLp (V ξ) 2 (Limits.weightLaw d n) := fun ξ =>
    (gaussian_row_moments d n kk (fun l => ξ * u j l) c c).1
  -- I1 = E[U² V²], I2 = E[U²], I3 = E[V²]
  have I1 : ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ), (U z.1 z.2.1) ^ 2 * (V z.1 z.2.2) ^ 2 ∂μ
      = 3 * (kq ^ 2 * kk ^ 2 * (α * β)) := by
    rw [hμ, scalar_conditional_moment (gaussianReal 0 1) (Limits.weightLaw d n) (Limits.weightLaw d n) U V
      (fun ξ => kq * Real.sqrt (ξ ^ 2 * α)) (fun ξ => kk * Real.sqrt (ξ ^ 2 * β)) hUm hVm hU2 hV2 hUsq hVsq (by
        simp_rw [hsu, hsv]
        have : (fun x : ℝ => kq ^ 2 * α * x ^ 2 * (kk ^ 2 * β * x ^ 2)) = fun x => (kq ^ 2 * α * (kk ^ 2 * β)) * x ^ 4 := by
          funext x; ring
        rw [this]; exact hint4.const_mul _)]
    simp_rw [hsu, hsv]
    have : (fun x : ℝ => kq ^ 2 * α * x ^ 2 * (kk ^ 2 * β * x ^ 2)) = fun x => (kq ^ 2 * α * (kk ^ 2 * β)) * x ^ 4 := by
      funext x; ring
    rw [this, integral_const_mul, h4]; ring
  have I2 : ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ), (U z.1 z.2.1) ^ 2 * ((fun (_ : ℝ) (_ : Fin d → Fin n → ℝ) => (1 : ℝ)) z.1 z.2.2) ^ 2 ∂μ
      = kq ^ 2 * α := by
    rw [hμ, scalar_conditional_moment (gaussianReal 0 1) (Limits.weightLaw d n) (Limits.weightLaw d n) U
      (fun _ _ => (1 : ℝ)) (fun ξ => kq * Real.sqrt (ξ ^ 2 * α)) (fun _ => 1) hUm measurable_const hU2
      (fun _ => memLp_const 1) hUsq (fun _ => by simp) (by
        simp_rw [hsu]
        have : (fun x : ℝ => kq ^ 2 * α * x ^ 2 * 1 ^ 2) = fun x => (kq ^ 2 * α) * x ^ 2 := by
          funext x; ring
        rw [this]; exact hint2.const_mul _)]
    simp_rw [hsu]
    have : (fun x : ℝ => kq ^ 2 * α * x ^ 2 * 1 ^ 2) = fun x => (kq ^ 2 * α) * x ^ 2 := by
      funext x; ring
    rw [this, integral_const_mul, h2]; ring
  have I3 : ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ), ((fun (_ : ℝ) (_ : Fin d → Fin n → ℝ) => (1 : ℝ)) z.1 z.2.1) ^ 2 * (V z.1 z.2.2) ^ 2 ∂μ
      = kk ^ 2 * β := by
    rw [hμ, scalar_conditional_moment (gaussianReal 0 1) (Limits.weightLaw d n) (Limits.weightLaw d n)
      (fun _ _ => (1 : ℝ)) V (fun _ => 1) (fun ξ => kk * Real.sqrt (ξ ^ 2 * β)) measurable_const hVm
      (fun _ => memLp_const 1) hV2 (fun _ => by simp) hVsq (by
        simp_rw [hsv]
        have : (fun x : ℝ => 1 ^ 2 * (kk ^ 2 * β * x ^ 2)) = fun x => (kk ^ 2 * β) * x ^ 2 := by
          funext x; ring
        rw [this]; exact hint2.const_mul _)]
    simp_rw [hsv]
    have : (fun x : ℝ => 1 ^ 2 * (kk ^ 2 * β * x ^ 2)) = fun x => (kk ^ 2 * β) * x ^ 2 := by
      funext x; ring
    rw [this, integral_const_mul, h2]; ring
  -- independence would give I1 = I2 * I3
  have hind2 := hind.comp (φ := fun v : ℝ => v ^ 2) (ψ := fun v : ℝ => v ^ 2) (by fun_prop) (by fun_prop)
  have hq : AEStronglyMeasurable (fun z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ) =>
      (U z.1 z.2.1) ^ 2) μ :=
    ((hUm.comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))).pow_const 2).aestronglyMeasurable
  have hk : AEStronglyMeasurable (fun z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ) =>
      (V z.1 z.2.2) ^ 2) μ :=
    ((hVm.comp (measurable_fst.prodMk (measurable_snd.comp measurable_snd))).pow_const 2).aestronglyMeasurable
  have hprod := hind2.integral_fun_mul_eq_mul_integral hq hk
  simp only [Function.comp_def] at hprod
  have I2' : ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ), (U z.1 z.2.1) ^ 2 ∂μ = kq ^ 2 * α := by
    simpa using I2
  have I3' : ∫ z : ℝ × (Fin d → Fin n → ℝ) × (Fin d → Fin n → ℝ), (V z.1 z.2.2) ^ 2 ∂μ = kk ^ 2 * β := by
    simpa using I3
  rw [I1, I2', I3'] at hprod
  apply hne
  linarith

end TensorEngine
