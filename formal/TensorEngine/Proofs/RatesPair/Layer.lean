/- One layer for K inputs through the same weights, conditionally on the previous layers: the n rows
   (W_i ⬝ u_a)_a are iid N(0, G), G = (u_a ⬝ u_b)_ab, so the mean-square error of a row average of f is
   Var f(√G Z)/n + (E f(√G Z) − c)² exactly (`row_avg_exact`), and for f of at most quadratic growth (`PL1`) and
   c = E f(√S Z), S ≥ lam I, it is at most (varC0 + varC1 ‖G − S‖²_F)/n + meanC ‖G − S‖²_F (`layer_entry`). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Rates.PairLayer
import TensorEngine.Proofs.RatesPair.Couple
import TensorEngine.Proofs.RatesPair.Sqrt

open MeasureTheory ProbabilityTheory Matrix
open scoped MatrixOrder

noncomputable section

namespace TensorEngine.RatesPair

open Limits
open Programs (stdG coefOf)

variable {K : ℕ}

/-- The Gram matrix (u_a ⬝ u_b)_ab of K vectors in ℝ^d. -/
def gramM {d : ℕ} (u : Fin K → Fin d → ℝ) : Mat K := fun a b => ∑ j, u a j * u b j

lemma gramM_psd {d : ℕ} (u : Fin K → Fin d → ℝ) : (gramM u).PosSemidef := by
  have h : gramM u = Matrix.of u * (Matrix.of u)ᴴ := by
    ext a b
    simp [gramM, Matrix.mul_apply]
  rw [h]
  exact Matrix.posSemidef_self_mul_conjTranspose _

lemma coefOf_mulVecLin {m n : ℕ} (M : Matrix (Fin m) (Fin n) ℝ) (i : Fin m) (a : Fin n) :
    coefOf (Matrix.mulVecLin M) i a = M i a := by
  simp only [coefOf, Matrix.mulVecLin_apply, mulVec_single_one, Matrix.col_apply]

lemma map_rows {d : ℕ} (u : Fin K → Fin d → ℝ) :
    (stdG (Fin d)).map (fun w a => w ⬝ᵥ u a)
      = (stdK K).map (fun z => Matrix.mulVec (CFC.sqrt (gramM u)) z) := by
  let U : Matrix (Fin K) (Fin d) ℝ := Matrix.of u
  have e1 : (fun w : Fin d → ℝ => fun a => w ⬝ᵥ u a) = ⇑(Matrix.mulVecLin U) := by
    funext w a
    simp [U, Matrix.mulVecLin_apply, Matrix.mulVec, dotProduct, mul_comm]
  have e2 : (fun z : Fin K → ℝ => Matrix.mulVec (CFC.sqrt (gramM u)) z)
      = ⇑(Matrix.mulVecLin (CFC.sqrt (gramM u))) := by
    funext z
    simp [Matrix.mulVecLin_apply]
  rw [e1, e2, stdK_eq]
  refine map_eq_of_gram _ _ fun i j => ?_
  simp only [coefOf_mulVecLin]
  rw [rt_gram (gramM_psd u) i j]
  simp [U, gramM]

/-- **The Gaussian average does not depend on the factor**: for a positive semi-definite S and any C with
    C Cᵀ = S, E f(Y), Y ~ N(0, S), is the integral of f(C z) against the standard Gaussian (f continuous). -/
theorem gaussK_eq_factor {S : Mat K} (hS : S.PosSemidef) (C : Mat K) (hC : C * C.transpose = S)
    {f : (Fin K → ℝ) → ℝ} (hf : Continuous f) :
    gaussK S f = ∫ z, f (Matrix.mulVec C z) ∂(stdK K) := by
  have e1 : (fun z : Fin K → ℝ => Matrix.mulVec (CFC.sqrt S) z) = ⇑(Matrix.mulVecLin (CFC.sqrt S)) := by
    funext z
    simp [Matrix.mulVecLin_apply]
  have e2 : (fun z : Fin K → ℝ => Matrix.mulVec C z) = ⇑(Matrix.mulVecLin C) := by
    funext z
    simp [Matrix.mulVecLin_apply]
  have hmap : (stdK K).map (fun z => Matrix.mulVec (CFC.sqrt S) z)
      = (stdK K).map (fun z => Matrix.mulVec C z) := by
    rw [e1, e2, stdK_eq]
    refine map_eq_of_gram _ _ fun i j => ?_
    simp only [coefOf_mulVecLin]
    rw [rt_gram hS i j]
    have := congrFun (congrFun hC i) j
    simp only [Matrix.mul_apply, Matrix.transpose_apply] at this
    exact this.symm
  unfold gaussK
  rw [← integral_map (continuous_mulVec (CFC.sqrt S)).aemeasurable hf.aestronglyMeasurable, hmap,
    integral_map (continuous_mulVec C).aemeasurable hf.aestronglyMeasurable]

/-- **The exact mean-square error of a row average** (any d, any K): for the n rows of an n × d iid N(0, 1)
    matrix, E((1/n) Σ_i f(W_i ⬝ u_1, ..., W_i ⬝ u_K) − c)² = Var f(√G Z)/n + (E f(√G Z) − c)², G = gramM u. -/
theorem row_avg_exact {d n : ℕ} (hn : 0 < n) (u : Fin K → Fin d → ℝ) {f : (Fin K → ℝ) → ℝ}
    (hc : Continuous f)
    (hL2 : MemLp (fun z => f (Matrix.mulVec (CFC.sqrt (gramM u)) z)) 2 (stdK K)) (c : ℝ) :
    ∫⁻ W, ENNReal.ofReal (((∑ i, f (fun a => W i ⬝ᵥ u a)) / n - c) ^ 2) ∂(weightLaw n d)
      = ENNReal.ofReal (Var[fun z => f (Matrix.mulVec (CFC.sqrt (gramM u)) z); stdK K] / n
          + (gaussK (gramM u) f - c) ^ 2) := by
  set R := CFC.sqrt (gramM u) with hR
  set h : (Fin K → ℝ) → ℝ := fun z => f (Matrix.mulVec R z) with hh
  have hhm : Measurable h := (hc.comp (continuous_mulVec R)).measurable
  set ν : Measure ℝ := (stdK K).map h with hνdef
  have hνp : IsProbabilityMeasure ν := inferInstance
  set p : (Fin d → ℝ) → (Fin K → ℝ) := fun w a => w ⬝ᵥ u a with hp
  have hpm : Measurable p := measurable_pi_iff.mpr fun a => Rates.measurable_dot (u a)
  set g : (Fin d → ℝ) → ℝ := fun w => f (p w) with hg
  have hgm : Measurable g := hc.measurable.comp hpm
  have hν : (stdG (Fin d)).map g = ν := by
    have : g = f ∘ p := rfl
    rw [this, ← Measure.map_map hc.measurable hpm, hp, map_rows u,
      Measure.map_map hc.measurable (continuous_mulVec R).measurable]
    rfl
  have hW : (weightLaw n d).map (fun W i => g (W i)) = Measure.pi fun _ : Fin n => ν := by
    have h' := Measure.pi_map_pi (μ := fun _ : Fin n => stdG (Fin d)) (f := fun _ => g)
      (fun _ => hgm.aemeasurable)
    rw [hν] at h'
    exact h'
  have hFm : Measurable fun y : Fin n → ℝ => ENNReal.ofReal (((∑ i, y i) / n - c) ^ 2) :=
    ENNReal.measurable_ofReal.comp ((((Finset.measurable_sum _ fun i _ =>
      measurable_pi_apply i).div_const _).sub_const _).pow_const 2)
  have hWm : Measurable fun W : Fin n → Fin d → ℝ => fun i => g (W i) := by
    rw [measurable_pi_iff]
    exact fun i => hgm.comp (measurable_pi_apply i)
  have hmem : MemLp (fun t : ℝ => t) 2 ν :=
    (memLp_map_measure_iff aestronglyMeasurable_id hhm.aemeasurable).mpr hL2
  have hL := lintegral_map hFm hWm (μ := weightLaw n d)
  rw [hW, Rates.pi_avg_sq_dev ν hmem hn c] at hL
  rw [show (fun W : Fin n → Fin d → ℝ => ENNReal.ofReal (((∑ i, f (fun a => W i ⬝ᵥ u a)) / n - c) ^ 2))
      = fun W => ENNReal.ofReal (((∑ i, g (W i)) / n - c) ^ 2) from rfl, ← hL]
  congr 2
  · have := variance_id_map (μ := stdK K) hhm.aemeasurable
    exact congrArg (· / (n : ℝ)) this
  · have hI : ∫ x, x ∂ν = gaussK (gramM u) f :=
      integral_map (f := fun x : ℝ => x) (μ := stdK K) hhm.aemeasurable aestronglyMeasurable_id
    rw [hI]

/-! ### The limit data -/

lemma trK_pos {S : Mat K} (hK : 0 < K) {lam : ℝ} (hlam : 0 < lam)
    (hq : ∀ v, lam * ∑ a, v a ^ 2 ≤ quad S v) : 0 < trK S := by
  have h : ∀ a, lam ≤ S a a := by
    intro a
    have := hq (Pi.single a 1)
    simpa [quad, Pi.single_apply] using this
  have : (K : ℝ) * lam ≤ trK S := by
    unfold trK
    calc (K : ℝ) * lam = ∑ _a : Fin K, lam := by simp
      _ ≤ ∑ a, S a a := Finset.sum_le_sum fun a _ => h a
  have hK' : (0 : ℝ) < K := by exact_mod_cast hK
  exact lt_of_lt_of_le (by positivity) this

lemma sq_add_le_two (x y : ℝ) : (x + y) ^ 2 ≤ 2 * x ^ 2 + 2 * y ^ 2 := by nlinarith [sq_nonneg (x - y)]

set_option maxHeartbeats 2000000 in
/-- **One layer, entry class.** G = gramM u the Gram matrix of the (scaled) layer inputs, S the limit covariance
    (positive semi-definite, S ≥ lam I), f of at most quadratic growth: the mean-square error of the row average
    of f against E f(√S Z) is at most (varC0 + varC1 ‖G − S‖²_F)/n + meanC ‖G − S‖²_F. -/
theorem layer_entry {d n : ℕ} (hn : 0 < n) (hK : 0 < K) (u : Fin K → Fin d → ℝ) {f : (Fin K → ℝ) → ℝ}
    {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) (h : PL1 f A B) (hc : Continuous f) {S : Mat K}
    (hS : S.PosSemidef) {lam : ℝ} (hlam : 0 < lam) (hq : ∀ v, lam * ∑ a, v a ^ 2 ≤ quad S v) :
    ∫⁻ W, ENNReal.ofReal (((∑ i, f (fun a => W i ⬝ᵥ u a)) / n - gaussK S f) ^ 2) ∂(weightLaw n d)
      ≤ ENNReal.ofReal ((varC0 A B K (trK S) + varC1 A B K (trK S) * fro2 (gramM u - S)) / n
          + meanC A B K (trK S) lam * fro2 (gramM u - S)) := by
  set G := gramM u with hGdef
  have hG := gramM_psd u
  rw [row_avg_exact hn u hc (memLp_comp hA hB h hc _) (gaussK S f)]
  refine ENNReal.ofReal_le_ofReal ?_
  set δ2 := fro2 (G - S) with hδ2
  have hδ0 : 0 ≤ δ2 := fro2_nonneg _
  have htS := trK_pos hK hlam hq
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hnpos : (0 : ℝ) < n := by exact_mod_cast hn
  have htG0 : 0 ≤ trK G := by rw [← fro2_rt hG]; exact fro2_nonneg _
  -- trace bounds
  have htr := trace_diff_sq_le G S
  set e := trK G - trK S with he
  have he2 : e ^ 2 ≤ K * δ2 := htr
  have hTa : trK G ≤ 3 / 2 * trK S + K * δ2 / (2 * trK S) := by
    have h1 : e ≤ trK S / 2 + e ^ 2 / (2 * trK S) := by
      rw [← sub_nonneg]
      have : trK S / 2 + e ^ 2 / (2 * trK S) - e = (e - trK S) ^ 2 / (2 * trK S) := by
        field_simp
        ring
      rw [this]
      positivity
    have h2 : e ^ 2 / (2 * trK S) ≤ K * δ2 / (2 * trK S) := div_le_div_of_nonneg_right he2 (by positivity)
    have : trK G = trK S + e := by rw [he]; ring
    rw [this]
    linarith
  have hTb : trK G ^ 2 ≤ 2 * trK S ^ 2 + 2 * K * δ2 := by
    have h1 : trK G = trK S + e := by rw [he]; ring
    rw [h1]
    have h2 := sq_add_le_two (trK S) e
    linarith
  -- variance
  have hvar := pl1_var hA hB h hc (CFC.sqrt G)
  have hg1 : l1sum (CFC.sqrt G) ^ 2 ≤ K ^ 2 * trK G := by
    have := l1sum_sq_le (CFC.sqrt G)
    rwa [fro2_rt hG] at this
  have hg1' : l1sum (CFC.sqrt G) ^ 4 ≤ K ^ 4 * trK G ^ 2 := by
    calc l1sum (CFC.sqrt G) ^ 4 = (l1sum (CFC.sqrt G) ^ 2) ^ 2 := by ring
      _ ≤ (K ^ 2 * trK G) ^ 2 := pow_le_pow_left₀ (by positivity) hg1 2
      _ = K ^ 4 * trK G ^ 2 := by ring
  have hvar' : Var[fun z => f (Matrix.mulVec (CFC.sqrt G) z); stdK K]
      ≤ varC0 A B K (trK S) + varC1 A B K (trK S) * δ2 := by
    refine hvar.trans ?_
    have a1 : 2 * A ^ 2 * l1sum (CFC.sqrt G) ^ 2 ≤ 2 * A ^ 2 * (K ^ 2 * trK G) :=
      mul_le_mul_of_nonneg_left hg1 (by positivity)
    have a2 : 6 * B ^ 2 * l1sum (CFC.sqrt G) ^ 4 ≤ 6 * B ^ 2 * (K ^ 4 * trK G ^ 2) :=
      mul_le_mul_of_nonneg_left hg1' (by positivity)
    have a3 : 2 * A ^ 2 * (K ^ 2 * trK G)
        ≤ 2 * A ^ 2 * (K ^ 2 * (3 / 2 * trK S + K * δ2 / (2 * trK S))) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hTa (by positivity)) (by positivity)
    have a4 : 6 * B ^ 2 * (K ^ 4 * trK G ^ 2)
        ≤ 6 * B ^ 2 * (K ^ 4 * (2 * trK S ^ 2 + 2 * K * δ2)) :=
      mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hTb (by positivity)) (by positivity)
    have e1 : 2 * A ^ 2 * (K ^ 2 * (3 / 2 * trK S + K * δ2 / (2 * trK S)))
        + 6 * B ^ 2 * (K ^ 4 * (2 * trK S ^ 2 + 2 * K * δ2))
        = varC0 A B K (trK S) + varC1 A B K (trK S) * δ2 := by
      unfold varC0 varC1
      field_simp
      ring
    linarith
  -- mean
  have hmean : (gaussK G f - gaussK S f) ^ 2 ≤ meanC A B K (trK S) lam * δ2 := by
    have hd := pl1_diff hA hB h hc (CFC.sqrt G) (CFC.sqrt S)
    set X := CFC.sqrt G - CFC.sqrt S with hX
    set ε := Real.sqrt (fro2 X) with hε
    have hx1 : l1sum X ≤ K * ε := l1sum_le X
    have hs1 : l1sum (CFC.sqrt S) ≤ K * Real.sqrt (trK S) := by
      have := l1sum_le (CFC.sqrt S)
      rwa [fro2_rt hS] at this
    have hε0 : 0 ≤ ε := Real.sqrt_nonneg _
    have hε2 : ε ^ 2 = fro2 X := Real.sq_sqrt (fro2_nonneg X)
    have hε2a : fro2 X ≤ δ2 / lam := rt_perturb_lin hS hG hlam hq
    have hε2b : fro2 X ≤ cStar K (trK S) lam * Real.sqrt δ2 := rt_perturb_sqrt hS hG hlam hq
    have hcs0 : 0 ≤ cStar K (trK S) lam := by unfold cStar; positivity
    set a := A + 2 * B * K * Real.sqrt (trK S) with ha
    have ha0 : 0 ≤ a := by positivity
    have hDle : |gaussK G f - gaussK S f| ≤ a * (K * ε) + B * (K * ε) ^ 2 := by
      refine hd.trans ?_
      have hl1 := l1sum_nonneg X
      have hl2 := l1sum_nonneg (CFC.sqrt S)
      have h1 : (A + 2 * B * l1sum (CFC.sqrt S)) ≤ a := by
        rw [ha]
        have : B * l1sum (CFC.sqrt S) ≤ B * (K * Real.sqrt (trK S)) :=
          mul_le_mul_of_nonneg_left hs1 hB
        linarith
      have h2 : (A + 2 * B * l1sum (CFC.sqrt S)) * l1sum X ≤ a * (K * ε) :=
        mul_le_mul h1 hx1 hl1 ha0
      have h3 : B * l1sum X ^ 2 ≤ B * (K * ε) ^ 2 :=
        mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hl1 hx1 2) hB
      linarith
    have hD2 : (gaussK G f - gaussK S f) ^ 2 ≤ (a * (K * ε) + B * (K * ε) ^ 2) ^ 2 := by
      rw [← sq_abs]
      exact pow_le_pow_left₀ (abs_nonneg _) hDle 2
    have hsq : (a * (K * ε) + B * (K * ε) ^ 2) ^ 2
        ≤ 2 * (a * (K * ε)) ^ 2 + 2 * (B * (K * ε) ^ 2) ^ 2 := sq_add_le_two _ _
    have hε4 : (fro2 X) ^ 2 ≤ cStar K (trK S) lam ^ 2 * δ2 := by
      calc (fro2 X) ^ 2 ≤ (cStar K (trK S) lam * Real.sqrt δ2) ^ 2 :=
            pow_le_pow_left₀ (fro2_nonneg X) hε2b 2
        _ = cStar K (trK S) lam ^ 2 * δ2 := by rw [mul_pow, Real.sq_sqrt hδ0]
    have t1 : 2 * (a * (K * ε)) ^ 2 ≤ 2 * a ^ 2 * K ^ 2 / lam * δ2 := by
      have : 2 * (a * (K * ε)) ^ 2 = 2 * a ^ 2 * K ^ 2 * fro2 X := by
        rw [mul_pow, mul_pow, hε2]
        ring
      rw [this, div_mul_eq_mul_div, le_div_iff₀ hlam]
      have h' : fro2 X * lam ≤ δ2 := by rwa [le_div_iff₀ hlam] at hε2a
      have h'' := mul_le_mul_of_nonneg_left h' (by positivity : (0 : ℝ) ≤ 2 * a ^ 2 * K ^ 2)
      linarith
    have t2 : 2 * (B * (K * ε) ^ 2) ^ 2 ≤ 2 * B ^ 2 * K ^ 4 * cStar K (trK S) lam ^ 2 * δ2 := by
      have : 2 * (B * (K * ε) ^ 2) ^ 2 = 2 * B ^ 2 * K ^ 4 * (fro2 X) ^ 2 := by
        have : (K * ε) ^ 2 = K ^ 2 * fro2 X := by rw [mul_pow, hε2]
        rw [mul_pow, this]
        ring
      rw [this]
      have h'' := mul_le_mul_of_nonneg_left hε4 (by positivity : (0 : ℝ) ≤ 2 * B ^ 2 * K ^ 4)
      linarith
    have e1 : meanC A B K (trK S) lam * δ2
        = 2 * a ^ 2 * K ^ 2 / lam * δ2 + 2 * B ^ 2 * K ^ 4 * cStar K (trK S) lam ^ 2 * δ2 := by
      unfold meanC
      rw [ha]
      ring
    rw [e1]
    show (gaussK G f - gaussK S f) ^ 2 ≤ _
    linarith
  have hv := div_le_div_of_nonneg_right hvar' hnpos.le
  show Var[fun z => f (Matrix.mulVec (CFC.sqrt G) z); stdK K] / n + (gaussK G f - gaussK S f) ^ 2 ≤ _
  linarith

end TensorEngine.RatesPair
