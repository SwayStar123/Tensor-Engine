/- Outer nonlinearities (Tensor Programs IVb): a uniform conditional law of large numbers.

   **`Outer.outer_lln`.** Setting (program-independent; plugs into the master theorems):
   * width n, sample space `Idx M n → ℝ` with law `matsLaw M n` (M independent n × n Gaussian matrices);
   * rows R n Ws : Fin n → (Fin K → ℝ), any width-indexed random array (e.g. the G-vars and moments of a program,
     `GenX.gvarsT … n K Ws`, possibly passed through a coordinate selection);
   * a limit law written as ν.map Φ: a measure ν on a measurable space and a map Φ : Ω → ℝ^K with
     (hΦ)   Φ is a.e.-measurable for ν,
     (hmom) ξ ↦ (1 + ‖Φ ξ‖)² is ν-integrable (finite second moment of the limit rows);
     for a master-theorem limit, ν = N(0, I_D) (`stdPi D`) and Φ the limit row map: `gauss_row_regular` derives
     (hΦ) and (hmom) from every coordinate of Φ being pseudo-Lipschitz (`outer_lln_gauss_pl`);
   * (hR) the law of large numbers the master theorems provide, restricted to degree 1: for every f
     pseudo-Lipschitz of degree 1 (any constant; `Limits.PseudoLipschitz f L 1`, sup norm),
     (1/n) Σ_i f(R_i) − ∫ f(Φ ξ) dν → 0 in probability (matsLaw-measure of {ε ≤ |…|} → 0 for every ε > 0).
     Degree 1 is what the stability transfer lemmas give for executed rows, and every such f ∘ Φ is integrable
     under (hmom) (|f| ≤ C (1 + ‖·‖)²). The proof only uses f = Q(u, ·) for finitely many u and f = (1 + ‖·‖)²;
   * an outer nonlinearity Q in the class `Regular Q B L` (file `Regular.lean`): |Q(u, w)| ≤ B (1 + ‖w‖)²,
     |Q(u, w) − Q(u', w)| ≤ L ‖u − u'‖ (1 + ‖w‖)², and each Q(u, ·) pseudo-Lipschitz of degree 1. Adam's
     accumulated update acting on a vector is in the class (`elementwise_form_regular`, transposed
     `elementwise_form_regular_T`).
   Conclusion: with y_i = (1/n) Σ_j Q(R_i, R_j) and F = `outerLim ν Φ Q` (F(u) = ∫ Q(u, Φ ξ) dν),
     ms(y − F ∘ R) = (1/n) Σ_i (y_i − F(R_i))² → 0 in probability (`Stab.MsToZero`).
   F is bounded and globally Lipschitz (`outerLim_abs_le`, `outerLim_pl`: pseudo-Lipschitz of degree 0 with
   constant L ∫ (1 + ‖Φ‖)² dν), so F ∘ g is pseudo-Lipschitz for every coordinatewise pseudo-Lipschitz g
   (`pl_comp_lip`): a valid program nonlinearity. Deterministic row bound (every n, every i; `outer_row_bound`):
   |y_i| ≤ B A and |y_i − F(R_i)| ≤ B (A + Ω̄), A = (1/n) Σ_j (1 + ‖R_j‖)², Ω̄ = ∫ (1 + ‖Φ‖)² dν.

   Uses: the forward action of Adam's update ΔW_ij = (η/n) U(a_i ⊙ b_j) on v (outer index i, summed j); the
   transposed action (ΔWᵀ v)_j = (1/n) Σ_i U(a_i ⊙ b_j) v_i is the same theorem with Q(u, w) = U(w_a ⊙ u_b) · w_c
   (`elementwise_form_regular_T`). Rows of the outer and summed index from different column blocks
   of one array: Q reads the coordinates it needs from the full row (the coordinate selections in
   `elementwise_form_regular`), so this is the same theorem.

   Proof: deterministic bound (`ms_bound`) + a finite δ-net of the ball ‖u‖ ≤ ρ (compactness) + union bound.
   For ‖R_i‖ ≤ ρ, |y_i − F(R_i)| ≤ max_net |G − F| + L δ (A + Ω̄), with G(u) = (1/n) Σ_j Q(u, R_j),
   A = (1/n) Σ_j (1 + ‖R_j‖)², Ω̄ = ∫ (1 + ‖Φ‖)² dν; for ‖R_i‖ > ρ, |y_i − F(R_i)| ≤ B (A + Ω̄) and
   1 ≤ (1 + ‖R_i‖)² / (1 + ρ)² (Markov). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Outer.Regular
import TensorEngine.Proofs.Programs.Stein

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

variable {K : ℕ}

/-! ### Deterministic bounds -/

/-- |G(u) − G(u')| ≤ L ‖u − u'‖ A for G(u) = (1/n) Σ_j Q(u, R_j), A = (1/n) Σ_j (1 + ‖R_j‖)². -/
lemma avg_sub_le {n : ℕ} (Rs : Fin n → Fin K → ℝ) {Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} {L : ℝ}
    (hL : ∀ u u' w, |Q u w - Q u' w| ≤ L * ‖u - u'‖ * (1 + ‖w‖) ^ 2) (u u' : Fin K → ℝ) :
    |(∑ j, Q u (Rs j)) / n - (∑ j, Q u' (Rs j)) / n|
      ≤ L * ‖u - u'‖ * ((∑ j, (1 + ‖Rs j‖) ^ 2) / n) := by
  rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, Nat.abs_cast, ← mul_div_assoc, Finset.mul_sum]
  gcongr
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hL u u' (Rs j))

/-- |G(u)| ≤ B A. -/
lemma avg_abs_le {n : ℕ} (Rs : Fin n → Fin K → ℝ) {Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} {B : ℝ}
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2) (u : Fin K → ℝ) :
    |(∑ j, Q u (Rs j)) / n| ≤ B * ((∑ j, (1 + ‖Rs j‖) ^ 2) / n) := by
  rw [abs_div, Nat.abs_cast, ← mul_div_assoc, Finset.mul_sum]
  gcongr
  exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hB u (Rs j))

/-- The deterministic core: on the event that G is within η of F on a finite δ-net T of the ball ‖u‖ ≤ ρ and
    A ≤ Ω̄ + 1, the mean square of y − F ∘ R is at most (η + L δ (2Ω̄ + 1))² + (B (2Ω̄ + 1))² (Ω̄ + 1) / (1 + ρ)². -/
lemma ms_bound {n : ℕ} (Rs : Fin n → Fin K → ℝ) (Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) (F : (Fin K → ℝ) → ℝ)
    {B L Ωb ρ δ η : ℝ} (hB0 : 0 ≤ B) (hL0 : 0 ≤ L) (hΩ0 : 0 ≤ Ωb) (hρ : 0 ≤ ρ)
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2)
    (hL : ∀ u u' w, |Q u w - Q u' w| ≤ L * ‖u - u'‖ * (1 + ‖w‖) ^ 2)
    (hFB : ∀ u, |F u| ≤ B * Ωb) (hFL : ∀ u u', |F u - F u'| ≤ L * ‖u - u'‖ * Ωb)
    (T : Finset (Fin K → ℝ)) (hcov : Metric.closedBall 0 ρ ⊆ ⋃ t ∈ T, Metric.ball t δ)
    (hT : ∀ t ∈ T, |(∑ j, Q t (Rs j)) / n - F t| < η)
    (hA : (∑ j, (1 + ‖Rs j‖) ^ 2) / n ≤ Ωb + 1) :
    Stab.ms (fun i => (∑ j, Q (Rs i) (Rs j)) / n - F (Rs i))
      ≤ (η + L * δ * (2 * Ωb + 1)) ^ 2 + (B * (2 * Ωb + 1)) ^ 2 * (Ωb + 1) / (1 + ρ) ^ 2 := by
  set A : ℝ := (∑ j, (1 + ‖Rs j‖) ^ 2) / n with hAdef
  set e1 := η + L * δ * (2 * Ωb + 1) with he1
  set e2 := B * (2 * Ωb + 1) with he2
  have hA0 : 0 ≤ A := by positivity
  have hpos : 0 < (1 + ρ) ^ 2 := by positivity
  have hrow : ∀ i, ((∑ j, Q (Rs i) (Rs j)) / n - F (Rs i)) ^ 2
      ≤ e1 ^ 2 + e2 ^ 2 / (1 + ρ) ^ 2 * (1 + ‖Rs i‖) ^ 2 := by
    intro i
    have hnn : 0 ≤ e2 ^ 2 / (1 + ρ) ^ 2 * (1 + ‖Rs i‖) ^ 2 := by positivity
    by_cases hi : ‖Rs i‖ ≤ ρ
    · have hmem : Rs i ∈ Metric.closedBall (0 : Fin K → ℝ) ρ := mem_closedBall_zero_iff.2 hi
      have hc := hcov hmem
      simp only [Set.mem_iUnion] at hc
      obtain ⟨t, ht, hdist⟩ := hc
      rw [Metric.mem_ball, dist_eq_norm] at hdist
      have h1 := avg_sub_le Rs hL (Rs i) t
      have h2 := hT t ht
      have h3 := hFL t (Rs i)
      rw [norm_sub_rev t (Rs i)] at h3
      have hx := hdist.le
      have hxn := norm_nonneg (Rs i - t)
      have hb1 : L * ‖Rs i - t‖ * A ≤ L * δ * (Ωb + 1) :=
        mul_le_mul (mul_le_mul_of_nonneg_left hx hL0) hA hA0 (mul_nonneg hL0 (hxn.trans hx))
      have hb2 : L * ‖Rs i - t‖ * Ωb ≤ L * δ * Ωb :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hx hL0) hΩ0
      have hd : |(∑ j, Q (Rs i) (Rs j)) / n - F (Rs i)| ≤ e1 := by
        calc _ ≤ |(∑ j, Q (Rs i) (Rs j)) / n - (∑ j, Q t (Rs j)) / n|
              + |(∑ j, Q t (Rs j)) / n - F (Rs i)| := abs_sub_le _ _ _
          _ ≤ |(∑ j, Q (Rs i) (Rs j)) / n - (∑ j, Q t (Rs j)) / n|
              + (|(∑ j, Q t (Rs j)) / n - F t| + |F t - F (Rs i)|) := by gcongr; exact abs_sub_le _ _ _
          _ ≤ e1 := by rw [he1]; linarith
      have := pow_le_pow_left₀ (abs_nonneg _) hd 2
      rw [sq_abs] at this
      linarith
    · push Not at hi
      have hG := avg_abs_le Rs hB (Rs i)
      have hF := hFB (Rs i)
      have hd : |(∑ j, Q (Rs i) (Rs j)) / n - F (Rs i)| ≤ e2 := by
        have h := abs_sub_le ((∑ j, Q (Rs i) (Rs j)) / n) 0 (F (Rs i))
        rw [sub_zero, zero_sub, abs_neg] at h
        have : B * A ≤ B * (Ωb + 1) := mul_le_mul_of_nonneg_left hA hB0
        rw [he2]; linarith
      have hsq := pow_le_pow_left₀ (abs_nonneg _) hd 2
      rw [sq_abs] at hsq
      have hratio : e2 ^ 2 ≤ e2 ^ 2 / (1 + ρ) ^ 2 * (1 + ‖Rs i‖) ^ 2 := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hpos]
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith) 2) (sq_nonneg _)
      nlinarith [sq_nonneg e1]
  have hrhs : 0 ≤ e1 ^ 2 + e2 ^ 2 * (Ωb + 1) / (1 + ρ) ^ 2 := by
    have : 0 ≤ e2 ^ 2 * (Ωb + 1) / (1 + ρ) ^ 2 :=
      div_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) hpos.le
    linarith [sq_nonneg e1]
  unfold Stab.ms
  rcases Nat.eq_zero_or_pos n with hn | hn
  · have h0 : (n : ℝ) = 0 := by exact_mod_cast hn
    rw [h0, div_zero]
    exact hrhs
  have hnR : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [div_le_iff₀ hnR]
  have hsumA : ∑ j, (1 + ‖Rs j‖) ^ 2 = A * n := by rw [hAdef, div_mul_cancel₀ _ hnR.ne']
  calc ∑ i, ((∑ j, Q (Rs i) (Rs j)) / n - F (Rs i)) ^ 2
        ≤ ∑ i, (e1 ^ 2 + e2 ^ 2 / (1 + ρ) ^ 2 * (1 + ‖Rs i‖) ^ 2) := Finset.sum_le_sum fun i _ => hrow i
    _ = n * e1 ^ 2 + e2 ^ 2 / (1 + ρ) ^ 2 * (A * n) := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, hsumA]
        simp
    _ ≤ n * e1 ^ 2 + e2 ^ 2 / (1 + ρ) ^ 2 * ((Ωb + 1) * n) := by gcongr
    _ = (e1 ^ 2 + e2 ^ 2 * (Ωb + 1) / (1 + ρ) ^ 2) * n := by ring

/-! ### The uniform conditional law of large numbers -/

/-- **Outer nonlinearity LLN (Tensor Programs IVb).** Rows R n Ws : Fin n → ℝ^K of a width-indexed random
    array on the program probability space whose pseudo-Lipschitz averages converge in probability to their
    integrals under ν.map Φ (hR), Φ a.e.-measurable with ∫ (1 + ‖Φ‖)² dν < ∞, and Q a regular outer nonlinearity
    (`Regular Q B L`). Then y_i = (1/n) Σ_j Q(R_i, R_j) is close in mean square to F(R_i), F = `outerLim ν Φ Q`:
    (1/n) Σ_i (y_i − F(R_i))² → 0 in probability. -/
theorem outer_lln {M : ℕ} {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Φ : Ω → Fin K → ℝ)
    (hΦ : AEMeasurable Φ ν) (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν)
    (R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hR : ∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ), PseudoLipschitz f Lf 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (R n Ws i)) / n - ∫ ξ, f (Φ ξ) ∂ν|})
        atTop (nhds 0))
    (Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) {B L : ℝ} (hQ : Regular Q B L) :
    Stab.MsToZero (fun n Ws i => (∑ j, Q (R n Ws i) (R n Ws j)) / n - outerLim ν Φ Q (R n Ws i)) := by
  obtain ⟨hB, hL, hPL⟩ := hQ
  set L₀ := max L 0 with hL₀def
  have hL0 : 0 ≤ L₀ := le_max_right _ _
  have hL' : ∀ u u' w, |Q u w - Q u' w| ≤ L₀ * ‖u - u'‖ * (1 + ‖w‖) ^ 2 := fun u u' w => by
    have h1 := hL u u' w
    have h2 : 0 ≤ ‖u - u'‖ * (1 + ‖w‖) ^ 2 := by positivity
    have h3 : L ≤ L₀ := le_max_left _ _
    nlinarith
  have hB0 : 0 ≤ B := by
    have h := hB 0 0
    simp only [norm_zero, add_zero, one_pow, mul_one] at h
    exact (abs_nonneg _).trans h
  set Ωb := ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν with hΩdef
  have hΩ0 : 0 ≤ Ωb := integral_nonneg fun _ => by positivity
  have hFB : ∀ u, |outerLim ν Φ Q u| ≤ B * Ωb := outerLim_abs_le ν Φ hmom hB
  have hFL : ∀ u u', |outerLim ν Φ Q u - outerLim ν Φ Q u'| ≤ L₀ * ‖u - u'‖ * Ωb :=
    outerLim_sub_le ν Φ hΦ hmom hB hL' hPL
  intro ε hε
  -- the radius ρ: the rows outside the ball contribute at most ε/4
  set c2 := (B * (2 * Ωb + 1)) ^ 2 * (Ωb + 1) with hc2def
  have hc2 : 0 ≤ c2 := mul_nonneg (sq_nonneg _) (by linarith)
  set ρ := 4 * c2 / ε with hρdef
  have hρ : 0 ≤ ρ := div_nonneg (by linarith) hε.le
  have hερ : ε * ρ = 4 * c2 := by rw [hρdef]; field_simp
  have htail : c2 / (1 + ρ) ^ 2 ≤ ε / 4 := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith [mul_nonneg hε.le hρ, mul_nonneg hε.le (sq_nonneg ρ)]
  -- the net accuracy η = s and mesh δ: the rows inside the ball contribute at most ε/4
  set s := min 1 (ε / 16) with hsdef
  have hs0 : 0 < s := lt_min one_pos (by positivity)
  have hs1 : s ≤ 1 := min_le_left _ _
  have hs2 : s ≤ ε / 16 := min_le_right _ _
  have hden : 0 < L₀ * (2 * Ωb + 1) + 1 := by
    have : 0 ≤ L₀ * (2 * Ωb + 1) := mul_nonneg hL0 (by linarith)
    linarith
  set δ := s / (L₀ * (2 * Ωb + 1) + 1) with hδdef
  have hδ : 0 < δ := div_pos hs0 hden
  have hδL : L₀ * δ * (2 * Ωb + 1) ≤ s := by
    have heq : L₀ * δ * (2 * Ωb + 1) = s * (L₀ * (2 * Ωb + 1)) / (L₀ * (2 * Ωb + 1) + 1) := by
      rw [hδdef]; ring
    rw [heq, div_le_iff₀ hden]
    nlinarith
  have he1 : (s + L₀ * δ * (2 * Ωb + 1)) ^ 2 ≤ ε / 4 := by
    have h0 : 0 ≤ L₀ * δ * (2 * Ωb + 1) := mul_nonneg (mul_nonneg hL0 hδ.le) (by linarith)
    have h1 : (s + L₀ * δ * (2 * Ωb + 1)) ^ 2 ≤ (2 * s) ^ 2 :=
      pow_le_pow_left₀ (by linarith) (by linarith) 2
    nlinarith
  -- a finite δ-net of the ball ‖u‖ ≤ ρ
  obtain ⟨T, -, hcov⟩ := (isCompact_closedBall (0 : Fin K → ℝ) ρ).elim_nhds_subcover
    (fun x => Metric.ball x δ) (fun x _ => Metric.ball_mem_nhds x hδ)
  -- the bad event is contained in the union of the net's bad events and the moment's bad event
  have hsub : ∀ n, {Ws : Idx M n → ℝ | ε ≤ Stab.ms (fun i => (∑ j, Q (R n Ws i) (R n Ws j)) / n
        - outerLim ν Φ Q (R n Ws i))}
      ⊆ (⋃ t ∈ T, {Ws | s ≤ |(∑ i, Q t (R n Ws i)) / n - ∫ ξ, Q t (Φ ξ) ∂ν|})
        ∪ {Ws | (1 : ℝ) ≤ |(∑ i, (1 + ‖R n Ws i‖) ^ 2) / (n : ℝ) - ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν|} := by
    intro n Ws hWs
    by_contra hnot
    simp only [Set.mem_union, Set.mem_iUnion, Set.mem_ofPred_eq, not_or, not_exists, not_le] at hnot
    obtain ⟨hT, hA⟩ := hnot
    have hbd := ms_bound (R n Ws) Q (outerLim ν Φ Q) hB0 hL0 hΩ0 hρ hB hL' hFB hFL T hcov
      (fun t ht => hT t ht) (by linarith [(abs_lt.1 hA).2])
    have hlt : Stab.ms (fun i => (∑ j, Q (R n Ws i) (R n Ws j)) / n - outerLim ν Φ Q (R n Ws i)) < ε := by
      refine hbd.trans_lt ?_
      have : (B * (2 * Ωb + 1)) ^ 2 * (Ωb + 1) / (1 + ρ) ^ 2 = c2 / (1 + ρ) ^ 2 := by rw [hc2def]
      rw [this]
      linarith
    exact absurd hWs (not_le.2 hlt)
  have hnet : ∀ t ∈ T, Tendsto (fun n => matsLaw M n
      {Ws | s ≤ |(∑ i, Q t (R n Ws i)) / n - ∫ ξ, Q t (Φ ξ) ∂ν|}) atTop (nhds 0) := by
    intro t _
    obtain ⟨Lt, hpt⟩ := hPL t
    exact hR (Q t) Lt hpt s hs0
  have hmomc := hR (fun w => (1 + ‖w‖) ^ 2) 2 pl_wt 1 one_pos
  have hsum := (tendsto_finsetSum T hnet).add hmomc
  simp only [Finset.sum_const_zero, add_zero] at hsum
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hsum (fun n => zero_le)
    (fun n => ?_)
  exact (measure_mono (hsub n)).trans ((measure_union_le _ _).trans
    (add_le_add_left (measure_biUnion_finset_le T _) _))

/-- A continuous, polynomially bounded map of a standard Gaussian has a finite second moment. -/
lemma integrable_moment_of_growth {D : ℕ} (Φ : (Fin D → ℝ) → Fin K → ℝ) (hΦc : Continuous Φ) {C : ℝ}
    {q : ℕ} (hΦg : ∀ ξ, ‖Φ ξ‖ ≤ C * (1 + ‖ξ‖) ^ q) :
    Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi D) := by
  refine integrable_stdPi_of_growth (by fun_prop) (C := (1 + |C|) ^ 2) (r := 2 * q) fun ξ => ?_
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ q := one_le_pow₀ (by linarith [norm_nonneg ξ])
  have h2 : 1 + ‖Φ ξ‖ ≤ (1 + |C|) * (1 + ‖ξ‖) ^ q := by
    have := hΦg ξ
    have h3 : C * (1 + ‖ξ‖) ^ q ≤ |C| * (1 + ‖ξ‖) ^ q :=
      mul_le_mul_of_nonneg_right (le_abs_self C) (by linarith)
    nlinarith [abs_nonneg C]
  rw [abs_of_nonneg (by positivity), pow_mul', ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) h2 2

/-- A Gaussian limit row map with pseudo-Lipschitz coordinates is continuous with a finite second moment. -/
lemma gauss_row_regular {D : ℕ} (Φ : (Fin D → ℝ) → Fin K → ℝ)
    (hΦ : ∀ k, ∃ (LΦ : ℝ) (pΦ : ℕ), PseudoLipschitz (fun ξ => Φ ξ k) LΦ pΦ) :
    Continuous Φ ∧ Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi D) := by
  choose LΦ pΦ hpl using hΦ
  have hc : Continuous Φ := continuous_pi fun k => (hpl k).continuous
  refine ⟨hc, integrable_moment_of_growth Φ hc (C := ∑ k, (|Φ 0 k| + |LΦ k|)) (q := ∑ k, (pΦ k + 1)) fun ξ => ?_⟩
  have h1 : 1 ≤ 1 + ‖ξ‖ := by linarith [norm_nonneg ξ]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun k => ?_
  rw [Real.norm_eq_abs]
  refine ((hpl k).growth ξ).trans ?_
  gcongr
  · exact Finset.single_le_sum (f := fun k => |Φ 0 k| + |LΦ k|) (fun _ _ => by positivity) (Finset.mem_univ k)
  · exact Finset.single_le_sum (f := fun k => pΦ k + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ k)

/-- `outer_lln` for a master-theorem limit whose row map Φ has pseudo-Lipschitz coordinates (any constant and
    degree, per coordinate; the form in which the master theorems provide it: each coordinate of `GenX.zG … θ*` is,
    by `LocPL.pl_at` of `GenX.locPL_comp_zGM` applied to a coordinate projection). -/
theorem outer_lln_gauss_pl {M D : ℕ} (Φ : (Fin D → ℝ) → Fin K → ℝ)
    (hΦ : ∀ k, ∃ (LΦ : ℝ) (pΦ : ℕ), PseudoLipschitz (fun ξ => Φ ξ k) LΦ pΦ)
    (R : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
    (hR : ∀ (f : (Fin K → ℝ) → ℝ) (Lf : ℝ), PseudoLipschitz f Lf 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (R n Ws i)) / n - ∫ ξ, f (Φ ξ) ∂(stdPi D)|})
        atTop (nhds 0))
    (Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ) {B L : ℝ} (hQ : Regular Q B L) :
    Stab.MsToZero (fun n Ws i => (∑ j, Q (R n Ws i) (R n Ws j)) / n - outerLim (stdPi D) Φ Q (R n Ws i)) := by
  obtain ⟨hc, hmom⟩ := gauss_row_regular Φ hΦ
  exact outer_lln (stdPi D) Φ hc.measurable.aemeasurable hmom R hR Q hQ

/-- Deterministic row bound (every width n, every row i, every array): with A = (1/n) Σ_j (1 + ‖R_j‖)² and
    Ω̄ = ∫ (1 + ‖Φ ξ‖)² dν, |y_i| ≤ B A and |y_i − F(R_i)| ≤ B (A + Ω̄), y_i = (1/n) Σ_j Q(R_i, R_j),
    F = `outerLim ν Φ Q`. Only the bound clause of `Regular` and the moment hypothesis are used. -/
lemma outer_row_bound {Ω : Type*} [MeasurableSpace Ω] (ν : Measure Ω) (Φ : Ω → Fin K → ℝ)
    (hmom : Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) ν) {Q : (Fin K → ℝ) → (Fin K → ℝ) → ℝ} {B : ℝ}
    (hB : ∀ u w, |Q u w| ≤ B * (1 + ‖w‖) ^ 2) {n : ℕ} (Rs : Fin n → Fin K → ℝ) (i : Fin n) :
    |(∑ j, Q (Rs i) (Rs j)) / n| ≤ B * ((∑ j, (1 + ‖Rs j‖) ^ 2) / n) ∧
      |(∑ j, Q (Rs i) (Rs j)) / n - outerLim ν Φ Q (Rs i)|
        ≤ B * ((∑ j, (1 + ‖Rs j‖) ^ 2) / n + ∫ ξ, (1 + ‖Φ ξ‖) ^ 2 ∂ν) := by
  have hG := avg_abs_le Rs hB (Rs i)
  refine ⟨hG, ?_⟩
  have hF := outerLim_abs_le ν Φ hmom hB (Rs i)
  have h := abs_sub_le ((∑ j, Q (Rs i) (Rs j)) / n) 0 (outerLim ν Φ Q (Rs i))
  rw [sub_zero, zero_sub, abs_neg] at h
  rw [mul_add]
  linarith

end TensorEngine.Programs.Outer

namespace TensorEngine.Programs

variable {n : ℕ}

/-- A matrix of entry form W_0 − (η/√n) Q acts by W_0 x/√n − η (1/n) Σ_j Q_ij x_j. -/
lemma act_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (x : Fin n → ℝ) (i : Fin n) :
    (∑ j, Wt i j * x j) * (1 / Real.sqrt n) = (∑ j, B i j * x j) * (1 / Real.sqrt n) - η * ((∑ j, Q i j * x j) / n) := by
  have hs : (∑ j, Wt i j * x j) = (∑ j, B i j * x j) - η / Real.sqrt n * ∑ j, Q i j * x j := by
    simp_rw [h, Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun j _ => by ring
  have hsqrt : 1 / Real.sqrt n * (1 / Real.sqrt n) = 1 / (n : ℝ) := by
    rw [div_mul_div_comm, one_mul, Real.mul_self_sqrt (Nat.cast_nonneg _)]
  rw [hs, sub_mul, div_eq_mul_one_div (∑ j, Q i j * x j), ← hsqrt]
  ring

/-- Its transposed action. -/
lemma actT_of_entry (η : ℝ) {Wt B Q : Fin n → Fin n → ℝ} (h : ∀ i j, Wt i j = B i j - η / Real.sqrt n * Q i j)
    (y : Fin n → ℝ) (j : Fin n) :
    (∑ l, y l * Wt l j) * (1 / Real.sqrt n) = (∑ l, y l * B l j) * (1 / Real.sqrt n) - η * ((∑ l, Q l j * y l) / n) := by
  simpa only [mul_comm] using act_of_entry η (Wt := fun j i => Wt i j)
    (B := fun j i => B i j) (Q := fun j i => Q i j) (fun j i => h i j) y j

end TensorEngine.Programs
