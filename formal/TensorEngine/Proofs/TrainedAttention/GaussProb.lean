/- The Gaussian attention witness, part 9: the probability of the norm-input lower-bound event, which round 5 left as a
   hypothesis. The embedding output at a position is a Gaussian column, so the first norm's input is a chi-square lower
   tail (`Chi.chi_lower`). The residual sum is the embedding plus W_o applied to the attention output: given everything
   but W_o, ⟨h, o⟩ is a Gaussian linear form in W_o of variance N⁻¹ |h|² |Z|², so the sum cannot cancel the embedding
   except with probability O(1/N) (Chebyshev, `glin`). -/
import TensorEngine.Proofs.TrainedAttention.GaussFinal
import TensorEngine.Proofs.TrainedAttention.GaussChi

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

/-! ### the first norm's input -/

/-- **The embedding's norm-input event**: P(ms(embed at position s) < 1/2) ≤ (e^(1/4)/√2)^(d_model). -/
theorem chi_event (N : ℝ) (s : Fin (T N)) :
    (gaussPi (Idx N)).real {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2}
      ≤ (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N) := by
  let tok : Fin (V N) := ⟨s.1, s.2⟩
  let Z : Fin (nn N) → Om N → ℝ := fun i ω => ω (Sum.inl (i, tok))
  have hind : iIndepFun Z (gaussPi (Idx N)) :=
    iIndep_coord.precomp (g := fun i : Fin (nn N) => (Sum.inl (i, tok) : Idx N)) (by intro a b h; simpa using h)
  have hmeas : ∀ i, Measurable (Z i) := fun i => measurable_pi_apply _
  have hlaw : ∀ i, HasLaw (Z i) (gaussianReal 0 1) (gaussPi (Idx N)) := fun i => hasLaw_coord _
  have h := Chi.chi_lower hind hmeas hlaw
  refine le_trans (measureReal_mono ?_) h
  intro ω hω
  simp only [Set.mem_setOf_eq] at hω ⊢
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  rw [meanSquare_eq, div_lt_iff₀ hn] at hω
  have : ∑ i, ((net N ω).h s i) ^ 2 = ∑ i, Z i ω ^ 2 := Finset.sum_congr rfl fun i _ => by rw [h_eq]; rfl
  rw [this] at hω
  linarith

/-! ### the residual sum -/

/-- The event on which the embedding and W_v have their operator-norm bounds (the part of the event that does not involve
    W_o). -/
def Fev (N : ℝ) : Set (Om N) := Trained.GaussEv Ze N ∩ Trained.GaussEv Zv N

theorem measurableSet_Fev (N : ℝ) : MeasurableSet (Fev N) :=
  (Trained.measurableSet_gaussEv Ze (fun N i j => meas_Ze N i j) N).inter
    (Trained.measurableSet_gaussEv Zv (fun N i j => meas_Zv N i j) N)

theorem fev_dep {N : ℝ} {x y : Om N} (hE : AgE N x y) (hV : AgV N x y) : x ∈ Fev N ↔ y ∈ Fev N := by
  have hE' : ∀ i j, Ze N i j x = Ze N i j y := hE
  have hV' : ∀ i j, Zv N i j x = Zv N i j y := hV
  simp only [Fev, Set.mem_inter_iff, Trained.GaussEv, Set.mem_setOf_eq, hE', hV']

theorem gaussAll_sub_fev (N : ℝ) : GaussAll Ze Zq Zk Zv Zo Zu N ⊆ Fev N := fun ω hω => ⟨hω.1.1.1.1.1, hω.1.1.2⟩

/-- The query position. -/
def qpos (N : ℝ) : Fin (T N) := ⟨1, show 1 < 2 from Nat.one_lt_two⟩

theorem res_rep (N : ℝ) (ω : Om N) (i : Fin (nn N)) :
    (net N ω).res i = (net N ω).h (qpos N) i + ∑ j, ((Real.sqrt N)⁻¹ * (net N ω).Z j) * ω (iO N i j) := by
  simp only [Inst.res, Inst.o, linear_apply, net_Wo, net_ko, net_qr, mul_one, Zo, iO, qpos]
  congr 1
  rw [Finset.sum_congr rfl fun j _ => ?_]
  ring

theorem iO_inj' (N : ℝ) : Function.Injective (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) := by
  intro a b h
  simp only [iO, Sum.inr.injEq, Sum.inl.injEq, Prod.mk.injEq] at h
  exact Prod.ext h.1 h.2

/-- **The residual sum does not cancel the embedding** except on an event of probability O(1/N): the event on which the
    embedding and W_v have their operator-norm bounds, the embedding's mean square is at least 1/2 and the residual sum's
    is below 1/4 has probability at most 64 N⁻¹ B_h B_Z / d_model² (B_h = 64 (V + d_model), B_Z = 256 d_model² / N). -/
theorem res_event (N : ℝ) (hN : 1 ≤ N) :
    (gaussPi (Idx N)).real {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
        meanSquare (nn N) (net N ω).res < 1 / 4}
      ≤ 64 * (N⁻¹ * (64 * ((V N : ℝ) + nn N)) * (256 * (nn N : ℝ) ^ 2 / N)) / (nn N : ℝ) ^ 2 := by
  have hN0 : 0 < N := by linarith
  set Bh : ℝ := 64 * ((V N : ℝ) + nn N) with hBh
  set BZ : ℝ := 256 * (nn N : ℝ) ^ 2 / N with hBZ
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  let c : Fin (nn N) × Fin (nn N) → Om N → ℝ := fun a ω =>
    (Fev N).indicator (fun ω => (Real.sqrt N)⁻¹ * (net N ω).h (qpos N) a.1 * (net N ω).Z a.2) ω
  have hcm : ∀ a, Measurable (c a) := fun a => by
    refine Measurable.indicator ?_ (measurableSet_Fev N)
    have := meas_h N (qpos N) a.1
    have := meas_Z N a.2
    fun_prop
  -- bounds on F
  have hhF : ∀ ω ∈ Fev N, ∀ i, ((net N ω).h (qpos N) i) ^ 2 ≤ Bh := fun ω hω i =>
    le_trans (Finset.single_le_sum (f := fun i => ((net N ω).h (qpos N) i) ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ i)) (h_sumsq_le N ω hω.1 (qpos N))
  have hZF : ∀ ω ∈ Fev N, ∀ j, ((net N ω).Z j) ^ 2 ≤ BZ := fun ω hω j =>
    le_trans (Finset.single_le_sum (f := fun j => ((net N ω).Z j) ^ 2) (fun j _ => sq_nonneg _)
      (Finset.mem_univ j)) (Z_sumsq_le N hN0 ω hω.2)
  have hbd : ∀ a ω, |c a ω| ≤ (Real.sqrt N)⁻¹ * Real.sqrt Bh * Real.sqrt BZ := fun a ω => by
    by_cases hω : ω ∈ Fev N
    · simp only [c, Set.indicator_of_mem hω]
      rw [abs_mul, abs_mul, abs_inv, abs_of_nonneg (Real.sqrt_nonneg N)]
      exact mul_le_mul (mul_le_mul_of_nonneg_left (abs_le_of_sq_le (hhF ω hω a.1)) (by positivity))
        (abs_le_of_sq_le (hZF ω hω a.2)) (abs_nonneg _) (by positivity)
    · simp only [c, Set.indicator_of_notMem hω, abs_zero]; positivity
  have hL2 : ∀ a, MemLp (c a) 2 (gaussPi (Idx N)) := fun a => memLp2_of_abs_le (hcm a) _ (hbd a)
  have hdep : ∀ a (x y : Om N), (∀ t, t ∉ Set.range (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) → x t = y t) →
      c a x = c a y := by
    intro a x y hxy
    have hE : AgE N x y := fun u v => hxy (Sum.inl (u, v)) (by simp [iO])
    have hQ : AgQ N x y := fun u v => hxy (Sum.inr (Sum.inl (u, v))) (by simp [iO])
    have hK : AgK N x y := fun u v => hxy (Sum.inr (Sum.inr (Sum.inl (u, v)))) (by simp [iO])
    have hV : AgV N x y := fun u v => hxy (Sum.inr (Sum.inr (Sum.inr (Sum.inl (u, v))))) (by simp [iO])
    have hF := fev_dep hE hV
    have hh := h_dep hE (qpos N)
    have hZ := Z_dep hE hQ hK hV
    by_cases hx : x ∈ Fev N
    · have hy : y ∈ Fev N := hF.1 hx
      simp only [c, Set.indicator_of_mem hx, Set.indicator_of_mem hy, hh, hZ]
    · have hy : y ∉ Fev N := fun h => hx (hF.2 h)
      simp only [c, Set.indicator_of_notMem hx, Set.indicator_of_notMem hy]
  obtain ⟨hI, hEq⟩ := glin (fun a : Fin (nn N) × Fin (nn N) => iO N a.1 a.2) (iO_inj' N) c hcm hL2 hdep
  -- the linear form is the indicator of F times ⟨h, o⟩
  set f : Om N → ℝ := fun ω => (∑ a, c a ω * ω (iO N a.1 a.2)) ^ 2 with hf
  have hform : ∀ ω : Om N, ∑ a, c a ω * ω (iO N a.1 a.2)
      = (Fev N).indicator (fun ω => ∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i)) ω := by
    intro ω
    by_cases hω : ω ∈ Fev N
    · rw [Set.indicator_of_mem hω]
      simp only [c, Set.indicator_of_mem hω]
      rw [Fintype.sum_prod_type]
      refine Finset.sum_congr rfl fun i _ => ?_
      have hres : (net N ω).res i - (net N ω).h (qpos N) i = ∑ j, ((Real.sqrt N)⁻¹ * (net N ω).Z j) * ω (iO N i j) := by
        rw [res_rep]; ring
      rw [hres, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    · rw [Set.indicator_of_notMem hω]
      simp [c, Set.indicator_of_notMem hω]
  -- the event is inside {n²/64 ≤ f}
  have hsub : {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
        meanSquare (nn N) (net N ω).res < 1 / 4} ⊆ {ω | (nn N : ℝ) ^ 2 / 64 ≤ f ω} := by
    intro ω ⟨hF, hh, hr⟩
    simp only [Set.mem_setOf_eq, hf, hform, Set.indicator_of_mem hF]
    rw [meanSquare_eq, le_div_iff₀ hn] at hh
    rw [meanSquare_eq, div_lt_iff₀ hn] at hr
    set x := fun i => (net N ω).h (qpos N) i
    have h1 : ∑ i, ((net N ω).res i) ^ 2 ≥ ∑ i, ((net N ω).h (qpos N) i) ^ 2
        + 2 * ∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg ((net N ω).res i - (net N ω).h (qpos N) i)]
    have h2 : ∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i) < -(nn N : ℝ) / 8 := by
      linarith
    have h3 : (nn N : ℝ) / 8 < -∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i) := by
      linarith
    nlinarith
  -- Markov
  have hf0 : 0 ≤ᵐ[gaussPi (Idx N)] f := ae_of_all _ fun ω => sq_nonneg _
  have hmark := mul_meas_ge_le_integral_of_nonneg hf0 hI ((nn N : ℝ) ^ 2 / 64)
  have hint : ∫ ω, f ω ∂(gaussPi (Idx N)) ≤ N⁻¹ * Bh * BZ := by
    rw [hf]
    simp only
    rw [hEq]
    have hintc : ∀ a, Integrable (fun ω => c a ω ^ 2) (gaussPi (Idx N)) := fun a =>
      integrable_of_abs_le ((hcm a).pow_const 2) (((Real.sqrt N)⁻¹ * Real.sqrt Bh * Real.sqrt BZ) ^ 2) fun ω => by
        rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]
        exact pow_le_pow_left₀ (abs_nonneg _) (hbd a ω) 2
    rw [← integral_finset_sum _ fun a _ => hintc a]
    refine integral_le_const (integrable_finset_sum _ fun a _ => hintc a) _ fun ω => ?_
    by_cases hω : ω ∈ Fev N
    · have e : ∀ i j, c (i, j) ω ^ 2 = N⁻¹ * (((net N ω).h (qpos N) i) ^ 2 * ((net N ω).Z j) ^ 2) := fun i j => by
        simp only [c, Set.indicator_of_mem hω]
        rw [mul_pow, mul_pow, inv_pow, Real.sq_sqrt hN0.le]; ring
      rw [Fintype.sum_prod_type]
      simp_rw [e]
      have e2 : ∑ i : Fin (nn N), ∑ j : Fin (nn N), N⁻¹ * (((net N ω).h (qpos N) i) ^ 2 * ((net N ω).Z j) ^ 2)
          = N⁻¹ * ((∑ i, ((net N ω).h (qpos N) i) ^ 2) * ∑ j, ((net N ω).Z j) ^ 2) := by
        rw [Finset.sum_mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
      rw [e2]
      have hs1 := h_sumsq_le N ω hω.1 (qpos N)
      have hs2 := Z_sumsq_le N hN0 ω hω.2
      have hs1' : ∑ i, ((net N ω).h (qpos N) i) ^ 2 ≤ Bh := hs1
      have hs2' : ∑ j, ((net N ω).Z j) ^ 2 ≤ BZ := hs2
      calc N⁻¹ * ((∑ i, ((net N ω).h (qpos N) i) ^ 2) * ∑ j, ((net N ω).Z j) ^ 2) ≤ N⁻¹ * (Bh * BZ) :=
            mul_le_mul_of_nonneg_left (mul_le_mul hs1' hs2' (Finset.sum_nonneg fun j _ => sq_nonneg _)
              (le_trans (Finset.sum_nonneg fun i _ => sq_nonneg _) hs1')) (inv_nonneg.2 hN0.le)
        _ = N⁻¹ * Bh * BZ := by ring
    · simp only [c, Set.indicator_of_notMem hω]
      simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, Finset.sum_const_zero]
      have : 0 ≤ Bh := by rw [hBh]; positivity
      have : 0 ≤ BZ := by rw [hBZ]; positivity
      positivity
  have hmarkF : (nn N : ℝ) ^ 2 / 64 * (gaussPi (Idx N)).real {ω | (nn N : ℝ) ^ 2 / 64 ≤ f ω} ≤ N⁻¹ * Bh * BZ :=
    hmark.trans hint
  have hpos : (0 : ℝ) < (nn N : ℝ) ^ 2 / 64 := by positivity
  have h4 : (gaussPi (Idx N)).real {ω | (nn N : ℝ) ^ 2 / 64 ≤ f ω} ≤ N⁻¹ * Bh * BZ / ((nn N : ℝ) ^ 2 / 64) := by
    rw [le_div_iff₀ hpos]; linarith
  refine (measureReal_mono hsub).trans (h4.trans (le_of_eq ?_))
  field_simp

/-! ### the probability of the event -/

theorem gaussEv_indep (N : ℝ) :
    (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (V N) => Ze N q.1 q.2) (volume : Measure (Om N))) ∧
    (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zq N q.1 q.2) (volume : Measure (Om N))) ∧
    (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zk N q.1 q.2) (volume : Measure (Om N))) ∧
    (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zv N q.1 q.2) (volume : Measure (Om N))) ∧
    (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zo N q.1 q.2) (volume : Measure (Om N))) ∧
    (∀ N, iIndepFun (fun q : Fin (V N) × Fin (H N * D N) => Zu N q.1 q.2) (volume : Measure (Om N))) := by
  refine ⟨fun N => ?_, fun N => ?_, fun N => ?_, fun N => ?_, fun N => ?_, fun N => ?_⟩
  · exact iIndep_coord.precomp (g := fun q : Fin (H N * D N) × Fin (V N) => (Sum.inl q : Idx N))
      (fun a b h => by simpa using h)
  · exact iIndep_coord.precomp (g := fun q : Fin (H N * D N) × Fin (H N * D N) => (Sum.inr (Sum.inl q) : Idx N))
      (fun a b h => by simpa using h)
  · exact iIndep_coord.precomp (g := fun q : Fin (H N * D N) × Fin (H N * D N) => (Sum.inr (Sum.inr (Sum.inl q)) : Idx N))
      (fun a b h => by simpa using h)
  · exact iIndep_coord.precomp
      (g := fun q : Fin (H N * D N) × Fin (H N * D N) => (Sum.inr (Sum.inr (Sum.inr (Sum.inl q))) : Idx N))
      (fun a b h => by simpa using h)
  · exact iIndep_coord.precomp
      (g := fun q : Fin (H N * D N) × Fin (H N * D N) => (Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inl q)))) : Idx N))
      (fun a b h => by simpa using h)
  · exact iIndep_coord.precomp
      (g := fun q : Fin (V N) × Fin (H N * D N) => (Sum.inr (Sum.inr (Sum.inr (Sum.inr (Sum.inr q)))) : Idx N))
      (fun a b h => by simpa using h)

theorem gaussAll_compl (N : ℝ) :
    volume (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (V N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + V N)) := by
  obtain ⟨iE, iQ', iK', iV', iO', iU'⟩ := gaussEv_indep N
  exact gaussAll_compl_le (Ω := Om) (Ze := Ze) (Zq := Zq) (Zk := Zk) (Zv := Zv) (Zo := Zo) (Zu := Zu)
    iE (fun N i j => hasLaw_coord _) iQ' (fun N i j => hasLaw_coord _) iK' (fun N i j => hasLaw_coord _)
    iV' (fun N i j => hasLaw_coord _) iO' (fun N i j => hasLaw_coord _) iU' (fun N i j => hasLaw_coord _) N

theorem vol_le_ofReal {N : ℝ} {S : Set (Om N)} {b : ℝ} (h : (gaussPi (Idx N)).real S ≤ b) :
    (volume : Measure (Om N)) S ≤ ENNReal.ofReal b := by
  show gaussPi (Idx N) S ≤ _
  calc gaussPi (Idx N) S = ENNReal.ofReal ((gaussPi (Idx N)).real S) :=
        (ENNReal.ofReal_toReal (measure_ne_top _ _)).symm
    _ ≤ ENNReal.ofReal b := ENNReal.ofReal_le_ofReal h

/-- The failure probability bound of the event at width N. -/
noncomputable def probBound (N : ℝ) : ℝ :=
  6 * (9 * Real.exp (-8)) ^ (nn N) + 2 * (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N)
    + 1048576 * ((V N : ℝ) + nn N) / N ^ 2

theorem chi_base_lt_one : Real.exp (1 / 4) / Real.sqrt 2 < 1 := by
  rw [div_lt_one (by positivity)]
  have h1 : Real.exp (1 / 4) ^ 2 = Real.exp (1 / 2) := by rw [← Real.exp_nat_mul]; norm_num
  have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
  have h3 : Real.exp 1 < 4 := by have := Real.exp_one_lt_d9; linarith
  have h4 : Real.exp (1 / 2) < 2 := by nlinarith [Real.exp_pos (1 / 2)]
  have h5 : Real.exp (1 / 4) < Real.sqrt 2 := by
    rw [Real.lt_sqrt (Real.exp_pos _).le]; nlinarith
  exact h5

/-- **The event has probability 1 - O(1/N)**: for every N ≥ 1, P(Eᶜ) ≤ 6 (9 e^-8)^(d_model) + 2 (e^(1/4)/√2)^(d_model) +
    2^20 (V + d_model) / N². The terms are the six operator-norm events, the two positions' embedding chi-square lower
    tails, and the residual sum's non-cancellation. -/
theorem ev_compl_le (N : ℝ) (hN : 1 ≤ N) : volume (Ev N)ᶜ ≤ ENNReal.ofReal (probBound N) := by
  have hN0 : 0 < N := by linarith
  set a : ℝ := 9 * Real.exp (-8) with ha
  have ha0 : 0 ≤ a := by positivity
  have ha1 : a < 1 := _root_.TensorEngine.Comp3.nine_exp_lt_one
  set χ : ℝ := Real.exp (1 / 4) / Real.sqrt 2 with hχ
  have hχ0 : 0 ≤ χ := by positivity
  -- the inclusion
  have hsub : (Ev N)ᶜ ⊆ ((GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ∪ {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨0, Nat.two_pos⟩) < 1 / 2}
      ∪ {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨1, Nat.one_lt_two⟩) < 1 / 2})
      ∪ {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
        meanSquare (nn N) (net N ω).res < 1 / 4} := by
    intro ω hω
    by_contra hcon
    simp only [Set.mem_union, Set.mem_compl_iff, Set.mem_setOf_eq, not_or, not_not, not_lt] at hcon
    obtain ⟨⟨⟨hG, h0⟩, h1⟩, hR⟩ := hcon
    apply hω
    refine ⟨hN, hG, ?_, ?_⟩
    · intro s
      have : s = ⟨0, Nat.two_pos⟩ ∨ s = ⟨1, Nat.one_lt_two⟩ := by
        rcases s with ⟨v, hv⟩
        have : v = 0 ∨ v = 1 := by
          have : v < 2 := hv
          omega
        rcases this with rfl | rfl <;> simp
      rcases this with rfl | rfl
      · simpa [p] using h0
      · simpa [p] using h1
    · by_contra hlt
      rw [not_le] at hlt
      exact absurd (hR ⟨gaussAll_sub_fev N hG, by simpa [p, qpos] using h1, by simpa [p] using hlt⟩) (by simp)
  -- the measures
  have hmono : ∀ m : ℕ, nn N ≤ m → ENNReal.ofReal (a ^ m) ≤ ENNReal.ofReal (a ^ nn N) := fun m hm =>
    ENNReal.ofReal_le_ofReal (pow_le_pow_of_le_one ha0 ha1.le hm)
  have hG : (volume : Measure (Om N)) (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤ ENNReal.ofReal (6 * a ^ nn N) := by
    refine (gaussAll_compl N).trans ?_
    have hn1 : nn N ≤ V N + H N * D N := by simp [nn]
    have hn2 : nn N ≤ H N * D N + H N * D N := by simp [nn]
    have hn3 : nn N ≤ H N * D N + V N := by simp [nn]
    calc _ ≤ ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N)
          + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) :=
          add_le_add (add_le_add (add_le_add (add_le_add (add_le_add (hmono _ hn1) (hmono _ hn2)) (hmono _ hn2))
            (hmono _ hn2)) (hmono _ hn2)) (hmono _ hn3)
      _ = ENNReal.ofReal (6 * a ^ nn N) := by
          rw [ENNReal.ofReal_mul (by norm_num)]
          simp only [ENNReal.ofReal_ofNat]
          ring
  have hC : ∀ s : Fin (T N), (volume : Measure (Om N)) {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2}
      ≤ ENNReal.ofReal (χ ^ nn N) := fun s => vol_le_ofReal (chi_event N s)
  have hR : (volume : Measure (Om N)) {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
      meanSquare (nn N) (net N ω).res < 1 / 4} ≤ ENNReal.ofReal (1048576 * ((V N : ℝ) + nn N) / N ^ 2) := by
    refine vol_le_ofReal ((res_event N hN).trans (le_of_eq ?_))
    have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
    field_simp
    ring
  have hχ' : ENNReal.ofReal (2 * χ ^ nn N) = ENNReal.ofReal (χ ^ nn N) + ENNReal.ofReal (χ ^ nn N) := by
    rw [ENNReal.ofReal_mul (by norm_num)]
    simp only [ENNReal.ofReal_ofNat]
    ring
  calc (volume : Measure (Om N)) (Ev N)ᶜ ≤ volume (((GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ∪
        {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨0, Nat.two_pos⟩) < 1 / 2} ∪
        {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨1, Nat.one_lt_two⟩) < 1 / 2}) ∪
        {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
          meanSquare (nn N) (net N ω).res < 1 / 4}) := measure_mono hsub
    _ ≤ volume ((GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ∪ {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨0, Nat.two_pos⟩) < 1 / 2} ∪
        {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨1, Nat.one_lt_two⟩) < 1 / 2})
        + volume {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
          meanSquare (nn N) (net N ω).res < 1 / 4} := measure_union_le _ _
    _ ≤ (volume (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ + volume {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨0, Nat.two_pos⟩) < 1 / 2}
        + volume {ω : Om N | meanSquare (nn N) ((net N ω).h ⟨1, Nat.one_lt_two⟩) < 1 / 2})
        + volume {ω : Om N | ω ∈ Fev N ∧ 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
          meanSquare (nn N) (net N ω).res < 1 / 4} :=
        add_le_add_left ((measure_union_le _ _).trans (add_le_add_left (measure_union_le _ _) _)) _
    _ ≤ (ENNReal.ofReal (6 * a ^ nn N) + ENNReal.ofReal (χ ^ nn N) + ENNReal.ofReal (χ ^ nn N))
        + ENNReal.ofReal (1048576 * ((V N : ℝ) + nn N) / N ^ 2) :=
        add_le_add (add_le_add (add_le_add hG (hC _)) (hC _)) hR
    _ = ENNReal.ofReal (probBound N) := by
        unfold probBound
        rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
          ← ENNReal.ofReal_add (by positivity) (by positivity)]
        congr 1
        ring

theorem nn_tendsto : Filter.Tendsto nn Filter.atTop Filter.atTop := by
  have h1 : Filter.Tendsto (fun N : ℝ => ⌈N⌉₊) Filter.atTop Filter.atTop := tendsto_nat_ceil_atTop
  have h2 : Filter.Tendsto (fun N : ℝ => 2 * (⌈N⌉₊ + 1)) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_mono (fun N => by omega) h1
  refine h2.congr fun N => ?_
  simp [nn, H, D]

/-- The failure probability bound tends to 0 with the width. -/
theorem probBound_tendsto : Filter.Tendsto probBound Filter.atTop (nhds 0) := by
  have hpow : ∀ b : ℝ, 0 ≤ b → b < 1 → Filter.Tendsto (fun N : ℝ => b ^ nn N) Filter.atTop (nhds 0) :=
    fun b hb0 hb1 => (tendsto_pow_atTop_nhds_zero_of_lt_one hb0 hb1).comp nn_tendsto
  have h1 := (hpow _ (by positivity) _root_.TensorEngine.Comp3.nine_exp_lt_one).const_mul 6
  have h2 := (hpow _ (by positivity) chi_base_lt_one).const_mul 2
  have h3 : Filter.Tendsto (fun N : ℝ => 1048576 * ((V N : ℝ) + nn N) / N ^ 2) Filter.atTop (nhds 0) := by
    have hle : ∀ N : ℝ, 1 ≤ N → 0 ≤ 1048576 * ((V N : ℝ) + nn N) / N ^ 2 ∧
        1048576 * ((V N : ℝ) + nn N) / N ^ 2 ≤ 8388608 * N⁻¹ := fun N hN => by
      have hN0 : 0 < N := by linarith
      have := nn_le N hN
      refine ⟨by positivity, ?_⟩
      rw [div_le_iff₀ (by positivity)]
      have e : 8388608 * N⁻¹ * N ^ 2 = 8388608 * N := by field_simp
      rw [e]
      have hV : (V N : ℝ) = 2 := by simp [V]
      rw [hV]
      nlinarith
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds
      (by simpa using (tendsto_inv_atTop_zero (𝕜 := ℝ)).const_mul (8388608 : ℝ)) ?_ ?_
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with N hN using (hle N hN).1
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with N hN using (hle N hN).2
  have := (h1.add h2).add h3
  simp only [mul_zero, add_zero] at this
  exact this

/-- **The event is not null**: for all large widths E has probability at least 1/2 (in particular the Gaussian witness
    is not vacuous). -/
theorem ev_prob_pos : ∃ N0 : ℝ, ∀ N ≥ N0, 1 ≤ N ∧ (1 : ENNReal) / 2 ≤ volume (Ev N) := by
  have h := probBound_tendsto.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))
  obtain ⟨N0, hN0⟩ := Filter.eventually_atTop.1 h
  refine ⟨max N0 1, fun N hN => ⟨le_trans (le_max_right _ _) hN, ?_⟩⟩
  have hN1 : 1 ≤ N := le_trans (le_max_right _ _) hN
  have hb : probBound N < 1 / 2 := hN0 N (le_trans (le_max_left _ _) hN)
  have hc := ev_compl_le N hN1
  have hmeas := measurableSet_Ev N
  have hsum : volume (Ev N) + volume (Ev N)ᶜ = 1 := by
    rw [measure_add_measure_compl hmeas]; exact measure_univ
  have hcl : volume (Ev N)ᶜ ≤ ENNReal.ofReal (1 / 2) := hc.trans (ENNReal.ofReal_le_ofReal hb.le)
  have hhalf : ENNReal.ofReal (1 / 2) = (1 : ENNReal) / 2 := by
    rw [ENNReal.ofReal_div_of_pos (by norm_num)]; simp
  rw [hhalf] at hcl
  have hne : volume (Ev N)ᶜ ≠ ⊤ := measure_ne_top _ _
  have : volume (Ev N) = 1 - volume (Ev N)ᶜ := by
    rw [← hsum]; exact (ENNReal.add_sub_cancel_right hne).symm
  rw [this]
  calc (1 : ENNReal) / 2 = 1 - 1 / 2 := by
        rw [one_div, ENNReal.one_sub_inv_two]
    _ ≤ 1 - volume (Ev N)ᶜ := tsub_le_tsub_left hcl _

end TensorEngine.Rules.TrainedAttn.Gw
