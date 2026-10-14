/- The Gaussian attention witness, part 9: the probability of the witness's event, which round 5 left as a hypothesis, with
   realistic constants (round 7, T14 part B).

   The event is the operator-norm event of the six arrays, the lower-bound event of the norm inputs (ms(embed) ≥ 1/2 at every
   position, ms(res) ≥ 1/16) and the score event (every score at most 1 in modulus), for widths N ≥ T. Its complement is
   covered by (1) the six operator-norm events, (2) T chi-square lower tails (the embedding output at a position is a Gaussian
   column, `Chi.chi_lower`), (3) the residual's non-cancellation: res = h + o has |res|² ≥ |h|² + 2⟨h, o⟩, so ms(res) < 1/16
   although ms(h) ≥ 1/2 forces ⟨h, o⟩ < -7d/32, and E⟨h, o⟩² ≤ T d³/N² exactly (`ho_sq`), Markov; (4) the score event's
   complement, Markov on E S² ≤ κ² D d²/N² (`score_tail`) per head and key. The terms (3) and (4) are polynomial (1/N) with
   the true constants (no operator-norm bound), not exponential. -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedAttention.GaussChi
import TensorEngine.Proofs.TrainedAttention.GaussFwd
import TensorEngine.Proofs.TrainedAttention.GaussRes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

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

/-- **The residual sum does not cancel the embedding** except on an event of probability at most 1024 T d / (49 N²): the
    event on which the embedding's mean square is at least 1/2 and the residual sum's is below 1/16 forces
    ⟨h, o⟩ < -7 d / 32, and E⟨h, o⟩² ≤ T d³ / N² (`ho_sq`), Markov. -/
theorem res_event (N : ℝ) (hN : 1 ≤ N) :
    (gaussPi (Idx N)).real {ω : Om N | 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
        meanSquare (nn N) (net N ω).res < 1 / 16}
      ≤ 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2) := by
  have hN0 : 0 < N := by linarith
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  have hu : (0 : ℝ) < ((7 / 32) * (nn N : ℝ)) ^ 2 := by positivity
  have hsub : {ω : Om N | 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧
      meanSquare (nn N) (net N ω).res < 1 / 16} ⊆ {ω | ((7 / 32) * (nn N : ℝ)) ^ 2 ≤ (ho N ω) ^ 2} := by
    intro ω ⟨hh, hr⟩
    simp only [Set.mem_setOf_eq]
    rw [meanSquare_eq, le_div_iff₀ hn] at hh
    rw [meanSquare_eq, div_lt_iff₀ hn] at hr
    have h1 : ∑ i, ((net N ω).res i) ^ 2 ≥ ∑ i, ((net N ω).h (qpos N) i) ^ 2
        + 2 * ∑ i, (net N ω).h (qpos N) i * ((net N ω).res i - (net N ω).h (qpos N) i) := by
      rw [Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg ((net N ω).res i - (net N ω).h (qpos N) i)]
    have h2 : ho N ω < -(7 / 32) * (nn N : ℝ) := by
      unfold ho
      linarith
    nlinarith
  have hmark := markov_real (μ := gaussPi (Idx N)) (f := fun ω : Om N => (ho N ω) ^ 2) (fun ω => sq_nonneg _)
    (ho_sq N hN0).1 hu
  refine (measureReal_mono hsub).trans (hmark.trans ?_)
  rw [div_le_div_iff₀ hu (by positivity)]
  have h3 := (ho_sq N hN0).2
  calc (∫ ω : Om N, (ho N ω) ^ 2 ∂(gaussPi (Idx N))) * (49 * N ^ 2)
      ≤ (T N : ℝ) * (nn N : ℝ) ^ 3 / N ^ 2 * (49 * N ^ 2) := mul_le_mul_of_nonneg_right h3 (by positivity)
    _ = 1024 * (T N : ℝ) * (nn N : ℝ) * ((7 / 32 * (nn N : ℝ)) ^ 2) := by
        field_simp
        ring

/-! ### the score event -/

/-- The complement of the score event: some head and key has a score above 1 in modulus. -/
theorem score_compl (N : ℝ) (hN : 1 ≤ N) :
    (gaussPi (Idx N)).real (ScEv N)ᶜ
      ≤ (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2)) := by
  have hN0 : 0 < N := by linarith
  have hsub : (ScEv N)ᶜ ⊆ ⋃ hd : Fin (H N), ⋃ s : Fin (T N), {ω : Om N | 1 ≤ ((net N ω).S hd s) ^ 2} := by
    intro ω hω
    simp only [ScEv, Set.mem_compl_iff, Set.mem_setOf_eq, not_forall, not_le] at hω
    obtain ⟨hd, s, h⟩ := hω
    simp only [Set.mem_iUnion, Set.mem_setOf_eq]
    refine ⟨hd, s, ?_⟩
    nlinarith [abs_nonneg ((net N ω).S hd s), sq_abs ((net N ω).S hd s)]
  refine (measureReal_mono hsub).trans ?_
  refine (measureReal_iUnion_fintype_le _).trans ?_
  calc ∑ hd : Fin (H N), (gaussPi (Idx N)).real (⋃ s : Fin (T N), {ω : Om N | 1 ≤ ((net N ω).S hd s) ^ 2})
      ≤ ∑ hd : Fin (H N), ∑ s : Fin (T N), (gaussPi (Idx N)).real {ω : Om N | 1 ≤ ((net N ω).S hd s) ^ 2} :=
        Finset.sum_le_sum fun hd _ => measureReal_iUnion_fintype_le _
    _ ≤ ∑ _hd : Fin (H N), ∑ _s : Fin (T N), (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) :=
        Finset.sum_le_sum fun hd _ => Finset.sum_le_sum fun s _ => score_tail N hN0 hd s
    _ = (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2)) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring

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

/-- The six operator-norm events fail with probability at most 6 (9 e^-8)^(d_model), as a real number. -/
theorem gaussAll_compl_real (N : ℝ) :
    (gaussPi (Idx N)).real (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤ 6 * (9 * Real.exp (-8)) ^ (nn N) := by
  set a : ℝ := 9 * Real.exp (-8) with ha
  have ha0 : 0 ≤ a := by positivity
  have ha1 : a < 1 := _root_.TensorEngine.Comp3.nine_exp_lt_one
  have hmono : ∀ m : ℕ, nn N ≤ m → ENNReal.ofReal (a ^ m) ≤ ENNReal.ofReal (a ^ nn N) := fun m hm =>
    ENNReal.ofReal_le_ofReal (pow_le_pow_of_le_one ha0 ha1.le hm)
  have hG : (volume : Measure (Om N)) (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤ ENNReal.ofReal (6 * a ^ nn N) := by
    refine (gaussAll_compl N).trans ?_
    have hn1 : nn N ≤ V N + H N * D N := by
      have := V_pos N; simp only [nn]; omega
    have hn2 : nn N ≤ H N * D N + H N * D N := by simp [nn]
    have hn3 : nn N ≤ H N * D N + V N := by
      have := V_pos N; simp only [nn]; omega
    calc _ ≤ ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N)
          + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) + ENNReal.ofReal (a ^ nn N) :=
          add_le_add (add_le_add (add_le_add (add_le_add (add_le_add (hmono _ hn1) (hmono _ hn2)) (hmono _ hn2))
            (hmono _ hn2)) (hmono _ hn2)) (hmono _ hn3)
      _ = ENNReal.ofReal (6 * a ^ nn N) := by
          rw [ENNReal.ofReal_mul (by norm_num)]
          simp only [ENNReal.ofReal_ofNat]
          ring
  have := ENNReal.toReal_mono ENNReal.ofReal_ne_top hG
  rw [ENNReal.toReal_ofReal (by positivity)] at this
  exact this

/-- The failure probability bound of the event at width N. -/
noncomputable def probBound (N : ℝ) : ℝ :=
  6 * (9 * Real.exp (-8)) ^ (nn N) + (T N : ℝ) * (Real.exp (1 / 4) / Real.sqrt 2) ^ (nn N)
    + 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2)
    + (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))

theorem chi_base_lt_one : Real.exp (1 / 4) / Real.sqrt 2 < 1 := by
  rw [div_lt_one (by positivity)]
  have h1 : Real.exp (1 / 4) ^ 2 = Real.exp (1 / 2) := by rw [← Real.exp_nat_mul]; norm_num
  have h2 : Real.exp (1 / 2) ^ 2 = Real.exp 1 := by rw [← Real.exp_nat_mul]; norm_num
  have h3 : Real.exp 1 < 4 := by have := Real.exp_one_lt_d9; linarith
  have h4 : Real.exp (1 / 2) < 2 := by nlinarith [Real.exp_pos (1 / 2)]
  have h5 : Real.exp (1 / 4) < Real.sqrt 2 := by
    rw [Real.lt_sqrt (Real.exp_pos _).le]; nlinarith
  exact h5

/-- **The event has probability 1 - O(1/N)**: for every N ≥ T, P(Eᶜ) ≤ `probBound N`
    = 6 (9 e^-8)^d + T (e^(1/4)/√2)^d + 1024 T d / (49 N²) + H T κ² D d²/N² (d = d_model, κ = 1/D). -/
theorem ev_compl_le (N : ℝ) (hN : (Cfg.Tn : ℝ) ≤ N) : volume (Ev N)ᶜ ≤ ENNReal.ofReal (probBound N) := by
  have hN1 : 1 ≤ N := one_le_of_Tn_le hN
  have hN0 : 0 < N := by linarith
  set χ : ℝ := Real.exp (1 / 4) / Real.sqrt 2 with hχ
  have hχ0 : 0 ≤ χ := by positivity
  -- the inclusion
  have hsub : (Ev N)ᶜ ⊆ (((GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ∪ ⋃ s : Fin (T N), {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2})
      ∪ {ω : Om N | 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧ meanSquare (nn N) (net N ω).res < 1 / 16})
      ∪ (ScEv N)ᶜ := by
    intro ω hω
    by_contra hcon
    apply hω
    have hG : ω ∈ GaussAll Ze Zq Zk Zv Zo Zu N := by
      by_contra h; exact hcon (Or.inl (Or.inl (Or.inl h)))
    have h0 : ∀ s, 1 / 2 ≤ meanSquare (nn N) ((net N ω).h s) := by
      intro s; by_contra h
      exact hcon (Or.inl (Or.inl (Or.inr (Set.mem_iUnion.2 ⟨s, not_le.1 h⟩))))
    have hR : 1 / 16 ≤ meanSquare (nn N) (net N ω).res := by
      by_contra h
      exact hcon (Or.inl (Or.inr ⟨h0 (qpos N), not_le.1 h⟩))
    have hS : ω ∈ ScEv N := by
      by_contra h; exact hcon (Or.inr h)
    exact ⟨hN, ⟨hG, fun s => by simpa [p] using h0 s, by simpa [p] using hR⟩, hS⟩
  -- the measures (as real numbers)
  have hC : (gaussPi (Idx N)).real (⋃ s : Fin (T N), {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2})
      ≤ (T N : ℝ) * χ ^ nn N := by
    refine (measureReal_iUnion_fintype_le _).trans ?_
    calc ∑ s : Fin (T N), (gaussPi (Idx N)).real {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2}
        ≤ ∑ _s : Fin (T N), χ ^ nn N := Finset.sum_le_sum fun s _ => chi_event N s
      _ = (T N : ℝ) * χ ^ nn N := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hmain : (gaussPi (Idx N)).real (Ev N)ᶜ ≤ probBound N := by
    set A := (GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ with hA
    set B := ⋃ s : Fin (T N), {ω : Om N | meanSquare (nn N) ((net N ω).h s) < 1 / 2} with hB
    set R := {ω : Om N | 1 / 2 ≤ meanSquare (nn N) ((net N ω).h (qpos N)) ∧ meanSquare (nn N) (net N ω).res < 1 / 16}
      with hR
    set Sc := (ScEv N)ᶜ with hSc
    have e1 := measureReal_mono (μ := gaussPi (Idx N)) hsub
    have e2 := measureReal_union_le (μ := gaussPi (Idx N)) ((A ∪ B) ∪ R) Sc
    have e3 := measureReal_union_le (μ := gaussPi (Idx N)) (A ∪ B) R
    have e4 := measureReal_union_le (μ := gaussPi (Idx N)) A B
    have f1 := gaussAll_compl_real N
    have f2 := res_event N hN1
    have f3 := score_compl N hN1
    unfold probBound
    linarith
  exact vol_le_ofReal hmain

theorem nn_tendsto : Filter.Tendsto nn Filter.atTop Filter.atTop := by
  have h1 : Filter.Tendsto (fun N : ℝ => ⌈N⌉₊) Filter.atTop Filter.atTop := tendsto_nat_ceil_atTop
  have hH := Cfg.hH
  have h2 : Filter.Tendsto (fun N : ℝ => Cfg.Hn * (⌈N⌉₊ + 1)) Filter.atTop Filter.atTop :=
    Filter.tendsto_atTop_mono (fun N => by nlinarith) h1
  refine h2.congr fun N => ?_
  simp [nn, H, D]

/-- The failure probability bound tends to 0 with the width. -/
theorem probBound_tendsto : Filter.Tendsto probBound Filter.atTop (nhds 0) := by
  have hpow : ∀ b : ℝ, 0 ≤ b → b < 1 → Filter.Tendsto (fun N : ℝ => b ^ nn N) Filter.atTop (nhds 0) :=
    fun b hb0 hb1 => (tendsto_pow_atTop_nhds_zero_of_lt_one hb0 hb1).comp nn_tendsto
  have h1 := (hpow _ (by positivity) _root_.TensorEngine.Comp3.nine_exp_lt_one).const_mul 6
  have h2 := (hpow _ (by positivity) chi_base_lt_one).const_mul (Cfg.Tn : ℝ)
  have hH0 := hH_pos
  have hT0 := hT_pos
  -- the two polynomial terms are at most c / N
  have h3 : Filter.Tendsto (fun N : ℝ => 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2)
      + (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))) Filter.atTop (nhds 0) := by
    have hle : ∀ N : ℝ, 1 ≤ N → 0 ≤ 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2)
        + (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2)) ∧
        1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2)
        + (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))
        ≤ ((3072 / 49) * (Cfg.Tn : ℝ) * Cfg.Hn + 9 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn) * N⁻¹ := fun N hN => by
      have hN0 : 0 < N := by linarith
      have hn := nn_le N hN
      have hn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
      have hDN := D_ge N
      have hD0 : (0 : ℝ) < D N := by exact_mod_cast D_pos N
      have hTe : (T N : ℝ) = Cfg.Tn := rfl
      have hHe : (H N : ℝ) = Cfg.Hn := rfl
      refine ⟨by positivity, ?_⟩
      have e1 : 1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2) ≤ (3072 / 49) * (Cfg.Tn : ℝ) * Cfg.Hn * N⁻¹ := by
        rw [hTe, div_le_iff₀ (by positivity)]
        have : (3072 / 49) * (Cfg.Tn : ℝ) * Cfg.Hn * N⁻¹ * (49 * N ^ 2) = 3072 * (Cfg.Tn : ℝ) * Cfg.Hn * N := by
          field_simp
        rw [this]
        nlinarith [hT_pos]
      have e2 : (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))
          ≤ 9 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹ := by
        have hB : (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) ≤ 9 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹ := by
          have : (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) = (nn N : ℝ) ^ 2 / ((D N : ℝ) * N ^ 2) := by
            field_simp
          rw [this, div_le_iff₀ (by positivity)]
          have h9 : (nn N : ℝ) ^ 2 ≤ (3 * Cfg.Hn * N) ^ 2 := pow_le_pow_left₀ hn0 hn 2
          have : 9 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹ * ((D N : ℝ) * N ^ 2) = 9 * (Cfg.Hn : ℝ) ^ 2 * (D N : ℝ) * N := by
            field_simp
          rw [this]
          nlinarith [sq_nonneg (Cfg.Hn : ℝ), mul_nonneg (sq_nonneg (Cfg.Hn : ℝ)) hN0.le]
        rw [hTe, hHe]
        calc (Cfg.Hn : ℝ) * Cfg.Tn * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))
            ≤ (Cfg.Hn : ℝ) * Cfg.Tn * (9 * (Cfg.Hn : ℝ) ^ 2 * N⁻¹) :=
              mul_le_mul_of_nonneg_left hB (by positivity)
          _ = 9 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn * N⁻¹ := by ring
      linarith
    have hinv := (tendsto_inv_atTop_zero (𝕜 := ℝ)).const_mul
      ((3072 / 49) * (Cfg.Tn : ℝ) * Cfg.Hn + 9 * (Cfg.Hn : ℝ) ^ 3 * Cfg.Tn)
    rw [mul_zero] at hinv
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hinv ?_ ?_
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with N hN using (hle N hN).1
    · filter_upwards [Filter.eventually_ge_atTop (1 : ℝ)] with N hN using (hle N hN).2
  have := (h1.add h2).add h3
  simp only [mul_zero, add_zero] at this
  have e : probBound = fun N => (6 * (9 * Real.exp (-8)) ^ nn N + (Cfg.Tn : ℝ) * (Real.exp (1 / 4) / Real.sqrt 2) ^ nn N)
      + (1024 * (T N : ℝ) * (nn N : ℝ) / (49 * N ^ 2)
      + (H N : ℝ) * (T N : ℝ) * ((1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2))) := by
    funext N
    unfold probBound
    have : (T N : ℝ) = Cfg.Tn := rfl
    rw [this]
    ring
  rw [e]
  exact this

/-- **The event is not null**: for all large widths E has probability at least 1/2 (in particular the Gaussian witness
    is not vacuous). -/
theorem ev_prob_pos : ∃ N0 : ℝ, ∀ N ≥ N0, (Cfg.Tn : ℝ) ≤ N ∧ (1 : ENNReal) / 2 ≤ volume (Ev N) := by
  have h := probBound_tendsto.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 2 by norm_num))
  obtain ⟨N0, hN0⟩ := Filter.eventually_atTop.1 h
  refine ⟨max N0 (Cfg.Tn : ℝ), fun N hN => ⟨le_trans (le_max_right _ _) hN, ?_⟩⟩
  have hNT : (Cfg.Tn : ℝ) ≤ N := le_trans (le_max_right _ _) hN
  have hb : probBound N < 1 / 2 := hN0 N (le_trans (le_max_left _ _) hN)
  have hc := ev_compl_le N hNT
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
