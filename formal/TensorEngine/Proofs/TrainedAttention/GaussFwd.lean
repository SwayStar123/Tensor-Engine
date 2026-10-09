/- The Gaussian attention witness, part 7: `BaseOnly` -- the base point's forward claims (scores, attention output,
   logits) and the integrability of the downstream mean squares -- for the Gaussian witness network. -/
import TensorEngine.Proofs.TrainedAttention.GaussZHfree

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

variable [Cfg]

theorem NW_eq (N : ℝ) : NW A r N = N := by simp [NW, val_w]

theorem Ev_empty (N : ℝ) (h : ¬ 1 ≤ N) : Ev N = ∅ := by
  ext ω
  simp only [Ev, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false, not_and]
  intro hT
  exact absurd (one_le_of_Tn_le hT) h

theorem integrable_ev (f : ∀ N, Om N → ℝ) (hf : ∀ N, Measurable (f N)) (hf0 : ∀ N ω, 0 ≤ f N ω)
    (hb : ∀ N : ℝ, 1 ≤ N → ∃ C : ℝ, ∀ ω ∈ Ev N, f N ω ≤ C) (N : ℝ) :
    Integrable ((Ev N).indicator (f N)) (volume : Measure (Om N)) := by
  by_cases hN : 1 ≤ N
  · obtain ⟨C, hC⟩ := hb N hN
    refine integrable_of_abs_le ((hf N).indicator (measurableSet_Ev N)) (max C 0) fun ω => ?_
    by_cases hω : ω ∈ Ev N
    · rw [Set.indicator_of_mem hω, abs_of_nonneg (hf0 N ω)]
      exact (hC ω hω).trans (le_max_left _ _)
    · rw [Set.indicator_of_notMem hω]; simp
  · rw [Ev_empty N hN]; simp

theorem PS_eq (N : ℝ) : PS H D N = 128 * (nn N : ℝ) := by
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  show 64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / (nn N : ℝ)) = _
  field_simp
  ring

/-- q3, q4, q5 are at least 128 d_model / N on the witness (the operator-norm gain ρ ≥ 128 d_model / N). -/
theorem q_ge_n (N : ℝ) (hN : 1 ≤ N) (k s : ℝ → ℝ) (a g : ℝ → ℝ) (hk : ∀ N, k N = 1) (hs : ∀ N, s N = (Real.sqrt N)⁻¹) :
    128 * (nn N : ℝ) / N ≤ (linQ k s a g (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D)).1 N := by
  have hN0 : 0 < N := by linarith
  show _ ≤ k N ^ 2 * rho (PS H D) (NW A r) N * s N ^ 2 * (NW A r N * (q2 p V H D).1 N)
  rw [hk, hs, NW_eq]
  have h2 : (q2 p V H D).1 N = 1 := by simp [q2, p]
  rw [h2, inv_pow, Real.sq_sqrt hN0.le]
  have hρ := P_le_rho (PS H D) (NW A r) N (by rw [NW_eq]; exact hN0)
  rw [PS_eq, NW_eq] at hρ
  have : 1 ^ 2 * rho (PS H D) (NW A r) N * N⁻¹ * (N * 1) = rho (PS H D) (NW A r) N := by field_simp
  rw [this, div_le_iff₀ hN0]
  exact hρ

theorem nn_ge (N : ℝ) (hN : 1 ≤ N) : 2 * N ≤ (nn N : ℝ) := by
  have h := D_ge N
  have hH : (2 : ℝ) ≤ (H N : ℝ) := by
    have := Cfg.hH
    show (2 : ℝ) ≤ (Cfg.Hn : ℝ)
    exact_mod_cast this
  show 2 * N ≤ ((H N * D N : ℕ) : ℝ)
  push_cast
  nlinarith

theorem q3_ge (N : ℝ) (hN : 1 ≤ N) : 128 * (nn N : ℝ) / N ≤ (q3 A r p V H D).1 N :=
  q_ge_n N hN p.kq p.sQ p.aQ p.gQ (fun _ => rfl) (fun _ => rfl)
theorem q4_ge (N : ℝ) (hN : 1 ≤ N) : 128 * (nn N : ℝ) / N ≤ (q4 A r p V H D).1 N :=
  q_ge_n N hN p.kk p.sK p.aK p.gK (fun _ => rfl) (fun _ => rfl)
theorem q5_ge (N : ℝ) (hN : 1 ≤ N) : 128 * (nn N : ℝ) / N ≤ (q5 A r p V H D).1 N :=
  q_ge_n N hN p.kv p.sV p.aV p.gV (fun _ => rfl) (fun _ => rfl)

theorem q5_nonneg' (N : ℝ) (hN : 1 ≤ N) : 0 ≤ (q5 A r p V H D).1 N := by
  have h := q5_ge N hN
  have : 0 ≤ 128 * (nn N : ℝ) / N := by positivity
  linarith

/-! ### the base point's forward claims -/

theorem tE_le_integral (f : ∀ N, Om N → ℝ) (N : ℝ) (hf0 : ∀ ω, 0 ≤ f N ω)
    (hI : Integrable (f N) (gaussPi (Idx N))) :
    tE Ev f N ≤ ∫ ω, f N ω ∂(gaussPi (Idx N)) := by
  unfold tE
  refine integral_mono_of_nonneg (ae_of_all _ fun ω => ?_) hI (ae_of_all _ fun ω => ?_)
  · exact Set.indicator_nonneg (fun ω _ => hf0 ω) ω
  · by_cases hω : ω ∈ Ev N
    · rw [Set.indicator_of_mem hω]
    · rw [Set.indicator_of_notMem hω]; exact hf0 ω

theorem nn_le (N : ℝ) (hN : 1 ≤ N) : (nn N : ℝ) ≤ 3 * Cfg.Hn * N := by
  have h := D_le N hN
  have hH := hH_pos
  have : (nn N : ℝ) = Cfg.Hn * (D N : ℝ) := by simp [nn, H]
  rw [this]
  nlinarith

/-- **The scores' CLT bound** (`fS`, with K_S = 1: the engine's quantity q_q q_k is at least (128 d_model / N)²). -/
theorem fS_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => msHT (net N ω).S) N
      ≤ 1 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by
  have hN0 : 0 < N := by linarith
  set B : ℝ := (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) with hB
  have hHT : (0 : ℝ) < (H N : ℝ) * (T N : ℝ) := by
    have := H_pos N
    have := T_pos N
    positivity
  have hint : Integrable (fun ω : Om N => msHT (net N ω).S) (gaussPi (Idx N)) := by
    unfold msHT
    exact (integrable_finset_sum _ fun hd _ => integrable_finset_sum _ fun s _ => (S_sq N hN0 hd s).1).div_const _
  have h1 := tE_le_integral (fun N ω => msHT (net N ω).S) N (fun ω => by
    unfold msHT; positivity) hint
  refine h1.trans ?_
  have h2 : ∫ ω : Om N, msHT (net N ω).S ∂(gaussPi (Idx N)) ≤ B := by
    unfold msHT
    rw [integral_div, integral_finset_sum _ fun hd _ => integrable_finset_sum _ fun s _ => (S_sq N hN0 hd s).1]
    simp_rw [integral_finset_sum _ fun s _ => (S_sq N hN0 _ s).1]
    rw [div_le_iff₀ hHT]
    calc ∑ hd : Fin (H N), ∑ s : Fin (T N), ∫ ω : Om N, ((net N ω).S hd s) ^ 2 ∂(gaussPi (Idx N))
        ≤ ∑ _hd : Fin (H N), ∑ _s : Fin (T N), B :=
          Finset.sum_le_sum fun hd _ => Finset.sum_le_sum fun s _ => (S_sq N hN0 hd s).2
      _ = B * ((H N : ℝ) * (T N : ℝ)) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
  refine h2.trans ?_
  have hD0 : (0 : ℝ) < D N := by exact_mod_cast D_pos N
  have hκD : 0 ≤ p.κ N ^ 2 * (D N : ℝ) := by positivity
  have hn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hq : ((nn N : ℝ) / N) ^ 2 ≤ (q3 A r p V H D).1 N * (q4 A r p V H D).1 N := by
    have a := q3_ge N hN
    have b := q4_ge N hN
    have c : (nn N : ℝ) / N ≤ 128 * (nn N : ℝ) / N := by
      rw [div_le_div_iff_of_pos_right hN0]; nlinarith
    have c0 : 0 ≤ (nn N : ℝ) / N := by positivity
    rw [sq]
    exact mul_le_mul (c.trans a) (c.trans b) c0 ((c0.trans (c.trans a)))
  have hκ : p.κ N = 1 / (D N : ℝ) := rfl
  calc B = p.κ N ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by rw [hB, hκ]
    _ = p.κ N ^ 2 * (D N : ℝ) * ((nn N : ℝ) / N) ^ 2 := by rw [div_pow]
    _ ≤ p.κ N ^ 2 * (D N : ℝ) * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) :=
        mul_le_mul_of_nonneg_left hq hκD
    _ = 1 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by ring

/-- **The logits' CLT bound** (`fU`, with K_U = 1). -/
theorem fU_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => meanSquare (V N) (net N ω).lg) N
      ≤ 1 * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2 := by
  have hN0 : 0 < N := by linarith
  have hV : (0 : ℝ) < V N := by exact_mod_cast V_pos N
  have hint : Integrable (fun ω : Om N => meanSquare (V N) (net N ω).lg) (gaussPi (Idx N)) := by
    simp only [meanSquare_eq]
    exact (integrable_finset_sum _ fun v _ => (lg_sq N hN0 v).1).div_const _
  have h1 := tE_le_integral (fun N ω => meanSquare (V N) (net N ω).lg) N (fun ω => meanSquare_nonneg _ _) hint
  refine h1.trans ?_
  simp only [meanSquare_eq]
  rw [integral_div, integral_finset_sum _ fun v _ => (lg_sq N hN0 v).1, div_le_iff₀ hV]
  calc ∑ v : Fin (V N), ∫ ω : Om N, ((net N ω).lg v) ^ 2 ∂(gaussPi (Idx N))
      ≤ ∑ _v : Fin (V N), (N ^ 2)⁻¹ * (nn N : ℝ) := Finset.sum_le_sum fun v _ => (lg_sq N hN0 v).2
    _ = 1 * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2 * (V N : ℝ) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, p, nd, inv_pow]
        simp only [one_pow, mul_one, one_mul]
        ring

theorem exp_two_le : Real.exp 2 ≤ 8 := by
  have h1 : Real.exp 2 = Real.exp 1 ^ 2 := by rw [← Real.exp_nat_mul]; norm_num
  have h2 := Real.exp_one_lt_d9
  have h3 := Real.exp_pos 1
  rw [h1]
  nlinarith

/-- **The attention output's mean square on E is O(1/T)**: ms(Z) ≤ 1024 H q_v / T, with a constant that depends on
    the number H of heads but NOT on the number T of tokens (the T embedding columns are near-orthogonal and every attention
    weight is at most e²/T; `Z_sumsq_le_T`). -/
theorem Z_ms_le_T (N : ℝ) (hN : 1 ≤ N) (ω : Om N) (hω : ω ∈ Ev N) :
    meanSquare (nn N) (net N ω).Z ≤ 1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / (T N : ℝ) := by
  have hN0 : 0 < N := by linarith
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  have hT : (0 : ℝ) < T N := by exact_mod_cast T_pos N
  have hH0 := hH_pos
  have h := Z_sumsq_le_T N hN0 ω (ev_gaussAll N ω hω) (ev_scEv N ω hω)
  have hVn : (V N : ℝ) ≤ nn N := by
    have h1 := ev_tn N ω hω
    have h2 := nn_ge N hN
    have : (V N : ℝ) = Cfg.Tn := rfl
    rw [this]; linarith
  have hq := q5_ge N hN
  have he := exp_two_le
  have hHN : (H N : ℝ) = Cfg.Hn := rfl
  rw [meanSquare_eq, div_le_iff₀ hn]
  refine h.trans ?_
  rw [hHN]
  have h1 : (Cfg.Hn : ℝ) * (N⁻¹ * (128 * (nn N : ℝ))) * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ)))
      ≤ (Cfg.Hn : ℝ) * (N⁻¹ * (128 * (nn N : ℝ))) * (64 * (2 * (nn N : ℝ)) * (8 / (T N : ℝ))) := by
    gcongr
    linarith
  have h2 : (Cfg.Hn : ℝ) * (N⁻¹ * (128 * (nn N : ℝ))) * (64 * (2 * (nn N : ℝ)) * (8 / (T N : ℝ)))
      = 1024 * (Cfg.Hn : ℝ) * (128 * (nn N : ℝ) / N) / (T N : ℝ) * (nn N : ℝ) := by
    field_simp
    ring
  have h3 : 1024 * (Cfg.Hn : ℝ) * (128 * (nn N : ℝ) / N) / (T N : ℝ) * (nn N : ℝ)
      ≤ 1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / (T N : ℝ) * (nn N : ℝ) := by
    gcongr
  exact h1.trans (h2.le.trans h3)

/-- On E the attention output has mean square at most 1024 H q_v / T (also used for integrability). -/
theorem Z_ms_le (N : ℝ) (hN : 1 ≤ N) (ω : Om N) (hω : ω ∈ Ev N) :
    meanSquare (nn N) (net N ω).Z ≤ 1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / (T N : ℝ) :=
  Z_ms_le_T N hN ω hω

/-- **The attention output's value-independence bound** (`fZ`, at its true size: K_Z = 1024 H and the factor 1/T, for any
    T ≥ 2 distinct tokens). -/
theorem fZ_ok (N : ℝ) (hN : 1 ≤ N) :
    Zf V H D T net Ev N ≤ 1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / T N := by
  have hq5 := q5_nonneg' N hN
  have hT : (0 : ℝ) < T N := by exact_mod_cast T_pos N
  have hH0 := hH_pos
  unfold Zf tE
  refine (integral_mono_of_nonneg (ae_of_all _ fun ω => ?_)
    (integrable_const (1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / T N)) (ae_of_all _ fun ω => ?_)).trans (le_of_eq ?_)
  · exact Set.indicator_nonneg (fun ω _ => meanSquare_nonneg _ _) ω
  · by_cases hω : ω ∈ Ev N
    · rw [Set.indicator_of_mem hω]; exact Z_ms_le N hN ω hω
    · rw [Set.indicator_of_notMem hω]; positivity
  · simp

/-- The Gaussian row independence removes the factor H lost by the pointwise W_v operator bound. -/
theorem fZ_ok_hfree_of (N : ℝ) (hN : 1 ≤ N) (ht : (Cfg.Tn : ℝ) ≤ N) :
    Zf V H D T net Ev N ≤ 8 * (q5 A r p V H D).1 N / T N := by
  have hN0 : 0 < N := by linarith
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  have hT : (0 : ℝ) < T N := by exact_mod_cast T_pos N
  have hsub : Ev N ⊆ ZGood N := by
    intro ω hω
    exact ⟨(ev_gaussAll N ω hω).1.1.1.1.1, ev_scEv N ω hω⟩
  have hcoord : ∀ i : Fin (nn N),
      ∫ ω, (Ev N).indicator (fun ω => ((net N ω).Z i) ^ 2) ω ∂(gaussPi (Idx N)) ≤
        N⁻¹ * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
    intro i
    exact (integral_mono_of_nonneg
      (ae_of_all _ fun ω => Set.indicator_nonneg (fun _ _ => sq_nonneg _) ω)
      (Z_coord_good N hN0 i).1
      (ae_of_all _ fun ω => by
        by_cases hω : ω ∈ Ev N
        · rw [Set.indicator_of_mem hω, Set.indicator_of_mem (hsub hω)]
        · rw [Set.indicator_of_notMem hω]
          exact Set.indicator_nonneg (fun _ _ => sq_nonneg _) ω)).trans (Z_coord_good N hN0 i).2
  unfold Zf tE
  simp_rw [meanSquare_eq]
  rw [show (Ev N).indicator (fun ω => (∑ i, (net N ω).Z i ^ 2) / nn N) =
      fun ω => (nn N : ℝ)⁻¹ * ∑ i, (Ev N).indicator (fun ω => ((net N ω).Z i) ^ 2) ω by
    funext ω
    by_cases hω : ω ∈ Ev N
    · rw [Set.indicator_of_mem hω]
      simp_rw [Set.indicator_of_mem hω]
      rw [div_eq_mul_inv]
      ring
    · simp [hω]]
  rw [integral_const_mul, integral_finset_sum]
  · calc
      (nn N : ℝ)⁻¹ * ∑ i, ∫ ω, (Ev N).indicator (fun ω => ((net N ω).Z i) ^ 2) ω ∂gaussPi (Idx N)
          ≤ (nn N : ℝ)⁻¹ * ∑ _i : Fin (nn N),
              N⁻¹ * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by gcongr; exact hcoord _
      _ = N⁻¹ * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ))) := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        field_simp
      _ ≤ 8 * (q5 A r p V H D).1 N / T N := by
        have hVn : (V N : ℝ) ≤ nn N := by
          have h1 : (V N : ℝ) = Cfg.Tn := rfl
          rw [h1]
          linarith [nn_ge N hN]
        have he := exp_two_le
        have hq := q5_ge N hN
        calc
          N⁻¹ * (64 * ((V N : ℝ) + nn N) * (Real.exp 2 / (T N : ℝ)))
              ≤ N⁻¹ * (64 * (2 * nn N) * (8 / (T N : ℝ))) := by gcongr <;> linarith
          _ = 8 * (128 * (nn N : ℝ) / N) / T N := by field_simp; ring
          _ ≤ 8 * (q5 A r p V H D).1 N / T N := by gcongr
  · intro i _
    refine Integrable.mono' (Z_coord_good N hN0 i).1
      ((meas_Z N i).pow_const 2 |>.indicator (measurableSet_Ev N) |>.aestronglyMeasurable)
      (ae_of_all _ fun ω => ?_)
    rw [Real.norm_eq_abs]
    by_cases hω : ω ∈ Ev N
    · rw [Set.indicator_of_mem hω, Set.indicator_of_mem (hsub hω)]
      exact le_of_eq (abs_of_nonneg (sq_nonneg _))
    · rw [Set.indicator_of_notMem hω]
      by_cases hg : ω ∈ ZGood N
      · rw [Set.indicator_of_mem hg]
        positivity
      · rw [Set.indicator_of_notMem hg]

theorem fZ_ok_hfree (N : ℝ) (hN : 1 ≤ N) :
    Zf V H D T net Ev N ≤ 8 * (q5 A r p V H D).1 N / T N := by
  by_cases ht : (Cfg.Tn : ℝ) ≤ N
  · exact fZ_ok_hfree_of N hN ht
  · have he : Ev N = ∅ := by ext ω; simp [Ev, ht]
    rw [show Zf V H D T net Ev N = 0 by simp [Zf, tE, he]]
    have hq := q5_nonneg' N hN
    have hT : (0 : ℝ) < T N := by exact_mod_cast T_pos N
    positivity

/-- **`BaseOnly`**: the base point's forward claims and the integrability, for the Gaussian witness. -/
theorem baseOnly : BaseOnly A r p V H D T net Ev (Cfg.Hn : ℝ) 1 8 1 := by
  obtain ⟨M0, M1, hM⟩ := score_bounds_ex
  have hH0 := hH_pos
  refine ⟨fun N hN => fS_ok N hN, fun N hN => fZ_ok_hfree N hN, fun N hN => fU_ok N hN, ?_, ?_, ?_, ?_,
    by positivity, by norm_num, by positivity, by norm_num⟩
  · exact integrable_ev _ (fun N => meas_ms _ (meas_Z N)) (fun N ω => meanSquare_nonneg _ _) (fun N hN =>
      ⟨1024 * (Cfg.Hn : ℝ) * (q5 A r p V H D).1 N / (T N : ℝ), fun ω hω => Z_ms_le N hN ω hω⟩)
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dO c)) (fun N => meas_ms _ (meas_dO N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨CZ, C0, C1, C2, hW⟩ := attn_wo_bounds M0 M1 hM N hN
    refine ⟨max C0 (max C1 C2), fun ω hω => ?_⟩
    obtain ⟨-, h0, h1, h2⟩ := hW ω hω
    fin_cases c
    · exact h0.trans (le_max_left _ _)
    · exact h1.trans ((le_max_left _ _).trans (le_max_right _ _))
    · exact h2.trans ((le_max_right _ _).trans (le_max_right _ _))
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dres c)) (fun N => meas_ms _ (meas_dres N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨Cr, Cy, hR⟩ := res_y_bounds M0 M1 hM N hN
    exact ⟨Cr, fun ω hω => (hR ω hω).1 c⟩
  · intro N c
    refine integrable_ev (fun N ω => meanSquare (H N * D N) ((net N ω).dy c)) (fun N => meas_ms _ (meas_dy N c))
      (fun N ω => meanSquare_nonneg _ _) (fun N hN => ?_) N
    obtain ⟨Cr, Cy, hR⟩ := res_y_bounds M0 M1 hM N hN
    exact ⟨Cy, fun ω hω => (hR ω hω).2 c⟩

end TensorEngine.Rules.TrainedAttn.Gw
