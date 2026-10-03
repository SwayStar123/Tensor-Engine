/- The Gaussian attention witness, part 7: `BaseOnly` -- the base point's forward claims (scores, attention output,
   logits) and the integrability of the downstream mean squares -- for the Gaussian witness network. -/
import TensorEngine.Proofs.TrainedAttention.GaussBase

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 8000000

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedAttn.Gw

open Exp Claims TensorEngine.Rules Ops Trained.Witness

theorem NW_eq (N : ℝ) : NW A r N = N := by simp [NW, val_w]

theorem Ev_empty (N : ℝ) (h : ¬ 1 ≤ N) : Ev N = ∅ := by ext ω; simp [Ev, h]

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

/-- q3, q4, q5 are at least 1 on the witness. -/
theorem q_ge_one (N : ℝ) (hN : 1 ≤ N) (k s : ℝ → ℝ) (a g : ℝ → ℝ) (hk : ∀ N, k N = 1) (hs : ∀ N, s N = (Real.sqrt N)⁻¹) :
    1 ≤ (linQ k s a g (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D)).1 N := by
  have hN0 : 0 < N := by linarith
  show 1 ≤ k N ^ 2 * rho (PS H D) (NW A r) N * s N ^ 2 * (NW A r N * (q2 p V H D).1 N)
  rw [hk, hs, NW_eq]
  have h2 : (q2 p V H D).1 N = 1 := by simp [q2, p]
  rw [h2, inv_pow, Real.sq_sqrt hN0.le]
  have hρ := one_le_rho (PS H D) (NW A r) N
  have : N⁻¹ * (N * 1) = 1 := by field_simp
  calc (1 : ℝ) ≤ rho (PS H D) (NW A r) N := hρ
    _ = 1 ^ 2 * rho (PS H D) (NW A r) N * N⁻¹ * (N * 1) := by field_simp

theorem q3_ge (N : ℝ) (hN : 1 ≤ N) : 1 ≤ (q3 A r p V H D).1 N :=
  q_ge_one N hN p.kq p.sQ p.aQ p.gQ (fun _ => rfl) (fun _ => rfl)
theorem q4_ge (N : ℝ) (hN : 1 ≤ N) : 1 ≤ (q4 A r p V H D).1 N :=
  q_ge_one N hN p.kk p.sK p.aK p.gK (fun _ => rfl) (fun _ => rfl)

theorem q5_nonneg' (N : ℝ) (hN : 1 ≤ N) : 0 ≤ (q5 A r p V H D).1 N := by
  have h : 1 ≤ (q5 A r p V H D).1 N := q_ge_one N hN p.kv p.sV p.aV p.gV (fun _ => rfl) (fun _ => rfl)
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

theorem nn_le (N : ℝ) (hN : 1 ≤ N) : (nn N : ℝ) ≤ 6 * N := by
  have h := D_le N hN
  have : (nn N : ℝ) = 2 * (D N : ℝ) := by simp [nn, H]
  linarith

/-- **The scores' CLT bound** (`fS`, with K_S = 36). -/
theorem fS_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => msHT (net N ω).S) N
      ≤ 36 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by
  have hN0 : 0 < N := by linarith
  set B : ℝ := (1 / (D N : ℝ)) ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) with hB
  have hHT : (0 : ℝ) < (H N : ℝ) * (T N : ℝ) := by simp [H, T]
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
  have hn := nn_le N hN
  have hn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hq : (1 : ℝ) ≤ (q3 A r p V H D).1 N * (q4 A r p V H D).1 N := by
    have a := q3_ge N hN
    have b := q4_ge N hN
    nlinarith
  have hfrac : (nn N : ℝ) ^ 2 / N ^ 2 ≤ 36 := by
    rw [div_le_iff₀ (by positivity)]
    nlinarith
  have hκ : p.κ N = 1 / (D N : ℝ) := rfl
  calc B = p.κ N ^ 2 * (D N : ℝ) * ((nn N : ℝ) ^ 2 / N ^ 2) := by rw [hB, hκ]
    _ ≤ p.κ N ^ 2 * (D N : ℝ) * 36 := mul_le_mul_of_nonneg_left hfrac hκD
    _ = 36 * (p.κ N ^ 2 * (D N : ℝ)) * 1 := by ring
    _ ≤ 36 * (p.κ N ^ 2 * (D N : ℝ)) * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) :=
        mul_le_mul_of_nonneg_left hq (by positivity)
    _ = 36 * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N) := by ring

/-- **The logits' CLT bound** (`fU`, with K_U = 1). -/
theorem fU_ok (N : ℝ) (hN : 1 ≤ N) :
    tE Ev (fun N ω => meanSquare (V N) (net N ω).lg) N
      ≤ 1 * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2 := by
  have hN0 : 0 < N := by linarith
  have hV : (0 : ℝ) < V N := by simp [V]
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

/-- On E the attention output has mean square at most T times the values' bound. -/
theorem Z_ms_le (N : ℝ) (hN : 1 ≤ N) (ω : Om N) (hω : ω ∈ Ev N) :
    meanSquare (nn N) (net N ω).Z ≤ 2 * (q5 A r p V H D).1 N := by
  have hNW := NW_pos (A := A) (r := r) N hN
  obtain ⟨-, -, -, -, hv⟩ := prefix_chain A r p V H D T N hNW (net N ω) (ev_cond N hN ω hω)
  have hn : (0 : ℝ) < nn N := by exact_mod_cast nn_pos N
  have h := sum_sq_jensen_head (H := H N) (D := D N) (T := T N) (fun hd s => (net N ω).P hd s)
    (fun s => (net N ω).v s) 1 (fun hd s => P_nonneg N ω hd s) (fun hd => P_sum N ω hd)
    (fun hd s => P_le_one N ω hd s)
  have e : ∑ i, ((net N ω).Z i) ^ 2 = ∑ i, (∑ s, (net N ω).P (headOf i) s * (net N ω).v s i) ^ 2 := rfl
  rw [meanSquare_eq, div_le_iff₀ hn]
  rw [e]
  refine h.trans ?_
  rw [one_mul]
  have hs : ∀ s, ∑ i, ((net N ω).v s i) ^ 2 ≤ (q5 A r p V H D).1 N * nn N := fun s => by
    have := (hv s).1
    rw [meanSquare_eq, div_le_iff₀ hn] at this
    exact this
  calc ∑ s, ∑ i, ((net N ω).v s i) ^ 2 ≤ ∑ _s : Fin (T N), (q5 A r p V H D).1 N * nn N :=
        Finset.sum_le_sum fun s _ => hs s
    _ = 2 * (q5 A r p V H D).1 N * nn N := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        have : (T N : ℝ) = 2 := by simp [T]
        rw [this]; ring

/-- **The attention output's value-independence bound** (`fZ`, with K_Z = 4 and T = 2 keys). -/
theorem fZ_ok (N : ℝ) (hN : 1 ≤ N) :
    Zf V H D T net Ev N ≤ 4 * (q5 A r p V H D).1 N / T N := by
  have hq5 := q5_nonneg' N hN
  have hT : (T N : ℝ) = 2 := by simp [T]
  rw [hT]
  have : Zf V H D T net Ev N ≤ 2 * (q5 A r p V H D).1 N := by
    unfold Zf tE
    refine (integral_mono_of_nonneg (ae_of_all _ fun ω => ?_) (integrable_const (2 * (q5 A r p V H D).1 N))
      (ae_of_all _ fun ω => ?_)).trans (le_of_eq ?_)
    · exact Set.indicator_nonneg (fun ω _ => meanSquare_nonneg _ _) ω
    · by_cases hω : ω ∈ Ev N
      · rw [Set.indicator_of_mem hω]; exact Z_ms_le N hN ω hω
      · rw [Set.indicator_of_notMem hω]; positivity
    · simp
  linarith

/-- **`BaseOnly`**: the base point's forward claims and the integrability, for the Gaussian witness. -/
theorem baseOnly : BaseOnly A r p V H D T net Ev 2 36 4 1 := by
  obtain ⟨M0, M1, hM⟩ := score_bounds_ex
  refine ⟨fun N hN => fS_ok N hN, fun N hN => fZ_ok N hN, fun N hN => fU_ok N hN, ?_, ?_, ?_, ?_,
    by norm_num, by norm_num, by norm_num, by norm_num⟩
  · exact integrable_ev _ (fun N => meas_ms _ (meas_Z N)) (fun N ω => meanSquare_nonneg _ _) (fun N hN =>
      ⟨2 * (q5 A r p V H D).1 N, fun ω hω => Z_ms_le N hN ω hω⟩) 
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
