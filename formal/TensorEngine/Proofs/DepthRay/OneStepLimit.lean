/- The α = 1 trained one-step limit of the executed single-matrix pre-norm stack (c = c₀/L, η_W = η₀L).

   On the truncated weights (`tW`, blocks with ‖W_k/√n‖ ≤ R), every n:
   * the init stream and backward signals converge to their zero-branch values in L² at rate L^-1/2
     (`init_fwd_L2`, `init_bwd_L2`), by leave-two-out block sign flips (`flip_sum_ms`): the increment of block l is
     odd under flipping block l once its coefficient is computed with blocks l, m removed, and that changes it by
     O(c²) in L² (`nrm_tX_diff_le`, `netDk_loo_L2`, `hadamard_loo`);
   * the step-1 stream has O(c) leave-one-out sensitivity in L² (`x1_loo_L2`), so its init-weight noise
     Σ_l c(1 − ω) W_l y(x¹_l)/√n is O(L^-1/2) in L² (`noise_L2`);
   * Gronwall around the noise (`gronwall_noise`) gives the trained one-step stream and output within O(L^-1/2) in L²
     of the zero-init-branch network (`d1_one_step`), which is an exact Euler scheme (`zero_branch_one_step`). -/
import TensorEngine.Proofs.DepthRay.OneStepLimit.Step1Stream

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.DepthRay

open Programs (Idx matsLaw)
open Programs.PreNorm
open Programs.ResNet (nrm nrm_nonneg nrm_sq nrm_smul abs_avg_le nrm_add_le nrm_sub_le nrm_le_mul Bounds ms_nonneg'
  nrm_act_sub_le)
open Rules.TrainedDeep (crossN)
open Rates (lip_nonneg)

section Main

variable {act dact dl : ℝ → ℝ} {A Bd Bl Bd2 Bl2 ε γ : ℝ}

/-- **(d1) The α = 1 trained one-step limit** (c = c₀/L, η_W = η₀L, the engine's α = 1 rates of
    `depth_ray_sgd_exponents`): on the event that every block has ‖W_k/√n‖ ≤ R, the executed network after one SGD
    step is within O(L^-1/2) in L² of the one-step network grown from zero init branches (same u, v):
    E[1_E ms(x¹_l − x̃¹_l)] + E[1_E |f¹ − f̃¹|²] ≤ C/L for every l ≤ L and every width n. -/
theorem d1_one_step (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R U V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (ηu η0 ηv ω : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm u ≤ U → nrm v ≤ V → ∀ l ≤ L,
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1 l i
            - xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1 l i)) Ws ∂matsLaw L n
        + ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => (netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
            - netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.2) ^ 2) Ws
          ∂matsLaw L n ≤ C / L := by
  set U' := max U 0
  set V' := max V 0
  have hU' : 0 ≤ U' := le_max_right _ _
  have hV' : 0 ≤ V' := le_max_right _ _
  obtain ⟨Cs, hCs0, hCs⟩ := stream1_L2 (ηu := ηu) (ηv := ηv) (ω := ω) (γ := γ) hb hd2 hl2 hε hc0 hR hV' η0
  obtain ⟨CI, hCI0, hCI⟩ := init_fwd_L2 hb hε hc0 hR (γ := γ) (dl := dl)
  have hA := hb.hA
  have hBd := hb.hBd
  have hBl := hb.hBl
  have hBl2 := lip_nonneg hl2
  set K := 2 * |γ| / Real.sqrt ε
  set Db := Real.exp (c0 * Bd * K * R) * (Bl * V')
  have hDb0 : 0 ≤ Db := by positivity
  set P1 := |ηv| * (Bl2 * V' * (U' + c0 * A * |γ| * R) + Bl)
    * (|1 - ω| * U' + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * c0| * (Db * (A * |γ|))))
  set P2 := |1 - ω| * V' + |ηv| * Bl * U'
  refine ⟨Cs + (2 * (P1 ^ 2 * CI) + 2 * (P2 ^ 2 * Cs)), by positivity, ?_⟩
  intro L n hL hn u v hu hv l hl
  have hu' : nrm u ≤ U' := hu.trans (le_max_left _ _)
  have hv' : nrm v ≤ V' := hv.trans (le_max_left _ _)
  have hLr : (0 : ℝ) < L := by exact_mod_cast hL
  set c := c0 / L
  have hc : 0 ≤ c := by positivity
  have hcL : c * L ≤ c0 := (div_mul_cancel₀ c0 hLr.ne').le
  have hηc : η0 * L * c = η0 * c0 := by simp only [c]; field_simp
  have hDb : ∀ (Ws : Idx L n → ℝ), ∀ k ≤ L, nrm (netDk act dact dl ε γ c L (tW R ∅ Ws) u v k) ≤ Db :=
    fun Ws k hk => (nrm_tD_le u v ∅ Ws hε hb hc hcL hR k hk).trans (by
      show _ ≤ Real.exp (c0 * Bd * K * R) * (Bl * V')
      gcongr)
  set E := {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}
  -- integrability of the dominating terms
  have heS : ∀ j, j ≤ L → MemLp (fun Ws => nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v j)) 2
      (matsLaw L n) := fun j hj =>
    memLp_nrm (fun i => (x1_meas hb hd2 hl2 R u v ∅ j i).sub measurable_const)
      (B := |1 - ω| * nrm u + |ηu| * Db + c0 * A * |γ| * (|1 - ω| * R + |η0 * L * c| * (Db * (A * |γ|)))
        + nrm (fun i => netX act ε γ c (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.1
          (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).1 j i))
      fun Ws => (nrm_sub_le _ _).trans (add_le_add (nrm_x1_le hn hε hb hc hcL hR u v ∅ Ws (hDb Ws) hDb0 j hj) le_rfl)
  have hx0 : MemLp (fun Ws : Idx L n → ℝ => nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)) 2 (matsLaw L n) :=
    memLp_nrm (fun i => (netX_meas_of (measurable_act hb) (fun k i j => tW_meas ∅ k i j) (u := fun _ => u)
      (fun _ => measurable_const) L i).sub measurable_const) (B := nrm u + c0 * A * |γ| * R + nrm u) fun Ws =>
      (nrm_sub_le _ _).trans (add_le_add (nrm_netX_le_avg (tW R ∅ Ws) u (fun _ => R) hε.le hb (fun _ => hR)
        (fun l _ => tW_opNormLe R ∅ Ws l) hR (by rwa [abs_of_nonneg hc])
        (le_of_eq (by rw [sum_const, card_range, nsmul_eq_mul, mul_comm])) L le_rfl) le_rfl)
  -- the stream
  have h1 : ∫ Ws, E.indicator (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ c L ηu (η0 * L) ηv ω
        (u, wOf Ws, v) 1 l i - xRun act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1 l i)) Ws
      ∂matsLaw L n ≤ Cs / L := by
    refine (integral_mono_of_nonneg (ae_of_all _ fun Ws => Set.indicator_nonneg (fun _ _ => ms_nonneg' _) Ws)
      (heS l hl).integrable_sq (ae_of_all _ fun Ws => ?_)).trans (hCs L n hL hn u v hv' l hl)
    dsimp only
    by_cases hW : Ws ∈ E
    · rw [Set.indicator_of_mem hW, ← tW_empty_eq hW, ← nrm_sq]
      exact le_rfl
    · rw [Set.indicator_of_notMem hW]
      exact sq_nonneg _
  -- the output
  have hf : ∀ Ws, |netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, tW R ∅ Ws, v)).2.2
      - netOut act ε γ c L (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).1
        (stepWD act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v)).2.2|
      ≤ P1 * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i)
        + P2 * nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v L) := fun Ws => by
    have := out1_pw (ηu := ηu) (ηW := η0 * L) (ηv := ηv) (ω := ω) hn hε hb hl2 hc hcL hR u v hu' hv' Ws hDb0 (hDb Ws)
    rwa [hηc] at this
  have i1 := ((hx0.const_mul P1).integrable_sq.const_mul 2)
  have i2 := (((heS L le_rfl).const_mul P2).integrable_sq.const_mul 2)
  have h2 : ∫ Ws, E.indicator (fun Ws => (netOut act ε γ c L (run act dact dl ε γ c L ηu (η0 * L) ηv ω
          (u, wOf Ws, v) 1).2.1 (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
        - netOut act ε γ c L (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).1
          (run act dact dl ε γ c L ηu (η0 * L) ηv ω (u, fun _ _ _ => 0, v) 1).2.2) ^ 2) Ws ∂matsLaw L n
      ≤ 2 * (P1 ^ 2 * CI) / L + 2 * (P2 ^ 2 * Cs) / L := by
    refine (integral_mono_of_nonneg (ae_of_all _ fun Ws => Set.indicator_nonneg (fun _ _ => sq_nonneg _) Ws)
      (i1.add i2) (ae_of_all _ fun Ws => ?_)).trans ?_
    · by_cases hW : Ws ∈ E
      · rw [Set.indicator_of_mem hW, ← tW_empty_eq hW]
        have h0 := hf Ws
        have := sq_le_two_mul_add (abs_nonneg _) h0
        rw [sq_abs] at this
        exact this
      · rw [Set.indicator_of_notMem hW]
        have := sq_nonneg (P1 * nrm (fun i => netX act ε γ c (tW R ∅ Ws) u L i - u i))
        have := sq_nonneg (P2 * nrm (eS act dact dl ε γ c L ηu (η0 * L) ηv ω u (tW R ∅ Ws) v L))
        simp only [Pi.add_apply]
        positivity
    · simp only [Pi.add_apply]
      rw [integral_add i1 i2, integral_const_mul, integral_const_mul]
      simp_rw [mul_pow P1, mul_pow P2]
      rw [integral_const_mul, integral_const_mul, mul_div_assoc, mul_div_assoc, mul_div_assoc, mul_div_assoc]
      gcongr
      · exact hCI L n hL hn u L le_rfl
      · exact hCs L n hL hn u v hv' L le_rfl
  calc _ ≤ Cs / L + (2 * (P1 ^ 2 * CI) / L + 2 * (P2 ^ 2 * Cs) / L) := add_le_add h1 h2
    _ = _ := by ring

/-- The zero-init-branch network's output after one step, in closed form: f̃¹ = ⟨ṽ¹, (1 − ω)u + β_L v⟩_n with
    ṽ¹ = (1 − ω)v − η_v ℓ'(⟨v, u⟩_n) u (`zero_branch_one_step`). -/
lemma zero_branch_out (hn : 0 < n) (c : ℝ) (L : ℕ) (ηu ηW ηv ω : ℝ) (u v : Fin n → ℝ) :
    netOut act ε γ c L (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).2.1
        (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).1
        (run act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v) 1).2.2
      = crossN (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
          (fun i => (1 - ω) * u i + zbeta act dl ε γ c ηu ηW ω u v L * v i) := by
  have hx := zero_branch_one_step act dact dl ε γ c L ηu ηW ηv ω hn u v L
  have h0 : netOut act ε γ c L (fun _ _ _ => 0) u v = crossN v u := by
    rw [netOut_eq, netX_zero]
    rfl
  unfold xRun at hx
  rw [netOut_eq, hx, crossN]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  show (stepWD act dact dl ε γ c L ηu ηW ηv ω (u, fun _ _ _ => 0, v)).2.2 i * _ = _
  rw [stepWD_v]
  simp only [h0, netX_zero]

/-- **The first trained-limit statement** (α = 1, every n): on the operator-norm event the one-step trained stream is
    within O(L^-1/2) in L² of the explicit Euler stream (1 − ω)u + β_l v (`zbeta`, the Euler scheme of
    β' = −c₀²η₀ ℓ'(f̃⁰) κ_n(β)), and the output of ⟨ṽ¹, (1 − ω)u + β_L v⟩_n. -/
theorem d1_euler (hb : Bounds act dact dl A Bd Bl) (hd2 : ∀ x y, |dact x - dact y| ≤ Bd2 * |x - y|)
    (hl2 : ∀ x y, |dl x - dl y| ≤ Bl2 * |x - y|) (hε : 0 < ε) {c0 R U V : ℝ} (hc0 : 0 ≤ c0) (hR : 0 ≤ R)
    (ηu η0 ηv ω : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ (L n : ℕ), 0 < L → 0 < n → ∀ u v : Fin n → ℝ, nrm u ≤ U → nrm v ≤ V → ∀ l ≤ L,
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => Programs.Stab.ms (fun i => xRun act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1 l i
            - ((1 - ω) * u i + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v l * v i))) Ws ∂matsLaw L n ≤ C / L ∧
      ∫ Ws, {Ws : Idx L n → ℝ | ∀ k, Programs.Stab.OpNormLe (fun i j => wOf Ws k i j / Real.sqrt n) R}.indicator
          (fun Ws => (netOut act ε γ (c0 / L) L (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).1
              (run act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω (u, wOf Ws, v) 1).2.2
            - crossN (fun i => (1 - ω) * v i - ηv * (dl (crossN v u) * u i))
                (fun i => (1 - ω) * u i + zbeta act dl ε γ (c0 / L) ηu (η0 * L) ω u v L * v i)) ^ 2) Ws
          ∂matsLaw L n ≤ C / L := by
  obtain ⟨C, hC0, hC⟩ := d1_one_step (γ := γ) (U := U) (V := V) hb hd2 hl2 hε hc0 hR ηu η0 ηv ω
  refine ⟨C, hC0, fun L n hL hn u v hu hv l hl => ?_⟩
  have h := hC L n hL hn u v hu hv l hl
  rw [zero_branch_one_step act dact dl ε γ (c0 / L) L ηu (η0 * L) ηv ω hn u v l,
    zero_branch_out hn (c0 / L) L ηu (η0 * L) ηv ω u v] at h
  exact ⟨le_trans (le_add_of_nonneg_right (integral_nonneg fun Ws => Set.indicator_nonneg
    (fun _ _ => sq_nonneg _) Ws)) h, le_trans (le_add_of_nonneg_left (integral_nonneg fun Ws =>
      Set.indicator_nonneg (fun _ _ => ms_nonneg' _) Ws)) h⟩

end Main

end TensorEngine.DepthRay

