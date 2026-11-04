/- The prefix's per-op claims (tokens, embed, ln, W_q, W_k, W_v) for `qAll`, and the uniform bounds they give through the
   prefix's own evaluation (`attn_prefix_bounds`). -/
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.RuleCheck.ConcreteAttnRule
import TensorEngine.Proofs.TrainedAttention.Claims1

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

theorem q0_change (S : Scales A r p V H D T ed hk) :
    ChangeR A r (q0 V) (one, none, none, none, none) ∧ Lower A r (q0 V).1 one := by
  obtain ⟨c, hc, hV⟩ := size_le S.sV
  refine ⟨⟨upper_one_of_bound 1 fun N hN => ?_, fun N _ => rfl, fun N _ => rfl, fun N _ => rfl, fun N _ => rfl⟩,
    ⟨1 / c, by positivity, fun N hN => ?_⟩⟩
  · have := size_one_le S.sV N hN
    show 1 / (V N : ℝ) ≤ 1
    rw [div_le_one (by linarith)]; exact this
  · have h1 := hV N hN
    simp only [val_one, mul_zero, Real.rpow_zero, mul_one] at h1 ⊢
    show 1 / c ≤ 1 / (V N : ℝ)
    have := size_one_le S.sV N hN
    exact one_div_le_one_div_of_le (by linarith) h1

theorem rhoE_bound (S : Scales A r p V H D T ed hk) :
    ∃ Cρ, ∀ N : ℝ, 1 ≤ N → 1 ≤ rho (PE V H D) (fun _ => 1) N ∧ rho (PE V H D) (fun _ => 1) N ≤ Cρ := by
  obtain ⟨c, hc, hV⟩ := size_le S.sV
  refine ⟨max 1 (64 * (c + c ^ 2)), fun N hN => ⟨one_le_rho _ _ _, ?_⟩⟩
  unfold rho PE
  apply max_le_max le_rfl
  rw [div_one]
  have hV1 := hV N hN
  simp only [val_one, Real.rpow_zero, mul_one] at hV1
  have hn := size_one_le S.sn N hN
  have hV0 : (0 : ℝ) ≤ V N := Nat.cast_nonneg _
  have h2 : (V N : ℝ) ^ 2 / (nd H D N : ℝ) ≤ c ^ 2 := by
    rw [div_le_iff₀ (by linarith)]
    nlinarith [pow_le_pow_left₀ hV0 hV1 2]
  nlinarith

theorem upper_PE (S : Scales A r p V H D T ed hk) : Upper A r (PE V H D) one := by
  obtain ⟨Cρ, h⟩ := rhoE_bound S
  refine upper_one_of_bound Cρ fun N hN => ?_
  have := (h N hN).2
  unfold rho at this
  rw [div_one] at this
  exact (le_max_right _ _).trans this

theorem q1_eq_rpow : q1 p V H D = linQ p.ke p.sE p.aE p.gE V (rho (PE V H D) (fun _ => 1)) (PE V H D)
    (fun N => N ^ val A r one) (q0 V) := by
  simp only [val_one, Real.rpow_zero]; rfl

/-- **The prefix's claims**, from the scales. -/
theorem prefix_claims (S : Scales A r p V H D T ed hk) :
    LinearInitClaims A r (q0 V) (q1 p V H D) one one one one one one [one] ∧
    LinearInitLower A r (q0 V) (q1 p V H D) one one one ∧
    NormClaims A r (q1 p V H D) (q2 p V H D) one one ∧
    LinearInitClaims A r (q2 p V H D) (q3 A r p V H D) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1] ∧
    LinearInitClaims A r (q2 p V H D) (q4 A r p V H D) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1] ∧
    LinearInitClaims A r (q2 p V H D) (q5 A r p V H D) (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one
      (Attn.width 1) (Attn.width (1/2)) [Attn.width 1] := by
  have n0 : Nonneg (q0 V).1 ∧ Nonneg (q0 V).2.1 ∧ Nonneg (q0 V).2.2.1 ∧ Nonneg (q0 V).2.2.2.1 ∧
      Nonneg (q0 V).2.2.2.2 :=
    ⟨fun N _ => by simp [q0], fun N _ => le_rfl, fun N _ => le_rfl, fun N _ => le_rfl, fun N _ => le_rfl⟩
  obtain ⟨CE, hCE⟩ := rhoE_bound S
  obtain ⟨CS, hCS⟩ := rhoS_bound S
  have n2 := q2_nonneg S
  have hGqV : UpperSum A r (fun N => (V N : ℝ) ^ 2) [one] := upperSum_one (upper_size_sq S.sV)
  have hGqn : UpperSum A r (fun N => (nd H D N : ℝ) ^ 2) [Attn.width 1] := upperSum_one (upper_size_sq S.sn)
  have hE : LinearInitClaims A r (q0 V) (q1 p V H D) one one one one one one [one] := by
    rw [q1_eq_rpow (A := A) (r := r)]
    exact linQ_claims _ _ _ _ _ _ _ _ one one one one one [one] S.ke S.sE S.aE S.gE CE hCE (upper_PE S)
      (fun N _ => by unfold PE; positivity) hGqV n0
  have hW : ∀ (k s a g : ℝ → ℝ), Upper A r (fun N => k N ^ 2) one →
      Upper A r (fun N => s N ^ 2) (Attn.width (-1/2)) → Upper A r (fun N => a N ^ 2) (Attn.width (-1)) →
      Upper A r (fun N => g N ^ 2) (Attn.width (-1)) →
      LinearInitClaims A r (q2 p V H D) (linQ k s a g (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D))
        (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one (Attn.width 1) (Attn.width (1/2))
        [Attn.width 1] := fun k s a g hk hs ha hg =>
    linQ_claims k s a g (nd H D) _ _ (q2 p V H D) _ _ one (Attn.width 1) _ _ hk hs ha hg CS hCS (upper_PS S)
      PS_nonneg hGqn n2
  refine ⟨hE, ?_, ?_, hW _ _ _ _ S.kq S.sQ S.aQ S.gQ, hW _ _ _ _ S.kk S.sK S.aK S.gK,
    hW _ _ _ _ S.kv S.sV' S.aV S.gV⟩
  · -- the embedding's init identity from below
    refine ⟨fun N => p.sE N ^ 2, fun N => p.ke N ^ 2 * rho (PE V H D) (fun _ => 1) N, fun N => N ^ val A r one,
      S.sEL, ?_, fun N _ => rfl, fun N _ => ?_⟩
    · have := lower_fmul (q := fun N => p.ke N ^ 2) (ρ := rho (PE V H D) (fun _ => 1)) (c := 1) one_pos
        (fun N hN => one_le_rho _ _ _) S.keL
      obtain ⟨c, hc, h⟩ := this
      refine ⟨c, hc, fun N hN => ?_⟩
      have h1 := h N hN
      have h2 := mul_comm (p.ke N ^ 2) (rho (PE V H D) (fun _ => 1) N)
      simp only at h1 ⊢
      linarith
    · simp only [q1, linQ, val_one, Real.rpow_zero]
  · -- ln
    obtain ⟨Ck, hCk0, hCk⟩ := bound_of_upper_one S.ke
    obtain ⟨Cs, hCs0, hCs⟩ := bound_of_upper_one S.sE
    obtain ⟨cx, hcx, hxl⟩ := lower_one_bound S.xl
    have hC1 : ∀ N : ℝ, 1 ≤ N → (q1 p V H D).1 N ≤ Ck * CE * Cs := fun N hN => by
      have hV := size_one_le S.sV N hN
      have hiV : 1 / (V N : ℝ) ≤ 1 := by rw [div_le_one (by linarith)]; exact hV
      have hiV0 : 0 ≤ 1 / (V N : ℝ) := by positivity
      have hρ := hCE N hN
      simp only [q1, linQ, q0]
      have a1 := hCk N hN
      have a2 := hCs N hN
      have hr0 : 0 ≤ rho (PE V H D) (fun _ => 1) N := by linarith [hρ.1]
      have hCE0 : 0 ≤ CE := le_trans zero_le_one (hρ.1.trans hρ.2)
      calc p.ke N ^ 2 * rho (PE V H D) (fun _ => 1) N * p.sE N ^ 2 * (1 * (1 / (V N : ℝ)))
          ≤ Ck * CE * Cs * (1 * 1) := by
            apply mul_le_mul _ (by nlinarith) (by positivity)
              (mul_nonneg (mul_nonneg hCk0 hCE0) hCs0)
            exact mul_le_mul (mul_le_mul a1 hρ.2 hr0 hCk0) a2 (sq_nonneg _) (mul_nonneg hCk0 hCE0)
        _ = Ck * CE * Cs := by ring
    have hrel0 : ∀ b : ℝ → ℝ, Nonneg b → Nonneg (relQ p.γ p.xl b) := fun b hb N hN => by
      have := lower_pos S.xl N hN
      have := hb N hN
      unfold relQ; exact mul_nonneg (by positivity) (le_min (by positivity) (by norm_num))
    have n1 : ∀ c, Nonneg (chq (q1 p V H D) c) := by
      have h := fun N (hN : 1 ≤ N) => linQ_nonneg p.ke p.sE p.aE p.gE V (rho (PE V H D) (fun _ => 1)) (PE V H D)
        (fun _ => 1) (q0 V) N (le_trans zero_le_one (one_le_rho _ _ _)) (by unfold PE; positivity) zero_le_one
        (n0.1 N hN) (n0.2.1 N hN) (n0.2.2.1 N hN) (n0.2.2.2.1 N hN) (n0.2.2.2.2 N hN)
      intro c; fin_cases c
      · exact fun N hN => (h N hN).2.1
      · exact fun N hN => (h N hN).2.2.1
      · exact fun N hN => (h N hN).2.2.2.1
      · exact fun N hN => (h N hN).2.2.2.2
    refine ⟨fun N => p.γ N ^ 2, fun N => 2 * p.aG N ^ 2, fun c => relQ p.γ p.xl (chq (q1 p V H D) c), 1,
      8 * (Ck * CE * Cs / cx), 8, S.γ, ?_, ⟨nonneg_sq _, fun N _ => by positivity, fun c => ⟨hrel0 _ (n1 c), n1 c⟩⟩,
      ⟨n2.2.1, n2.2.2.1, n2.2.2.2.1, n2.2.2.2.2⟩, fun N _ => by simp [q2], fun c N hN => ?_, fun c N hN => ?_, fun c N hN => ?_⟩
    · have := upper_cmul (q := fun N => p.aG N ^ 2) (c := 2) (by norm_num) S.aG
      exact this
    · -- relative reading
      have hb := n1 c N hN
      have hx := hxl N hN
      have hx0 : 0 < p.xl N := by linarith
      have hq1 := hC1 N hN
      have hq10 : 0 ≤ (q1 p V H D).1 N := by
        simp only [q1, linQ, q0]
        have := one_le_rho (PE V H D) (fun _ => 1) N
        have := size_one_le S.sV N hN
        apply mul_nonneg (mul_nonneg (mul_nonneg (sq_nonneg _) (by linarith)) (sq_nonneg _)); positivity
      unfold relQ
      have hm : min (4 * chq (q1 p V H D) c N / p.xl N) 4 ≤ 4 * chq (q1 p V H D) c N / p.xl N := min_le_left _ _
      have hg := sq_nonneg (p.γ N)
      have h1 : 2 * p.γ N ^ 2 * min (4 * chq (q1 p V H D) c N / p.xl N) 4 * (q1 p V H D).1 N
          ≤ 2 * p.γ N ^ 2 * (4 * chq (q1 p V H D) c N / p.xl N) * (Ck * CE * Cs) := by
        apply mul_le_mul (mul_le_mul_of_nonneg_left hm (by positivity)) hq1 hq10
        exact mul_nonneg (by positivity) (by positivity)
      have h2 : 2 * p.γ N ^ 2 * (4 * chq (q1 p V H D) c N / p.xl N) * (Ck * CE * Cs)
          ≤ 8 * (Ck * CE * Cs / cx) * (p.γ N ^ 2 * chq (q1 p V H D) c N) := by
        have e1 : 2 * p.γ N ^ 2 * (4 * chq (q1 p V H D) c N / p.xl N) * (Ck * CE * Cs)
            = 8 * (Ck * CE * Cs) * (p.γ N ^ 2 * chq (q1 p V H D) c N) / p.xl N := by ring
        have e2 : 8 * (Ck * CE * Cs / cx) * (p.γ N ^ 2 * chq (q1 p V H D) c N)
            = 8 * (Ck * CE * Cs) * (p.γ N ^ 2 * chq (q1 p V H D) c N) / cx := by ring
        rw [e1, e2]
        have hCE0 : 0 ≤ CE := le_trans zero_le_one ((hCE N hN).1.trans (hCE N hN).2)
        have hnum : 0 ≤ 8 * (Ck * CE * Cs) * (p.γ N ^ 2 * chq (q1 p V H D) c N) :=
          mul_nonneg (mul_nonneg (by norm_num) (mul_nonneg (mul_nonneg hCk0 hCE0) hCs0)) (mul_nonneg hg hb)
        exact div_le_div_of_nonneg_left hnum hcx hx
      linarith
    · unfold relQ
      have hm : min (4 * chq (q1 p V H D) c N / p.xl N) 4 ≤ 4 := min_le_right _ _
      have hg := sq_nonneg (p.γ N)
      nlinarith
    · fin_cases c
      · show relQ p.γ p.xl (q1 p V H D).2.1 N + 2 * p.aG N ^ 2 ≤ relQ p.γ p.xl (q1 p V H D).2.1 N + 2 * p.aG N ^ 2
        exact le_rfl
      · show relQ p.γ p.xl (q1 p V H D).2.2.1 N ≤ relQ p.γ p.xl (q1 p V H D).2.2.1 N + 0
        simp
      · show relQ p.γ p.xl (q1 p V H D).2.2.2.1 N ≤ relQ p.γ p.xl (q1 p V H D).2.2.2.1 N + 0
        simp
      · show relQ p.γ p.xl (q1 p V H D).2.2.2.2 N ≤ relQ p.γ p.xl (q1 p V H D).2.2.2.2 N + 0
        simp

end TensorEngine.Rules.TrainedAttn
