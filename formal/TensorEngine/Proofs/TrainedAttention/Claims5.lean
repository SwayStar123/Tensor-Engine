/- The remaining per-op claims of the trained attention block (W_o, the residual add, ln_f, the unembedding) for `qAll`, and
   the uniform constants of the prefix. The quantities of these four ops are the realisation's truncated expectations
   (`q10` … `q13`); each claim integrates the pointwise bound on the event E (`down_pointwise`, `norm_local`,
   `linQ_dominates`) with `tE_le1` / `tE_le2` / `tE_le_min`. -/
import TensorEngine.Proofs.TrainedAttention.Claims2
import TensorEngine.Proofs.TrainedAttention.Claims3
import TensorEngine.Proofs.TrainedAttention.Claims4Basic
import TensorEngine.Proofs.TrainedAttention.ModelHd

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-! ### uniform constants of the prefix, from the prefix's own evaluation -/

/-- The prefix's quantities as a function of the tensor index (tokens, embed, ln, W_q, W_k, W_v). -/
noncomputable def qPre (A : Finset String) (r : String → ℝ) (p : Par) (V H D : ℝ → ℕ) : Nat → ChangeQ
  | 0 => q0 V
  | 1 => q1 p V H D
  | 2 => q2 p V H D
  | 3 => q3 A r p V H D
  | 4 => q4 A r p V H D
  | _ => q5 A r p V H D

theorem chq_le_of (q : ChangeQ) (h0 : Upper A r q.2.1 one) (h1 : Upper A r q.2.2.1 one)
    (h2 : ∀ N : ℝ, 1 ≤ N → q.2.2.2 N = 0) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N → ∀ c, chq q c N ≤ C := by
  obtain ⟨C0, hC0, a0⟩ := bound_of_upper_one h0
  obtain ⟨C1, hC1, a1⟩ := bound_of_upper_one h1
  refine ⟨C0 + C1, by linarith, fun N hN c => ?_⟩
  fin_cases c
  · exact (a0 N hN).trans (by linarith)
  · exact (a1 N hN).trans (by linarith)
  · show q.2.2.2 N ≤ _
    rw [h2 N hN]; linarith

/-- **Uniform constants for the prefix**: the forward quantities of embed, W_q, W_k, W_v and the changes of W_q, W_k,
    W_v in every channel are bounded by one constant for all N ≥ 1 (the prefix's own evaluation, `attn_prefix_bounds`). -/
theorem prefix_uppers (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ N : ℝ, 1 ≤ N →
      (q1 p V H D).1 N ≤ C ∧ (q3 A r p V H D).1 N ≤ C ∧ (q4 A r p V H D).1 N ≤ C ∧ (q5 A r p V H D).1 N ≤ C ∧
      ∀ c, chq (q3 A r p V H D) c N ≤ C ∧ chq (q4 A r p V H D) c N ≤ C ∧ chq (q5 A r p V H D) c N ≤ C := by
  obtain ⟨hE, hEl, hln, hq, hk', hv⟩ := prefix_claims S
  have h := attn_prefix_bounds hr (qPre A r p V H D) (q0_change S).1 (q0_change S).2 hE hEl hln hq hk' hv
  have h1 := h 1 (by decide)
  have h3 := h 3 (by decide)
  have h4 := h 4 (by decide)
  have h5 := h 5 (by decide)
  have u1 : Upper A r (q1 p V H D).1 one := h1.1
  have u3 : Upper A r (q3 A r p V H D).1 one := h3.1
  have u4 : Upper A r (q4 A r p V H D).1 one := h4.1
  have u5 : Upper A r (q5 A r p V H D).1 one := h5.1
  obtain ⟨C1, hC1, a1⟩ := bound_of_upper_one u1
  obtain ⟨C3, hC3, a3⟩ := bound_of_upper_one u3
  obtain ⟨C4, hC4, a4⟩ := bound_of_upper_one u4
  obtain ⟨C5, hC5, a5⟩ := bound_of_upper_one u5
  obtain ⟨D3, hD3, d3⟩ := chq_le_of (q3 A r p V H D) h3.2.1 h3.2.2.1 h3.2.2.2
  obtain ⟨D4, hD4, d4⟩ := chq_le_of (q4 A r p V H D) h4.2.1 h4.2.2.1 h4.2.2.2
  obtain ⟨D5, hD5, d5⟩ := chq_le_of (q5 A r p V H D) h5.2.1 h5.2.2.1 h5.2.2.2
  refine ⟨C1 + C3 + C4 + C5 + D3 + D4 + D5, by positivity, fun N hN => ⟨?_, ?_, ?_, ?_, fun c => ⟨?_, ?_, ?_⟩⟩⟩
  · linarith [a1 N hN]
  · linarith [a3 N hN]
  · linarith [a4 N hN]
  · linarith [a5 N hN]
  · linarith [d3 N hN c]
  · linarith [d4 N hN c]
  · linarith [d5 N hN c]

/-! ### a linear op's claims from pointwise-integrated bounds -/

/-- `linQ_claims` with an arbitrary output quantity `qy` satisfying the four inequalities of `linQ`'s shape. -/
theorem linear_claims_gen (k s a g : ℝ → ℝ) (nn : ℝ → ℕ) (ρ P : ℝ → ℝ) (qx qy : ChangeQ) {σ μ kx fi pg : Exp}
    {gs : List Exp} (hk : Upper A r (fun N => k N ^ 2) kx) (hs : Upper A r (fun N => s N ^ 2) σ)
    (ha : Upper A r (fun N => a N ^ 2) μ) (hg : Upper A r (fun N => g N ^ 2) μ) (Cρ : ℝ)
    (hρ : ∀ N : ℝ, 1 ≤ N → 1 ≤ ρ N ∧ ρ N ≤ Cρ) (hP : Upper A r P pg) (hP0 : Nonneg P)
    (hGq : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs)
    (hin : Nonneg qx.1 ∧ Nonneg qx.2.1 ∧ Nonneg qx.2.2.1 ∧ Nonneg qx.2.2.2)
    (hy : Nonneg qy.2.1 ∧ Nonneg qy.2.2.1 ∧ Nonneg qy.2.2.2)
    (hF : ∀ N : ℝ, 1 ≤ N → qy.1 N = k N ^ 2 * ρ N * s N ^ 2 * (N ^ val A r fi * qx.1 N))
    (h0 : ∀ N : ℝ, 1 ≤ N → qy.2.1 N ≤ 3 * ((nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * a N ^ 2 * qx.1 N)
      + (nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * qx.2.1 N)))
    (h1 : ∀ N : ℝ, 1 ≤ N → qy.2.2.1 N ≤ 3 * (k N ^ 2 * ρ N * s N ^ 2 * P N * qx.2.2.1 N
      + (nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * qx.2.2.1 N)
      + k N ^ 2 * ρ N * s N ^ 2 * P N * qx.2.1 N))
    (h2 : ∀ N : ℝ, 1 ≤ N → qy.2.2.2 N ≤ 3 * (k N ^ 2 * ρ N * s N ^ 2 * P N * qx.2.2.2 N
      + (nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * qx.2.2.2 N))) :
    LinearInitClaims A r qx qy σ μ μ kx fi pg gs := by
  have hkk : Upper A r (fun N => k N ^ 2 * ρ N) kx := by
    have := upper_fmul (q := fun N => k N ^ 2) (ρ := ρ) (c := Cρ) (fun N hN => ⟨by linarith [(hρ N hN).1],
      (hρ N hN).2⟩) (fun N _ => sq_nonneg _) hk
    exact upper_of_le this (fun N hN => le_of_eq (by ring))
  have nkk : Nonneg (fun N => k N ^ 2 * ρ N) := fun N hN => mul_nonneg (sq_nonneg _) (by linarith [(hρ N hN).1])
  have nqG : Nonneg (fun N => a N ^ 2 + g N ^ 2) := fun N _ => by positivity
  exact ⟨fun N => s N ^ 2, fun N => k N ^ 2 * ρ N, fun N => N ^ val A r fi, fun N => a N ^ 2,
    fun N => a N ^ 2 + g N ^ 2, P, fun N => (nn N : ℝ) ^ 2, 3, hs, hkk, fun N _ => rfl, ha, upper_add ha hg, hP, hGq,
    ⟨nonneg_sq s, nkk, nonneg_sq a, nqG, hP0, fun N _ => sq_nonneg _⟩, hin, hy, hF, h0, h1, h2⟩

/-! ### facts about the quantities -/

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)} {E : ∀ N, Set (Ω N)} {β KS KZ KU : ℝ}

theorem q0_nonnegQ : NonnegQ (q0 V) :=
  ⟨fun N _ => by show 0 ≤ 1 / (V N : ℝ); positivity, fun c => by fin_cases c <;> exact fun N _ => le_rfl⟩

theorem q1_nonnegQ : NonnegQ (q1 p V H D) :=
  linQ_nonnegQ _ _ _ _ _ _ _ _ _ (fun N _ => le_trans zero_le_one (one_le_rho _ _ _))
    (fun N _ => by unfold PE; positivity) (fun N _ => zero_le_one) (q0_nonnegQ (V := V))

theorem q9_nonnegQ (S : Scales A r p V H D T ed hk) (hβ : 0 ≤ β) (hKS : 0 < KS) (M0 M1 : ℝ) :
    NonnegQ (q9 A r p V H D T net E β KS M0 M1) :=
  q8_nonnegQ β hβ _ _ (prefix_nonneg S).2.2
    (q7_nonnegQ M0 M1 _ (q6_nonnegQ β KS hβ hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1))
    (Zf V H D T net E) Zf_nonneg

theorem chq_q10 (β KS M0 M1 : ℝ) (c : Fin 3) (N : ℝ) :
    chq (q10 A r p V H D T net E β KS M0 M1) c N = tE E (fun N ω => meanSquare (H N * D N) ((net N ω).dO c)) N := by
  fin_cases c <;> rfl

theorem chq_q11 (β KS M0 M1 : ℝ) (c : Fin 3) (N : ℝ) :
    chq (q11 A r p V H D T net E β KS M0 M1) c N = tE E (fun N ω => meanSquare (H N * D N) ((net N ω).dres c)) N := by
  fin_cases c <;> rfl

theorem chq_q12 (c : Fin 3) (N : ℝ) :
    chq (q12 p V H D T net E) c N = tE E (fun N ω => meanSquare (H N * D N) ((net N ω).dy c)) N := by
  fin_cases c <;> rfl

theorem chq_q13 (KU : ℝ) (c : Fin 3) (N : ℝ) :
    chq (q13 A r p V H D T net E KU) c N = tE E (fun N ω => meanSquare (V N) ((net N ω).dlg c)) N := by
  fin_cases c <;> rfl

/-- The scale-count algebra: sO² N^w is bounded when sO² has the scale width^(-1/2). -/
theorem sq_scale_mul_NW_le (hr : ∀ a, 0 ≤ r a) {s2 : ℝ → ℝ} (h : Upper A r s2 (Attn.width (-1/2))) :
    ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → s2 N * NW A r N ≤ C := by
  obtain ⟨C, hC⟩ := h
  refine ⟨C, fun N hN => ?_⟩
  have hp : 0 < N := by linarith
  have e : 2 * val A r (Attn.width (-1/2)) = -val A r (Attn.width 1) := by
    rw [val_width]; push_cast; ring
  have h1 : N ^ (2 * val A r (Attn.width (-1/2))) * NW A r N = 1 := by
    unfold NW
    rw [e, ← Real.rpow_add hp]; simp
  have hNW : 0 < NW A r N := NW_pos N hN
  calc s2 N * NW A r N ≤ C * N ^ (2 * val A r (Attn.width (-1/2))) * NW A r N :=
        mul_le_mul_of_nonneg_right (hC N hN) hNW.le
    _ = C := by rw [mul_assoc, h1, mul_one]

variable (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
  (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
  (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
  (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1)

include hr S R

/-- W_o's forward quantity is bounded by a constant. -/
theorem q10_fwd_le : ∃ C : ℝ, ∀ N : ℝ, 1 ≤ N → (q10 A r p V H D T net E β KS M0 M1).1 N ≤ C := by
  obtain ⟨C5, hC5, hC⟩ := prefix_uppers hr S
  obtain ⟨Ck, hCk0, hCk⟩ := bound_of_upper_one S.ko
  obtain ⟨CS, hCS⟩ := rhoS_bound S
  obtain ⟨Cs, hCs⟩ := sq_scale_mul_NW_le hr S.sO
  have hCs0 : 0 ≤ Cs := by
    have := hCs 1 le_rfl
    have h1 : 0 ≤ p.sO 1 ^ 2 * NW A r 1 := mul_nonneg (sq_nonneg _) (NW_pos 1 le_rfl).le
    linarith
  refine ⟨Ck * CS * Cs * (KZ * C5), fun N hN => ?_⟩
  have hT1 := size_one_le S.sT N hN
  have hZ := R.fZ N hN
  have hq5 := (hC N hN).2.2.2.1
  have hq50 : 0 ≤ (q5 A r p V H D).1 N := (prefix_nonneg S).2.2.1 N hN
  have hZ0 : 0 ≤ Zf V H D T net E N := Zf_nonneg N hN
  have hZle : Zf V H D T net E N ≤ KZ * C5 := by
    calc Zf V H D T net E N ≤ KZ * (q5 A r p V H D).1 N / T N := hZ
      _ ≤ KZ * (q5 A r p V H D).1 N := div_le_self (mul_nonneg R.hKZ hq50) hT1
      _ ≤ KZ * C5 := mul_le_mul_of_nonneg_left hq5 R.hKZ
  have hρ := hCS N hN
  have hk2 := hCk N hN
  have hs2 := hCs N hN
  have hNW := NW_pos (A := A) (r := r) N hN
  show p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * (NW A r N * (Zf V H D T net E N)) ≤ _
  have hr0 : 0 ≤ rho (PS H D) (NW A r) N := le_trans zero_le_one hρ.1
  have e : p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * (NW A r N * Zf V H D T net E N)
      = (p.ko N ^ 2 * rho (PS H D) (NW A r) N) * (p.sO N ^ 2 * NW A r N) * Zf V H D T net E N := by ring
  rw [e]
  have h1 : p.ko N ^ 2 * rho (PS H D) (NW A r) N ≤ Ck * CS :=
    mul_le_mul hk2 hρ.2 hr0 hCk0
  have h2 : 0 ≤ p.sO N ^ 2 * NW A r N := mul_nonneg (sq_nonneg _) hNW.le
  have h3 : 0 ≤ p.ko N ^ 2 * rho (PS H D) (NW A r) N := mul_nonneg (sq_nonneg _) hr0
  calc (p.ko N ^ 2 * rho (PS H D) (NW A r) N) * (p.sO N ^ 2 * NW A r N) * Zf V H D T net E N
      ≤ (Ck * CS) * Cs * (KZ * C5) := by
        have hCS0 : 0 ≤ CS := le_trans zero_le_one (hρ.1.trans hρ.2)
        have hKC : 0 ≤ KZ * C5 := mul_nonneg R.hKZ hC5
        exact mul_le_mul (mul_le_mul h1 hs2 h2 (mul_nonneg hCk0 hCS0)) hZle hZ0
          (mul_nonneg (mul_nonneg hCk0 hCS0) hCs0)
    _ = Ck * CS * Cs * (KZ * C5) := by ring

end Rand

end TensorEngine.Rules.TrainedAttn
