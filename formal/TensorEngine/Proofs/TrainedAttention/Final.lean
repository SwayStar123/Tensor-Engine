/- The trained attention block: the engine's exponents bound every tensor's quantity and each channel's change, for ANY
   training history, without gradient independence (formalization round 5, area TrainedAttention).

   * `score_consts`: with a bounded number of heads (head_dim growing) the per-head conditions and the uniform bounds M0,
     M1 on the base scores and their changes follow from the operator-norm event; nothing else is needed.
   * `attnHd_trained_core` / `attn_plain_trained_core`: the per-op claims for `qAll` (prefix, attention part, downstream)
     fed to the rule model's soundness theorems `attnHd_adam_bounds` / `attn_plain_adam_bounds`.
   * `attnHd_adam_trained` (head_dim growing, bounded heads: per-head conditions DERIVED) and `attn_plain_adam_trained`
     (heads growing: per-head conditions and score bounds are hypotheses). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.TrainedAttention.Claims6

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-! ### bounded heads: the per-head conditions and the score bounds are derived -/

/-- |κ| D N is bounded: κ² D² ≤ Cκ c2² N^(2 (val hk + val ed)) ≤ const. -/
theorem kappaD_le (S : Scales A r p V H D T ed hk) : ∃ K : ℝ, 0 ≤ K ∧ ∀ N : ℝ, 1 ≤ N → |p.κ N| * (D N : ℝ) ≤ K := by
  obtain ⟨Cκ, hCκ⟩ := S.κ
  obtain ⟨c2, hc2, hD⟩ := size_le S.sD
  have hCκ0 : 0 ≤ Cκ := by
    have := hCκ 1 le_rfl
    have h0 : 0 ≤ p.κ 1 ^ 2 := sq_nonneg _
    simp only [Real.one_rpow, mul_one] at this
    linarith
  refine ⟨(1 + Cκ * c2 ^ 2) / 2, by positivity, fun N hN => ?_⟩
  have hN0 : 0 < N := by linarith
  have hexp : N ^ (2 * val A r hk) * N ^ (2 * val A r ed) ≤ 1 := by
    rw [← Real.rpow_add hN0]
    exact Real.rpow_le_one_of_one_le_of_nonpos hN (by linarith [S.κD])
  have hx0 : 0 ≤ |p.κ N| * (D N : ℝ) := by positivity
  have hsq : (|p.κ N| * (D N : ℝ)) ^ 2 ≤ Cκ * c2 ^ 2 := by
    have e : (|p.κ N| * (D N : ℝ)) ^ 2 = p.κ N ^ 2 * (D N : ℝ) ^ 2 := by rw [mul_pow, sq_abs]
    rw [e]
    have h1 := hCκ N hN
    have h2 := hD N hN
    have h2' : (D N : ℝ) ^ 2 ≤ (c2 * N ^ val A r ed) ^ 2 := pow_le_pow_left₀ (Nat.cast_nonneg _) h2 2
    have e2 : (c2 * N ^ val A r ed) ^ 2 = c2 ^ 2 * N ^ (2 * val A r ed) := by
      rw [mul_pow]
      congr 1
      rw [← Real.rpow_natCast (N ^ val A r ed) 2, ← Real.rpow_mul hN0.le]
      norm_num [mul_comm]
    rw [e2] at h2'
    have hp1 : 0 ≤ N ^ (2 * val A r hk) := (Real.rpow_pos_of_pos hN0 _).le
    have hp2 : 0 ≤ N ^ (2 * val A r ed) := (Real.rpow_pos_of_pos hN0 _).le
    calc p.κ N ^ 2 * (D N : ℝ) ^ 2 ≤ (Cκ * N ^ (2 * val A r hk)) * (c2 ^ 2 * N ^ (2 * val A r ed)) :=
          mul_le_mul h1 h2' (sq_nonneg _) (by positivity)
      _ = Cκ * c2 ^ 2 * (N ^ (2 * val A r hk) * N ^ (2 * val A r ed)) := by ring
      _ ≤ Cκ * c2 ^ 2 * 1 := mul_le_mul_of_nonneg_left hexp (by positivity)
      _ = Cκ * c2 ^ 2 := mul_one _
  nlinarith [sq_nonneg (|p.κ N| * (D N : ℝ) - 1)]

/-- |κ| √((β D a)(β D b)) ≤ β C K when a, b ≤ C, |κ| D ≤ K. -/
theorem abs_kappa_sqrt_le (κ Dn β a b C K : ℝ) (hD : 0 ≤ Dn) (hβ : 0 ≤ β) (ha : 0 ≤ a) (hb : 0 ≤ b) (haC : a ≤ C)
    (hbC : b ≤ C) (hK : |κ| * Dn ≤ K) : |κ| * Real.sqrt ((β * Dn * a) * (β * Dn * b)) ≤ β * C * K := by
  have hC0 : 0 ≤ C := le_trans ha haC
  have h1 : Real.sqrt ((β * Dn * a) * (β * Dn * b)) ≤ β * Dn * C := by
    rw [Real.sqrt_le_iff]
    refine ⟨by positivity, ?_⟩
    have := mul_le_mul (mul_le_mul_of_nonneg_left haC (by positivity : 0 ≤ β * Dn))
      (mul_le_mul_of_nonneg_left hbC (by positivity : 0 ≤ β * Dn)) (by positivity) (by positivity)
    nlinarith [this]
  calc |κ| * Real.sqrt ((β * Dn * a) * (β * Dn * b)) ≤ |κ| * (β * Dn * C) :=
        mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
    _ = β * C * (|κ| * Dn) := by ring
    _ ≤ β * C * K := mul_le_mul_of_nonneg_left hK (by positivity)

/-- **With a bounded number of heads the score bounds are uniform**: on realisations satisfying `Cond` with the per-head
    conditions, |S| ≤ M0 and |dS| ≤ M1 for constants independent of N. -/
theorem score_consts (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk) (β : ℝ) (hβ : 0 ≤ β) :
    ∃ M0 M1 : ℝ, 0 ≤ M0 ∧ 0 ≤ M1 ∧ ∀ N : ℝ, 1 ≤ N → ∀ (I : Inst (V N) (H N) (D N) (T N)), Cond p N I →
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N I →
      (∀ hd s, |I.S hd s| ≤ M0) ∧ ∀ c hd s, |I.dS c hd s| ≤ M1 := by
  obtain ⟨C, hC0, hC⟩ := prefix_uppers hr S
  obtain ⟨K, hK0, hK⟩ := kappaD_le S
  refine ⟨β * C * K, 3 * (β * C * K), by positivity, by positivity, fun N hN I hCnd hS => ?_⟩
  have hκ : I.κ = p.κ N := hCnd.mult.2.2.2.2.2.2
  have hn3 := (prefix_nonneg S).1
  have hn4 := (prefix_nonneg S).2.1
  have hDn : (0 : ℝ) ≤ (D N : ℝ) := Nat.cast_nonneg _
  have hKN : |I.κ| * (D N : ℝ) ≤ K := by rw [hκ]; exact hK N hN
  have hu := hC N hN
  refine ⟨fun hd s => ?_, fun c hd s => ?_⟩
  · refine (scores_bounds I β _ _ _ N hS hd s).1.trans ?_
    exact abs_kappa_sqrt_le I.κ (D N) β _ _ C K hDn hβ (hn3.1 N hN) (hn4.1 N hN) hu.2.1 hu.2.2.1 hKN
  · refine (scores_bounds I β _ _ _ N hS hd s).2 c |>.trans ?_
    have hβ0 : 0 ≤ β := hβ
    have e1 := abs_kappa_sqrt_le I.κ (D N) β (chq (q3 A r p V H D) c N) ((q4 A r p V H D).1 N) C K hDn hβ0
      (hn3.2 c N hN) (hn4.1 N hN) (hu.2.2.2.2 c).1 hu.2.2.1 hKN
    have e2 := abs_kappa_sqrt_le I.κ (D N) β ((q3 A r p V H D).1 N) (chq (q4 A r p V H D) c N) C K hDn hβ0
      (hn3.1 N hN) (hn4.2 c N hN) hu.2.1 (hu.2.2.2.2 c).2.1 hKN
    have e3 := abs_kappa_sqrt_le I.κ (D N) β (chq (q3 A r p V H D) c N) (chq (q4 A r p V H D) c N) C K hDn hβ0
      (hn3.2 c N hN) (hn4.2 c N hN) (hu.2.2.2.2 c).1 (hu.2.2.2.2 c).2.1 hKN
    calc |I.κ| * (Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * (q4 A r p V H D).1 N))
          + Real.sqrt ((β * (D N : ℝ) * (q3 A r p V H D).1 N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N))
          + Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N)))
        = |I.κ| * Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * (q4 A r p V H D).1 N))
          + |I.κ| * Real.sqrt ((β * (D N : ℝ) * (q3 A r p V H D).1 N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N))
          + |I.κ| * Real.sqrt ((β * (D N : ℝ) * chq (q3 A r p V H D) c N) * (β * (D N : ℝ) * chq (q4 A r p V H D) c N)) := by
          ring
      _ ≤ β * C * K + β * C * K + β * C * K := add_le_add (add_le_add e1 e2) e3
      _ = 3 * (β * C * K) := by ring

/-! ### the realisation's pointwise bounds -/

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable (A r p V H D T) (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))

/-- **What the quantities bound**: on E, every tensor of the realisation (at every position for embed, ln, k, v; the
    query row for q and the attention part) and each channel's change has mean square at most the corresponding
    quantity of `qAll` (the explicit ones; W_o, res, ln_f, the unembedding are the truncated expectations themselves). -/
def Realised (β KS M0 M1 : ℝ) : Prop :=
  ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
    (∀ s, meanSquare (H N * D N) ((net N ω).h s) ≤ (q1 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) ((net N ω).dh c s) ≤ chq (q1 p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) ((net N ω).xh s) ≤ (q2 p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) ((net N ω).dxh c s) ≤ chq (q2 p V H D) c N) ∧
    (meanSquare (H N * D N) (net N ω).q ≤ (q3 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) ((net N ω).dq c) ≤ chq (q3 A r p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) ((net N ω).k s) ≤ (q4 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) ((net N ω).dk c s) ≤ chq (q4 A r p V H D) c N) ∧
    (∀ s, meanSquare (H N * D N) ((net N ω).v s) ≤ (q5 A r p V H D).1 N ∧
      ∀ c, meanSquare (H N * D N) ((net N ω).dv c s) ≤ chq (q5 A r p V H D) c N) ∧
    (∀ c, msHT ((net N ω).dS c) ≤ chq (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)) c N) ∧
    (∀ hd s, (net N ω).P hd s ≤ Real.exp (2 * M0) / (T N : ℝ)) ∧
    msHT (net N ω).P ≤ (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))).1 N ∧
    (∀ c, msHT ((net N ω).dP c) ≤ chq (q7 M0 M1 T (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D))) c N) ∧
    meanSquare (H N * D N) (net N ω).Z ≤ Real.exp (2 * M0) * (q5 A r p V H D).1 N ∧
    (∀ c, meanSquare (H N * D N) ((net N ω).dZ c) ≤ chq (q9 A r p V H D T net E β KS M0 M1) c N)

variable {A r p V H D T net E}

theorem realised_of {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 := by
  intro N hN ω hω
  have hNW := NW_pos (A := A) (r := r) N hN
  obtain ⟨hh, hxh, hq, hk', hv⟩ := prefix_chain A r p V H D T N hNW (net N ω) (R.cond N hN ω hω)
  obtain ⟨hdS, hPpt, hP, hdP, hZ, hdZ⟩ := attn_chain A r p V H D T N β KS M0 M1 (Zf V H D T net E) hNW (net N ω)
    (R.cond N hN ω hω) (R.head N hN ω hω) R.hβ (hM0 N hN ω hω) (hM1 N hN ω hω)
  exact ⟨hh, hxh, hq, hk', hv, hdS, hPpt, hP, hdP, hZ, hdZ⟩

/-! ### the engine's exponents bound the quantities -/

/-- **Head_dim-growing block** (`AttnHd.ops`), the per-op claims fed to the rule model's soundness. -/
theorem attnHd_trained_core {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1)))
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    ∀ i (hi : i < AttnHd.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] := by
  obtain ⟨hE, hEl, hln, hq, hk', hv⟩ := prefix_claims S
  have n6 := q6_nonnegQ (p := p) (D := D) β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1
  have n9 := q9_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  exact attnHd_adam_bounds hr (qAll A r p V H D T net E β KS KU M0 M1) (q0_change S).1 (q0_change S).2 hE hEl hln hq hk' hv
    (contract_claims S β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1)
    (softmax_claims S M0 M1 _ n6)
    (attend_claims S β KZ M0 R.hβ R.hKZ M1 _ _ n6 (prefix_nonneg S).2.2 (Zf V H D T net E) Zf_nonneg R.fZ)
    (reshape_claims _ n9) (wo_claims hr S R M0 M1 hM0 hM1) (res_claims hr S R M0 M1) (res_lower S R.hβ R.hKS M0 M1)
    (lnf_claims hr S R M0 M1) (unembed_claims hr S R)

/-- **Heads-growing block** (`Attn.ops`, the behaviour dump's `attn_plain`). -/
theorem attn_plain_trained_core {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T one one)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] := by
  obtain ⟨hE, hEl, hln, hq, hk', hv⟩ := prefix_claims S
  have n6 := q6_nonnegQ (p := p) (D := D) β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1
  have n9 := q9_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  exact attn_plain_adam_bounds hr (qAll A r p V H D T net E β KS KU M0 M1) (q0_change S).1 (q0_change S).2 hE hEl hln hq hk' hv
    (contract_claims S β KS R.hβ R.hKS _ _ (prefix_nonneg S).1 (prefix_nonneg S).2.1)
    (softmax_claims S M0 M1 _ n6)
    (attend_claims S β KZ M0 R.hβ R.hKZ M1 _ _ n6 (prefix_nonneg S).2.2 (Zf V H D T net E) Zf_nonneg R.fZ)
    (reshape_claims _ n9) (wo_claims hr S R M0 M1 hM0 hM1) (res_claims hr S R M0 M1) (res_lower S R.hβ R.hKS M0 M1)
    (lnf_claims hr S R M0 M1) (unembed_claims hr S R)

/-- The base point's forward claims, as bounds by the quantities: the scores' CLT bound (`q6`'s forward) and the logits'
    (`q13`'s forward). -/
def BaseFwd (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N))
    (β KS KU M0 M1 : ℝ) : Prop :=
  (∀ N : ℝ, 1 ≤ N → tE E (fun N ω => msHT (net N ω).S) N
    ≤ (q6 β KS p.κ D (q3 A r p V H D) (q4 A r p V H D)).1 N) ∧
  ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => meanSquare (V N) (net N ω).lg) N ≤ (q13 A r p V H D T net E KU).1 N

theorem baseFwd_of {β KS KZ KU : ℝ} (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ) : BaseFwd A r p V H D T net E β KS KU M0 M1 := by
  refine ⟨fun N hN => (R.fS N hN).trans (le_of_eq rfl), fun N hN => ?_⟩
  refine (R.fU N hN).trans ?_
  have hNW := NW_pos (A := A) (r := r) N hN
  have hρ : KU * (nd H D N : ℝ) ≤ rhoU A r H D KU N * NW A r N := by
    unfold rhoU
    have h := le_max_right 1 (KU * (nd H D N : ℝ) / NW A r N)
    calc KU * (nd H D N : ℝ) = KU * (nd H D N : ℝ) / NW A r N * NW A r N := by field_simp
      _ ≤ max 1 (KU * (nd H D N : ℝ) / NW A r N) * NW A r N := mul_le_mul_of_nonneg_right h hNW.le
  have hc : 0 ≤ p.ku N ^ 2 * p.sU N ^ 2 * p.γf N ^ 2 := by positivity
  show _ ≤ p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * (NW A r N * p.γf N ^ 2)
  calc KU * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2
      = (p.ku N ^ 2 * p.sU N ^ 2 * p.γf N ^ 2) * (KU * (nd H D N : ℝ)) := by ring
    _ ≤ (p.ku N ^ 2 * p.sU N ^ 2 * p.γf N ^ 2) * (rhoU A r H D KU N * NW A r N) :=
        mul_le_mul_of_nonneg_left hρ hc
    _ = _ := by ring

/-- The base point's forward claims, the integrability of the downstream mean squares and the constants (what an event E
    carries besides `Cond`): the scores' CLT bound `fS`, the attention output's value independence `fZ`, the logits'
    CLT bound `fU`. -/
structure BaseOnly (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ) : Prop where
  fS : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => msHT (net N ω).S) N
    ≤ KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N)
  fZ : ∀ N : ℝ, 1 ≤ N → Zf V H D T net E N ≤ KZ * (q5 A r p V H D).1 N / T N
  fU : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => meanSquare (V N) (net N ω).lg) N
    ≤ KU * p.ku N ^ 2 * p.sU N ^ 2 * (nd H D N : ℝ) * p.γf N ^ 2
  iZ : ∀ N, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) (net N ω).Z)
  iO : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dO c))
  iR : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dres c))
  iY : ∀ N c, Integrable ((E N).indicator fun ω => meanSquare (H N * D N) ((net N ω).dy c))
  hβ : 0 ≤ β
  hKS : 0 < KS
  hKZ : 0 ≤ KZ
  hKU : 0 ≤ KU

/-- The base-point and event hypotheses without the per-head conditions (`RandHyps` minus `head`): the event E is
    measurable and every realisation on it satisfies `Cond`. -/
structure RandBase (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ) : Prop
    extends BaseOnly A r p V H D T net E β KS KZ KU where
  meas : ∀ N, MeasurableSet (E N)
  cond : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, Cond p N (net N ω)

/-- **Head_dim-growing block, bounded number of heads (H ≤ β)**: the per-head conditions and the uniform score bounds
    are DERIVED from the operator-norm event (`headSup_of_heads_le`, `score_consts`); the quantities of `qAll`
    (explicit bounds for the prefix and attention part, the realisation's truncated expectations for W_o … the
    unembedding) have the engine's exponents (`AttnHd.vals`), and bound the realisation (`Realised`, `BaseFwd`). -/
theorem attnHd_adam_trained {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a)
    (S : Scales A r p V H D T (Attn.width 1) (Attn.width (-1))) (R : RandBase A r p V H D T net E β KS KZ KU)
    (hH : ∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) :
    ∃ M0 M1 : ℝ, Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < AttnHd.vals.length),
        ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) AttnHd.vals[i] := by
  obtain ⟨M0, M1, hM0, hM1, hsc⟩ := score_consts hr S β R.hβ
  have hhead : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
      HeadSup β (q3 A r p V H D) (q4 A r p V H D) (q5 A r p V H D) N (net N ω) := fun N hN ω hω =>
    headSup_of_heads_le A r p V H D T N β (NW_pos N hN) (net N ω) (R.cond N hN ω hω) (hH N hN)
  let R' : RandHyps A r p V H D T net E β KS KZ KU :=
    ⟨R.meas, R.cond, hhead, R.fS, R.fZ, R.fU, R.iZ, R.iO, R.iR, R.iY, R.hβ, R.hKS, R.hKZ, R.hKU⟩
  have hM0' : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0 := fun N hN ω hω hd s =>
    (hsc N hN (net N ω) (R.cond N hN ω hω) (hhead N hN ω hω)).1 hd s
  have hM1' : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1 := fun N hN ω hω c hd s =>
    (hsc N hN (net N ω) (R.cond N hN ω hω) (hhead N hN ω hω)).2 c hd s
  exact ⟨M0, M1, realised_of hr S R' M0 M1 hM0' hM1', baseFwd_of S R' M0 M1,
    attnHd_trained_core hr S R' M0 M1 hM0' hM1'⟩

/-- **Heads-growing block** (`Attn.ops`): as `attnHd_adam_trained`, with the per-head conditions (`RandHyps.head`) and
    the uniform bounds M0, M1 on the base scores and their changes as HYPOTHESES (for a growing number of heads they
    are not implied by the operator-norm event: a change can concentrate in one head). -/
theorem attn_plain_adam_trained {β KS KZ KU : ℝ} (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T one one)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    Realised A r p V H D T net E β KS M0 M1 ∧ BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Attn.vals.length), ChangeR A r (qAll A r p V H D T net E β KS KU M0 M1 i) Attn.vals[i] :=
  ⟨realised_of hr S R M0 M1 hM0 hM1, baseFwd_of S R M0 M1, attn_plain_trained_core hr S R M0 M1 hM0 hM1⟩

end Rand

end TensorEngine.Rules.TrainedAttn
