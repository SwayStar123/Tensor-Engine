/- The trained attention block: the engine's exponents bound every tensor's quantity and each channel's change, for ANY
   training history, without gradient independence (formalization round 5, area TrainedAttention).

   * `score_consts`: with a bounded number of heads (head_dim growing) the per-head conditions and the uniform bounds M0,
     M1 on the base scores and their changes follow from the operator-norm event; nothing else is needed.
   * `attnHd_trained_core` / `attn_plain_trained_core`: the per-op claims for `qAll` (prefix, attention part, downstream)
     fed to the rule model's soundness theorems `attnHd_adam_bounds` / `attn_plain_adam_bounds`.
   * `attnHd_adam_trained` (head_dim growing, bounded heads: per-head conditions DERIVED) and `attn_plain_adam_trained`
     (heads growing: per-head conditions and score bounds are hypotheses). -/
import Mathlib.Analysis.Real.Sqrt
import TensorEngine.Proofs.TrainedAttention.Claims1
import TensorEngine.Proofs.TrainedAttention.Claims4Basic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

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

/-! ### the engine's exponents bound the quantities -/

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
    carries besides `Cond`): the scores' CLT bound `fS`, the attention output's common part and score-value covariance
    `fZ` (`zBound`), the logits' CLT bound `fU`. -/
structure BaseOnly (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ) : Prop where
  fS : ∀ N : ℝ, 1 ≤ N → tE E (fun N ω => msHT (net N ω).S) N
    ≤ KS * p.κ N ^ 2 * D N * ((q3 A r p V H D).1 N * (q4 A r p V H D).1 N)
  fZ : ∀ N : ℝ, 1 ≤ N → Zf V H D T net E N ≤ KZ * zBound A r p V H D T β KS N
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

end Rand

end TensorEngine.Rules.TrainedAttn
