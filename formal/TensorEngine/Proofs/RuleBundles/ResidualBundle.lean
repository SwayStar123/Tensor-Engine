/- `ResidualClaims` (Proofs/RuleCheck/ConcreteDeep.lean) for a REAL residual stack, from claims (round 4).

   The stream's start X (n entries), L = c_L N^d branches B_l, the multiplier kf: Z_i = `Ops.residualStack` kf X_i
   (B_·i) = X_i + kf Σ_l B_li (the executed ops, entrywise), its change in channel c when the inputs move by their
   channel-c changes (`ResData.chg`, = DX_c + kf Σ_l DB_c,l: the stack is linear), and the stream's real change routed
   into the propagated channels (`streamChg`: prop as is, prop_grown with shared and local summed in).

   The branch tensor of the graph is ONE representative layer: its quantities are the averages over the L blocks of
   the blocks' own (`EQL`). The forward identity (claims.RESIDUAL_FORWARD) is exact under orthogonality of the
   branches to the start and to each other; the change channels follow from `(a + b)² ≤ 2 (a² + b²)` and the depth sum
   of the channel, whose reading is the hypothesis `hDsum` (the engine's `sum_gains`): coherent L² (any blocks,
   unconditional: `depthSum_coherent`), orthogonal L (`depthSum_orth`), equicorrelated L + ρ L². -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.OpsReal.Elementwise
import TensorEngine.Proofs.RuleBundles.Residual
import TensorEngine.Proofs.RuleCheck.LinkBundlesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

section Defs

variable (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)]

/-- The average over the L blocks of the blocks' expected mean squares (the representative layer's quantity). -/
noncomputable def EQL (n Lb : ℝ → ℕ) (B : ∀ N, Fin (Lb N) → Ω N → Fin (n N) → ℝ) : ℝ → ℝ :=
  fun N => (∑ l, ∫ ω, Ops.meanSquare (n N) (B N l ω)) / Lb N

theorem EQL_nonneg (n Lb : ℝ → ℕ) (B : ∀ N, Fin (Lb N) → Ω N → Fin (n N) → ℝ) : Nonneg (EQL Ω n Lb B) :=
  fun N _ => div_nonneg (Finset.sum_nonneg fun l _ => integral_nonneg fun ω => Ops.meanSquare_nonneg _ _)
    (Nat.cast_nonneg _)

/-- A real residual stack: the start X, the L branches B_l, their channel changes, the branch multiplier. -/
structure ResData (n Lb : ℝ → ℕ) where
  X : ∀ N, Ω N → Fin (n N) → ℝ
  B : ∀ N, Fin (Lb N) → Ω N → Fin (n N) → ℝ
  DX : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ
  DB : Fin 4 → ∀ N, Fin (Lb N) → Ω N → Fin (n N) → ℝ
  kf : ℝ → ℝ

variable {Ω} {n Lb : ℝ → ℕ}

/-- The stack's output, entrywise `Ops.residualStack`. -/
noncomputable def ResData.out (D : ResData Ω n Lb) : ∀ N, Ω N → Fin (n N) → ℝ :=
  fun N ω i => Ops.residualStack (D.kf N) (D.X N ω i) (fun l => D.B N l ω i)

/-- Its change in channel c: the executed stack at the moved inputs minus at the base point. -/
noncomputable def ResData.chg (D : ResData Ω n Lb) : Fin 4 → ∀ N, Ω N → Fin (n N) → ℝ :=
  fun c N ω i => Ops.residualStack (D.kf N) (D.X N ω i + D.DX c N ω i) (fun l => D.B N l ω i + D.DB c N l ω i)
    - Ops.residualStack (D.kf N) (D.X N ω i) (fun l => D.B N l ω i)

/-- The start's quantities. -/
noncomputable def ResData.qx (D : ResData Ω n Lb) : ChangeQ := CQ Ω n D.X D.DX

/-- The representative branch's quantities (layer averages). -/
noncomputable def ResData.qb (D : ResData Ω n Lb) : ChangeQ :=
  (EQL Ω n Lb D.B, EQL Ω n Lb (D.DB 0), EQL Ω n Lb (D.DB 1), EQL Ω n Lb (D.DB 2), EQL Ω n Lb (D.DB 3))

/-- The stack's quantities: forward, and the real change routed into the propagated channels (`streamChg`). -/
noncomputable def ResData.qz (D : ResData Ω n Lb) : ChangeQ := CQ Ω n D.out (streamChg D.chg)

/-- The change per channel, before the channels are routed into the propagated ones. -/
noncomputable def ResData.qv (D : ResData Ω n Lb) : ChangeQ := CQ Ω n D.out D.chg

theorem ResData.chq_qb (D : ResData Ω n Lb) (c : Fin 4) : chq D.qb c = EQL Ω n Lb (D.DB c) := by
  match c with
  | 0 => rfl
  | 1 => rfl
  | 2 => rfl
  | 3 => rfl

theorem ResData.chg_eq (D : ResData Ω n Lb) (c : Fin 4) (N : ℝ) (ω : Ω N) (i : Fin (n N)) :
    D.chg c N ω i = D.DX c N ω i + (∑ l, D.DB c N l ω i) * D.kf N := by
  simp only [ResData.chg, Ops.residualStack_eq, Finset.sum_mul, add_mul, Finset.sum_add_distrib]
  ring

end Defs

section Forward

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {n Lb : ℝ → ℕ}

theorem cross_comm {m : ℕ} (u w : Fin m → ℝ) : cross u w = cross w u := by
  simp only [cross, mul_comm]

theorem ms_mul_const {m : ℕ} (u : Fin m → ℝ) (a : ℝ) :
    Ops.meanSquare m (fun i => u i * a) = a ^ 2 * Ops.meanSquare m u := by
  simp only [Ops.meanSquare_eq, mul_pow, ← Finset.sum_mul]
  ring

/-- The terms of the stack as a sum: the start, then each block's branch times the multiplier. -/
def stackTerms {m : ℕ} {Ω : Type*} {L : ℕ} (kf : ℝ) (x : Fin m → Ω → ℝ) (b : Fin L → Fin m → Ω → ℝ) :
    Fin (L + 1) → Fin m → Ω → ℝ :=
  fun t i ω => Fin.cases (x i ω) (fun l => b l i ω * kf) t

theorem sum_stackTerms {m L : ℕ} {Ω : Type*} (kf : ℝ) (x : Fin m → Ω → ℝ) (b : Fin L → Fin m → Ω → ℝ) (i : Fin m)
    (ω : Ω) : ∑ t, stackTerms kf x b t i ω = Ops.residualStack kf (x i ω) (fun l => b l i ω) := by
  rw [Ops.residualStack_eq, Fin.sum_univ_succ]
  simp [stackTerms]

/-- **claims.RESIDUAL_FORWARD for a real stack** (random start): when each branch is orthogonal (in expected
    normalised inner product) to the start and to the other branches, E ms Z = E ms X + kf² Σ_l E ms B_l exactly. -/
theorem resData_out_forward (D : ResData Ω n Lb) (N : ℝ) (hX2 : ∀ i, MemLp (fun ω => D.X N ω i) 2)
    (hB2 : ∀ l i, MemLp (fun ω => D.B N l ω i) 2)
    (horthX : ∀ l, ∫ ω, cross (fun i => D.X N ω i) (fun i => D.B N l ω i) = 0)
    (horthB : ∀ l l', l ≠ l' → ∫ ω, cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) = 0) :
    EQ Ω n D.out N = EQ Ω n D.X N + D.kf N ^ 2 * ∑ l, ∫ ω, Ops.meanSquare (n N) (fun i => D.B N l ω i) := by
  set u := stackTerms (D.kf N) (fun i ω => D.X N ω i) (fun l i ω => D.B N l ω i) with hu
  have hu2 : ∀ t i, MemLp (u t i) 2 := by
    intro t i
    refine Fin.cases ?_ (fun l => ?_) t
    · exact hX2 i
    · exact (hB2 l i).mul_const _
  have e0l : ∀ l ω, cross (fun i => u 0 i ω) (fun i => u l.succ i ω)
      = cross (fun i => D.X N ω i) (fun i => D.B N l ω i) * D.kf N := fun l ω => by
    simp only [cross, hu, stackTerms, Fin.cases_zero, Fin.cases_succ]
    rw [div_mul_eq_mul_div, Finset.sum_mul]
    exact congrArg (· / (n N : ℝ)) (Finset.sum_congr rfl fun i _ => by ring)
  have ell : ∀ l l' ω, cross (fun i => u l.succ i ω) (fun i => u l'.succ i ω)
      = cross (fun i => D.B N l ω i) (fun i => D.B N l' ω i) * D.kf N ^ 2 := fun l l' ω => by
    simp only [cross, hu, stackTerms, Fin.cases_succ]
    rw [div_mul_eq_mul_div, Finset.sum_mul]
    exact congrArg (· / (n N : ℝ)) (Finset.sum_congr rfl fun i _ => by ring)
  have horth : ∀ t t', t ≠ t' → ∫ ω, cross (fun i => u t i ω) (fun i => u t' i ω) = 0 := by
    intro t t' hne
    revert hne
    refine Fin.cases ?_ (fun l => ?_) t <;> refine Fin.cases ?_ (fun l' => ?_) t'
    · intro h; exact absurd rfl h
    · intro _
      simp_rw [e0l, integral_mul_const, horthX, zero_mul]
    · intro _
      have hc : ∀ ω, cross (fun i => u l.succ i ω) (fun i => u 0 i ω)
          = cross (fun i => u 0 i ω) (fun i => u l.succ i ω) := fun ω => cross_comm _ _
      simp_rw [hc, e0l, integral_mul_const, horthX, zero_mul]
    · intro h
      have hl : l ≠ l' := fun h' => h (by rw [h'])
      simp_rw [ell, integral_mul_const, horthB l l' hl, zero_mul]
  have hsum := ms_sum_orth u hu2 horth
  have hout : EQ Ω n D.out N = ∫ ω, Ops.meanSquare (n N) (fun i => ∑ t, u t i ω) := by
    unfold EQ
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    show Ops.meanSquare (n N) (D.out N ω) = _
    congr 1
    funext i
    exact (sum_stackTerms (D.kf N) (fun i ω => D.X N ω i) (fun l i ω => D.B N l ω i) i ω).symm
  rw [hout, hsum, Fin.sum_univ_succ]
  congr 1
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun l _ => ?_
  simp only [hu, stackTerms, Fin.cases_succ]
  simp_rw [ms_mul_const]
  rw [integral_const_mul]

end Forward

end TensorEngine.Rules.Bundles
