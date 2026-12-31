/- The part of `Proofs/RuleCheck/Link4.lean` with the results about the rule model's records and helpers. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.RuleCheck.BridgeRule
import TensorEngine.Proofs.RuleCheck.Link4Basic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- One query row of the score contraction at init, from the UNCONDITIONAL form of claims.CONTRACT_INIT_FORWARD (`contract_init_forward_unconditional`: the rows read independent inputs; the conditional claim, which covers the self score, needs its own link: the quantities are then E_x[sa(x)² sb(x)²], not a product of means) applied to every key k: the
    query row a_q and each key row b_k are independent, a_q has orthogonal entries, entries of second moment sa²
    (resp. sb²), in L², over d features, d of order N^o (`SizeTheta`). The quantity of the scores is the expected mean square of the row
    S_q· over the Tk keys; the inputs' quantities are sa² and sb² (their entries' second moment). -/
theorem fwdHyp_contractInit_of_claim {op : OpInfo} (hk : op.kind = "contract") (hsame : op.sameInputs = false)
    {o k : Exp} (ho : op.over = some o) {p : Option ParamScales} {ctx : Ctx} (hf : ctx.factor = some k)
    (hcoh : initCoherent op ctx.assumptions = false) {rest : List (ℝ → ℝ)}
    (Tq Tk d : ℝ → ℕ) (hTk : ∀ N, 0 < Tk N) (kf sa sb : ℝ → ℝ) (a : ∀ N, Fin (Tq N) → Fin (d N) → Ω N → ℝ)
    (b : ∀ N, Fin (Tk N) → Fin (d N) → Ω N → ℝ) (q : ∀ N, Fin (Tq N))
    (ha2 : ∀ N c, MemLp (a N (q N) c) 2) (hb2 : ∀ N kk c, MemLp (b N kk c) 2)
    (horth : ∀ N c c', c ≠ c' → ∫ ω, a N (q N) c ω * a N (q N) c' ω = 0)
    (hind : ∀ N kk, IndepFun (fun ω c => a N (q N) c ω) (fun ω c => b N kk c ω))
    (hsa : ∀ N c, ∫ ω, (a N (q N) c ω) ^ 2 = sa N ^ 2) (hsb : ∀ N kk c, ∫ ω, (b N kk c ω) ^ 2 = sb N ^ 2)
    (hn : SizeTheta A r d o)
    (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (hS2 : ∀ N kk, MemLp (fun ω => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) 2) :
    FwdHypPrim A r op p ctx ((fun N => sa N ^ 2) :: (fun N => sb N ^ 2) :: rest)
      (EQ Ω Tk fun N ω kk => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) := by
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r d o N := fun N hN => (hn.ratio_pos hN).le
  refine FwdHypPrim.contractInit hk hsame ho hf hcoh
    (upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2)
    (n := fun N => N ^ val A r o)
    (fun N _ => rfl) ⟨fun N _ => sq_nonneg _, fun N _ => sq_nonneg _, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _)⟩
    1 (fun N hN => ?_)
  rw [one_mul]
  refine le_of_eq ?_
  rw [EQ_eq_sum Tk _ N (hS2 N)]
  have hrow : ∀ kk, ∫ ω, (Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) ^ 2
      = kf N ^ 2 * ((d N : ℝ) * (sa N ^ 2 * sb N ^ 2)) := fun kk =>
    contract_init_forward_unconditional (Tq N) (Tk N) (d N) (kf N) (sa N) (sb N) (a N) (b N) (q N) kk
      (ha2 N) (hb2 N kk) (horth N) (hind N kk) (hsa N) (hsb N kk)
  simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have : (Tk N : ℝ) ≠ 0 := by exact_mod_cast (hTk N).ne'
  rw [sizeRatio_mul (A := A) (r := r) d o hN]
  field_simp

/-- `dominantInputSize` returns one of the inputs' sizes. -/
theorem dominantInputSize_mem {op : OpInfo} {tot : Exp} (h : dominantInputSize op = pure tot) : tot ∈ op.inputSizes := by
  have h1 := congrArg (fun m => m.run {}) h
  cases hm : Exp.maxList op.inputSizes with
  | none => simp [dominantInputSize, maxOf, need, hm] at h1; cases h1
  | some t =>
    by_cases hc : t ∈ op.inputSizes
    · simp [dominantInputSize, maxOf, need, hm, hc] at h1
      have : t = tot := by
        have h2 := congrArg (fun r : Except String (Exp × Effects) => match r with | .ok p => some p.1 | _ => none) h1
        exact Option.some.inj h2
      subst this
      exact hc
    · simp [dominantInputSize, maxOf, need, hm, hc] at h1
      cases h1

end TensorEngine.Rules
