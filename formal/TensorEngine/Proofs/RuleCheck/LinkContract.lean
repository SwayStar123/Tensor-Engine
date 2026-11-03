/- The score contraction's bundle (`ContractClaims`, ConcreteAttn.lean) for one query row of a real contraction:
   forward from the unconditional form of claims.CONTRACT_INIT_FORWARD (`contract_init_forward_unconditional`: query and key rows independent; the row at init), change from the product rule (claims.MUL_DELTA:
   (a + da)(b + db) - a b = da b + a db + da db), the coherent sum over the d features, d of order N^o (`SizeTheta`) (Cauchy–Schwarz:
   (Σ_c y_c)² ≤ d Σ_c y_c², the aligned gain d²) and claims.MUL_FORWARD for each product of independent factors.
   Hypotheses: per entry, the factors of each product independent and in L², the entries' second moments constant
   (sa², sb² at init; δa_c, δb_c for the channel changes); the quantities of the inputs are these constants. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.AttentionBasic
import TensorEngine.Proofs.Elementwise
import TensorEngine.Proofs.RuleCheck.ConcreteAttnBasic
import TensorEngine.Proofs.RuleCheck.Link4Basic
import TensorEngine.Proofs.RuleCheck.Link5Basic
import TensorEngine.Proofs.RuleCheck.LinkContractBasic
import TensorEngine.Proofs.RuleCheck.Sizes

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules

open Exp

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- E[(u v)²] = E u² E v² for independent L² factors (claims.MUL_FORWARD), with the product's square integrable. -/
theorem mul_sq_integral {α : Type} [MeasureSpace α] [IsProbabilityMeasure (volume : Measure α)] {u v : α → ℝ}
    (hu : MemLp u 2) (hv : MemLp v 2) (h : IndepFun u v) :
    Integrable (fun ω => (u ω * v ω) ^ 2) ∧ ∫ ω, (u ω * v ω) ^ 2 = (∫ ω, u ω ^ 2) * ∫ ω, v ω ^ 2 :=
  ⟨(memLp_two_mul_of_indep hu hv h).integrable_sq, mul_forward_identity_holds u v hu hv h⟩

/-- **`ContractClaims` for one query row of a real contraction.** -/
theorem contractClaims_of_real {o k ag : Exp} (hag : ag = o) (Tq Tk d : ℝ → ℕ) (hTk : ∀ N, 0 < Tk N) (hd : ∀ N, 0 < d N)
    (hn : SizeTheta A r d o) (kf sa sb : ℝ → ℝ) (δa δb : Fin 4 → ℝ → ℝ)
    (hk2 : Upper A r (fun N => kf N ^ 2) k)
    (a : ∀ N, Fin (Tq N) → Fin (d N) → Ω N → ℝ) (b : ∀ N, Fin (Tk N) → Fin (d N) → Ω N → ℝ)
    (da : Fin 4 → ∀ N, Fin (Tq N) → Fin (d N) → Ω N → ℝ) (db : Fin 4 → ∀ N, Fin (Tk N) → Fin (d N) → Ω N → ℝ)
    (q : ∀ N, Fin (Tq N))
    -- the forward's hypotheses (`contract_init_forward_unconditional`)
    (ha2 : ∀ N c, MemLp (a N (q N) c) 2) (hb2 : ∀ N kk c, MemLp (b N kk c) 2)
    (horth : ∀ N c c', c ≠ c' → ∫ ω, a N (q N) c ω * a N (q N) c' ω = 0)
    (hind : ∀ N kk, IndepFun (fun ω c => a N (q N) c ω) (fun ω c => b N kk c ω))
    (hsa : ∀ N c, ∫ ω, (a N (q N) c ω) ^ 2 = sa N ^ 2) (hsb : ∀ N kk c, ∫ ω, (b N kk c ω) ^ 2 = sb N ^ 2)
    (hS2 : ∀ N kk, MemLp (fun ω => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) 2)
    -- the change's: per entry, each product's factors independent, in L², with constant second moments
    (hda2 : ∀ e N c, MemLp (da e N (q N) c) 2) (hdb2 : ∀ e N kk c, MemLp (db e N kk c) 2)
    (i1 : ∀ e N kk c, IndepFun (da e N (q N) c) (b N kk c)) (i2 : ∀ e N kk c, IndepFun (a N (q N) c) (db e N kk c))
    (i3 : ∀ e N kk c, IndepFun (da e N (q N) c) (db e N kk c))
    (hδa : ∀ e N c, ∫ ω, (da e N (q N) c ω) ^ 2 = δa e N) (hδb : ∀ e N kk c, ∫ ω, (db e N kk c ω) ^ 2 = δb e N) :
    ContractClaims A r ((fun N => sa N ^ 2), δa 0, δa 1, δa 2, δa 3) ((fun N => sb N ^ 2), δb 0, δb 1, δb 2, δb 3)
      (CQ Ω Tk (fun N ω kk => Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk)
        fun e N ω kk => Ops.contract (kf N) (fun q' c => a N q' c ω + da e N q' c ω)
            (fun k' c => b N k' c ω + db e N k' c ω) (q N) kk
          - Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) o k ag := by
  subst hag
  have nδa : ∀ e N, 0 ≤ δa e N := fun e N => by
    rw [← hδa e N ⟨0, hd N⟩]; exact integral_nonneg fun _ => sq_nonneg _
  have nδb : ∀ e N, 0 ≤ δb e N := fun e N => by
    rw [← hδb e N ⟨0, hTk N⟩ ⟨0, hd N⟩]; exact integral_nonneg fun _ => sq_nonneg _
  have chqa : ∀ (f : ℝ → ℝ) (g : Fin 4 → ℝ → ℝ) e, chq (f, g 0, g 1, g 2, g 3) e = g e := fun f g e => by
    match e with
    | 0 => rfl
    | 1 => rfl
    | 2 => rfl
    | 3 => rfl
  obtain ⟨c1, c2, hc1, hc2, hb⟩ := hn.ratio_bounds
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ sizeRatio A r d ag N := fun N hN => (hn.ratio_pos hN).le
  obtain ⟨c2', hc2', hle⟩ := hn.le_rpow
  have hG : Upper A r (fun N => (d N : ℝ) ^ 2) ag := ⟨c2' ^ 2, fun N hN => by
    show (d N : ℝ) ^ 2 ≤ _
    calc (d N : ℝ) ^ 2 ≤ (c2' * N ^ val A r ag) ^ 2 := pow_le_pow_left₀ (Nat.cast_nonneg _) (hle N hN) 2
      _ = c2' ^ 2 * N ^ (2 * val A r ag) := by rw [mul_pow, rpow_sq_eq (by linarith : (0 : ℝ) < N)]⟩
  refine ⟨fun N => sizeRatio A r d ag N * kf N ^ 2, fun N => N ^ val A r ag, fun N => (d N : ℝ) ^ 2, 3 / c1,
    upper_fmul (c := c2) (fun N hN => ⟨hρ0 N hN, (hb N hN).2⟩) (fun N _ => sq_nonneg _) hk2,
    fun N _ => rfl, hG,
    ⟨fun N _ => sq_nonneg _, fun N hN => mul_nonneg (hρ0 N hN) (sq_nonneg _), fun N _ => sq_nonneg _,
      fun N _ => sq_nonneg _,
      fun e => ⟨by rw [chqa]; exact fun N _ => nδa e N, by rw [chqa]; exact fun N _ => nδb e N⟩⟩,
    ⟨EQ_nonneg _ _, EQ_nonneg _ _, EQ_nonneg _ _, EQ_nonneg _ _⟩, fun N hN => ?_, fun e N hN => ?_⟩
  · -- the forward: `contract_init_forward_unconditional` on every key
    simp only [CQ]
    rw [EQ_eq_sum Tk _ N (hS2 N)]
    have hrow : ∀ kk, ∫ ω, (Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) ^ 2
        = kf N ^ 2 * ((d N : ℝ) * (sa N ^ 2 * sb N ^ 2)) := fun kk =>
      contract_init_forward_unconditional (Tq N) (Tk N) (d N) (kf N) (sa N) (sb N) (a N) (b N) (q N) kk
        (ha2 N) (hb2 N kk) (horth N) (hind N kk) (hsa N) (hsb N kk)
    simp only [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have : (Tk N : ℝ) ≠ 0 := by exact_mod_cast (hTk N).ne'
    rw [sizeRatio_mul (A := A) (r := r) d ag hN]
    field_simp
  · -- the change: the product rule, Cauchy–Schwarz over the features, MUL_FORWARD per product
    rw [chqa, chqa, chq_CQ]
    set u : Fin (Tk N) → Fin (d N) → Ω N → ℝ := fun kk c ω => da e N (q N) c ω * b N kk c ω
    set v : Fin (Tk N) → Fin (d N) → Ω N → ℝ := fun kk c ω => a N (q N) c ω * db e N kk c ω
    set w : Fin (Tk N) → Fin (d N) → Ω N → ℝ := fun kk c ω => da e N (q N) c ω * db e N kk c ω
    have Iu := fun kk c => mul_sq_integral (hda2 e N c) (hb2 N kk c) (i1 e N kk c)
    have Iv := fun kk c => mul_sq_integral (ha2 N c) (hdb2 e N kk c) (i2 e N kk c)
    have Iw := fun kk c => mul_sq_integral (hda2 e N c) (hdb2 e N kk c) (i3 e N kk c)
    set B : Ω N → ℝ := fun ω => (∑ kk, kf N ^ 2 * (d N : ℝ) * ∑ c, 3 * ((u kk c ω) ^ 2 + (v kk c ω) ^ 2
      + (w kk c ω) ^ 2)) / Tk N with hB
    have hpt : ∀ ω, Ops.meanSquare (Tk N) (fun kk => Ops.contract (kf N) (fun q' c => a N q' c ω + da e N q' c ω)
          (fun k' c => b N k' c ω + db e N k' c ω) (q N) kk
          - Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk) ≤ B ω := by
      intro ω
      rw [Ops.meanSquare_eq]
      apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
      refine Finset.sum_le_sum fun kk _ => ?_
      have e1 : Ops.contract (kf N) (fun q' c => a N q' c ω + da e N q' c ω)
            (fun k' c => b N k' c ω + db e N k' c ω) (q N) kk
          - Ops.contract (kf N) (fun q' c => a N q' c ω) (fun k' c => b N k' c ω) (q N) kk
          = kf N * ∑ c, (u kk c ω + v kk c ω + w kk c ω) := by
        simp only [Ops.contract_apply, u, v, w, Finset.mul_sum, ← Finset.sum_sub_distrib, Finset.sum_mul]
        exact Finset.sum_congr rfl fun c _ => by ring
      rw [e1, mul_pow, mul_assoc]
      apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
      calc (∑ c, (u kk c ω + v kk c ω + w kk c ω)) ^ 2 ≤ (d N : ℝ) * ∑ c, (u kk c ω + v kk c ω + w kk c ω) ^ 2 :=
            sq_sum_le_card_mul _ _
        _ ≤ (d N : ℝ) * ∑ c, 3 * ((u kk c ω) ^ 2 + (v kk c ω) ^ 2 + (w kk c ω) ^ 2) := by
            apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
            exact Finset.sum_le_sum fun c _ => by
              nlinarith [sq_nonneg (u kk c ω - v kk c ω), sq_nonneg (v kk c ω - w kk c ω),
                sq_nonneg (u kk c ω - w kk c ω)]
    have hint : ∀ kk c, Integrable (fun ω => 3 * ((u kk c ω) ^ 2 + (v kk c ω) ^ 2 + (w kk c ω) ^ 2)) :=
      fun kk c => ((((Iu kk c).1).add (Iv kk c).1).add (Iw kk c).1).const_mul 3
    have hBint : Integrable B := by
      refine Integrable.div_const ?_ _
      exact integrable_finset_sum _ fun kk _ => (integrable_finset_sum _ fun c _ => hint kk c).const_mul _
    have hE := E_le (fun _ => Ops.meanSquare_nonneg _ _) hBint hpt
    have hBval : ∫ ω, B ω = 3 * (((d N : ℝ) ^ 2 * kf N ^ 2) * (δa e N * sb N ^ 2 + sa N ^ 2 * δb e N
        + δa e N * δb e N)) := by
      have hc : ∀ kk c, ∫ ω, 3 * ((u kk c ω) ^ 2 + (v kk c ω) ^ 2 + (w kk c ω) ^ 2)
          = 3 * (δa e N * sb N ^ 2 + sa N ^ 2 * δb e N + δa e N * δb e N) := fun kk c => by
        have j1 : Integrable (fun ω => u kk c ω ^ 2) := (Iu kk c).1
        have j2 : Integrable (fun ω => v kk c ω ^ 2) := (Iv kk c).1
        have j3 : Integrable (fun ω => w kk c ω ^ 2) := (Iw kk c).1
        have j12 : Integrable (fun ω => u kk c ω ^ 2 + v kk c ω ^ 2) := j1.add j2
        have e1 : ∫ ω, u kk c ω ^ 2 = δa e N * sb N ^ 2 := by
          have := (Iu kk c).2; simp only [u] at this ⊢; rw [this, hδa, hsb]
        have e2 : ∫ ω, v kk c ω ^ 2 = sa N ^ 2 * δb e N := by
          have := (Iv kk c).2; simp only [v] at this ⊢; rw [this, hsa, hδb]
        have e3 : ∫ ω, w kk c ω ^ 2 = δa e N * δb e N := by
          have := (Iw kk c).2; simp only [w] at this ⊢; rw [this, hδa, hδb]
        rw [integral_const_mul, integral_add j12 j3, integral_add j1 j2, e1, e2, e3]
      simp only [hB]
      rw [integral_div, integral_finset_sum _ fun kk _ => (integrable_finset_sum _ fun c _ => hint kk c).const_mul _]
      simp only [integral_const_mul, integral_finset_sum _ fun c _ => hint _ c, hc, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have : (Tk N : ℝ) ≠ 0 := by exact_mod_cast (hTk N).ne'
      field_simp
    unfold EQ
    refine hE.trans (hBval.le.trans ?_)
    have hX : 0 ≤ δa e N * sb N ^ 2 + sa N ^ 2 * δb e N + δa e N * δb e N := by
      have := nδa e N; have := nδb e N; positivity
    have hnn : 0 ≤ 3 * (((d N : ℝ) ^ 2 * kf N ^ 2) * (δa e N * sb N ^ 2 + sa N ^ 2 * δb e N
        + δa e N * δb e N)) := by positivity
    refine le_trans (le_mul_of_one_le_left hnn ((one_le_div hc1).2 (hb N hN).1)) (le_of_eq ?_)
    beta_reduce
    ring

end TensorEngine.Rules
