/- `AttendReal` from primitive hypotheses: the weights a causal softmax of measurable scores under spread attention
   (`prodBound_softmax_of_spread` gives the product bound `p2` without independence), the values the executed linear
   map of fixed tokens (`linearValues_forward` gives `hV2`, `hind`, `hdiag` and `hoff` with ρ the tokens' P-weighted
   Gram mass, so value independence `hcommon` becomes a condition on the tokens' Gram matrix). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.RuleBundles.LinearValues
import TensorEngine.Proofs.RuleBundles.Real
import TensorEngine.Proofs.RuleBundles.Spread

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Bundles

open Exp

variable {A : Finset String} {r : String → ℝ}

/-- The causal softmax row is a measurable function of the scores. -/
theorem measurable_causalSoftmaxRow {T : ℕ} (q : Fin T) :
    Measurable fun s : Fin T → ℝ => Ops.causalSoftmaxRow q s := by
  refine measurable_pi_iff.mpr fun k => ?_
  simp_rw [Ops.causalSoftmaxRow_eq]
  by_cases hk : k ≤ q
  · simp only [hk, if_true]
    refine (Real.measurable_exp.comp (measurable_pi_apply k)).div (Finset.measurable_sum _ fun j _ => ?_)
    by_cases hj : j ≤ q
    · simp only [hj, if_true]; exact Real.measurable_exp.comp (measurable_pi_apply j)
    · simp only [hj, if_false]; exact measurable_const
  · simp only [hk, if_false]; exact measurable_const

/-- The mean square is a measurable function of the vector. -/
theorem measurable_meanSquare (T : ℕ) : Measurable fun v : Fin T → ℝ => Ops.meanSquare T v := by
  simp_rw [Ops.meanSquare_eq]
  exact (Finset.measurable_sum _ fun k _ => (measurable_pi_apply k).pow_const 2).div_const _

/-- The key average of the per-key mean squares of L² entries is integrable. -/
theorem integrable_avgMs {Ω : Type*} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {T d : ℕ}
    (V : Ω → Fin T → Fin d → ℝ) (hV2 : ∀ k j, MemLp (fun ω => V ω k j) 2) : Integrable fun ω => avgMs (V ω) := by
  unfold avgMs
  simp only [Ops.meanSquare_eq]
  exact (integrable_finset_sum _ fun k _ =>
    (integrable_finset_sum _ fun j _ => (hV2 k j).integrable_sq).div_const _).div_const _

/-- The tokens' Gram mass weighted by the random weights off the diagonal: Σ_{k≠k'} E[P_k P_k'] ⟨z_k, z_k'⟩. -/
noncomputable def gramMass {Ω : Type*} [MeasureSpace Ω] {T n : ℕ} (P : Ω → Fin T → ℝ) (z : Fin T → Fin n → ℝ) : ℝ :=
  ∑ k, ∑ k', if k = k' then 0 else (∫ ω, P ω k * P ω k') * ∑ c, z k c * z k' c

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
  {T d n : ℝ → ℕ}

/-- **`AttendReal` from spread softmax weights and linear values of fixed tokens.** The weights are the causal softmax
    at query q of measurable scores s, spread (scores within 2M on the attended keys, T ≤ c (q + 1)); the values are
    V_k = `Ops.linear` kv W z_k with W's rows of L² orthogonal entries of second moment sd², tokens of common squared
    norm zz, and the scores independent of W. Value independence is the token-Gram condition `hgram`
    (`gramMass` ≤ Km N^-eff zz). `p2` is proved with K2 = e^(4M) |c|; `p1`, `p3` (the weights' change against the
    values and against their change) remain hypotheses. -/
noncomputable def AttendReal.ofSpreadLinear {keys eff ag : Exp} (D : AttendData Ω T d) (hag : ag = keys)
    (hT : SizeTheta A r T keys) (hdpos : ∀ N : ℝ, 1 ≤ N → 0 < d N)
    (q : ∀ N, Fin (T N)) (s : ∀ N, Ω N → Fin (T N) → ℝ) (M c : ℝ)
    (hP : ∀ N ω, D.P N ω = Ops.causalSoftmaxRow (q N) (s N ω)) (hs : ∀ N, AEMeasurable (s N) volume)
    (hM : ∀ N ω j k, j ≤ q N → k ≤ q N → s N ω j - s N ω k ≤ 2 * M)
    (hc : ∀ N, (T N : ℝ) ≤ c * (((q N : ℕ) : ℝ) + 1))
    (kv sd2 zz : ℝ → ℝ) (z : ∀ N, Fin (T N) → Fin (n N) → ℝ) (W : ∀ N, Ω N → Fin (d N) → Fin (n N) → ℝ)
    (hV : ∀ N ω k j, D.V N ω k j = Ops.linear (kv N) (W N ω) (z N k) j)
    (hW2 : ∀ N j c, MemLp (fun ω => W N ω j c) 2)
    (horth : ∀ N j c c', c ≠ c' → ∫ ω, W N ω j c * W N ω j c' = 0)
    (hsd : ∀ N j c, ∫ ω, (W N ω j c) ^ 2 = sd2 N) (hz : ∀ N k, ∑ c, z N k c ^ 2 = zz N)
    (hind : ∀ N, IndepFun (s N) (W N))
    (Km : ℝ) (hgram : ∀ N : ℝ, 1 ≤ N → max (gramMass (D.P N) (z N)) 0 * N ^ val A r eff ≤ Km * zz N)
    (hDV2 : ∀ c N k j, MemLp (fun ω => D.DV c N ω k j) 2) (K1 K3 : ℝ)
    (p1 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.V N ω)) K1)
    (p3 : ∀ c N, ProdBound (fun ω => Ops.meanSquare (T N) (D.DP c N ω)) (fun ω => avgMs (D.DV c N ω)) K3) :
    AttendReal A r keys eff ag Ω T d :=
  have hPs : ∀ N, AEMeasurable (fun ω => Ops.causalSoftmaxRow (q N) (s N ω)) volume := fun N =>
    (measurable_causalSoftmaxRow (q N)).comp_aemeasurable (hs N)
  have hPW : ∀ N, IndepFun (fun ω k => D.P N ω k) (fun ω j c => W N ω j c) := fun N => by
    simp_rw [hP]; exact (hind N).comp (measurable_causalSoftmaxRow (q N)) measurable_id
  have hlin := fun N => linearValues_forward (kv N) (sd2 N) (zz N) (z N) (fun j c ω => W N ω j c)
    (fun k ω => D.P N ω k) (hW2 N) (horth N) (hsd N) (hz N) (hPW N)
  have hV2 : ∀ N k j, MemLp (fun ω => D.V N ω k j) 2 := fun N k j => by simp_rw [hV]; exact (hlin N).1 k j
  have hdiag : ∀ N k j, ∫ ω, (D.V N ω k j) ^ 2 = kv N ^ 2 * (sd2 N * zz N) := fun N k j => by
    simp_rw [hV]; exact (hlin N).2.2.1 k j
  { D := D
    hag := hag
    hT := hT
    hdpos := hdpos
    hP0 := fun N ω k => by rw [hP]; exact (causalSoftmaxRow_prob _ _).1 k
    hP1 := fun N ω => by rw [hP]; exact (causalSoftmaxRow_prob _ _).2
    hPm := fun N k => by
      simp_rw [hP]; exact ((measurable_pi_apply k).comp_aemeasurable (hPs N)).aestronglyMeasurable
    hV2 := hV2
    hind := fun N j => by simp_rw [hV]; exact (hlin N).2.1 j
    s2 := fun N _ => kv N ^ 2 * (sd2 N * zz N)
    rho := fun N _ => kv N ^ 2 * (sd2 N * gramMass (D.P N) (z N))
    hdiag := hdiag
    hoff := fun N j => le_of_eq (by
      unfold gramMass
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun k' _ => ?_
      split_ifs
      · ring
      · have e : ∫ ω, D.V N ω k j * D.V N ω k' j = kv N ^ 2 * (sd2 N * ∑ c, z N k c * z N k' c) := by
          simp_rw [hV]; exact (hlin N).2.2.2 k k' j
        rw [e]; ring)
    Km := Km
    hcommon := fun N hN => by
      have hd : (0 : ℝ) < d N := by exact_mod_cast hdpos N hN
      have hEQK : EQK Ω T d D.V N = kv N ^ 2 * (sd2 N * zz N) := by
        have h := avgMs_integral (Fin.pos (q N)) (hdpos N hN) (fun k j ω => D.V N ω k j) _ (hV2 N) (hdiag N)
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h
        rw [EQK, h]; field_simp
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [hEQK, mul_div_cancel_left₀ _ hd.ne']
      have hg := hgram N hN
      by_cases ha : 0 ≤ kv N ^ 2 * sd2 N
      · rw [← mul_assoc, ← mul_zero (kv N ^ 2 * sd2 N), ← mul_max_of_nonneg _ _ ha, mul_assoc]
        calc kv N ^ 2 * sd2 N * (max (gramMass (D.P N) (z N)) 0 * N ^ val A r eff)
            ≤ kv N ^ 2 * sd2 N * (Km * zz N) := mul_le_mul_of_nonneg_left hg ha
          _ = Km * (kv N ^ 2 * (sd2 N * zz N)) := by ring
      · -- sd² < 0 only without token entries (n = 0): then the Gram mass and zz vanish
        have hn : n N = 0 := by
          by_contra hn
          have h0 := hsd N ⟨0, hdpos N hN⟩ ⟨0, Nat.pos_of_ne_zero hn⟩
          exact ha (mul_nonneg (sq_nonneg _) (h0 ▸ integral_nonneg fun ω => sq_nonneg _))
        have : IsEmpty (Fin (n N)) := by rw [hn]; infer_instance
        have hzz : zz N = 0 := by rw [← hz N (q N)]; simp
        simp [gramMass, hzz]
    K1 := K1
    K2 := Real.exp (4 * M) * |c|
    K3 := K3
    p1 := p1
    p2 := fun c' N => by
      have e : (fun ω => Ops.meanSquare (T N) (D.P N ω))
          = fun ω => Ops.meanSquare (T N) (Ops.causalSoftmaxRow (q N) (s N ω)) := funext fun ω => by rw [hP]
      rw [e]
      exact prodBound_softmax_of_spread (Fin.pos (q N)) (q N) (s N) M c (hM N) (hc N)
        ((measurable_meanSquare (T N)).comp_aemeasurable (hPs N)).aestronglyMeasurable
        (integrable_avgMs (D.DV c' N) (hDV2 c' N)) fun ω => avgMs_nonneg _
    p3 := p3 }

end TensorEngine.Rules.Bundles
