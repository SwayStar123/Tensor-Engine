/- The init weight's action on a change that splits into a part built through W0^T and a part independent of W0
   (claims.PROPAGATION_SPLIT, `rules.propagation_gain`).

   A change dx of a linear layer's input is the sum of a part `B` with ANY dependence on the init matrix W0 (built by
   backpropagation through W0 itself, or anything else) and a part `Ee` independent of W0. On the operator-norm event E
   (|W0 v|^2 <= 64 sd^2 (m + n) |v|^2 for all v; for Gaussian entries its complement has probability at most
   (9 e^-8)^(m+n)), with the change truncated to E as in `LinearNode.lean`:
       E ms(k W0 dx) <= 2 (64 k^2 sd^2 (n + n^2/m)) E ms(1_E B) + 2 k^2 sd^2 n E ms(Ee):
   the operator norm for the built part (no hypothesis on how it depends on W0), independence and the orthogonality of
   W0's entries for the rest (`EQ_linear_init`). With the built part of relative size `qs` (E ms(1_E B) <= qs E ms dx)
   and the rest no larger than the change up to a constant, the gain is at most
   128 qs (n + n^2/m) + 2 Ke n, whose scale is the model's `propagationGain` for the share s of the built part
   (`upper_split_gain`): max(fan_in/2, fan_in - fan_out/2 + s) (`propagationGain_ge`).

   `nodeHyp_linear_split` is `nodeHyp_linear_trained` with this decomposition in place of the operator-norm bound on
   the whole change (it IS that theorem for share 0: B = dx, Ee = 0). -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedRules.Node
import TensorEngine.Proofs.TrainedRules.GaussFields
import TensorEngine.Proofs.Composition3.RectOpNorm

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory

namespace TensorEngine.Rules.Trained

open Exp Claims TensorEngine.Rules

variable {A : Finset String} {r : String → ℝ}

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]

/-- ms(a + b) <= 2 (ms a + ms b). -/
theorem ms_add_le (n : ℕ) (a b : Fin n → ℝ) :
    Ops.meanSquare n (fun i => a i + b i) ≤ 2 * (Ops.meanSquare n a + Ops.meanSquare n b) := by
  simp only [Ops.meanSquare_eq]
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg _
  rw [← add_div, mul_div_assoc']
  apply div_le_div_of_nonneg_right _ hn
  rw [← Finset.sum_add_distrib, Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  nlinarith [sq_nonneg (a i - b i)]

/-- The executed linear map is additive in its input. -/
theorem linear_add_apply (k : ℝ) {m n : ℕ} (W : Fin m → Fin n → ℝ) (a b : Fin n → ℝ) :
    Ops.linear k W (fun j => a j + b j) = fun i => Ops.linear k W a i + Ops.linear k W b i := by
  funext i
  simp only [Ops.linear_apply, mul_add, Finset.sum_add_distrib, add_mul]

/-- **The init part's action on a split change**: for ANY dependence of B on W0 (and any B in L^2), a part Ee
    independent of the rows of W0, and the change truncated to the event E on which W0 has the operator-norm bound,
    E ms(k W0 dx) <= 2 k^2 sd^2 (64 (n + n^2/m)) E ms(1_E B) + 2 k^2 sd^2 n E ms(Ee). -/
theorem EQ_linRV_split_le {m nn : ℝ → ℕ} (kf sd : ℝ → ℝ) (W : ∀ N, Fin (m N) → Fin (nn N) → Ω N → ℝ)
    (B Ee : ∀ N, Ω N → Fin (nn N) → ℝ) (E : ∀ N, Set (Ω N)) (N : ℝ) (hm : 0 < m N) (hnn : 0 < nn N)
    (hEm : MeasurableSet (E N))
    (hop : ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * sd N ^ 2) (fun i j => W N i j ω))
    (hW2 : ∀ i j, MemLp (W N i j) 2) (hB2 : ∀ j, MemLp (fun ω => B N ω j) 2)
    (hE2 : ∀ j, MemLp (fun ω => Ee N ω j) 2)
    (horth : ∀ i j j', j ≠ j' → ∫ ω, W N i j ω * W N i j' ω = 0) (hsd : ∀ i j, ∫ ω, (W N i j ω) ^ 2 = sd N ^ 2)
    (hind : ∀ i, IndepFun (fun ω j => W N i j ω) (fun ω j => Ee N ω j)) :
    EQ Ω m (linRV m nn kf (fun N ω i j => W N i j ω)
        (fun N ω j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω)) N
      ≤ 2 * (kf N ^ 2 * sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N))
            * EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B N ω j) ω) N)
        + 2 * (kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn Ee N)) := by
  classical
  set c1 : ℝ := kf N ^ 2 * (64 * sd N ^ 2) * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) with hc1
  have hc1_0 : 0 ≤ c1 := by positivity
  -- the truncated built part and the independent part's image, with their integrability
  have hB1 : ∀ j, MemLp (fun ω => (E N).indicator (fun ω => B N ω j) ω) 2 := fun j => (hB2 j).indicator hEm
  have iB1 : Integrable (fun ω => Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)) := by
    simp only [Ops.meanSquare_eq]
    exact (integrable_finset_sum _ fun j _ => (hB1 j).integrable_sq).div_const _
  have hY2 : ∀ i, MemLp (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω) i) 2 := by
    intro i
    have hprod : ∀ j, MemLp (fun ω => W N i j ω * Ee N ω j) 2 := fun j =>
      memLp_two_mul_of_indep (hW2 i j) (hE2 j) ((hind i).comp
        (φ := fun y : Fin (nn N) → ℝ => y j) (ψ := fun y : Fin (nn N) → ℝ => y j) (by fun_prop) (by fun_prop))
    have hs := (memLp_finset_sum Finset.univ fun j _ => hprod j).mul_const (kf N)
    have he : (fun ω => Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω) i)
        = fun ω => (∑ j, W N i j ω * Ee N ω j) * kf N := by
      funext ω; simp [Ops.linear_apply]
    rw [he]; exact hs
  have iLe : Integrable (fun ω => Ops.meanSquare (m N)
      (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) := by
    simp only [Ops.meanSquare_eq]
    exact (integrable_finset_sum _ fun i _ => (hY2 i).integrable_sq).div_const _
  -- the pointwise bound
  have hpt : ∀ ω, Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω)
        (fun j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω))
      ≤ 2 * (c1 * Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
          + Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) := by
    intro ω
    by_cases hω : ω ∈ E N
    · simp only [Set.indicator_of_mem hω]
      rw [linear_add_apply]
      refine (ms_add_le _ _ _).trans ?_
      have hB := ms_linear_le_of_opBound hm hnn (kf N) _ (fun i j => W N i j ω) (hop ω hω) (fun j => B N ω j)
      nlinarith [hB, Ops.meanSquare_nonneg (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))]
    · simp only [Set.indicator_of_notMem hω]
      have h0 : Ops.linear (kf N) (fun i j => W N i j ω) (fun _ => (0 : ℝ)) = fun _ => 0 := by
        funext i; simp [Ops.linear_apply]
      simp only [h0, ms_zero]
      have := Ops.meanSquare_nonneg (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))
      nlinarith
  have hint : Integrable (fun ω => 2 * (c1 * Ops.meanSquare (nn N)
      (fun j => (E N).indicator (fun ω => B N ω j) ω) + Ops.meanSquare (m N)
        (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω)))) :=
    ((iB1.const_mul c1).add iLe).const_mul 2
  have h1 : EQ Ω m (linRV m nn kf (fun N ω i j => W N i j ω)
        (fun N ω j => (E N).indicator (fun ω => B N ω j + Ee N ω j) ω)) N
      ≤ ∫ ω, 2 * (c1 * Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
          + Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))) :=
    E_le (fun _ => Ops.meanSquare_nonneg _ _) hint hpt
  refine h1.trans (le_of_eq ?_)
  rw [integral_const_mul, integral_add (iB1.const_mul c1) iLe, integral_const_mul]
  have hL := EQ_linear_init m nn kf sd W Ee N (by exact_mod_cast hm) (by exact_mod_cast hnn) hW2 hE2 horth hsd hind
  have e1 : ∫ ω, Ops.meanSquare (nn N) (fun j => (E N).indicator (fun ω => B N ω j) ω)
      = EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B N ω j) ω) N := rfl
  have e2 : ∫ ω, Ops.meanSquare (m N) (Ops.linear (kf N) (fun i j => W N i j ω) (Ee N ω))
      = kf N ^ 2 * sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn Ee N) := hL
  rw [e1, e2, hc1]
  ring

/-- The scale of the split gain: with a built part of relative size qs (scale s <= 0) and a constant Ke for the rest, the
    gain 128 qs (n + n^2/m) + 2 Ke n has the scale of any pg >= fan_in/2 and >= fan_in - fan_out/2 + s (the model's
    `propagationGain`, `propagationGain_ge`). -/
theorem upper_split_gain {nn m : ℝ → ℕ} {fi fo s pg : Exp} {qs : ℝ → ℝ} (hr : ∀ a, 0 ≤ r a)
    (hn : ThetaSize A r nn fi) (hmN : ThetaSize A r m fo) (hs : Upper A r qs s) (hqs : Nonneg qs)
    (hs0 : ∀ x, get s x ≤ 0) (Ke : ℝ) (hKe : 0 ≤ Ke)
    (h1 : ∀ x, get (fi.smul (1 / 2)) x ≤ get pg x)
    (h2 : ∀ x, get ((fi.sub (fo.smul (1 / 2))).add s) x ≤ get pg x) :
    Upper A r (fun N => 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ)) pg := by
  obtain ⟨cn, hcn, hnu⟩ := hn.upper
  obtain ⟨cm, hcm, hml⟩ := hmN.lower
  obtain ⟨Cs, hCs0, hCs⟩ := upper_nonneg_const hs
  have v1 := val_mono A r hr h1
  have v2 := val_mono A r hr h2
  have v3 := val_mono A r hr (g := Exp.one) (fun x => (hs0 x).trans (le_of_eq (get_one x).symm))
  simp only [val_smul, val_sub, val_add, val_one] at v1 v2 v3
  push_cast at v1 v2
  refine ⟨128 * Cs * cn + 128 * Cs * (cn ^ 2 / cm) + 2 * Ke * cn, fun N hN => ?_⟩
  have hN0 : (0 : ℝ) < N := by linarith
  set a := val A r fi
  set b := val A r fo
  set p := val A r pg
  set vs := val A r s
  have hb : (0 : ℝ) < N ^ b := Real.rpow_pos_of_pos hN0 _
  have hnn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  have hmpos : 0 < cm * N ^ b := mul_pos hcm hb
  have hq0 := hqs N hN
  have hqle : qs N ≤ Cs * N ^ (2 * vs) := hCs N hN
  have hnle : (nn N : ℝ) ≤ cn * N ^ a := hnu N hN
  have hsq : (nn N : ℝ) ^ 2 / m N ≤ cn ^ 2 / cm * N ^ (a + a - b) := by
    have h1' : (nn N : ℝ) ^ 2 ≤ (cn * N ^ a) ^ 2 := pow_le_pow_left₀ hnn0 hnle 2
    calc (nn N : ℝ) ^ 2 / m N ≤ (cn * N ^ a) ^ 2 / (cm * N ^ b) :=
          div_le_div₀ (by positivity) h1' hmpos (hml N hN)
      _ = cn ^ 2 / cm * N ^ (a + a - b) := by
          rw [Real.rpow_sub hN0, Real.rpow_add hN0]
          field_simp
  have e1 : N ^ (2 * vs) * N ^ a ≤ N ^ (2 * p) := by
    rw [← Real.rpow_add hN0]
    exact Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have e2 : N ^ (2 * vs) * N ^ (a + a - b) ≤ N ^ (2 * p) := by
    rw [← Real.rpow_add hN0]
    exact Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have e3 : N ^ a ≤ N ^ (2 * p) := Real.rpow_le_rpow_of_exponent_le hN (by linarith)
  have hqn : qs N * (nn N : ℝ) ≤ Cs * cn * (N ^ (2 * vs) * N ^ a) := by
    calc qs N * (nn N : ℝ) ≤ (Cs * N ^ (2 * vs)) * (cn * N ^ a) :=
          mul_le_mul hqle hnle hnn0 (mul_nonneg hCs0 (by positivity))
      _ = Cs * cn * (N ^ (2 * vs) * N ^ a) := by ring
  have hqs2 : qs N * ((nn N : ℝ) ^ 2 / m N) ≤ Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)) := by
    calc qs N * ((nn N : ℝ) ^ 2 / m N) ≤ (Cs * N ^ (2 * vs)) * (cn ^ 2 / cm * N ^ (a + a - b)) :=
          mul_le_mul hqle hsq (by positivity) (mul_nonneg hCs0 (by positivity))
      _ = Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)) := by ring
  show 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ) ≤ _
  have hP2 : 0 ≤ N ^ (2 * p) := by positivity
  calc 128 * qs N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * Ke * (nn N : ℝ)
      = 128 * (qs N * (nn N : ℝ)) + 128 * (qs N * ((nn N : ℝ) ^ 2 / m N)) + 2 * Ke * (nn N : ℝ) := by ring
    _ ≤ 128 * (Cs * cn * (N ^ (2 * vs) * N ^ a)) + 128 * (Cs * (cn ^ 2 / cm) * (N ^ (2 * vs) * N ^ (a + a - b)))
        + 2 * Ke * (cn * N ^ a) := by
        have := mul_le_mul_of_nonneg_left hnle (by positivity : 0 ≤ 2 * Ke)
        linarith
    _ ≤ 128 * (Cs * cn * N ^ (2 * p)) + 128 * (Cs * (cn ^ 2 / cm) * N ^ (2 * p)) + 2 * Ke * (cn * N ^ (2 * p)) := by
        have a1 := mul_le_mul_of_nonneg_left e1 (by positivity : 0 ≤ Cs * cn)
        have a2 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ Cs * (cn ^ 2 / cm))
        have a3 := mul_le_mul_of_nonneg_left e3 (by positivity : 0 ≤ 2 * Ke * cn)
        nlinarith
    _ = _ := by ring

/-- **A linear layer's node hypotheses when its input changes split into a part built through W0^T and an independent
    part** (claims.PROPAGATION_SPLIT, share s of the built part): as `nodeHyp_linear_trained`, with the operator-norm
    bound applied only to the built part `B` and the independence of the rest `Ee` from W0 used for the rest. The change
    of each channel is the truncation to E of B + Ee (`hdec`); the built part is at most a share qs (scale s <= 0) of the
    change (`hshare`) and the rest at most a constant times it (`hrest`). The model's gain is the engine's
    `propagationGain` at the share s. With s = 0, B = dx and Ee = 0 this is `nodeHyp_linear_trained`. -/
theorem nodeHyp_linear_split {op : OpInfo} {i : Nat} {σ μ gr k pg s : Exp} {ctx : Ctx} {st : String}
    {rk : Option Exp} {gs : List Exp} {m nn : ℝ → ℕ} {E : ∀ N, Set (Ω N)} (hk : op.kind = "linear")
    (hf : ctx.factor = some k) (hcoh : initCoherent op ctx.assumptions = false)
    (hst : structureOf op ctx.assumptions = pure st) (hrank : rankOf op ctx.assumptions = pure rk)
    (hug : updateGains (fans op).1 (fans op).2 st (positionsOf op) rk = pure gs)
    (hpgc : propagationGain (fans op).1 (fans op).2 (shareOf op ctx.assumptions) = pure pg)
    (hsh : shareOf op ctx.assumptions = some s) (hs0 : ∀ x, get s x ≤ 0) (hr : ∀ a, 0 ≤ r a)
    (L : LinLayer Ω m nn) (X : ∀ N, Ω N → Fin (nn N) → ℝ) (DX : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (B Ee : Fin 3 → ∀ N, Ω N → Fin (nn N) → ℝ)
    (hop : ∀ N, ∀ ω ∈ E N, OpBound (m N) (nn N) (64 * L.sd N ^ 2) (fun i j => L.W0 N i j ω))
    (hEm : ∀ N, MeasurableSet (E N))
    (hdec : ∀ c N ω j, DX c N ω j = (E N).indicator (fun ω => B c N ω j + Ee c N ω j) ω)
    (hB2 : ∀ c N j, MemLp (fun ω => B c N ω j) 2) (hE2 : ∀ c N j, MemLp (fun ω => Ee c N ω j) 2)
    (hEind : ∀ c N i, IndepFun (fun ω j => L.W0 N i j ω) (fun ω j => Ee c N ω j))
    (hshare : ∀ c, ∃ qs, Upper A r qs s ∧ Nonneg qs ∧ ∀ N : ℝ, 1 ≤ N →
      EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N ≤ qs N * EQ Ω nn (DX c) N)
    (hrest : ∀ c, ∃ Ke : ℝ, 0 ≤ Ke ∧ ∀ N : ℝ, 1 ≤ N → EQ Ω nn (Ee c) N ≤ Ke * EQ Ω nn (DX c) N)
    (hL : TClaims L A r E X DX σ μ gr k (fans op).1 (fans op).2 gs) :
    NodeHyp A r ⟨op, [i], some ⟨some σ, some μ, some gr⟩, ctx, none⟩ [CQ Ω nn X DX]
      (CQ Ω m (L.out X) (L.chg X DX)) := by
  obtain ⟨qmu, qG, Gq, Ka, hmu, hG, hGq, hKa, ⟨nmu, nG, nGq⟩, iUA, iUA2, iGA, iPA, hUA, hUA2, hGA⟩ := hL.actions
  have hpgs := hpgc
  rw [hsh] at hpgs
  obtain ⟨hg1, hg2, -⟩ := propagationGain_ge hpgs
  have hg2' := hg2 s rfl
  -- one share function and one constant for every channel: take the largest of the three channels' (they are three
  -- numbers each); `Upper` and `Nonneg` are closed under the sum
  choose qs hqsU hqsN hqsB using hshare
  choose Ke hKe0 hKeB using hrest
  set qS : ℝ → ℝ := fun N => qs 0 N + qs 1 N + qs 2 N with hqS
  have hqS_N : Nonneg qS := fun N hN => add_nonneg (add_nonneg (hqsN 0 N hN) (hqsN 1 N hN)) (hqsN 2 N hN)
  have hqS_U : Upper A r qS s := by
    obtain ⟨C0, h0⟩ := hqsU 0
    obtain ⟨C1, h1⟩ := hqsU 1
    obtain ⟨C2, h2⟩ := hqsU 2
    exact ⟨C0 + C1 + C2, fun N hN => by
      have := add_le_add (add_le_add (h0 N hN) (h1 N hN)) (h2 N hN)
      simp only [hqS]; linarith⟩
  set KE : ℝ := Ke 0 + Ke 1 + Ke 2 with hKE
  have hKE0 : 0 ≤ KE := add_nonneg (add_nonneg (hKe0 0) (hKe0 1)) (hKe0 2)
  have hP : Upper A r (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) pg :=
    upper_split_gain hr hL.hn hL.hmN hqS_U hqS_N hs0 KE hKE0 hg1 hg2'
  have hP0 : Nonneg (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) := by
    intro N hN
    have := hqS_N N hN
    have : (0 : ℝ) ≤ (nn N : ℝ) := Nat.cast_nonneg _
    have : (0 : ℝ) ≤ (nn N : ℝ) ^ 2 / m N := by positivity
    positivity
  refine ⟨FwdHyp.prim (fwdHyp_linearInit_theta hk hf hcoh m nn hL.hm L.kf L.sd L.W0 X hL.hW2 hL.hX2 hL.horth hL.hsd hL.hind
    hL.hn hL.hs hL.hk2) rfl, ?_, CQ_nonneg m _ _ 0, CQ_nonneg m _ _ 1, CQ_nonneg m _ _ 2⟩
  refine deltaHyp_linear_of_actions hk hst hrank hug hf hpgc m nn L.kf L.W0' L.G L.ΔW X DX qmu qG
    (fun N => L.sd N ^ 2)
    (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) Gq hmu hG hL.hs hL.hk2 hP hGq
    ⟨nmu, nG, fun N _ => sq_nonneg _, nGq, hP0⟩ iUA iUA2 iGA iPA Ka (by linarith) hUA hUA2 hGA (fun c N hN => ?_)
  -- the init part's action on channel c's change
  have hDX : DX c = fun N ω j => (E N).indicator (fun ω => B c N ω j + Ee c N ω j) ω :=
    funext fun N => funext fun ω => funext fun j => hdec c N ω j
  have hsplit := EQ_linRV_split_le L.kf L.sd L.W0 (B c) (Ee c) E N (by exact_mod_cast hL.hm N)
    (by exact_mod_cast hL.hnn N) (hEm N) (hop N) (hL.hW2 N) (hB2 c N) (hE2 c N) (hL.horth N) (hL.hsd N) (hEind c N)
  rw [← hDX] at hsplit
  have hqB : EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N ≤ qS N * EQ Ω nn (DX c) N := by
    refine (hqsB c N hN).trans ?_
    have hD0 := EQ_nonneg nn (DX c) N hN
    have : qs c N ≤ qS N := by
      simp only [hqS]
      fin_cases c <;> simp <;> linarith [hqsN 0 N hN, hqsN 1 N hN, hqsN 2 N hN]
    exact mul_le_mul_of_nonneg_right this hD0
  have hqE : EQ Ω nn (Ee c) N ≤ KE * EQ Ω nn (DX c) N := by
    refine (hKeB c N hN).trans ?_
    have hD0 := EQ_nonneg nn (DX c) N hN
    have : Ke c ≤ KE := by
      simp only [hKE]
      fin_cases c <;> simp <;> linarith [hKe0 0, hKe0 1, hKe0 2]
    exact mul_le_mul_of_nonneg_right this hD0
  have hk2 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 := by positivity
  have hG0 : 0 ≤ (nn N : ℝ) + (nn N : ℝ) ^ 2 / m N := by
    have : (0 : ℝ) ≤ (nn N : ℝ) := Nat.cast_nonneg _
    positivity
  have hD0 := EQ_nonneg nn (DX c) N hN
  have hnn0 : (0 : ℝ) ≤ nn N := Nat.cast_nonneg _
  calc EQ Ω m (linRV m nn L.kf L.W0' (DX c)) N
      ≤ 2 * (L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N))
            * EQ Ω nn (fun N ω j => (E N).indicator (fun ω => B c N ω j) ω) N)
        + 2 * (L.kf N ^ 2 * L.sd N ^ 2 * ((nn N : ℝ) * EQ Ω nn (Ee c) N)) := hsplit
    _ ≤ 2 * (L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)) * (qS N * EQ Ω nn (DX c) N))
        + 2 * (L.kf N ^ 2 * L.sd N ^ 2 * ((nn N : ℝ) * (KE * EQ Ω nn (DX c) N))) := by
        have a1 := mul_le_mul_of_nonneg_left hqB (by positivity : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (64 * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)))
        have a2 := mul_le_mul_of_nonneg_left hqE (by positivity : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (nn N : ℝ))
        nlinarith
    _ = 1 * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N *
          (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) N * EQ Ω nn (DX c) N) := by
        simp only []
        ring
    _ ≤ Ka * (L.kf N ^ 2 * (fun N => L.sd N ^ 2) N *
          (fun N => 128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N) + 2 * KE * (nn N : ℝ)) N * EQ Ω nn (DX c) N) := by
        have h0 : 0 ≤ L.kf N ^ 2 * L.sd N ^ 2 * (128 * qS N * ((nn N : ℝ) + (nn N : ℝ) ^ 2 / m N)
            + 2 * KE * (nn N : ℝ)) * EQ Ω nn (DX c) N := by
          have := hqS_N N hN
          positivity
        simp only []
        nlinarith [mul_le_mul_of_nonneg_right hKa h0]


/-! ### The finite-width identity of claims.PROPAGATION_SPLIT (one Gaussian matrix) -/

/-- The operator-norm event of one matrix Z (p x m): |Z u|^2 <= 64 (m + p) |u|^2 for every u. -/
def OpEv {Ω : Type} {m p : ℕ} (Z : Fin p → Fin m → Ω → ℝ) : Set Ω :=
  {ω | ∀ u : Fin m → ℝ, ∑ i, (∑ j, Z i j ω * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}

theorem measurableSet_opEv {Ω : Type} [MeasurableSpace Ω] {m p : ℕ} (Z : Fin p → Fin m → Ω → ℝ)
    (hZ : ∀ i j, Measurable (Z i j)) : MeasurableSet (OpEv Z) := by
  let C : Set (Fin p → Fin m → ℝ) :=
    {M | ∀ u : Fin m → ℝ, ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2}
  have hC : IsClosed C := by
    have : C = ⋂ u : Fin m → ℝ, {M | ∑ i, (∑ j, M i j * u j) ^ 2 ≤ 64 * ((m : ℝ) + p) * ∑ j, u j ^ 2} := by
      ext M; simp [C]
    rw [this]
    refine isClosed_iInter fun u => isClosed_le ?_ continuous_const
    fun_prop
  have hmeas : Measurable fun ω : Ω => fun i j => Z i j ω :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hZ i j
  exact hC.measurableSet.preimage hmeas

/-- **claims.PROPAGATION_SPLIT, finite width**: for a p x m matrix Z of independent N(0, 1) entries, a change b + e of
    its input with b ANY random vector in L^2 (any dependence on Z) and e in L^2 independent of Z, on the operator-norm
    event, E[1_E ms(k Z (b + e))] <= 128 k^2 (m + m^2/p) E ms(b) + 2 k^2 m E ms(e); the event has probability at least
    1 - (9 e^-8)^(m+p). -/
theorem propagation_split_bound {Ω : Type} [MeasureSpace Ω] [IsProbabilityMeasure (volume : Measure Ω)] {m p : ℕ}
    (hm : 0 < m) (hp : 0 < p) (k : ℝ) (Z : Fin p → Fin m → Ω → ℝ) (b e : Fin m → Ω → ℝ)
    (hZm : ∀ i j, Measurable (Z i j)) (hZind : iIndepFun (fun q : Fin p × Fin m => Z q.1 q.2))
    (hZlaw : ∀ i j, HasLaw (Z i j) (gaussianReal 0 1)) (hb : ∀ j, MemLp (b j) 2) (he : ∀ j, MemLp (e j) 2)
    (hind : IndepFun (fun ω (q : Fin p × Fin m) => Z q.1 q.2 ω) (fun ω j => e j ω)) :
    (∫ ω in OpEv Z, Ops.meanSquare p (Ops.linear k (fun i' j => Z i' j ω) (fun j => b j ω + e j ω))
        ≤ 128 * k ^ 2 * (((m : ℝ) + (m : ℝ) ^ 2 / p) * ((∑ j, ∫ ω, (b j ω) ^ 2) / m))
          + 2 * (k ^ 2 * ((m : ℝ) * ((∑ j, ∫ ω, (e j ω) ^ 2) / m)))) ∧
      volume (OpEv Z)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (m + p)) := by
  refine ⟨?_, Comp3.gaussian_rect_opNorm Z hZind hZlaw⟩
  have hEm := measurableSet_opEv Z hZm
  have hW2 : ∀ i j, MemLp (Z i j) 2 := fun i j => memLp_of_stdGauss (hZlaw i j)
  have hrowind : ∀ i j j', j ≠ j' → IndepFun (Z i j) (Z i j') := fun i j j' hne =>
    hZind.indepFun (show ((i, j) : Fin p × Fin m) ≠ (i, j') by simpa using hne)
  have horth : ∀ i j j', j ≠ j' → ∫ ω, Z i j ω * Z i j' ω = 0 := fun i j j' hne =>
    integral_mul_of_stdGauss (hZlaw i j) (hZlaw i j') (hrowind i j j' hne)
  have hsd : ∀ i j, ∫ ω, (Z i j ω) ^ 2 = (1 : ℝ) ^ 2 := fun i j => by
    rw [integral_sq_of_stdGauss (hZlaw i j)]; norm_num
  have hrow : ∀ i, IndepFun (fun ω j => Z i j ω) (fun ω j => e j ω) := fun i =>
    hind.comp (φ := fun y : Fin p × Fin m → ℝ => fun j => y (i, j)) (ψ := id) (by fun_prop) measurable_id
  have hop : ∀ ω ∈ OpEv Z, OpBound p m (64 * (1 : ℝ) ^ 2) (fun i j => Z i j ω) := by
    intro ω hω v
    have := hω v
    simpa [add_comm] using this
  have key := EQ_linRV_split_le (Ω := fun _ : ℝ => Ω) (m := fun _ => p) (nn := fun _ => m) (fun _ => k)
    (fun _ => (1 : ℝ)) (fun _ i j ω => Z i j ω) (fun _ ω j => b j ω) (fun _ ω j => e j ω) (fun _ => OpEv Z) (1 : ℝ)
    hp hm hEm hop hW2 hb he horth hsd hrow
  -- read the expectations of mean squares as sums of second moments
  have eB : ∫ ω, Ops.meanSquare m (fun j => b j ω) = (∑ j, ∫ ω, (b j ω) ^ 2) / m := by
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_finset_sum _ fun j _ => (hb j).integrable_sq]
  have eE : ∫ ω, Ops.meanSquare m (fun j => e j ω) = (∑ j, ∫ ω, (e j ω) ^ 2) / m := by
    simp only [Ops.meanSquare_eq]
    rw [integral_div, integral_finset_sum _ fun j _ => (he j).integrable_sq]
  have hB1 : EQ (fun _ : ℝ => Ω) (fun _ => m) (fun _ ω j => (OpEv Z).indicator (fun ω => b j ω) ω) 1
      ≤ ∫ ω, Ops.meanSquare m (fun j => b j ω) := by
    have iB : Integrable (fun ω => Ops.meanSquare m (fun j => b j ω)) := by
      simp only [Ops.meanSquare_eq]
      exact (integrable_finset_sum _ fun j _ => (hb j).integrable_sq).div_const _
    refine integral_mono_of_nonneg (ae_of_all _ fun ω => Ops.meanSquare_nonneg _ _) iB (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ OpEv Z
    · simp [Set.indicator_of_mem hω]
    · simp only [Set.indicator_of_notMem hω]
      rw [show (fun _ : Fin m => (0 : ℝ)) = fun _ => 0 from rfl, ms_zero]
      exact Ops.meanSquare_nonneg _ _
  have eL : EQ (fun _ : ℝ => Ω) (fun _ => p) (linRV (fun _ => p) (fun _ => m) (fun _ => k) (fun _ ω i j => Z i j ω)
        (fun _ ω j => (OpEv Z).indicator (fun ω => b j ω + e j ω) ω)) 1
      = ∫ ω in OpEv Z, Ops.meanSquare p (Ops.linear k (fun i' j => Z i' j ω) (fun j => b j ω + e j ω)) := by
    rw [← integral_indicator hEm]
    unfold EQ linRV
    refine integral_congr_ae (ae_of_all _ fun ω => ?_)
    by_cases hω : ω ∈ OpEv Z
    · simp [Set.indicator_of_mem hω]
    · simp only [Set.indicator_of_notMem hω]
      have h0 : Ops.linear k (fun i j => Z i j ω) (fun _ : Fin m => (0 : ℝ)) = fun _ => 0 := by
        funext i; simp [Ops.linear_apply]
      simp [h0, ms_zero]
  have eEE : EQ (fun _ : ℝ => Ω) (fun _ => m) (fun _ ω j => e j ω) 1 = (∑ j, ∫ ω, (e j ω) ^ 2) / m := by
    rw [← eE]; rfl
  rw [eL, eEE] at key
  have hc : 0 ≤ k ^ 2 * (1 : ℝ) ^ 2 * (64 * ((m : ℝ) + (m : ℝ) ^ 2 / p)) := by positivity
  have h1 := mul_le_mul_of_nonneg_left (hB1.trans_eq eB) hc
  have h2 : (∑ j, ∫ ω, (b j ω) ^ 2) / m = (∑ j, ∫ ω, (b j ω) ^ 2) / m := rfl
  simp only [one_pow, mul_one] at key h1
  nlinarith [key, h1]

end TensorEngine.Rules.Trained
