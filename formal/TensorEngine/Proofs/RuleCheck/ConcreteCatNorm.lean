/- A concrete use of the lower propagation through a concatenation (LowerConcat.lean): `CatNorm.ops`
   (`Rules/ExamplesMore.lean`: two linear embeddings concatenated, an RMS norm without a gain, a readout; the Adam
   parameterization solve derives, checked by the differential test). The norm's delta divides by its input's scale,
   the concatenation's, which is attained through its first part (claims.CONCAT_FORWARD's exact size-weighted mean
   from below, the part's dominance computed on the evaluator's inputs). -/
import TensorEngine.Proofs.RuleCheck.ConcreteNgpt
import TensorEngine.Proofs.RuleCheck.LowerConcat

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

namespace TensorEngine.Rules

open Exp Claims

variable {A : Finset String} {r : String → ℝ}

/-- A concatenation of two parts (sizes na = N^sa, nb = N^sb; `tot` the rule's total, the larger part's size):
    claims.CONCAT_FORWARD in the two forms the rules read. The real identity is (na + nb) ms(cat) = na ms(a) + nb ms(b)
    (the size-weighted mean); with N^tot ≤ na + nb ≤ 2 N^tot (the larger part dominates the total) it gives
    ms(cat) N^tot ≤ Kf (na ms(a) + nb ms(b)) (`hF`, Kf = 1) and c na ms(a) ≤ ms(cat) N^tot (`hlow`, c = 1/2 when
    na ≤ N^tot); the change per channel is bounded the same way (`hD`). -/
def ConcatPairClaims (A : Finset String) (r : String → ℝ) (qa qb qz : ChangeQ) (sa sb tot : Exp) : Prop :=
  ∃ (na nb : ℝ → ℝ) (Kf c K : ℝ), (∀ N : ℝ, 1 ≤ N → na N = N ^ val A r sa) ∧
    (∀ N : ℝ, 1 ≤ N → nb N = N ^ val A r sb) ∧
    (Nonneg qa.1 ∧ Nonneg qb.1 ∧ ∀ c, Nonneg (chq qa c) ∧ Nonneg (chq qb c)) ∧
    (Nonneg qz.2.1 ∧ Nonneg qz.2.2.1 ∧ Nonneg qz.2.2.2.1 ∧ Nonneg qz.2.2.2.2) ∧
    (∀ N : ℝ, 1 ≤ N → qz.1 N * N ^ val A r tot ≤ Kf * (na N * qa.1 N + nb N * qb.1 N)) ∧
    (0 < c ∧ ∀ N : ℝ, 1 ≤ N → c * (na N * qa.1 N) ≤ qz.1 N * N ^ val A r tot) ∧
    ∀ c (N : ℝ), 1 ≤ N → chq qz c N * N ^ val A r tot ≤ K * (na N * chq qa c N + nb N * chq qb c N)

theorem nodeHyp_concatPair {op : OpInfo} {i j : Nat} {p : Option ParamScales} {ctx : Ctx} {sa sb tot : Exp}
    {q : Nat → ChangeQ} {qz : ChangeQ} (hk : op.kind = "concat") (htot : dominantInputSize op = pure tot)
    (hsz : op.inputSizes = [sa, sb]) (hc : ConcatPairClaims A r (q i) (q j) qz sa sb tot) (hng : pretrainedShape p = false := by rfl) :
    NodeHyp A r ⟨op, [i, j], p, ctx, none⟩ [q i, q j] qz := by
  obtain ⟨na, nb, Kf, -, K, hna, hnb, ⟨n1, n2, nch⟩, ⟨nzS, nzL, nzP⟩, hF, -, hD⟩ := hc
  have hns : List.Forall₂ (fun n sz => ∀ N : ℝ, 1 ≤ N → n N = N ^ val A r sz) [na, nb] op.inputSizes := by
    rw [hsz]; exact List.Forall₂.cons hna (List.Forall₂.cons hnb List.Forall₂.nil)
  refine ⟨FwdHyp.prim (FwdHypPrim.concat hk htot [na, nb] hns (fun q' hq' => ?_) Kf (fun N hN => ?_)) hng, ?_, nzS, nzL, nzP⟩
  · simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hq'
    rcases hq' with rfl | rfl
    · exact n1
    · exact n2
  · simp only [List.map_cons, List.map_nil, List.zip_cons_cons, List.zip_nil_right, List.sum_cons,
      List.sum_nil, add_zero]
    exact hF N hN
  · refine DeltaHyp.concat hk htot [na, nb] hns (fun q' hq' c => ?_) K (fun c N hN => ?_)
    · simp only [List.mem_cons, List.not_mem_nil, or_false] at hq'
      rcases hq' with rfl | rfl
      · exact (nch c).1
      · exact (nch c).2
    · simp only [List.map_cons, List.map_nil, List.zip_cons_cons, List.zip_nil_right, List.sum_cons,
        List.sum_nil, add_zero]
      have := hD c N hN
      nlinarith [this]

/-- What the evaluator computes for `CatNorm.ops` (tensors x, W_1, W_2, cat, ln, W_out). -/
def CatNorm.vals : List ChangeVal :=
  [(one, none, none, none, none), (one, some one, none, none, none), (one, some one, none, none, none),
   (one, some one, none, none, none), (one, some one, none, none, none), (Ex.width (-1/2), some one, some one, none, none)]

theorem CatNorm.evaluate_eq :
    evaluateStreams true CatNorm.ops (inputVals 1) MAX_STREAM_ITERATIONS [] 0 = some (CatNorm.vals, [], true, 1) := by
  decide +kernel

/-- The norm's input (cat 3) closed under the lower claims' slots (cat reads its part W_1 at slot 0, W_1 reads x). -/
def CatNorm.lowerSet (i : Nat) : Bool := i == 0 || i == 1 || i == 3

/-- **The engine's derived scales are upper bounds for a normalised concatenation** (`CatNorm.ops`, solve's network
    by the differential test): every tensor's second moment at init and mean-square change per step in each channel
    is at most a constant times width^(2 e) for the derived exponent e (`CatNorm.vals`). Given the claims at each op,
    the input's scale, and from below only the first embedding's init identity (`hW_1_low`) and the concatenation's
    lower form of claims.CONCAT_FORWARD (in `hcat`); the concatenation's lower bound, which the norm's delta needs, is
    carried through it (`evaluate_sound_lowerC`, slot 0). -/
theorem cat_norm_adam_bounds (hr : ∀ a, 0 ≤ r a) (q : Nat → ChangeQ)
    (hx : ChangeR A r (q 0) (one, none, none, none, none)) (hxl : Lower A r (q 0).1 one)
    (hW_1 : LinearInitClaims A r (q 0) (q 1) one one one one one one [one])
    (hW_1_low : LinearInitLower A r (q 0) (q 1) one one one)
    (hW_2 : LinearInitClaims A r (q 0) (q 2) one one one one one one [one])
    (hcat : ConcatPairClaims A r (q 1) (q 2) (q 3) (Ex.width 1) (Ex.width 1) (Ex.width 1))
    (hln : NormNoGainClaims (q 3) (q 4))
    (hW_out : LinearInitClaims A r (q 4) (q 5) (Ex.width (-1)) (Ex.width (-1)) (Ex.width (-1)) one
      (Ex.width 1) (Ex.width 1) [Ex.width 1]) :
    ∀ i (hi : i < CatNorm.vals.length), ChangeR A r (q i) CatNorm.vals[i] := by
  have hlen : CatNorm.ops.length = 5 := rfl
  refine (evaluate_sound_lowerC hr CatNorm.lowerSet (fun _ => 0) q CatNorm.ops 1 CatNorm.vals [] 1
    CatNorm.evaluate_eq (fun i hi => by
      have hi0 : i = 0 := by omega
      subst hi0
      exact ⟨hx, fun _ => hxl⟩)
    (fun j hj hP => ?_) (fun j hj vs hP hvs => ?_) (fun j hj hL => ?_)).1
  · -- the lower claims: W_1 (output 1) and the concatenation (output 3, through its part at slot 0)
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      obtain ⟨s2, kk, n, hs2, hkk, hn, hid⟩ := hW_1_low
      exact ⟨LowHypC.base (LowHyp.linearInit (op := (CatNorm.ops[0]'(by decide)).op)
        (ctx := (CatNorm.ops[0]'(by decide)).ctx) rfl rfl rfl hs2 hkk hn hid), fun i hi => by
          rw [show (CatNorm.ops[0]'(by decide)).inputs = [0] from rfl] at hi; cases hi; rfl⟩
    | 2, _ =>
      obtain ⟨na, nb, Kf, c, K, hna, hnb, -, -, -, ⟨hc, hlow⟩, -⟩ := hcat
      refine ⟨LowHypC.concat (op := (CatNorm.ops[2]'(by decide)).op) (ctx := (CatNorm.ops[2]'(by decide)).ctx)
        (p := none) (qIn := [(q 1).1, (q 2).1]) (tot := Ex.width 1) (size := Ex.width 1) 0 rfl
        (eq_pure_of_run (by unfold dominantInputSize maxOf; pl_tac) (by decide +kernel)) rfl rfl hna c hc hlow,
        fun i hi => by
          rw [show (CatNorm.ops[2]'(by decide)).inputs = [1, 2] from rfl] at hi; cases hi; rfl⟩
    | 1, _ => simp [CatNorm.lowerSet] at hP
    | 3, _ => simp [CatNorm.lowerSet] at hP
    | 4, _ => simp [CatNorm.lowerSet] at hP
    | n + 5, h => exact absurd h (by omega)
  · -- the checks, on the computed inputs (the concatenation's first part dominates)
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      have e : (CatNorm.ops[0]'(by decide)).inputs.mapM (CatNorm.vals[·]?) = some [CatNorm.vals[0]'(by decide)] := by
        decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOKC (CatNorm.ops[0]'(by decide)).op (CatNorm.ops[0]'(by decide)).p
        ([CatNorm.vals[0]'(by decide)].map (·.1)) 0 = true)
    | 2, _ =>
      have e : (CatNorm.ops[2]'(by decide)).inputs.mapM (CatNorm.vals[·]?) =
          some [CatNorm.vals[1]'(by decide), CatNorm.vals[2]'(by decide)] := by decide +kernel
      rw [e] at hvs; cases hvs
      exact (by decide +kernel : lowerOKC (CatNorm.ops[2]'(by decide)).op (CatNorm.ops[2]'(by decide)).p
        ([CatNorm.vals[1]'(by decide), CatNorm.vals[2]'(by decide)].map (·.1)) 0 = true)
    | 1, _ => simp [CatNorm.lowerSet] at hP
    | 3, _ => simp [CatNorm.lowerSet] at hP
    | 4, _ => simp [CatNorm.lowerSet] at hP
    | n + 5, h => exact absurd h (by omega)
  · -- the upper claims, op by op
    rw [hlen] at hj
    match j, hj with
    | 0, _ =>
      exact nodeHyp_linearInit (op := (CatNorm.ops[0]'(by decide)).op) (ctx := (CatNorm.ops[0]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_1 rfl
    | 1, _ =>
      exact nodeHyp_linearInit (op := (CatNorm.ops[1]'(by decide)).op) (ctx := (CatNorm.ops[1]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_2 rfl
    | 2, _ =>
      exact nodeHyp_concatPair (op := (CatNorm.ops[2]'(by decide)).op) (ctx := (CatNorm.ops[2]'(by decide)).ctx)
        (p := none) rfl (eq_pure_of_run (by unfold dominantInputSize maxOf; pl_tac) (by decide +kernel)) rfl hcat
    | 3, _ =>
      exact nodeHyp_normNoGain (op := (CatNorm.ops[3]'(by decide)).op) (ctx := (CatNorm.ops[3]'(by decide)).ctx)
        rfl rfl (by decide) (eq_pure_of_run (pureLike_normOutput _ _) (by decide +kernel)) rfl (hL 3 (by decide) rfl) hln
    | 4, _ =>
      exact nodeHyp_linearInit (op := (CatNorm.ops[4]'(by decide)).op) (ctx := (CatNorm.ops[4]'(by decide)).ctx)
        rfl rfl rfl rfl rfl
        (by
          rewrite [linearUpdateGains_of_unrouted]
          · exact eq_pure_of_run (pureLike_updateGains _ _ _ _ _) (by decide +kernel)
          · rfl)
        (propagationGain_all (by decide +kernel) (by decide +kernel)
          (eq_pure_of_run (pureLike_propagationGain _ _ _) (by decide +kernel))) hW_out rfl
    | n + 5, h => exact absurd h (by omega)

end TensorEngine.Rules
