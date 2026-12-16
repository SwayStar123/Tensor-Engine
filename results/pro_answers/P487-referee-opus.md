# P487 referee (Opus, 2026-12-16): `results/pro_answers/P487_trained_pivots.md` (pro-answers)

Checked against the prompt, `Core/Netsor.lean` (`compile`, `addBw`, `forwardBias`, `gaussFwd`, `Expr.leaves`),
`Core/NetsorLimit.lean` (`bwdOk`, `cot`), `Core/NetsorTrain.lean` (`exprAt`, `rate2`, `rate3`, `trainCheck`),
`Proofs/Programs/Resampling/Pivots.lean` (`PivotsOKI`), `Proofs/Core/Netsor{Pivots,Backward,TrainBackward}.lean`,
`EndToEnd.lean`. Numerics: `r487/{m2,m2relu,s6,m4}.py` (numpy, explicit-matrix SGD, not the tape formulas).

## Bottom line

The answer is sound. Nothing is REJECTED. The mathematics of M1 (Theorem 1), the M2 counterexample, Lemma 3 and the
§6 closed form all check, and I reproduced each numerically. Three findings matter for the Lean:
- **(F1) b_{a,0} > 0 is proved only under `bwdOk`.** Lemma 2 and Theorem 1 cite "the initialization result" for it, and
  in Lean that result is `Prog.bwd_pivot (h : p.Env μ) : ∀ j, p.bwdOk j → …`. The init `Prog.pivots` never needs
  backward pivots, because at init no transposed use is followed by another use. `end_to_end`'s `Scope` does not
  assume `bwdOk`. So the Lean theorem must either take `bwdOk` for every backward instruction, or prove b_{a,0} > 0
  for summed cotangents, which Lemma 2's own decomposition gives. Under `bwdOk`, a cotangent is never an `.add`, so
  fan-out can happen only in vector-only chains. G-var-rooted chains then have one live reader (J_a = {m} in (13)).
- **(F2) The current statement does not assume M2, but `pivots` cannot be discharged from `μ.η q ≠ 0`.** `end_to_end`
  (EndToEnd.lean:185–189) quantifies over every μ with κ, η ≠ 0 and takes `pivots` as an open premise. The §3 program
  passes `compile`, `trainCheck`, `gaussFwd` and `bwdOk`, has η ≠ 0, and violates `pivots` with probability 1. The
  theorem is therefore vacuous there, not false. Discharging the premise needs an η hypothesis: condition (8) or
  positivity. `trainCheck` cannot refuse it, because η is a `Model` field that the certificate never sees.
- **(F3) No real descent run hits M2.** The counterexample needs gradient **ascent** on two parameters (η_b = −1,
  η_c = −2). In Lean, `rate2 = −η κ`, so η > 0 is descent. The tape is already "the same example twice" (single
  example, full batch), and repeated tokens or identity chains add nothing. The cancellation comes only from
  sign-mixed η on a hyperplane. With every η > 0, (8) holds automatically.

## Verdicts

| Item | Verdict | Notes / fix |
|---|---|---|
| Lemma 1, (3)–(4), SGD-correction span | ACCEPT WITH FIXES | "The fresh coordinate does not occur in other B_j": true only for the limit rows. Other rows read it only through moments (b_j = ‖D_j‖). This is false at finite n. Needs earlier pivots > 0, or a retained basis. b_{a,0} > 0 needs F1. |
| Lemma 2, (5), (6), (7) | ACCEPT WITH FIXES | Checked against `addBw`/`forwardBias`: the cotangent of a leaf is the sum over readers at or after its chain position. (5)'s Σ_{I_a∩I_j} w_i is right. No other first reader is downstream of a (no merges). The ζ_a coefficient is κ_a b_{a,0} F′_a(H_{a,0}) Σ w_i. Fix: F1. |
| Theorem 1 / M1 (one sign ⇒ π > 0) | ACCEPT | The vector-only case follows from (7) on {H_{a,0} > 0}, and allowed F are nonconstant on lines. The G-var case uses fresh ξ_{j,1} by forward induction. Signs of η_W and η_o are irrelevant. Live ⇔ has a transposed instruction (`backward` emits one iff the output has a backward row). |
| M2 counterexample (§3, (9)–(11)) | ACCEPT | In class: input layer + bias, bias on a G-var, identity F (`Expr.pre`), readout of a G-var (`vjpFree`). V^T reads κ_o·seed and W^T reads `.g` of V^T, so `bwdOk` holds. CE d = 2. Reproduced: p̂_W² = 0 (±2e-16); p̂_V² equals (11) to all digits at n = 2, 3, 10, 100, 1000, 4000 × 3 seeds, all > 0, n·p̂_V² = O(1). Probability 1 at every n ≥ 2 holds (χ²_n is continuous; U_2−U_1 ∉ V^T-preimage of span H_0 a.s.). Control η_c = +1: p̂² ≈ 4.9. The relu variant (η_c = −q_W = −1) also gives p̂_V² > 0. |
| Theorem 2 (classification) | ACCEPT WITH FIXES | Prefix-sum algebra checked. In Lean's convention, (12)'s q_p is E[input_{p,0}²] (the moment `mS` reads inputs; `rate3` gives η_p κ_p²). Under `bwdOk`, J_a = {m} for G-var roots. The readout-branch nonconstancy is a sketch. |
| Theorem 3, (16), necessity (17)–(22) | ACCEPT WITH FIXES | (17) is exact (X_{p,1} = X_{p,0} ⇒ W_p X_{p,1} = W_p X_{p,0}; every prefix shifts by δ_n). The conditioning in (20) is right. The three-coordinate step and the joint-density step need writing out; Pr → 1 suffices to break P2. (16) is not decidable (q_p is transcendental for tanh/silu), so it cannot be a `trainCheck` test. (8) is. |
| §4.3 table, §4.4 exceptional set | ACCEPT | C_a is homogeneous linear in η, and each locus is proper (its k = m row has coefficients κ² > 0). |
| Lemma 3 (seed independence) | ACCEPT | Proof checked. The smallest-index argument with (24) and (25) is valid. Needs η_o κ_o ≠ 0 and χ_s ≠ 0 (`provedLoss`). |
| Theorem 4 (fixed T under (8)) | ACCEPT WITH FIXES | Needs `bwdOk` (F1), and TrainNoKink and growth at every step. "R_t has a fresh coordinate" needs a live matrix upstream of the readout. When none exists, there is nothing to prove. |
| (29) mixed-sign T ≥ 4 obstruction | ACCEPT | Reproduced: b_{W,1}² ≈ 6e-3 and b_{W,2}² ≈ 1e-6 → 0 with n, nonzero at finite n. It bites only at T ≥ 4, where a use follows the step-2 transpose. |
| §6 closed form, (31) | ACCEPT | Matches Monte Carlo (4e6 samples) to 1e-3. A finite-width run at n = 4000 reproduces the prompt's targets digit for digit. |

## Fixes for the write-up

1. Lemma 2 / Theorem 1: cite `Prog.bwd_pivot` and assume `bwdOk` for every backward instruction. Alternatively, add
   the one-line extension: a summed cotangent Σ_j F′_j B_{j,0} + L S_0 has nonzero L² norm, by independent
   innovations.
2. Lemma 1: say that "does not occur" is about the limit representation.
3. Theorem 2: q_p := E[(input of p at step 0)²], matching `mS`/`rate3`. Note J_a = {m} for G-var roots under `bwdOk`.
4. Theorem 3: expand the necessity step. Mark (16) as a population characterisation, not a decision procedure.
5. §3: state that η_b, η_c < 0 means ascent on those parameters (F3).

## Condition (8) in plain terms

For every square matrix that has a transposed use and whose pre-activation reads no earlier G-var (an input-layer
column plus Gaussian bias columns, through at most one activation), the sum over those columns of
(learning rate) × (base constant)² must be nonzero. Equivalently, the step-1 change of that pre-activation keeps a
nonzero multiple of the matrix's own init backward innovation.

- **What it is a premise on.** The learning rates, through their signs and a linear relation with the κ², on leaves
  read off the graph. It is not a premise on the loss: the loss enters only through χ ≠ 0, which `provedLoss`
  already gives. It is not a graph property: every graph satisfies it for some η.
- **How strong it is.** It is implied by η_q > 0 for all q (descent), or by all η_q < 0. It excludes a finite union of
  hyperplanes in η-space and is decidable. It is sufficient, not necessary: the exact test is (13) for positivity, or
  (16) for `pivots`.
- **Versus random backward independence.** (8) is far weaker. RBI (`assumptions.RANDOM_BACKWARD_INDEPENDENCE`, and its
  trained variant) is a stochastic claim at finite width about every product W0ᵀg: its Ż part neither cancels nor
  outgrows the CLT part. It is unproved, it needs width ≥ 64 ln 9 (1+ρ)·cap/ε² even where it is proved, and
  constructed losses refute its trained form. (8) is a deterministic inequation on hyperparameters, true for every
  descent run, and needs nothing about W–gradient correlation, since the NETSOR⊤ limit carries Ż exactly. The two are
  logically independent: (8) is about rank (non-degeneracy) of the limit Gram, RBI about the scale of products.
  (8) does not discharge RBI anywhere.

## Recommended Lean statement (Theorem 1 with (8))

```lean
/-- (8): each forward instruction with a transposed use whose input reads only initial columns has a nonzero
    η κ²-weighted column sum (the column's constant indexes both κ and η: `forwardInput`/`forwardBias`, `vecGrad`). -/
def Prog.RateNondeg (p : Prog) (μ : Model) : Prop :=
  ∀ k i l, k < p.forward → p.instrs[k]? = some i → (p.useOf i.mat true).isSome →
    (match i.input with | .act _ e => e | e => e).leaves p.params.length p.vecs.length k = some l →
    (∀ e ∈ l, e.key.1 = true) →
    (l.map fun e => match e with | .mul (.c q) _ => μ.η q * μ.κ q ^ 2 | _ => 0).sum ≠ 0

theorem Prog.rateNondeg_of_pos (h : ∀ q, 0 < μ.η q) (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) :
    p.RateNondeg μ

/-- **The trained tape's pivots at T = 2** under (8): every step-1 forward pivot of a matrix used again is positive. -/
theorem Prog.train_pivots (hc : compile c = .ok p) (hk : trainCheck c p = .ok ()) (hE : p.Env μ)
    (hB : ∀ j, p.forward ≤ j → j < p.instrs.length → p.bwdOk j = true) (h8 : p.RateNondeg μ)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ((p.train μ.dOut 2).denote μ).pivots I ((p.train μ.dOut 2).denote μ).K
```

- **Proof route.** Step-0 uses: `Prog.pivots`, plus `Prog.bwd_pivot` moved across `Prog.train_prefix` /
  `Spec.Prefix.pivotStar`. Moment stages: `empPivot_mom`. Step-1 forward use: forward induction, with the fresh
  coordinate via `Lead` / `trained_vec` (vector-only) or `g1_lead` (G-var).
- **Changes to `end_to_end`.** Replace the open `pivots` premise with `p.RateNondeg μ` and `bwdOk`, adding `bwdOk` to
  `Scope` or proving fix 1's extension. Do not add an η test to `trainCheck`: η is not in the certificate.
- **Alternative to `bwdOk`.** Drop `hB` once b_{a,0} > 0 is proved for summed cotangents.
- **Deferred.** The (16) characterisation and Theorem 4 (T > 2), which needs Lemma 3 and `bwdOk` at every step.
