# P170-streams: Stage-2 referee verdicts

Inputs read: the question (`results/pro_prompts/P170_blind_streams.md`), the canonical cells
(`results/blind/P170_streams_cells.md`) and `C:/blind/p170-models/prim_streams.py` (checked identical to the question's
source, code lines). Probes: `C:/blind/p170-referee-streams/`, torch CPU, 4 threads, float64, one process at a time.
Every slope is a least-squares fit of log RMS against log n (or log L), given as mean ± std over seeds. Data in the
training probes is a fixed random 4-successor Markov chain over the 256 tokens, batch 8 × 16. "R3 rules" in a probe are
the canonical rules R2 and R3 share in `ProbeDepthRead`: a_i × k, b / L, out σ (L+1)/(2n), Adam η of a_i × k, of b / L,
of out × (L+1)/2. "R1 rules" are R1's: default inits, out σ 1/n, no depth or prefix factors.

## Item 1. `ProbeHyper` depth scope (no DIFF cell)

All three are right that the fixed Sinkhorn ε makes the transport leak. The leak is exact and simple: every step after
`softmax + ε` is a diagonal rescaling, so at convergence the output is γ·(doubly stochastic) with every row and column sum
equal to γ(ε), where γ + εγ + ε² = 1, i.e. γ ≈ 1 − 10^-6, independent of the logits. Measured: 1 − colsum = 1.0000e-6 with
spread 6e-16 (logit scale 0.05) to 5e-9 (scale 3). The common mode of the copies is multiplied by about (1 − ε) per block,
so the source network carries a non-monomial factor e^{−εL}: negligible for L ≪ 10^6, degenerate as L → ∞ at fixed ε.
For L ≪ 1/ε the source forward is already a residual stream for the copies' mean (res ≈ uniform keeps the mean and wipes
the copy differences; each block adds post·branch), so it needs no relaxation. R1 keeps the source forward and states
the leak; its remedy (ε ∝ 1/L) goes beyond the question. R2 and R3 change the forward ((1 − 1/L)I + res/L), which the
question does not allow, and R2 also changes the collapse. None of the three answers the posed network for L ≳ 1/ε. The
honest answer is "source forward, the factor e^{−εL} stated". R1's scope is the closest to the question.

## DIFF 2. `ProbeHyper` Table 1 `blocks.*.mixing.weight` ε (n exponent at L = 1)

**Verdict: none. At L = 1 the parameter is dead (its gradient vanishes at every step), so its ε is irrelevant. R3 is
closer than R1, but for the wrong reason. Confidence: high.**

Derivation. The copies entering block 0 are always identical (`expand` of the embedding), at init and at every training
step. So ∂ℓ/∂res_jk = ⟨X_j, d_k⟩ = c_k does not depend on j, and ⟨∂ℓ/∂res, d res⟩ = Σ_k c_k d(colsum_k res). At Sinkhorn
convergence every column sum equals γ(ε) whatever the logits (Item 1), so the pullback is zero. That holds for every ε,
the positive ε included. Only the 20-iteration truncation remainder survives, and each further iteration shrinks it by
about a factor n. R3's mechanism ("a column-contrast direction has a nonzero column-sum derivative through the positive
ε", giving n^-1) is wrong: with ε > 0 the converged column sums are still constant. R1's n^-1/2 is the gate scale, which
assumes the mixing reaches the loss like a gate does. It does not.

Experiments.
- `e1_hyper_init.py` (ProbeHyper L = 1, init, gates and readout σ 1/n, n = 64…1024, seeds 0–4). The block-0
  `mixing.weight` gradient RMS is 1e-27 to 1e-28. That is float64 noise: its slope is −1.29 ± 0.94. The same probe
  gives `write.weight` 1.6e-4 to 7e-4.
- `e1c_iters.py`, n = 64 / 256, at Sinkhorn iterations 1, 2, 3, 5, 20 and ε = 0, 1e-6, 1e-3. The gradient is ∝ ε times
  the truncation remainder. At ε = 0 it is pure roundoff (≤ 2e-19). At 1 iteration and ε = 1e-6 it is 8e-11 (n = 256);
  each further iteration divides it by about n. At 20 iterations it is 1e-27 (ε = 1e-6) and 1e-24 (ε = 1e-3).
- `e2_hyper_mixing.py` (L = 4, T = 20). Block 0 stays dead after training too (1e-11 at step 20). The rise from 1e-28
  comes from AdamW with a tiny ε turning roundoff into order-one logit moves: a hazard of ε sized at this gradient.

Context only (blocks i ≥ 1 at L > 1, not compared, source forward). The copies differ there only by the O(n^-1/2)
contrast in the write gates, and the Sinkhorn adjoint keeps only the doubly centred part ⟨X_j − X̄, d_k − d̄⟩. That gives
n^-3/2 at init and n^-1 once the readout aligns. Measured with `e2_hyper_mixing.py` / `e2b_hyper_mixing.py` (L = 4, n =
64…512): at init the slopes are −1.40 ± 0.15, −1.70 ± 0.06 and −1.44 ± 0.06 (3 seeds); after 10 AdamW steps (base lr
0.002, 5 seeds) they are −1.07 ± 0.24, −1.20 ± 0.19 and −1.25 ± 0.17. R3's n^-1 matches the trained scale of the later
blocks; R1's n^-1/2 matches no regime.

## DIFF 3. `ProbeHyper` Table T init gradient of [t2] `res` and [t3] `post` (n exponent)

**Verdict: R3 (R2's informational n exponent agrees): n^-1/2 for both. Confidence: high.**

∂ℓ/∂res_jk = ⟨X_j, d_k⟩ and ∂ℓ/∂post_k = ⟨branch, d_k⟩, with d_k ≈ w_k·outᵀ(p − y) of entry size n^-1. At init `out`
is independent of the embedding and of the branch weights, so each is a width-n sum of incoherent terms of size 1 ×
n^-1: n^-1/2. R1's n^0 (1, and L^-1 for post) is the aligned, trained scale applied at init. Measured with
`e1_hyper_init.py` (L = 1, n = 64…1024, 5 seeds): res −0.511 ± 0.023, post −0.506 ± 0.029. The read, write and collapse
weight gradients come out at −0.53 ± 0.05, −0.54 ± 0.05 and −0.52 ± 0.05, which supports the agreed gate ε of n^-1/2.

## DIFF 4. `ProbeDepthRead` depth and prefix factors (20 cells: a_i, i ≥ 1, σ/η/λ in Tables 1 and 2; a_0 SGD η/λ; b and out σ/η/λ in Tables 1 and 2)

**Verdict: R2 = R3 on every cell. Confidence: high.**

Derivation. With zero queries every read is a uniform mean, h_i = S_i/k with S_i = Σ (entries). Under default inits the
branch outputs are pairwise incoherent, and Q_{k+1} = Q_k(1 + c/k²) with c = 1/18 for the ±1/√n uniform init. So Q stays
bounded, the reads are Θ(1/k), the late writes are Θ(1/k), and the final read is Θ(1/(L+1)). R2 and R3 derive exactly
this. R1's L^-1/2 assumes order-one entries, which is wrong. Under R1's rules the logits move by Θ(1/K) per step, since
the output reads S/K, `out` has no K factor and each block's contribution is diluted by 1/K. That update vanishes in L,
so it is not maximal. With b / L (CompleteP α = 1, the depth choice all three make in `ProbeResidual`), a_i × k and
out × K, the network is exactly a residual stream S_{i+1} = S_i + b_i relu(ã_i S_i) read by õ S_K, with Θ(1/L) per block.
Each rate then follows:
- Adam: a_i η k n^-1 (a change of k n^-1 · n · k^-1 = 1), b η L^-1 n^-1, out η K n^-1.
- SGD: a_0 η L, a_i η k² L, b η L^-1, out η K² n^-1.
- λ ∝ 1/η.
- Inits: a_i σ k n^-1/2, b σ L^-1 n^-1/2, out σ K n^-1.

Experiments (`e3_depthread.py`).
- init, R1 rules: h_mid ∝ L^-0.770 (= k^-1 along k = L/2 + 1), y ∝ L^-0.865 (= (L+1)^-1), h_1 flat. So the reads are
  1/k and 1/K, never L^-1/2.
- init, R3 rules: the same read shapes; S has order-one RMS.
- Logit-change RMS per AdamW step, n = 128, L = 1…32, 4 seeds, base lr 5e-4 with learned queries:
  - R1 rules: slope −0.80 ± 0.01 (step 1), −0.75 ± 0.02 (step 3), −0.61 ± 0.03 (step 6). The update vanishes like 1/K.
  - R3 rules: −0.03 ± 0.01, −0.04 ± 0.01, −0.05 ± 0.01. Flat.
- At base lr 3e-3 with frozen queries, R3 rules stay flat (−0.02 / −0.02 / +0.05 ± 0.05). R1 rules decay and then turn
  unstable (+0.62 ± 0.35 at step 6).

Caveat on the winners. The ×k compensation assumes the read weights stay Θ(1/k), i.e. bounded score spreads C with
e^C ≪ k. At base lr 3e-3 with learned queries, R3's logit change grew like L^{+0.42 ± 0.10} by step 6. The probe cannot
tell apart a pre-asymptotic effect of attention concentrating at L ≤ 32 from a real defect of the ×k rule. The rule is
correct in the fixed-steps L → ∞ limit as stated.

## DIFF 5. `ProbeDepthRead` Table 1 ε (7 cells)

**Verdict: R2 = R3 on all seven (R3 alone where R2 is `{x}` / `{L}`). Confidence: high.**

Under the winning rules the init gradient entries are:
- tok: n^-1.
- a_0: L^-1 n^-1.
- a_i: k^-1 L^-1 n^-1, because the input is h_i ~ 1/k and the backward is ~ L^-1 n^-1.
- b: n^-1.
- blocks.i.query: L^-1 n^-1/2. The logit gradient is (1/k)⟨e − v̄, ∂ℓ/∂h_i⟩ with ∂ℓ/∂h_i ~ k L^-1 n^-1, against an
  independent backward.
- query: n^-1/2.
- out: K^-1.

Measured (init, R3 rules, 4 seeds). n-sweep at L = 8, n = 64…512:

| tok | a0 | a1 | a_mid | b0 | b_mid | q1 | q_mid | query | out |
|---|---|---|---|---|---|---|---|---|---|
| −1.00 ± 0.01 | −1.00 ± 0.01 | −1.00 ± 0.01 | −0.99 ± 0.01 | −1.00 ± 0.01 | −1.00 ± 0.01 | −0.48 ± 0.05 | −0.46 ± 0.11 | −0.45 ± 0.06 | 0.00 ± 0.01 |

L-sweep at n = 256, L = 2…32, mid = L/2:

| tok | a0 | a1 | a_mid | b | q1 | q_mid | query | out |
|---|---|---|---|---|---|---|---|---|
| −0.01 | −1.01 | −1.01 | −1.78 | 0.00 | −1.07 ± 0.08 | −0.92 ± 0.06 | +0.04 ± 0.05 | −0.87 |

a_mid's −1.78 is k^-1 L^-1 with k = L/2 + 1; out's −0.87 is (L+1)^-1.

R1's values fail even under R1's own rules, apart from tok. Measured with R1 rules (L-sweep): a_0 ∝ L^-0.87,
b_mid ∝ L^-1.63, query ∝ L^-0.83 and out ∝ L^-0.87, against R1's L^-3/2, L^-3/2, L^-1/2 and L^-1/2. Under the correct
rules R1's ε are wrong in L on every row.

## DIFF 6. `ProbeDepthRead` `blocks.0.query` η, ε, λ (Table 1) and η, λ (Table 2) (5 cells)

**Verdict: R2 = R3 (irrelevant). Confidence: high.**

Block 0's softmax has one entry, so α ≡ 1 and ∂ℓ/∂q_0 ≡ 0 at every step. With zero init and decoupled decay, q_0 stays
exactly 0. Measured: the gradient is exactly 0.00 for every n and L (`e3_depthread.py`). R1's numbers describe a
gradient that does not exist.

## DIFF 7. `ProbeDepthRead` Table 2 `blocks.i.query` (i ≥ 1) η, λ (2 cells, DIFF-2)

**Verdict: R3 (R2's informational values agree): η L n^-1, λ L^-1 n. Confidence: medium-high. It rests on the
training-alignment assumption, which the probe supports.**

An SGD step moves a score by η⟨∇q, key⟩ ≈ η·n·|∂ℓ/∂logit|. Once the readout aligns, ∂ℓ/∂logit is Θ(L^-1) inside a
block, because the read feeds a branch written with 1/L. So η must be L n^-1 for an order-one score change. R1's n^-1
gives Θ(L^-1), which vanishes in depth.

Measured with `e4_query_train.py` (R3 rules, queries frozen so the reads stay uniform, 4 seeds, after 10 AdamW steps):
- the internal-query gradient scales as n^{+0.04 ± 0.24} and n^{−0.01 ± 0.18}, against n^-0.48 at init;
- and as L^{−0.81 ± 0.18} and L^{−0.73 ± 0.20}, i.e. about L^-1 within the noise over L = 2…32.

The first SGD step is still n^-1/2 short (the init gradient), as both qualifications say.

## DIFF 8. `ProbeDepthRead` Table T (11 cells)

**Verdict: R2 = R3 on every cell that both give. [t2] block i ≥ 1 (c): R3 (R2 `{x}` agrees). [t3] concat block i ≥ 1
(a): R2 (R3 gives none). Confidence: high.**

Values under the winning rules (Item 4):
- [t2] block 0 (a): h_0 = e, so 1. R1's L^-1/2 is wrong even under its own rules; measured 0.999 at every L.
- [t2] block 0 (b): L^-1 n^-1. Measured n −1.00, L −1.00.
- [t2] block i (a): k^-1. Measured L^-0.778 along k = L/2 + 1.
- [t2] block i (b): k L^-1 n^-1. Measured n −0.99 and L −0.226; the predicted log-slope of k/L is −0.22.
- [t2] block i (c): k^-1. S moves Θ(1), so h = S/k moves Θ(1/k).
- [t3] entry (a): L^-1. Measured −1.00.
- [t3] entry (c): L^-1.
- [t4] (a): K^-1. Measured −0.873.
- [t4] (b): K n^-1. Measured n −1.00, L +0.866.
- [t4] (c): K^-1.
- [t3] concat block i (a): the RMS over all k + 1 stacked entries, √((1 + c' k L^-2)/(k + 1)). That is R2's value (up to
  the O(1) constant c') and is not a monomial. R1's "1" fails along i ∝ L: even under R1's rules it decays as k^-1/2.

R1's (b) and (c) values (n^-1 and 1) correspond to no consistent parameterisation. Under R1's own rules ∂ℓ/∂h_0 ∝ L^-0.87
was measured, and the reads move by Θ(1/k).

## Shared errors in AGREE cells

1. **`ProbeHyper` block-0 mixing is a dead parameter (AGREE-n rows `blocks.*.mixing.weight` σ / η / λ, Tables 1–2, and
   Table T [t2] (c) "1").** At L = 1 (the only block the n exponents are judged at) its gradient vanishes at every step
   (DIFF 2). Its η, λ and σ are irrelevant, and res does not move: it stays at the uniform matrix. Any move it does make
   is roundoff that Adam amplifies, and it has no effect on the function, because the copies are identical. The wildcard
   row should exclude block 0. For blocks ≥ 1 at L > 1 the SGD rate L n^-1 moves the mixing logits by only O(n^-1),
   because their gradient is n^-1, not the gates' n^0. A rate of order n^0 would move them by Θ(1), but only along an
   O(n^-1/2) symmetry breaking that vanishes in the limit, so the right SGD rate is genuinely open. R3's qualification
   says so. Severity: medium (over-statement, not a wrong exponent at L > 1).
2. **ε sized at the init gradient for gates and queries.** This covers the `ProbeHyper` read, write and collapse ε of
   n^-1/2 and the `ProbeDepthRead` query n-exponent of n^-1/2. The gradient of these vector-to-scalar parameters grows by
   √n once the readout aligns. Measured: the `ProbeHyper` write gradient goes from slope −0.50 at init to +0.00 ± 0.12
   after 10 steps (`e2b_hyper_mixing.py`, L = 4, 5 seeds). The `ProbeDepthRead` final query goes from −0.45 to
   +0.11 ± 0.02 (`e4_query_train.py`). An ε tracking the init gradient falls n^-1/2 below the trained √v̂, so its effect
   at the reference size does not transfer, and no single monomial keeps ε/√v̂ fixed over training. All three flag it in
   qualifications or assumptions, so this is an acknowledged simplification, not a hidden error. Severity: low.
3. No shared error found in `ProbeResidual` (α = 1 is one valid member of α ∈ [½, 1], used consistently) or in the other
   `ProbeHyper` / `ProbeDepthRead` AGREE cells I checked:
   - every Table 1 / Table 2 tok, mlp and out row;
   - Adam η n^-1 for the queries;
   - Table T [t1], [t4] and [t5] (Hyper), and [t1], [t3] entry (b) and concat block 0 (DepthRead).

## Per-cell verdicts (raw DIFF cells)

| network | table | parameter / tag | quantity | winner |
|---|---|---|---|---|
| Hyper | 1 | `blocks.*.mixing.weight` | ε | none (dead at L = 1; R3 closer) |
| Hyper | T | [t2] | init grad | R3 (n^-1/2) |
| Hyper | T | [t3] | init grad | R3 (n^-1/2) |
| DepthRead | 1 | `tok.weight` | ε | R2 = R3 |
| DepthRead | 1, 2 | `blocks.0.query` | η, ε, λ / η, λ | R2 = R3 (irrelevant) |
| DepthRead | 1 | `blocks.i.query` | ε | R3 |
| DepthRead | 2 | `blocks.i.query` | η, λ | R3 |
| DepthRead | 1 | `blocks.0.mlp.a` | ε | R2 = R3 |
| DepthRead | 2 | `blocks.0.mlp.a` | η, λ | R2 = R3 |
| DepthRead | 1, 2 | `blocks.i.mlp.a` | σ | R2 = R3 |
| DepthRead | 1, 2 | `blocks.i.mlp.a` | η, λ | R3 |
| DepthRead | 1 | `blocks.i.mlp.a` | ε | R2 = R3 |
| DepthRead | 1, 2 | `blocks.*.mlp.b` | σ, η, λ | R2 = R3 |
| DepthRead | 1 | `blocks.*.mlp.b` | ε | R2 = R3 |
| DepthRead | 1 | `query` | ε | R2 = R3 |
| DepthRead | 1, 2 | `out.weight` | σ, η, λ | R2 = R3 |
| DepthRead | 1 | `out.weight` | ε | R2 = R3 |
| DepthRead | T | [t2] block 0 | init RMS, init grad | R2 = R3 |
| DepthRead | T | [t2] block i ≥ 1 | init RMS, init grad | R2 = R3 |
| DepthRead | T | [t2] block i ≥ 1 | per-step change | R3 |
| DepthRead | T | [t3] entry | init RMS, per-step change | R2 = R3 |
| DepthRead | T | [t3] concat block i ≥ 1 | init RMS | R2 |
| DepthRead | T | [t4] | init RMS, init grad, per-step change | R2 = R3 |

## Summary

| DIFF # | cells | winner(s) | confidence |
|---|---|---|---|
| 1 | Hyper depth scope (no cell) | none answers the posed network for L ≳ 1/ε; R1 closest (source forward, e^{−εL} leak) | medium |
| 2 | Hyper mixing ε (1) | none: dead parameter at L = 1, ε irrelevant (R3 closer; R1 wrong) | high |
| 3 | Hyper [t2], [t3] init grad (2) | R3 (= R2 informational): n^-1/2 | high |
| 4 | DepthRead depth/prefix factors (20) | R2 = R3 | high |
| 5 | DepthRead ε (7) | R2 = R3 | high |
| 6 | DepthRead `blocks.0.query` (5) | R2 = R3 (irrelevant) | high |
| 7 | DepthRead SGD `blocks.i.query` η, λ (2) | R3 | medium-high |
| 8 | DepthRead Table T (11) | R2 = R3 (concat: R2) | high |
