# F200-T20 — depth-ray degenerate norm reads: gauge or conflict?

Master bbf02df. Check: `python fleet/T20/check_norm_read_gauge.py` (numpy only, ~1 min, exit 0).

## Verdict

**A gauge freedom, provided the norm's eps moves with the read (eps ∝ read²). With eps frozen it is a real
three-way conflict.** The engine today freezes eps, so its issue line is correct as stated; the canonical fix is to
carry eps on the gauge orbit, not to move the stream.

## What the lines are

`grep -c "degenerate: norm" tests/golden/derivation/*`: 75 lines, all `L^-1` on the ray depth=1, all a norm reading a
`depth_read`: 25 release (5 Kimi K3 goldens × 5 reads) and 50 in `attnres.txt`. Not in scope: 10 `degenerate: softmax`
lines (α = ½ transformers, `L^(-1/2)` scores: a softmax is not scale-free, covered by findings_log 2026-10-12) and 12
`degenerate: act` lines (experts/width ray).

Mechanism (golden `attnres.txt`): `forward stack: 1`, `forward W_down: L^-1`, `forward read_*: L^-1`. A read is the
stack's state over n ~ L sources with O(1) logits; the start is O(1), so the read is L^-1, against the norm's eps.

## Claim 1 (gauge)

Let T be a set of tensors read only by (a) ops homogeneous of degree 1 whose outputs are in T (depth_read's value
path, add, depth_push) and (b) eps-floored normalisers x ↦ g·Px / sqrt(ms(Px) + eps), the depth_read's key norm
included. Multiply every writer of T by c > 0 and every such eps by c². Then the network's output is unchanged at
every parameter value, hence so are all parameter gradients and every optimizer trajectory, with no lr change.

Proof: Px/sqrt(ms(Px)+eps) is invariant under (x, eps) → (cx, c²eps); keys and so weights are unchanged; values
scale by c and are only read by (a) or (b). ∎

So the stack's depth exponent s is undetermined exactly as a gauge: the function depends on (s, eps) only through
eps·L^(-2s). The engine's point (s = 0 at the start, read L^-1, eps fixed) is the pre-norm twin with eps·L².

Check 1: (c, c²eps) vs (1, eps), c ∈ {L, 7.3, 1/L}, L ∈ {16..1024}, 3 seeds, random nonzero queries: max relative
logit difference 1.9e-15, directional derivatives 5.7e-13. Check 2: read exponent fitted −0.985 (engine −1).

## Claim 2 (conflict at frozen eps)

For a read r = Σ α_s e_s over n+1 sources with max α ≤ C/(n+1) (the engine's O(1)-logit premise,
`claims.DEPTHMIX_SPREAD_WEIGHTS`), let S = max rms(e_s) (stability), F = rms(α_0 e_0)/rms(r) (the start is kept),
N = rms(r) (nondegenerate against a frozen eps). Then **N ≤ C·S / ((n+1)·F)**: no parameterization holds S = O(1),
F = Ω(1) and N = Ω(1) as L → ∞.

Proof: rms(r) = rms(α_0 e_0)/F ≤ C·S/((n+1)·F). ∎

Each pair is attainable (witnesses at n = 1024, check 5): derived gauge (S, F; N = 6.9e-4), coherent O(1) branches
(S, N; F = 6.8e-4: the 1/L-fading start findings_log's AttnRes entry removed), stack × L (F, N; S = 729).
Two-model witness that the choice is real at frozen eps (check 3): the same parameters in gauges c = 1 and c = L,
eps = 1e-5, differ in logits by 1.2e-2 / 0.31 / 0.47 / 1.7 (relative, L = 16 / 64 / 256 / 1024); at eps = 1e-30
the same pair differs by 0.

## Negative controls

- Frozen eps (above): the gauge check fails, growing with L.
- Planted non-norm reader (tanh on the read), covariant eps: gap 16.
- Key eps left frozen while the read's eps is covariant: gap 0.15 at key eps 1e-2.
- Peaked weights (logits ~ log n, outside the spread premise) exceed the C = 1 bound in 200 of 200 draws: Claim 2
  needs the premise with its constant.

## Canonical gauge fix (proposal, not implemented)

Keep the derived stream scales (every coefficient unchanged) and give each eps-floored normaliser an eps coefficient at
its input moment's derived scale: eps ∝ (read scale)², here L^-2; exponent 0 for every norm whose input is Θ(1), so
nothing else moves. This is recipe step 5 (ε tracks the quantity it is added to) applied to the norm's own ε, and the
limit calculator already holds eps there (`primitives/norm.py:925 _held_eps`, `LimitModel.eps_moments`,
`tp/program.py:456`). The alternative (move L^-1 onto the start, todo O7b) is the same function but breaks the
activations-Θ(1) convention and needs the same statement about eps to be exact.

With eps a coefficient the read's invariant is read²/eps, so a non-saturating divisor read is nondegenerate on the
orbit and the 75 lines go; with a user-frozen eps the line stays and should name the crossover L ~ rms/√eps (316 at
torch's 1e-5, 1e6 at the engine's default 1e-12).

## Code locations

- Read declared: `tensor_engine/defn/normalise.py:103` (`Regime(..., saturates=False, divisor=True)`), sent by
  `rules.py:522 _regime`.
- Issue text: `tensor_engine/desiderata.py:199-211` (`degenerate_issues`, `_regime_messages`).
- eps as a constant: `tensor_engine/primitives/norm.py:271` (`Norm.defn`), default 1e-12 at `:324`.
- Why uniqueness does not report it as gauge: `tensor_engine/uniqueness.py:121` (`GaugeDirection` is zero on tensors
  an O(1)-scale read sees; correct while eps is frozen).
- Key norm that must carry the same eps rule: `tensor_engine/primitives/depth_read.py:1-10`.
- Open items this answers: `docs/todo.md:800-803` (O7b), `docs/findings_log.md:3366`.

## Limits

- The check is a numpy AttnRes (MLP branches, one sublayer per block), not the shipped `GraphModel`; Claim 1's proof
  is structural and does not depend on the branch contents.
- Not checked on the engine: that every reader of the Kimi K3 stack is of kind (a) or (b). The goldens show each
  `depth_read` feeding a norm; the graph was not traversed.
- The frozen-eps gaps are max-relative logit gaps through up to 1024 blocks, so they include depth amplification,
  not only the local eps·L²/rms² attenuation.
- No engine, test or doc file was changed; no engine suite was run.
