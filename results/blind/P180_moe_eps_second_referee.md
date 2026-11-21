# P180 MoE: routed-expert Adam ε versus E (second, blind referee)

Question: P180_blind_w4-auxfree.md (and w4-moe-raw). Fixed n, batch 8×32 = 256 tokens, k = 2, β2 = 0.95, ε added to
√v̂, bias correction with torch's per-tensor step count (all experts of `w_gate` share one counter). Note: a step makes
256·2 = **512** selections, so p_hit ≈ 1 − e^(−512/E) under balanced routing, not 1024/E.

## Verdict: (a) in the E → ∞ limit; not a monomial over the finite range; (c) never

ε must track the √v̂ an expert has **on the steps where it is updated** (hit steps and the ~10 momentum steps after),
which is
  √E[v̂ | hit] = G_hit · √((1 − β2) + β2·ρ),  ρ = E[v_{t−1} | hit at t] / G_hit²  (= p_hit for independent hits),
with G_hit the RMS per-step gradient on a hit (load ℓ tokens: G_hit ≈ ℓ^γ g_tok, γ ≈ ½ measured, g_tok E-free).
Regimes (balanced, independent routing):
- dense, E ≲ 512 (p = 1, ℓ ≈ 512/E): ε ∝ (512/E)^γ ≈ E^−½ (measured −0.51…−0.63);
- intermediate, 1 − β2 ≪ p ≪ 1, i.e. 512 ≲ E ≲ 512·β2/(1−β2) ≈ 9.7k: ε ∝ √p ≈ E^−½ (reading (b) holds only here);
- sparse limit, p ≪ 1 − β2 (E ≫ ~10⁴): ε ∝ √(1−β2)·g_tok ∝ **E^0** (reading (a)). Crossover at p* = (1−β2)/β2 = 1/19.
At init (t = 1) v̂ = G² exactly, so the init criterion is already E^0 as soon as hits carry one token (E ≳ 512).
Reading (b)'s quantity, the time-RMS √E[v̂] ≈ √p·G_hit, is real (measured slope −0.52) but ε never competes with it:
at a hit √v̂ ≥ √(1−β2)·G_hit, which exceeds it by √((1−β2)/p) → ∞; between hits √v̂ decays as β2^(Δ/2) and m̂/√v̂ as
(β1/√β2)^Δ = 0.923^Δ, so the typical (expert, step) has √v̂ → 0 (exactly 0 if never hit; measured median 0 at
E ≥ 32k) and carries no update whatever ε is. Reading (c), E^−1 = k/N, would need a coherent sum of 512/E tokens in the
dense regime (γ = 1); measured γ = 0.5–0.68 (load exponent), and in the sparse regime there is no sum at all.

What matters for an expert is its **own** hit rate p_e (and burstiness), not k/N: E enters only through the
distribution of p_e. Under the question's balancing bias that distribution converges to p_e ≈ 512/E (target), which
gives the three regimes above; with concentrated routing (measured below) the hit-weighted ρ stays O(0.1) longer.

## Derivation (one expert entry)
v_t = β2 v_{t−1} + (1−β2) G_t², v̂_t = v_t/(1−β2^t), G_t = 0 on misses. Stationary, hits independent of the past:
E[v_{t−1}] = p E[G²|hit], so E[v̂_t | hit] = (1−β2)E[G²|hit] + β2 p E[G²|hit]. The Adam response to an isolated hit
(hit step plus momentum tail, Σ_Δ (1−β1)β1^Δ/(√(1−β2)β2^(Δ/2)) ≈ 5.8× the hit-step update 0.447·sign g) depends on ε
only through ε/G_hit, so ε ∝ G_hit keeps it E-invariant in the sparse limit; any ε ∝ E^−α (α > 0) makes ε negligible.

## Few hits and bias correction
The bias correction uses the tensor's global step t, not the expert's hit count. An expert first hit at step t gets
v̂ = (1−β2)G²/(1−β2^t) exactly (measured ratio 1.0000 at every E ≥ 1024): √v̂ = |G| at t = 1, → √0.05·|G| = 0.224|G|
for t ≫ 20, and m̂ → 0.1G, so its hit-step update is 0.447 (not 1): the idle steps count as zero-gradient observations.
An expert hit h times inside the β2 window gets v̂ ≈ (1−β2)Σ β2^(t−s)G_s², i.e. ≈ (1−β2)·h·G² — a count, not a rate.
(If experts were separate nn.Parameters with grad None when unrouted, torch would skip them: no decay, no step
increment, v̂ = EMA over hits only, √v̂ ≈ G_hit — reading (a) at every E. The question's stacked tensor gets zeros.)

## Measurements (C:/blind/p180-referee-moe-eps/)
`probe.py`: the question's MoELM (from C:/blind/p180-models/moe.py) with the routed MoE evaluated only for selected
experts (`--check`: loss and every gradient equal to the dense source, max diff 7e-18 in float64, both routers).
n = 16 (head_dim 16), depth 1, E ∈ {4,16,64,256,1024,4096,8192,16384,32768,65536}, batch 8×32, synthetic Markov
data (V = 256), torch AdamW lr 3e-3, β = (0.9, 0.95), ε = 1e-30 (so ε does not perturb v), wd 0, balance γ = 1e-3,
300 steps, statistics over t ∈ (100, 300], seeds 0/1/2. Outputs `auxfree_s*.jsonl`, `raw_s*.jsonl`; `analyse.py`.
Slopes d log / d log E, mean ± std over 3 seeds (w_gate; w_up the same within 0.03; w_down, router noted):

| statistic (w_gate) | E 4–64 | E 1k–4k | E 16k–64k |
|---|---|---|---|
| p_hit (mean over experts) | 0.00 | −0.93 ± 0.01 | −0.97 ± 0.01 |
| G_hit (per-hit RMS grad) | −0.61 ± 0.01 | +0.06 ± 0.02 | −0.04 ± 0.01 |
| g_tok (hits with load 1) | – | +0.09 ± 0.02 | −0.01 ± 0.01 |
| √v̂ at hits, pooled over hits | −0.60 ± 0.01 | −0.04 ± 0.02 | −0.10 ± 0.02 |
| √E[v̂] over all (expert, step) = (b) | −0.60 ± 0.01 | −0.41 ± 0.01 | −0.52 ± 0.01 |
| median √v̂ over (expert, step) | −0.61 | −0.89 ± 0.02 | 0 (median is exactly 0) |
| √v̂ at init (t = 1, hit experts) | −0.50 ± 0.02 | −0.07 ± 0.05 | +0.03 ± 0.05 |

w_down: G_hit −0.08, √v̂_hit −0.15, (b) −0.56 in 16k–64k. Router (sigmoid; row e gets gradient only from tokens
selecting e): same sparsity pattern, but its per-token gradient itself falls (g_tok −0.18 ± 0.01): the selected
logits are the top-2 of E, so σ'(logit) shrinks ~ with the max of E logits — a forward factor, not sparsity.

Per-expert law test (pooled seeds, E ≥ 4096): √v̂_hit / G_hit by the expert's own hit rate p_e in the window,
measured vs √(0.05 + 0.95 p_e):
- p_e < 0.01 (one hit in 200 steps; 10k experts at E = 64k): **0.224 at every E** vs 0.234 (= √(1−β2): reading (a));
- p_e ≈ 0.02 / 0.055 / 0.19 / 0.35: 0.26–0.30 / 0.39–0.45 / 0.61–0.66 / 0.75–0.78 vs 0.26 / 0.33 / 0.49 / 0.61;
  the excess is burstiness (P(hit at t−1 | hit at t) = 0.1–0.6 ≫ p_e), i.e. ρ > p as the formula allows.
- Median over experts ever hit: ratio 0.300 (4k), 0.241 (8k), 0.225 (16k), 0.224 (32k, 64k): (a) for the typical hit
  expert from E ≈ 16k. Pooled over hits the ratio stays 0.53–0.60 because routing is concentrated at 300 steps
  (only 25% of experts hit at all in the window at E = 64k; hit-weighted p_e 0.12–0.16): a few hundred experts take
  most hits and sit in their own intermediate/dense regime. That is why the pooled slope is −0.10, not −½.
Raw softmax model (`--kind raw`, E ∈ {4,64,1024,8192,32768}, 3 seeds): routing collapses (1% of experts ever hit at
E = 32k, each nearly every step): √v̂_hit/G_hit = 0.83 (dense-like for the hit set); its router is dense (every row
gets gradient every step through the softmax), so router ε has no sparsity factor there.

Negative control (`control.py`, torch AdamW on 20000 synthetic entries, same β2, steps and window, 3 seeds): stream A
(truth (a): hit w.p. p = 1 − e^(−512/E), O(1) gradient per hit) vs stream B (truth (b): every step √p·O(1), same
mean square). Detector = √v̂ at hit steps. Slopes, E 16k–64k: A −0.12 ± 0.00 (law −0.116), B −0.50; E 131k–1M
(`control_far.jsonl`): A −0.01 ± 0.01 (√v̂_hit 0.226 vs law 0.225), B −0.50 ± 0.00. The (b) statistic √E[v̂] gives
−0.50 for **both** streams: it cannot tell (a) from (b), which is the error in reading (b).

## Confidence
High on the mechanism and the law √((1−β2)+β2ρ)·G_hit (exact algebra, matched per p_e bin and by the controls); high
that (c) is wrong in every regime; medium on the dense-regime γ (0.5–0.63 here; data-dependent token coherence).
Limits: n = 16 only, 300 steps, synthetic data, a router not yet balanced by γ = 1e-3 in 300 steps.

## Implication for an engine's routed ε
- An exposure factor √(k/N) (E^−½) is right for E ≲ 10⁴ under balanced routing (dense with incoherent token sums,
  and the intermediate window), but wrong in the formal E → ∞ limit at fixed batch and β2, where it makes ε/√v̂_hit
  fall as E^−½: ε becomes negligible (Adam tends to its ε = 0 per-hit response; not unstable, but the tuned ε
  does not transfer). It is also wrong at init for E ≳ 512 (init √v̂ is E^0).
- k/N (E^−1) is wrong everywhere: too small by E^−½ in the dense/intermediate range and by E^−1 asymptotically.
- The correct rule is not a monomial: ε ∝ G_hit(E)·√((1−β2) + β2·p_hit(E)) with p_hit ≈ 1 − e^(−kBT/E) and
  G_hit ≈ max(1, kBT/E)^γ g_tok; it depends on β2 and the batch, so a pure-exponent table can only state the
  asymptote E^0 (plus the crossover E* ≈ kBT·β2/(1−β2)) and flag the finite-E window as non-monomial.
