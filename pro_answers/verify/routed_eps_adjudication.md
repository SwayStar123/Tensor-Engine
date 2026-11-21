Claude Opus 5.5 (`claude-opus-5-5`)

# Adjudication: routed-member Adam ε (P164/P168 vs blind P180), 2026-11-21, master 9ca8e43e5

Scripts and logs (numpy only) are in
`C:/Users/ASUS/AppData/Local/Temp/claude/8d05aa09974320c0/56dd7697-9930-4e1f-8230-679211af0724/scratchpad/ref6/routed_eps/`:
- `sim.py`: torch-style Adam, global step count, lr 0. k = 2 of N = E members, M tokens per step, Bin(M, k/N) hits.
  Gaussian marks with per-token coherence ρ. 2 β2 × 3 M × 2–3 ρ × E = 8..4096.
- `far.py`: the sparse tail, E up to 131 072.
- `slopes.py` produces `slopes.out` from `sim.out` and `far.out`. Ignore its two cross-file pairs (4096-1024, 1024-4096).

## Ruling

**P164's fix is right and ships. The blind referee's law is also right, but it differs from P164's only in a regime the
release never reaches.**

ε is added to √v̂ per entry. It acts only where m̂ ≠ 0, which for a routed member means hit steps plus about
1/(1−β1) steps after each. So the quantity to track is the hit-conditioned √v̂. The update-weighted damping scale EPS
measures it directly (the ε that halves Σ|m̂|/(√v̂+ε)). P180 is right about this.

The exact law (`sim.law`; it matches MC to 0.5 % on every trained cell) is:

  S_t² = E[v̂_t | hit] = Q·[(1 − w_t) + w_t/q],  Q = pa/M + (1 − 1/M)p²c,  q = 1 − (1 − p)^M,  w_t = (1−β2)/(1−β2^t)

- p = k/N, M = positions per step, a = E[X²|hit], c = E[X|state]², ρ = c/a.
- λ = Mp is the member's expected positions per step.
- r = (M−1)pρ ≈ λρ.

The unconditional √E[v̂] = √Q (P164's statistic) equals S_t whenever λ ≫ w_t. Every release cell is in that range by
5+ orders of magnitude, so there the two referees' laws agree.

| Regime | Boundaries | S_t (E, B parts; M ∝ B) | P164 fix | P180 | Shipped √(k/N) |
|---|---|---|---|---|---|
| 1. mean-dominant | λ ≫ 1, r ≫ 1 | p·√c: **E^-1** B^0 | identity row exact | "wrong everywhere": WRONG (MC −1.00) | identity E^-1/2: E^{+1/2} high (damps) |
| 2. noise-dominant | λ ≫ 1, r ≪ 1 | √(pa/M): **E^-1/2 B^-1/2** | TS noise row exact | right | TS row E^0 B^-1/2: E^{+1/2} high (damps) |
| 3. sub-one hit per step | w_t ≪ λ ≪ 1 | √(pa/M): **E^-1/2 B^-1/2** | TS noise row exact | right | as regime 2 |
| 4. hit-limited | λ ≪ w_t | √w_t·√a/M: **E^0 B^-1** | E^-1/2: below S, never damps, does not track | right | E right, B wrong (B^-1/2) |

Boundary locations:
- r = 1 at N = kMρ (P164's E*). This is exactly the sde's A/σ dominance at the member's batch B_p = Bk/N.
- λ = 1 at N = kM: the existing `ROUTED_SELECTION` coverage crossover.
- λ = w_t at N = kM/w_t. At init (t = 1, w = 1) this is again N = kM, so init sits in regime 4 as soon as λ < 1.
  Trained, it is N = kM/(1−β2). With the slow clock (1−β2 ∝ B/D, which exposure does not shift: `sde.py:957`), it
  becomes N = k × (tokens in the memory).
- P180's "~1e4 experts" is this formula at kM = 512, β2 = 0.95. It is not a general constant.

The other axes:
- G: p = k/N = 2/E exactly (P164 claim 7), so exposure carries no G power. G and n enter only through the per-hit
  marks a and c, which the engine already reads.
- Release: λ = Mp ≥ 32 768 (P164 claim 10: B128..512 × 1024, p = 1/4). It sits in regime 1 or 2 depending on
  ρ ≷ 3e-5, which is undetermined.
- Both of those regimes are exact after the fix. Regime 4 needs λ < 1−β2: about 6·10^5× fewer positions per member.

**Shipped √(k/N) is wrong in every regime as the engine composes it.** The identity row is the mean-part reading
(`rules.py:648-653`: "coherent part is one use's", noise through `sde`). The TrainingScale reads noise at
B_p = B·k/N (`sde.py:953-959`) on top of the same √p. That √p is `ROUTE_BACKWARD_VALUES`' RMS over members
(`claims/routing.py:77-88`), which `_param_uses` (`solve.py:6641-6658`) takes as the use's mean.

The correct mean of the indicator-gated sum (1/M)Σ I_i X_i is p·E[X|hit], not √p·E[X|hit]. The golden confirms the
shipped values:
- `tests/golden/derivation/moe.txt:294-297`: identity W_router/gate/up/down ε carries `experts^(-1/2)`.
- `:308-311`: the noise-dominant TrainingScale carries no experts power.

The identity E^-1/2 equals the regime-2/3 number by coincidence: it is the noise law sitting in the mean slot. The
sde then divides by √(k/N) a second time.

## Simulation results (`slopes.out`, local d log/d log E)

| Cell | U1 | H1 | EPS1 | U | H | EPS | Reading |
|---|---|---|---|---|---|---|---|
| M = 65 536, ρ = 1, λ 8192→32 (both β2) | −1.00 | −1.00 | −1.00 | −1.00 | −1.00 | −1.00 | regime 1: k/N exact |
| M = 65 536, ρ = 0 | −0.50 | −0.50 | −0.50 | −0.50 | −0.50 | −0.50 | regime 2 |
| M = 65 536, ρ = 1e-3, r 8.2 → 0.03 | −0.96 → −0.53 | same | | −0.96 → −0.52 | same | same | r = 1 crossover at E ≈ 131 = kMρ |
| M = 64/1024, β2 = 0.999, ρ = 0, λ down to 0.03 | ≈ −0.5 | → 0 at λ ≤ 1 | → 0 | −0.50 | −0.49 | −0.50 | regime 3 trained; init hit-limited |
| M = 64, β2 = 0.95, ρ = 0, λ 0.008 → 0.001 (`far.out`) | −0.5 | +0.03..+0.07 | ≈ 0 | **−0.50** | −0.12 → −0.01 | −0.29 → −0.04 | regime 4: E^0; U is blind to it |

Key: U = √mean v̂ over all entries; H = √mean v̂ over hit entries; EPS = the update-weighted damping scale; suffix 1
means step 1.

What this shows:
- U, P164's unconditional reading, gives −½ in regime 4 while the operative H and EPS give 0. P180's negative-control
  point stands.
- In regimes 1–3, U = H = EPS to 1 %, so P164's statistic is the operative one there.
- Init: H1 and EPS1 go to E^0 once λ ≲ 1. At λ ≫ 1 they follow regimes 1/2.

## Verdicts

| Claim | Verdict |
|---|---|
| P164: engine reads √p where the use-mean p is needed; routed ε E^{+1/2} high at identity and TS | CORRECT (code, golden, MC regimes 1–3) |
| P164: fix gives identity E^-1, TS noise E^-1/2 B^-1/2 | CORRECT for regimes 1–3. The mean-dominant TS row E^-1/2 D^-1/2 rests on the sde's A ∝ σ D_p^-1/2 premise: UNVERIFIED here |
| P164/P168: "E^-1 is sound (never damping) in every regime" | CORRECT as a one-sided bound. OVERSTATED as tracking: regimes 2–4 are tracked only by the TS row (2–3) or not at all (4) |
| P164 claim 13: a first hit after a long miss is E^0 and harmless | CORRECT; this is regime 4 |
| P180: ε tracks √E[v̂ \| hit] = G_hit√((1−β2)+β2ρ) | CORRECT (it is S_t at t ≫ 1/(1−β2) with independent hits) |
| P180: E^0 asymptote, and E^0 at init once hits carry one token | CORRECT (regime 4; init at λ < 1) |
| P180: "k/N wrong everywhere" | WRONG: it is exact in regime 1 (MC −1.00). P180 measured at small ρ, n = 16 |
| P180: "engine's √(k/N) right below ~1e4" | OVERSTATED. Only the identity number matches, and only for regimes 2–3. The shipped TS row (E^0) is E^{+1/2} high there, which P180 did not check. 1e4 is kM/(1−β2) at kM = 512 |
| P180: "the correct rule is not a monomial" | CORRECT globally. In the engine's two-reading structure each regime is a monomial, and the sde dominance at B_p already chooses between 1 and 2 |

## Engine change (P164 work item 1, confirmed; plus one stated crossover)

1. **`ROUTED_USE_MEAN`.** In `tensor_engine/solve.py` `_param_uses` (line 6655), add `op.attrs["exposure_scale"] / 2`
   for a use whose `support_over` is in its parameter's group dims (`param_geometry.member_share(op) is not None`), and
   likewise for the router's member rows.
   - This reads the use's mean as p·(hit mean) on top of the tensor RMS √p.
   - The tensor gradients stay at √p: they are right for the input gradient and the grouped backward.
   - New claim `ROUTED_USE_MEAN` in `claims/routing.py`: for masks with ∫I = p, ∫(1/M)ΣI_iX_i = p·∫IX/p. Reuse
     `route_backward_values_identity_holds`.
   - Update the convention sentences in `route.py:22-25` and `rules.py:648-653`.
2. **Hit-limited ε crossover (new; stated, located).** Add a "below" `Crossover` on routed ε rows beside
   `route.selection_crossovers`, at λ/w = 1:
   - counts P·k/N from the existing BaseCounts;
   - w = 1 at the identity reading (this coincides with the coverage crossover);
   - w = 1−β2 at the group's base β2 for trained readings.
   Past it, ε falls below the hit √v̂ as E^{e_p/2}: it never damps, but it does not track. Cite a new Stated entry,
   not `EPS_BELOW_TRAINED_GRADIENT`.
   - Deriving regime 4's own reading (one hit read at √w) is an O-item, not release work.
   - P164 item 2 (r = 1, ρ undeclared) is subsumed at TS by the sde dominance. Keep it stated on the identity row only.

**Test (replaces the hand-written −0.5 at `tests/test_routing.py:363-372`).** Run through the shipped `route` +
`grouped` + `EngineOptimizer` (lr 0, β2 = 0.95). Detector: H, the hit-conditioned √mean v̂ per member slice. Every
predicted slope is read from `derive_for` (identity and noise-dominant TS rows), never typed.

Positive arms (E = 4, 8, 16, k = 2, M = 512, so λ = 256..64):
- (a) Coherent: a constant cotangent sign, and inputs with a fixed mean direction orthogonal to the router rows, so
  routing stays balanced while the marks on that direction are coherent. Expect slope = the identity ε experts power.
  Fixed: −1; MC −1.00.
- (b) Incoherent: fair signs. Expect slope = the TS ε experts power. Fixed: −½; MC −0.50.

Negative controls:
- (c) Mutation: drop the new term (patch the claim's registry entry, as in 2af37ab84). Both (a) and (b) must then fail
  by ≥ 0.4.
- (d) Off-regime: M = 8, E = 64..512, β2 = 0.95, 200 steps (λ ≤ 0.25 → 0.03). The measured H slope must differ from
  the TS reading by ≥ 0.3 (MC: −0.12..0 vs −½), and crossover item 2 must be reported there. This shows the detector
  fires where the rule is stated not to hold.

Tolerance: 3 seeds, the max seed spread plus 0.05. It must be ≤ 0.1; never loosened.

Kept unchanged: `test_frontier_replicas_deepseek_v41_adam.py:50` (the +½ of the B_p composition is right).

**Predicted goldens** (from P164, unchanged by this ruling):
- moe.txt identity ε: router E^-1 G^-1 n^-½; gate/up E^-1 G^-½ n^-1; down E^-1 G^-1 n^-1.
- TS rows gain E^-½.
- V4.1 routed ε gains E^-½ at TS and E^-1/2 at identity.
- SGD lr E-parts move (`moe.txt:94`). They must be re-derived and reviewed, not assumed.

## What to tell the HoE

- Ship P164 item 1. The engine's routed Adam ε is E^{+½} too high at every reading, and in the release regime
  (λ ≥ 3·10^4 positions per expert per step) that is the damping direction.
- The blind referee found a real third regime: fewer hits than the β2 memory, and init with λ < 1. There ε should be
  E^0. It needs about 10^5× fewer tokens per expert than any release cell.
- Neither the shipped rule nor the fix tracks it. The fix stays below it, so it never damps. State it as a located
  crossover; it does not block the release.
- On V4.1's coordinate range (E 4 → 8) the shipped error is a √2 change in ε/√v̂. Transferring to E_target it is
  √(E_target/E_base).

## Work items for engineering

1. `ROUTED_USE_MEAN` at `solve.py:6655`, with the claim, the docstring fixes and the four-arm test above. Then
   regenerate `moe.txt` and the V4.1 derivation goldens (cloud lead; behaviour-changing) and review the SGD rows.
2. Hit-limited ε crossover (λ/w = 1) on routed ε rows, with a new Stated entry. Test: present on `moe_block` along
   experts at M·k/N < 1−β2 and absent where k = N. Arm (d) above locates it.
3. O-item: derive regime 4's reading, √w·(one hit), as the crossover's far branch. Its B power is −1, not −½.

## Rejected

- P180's "k/N wrong everywhere": regime 1 MC gives −1.00.
- P180's "shipped √(k/N) right below 1e4": the shipped TS row is E^0.
- P164's unconditional √E[v̂] as the ε quantity in general: it is blind to regime 4 (U −0.50 where H and EPS are 0).
- A single global monomial for routed ε: there is none.
- Any test asserting a typed −0.5 / −1 exponent.
