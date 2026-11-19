# Where does the engine's parameterisation differ from what a well-informed practitioner would use?

Derivation only: no training run, no engine change. Engine = master `3039d13`. Hybrid layers = `experiments/models/llama.py`
of `origin/cl-131-demos` (`99b68f4d5`), run on master's engine. Reproduce: `derive.py` (dumps), `compare.py` (gaps).

**Short answer.** For the dense Llama and the GDN×3+attention / KDA×3+attention hybrids under Adam, the engine's init, lr,
weight decay and β clocks equal μP + CompleteP α = 1 + Complete(d)P's batch/token factors on every group and every axis:
0 octaves. What differs is ε only (0 to 4 ε-octaves; see §2), and two of those cells are recorded disagreements. The
engine does differ from the *release μP arm* (`experiments/release/arms.py`), by what that arm lacks: depth, duration, ε,
decay and β. Along width alone, at the demo's fixed depth and tokens, engine and μP release arm have identical lr and init
(only decay and ε differ). The substantive differences from a published rule sit in the Kimi-style model (AttnRes depth,
granularity, query vectors) and in the optimizers other than Adam, where the engine refuses or leaves coefficients undetermined.

## 0. Setup

- **Transfer** (gaps are octaves = log2 of the ratio of the engine's coefficient to the reference's, at
  width 256→2048 (n×8), depth 4→16 (L×4), tokens 1×→4× (D×4), batch fixed (B×1)). Pure exponent arithmetic. A gap in a
  coefficient is not a loss difference: an lr gap bounds the drift of that group's optimum lr, an ε gap matters only when ε is
  not negligible against √v (§2).
- **Models** (`derive.py`): dense Llama (`attention`), `gdn,gdn,gdn,attention`, `kda,kda,kda,attention`; pre-norm, QK-norm,
  GQA, SwiGLU 11d/4, head dim 16 at trace sizes. Depth is traced in repeated groups (one pattern per stack: the frontend
  needs one block per stack), width at 64/128 (+ the frontend's third-value power-law check). Kimi: `experiments/models/kimi.py`
  `KimiK3` (3 KDA + 1 gated MLA per block, Block AttnRes, latent MoE with 2 shared experts, top-2·g of 4·g·E experts).
  Derivations: 38 (dense), 47 (GDN), 49 (KDA) stated assumptions; `unresolved == []`.
- **Gauge.** The engine's multiplier-free gauge folds CompleteP's L^-1 branch multiplier into the branch-output matrices
  (wo, w2): init and lr ×L^-1, ε ×L (÷ multiplier), decay lr·wd constant (`tests/references.py` `GAUGE_SIGN`). The references
  below are written in that gauge; it is function-equivalent for Adam.
- **References** (every rule checked against `docs/papers/` and `tests/references.py`):
  - **R1 = the release μP arm** (`arms.py` `ordinary_init_std`, `ordinary_lr_scale`, `_ordinary_groups`): TP5 Table 3
    (`tp5.md` §4.1) by weight shape: hidden init n^-½, lr n^-1; "output" (fan_out fixed) init n^-1, lr n^-1; input, vectors and
    fixed-shape tensors constant. ε, decay and β constant; no depth, batch or token rule.
  - **R2 = R1 + CompleteP α = 1** (`completep.md` §4.1 Table 1; `_completep(1)`): branch multiplier L^-1; hidden lr n^-1 L^(α-1) = n^-1;
    norm gains lr L^0; hidden ε n^-1 L^-1; decay n on hidden and unembedding; with Complete(d)P's corrected embedding ε n^-1,
    unembedding / final-norm ε width-free (`complete_d_p.md` §4.1 [tab:46-50]).
  - **R3 = R2 + Complete(d)P's schedule** (`complete_d_p.md` [tab:39-50]; `COMPLETE_D_P_SCHEDULE`): lr, decay ×√(B/D), ε ×√(D/B),
    1−β₁, 1−β₂ ×B/D, on every group.
  - **Role extrapolation.** The hybrid-only groups have no published rule (`hybrid_ssm_transfer.md`: no SSM-specific rule is
    proposed; naive μP transfers on Mamba hybrids). Their reference is R-by-role: matrix with both fans growing = hidden,
    fixed fan_out = output, fixed fan_in = input, 1-D or conv taps = vector.
  - **MoE:** Complete-μE (`complete_mue.md` §4.4-4.5, the only set with experts, granularity and per-expert exposure), with
    μP-for-MoE (`mup_moe.md` §4) and MSSP (`moe_mss.md` §4.1) for the router.

## 1. Dense, GDN, KDA under Adam: engine vs the references

Engine rule (identical in all three models wherever a group exists), exponents in n, L, B, D; "gap" in octaves at the transfer.

| group | init | lr | ε | decay | 1−β |
|---|---|---|---|---|---|
| embedding | 1 | B^½ D^-½ | n^-1 B^-½ | B^½ D^-½ | B D^-1 |
| norm gains, conv taps, decay bias | 1 | B^½ D^-½ | n^-1 L^-1 B^-½ | B^½ D^-½ | B D^-1 |
| hidden: wq wk wv w1 w3, g/b/a_proj | n^-½ | n^-1 B^½ D^-½ | n^-1 L^-1 B^-½ | n B^½ D^-½ | B D^-1 |
| branch output wo, w2 | n^-½ L^-1 | n^-1 L^-1 B^½ D^-½ | n^-1 B^-½ | n L B^½ D^-½ | B D^-1 |
| final norm | 1 | B^½ D^-½ | n^-1 B^-½ | B^½ D^-½ | B D^-1 |
| head | n^-1 | n^-1 B^½ D^-½ | B^-½ | n B^½ D^-½ | B D^-1 |
| KDA `f_down` (width→64) | n^-1 | n^-1 B^½ D^-½ | n^-½ L^-1 B^-½ | n B^½ D^-½ | B D^-1 |
| KDA `f_up` (64→heads·hd) | 1 | B^½ D^-½ | n^-3/2 L^-1 B^-½ | B^½ D^-½ | B D^-1 |

Engine minus reference, octaves (`compare.py`; "0" = every cell equal):

| group | R1 (release μP) | R2 (μP + CompleteP α=1) | R3 (+ Complete(d)P schedule) |
|---|---|---|---|
| hidden, norms, embedding, head, conv, decay bias | init 0; lr D −1; decay: hidden/head n +3, D −1; ε n −3 (head 0), hidden/norms also L −2; 1−β D −2 | init 0; lr D −1; decay D −1; 1−β D −2; ε 0 | init, lr, decay, 1−β: 0; ε D −1 |
| branch output wo, w2 | init L −2; lr L −2, D −1 (−3); decay n +3, L +2, D −1 (+4); ε n −3 | lr D −1; decay D −1; 1−β D −2; ε 0 | 0 except ε D −1 |
| final norm | as above; ε n −3 | ε n −3 | ε n −3, D −1 (−4) |
| KDA `f_down` | as hidden-output; ε n −1.5, L −2 | ε n −1.5 | ε n −1.5, D −1 (−2.5) |
| KDA `f_up` | lr D −1; ε n −4.5, L −2 | ε n −1.5 | ε n −1.5, D −1 (−2.5) |

Implied drift of the *global* optimum lr of a reference arm against the engine (the demo's prediction rule: an arm whose
updates outgrow the engine's falls): **R1: falls by 1 to 3 octaves** (3 on wo/w2, 1 everywhere else; 2 of the 3 are depth, 1 is
tokens); **R2: falls by 1 octave** (tokens, every group); **R3: none**. At the demo's own setting (depth 4, 2^27 tokens fixed,
width only) R1 = engine on every lr and init: the demo's committed prediction "μP: no drift" holds here too.

Classification of every cell that is not 0 in R3 (and the one R2 gap that does not come from the schedule):

| difference | mark | detail |
|---|---|---|
| ε ∝ B^-½ D^0 on every group, reference ε ∝ √(D/B) | **disagrees with a published rule, recorded** (`KNOWN_DISAGREEMENTS[("COMPLETE_D_P_SCHEDULE","eps")]`) | the engine's ε tracks √v (Malladi); the table's D^½ is Complete(d)P's lr factor inverted, not derived in the paper. 1 ε-octave at 4× tokens. |
| final-norm ε n^-1 vs width-free | **disagrees, recorded** (`COMPLETE_D_P_TRANSFORMER ln_f`) | the gain's gradient is ~1/n. 3 ε-octaves at ×8 width (CompleteP's own code agrees with the engine). |
| KDA `f_down` ε n^-½, `f_up` ε n^-3/2 | **no published rule** | role extrapolation gives n^0 and n^-1; the engine's own ε rests on the stated `eps below the trained gradient`. 1.5 ε-octaves each. |
| delta-mixer q/k/v/g/b/a_proj, conv taps, decay bias, `f_down`/`f_up` init and lr | **no published rule, engine = role extrapolation** | 0 octaves: a practitioner extending μP + CompleteP by role gets the engine's numbers (consistent with `hybrid_ssm_transfer.md`: naive μP transfers on hybrids). |
| everything else (init, lr, decay, β, depth factors on all other groups) | agrees | |

## 2. How much do the ε gaps matter?

ε octaves are not lr octaves: an ε gap moves the ratio ε/√v of that group by that many octaves, so it changes the update
only where ε is within a few octaves of √v. The release runs use ε = 1e-8 (`sweep.py`); gradient scales were not measured here
(no run), so I do not claim the ε gaps are visible. The most exposed groups are the final norm (gradient ∝ 1/n, constant ε
loses 3 octaves of headroom by ×8) and KDA's `f_up`. Treat them as unmeasured, derivation-only differences.

## 3. Muon and SOAP

Muon = Muon on matrices whose fans both grow, Adam elsewhere (`Assignment`), width and depth only: with batch/duration on,
every Muon group's lr, ε and decay come back `undetermined (transform muon fixed-beta stationary response and integrated
covariance are underived)`; the Adam groups keep their batch/token factors. SOAP at its default (`memory_class='slow'`)
**refuses** (`tok.weight: ... counts a rank R under slow memory: past step one R is lifted by its lag count`). With
`memory_class=FIXED` it derives, width and depth only.

| group | engine Muon (hidden) | published | gap (octaves at ×8 / ×4) | mark |
|---|---|---|---|---|
| hidden lr (width) | n^0 | Jordan √(max(1,A/B)) = 1; Scion / Qiu MUON column: 1 | 0 | agrees |
| hidden lr (width), Moonlight / Kimi RMS-matched √max(A,B) | n^0 | n^½ at one shared η | engine lower by 1.5 | **disagrees, recorded** (`MOONLIGHT_MUON`: a differing desideratum, Qiu report no transfer) |
| branch-output lr (depth) | L^-1 (folded) = L^0 stored | Qiu depth part: lr L^0, ε L^-1 | 0 | agrees (gauge) |
| lr (depth), NorMuon's Depth-μP | | L^-½ | engine +1.0 vs a stored-gauge L^-½ | **disagrees, recorded** (`NORMUON_LR`, differing branch assumption) |
| hidden ε | L^-1 | Qiu MUON: n^0 L^-1 | 0 | agrees |
| Muon on embedding / head (Muon everywhere) | lr n^½ / n^-½, ε n^-½ / n^½ | Qiu MUON column | 0 | agrees with Qiu; practitioners (Moonlight, HyperP) run AdamW there, so no published rule for this config |
| batch, duration (any Muon group) | undetermined | none for Muon (Complete(d)P is AdamW; SCG covers a Scion-style LMO, not Muon) | n/a | **engine undetermined**, no published rule |
| SOAP (FIXED memory) hidden lr, head lr | n^0, n^-½ | Qiu SOAP_BOTH: 1, n^-½ | 0 | agrees |
| SOAP embedding lr | n^0 | Qiu: n^½ | −1.5 | differing input (the engine's embedding reads one-hot ids; Qiu's input layer is dense) |
| SOAP ε: hidden n^-½, head n^0, embedding n^-1 | | Qiu: 0, n^½, n^-½ | −1.5 each | differing assumption: Qiu's table is the rank-one model (`rank="one"` in `test_calculus.py`); the shipped default is full rank |
| SOAP at default memory, batch, duration | **refuses** | none | n/a | **engine refuses** |

## 4. Kimi-style MoE (Adam; Muon on hidden matrices)

Derivation coverage (reduced and full replicas behave alike):

| axes traced with width | Adam | Muon (hidden) + Adam |
|---|---|---|
| width, depth (+ batch, duration) | derived | derived (width, depth only) |
| width, experts | derived | **refused**: `coefficients not derived: route ...` + `degenerate: act sigmoid ... router` |
| width, granularity | derived (router init, router/w_gate/w_in ε, w_out lr and decay **undetermined**) | refused (as above) |
| width, depth, experts, granularity together | **refused**: `moe.w_in / w_gate: its sign update's RMS operator norm outgrows its tested gain (NORMALIZED_UPDATE_OPERATOR's floor)` | refused (as above) |

Engine vs the references, width + depth (+ batch, duration), Adam. Everything not listed equals R3 (0) except ε:

| group | engine | reference | gap (octaves) | mark |
|---|---|---|---|---|
| branch-output matrices (o_proj, wo, `w_up`, shared `w2`) init, lr | no L factor (Block AttnRes) | CompleteP α = 1: init n^-½ L^-1, lr n^-1 L^-1 (folded) | **+2** each (engine higher); decay −2 | **no published rule** (CompleteP is for a plain residual stream; AttnRes has none). The engine's Muon test pins "no depth factor in lr" for AttnRes (`test_frontier_replicas_kimi_k3_muon.py`); the Adam dump here shows the same. |
| AttnRes queries (`q_mixer`, `q_moe`, `q_out`): zero init | lr n^-1, decay n | vectors: lr n^0, decay n^0 | **−3**, decay +3 | no published rule (stated: `query update as a readout`) |
| per-head q/k/v (`grouped_linear`: fixed head dim, heads ∝ n), init and lr | n^-1, n^-1 | shape rule (R by fan: output class) n^-1, n^-1; stacked-dense reading n^-½ | 0 vs shape rule; init **−1.5** vs the stacked-dense reading | no published rule (`kimi_k3.md` §4: Per-Head Muon, "no asymptotic scaling derivation") |
| router (experts fixed) init, lr | n^-1, n^-1 | μP-for-MoE (fixed): equal; MSSP regime I: equal; Complete-μE: init n^-½, lr n^-1 | init **−1.5** vs Complete-μE; lr 0 | **recorded** as a differing assumption (`test_routing.py`: Complete-μE's router rule agrees only when experts grow with width) |
| router, `f_down`, `f_up`, `wq_a`, `q_norm`, `kv_norm`, `wk_b`, AttnRes queries: ε | undetermined | | n/a | **engine undetermined** |
| expert `w_gate`, `w_in`, `w_out` init, lr, decay, ε, β along **experts** | no experts exponent anywhere | Complete-μE capacity row: unchanged; per-expert exposure Ba/N cancels at fixed B, T | 0 | agrees |
| expert `w_gate`, `w_in` init along **granularity g** | g^-½ | Complete-μE fixed-density granularity: unchanged (ρ_{H_a} fixed) | **−0.5 per doubling of g** (−1 at g×4, −1.5 at g×8) | **disagrees with a published rule, not in `KNOWN_DISAGREEMENTS`**; it is the engine's documented finding (`findings.md`, "Expert granularity moves routed-expert initialization") |
| expert `w_out` init along g | g^+½ | Complete-μE: unchanged; fan-in rule 1/√(ff): g^+½ | +0.5 per doubling vs Complete-μE; 0 vs fan-in | disagrees with Complete-μE only |
| `w_out` lr, decay along g | undetermined | Complete-μE: unchanged | n/a | **engine undetermined** |
| batch, duration (every group, including experts) | lr, decay B^½ D^-½, 1−β B/D | Complete-μE Table 3 / Case A: the same | 0 (ε D^½: as §1, −1) | agrees |

## 5. Realistic transfer: gaps at a glance (octaves, engine minus reference, 256/4/1× → 2048/16/4×)

| where | reference | gap | note |
|---|---|---|---|
| all groups, lr and decay | R1 (no duration rule) | −1 | tokens ×4: lr D^-½ (published: Complete(d)P) |
| branch-output lr | R1 | −3 (depth −2, tokens −1) | published: CompleteP |
| branch-output init | R1 | −2 | published: CompleteP |
| hidden / head decay | R1 | +3 | decay ∝ n keeps lr·wd constant; wd is outside μP |
| 1−β₁, 1−β₂ | R2 (fixed β) | −2 | published: Complete(d)P |
| all lr, init, decay, β | R3, dense / GDN / KDA | **0** | |
| ε, every group | R3 | −1 | recorded disagreement |
| final-norm ε | R3 | −4 (n −3, D −1) | recorded disagreement |
| KDA `f_down`, `f_up` ε | R3 | −2.5 each (n −1.5, D −1) | no published rule |
| Kimi branch-output init, lr (AttnRes) | CompleteP α=1 | **+2**, **+2** | no published rule |
| Kimi AttnRes query lr | vector rule | −3 | no published rule |
| Kimi expert `w_gate`/`w_in` init, g×4 | Complete-μE | −1 | granularity not in the width/depth/tokens transfer; 0 at fixed g |
| Muon hidden lr, width | Moonlight | −1.5 | recorded |
| Muon / SOAP batch, duration; SOAP default; Kimi 4-axis | any | n/a | refused or undetermined |

## 6. Which of these a demo could show (gap ≥ 1 octave on a group that matters)

Against μP + CompleteP + the standard batch rules, **almost nothing differs for dense and hybrid under Adam**: init, lr,
decay and β agree on every group along every axis. The hybrids' new groups (delta q/k/v, conv, gates, decay) follow the
role rule, so there is no engine-vs-practitioner demo there. The demo's committed design (width only, depth and tokens
fixed) cannot separate the engine from the release μP arm on lr or init either.

Candidates, strongest first:
1. **AttnRes depth** (Kimi-style): +2 octaves on every branch-output matrix's init and lr against CompleteP α = 1, a
   published rule applied to a stack it was not derived for. Needs a depth sweep (L 4→16) on a Block AttnRes model; the
   engine's rule is "no depth factor". The arms: engine, CompleteP-naive, release μP (fixed lr).
2. **Granularity** (task 132/133): routed experts' init g^∓½, 1 octave at g×4 against Complete-μE; init only, lr gap 0, and
   `w_out`'s lr is undetermined along g, so a lr-transfer demo along g is not predicted by the engine for `w_out`.
3. **Duration and depth against the release μP arm**: 1 octave of lr (all groups) at 4× tokens, 3 on branch-output lr at
   depth ×4. Both are published rules (Complete(d)P, CompleteP), so this shows μP-release's omission, not an engine
   novelty. Only worth it if depth and tokens are added to the demo's axes.
4. **Not demonstrable on derivation alone:** ε gaps (up to 4 ε-octaves), decay (+3 on hidden/head vs R1; at 512 steps
   η·λ·T ≪ 1, so decay is invisible), and AttnRes queries (−3, few parameters).

## 7. Refuses / undetermined, collected

- SOAP at default memory (slow): refuses on the embedding's rank. FIXED memory derives, width and depth only.
- Muon and SOAP along batch and duration: undetermined (lr, ε, decay of every Muon / SOAP group).
- Muon + routed MoE with experts or granularity traced: refused (route coefficients, router sigmoid degenerate).
- Kimi, all four axes with Adam: refused at `moe.w_in` / `moe.w_gate`.
- Kimi Adam: ε undetermined for 9+ group kinds (listed in §4); along granularity: `w_out` lr and decay, router init undetermined.

## 8. Caveats

- Derivation only; trace sizes are small (width 64/128, head dim 16); the O(1) base constants are open by design. A gap here is an exponent difference.
- The engine arm in the demo is derived at the proxy by the cl-131-demos engine, an older revision; this report uses master's.
  The demo branch's committed GDN rule dump (PROTOCOL.md predictions) lists the same init and lr exponents as the dump here.
- The release μP arm re-initialises the 3-D conv taps from N(0, sp_init_std) (`ordinary_init_std` treats them as a fixed
  2-D shape), a constant, not an exponent.
- `f_down` / `f_up` / per-head q,k,v classes use the fan rule on the stored shape; whether a practitioner would treat them so is a judgment, shown separately above.
