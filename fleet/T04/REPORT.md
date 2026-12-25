F200-T04 | DONE | The 4,800 cells are one divisor (Kimi `moe.norm` over a normalised top-k route); its moment is V² E Σ_S w² ≥ V²/k exactly, so the crossover is g* ≥ M(1)/eps ≈ 1.4e6 at the float32 default: located, conservative, and beyond every build (g ≤ latent).

# F200-T04: the routed divisor's base moment along the expert axes

Master bbf02df. No engine, test or doc file is edited. Check: `python fleet/T04/check_route_moment.py` (numpy, ~8 s, PASSED).

## The cells

`tests/golden/derivation/replica_kimi_k3_{adam,dual,hyperp,moonlight,muon}.txt`: 960 cells each, all
`undetermined past crossover at granularity an underived ratio: eps-dominated branch of blocks.*.layers.*.moe.norm.weight`.
One site: `LatentMoE.norm = RMSNorm(route(scores, values, k, normalize=True))` (`experiments/models/kimi.py:160-170`),
whose input the engine reads at `forward route: granularity^(-1/2)`.

## Why it is unlocated (read from code; not run, see Limits)

`solve._eps_crossovers` (`solve.py:9635`) places a crossover only where the divisor input's `declared_base` is EXACT or
AT_LEAST. `defn.init.base_value` (`defn/init.py:209`) has no case for a route's term: `_pool` requires a softmax
(`softmax_parts`), and `queries.base_value` reads only activations and radial statistics. The route's base is None, the
moment's side is UNIT, `Crossover.crossover` is None, and `PastCrossover.__str__` prints "an underived ratio".

## Derivation

Notation: N members, k selected (set S, the k largest scores plus the detached bias), weights
w_e = s_e / Σ_{S} s (normalised) or s_e (not), values v_e ∈ R^m, out = c Σ_S w_e v_e, V² = E v_{e,i}².
Kimi: N = N0 g, k = k0 g, ff = m/g, v_e = W_out,e h_e.

| # | Statement | Status |
|---|---|---|
| S1 | If, given the scores, member values are zero-mean and pairwise uncorrelated across members (a member-private fresh map, or member-private sign-symmetric hiddens), E out_i² = c² E[Σ_S w_e² · v_{e,i}²]; with members exchangeable and values independent of the scores given the input, = c² V² E Σ_S w_e². | exact (finite N, k, width) |
| S2 | Normalised, Σ_S w = 1: 1/k ≤ Σ_S w² ≤ 1 (Cauchy-Schwarz; no law of the scores). So E out² ≥ c² V²/k at every build: an AT_LEAST base V/√k that moves at order k^-1 exactly. | exact |
| S3 | k Σ_S w² → κ(a, ρ) = E[s² \| l > t] / E[s \| l > t]², t = ρ Φ⁻¹(1 − a), a = k/N, logits l ~ N(0, ρ²) i.i.d. across members (router a fresh Gaussian map); corrections O(1/k). κ(½, 1) = 1.0281. | model (Gaussian logits, large k) |
| S4 | The eps-free branch ends where E out² = eps: g* = M(1) κ(g*) / (κ(1) eps) ≥ c² V² / (k0 eps). The bound's location is conservative (the branch holds at least to it) because S2 holds at every g, not only at the base. | exact given V |
| S5 | Members N alone (k fixed): order 0; k Σ w² ∈ [1, κ] and → 1 as N grows (the top scores bunch). No crossover along it. | exact bound; limit model |
| S6 | Member width ff: V² = σ_out² ff q_h, q_h the hidden's second moment, independent of ff (entries i.i.d. given the input). At fan-in init (σ_out² = c²/ff, the engine's `w_out` σ = g^½ n^-½) V² is ff-free: granularity enters only through k. | exact |
| S7 | Exposure B·a/N does not enter the base moment: it is a per-position init statistic. It enters only the trained change (each member's step clock), which `_eps_crossovers` already leaves outside ("read at init"). | exact at init; training stated |
| S8 | Unnormalised weights (MSSP): E out² = c² V² E Σ_S s² grows as k^+1; ≥ c² V² k/4 for sign-symmetric logits (E s² ≥ (E s)² = ¼, the top-k dominating). The moment moves away from eps: an onset, not this refusal. | bound: model |
| S9 | q_h for SiTU (two-input) is E f(a)² E g(b)² by quadrature under Gaussian pre-activations; measured 0.323 at unit input RMS. | model |

Numbers (m = 64, N0 = 4, k0 = 2, ρ = 1, c = 1): moment 0.1654, 0.0825, 0.0422, 0.0208, 0.0104 at g = 1..16, fitted
order −0.996; S1 within 4 SE at each; float32 default eps gives g* ≥ 1.36e6 against g ≤ 64.

## Check and controls

S1, S2 per g; S3 gap falling with k (3.3e-3, 1.4e-3, 5e-4); S4 with eps planted at g = 4 (met there, bound's location
3.89 ≤ 4); S5. Negative controls, both rejected by the same S1 test: every member map tied (0.327 against 0.021) and
unnormalised weights (2.40 against 0.021). Tying `W_out` alone is correctly *not* a violation (private hiddens
decorrelate), which fixed S1's premise as stated above.

## Claim (tensor_engine/claims form)

```python
ROUTED_BASE_LOWER = Claim(
    name="routed_base_lower",
    bounds=Bounds.LOWER,
    conditional_on=("the step around the proved inequality, not formalised: member values zero-mean and pairwise "
                    "uncorrelated across members given the scores, so E[out^2 | scores] = sum_S w_e^2 E v_e^2",),
    used_by="the route primitive's base value (`defn.init.base_value`): a lower bound on its output's RMS at init",
    statement=("For weights over k selected members summing to 1, sum_S w_e^2 >= 1/k: a normalised route's output "
               "moment is at least its values' over k."),
    terms=(),
    lean_identity="""
∀ (k : ℕ) (w : Fin k → ℝ), 0 < k → ∑ j, w j = 1 → 1 / (k : ℝ) ≤ ∑ j, w j ^ 2
""",
)
```

## Code location and the refusal replaced

- `tensor_engine/defn/init.py::base_value`: one case for the selection sum's term (`primitives/route.py:187`,
  `normalize`, route eps 0): `Base(c · v.value / sqrt(k_base), AT_LEAST)` where the values' base `v` is EXACT or
  AT_LEAST and the member dim is in `v.centred` (S1's premise, already what `centred` means); k_base from
  `selection_count(op)`. No change to `_eps_crossovers`: it then places the crossover itself.
- Replaces: `PastCrossover.at = None` on `moe.norm` along granularity, i.e. "an underived ratio" becomes a located
  `~1.4e+06x`-style ratio (4,800 cells), and `excludes` stops refusing builds short of it without
  `validate.divisor_rows` evidence.

## Limits

- The verified core is not built in this session (`core.available()` False; `base_value` then returns None for every
  op), so the cause above is from reading the code and the new location was not produced by the engine.
- The route rule needs the values' base. `values = grouped_linear(situ(...), w_out)`; whether the two-input SiTU has a
  base value today was not confirmed. If not, S9 is a second missing rule and the cells stay unlocated until it lands.
- S3 is not needed for the location; it only says how slack the bound is (2.8% here).
