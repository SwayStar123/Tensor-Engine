# Blind differential — dense modern decoder, Muon vs hand

**Bottom line: no coefficient bug found for the requested hybrid.** With free residual scales the solver picks 1/L for both writes. Across 14 stored groups × 5 fields the only two differences from the main hand table are the Adam ε entries of q_norm and k_norm. The engine is right for its stated first-step criterion; the hand's separately predicted initial scale agrees exactly. The imposed 1/√L sensitivity case has a real, reported trade-off, not the same clean result.

## What was actually compared

Checkout `c75872cfbf3b8e52011a9d0abf264aab9b899aae`, `/home/user/venv`, existing native core. [Frozen hand](llama_muon_hand.md) SHA-256 before deriving: `70fb256ccd9f9aae18f9b1a36ea62ba99d75d84a672831b8c825847991ad0f6b`. No case tests, goldens, training or fitting. Model: `deep_transformer(modern=True)` from `tensor_engine/model_zoo/models.py:77ff`, default growing head count, fixed head size, QK gains shared over heads, untied, two pre-norm writes, final RMSNorm. This is the shipped structural graph, not a claim about a particular causal mask or checkpoint.

* **Routing matters.** `MUON` is a Chain of Orthogonal; `Chain._unresolved` selects on matrix vs vector, not embedding vs hidden (`calculus.py:2311ff,3446ff,3601`). The [bare control](llama_muon_repro/llama_muon_bare_free.txt) actually says `embed muon`, `unembed muon`, gains Adam. I used an explicit `Assignment` for Adam on both token matrices; all five gains get Adam through Muon's vector rule. The seven projections use raw five-step Newton–Schulz with momentum, not Moonlight RMS matching. Default `parameterize` gauge MultiplierFree, no TrainingScale or DecayRun.
* **Rank matters even when powers agree.** [Hybrid with shipped MUON](llama_muon_repro/llama_muon_hybrid_free.txt) states `full_rank_gradient` because the symbolic builder supplies no numeric base counts to infer it. Fixed tokens/step bound rank by the number of outer products, so that premise cannot describe the blind asymptote. Also the stated saturated branch is finite-range for diverging flat rank at fixed iteration count: normalized squared singular values sum to at most 1, hence at most δ⁻² can exceed fixed δ. I re-derived with `Chain(Orthogonal(rank=ExactRank(Mono())))`, a **fixed exponent, unspecified constant rank**, not necessarily one (`assumptions.py:84ff`; bare `rank=Mono()` means exactly one, `calculus.py:1736ff`). This is the [primary log](llama_muon_repro/llama_muon_hybrid_free_fixed.txt); the coefficient table is identical to shipped MUON in the hybrid and to [explicit 1/L](llama_muon_repro/llama_muon_hybrid_-1.txt). No rank-dependent mismatch. The default's full-rank premise is a limitation, not evidence that the actual fixed-batch gradient has full rank.
* Primary run: `issues=[]`, `unsettled=()`, `lazy={}`, `degenerate={}`, `unmet()={}`. These checks are not a proof of the premises. I checked `format_stated(d.stated)` and the groups' `Rule.assumes`; see primary log lines 35–110 and the per-parameter lists after line 114.

## Main table — free scale vs hand α = 1

Each tuple is **(init std or deterministic gain magnitude, forward parameter multiplier, LR, optimizer ε, weight decay λ)**. Monomials encode the exponent pair directly: 1 = (0,0), n^p L^q = (p,q); omitted powers zero. Abbreviations **s = n⁻¹ᐟ²**, **u = n⁻¹**, **r = L⁻¹**. A gain's “init std” in the engine display is its scale, not a random draw (`primitives/norm.py:651–652`). λ is inside η times the decoupled update, not L2 in the gradient.

| Group | Hand | Engine | Verdict | Reason |
|---|---|---|---|---|
| embed | (1,1,1,u,1) | (1,1,1,u,1) | Match | One active column; skip gradient u. |
| ln_attn | (1,1,1,ru,1) | (1,1,1,ru,1) | Match | Per-channel gain; one branch adjoint r. |
| W_q | (s,1,1,r,1) | (s,1,1,r,1) | Match | Fixed-size head Jacobian; one full projection. |
| W_k | (s,1,1,r,1) | (s,1,1,r,1) | Match | As Q; no growing KV repetition. |
| W_v | (s,1,1,r,1) | (s,1,1,r,1) | Match | Fixed number of keys; no length power. |
| q_norm | (1,1,1,r,1); initial ε=rs | (1,1,1,rs,1) | Different ε target | Shared-head sum: initial CLT, trained upper bound coherent. |
| k_norm | (1,1,1,r,1); initial ε=rs | (1,1,1,rs,1) | Different ε target | Same reduction and onset policy. |
| W_o | (s,1,1,r,1) | (s,1,1,r,1) | Match | Merged fan scales as n, spectral step. |
| ln_mlp | (1,1,1,ru,1) | (1,1,1,ru,1) | Match | Per-coordinate, not broadcast over heads. |
| W_gate | (s,1,1,r,1) | (s,1,1,r,1) | Match | Unit preactivation and SiLU derivative scale. |
| W_up | (s,1,1,r,1) | (s,1,1,r,1) | Match | Other gate factor is unit scale. |
| W_down | (s,1,1,r,1) | (s,1,1,r,1) | Match | Fixed expansion ratio; same Muon aspect power. |
| ln_f | (1,1,1,u,1) | (1,1,1,u,1) | Match | Outside stack, backprop through readout entries u. |
| unembed | (u,1,u,1,n) | (u,1,u,1,n) | Match | Aligned logit move sums n; raw gradient order 1; ηλ constant. |
| res_attn, res_mlp | forward r each | forward r each | Match | Aligned trained writes; maximal non-vanishing local changes. |
| scores | forward 1 | forward 1 | Match | Contracted dimension d fixed. |

The primary log's `depth coherence policy` and `trained depth coherence` distinguish initial orthogonality from a positive aggregate Gram ratio for learned writes at the horizon, not guaranteed alignment every step. With coherent learned writes and order-one local motion, Lr = 1. `grown-map near identity` is an additional transport condition. `readout coherence, generic constants` is needed for maximality of the initial readout. For Muon, the relevant premises are `orthogonal_flat_spectrum`, `orthogonal saturated Newton-Schulz branch`, `orthogonal input-covariance capture`, `row-space share` and `attained step magnitude`. With fixed active rank and a nonvanishing captured input fraction, a unit spectral step sends a length-√n vector to length Θ(√n); an entrywise Adam alignment estimate would be wrong. The Frobenius denominator scales as √(n·n)·ru = r. These premises are stronger than knowing just the tensor shapes.

### Why the two ε entries differ

In the primary output both gains report **grad = L⁻¹, eps grad = L⁻¹ n⁻¹ᐟ²**. No disagreement about the order the engine allows after learning. For a shared gain, g = (r/n) Σ over H=Θ(n) head contributions of unit scale. Under the initial `uncorrelated copy gradients` reading, the leading mean vanishes and the RMS is rs. Equivalently a random independent readout row of std u sees a gain tangent of length Θ(r√n). CE's initial derivative approaches a constant for fixed labels and small logits; the engine explicitly qualifies the omitted readout dependence. Independence by itself would not imply a nonzero LLN limit. In training a nonzero per-head mean could give r, but `broadcast gradient mean at q_norm/k_norm` gives only an upper bound; `one-sided gradient coefficients` and `attainment step undetermined` qualify it.

The deciding rule is **the smallest relevant gradient scale**, not the largest (`solve.py:4164–4187,4210ff`, `eps-damped onset`, `eps below the trained gradient`). At Adam step one, normalized magnitude is |g|/(|g|+ε). My main ε∼r gives Θ(s) instead of order one for g∼rs; using rs keeps the first step active. Conversely with g∼r later the engine's ε share falls as s. **Engine correct for avoiding asymptotic suppression at onset; my main choice would be an error for that objective**, but matches a different target, comparable trained damping if a nonzero mean develops. Neither choice holds both fractions fixed. No need to assume the trained bound is attained.

### Bare-MUON control

Only the two token matrices change versus the free hybrid. With bare Muon, embed gives (1,1,n^½,s,s), unembed (u,1,s,n^½,n^½). For embed a unit polar direction sends a fixed-size one-hot to length Θ(1), so reaching Θ(√n) requires LR √n; its gradient Frobenius norm is √n·u. The head reverses the aspect ratio and has unit gradient entries, exactly the hand's optional Muon-head row. λ is inverse LR. These are correct for a different optimizer split, not Adam rules or a gauge discrepancy.

## Depth sensitivity — imposed α = 1/2

[Free init](llama_muon_repro/llama_muon_hybrid_-0.5_fixed.txt) vs [init held independent of depth](llama_muon_repro/llama_muon_hybrid_-0.5_fixed_held.txt), both fixed-rank exponents. Same tuple order, s and u as above; **h = L⁻¹ᐟ², b = L⁻¹ᐟ⁴, b² = h**. Both residual factors h imposed; score multiplier 1. This is a separate stress test, not the free-scale answer.

| Group | Hand α=1/2 | Engine free init | Engine held init | Verdict and reason |
|---|---|---|---|---|
| embed, ln_f | (1,1,1,u,1) | (1,1,1,u,1) | (1,1,1,u,1) | Match; outside. |
| unembed | (u,1,u,1,n) | (u,1,u,1,n) | (u,1,u,1,n) | Match; outside. |
| ln_attn, ln_mlp | (1,1,h,hu,1) | (1,1,h,hu,1/h) | (1,1,h,hu,1/h) | Only λ: horizon vs local balance. |
| W_v, W_o, W_gate, W_up, W_down | (s,1,h,h,1) | (s,1,h,h,1/h) | (s,1,h,h,1/h) | Only λ: same distinction. |
| W_q, W_k | (s,1,h,h,1) | (s,1,1,h²,1) | (s,1,h,h,1/h) | Free init exchanges score size for projection LR; held init agrees except horizon λ. |
| q_norm, k_norm | (1,1,h,h,1); initial ε=hs | (b,1,b,hbs,1/b) | (1,1,h,hs,1/h) | Free gains shrink; onset vs trained ε and horizon λ in both. |

**Free init versus the hand constraint.** The engine tries non-laziness and nondegeneracy jointly; if infeasible it keeps its upstream-first stable solution and reports violations (`assumptions.py:2737ff`, `solve.py:1–47`). Here `d.unmet()['conflict']` names ln_attn → W_v → attention → W_o and the imposed write. The imposed factor keeps the unscaled initial branch at unit order (`primitives/residual.py:256`, `solve.py:2091ff`). An order-one *relative* gain change through that path would produce an order-one branch change, too large for L coherent writes of size h. Some own changes must be lazy. The hand explicitly allows this.

With the projection changes maximized upstream, Q and K can change at order one if the product of their gains is h. The symmetric solution gives b each. Scores and their changes then scale as b²=h; softmax over fixed keys tends to uniform, with an order-one Jacobian on nonconstant directions. Each projection adjoint picks up both gains, giving Muon ε = h b²; each gain adjoint picks up only the other gain, giving initial Adam ε = h b s. Gain LR b moves its output by its own size. This balances the write budget, but **violates the hand's order-one score assumption**, explicitly reported in `issues` and `unmet()` (logs lines 3 and 112). Holding init fixed removes the score degeneration and restores hand LRs and initial ε, though `unmet()` still reports non-laziness conflicts. The hand is preferable if nonvanishing attention logits are required; the engine does not promise to prioritize that one requirement when the pair is infeasible. Not an unreported scaling error.

**Decay.** The engine uses the PyTorch-style shrink factor 1−ηλ. With no declared run its default keeps ηλ constant (`calculus.py:308ff`, `parameterization.py:472ff`, `decay_reading.py:1–38`; see `decay step stationarity`, `decay equilibrium`, and for subunit shares `decay box`, `decay horizon` in the rule premises). Thus η=h gives λ=1/h and η=b gives λ=1/b. The hand keeps local decay-induced motion comparable to data motion on unit-size features, ηλ=h. Different objectives, not a sign error. There is a limitation: for a unit-size initial W_o with nonzero base decay, horizon shrinkage moves its unscaled output by order one, √L times the h data step. The stated `grown update operator: decay` condition that decay fit the tested gain cannot simply be presumed there. The engine flags that very scale gap; do not infer a uniform local step bound for decayed weights in this regime. This caveat does not arise from depth at α=1.

## Minimal reproduction

From the checkout in the given venv, one Python process, no training or pytest:

```python
from tensor_engine import ADAM, MUON, Assignment, derive_for, parameterize, format_table
from tensor_engine.model_zoo.models import deep_transformer

opt = Assignment([(lambda p, g: p.name in ("embed", "unembed"), ADAM, None),
                  (lambda p, g: True, MUON, None)], "hybrid")
d = derive_for(deep_transformer(modern=True), opt)
print(d.factors, d.issues, d.unmet())
print(format_table(parameterize(d, opt)))
print(d.params["q_norm"].grad, d.params["q_norm"].eps_gradient)
```

For the fixed-rank version substitute `Chain(Orthogonal(rank=ExactRank(Mono())))` for MUON (ExactRank from `tensor_engine.assumptions`). [Serial runner and raw logs](llama_muon_repro/llama_muon_run.py) include both. E.g.:

```sh
cd /home/user/Tensor-Engine
PYTHONPATH="$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/user/venv/bin/python -B /home/user/blind/llama_muon_repro/llama_muon_run.py hybrid/free/fixed
```

Other arguments: `hybrid/free`, `bare/free`, `hybrid/-1`, `hybrid/-0.5/fixed`, `hybrid/-0.5/fixed/held`. No failing bug reproducer: the minimal example reproduces the apparent ε discrepancy and its two distinct gradient readings.
