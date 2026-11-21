# ENGINE_RULE: the shipped depth rule at its two ends, checked by calls on origin/cl-train-v43 (1d72aaf)

Detached worktree `<scratchpad>/r2/wt43`,
untouched (`git status` clean). Every exponent below is the output of a call made in that worktree, not a reading of
goldens. Installed for it: `scipy`, `highspy==1.15.1`, `filelock`, `mpmath`, `pytest-xdist`.
Training and measurement were stopped on the coordinator's instruction; what had already finished is in section 6,
marked as not findings-grade.

## 1. Per-coefficient depth exponents at the two ends

Calls (both give the same numbers):

```python
from tensor_engine import ADAM, SGD, Assumptions, Coherence, RunCoherence, depth_factors, derive_for, parameterize
from tensor_engine.model_zoo.models import deep_transformer, prenorm_mlp_stack
d = derive_for(graph(), opt)                                         # default ALIGNED
law = depth_factors(d, opt, 4, 64, RunCoherence(0, 0))               # .factors[(name, field)].independent / .coherent
d_end = derive_for(graph(), opt, Assumptions(depth_coherence=how))   # how = Coherence.INDEPENDENT | ALIGNED
parameterize(d_end, opt)                                             # Rule per parameter; d_end.factors for op multipliers
```

Graphs: `model_zoo.models.prenorm_mlp_stack()` (`tensor_engine/model_zoo/models.py:378`: `W_e`, L blocks of RMS norm
`ln` -> `W_a` -> relu -> `W_b`, residual `res` with a derived factor, norm `ln_f`, `W_out`; no biases, no gains) and
`deep_transformer()`. No fx trace was used. Gauge: `MultiplierFree()`.

Depth exponents as (e_ind, e_coh). Entries not listed are (0, 0).

| Graph, optimizer | residual op multiplier | hidden lr | hidden eps | hidden weight_decay | init_std, multiplier | embedding, readout rows |
|---|---|---|---|---|---|---|
| prenorm_mlp_stack, ADAM | `res`: (-1/2, -1) | `W_a`, `W_b`: (0, 0) | (-1/2, -1) | (0, 0) | (0, 0) | `W_e`, `W_out`: all (0, 0) |
| prenorm_mlp_stack, SGD | `res`: (-1/2, -1) | (1/2, 1) | none (no eps) | (-1/2, -1) | (0, 0) | all (0, 0) |
| deep_transformer, ADAM | `res_attn`, `res_mlp`: (-1/2, -1); `scores`: (0, 0) | `W_q W_k W_v W_o W_up W_down`, `ln_attn ln_mlp q_norm k_norm`: (0, 0) | all ten: (-1/2, -1) | (0, 0) | (0, 0) | `embed`, `ln_f`, `unembed`: all (0, 0) |
| deep_transformer, SGD | same as ADAM | all ten: (1/2, 1) | none | all ten: (-1/2, -1) | (0, 0) | all (0, 0) |

In every case `law.undetermined == ()`, `law.issues == ()`, and
`law.rests_on` names are `['depth-free stream makeup', 'run depth coherence', 'grown response unchecked']`.
At L0 = 4 -> L = 64 the `res` factor has `ratio = 0.25` at `RunCoherence(0, 0)` and `bounds = (0.0625, 0.25)`.

Full rules (width and depth; `n` width, `L` depth) from `parameterize` at each end, prenorm_mlp_stack, ADAM:

| | init_std | multiplier | lr | eps (INDEPENDENT / ALIGNED) | weight_decay |
|---|---|---|---|---|---|
| `W_e` | 1 | 1 | 1 | n^-1 / n^-1 | 1 |
| `W_a`, `W_b` | n^-1/2 | 1 | n^-1 | L^-1/2 n^-1 / L^-1 n^-1 | n |
| `W_out` | n^-1 | 1 | n^-1 | 1 / 1 | n |
| `res` (op multiplier) | L^-1/2 / L^-1 | | | | |

SGD, same graph: `W_a`, `W_b` lr L^1/2 / L (no width factor), weight_decay L^-1/2 / L^-1; `W_e` lr n, wd n^-1;
`W_out` lr n^-1, wd n. deep_transformer: hidden matrices as `W_a`; `q_norm`, `k_norm` eps L^-1/2 n^-1/2 / L^-1 n^-1/2;
gains `ln_attn`, `ln_mlp` lr 1 (ADAM), L^1/2 n / L n (SGD).

With the embedding and readout frozen (`graph.freeze("W_e", "W_out")`) the ADAM rows of `W_a`, `W_b`, `res` are
unchanged at both ends (called). With a zero-init `W_b` likewise (its init_std is None).

Where each number is produced:

| What | Where (v43) |
|---|---|
| the end's derivation: `derive(source, replace(assumptions, depth_coherence=how), ...)` | `tensor_engine/depth_law.py:110-117` (`_solution`) |
| rule exponents per (parameter, field) over `PRODUCT_COEFFICIENTS` | `tensor_engine/depth_law.py:121-122`, `tensor_engine/parameterization.py:120, 190` |
| op-multiplier exponents from `d.factors` | `tensor_engine/depth_law.py:123` |
| the five derivations (ALIGNED, INDEPENDENT, betas 1/4, 1/2, 3/4) and the affinity check | `tensor_engine/depth_law.py:145-158` |
| `DepthFactor(e_ind, e_coh, None, bounds)`, then `ratio` at the asserted rho | `tensor_engine/depth_law.py:160-166` |
| the factor's formula L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind) | `tensor_engine/depth_law.py:88-90` (`DepthFactor.at`) |
| refusal unless the user's derivation is ALIGNED | `tensor_engine/depth_law.py:140-141` |
| the blocks' sum the factor inverts | `tensor_engine/rules.py:239` (`sum_gains`), `:273` (`depth_coherence`) |
| executed branch factor: `m.value(shape.ratios)` times the op's `base_factor` attribute | `tensor_engine/torch_model.py:162-164, 463-471` |
| executed lr, eps, weight decay: base value times `rule.<field>.value(ratios)` | `tensor_engine/torch_bridge.py:71, 92, 94` |
| executed init std: `base_std x init_std.value(ratios)`, base std 1/sqrt(base fan-in) unless overridden | `tensor_engine/primitives/base.py:1573-1584`, `primitives/linear.py:633-638`, `torch_model.py:243-247` |

So "law E" (hidden lr depth-free; branch factor and eps carry (-1/2, -1)) is what the shipped code derives for both
graphs under ADAM. Under SGD the stored lr is not depth-free: it carries (1/2, 1).

## 2. What the engine predicts at the INDEPENDENT end

It predicts coefficients, plus the premises they rest on. It never outputs a stream norm or a makeup. The makeup
enters only as the premise `DEPTH_FREE_MAKEUP`, which every `DepthLaw` carries (`tensor_engine/depth_law.py:173`).

Two routes reach the end, with different premises:

- `derive_for(graph, ADAM, Assumptions(depth_coherence=Coherence.INDEPENDENT))`: `d.stated` contains
  `depth coherence policy` and `asserted depth coherence`, and not `trained depth coherence` (called on both graphs,
  both optimizers). The user asserts the reading.
- `depth_factors(d_aligned, ADAM, L0, L, RunCoherence(0, g))`: `rests_on` is `DEPTH_FREE_MAKEUP`,
  `RUN_DEPTH_COHERENCE`, plus the ends' extra premises (`grown response unchecked` here). `ASSERTED_DEPTH_COHERENCE`
  is filtered out (`tensor_engine/depth_law.py:168-170`) and the user's `TRAINED_DEPTH_COHERENCE` is replaced (`tensor_engine/depth_law.py:98-99`).

`RunCoherence(0, g)`: `at(depth, base)` is `0 * (depth / base)^-g = 0.0` for every g >= 0, so the factor is the pure
independent exponent whatever the drift. Called: `res` ratio 0.25 = (64 / 4)^-1/2 at g = 0, 1/2 and 1.
`RunCoherence(rho, g)` with g < 0 raises `ValueError: drift = -1/10 is negative` (`tensor_engine/depth_law.py:65-66`, called).
With `coherence=None` the ratio is None and only `bounds` are returned.

The premises, verbatim.

`tensor_engine/depth_law.py:28-38`:
```
28: RUN_DEPTH_COHERENCE = Stated(
29:     "run depth coherence",
30:     "On the target run, at its tuning horizon T, the blocks' accumulated writes U_l (each depth unit's whole write, "
31:     "init writes included, in the stream metric before the final norm) have the Gram ratio rho_T: Q_T = "
32:     "sum_l ||U_l||^2 (1 + (L - 1) rho_T), with sum_l ||U_l||^2 proportional to L: each unit's write norm per unit "
33:     "factor, over the trained embedding norm, depth-free, read at the tuned factor (the factor is exactly "
34:     "c* = s* ||E_T|| / (d~ Q_T^1/2), d~ the raw per-unit-factor write RMS). rho_T is that ratio, not a mean pair cosine and not a per-step "
35:     "coherence; it depends on T and is never reused along the duration axis. Along depth rho_T(L) = rho_0 (L / L0)^-g, "
36:     "with (rho_0, g) asserted and assumed equal on the base run (L0 its depth); the sum's asymptotic exponent is "
37:     "max(1/2, 1 - g/2). It replaces `trained depth coherence` (the L >> L* limit) in the law's report. A property of "
38:     "the run, not of the graph: supplied, never derived.")
```
`tensor_engine/depth_law.py:40-47`:
```
40: DEPTH_FREE_MAKEUP = Stated(
41:     "depth-free stream makeup",
42:     "At the tuned branch factor and the tuning horizon, the trained stream's makeup (norm of the branch part, init and "
43:     "accumulated writes, over the embedding part of the stream the final norm reads) is the same at every depth. Under "
44:     "normed reads and a scale-invariant step the factor is then Q_T^-1/2 exactly. It is not implied by rho_T or any "
45:     "Gram of the writes, and fails in solvable models, pre-norm stacks with a normed read in every block under Adam "
46:     "included: at one Gram the task sets the factor (L^-1/2 or L^0). A property of the trained run: supplied, never "
47:     "derived.")
```
`tensor_engine/assumptions.py:923-931`:
```
923: TRAINED_DEPTH_COHERENCE = Stated(
924:     "trained depth coherence",
925:     "For each residual stream, at the tuning horizon T, the blocks' accumulated writes U_l (each depth unit's whole "
926:     "write, init writes included, in the stream metric before the final norm) have a Gram ratio rho_T (Q_T = "
927:     "sum_l ||U_l||^2 (1 + (L - 1) rho_T)) bounded below uniformly in L. Then L of them add as L and alpha + gamma = 1 "
928:     "(alpha = 1 at gamma = 0), the gradients their transposed grown maps carry back alike; the coherent sum is also a "
929:     "proven upper bound whatever rho_T (claims.RESIDUAL_DEPTH_SUMS (2)). This is the L >> L* asymptote, "
930:     "L* = (1 - rho_T) / rho_T, which init, graph and optimizer do not determine; at a run-asserted rho_T the "
931:     "finite-depth factor is `depth_law`'s. A per-step coherence of the updates is a different quantity.")
```
`tensor_engine/assumptions.py:933-937`:
```
933: ASSERTED_DEPTH_COHERENCE = Stated(
934:     "asserted depth coherence",
935:     "The user asserts the blocks' update-built changes add over depth as `Assumptions.depth_coherence` reads them "
936:     "(independent, or a Gram ratio ~ L^-beta: L of them add as L^(1 - beta/2)) in place of `trained depth "
937:     "coherence`; the coherent sum's proven upper bound no longer covers the reading.")
```
`Assumptions.depth_coherence` (`tensor_engine/assumptions.py:2063-2066`, field at `:2153`, default `Coherence.ALIGNED`):
```
2063:     depth_coherence: how the blocks' update-built per-step changes add over the L blocks of a stream, the derivation's
2064:         per-step sum standing for the horizon writes' Gram sum (`DEPTH_COHERENCE`): ALIGNED (default: a Gram ratio
2065:         bounded below, `TRAINED_DEPTH_COHERENCE`, L terms add as L), or a user-stated beta in [0, 1] (a Gram ratio
2066:         ~ L^-beta: the sum is L^(1 - beta/2); 1 is INDEPENDENT).
```

Reading these against the user's question "is the rho = 0 end a rule the engine ships":
- It is shipped as an asserted reading and as the lower limit `DepthFactor.bounds[0]`, never as the default.
- `DEPTH_FREE_MAKEUP` already says it "is not implied by rho_T or any Gram of the writes, and fails in solvable
  models, pre-norm stacks with a normed read in every block under Adam included".
- Nothing in the text says that rho = 0 is inconsistent with a depth-free hidden lr under a scale-invariant step.

## 3. Mapping to TP VI's (alpha, gamma)

All quotes are from `docs/papers/tp6.md` on v43 (the repo's source-anchored transcription; I did not read the TeX).

```
11: - **Architecture.** Residual network with *block depth 1* (each residual branch is one biasless perceptron layer): $x^0=U\xi$, $x^l=x^{l-1}+L^{-\alpha}\,\mathrm{MS}(\phi(h^l))$, $h^l=W^lx^{l-1}$, $f=V^\top x^L$, with $\mathrm{MS}$ = mean subtraction. Linear section uses $\phi=$ identity, no MS. [tex: main.tex:525-531, 217-223, 309-313]
16: - **Proved vs not.** Section 7 results are stated as *claims*; Appendix F gives "heuristic proofs that can be made rigorous under non-trivial technical conditions"; they are proved rigorously only in the *linear SGD* setting (Appendix D, and convergence of Γ, C for $L=2^k$ in Appendix C). [tex: main.tex:596, 1948-1957, 1651-1653] The nonlinear Depth-μP limit is "Claim E.1" with no proof (heuristic justification only). [tex: main.tex:1787]
80: 
81: | | Branch Multiplier | Learning Rate |
82: |---|---|---|
83: | Standard | 1 | ? (tuned) |
84: | Depth-μP (SGD) | $a/\sqrt{\mathrm{depth}}$ | $\eta$ |
101: - Branch multiplier $L^{-\alpha}$; hidden-weight learning rate $\eta n^{-1}L^{-\gamma}$ with gradients multiplied by $nL^\delta$ before $Q^l_t$; hidden init $\mathcal N(0,n^{-1})$ ($\Theta(1)$ in $L$); input/output layers: μP (Table 2), constant in $L$. Footnote: "the effective learning rate is proportional to $L^{-\gamma}$ for Adam and $L^{\alpha-\gamma}$ for SGD if the network is stable at initialization." [tex: main.tex:170]
102: - Parametrizations named in the paper: Depth-μP $(\alpha,\gamma)=(\tfrac12,\tfrac12)$; "ODE parametrization" / "$1/L$ scaling" / "$1/L$ branches" $(\alpha,\gamma)=(1,0)$; "scaling only the blocks" $(\alpha,\gamma)=(\tfrac12,0)$; "SP without any scaling" $(\alpha,\gamma)=(0,0)$; "SP with LR scaled by $L^{-1}$": $(\alpha,\gamma)=(0,1)$ (see 9a). [tex: main.tex:476, 941, 944-945, 923]
103: - Phase diagram (Figure 1, image `fig/bd1_phase_diagram.png`, not transcribed; caption: "Behaviors of scaling strategies with a branch multiplier $L^{-\alpha}$ and parameter update proportional to $L^{-\gamma}$") summarised in text: [tex: main.tex:170-181]
104:   - $\alpha\ge\tfrac12$ required to stabilize at initialization;
105:   - $\alpha+\gamma<1$: unstable during training; $\alpha+\gamma>1$: trivial;
109: - Block depth $k$ (Section 9) [tex: main.tex:775-777]: $x^l=x^{l-1}+\frac a{\sqrt L}\,g^l(x^{l-1};W^{l1},\dots,W^{lk})$, Θ(1) init scale, Θ(1/√L) learning rate — "what we call Depth-μP in the block depth 1 case, but we shall not use this name in the general block depth case because this parametrization is no longer optimal".
110: - Experiment parametrization (Section 10.2) [tex: main.tex:932-941]: $x^l=x^{l-1}+a\times L^{-\alpha}\,\mathrm{MS}(\phi(W^lx^{l-1}))$; $W^l\leftarrow W^l-\eta\times n^{-1}L^{-\gamma}Q^l_t(nL^\delta g_0,\dots,nL^\delta g_t)$; $\eta$ and $a$ are the hyperparameters; "base depth 8, meaning that we replace $L$ by $L/8$ in the parametrization above".
111: - **Adam ε, weight decay, batch/duration factors:** None in the source (ε appears only inside the Adam formula, eq. at main.tex:496; its scaling with depth is not discussed).
145: (Statements are "claims"; heuristic proofs in Appendix F; rigorous proofs for the linear SGD case in Appendix D.)
146: - **Claim 7.1 (`clm:stability_init`)** [tex: main.tex:649-651]: A parametrization is stable at initialization iff $\alpha\ge1/2$. (Paper: "not new", cf. [hayou21stable].)
147: - **Claim 7.2 (`clm:stable_non_trivial`)** [tex: main.tex:653-660]: Consider a parametrization that is stable at initialization. Then (separately): it is stable during training iff $\alpha+\gamma\ge1$; it is nontrivial iff $\alpha+\gamma\le1$. Therefore stable and nontrivial iff $\alpha+\gamma=1$.
```
Line 165 (Appendix F): "Claim 7.2: weight updates of order $L^{-\alpha-\gamma}$ and feature updates involve no more
than $L$ terms, so $\alpha+\gamma>1$ ⇒ $f_t\to f_0$ (trivial), $\alpha+\gamma=1$ nontrivial."
Line 161 (linear case): "$\mathring f_1=...=\Theta(L^{1-\alpha-\gamma})$ ⇒ Claim 7.2."
Line 205: "**LayerNorm** [tex: main.tex:957-966] Abs nonlinearity, preLN applied to $x^{l-1}$ before $W^l$, MS kept
after φ: Depth-μP still transfers LR; blocks-only scaling $(\tfrac12,0)$ shifts."

Is the engine's Adam independent end (1/2, 0)?

- Branch multiplier: engine L^-1/2, paper L^-alpha. alpha = 1/2. Exact.
- Learning rate: the paper's hidden lr is eta n^-1 L^-gamma, and its footnote (line 101) says the effective lr is
  L^-gamma for Adam. The engine's ADAM hidden lr is n^-1 L^0 at both ends. gamma = 0. Exact, including the width
  factor and the N(0, 1/n) hidden init.
- So yes: in the paper's conventions the engine's Adam independent end is (alpha, gamma) = (1/2, 0), which the paper
  names "scaling only the blocks" (line 102). The aligned end is (1, 0), its "ODE parametrization".
- Depth-muP under Adam is (1/2, 1/2): branch a/sqrt(L), lr eta/sqrt(L) (Table 1, lines 80-84). The engine's
  independent end is not Depth-muP.

Three differences that stay outside the mapping:
1. Adam eps. The paper has no eps rule (line 111). The engine's eps L^-1/2 n^-1 has no counterpart.
2. Architecture. The paper's class is block depth 1, `x + L^-alpha MS(phi(W x))`, mean subtraction and no
   normalisation (line 11). The engine graphs are pre-norm two-matrix blocks. Block depth k is treated only at
   branch a/sqrt(L) with lr Theta(1/sqrt(L)) (line 109). Pre-LN appears only in one experiment (line 205), where
   (1/2, 0) "shifts" (it does not transfer the lr).
3. SGD. The stored lr differs, but the paper's phase diagram is in "parameter update proportional to L^-gamma"
   (line 103) and its footnote gives the SGD effective lr as L^(alpha - gamma). The engine's SGD ends are lr L^1/2
   at alpha = 1/2 and lr L at alpha = 1. If the gradient scales as the branch factor, both have a depth-free
   update, i.e. gamma = 0 in the caption's sense, the same as Adam. I did not verify the gradient's depth scaling
   on the engine side, so this is a reading, not a checked fact. It matters for the referee's proposed negative
   control ("prenorm sgd does not carry the statement"): that control holds for the stored lr and may not hold for
   the update size.

What Claim 7.2 asserts and its status:
- Statement (line 147): given stability at init, a parametrization is stable during training iff alpha + gamma >= 1
  and nontrivial iff alpha + gamma <= 1. At (1/2, 0), alpha + gamma = 1/2 < 1: "unstable during training" (line 105).
- Status: a claim, not a theorem. Line 16: Section 7 results "are stated as *claims*"; Appendix F gives "heuristic
  proofs that can be made rigorous under non-trivial technical conditions"; "they are proved rigorously only in the
  *linear SGD* setting". Line 145 repeats it. The transcription's own gap list (line 230) says Claims 7.1-7.6 "are
  not proved for nonlinear networks".
- Scope: block depth 1, MS after the nonlinearity, no normalisation; SGD rigorously (linear), Adam by the heuristic
  and the Section 3 SignSGD computation.
- So "the engine's independent end under Adam is TP VI's (1/2, 0), unstable by Claim 7.2" is a correct attribution
  of the parametrization. It is not a proof for the engine's pre-norm two-matrix graphs. With a normed read
  "unstable" cannot mean a diverging output: the candidate meaning is a stream norm (makeup) growing with depth.

## 4. What the engine holds at runtime that could enter a crossover depth L*

L* = (1 - rho) / rho is the depth past which the two ends' factors separate (`TRAINED_DEPTH_COHERENCE` text). Round 1
has rho_1 as a function of the relative steps e_i and the squared init makeup A = L c^2 gamma^2 / q0. The engine holds:

| Quantity | Where it lives | Note |
|---|---|---|
| base lr per group | argument `base_lr` of `param_groups` (`torch_model.py:604`, `torch_bridge.py:71`): group lr = `base_lr * rule.lr.value(ratios)` | one scalar for all groups; per-group constants are the user's |
| lr exponents | `Rule.lr` (`parameterization.py:85-92`) | hidden n x n under ADAM: n^-1 L^0 |
| init std | `Rule.init_std` x base std: `primitives/base.py:1581-1584`; base std = `GraphModel(base_std=...)` override, else 1/sqrt(base fan-in) (`linear.py:633-638`); a traced model's is the sample std of the seed-0 draw (`frontend.py:1158-1160`) | hidden: n^-1/2 L^0 |
| multiplier | `Rule.multiplier`, `GraphModel.use_multiplier` (`torch_model.py:446-456`) | 1 under `MultiplierFree` |
| branch multiplier at the base depth | the residual op's `base_factor` attribute, default 1 (`torch_model.py:471`), times `derivation.factors[name].value(ratios)` (`:162-164`) | the base constant c_hat is 1 unless the frontend recorded one |
| base depth, depth ratio | `Shape.base_depth[stream]`, `Shape.ratios["depth"]` (`torch_model.py:64-88`) | L0 and L / L0 |
| base width | `Shape.base[dim]`, `Shape.ratios["width"]` | needed to turn stored lr and std into e |
| embedding scale q0 | `weight_std(W_e)` (`torch_model.py:298`) times the input's norm | the input norm is data, known only as a declared input law |
| eps | `base_eps * rule.eps.value(ratios)` (`torch_bridge.py:92`) | decides whether step 1 is sign-like |
| betas | `base_betas`, moved by `one_minus_beta1/2` (`torch_bridge.py:75`) | |
| B | `Graph.base_uses` (`graph.py:372, 586`: the trace example's batch x positions); `Shape.ratios["batch"]` | |
| T, duration | not a number the engine holds. `sde.TrainingScale` (`sde.py:333-350`) carries exponents along `tokens` / `batch` and an optional asserted `duration_exponent`; `parameter_schedules` (`sde.py:73`) returns exponents | a tuning horizon T would be a new input |
| activation constants (gamma^2 = E phi^2) | `constants.py` quadratures, `GraphModel.predicted_rms` (`torch_model.py:302`) | theory, not fitted |

The relative step. For a hidden matrix with fan-in n, stored std s = sigma / sqrt(n) and Adam lr = eta / n:
- derivation: init_std n^-1/2, lr n^-1 (section 1), so sigma and eta are width-free;
- one sign step is rank one per example, lr x sign(a) (x) sign(b), and moves a preactivation z = W v (v of unit RMS)
  by lr x sum_j |v_j| = eta sqrt(2/pi) for a Gaussian v, against z of size sigma;
- so the relative step is e = eta / sigma = sqrt(fan_in) x lr / s, in stored quantities. A multiplier cancels
  (it scales step and init alike). In engine inputs at width ratio 1: e = base_lr sqrt(n0) / base_std, and with the
  default base std 1/sqrt(n0): e = base_lr x n0.
- This is exact for the first Adam step only when eps << |gradient| (section 6: eps / median |g| about 1e-6 at
  base_eps 1e-8). `validate.BASE_EPS` is 1e-4.

Mapping used for the round-1 recursion `recursion(L, c, s1, s2, e1, e2, q0)` (`attention/mlp.py`), all read from the
built model (`oracle.py:mapping`): s_i = `model.weight_std(op) sqrt(n)`, e_i = group lr x n, c = `model.factor(res)`,
q0 = `weight_std(W_e)^2 |x|^2`; a frozen two-row `W_out` under cross entropy is the recursion's frozen scalar read
r = w_0 - w_1. Note the recursion's `e1, e2` are eta_i, not eta_i / sigma_i (they coincide at sigma = 1, the engine's
default).

## 5. Item-5 drafts (text only, not applied; the worktree is clean)

Full diff: `<scratchpad>/r2/ship/item5_drafts.patch`
(`diff -ru` of copies of the v43 files). Contents:

1. `RunCoherence` admits g < 0 (`tensor_engine/depth_law.py`): delete lines 65-66; the rho <= 1 guard in `at` (`:71-72`) stays and is
   what refuses a rising rho past 1; docstrings updated; the "max(1/2, 1 - g/2)" sentence restricted to g >= 0.
   Checked once by applying it temporarily and reverting: `tests/test_depth_law.py -k "drift or rising or rho_is"`
   gave `26 passed, 24 deselected in 164.55s`. New tests: the ratio at g = -1/10 equals the factor at each depth's
   own rho with the exponents the derivation solved; `RunCoherence(1/2, -1/2)` at L / L0 = 8 raises.
2. `RUN_DEPTH_COHERENCE`: "A property of the run and of the base constants, not of the graph" plus one sentence
   naming TP VI's (1/2, 0). The condition is worded on the law's own exponents ("every hidden lr has the same depth
   exponent at both ends"), not on an optimizer name.
3. `ASSERTED_DEPTH_COHERENCE` (`tensor_engine/assumptions.py:933`): one sentence with the same attribution and the one-step recursion,
   with "heuristic; block depth 1, no norm" and "exchange open" stated.
4. `tests/references.py`: a record `INDEPENDENT_END_UNDER_ADAM` after `DEPTH_COHERENCE_CLAIMS`, citing
   `tp6.md:101, 102, 105, 111, 147` and `complete_d_p.md:67, 122`, with a `KNOWN_DISAGREEMENTS` entry. No test reads
   it yet: `tests/test_depth.py:129-133` iterates `DEPTH_COHERENCE_CLAIMS` only, which is why it is a separate dict.
5. `tests/test_desiderata.py:1408-1418` docstring: "(Complete(d)P's side)" narrowed to the residual multiplier.
   `complete_d_p.md:122` on v43: "Hidden weights LR $m_L^{\alpha-1}$ ... For $\alpha=\tfrac12$: LR $m_L^{-1/2}$,
   residual $m_L^{-1/2}$, $\epsilon$ $m_L^{-1/2}$." So at alpha = 1/2 Complete(d)P matches the engine's
   independent end in multiplier and eps and differs in the hidden lr.

Not checked: whether the two `Stated` text changes stale any generated file or golden (the phrases occur only in
`depth_law.py`, `assumptions.py` by grep, but derivation goldens may embed statements). The referee's item 6
(`DEPTH_COHERENCE`, `Sym.lean:14-17`) is not drafted: I did not read the Lean file.

```diff
diff -ru a/tensor_engine/assumptions.py b/tensor_engine/assumptions.py
--- a/tensor_engine/assumptions.py	2026-11-21 13:31:32.985367081 +0000
+++ b/tensor_engine/assumptions.py	2026-11-21 13:32:20.304381614 +0000
@@ -934,7 +934,11 @@
     "asserted depth coherence",
     "The user asserts the blocks' update-built changes add over depth as `Assumptions.depth_coherence` reads them "
     "(independent, or a Gram ratio ~ L^-beta: L of them add as L^(1 - beta/2)) in place of `trained depth "
-    "coherence`; the coherent sum's proven upper bound no longer covers the reading.")
+    "coherence`; the coherent sum's proven upper bound no longer covers the reading. Read as independent where every "
+    "hidden lr keeps its depth exponent (a step invariant to the gradient's scale), it is TP VI's 'scaling only the "
+    "blocks', (alpha, gamma) = (1/2, 0), unstable during training by its Claim 7.2 (heuristic; block depth 1, no "
+    "norm), and one sign step of a dense ReLU two-matrix unit already gives the writes a Gram ratio bounded below "
+    "in L (width-first limit recursion; its exchange with exact sign and ReLU is open).")
 
 BUILT_READ_COHERENCE = Stated(
     "built read coherence",
diff -ru a/tensor_engine/depth_law.py b/tensor_engine/depth_law.py
--- a/tensor_engine/depth_law.py	2026-11-21 13:31:32.973444135 +0000
+++ b/tensor_engine/depth_law.py	2026-11-21 13:32:20.297372845 +0000
@@ -34,8 +34,12 @@
     "c* = s* ||E_T|| / (d~ Q_T^1/2), d~ the raw per-unit-factor write RMS). rho_T is that ratio, not a mean pair cosine and not a per-step "
     "coherence; it depends on T and is never reused along the duration axis. Along depth rho_T(L) = rho_0 (L / L0)^-g, "
     "with (rho_0, g) asserted and assumed equal on the base run (L0 its depth); the sum's asymptotic exponent is "
-    "max(1/2, 1 - g/2). It replaces `trained depth coherence` (the L >> L* limit) in the law's report. A property of "
-    "the run, not of the graph: supplied, never derived.")
+    "max(1/2, 1 - g/2) for g >= 0; under g < 0 rho_T rises with depth and the assertion ends where it reaches 1. It "
+    "replaces `trained depth coherence` (the L >> L* limit) in the law's report. A property of the run and of the "
+    "base constants, not of the graph: supplied, never derived (retune the constants, re-assert it). Where every "
+    "hidden lr has the same depth exponent at both ends (a step invariant to the gradient's scale), rho_0 = 0 with "
+    "g = 0 is TP VI's 'scaling only the blocks', (alpha, gamma) = (1/2, 0), which its Claim 7.2 puts outside the "
+    "parametrizations stable during training (alpha + gamma >= 1; a heuristic claim, block depth 1, no norm).")
 
 DEPTH_FREE_MAKEUP = Stated(
     "depth-free stream makeup",
@@ -50,7 +54,7 @@
 @dataclass(frozen=True)
 class RunCoherence:
     """The asserted (rho_0, g) of `RUN_DEPTH_COHERENCE`, exact rationals: rho_0 in [0, 1] at the base depth, the drift
-    g >= 0 (g = 0 an assertion, not a default)."""
+    g of either sign (g = 0 an assertion, not a default; `at` refuses a depth where rho_T passes 1)."""
     rho: Fraction
     drift: Fraction
 
@@ -62,11 +66,9 @@
             object.__setattr__(self, name, Fraction(value))
         if not 0 <= self.rho <= 1:
             raise ValueError(f"rho = {self.rho} is outside [0, 1]")
-        if self.drift < 0:
-            raise ValueError(f"drift = {self.drift} is negative")
 
     def at(self, depth: float, base_depth: int) -> float:
-        """rho_T at ``depth``; ValueError past 1 (a drift asserted below the base depth can exceed it)."""
+        """rho_T at ``depth``; ValueError past 1 (below the base depth under g > 0, above it under g < 0)."""
         rho = float(self.rho) * (depth / base_depth) ** -float(self.drift)
         if rho > 1:
             raise ValueError(f"rho_T({depth}) = {rho} > 1 under rho_0 = {self.rho}, g = {self.drift}")
@@ -78,8 +80,8 @@
     """One coefficient's depth factor, target over base: L^e_ind (1 + (L - 1) rho)^(e_coh - e_ind). ``ratio``: its
     value at the asserted rho; None when rho is not asserted. ``bounds``: the rho = 0 and rho = 1 ratios
     (L / L0)^e_ind and (L / L0)^e_coh, the range of a depth-constant rho on both runs. Both rest on
-    `DEPTH_FREE_MAKEUP`; without it the factor is undetermined. A drift g > 1 can leave the bounds (the base run then
-    sums its blocks more coherently than the target)."""
+    `DEPTH_FREE_MAKEUP`; without it the factor is undetermined. A drift g > 1 or g < 0 can leave the bounds (one run
+    then sums its blocks more coherently than a depth-constant rho allows the other)."""
     independent: Fraction       # e_ind, the depth exponent at rho = 0
     coherent: Fraction          # e_coh, the exponent rho > 0 recovers as L -> infinity
     ratio: float | None
diff -ru a/tests/references.py b/tests/references.py
--- a/tests/references.py	2026-11-21 13:31:32.997370609 +0000
+++ b/tests/references.py	2026-11-21 16:05:49.462637103 +0000
@@ -450,6 +450,26 @@
 # Complete(d)P derives no depth rule (CompleteP's general-alpha table; alpha in {1/2, 1} both transfer empirically,
 # `docs/papers/complete_d_p.md:67,112`), so it has no entry.
 
+# The engine's independent end (`Coherence.INDEPENDENT`, `depth_law`'s rho = 0) under a step invariant to the
+# gradient's scale: branch multiplier L^-1/2, every hidden lr depth-free (`depth_factors`: lr (e_ind, e_coh) = (0, 0)).
+# In TP VI's (alpha, gamma) (branch L^-alpha, hidden lr eta n^-1 L^-gamma, the effective lr L^-gamma for Adam,
+# `docs/papers/tp6.md:101`) that is "scaling only the blocks", (1/2, 0) (`docs/papers/tp6.md:102`), which Claim 7.2
+# excludes: stable during training iff alpha + gamma >= 1 (`docs/papers/tp6.md:147`; phase diagram `:105`). A claim
+# with a heuristic proof, for block depth 1 without a norm; the paper states no eps rule (`docs/papers/tp6.md:111`).
+# Complete(d)P's alpha = 1/2 column is not this end either: its hidden lr moves as m_L^(alpha - 1)
+# (`docs/papers/complete_d_p.md:67,122`), only its residual multiplier m_L^-alpha matches.
+INDEPENDENT_END_UNDER_ADAM = {
+    ("TP6", "alpha_gamma"): (Fraction(1, 2), Fraction(0)),              # the engine's end in the paper's coordinates
+    ("TP6", "stable_during_training"): False,                           # Claim 7.2 at alpha + gamma = 1/2
+    ("COMPLETE_D_P_ALPHA_HALF", "hidden_lr"): Mono.of(depth="-1/2"),    # where the engine's end has L^0
+}
+KNOWN_DISAGREEMENTS[("INDEPENDENT_END_UNDER_ADAM", "TP6", "stable_during_training")] = (
+    "The engine ships this end as `depth_law`'s rho = 0 limit and as an asserted reading "
+    "(`ASSERTED_DEPTH_COHERENCE`), never as its default: with rho asserted 0 it predicts a depth-free makeup at "
+    "branch L^-1/2 and a depth-free hidden lr, where TP VI Claim 7.2 has the features blow up with depth. The "
+    "width-first one-step recursion (dense ReLU two-matrix units, sign step; its exchange with exact sign and ReLU "
+    "open) sides with the paper: the assertion rho = 0 is false there, not the law.")
+
 _DEPTH_DESIDERATUM = (
     "Not a coherence disagreement: every paper that analyses it has own updates coherent and init-map propagated "
     "changes independent, matching the engine's stated init-map reading (`rules.depth_coherence`). The multiplier follows "
diff -ru a/tests/test_depth_law.py b/tests/test_depth_law.py
--- a/tests/test_depth_law.py	2026-11-21 13:31:33.005310345 +0000
+++ b/tests/test_depth_law.py	2026-11-21 13:32:20.308191463 +0000
@@ -179,7 +179,27 @@
         RunCoherence(rho, 0)
 
 
-@pytest.mark.parametrize("drift", (Fraction(-1, 4), 0.5))
-def test_the_drift_is_an_exact_nonnegative_rational(drift):
+def test_the_drift_is_an_exact_rational():
     with pytest.raises(ValueError):
-        RunCoherence(Fraction(1, 2), drift)
+        RunCoherence(Fraction(1, 2), 0.5)
+
+
+def test_a_rising_rho_gives_the_factor_at_each_depths_own_rho(case):
+    """g < 0: rho_T(L) = rho_0 (L / L0)^-g above rho_0; the ratio is the factor at each depth's own rho, with the
+    ends' exponents the derivation solved."""
+    derivation, optimizer, solved = case
+    coherence = RunCoherence(Fraction(1, 10), Fraction(-1, 10))
+    rho = float(coherence.rho) * (L / L0) ** float(-coherence.drift)
+    assert float(coherence.rho) < coherence.at(L, L0) == pytest.approx(rho, rel=1e-12)
+    for key, factor in depth_factors(derivation, optimizer, L0, L, coherence).factors.items():
+        e_ind, e_coh = (float(solved[how][key]) for how in (Coherence.INDEPENDENT, Coherence.ALIGNED))
+        expected = (L / L0) ** e_ind * ((1 + (L - 1) * rho) / (1 + (L0 - 1) * float(coherence.rho))) ** (e_coh - e_ind)
+        assert factor.ratio == pytest.approx(expected, rel=1e-12), key
+
+
+def test_a_rising_rho_past_one_is_refused(case):
+    """The negative control of a negative drift: rho_0 (L / L0)^-g > 1 at the target depth has no factor."""
+    derivation, optimizer, _ = case
+    coherence = RunCoherence(Fraction(1, 2), Fraction(-1, 2))     # 1/2 * 8^(1/2) > 1 at L / L0 = 8
+    with pytest.raises(ValueError, match="> 1"):
+        depth_factors(derivation, optimizer, L0, L, coherence)
diff -ru a/tests/test_desiderata.py b/tests/test_desiderata.py
--- a/tests/test_desiderata.py	2026-11-21 13:31:33.013149984 +0000
+++ b/tests/test_desiderata.py	2026-11-21 13:32:20.316199340 +0000
@@ -1413,7 +1413,8 @@
     sum of the blocks' stable updates (L * own <= 1 when own updates add coherently), and non-laziness asks it to be at
     least the block's init scale, so the multiplier is at most L^-1, hence exactly L^-1. If the blocks' own changes are
     read as adding incoherently by changing the stated depth-coherence policy, the same argument gives L^-1/2
-    (Complete(d)P's side): the exponent is the desideratum plus the selected policy, with no pivot left for the order."""
+    (Complete(d)P's alpha = 1/2 residual multiplier only: its hidden lr moves as m_L^-1/2 there, the engine's does
+    not): the exponent is the desideratum plus the selected policy, with no pivot left for the order."""
     patch_depth_coherence(monkeypatch, shared=alignment, local=alignment, prop_grown=alignment)
     d = derive_for(deep_transformer(), ADAM, init_independent_of=("depth",))
     assert d.factors["res_attn"] == d.factors["res_mlp"] == Mono.of(depth=exponent)
```

## 6. Measurements finished before the stop (not findings-grade)

Scripts in this directory: `common.py`, `s1.py`, `oracle.py`; raw rows in `out/oracle.jsonl` (120) and
`out/s1.jsonl` (61). Shipped path only: `prenorm_mlp_stack`, `derive_for`, `parameterize`, `GraphModel`,
`param_groups`, `EngineOptimizer`, `loss_fn`; Q and D from recorded `res` outputs minus carries. float64, 1 thread.
Not done: random-sign null calibration, the linear-unit control, eta = 0.1 and 1.0, base_eps = 1e-4, the draft test.

T = 1 oracle (complete). n = 768, B = 1, probe = the training input, `W_e` and `W_out` frozen, out = 2, 10 seeds,
base depth 4, c_hat = 1, sigma = 1, q0 = 1:

| opt, eta, end, L | executed rho_1 (mean ± sd, 10 seeds) | recursion |
|---|---|---|
| lion, 0.5, independent, 4 | 0.1378 ± 0.0165 | 0.1406 |
| lion, 0.5, independent, 16 | 0.1180 ± 0.0027 | 0.1154 |
| adam (eps 1e-8), 0.5, independent, 16 | 0.1180 ± 0.0027 | 0.1154 |
| lion, 0.5, aligned, 16 | 0.1365 ± 0.0042 | 0.1351 |
| lion, 0.5, independent, 64 | 0.0783 ± 0.0035 | 0.0792 |
| adam (eps 1e-8), 0.5, independent, 64 | 0.0783 ± 0.0035 | 0.0792 |
| lion, 0.5, aligned, 64 | 0.1280 ± 0.0044 | 0.1291 |
| lion, 0.2, independent, 16 | 0.0382 ± 0.0027 | 0.0372 |
| lion, 0.2, independent, 64 | 0.0273 ± 0.0021 | 0.0271 |
| zero-init `W_b` control, independent, 16 / 64 | 0.9890 ± 0.0025 / 0.9792 ± 0.0023 | (rho = 1 expected) |

Every row is within one seed sd of the recursion. The 10-seed means are not all within their standard error: at
L = 16, independent, the executed mean is 0.0026 (about 3 se) above the recursion at n = 768, a finite-width offset
I did not resolve by a width scan. Adam at eps 1e-8 and Lion give the same rho_1 to 1e-7 (eps / median |g| about 8e-7).
rho at init: |mean| <= 0.0024.

Multi-step transfer from L0 = 4 (partial). n = 512, B = 128 fresh batches, held-out probe of 256, teacher task of
`experiments/depth_coherence.py`, eta = 0.3 (base_lr = eta / n), all parameters trained, 3 seeds, mean ± sd.
The eps check at step 1, L = 64: eps / median |g| <= 5.4e-6 in every group.

| opt, end | T | makeup at L = 4, 16, 64 | makeup slope, L = 4..64 | slope, L = 16..64 | rho at L = 4, 16, 64 |
|---|---|---|---|---|---|
| any, independent | 0 | 1.41, 1.39, 1.37 | -0.010 ± 0.007 | -0.012 ± 0.008 | 0.008, 0.000, 0.000 |
| adam, independent | 1 | 1.54, 1.81, 2.50 | 0.175 ± 0.007 | 0.234 ± 0.019 | 0.047, 0.040, 0.033 |
| adam, independent | 5 | 1.87, 2.87, 5.42 | 0.380 ± 0.026 | 0.458 ± 0.026 | 0.151, 0.164, 0.170 |
| adam, independent | 20 | 2.26, 4.06, 9.36 | 0.513 ± 0.028 | 0.602 ± 0.036 | 0.260, 0.304, 0.352 |
| lion, independent | 20 | 2.72, 6.28, 24.2 | 0.791 ± 0.014 | 0.972 ± 0.029 | 0.355, 0.466, 0.611 |
| any, aligned | 0 | 1.41, 0.69, 0.34 | -0.511 ± 0.008 | -0.513 ± 0.007 | 0.008, 0.000, -0.001 |
| adam, aligned | 5 | 1.87, 1.20, 0.91 | -0.265 ± 0.018 | -0.196 ± 0.019 | 0.151, 0.113, 0.086 |
| adam, aligned | 20 | 2.26, 1.57, 1.31 | -0.197 ± 0.020 | -0.130 ± 0.003 | 0.260, 0.212, 0.178 |
| lion, aligned | 20 | 2.72, 2.12, 1.81 | -0.150 ± 0.019 | -0.114 ± 0.014 | 0.355, 0.338, 0.277 |

What these rows show, and no more:
- Under the independent-end coefficients the makeup is depth-free at init (slope -0.01) and grows with depth after
  training: slope 0.60 ± 0.04 over L = 16..64 at T = 20 under Adam, J = 23 at L = 64. The stream RMS at L = 64 is
  9.6 against 2.6 at L = 4.
- Under the aligned-end coefficients the makeup falls with depth and flattens (slope -0.13 at T = 20), because the
  init part falls as L^-1/2.
- Neither end kept the makeup depth-free from L0 = 4 at these sizes; rho is not depth-constant at either end
  (rising at the independent end, falling at the aligned end).
- Limits: one eta, one task, n = 512 with L up to 64 is not width-first, no calibrated null for the multi-step rows.
