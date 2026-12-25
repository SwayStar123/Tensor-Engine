# AutoP's generality with our certainty: design options

Research note (2026-12-25), no engine change. Sources: `docs/papers/autop.md`, `docs/research/autop.md`, the paired
programs on `cl-autop-differential` (engine side re-run here at 7217055, torch 2.14.1, verified core built; AutoP's
side is quoted from that branch's findings, not re-run). Line counts are `wc -l` / function spans at this commit.

## What the runs show

Engine tables re-derived for `mlp_width_opts`, `adamw_width`, `depth`, `transformer_width`, `batch`:

- MLP width, Adam: init 0, -1/2, -1; lr 0, -1, -1; eps -1, -1, 0: AutoP's README table exactly. AdamW (torch form):
  wd 0, +1, +1, so lr wd ~ n^0 per layer, AutoP's "each decay one over its lr".
- Depth, two-matrix branch with a multiplier: L^-1 (both). One-matrix branch: L^-1 with the marker, W2 init L^-1/2
  without, and `lazy()` lists `blocks.0.down.weight` while `unmet()` is empty (the pinned writing dependence).
- Transformer width: W_q / W_k init -3/4, lr -5/4, eps -5/4 (onset reading; AutoP's steady state is n^1/2 higher).
- Batch: Adam lr B^1/2, 1-beta B, eps B^-1/2 (both); shipped `LION` fixed memory vs AutoP's moving one.

Two probes on the engine's own solutions (scripts not committed; each is ~30 lines over `Derivation.reads` and
`Derivation.certificates`):

1. **Term balance at each read.** For every `Read`, the init term and the change term after the gain. Transformer
   (literal and scaled): softmax input init n^-1/2, change n^0 ("init gives way"); the MLP's `act` input init 0,
   change 0 (balanced); norms scale-free. MLP tanh: both hidden reads balanced. A ReLU MLP with MSE has no `Read` at
   all: its scales come from the absolute bounds and the order, AutoP's from its gauge.
2. **Rows with two or more positive coefficients on maximised variables** (the rows that make the order matter):

   | case | rows | such rows | the row |
   |---|---|---|---|
   | MLP ReLU, SGD / Adam | 36 / 38 | 0 | |
   | MLP tanh, Adam | 45 | 1 | sigma[W0] + sigma[W1] <= -1/2 (tanh input) |
   | depth, one matrix, multiplier | 86 | 1 | alpha[res] + sigma[down] - sigma[Win] <= -1/2 |
   | transformer, literal 1/sqrt(d) | 197 | 1 | sigma[q] + sigma[k] <= -1 (softmax input) |

   Every open or convention-bound item of the differential sits on one of these rows (the one-matrix alpha, the Q/K
   split AutoP puts on the key and the engine at the midpoint) or outside the LP (eps, memory class).

## (d) Where the two criteria coincide: a theorem sketch

Setting: exponents x; common upper rows R (every term at a read <= the read's scale: AutoP's `scale:` rows, our
stability rows); terms t_k(x), affine on each piece; AutoP minimises sum_k w_k (s_k - t_k(x))_+ over R with any
positive weights (init terms light, others heavy), then a gauge; the engine maximises x lexicographically over R,
then checks that some witnessed term of each enforced read attains.

- **T1 (coincidence).** If every row of R has at most one positive coefficient on the maximised variables (R is
  closed under componentwise max) and R is bounded above, R has a greatest point x*. If every t_k is nondecreasing in
  x, then x* is the lex-max in every order and minimises every deficit at once, so AutoP's answer is x* for every
  weighting. A term short at x* is short on all of R, with an LP dual as the proof: "init gives way" is then a
  consequence (the CLT / LLN gap n^1/2 between an init term and the coherent change term through the same weight),
  not an order. The MLP rows above are this case, and the two systems agree there exactly.
- **T2 (differences).** They can differ only through: (i) a row with two positive maximised coefficients (an exchange
  face: Q/K, alpha against a block's init); the selection is a gauge if an exact rescaling relates the face, else a
  stated choice; (ii) a term that decreases in some exponent (eps against sqrt(v), coupled lambda w against g, any
  normalised step): there the weights decide and AutoP's fixed order can pick wrong (coupled L2 under Adam,
  `A:docs/MATH.md:1514-1523`); (iii) different rows, i.e. different premises (onset vs steady-state gradient,
  coherent vs independent sums, memory class); (iv) different sites (our absolute bound on a non-read tensor: the
  raw-score bound behind the logit-gain placement defect).
- Use: a core decision procedure "R is max-closed on these variables" (a syntactic scan of the certificate's rows,
  plus the greatest-point lemma, rational arithmetic only) certifies order independence for those coefficients, and
  each remaining disagreement is labelled (i)-(iv) by construction. Not proved here; T1 is standard lattice LP.
- Deletes nothing at first. Later: the order machinery (`solve.py:2560-2900`, ~340 lines, `exchange.py` 124) is
  needed only on rows of class (i). Size: small (one core module, one report field). Risk: terms that are a max of
  pieces need the monotonicity per piece.

## (e) + (c) The optimizer step lowered to terms, eps as its read

Facts. `calculus.py` is 4,061 lines: 22 classes, `Transform` with 52 methods of which ~39 are scaling knowledge
(`sign_type`, `homogeneity`, `damping`, `eps`, `eps_crossovers`, `momentum_filter`, ...), 10 `eps` overrides, 25
presets; the unmerged `stock_reading.py` reads 6 torch classes and refuses 9. That is the "growing set of base-class
hooks" CLAUDE.md warns of. The term calculus (`defn/`: `term.py` 645, `rules.py` 814, `scalar.py` 520, `regions.py`
488) lowers model ops only. Eps is not an LP variable (no `Var` kind), gradients are re-evaluated after the solve
(`_backward_sweep`), and eps is sized by a post-pass: `eps_params`..`eps_mismatch` 239 lines plus 78 of helpers used
only there. The certificate checker never sees eps, weight decay, betas or batch / duration (no such token in
`Core/{Cert,Chain,Lp,...}.lean`; `derivation_certificates.md`: "`parameterize` is not certified").

Proposal. Lower the step function to the existing term constructors (a `Rec` per moment, the division, the root).
Then:
- the degree reader gives the step's homogeneity in g (0 for Adam / sign / Lion, 1 for SGD), the transition reader
  each moment's memory: the hooks that restate these are deleted as they are reproduced;
- the division is an ordinary op with a `Read` of sqrt(v) against eps, so eps is the existing `nondegenerate` family
  at one more op, solved as a chained stage with g pinned to each derived reading (`Chain.lean` already checks
  exponents pinned to earlier solves). One row per reading gives the min; onset vs trained is then a stated choice of
  rows (the referee's Q/K convention becomes two visible, certified alternatives);
- coupled L2 is a second term at that division, a clip threshold a read against the gradient norm.

Deletes: the eps sizing bookkeeping (`size_eps`, `_size_all_eps`, `eps_sized_for`, `eps_mismatch`,
`_state_eps_damped`: ~100 of the 239; the readings stay), with it the crossover sharing bug (`docs/todo.md:139-140`);
the 10 `eps` / 4 `eps_crossovers` / `has_eps` / `keeps_damping` overrides; for the elementwise family (`Identity`,
`Momentum`, `SecondMoment`, `Elementwise`: 544 lines) most scaling hooks; `stock_reading.READERS` and its subclass
refusals. `Orthogonal`, `Kronecker`, `Rotated`, `Grafted` (964 lines) follow only with matrix-function rules. Tests:
the eps files (`test_eps_damped_onset` 261, `test_eps_sizes_breakit` 145, `test_eps_cancelling_paths` 183,
`test_eps_gated` 105, `test_zero_limit_loss` 88) shrink to the read's plant and the goldens.
More robust: eps certified with its premises; a new optimizer is a step function, not a descriptor.
Risks: the falling-step sizing and damped onsets are rules about the run, not one row; Adamax's max, Adagrad's
t^-1/2 and Newton-Schulz still need claims; `sde.py`'s stationary responses are per-class Lean closed forms and stay.
Size: large in total, small first slice. First step: Adam's division as a one-op step graph per parameter, g pinned
to the readings `labelled_eps_readings` already computes; require equality with `size_eps` on the derivation goldens,
then delete the bookkeeping.

## (a) Maximal balance inside the exact LP

Feasible: AutoP's requirement is a conjunction (every term at scale), so with one deficit variable per term its
weighted objective is one more lexicographic LP stage with an exact dual; no case split. The engine would certify the
optimum of AutoP's own criterion, which AutoP's 32-start float walk cannot. Blocker found: a certificate today holds a
lower-bound row only where the pure order violated it (the cases above carry 0-6 disjunctions, all stability
splits), so every read's terms must first be emitted as rows.
Not as a second answer: by T1 it equals ours wherever the answer is criterion-free, and by T2(ii) it is the part of
AutoP known to pick wrong; shipping it side by side presents an order the theory does not endorse. Useful form: where
desiderata cannot all hold the engine is all-or-nothing (`assumptions.py:2869-2873`); replace that with the certified
least-deficit relaxation as the explanation (which terms fall short, by how much, under a stated weighting). It is
writing-independent, which the QK-norm pair (one infeasible set resolved differently by writing) is not. Side by side
is right only for stated conventions, e.g. eps at the onset or the trained gradient.
Deletes: little. Size: medium. First step: emit each `Read`'s
term rows into the certificate and report per-term deficits at the solved point (probe 1 as `Derivation` output).

## (b) Fewer principles

The engine is already three things: upper rows, two lower-bound families, an order. `desiderata.py` (453) is mostly
case-split enforcement and reporting, which any formulation keeps; `_decide_desiderata` is 26 lines. What T1 / T2 let
us restate: stability is "every term at a read <= the read's scale" plus a stated gauge for stretches no read sees (a
ReLU MLP with MSE has no read); `nondegenerate` is AutoP's own-scale rule in its sound disjunctive form;
`non_lazy` is maximal update and stays an assumption; "init gives way" and the readout's n^-1/2 are derived; eps
becomes a `nondegenerate` member through (e). Two concrete gains, both already todo items: bound a tensor relative to
its consumer's read instead of absolutely (logit gain), and narrow the whole-op exemption to the unattained channel.
No rewrite: it deletes almost nothing by itself.

## (c) Decay horizon and depth as rows

Depth already is: alpha is an LP variable with rows; coherence is a rule premise, not a post-pass
(`rules.depth_coherence`); the statements are 32 lines. Decay: `decay_reading.py` (199) is a step-share probe and a
stated two-reading policy with an undetermined region; a row lr wd steps = c certifies the horizon reading but
removes none of that, and AutoP's universal 1/T clock is one end of our interval. Reject both as deletions; revisit
decay only as certificate coverage after (e).

## Ranking

1. **(e)+(c) eps as the lowered step's read**: the only option that deletes a hook family and a post-pass and widens
   the certificate. Start here, with the Adam division slice.
2. **(d) the coincidence theorem and max-closed scan**: small; turns every disagreement into one of four labelled
   kinds and certifies order independence where it holds.
3. **(a) as the certified explanation of unmet requirements**, not a second answer.
4. **(b)** only its two scope fixes.
5. **(c) decay / depth rows**: no.
