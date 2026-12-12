# O14: keep Bekić; extract the missing stream maps

One `capped.sh` run at 492275953: full `derive_for(tp_frontier_check.traced("deepseek_v4").graph, ADAM)`, 255 ops,
80 parameters, one thread, excluding trace and subsequent damping. Settled, no share pins. Inclusive CPU s:
261.65 total (306 wall); 132 `_swept` calls 100.16 (21 scaled built calls 9.10); changes 74.11 (534 plain
passes 64.43), trained deviations 25.47. Backwards separately 18.28. Eight exact solves, all trial gradients,
all `Diverges`: 1.67 including free passes, **0.011** in `_stream_solve` including cells. No change extraction
or 200-step exhaustion. Target replay (`delta_terms`: 2959/5349 pass samples, 11 ms SIGPROF), not policy search.

## Equations and stops

At fixed scales, assumptions and copy deviations, `solve._propagate` joins writes into old PROP and PROP_GROWN
(SHARED and LOCAL into the latter). A residual keeps a zero-weight identity edge; its branch adds the multiplier
and max(D−E/2,D/2) for depth exponent D and effective count exponent E (`rules.depth_coherence`, `sum_gains`:
independent D/2, aligned D; grown response assumes near identity). Not D sweeps. `_backward_sweep` joins
incoming and typical gradients (centered too); repeated external reads sum over depth. `_least_fixed_point` fixes
absent channels and shifts live ones by monomial floors. On ray r≥0, with current excess u≥0, the checked map is
`Fᵢ(x)=max(uᵢ,max_g min_{m∈g}(cₘ·r+aₘ·x))`, finite rational data, aₘ≥0. Sum takes max, product adds,
powers rescale (route flips halve), saturation takes min. On [0,∞]ⁿ (omit zero coefficients) these preserve
increasing limits. Iterating from zero gives the least fixed point μ, so no change unsupported by seeds.
The sweep must dominate u at u. Replay checks finite exact μ is fixed, hence least above u; leastness from
absence needs all earlier iterates below every solution. `fixpoint` uses Bekić, scalar thresholds and sign cells.
`Diverges` names a ray and equation. `Jumps`: max(0,min(x+w−D,w)) gives w for w>D, zero otherwise; no Scale.

- Changes: four passes (`SOLVE_AFTER`), then moving-only filter and full solve, **not** 200 retries.
  `Unsolved`: changing support, uncertified pass, falling iterate, decreasing piece, missing floor/claim,
  mutual waits (x=min(x+y,w), y=x+y has μ=0); `NotUniform`: slice-dependent read. Floors are built in;
  no graph witness here for waits or decreases. A refusal can unsettle or raise. Built reads can bound
  at thresholds or a checked pre-fixed ceiling; no threshold or divergence after bounding can mean `Unsolved`.
- Support refusal: `evaluate` dense width n, six successive depth-one unit residuals to CE, first branch
  square linear (σ=n^−½, update n^−1), rest identity scales, `Propagation(), grown_starts=()`.
  PROP reaches streams 1–3 by pass four, 4–6 by seven; pass eight repeats. Count only support-stable
  passes as backwards does: joins can add each slot only once. Four affects coverage today.
- `MAX_STREAM_ITERATIONS=200` reached in all four paths below on constructed `evaluate` graphs (same
  assumptions, unit depth, CE; diagnostic hand scales violating requirements, no patches):
  * `_propagate_noise`: h+n·dropout(h) ends at n^200; absent without mask channels.
  * `copies.deviations` (also called by `_copy_symmetry` at init) joins previous update parts at starts:
    h+n·id(h) on expanded copies plus a dense input per copy gives update deviation n^200.
  * `_swept` alternates changes and deviations (`_jump` proves some constant growth): h+mix(P,Vh),
    h shape (k,n), frozen V to (j,n) at n^−½, j,k distinct size-two dims; P=Sinkhorn(eps=0) of
    a k-input expanded over j plus zero bias updated by n gives V output deviation n^199.
  * `_backward`: after four support-stable passes try exact. Only refusal without sweep overflow,
    not divergence/jump, permits 200 retries. 129 h+n·id(h) streams sharing a dense input, one loss each:
    free gradient max at input needs 129 pieces; `Unsolved`, then retries fail.
- `exponents.normal`: 32 monomials, 128 under `free` or `free_budget` (not between them); `ScaleTooComplex`.
  `provenance.built_parts` meters 10⁶ normal-form choices per scaled sweep, halves ratio budgets down to one
  then can pin whole shares (coarsening: V4.1, findings 2026-11-16). Not policy limits.
- `_Cells._point` charges before `_Margin`, but only `parametric_explore.explore` sets the LP budget
  (256/512 here); its LP family never calls the sweep. All 16 charges in this run were unbudgeted.
- `_reach`: base default, probes 8 rounds/inner copy passes, 32 hops, periods ≤4 (mHC, test_crossovers).
  `claims/rulecheck.py`: Lean plain sweep fuel 20 (SlowStream exceeds; differential 200), not solver fuel.
- Separate: 10 outer rounds (`_derive_with` knowns/starts and coupled reads, `_solve_rows` attainment,
  `_evaluate` grown starts, `_derived_propagation` shares). Shares subtract a moving whole and can
  oscillate. Lineage/measurable: 16 (roll: test_lineage). No INTERIOR_SWEEPS or grades.py stream loop.

## Joint certificate option for waits, not a speed claim

[Howard](https://arxiv.org/abs/1306.0386) for finite discounted MDPs uses contraction (γ<1).
[Costan–Gaubert et al.](https://www.cmap.polytechnique.fr/~gaubert/PAPERS/CAV05c.pdf) Thms 1–2: finite monotone
policies on a complete lattice with lower selection, evaluated at their least points, give finite descent
to **a** fixed point. The constant policy of min(1,x) stops at 1, not 0, on [0,∞]: a final policy won't do.
Use [Gawlitza–Seidl](https://arxiv.org/abs/1204.1147) max strategies: choose one group (concave min) per
row. Start v=0, policy G=0 (redundant floor). Until F(v)=v, switch one row to a group strictly above v
there, obtaining H. Maximize Σzᵢ subject to v≤z≤H(z) (one inequality per selected piece).
Invariant v≤G(v), v≤μ, some real w<v with w<G(w) (strict in every entry; start −1). Move w towards v: near enough,
changed row strict by continuity, unchanged by concavity. Thus w′<v strictly below H(w′). Every feasible
z≤μ: else [w′,z] first touches μ at p before z in a finite coordinate; concavity gives p<H(p)≤H(μ)≤μ,
a contradiction. Keep w′. Monotonicity closes feasibility under max; a finite optimum is greatest among z≤H(z)
(join v), fixed by H (apply H), strictly progresses (≥H(v)). Set v to it, G to H; no policy repeats.
Unbounded gives d≥0 nonzero with dᵢ≤aₘ·d for every selected piece: v+td feasible, hence μᵢ=∞ for dᵢ>0.
Forced xᵢ≥xⱼ+c: positive cycles contradict finiteness by summing ([Karp](https://www2.eecs.berkeley.edu/Pubs/TechRpts/1977/29121.html)
on negated weights per finite SCC). With no positive cycles in pure max-plus, erase nonpositive cycles:
best simple paths from seeds suffice. But min(x+1,2) escapes; x=y=1+(x+y)/2 diverges without unit edges.

Proposed Lean Core checker (Scale groups, `Solver.eval` in Lp): replay graph extraction, support, floors and
signs, one pass over strict switches and feasible z, finally F(v)=v or d above. No LP optimality proof
needed. With linear u on each atlas cell, fixed matrices give finitely many linear basis solutions. Split on
feasibility, objective and switch signs (ties separately); check all branches by exact LP duals with strict
margins. Emit Scale only if finite and glued. First extract noise and joint copy/change rows; require joint
monotonicity (norm divisors read trained sizes negatively), else refuse. Never just uncap iteration.
