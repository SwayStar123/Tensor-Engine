F200-T05 | DONE | A chain's crossover is a min over suffix lines: exact corner brackets, a three-valued build verdict, earliest-layer rule; the eps-free side still needs its premised lower end

# Crossover locations through a chain with interval upstream scales

Base bbf02df. No engine, test or doc edits. Check: `python fleet/T05/check_interval_crossover.py` (needs the
package requirements; it imports the shipped `solve._meets` / `solve._inside`). The ~10,600-cell count was not
re-measured here.

## Model

Divisor i of a chain reads a moment mu_i(r) = K_i r^(b_i) T_(i-1)(r) against eps_i along one axis (r: ratio to the
base build); T_i = mu_i / (mu_i + eps_i) is the mean square its output keeps, T_0 = 1. K_i is known as
[K_i^lo, K_i^hi]: `Base.value` (`AT_MOST`) above, `Base.lower` under its premises below. The engine's reading is
T^ = min(1, mu / eps). Logs: k_i, e_i, rho.

## Derivation

1. **Suffix lines.** Unrolling the recursion, log mu^_n(rho) = min_j (A_j + B_j rho), B_j = sum_(i>=j) b_i,
   A_j = sum_(i>=j) k_i - sum_(j<=i<n) e_i. Line j is the reading with divisors j..n-1 eps-dominated.
2. **One interval.** A min of lines is concave, so the eps-free region {mu^_n > eps_n} is one interval: onset
   max over B_j > 0 of (e_n - A_j) / B_j, end min over B_j < 0 of the same; B_j = 0 needs A_j > e_n, else empty.
3. **Exact bracket.** Every A_j increases in every k_i, so the region grows with each K: its ends at the all-low
   and all-high corners bracket it, attained, with no dependency loss although the lines share constants.
4. **Decided or bracket.** With suffix j* active at the end, its log-width is sum_(i>=j*) dk_i / |B_j*|.
   - j* = n (the divisor crosses where every upstream one is eps-free): no upstream interval enters; the location
     is its own constant's, a point if that is exact.
   - j* < n: a bracket; upstream link i passes its own location width w_i on with gain |b-order of i| / |B_j*|
     (contracting when the downstream orders add to the upstream's, amplifying when they oppose it, unbounded as
     B_j* -> 0, where the existence of a crossing is what is bracketed).
   - Existence is undetermined exactly when the low corner's region is empty and the high corner's is not.
5. **Executed constant.** x / (1 + x) lies in [min(1, x) / 2, min(1, x)], so mu_n lies in [2^-(n-1) mu^_n, mu^_n].
6. **Build verdict at r.** On the branch if 2^-(n-1) mu^_n(r; K^lo) > eps_n; past it if mu^_n(r; K^hi) < eps_n;
   else bracketed. Consequences: the eps-free side is never decided without the lower (premised) end; the far
   side and the floor-bound branch are decided by the unconditional upper end alone.
7. **Earliest layer.** Layers l with moments c h_l r^a, c shared: the binding layer is the least h_l (eps-free)
   or the greatest (floor-bound). Layer l is certainly first iff h_l^hi <= h_k^lo for all k: collect the shared
   factor before comparing. The stack's location is [min_l lo_l, min_l hi_l]. A stream that only adds
   nonnegative writes has h nondecreasing at every r, so the earliest layer binds and no later interval enters.

## Check (seeded, 4000 draws each)

    chain {'decided': 1379, 'bracket': 667, 'undetermined_existence': 61, 'midpoint_wrong': 15, 'own_line_wrong': 188, 'no_widening_wrong': 4, 'verdict_on': 2426, 'verdict_off': 1191, 'verdict_bracket': 383}
    shipped clip {'located': 2827, 'exact': 2024, 'short': 803, 'none_but_derived': 51, 'unsound': 0}
    stack {'collected_decides': 2960, 'naive_decides': 359, 'midpoint_wrong': 229, 'monotone': 4000, 'upper_end_wrong': 319}
    OK

- Chain: suffix identity, corner enclosure of both ends, the width law, and 3,617 on / off verdicts against numpy
  RMS norms executed with their eps: no wrong verdict.
- Negative controls, each wrong on the same draws: intervals read at their midpoints (15), the own line with the
  upstream kinks ignored (188), step 5's widening dropped (4).
- Stack: the collected rule names the first layer in 2,960 draws, per-layer intervals compared naively in 359;
  midpoint and upper-end picks are wrong in 229 and 319.
- Shipped `_inside` at point constants (two divisors): never unsound; short of the derived end in 803 of 2,827
  located draws and None in 51 where a location is derived.

## Claim statement

`CHAIN_CROSSOVER_BRACKET`: for reals k_i^lo <= k_i <= k_i^hi, b_i, e_i (i = 1..n) and the recursion
m_1 = k_1 + b_1 rho, m_i = k_i + b_i rho + min(0, m_(i-1) - e_(i-1)): (a) m_n = min_j (A_j + B_j rho);
(b) {rho : m_n > e_n} is an interval, monotone under inclusion in every k_i, so its ends lie between their values
at k^lo and k^hi; (c) with T = x / (1 + x) in place of min(1, x), the executed m_n lies in
[m_n - (n - 1) log 2, m_n]. Premises: one axis, exact orders, eps-free upstream readings, T the only coupling.

## Code location and the refusal replaced

- `solve._eps_crossovers`: carry suffix lines per tensor in place of `supported` / `_inside`; place both ends at
  both corners (`declared_base` and `premised_base`), recorded in `Crossover.span` (now a law's only).
- `parameterization.PastCrossover.at` becomes the bracket; `excludes` returns step 6's verdict. It replaces the
  `at = None` reading ("an underived ratio", `require_branch`'s `DerivationError`) for a build past the upper
  end, and the clip of kv_global_norm / dec.0 kv_norm to c_norm's end (findings 2026-12-02).
- Step 7 answers todo O25's "derive the floored divisors' branch [at the earliest layer] too".
- The decision procedure belongs in `formal/TensorEngine/Core/` with (a)-(c) as its soundness proof.

## Limits

- An unconfirmed premise still refuses every eps-free build off the base (step 6): the cells keep their premises.
- Past an upstream end the downstream's branch is located, but fields resting on the upstream divisor stay
  undetermined until O25's per-branch selection.
- Not covered: sums of streams (a max of chains, no longer concave), several axes moved jointly, pool and
  Sinkhorn bounds entering other than as a multiplicative K.
