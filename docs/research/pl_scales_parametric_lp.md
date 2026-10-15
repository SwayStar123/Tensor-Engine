# Piecewise-linear scales and certified parametric-LP coverage

External, unverified (gpt-pro 2026-10-15; raw text `external/2026-10-15b:staged/results/q1_piecewise_parametric_lp.txt`).
Bears on P0.10.1's region-wise change scales and on PR #10's missing cone coverage.

- **Two types.** A scale is a continuous, positively homogeneous rational PL function on the axis cone
  $C=\mathbb R^k_{\ge0}$. An LP solution (a policy) is a guarded piecewise-affine map: nonzero constant terms break
  homogeneity, and lexicographic selection over a union of LPs can be discontinuous (branches $(w_1,0)$ and
  $(w_2,w_1+w_2)$ jump on $w_1=w_2$; a weighted objective $x_1+\epsilon x_2$ is wrong near the tie).
- **Canonical scale form.** On the simplex section, the arrangement of $(a-b)^\top w=0$ over the intrinsic gradients
  $S(f)$, labelled by the active gradient per full-dimensional cell, is canonical but not minimal:
  $O((s^2+k+1)^{k-1})$ cells. Sums, max and min refine a polyhedral cover by one sign split per pair and never
  distribute (a flat max of 12 four-piece mins has 48 regions, while distribution gives $4^{12}$ groups). $f\le g$ holds
  iff every cell of a common refinement has a nonpositive LP maximum; a Farkas multiplier certifies it, and a positive
  optimum gives a rational witness ray. Checking coordinate rays is not enough. A linear-size DAG can have $2^r$
  regions (tent-map composition), so keep DAG sharing; difference of support functions is an exact backend, not a
  normal form.
- **Regional certificate.** A candidate affine $X(w)$ is lexicographically optimal on a region if it is feasible in one
  branch and every other branch is either infeasible (Farkas) or no better (constant stagewise dual multipliers, up to
  the priority where it loses). All conditions are linear in $w$.
- **Finite coverage.** For a finite, explicit set of rational branches with fixed matrices and affine right-hand
  sides, finitely many such certificates cover the finite-optimum domain (basic primal, stagewise dual and Farkas
  solutions are finite); that is existence. No nondegeneracy is needed. Construction, with exact rational LPs: take an
  exact uncovered point (sign strata of all guard hyperplanes, including faces and the origin; strict inequalities by
  a margin LP; lower-dimensional strata kept explicitly), solve every branch exactly there, record the winner's
  validity region, repeat. A split tree certifies
  coverage, and infeasible / unbounded regions are certified separately. The cost is polynomial in the explicit output
  for fixed $k$, not in the input size; compact disjunctions on optimisation variables are SAT-hard even for $k=1$.
- **Sampling misses cones.** $\max x$ s.t. $x\le u-1.499v$, $x\le1.501v-u$, $x\le0$: every $\{1,2,4\}^2$ sample misses
  the cone $1.499\le u/v\le1.501$, and a two-piece reconstruction agrees on all nine samples but gives $x(3,2)=1/500$,
  not 0.
- **Recommendations.** Remove false disjunctions first ($z\le\min(a,b)$ is a conjunction; only $z\ge\min$ or an upper
  bound on a max is disjunctive). Split the parameter space once when a choice depends only on $w$. Allow PL right-hand
  sides but no $w$-dependent matrices. Report formula, guard, optimality, uniqueness (intrinsic or a declared
  tie-break), assumptions, certificates and the atlas cases outside the guard. Propose bases with a float solver and
  verify them rationally (SoPlex is exact).
