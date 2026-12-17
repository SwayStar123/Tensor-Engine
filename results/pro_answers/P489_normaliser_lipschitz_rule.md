# P489 — One Lipschitz rule for self-normalising terms

The sharp RMS-to-RMS constants are **\(1/\sqrt{\varepsilon}\) for addition** and **\(1/\varepsilon\) for clamping**. They are independent of the group width, the number of groups and the choice of sum or mean. Centring preserves them whenever \(n\ge2\).

The other norms require more care. In particular, the sharp max-to-max constant can grow as \(\sqrt n\) times the RMS constant, and centring changes the max-to-RMS constant at odd widths.

The complete derivation and implementable rule follow. I checked the formulas against the local walker and ran numerical checks on 3,480 endpoint pairs, plus separate tests of the extremising directions and gain broadcasts. The proofs below establish the results independently of those tests.

## 1. Exact constants for all eight maps

Write \(D=Gn\) for the total number of feature coordinates in a slot. Abbreviate RMS by \(r\), max by \(m\), and the unnormalised \(\ell_1\) norm by \(\ell\).

On a single group, put

\[
P=I \quad\text{or}\quad P=I-\frac{\mathbf1\mathbf1^T}{n},
\qquad
u=Px,\qquad s=\frac{\|u\|_2^2}{c}.
\]

The two maps are \(F(x)=d(s)Px\), with the following scalar functions.

| Form | \(d(s)\) | \(Q(s)=s\,d(s)^2\) |
|---|---|---|
| Added | \((s+\varepsilon)^{-1/2}\) | \(s/(s+\varepsilon)\) |
| Clamped | \(1/\max(\sqrt s,\varepsilon)\) | \(\min(s/\varepsilon^2,1)\) |

Use \(c=n\) for a mean and \(c=1\) for a sum.

Set \(f=0\) for the global answer. For positive \(f\), require \(s\ge f\) **in every group at both endpoints**. Define

\[
a=d(f)=
\begin{cases}
(f+\varepsilon)^{-1/2}&\text{added},\\
1/\max(\sqrt f,\varepsilon)&\text{clamped}.
\end{cases}
\]

A floor \(\rho\) on the group RMS of \(u\) corresponds to \(f=n\rho^2/c\). A lower bound on the RMS of raw \(x\) does not imply this premise for a centred map. Constant groups give an immediate counterexample.

For **centred \(n=1\)** the map is identically zero. All its global constants and sizes are zero, and a positive floor is infeasible. The remaining formulas assume a nonzero projection.

Define three geometric factors.

| Projection | \(p=P_{ii}\) | \(b\), group max-to-RMS norm of \(P\) | \(A_*\), max-to-max norm of \(P\) |
|---|---:|---:|---:|
| Identity | \(1\) | \(1\) | \(1\) |
| Centred | \(1-1/n\) | \(\sqrt{1-\mathbf1_{\{n\text{ odd}\}}/n^2}\) | \(2(1-1/n)\) |

Then the **exact two-point Lipschitz constants** are

\[
\boxed{
\begin{array}{c|ccc}
\text{input}\backslash\text{output}&r&m&\ell\\ \hline
r&a&a\sqrt{Dp}&aDb\\
m&ab&K&aDb^2\\
\ell&a\sqrt{p/D}&ap&K
\end{array}}
\tag{1}
\]

The extra row and column cover the walker's \(\ell_1\) case.

For one group use \(D=n\). In particular:

- RMS-to-RMS is exactly \(a\).
- RMS-to-max increases by \(\sqrt G\) when the slot holds \(G\) groups.
- Max-to-RMS is unchanged by grouping. Centring reduces it at odd widths.
- Max-to-max is unchanged by grouping, but has a separately optimised constant \(K\).

Neither choice of \(c\) changes the global Lipschitz constants.

### 1.1 Closed form for \(K\)

Define the finite list \(\mathcal C\) of pairs \((A,B)\) by

\[
\begin{aligned}
P=I:\quad & (1,\sqrt n),\\[2mm]
P\text{ centred}:\quad&
\left(
\frac{2k}{n},
\frac{2\sqrt{(n-1)k(n-k)}}{n}
\right),\qquad k=1,\ldots,n-1.
\end{aligned}
\tag{2}
\]

Every pair satisfies \(0<A\le B\).

**Clamped form.**

\[
\boxed{K=a\max_{(A,B)\in\mathcal C}\frac{A+B}{2}.}
\tag{3}
\]

Thus for the uncentred map,

\[
\boxed{K=\frac{1+\sqrt n}{2\max(\sqrt f,\varepsilon)}.}
\]

For the centred map,

\[
K=\frac an
\max_{1\le k<n}\left(k+\sqrt{(n-1)k(n-k)}\right).
\]

Only the two integers surrounding \((n+\sqrt n)/2\), clipped to \([1,n-1]\), need testing. The objective is concave with that continuous maximiser.

**Added form.** Put

\[
t_f=\frac{f}{f+\varepsilon},
\]

and, separately for each pair in (2), define

\[
t_*(A,B)=
\begin{cases}
0&B\le2A,\\[2pt]
\displaystyle\frac{2(B-2A)}{3(B-A)}&B>2A,
\end{cases}
\qquad
t=\max(t_f,t_*).
\]

Then

\[
\boxed{
K=\frac1{\sqrt\varepsilon}
\max_{(A,B)\in\mathcal C}
\sqrt{1-t}\left(A+\frac{B-A}{2}t\right).
}
\tag{4}
\]

This is a closed finite expression in integers, radicals and maxima. Section 6 gives a constant-size candidate set for the centred case if enumerating \(n-1\) integers is undesirable.

In particular, for **uncentred addition without a floor**,

\[
\boxed{
K=\frac1{\sqrt\varepsilon}
\begin{cases}
1&n\le4,\\[3pt]
\displaystyle
\frac{(1+\sqrt n)^{3/2}}{3\sqrt{3(\sqrt n-1)}}&n>4.
\end{cases}
}
\tag{5}
\]

### 1.2 Counterexamples to a dimension-free max constant

For uncentred \(n=9\), the zero-floor max-to-max constants relative to the corresponding RMS constants are

\[
\frac{K_{\rm added}}{a}=\frac43\sqrt{\frac23}>1,
\qquad
\frac{K_{\rm clamped}}{a}=2.
\]

An explicit extremising direction is

\[
h=\mathbf1,\qquad
v=\frac{e_1-h/3}{\|e_1-h/3\|_2},\qquad
x=\sqrt{cs}\,v.
\]

Take \(s=\varepsilon/2\) for addition, and \(s\downarrow\varepsilon^2\) from above for clamping. Evaluate the directional difference quotient along \(h\), taking the perturbation to zero first.

For centred \(n=3\), even the derivative at the origin has max-to-max norm \(4a/3\) at zero floor.

At large \(n\), both projections give

\[
K_{\rm added}
=\frac1{\sqrt\varepsilon}
\left(\frac{\sqrt n}{3\sqrt3}+O(1)\right),
\qquad
K_{\rm clamped}
=\frac1{\varepsilon}
\left(\frac{\sqrt n}{2}+O(1)\right).
\]

These follow from (2)–(4), since \(A\) is bounded, the largest \(B\) is \(\sqrt n+O(1)\), and the maximum of \(t\sqrt{1-t}/2\) is \(1/(3\sqrt3)\).

## 2. Proof of the constants and their sharpness

### 2.1 A floor-safe path argument

The domain \(s\ge f\) is generally nonconvex. Integrating a derivative bound valid only on that domain along the segment between two permitted endpoints would be unsound.

Instead extend the map to the whole group by

\[
\boxed{\widetilde F(x)=d(\max(s,f))Px.}
\tag{6}
\]

This agrees with \(F\) at every permitted endpoint.

In its linear region the derivative is \(aP\). At a smooth point above the floor with \(s>0\), put

\[
v=\frac{Px}{\sqrt{cs}}.
\]

Since \(Ds[h]=2\langle Px,h\rangle/c\), differentiation gives

\[
\boxed{
J=d(s)(P-\beta vv^T),
}
\tag{7}
\]

where

\[
\beta=-\frac{2s d'(s)}{d(s)}
=
\begin{cases}
s/(s+\varepsilon)&\text{added},\\
0&\text{clamped below }\varepsilon^2,\\
1&\text{clamped above }\varepsilon^2.
\end{cases}
\]

At zero the derivative of the extension is \(aP\).

Along any line segment, each group's statistic is a quadratic polynomial in the segment parameter. Split the segment at the crossings of the relevant levels \(f\) and \(\varepsilon^2\). There are finitely many such crossings unless a group's statistic is constant along the segment. In that event its projected velocity is zero and its output is constant.

The pieces join continuously. Integrating the derivative on each smooth piece and summing gives the uniform induced-norm bound for the endpoint difference.

This proves the validity of the Jacobian method globally, across the clamp kink, and on the nonconvex floor domain.

### 2.2 Projection factors and the seven entries of (1) other than \(K\)

Let \(\mathcal P\) denote the block-diagonal projection on a whole slot, and \(\mathcal J\) the slot Jacobian of the extension.

The group Jacobian kills the kernel of \(P\). On its range it has radial eigenvalue \(d(s)(1-\beta)\) and tangential eigenvalues \(d(s)\). Consequently,

\[
0\preceq\mathcal J\preceq a\mathcal P,
\]

and

\[
\|\mathcal J h\|_2\le a\|\mathcal Ph\|_2,
\qquad
|\langle z,\mathcal Jh\rangle|
\le a\|\mathcal Pz\|_2\|\mathcal Ph\|_2.
\tag{8}
\]

The squared length of a row of \(P\) is \(p\), because \(P^2=P=P^T\). Its absolute row sum is \(A_*\).

To compute the max-to-RMS norm of \(P\), maximise \(\|Ph\|_2\) on the unit cube. Convexity permits a maximising sign vector. For centred \(P\),

\[
\|Ph\|_2^2
=n-\frac{(\sum_i h_i)^2}{n}.
\]

The sum of signs has smallest absolute value zero for even \(n\), and one for odd \(n\). This proves the stated formula for \(b\).

On the full slot, the largest Euclidean lengths after applying \(\mathcal P\) to inputs of unit \(r,m,\ell\) norm are respectively

\[
\sqrt D,\qquad \sqrt D\,b,\qquad \sqrt p.
\tag{9}
\]

The last follows from the triangle inequality applied to the columns.

For RMS output, apply the first inequality in (8) and divide by \(\sqrt D\). For max output, test the second inequality against \(z=e_i\). For \(\ell_1\) output, test against sign vectors \(z\).

This gives all seven non-\(K\) bounds in (1).

### 2.3 Witnesses for the linear comparison

Each of those seven bounds is attained by the linear map \(a\mathcal P\).

| Norm pair | Maximising input direction |
|---|---|
| \(r\to r\) | Any nonzero range vector |
| \(r\to m\) | \(\mathcal Pe_i\) |
| \(m\to r\) | A maximising sign vector in every group |
| \(m\to\ell\) | The same repeated sign vectors |
| \(r\to\ell\) | The projection of those repeated signs |
| \(\ell\to r\) | \(e_i\) |
| \(\ell\to m\) | \(e_i\) |

For \(m\to\ell\), equality follows from

\[
h^T\mathcal Ph=\|\mathcal Ph\|_2^2.
\]

The linear \(m\to m\) norm \(aA_*\) is attained by the signs of a row, and the linear \(\ell\to\ell\) norm by its coordinate vector.

These witnesses give actual pairs for the normaliser as well.

**Positive floor.** In each active group take the endpoints

\[
x_\pm=\pm\frac{\sqrt{cf}}{\|Ph\|_2}h.
\]

Use identical allowed values in inactive groups. The witnesses use either one group or equal projected lengths in all active groups. The scaling therefore preserves the desired norm quotient.

Both endpoints have statistic \(f\), and their difference is mapped exactly by \(a\mathcal P\).

This also handles a one-dimensional range, where a tangential derivative argument alone would fail.

**Zero floor.** Take the pair \(0,\delta h\) and let \(\delta\downarrow0\). For the clamp the quotient already equals the linear one at every sufficiently small positive \(\delta\).

### 2.4 Exact max-to-max optimisation

The max-to-max induced norm is the largest absolute row sum. The \(\ell_1\)-to-\(\ell_1\) induced norm is the largest absolute column sum. They agree because every Jacobian is symmetric.

Neither norm mixes blocks, so it suffices to optimise a single group.

Fix a row \(i\). Test on signs \(h\), reversing all signs if necessary to arrange \(h_i=1\). Define

\[
w=Pe_i,\qquad z=Ph,\qquad
A=w^Tz,\qquad B=\|w\|_2\|z\|_2.
\]

For \(P=I\), this gives \(A=1,B=\sqrt n\).

For centred \(P\), let \(k\) be the number of negative signs. Then

\[
A=\frac{2k}{n},\qquad
\|z\|_2^2=\frac{4k(n-k)}{n}.
\]

These are exactly the pairs in (2). The omitted \(k=0\) gives zero.

By (7), the signed row response divided by \(d(s)\) is

\[
A-\beta(w^Tv)(z^Tv).
\]

For a unit vector \(v\) in the range,

\[
\frac{A-B}{2}
\le (w^Tv)(z^Tv)
\le \frac{A+B}{2}.
\]

Indeed, writing hats for unit vectors, the product equals

\[
\frac B4\left(
\langle v,\widehat w+\widehat z\rangle^2
-\langle v,\widehat w-\widehat z\rangle^2
\right).
\]

The two vectors inside the projections are orthogonal, and their squared lengths are \(2\pm2A/B\).

The greatest possible absolute response is therefore bounded by

\[
\boxed{
A+\frac{B-A}{2}\beta.
}
\tag{10}
\]

The midpoint of the response interval is nonnegative. When \(B>A\), the upper endpoint is attained by choosing

\[
v=\frac{\widehat w-\widehat z}
        {\|\widehat w-\widehat z\|_2}.
\tag{11}
\]

When \(B=A\), the bound is simply \(A\), already available through the linear comparison. This deals with the rank-one cases without assuming the existence of a perpendicular vector.

#### Clamped form

In the linear region, the bound is \(aA_*\). In the exterior region, \(\beta=1\), and the largest exterior multiplier is approached as

\[
s\downarrow\max(f,\varepsilon^2).
\]

Its limit is \(a\). Equation (10) now gives (3), which dominates the linear comparison since \(B\ge A\).

#### Added form

Set \(t=s/(s+\varepsilon)\). Then

\[
d(s)=\frac{\sqrt{1-t}}{\sqrt\varepsilon},
\qquad t\ge t_f.
\]

For each pair the function to maximise, apart from the common \(1/\sqrt\varepsilon\), is

\[
\phi(t)=\sqrt{1-t}\left(A+\frac{B-A}{2}t\right).
\]

Its derivative has the sign of

\[
2(B-2A)-3(B-A)t.
\]

Its maximiser on \([t_f,1)\) is exactly the \(t\) given in (4). Testing \(t_f\) on a pair with largest \(A\) also shows that this bound dominates \(aA_*\).

Substitution of \(A=1,B=\sqrt n\) proves (5).

### 2.5 Attainment of \(K\)

If \(K=aA_*\), use the linear witnesses of Section 2.3.

Otherwise choose a winning pair with \(B>A\), the corresponding signs, and \(v\) from (11). Set

\[
x=\sqrt{cs}\,v
\]

in one group.

For addition use \(s=\varepsilon t/(1-t)\), approaching it from above if it is the floor. For clamping approach \(\max(f,\varepsilon^2)\) from above.

At each smooth interior point take \(x,x+\delta h\) for max input, or \(x,x+\delta e_i\) for \(\ell_1\) input. Let \(\delta\to0\) before taking the radius limit.

The chosen row or column gives the claimed quotient. Other groups remain fixed.

For addition at zero floor, a nonzero quotient cannot attain the sharp constants at a finite pair. The same strictness holds for the two \(K\) entries whenever \(K>aA_*\). On any group with changing projection, the statistic along a segment is a nonconstant quadratic. Equality in the relevant exterior bound is possible only at finitely many statistic levels, by (7) and the scalar optimisation above. The linear region is strictly below the bound in the latter case. Integration gives strict inequality.

The displayed sequences have zero limiting gap.

Finally, maximising over slots preserves all constants. Apply the inequalities slotwise and realise the lower bounds by changing a single slot.

## 3. Exact output sizes

Suppose \(\|x\|_r\le R\) on the full slot. Optionally impose the per-group floor \(s_g\ge f\).

Define

\[
\bar s=\frac{nR^2}{c},
\qquad
H=G\bar s-(G-1)f.
\]

Feasibility requires \(\bar s\ge f\), which also suffices when \(P\ne0\).

The exact output suprema are

\[
\boxed{
Y_r=\sqrt{\frac cn Q(\bar s)},\qquad
Y_m=\sqrt{cp\,Q(H)},\qquad
Y_\ell=DbY_r.
}
\tag{12}
\]

With no ball, use \(Q(\infty)=1\).

### 3.1 Whole-space sizes

| Normaliser | RMS size | Max size |
|---|---:|---:|
| Uncentred mean | \(1\) | \(\sqrt n\) |
| Centred mean | \(1\) | \(\sqrt{n-1}\) |
| Uncentred sum | \(1/\sqrt n\) | \(1\) |
| Centred sum | \(1/\sqrt n\) | \(\sqrt{1-1/n}\) |

Thus the general RMS size is **\(\sqrt{c/n}\)**. The general max size is **\(\sqrt{cp}\)**.

Both forms have the same whole-space suprema, and a finite lower floor leaves them unchanged.

### 3.2 Proof and attainment

Projection gives

\[
\sum_{g=1}^G s_g\le G\bar s,
\]

and the squared Euclidean output size of a group is exactly

\[
\|y_g\|_2^2=cQ(s_g).
\]

Both functions \(Q\) are nondecreasing and concave. For addition,

\[
Q'(s)=\frac{\varepsilon}{(s+\varepsilon)^2},
\qquad Q''(s)=-\frac{2\varepsilon}{(s+\varepsilon)^3}.
\]

For clamping, \(Q\) is capped linear.

Jensen's inequality therefore gives

\[
\|y\|_r^2
=\frac{c}{Gn}\sum_gQ(s_g)
\le\frac cn Q(\bar s).
\]

For the max norm, any one group has \(s_g\le H\). Since \(y_g\) lies in the range of \(P\),

\[
|(y_g)_i|
=|\langle Pe_i,y_g\rangle|
\le\sqrt p\,\|y_g\|_2
\le\sqrt{cpQ(H)}.
\]

For \(\ell_1\), testing against signs gives

\[
\|y\|_\ell\le Db\|y\|_r.
\]

All bounds are sharp:

- For RMS, give every group statistic \(\bar s\) and take directions in the range.
- For max, put statistic \(H\) along \(Pe_i\) in one group and leave every other group at \(f\).
- For \(\ell_1\), give every group statistic \(\bar s\) in the direction of a projected maximising sign vector.

Take \(x=u\) in these constructions.

Without a ball, send the relevant statistics to infinity for addition. For clamping, any statistic at least \(\varepsilon^2\) reaches the saturation value.

### 3.3 Sharp changes on a ball intersected with the floor

The requested floor constants are already given by (1)–(4). One can sharpen them further when a finite ball is also available.

If \(\bar s>f\), the four requested constants remain as in (1), with only the following edits to \(K\):

- For addition, cap the optimising \(t\) in (4) at \(H/(H+\varepsilon)\).
- For clamping, use \(K=aA_*\) if \(H\le\varepsilon^2\).

Indeed, on the segment between allowed endpoints, each projected group norm never exceeds the greater endpoint norm. Thus \(s\le H\) throughout the segment, even if it violates the lower floor.

The nonlinear witnesses can use \(f<s<H\) with other groups at the floor and a limit at either boundary.

For the linear comparison at \(f>0\), some of the sign directions have nonzero mean. In range dimension at least two, choose a unit vector \(v\) in the range perpendicular to \(Ph\), and take

\[
x_\pm=
\sqrt{cf-\delta^2\|Ph\|_2^2}\,v
\ \pm\delta h.
\]

Both statistics equal \(f\). The squared raw norm of each endpoint is

\[
cf+\delta^2\|(I-P)h\|_2^2.
\]

Small enough \(\delta\) fits the ball. The rank-one cases have range directions attaining the four linear optima, so the original antipodes fit.

If \(\bar s=f>0\), every group must have statistic \(f\) and \(x=Px\). The map on this set is exactly \(ax\). The four constants become

\[
\begin{aligned}
L_{r,r}&=a,\\
L_{r,m}&=a\sqrt{Dp},\\
L_{m,r}&=
a\begin{cases}
\sqrt{1-1/n}&\text{centred, odd }n,\\
1&\text{otherwise},
\end{cases}\\
L_{m,m}&=a.
\end{aligned}
\]

For the third constant, a maximum of squared length on the mean-zero unit cube occurs with at most one coordinate away from the endpoints. Otherwise vary two interior coordinates oppositely. At odd width the one remaining coordinate must be zero. Balanced signs with that zero give equality. Antipodal pairs in the indicated directions realise the constants.

The singleton \(R=f=0\) has zero changes.

## 4. The fused node rule

The rule should be dispatched in `_Walk.rule` before generic coordinatewise multiplication or division.

### 4.1 Recognition

Match either of the following shapes.

```text
mul(u, rsqrt(add(Red(how, over, sq(u), groups), eps)))

div(u, clamp_min(sqrt(Red(how, over, sq(u), groups)), eps))
```

The required checks are:

1. **Shared numerator.** The numerator and the argument of `sq` must be the same DAG node, or have a proved pointwise identity with identical indexing. Equal bounds or common ancestry are insufficient.
2. **Statistic.** The square is entrywise. The reduction is exactly `mean` or `sum`. Its axes, group split and broadcast form a partition of the slot into disjoint groups of equal positive size. The returned scalar at every numerator entry must be the statistic of that entry's own group.
3. **Dimensions.** Compute \(n\) as the product of the reduced extents divided by the group split count. Compute \(G=D/n\), including unreduced feature axes. Set \(c=n\) for `mean` and \(c=1\) for `sum`.
4. **Slot independence.** No statistic may cross batch or position slots. Verify the executed feature axes and retained group label. Reject unproved reindexing, masks that alter the statistic, or additional mixing under this rule.
5. **Epsilon.** Resolve a positive source-independent scalar, including machine epsilon at the executing dtype. In the inspected term representation the added epsilon can be a `Const` with a resolver, while the clamp threshold can be stored as `attr`.
6. **Optional centring.** If the numerator is exactly

   ```text
   sub(z, Red(mean, over, z, groups))
   ```

   with the identical group partition and broadcast, fuse that subtraction and use the centred formulas with the state of \(z\). Otherwise use \(z=u,P=I\).

The last check avoids charging the generic sum of the two changes in the mean subtraction.

The rule does not depend on the primitive's kind.

### 4.2 Traversal

The inspected walker stores a state for each node in bottom-up order. Its fused rule can read the matched upstream state directly and ignore the generic failure states of the covered denominator nodes for this particular use.

If a walker raises immediately on an unsupported child, pre-match the shape or use demand-driven traversal so that the fused rule runs before descending into the denominator.

Other uses of shared interior nodes still need their own valid rules.

### 4.3 State calculation

Let \(N\) be the working norm and let \(C_s=\mathrm{change}_z[s]\). Each source is measured in its declared source norm.

Use the diagonal entry \(L_{N,N}\) of (1) for changes in the working norm and \(L_{N,m}\) for changes in max.

The following pseudocode also exploits the known top bound.

```text
Rz = size_z                  if N == rms
     size_z                  if N == max
     size_z / sqrt(D)        if N == l1

X = min_known(top_z, max_bound_from_size_z)

R = min_known(Rz, b * X, independent_rms_bound_for_u)
T = min_known(A_star * X, independent_max_bound_for_u)

sbar = n * R^2 / c
H    = G * sbar - (G - 1) * f
V    = min(T, sqrt(c * p * H))

Yr = sqrt((c/n) * Q(sbar))
Ym = V * d(max(f, V^2 / (c*p)))
Y1 = D * b * Yr

size = {rms: Yr, max: Ym, l1: Y1}[N]
top  = Ym

change[s]     = L[N,N]   * C_s
change_top[s] = L[N,max] * C_s
```

Here `max_bound_from_size_z` is \(\sqrt D\,\mathrm{size}_z\) for RMS, and \(\mathrm{size}_z\) for max or \(\ell_1\).

Implementation details:

- Omit missing upper bounds, allowing infinite bounds with the indicated limits.
- Handle the zero projection before evaluating expressions containing \(p\) in a denominator.
- Detect inconsistent floors when \(\bar s<f\).
- For an arbitrary upstream numerator, the default \(z=u,P=I\) needs only its own state.
- If the mean subtraction is matched, the state of \(z\) gives the improved changes. Independently certified bounds on \(u\) can still tighten its sizes.
- The inspected `_State` includes `change_top`, so the cross-norm constants can be recorded directly.
- For a variable node leave `fixed=None`. For a genuinely fixed tensor, evaluate its normalised entries exactly when available. An interval-only enclosure \([-Y_m,Y_m]\) has a safe absolute lower bound of zero. A group norm floor alone proves no positive entry floor.

#### Proof of the top refinement

For any coordinate \(w=|u_{gi}|\),

\[
w\le V,\qquad
s_g\ge\max\left(f,\frac{w^2}{cp}\right).
\]

Thus

\[
|y_{gi}|
\le w\,d\left(\max\left(f,\frac{w^2}{cp}\right)\right).
\]

The right-hand side is nondecreasing in \(w\). It is linear up to the floor transition and proportional to \(\sqrt{Q(w^2/(cp))}\) thereafter.

Consequently the stated \(Y_m\) is sound. Without an additional entry cap it reduces to (12).

For \(P=I\), given just RMS and max bounds on \(u\), these size estimates are sharp. For RMS spread the energy equally. For max put one entry at \(V\), fill its group to squared energy \(\max(cf,V^2)\), and put the other groups at the floor. Feasibility and the definition of \(V\) ensure that the remaining coordinates can accommodate this energy.

#### Proof of change composition

For the working norm,

\[
\begin{aligned}
\|F(z)-F(z')\|_N
&\le L_{N,N}\|z-z'\|_N\\
&\le\sum_s L_{N,N}C_s
           \|x_s-x'_s\|_{N_s}.
\end{aligned}
\]

The max-change proof is identical with \(L_{N,m}\).

In particular, for an arbitrary upstream node in RMS,

\[
\boxed{
\mathrm{change}_y[s]=
\begin{cases}
\mathrm{change}_u[s]/\sqrt{f+\varepsilon}
 &\text{added},\\[3pt]
\mathrm{change}_u[s]/\max(\sqrt f,\varepsilon)
 &\text{clamped}.
\end{cases}}
\tag{13}
\]

These universal multipliers are sharp already for identity upstream on the corresponding domains. A particular upstream node can have smaller changes because its image may omit all extremising directions. Its size and change bounds alone need not reveal that fact.

When an independently certified complete max-change map exists, it supplies another valid estimate through the max-input row of (1). Taking the smaller of two whole estimates is sound. Taking sourcewise minima of two joint inequalities needs separate justification, for example valid one-source estimates and a telescoping path. A conditional floor domain need not be a product domain.

### 4.4 Representing the constants in the bound language

The exact formulas are monotone in the appropriate upper-bound and reciprocal-floor variables.

Some have no exact single-monomial representation. For example, \(\sqrt{G(n-1)}\), the odd-width projection factor, and (4) cannot generally be represented by one monomial.

Retain exact numerical values at the resolved extents, alongside justified growth metadata. Important growth factors include

| Quantity | Growth in group width |
|---|---|
| RMS-to-RMS | \(n^0\) |
| RMS-to-max | \(\Theta(\sqrt{Gn})\) |
| Max-to-RMS | \(n^0\) |
| Max-to-max | \(\Theta(\sqrt n)\) |
| RMS size, mean | \(n^0\) |
| RMS size, sum | \(n^{-1/2}\) |
| Max size, mean | \(\Theta(\sqrt n)\) |
| Max size, sum | \(n^0\) |

If the symbolic `Bound` algebra cannot express the exact saturating size functions, safe fallbacks are

\[
Y_r\le\min(aR,\sqrt{c/n}),
\]

\[
Y_m\le\min(aT,\sqrt{cp},\sqrt{Dp}\,Y_r).
\]

For the reciprocal RMS floor symbol \(q=1/\rho\), the exact clamp multiplier is

\[
a=\min\left(\frac1\varepsilon,\sqrt{\frac cn}\,q\right).
\]

For addition,

\[
a=\frac{q}{\sqrt{\varepsilon q^2+n/c}}
\le\min\left(\frac1{\sqrt\varepsilon},\sqrt{\frac cn}\,q\right).
\]

The latter fallback loses at most a factor \(\sqrt2\), by comparing the sum of two nonnegative quantities with their maximum.

For the added max-to-max multiplier, another safe fallback is

\[
K\le\min\left(K|_{f=0},\
a\max_{\mathcal C}\frac{A+B}{2}\right),
\]

directly from (10). The exact answer remains (4).

## 5. Optional gain and fixed multiplier

Let

\[
o=\kappa\,y\odot Bg,
\]

where \(B\) now denotes the checked broadcast, \(\gamma=|\kappa|\), and the gain has declared norm bound \(M\) at both endpoints.

Write \(C^j_s\) for the ungained change in output norm \(j\), and \(Y_j\) for its size.

### 5.1 General gain rule

For a max-measured gain put \(\lambda=1\). For an RMS-measured gain on \(q\) equally weighted parameter entries put \(\lambda=\sqrt q\).

In both cases,

\[
\|Bg\|_m\le\lambda M.
\]

For balanced broadcasting, where each gain entry occurs equally often in a slot, also \(\|Bg\|_r\le M\).

Define the following bounds for the gain-to-output map with \(y\) held fixed:

\[
E_m=\lambda Y_m,
\]

\[
E_r=
\begin{cases}
Y_r&\text{max gain},\\
\min(\lambda Y_r,Y_m)&\text{balanced RMS gain},
\end{cases}
\qquad E_\ell=\lambda Y_\ell.
\]

For arbitrary copying, \(E_j=\lambda Y_j\) is always safe.

For \(j=N\) and \(j=m\), return

\[
\boxed{
\begin{aligned}
\mathrm{size}^j_o&=\gamma M E_j,\\
C^j_{o,s}
&=\gamma\left(
\lambda M C^j_s+\mathbf1_{\{s=W\}}E_j
\right).
\end{aligned}}
\tag{14}
\]

Use the max size as `top`. For balanced broadcast and RMS output, the first term also admits the bound \(M C^m_s\) when supplied by the same underlying change estimate.

With no gain, simply multiply all ungained bounds by \(\gamma\).

To prove (14), expand

\[
y\odot Bg-y'\odot Bg'
=(y-y')\odot Bg+y'\odot B(g-g').
\]

Apply the corresponding Hölder pairs to the two terms. The alternate RMS estimate uses the max norm of \(y'\) and the RMS of the broadcast gain difference.

The formula accounts for both paths when the same parameter \(W\) already enters the numerator.

For a max-measured independent gain, the constants are sharp on the canonical domains. Choose a constant gain for the through-input term, or vary every gain coordinate together for the gain-change term.

### 5.2 Sharp RMS-gain rule for a shared gain vector

There is a useful improvement over the generic product estimate.

Suppose the ordinary gain vector has \(q=n\) entries and is shared across all \(G\) groups. More generally, allow \(q\) gain entries with distinct entries within each group, each used in \(h=D/q\) groups. This includes independent per-feature gains with \(q=D\).

For RMS output the sharp gain-change constant before \(\kappa\) is

\[
\boxed{
E_r=
\sqrt{cp\,Q\left(f+\frac Gh(\bar s-f)\right)}.
}
\tag{15}
\]

On the whole space set \(Q=1\).

For the ordinary shared gain \(h=G,q=n\), this becomes

\[
\boxed{E_r=\sqrt{np}\,Y_r.}
\]

For max output retain \(E_m=\sqrt q\,Y_m\).

For the through-input change in RMS output, replace the first term \(\lambda M C^r_s\) in (14) by

\[
\boxed{
M C_s
\begin{cases}
a\sqrt{qp}&\text{upstream change measured in RMS},\\
K&\text{upstream change measured in max}.
\end{cases}}
\tag{16}
\]

These through-input coefficients are sharp on the global and floor-only domains.

**Proof.** Let \(I_j\) be the \(h\) copies of gain coordinate \(j\). For any slot vector \(w\),

\[
\sup_{\|g\|_{r_q}\le1}\|w\odot Bg\|_r
=
\max_j\left(\frac1h\sum_{i\in I_j}|w_i|^2\right)^{1/2}.
\tag{17}
\]

Square both sides and concentrate the gain's squared budget \(q\) in a maximising coordinate. The analogous max-output supremum is \(\sqrt q\,\|w\|_m\).

Apply (17) first to \(w=y\). The \(h\) selected groups have average statistic at most

\[
\frac{G\bar s-(G-h)f}{h}.
\]

The coordinate estimate of Section 3 and Jensen's inequality give (15). Equality is realised by giving those groups equal energy along their corresponding \(Pe_i\) directions, leaving the remaining groups at the floor. Concentrate the gain on the selected coordinate.

Next take \(w=y-y'\). A selected coordinate in group \(g\) satisfies

\[
|w_i|\le a\sqrt p\,\|\Delta z_g\|_2.
\]

Summing in (17) gives the factor

\[
a\sqrt{\frac{Dp}{h}}=a\sqrt{qp}
\]

against the slot RMS input difference. Concentrating the input change in one selected group gives the lower bound using the RMS-to-max witness.

Against max input, every selected coordinate has change at most \(K\|\Delta z\|_m\). Repeat the max-to-max witness in all the selected groups, permuting the selected coordinate as needed. This attains the factor \(K\).

Thus the generic through-input estimate \(\sqrt q\,Ma\) loses a factor \(1/\sqrt p\) for centring. Using only \(Y_m\) for the shared RMS gain-change estimate can lose a factor

\[
\frac{Y_m}{\sqrt{np}\,Y_r}
\]

on a nonzero ball.

If a gain entry is repeated within the same group, those copies share a single energy budget. Equation (17) still holds for equal copy counts, but (15)–(16) require the stated distinct-within-group hypothesis. The general rule (14) remains sound.

## 6. Further closed forms for the centred max constant

Two useful width thresholds follow from the formulas above.

### 6.1 Clamping first exceeds the linear comparison at \(n=6\)

By concavity of the centred objective in (3), the maximum is strictly greater than the value at \(k=n-1\) precisely when the value at \(n-2\) is greater, for \(n\ge3\).

This condition reduces to

\[
2(n-1)(n-2)>n^2.
\]

It holds exactly for integers \(n\ge6\). At \(n=2\) there is only one pair.

### 6.2 Addition at zero floor first exceeds it at \(n=58\)

Put

\[
q=\frac BA=\sqrt{\frac{(n-1)(n-k)}{k}}.
\]

If \(q\le2\), there is no improvement over \(aA_*\). Otherwise the optimised value for that pair divided by \(a\) is

\[
A M(q),\qquad
A=\frac{2(n-1)}{n-1+q^2},\qquad
M(q)=\sqrt{\frac{(q+1)^3}{27(q-1)}}.
\]

Strict improvement requires

\[
M(q)>1+\frac{q^2-1}{n}.
\]

For \(n\le57\), it suffices to rule this out at 57. Squaring and clearing positive denominators reduces the desired inequality to the nonnegativity of

\[
\frac{27(q-1)(q^2+56)^2-57^2(q+1)^3}{9}.
\]

With \(w=q-5\), this polynomial is

\[
756+135w+1506w^2+665w^3+72w^4+3w^5.
\]

It is positive for \(w\ge0\). For \(w=-v\), \(0\le v\le3\), group it as

\[
756-135v+v^2(1506-665v+72v^2-3v^3).
\]

The coefficient in parentheses decreases to \(78\), and \(756-135v>0\). This proves the upper bound through width 57.

For every \(n\ge58\), there is an integer \(k\) with

\[
z=k/n\in[17/25,7/10],
\]

since this interval for \(k\) has length \(n/50>1\).

Test \(t=1/2\) in (4). Strict improvement for that test is equivalent to

\[
3z+\sqrt{(n-1)z(1-z)}>4\sqrt2(1-1/n).
\]

At \(n=58\), the left side is concave in \(z\) and exceeds \(11119/2000\) at both endpoints, while the right side is smaller than that rational. These inequalities follow by squaring.

For fixed \(z\) in the interval, the derivative of the left side with respect to \(n\) is at least

\[
\frac1{5\sqrt{n-1}}>\frac{4\sqrt2}{n^2},
\]

the derivative of the right side. Therefore the strict improvement persists at every larger width.

So even multiplying the RMS constant by the full max norm of the centring projection is insufficient in general.

### 6.3 Constant-size candidate set for centred addition

Equation (4) can be evaluated without looping over all \(k\).

Continue to use \(q=B/A\), put \(m_0=n-1\), and relax \(k\) temporarily to a real variable. Then

\[
q\in[1,m_0],\qquad k=\frac{nm_0}{m_0+q^2}.
\]

Form a candidate set consisting of

- the endpoints \(1,m_0\) and \(q=2\);
- \(q=(4-3t_f)/(2-3t_f)\) if \(t_f<2/3\);
- the real roots of the following two equations:

\[
t_f(m_0-q^2)-2(2-t_f)q=0,
\]

\[
q^3+2q^2-(m_0+2)q+2m_0=0.
\]

Discard candidates outside \([1,m_0]\). At every remaining candidate test the floor and ceiling of \(k=nm_0/(m_0+q^2)\) in (4).

To prove sufficiency, on the floor branch the objective is proportional to

\[
\frac{2-t_f+t_f q}{m_0+q^2},
\]

whose stationary points solve the quadratic. On the free branch the objective is proportional to

\[
\frac{M(q)}{m_0+q^2},
\]

whose logarithmic derivative is

\[
\frac{q-2}{q^2-1}-\frac{2q}{m_0+q^2}.
\]

Its stationary points solve the cubic. The additional candidate accounts for the branch switch. Between candidates the objective is monotone in \(q\), hence also monotone in \(k\). The adjacent integers therefore suffice.

---

## 7. Consequence for the existing calculus

The essential RMS implementation is particularly simple. Once the shared numerator and its statistic have been recognised, the normaliser contributes the following state before any gain:

\[
\boxed{
\begin{aligned}
\mathrm{size}_y
&\le \sqrt{\frac cn Q\left(\frac{nR^2}{c}\right)},\\
\mathrm{top}_y
&\le\sqrt{cp\,Q\left(\frac{GnR^2}{c}-(G-1)f\right)},\\
\mathrm{change}_y[s]&=a\,\mathrm{change}_z[s],\\
\mathrm{change\_top}_y[s]&=a\sqrt{Gnp}\,\mathrm{change}_z[s].
\end{aligned}}
\]

Here \(R\) bounds the RMS of the numerator, and \(z\) is either that numerator or its matched pre-centring node. Section 4 supplies the additional top refinement and the other working norms. Section 5 composes the parameter and fixed gain.

For `F.normalize` with \(c=1\), clamp threshold \(\varepsilon=10^{-3}\), and no floor, the resulting RMS-to-RMS certificate is exactly

\[
\boxed{1/\varepsilon=1000.}
\]

It is attained on any sufficiently small nonzero input paired with zero.

One implementation detail remains outside this derivation. The automatic approval system rejected both attempts to save the proof into the empty workspace answer file, reporting an approval-request failure. I verified that the file remained empty. No repository files were changed. The complete result above is ready to implement as a fused `_Walk.rule`.