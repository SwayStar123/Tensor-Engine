# P498 — Propagation shares: solving the equations versus running the iteration

## Verdicts

1. **No general uniqueness.** Agreement from nothing built and everything built is not a uniqueness certificate for the nonmonotone map. Even a unique fixed point need not be visited, or approached, from either start. There is a necessary-and-sufficient finite test for uniqueness on the whole specified box (§2), and useful structural certificates that do not require solving for every point (§§1, 3–4).
2. **Yes, an exact finite algorithm**, with an important domain qualification. An ordinary real expression does not automatically define a function at \(-\infty\). For finite shares and for closed rational polyhedral rules on infinite faces, the answer is a finite union of rational polyhedra, with face tags as needed. Strict guards can also be handled, retaining strict inequalities. This is not in general a list of rational points. For \(P\) supplied closed affine pieces on a finite-coordinate domain, \(O((k+1)P)\) rational LP calls suffice, including uniqueness. Unbounded-time **orbit** questions are different (§5).
3. **Select on the solution set, not on the trajectory.** Better still, test whether the coefficients to be returned are the same on the entire solution set. If not, report ambiguity or state a selection premise. A monotone upper bound need not solve the original equations (§§7–8).
4. **The displayed scalar slice has exactly the stated fixed point. The joint MoE map is not specified by the slice and the three-cycle.** For a continuous self-map of the compact extended box there is always a joint fixed point; under an effective finite floor as in §1 it is finite if the implied shares are finite. Neither its value nor uniqueness follows from the trace. Without suitable hypotheses even finite existence can fail. Section 6 proves these statements by explicit completions and gives a separate, reproducible joint witness for a precisely specified repository map.

The distinction that matters most is between *a self-consistent derivation*, *the only self-consistent derivation*, and *the only answer common to all self-consistent derivations*. The last can be proved without the second.

## 1. Which box, and why should there be a solution?

Write
\[
 D=(-\infty,0]^k\subset\mathbb R^k,\qquad
 E=[-\infty,0]^k,\qquad \bot=(-\infty,\ldots,-\infty).
\]
Use the product order; on \(E\) use the product topology of the extended intervals. Thus \(x_i\mapsto e^{x_i}\), with \(e^{-\infty}=0\), identifies \(E\) with the cube. A **finite box** below will mean a closed bounded real box. A fixed point *in* a domain need not presuppose that the domain is invariant; statements about iteration on it do.

A finite max/min/rational-affine circuit on real inputs gives a continuous piecewise-affine map (CPWA), globally Lipschitz. Induct on the gates, subdividing where affine arguments compare; the Lipschitz assertion follows either by composition or by splitting a segment among the pieces. Rational here includes the intercepts. For symbolic ray rates treat them as further variables with rational coefficients, not arbitrary real constants given by an oracle.

* A continuous self-map of a nonempty finite box has a fixed point by Brouwer, as does a continuous self-map of \(E\), by the cube identification. A continuous self-map of \(D\) with image in a finite box in \(D\) likewise has a finite fixed point, by restriction.
* On \(D\) alone, \(F(x)=x-1\) is a self-map without a fixed point. Its continuous extension fixes exactly \(-\infty\). Conversely \(F(x)=x/2\) is a strict contraction on \(D\) with just the finite fixed point 0, but its extension fixes \(-\infty\) too. One must specify where uniqueness is claimed.
* At \((-\infty,-\infty)\), \(\min(0,x-y)\) has no continuous value: compare \((-t,-t)\) and \((-2t,-t)\). Even artificial intermediate indeterminacies such as \(x-x\) can occur in an expression for a perfectly extendible function. Treating every indeterminate operation by a default is not an expression-independent extension. Either use a proved continuous extension, specify the semantics on each pattern of absent shares (e.g. a structural zero with its own rules), or solve only the finite problem. Section 2 gives an extension test, not just a requirement to assume extendibility.

### 1.1 A sharper finite-existence test at the bottom

Suppose \(F:D\to D\) is Lipschitz and extends continuously to \(E\), denoted by the same letter. For \(s\in E\) let \(I(s)=\{i:s_i=-\infty\}\). Then

\[
 I(F(s))=T(I(s))
\]
for a **monotone map on masks**, even though the share map need not be monotone. Starting with all indices, iterate \(T\) to its stationary mask \(I_*\) (at most \(k\) strict drops). There exists a fixed point with mask **exactly** \(I_*\), and every fixed point's mask is contained in \(I_*\). In particular,
\[
 \boxed{\text{All extended fixed points are finite}
 \quad\Longleftrightarrow\quad F^k(\bot)\text{ is finite in every coordinate}.}
\]
In this case there is at least one finite fixed point. A nonempty \(I_*\) does not exclude additional finite fixed points.

**Proof.** Approximate two inputs with the same mask by replacing all absent coordinates by \(-t\). The distances stay bounded, so the output distances stay bounded on these finite approximants. Divergence to \(-\infty\) must occur in the same coordinates. This defines \(T\). If \(I\subset J\), send the additional coordinates of \(J\setminus I\) to \(-\infty\) while keeping mask \(I\) at each step. By continuity every output coordinate absent throughout remains absent. Hence \(T(I)\subset T(J)\). The descent from the full mask follows, and by induction it dominates every fixed mask. The closed face with at least the coordinates \(I_*\) absent maps into itself and is a cube, so has a fixed point. Its mask can be no larger than \(I_*\). This proves all assertions. \(\square\)

In fact if \(F^m(\bot)\) is finite then \(F^m(E)\) is contained in a finite box: use mask monotonicity and compactness. No corresponding comparison of the *values* of the shares was used. This argument need not apply to a discontinuous implementation of structural zeros.

### 1.2 An exact reduction particularly suited to the gain in the question

Let \(C_i(s)=\max(s_i,L_i)\) for finite \(L_i\le 0\), \(B=\prod_i[L_i,0]\). Suppose the full implication map factors as
\[
 F=H\circ C,\qquad H:B\to E.
\]
Then the fixed points of \(F\) and of \(G=C\circ H:B\to B\) are in bijection by \(s\mapsto C(s)\), \(z\mapsto H(z)\). Indeed \(F(s)=s\) implies \(G(C(s))=C(s)\) and \(H(C(s))=s\); the converse follows by reversing the roles. More generally \(CF=GC\), \(HG=FH\); these send periodic orbits to periodic orbits of the same minimal period (each round trip advances one step). If \(G\) is continuous there is a fixed point, and if \(H\) is finite-valued all fixed points of \(F\) are finite. One must **lift** by \(H\), not report the floored value as the actual share.

For the whole-change gain
\[
 \max(f_i/2,f_i-f_o/2+s)
\]
the finite floor is \(L=\min(0,(f_o-f_i)/2)\): all \(s\le L\) read identically. For several such reads use the smallest applicable floor, uniformly over other unknowns if necessary. This proves the factorization if *all* dependence is through these floored reads. It does not prove it for a separately read coherent term, a branch testing absence, an LP policy using the raw shares, or a changing fan with no uniform bound. In particular, see the distinction between whole and part reads in `tensor_engine/rules.py:propagation_gain`. For a proposed floor, factorization is itself testable: since \(C\) is the identity on \(B\), the necessary and sufficient identity is \(F(s)=F(C(s))\) everywhere, with \(H=F|_B\). Search for a coordinate difference between these two circuits by the piece tests below, including on any specified faces. Proving this identity is much better than imposing an arbitrary numerical cutoff.

## 2. A complete test and exact output (questions 1 and 2)

### 2.1 Finite inputs

Use a closed rational polyhedral domain such as \(D\) or a finite rational box. Enumerate consistent active choices through the circuit in topological order. At a binary max selecting the first argument append the inequality first \(\ge\) second; reverse it at a min, and do the symmetric thing for the other choice. Substitute earlier chosen affine expressions, or keep gate variables with affine equations. **Keep ties.** After intersection with the domain write the resulting closed pieces as
\[
 P_j=\{x:B_jx\le d_j\},\quad F(x)=A_jx+b_j\ \text{on }P_j.
\]
Empty pieces may be pruned. On overlaps both formulas are valid. Define
\[
 S_j=\{x:B_jx\le d_j,\quad (I-A_j)x=b_j\}.                 \tag{1}
\]
Then
\[
 \operatorname{Fix}(F)=\bigcup_j S_j.                    \tag{2}
\]
Indeed each input follows at least one admissible choice path, and induction through the gates proves every such path computes the expression on its region. On that region the fixed-point equation is exactly (1). This proves both inclusions, including for points on lower-dimensional faces.

Here is a sharp necessary-and-sufficient condition, with no dynamical or generic-position hypotheses:

* Some \(S_j\) is feasible.
* For **one** witness \(p\) from a feasible piece, on **every** nonempty \(S_j\), for each \(i\), both maxima of \(x_i-p_i\) and \(p_i-x_i\) are \(\le0\), counting unbounded above as failure.

The second condition forces every coordinate to agree and is necessary if the solution is unique. Equivalently, each nonempty piece has zero coordinate widths and their singleton values coincide. This works unchanged with gate variables or other auxiliary witnesses, testing only the coordinates of interest. A witness and these upper bounds, and infeasibility for discarded pieces, constitute a checkable uniqueness proof. If a bound fails take another feasible point with a strictly different coordinate.

In particular, invertibility of every \(I-A_j\) gives at most one candidate **per piece**, not globally. For example in deficit coordinates \(u=-s\) the self-map
\[
 f(u)=\min(1,\max(0,2u-1/2)),\quad u\ge0
\]
fixes \(0,1/2,1\), with slopes only 0 and 2. Conversely a singular piece can cut out a singleton by its inequalities. On the square \([0,1]^2\) take
\[
 f(u,v)=(\min(u,v),0).
\]
The only fixed point has \(v=0,\ u=0\), although on the full-dimensional piece \(u\le v\) the first equation is an identity.

**What “over the rationals” means.** Output (1) for every nonempty piece, not an enumeration of individual points. It describes all real solutions; intersect with \(\mathbb Q^k\) for all rational solutions. Nonempty rational polyhedra have rational points, and if there are two distinct solutions there are two distinct rational ones. For instance, eliminate variables by pairing affine upper and lower bounds (Fourier–Motzkin); every projected inequality is rational and on back substitution a nonempty interval with rational finite endpoints admits a rational choice. The same proof works with strict inequalities, making a comparison strict when either paired bound is strict. Thus a real coordinate difference can also be witnessed rationally using two copies and a strict inequality. A unique finite solution is rational. The identity map shows why not every solution has rational coordinates or can be listed.

**Cost.** With \(P\) supplied pieces, at most \(m\) defining inequalities per piece, and rational data of bit length bounded by \(L\) per entry, (1) costs one feasibility test and at most \(2k\) optimizations per piece, plus writing the output. Thus the bit cost is \(O((1+2k)P\,\mathrm{LP}(k,m+O(k),L'))\) up to polynomial bookkeeping, where \(\mathrm{LP}\) is polynomial by rational linear programming and \(L'\) allows the polynomial-size witness; with auxiliaries use the actual variable and row counts. One can optimize the coordinates themselves and compare after, without adding \(p\) to the LPs. The H-descriptions have linear total size in the expanded data plus the equations. No vertex enumeration is required. With \(h\) binary decisions there are at most \(2^h\) choice patterns; for larger arities use the product of the arities. Many may be redundant. A bound in the number of supplied pieces is **not** a bound for discovering a minimal subdivision of a succinct circuit. Gate variables keep each pattern polynomial in input size. A dual certificate for \(c^Tx\le\beta\) on \(Mx\le d\) is \(\lambda\ge0,\ \lambda^TM=c^T,\ \lambda^Td\le\beta\); for emptiness take \(c=0,\ \lambda^Td<0\). Soundness is multiplication and addition; completeness is LP duality/Farkas, with equalities written both ways. A checker must also verify coverage of the branch tree.

### 2.2 Infinite coordinates

If semantics on masks are given as piecewise rational affine rules, enumerate the input masks \(I\). Retain just output pieces with the same mask and apply (1) in the remaining coordinates. Two different masks each admitting a solution already witness nonuniqueness. There are at most \(2^k\) masks, and the LP bound applies to the **total** supplied pieces. For strict guards test feasibility with common slack \(\epsilon\) on all strict inequalities, \(0\le\epsilon\le1\), maximizing \(\epsilon\) and requiring a positive optimum. To test differences use the same strict-feasibility trick. For arbitrary unspecified face rules there is no such decision problem defined by the real expression alone.

Here is an exact alternative when the intended meaning is the continuous extension of the real map. First check \(F(D)\subset D\) by LP if a self-map is required. For each nonempty finite graph piece
\[
 Q_j=\{(x,y):x\in P_j,\ y=A_jx+b_j\}\subset D\times D
\]
take its closure in \(E\times E\), **before** imposing equality of input and output. For any proposed set \(J\) of infinite coordinates among the \(2k\) coordinates, put \(K=J^c\). Its stratum in this closure is empty unless
\[
 \exists d\in\operatorname{rec} Q_j:\quad d_K=0,\quad d_J\le-\mathbf1.       \tag{3}
\]
If (3) holds, the finite part of the stratum is precisely \(\pi_K Q_j\). Here \(\operatorname{rec}\{z:Mz\le b\}=\{d:Md\le0\}\).

**Proof.** A projected polyhedron is a closed polyhedron by elimination, so a finite limit belongs to the projection. For necessity of (3), a converging sequence as specified has bounded \(K\)-coordinates. Intersect \(Q_j\) with a large finite bound on those coordinates and impose \(z_i\le-t\) for \(i\in J\). The LP maximizing \(t\) is unbounded, hence has a recession direction with positive \(t\)-component; normalize it to 1. This gives (3). The LP fact follows also by Farkas: if the homogeneous inequalities with objective gain at least 1 were infeasible, a nonnegative combination of the original rows would bound the objective. For sufficiency, from any lift in \(Q_j\) add arbitrarily large positive multiples of \(d\). For \(J=\varnothing\) take \(d=0\). \(\square\)

The union of these closures is the graph closure, since there are finitely many pieces. It projects onto all \(E\) by compactness and density. It is the graph of a continuous extension **iff it is single-valued**: necessity follows by continuity, and a single-valued closed graph here gives continuity because the target is compact (take convergent subsequences). To check this, compare pairs of strata with equal input masks and equal finite inputs. A feasible pair with different output masks, or with a strict difference in a finite output coordinate, is a counterexample. Keep projected-away variables as independent LP witnesses. For a known extension skip this validation. For fixed points use only \(J\) with matching input and output masks and impose equality on the remaining finite coordinates of the projection. Do not equate the discarded finite lifts: \(x\mapsto x-1\) illustrates the error of closing only the *finite fixed set*.

There are at most \(4^kP\) graph strata, so a crude validation bound is \(O((k+1)16^kP^2)\) LP calls; for fixed points given extendibility \(O((k+1)2^kP)\) suffice, including (3). These are bounds with extended formulations, not on the size of explicitly eliminated facet lists. For an expression not constrained to have nonpositive outputs, the same extension test into \([-\infty,+\infty]^k\) allows a positive-infinity tag on output coordinates with \(d_i\ge1\) instead; use at most \(6^kP\) strata, reject positive outputs for a self-map, and keep only matching tags for fixed points. In this variant use compactness of the larger target.

### 2.3 Why succinct circuits can be hard

Here and below a deficit \(u=-s\ge0\) is just a sign change; convert any deficit map \(f\) back by \(F(s)=-f(-s)\). On a compact cube, nonuniqueness of a self-map given by a rational circuit is NP-complete (uniqueness coNP-complete). For finite existence on the unbounded orthant the problem is NP-complete even for self-maps. The upper bounds follow by guessing one or two active patterns and testing the rational LPs, splitting a difference by coordinate and sign.

For hardness, let a nonempty CNF with nonempty clauses have variables \(x_i\). Put \(C(x,t)\) equal to the min over clauses of the max of literal values, using \(x_i\) for positive and \(t-x_i\) for negative. On \(0\le x_i\le t\), \(t>0\), \(C(x,t)=t\) iff each clause has a literal at value \(t\). These witnesses consistently give a satisfying assignment (set \(x_i=t\) true, \(x_i=0\) false, fill intermediate variables arbitrarily); conversely a satisfying assignment scaled by \(t\) works. On the cube use
\[
 x_i'=\min(x_i,t),\qquad t'=\max(0,\min(t,C(x,t))).
\]
The origin is fixed and is the only fixed point at \(t=0\); fixed points with \(t>0\) exist exactly for satisfiable formulas. This can also be extended to all nonnegative inputs by clipping the inputs to the cube, including at infinity. For finite existence use \(z_i=\min(x_i,1)\) on the nonnegative orthant and output \(x_i'=z_i,\ w'=w+1-C(z,1)\) for an extra nonnegative coordinate \(w\). A finite fixed point exists exactly for satisfiable formulas. These are polynomial-size reductions from CNF satisfiability. Self-mapping is a promise here; for the cube one may equivalently put a clipping gate on every output in the definition of the input format. They do not contradict automatic existence on a compact invariant cube.

## 3. When can one certify uniqueness more structurally?

### 3.1 Endpoint tests and what invalidates them

For an order-preserving self-map of a box with bottom and top, every fixed point lies between the iterates of the endpoints at every time, by induction. The lower iterates increase and the upper iterates decrease. With continuity on a compact box their limits are fixed, hence least and greatest. Even without continuity, exact meeting proves uniqueness: at the meeting time the iterate map is constant, and its constant value is fixed by commutation with \(F\). For an order-reversing map the endpoints exchange their bounding roles on odd steps; apply the argument to \(F^2\). If the two trajectories have a common limit and \(F\) is continuous this still proves uniqueness. For an antitone map, the lower and upper even limits \(l,u\) satisfy \(F(l)=u,\ F(u)=l\) by continuity and extremality (or the odd subsequences). To see the equality carefully, \(F\) is an order-reversing involution on \(\operatorname{Fix}(F^2)\), so takes the least element to the greatest. A nontrivial endpoint two-cycle need not mean nonunique **\(F\)**-fixed points.

For general CPWA maps even **one-step endpoint agreement at a fixed point** fails as a uniqueness test. In deficits put
\[
 f(u)=\max(0,\min(u,2-u)),\quad u\ge0,\quad f(+\infty)=0.
\]
Both \(0,+\infty\) go to 0; the whole interval \([0,1]\) is fixed. The same works on \([0,2]\). Even **isolated** solutions and agreement strictly away from both ends are easy: on \([0,5]\) let \(f(u)=1+\max(0,3-3|u-3|)\). Both endpoints go to 1. Yet on the flat part, the rising part \(3u-5\), and the falling part \(13-3u\) there are respectively the three fixed points \(1,5/2,13/4\). Being monotone *with the other scales frozen* gives no sandwich for a map that re-solves those scales. Without further constraints on the scale update, even the factorization \(F(s)=H(s,\theta(s))\) with \(H(\cdot,\theta)\) monotone excludes none of these examples: one could take \(\theta(s)=F(s)\), \(H(s,t)=t\).

### 3.2 A sharp robust matrix criterion, without requiring iteration to converge

Here is a useful stronger guarantee than uniqueness for one right-hand side. On a full-dimensional closed real box (possibly unbounded) let \(R(x)=x-F(x)\). Write \(M_j=I-A_j\) on the full-dimensional pieces intersecting the interior in full dimension. Call a matrix a \(P\)-matrix if all its nonempty principal minors are positive. Then the following are equivalent:

1. All the \(M_j\) are \(P\)-matrices.
2. For **every** nonempty closed real subbox \(B\) (allow fixed coordinates) and every constant vector \(c\), the coordinatewise clipped equation
   \[
   x=\operatorname{clip}_B(F(x)+c)
   \]
   has exactly one solution.

Allow unbounded intervals here, clipping only at finite endpoints. In fact it is equivalent to test just compact subboxes in 2. In particular 1 gives exactly one finite fixed point on any such invariant box, including \(D\) if invariant: the clipping is then redundant at \(c=0\). Without invariance one gets at most one ordinary root and must check existence. This argument makes no assertion excluding additional roots at \(-\infty\). It costs up to \(2^k-1\) determinant tests per piece. It is not necessary for a particular unperturbed equation: \(f(u)=\max(0,2u-3)\) on \([0,2]\) fixes only 0 but has slope 2 on a subinterval.

**Proof of sufficiency.** Discard fixed coordinates, restricting the residual to the active ones. If none are left the assertion is trivial. On a face or tie use the restriction of any incident full-dimensional affine formula valid there, subdividing if needed; the residual matrices on free coordinates are principal submatrices. This works since the closures of the full-dimensional pieces cover the box and formulas agree on overlaps. Subtract \(c\) from \(R\), which does not change the matrices. The clipped condition in a free coordinate is residual zero in the interior, nonnegative at the lower end and nonpositive at the upper end.

Eliminate coordinate 1. For fixed remaining coordinates \(z\), the first residual is strictly increasing in \(x_1\) (each segment slope \(M_{11}>0\)), so exactly one \(x_1=h(z)\) satisfies its clipped condition: choose the appropriate endpoint or the unique zero. At a missing endpoint the residual tends to the corresponding signed infinity, since there are finitely many slopes with a common strictly positive lower bound. This also proves the one-dimensional case. The graph of \(h\) is a finite union of closed polyhedra, obtained by imposing a finite endpoint and its sign or the affine zero on each piece. On a projected piece \(h\) is constant at an endpoint or given by solving the affine zero. These projections are closed polyhedra by elimination, and the finitely many formulas agree on overlaps by uniqueness, hence \(h\) is continuous (a closed set has a finite union of closed preimages). Substitution into the other residuals thus gives continuous piecewise-affine residuals with linear parts, writing \(J=\{2,\ldots,k\}\),
\[
 M_{JJ}\quad\text{or}\quad M_{JJ}-M_{J1}M_{11}^{-1}M_{1J}.
\]
Both are \(P\)-matrices: each principal minor on \(S\subset J\) of the second is \(\det M_{\{1\}\cup S,\{1\}\cup S}/M_{11}\) by row elimination. Induct on the reduced clipped residual problem in dimension one less and lift by \(h\). This proves existence and uniqueness.

**Proof of necessity.** Suppose some nonempty principal submatrix \(M_{SS}\) on an open piece has nonpositive determinant. Then \(\det(M_{SS}+tI)=0\) for some \(t\ge0\), by the sign at zero and the positive leading term. Take a nonzero kernel vector, extend by zeros off \(S\), and scale to \(v\) so \(x\) and \(y=x+v\) are both in that piece's interior. Let \(B\) have these two points as opposite corners (freeze equal coordinates) and \(c=R(x)\). Then \(x\) solves the shifted equation before clipping. At \(y\), \(R(y)-c=Mv\) equals \(-tv_i\) in each moving coordinate \(i\), with just the signs required at the opposite endpoints. Thus \(y\) solves the clipped equation too. This proves necessity. \(\square\)

A simpler sufficient test for **at most one ordinary root** on a convex domain is nonsingularity of every convex combination of the \(I-A_j\): along a line segment the residual difference is just such a matrix times the displacement, by summing the affine increments. For instance a common positive-definite lower bound on the symmetric parts suffices. Testing the individual determinants only for nonzero values does not justify this argument.

### 3.3 Contraction and a useful exact borderline result

Use a full-dimensional domain, or first work in its affine hull. If in one norm every full-dimensional \(A_j\) has induced norm at most \(q<1\), splitting segments gives a contraction. On a nonempty closed invariant real box, bounded or not, there is exactly one fixed point and every start converges: successive displacements are bounded by a geometric progression, the iterates are Cauchy, and two fixed points would have distance at most \(q\) times their distance. Convergence need not mean finite termination, as \(x/2\) shows. The same applies if **some iterate** \(F^m\) contracts: its unique fixed point is preserved by \(F\) by commutation, and the finitely many residue classes of iterates all converge to it.

If instead \(q=1\) (nonexpansive), there are two useful facts on a closed convex real box with a known fixed point \(p\), in any finite-dimensional norm.

* **Global uniqueness iff local isolation at \(p\).** If \(r\ne p\) is also fixed, put \(d=\|r-p\|\). For every \(0<t<1\) intersect the box with the two closed balls of centers \(p,r\) and radii \(td,(1-t)d\). This nonempty (contains the segment point), compact convex set is invariant. Brouwer gives a fixed point in it, necessarily at distance \(td\) from \(p\) by the triangle inequality. Thus \(p\) is not isolated. The converse is immediate. For CPWA this gives a local test using only incident pieces in (1): at \(p\), homogenize the equality and the tight inequalities of each piece. A nonzero feasible direction gives a short segment of solutions, since other inequalities are slack; conversely any other solution in that piece gives such a direction. A finite union of closed nonincident pieces misses a neighborhood. Test nonzero by trying \(v_i\ge1\) or \(v_i\le-1\) after rescaling.
* **Constant damping converges, though not necessarily to the same point from all starts.** For \(0<\alpha<1\), \(G=(1-\alpha)I+\alpha F\) is nonexpansive with the same fixed points. Along \(x_{n+1}=G(x_n)\) distances to every fixed point are nonincreasing, so the sequence is bounded. The step lengths decrease to some \(d\ge0\). From a cluster point of the sequence, every step of its forward \(G\)-orbit has length \(d\), by continuity. Call the steps \(v_i=y_{i+1}-y_i\) on this orbit. Then
  \[
  v_{i+1}=(1-\alpha)v_i+\alpha(F(y_{i+1})-F(y_i)),
  \]
  with the second vector also of norm at most \(d\). If \(d>0\), choose a norm-one linear functional taking value \(d\) at \(v_N\) (a supporting functional of the norm ball). Equality forces its value on \(v_{N-1}\), then on every preceding \(v_i\), to be \(d\). Thus \(\|y_{N+1}-y_0\|\ge(N+1)d\), impossible for arbitrarily large \(N\) on this bounded orbit. So \(d=0\), the cluster point is fixed, and nonincreasing distance to it gives convergence of the original sequence.

Neither conclusion uses a Euclidean strict-convexity assumption. Neither licenses damping an arbitrary map without a hypothesis: even on \([0,1]\), \(f(u)=\operatorname{clip}_{[0,1]}(2-3u)\) has unique fixed point \(1/2\), but half steps swap \(1/3,2/3\).

## 4. The slope \(-1\) issue

### 4.1 Exact scalar answer

Set \(a=\min(0,(\rho_n-\rho_g)/2)\). The slice is \(f(x)=\min(a-x,0)\). With the natural value \(f(-\infty)=0\), its image is \([a,0]\) and its restriction there is the reflection \(x\mapsto a-x\). Thus the unique solution is
\[
 x_*=\frac a2=\min(0,(\rho_n-\rho_g)/4),
\]
i.e. \(\min(1,\mathrm{granularity}^{-1/4}n^{1/4})\) in multiplicative notation. If \(a=0\) everything maps to 0. If \(a<0\), every start other than \(x_*\) is on a true two-cycle after at most one step: \(x<a\) goes to 0, and inside the interval only the midpoint is fixed. Half-stepping is exact on the interval; first take a plain step if outside it. One cannot average an absent share and a finite share as ordinary reals. More generally a continuous nonincreasing scalar self-map of a compact interval has a unique fixed point by the endpoint signs and strict increase of \(x-f(x)\). Iteration of its nondecreasing square is monotone from any given start after comparing that start with its image under the square, hence converges; odd and even limits form a possibly trivial two-cycle. This last assertion is about limits, not necessarily finite hitting.

### 4.2 Coupling by feeding each slice one other coordinate

There are several inequivalent meanings of “coupled slices.” For the literal wiring
\[
 x_i'=\min(0,a_i-x_{\sigma(i)}),\qquad a_i\le0,
\]
there is a complete classification. Every dependency chain reaches a directed cycle; trees feeding on its values are determined successively. On a cycle of length \(m\), compose the \(m\) scalar maps around it, starting at a selected coordinate \(i\). One fixed value of this return map gives exactly one assignment on the cycle, by propagation in update-dependence order.

In deficits \(u_i=-x_i,\ b_i=-a_i\) a step is \(u_i'=(b_i-u_{\sigma(i)})_+\), with \(t_+=\max(0,t)\). The return on \(u_i\ge0\) is
\[
 H_i(t)=\operatorname{clip}_{[l,h]}(c+(-1)^m t),\quad 0\le l\le h<\infty .
\]
Indeed a single step clips \(b_i-t\) to \([0,b_i]\); subtracting a clipped value from a constant reverses and translates its interval and negates its slope, and taking positive part clips its two endpoints at zero. This proves the form by induction, including constant maps.

* For odd \(m\) there is one solution, \(\operatorname{clip}_{[l,h]}(c/2)\), by substitution and strict increase of \(t-H_i(t)\).
* For even \(m\) the solution is \(h\) for \(c>0\), \(l\) for \(c<0\), and all of \([l,h]\) for \(c=0\), directly from the clipping rule. Thus the whole system has a unique fixed point iff no cycle has a nondegenerate interval of choices. For instance \(u'=(1-v)_+,\ v'=(1-u)_+\) fixes the segment \(u+v=1\) in the quadrant; there is no componentwise least or greatest solution, also after changing signs.

For even \(m\), repeated return steps reach a fixed value in finite time (translate until clipped, or clip once). For odd \(m\), the square of the return is clipping of \(t\) to an interval, by the same composition rule with translation \(c-c=0\). Thus after transients each coordinate repeats after \(m\) or \(2m\) original steps respectively, with smaller divisors possible. The trees add only finite delays. Taking a common multiple gives an exact cycling test: after all return maps have stabilized under that power and the tree delays have elapsed, compare one step to the current vector. Equality means a fixed point; otherwise there is a nontrivial cycle, with minimal period found by testing divisors. For example a three-input ring with all \(b_i=1\) has the unique fixed point with entries \(1/2\), but on the cube acts by cyclic permutation and complementation, giving period six on a vector with just one entry 1 and two zeros.

### 4.3 Own-coordinate reflection with other coordinates changing the intercept

Suppose on finite inputs
\[
 F_i(x)=\min(0,C_i(x)-x_i).                                 \tag{4}
\]
Typically \(C_i\) uses only other shares. Additional \(-x_i\) in the minimum can be included by capping \(C_i\) at 0. The correct simultaneous equations are
\[
 x_i=\min(0,C_i(x)/2).                                    \tag{5}
\]
Indeed at \(x_i<0\) one needs \(2x_i=C_i(x)\), and at zero one needs \(C_i(x)\ge0\). This is an equivalence of **fixed points**, not iterations.

Consequently bounded continuous intercepts give finite existence by a finite invariant box for (5). If \(C\) has Lipschitz constant \(q<2\) in a weighted sup norm \(\|x\|_w=\max_i|x_i|/w_i\), \(w_i>0\), (5) contracts on \(D\). So does the actual half-step map:
\[
 (x_i+F_i(x))/2=\min(x_i/2,C_i(x)/2)
\]
has Lipschitz constant at most \(\max(1,q)/2\) for the vector of all these updates, by the sup-norm inequality for minima. For instance on a piece with linear part \(B\) for \(C\), the row bound is \(\sum_j |B_{ij}|w_j/w_i\) by the triangle inequality. Making these bounds strictly below 2 on every piece suffices, by splitting segments. Existence of such common weights is a rational LP test: require \(w_i\ge1\) and \(2w_i-\sum_j|B_{ij}|w_j\ge1\) for every row of every piece. Strict feasibility before the unit margins is equivalent by scaling, since there are finitely many rows. Such a proof can be made block by block in dependency order, holding earlier solved blocks constant. For plain iteration the \(-x_i\) term has not disappeared. Even with \(q<2\) a three-cycle is possible (§6).

The strict threshold is sharp as a uniform guarantee. In deficits \(u,v\ge0\), take
\[
 u'=(2\min(v,1)-u)_+,\qquad v'=(2\min(u,1)-v)_+ .
\]
Every \((t,t)\), \(0\le t\le1\), solves, and (5) shows there are no others. Dropping boundedness, take \(u'=(2v+1-u)_+,\ v'=(2u+1-v)_+\). The equations would require \(u=v+1/2,\ v=u+1/2\), impossible. These facts concern finite solutions; the latter formula also illustrates why a continuous definition at simultaneous infinities cannot just be presumed.

**An engine-specific positive class.** In the common-input model of `tests/test_propagation.py:test_the_two_consumer_fixed_point_equations_have_one_solution`, strengths obey
\[
 x_i=\min(A_i,B_i+T-x_i),\qquad T=\max(K,\max_i x_i).
\]
Here \(x_i(T)=\min(A_i,(B_i+T)/2)\) by the same two branches. The total map is \(1/2\)-Lipschitz. In fact
\[
 T_*=\max(K,\max_i \min(A_i,B_i)).
\]
For \(T\ge\min(A_i,B_i)\) one has \(x_i(T)\le T\), with equality at \(T=\min(A_i,B_i)\); check separately whether \(A_i\) or \(B_i\) is smaller. Hence the displayed maximum is fixed, and contraction proves uniqueness. The associated shares \(x_i(T_*)-T_*\) are determined. This proof assumes the reductions to these constants and a common total, not merely a resemblance between one active slope and \(-1\).

## 5. What can be decided about iteration?

For a specified period \(p\), impose
\[
 x_{j+1}=A_{i_j}x_j+b_{i_j},\qquad x_j\in P_{i_j},\qquad x_p=x_0,
 \quad 0\le j<p.                                           \tag{6}
\]
There are at most \(P^p\) itineraries and each test has size linear in \(p\) copies of the input piece data. Feasibility is exact for period **dividing** \(p\), by the proof of (2). For minimal period \(p\) exclude \(x_d=x_0\) for each proper positive divisor \(d\) of \(p\), for example by branching on one of \(2k\) strict coordinate differences for each such \(d\). This suffices since the least return time divides any return time by division with remainder. One can prepend a specified number of transitions without the return constraint on those steps, or simply simulate a given start for a bounded time. On faces use the tagged transitions. On one affine region containing a whole cycle its arithmetic mean is fixed, by affinity and convexity of the region; across regions this argument fails.

Let “reachable” mean \(R_0=\{F^n(s):n\ge0,\ s\in\{\bot,0\}\}\) for the *unchanged deterministic map*. Then \(\operatorname{Fix}(F)\cap R_0\) contains at most two points, exactly the distinct fixed points hit by the two orbits: after a hit that orbit cannot leave. Thus two verified hits at the same value prove uniqueness on this set, almost by definition. They prove nothing further without a theorem such as §3.1. Convergence without hitting is different: \(x\mapsto(x-1)/2\) started at 0 never hits \(-1\). If a known invariant **polyhedral** region contains the starts, one may solve there; uniqueness there suffices for agreement of fixed-point hits, not for hitting. Closure of the orbit set is another convention, not the polyhedral region in general.

There is **no general terminating algorithm** for whether a fixed point is hit from the specified starts, or whether exactly one fixed point is reachable in that sense. This remains true for rational CPWA self-maps with continuous extension and image in a finite box. Here is a reduction, to make precise why the cost in §2 cannot apply to the unbounded orbit version.

**Proof.** Simulate a deterministic Turing machine on a prescribed finite input. We use only undecidability of halting: a decider would allow a program on code \(e\) to loop if the program of code \(e\) halts on \(e\), and halt otherwise, a contradiction on its own code. Use two stacks for the tape, one with the cells strictly to the left (nearest on top), the other with the current cell and cells to the right (current on top); empty pops give blank and leave the stack empty. To write and move right, remove current and push the written symbol on the left. To move left, remove current, push the written symbol onto the remaining right stack and then push the symbol popped from the left onto it. A stay just replaces current. This simulates the machine step for step with finite stacks, even if explicit blanks are pushed.

Encode a stack of symbols with distinct digits \(1,\ldots,m\) by \(\sum_{j=1}^r d_j B^{-j}\), top first, \(B=2m+2\). It lies in \([0,1]\); empty is 0 and top \(d\) lies in \([d/B,(d+1/2)/B]\), since the tail after scaling by \(B\) is at most \(m/(B-1)<1/2\). These closed intervals are separated. Push and nonempty pop are the affine operations \((d+u)/B\) and \(Bu-d\) respectively. Use a further coordinate with distinct rational state codes strictly inside \((0,1)\). On each state/top/top box (singleton coordinates allowed) the next state and stacks are rational affine. Add a clock \(w\) initially 1, replaced by \(w/2\) on each nonhalting transition, and a bit initially 0 toggled by \(b\mapsto1-b\). A halting state sends everything to a distinguished interior-state code with empty stacks and zero clock and bit, which maps to itself. Use a separate terminal code. The simulated points are in the cube. The state/top/top boxes, with the other coordinates unrestricted in the cube, are finitely many disjoint closed rational boxes. Add the all-zero and all-one corners as two more singleton boxes, both sent to the same initial encoding.

To realize these prescriptions by a single allowed continuous circuit, for each box \(B_j\) let \(d_j(z)\) be its sup distance, the max of 0 and the coordinate lower and upper violations, and \(g_j\) its affine output for one coordinate. With \([t]_0^1=\min(1,\max(0,t))\), use
\[
 \max_j \min\bigl([g_j(z)]_0^1,\ [1-M d_j(z)]_0^1\bigr).
\]
Choose rational \(M\) greater than the reciprocal of the minimum pairwise separation. On a prescribed box all other terms vanish and its own output is the clipped affine prescription, exact at every encoded point. This proves realizability without a discontinuous equality test. Clip inputs to the cube in deficits so \(0,\bot\) in shares give the two corners, with a continuous extension.

Both orbits now reach the same fixed point iff the machine halts. Otherwise the positive clock strictly decreases, so no state repeats, and the toggling bit also prevents convergence or a fixed point in the orbit closure (on the nonhalting coded boxes the bit is always toggled, and those boxes form a closed set). This proves the claimed undecidabilities, including for existence/uniqueness in the closure in this construction. Sending just one corner directly to a different fixed terminal code also makes the distinction between *one* and *two* reachable fixed points undecidable when at least one is promised. Replacing the halting target by a prescribed two-cycle instead makes eventual nontrivial cycling from the starts undecidable. \(\square\)

Thus even finite rational piece data do not make iteration a finite-state process. These negative results concern unbounded time from specified starts, not testing existence anywhere by (1) or testing a proposed period by (6).

## 6. The period-three MoE question

### 6.1 What can actually be inferred?

On the three distinct states themselves there is **no** fixed point. If both starts enter that cycle (possibly after transients), neither reaches a fixed point. This is compatible with a unique joint fixed point elsewhere. If the full map is continuous and self-maps \(E\), existence in \(E\) follows already from §1; if the bottom orbit enters an entirely finite cycle, the mask theorem even gives finite existence under its hypotheses. If a finite invariant box, bounded finite image, or the effective reduction of §1.2 with continuous reduced map and finite lift is established, that also gives finite existence. No router equation is supplied in the question. A root of the held-router equation is a joint root only if the held routers (and all other coordinates) are re-implied there.

The following counterexamples give **identical actual cycle states**, not just the same period. Work in deficits \(u=-x\) (gate), \(v=-r\) (router), and take \((\rho_g-\rho_n)/2=1\). With the router held at 0 the required gate map is \(u'=(1-u)_+\). Write \(c(t)=[t]_0^1\). Consider
\[
 (u',v')=\bigl((a(v)-u)_+,\ (b(u)-v)_+\bigr),\qquad b(u)=(1-u)_+ .          \tag{7}
\]
Use any of these three bounded nonnegative intercepts on \(v\ge0\):
\[
\begin{aligned}
 a_1(v)&=1+c(v),\\
 a_2(v)&=1+c(2v),\\
 a_3(v)&=1+\max\{0,\min(4v,1-4v),c(2v-1)\}.
\end{aligned}
\]
All have \(a(0)=1,\ a(1)=2\). They agree on the **entire** \(v=0\) slice, including the router output. They extend continuously at infinity (all intercepts become constant in their tails), take the all-infinite start to \((0,0)\), and give
\[
 A=(0,0)\ \longmapsto\ B=(1,1)\ \longmapsto\
 C=(1,0)\ \longmapsto\ A.                                  \tag{8}
\]
Thus gates high, routers low, gates low with routers back at 0, and repeat. Both equations are clipped reflections in their own variables. Nevertheless:

* For \(a_1\) the unique solution is \((u,v)=(3/5,1/5)\).
* For \(a_2\) the unique solution is \((2/3,1/6)\).
* For \(a_3\) the solutions are **exactly** \((1-2v,v)\), \(1/8\le v\le1/4\).

Indeed (5) in deficits gives \(2u=a(v),\ 2v=b(u)\). Since \(1\le a\le2\), \(1/2\le u\le1\), \(0\le v\le1/4\), so \(u=1-2v\) and \(a(v)=2-4v\). Substitution gives the first two answers; for the third the equation becomes \(\min(4v,1-4v)=1-4v\) in that range. No infinite coordinate can be fixed. In the first example the cross-intercept Lipschitz bound is just 1, so even the strict uniqueness guarantee in §4.3 permits the observed plain cycle. The mean of (8) is \((2/3,1/3)\), not a root for \(a_1\). For \(a_3\) the solutions are incomparable. Lexicographically maximizing the **shares** gate first selects \((-1/2,-1/4)\); router first selects \((-3/4,-1/8)\). The choice matters.

These examples can be scaled to any positive gap \(d=(\rho_g-\rho_n)/2\) by rescaling inputs and outputs by \(d\) (equivalently replace the unit constants for deficits and clips by \(d\), preserving rational slopes). For a homogeneous family use \(d=((\rho_g-\rho_n)/2)_+\), giving zero outputs at zero gap. Two literal layers can be used: each gate uses \(a\) at the mean of the routers, each router uses \(b\) at the mean of the gates, with its own subtracted coordinate. The diagonal realizes (8); at a fixed point (5) forces equality within each group. Identical up coordinates may likewise be copied. Thus knowing the layer count does not resolve the ambiguity. If “held” means the given gate formula is independent of the router **at every router value**, each gate has eventual period dividing two, so it cannot vary on a period-three orbit. That interpretation is inconsistent with the claimed oscillating gates.

### 6.2 Even finite existence needs care

For a general finite CPWA self-map of the unbounded quadrant, keep the same gate slice and cycle and define
\[
\begin{aligned}
 U(u,v)&=\max\{0,1-u,1-2(|u-1|+|v-1|)\},\\
 V(u,v)&=\bigl(v+1-\min(2,4(u-1/2)_+)\bigr)_+ .
\end{aligned}                                                \tag{9}
\]
At \(v=0\), \(U=(1-u)_+\); direct substitution gives (8). For \(u<1/2\), \(U>u\); at \(u=1/2\), \(U=u\) but \(V=v+1\). For \(u>1/2\), the first two terms in \(U\) are strictly below \(u\); the last is at most \(1-2|u-1|\le u\), with equality only at \((1,1)\). There \(V=0\ne1\). Thus there is no finite fixed point. Its continuous extension has the fixed point \((1/2,+\infty)\) in deficits: as \(v\to\infty\), \(V\to\infty\) uniformly and the last term of \(U\) drops out; as \(u\to\infty\), \(U\to0\) and the subtraction in \(V\) saturates. This example's bottom orbit **never becomes finite-valued**: its router deficit stays infinite. If instead all inputs with an infinite coordinate are structurally sent to \(A\), the resulting face-specified self-map has no fixed point at all and both starts enter (8), but continuity on the compactification is lost. This is why it matters which premises are imposed.

Equations (7)–(9) are not proposed equations of a particular neural network. They prove nonidentifiability from the mathematical data in the question. If the router update, the other share reads, the optimizer and the scale-solving policy are specified, one can apply (1) to their full relation; the visited states need not include the answer.

### 6.3 A concrete repository check, not an identification by the trace

I also checked the supplied Tensor-Engine checkout at `c75872cfbf`. There *is* a natural concrete interpretation for which I can give a joint witness. It is important to say exactly which one. In `tensor_engine/primitives/route.py:moe_block`, fixing top-k and the number of layers still leaves parameters including router activation, normalization and the shared branch. In `tensor_engine/solve.py:_derive` and `_derived_propagation` there are distinct cheap and coupled steps, and a possible held-init retry. Holding an **init** is different from holding a **share**. This checkout also does not implement a general proof by two successful starts: the loop over starts can break on success.

Define \(F_{\rm repo}(s)\) by the full public derivation **given** \(s\) on `moe_block(fixed_top=True, layers=2)` with the other defaults (sigmoid, normalized routing, shared SiLU), Adam and default other assumptions, followed by `provenance.derive_propagation` on its result. Thus one tests self-consistency without asking the share finder to find it. Here the arguments and results are **envelopes on rays**, not just a scalar iteration at a single ray. In log notation put \(N=\rho_{\rm width}=\rho_n,\ G=\rho_{\rm granularity}\) and write \(\wedge,\vee\) for min, max. A joint fixed point is
\[
\begin{aligned}
 s_{\rm gate}=s_{\rm up}=a
   &=(0\wedge(N/2-3G/8))\vee(((N-G)/4)\wedge(-N/4)),\\
 s_{\rm gate1}=s_{\rm up1}=b
   &=0\wedge(N/2-G/4),\\
 s_{\rm router}=c
   &=(-3G/8)\vee((-G/4)\wedge(G/8-N/2))\vee(-N/2),\\
 s_{\rm router1}=r
   &=(0\wedge(G/4-N/2))\vee(-G/4).
\end{aligned}                                                \tag{10}
\]
Other shares are the default 0. Here the suffix 1 denotes the second layer. The independent experts rate does not occur in (10).

**Verification by exact evaluation.** The following is a reproducible single-input check, not an inference from attracting trajectories. In the repository's scale algebra addition of `Mono` exponents corresponds to multiplication of powers, and `Mono()` is log zero.

```python
from tensor_engine import ADAM, Mono, core, derive_for
from tensor_engine.assumptions import Assumptions, Propagation
from tensor_engine.primitives.route import moe_block
from tensor_engine.provenance import derive_propagation

assert core.available()
n, g, z = Mono.of(width=1), Mono.of(granularity=1), Mono()
a = z.min(n/2-3*g/8).max(((n-g)/4).min(-n/4))
b = z.min(n/2-g/4)
c = (-3*g/8).max((-g/4).min(g/8-n/2)).max(-n/2)
r = z.min(g/4-n/2).max(-g/4)
s = Propagation((("W_gate", a), ("W_gate1", b),
                 ("W_up", a), ("W_up1", b),
                 ("W_router", c), ("W_router1", r)))
d = derive_for(moe_block(fixed_top=True, layers=2),
               ADAM, Assumptions(propagation=s))
out = derive_propagation(d)
assert d.settled and d.assumptions.propagation == s
assert not d.capped_shares and not d.under_read and not d.violations
print(out)
assert out == s
```

The returned nondefault rows in this calculation were \(b,c,r\) at their indicated uses and, for the first gate and up, the following syntactically different value:
\[
 a'=(0\wedge(N/2-3G/8))\vee(((N-G)/4)\wedge(G/8-N/4)).
\]
To see \(a'=a\) without trusting a comparison on sampled rays, if \(G\ge2N\) then \((N-G)/4\le-N/4\le G/8-N/4\). If \(G\le2N\), then \(N/2-3G/8\ge(N-G)/4\); when the first minimum selects 0 it also dominates both second minima (for \(a'\), \(G/8-N/4\le0\)). Thus they agree everywhere on nonnegative rates. The actual equality check also passed. This proves the claimed fixed-point equality for the **map computed with that policy**. It is not a uniqueness check. In particular the run reported sampled coupled rules and a held crossed-init qualification for the routers, as well as model issues. Equality of returned envelopes is not a proof of joint optimality of those rules, of all modeling hypotheses, or of equivalence to an ideal pointwise LP on every ray.

I would not silently identify (10) with the unspecified period-three variant. For example, in the default Adam coupled step I checked, putting the four gate/up shares at \(0\wedge((N-G)/4)\) and router shares at zero did not reproduce that gate slice: the second gate returned \(0\wedge(N/2-G/4)\). These differ e.g. at \(N=1,G=2\). The counterexamples above do not depend on any repository behavior. To assign a unique answer to a particular oscillating run one needs its actual full map or an equivalent system of constraints, including which shares are held at which values in the slice.

## 7. A principled selection and its limits (question 3)

First **report inconsistency** if the self-consistent set \(S\) is empty. Do not select from a relaxation while labeling the result a fixed point. If \(S\) is nonempty, first ask which reported quantities are determined (§8).

If an actual representative is needed, one defensible convention is:

1. Prefer a componentwise greatest fixed share vector if one exists. Compute each coordinate maximum over \(S\) and check whether their assembled vector belongs to \(S\). This membership test is necessary and sufficient by the definition of greatest. The dual test with minima finds a least point when attained.
2. Otherwise, in a **declared stable priority order** maximize the shares lexicographically, i.e. minimize the deficits in that order. This privileges the larger coherent contribution at the first priority where a choice is possible. The opposite convention is possible but different. Neither implementation iteration order nor the order of visiting cells should enter the priority.

For the closed finite-coordinate polyhedra in \(D\), every maximum is finite and attained: the coordinate projection of each nonempty polyhedron is a closed interval or ray bounded above, and there are finitely many. Intersect with the equality at the maximum and continue. Each step retains a nonempty finite union of rational polyhedra and fixes one more coordinate; the last leaves a unique vector. Equivalently optimize per piece and take the largest lexicographic winner. This needs \(O(kP)\) LPs. For compact closed \(S\subset E\) the same follows by compactness, or use the tagged pieces with absent values lower than any finite one. With open guards and unattained optima, test attainment and refuse this convention if it fails. In particular an infimum in \(D\) may be \(-\infty\), not a member of \(D\). The segment in §4.2 disproves general existence of either order extremum, and the coordinatewise combination may not even solve the equations.

**What to record.** For example: “Propagation equations admit multiple solutions. We report the lexicographically largest self-consistent log shares in priority order … . Predictions varying across solutions are conditional on this selection [and on the scale/LP tie policy and any declared fixed pins]; the equations do not establish that the dynamics realize it.” If the priority is just a reporting convention, say so and do not claim empirical or physical selection. It can break permutation symmetry. At fixed fans larger shares weakly increase the whole-change gain, but *re-solving the scales* need not order the resulting coefficients, so this is not an unconditional conservative bound or maximality theorem. Preserve independent premises such as `tensor_engine/assumptions.py:nested_share` where applicable: a built part passing its use again has at most that use's share. Solving an algebraic equation does not establish that premise or attainment of a claimed exponent.

### Why not the least fixed point of a monotone majorant?

For a self-map on a complete box lattice the least monotone majorant is
\[
 M(x)=\sup_{y\le x} F(y)
\]
coordinatewise. Inclusion proves monotonicity and any monotone majorant dominates this supremum. Its least fixed point exists: for \(m=\inf\{x:M(x)\le x\}\) (the top belongs), monotonicity gives \(M(m)\le m\), then \(M(M(m))\le M(m)\), hence \(m\le M(m)\). But this gives only \(F(m)\le m\). On \([-1,0]\) take \(F(x)=-1-x\); \(M\equiv0\), \(m=0\), \(F(m)=-1\), whereas the unique solution is \(-1/2\). And \(m\) need not dominate all fixed points: take the identity. What it does certify is invariance of the lower interval \(\{y:y\le m\}\) since \(F(y)\le M(m)\). Such a bound, with its precise scope and the premises for using it, can be reported separately. It is not generally a selector on \(S\).

Similarly, on finite inputs a fixed damping weight \(\alpha>0\) changes no fixed-point equation since \(x=(1-\alpha)x+\alpha F(x)\) iff \(x=F(x)\). It need not resolve multiplicity, make every iteration converge or justify extrapolation without substitution. Permanent pins made upon a visit change the equations. For example on \([-1,0]\), \(F(x)=-1/2\) has a unique solution, but a rule permanently pinning to 0 on encountering \(x<-3/4\) produces 0 from \(-1\) and \(-1/2\) from 0. Define any defensible pins independently of the search trajectory or include admissible pin choices and their consequences in the stated relation. A fallback at a cap is not a proof for the unpinned problem.

## 8. The general theorem I would build into a path-independent engine

**Certify uniqueness of the reported answer on the entire admissible relation, uniformly over the scaling cone.** There is an exact theorem giving both a decision method and, in the closed case, an expression in the engine's own language.

Let \(p\) denote inputs, for instance rates on a rational convex polyhedron \(K\). Collect shares, scales, branch witnesses, LP solutions and other internal unknowns in \(z\); let \(y\in\mathbb R^r\) be what will be asserted. Suppose the *complete admissible relation*
\[
 \mathcal R(p,z,y)=\bigvee_{j=1}^P \mathcal R_j(p,z,y)
\]
is supplied by finitely many rational polyhedra, initially closed. Intersect with \(p\in K\). It may encode an ordinary fixed-point map by adding \(s=F(p,s)\) and \(y=Y(p,s)\), but need not break every internal tie. Assume for this theorem that the outputs are finite; finite tags such as absence or status can also be compared separately.

**Theorem.** A self-consistent answer exists for every input and is independent of every admissible choice if and only if

* **coverage:** \(K\subseteq\bigcup_j\pi_p\mathcal R_j\);
* **agreement:** for every pair \(i,j\) and every output coordinate \(a\), neither of the systems
  \[
  \mathcal R_i(p,z,y),\quad\mathcal R_j(p,\tilde z,\tilde y),
  \qquad \pm(y_a-\tilde y_a)>0                              \tag{11}
  \]
  is feasible.

Both properties are decidable. Moreover, under them the common answer \(y=f(p)\) is continuous rational piecewise affine on \(K\) and can be synthesized using **only max, min, and rational affine forms**. If the relation is conic on a cone of rates, one can use linear forms. The shares or other internal variables need not be unique, bounded, or returned by a convergent algorithm.

**Proof, decision and cost.** Coverage is exactly existence. Two different answers at the same input differ strictly in one coordinate in one direction; the two witnesses of that disagreement give (11), and conversely. This costs \(2rP^2\) ordinary LP tests at most. One can optimize each signed difference and demand an upper bound of zero on every feasible pair. Infeasibility/dual bounds certify the result, and a positive difference yields two explicit counter-derivations at one common input. For one fixed input, compare instead with one witness as in §2, in \(O((1+r)P)\) LPs. For example, on the incomparable segment \(u+v=1\) from §4.2 a report of \(u+v\) is uniquely 1; a report of \(u-v\) is not determined. No choice of a particular point is needed to certify the former.

Coverage follows for free from a suitable existence theorem applied at every parameter, or can be checked by projection and linear feasibility. For a crude explicit bound, eliminate \(d\) other scalar variables from each piece by Fourier–Motzkin, beginning with at most \(m\) rows (split equalities). With \(m_0=m,\ m_{j+1}=m_j+m_j^2\) this uses at most \(m_d\) projected inequalities per piece. A missed input in \(K\) violates at least one row of **each** nonempty projection. Branch on a violated row from each and test the resulting strict systems with \(p\in K\), at most \(\max(1,m_d)^P\) LPs, treating an unconstrained projection as automatic coverage. This is intentionally a loose finite bound, not a polynomial claim for coverage. Projection gives an exact union of the covered domains even on failure. With strict pieces the two decision claims still work using strict elimination and the corresponding negations of guards.

**Proof of the expression claim.** Project the closed pieces to \((p,y)\). Each is still a closed rational polyhedron, and projects onto a closed polyhedron \(K_j\) of inputs. On it the graph is single-valued and convex, hence affine: convex combinations of graph points must be graph points of the corresponding combinations of inputs. In detail, any affine dependence between finitely many inputs splits, after normalization of its positive and negative coefficients, into equality of two convex combinations; the same combinations of outputs must agree. Choose an affine basis in \(K_j\) and interpolate. It may be chosen rational with rational lifts by rationality and elimination (rational points are dense in each rational polyhedron, as seen by imposing arbitrarily small rational boxes about any point). Thus the formula extends to a rational affine formula on the ambient space. The formulas agree on overlaps. A finite closed cover with continuous agreeing formulas gives continuity: preimages of closed sets are finite unions of relatively closed sets. For conic pieces the dependence argument gives linear maps since the graph contains the origin; more generally a positively homogeneous function on a cone has linear restrictions on relatively open full-dimensional pieces by varying the scale a little there. Their closures cover the cone by finiteness and density of the relative interior off the lower-dimensional cells, so no additional affine formulas are needed.

For completeness here is a direct conversion to max/min, one output coordinate at a time. List its distinct affine formulas \(\ell_1,\ldots,\ell_s\) on the affine hull of \(K\), discarding empty pieces. Refine the cover into cells on which all comparisons of these forms and piece memberships are fixed, by the finite hyperplane arrangement of their differences and the domain inequalities. On a cell \(C\) select an active formula \(\ell_i\), and set
\[
 J_C=\{j:\ell_j\ge\ell_i\text{ on }C\},\qquad h_C=\min_{j\in J_C}\ell_j.
\]
Then \(h_C=f_a\) on \(C\) and \(h_C\le f_a\) everywhere on \(K\). To prove the inequality, join a point \(p_0\in C\) to any \(p_1\in K\) by a segment. If there is a first open interval of strict violation \(h_C>f_a\), let \(t_0\) be its left endpoint, where equality holds. Immediately to the right, \(f_a=\ell_j\) with \(j\notin J_C\) (use the finite subdivision along the segment). Choose \(k\in J_C\) attaining \(h_C\) at \(t_0\). At the start \(\ell_j(p_0)<\ell_k(p_0)\), while at \(t_0\) they agree by continuity. This excludes \(t_0=0\) and forces \(\ell_j\ge\ell_k\) thereafter by affinity along the segment, contradicting the strict violation. Hence
\[
 f_a=\max_C\min_{j\in J_C}\ell_j .
\]
This construction is finite, e.g. one may enumerate at most \(3^H\) sign patterns for \(H\) arrangement hyperplanes with feasibility tests. It uses no sampled-ray interpolation. \(\square\)

**Limits and use.** Coverage and agreement are sharp for what follows from the **specified relation**. They are stronger than agreement on two orbits, not a test of whether a particular implementation visits every witness. If the relation overapproximates the admissible choices, agreement is still sufficient given actual existence, but two witnesses may be spurious for the narrower semantics. If it omits possible branches, the certificate does not cover them. Deterministic lexicographic LP choices, if required, must be included, not merely primal feasibility. For example for fixed LP matrices and a fixed objective, feasibility plus absence of a feasible strictly better competitor is a linear-arithmetic formula when the right-hand sides are affine in the variables. The same holds for finitely many fixed lexicographic objectives by splitting on the first strict improvement. Projection, complementation and Boolean subdivision eliminate the competitors; one need not introduce products of unknown dual and primal parameters. Variable coefficients multiplying unknowns, unbounded program iteration, and arbitrary unknown envelope-valued functions are **not** automatically finite linear arithmetic. A pointwise proof over rates applies to an envelope solver only when its semantics reduce to those pointwise constraints or the extra cross-ray constraints are encoded as well.

Closedness matters to the expression claim. Even the continuous self-map \(u\mapsto[\,u+p\,]_0^1\) on \([0,1]\) has just 0 fixed for \(p<0\), just 1 for \(p>0\), and the entire interval for \(p=0\). No fixed-point selector is continuous across 0, so no finite max/min/affine expression can implement such a selector there. A priority convention may require strict branches and explicit reporting of a jump. Conversely when the closed-relation theorem applies to a reported coefficient, that coefficient has a continuous envelope even if an internal selector would jump.

For an engine I would therefore use iteration only to propose witnesses or accelerate branch search. Check a witness against the unchanged equations; prove coverage and exclude a second **answer** by (11), using cheaper structural certificates wherever possible. If this fails, distinguish a proved inconsistency, two genuine alternatives, and an exhausted proof budget. Return only common conclusions unconditionally; otherwise state the extra selection or bound premise, or report undetermined. This policy makes the answer independent of the search path without pretending that the dynamics must settle.
