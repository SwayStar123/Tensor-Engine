# P492 — First sign-step alignment from four moments

Write \(v_i=E X_i^3,\ w_i=E X_i^4,\ C=S-mm^\top\), and use
\[
Y=a^\top X,\qquad f_{a,s}(x)=x_s\operatorname{sgn}(a^\top x),\qquad
\operatorname{sgn}(0)=0.
\]
Assume the data are feasible unless testing feasibility. No support condition (not even nonnegativity in the ReLU example) is imposed on the moment class unless stated. All the functions integrated below are Borel; integrability of the moment list follows from finite \(w_i\) and Cauchy–Schwarz, and \(|f_{a,s}(X)|\le |X_s|\).

**Main conclusions.**

* In one dimension the mean-only modification of the Hölder lower bound is the maximum of that bound and \(|m|\). Prescribing the third moment can raise it further. Both full-data endpoints have a construction with at most three nodes, allowing a limit. Attainment can fail.
* For arbitrary \(T\), the two sharp endpoints are infimum and supremum of an explicit finite **semialgebraic** optimization with at most \(1+3T+T(T+1)/2\) atoms. Strict sign tests matter. There is also a sharp finite optimization for the outer problem with a **common** law of \(X\).
* A Gaussian point is well defined, including for singular covariance. There is a sharp worst-case error formula, and there are cheaper explicit bounds below, including a polynomial Stein bound with a necessary slack term. Even exact Gaussian moments through order four do **not** make the error vanish.
* A scalar SDP is exact. General rational data admit exact real-algebraic certificates checked with rational arithmetic, not in general rational optimal LP/SDP witnesses. Section 3 and the appendices distinguish a uniform SDP lift from a reduction after elimination.

## 1. Scalar solution

Here \(m=EX,\ u=EX^2,\ v=EX^3,\ w=EX^4\), and we optimize \(B=E|X|\). Multiply by \(\operatorname{sgn}(a)\), reversing the endpoints if negative; for \(a=0\) both answers are zero. If \(u=m^2\), the only possible law is \(X=m\) a.s.; check the remaining data against it. This includes \(u=0\). Otherwise \(u>m^2\) and \(w\ge u^2>0\).

### 1.1 Without prescribing \(v\)

Put \(b=\sqrt{w/u}\), \(L=u/b\). Then
\[
\boxed{\quad \min B=\max\{|m|,L\},\qquad \sup B=\sqrt u .\quad}
\]
Indeed, for \(t\ge0\),
\[
t-\frac{3t^2}{2b}+\frac{t^4}{2b^3}
=\frac{t(t-b)^2(t+2b)}{2b^3}\ge0 .
\]
Taking \(t=|X|\) gives Hölder's bound and its equality set \(\{0,\pm b\}\) for \(X\). On that set the masses at \(\pm b\) must be
\((u/b^2\pm m/b)/2\), with the rest at zero. These work exactly when \(|m|\le L\); **if \(v\) is prescribed one must also have \(v=b^2m\)**.

In fact the two compatibility conditions \(|m|\le L,\ v=b^2m\) characterize even **infimum** equality with \(L\) for full data. For \(t=|X|\), Cauchy–Schwarz gives
\[
\begin{aligned}
(v-b^2m)^2
&=\big(E[\operatorname{sgn}(X)t(t-b)(t+b)]\big)^2\\
&\le E[t(t-b)^2(t+2b)]\ E[t(t+b)^2/(t+2b)]\\
&\le 2b^3(B-L)(u+b^2),
\end{aligned}
\]
because \(t(t+b)^2/(t+2b)=t^2+b^2t/(t+2b)\). Thus a mismatch forces a strictly positive gap.

Always \(B\ge |m|\). If \(M=|m|>L\), first construct a nonnegative law of mean \(M\). For \(0\le x<M\), take nodes
\(x,\ y=M+(u-M^2)/(M-x)\), with mass \((M-x)/(y-x)\) at \(y\). Its variance is \((M-x)(y-M)=u-M^2\). Its fourth moment is continuous, starts at \(u^3/M^2<w\) and tends to infinity (the mass at \(y\) times \(y^4\) tends to infinity). Use the intermediate value theorem and reflect if necessary. Thus, for example, \(m=3/4,u=1,w=4\) gives minimum \(3/4\), not \(1/2\).

Cauchy–Schwarz gives the upper bound, with equality only if \(X^2=u\) a.s., possible precisely when \(w=u^2\) for feasible data. For \(w>u^2\) take \(X^2\) on \(z,\ u+(w-u^2)/(u-z)\), with weights giving mean \(u\), for \(0<z<u,\ z\uparrow u\). As above its variance is \(w-u^2\). Then \(E\sqrt{X^2}\to\sqrt u\) by the lower bound \(\sqrt z\) and the upper bound just proved. For \(z\) sufficiently close to \(u\), an independent sign of mean \(m/E\sqrt{X^2}\) gives the desired \(X\).

### 1.2 Full scalar data: a two- or three-node rule

Here is a root-based solution, including attainment tests. Use \(\mathcal E\) for the linear functional on polynomials of degree at most four specified by \(1,m,u,v,w\). Set
\[
D=u-m^2>0,\quad d=\frac{v-mu}{D},\quad e=u-dm=\frac{u^2-mv}{D},
\quad p(x)=x^2-dx-e,\quad N=w-u^2-d^2 D .
\]
Then \(\mathcal E p=\mathcal E(xp)=0,\ \mathcal E(p^2)=N\), by expansion. In the basis \(1,x-m,p\) the quadratic-form matrix of \(\mathcal E(q^2)\) is \(\operatorname{diag}(1,D,N)\). Negative \(N\) is infeasible.

Since \(p(m)=-D\), its roots are \(l<m<r\). Denote by \(Q_\infty\) the law on \(l,r\) with mean \(m\), i.e. weights \((r-m)/(r-l),(m-l)/(r-l)\). Division by \(p\) shows it integrates every polynomial of degree at most three according to \(\mathcal E\): the quotient is linear or constant and the remainder is affine. If \(N=0\), it also integrates degree four by subtracting a multiple of \(p^2\), and is the **unique** law since \(E p(X)^2=0\). Use \(B(Q_\infty)\) for both endpoints. Below \(N>0\); now \(Q_\infty\) is only a limiting rule.

For \(t\in\mathbb R\) form
\[
P_t(x)=(x-t)p(x)-\frac ND(x-m).
\]
Its three roots \(x_1<l<x_2<r<x_3\) define the rule \(Q_t\), with masses
\[
\lambda_i=\mathcal E\left(\prod_{j\ne i}\frac{x-x_j}{x_i-x_j}\right),\qquad
B(Q_t)=\sum_i\lambda_i |x_i|.
\]
To see the root assertions, on the three intervening intervals solve
\[
t=x-\frac ND\frac{x-m}{p(x)},\qquad
\frac{x-m}{p(x)}
=\frac{m-l}{r-l}\frac1{x-l}+\frac{r-m}{r-l}\frac1{x-r}.
\]
Each right side for \(t\) is strictly increasing from \(-\infty\) to \(+\infty\); the poles are not roots of \(P_t\). Thus the nodes vary continuously and increasingly between their respective interval endpoints. Also \(\mathcal E P_t=\mathcal E(xP_t)=0\), since \(\mathcal E(x^2p)=N\). Division by \(P_t\) and quadratic interpolation now give exactness through degree four. Applying exactness to the square of each Lagrange basis polynomial shows \(\lambda_i>0\) by positive definiteness; they sum to one. In particular these conditions are sufficient for feasibility.

As \(t\to+\infty\), \(x_1,x_2\to l,r\) and \(x_3\to+\infty\). Since \(\lambda_3 x_3^4\le w\), the escaping atom contributes vanishing mass and absolute first moment. The other weights converge to those of \(Q_\infty\) by the mass and mean equations. Thus \(B(Q_t)\to B(Q_\infty)\).

**Lower endpoint, \(N>0\).**

* If \(e>0\), take \(t=-Nm/(De)\). Then \(P_t(0)=0\), and the nodes are \(-b_-,0,b_+\) with \(b_\pm>0\) since \(l<0<r\). The minimum is \(B(Q_t)\).
* If \(e\le0\), the infimum is \(|m|\), attained for \(e<0\) and not for \(e=0\).

For the first claim put \(z=(x+b_-)/(b_++b_-)\), \(H(z)=-1+6z^2-4z^3\). The quartic \(xH(z)\) minorizes \(|x|\) and agrees at the three nodes: for \(x\ge0\) use \(1-H=2(1-z)^2(1+2z)\), and for \(x\le0\) use \(1+H=2z^2(3-2z)\). Its expectation is fixed, proving optimality. For the second claim \(dm\ge u>0\); reflect to \(m>0\). Then \(0\le l<r\), so the limiting rule gives \(|m|\). If \(l>0\) a sufficiently large finite \(t\) works too. If \(l=0\), equality would require \(X\ge0\) a.s.; but \(mv=u^2\) gives \(E[X(X-u/m)^2]=0\), forcing support on \(0,u/m\), contrary to \(N>0\) (a nonzero quadratic would have zero square norm).

**Upper endpoint, \(N>0\).**

* For \(d=0\) the supremum is \(\sqrt u\), not attained: \(l,r=\mp\sqrt u\) give the limit, but \(w>u^2\).
* Otherwise reflect \(X\) if necessary to make \(d>0\) (negate \(m,v\) and recompute). Find \(t\) with \(x_1=-b<0<x_2=c<x_3=k\) and
\[
\frac{2b}{b+c}+\frac{2b}{b+k}=1 .
\]
The maximum is \(B(Q_t)\).

Indeed \(r>0\) since \(l+r=d>0\). On the interval \(x_1<0<x_2\) the left side decreases continuously. If \(l<0\), the interval begins at \(x_2=0\) with limiting sum \(>2\), and ends at \(t=+\infty\) with sum \(2(-l)/(r-l)<1\). If \(l\ge0\), it begins at \(t=-\infty\) with sum \(4\) in the limit, and ends with \(x_1\to0\) and sum tending to zero (at \(+\infty\) if \(l=0\)). Hence the equation has a unique solution. For the certificate take
\[
q(x)=x+\frac{2b}{(b+c)^2(b+k)^2}(x-c)^2(x-k)^2 .
\]
This majorizes \(x\) with contact at \(c,k\). On \(x\le0\), \(q(x)+x\) is convex (expand the product in \(-x\) with positive coefficients), and has value and derivative zero at \(-b\) by the equation. Thus \(q\ge |x|\) and equality holds on the rule, proving the claim.

These constructions give at most three atoms for every attained scalar endpoint, or three along an approximating sequence. For \(N>0\) fewer cannot realize even the moments, by positive definiteness. For example \(m=0,u=1,v=1,w=3\) gives the minimizing nodes \(-1,0,2\) with masses \(1/3,1/2,1/6\) and minimum \(2/3>1/\sqrt3\). For an unattained lower endpoint take \(m=1,u=2,v=4,w=9\).

### 1.3 An exact scalar SDP, including the open endpoints

For each sign introduce a candidate sequence \(y^\pm_0,\ldots,y^\pm_6\) for nonnegative measures on \([0,\infty)\). Only entries through degree four need to be realized; the others are auxiliary. Require
\[
y^+_j+(-1)^j y^-_j=(1,m,u,v,w)_j\quad(0\le j\le4),\qquad
(y_{i+j})_{0\le i,j\le3}\succeq0,\quad
(y_{i+j+1})_{0\le i,j\le2}\succeq0
\]
for each sequence separately. Optimize \(y^+_1+y^-_1\). These are rational-data LMIs for rational data. The extension variables are important.

Necessity for any attainable value follows by first replacing the law by a finite one preserving the moments and \(B\) (Section 2), then splitting by sign and taking magnitudes. For sufficiency write \(L(x^j)=y_j\). Make the polynomials of degree \(\le2\) into an inner product space modulo the null space of \(L(fg)\). The form \(L(xfg)\) descends: if \(L(f^2)=0\), Cauchy–Schwarz in degrees \(\le3\) gives \(L(f\cdot xg)=0\). It defines a positive self-adjoint operator \(M\) by the second LMI. For \(\deg f\le1\), \(M[f]=[xf]\), so \(M^j[1]=[x^j]\) up to \(j=2\). The spectral measure at \([1]\) (masses the squared norms of its eigenprojections) is nonnegative, supported on \([0,\infty)\), and has moments \(y_{i+j}=\langle M^i[1],M^j[1]\rangle\) for \(0\le i,j\le2\). The zero space gives the zero measure. Reflect the minus measure and add. This proves equality of the actual value sets, without assuming closure or finite sixth moment of the original law.

## 2. Arbitrary dimension: the sharp finite problem

Use the column
\[
F(x)=(1,\ (x_i)_i,\ (x_ix_j)_{i\le j},\ (x_i^3)_i,\ (x_i^4)_i)
\in\mathbb R^n,\qquad n=1+3T+T(T+1)/2,
\quad b_X=E F(X).
\]
Here \(n\) counts constraints, not layer width. Let \(\ell_s(a),u_s(a)\) be the infimum and supremum in the question. **Take exactly the infimum and supremum** of the following program (zero weights are allowed):
\[
\begin{array}{ll}
\text{objective} & \displaystyle\sum_{j=1}^n p_j h_j x_{j,s}\\
\text{subject to} & x_j\in\mathbb R^T,\quad p_j\ge0,\quad
                       \displaystyle\sum_j p_j F(x_j)=b_X,\\
 & (a^\top x_j>0,\ h_j=1)\ \lor\
   (a^\top x_j=0,\ h_j=0)\ \lor\
   (a^\top x_j<0,\ h_j=-1)\qquad(\text{each }j).
\end{array} \tag{1}
\]
The first component equation normalizes the weights. This also tests feasibility. Support information, if given, can be imposed on the nodes. An attained endpoint always has a realizing law on at most \(n\) points; an arbitrary intermediate attainable value needs at most \(n+1\) by the argument below. All attainable values form an interval by mixing laws, bounded by \(\pm\sqrt{S_{ss}}\). To test inclusion of an endpoint, impose equality to it in (1). Scalar nonattainment already rules out a general maximum/minimum assertion.

**Finite integration lemma.** For an integrable vector \(V\) in a finite-dimensional real space, \(EV\) is in the convex hull, not just its closure, of the values on any full-measure set. If the values have affine dimension \(k\), at most \(k+1\) values suffice.

*Proof.* Restrict to that full-measure set and work in its image's affine hull (the mean belongs there by affine equations). The mean lies in the closed convex hull \(K\), by separating an outside point and integrating the separating inequality. If it is interior relative to this hull's affine space, put a small simplex about it inside \(K\); for example translate and scale the vertices \(e_i,-\sum_i e_i\) in affine coordinates. Approximate the vertices by points of the convex hull. The barycentric coordinates of the mean stay positive, by continuity of the inverse of an invertible matrix, proving membership. Dimension zero is immediate. At a boundary point there is a supporting hyperplane in this space: e.g. take exterior points tending to it, their nearest points in \(K\), and a converging subsequence of unit outward normals. The nearest points tend to the boundary point, and the supporting inequalities follow by differentiating squared distance along segments in \(K\). The nonnegative slack has mean zero, so \(V\) lies on the hyperplane a.s. Apply induction in the smaller affine dimension. Finally, any finite convex combination with more than \(k+1\) positive weights has an affine dependence. Move the weights along it until a weight first vanishes and repeat. This proves the lemma. \(\square\)

Apply it to \((F,f_{a,s})\), whose first entry is 1, to get at most \(n+1\) points. If there are more than \(n\) positive weights, the columns \(F(x_j)\) have a linear dependence \(c\); its coefficients sum to zero. Choose the sign of \(c\) so moving the weights along it does not worsen the objective in the desired direction. There is a negative coefficient, so one can move to the first zero weight. Repeat if necessary. Thus every law is matched or improved for either optimization, and every candidate is a law. This proves (1), including the attainment assertion. With \(k\) additional integrable functions to **preserve**, not optimize, the same lemma gives \(n+k\) points.

## 3. What kinds of certificates exist?

The following distinctions matter for an exact checker.

1. With **fixed nodes** (1) is an LP in the weights. For **unknown nodes** the exact endpoint need not be the value of any finite LP with rational data and rational linear objective: \(m=v=0,u=1,w=3,a=1\) gives the attained minimum \(1/\sqrt3\). A finite rational LP with finite optimal value has rational value, e.g. by eliminating its variables by pairwise lower/upper comparisons, leaving rational linear constraints on the objective. The example also rules out a guarantee of matching **rational primal and dual optima** for rational SDPs: a rational primal optimizer alone would give a rational value. This does not rule out an SDP with irrational optimizers.
2. There is an **exact algorithm** for rational input. Use real polynomial quantifier elimination on (1), including its strict tests, to compare to thresholds or find the value interval (use \(n+1\) for the entire image). Its finite endpoints are real algebraic, specified by polynomials and rational isolating intervals with inclusion flags. Appendix A gives an elimination proof and rational-arithmetic certificate method. With real parameters the assertions are semialgebraic, not claims about computable arbitrary reals.
3. **Uniform SDP formulation:** the scalar one is in Section 1.3. In unrestricted dimension there is no general finite SDP lift of the joint feasible moment-and-value set, even allowing real coefficients and auxiliary variables. Here a lift means affine equations and positive semidefinite constraints affine jointly in the displayed data and lift variables, at fixed \(T,a,s\), projected onto the displayed data. Even the feasible moment domain has this obstruction for some finite \(T\); Appendix B proves it. This also rules out such lifts encoding feasibility and the interval with the endpoints filled in. It does not rule out preprocessing the data nonlinearly.
4. **After algebraic elimination** there is even a rational-data SDP encoding an individual rational-input interval, if desired. For an endpoint \(\alpha\) isolated as the only real root of \(p\) in a rational \([c,d]\), use a linear functional \(L\) on \(\mathbb R[t]/(p)\), \(L(1)=1\), and require
\[
L(h^2),\quad L((t-c)h^2),\quad L((d-t)h^2)\ \ge0\qquad(\text{all }h).
\]
These are three finite LMIs in the power basis, using rational polynomial reduction. Multiplication by \(t\) descends modulo the null space of \(L(h^2)\) since \(L((th)g)=L(h(tg))\); it is self-adjoint, has spectrum in \([c,d]\), and satisfies \(p\). Hence it equals \(\alpha I\), so \(L(t)=\alpha\); evaluation at \(\alpha\) witnesses feasibility. Encode both endpoints this way and constrain the objective variable between them, using \(\left(\begin{smallmatrix}z&1\\1&r\end{smallmatrix}\right)\succeq0\) for some \(r\) to encode \(z>0\) when needed. This is not a shortcut around elimination or a rational optimal-witness theorem.

In particular, replacing the two strict sign regions by closed half-spaces with free allocation of boundary mass is **not** an exact reduction. Take \(T=2,\ a=(1,0),\ s=2,\ X=(0,1)\) deterministic. Zero covariance forces that law. The answer is zero, but a closed split permits \(1\) or \(-1\). Even unrestricted continuous global majorants of \(f_{a,2}\) have value at least \(1\) there by approaching from the right; minorants have value at most \(-1\). This exhibits why a polynomial sandwich, though always safe, need not give the sharp endpoints.

## 4. Gaussian point and its error

Write \(\mu=a^\top m,\ \sigma^2=a^\top C a,\ R^2=a^\top S a=\mu^2+\sigma^2\), with nonnegative square roots. Use \(\phi,\Phi\) for the standard normal density and cdf. Let \(Q\) be the Gaussian with mean \(m\) and covariance \(C\), possibly singular. Its point value \(G_s=E_Q f_{a,s}\) is
\[
\boxed{\quad
G_s=\begin{cases}
m_s(2\Phi(\mu/\sigma)-1)+2\phi(\mu/\sigma)(Ca)_s/\sigma,& \sigma>0,\\
m_s\operatorname{sgn}(\mu),&\sigma=0.
\end{cases}\quad} \tag{2}
\]
Indeed \(C\succeq0\) by variances; take a square root \(C=BB^\top\) and use \(m+BZ\) with independent standard normals. For \(\sigma>0\) rotate the standard coordinates so \(B^\top a/\sigma\) is the first axis (the normal density is orthogonally invariant). Then \(Y=\mu+\sigma Z_1\) in these coordinates and the coefficient of \(Z_1\) in the \(s\)-th component is \((Ca)_s/\sigma\). The other centered terms integrate to zero by independence. Integrate the sign at the threshold \(-\mu/\sigma\), using \(\phi'=-x\phi\) for the first-moment integral. This gives (2). For \(\sigma=0,\ Y=\mu\) a.s. for **every** law in the class, so the error is zero.

### 4.1 Sharp error and an impossibility

By (1),
\[
\boxed{\quad \sup_{\mathcal L}|A_s-G_s|
=\max\{|\ell_s(a)-G_s|,\ |u_s(a)-G_s|\}.\quad} \tag{3}
\]
The upper bound follows from convexity of absolute value on the interval, and either endpoint can be approached. No membership of \(Q\) in \(\mathcal L\) is assumed. The midpoint, not necessarily \(G_s\), minimizes the worst absolute error, by the triangle inequality between endpoints.

No uniform error estimate tending to zero just with deviations of third and fourth moments from Gaussian ones is possible. In the rational example of Section 3, the law with probabilities \(2/3,1/6,1/6\) at \(0,\sqrt3,-\sqrt3\) matches the standard normal through order four, but gives \(1/\sqrt3\) instead of \(\sqrt{2/\pi}\). In fact the supremum is 1 with those same moments and the infimum is \(1/\sqrt3\), so (3) gives the exact necessary error there. For a counterexample even with **all** mixed moments through order four matched in any dimension, append independent standard normals to that discrete variable and take \(a=e_1,s=1\); moments factor and the test is unchanged. Even along nonzero deviations one can replace 3 by \(w\to3\), \(w>3\), placing total mass \(1/w\) symmetrically at \(\pm\sqrt w\) and the rest at zero; the error tends to \(\sqrt{2/\pi}-1/\sqrt3>0\). It is not solely a tie issue: the symmetric scalar law with \(X^2=1/2,5\) of probabilities \(8/9,1/9\) has the standard normal's first four moments, no zero, and \(B=(8/\sqrt2+\sqrt5)/9>.87\) whereas \(\sqrt{2/\pi}<.80\) (see the elementary \(\pi\) bounds in Section 7).

### 4.2 A one-sided polynomial Stein bound

Here are explicit constants and a way to make bounds checkable without computing (1). Work with the span of \(F\). For any polynomial \(q\) in this span write \(\alpha_i,\beta_i\) for the coefficients of **raw** \(x_i^3,x_i^4\). Define
\[
\begin{split}
k_{3i}&=v_i-3m_i S_{ii}+2m_i^3,\\
k_{4i}&=w_i-4m_i v_i+6m_i^2 S_{ii}-3m_i^4-3 C_{ii}^2,\\
D(q)&=\sum_i\big[(\alpha_i+4m_i\beta_i)k_{3i}+\beta_i k_{4i}\big].
\end{split}
\]
If \(q_-\le f_{a,s}\le q_+\) pointwise, then
\[
\boxed{\quad
D(q_-)-E_Q(f_{a,s}-q_-)
\ \le A_s-G_s\le\
D(q_+)+E_Q(q_+-f_{a,s}).\quad} \tag{4}
\]
In particular a symmetric bound is the larger of the two nonnegative Gaussian slacks each augmented by
\(\sum_i(|\alpha_i+4m_i\beta_i|\,|k_{3i}|+|\beta_i|\,|k_{4i}|)\)
for its polynomial. No quadrature of the slacks is required: use (2), and the Gaussian raw third and fourth moments \(m_i^3+3m_i C_{ii}\) and \(m_i^4+6m_i^2 C_{ii}+3C_{ii}^2\).

For the Stein proof, put \(z=x-m\) and
\[
\mathcal G h=\sum_{ij}C_{ij}\partial_{ij}h-\sum_i z_i\partial_i h.
\]
Use the centered polynomial blocks
\[
z_i,\quad z_i z_j-C_{ij},\quad
z_i^3-3C_{ii}z_i,\quad z_i^4-6 C_{ii}z_i^2+3C_{ii}^2.
\]
They have zero \(Q\)-mean by normal moments (integration by parts gives \(E Z^j=(j-1)E Z^{j-2}\) for a standard normal, \(j\ge2\)). Differentiation gives eigenvalues \(-1,-2,-3,-4\), respectively. Expand \(q-E_Q q\) in these blocks and divide each block by its eigenvalue to get \(h_q\) with \(\mathcal G h_q=q-E_Q q\). The first two blocks have zero mean also under \(X\); the last two have means \(k_{3i},k_{4i}\) and coefficients in \(q\) equal to \(\alpha_i+4m_i\beta_i,\beta_i\). Hence \(E_X\mathcal G h_q=D(q)\). The two Stein inequalities follow by adding the constant Gaussian mean to \(\mathcal G h_q\), comparing with \(f_{a,s}\) and integrating. Equivalently this is exact moment subtraction plus one-sided approximation; it does not differentiate the discontinuous test. Dropping the Gaussian slacks in general would contradict Section 4.1.

### 4.3 Explicit choices and a closed, cheap interval

Given a scalar polynomial \(q_s(x_s)\ge |x_s|\) of degree at most four, one can always use \(\pm q_s\) in (4). In particular Section 1 gives the sharp scalar cap \(U_s=\sup E|X_s|\) using just coordinate \(s\)'s four moments, so \(-U_s\le A_s\le U_s\). In the \(d=0\) case use \((x_s^2+u)/(2\sqrt u)\) for \(u>0\). The following formulas also use the direction.

Suppose \(R>0\). For any deterministic shift \(b\in\mathbb R^T\) put
\[
r_i=(w_i-4b_i v_i+6 b_i^2 S_{ii}-4 b_i^3m_i+b_i^4)^{1/4},\quad
W_b=|a^\top b|+\sum_i |a_i| r_i,\quad
L=\max\{|\mu|/R,\ R^2/W_b^2\}.
\]
One can take the largest \(L\) from several choices, e.g. \(b=0,m\). Set
\[
c=(Sa)_s/R,\qquad d_s=\sqrt{S_{ss}-c^2},\qquad
H(c,d)=\max_{L\le t\le1}\{ct+d\sqrt{1-t^2}\}.
\]
Here \(H(0,0)=0\); otherwise for \(d\ge0\), \(H=\sqrt{c^2+d^2}\) if \(c/\sqrt{c^2+d^2}\ge L\), and \(H=cL+d\sqrt{1-L^2}\) otherwise, by the unit-circle dot product or differentiation. A fully explicit interval is
\[
I=\big[\max\{-U_s,-H(-c,d_s)\},\ \min\{U_s,H(c,d_s)\}\big]. \tag{5}
\]
Use either Section 1 or just \(U_s=\sqrt{S_{ss}}\) for the cap. A bound on \(|A_s-G_s|\) is the greater distance of \(G_s\) to the ends of \(I\). This requires no search over laws.

Indeed \(\|Y\|_4\le W_b\) by the triangle inequality, so \(W_b\ge R\), and \(t=E|Y|/R\in[L,1]\) by Section 1.1 and Jensen. In \(L^2\) take the unit vector \(Y/R\). The projections of \(X_s,\operatorname{sgn}Y\) on it have coefficients \(c,t\); the residuals have norms \(d_s,\sqrt{P(Y\ne0)-t^2}\). Thus
\[
|A_s-ct|\le d_s\sqrt{P(Y\ne0)-t^2}\le d_s\sqrt{1-t^2},
\]
proving (5). This proof is also valid with ties.

For explicit multivariate polynomials in (4), let \(y=a^\top x\). With \(r_i>0\) for the active coordinates, Jensen's inequality for the fourth power gives
\[
y^4\le J(x)=W_b^3\left(|a^\top b|+\sum_{i:a_i\ne0}
       \frac{|a_i|}{r_i^3}(x_i-b_i)^4\right),\qquad E_X J=W_b^4 .
\]
Use weights proportional to \(|a^\top b|,|a_i|r_i\) and the corresponding signed normalized terms. Zero \(r_i\) can be replaced by positive \(\epsilon\) in the weights, denominators and \(W_b\), then take limits in the expectations. Consequently
\[
P_-(x)=\frac{3y^2}{2h}-\frac{J(x)}{2h^3}\le |y|\le
P_+(x)=\frac{y^2+R^2}{2R},\qquad h=W_b^2/R,
\]
by the factorization of Section 1.1 and a square. The lower polynomial has expectation \(R^3/W_b^2\) (in the limit if needed); the linear minorant \(\operatorname{sgn}(\mu)y\) gives \(|\mu|\). For any \(\gamma\in\mathbb R,\ \rho>0\) sandwich
\[
f_{a,s}=\gamma |y|+(x_s-\gamma y)\operatorname{sgn} y
\]
by using the respective bounds for \(|y|\) with reversal for negative \(\gamma\), and adding or subtracting \(((x_s-\gamma y)^2+\rho^2)/(2\rho)\). All polynomials are in the allowed span and correct also at zero. This supplies (4) with tunable coefficients using only the given data.

## 5. Outer average

Let \(P\) denote the law of \(a\), independent of \(X\). Write \(F_a\) for the list \(1,a_i,a_i a_j\ (i\le j),a_i^4\) and \(b_a=E_P F_a,\ n_a=1+2T+T(T+1)/2\). There is **no** third-moment constraint on \(a\).

For every real \(\lambda\ne0\),
\[
A_s(\lambda a;X)=\operatorname{sgn}(\lambda)A_s(a;X).
\]
Thus the square is degree zero, even under reversal, but \(A_s(0;X)=0\). Only the distribution of unoriented directions **with the mass at zero accounted for** matters. The stated moments need not determine that distribution or the answer. For example, with \(T=1,X=1\), use for \(a\) the two symmetric discrete laws in Section 4.1. They have identical mean, second and fourth moments but give outer values \(1/3\) and \(1\), respectively.

For an interval \([l(a),u(a)]\) from (1), (5) or any measurable certified bounds, define
\[
B_-(a)=\max(0,l(a),-u(a))^2,\qquad
B_+(a)=\max(l(a)^2,u(a)^2).
\]
Use the exact zero interval at \(a=0\) and intersect with the scalar cap. Then
\[
 E_P B_-\le E_P[A_s(a;X)^2]\le E_P B_+ . \tag{6}
\]
This is just the minimum and maximum of a square on the closed interval. Measurability of \(A_s\) follows by parameter integration with dominator \(|X_s|\); for (1) the endpoint functions are semialgebraic by Appendix A (e.g. describe a least upper bound by quantified inequalities), hence Borel. With only \(b_a\) known, use the infimum on the left and supremum on the right of
\[
 \sum_{j=1}^{n_a} q_j B_\pm(a_j),\qquad
 q_j\ge0,\quad\sum_j q_j F_a(a_j)=b_a .
\]
The finite integration and weight reduction of Section 2 prove this replacement, and the functions from (1) give a real-algebraic problem. For an error bound \(e(a)\) one may likewise use \(l=G_s-e,\ u=G_s+e\) in (6), without claiming semialgebraicity of \(\Phi\).

**Sharp joint version.** Pointwise optimization in (6) may use different inner laws at different directions. To optimize over *one* law of \(X\) and one independent law of \(a\), take the infimum and supremum of
\[
\boxed{\quad \sum_{j=1}^{n_a}q_j
     \left(\sum_{i=1}^{n+n_a}p_i x_{i,s}\operatorname{sgn}(a_j^\top x_i)\right)^2\quad} \tag{7}
\]
with the above outer constraints and \(p_i\ge0,\ \sum_i p_i F(x_i)=b_X\). Use precisely the three sign cases in (1). For any pair of laws, first fix \(X\)'s law and use the outer lemma and weight reduction on the actual bounded squared alignment, matching or improving it in the chosen direction. Next fix those at most \(n_a\) nodes and use the inner lemma preserving \(F\) and all their individual unsquared alignments. This needs at most \(n+n_a\) nodes and preserves the new objective exactly. Conversely the two discrete laws can be taken independently, so all feasible values of (7) are legitimate. This proves sharpness and the same atom caps for attained extrema. Taking nonnegative square roots gives RMS bounds.

## 6. Ties and one-sign inputs

At every tie the contribution is exactly zero; in particular
\[
A_s=E[X_s1_{\{Y>0\}}]-E[X_s1_{\{Y<0\}}],\qquad
(\operatorname{sgn}(Y)X_s)^2=X_s^2 1_{\{Y\ne0\}} .
\]
This also proves the conditional second-moment identity in the question by expanding the square of the column sum: the distinct ordered pairs factor by conditional independence, and the diagonal terms use the second equality. If \(R=0\), \(Y=0\) a.s. and all alignments vanish. Vanishing \(S_{ss}\) alone forces the \(s\)-th alignment to vanish. For \(R>0\) a tie atom is still allowed, with \(P(Y\ne0)\ge R^4/W_b^4\) by Cauchy–Schwarz on \(Y^2 1_{\{Y\ne0\}}\).

If \(X\ge0\) componentwise a.s. and \(\tau a\ge0\) for a common \(\tau=\pm1\), then
\[
A_s=\tau E[X_s1_{\{Y\ne0\}}]
=\tau(m_s-E[X_s1_{\{Y=0\}}]).
\]
Thus \(A_s=\tau m_s\) **iff** \(X_s=0\) a.s. on the tie event. This holds if \(a_s\ne0\), since a sum of nonnegative terms can vanish only if every term vanishes. It holds for all \(s\) if the sign is strict in every coordinate. With zero coefficients allowed, the last equality requested in the question is false: the deterministic example in Section 3 has \(a\ge0,\ X\ge0,\ A_2=0\ne1=m_2\). If \(a=0\) use the zero answer directly.

## 7. Numerical rows, with analytic and rational checks

Use \(a=(1,3/5)\). The intervals here are **certified outer enclosures from (4)**, not claims that the rounded ends are the sharp values of (1). They apply to all laws with the indicated moments. The point and error columns use the exact moments of the named distributions. The error bounds are for \(|A_s-G_s|\) componentwise.

| law | Gaussian point \(G\) | interval for \(A_1\) | interval for \(A_2\) | error bounds | actual \(A\) analytically |
|---|---|---|---|---|---|
| \(Z\) | \((.740893,.626909)\) | \([.14276,1]\) | \([-.14295,1]\) | \((.599,.770)\) | \((.740893,.626909)\) |
| shifted | \((.834625,.588176)\) | \([.18709,1.05224]\) | \([-.19879,1]\) | \((.648,.787)\) | \((.834625,.588176)\) |
| ReLU | \((.540423,.483659)\) | \([.33500,.50533]\) | \([.22150,.50533]\) | \((.206,.263)\) | \((.398942,.398942)\) |
| masked | \((.712170,.526387)\) | \([-.13478,1]\) | \([-.49493,1]\) | \((.847,1.022)\) | \((.544040,.503741)\) |

In particular the four reported Monte Carlo pairs \((.7408,.6270),(.8351,.5882),(.3989,.3989),(.5440,.5039)\) lie in the respective rectangles by direct comparison. The first Gaussian coordinate in the ReLU row is **outside** even the moment-only enclosure. With nonnegative support also supplied, both coordinates in that row are exactly \(1/\sqrt{2\pi}\); the printed \(.3989\) is approximate, not literally that singleton.

### 7.1 Checking the point values and true laws

Write \(K=\sqrt{2/\pi},\ M=K/2,\ g=K(13/14,11/14)\). In the first row \(\sigma=7/5,\ Ca=(1.3,1.1)\), giving \(g\). The shift gives
\[
e^{-(5/14)^2/2}g+\big(\tfrac12(2\Phi(5/14)-1),0\big).
\]
Its exact raw moments in coordinate 1 are \(1/2,5/4,13/8,73/16\) by binomial expansion, not exactly the simulation entries.

For ReLU the common moments are \(M,1/2,2M,3/2\) by integrating on the positive half-line, using \(\phi'=-x\phi\). The off-diagonal second moment is \(1/6+\sqrt3/(4\pi)\): represent the two normals by projections of a standard planar normal on axes at angle \(\theta=\pi/3\). Its angle is uniform and independent of radius by polar integration, with mean squared radius 2. Thus the product expectation after ReLU is
\[
\frac1\pi\int_{\theta-\pi/2}^{\pi/2}\cos t\cos(t-\theta)\,dt
=\frac{(\pi-\theta)\cos\theta+\sin\theta}{2\pi}.
\]
Subtract \(mm^\top\) to use (2), and use Section 6 for the actual law.

For independent fair masks, independent also of \(Z\), conditioning gives second moments \(1,1\) on the diagonal and \(1/4\) off-diagonal, zero odd marginals, and fourth moments \(6,6\). The all-zero mask has probability \(1/4\). Both active gives conditional alignment \(\sqrt2 g\); just coordinate \(i\) active gives \(\sqrt2 K e_i\). Hence
\[
A=\frac{\sqrt2}{4}\big(g+K(1,1)\big),\qquad
G=K(1.15,.85)/\sqrt{1.66}.
\]

The displayed point and actual values have absolute rounding error below \(10^{-6}\). For reproducible interval arithmetic, one can use \(3.14159265358979<\pi<3.14159265358980\) (use \(\pi/4=4\arctan(1/5)-\arctan(1/239)\) by the tangent addition formula and the acute angle, and terms \(j=0,\ldots,12\) with next-term error in the alternating arctangent series). Enclose square roots by bisection to width \(10^{-14}\). For \(0\le z=\mu/\sigma<1\) use the sums through \(j=12\) of
\[
e^{-z^2/2}=\sum_{j\ge0}\frac{(-z^2/2)^j}{j!},\qquad
2\Phi(z)-1=K\sum_{j\ge0}\frac{(-1)^j z^{2j+1}}{2^j j!(2j+1)}
\]
with next-term error, by integrating the exponential series. The error column rounds the larger distances to the interval ends upward.

### 7.2 Certificates for the enclosures

Here are short integer certificates so the enclosures require no numerical optimization assumption. In the first, shifted and masked rows let \((x,z)\) be the two coordinates and put
\[
Q(x,z)=c+d x+e z+f x^2+g xz+h z^2+i x^3+j x^4,\qquad D_0=10^6 .
\]
In each line below, \(-Q/D_0\) is a lower polynomial for the indicated component.

~~~text
row       s     c       d      e       f        g       h       i       j
Z         1   217534       0      0  -699526  -553455  327041       0   96304
Z         2   360383       0      0  -272443  -926617  229410       0   96302
shifted   1   237725   73028  40343  -704185  -486621  333678  -26468   81359
shifted   2   394132   75756  41830  -271127  -829267  228521  -27493   73680
masked    1   240024       0      0  -457390  -420901  284726       0   28773
masked    2   398855       0      0  -112838  -715109  236292       0   25232
~~~

For the check, orient the input as \((\epsilon x,\epsilon z)\), with \(z\ge-rx,\ r=5/3,\ \epsilon=\pm1\). Away from ties the target is \(x\) or \(z\) in these coordinates. For each sign set
\[
A=\epsilon d+D_0 1_{\{s=1\}},\quad B=\epsilon e+D_0 1_{\{s=2\}},\quad
P=c+A x+f x^2+\epsilon i x^3+jx^4 .
\]
We need \(P+(B+g x)z+h z^2\ge0\). Its minimum on the half-line is at the boundary or the unconstrained vertex. Thus check
\[
U=P-r x(B+g x)+h r^2x^2>0\quad(x\in\mathbb R),\qquad
V=P-(B+g x)^2/(4h)>0\quad(x\ge B/(2hr-g)).
\]
Here \(h>0,\ 2hr-g>0\). On ties both orientations apply and give \(Q\ge D_0|x_s|\) in original coordinates, more than required.

For upper bounds, \(E|X_s|\le1\) suffices when \(S_{ss}=1\). For shifted coordinate 1 and either ReLU coordinate respectively, the following lists in **ascending** powers give univariate \(W\) with \(W(x)/D_0\ge |x|\):
~~~text
shifted    432096   114991    600203   -150574    12508
ReLU       139799    99836   1839102  -1255569   271964
~~~

Details of the small rational sign checks are given here as variation pairs (left end, right end). For **each** of the six lines and **both** signs, \(U\) has pair \((2,2)\) at \(-\infty,+\infty\), and \(V\) has pair \((1,1)\) at \(B/(2hr-g),+\infty\), with \(V\) positive at its left end. For both \(W\)'s and both signs \(W(\epsilon x)-D_0 x\) has pair \((2,2)\) at \(0,+\infty\). All leading coefficients are positive and \(W(0)>0\). Thus there are no roots on the tested domains, proving positivity by continuity. For clarity, the following exact-arithmetic pseudocode reproduces the pairs (polynomial remainders over the rationals); the variation rule is proved in Appendix A.

~~~text
variations(p,t):
    q = derivative(p)
    signs = []
    while p != 0:
        if t == +inf:  b = leadingCoefficient(p)
        if t == -inf:  b = leadingCoefficient(p) * (-1)^degree(p)
        if finite(t):  b = evaluate(p,t)
        if b != 0: append sign(b) to signs
        if q == 0: break
        p,q = q,-remainder(p,q)            # simultaneous
    return number of adjacent unequal entries of signs

# For each row and epsilon use these coefficient arrays, starting at degree 0:
U = [c, A-r*B, f-r*g+h*r*r, epsilon*i, j]
V = [c-B*B/(4*h), A-B*g/(2*h), f-g*g/(4*h), epsilon*i, j]
# For W use [W0, epsilon*W1-D0, W2, epsilon*W3, W4].
~~~

Taking expectations now just dots coefficients into the moment lists. For \(Z\), shifted, masked respectively the lower pairs before outward rounding are
\[
(.1427665,-.1429475),\quad
(.1874348125,-.198477625),\quad
(-.13477275,-.49492375).
\]
The shifted upper bound is \(1.05223025\). For ReLU the univariate bound is \(E|X_s|<.50533\). Since \(A_1+.6A_2=E|Y|\ge m_1+.6m_2\), subtract \(.6\cdot .50533\) to bound \(A_1\) below, or subtract \(.50533\) and divide by \(.6\) to bound \(A_2\) below. This too is a polynomial minorant: use \(|y|\ge y\) and the other coordinate's upper polynomial. The displayed intervals even allow using the prompt's rounded moment entries literally: for the shifted row those give lower bounds \(.187095165,-.198781692\) and upper \(1.052135962\) for component 1; for ReLU they give the cap \(.5051765184\) and \(m_1+.6m_2=.63824\).

## Appendix A. Why the finite algebraic problems are exact algorithms

Here is one elimination argument, to specify the meaning of exact rational certification without relying on numerical convergence.

**Univariate sign counts.** For a nonconstant real polynomial \(P\) and a polynomial \(H\), the sum of \(\operatorname{sgn} H\) over the **distinct real zeros** of \(P\) in an interval with non-root endpoints equals the drop of sign variations from left to right in the sequence starting with \(P,P'H\), continuing by negative Euclidean remainders and stopping before zero. One can first reduce \(P'H\) modulo \(P\); use this convention below (for \(H=1\) no reduction is needed). If the second polynomial vanishes after reduction the sum is zero. At an endpoint discard zeros; use leading signs at infinity with the degree parity at \(-\infty\).

To prove the reduced rule, the ratio of the second polynomial to the first is \(HP'/P\) minus a polynomial. At a zero \(r\) of multiplicity \(m_r\), it has simple pole coefficient \(m_r H(r)\), or no pole if \(H(r)=0\), by factoring out \((x-r)^{m_r}\). Cancel the gcd of the first two polynomials; away from its roots this divides the entire sequence by a common nonzero factor, not changing variations. In the coprime sequence the last term is constant, adjacent terms never vanish together, and at a zero of an interior term its neighbors have opposite signs by the remainder identity. Thus such terms cause no change of variation, including when evaluated by dropping zeros. At a pole the first pair loses one variation if the ratio goes from negative to positive and gains one in the opposite case. This gives exactly the stated sum. Without initial reduction, at a root of the first polynomial the same ratio has the same pole part, and the same neighbor argument applies (the Euclidean divisions still terminate). This proves in particular the root test used in Section 7.

**Eliminate one existential quantifier.** Given a Boolean combination of polynomial sign tests in \(x\) with remaining parameters, treat each specialization as univariate. Branch on zero coefficients to fix degrees and separate constants and identically zero polynomials. Let \(P\) be the product of the nonconstant test polynomials \(f_1,\ldots,f_k\). If none, there is nothing to eliminate. Every sign pattern realized anywhere occurs at a zero of \(P\), a zero of \(P'\), or on one of the tails at infinity (computed by leading signs): signs are constant between consecutive distinct zeros, and Rolle's theorem supplies a sample in every bounded gap. Constant derivatives need no root test.

For \(J=P,P'\) nonconstant, use the rule just proved with first polynomial \(J\) and
\(H=\prod_i f_i^{e_i}\) for \(e_i\in\{0,1,2\}\). These sums determine the counts of each sign vector at the roots of \(J\). Indeed for \(z\in\{-1,0,1\}\) the three indicators are \((z^2-z)/2,1-z^2,(z^2+z)/2\); expand their products and sum (exponent zero means 1). Test the Boolean formula on the vectors with positive counts and on the tail vectors. All operations are rational operations and sign branches in the coefficients, including the degree drops in division. The branching tree is finite by the degree bounds; denominators are nonzero on their branches and signs can be cleared, for instance by multiplying by squared denominators. This expresses the result as a Boolean combination of polynomial conditions on the remaining parameters. Iterate, using negation for universal quantifiers.

For rational inputs and one free objective variable, isolate the real roots of the final nonconstant test polynomials' product by the same root counts. For example, a bound beyond all roots of \(\sum_{j=0}^d c_j t^j\) is \(2+\sum_{j<d}|c_j/c_d|\) by dominance of the leading term. Split intervals at rational non-roots in their middle thirds until each contains at most one distinct root; this terminates by positive separation of finitely many distinct roots. Check signs on gaps at rational points and at the isolated roots by the sign-count rule on their intervals. This yields the endpoints and endpoint flags. Every step has a finite rational check, including certificates that a claimed sharp bound can be approached, not just that it is valid. For algebraic inputs one can also quantify their defining polynomials and isolations. No efficiency claim is intended.

## Appendix B. Obstruction to a uniform finite SDP lift

We give the argument because nonlinearity of (1), a failed relaxation or irrational optimal values alone would **not** prove this obstruction.

**A section of the moment domain.** In four variables \(z\), take a list of linear forms consisting of all sums of one through four coordinates with repetitions, one per multiset, starting with the four coordinates themselves. Write \(Lz\) for the list (\(T=4+10+20+35=69\)). Intersect the feasible moment domain with the affine equations
\[
E\big(X_i-L_i(X_1,\ldots,X_4)\big)^2=0\qquad (i>4).
\]
These are linear in \(S\) and force \(X=LZ\) a.s. for a random four-vector \(Z\). This section projects linearly onto the full moment domain \(\mathcal M\) through degree four in four variables, with mass one. Indeed products of \(k\) coordinates for \(1\le k\le4\) can be recovered using
\[
k! y_1\cdots y_k
=\sum_{I\subseteq\{1,\ldots,k\}}(-1)^{k-|I|}
             \left(\sum_{i\in I}y_i\right)^k .
\]
Expansion cancels every monomial missing an index and leaves the indicated coefficient. Take repeated \(y_i\)'s as necessary. Conversely every such \(Z\) realizes the listed moments by \(X=LZ\), with finiteness by the fourth-norm triangle inequality. Affine sections and linear images preserve finite SDP lifts by adding equations and projecting. So it suffices to rule out a lift for \(\mathcal M\).

**Two facts about a putative lift.** Write \(\mathcal M\) as the image under an affine map \(\pi\) of \(\{u:H(u)\succeq0\}\), where \(H\) is affine symmetric; combine blocks and parametrize affine equations first. One may assume \(H\) is positive definite at some feasible \(u\). In fact take a feasible matrix of maximal rank. Its kernel is contained in the kernel of every feasible matrix, since the kernel of the average of two PSD matrices is the intersection of their kernels. Impose annihilation of this common kernel as affine equations, reparametrize, and compress to its orthogonal complement. One may append a constant positive block.

1. If \(h(u)\) is affine and nonnegative on the lifted feasible set, attaining zero there, then \(h(u)=\operatorname{tr}(B H(u))\) for some \(B\succeq0\). Separate the affine space of \((H(u),h(u))\) from the disjoint open convex set \(\{(P,t):P\succ0,\ t<0\}\). A nonzero separating functional bounded above on the latter and below on the former has form \(-\operatorname{tr}(BP)+\lambda t\), \(B\succeq0,\lambda\ge0\), by scaling and testing positive definite matrices (approximate rank-one tests). Its supremum on the open set is zero. On the affine space it must be constant, and at a feasible zero of \(h\) it is at most zero, hence identically zero. Strict feasibility excludes \(\lambda=0\); divide by \(\lambda\).
2. Let \(V(z)\) be the vector of monomials through degree four, the moment vector of a point mass. There is a nonempty open neighborhood of some \(z_0\) with \(C^2\) functions \(u(z),R(z)\) satisfying
\[
\pi(u(z))=V(z),\qquad H(u(z))=R(z)R(z)^\top .
\]
Here is a local selection proof. These are polynomial equations over the countable field generated over \(\mathbb Q\) by all fixed coefficients, with a real solution in the lift and matrix variables at every \(z\) by PSD factorization. Choose the four entries of \(z_0\) algebraically independent over that field, successively avoiding countably many algebraic numbers over each enlarged field. Take any solution there. Extend the independent tuple by a maximal subtuple of solution entries keeping independence, and hold these added entries constant as \(z\) varies. Each remaining entry is algebraic over the field of the chosen tuple. Adjoin them successively by their minimal polynomials over the preceding field, with coefficients expressed as rational functions of earlier entries, denominators nonzero at the point. In characteristic zero each derivative in the new variable is nonzero at its root (an irreducible polynomial is coprime to its derivative). The implicit function theorem therefore produces smooth local branches.

   To verify that the branches preserve the original equations, induct on the adjoined entries. At the independent stage all polynomial identities over the fixed field are formal identities. For an identity at the next stage divide as a polynomial in the new entry by its monic minimal polynomial. The remainder coefficients vanish at the earlier tuple by minimality, and, after clearing nonvanishing denominators, continue to vanish locally by induction. Thus each identity holds as a local identity. Intersect the neighborhoods for the finitely many required equations. This proves the fact without assuming a globally smooth choice of lifts.

**Contradiction.** Use the homogeneous quartic
\[
p(x,y,z,t)=x^2y^2+y^2z^2+z^2x^2+t^4-4xyzt .
\]
It is nonnegative by arithmetic–geometric mean on the first four terms. It is not a sum of squares of homogeneous quadratics: absence of \(x^4,y^4,z^4\) forces the coefficients of \(x^2,y^2,z^2\) in every quadratic to be zero. Absence of \(x^2t^2,y^2t^2,z^2t^2\) then forces the \(xt,yt,zt\) coefficients to be zero. The remaining monomials cannot produce \(xyzt\).

Apply fact 1 to the affine functional of \(\pi(u)\) giving the expectation of \(p(Z-z_0)\), with \(z_0\) from fact 2. This is nonnegative and vanishes at a lift of the point mass at \(z_0\). On the local branches we obtain
\[
p(z-z_0)=\operatorname{tr}(B R(z)R(z)^\top)
         =\sum_{ij} (B^{1/2}R(z))_{ij}^{\,2}.
\]
Each summand's unsquared function is \(O(\|z-z_0\|^2)\), since its square is bounded by the quartic; its value and first derivative vanish at \(z_0\). Taylor expand at \(z_0+\epsilon v\), divide the identity by \(\epsilon^4\) and let \(\epsilon\to0\). This expresses \(p(v)\) as the sum of squares of the homogeneous quadratic Taylor terms, a contradiction. Thus even the feasible moment domain has no such lift in general. Projecting away the alignment would give precisely that domain from any lift of the joint feasible set.

## 8. Suggested Lean/Mathlib dependency order

Below are suggested lemma names and contents, not assertions about existing declarations. Use indices in `Fin T`, vectors as real coordinate functions, probability measures and a.e. equalities. Work with a predicate for attainable values; establish nonemptiness and boundedness before using `sInf` and `sSup`. The checker for a particular sandwich does not need the general elimination or non-lift results.

**Probability and scalar law**

1. `sign_cases`, `sign_mul`, `sign_sq_indicator`: trichotomy including the tie, multiplicativity, square as nonzero indicator.
2. `integrable_momentList`, `measurable_signTest`, `integrable_signTest`: fourth-moment domination, mixed second products by Cauchy–Schwarz, and domination by \(|X_s|\).
3. `gram_sub_mean_psd`, `dot_variance`, `zero_sq_ae`: covariance and zero-variance branches; `alignment_dot`: \(\sum_s a_s A_s=E|Y|\).
4. `abs_quartic_gap`, `third_mismatch_gap`, `abs_eq_nodes`: factorization, Cauchy–Schwarz gap, masses at \(0,\pm b\).
5. `twoNode_variance`, `twoNode_fourth_range`, `squareLaw_limit`: interpolation and limiting upper construction of Section 1.1.
6. `moment_basis_diag`, `quadratic_rule`, `cubic_interlace`: diagonal quadratic form, two-node division, continuous increasing inverse branches of the rational function.
7. `lagrange_rule_exact`, `lagrange_weight_pos`, `escaping_rule_limit`: degree-four integration, positivity, first-moment convergence on the escaping family.
8. `hermite_abs_minorant`, `lower_e_cases`, `upper_touch_exists`, `quartic_abs_majorant`: the two pointwise certificates and the root/limit cases. Package as `scalar_endpoints` with attainment flags.

**Finite optimization and certificates**

9. `integral_mem_affineHull`, `integral_mem_closedHull`, `interior_simplex_approx`, `support_slack_zero_ae`: the geometric and integration steps in Section 2.
10. `integral_mem_convexHull` by dimension induction, then `compress_affine_dependence` and `compress_one_sided` preserving the constant row.
11. `atomic_moments_iff`, `atomic_alignment_endpoints`: reconstruct a probability by weighted Dirac masses; prove the two inequalities for each endpoint of (1) and the equality tests.
12. `psd_null_annihilates`, `shift_form_descends`, `spectral_weights_moments`: Cauchy–Schwarz in the semidefinite form, quotient, finite-dimensional spectral theorem. Deduce `scalar_extended_hankel_iff` and `isolated_root_lmi`.
13. `variation_drop`, `sign_pattern_counts`, `rolle_samples`, `eliminate_one_variable`, `isolate_real_roots`: Appendix A in order. Deduce semialgebraic endpoint graphs and Borel measurability. The small rational certificates in Section 7 need only the variation checker, polynomial identities and rational inequalities.
14. Separate non-lift branch: `moment_section_polarize`, `compress_common_kernel`, `affine_psd_dual_zero`, `generic_smooth_section` (algebraic independence, simple-root implicit functions, persistence of identities), `quartic_taylor_sos`, `quartic_not_sos`. Combine as Appendix B.

**Gaussian, error, degeneracies and outer law**

15. `gaussian_factor_rotate`, `normal_sign_integrals`, `normal_moment_recurrence`, `gaussian_alignment`: factor covariance, rotate product density, compute zeroth and first half-line integrals, prove (2) with the variance-zero branch first.
16. `interval_worst_error`, `stein_blocks`, `stein_moment_defect`, `sandwich_error`: endpoint distance, eigenpolynomials, raw-to-centered translation, integration of the pointwise sandwich.
17. `shifted_fourth_norm`, `project_sign_residual`, `arc_max`, `jensen_quartic_envelope`: (5) and the explicit polynomials of Section 4.3.
18. `tie_decomposition`, `one_sign_exact_iff`, `iid_column_square`: the support condition and diagonal/distinct-pair expansion. For Section 7 add `relu_polar_product`, `mask_four_cases` and the elementary exponential and cdf interval remainders.
19. `alignment_measurable_param`, `alignment_sq_scale`, `interval_square_bounds`, `outer_integral_bounds`: parameter integration, nonzero-scaling invariance, interval squaring and expectation monotonicity.
20. `outer_compress`, `inner_preserve_directions`, `independent_atomic_product`: compress the outer measure first, preserve all remaining tests simultaneously, and realize the product law. Deduce (7), keeping the inner weights and nodes outside the direction index.
