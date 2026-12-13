# Results

Write \(e=\epsilon\), \(J=\mathbf1\mathbf1^\top\), and \(P=I-J/n\).

The distinction between an expansion at fixed \(e\) and a joint expansion in \(e,\sigma\) is essential here. They give very different numerical answers.

| Part | Status | Main result |
|---|---|---|
| 1 | **PROVED** | A nonzero \(\sigma^0\) term generally survives. Its order in the second moment is \(e^{2T}\). The joint leading polynomial has terms through \(e^2\sigma^{4T-4}\). |
| 2 | **PROVED** | Explicit recursions for the absolute moment, fourth moment, and covariance are given below. |
| 3 | **OPEN in full** | I obtain explicit uniform remainder bounds, and a finite, although extremely expensive, certified approximation for the positive moments. I do not obtain a practical deterministic 3% certificate for the numerical values or a relative certificate for every signed covariance entry. |
| 4 | **PROVED** | The common direction has a qualitatively different leading term. Its fixed-\(e\) second moment starts at \(e^{4T-2}\sigma^2\). There are additional degeneracies specific to the logit index \(b\). |
| 5 | **PROVED** | All the moments in the question tend to zero at infinite iteration count, both for fixed \(e>0\) and for \(eT\) fixed. |

The most important numerical finding is that **even the complete joint leading polynomial is insufficient at \(\sigma=0.05\)**. In particular, my numerical estimate of the all-ones fourth moment there is about \(3.7\times10^{10}\) times its joint leading approximation.

I distinguish numerical estimates, deterministic coefficient evaluations, and rigorous error bounds throughout.

The parenthetical requirement about pool moments introduces \(m,K\) and a different range of \(\sigma\), without defining a pool or its moments. I cannot assign a mathematical meaning to that additional requirement from the given setting.

---

# 1. Exact recurrence and fixed-\(e\) expansion — PROVED

## 1.1 An exact defect recurrence

Set

\[
L=2T-1,\qquad q_0=1+ne,\qquad
D_k=q_k+e,\qquad q_{k+1}=\frac{q_k}{D_k},
\]

and define

\[
a_k=\frac{e}{D_k^2},\qquad b_k=\frac1{D_k}.
\]

Here \(q_k\) is the uniform marginal after \(k\) normalizations, counting the first column normalization as step 1. In particular,

\[
B(0)=\frac{q_L}{n}J.
\]

Strictly speaking, at finite \(T\) the uniform marginal is \(q_L\), whereas its infinite-iteration fixed point is \(1-e\). The distinction is extremely small at the parameters in the question.

The following recurrence is useful both for proofs and for numerical work. It avoids subtracting two nearly equal final column sums.

Maintain a matrix \(A_k\), oriented so that its columns are about to be normalized. Initially,

\[
A_0=\operatorname{softmax}_{\rm row}(Z)+eJ.
\]

Let

- \(d_k\) be its column marginal minus \(q_k\mathbf1\),
- \(r_k\) be its row marginal minus \(q_k\mathbf1\),
- \(m_k=\mathbf1^\top d_k=\mathbf1^\top r_k\).

Initially \(r_0=0\), \(m_0=0\). For \(0\le k<L\), compute

\[
\boxed{
\begin{aligned}
F_k&=A_k\operatorname{diag}\bigl((D_k\mathbf1+d_k)^{-1}\bigr),\\
r_{k+1}&=\frac{a_kd_k}{1+b_kd_k},\\
m_{k+1}&=a_km_k-a_k\sum_j\frac{d_{kj}^2}{D_k+d_{kj}},\\
d_{k+1}&=
P\frac{r_k-F_kd_k}{D_k}
+\frac{m_{k+1}}n\mathbf1,\\
A_{k+1}&=F_k^\top .
\end{aligned}}
\tag{1}
\]

All vector divisions are componentwise. The desired column sums and their total are

\[
\boxed{C=q_L\mathbf1+r_L,\qquad
\mathbf1^\top C=nq_L+m_L.}
\tag{2}
\]

The explicit recurrence for \(m_k\) is particularly important.

### Proof

The new normalized marginal is

\[
\frac{q_k+d}{D_k+d}
=q_{k+1}+\frac{e}{D_k^2}\frac{d}{1+d/D_k}.
\]

This gives the second equation in (1). Summing the identity

\[
\frac{d}{1+d/D_k}=d-\frac{d^2}{D_k+d}
\]

gives the third equation.

For the opposite marginal use

\[
\frac1{D_k+d_j}
=\frac1{D_k}-\frac{d_j}{D_k(D_k+d_j)}.
\]

Thus \(F_k\mathbf1-q_{k+1}\mathbf1=(r_k-F_kd_k)/D_k\). Its total is \(m_{k+1}\), so projecting and restoring the mean gives the fourth equation. Transposition prepares the next normalization. This proves (1)–(2). \(\square\)

An additional exact consequence is

\[
\boxed{
m_L=-\sum_{k=0}^{L-1}
\left(\prod_{\ell=k}^{L-1}a_\ell\right)
\sum_j\frac{d_{kj}^2}{D_k+d_{kj}}.}
\tag{3}
\]

In particular \(m_L\le0\). This identity explains why there is a different answer in the common direction.

---

## 1.2 The linearization

For a logit index \(p=(a,b)\), let

\[
g_p(Z)=\frac{\partial C(Z)}{\partial Z_{ab}}\in\mathbb R^n,
\qquad p_b=Pe_b.
\]

Here \(e_b\) denotes a coordinate vector.

Then

\[
h_{ab}=c^\top g_p(Z).
\]

Define the scalar sequence

\[
\lambda_0=\frac1n,\qquad
\lambda_{2t+2}=b_{2t+1}a_{2t}\lambda_{2t}
\quad(0\le t<T-1),
\]

and put

\[
\boxed{
\lambda=a_{L-1}\lambda_{L-1}
=\frac{e^T}{n}
\prod_{t=0}^{T-1}D_{2t}^{-2}
\prod_{t=0}^{T-2}D_{2t+1}^{-1}.}
\tag{4}
\]

The exact derivative at the origin is

\[
\boxed{g_{ab}(0)=\lambda p_b.}
\tag{5}
\]

Consequently,

\[
\boxed{
\mathbb E h_{ab}^2
=\lambda^2(P\Sigma P)_{bb}+O(\sigma^2).}
\tag{6}
\]

This answers the question about the surviving constant term.

### Proof

Write the centered rows of \(Z\) as \(z_i=PZ_{i:}^\top\) and put \(y=\sum_i z_i\). The first-order initial defect is \(d_0^{[1]}=y/n\).

At the uniform matrix, the centered part of the product of the uniform matrix with a centered vector is zero. Also, the total defect has zero first derivative, by (3). The linearization of (1) therefore gives

\[
d_{k+1}^{[1]}=b_kr_k^{[1]},\qquad
r_{k+1}^{[1]}=a_kd_k^{[1]}.
\]

It follows that the odd \(d_k^{[1]}\) vanish, and

\[
d_{2t}^{[1]}=\lambda_{2t}y.
\]

The last normalized marginal has first derivative \(\lambda y\). Differentiating in \(Z_{ab}\) gives (5). Gaussian conditioning gives (6). \(\square\)

The \(T\)-dependence in (4) is quite sharp. Since

\[
q_{k+1}-(1-e)=\frac e{D_k}\bigl(q_k-(1-e)\bigr),
\]

we have

\[
1\le D_k\le1+(n+1)e^{k+1}.
\]

In particular,

\[
\exp\!\left(-\frac{2(n+1)e}{1-e}\right)
\le\frac{n\lambda}{e^T}\le1.
\tag{7}
\]

Thus \(\lambda=e^T(1+O_n(e))/n\), uniformly in \(T\).

---

## 1.3 The second-order expansion of the column sums

The next two constants are

\[
S=\sum_{\substack{0\le k<L\\ k\ {\rm even}}} b_k\lambda_k,
\qquad
U=\sum_{\substack{0\le k<L\\ k\ {\rm even}}}
b_k\lambda_k^2\prod_{\ell=k}^{L-1}a_\ell .
\tag{8}
\]

With \(z_i,y\) as above, the complete expansion through degree two is

\[
\boxed{
\begin{aligned}
PC(Z)
&=\lambda\left(
y+\frac12\sum_i P(z_i^{\odot2})-S P(y^{\odot2})
\right)+O(\|Z\|^3),\\
\mathbf1^\top C(Z)-nq_L
&=-U\|y\|^2+O(\|Z\|^3).
\end{aligned}}
\tag{9}
\]

Here \(\odot\) denotes componentwise multiplication.

The small-\(e\) behavior is

\[
S=\frac1n(1+O_n(e)),\qquad
\boxed{U=\frac{T}{n^2}e^{2T-1}(1+O_n(e)).}
\tag{10}
\]

The relative \(O_n(e)\) in (10) is uniform in \(T\).

### Proof

The row-softmax expansion gives

\[
d_0=\frac1n y+\frac1{2n}\sum_iP(z_i^{\odot2})+O(\|Z\|^3).
\]

At an even step, the centered quadratic term from normalizing \(d_k\) is

\[
-a_kb_k\lambda_k^2 P(y^{\odot2}).
\]

At the next step the first-order odd defect vanishes. Consequently no product of the first-order matrix variation with a first-order odd defect contributes to the centered quadratic term. Propagating the displayed contribution through the remaining linear maps gives the first line of (9).

For the total use (3). Only even \(k\) contribute at degree two, and their contributions are exactly those in (8).

Finally (7) and its partial-product version give the stated estimates of \(S,U\). Each of the \(T\) terms in \(U\) has the same power \(e^{2T-1}/n^2\), with uniformly bounded relative correction. \(\square\)

---

## 1.4 Expansion of the gradient

From now on let \(X\) be standard Gaussian, and let \(x_i=PX_{i:}^\top\), \(y=\sum_i x_i\).

Define

\[
v_b=\lambda p_b.
\]

Differentiating (9) gives

\[
\boxed{
\begin{aligned}
g_{ab}(\sigma X)
&=v_b+\sigma w_{ab}(X)+\sigma^2 u_{ab}(X)+\cdots,\\
w_{ab}(X)
&=\lambda P\bigl[p_b\odot(x_a-2Sy)\bigr]
-\frac{2U}{n}y_b\mathbf1.
\end{aligned}}
\tag{11}
\]

The coefficient \(u_{ab}\) is a homogeneous quadratic polynomial. An exact finite recursion to compute it, and every higher coefficient, is given in Section 2.2.

For concise moment formulas write

\[
\langle x,y\rangle_\Sigma=x^\top\Sigma y,
\qquad |x|_\Sigma^2=\langle x,x\rangle_\Sigma.
\]

For \(p=(a,b)\), \(q=(c,d)\), define

\[
\begin{aligned}
V_{pq}^{(0)}&=\langle v_b,v_d\rangle_\Sigma,\\
V_{pq}^{(2)}&=\mathbb E\left[
\langle w_p,w_q\rangle_\Sigma+
\langle v_b,u_q\rangle_\Sigma+
\langle u_p,v_d\rangle_\Sigma\right].
\end{aligned}
\tag{12}
\]

Then

\[
\boxed{\mathbb E[h_p h_q]
=V_{pq}^{(0)}+\sigma^2V_{pq}^{(2)}+O(\sigma^4).}
\tag{13}
\]

The diagonal gives the requested second moment.

**It is important to retain both terms containing \(u\)** in (12). Squaring the Hessian contribution alone can give a very inaccurate coefficient.

---

# 2. Other moments and computable coefficients — PROVED

## 2.1 Gaussian conditioning

There is a considerable simplification because \(c\) is Gaussian and independent of \(Z\).

For every fixed \(Z\),

\[
\boxed{
\begin{aligned}
\mathbb E[h_p^2\mid Z]&=|g_p|_\Sigma^2,\\
\mathbb E[|h_p|\mid Z]&=\sqrt{\frac2\pi}|g_p|_\Sigma,\\
\mathbb E[h_p^4\mid Z]&=3|g_p|_\Sigma^4,\\
\mathbb E[h_ph_q\mid Z]&=\langle g_p,g_q\rangle_\Sigma.
\end{aligned}}
\tag{14}
\]

In particular the two alternative absolute-moment quantities in the question differ by exactly \(\sqrt{2/\pi}\).

Let \(s=|v_b|_\Sigma>0\), \(V_2=V_{pp}^{(2)}\), and

\[
W=\mathbb E\langle v_b,w_p\rangle_\Sigma^2.
\]

Then

\[
\boxed{
\begin{aligned}
\mathbb E|h_p|
&=\sqrt{\frac2\pi}
\left[s+\frac{\sigma^2}{2s}
\left(V_2-\frac{W}{s^2}\right)\right]+O(\sigma^4),\\
\mathbb E h_p^4
&=3s^4+3\sigma^2(2s^2V_2+4W)+O(\sigma^4).
\end{aligned}}
\tag{15}
\]

These follow by substituting (11) in (14) and expanding the scalar functions. Odd powers have zero Gaussian expectation. The nonzero-\(s\) assumption is needed for the norm expansion.

If \(s=0\), the appropriate leading formulas are instead

\[
\boxed{
\begin{aligned}
\mathbb E h_p^2&=\sigma^2\mathbb E|w_p|_\Sigma^2+O(\sigma^4),\\
\mathbb E|h_p|&=\sigma\sqrt{2/\pi}\,\mathbb E|w_p|_\Sigma+O(\sigma^2),\\
\mathbb E h_p^4&=3\sigma^4\mathbb E|w_p|_\Sigma^4+O(\sigma^6).
\end{aligned}}
\tag{16}
\]

There is no singular division by a zero leading variance in these formulas.

Since \(w_p\) is linear in standard Gaussians, its moment coefficients admit particularly simple evaluation. Write

\[
\Gamma_p=\mathbb E[w_pw_p^\top],\qquad
M_p=\Sigma^{1/2}\Gamma_p\Sigma^{1/2}.
\]

Then

\[
\begin{aligned}
\mathbb E|w_p|_\Sigma^2&=\operatorname{tr}M_p,\\
\mathbb E|w_p|_\Sigma^4&=(\operatorname{tr}M_p)^2+2\operatorname{tr}(M_p^2),\\
\mathbb E|w_p|_\Sigma&=
\frac1{2\sqrt\pi}\int_0^\infty
\frac{1-\det(I+2tM_p)^{-1/2}}{t^{3/2}}\,dt.
\end{aligned}
\tag{17}
\]

The last identity follows from the integral representation of the square root and the Gaussian Laplace transform.

---

## 2.2 Finite recursion for arbitrary Taylor coefficients

Here is one implementable method that also includes all the cross terms in (12).

Use truncated series in \(t\), with ordinary coefficients rather than factorial-scaled derivatives. Start with \(Z=tX\). For the derivative in direction \(E_{ab}\), propagate a pair of series consisting of the value and its directional derivative.

A scalar inverse series \(v=1/u\) is computed using

\[
v_0=u_0^{-1},\qquad
v_j=-u_0^{-1}\sum_{i=1}^j u_i v_{j-i}.
\tag{18}
\]

The derivative of the inverse is \(\dot v=-v^2\dot u\).

Initialize with

\[
\exp(tX_{ij})=\sum_{k=0}^N\frac{t^kX_{ij}^k}{k!}.
\]

Perform row softmax using (18), then use (1), propagating derivatives by the product and quotient rules. The \(t^j\) coefficient of the final \(\dot r_L\) is \(g_p^{[j]}(X)\).

For second and fourth moments, multiply the resulting polynomials according to (14). Evaluate every Gaussian monomial using

\[
\mathbb E\prod_i X_i^{k_i}
=\begin{cases}
\prod_i(k_i-1)!!,&\text{all }k_i\text{ even},\\
0,&\text{otherwise}.
\end{cases}
\tag{19}
\]

This is a finite coefficient recursion for any \(n,T,e,\Sigma\). For fixed-\(e\) coefficients through \(\sigma^2\), it can be implemented very cheaply. In particular,

\[
\mathbb E u_p(X)=\sum_{i,j}u_p(E_{ij}),
\tag{20}
\]

because \(u_p\) is homogeneous quadratic. The same basis evaluation handles products of two linear terms.

---

## 2.3 The common direction has explicit coefficients

Take \(\Sigma=J\), so \(c=\xi\mathbf1\) with \(\xi\sim N(0,1)\).

Equation (11) gives

\[
h_{ab}=-2U\sigma\,\xi y_b+O_{L^p}(\sigma^2)
\]

for every finite \(p\). Since \(y\sim N(0,nP)\), \(y_b\) has variance \(n-1\).

Therefore

\[
\boxed{
\begin{aligned}
\mathbb E h_{ab}^2
&=4U^2(n-1)\sigma^2+O(\sigma^4),\\
\mathbb E |h_{ab}|
&=\frac{4U\sqrt{n-1}}{\pi}\sigma+O(\sigma^2),\\
\mathbb E h_{ab}^4
&=144U^4(n-1)^2\sigma^4+O(\sigma^6),\\
\mathbb E[h_{ab}h_{cd}]
&=4U^2nP_{bd}\sigma^2+O(\sigma^4).
\end{aligned}}
\tag{21}
\]

The leading fourth moment is nine times the square of the leading second moment. The leading random variable is a product of independent Gaussian variables.

---

# 3. The expansion that matters when \(e\) and \(\sigma\) are both small — PROVED

The fixed-\(e\) expansion is very poorly conditioned as \(e\) tends to zero.

A useful joint expansion assigns weight 1 to each logit and weight 2 to \(e\). Equivalently, expand under

\[
Z\longmapsto tZ,\qquad e\longmapsto t^2e.
\]

This keeps the competing powers together.

## 3.1 Leading joint polynomial

Define

\[
A=\frac{PZP}{n},\qquad f_0=\frac{PZ^\top\mathbf1}{n},\qquad f_{-1}=0.
\]

The following recurrence alternates between the column and row spaces,

\[
\boxed{
f_{k+1}=
\begin{cases}
-A f_k+e f_{k-1},&k\ {\rm even},\\
-A^\top f_k+e f_{k-1},&k\ {\rm odd}.
\end{cases}}
\tag{22}
\]

Define two polynomials

\[
\boxed{
C_\perp^{*}=e f_{L-1},\qquad
M^{*}=-\sum_{k=0}^{L-1}e^{L-k}\|f_k\|^2.}
\tag{23}
\]

The leading joint gradient is obtained by differentiating these polynomials,

\[
\boxed{
g_p^{*}=\partial_p C_\perp^{*}
+\frac{\mathbf1}{n}\partial_p M^{*}.}
\tag{24}
\]

The two summands in (24) have different weighted degrees. In detail,

\[
\begin{aligned}
P g_p(tZ;t^2e)&=t^{2T}\partial_p C_\perp^{*}(Z;e)+O(t^{2T+1}),\\
\mathbf1^\top g_p(tZ;t^2e)&=
t^{4T-1}\partial_p M^{*}(Z;e)+O(t^{4T}).
\end{aligned}
\tag{25}
\]

The derivatives on the left are taken with respect to the actual logits at the scaled arguments.

### Proof

The weighted-degree-one part of \(d_0\) is \(f_0\). The doubly centered matrix \(PA_kP\) has weighted-degree-one part \(A\) or \(A^\top\), according to the orientation.

Suppose the leading term of \(d_k\) is \(f_k\), of degree \(k+1\). In (1), the leading contribution of \(r_k\) is \(ef_{k-1}\). The leading centered matrix-times-defect contribution is \(Af_k\) or \(A^\top f_k\). All remaining terms have higher weighted degree.

For completeness, the total component cannot interfere with this induction. Equation (3), applied at intermediate steps, gives \(m_k\) of weighted degree at least \(2k+2\) for \(k\ge1\). Its contribution to the centered product is higher order.

This proves (22) by induction. The last column normalization contributes \(e f_{L-1}\). Substitution in (3) gives the second expression in (23). Differentiation decreases the weighted degree by one. \(\square\)

The recurrence includes the fixed-\(e\) linear term to its leading order in \(e\) and all intermediate powers of \(\sigma^2/e\).

---

## 3.2 Closed polynomial form

For the scalar recurrence \(F_0=1,F_1=x,\ F_{k+1}=xF_k+eF_{k-1}\),

\[
F_k(x)=\sum_{j=0}^{\lfloor k/2\rfloor}
\binom{k-j}{j}e^j x^{k-2j}.
\]

Consequently,

\[
\boxed{
C_\perp^{*}
=e\sum_{i=0}^{T-1}
\binom{T-1+i}{2i}
e^{T-1-i}(A^\top A)^i f_0.}
\tag{26}
\]

In the second moment of its gradient, the pure powers range from

\[
e^{2T}\sigma^0
\quad\text{through}\quad
e^2\sigma^{4T-4}.
\]

For the common direction the corresponding endpoints are

\[
e^{4T-2}\sigma^2
\quad\text{through}\quad
e^2\sigma^{8T-2}.
\]

Thus, in the regime \(\sqrt e\ll\sigma\ll1\), the highest-degree gradient terms behave as

\[
\begin{array}{c|cc}
&\text{centered direction}&\text{common direction}\\ \hline
h & e\sigma^{2T-2}&e\sigma^{4T-1}\\
\mathbb E h^2&e^2\sigma^{4T-4}&e^2\sigma^{8T-2}\\
\mathbb E h^4&e^4\sigma^{8T-8}&e^4\sigma^{16T-4}
\end{array}
\tag{27}
\]

where the table indicates powers and suppresses their nonzero Gaussian coefficients.

The crossover depends strongly on the moment being calculated because high moments give much greater weight to large Gaussian realizations.

---

## 3.3 Computing the joint Gaussian coefficients at \(n=4\)

Here is a lower-dimensional deterministic method for evaluating the joint leading even moments. It avoids enumerating monomials of degree several hundred in sixteen variables.

Let \(H\) have orthonormal columns spanning \(\mathbf1^\perp\). Set

\[
W=H^\top XH,\qquad y=H^\top X^\top\mathbf1/\sqrt n.
\]

The entries of \(W\) and \(y\) are mutually independent standard Gaussians. Write

\[
W=U_0\operatorname{diag}(s_i)V_0^\top,\qquad x_i=s_i^2,\qquad
z=\frac{\sigma^2}{n^2e}.
\]

In this subsection \(x_i\) are squared singular values.

Define

\[
p_k(t)=\sum_{j=0}^{\lfloor k/2\rfloor}
\binom{k-j}{j}t^{(k-2j)/2},
\]

and the ordinary polynomials

\[
F(x)=p_{L-1}(zx),\qquad
Q(x)=\sum_{k=0}^{L-1}p_k(zx)^2.
\tag{28}
\]

Although the odd \(p_k\) contain a square root, \(Q\) is a polynomial.

For a polynomial \(G\), form the divided-difference matrix

\[
D(G)_{ij}=
\begin{cases}
(G(x_i)-G(x_j))/(x_i-x_j),&i\ne j,\\
G'(x_i),&i=j.
\end{cases}
\]

The two vectors \(a=U_0^\top H^\top e_a\), \(b=V_0^\top H^\top e_b\) are independent uniform sphere vectors of radius \(\sqrt{1-1/n}\), independent of the singular values. Use a fresh standard Gaussian \(y\) in singular coordinates.

Define the symmetric matrix

\[
K(G)_{ij}=D(G)_{ij}(s_i a_i b_j+s_j a_j b_i).
\]

The two leading gradients in these coordinates are

\[
\boxed{
\begin{aligned}
g_\perp^*
&=e^T\left[
\frac{F(x)\odot b}{n}+\frac{K(F)y}{\sqrt n}
\right],\\
g_{\rm sum}^*
&=-\sigma e^{L}\left[
\frac{2}{n\sqrt n}(Q(x)\odot b)^\top y
+\frac1n y^\top K(Q)y
\right].
\end{aligned}}
\tag{29}
\]

Here \(g_{\rm sum}^*\) is scalar, the derivative of the total mass.

These expressions follow by differentiating the polynomial of \(W^\top W\) in (26) and (23). The derivative of \(G(W^\top W)\) in the singular basis is its divided-difference matrix multiplied entrywise by the derivative of \(W^\top W\). This last assertion follows first for monomials by the product rule and then by linearity.

For \(g_\perp^*\), conditional on \(a,b,s\), use

\[
\begin{aligned}
\mathbb E_y\|d+Ky\|^2&=\|d\|^2+\operatorname{tr}K^2,\\
\mathbb E_y\|d+Ky\|^4
&=(\|d\|^2+\operatorname{tr}K^2)^2
+2\operatorname{tr}K^4+4d^\top K^2d.
\end{aligned}
\tag{30}
\]

For \(d^\top y+y^\top Ky\), the first four cumulants are

\[
\begin{aligned}
\kappa_1&=\operatorname{tr}K,\\
\kappa_2&=\|d\|^2+2\operatorname{tr}K^2,\\
\kappa_3&=6d^\top Kd+8\operatorname{tr}K^3,\\
\kappa_4&=48d^\top K^2d+48\operatorname{tr}K^4.
\end{aligned}
\]

Use the raw second moment \(\kappa_2+\kappa_1^2\) and fourth moment

\[
\kappa_1^4+6\kappa_1^2\kappa_2+3\kappa_2^2
+4\kappa_1\kappa_3+\kappa_4.
\]

These identities follow by expanding the Gaussian quadratic-form moment generating function.

The remaining angular averages require degree at most four in each of \(a,b\). At \(n=4\), they can be computed with the six unoriented axes of a regular icosahedron, using both signs if the integrand has odd terms. Alternatively, use the second and fourth standard sphere moments.

### A three-variable polynomial quadrature

For any symmetric polynomial \(R(x_1,x_2,x_3)\), the squared singular values of a \(3\times3\) standard Gaussian matrix satisfy

\[
\boxed{
\mathbb E R
=\frac12\mathbb E\left[
u(x_1-v)(x_2-v)R(x_1,x_2,v)
\right],}
\tag{31}
\]

where independently

\[
u\sim\chi_2^2,\quad v\sim\chi_1^2,\quad w\sim {\rm Uniform}[0,1],
\qquad x_{1,2}=\tfrac u2(1\pm\sqrt{1-w^2}).
\]

To verify (31), start with the singular-value density proportional to

\[
\exp(-\textstyle\sum s_i^2/2)
\prod_{i<j}|s_i^2-s_j^2|.
\]

For three variables the sign of the oriented Vandermonde is a sum of three pairwise signs with cyclic orientations. After symmetrization the three integrals coincide. Restrict the first two singular values to \(s_1>s_2\), and substitute \(s_1=\sqrt u\cos\theta,\ s_2=\sqrt u\sin\theta\), \(w=\sin2\theta\). The Jacobian and the factor \(s_1^2-s_2^2\) give the stated weight. The normalization follows by putting \(R=1\), since \(\mathbb E[u(x_1-v)(x_2-v)]=2\).

For total polynomial degree \(m\), Gauss–Laguerre for \(u/2\), generalized Gauss–Laguerre with parameter \(-1/2\) for \(v/2\), and Gauss–Jacobi for \(w^2\) suffice. Safe respective orders are

\[
\left\lceil\frac{m+4}{2}\right\rceil,\quad
\left\lceil\frac{m+4}{2}\right\rceil,\quad
\left\lceil\frac{m+2}{4}\right\rceil+1.
\]

The integrand is polynomial in \(w^2\) after symmetrization. Thus this is polynomial-exact quadrature, apart from floating-point evaluation.

---

# 4. Numerical evaluation at the requested sizes

All logarithms in the numerical moment tables are base 10. This is necessary because many of the answers underflow ordinary double precision.

## 4.1 Fixed-\(e\) coefficients

For \(n=4,T=20,e=10^{-6}\), I obtain

\[
\begin{aligned}
\lambda&=2.4999750001750\,10^{-121},\\
S&=0.2499990000040000,\\
U&=1.2499753127937\,10^{-234}.
\end{aligned}
\]

For \(\Sigma=I\),

\[
\boxed{
\mathbb E h_{ab}^2
=4.6874062511\,10^{-242}
+3.3397452555\,10^{-234}\sigma^2+O(\sigma^4).}
\tag{32}
\]

The relative coefficient multiplying \(\sigma^2\) is

\[
71\,249\,323.75.
\]

Already at \(\sigma=0.001\) the second term is about 71 times the constant term. Higher powers are even more important.

The constant-term absolute and fourth moments have logarithms

\[
\log_{10}\mathbb E|h_{ab}|=-120.762594,\qquad
\log_{10}\mathbb E h_{ab}^4=-482.181014.
\]

For \(\Sigma=J\),

\[
\begin{aligned}
\mathbb E|h_{ab}|&\sim 2.7565900340\,10^{-234}\sigma,\\
\mathbb E h_{ab}^2&\sim (4.3300414999\,10^{-234})^2\sigma^2,\\
\mathbb E h_{ab}^4&\sim9(4.3300414999\,10^{-234})^4\sigma^4.
\end{aligned}
\]

The following illustrate the inadequacy of the fixed-\(e\) leading terms.

| \(\Sigma\) | \(\sigma\) | \(\log_{10}\mathbb E|h|\) | \(\log_{10}\mathbb E h^2\) | \(\log_{10}\mathbb E h^4\) |
|---|---:|---:|---:|---:|
| \(I\), constant term | any | -120.763 | -241.329 | -482.181 |
| \(J\), leading term | .001 | -236.560 | -472.727 | -944.500 |
| \(J\), leading term | .010 | -235.560 | -470.727 | -940.500 |
| \(J\), leading term | .050 | -234.861 | -469.329 | -937.704 |

## 4.2 Joint leading polynomial

The second and fourth moments below were evaluated by the polynomial quadrature of Section 3.3. The absolute moments were estimated by weighted Gaussian sampling of the joint polynomial.

For \(I\), the table uses the leading centered component. The higher-weight common component in (24) is negligible at the displayed precision.

| \(\Sigma\) | \(\sigma\) | \(\log_{10}\mathbb E|h^*|\) | \(\log_{10}\mathbb E(h^*)^2\) | \(\log_{10}\mathbb E(h^*)^4\) |
|---|---:|---:|---:|---:|
| \(I\) | .001 | -113.437 | -221.758811 | -428.230914 |
| \(I\) | .010 | -80.181 | -151.334319 | -282.274654 |
| \(I\) | .050 | -53.679 | -98.273275 | -176.093196 |
| \(J\) | .001 | -218.565 | -422.247090 | -807.213166 |
| \(J\) | .010 | -147.304 | -274.463597 | -505.672872 |
| \(J\) | .050 | -93.535 | -166.885868 | -290.454438 |

The two highest powers within the joint leading polynomials exchange order approximately as follows. These figures are obtained from the ratio of their coefficients.

| Moment | \(\Sigma=I\) | \(\Sigma=J\) |
|---|---:|---:|
| Second | .003817 | .003908 |
| Fourth | .003857 | .003929 |

These are crossovers between two individual monomials. Other monomials also contribute there. Equations (22)–(24) retain them all.

## 4.3 Full nonlinear map

The following are **importance-sampling estimates**, not certified numerical enclosures.

I propagated derivatives of (1) using the exact nonlinear normalizations, with separate centered and total defects. The simulation used 28,000 draws per importance distribution at each displayed \(\sigma\), averaging over the sixteen input indices.

| \(\Sigma\) | \(\sigma\) | \(\log_{10}\mathbb E|h|\) | \(\log_{10}\mathbb E h^2\) | \(\log_{10}\mathbb E h^4\) |
|---|---:|---:|---:|---:|
| \(I\) | .001 | -113.438 | -221.764 | -428.235 |
| \(I\) | .010 | -80.183 | -151.322 | -282.076 |
| \(I\) | .050 | -53.680 | -97.954 | -172.985 |
| \(J\) | .001 | -218.562 | -422.257 | -807.230 |
| \(J\) | .010 | -147.291 | -274.340 | -503.938 |
| \(J\) | .050 | -93.254 | -164.095 | -279.887 |

Estimated relative standard errors of the sampling calculation were

| \(\Sigma\) | \(\sigma\) | Absolute | Second | Fourth |
|---|---:|---:|---:|---:|
| \(I\) | .001 | 0.45% | 0.83% | 2.00% |
| \(I\) | .010 | 0.52% | 0.98% | 3.64% |
| \(I\) | .050 | 0.70% | 1.20% | 1.86% |
| \(J\) | .001 | 0.88% | 1.99% | 6.65% |
| \(J\) | .010 | 1.00% | 2.95% | 14.27% |
| \(J\) | .050 | 1.20% | 1.98% | 3.42% |

In particular, the last decimal places in the preceding table should be used for reproducibility checks, not interpreted as established accuracy.

### Size of the discrepancy

At \(\sigma=.05\), the estimated ratios of full moments to joint leading moments are

| Moment | \(I\) | \(J\) |
|---|---:|---:|
| Absolute | 1.00 | 1.91 |
| Second | 2.09 | \(6.18\,10^2\) |
| Fourth | \(1.28\,10^3\) | \(3.69\,10^{10}\) |

The corresponding estimated relative errors of using the leading polynomial, measured against the full moment, are about \(52\%\) and \(99.84\%\) for the two second moments, and \(99.92\%\) and essentially \(100\%\) for the fourth moments.

The large discrepancy has a mathematical explanation. The fourth moment of the common leading gradient contains powers through degree 316 in the Gaussian input. Such expectations place substantial mass at Gaussian radii of order \(\sqrt{316}\). At \(\sigma=.05\), the associated logits can be of order one. The small-logit Taylor expansion is then evaluated far outside the region occupied by a typical unweighted draw.

Uniform derivative bounds at ordinary real logits do not, by themselves, solve this problem.

---

## 4.4 Covariance at the requested sizes

For either \(I\) or \(J\), permutation symmetry and the exact row-shift invariance of softmax imply

\[
\boxed{
\mathbb E[h_{ab}h_{cd}]
=V
\begin{cases}
1,&a=c,\ b=d,\\
-1/(n-1),&a=c,\ b\ne d,\\
\rho,&a\ne c,\ b=d,\\
-\rho/(n-1),&a\ne c,\ b\ne d,
\end{cases}}
\tag{33}
\]

where \(V=\mathbb E h_{11}^2\).

To compute \(\rho\), define

\[
R=\frac{\mathbb E\sum_b\|\sum_a\Sigma^{1/2}g_{ab}\|^2}
{n\mathbb E\sum_{ab}\|\Sigma^{1/2}g_{ab}\|^2}.
\]

Then

\[
\rho=\frac{nR-1}{n-1}.
\tag{34}
\]

Indeed, summing all same-column covariances gives \(n V+n(n-1)\rho V\). The remaining entries follow from \(\sum_bh_{ab}=0\).

Here are numerical estimates of \(\rho\) from the full map.

| \(\sigma\) | \(\Sigma=I\) | \(\Sigma=J\) |
|---:|---:|---:|
| .001 | -.2321 | -.2762 |
| .010 | -.2649 | -.2881 |
| .050 | -.2759 | -.3071 |

For comparison the fixed-\(e\) leading term has \(\rho=1\) in both cases. Even its **sign for different rows** is misleading over the interval of interest.

---

# 5. Remainders and certification — OPEN in full

I give three types of bounds. The first establishes a uniform analytic Taylor remainder. The second gives a uniform remainder for the joint expansion. The third describes a finite numerical enclosure and its cost.

## 5.1 A uniform complex neighborhood

The following constants are deliberately conservative. They make the remainder independent of unspecified derivative constants.

For \(e>0\), set

\[
R_0=\frac{1+e}{e},\qquad
\kappa=\frac1{R_0^2(1+2neR_0^3)},\qquad
\gamma=\kappa^2.
\]

Define

\[
\boxed{
\delta_T=\max\left\{\frac{\gamma^2}{10^4},
\frac1{1000L^2}\right\}.}
\tag{35}
\]

At every real logit matrix the column sums have a holomorphic continuation to the complex entrywise polydisc of radius \(\delta_T\), with

\[
|C_j|\le2.
\tag{36}
\]

In particular the smaller radius \(\gamma^2/10^4\) works simultaneously for all \(T\).

A useful improvement on a bounded real box \(\|Z\|_\infty\le B\) is to replace \(R_0\) by \(\min(R_0,\exp(4B))\).

### Proof

Write \(V=\operatorname{softmax}_{\rm row}(Z)+eJ\), and represent the current matrix by

\[
V_{ij}\exp(u_i-v_j).
\]

Initially \(u=v=0\). A column update replaces

\[
v_j\leftarrow\log\left(\sum_i V_{ij}e^{u_i}+e e^{v_j}\right),
\]

and a row update replaces

\[
u_i\leftarrow-\log\left(\sum_j V_{ij}e^{-v_j}+e e^{-u_i}\right).
\]

For real matrices the oscillations within each potential vector never exceed \(\log R_0\). This follows by comparing the sums in the logarithms for two different output indices.

The total mass always exceeds \(1/2\). In fact if the old total is \(s\), the new one is at least \(s/(s+e)\). The matrix entry ratio is at most \(R_0^3\). Each marginal therefore exceeds \(1/(2nR_0^3)\).

The derivatives of a potential update with respect to the old potentials form stochastic rows. Every weight on the opposite potential group is at least \(\kappa/n\). In a pair of updates all rows of the product share weights at least \(\kappa^2/n\) on the same group. Their action on the diameter of a vector is thus bounded by \(1-\gamma\). This remains true for the diameter of a complex vector, by subtracting the common mass before taking convex combinations.

For a complex input perturbation of norm \(\delta\le10^{-3}\), the change in \(\log V_{ij}\) is at most \(6\delta\). This follows by bounding the exponential series in the softmax denominator, followed by the logarithm series.

For a probability vector \(p\) and complex \(z_i\) of diameter \(\eta\le .1\),

\[
\left|\log\sum_i p_i e^{z_i}-\sum_i p_i z_i\right|
\le2\eta^2.
\tag{37}
\]

To see this, subtract the weighted mean, expand the exponentials, and use the logarithm series. The linear term vanishes.

If the diameter of the perturbations of the potentials is \(\Delta\), one update thus differs from its real stochastic linear map by a vector of norm at most

\[
6\delta+2(\Delta+12\delta)^2.
\tag{38}
\]

For \(\delta\le\gamma^2/10^4\), the bound \(\Delta\le .01\gamma\) at the beginning of each pair of updates is preserved. During the pair the diameter is less than \(.012\gamma\); (38) is less than \(.001\gamma^2\). The diameter growth caused by both errors is at most \(.004\gamma^2\), less than the \(.01\gamma^2\) removed by the pair contraction.

Alternatively, for \(\delta\le1/(1000L^2)\), induction using (38) gives \(\Delta_k\le20k\delta\) for \(k\le L\), even without pair contraction.

These estimates preserve the local logarithm branches and bound the changes in logarithms of the matrix entries by less than .1. Since the real final column sums are at most one, (36) follows. \(\square\)

---

## 5.2 Fixed-\(e\) Taylor remainder for every moment

Put

\[
r=\delta_T/2,\qquad
K=\frac{4\sqrt n\|\Sigma\|_{\rm op}^{1/2}}{\delta_T}.
\]

For every real center \(Z_0\), the vector \(\Sigma^{1/2}g_p\) has norm at most \(K\) in the complex polydisc of radius \(r\) about \(Z_0\), by Cauchy's derivative estimate applied to (36).

Let \(G_{p,N}\) be its Taylor polynomial of total degree \(N\) about \(Z_0\). For

\[
u=\|Z-Z_0\|_\infty/r<1
\]

we have

\[
\boxed{
\|\Sigma^{1/2}g_p-G_{p,N}\|
\le K\frac{u^{N+1}}{1-u}.}
\tag{39}
\]

This is the one-variable Cauchy estimate applied along the line from \(Z_0\) to \(Z\).

For expansion about zero one can also use this bound outside the disc by replacing its right-hand side there by

\[
K\left(1+\sum_{j=0}^N u^j\right).
\tag{40}
\]

Indeed the exact gradient is bounded by \(K\) on all real inputs, and Cauchy's bound controls each polynomial coefficient separately.

Call the resulting nonnegative bound \(E_N(Z)\). The following four expressions are rigorous absolute remainders for (14) with \(G_{p,N}\) substituted for the exact gradient,

\[
\boxed{
\begin{aligned}
\mathcal R_{\rm abs}
&=\sqrt{2/\pi}\,\mathbb E E_N,\\
\mathcal R_2
&=\mathbb E[(2K+E_N)E_N],\\
\mathcal R_4
&=12\mathbb E[(K+E_N)^3 E_N],\\
\mathcal R_{\rm cov}
&=\mathbb E[(2K+E_N)E_N].
\end{aligned}}
\tag{41}
\]

The covariance expression uses the same uniform gradient error for both indices.

The proof uses the reverse triangle inequality, the difference of squares, and the mean-value bound for \(x^4\). The expectations in (41) reduce to one-dimensional integrals. For \(Z=\sigma X\) at center zero, the distribution of the maximum absolute entry is

\[
\Pr(\|Z\|_\infty\le t)
=\left(2\Phi(t/\sigma)-1\right)^{n^2}.
\tag{42}
\]

The \(T\)-independent version follows by using \(\delta=\gamma^2/10^4\) in (39)–(41).

These bounds also justify the Taylor expansions used in Sections 1 and 2. For a nonzero leading norm the scalar square root is analytic in a neighborhood of that norm. Split the Gaussian integral into that neighborhood and its complement, use the analytic bound on the former, and the Gaussian tail bound on the latter.

---

## 5.3 An explicit remainder for the joint leading polynomials

A different bound preserves the powers of \(e\) and the iteration count much better near zero.

Put

\[
b=\max(\|Z\|_\infty,\sqrt{ne}),\qquad b_0=10^{-3}.
\]

On the complex domain \(\|Z\|_\infty\le b\), \(|e|\le b^2/n\), \(b\le b_0\), recurrence (1) gives

\[
\begin{aligned}
\|d_k\|_\infty&\le3b(20b)^k,\\
\|r_L\|_\infty&\le4|e|b(20b)^{L-1},\\
|m_L|&\le10|e|b^2(20b)^{2L-2}.
\end{aligned}
\tag{43}
\]

Here the first inequality also applies to the initial defect.

To verify these bounds, the softmax series gives
\(\|A_0-q_0J/n\|_\infty\le3b/n\). Assuming the bound for \(d_k\), the accumulated changes of the normalized entries give
\(\|A_k-q_kJ/n\|_\infty\le7b/n\). For example the accumulated marginal perturbations are bounded by \(3b/(1-20b)\), and all denominators have modulus at least \(1-3b-3b^2\).

Use \(P\) in the fourth equation of (1), together with
\(\|P\|_{\infty\to\infty}\le2\). The previous bounds imply

\[
\|d_{k+1}\|_\infty
\le 2.1|e|\|d_{k-1}\|_\infty
+(16b+1.01|e|)\|d_k\|_\infty.
\]

This proves the first bound since \(n\ge2\). The second is immediate from the formula for \(r\). The third follows from (3), using the geometric ratio \(1.01|e|/(20b)^2\le .001263\).

Now use the scaling variable \(t\) of (25). For \(b<b_0/2\), let

\[
R=\frac{b_0}{2b}>1.
\]

Cauchy's derivative estimate on a further logit disc of radius \(b_0/2\), using (43), gives the following bounds for the gradient errors at \(t=1\),

\[
\boxed{
\begin{aligned}
\|Pg_p-\partial_p C_\perp^*\|_\infty
&\le16 R^2 e(20b_0)^{L-1}
\frac{R^{-(L+2)}}{1-R^{-1}},\\
|\mathbf1^\top g_p-\partial_p M^*|
&\le20 R^2 e b_0(20b_0)^{2L-2}
\frac{R^{-(2L+2)}}{1-R^{-1}} .
\end{aligned}}
\tag{44}
\]

The powers \(L+2,2L+2\) are the first possible omitted weighted degrees. The same moment inequalities as (41) convert these to moment remainders, using the triangle inequality to combine the centered and common components.

For the complement \(b\ge b_0/2\), an explicit bound is the global real gradient bound of Section 5.2 plus the norm of (24). One can use (19) or a scalar norm majorant of (22) to integrate this complement.

The bounds (43)–(44) are uniform in \(T\). Their useful domain is too small for the requested numerical application. In fact \(\sqrt{ne}=.002\) already exceeds \(b_0\) at the specified parameters. This bound establishes the joint expansion and its remainder, but does not certify its numerical adequacy there.

---

## 5.4 A finite deterministic enclosure covering the whole specified interval

The preceding global Taylor radius can be used locally instead of expanding everything about zero. This permits a rigorous, albeit impractical, arbitrarily accurate approximation.

I give explicit constants so the distinction between truncation error and integration cost is clear.

At \(n=4,T=20,e=10^{-6}\), use

\[
\delta=\frac1{1000\cdot39^2}
=6.57462\,10^{-7},\qquad
r=\delta/2,\qquad K=24\,336\,000.
\]

The value of \(K\) covers both requested covariance matrices.

Partition the logit cube \([-4,4]^{16}\) into rectangular cells of side at most \(r\). Expand the exact conditional gradient around each cell center through degree \(N=4095\), using the coefficient recursion in Section 2.2 at that center.

At every point of its cell, \(u\le1/2\), so

\[
\|\Sigma^{1/2}g_p-G_{p,N}\|
\le K2^{-4095}<10^{-1225}.
\]

Consequently the absolute errors in the integrated second, absolute, covariance and fourth moments resulting from this replacement are all less than \(10^{-1199}\).

For the Gaussian tail outside the cube, each input entry has standard deviation at most .05, and

\[
\Pr(\|Z\|_\infty>4)\le32e^{-3200}.
\]

Multiplication by \(3K^4\) still gives a bound less than \(10^{-1350}\).

The expectation of a polynomial on each cell is a finite sum. The necessary one-dimensional truncated Gaussian moments are obtained by integration by parts,

\[
\begin{aligned}
I_0(l,u)&=\Phi(u)-\Phi(l),\\
I_1(l,u)&=\phi(l)-\phi(u),\\
I_j(l,u)&=l^{j-1}\phi(l)-u^{j-1}\phi(u)+(j-1)I_{j-2}(l,u),
\end{aligned}
\tag{45}
\]

with endpoints rescaled by \(\sigma\).

For the absolute moment one can additionally approximate \(\sqrt{x}\) on \(0\le x\le4K^2\) by

\[
2K\sum_{j=0}^M
\binom{1/2}{j}(-1)^j\left(1-\frac{x}{4K^2}\right)^j.
\]

Its uniform remainder is at most \(2K/\sqrt{M+1}\), by the binomial coefficients or their telescoping tail. For example \(M=10^{2440}\) suffices for an absolute error less than \(10^{-1211}\). This last degree illustrates the unfavorable nature of this particular rigorous bound.

### A rigorous positive lower bound

To turn the absolute errors into relative errors, the following simple lower bound suffices.

On the complex logit polydisc \(\|Z\|_\infty\le10^{-6}\), at the specific \(n,T,e\) in question, recurrence (1) gives the sharper estimates

\[
\|d_k\|_2\le5\,10^{-6}(1.01\,10^{-3})^k,\qquad
\|r_L\|_2<8\,10^{-126},\qquad
|m_L|<2.3\,10^{-243}.
\tag{46}
\]

For verification, the initial softmax perturbation has maximal entry less than \(5.01\,10^{-7}\). The sum of the bounds on \(d_k\) keeps every \(A_k\) entry within \(3\,10^{-6}\) of the uniform entry. Thus the Euclidean operator norm of its doubly centered part is at most \(1.2\,10^{-5}\). Applying (1) in Euclidean norm, including the mean component, gives the inductive inequality

\[
\|d_{k+1}\|_2
\le1.001\,10^{-6}\|d_{k-1}\|_2+
1.4\,10^{-5}\|d_k\|_2.
\]

The characteristic majorant is smaller than \(1.01\,10^{-3}\). The remaining two estimates follow by substitution in (1) and (3).

Now restrict to the real input event

\[
Z_{ab}\in[.8\,10^{-11},10^{-11}],
\qquad |Z_{ij}|\le10^{-13}\quad((i,j)\ne(a,b)).
\]

Its probability exceeds \(10^{-192}\) for every \(\sigma\in[.001,.05]\), by lower-bounding each normal density by 7 on those intervals.

On this event \(y_b=\sum_i(PZ_{i:}^\top)_b\ge5.85\,10^{-12}\), where here \(y\) is formed from \(Z\) itself. Apply the Cauchy estimate from (46) on the half-radius disc. The gradient in the common direction differs from its linear term by less than \(2\,10^{-246}\), so its absolute value exceeds \(10^{-245}\). In the identity case the centered gradient norm exceeds \(10^{-121}\).

Using (14), it follows that **each of the six positive moments in question exceeds \(10^{-1174}\)**, uniformly on the whole requested interval.

Hence the finite cellwise formula just described has a truncation and tail error smaller than \(10^{-24}\) relative for those moments, well within 3%, in exact arithmetic.

For the covariance the same construction gives an absolute error smaller than \(10^{-1199}\). For a computed covariance of absolute magnitude greater than \(10^{-1197}\), this would imply a relative error below 3%.

### What remains open

The finite approximation above is a mathematical certificate for its truncation error. Its direct evaluation would require of order

\[
(8/r)^{16}>10^{118}
\]

cells before exploiting dimension reduction or any other structure.

That is not a usable numerical integration algorithm. I have not evaluated this sum. I also have not proved a lower bound on the absolute value of every off-row signed covariance over the whole interval.

Accordingly my practical 3% numerical certification remains **OPEN**. The largest observed sampling standard error was \(14.27\%\), about 4.8 times the requested 3% tolerance, and a standard error is itself weaker than a certified bound. The leading-polynomial discrepancies given in Section 4.3 are a separate and much larger source of error if one uses that approximation.

---

# 6. Which directions vanish? — PROVED

There are several different answers depending on which expansion and which indices are meant.

## 6.1 Fixed \(e>0\), a particular input index

By (5),

\[
\mathbb E h_{ab}^2\big|_{\sigma=0}=0
\quad\Longleftrightarrow\quad
\Sigma^{1/2}p_b=0.
\]

Equivalently,

\[
\boxed{\Sigma p_b=0.}
\tag{47}
\]

For deterministic \(c\), this is \(c_b=\bar c\).

This condition can hold even if \(c\) is not common.

For every nonzero PSD \(\Sigma\) satisfying (47), the next second-moment coefficient is positive and is the one in (16).

To prove positivity, take any nonzero \(c\) in the range of \(\Sigma\), and write \(c=c_0+\bar c\mathbf1\), \(c_0\perp\mathbf1\). Under (47), \(c_{0b}=0\). Equation (11) gives

\[
c^\top w_{ab}
=-\frac{\lambda}{n}c_0^\top(x_a-2Sy)-2U\bar c\,y_b.
\tag{48}
\]

If \(c_0\ne0\), the projections of the Gaussian rows onto \(c_0\) and \(p_b\) are independent since \(c_0^\top p_b=0\). Also \(x_a-2Sy\) has nonzero covariance on \(\mathbf1^\perp\), since its row coefficients cannot all vanish when \(n\ge2\).

If \(c_0=0\), the last term is nonzero in variance because \(U>0\) and \(c\ne0\).

Thus \(\mathbb E|w_{ab}|_\Sigma^2>0\). This also proves the claimed next orders of the other positive moments.

## 6.2 Fixed \(e>0\), every input index

Vanishing for all \(b\) requires

\[
P\Sigma P=0.
\]

For PSD \(\Sigma\), this is equivalent to

\[
\boxed{\Sigma=\alpha J,\qquad \alpha\ge0.}
\tag{49}
\]

Indeed \(\Sigma^{1/2}P=0\) forces the range of \(\Sigma\) to lie in the span of \(\mathbf1\).

If \(\alpha>0\), the next moments are given by (21), multiplied respectively by \(\alpha,\sqrt\alpha,\alpha^2,\alpha\) for the second, absolute, fourth and covariance.

If \(\Sigma=0\), every moment vanishes identically.

## 6.3 Joint leading term

For the full joint centered polynomial, the vanishing condition for all logits and all directions is again (49).

For a *single* logit index the fixed-\(e\) condition (47) is insufficient to annihilate this entire polynomial. Terms in (26) involving \(A^\top A\) rotate the centered input defect.

For example, its first nonconstant matrix term is

\[
\binom{T}{2}e^{T-1}(A^\top A)f_0.
\]

In fact this coefficient is \(\binom{T}{2}\) from (26). For any nonzero centered \(c_0\), one may choose \(PZP\) so that \(c_0^\top A^\top A p_b\ne0\), even if \(c_0^\top p_b=0\). Both the doubly centered matrix and the column-mean vector can be varied independently. At a point with \(f_0=0\), differentiation in \(Z_{ab}\) leaves precisely the \(A^\top A p_b/n\) contribution to this term.

Thus the common direction is the only nontrivial full annihilator of the joint centered polynomial. Its next polynomial is exactly the total-defect polynomial in (23).

---

# 7. Infinite iteration count — PROVED

The limit \(T\to\infty\) at fixed \(e>0\) needs some care because the finite-\(T\) linearization contains a nonzero \(\sigma^0\) term.

## 7.1 Fixed positive \(e\)

For every real \(Z\), positivity of \(V=\operatorname{softmax}_{\rm row}(Z)+eJ\) guarantees a positive diagonal scaling with every marginal equal to \(1-e\).

For completeness, consider the convex function

\[
\mathcal F(u,v)
=\sum_{ij}V_{ij}e^{u_i-v_j}
-(1-e)\sum_i(u_i-v_i).
\]

Modulo adding a common constant to \(u,v\), it is strictly convex. Its Hessian is the positive weighted sum of the squares of differences of the variation coordinates. It is coercive on a fixed gauge subspace, since each exponential dominates a positive linear divergence of its argument, and the function grows linearly for negative divergence. Its minimizer gives the desired scaling.

At this matrix each normalization leaves the matrix unchanged, since every denominator is \((1-e)+e=1\).

The stochastic contraction argument of Section 5.1 applies to differences of two real potential trajectories by the mean-value theorem. The intervening potential segments preserve the same within-group oscillation bounds. The entrywise lower bound along a segment follows by taking geometric interpolation of the endpoint entries. A stationary scaling has the same oscillation bound and total mass \(n(1-e)\).

Consequently, modulo a common shift of the potentials, the real trajectories converge geometrically to the stationary scaling. In particular,

\[
C^{(T)}(Z)\longrightarrow(1-e)\mathbf1.
\]

The derivative bounds from Section 5.1 permit differentiation of this limit locally. For example, apply a first-difference quotient with step \(s\); the uniform second derivative bounds give an error \(O(s)\), and the difference quotient of the convergent functions tends to zero for every fixed \(s\). Then let \(s\) tend to zero.

Thus

\[
\boxed{\lim_{T\to\infty}g_p(Z)=0.}
\]

The uniform real derivative bound is integrable under the Gaussian measure, so dominated convergence proves that all four moments in the question tend to zero.

The fixed-\(e\) finite-\(T\) term (4) is fully consistent with this. It decays like \(e^T/n\).

## 7.2 Keeping \(eT\) fixed

Suppose \(e=e_T\) with \(e_TT\to\tau<\infty\), and \(e_T\ge0\).

On every real box \(\|Z\|_\infty\le B\), the entry ratio bound \(R_0\le\exp(4B)\) is independent of \(e_T\). Therefore the contraction and derivative arguments apply uniformly as \(e_T\to0\).

The stationary marginals are \(1-e_T\), whose derivatives with respect to \(Z\) are identically zero. It follows that

\[
g_p^{(T,e_T)}(Z)\longrightarrow0
\]

locally uniformly.

One can also pass to Gaussian expectations uniformly. The constants obtained from (35), using \(R_0=\exp(4\|Z\|_\infty)\), grow at most exponentially in \(\|Z\|_\infty\). Every fixed power of these constants is Gaussian integrable.

Hence

\[
\boxed{
\mathbb E|h_{ab}|,\quad
\mathbb E h_{ab}^2,\quad
\mathbb E h_{ab}^4,\quad
\mathbb E[h_{ab}h_{cd}]
\longrightarrow0.}
\tag{50}
\]

There is no residual gradient generated by maintaining a fixed product \(eT\).

For \(e=0\) exactly, the last column normalization already gives \(C=\mathbf1\) at every finite \(T\), and the gradient is identically zero.

---

# 8. Numerical checks and ways to falsify the calculation

I performed the following checks in memory.

## 8.1 High-precision differentiation of the original map

I evaluated the original softmax and alternating divisions directly, then differentiated the resulting column sums with arbitrary-precision arithmetic. This is independent of the centered-defect differentiation in (1).

Selected results for the first input logit are below. The errors are relative to the largest absolute derivative in the corresponding output vector.

| \(n,T,e,\sigma\) | Direct first column derivative | Direct total derivative | Relative error of recurrence, columns | Relative error, total |
|---|---:|---:|---:|---:|
| \(3,2,.01,.08\) | \(1.62131\,10^{-5}\) | \(7.87618\,10^{-10}\) | \(2.1\,10^{-16}\) | \(1.3\,10^{-14}\) |
| \(4,3,.001,.1\) | \(1.62131\,10^{-5}\) at the preceding test only | \(4.77183\,10^{-14}\) | \(1.9\,10^{-15}\) | \(3.7\,10^{-15}\) |
| \(4,20,10^{-6},.05\) | \(3.64761\,10^{-56}\) | \(2.22164\,10^{-106}\) | \(4.7\,10^{-15}\) | \(7.2\,10^{-15}\) |
| \(4,20,10^{-6},.001\) | \(3.33644\,10^{-118}\) | \(-4.25473\,10^{-231}\) | \(3.3\,10^{-13}\) | \(9.0\,10^{-13}\) |

For clarity, the first column derivative in the second row of this table is \(9.68642782\,10^{-9}\). The check used NumPy's `default_rng(22)` with the test cases in the displayed order, and 400 decimal digits for the \(T=20\) cases.

The \(T=20\) values illustrate the numerical cancellation problem. Ordinary floating-point differentiation of \(s/(s+e)\) through a sequence of apparently balanced matrices can completely obscure the true signal.

## 8.2 Plain Monte Carlo at a small case

For \(n=3,T=2,e=.01,\sigma=.01\), using 100,000 ordinary Gaussian draws, I obtained

\[
\begin{aligned}
\lambda&=3.0806454824\,10^{-5},\\
S&=.32359347784,\qquad U=1.9360480622\,10^{-7}.
\end{aligned}
\]

The fixed-\(e\) coefficient computation predicts

\[
\frac{\mathbb E h_{11}^2/
[\lambda^2(1-1/n)]-1}{\sigma^2}
\longrightarrow43.19003
\]

for \(\Sigma=I\). The direct simulation gave \(43.4491\) at \(\sigma=.01\).

For the common direction the leading variance was

\[
2.99863\,10^{-17},
\]

and the simulation gave

\[
3.00943\,10^{-17}.
\]

The identity-covariance same-entry and different-row same-column second moments were respectively

\[
6.35441\,10^{-10},\qquad 6.35422\,10^{-10}.
\]

These are consistent with the fixed-\(e\) linearization at this small case.

## 8.3 Independent check of the high-degree Gaussian integration

I also sampled the singular-value representation (29) directly and compared it with (31). For the centered second moment the comparisons of \(\log_{10}\) values were

| \(\sigma\) | Polynomial quadrature | Weighted sampling |
|---:|---:|---:|
| .001 | -221.75881 | -221.76595 |
| .010 | -151.33432 | -151.33755 |
| .050 | -98.27327 | -98.26563 |

The respective sampling relative standard errors were about \(0.94\%,1.00\%,1.01\%\).

For reproducing the full-map importance calculation, one useful parametrization of a \(3\times3\) standard Gaussian matrix is

\[
W=tuv^\top+H_u R H_v^\top ,
\]

where \(u,v\) are unit three-vectors, \(H_u,H_v\) are orthonormal bases of their complements, and \(R\) is a \(2\times2\) standard Gaussian matrix. The target density relative to uniform directions, Gaussian \(R\), and Lebesgue \(dt\) on \(t>0\) is

\[
\sqrt{2/\pi}\exp(-t^2/2)
\det(t^2 I-R^\top R)\,
\mathbf1_{\{t>\|R\|_{\rm op}\}} .
\]

This follows by separating the largest singular value in the same Gaussian singular-value density used in (31). One may shift the sampling distribution of \(t\) towards the radial moment saddle and bias the directions towards high-contribution orientations, dividing by their proposal densities. The total and centered gradients should be accumulated separately, in logarithmic scale for their powers.

## 8.4 Particularly sensitive falsification tests

An implementation should fail the proposed formulas if any of the following occur beyond controlled numerical error.

1. At \(Z=0\), the derivative depends on the input row \(a\), or differs from (4)–(5).
2. The exact total defect \(m_L\) is positive, contradicting (3).
3. The common-direction variance at fixed \(e\) fails to approach \(4U^2(n-1)\sigma^2\).
4. The common-direction leading kurtosis fails to approach 9.
5. The covariance fails the row-shift identities in (33).
6. For a fixed nondegenerate test matrix \(Z\), scaling \((Z,e)\mapsto(tZ,t^2e)\) fails to produce the gradient exponents \(2T\) and \(4T-1\) of (25).
7. The polynomial quadrature in (31) fails to integrate the constant polynomial to one.
8. Ordinary Gaussian sampling and the high-degree polynomial quadrature disagree at a small \(T\) after accounting for the sampling uncertainty.

---

**Bottom line.** At the stated parameters the constant term is real but numerically negligible. Both the centered and total defects have long sequences of competing powers. The full joint polynomial captures those crossovers and gives useful results at the low end of the requested interval. The high Gaussian moments at the upper end require substantial nonlinear corrections. The exact compensated recurrence computes those corrections stably, but the practical, deterministic 3% integration certificate remains unresolved.