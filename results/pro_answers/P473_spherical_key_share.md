All three questions can be settled. In fact, the exact answer admits a multivariate hypergeometric form, a one-dimensional real integral, and, for every odd \(N\), a finite elementary formula.

| Part | Result |
|---|---|
| 1 | **PROVED.** A closed form using Lauricella \(F_A\), valid for arbitrary positive weights and all \(n,N\ge2\). |
| 2 | **PROVED.** An explicit first-order coefficient and the bound \(\displaystyle |R|\le \frac{67(\sum_s r_s)^2}{A N^2}\). The bound holds even when \(n>N\). |
| 3 | **REFUTED.** The share need not be monotone and can cross its orthogonal limit. This already happens for two unequal weights. Even equal weights can give nonmonotonicity, although for equal weights the orthogonal value is always a lower bound. |

No additional hypotheses on the weights or dimensions are needed.

# 1. Exact evaluation — PROVED

Write
\[
 B=\sum_i r_i,\qquad
 T=A+\frac{B^2-A}{N},\qquad
 Q=\mathbb E\frac{|Mh|^2}{|h|^2},\qquad
 S_N=\frac{T-Q}{A}.
\]
Also put
\[
 \alpha=\frac{N-1}{N},\qquad \delta=\frac{N-2}{N}.
\]

The event \(h=0\) has probability zero, as is seen by conditioning on all but one key.

## 1.1. Closed form

For an index set \(J\) containing \(i\), define
\[
 b_\ell=\frac{N-1}{2}+\mathbf 1_{\{\ell\in J\}}.
\]
Let \(e_i\) denote the \(i\)-th standard coordinate vector.

Define the following real value of the Lauricella function, with the boundary prescription specified explicitly:
\[
 \boxed{\displaystyle
 K_i(J)=\frac1B\lim_{\varepsilon\downarrow0}
 \operatorname{Re}
 F_A^{(n)}\left(
 1;\ b;\ 2b+e_i;\
 \frac{2r_1}{B+i\varepsilon},\ldots,
 \frac{2r_n}{B+i\varepsilon}
 \right).}
 \tag{1}
\]

Then the answer is
\[
\boxed{\displaystyle
 Q=\frac{T}{N}
 +\alpha\sum_i r_i^2
 \left[
 B K_i(\{i\})
 -\delta\sum_{j\ne i}r_jK_i(\{i,j\})
 \right].}
 \tag{2}
\]

Here the convention for Lauricella \(F_A\) is
\[
 F_A^{(n)}(a;b;c;x)
 =
 \sum_{k_1,\ldots,k_n\ge0}
 \frac{(a)_{\sum k_j}}{\prod_j k_j!}
 \prod_j\frac{(b_j)_{k_j}}{(c_j)_{k_j}}x_j^{k_j},
\]
initially for \(\sum |x_j|<1\), followed by analytic continuation.

The boundary prescription in (1) matters because the indicated arguments lie outside the defining series' convergence region. The proof below establishes existence of the prescribed value, including configurations in which a subset of the weights sums to \(B/2\).

For equal weights, scale them to \(r_i=1\). Just two function evaluations are needed:
\[
 I=K_1(\{1\}),\qquad J_*=K_1(\{1,2\}).
\]
In that case,
\[
 \boxed{\displaystyle
 S_N=\alpha\left[
 1+\frac{n-1}{N}-nI+(n-1)\delta J_*
 \right].}
 \tag{3}
\]

## 1.2. A one-dimensional real integral

This version may be preferable for numerical implementation. Define
\[
 \phi_d(t)={}_0F_1\left(;d/2;-t^2/4\right).
\]
Equivalently, this is the characteristic function of the first coordinate of a uniform point on \(S^{d-1}\).

Then
\[
 \boxed{\displaystyle
 K_i(J)=\frac{r_i}{N+2}
 \int_0^\infty t\,\phi_{N+4}(r_i t)
 \prod_{\ell\ne i}
 \phi_{N+2\mathbf 1_{\{\ell\in J\}}}(r_\ell t)\,dt.}
 \tag{4}
\]
The integral is absolutely convergent.

In particular, for equal weights,
\[
\begin{aligned}
 I&=\frac1{N+2}\int_0^\infty
 t\,\phi_{N+4}(t)\phi_N(t)^{n-1}\,dt,\\
 J_*&=\frac1{N+2}\int_0^\infty
 t\,\phi_{N+4}(t)\phi_{N+2}(t)\phi_N(t)^{n-2}\,dt.
\end{aligned}
\tag{5}
\]

Thus the integration dimension is independent of the number of keys.

## 1.3. Proof of the exact formulas

The useful intermediate representation involves uniform points in the unit **ball**.

For \(J\subseteq\{1,\ldots,n\}\), let the \(V_\ell\) be independent, uniform in the unit ball for \(\ell\in J\), and uniform on the unit sphere otherwise. Write
\[
 H_J=\sum_\ell r_\ell V_\ell .
\]
We will prove that
\[
 \boxed{\displaystyle
 K_i(J)=\mathbb E\frac{V_i\cdot H_J}{|H_J|^2},
 \qquad i\in J.}
 \tag{6}
\]

### Step A. A scalar projection identity

Let \(v\) be an independent uniform unit vector. For fixed \(y\) and nonzero \(h\), rotational symmetry gives
\[
 \mathbb E_v\frac{v\cdot y}{v\cdot h+i\varepsilon}
 =
 \frac{y\cdot h}{|h|^2}
 \mathbb E_v\frac{v\cdot h}{v\cdot h+i\varepsilon}.
\]
Consequently,
\[
 \lim_{\varepsilon\downarrow0}
 \mathbb E_v\frac{v\cdot y}{v\cdot h+i\varepsilon}
 =\frac{y\cdot h}{|h|^2}.
 \tag{7}
\]

For \(y=M^2h\), the absolute value of the angular average is bounded by \(B^2\). For \(y=V_i\) and \(h=H_J\), it is bounded by \(1/|H_J|\), an integrable random variable. Indeed, conditional on the other vectors, \(r_iV_i\) has bounded density on a ball, and \(1/|x|\) is locally integrable in dimension \(N\ge2\).

These bounds justify averaging (7) over the random vectors.

### Step B. Compute the conditional numerator

By rotation, fix \(v\). Write
\[
 X_i=v\cdot u_i,\qquad
 u_i=X_iv+\sqrt{1-X_i^2}\,\eta_i,
\]
where, conditional on the \(X_i\), the \(\eta_i\) are independent uniform unit vectors in \(v^\perp\).

Set
\[
 Z=\sum_i r_iX_i,\qquad a=\sum_i r_iX_i^2.
\]
In block coordinates relative to \(v\oplus v^\perp\), write
\[
 M=\begin{pmatrix}a&g^\top\\g&D_0\end{pmatrix},
 \qquad h=\binom{Z}{w},
\]
where
\[
\begin{aligned}
 g&=\sum_i r_iX_i\sqrt{1-X_i^2}\,\eta_i,\\
 w&=\sum_i r_i\sqrt{1-X_i^2}\,\eta_i,\\
 D_0&=\sum_i r_i(1-X_i^2)\eta_i\eta_i^\top .
\end{aligned}
\]
Then
\[
 v^\top M^2 h=(a^2+|g|^2)Z+g^\top(aI+D_0)w.
\]

Since
\[
 \mathbb E\eta_i=0,\qquad
 \mathbb E\eta_i\eta_i^\top=\frac{I}{N-1},
\]
expansion of the second term gives
\[
\begin{aligned}
 &\mathbb E[g^\top(aI+D_0)w\mid X]\\
 &\quad=\sum_i r_i^2 X_i(1-X_i^2)
 \left[
 r_i+\sum_{j\ne i}r_j
 \left(X_j^2+\frac{1-X_j^2}{N-1}\right)
 \right]\\
 &\quad=\sum_i r_i^2 X_i(1-X_i^2)
 \left[
 B-\frac{N-2}{N-1}\sum_{j\ne i}r_j(1-X_j^2)
 \right].
\end{aligned}
\tag{8}
\]
For example, in the \(D_0\) term, the two outer \(\eta\)-indices must coincide. The remaining squared inner product has mean \(1/(N-1)\) when its indices differ and equals \(1\) when they coincide.

After division by \(Z+i\varepsilon\) and passage to the limit, the first term contributes
\[
 \mathbb E[v^\top M^2v]=T/N.
\]

### Step C. Absorb the factors \(1-X_i^2\)

The density of a spherical coordinate is proportional to
\[
 (1-x^2)^{(N-3)/2},\qquad -1<x<1.
\]
A coordinate of a uniform point in the unit ball has density proportional to
\[
 (1-x^2)^{(N-1)/2}.
\]
Their normalization constants give the identity
\[
 \mathbb E[(1-X^2)f(X)]
 =\frac{N-1}{N}\mathbb E[f(Y)],
 \tag{9}
\]
where \(Y\) is the ball coordinate.

Apply (9) once or twice in (8). Apply (7) again to the resulting projected ball and sphere sums. The single replacement supplies the factor \(\alpha\), while the second supplies the additional factor
\[
 \frac{N-2}{N-1}\alpha=\delta.
\]
This proves (2) with the representation (6).

### Step D. Identify the hypergeometric function

For (6), let \(X_\ell=v\cdot V_\ell\) and set
\[
 Y_\ell=\frac{1-X_\ell}{2}.
\]
These are independent \(\operatorname{Beta}(b_\ell,b_\ell)\) variables.

By the symmetry of \(Z=\sum r_\ell X_\ell\),
\[
 \operatorname{Re}\mathbb E\frac{1}{Z+i\varepsilon}=0.
\]
Hence in computing \(K_i(J)\) we may replace the numerator \(X_i\) by \(1+X_i=2(1-Y_i)\). This changes the \(i\)-th beta law to
\[
 \operatorname{Beta}(b_i,b_i+1)
\]
with no further normalization factor.

It follows that
\[
 K_i(J)=\lim_{\varepsilon\downarrow0}\operatorname{Re}
 \frac1{B+i\varepsilon}
 \mathbb E\left[
 \frac1{1-\sum_\ell 2r_\ell Y_\ell/(B+i\varepsilon)}
 \right]
 \tag{10}
\]
under those modified beta laws. The Euler integral for \(F_A\) follows directly by expanding the reciprocal and taking beta moments. Its analytic continuation into the indicated half-plane gives (1).

For completeness, the density of the scalar denominator in (10) is Hölder continuous. Indeed, the \(i\)-th beta density, extended by zero outside its support, is Hölder continuous because \(b_i=(N+1)/2>1\). Convolution with the other probability laws preserves this property. A Hölder density \(\rho\) has a finite principal-value integral against \(1/x\) at an interior point, by subtracting \(\rho(0)\) in a symmetric neighborhood. Its imaginary boundary value is finite as well. This justifies the boundary prescription and replacement of the prefactor by \(1/B\).

### Step E. Derive the real integral

Use
\[
 \operatorname{Re}\frac1{Z+i\varepsilon}
 =\int_0^\infty e^{-\varepsilon t}\sin(tZ)\,dt.
\]
The ball coordinate has characteristic function \(\phi_{N+2}\), and
\[
 -\phi_{N+2}'(s)=\frac{s}{N+2}\phi_{N+4}(s).
\]
Independence now gives (4), initially with the damping factor.

To see absolute convergence after removing the damping, the coordinate-density integral gives
\[
 \phi_d(t)=O_d(t^{-(d-1)/2})\quad(t\to\infty),\qquad d\ge2.
\]
One elementary proof splits off intervals of length \(1/t\) at the endpoints of the density and integrates by parts sufficiently many times on the remaining interval. For endpoint exponent \(p=(d-3)/2\), both contributions are \(O(t^{-p-1})\).

In (4), the factor \(t\phi_{N+4}(r_it)\) alone is \(O(t^{-(N+1)/2})\), and the remaining characteristic functions have modulus at most one. This is integrable for every \(N\ge2\). Near zero the integrand is \(O(t)\). This completes the proof.

## 1.4. Stronger result for odd \(N\) — a finite elementary formula

When \(N\) is odd, all the parameters \(b_\ell\) are integers. The beta densities in (10) are polynomials.

The following formula evaluates (1) by a finite sum involving only arithmetic and real logarithms. Define
\[
 p_j(y)=
 \frac{y^{b_j-1}(1-y)^{b_j-1+\mathbf1_{\{j=i\}}}}
 {\mathrm B(b_j,b_j+\mathbf1_{\{j=i\}})},\qquad
 d_j=\deg p_j,
\]
and
\[
 L_m(x)=\frac{x^m}{m!}
 \left(\log|x|-\sum_{q=1}^m\frac1q\right).
\]
For \(m\ge1\), use \(L_m(0)=0\).

Then
\[
\boxed{
\begin{aligned}
 K_i(J)
 ={}&\sum_{k_1=0}^{d_1}\cdots\sum_{k_n=0}^{d_n}
 \sum_{\epsilon\in\{0,1\}^n}
 L_{n-1+\sum_j k_j}
 \left(B-2\sum_j r_j\epsilon_j\right)\\
 &\hspace{6mm}\cdot
 \prod_{j=1}^n
 \frac{(-1)^{\epsilon_j}p_j^{(k_j)}(\epsilon_j)}
 {(2r_j)^{k_j+1}} .
\end{aligned}}
\tag{11}
\]

**Proof.** Use the complex logarithm before taking the real boundary value. Its successive primitives are
\[
 \log z,\quad z(\log z-1),\quad
 \frac{z^2}{2!}(\log z-1-1/2),\ldots
\]
Repeated integration by parts against each polynomial density gives the endpoint derivative factors in (11). Each integration introduces one primitive, and each additional differentiation of the polynomial introduces another. Starting with \(1/z\) gives the index \(n-1+\sum k_j\).

Since \(n\ge2\), that index is always positive. In particular, every vanishing signed sum of weights is handled by the indicated continuous value at zero. \(\square\)

# 2. Expansion with an explicit remainder — PROVED

Normalize the weights by
\[
 a_i=\frac{r_i}{\sqrt A},\qquad
 p_i=a_i^2,\qquad \sum_i p_i=1.
\]
Introduce the dimensionless quantities
\[
 b=\sum_i a_i,\qquad q=\sum_i a_i^3,\qquad
 d=\sum_i a_i^4,\qquad e=\sum_i a_i^6.
\]

Then
\[
 \boxed{\displaystyle
 S_N=1-d+\frac{c_1}{N}+R_N,}
 \tag{12}
\]
where
\[
 \boxed{\displaystyle
 c_1=b^2-2-2bq+5d+2q^2+2d^2-6e,}
 \tag{13}
\]
and a uniform explicit bound is
\[
 \boxed{\displaystyle
 |R_N|\le\frac{67b^2}{N^2}
 =\frac{67(\sum_i r_i)^2}{A N^2}
 \le\frac{67n}{N^2}.}
 \tag{14}
\]

This bound holds for **every \(N\ge2\)**.

An equivalent pairwise formula for the coefficient is
\[
 \boxed{\displaystyle
 c_1=\sum_{i<j}2a_i a_j
 \left[1-p_i-p_j-a_i a_j+
 2a_i a_j(p_i+p_j+a_i a_j-d)\right].}
 \tag{15}
\]

For equal weights, it simplifies considerably:
\[
 \boxed{\displaystyle
 S_N=1-\frac1n+
 \frac{(n-1)(n^2-3n+4)}{n^2N}+R_N,
 \qquad |R_N|\le\frac{67n}{N^2}.}
 \tag{16}
\]

## 2.1. Derivation of the coefficient

By scale invariance, work with \(A=1\) and weights \(a_i\).

Let \(C_{ij}=u_i\cdot u_j\), and put
\[
 x=\sum_{i\ne j}a_i a_j C_{ij},\qquad
 |h|^2=1+x.
\]
Write
\[
 F=|Mh|^2
 =\sum_{i,j,k,\ell}a_i a_j a_k a_\ell
 C_{ij}C_{jk}C_{k\ell}.
 \tag{17}
\]
Since \(C_{ii}=1\), decompose \(F=f_0+f_1+f_2+f_3\) according to total degree in the off-diagonal entries. In particular, \(f_0=d\).

The exact algebraic identity
\[
\begin{aligned}
 \frac{F}{1+x}
 ={}&d+(f_1-dx)+(f_2-xf_1+dx^2)\\
 &+(f_3-xf_2+x^2f_1-dx^3)\\
 &-xf_3+x^2f_2-x^3f_1+x^4\frac{F}{1+x}
\end{aligned}
\tag{18}
\]
will also control the remainder. It requires no assumption that \(|x|<1\).

Every linear term has zero expectation. Distinct unordered Gram edges have zero covariance, and
\[
 \mathbb E C_{ij}^2=\frac1N.
\]

To extract the quadratic contribution, retain just one off-diagonal edge \(C_{ij}=c\). Set
\[
 t=a_i a_j,\qquad s=p_i+p_j.
\]
The terms in \(F\) containing this edge alone are
\[
 d+2t(s+t)c+(2t^2+2ts)c^2+2t^2c^3,
\]
while \(x=2tc\).

Therefore the contribution of this pair to the coefficient of \(1/N\) in \(\mathbb E[F/(1+x)]\) is
\[
 2t^2+2ts-4t^2(s+t)+4dt^2.
\]
The corresponding contribution from \(\mathbb E\operatorname{tr}M^2\) is \(2t\). Subtraction gives (15).

Summing (15), using
\[
\begin{aligned}
 \sum_{i<j}2a_i a_j&=b^2-1,\\
 \sum_{i<j}2a_i a_j(p_i+p_j)&=2(bq-d),\\
 \sum_{i<j}p_i p_j&=(1-d)/2,\\
 \sum_{i<j}p_i p_j(p_i+p_j)&=d-e,\\
 \sum_{i<j}a_i^3a_j^3&=(q^2-e)/2,
\end{aligned}
\]
gives (13).

## 2.2. Proof of the explicit remainder bound

The potential singularity at \(1+x=0\) is handled by the deterministic inequality
\[
 0\le Y:=\frac{F}{1+x}\le \|M\|_{\rm op}^2\le b^2.
 \tag{19}
\]

We need a few moment estimates.

### Gram monomials

Every monomial in the Gram entries has nonnegative expectation. To see this, expand its inner products into coordinates. Each summand has expectation zero if any coordinate occurs an odd number of times within one key, and otherwise has nonnegative expectation.

A nonzero expectation also requires every key index to have even incidence among the off-diagonal edges, by the symmetry \(u_i\mapsto-u_i\).

For a product of three off-diagonal entries, the only possible nonzero case is a triangle, and
\[
 \mathbb E[C_{ij}C_{jk}C_{ki}]=\frac1{N^2}.
 \tag{20}
\]
This follows by integrating over one key and then using the second moment.

For a product of four off-diagonal entries, Hölder's inequality gives
\[
 \left|\mathbb E\prod_{j=1}^4 C_{e_j}\right|
 \le \mathbb E C_{12}^4
 =\frac3{N(N+2)}
 \le\frac3{N^2}.
 \tag{21}
\]
The fourth moment follows from the spherical-coordinate beta density.

### Counting the contributing coefficients

All coefficients of \(x\) and the \(f_j\) in the Gram variables are nonnegative.

In the expansion of \(x^\ell F\), the path \(C_{ij}C_{jk}C_{k\ell'}\) has two endpoint indices \(i,\ell'\) and two internal indices \(j,k\). The internal indices have even incidence automatically, including when some adjacent indices coincide.

The two path endpoints, together with the \(2\ell\) endpoints of the factors of \(x\), must therefore have even multiplicities. They can be paired into equal indices. Each such pairing contributes at most
\[
 \left(\sum_i a_i^2\right)^{\ell+1}
 \left(\sum_j a_j\right)^2=b^2
\]
to the coefficient sum. Counting pairings can overcount, which is harmless for an upper bound.

No factor belonging to \(x\) can have its own two endpoints paired, because its indices are distinct. For \(\ell=0,1,2\), the numbers of allowed pairings are consequently
\[
 1,\qquad 3-1=2,\qquad 15-2\cdot3+1=10.
\]
Together with (20)–(21), these yield
\[
\begin{aligned}
 \mathbb E f_3&\le b^2/N^2,\\
 \mathbb E[x(f_2+f_3)]&\le 6b^2/N^2,\\
 \mathbb E[x^2(f_1+f_2)]&\le30b^2/N^2.
\end{aligned}
\tag{22}
\]

Here the restrictions to \(f_j\) merely select subsets of the path expansion. For the last two lines, all selected products have degree three or four.

### Third and fourth moments of \(x\)

The triangle calculation gives
\[
 0\le\mathbb E x^3
 =\frac{48}{N^2}\sum_{i<j<k}p_i p_j p_k
 \le\frac8{N^2}.
 \tag{23}
\]

For the fourth moment, replace each \(u_i\) by an independent Gaussian \(g_i\sim\mathcal N(0,I/N)\), and denote the resulting variable by \(x_G\).

Writing \(g_i=R_i u_i\), the radii are independent of the directions, and
\[
 \mathbb E R_i^{2k}\ge(\mathbb E R_i^2)^k=1.
\]
Every surviving Gram monomial has even incidence at every index and nonnegative expectation. Thus \(\mathbb E x^4\le\mathbb E x_G^4\).

Let \(D=aa^\top-\operatorname{diag}(p)\), so that \(\operatorname{tr}D=0\). Diagonalizing \(D\) expresses \(x_G\) as a sum of independent centered squared Gaussian variables. Using their second and fourth centered moments gives
\[
 \mathbb E x_G^4
 =\frac{12(\operatorname{tr}D^2)^2}{N^2}
 +\frac{48\operatorname{tr}D^4}{N^3}.
\]
Indeed, the centered square of a standard Gaussian has variance \(2\) and fourth cumulant \(48\), as follows by expanding its fourth moment.

Since
\[
 \operatorname{tr}D^2=1-d\le1,\qquad
 \operatorname{tr}D^4\le(\operatorname{tr}D^2)^2,
\]
we obtain
\[
 \boxed{\displaystyle
 \mathbb E x^4\le\frac{12+48/N}{N^2}
 \le\frac{36}{N^2}.}
 \tag{24}
\]

### Assemble the bound

From (18), the remainder in the share is exactly
\[
\begin{aligned}
 R_N={}&-\mathbb E f_3+\mathbb E[x(f_2+f_3)]
 -\mathbb E[x^2(f_1+f_2)]\\
 &+d\,\mathbb E x^3+\mathbb E[x^3f_1]
 -\mathbb E[x^4Y].
\end{aligned}
\tag{25}
\]
Every displayed expectation is nonnegative.

The linear polynomial \(f_1\) has the coefficient of edge \(ij\) equal to \(2t(s+t)\), whereas \(x\) has coefficient \(2t\). Since \(s+t\le b^2\), coefficientwise comparison and nonnegativity of Gram moments give
\[
 \mathbb E[x^3f_1]\le b^2\mathbb E x^4.
\]

Now (19), (22), (23), and (24) imply
\[
 -\frac{(1+30+36)b^2}{N^2}
 \le R_N
 \le\frac{(6+8+36)b^2}{N^2}.
\]
We used \(d\le1\le b^2\) in the upper bound. This proves (14). \(\square\)

## 2.3. A sharper expansion for equal weights

For fixed \(n\), the next coefficient can also be evaluated:
\[
\boxed{\begin{aligned}
 S_N={}&1-\frac1n
 +\frac{(n-1)(n^2-3n+4)}{n^2N}\\
 &-\frac{(n-1)(n-2)}{nN^2}
 \left(1-\frac4n+\frac{16}{n^2}\right)
 +O_n(N^{-3}).
\end{aligned}}
\tag{26}
\]

In particular, the linear dependence on \(n\) in a uniform first-order remainder bound has the correct order as \(n\to\infty\).

**Proof.** Put \(Z=C-I\), \(v=\mathbf1/\sqrt n\), and
\[
 x=v^\top Zv,\qquad y=v^\top Z^2v,\qquad z=v^\top Z^3v.
\]
With normalized equal weights,
\[
 F=\frac1n(1+3x+3y+z).
\]
The degree-three and degree-four parts of \(F/(1+x)\), multiplied by \(n\), are respectively
\[
 z-3xy+2x^3,\qquad -xz+3x^2y-2x^4.
\]

The triangle calculation yields
\[
\begin{aligned}
 N^2\mathbb E z&=(n-1)(n-2),\\
 N^2\mathbb E xy&=\frac{2(n-1)(n-2)}n,\\
 N^2\mathbb E x^3&=\frac{8(n-1)(n-2)}{n^2}.
\end{aligned}
\]

For degree four, the leading scaled moments agree with those obtained by replacing the unordered entries of \(Z\) with independent standard Gaussians. Indeed, doubled edges have moment \(1/N^2\), a quadrupled edge has moment \(3/N^2+O(N^{-3})\), and a four-cycle has moment \(1/N^3\). These exhaust the even-incidence possibilities.

For that Gaussian matrix, let \(V=2(n-1)/n\). Wick pairing gives
\[
\begin{aligned}
 \mathbb E x^2&=V,& \mathbb E y&=n-1,\\
 \mathbb E x^4&=3V^2,&
 \mathbb E x^2y&=V(n-1)+2V^2,\\
 \mathbb E xz&=V(2n-1).
\end{aligned}
\]
For the last two identities, the contractions use
\[
 \mathbb E[xZ]=\frac2n(\mathbf1\mathbf1^\top-I),
 \qquad \mathbb E[Z^2]=(n-1)I.
\]
Consequently the quartic contribution is \(V(n-2)\). Combining it with the cubic contribution and multiplying by \(-1/n\) proves the coefficient in (26).

To justify the error order, expand the reciprocal through degree five with its exact geometric remainder. The remainder is bounded by \(n\mathbb E x^6=O_n(N^{-3})\) by (19) and Hölder. Products of at least six Gram entries are likewise \(O_n(N^{-3})\) for fixed degree. A surviving product of five off-diagonal entries must be a five-cycle or a triangle with a doubled edge. Integrating over the keys gives respectively \(O(N^{-4})\) and \(O(N^{-3})\), including the case where the doubled edge belongs to the triangle. This proves the claimed error order. \(\square\)

# 3. Monotonicity — REFUTED

There is a particularly simple exact solution for arbitrary weights when \(n=2\), and it gives a counterexample to both monotonicity and a universal one-sided bound.

## 3.1. Complete two-key formula

Put
\[
 \lambda=\frac{2r_1r_2}{r_1^2+r_2^2}\in(0,1],
 \qquad c=u_1\cdot u_2,\qquad Z=c^2.
\]
Then
\[
 Z\sim\operatorname{Beta}\left(\frac12,\frac{N-1}{2}\right).
\]

For two keys,
\[
 \boxed{\displaystyle
 S_N=\frac{\lambda^2}{2}
 \mathbb E\frac{(1-Z)(1+\lambda Z)}{1-\lambda^2Z}.}
 \tag{27}
\]

To prove this, set \(P=I-hh^\top/|h|^2\). Since
\[
 r_1Pu_1+r_2Pu_2=0,
\]
one has
\[
 PM=r_1Pu_1(u_1-u_2)^\top.
\]
Also,
\[
 |Pu_1|^2=\frac{r_2^2(1-c^2)}{|h|^2}.
\]
Taking the squared Frobenius norm and dividing by \(A\) gives the pointwise share
\[
 \frac{\lambda^2}{2}\frac{(1-c^2)(1-c)}{1+\lambda c}.
\]
Averaging over the two signs of \(c\) yields (27).

The orthogonal value is \(S_\infty=\lambda^2/2\). Define
\[
 \beta=\lambda^2+\lambda-1,\qquad
 \kappa=\lambda(1-\lambda)(1+\lambda)^2.
\]
Polynomial division gives, for \(0<\lambda<1\),
\[
 \boxed{\displaystyle
 \frac{2S_N}{\lambda^2}
 =1+\frac{\beta}{N}
 -\kappa\,\mathbb E\frac{Z^2}{1-\lambda^2Z}.}
 \tag{28}
\]
Equivalently, in ordinary Gauss hypergeometric functions,
\[
 \boxed{\displaystyle
 S_N=\frac{\lambda^2}{2}
 \left[
 1+\frac{\beta}{N}
 -\frac{3\kappa}{N(N+2)}
 {}_2F_1\left(1,\frac52;\frac N2+2;\lambda^2\right)
 \right].}
 \tag{29}
\]

At \(\lambda=1\), cancellation in (27) gives the stated equal-weight answer
\[
 S_N=\frac12\left(1+\frac1N\right).
\]

## 3.2. Explicit counterexample crossing the orthogonal value

Choose
\[
 \boxed{\displaystyle
 n=2,\qquad r_1=\sqrt7+1,\quad r_2=\sqrt7-1.}
\]
These give
\[
 A=16,\qquad \lambda=\frac34,\qquad
 S_\infty=\frac9{32},
 \qquad \beta=\frac5{16},\qquad\kappa=\frac{147}{256}.
\]

For \(N=2\), the arcsine beta law gives
\[
 \boxed{\displaystyle S_2=\frac{47-14\sqrt7}{48}<\frac9{32}.}
 \tag{30}
\]
For example, this can be obtained from
\[
 \mathbb E(1-\lambda^2Z)^{-1}=(1-\lambda^2)^{-1/2}
\]
and polynomial division in (27).

On the other hand,
\[
 \mathbb E\frac{Z^2}{1-\lambda^2Z}
 \le\frac{3}{(1-\lambda^2)N(N+2)}.
\]
Thus at \(N=12\), equation (28) gives
\[
 \frac{S_{12}}{S_\infty}-1
 \ge\frac5{192}-\frac{63}{16\cdot12\cdot14}
 =\frac1{384}>0.
\]

We have established
\[
 \boxed{\displaystyle
 S_2<S_\infty<S_{12},\qquad \lim_{N\to\infty}S_N=S_\infty.}
\]

A monotone sequence converging to \(S_\infty\) cannot satisfy these inequalities. They also rule out either side of the orthogonal value as a universal bound.

## 3.3. A stronger classification for two keys

There is considerable structure despite this counterexample.

For \(0<\lambda<1\), the share is a **strictly concave function of \(1/N\)** when extended to real \(N\ge2\) by (27).

In particular:

- For \(\lambda\le(\sqrt5-1)/2\), it is strictly increasing in \(N\), always below the orthogonal value.
- For \((\sqrt5-1)/2<\lambda<1\), it is eventually strictly decreasing in \(N\), approaching the orthogonal value from above. It can first increase, and has at most one change of direction.
- For \(\lambda=1\), it is strictly decreasing in \(N\), always above the orthogonal value.

**Proof.** Put \(t=1/N\). The beta moments are
\[
 m_k(t)=\mathbb E Z^k
 =\frac{(2k-1)!!\,t^k}{\prod_{j=1}^{k-1}(1+2jt)}.
\]
For \(k\ge2\) these are strictly convex functions of \(t>0\). Indeed, writing \(b_j=(1+2jt)^{-1}\), logarithmic differentiation gives
\[
 \frac{t^2m_k''(t)}{m_k(t)}
 =\left(\sum_{j=1}^{k-1}b_j\right)^2
 +\sum_{j=1}^{k-1}b_j^2>0.
\]
Equation (28) becomes
\[
 \frac{2S_N}{\lambda^2}
 =1+\beta t-\kappa\sum_{k=2}^\infty
 \lambda^{2k-4}m_k(t).
\]
It is a linear function minus a positive combination of strictly convex functions. Its right derivative at \(t=0\) equals \(\beta\), because the sum is \(O(t^2)\) by (28).

The assertions follow from strict concavity and the sign of \(\beta\). \(\square\)

# 4. Equal weights — a one-sided theorem, but still no monotonicity

For equal weights, a stronger positive statement is possible:
\[
 \boxed{\displaystyle
 S_N\ge1-\frac1n
 \qquad\text{for every }n,N\ge2.}
 \tag{31}
\]

Nevertheless, even in this setting the share need not be decreasing in dimension. The case \(n=3\) supplies a counterexample.

We prove both statements below.

## 4.1. A geometric identity for equal weights

Scale the weights to one. For the first two keys put
\[
 c=u_1\cdot u_2,\qquad
 L^2=|u_1+u_2|^2=2(1+c),\qquad
 R=\left|\sum_{i=3}^n u_i\right|.
\]
Let \(X\) have the first-coordinate law on the sphere in dimension \(N+2\), independently of these quantities. Define
\[
 k=1-R^2\mathbb E_X\frac1{L^2+R^2+2LRX}.
 \tag{32}
\]
The following bound will be useful:
\[
 \boxed{\displaystyle
 k\ge\left(1-\frac{R^2}{L^2}\right)_+\ge0.}
 \tag{33}
\]

To see this, average the reciprocal over the signs of \(X\). The resulting function is increasing in \(X^2\). As the sphere dimension increases, its squared first coordinate decreases stochastically, by the beta law or a coupling using independent squared Gaussians. In dimension four the elementary semicircle-density integral is
\[
 \mathbb E_{4}\frac1{L^2+R^2+2LRX}
 =\frac1{\max(L^2,R^2)}.
\]
For instance, this follows by substituting \(X=\cos\theta\) into the density \(2\sqrt{1-X^2}/\pi\). Comparing dimension \(N+2\) with dimension four proves (33). Equality holds throughout the comparison when \(N=2\).

The geometric identity is
\[
 \boxed{\displaystyle
 S_N=\frac{(n-1)(N-1)}{N^2}
 +\frac{n-1}{2}
 \mathbb E[(1-c)(1+\delta c)k].}
 \tag{34}
\]

**Proof.** Let \(\widehat h=h/|h|\) and \(P=I-\widehat h\widehat h^\top\). The relation \(\sum_i Pu_i=0\) and exchangeability give
\[
 S_N=(n-1)\mathbb E[(c-1)Pu_1\cdot Pu_2].
\]
The vectors \(u_1+u_2\) and \(u_1-u_2\) are perpendicular. Conditional on the first vector, the direction of the second is uniform in its orthogonal complement.

Put
\[
 \tau=1-\left(\widehat h\cdot
 \frac{u_1+u_2}{|u_1+u_2|}\right)^2.
\]
Averaging over the direction of \(u_1-u_2\) therefore gives
\[
 S_N=\frac{n-1}{2}\mathbb E
 \left[
 (1-c)^2-(1-c)
 \left(1+c+\frac{1-c}{N-1}\right)\tau
 \right].
\]
Conditional on \(c,R\), the angle between \(u_1+u_2\) and the remaining sum has the spherical-coordinate law. Applying (9) shows that
\[
 \mathbb E[\tau\mid c,R]=\alpha(1-k).
\]
Substitution and \(\mathbb E c^2=1/N\) yield (34). \(\square\)

## 4.2. The low-dimensional cases

For \(N=2\), the first term in (34) alone proves (31) for \(n\ge4\).

For \(N=3\), it proves (31) for \(n\ge5\). When \(n=4,N=3\), the variable \(R^2\) is uniform on \([0,4]\), independently of \(c\), so (33) yields
\[
 \mathbb E[k\mid c]\ge\frac{1+c}{4}.
\]
Consequently,
\[
 S_3\ge\frac23+
 \frac38\,\mathbb E[(1-c^2)(1+c/3)]
 =\frac{11}{12}>\frac34
 \qquad(n=4).
\]

The two-key cases are already known. It remains to handle \(n=3\).

For \(n=3,N=2\), we have \(R=1\) and equality in (33). Using the arcsine density of \(c\) gives
\[
\begin{aligned}
 S_2
 &=\frac12+\frac1\pi
 \int_0^{2\pi/3}
 (1-\cos\theta)
 \left(1-\frac1{2(1+\cos\theta)}\right)d\theta\\
 &=\boxed{\displaystyle\frac32-\frac{3\sqrt3}{2\pi}}
 >\frac23.
\end{aligned}
\tag{35}
\]

For \(n=3,N=3\), \(c\) is uniform on \([-1,1]\). Applying (33) and substituting \(y=1+c\) in (34) gives
\[
\begin{aligned}
 S_3
 &\ge\frac49+\frac16\int_{1/2}^{2}
 (4-y^2)\left(1-\frac1{2y}\right)dy\\
 &=\boxed{\displaystyle
 \frac49+\frac{69/16-4\log 2}{6}}
 >\frac7{10}.
\end{aligned}
\tag{36}
\]
In particular, (35) and (36) imply
\[
 \frac23<S_2<S_3,\qquad
 \lim_{N\to\infty} S_N=\frac23
 \qquad(n=3).
\]
For strict numerical separation, the elementary bounds \(3.14<\pi<22/7\), \(\sqrt3>1.73\), and \(\log2<0.7\) suffice.

**This refutes monotonicity even for equal weights.**

## 4.3. Proof of the equal-weight lower bound for \(N\ge4\)

Return to \(I,J_*\) from (3). We will use the comparison
\[
 J_*\ge I\qquad(N\ge4).
 \tag{37}
\]

To prove it, let \(U\) be uniform in the unit ball and define
\[
 K(z)=\mathbb E_U\frac{U\cdot(U+z)}{|U+z|^2}.
\]
For \(N>2\), integration by parts on the ball gives
\[
 K(z)=\frac{N-2}{2\,\operatorname{vol}(B_N)}
 \int_{|y|<1}\frac{1-|y|^2}{|y+z|^2}\,dy.
 \tag{38}
\]
Indeed,
\[
 \nabla_y\cdot\frac{y+z}{|y+z|^2}
 =\frac{N-2}{|y+z|^2},
\]
the outer boundary term vanishes because of \(1-|y|^2\), and the boundary term around a possible interior singularity tends to zero as its radius tends to zero.

For \(N\ge4\), the kernel \(|z|^{-2}\) is superharmonic. A direct regularization verifies the needed mean inequality:
\[
 \Delta\frac1{|z|^2+\varepsilon}
 =\frac{(8-2N)|z|^2-2N\varepsilon}
 {(|z|^2+\varepsilon)^3}\le0.
\]
The divergence theorem implies that spherical means of a smooth superharmonic function are nonincreasing in radius. Its uniform-ball average is therefore at least its uniform-sphere average. Apply this to the regularized integral (38) and use monotone convergence.

Conditional on the other \(n-2\) vectors in (6), replacing the second key by a ball point is exactly this comparison for \(K\). This proves (37).

Next put
\[
 \mu=\mathbb E[(1-c)k]\ge0.
\]
There is an exact relation
\[
 \boxed{\displaystyle
 I=\frac1n-\frac{n-1}{n(N-1)}\mu.}
 \tag{39}
\]

For its proof, write \(x_i=u_i\cdot\widehat h\). Applying the scalar projection argument of Section 1 to \(Mh\) in place of \(M^2h\) gives
\[
 \mathbb E\sum_i x_i^2=\frac nN+\alpha nI.
\]
In detail, the conditional scalar numerator is
\[
 \left(\sum_i X_i^2\right)Z+
 \sum_i X_i(1-X_i^2),
\]
so the result follows from (9).

On the other hand, since \(\sum_i x_i=|h|\),
\[
 \sum_i x_i^2=\frac{|h|^2}{n}
 +\frac1n\sum_{i<j}(x_i-x_j)^2.
\]
The same perpendicular-direction averaging used in (34) shows that
\[
 \mathbb E(x_1-x_2)^2
 =\frac2N\mathbb E[(1-c)(1-k)].
\]
As \(\mathbb E|h|^2=n\), we obtain
\[
 \mathbb E\sum_i x_i^2
 =1+\frac{n-1}{N}(1-\mu).
\]
Equating the two expressions proves (39).

Finally, (3), (37), and (39) give
\[
\boxed{\displaystyle
 S_N\ge\frac{n-1}{n}\left[
 1+\frac{n-3}{N}-\frac{n-2}{N^2}
 +\frac{N+2n-2}{N^2}\mu
 \right].}
 \tag{40}
\]

For \(n\ge4,\ N\ge4\), the bracket is at least one.

For \(n=3,\ N\ge4\), we have \(R=1\) in (32). On \(c\ge0\), inequality (33) gives \(k\ge1/2\). Hence
\[
 \mu\ge\frac12\mathbb E[(1-c)\mathbf1_{\{c\ge0\}}]
 =\frac14(1-\mathbb E|c|)
 \ge\frac14(1-N^{-1/2})
 \ge\frac1{N+4}.
\]
This is precisely what is needed to make the bracket in (40) at least one when \(n=3\).

The two-key case follows from its exact formula. Together with the low-dimensional calculations, this finishes the proof of (31). \(\square\)

# 5. Exact checks for an implementation

The following values and coefficient identities provide independent tests of the formulas.

| Weights | Dimension | Exact share or coefficient |
|---|---:|---|
| \(1,1\) | \(2\) | \(3/4\) |
| \(1,1\) | \(3\) | \(2/3\) |
| \(1,1\) | arbitrary \(N\) | \((1+1/N)/2\) |
| \(\sqrt7+1,\sqrt7-1\) | \(2\) | \((47-14\sqrt7)/48\) |
| \(\sqrt7+1,\sqrt7-1\) | \(3\) | \(\displaystyle 11/12-(49/144)\log7\) |
| \(\sqrt7+1,\sqrt7-1\) | \(12\) | Strictly greater than \(\displaystyle (9/32)(385/384)\) |
| \(1,1,1\) | \(2\) | \(\displaystyle 3/2-3\sqrt3/(2\pi)\) |
| \(1,3\) | Expansion | \(S_\infty=9/50,\quad c_1=-9/1250\) |
| \(1,1,1\) | Expansion | \(\displaystyle S_\infty=2/3,\quad c_1=8/9,\quad c_2=-26/27\) |
| \(1,1,1,1\) | Expansion | \(\displaystyle S_\infty=3/4,\quad c_1=3/2,\quad c_2=-3/2\) |

Two further invariance checks apply to all implementations:

- Multiplying all weights by \(s>0\) leaves \(S_N\) unchanged and multiplies \(Q\) by \(s^2\).
- As all but one weight tend to zero, \(S_N\to0\) and \(Q\) tends to the square of the surviving weight. Dominated convergence follows from (19).

The main distinction is that **equal weights always give a share at least as large as the orthogonal value, despite possible nonmonotonicity. Unequal weights permit deviations on both sides, even for a single fixed pair of weights as the dimension changes.**
## Referee (2026-12-12, separate Opus referee, numerical checks by enumeration and MC)

Formulas (2), (3), (4), (6), (11), the 1/N coefficient (13)/(15), the n = 2 case (27)-(29), the counterexample and
the table confirmed (MC |z| < 2). Identity (18)/(25) fails: it misses x^2 f3 - x^3 f2 - x^3 f3; corrected remainder
|R_N| <= 138 b^2 / N^2 (the lower side, -67 b^2 / N^2, holds). The engine uses the exact formula (2)/(4) as a
certified enclosure (`tensor_engine/key_share.py`), not the expansion.
