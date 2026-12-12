# Solution

There are two qualifications to the proposed expansion. First, the square root requires a positivity hypothesis on the test matrix. Second, even with a positive semidefinite test matrix, that expectation can have a nonzero \(|\sigma|\) term.

Subject to those qualifications, one can obtain explicit coefficients and global remainder bounds. There is also a particularly simple answer for the first few coefficients when \(\epsilon=0\). They become independent of the iteration count after just two complete iterations.

| Question | Verdict |
|---|---|
| 1. Constant and quadratic coefficients for the polynomial moments | **PROVED** |
| 1. Even Taylor expansion for the square-root moment under the stated hypotheses | **REFUTED**, including a counterexample with \(S\succeq0\) |
| 1. Square-root expansion with the appropriate nondegeneracy hypothesis | **PROVED** |
| 2. Explicit bounded remainders | **PROVED**, including separate bounds for the degenerate square root |
| 3. Exact integral reduction at infinite iteration | **PROVED**. The natural dimension is \((n-1)^2\) per matrix. A further reduction to quadratures of dimension at most \(2(n-1)\), with series and explicit error control, is given below. |

All the finite-iteration coefficient formulas below involve only finite sums, products and matrix operations. In particular, computing them requires neither Gaussian integration nor simulation, except for a special degenerate square-root case for which I give a convergent special-function formula.

---

## 1. Conventions and notation

I interpret the specified algorithm literally. There is an initial exact column softmax, followed by \(2T-1\) normalizations, starting with a row normalization.

Thus the last normalization is a row normalization. If a final column normalization was intended, the same formulas apply by appending that operation. This distinction matters at small \(T\).

I also give the minor modification for an initial column normalization with \(\epsilon\) in its denominator.

Write \(N=n^2\), identify matrices with vectors in \(\mathbb R^N\), and use Greek indices \(\alpha,\beta,\ldots\) for individual matrix entries. Products denoted by \(\odot\) are entrywise.

Define the orthogonal projections
\[
 (Rx)_{ij}=\frac1n\sum_l x_{il},
 \qquad
 (Cx)_{ij}=\frac1n\sum_k x_{kj}.
\]
Thus \(R\) averages within rows, \(C\) averages within columns, and
\[
 R^2=R,\quad C^2=C,\quad RC=CR,\qquad
 D=(I-R)(I-C).
\]

The entries of \(D\) are
\[
 D_{ij,kl}=(\delta_{ik}-1/n)(\delta_{jl}-1/n).
\]

I use \(S\) exclusively for the fixed symmetric test matrix and \(B(Z)\) for the nonlinear map.

For the correlated Gaussian pair, assume \(-1\le c\le1\) and put
\[
 Y=cX+\sqrt{1-c^2}\,X'.
\]
Then
\[
 \mathbb E X_iX_j=\mathbb E Y_iY_j=\delta_{ij},
 \qquad
 \mathbb E X_iY_j=c\delta_{ij}.
\]

For the real square-root expectation at coordinate \(\beta\), a necessary and sufficient hypothesis for well-definedness at any \(\sigma>0\) is
\[
 \boxed{q(z):=(J(z)^TSJ(z))_{\beta\beta}\ge0
 \quad\text{for every }z\in\mathbb R^N.}
 \tag{1}
\]
Indeed, a strictly negative value would occur on an open set of positive Gaussian probability.

The convenient sufficient hypothesis is \(S\succeq0\).

---

# 2. Question 1 — PROVED for all the polynomial moments

I first give a universal coefficient formula, then explicit formulas for its ingredients in terms of \(n,T,\epsilon\).

## 2.1. Five deterministic objects suffice

Use the homogeneous Taylor expansion
\[
 B(z)=b\mathbf1+B_1(z)+B_2(z)+B_3(z)+\cdots,
\]
where \(B_r\) is homogeneous of degree \(r\), including the usual factorial in its definition.

Define
\[
\begin{aligned}
 G&=DB(0),\\
 m&=\sum_{i=1}^N B_2(e_i),\\
 A_i&=DB_2(e_i),\\
 K&=\sum_{i=1}^N DB_3(e_i),\\
 V&=GG^T.
\end{aligned}
\tag{2}
\]
Here \(e_i\) is the \(i\)-th coordinate vector. The derivative of a vector polynomial is its Jacobian.

Equivalently,
\[
 (A_i)_{\alpha j}=\partial_i\partial_jB_\alpha(0),
 \qquad
 K_{\alpha j}=\frac12\sum_i
 \partial_i^2\partial_j B_\alpha(0).
\]

Permutation symmetry makes all the entries of \(m\) equal. Below, \(m_\alpha\) can therefore be replaced by a single scalar \(m_*\).

The following formulas describe the constant and quadratic coefficients. All the displayed \(O(\sigma^4)\) terms have explicit bounds in Section 5.

### (a) Entry moments

**PROVED.**
\[
 \boxed{\mathbb E B_\alpha=b+\sigma^2m_\alpha+O(\sigma^4).}
 \tag{3}
\]

\[
 \boxed{
 \mathbb E B_\alpha^2
 =b^2+\sigma^2(2bm_\alpha+V_{\alpha\alpha})
 +O(\sigma^4).
 }
 \tag{4}
\]

\[
 \boxed{
 \mathbb E B_\alpha^4
 =b^4+\sigma^2(4b^3m_\alpha+6b^2V_{\alpha\alpha})
 +O(\sigma^4).
 }
 \tag{5}
\]

\[
 \boxed{
 \mathbb E B_\alpha B_\gamma
 =b^2+\sigma^2\bigl(bm_\alpha+bm_\gamma+V_{\alpha\gamma}\bigr)
 +O(\sigma^4).
 }
 \tag{6}
\]

### (b) Correlated logits

**PROVED.** In fact, the more general cross-entry formula is
\[
 \boxed{
 \mathbb E B_\alpha(\sigma X)B_\gamma(\sigma Y)
 =b^2+\sigma^2
 \bigl(bm_\alpha+bm_\gamma+cV_{\alpha\gamma}\bigr)
 +O(\sigma^4).
 }
 \tag{7}
\]

Set \(\gamma=\alpha\) for the requested expectation.

### (c) Jacobian moments

Define the deterministic matrices
\[
\begin{aligned}
 H_0&=G^TSG,\\
 H_i&=A_i^TSG+G^TSA_i,\\
 H_*&=K^TSG+G^TSK+\sum_i A_i^TSA_i.
\end{aligned}
\tag{8}
\]

Then **PROVED**
\[
 \boxed{
 \mathbb E[J^TSJ]=H_0+\sigma^2H_*+O(\sigma^4).
 }
 \tag{9}
\]

For a coordinate \(\beta\), put
\[
 q_0=(H_0)_{\beta\beta},\quad
 h=(H_*)_{\beta\beta},\quad
 v=\sum_i (H_i)_{\beta\beta}^2.
 \tag{10}
\]

Then **PROVED**
\[
 \boxed{
 \mathbb E\bigl[(J^TSJ)_{\beta\beta}^2\bigr]
 =q_0^2+\sigma^2(2q_0h+v)+O(\sigma^4).
 }
 \tag{11}
\]

Under (1) and \(q_0>0\), **PROVED**
\[
 \boxed{
 \mathbb E\sqrt{(J^TSJ)_{\beta\beta}}
 =
 \sqrt{q_0}
 +\sigma^2\left(
 \frac{h}{2\sqrt{q_0}}
 -\frac{v}{8q_0^{3/2}}
 \right)+O(\sigma^4).
 }
 \tag{12}
\]

Finally, **PROVED**
\[
 \boxed{
 \begin{aligned}
 \mathbb E[J(\sigma X)J(\sigma Y)^T]
 ={}&GG^T\\
 &+\sigma^2\left(
 KG^T+GK^T+c\sum_i A_iA_i^T
 \right)+O(\sigma^4).
 \end{aligned}
 }
 \tag{13}
\]

### Proof

The two expansions needed are
\[
\begin{aligned}
 B(\sigma X)
 &=b\mathbf1+\sigma GX+\sigma^2B_2(X)+O_X(\sigma^3),\\
 J(\sigma X)
 &=G+\sigma\sum_i X_iA_i+\sigma^2DB_3(X)+O_X(\sigma^3).
\end{aligned}
\]

Taking expectations of the quadratic terms gives
\[
 \mathbb EB_2(X)=m,\qquad
 \mathbb EDB_3(X)=K.
\]

Multiplying the expansions and using the three Gaussian covariance identities above gives (3)–(11) and (13).

For (12), the linear term of \(q(\sigma X)-q_0\) is
\[
 \sigma\sum_i X_i(H_i)_{\beta\beta}.
\]
Its second moment is \(\sigma^2v\). Applying the quadratic Taylor polynomial of the square root gives the asserted coefficient.

The simultaneous sign symmetry of the Gaussian inputs annihilates odd polynomial terms. Section 5 justifies the remainders and the expectation operations, including the square root. \(\square\)

---

## 2.2. Closed formulas for \(b,G,m,A_i,K\) at arbitrary \(n,T,\epsilon\)

In this subsection, all indices refer to normalization layers.

There are \(L=2T\) layers numbered \(0,\ldots,L-1\), with
\[
 E_\ell=
 \begin{cases}
 C,&\ell\text{ even},\\
 R,&\ell\text{ odd},
 \end{cases}
 \qquad
 \epsilon_\ell=
 \begin{cases}
 0,&\ell=0,\\
 \epsilon,&\ell\ge1.
 \end{cases}
\]

Start before any normalization with \(A_{-1}=\exp(z)\), whose value at zero is \(b_{-1}=1\).

Define
\[
 \theta_\ell
 =\frac{nb_{\ell-1}}{nb_{\ell-1}+\epsilon_\ell},
 \qquad b_\ell=\frac{\theta_\ell}{n}.
\]

For an exact initial softmax these have the closed forms
\[
 \boxed{
 \theta_\ell=\frac1{\sum_{j=0}^{\ell}\epsilon^j},
 \qquad
 b=b_{L-1}=\frac1{n\sum_{j=0}^{L-1}\epsilon^j}.
 }
 \tag{14}
\]

In particular at \(\epsilon=1\) the denominator is \(nL\).

For an initial normalization using \(\epsilon\) as well, simply use
\[
 \theta_0=\frac{n}{n+\epsilon},\qquad
 \theta_\ell^{-1}=\sum_{j=0}^{\ell-1}\epsilon^j+
                        \frac{\epsilon^\ell}{\theta_0}.
\]

Define linear operators
\[
 M_\ell=I-\theta_\ell E_\ell,
 \qquad
 P_{a:b}=M_bM_{b-1}\cdots M_a,
\]
where an empty product is \(I\).

These products are especially easy to evaluate. All the factors commute, and
\[
 \boxed{
 P_{a:b}
 =
 [I-(1-r_{a:b})R]\,[I-(1-d_{a:b})C],
 }
 \tag{15}
\]
where
\[
 r_{a:b}=\prod_{\substack{a\le j\le b\\ E_j=R}}(1-\theta_j),
 \qquad
 d_{a:b}=\prod_{\substack{a\le j\le b\\ E_j=C}}(1-\theta_j).
\]

### Linear coefficient

With \(r=r_{0:L-1}\) and \(d=d_{0:L-1}\),
\[
 \boxed{G=bP_{0:L-1}.}
 \tag{16}
\]

In particular, the four permutation classes of \(V\) are explicitly
\[
 \boxed{
 V_{ij,kl}
 =b^2
 \left(\delta_{ik}+\frac{d^2-1}{n}\right)
 \left(\delta_{jl}+\frac{r^2-1}{n}\right).
 }
 \tag{17}
\]

The initial exact softmax gives \(d=0\).

### Quadratic and cubic coefficients

The following are finite-sum formulas for homogeneous vector polynomials. They avoid constructing the full third derivative tensor.

Set
\[
 U_{-1}(z)=z,\qquad
 F_{-1}(z)=\frac{z^{\odot2}}2,\qquad
 W_{-1}(z)=\frac{z^{\odot3}}6.
\]

For \(0\le\ell\le L-1\), define
\[
 U_\ell=P_{0:\ell}z,
 \tag{18}
\]
\[
 \boxed{
 F_\ell
 =
 P_{0:\ell}\frac{z^{\odot2}}2
 -
 \sum_{j=0}^{\ell}
 \theta_jP_{j+1:\ell}
       (U_j\odot E_jU_{j-1}),
 }
 \tag{19}
\]
and
\[
 \boxed{
 \begin{aligned}
 W_\ell={}&P_{0:\ell}\frac{z^{\odot3}}6\\
 &-\sum_{j=0}^{\ell}\theta_jP_{j+1:\ell}
 \bigl(
 U_j\odot E_jF_{j-1}
 +F_j\odot E_jU_{j-1}
 \bigr).
 \end{aligned}
 }
 \tag{20}
\]

The required objects are
\[
 \boxed{
 \begin{aligned}
 B_1(z)&=bU_{L-1}(z),\\
 B_2(z)&=bF_{L-1}(z),\\
 B_3(z)&=bW_{L-1}(z),\\
 m&=b\sum_i F_{L-1}(e_i),\\
 A_i&=b\,DF_{L-1}(e_i),\\
 K&=b\sum_i DW_{L-1}(e_i).
 \end{aligned}
 }
 \tag{21}
\]

All derivatives in (21) can be computed by the ordinary product rule for entrywise multiplication. One can alternatively obtain every entry using polynomial evaluations alone. For homogeneous quadratic \(F\) and cubic \(W\),
\[
 DF(x)[y]=\frac{F(x+y)-F(x-y)}2,
\]
\[
 DW(x)[y]=\frac{W(x+y)-W(x-y)-2W(y)}2.
\]

Thus (14)–(21), substituted in (3)–(13), are closed finite formulas in \(n,T,\epsilon,S,c\).

### Proof of the layer formulas

Write \(A_\ell=b_\ell(1+f_\ell)\) in relative coordinates. Direct substitution into a normalization gives the exact identity
\[
 f_\ell
 =\frac{M_\ell f_{\ell-1}}
        {1+\theta_\ell E_\ell f_{\ell-1}}.
 \tag{22}
\]

Equating homogeneous degrees in
\[
 f_\ell(1+\theta_\ell E_\ell f_{\ell-1})
 =M_\ell f_{\ell-1}
\]
gives
\[
\begin{aligned}
 U_\ell&=M_\ell U_{\ell-1},\\
 F_\ell&=M_\ell F_{\ell-1}
          -\theta_\ell U_\ell\odot E_\ell U_{\ell-1},\\
 W_\ell&=M_\ell W_{\ell-1}
          -\theta_\ell U_\ell\odot E_\ell F_{\ell-1}
          -\theta_\ell F_\ell\odot E_\ell U_{\ell-1}.
\end{aligned}
\]

Unrolling these linear recurrences proves (18)–(20). The initial polynomials follow by expanding \(\exp(z)-1\). \(\square\)

---

# 3. A simplification when \(\epsilon=0\) — PROVED

For the algorithm as specified, **every \(T\ge2\) has exactly the same coefficients through degree three in \(B\) as the infinite Sinkhorn limit**.

Consequently all the nondegenerate quadratic moment coefficients in Question 1 are independent of \(T\) for \(T\ge2\).

Here are their particularly simple closed forms.

Define
\[
 \rho=\left(1-\frac1n\right)^2,\qquad
 \eta=\left(1-\frac2n\right)^2,\qquad
 \lambda=\eta-\rho=\frac{3-2n}{n^2}.
 \tag{23}
\]

Then
\[
 \boxed{
 b=\frac1n,\quad m=0,\quad G=bD,\quad
 V=b^2D,\quad K=b\lambda D.
 }
 \tag{24}
\]

The Hessian slices are
\[
 \boxed{A_i=bD\,\operatorname{diag}(De_i)\,D.}
 \tag{25}
\]

In particular,
\[
 \boxed{\sum_i A_iA_i^T=b^2\eta D.}
 \tag{26}
\]

For a general symmetric test matrix, put \(Q=DSD\). Then
\[
 \boxed{
 H_0=b^2Q,\qquad
 H_*=b^2\{2\lambda Q+D(D\odot Q)D\}.
 }
 \tag{27}
\]

The scalar \(v\) in (10) simplifies to
\[
 \boxed{
 v=4b^4\left\|D\bigl((De_\beta)\odot(Qe_\beta)\bigr)\right\|_2^2.
 }
 \tag{28}
\]

These expressions also apply to the infinite-iteration limit for \(0\le\epsilon<1\), with \(b=(1-\epsilon)/n\).

For example the entry moments become
\[
\begin{aligned}
 \mathbb EB_{ij}&=\frac1n \quad\text{exactly},\\
 \mathbb EB_{ij}^2
 &=\frac1{n^2}\{1+\rho\sigma^2\}+O(\sigma^4),\\
 \mathbb EB_{ij}^4
 &=\frac1{n^4}\{1+6\rho\sigma^2\}+O(\sigma^4),\\
 \mathbb EB_{ij}(\sigma X)B_{kl}(\sigma Y)
 &=\frac1{n^2}
  \{1+c\sigma^2D_{ij,kl}\}+O(\sigma^4).
\end{aligned}
\tag{29}
\]

The correlated Jacobian moment becomes
\[
 \boxed{
 \mathbb E[J(\sigma X)J(\sigma Y)^T]
 =b^2\{1+(2\lambda+c\eta)\sigma^2\}D+O(\sigma^4).
 }
 \tag{30}
\]

The exact mean \(1/n\) in (29) holds even at \(T=1\), since every realization has total sum \(n\) and the distribution is entry-transitive.

## 3.1. Why the iteration count disappears

Let \(P(z)\) be the doubly stochastic scaling of \(\exp(z)\). Its existence and regularity are proved in Section 6.

Every exact normalization preserves \(D\log A=Dz\).

Suppose an iterate has exact column sums and row-sum errors \(d_i=O(\|z\|^k)\). Necessarily \(\sum_i d_i=0\).

After normalizing the rows, write the result as \(A'\). The new column-sum errors satisfy
\[
 \begin{aligned}
 \sum_i A'_{ij}-1
 &=-\sum_i A'_{ij}d_i\\
 &=-\sum_i(A'_{ij}-1/n)d_i
 =O(\|z\|^{k+1}).
 \end{aligned}
\]

The transpose argument applies in the other direction.

Initially the unnormalized row-sum error after the column softmax is \(O(\|z\|)\). After \(2T-1\) additional normalizations, the remaining marginal error is therefore \(O(\|z\|^{2T})\).

We claim that
\[
 \boxed{ B_T(z)-P(z)=O(\|z\|^{2T}).}
 \tag{31}
\]

Otherwise take the first nonzero homogeneous difference \(H\) of degree \(j<2T\). The marginal error estimate implies \(DH=H\). On the other hand, \(D\log B_T=D\log P\), and their common constant term is \(1/n\). Taking degree \(j\) in this identity gives \(nDH=0\), a contradiction.

This proves (31), including its stronger statement about stabilization at every Taylor degree.

## 3.2. Computing the limiting derivatives

Write
\[
 P(z)=\frac1n(1+U+F+W+\cdots).
\]

The conditions \(D\log P=Dz\) and exact marginals give
\[
 U=Dz,\qquad
 F=\frac12D(U^{\odot2}),\qquad
 W=D\left(U\odot F-\frac13U^{\odot3}\right).
 \tag{32}
\]

For a standard Gaussian \(X\),
\[
 U=DX,\qquad
 \mathbb E UU^T=D,\qquad
 \mathbb E U_\alpha^2=\rho.
\]

Hence \(\mathbb EF=0\), and differentiating \(F\) gives (25).

Differentiating \(W\) and taking expectations gives
\[
 \mathbb E DW(X)
 =D(D\odot D)D-\rho D.
\]

To simplify this, write \(D=P_n\otimes P_n\) with \(P_n=I-\mathbf1\mathbf1^T/n\). Since
\[
 P_n\odot P_n=(1-2/n)I+\mathbf1\mathbf1^T/n^2,
\]
we have
\[
 D(D\odot D)D=\eta D.
\]
This proves the formula for \(K\). Finally,
\[
 \sum_i\operatorname{diag}(De_i)\,Q\,
               \operatorname{diag}(De_i)=D\odot Q,
\]
which proves (26)–(28). \(\square\)

---

# 4. The square-root exception

## 4.1. The original unrestricted claim — REFUTED

There are two separate counterexamples.

### Counterexample 1. A real-valued expectation need not exist

Take \(S=-I\), \(n=2\), \(\epsilon=0\).

At the origin \(G=D/2\), so
\[
 (G^TSG)_{\beta\beta}=-\frac1{16}<0.
\]
Continuity gives a neighborhood of negative values.

Thus arbitrary symmetric \(S\) does not suffice.

### Counterexample 2. A positive semidefinite \(S\) can give a cusp

Take \(n=2,T=1,\epsilon=0\). Let
\[
 w=e_{11}+e_{21},\qquad S=ww^T,\qquad \beta=(1,1).
\]
This is a rank-one positive semidefinite test matrix.

Write
\[
 d_j=z_{1j}-z_{2j},\qquad p_j=(1+e^{-d_j})^{-1}.
\]
After the initial column softmax and one row normalization,
\[
 B_{11}=\frac{p_1}{p_1+p_2},
 \qquad
 B_{21}=\frac{1-p_1}{2-p_1-p_2}.
\]

Set \(x=p_1-1/2\), \(y=p_2-1/2\). Direct algebra gives
\[
 B_{11}+B_{21}
 =1-\frac{x^2-y^2}{1-(x+y)^2}.
\]

Since \(x=d_1/4+O(d_1^3)\) and \(y=d_2/4+O(d_2^3)\),
\[
 w^TJ(z)e_{11}=-\frac{d_1}{8}+O(\|z\|^3).
\]

Consequently
\[
 \boxed{
 \mathbb E\sqrt{(J^TSJ)_{11,11}}
 =\frac{|\sigma|}{4\sqrt{\pi}}+O(|\sigma|^3).
 }
 \tag{33}
\]
Here we used \(\mathbb E|X_{11}-X_{21}|=2/\sqrt{\pi}\).

The expectation is even in \(\sigma\) but has no Taylor expansion at zero.

---

## 4.2. Complete classification through quadratic order — PROVED

Assume (1). Write the Taylor expansion of the scalar function \(q\) as
\[
 q(z)=q_0+q_1(z)+q_2(z)+q_3(z)+\cdots.
\]

The case \(q_0>0\) is (12).

For \(q_0=0\), nonnegativity implies
\[
 q_1=0,\qquad q_2\ge0.
\]

There are exactly two remaining cases.

**Case A. \(q_2\) is not the zero polynomial.**

Then
\[
 \boxed{
 \mathbb E\sqrt{q(\sigma X)}
 =|\sigma|\,\mathbb E\sqrt{q_2(X)}
 +O\!\left(|\sigma|^3(1+|\log|\sigma||)\right).
 }
 \tag{34}
\]

In particular, the coefficient of \(\sigma^2\) is zero.

**Case B. \(q_2\equiv0\).**

Nonnegativity now implies \(q_3=0\) and \(q_4\ge0\). Then
\[
 \boxed{
 \mathbb E\sqrt{q(\sigma X)}
 =\sigma^2\mathbb E\sqrt{q_4(X)}
 +O(|\sigma|^3).
 }
 \tag{35}
\]

Explicit remainder constants for both cases appear in Section 5.4.

For \(S\succeq0\), these polynomials have simpler forms. Write \(J_r(z)=DB_{r+1}(z)\), so \(J_0=G\). Then \(q_0=0\) implies \(S^{1/2}Ge_\beta=0\), and
\[
 q_2(z)=\left\|S^{1/2}J_1(z)e_\beta\right\|^2.
\]
If \(q_2\equiv0\) as well, then
\[
 q_4(z)=\left\|S^{1/2}J_2(z)e_\beta\right\|^2.
\]

For a general symmetric \(S\) satisfying (1), use
\[
 q_k(z)=\sum_{r+s=k}
 (J_r(z)e_\beta)^TS(J_s(z)e_\beta).
 \tag{36}
\]

Higher homogeneous polynomials needed here follow from the following extension of (22). If \(f_{\ell,k}\) denotes the degree-\(k\) term of the relative coordinates, then
\[
 \boxed{
 f_{\ell,k}
 =M_\ell f_{\ell-1,k}
 -\theta_\ell\sum_{j=1}^{k-1}
 f_{\ell,j}\odot E_\ell f_{\ell-1,k-j},
 \qquad
 f_{-1,k}=z^{\odot k}/k!.
 }
 \tag{37}
\]

### Explicit evaluation of the exceptional coefficients

For completeness the Gaussian constants in (34) and (35) can be expressed without numerical Gaussian integration.

Let \(A(x)\) be either of the nonnegative homogeneous polynomials \(q_2,q_4\), of degree \(2k\). Write
\[
 A(x)=\sum_{|\alpha|=2k}a_\alpha x^\alpha,
 \qquad L_A=\sum_\alpha |a_\alpha|.
\]
If \(L_A=0\), the answer is zero. Otherwise define
\[
 \left(\sum_i x_i^2\right)^k-\frac{A(x)}{L_A}
 =\sum_\alpha d_\alpha x^\alpha.
\]

For a multi-index \(\nu\), put
\[
 \Omega(\nu)=
 \begin{cases}
 \displaystyle
 \frac{\prod_i(1/2)_{\nu_i/2}}{(N/2)_{|\nu|/2}},
       &\text{all }\nu_i\text{ even},\\
 0,&\text{otherwise},
 \end{cases}
\]
where \((a)_j\) denotes a rising factorial.

Then an explicit multivariate hypergeometric series for the coefficient is
\[
\boxed{
\begin{aligned}
 \mathbb E\sqrt{A(X)}
 ={}&\sqrt{L_A}\,2^{k/2}
       \frac{\Gamma((N+k)/2)}{\Gamma(N/2)}
 \\
 &\times
 \sum_{j=0}^\infty
 (-1)^j\binom{1/2}{j}
 \sum_{|\ell|=j}
 \frac{j!}{\prod_\alpha\ell_\alpha!}
 \left(\prod_\alpha d_\alpha^{\ell_\alpha}\right)
 \Omega\left(\sum_\alpha\ell_\alpha\alpha\right).
\end{aligned}
}
\tag{38}
\]

Truncating after \(j=M\) has absolute error at most
\[
 \boxed{
 \sqrt{L_A}\,2^{k/2}
 \frac{\Gamma((N+k)/2)}{\Gamma(N/2)}
 \frac{\binom{2M}{M}}{4^M}.
 }
 \tag{39}
\]

To prove this, write \(X=RU\), with \(U\) uniform on the unit sphere and \(R\) an independent chi variable. Then
\[
 \mathbb E\sqrt{A(X)}
 =\mathbb ER^k\ \mathbb E\sqrt{A(U)}.
\]
The squared coordinates of \(U\) have Dirichlet parameters all equal to \(1/2\), as follows directly by normalizing independent squared Gaussians. This gives \(\Omega(\nu)=\mathbb EU^\nu\).

On the sphere, \(0\le1-A(U)/L_A\le1\). Expanding \(\sqrt{1-x}\) and integrating its homogeneous terms gives (38). The sum of the absolute binomial coefficients beyond \(M\) is \(\binom{2M}{M}/4^M\), proving (39).

For a quadratic \(A\), diagonalization reduces (38) to the usual Lauricella-type series for the mean norm of an elliptical Gaussian. The quartic case need not have an elementary expression.

---

# 5. Question 2 — Explicit remainder bounds, PROVED

The following bounds favor simplicity and certification over numerical sharpness. Their dependence on \(T\) can be pessimistic. They hold on the whole real logit space.

For all of the requested ordinary expansions, one may take
\[
 \boxed{\sigma_0=1.}
\]
In fact, the ordinary fourth-order remainder bounds below hold for every real \(\sigma\).

## 5.1. Uniform derivative bounds for the entire finite algorithm

Let \(\mathcal P_r\) be the set of partitions of \(\{1,\ldots,r\}\), and define
\[
 \gamma_r=\sum_{\pi\in\mathcal P_r}(|\pi|-1)!.
\]
For example,
\[
 \gamma_1=1,\quad\gamma_2=2,\quad
 \gamma_3=6,\quad\gamma_4=26,\quad\gamma_5=150.
\]

Initialize
\[
 l_{-1,1}=1,\qquad l_{-1,r}=0\quad(r\ge2).
\]

For each normalization layer set
\[
 \boxed{
 l_{\ell,r}
 =
 l_{\ell-1,r}
 +\sum_{\pi\in\mathcal P_r}
 \gamma_{|\pi|}
 \prod_{A\in\pi}l_{\ell-1,|A|}.
 }
 \tag{40}
\]

Finally define
\[
 \boxed{
 M_0=1,\qquad
 M_r=\sum_{\pi\in\mathcal P_r}
       \prod_{A\in\pi}l_{L-1,|A|}
 \quad(r\ge1).
 }
 \tag{41}
\]

These are explicitly computable integers. In particular \(l_{\ell,1}=2^{\ell+1}\).

For every \(z\) and every collection of directions \(h_1,\ldots,h_r\),
\[
 \boxed{
 \|D^rB(z)[h_1,\ldots,h_r]\|_\infty
 \le M_r\prod_{j=1}^r\|h_j\|_\infty.
 }
 \tag{42}
\]

### Proof

In log coordinates, a normalization on one group is
\[
 y_i\longmapsto y_i-
 \log\left(\epsilon+\sum_j e^{y_j}\right).
\]

Let \(g(y)=\log(\epsilon+\sum_j e^{y_j})\). Its \(r\)-th differential has the joint-cumulant formula
\[
 D^rg(y)[h_1,\ldots,h_r]
 =
 \sum_{\pi\in\mathcal P_r}
 (-1)^{|\pi|-1}(|\pi|-1)!
 \prod_{A\in\pi}
  \mathbb E_p\prod_{i\in A}h_i.
\]
Here \(p\) is the normalized exponential weight on the group, with a possible additional atom of weight proportional to \(\epsilon\), on which all directions have value zero.

The formula follows by differentiating the logarithm of the moment-generating function, or directly from the power series of \(\log(1+x)\).

Consequently
\[
 |D^rg(y)[h_1,\ldots,h_r]|
 \le\gamma_r\prod_i\|h_i\|_\infty.
\]

The multivariate chain rule indexed by set partitions now gives (40). Applying it once more to componentwise exponentiation gives (41), since every output entry is at most one. \(\square\)

Only \(M_0,\ldots,M_5\) are needed for the ordinary quadratic expansions.

---

## 5.2. A single rule for all the ordinary remainders

For sequences of nonnegative numbers define their binomial convolution
\[
 (a*b)_r=\sum_{j=0}^r\binom rj a_j b_{r-j}.
\]
Write \(a^{*k}\) for the \(k\)-fold convolution.

Let
\[
 \mathcal B_r=M_r,\qquad
 \mathcal J_r=M_{r+1},\qquad
 s=\sum_{i,j}|S_{ij}|,
 \qquad
 \mathcal Q=s(\mathcal J*\mathcal J).
 \tag{43}
\]

The following table gives a uniform bound \(a_r\) on the \(r\)-th differential of each scalar integrand, for directions of max norm at most one. For functions of a pair of matrices, use the maximum of both norms.

| Integrand, entrywise where relevant | \(a_r\) |
|---|---:|
| \(B_\alpha\) | \(\mathcal B_r\) |
| \(B_\alpha^2\), \(B_\alpha B_\gamma\) | \((\mathcal B^{*2})_r\) |
| \(B_\alpha^4\) | \((\mathcal B^{*4})_r\) |
| \(B_\alpha(z)B_\gamma(z')\) | \((\mathcal B^{*2})_r\) |
| \((J^TSJ)_{\alpha\beta}\) | \(\mathcal Q_r\) |
| \((J^TSJ)_{\beta\beta}^2\) | \((\mathcal Q^{*2})_r\) |
| \((J(z)J(z')^T)_{\alpha\gamma}\) | \(N(\mathcal J^{*2})_r\) |

This follows immediately from the product rule and (42).

For an integrand in this table, let \(d=N\) for a single Gaussian matrix, and \(d=2N\) for a pair. Then its remainder after the constant and quadratic terms satisfies
\[
 \boxed{
 |\mathcal R_2(\sigma)|
 \le\frac{d\,a_4}{8}\,\sigma^4.
 }
 \tag{44}
\]

This is an entrywise bound for matrix expectations.

### Proof

For the Gaussian vector or pair \(\xi\), Taylor-expand \(f(t\xi)\) through degree three. The absolute remainder is bounded by
\[
 \frac{a_4}{4!}|\sigma|^4\|\xi\|_\infty^4.
\]

Odd terms have zero expectation. Regardless of correlations,
\[
 \mathbb E\|\xi\|_\infty^4
 \le\sum_{j=1}^d\mathbb E\xi_j^4=3d.
\]
This proves (44). \(\square\)

A sharper bound, often dramatically so for large \(n\), follows by replacing \(3d\) by
\[
 \int_0^\infty 4t^3\min(1,2d e^{-t^2/2})\,dt.
\]

### Fourth-order expansion

The same construction provides a certified fourth-order expansion if desired. For a single matrix,
\[
 \boxed{
 \mathbb Ef(\sigma X)=
 f(0)+\frac{\sigma^2}{2}\Delta f(0)
 +\frac{\sigma^4}{8}\Delta^2 f(0)
 +\mathcal R_4,
 \quad
 |\mathcal R_4|\le\frac{d\,a_6}{48}|\sigma|^6.
 }
 \tag{45}
\]

For the correlated pair, replace \(\Delta\) by
\[
 \Delta_c=\Delta_z+\Delta_{z'}
                 +2c\sum_i\partial_{z_i}\partial_{z'_i}.
\]

The coefficient \(1/8\) follows from the three Gaussian fourth-moment pairings. The bound follows from \(\mathbb E|\xi_j|^6=15\) and Taylor expansion through degree five.

Equation (37) computes all the required polynomial derivatives.

---

## 5.3. Certified square-root remainder when \(q_0>0\)

This needs some care. Even if \(q_0>0\), the function \(q(z)\) can vanish far from the origin. A global bound obtained by dividing by \(\inf_z\sqrt{q(z)}\) would generally fail.

The following argument avoids that issue.

For all \(x\ge-1\),
\[
 \left|\sqrt{1+x}-
 \left(1+\frac x2-\frac{x^2}8+\frac{x^3}{16}\right)\right|
 \le\frac5{16}|x|^4.
 \tag{46}
\]

For \(x\ge0\), the ordinary integral Taylor remainder even gives the smaller constant \(5/128\). For \(-1\le x\le0\), divide the absolute binomial-series tail by \(x^4\) and maximize at \(x=-1\), giving \(5/16\).

Set
\[
 \delta(z)=q(z)-q_0,\qquad
 \mathcal D_0=\mathcal Q_0,\quad
 \mathcal D_r=\mathcal Q_r\ (r\ge1).
\]
Here \(|\delta|\le\mathcal Q_0\) follows from (1) and \(0\le q,q_0\le\mathcal Q_0\).

Define
\[
 a_4^{\rm poly}
 =
 \sqrt{q_0}
 \sum_{j=1}^3
 \left|\binom{1/2}{j}\right|
 q_0^{-j}(\mathcal D^{*j})_4.
\]

Then the remainder in (12) satisfies
\[
 \boxed{
 |\mathcal R_{2,\sqrt{\ }}(\sigma)|
 \le
 \left(
 \frac{N a_4^{\rm poly}}8+
 \frac{15N\,\mathcal Q_1^4}{16q_0^{7/2}}
 \right)\sigma^4.
 }
 \tag{47}
\]

Indeed, apply (44) to the cubic polynomial in \(\delta\) from (46). For its difference from the square root, use
\[
 |\delta(\sigma X)|\le\mathcal Q_1|\sigma|\|X\|_\infty
\]
and (46). This proves (47) globally, even when the Gaussian occasionally visits a zero of \(q\).

---

## 5.4. Explicit bounds for the degenerate square root

Here is a useful elementary inequality.

Suppose \(a\ge0\) and a nonnegative function \(u(t)\) satisfies
\[
 |u(t)-a-td|\le t^2 A^2
 \quad\text{for all real }t.
\]
Then
\[
 |d|\le2A\sqrt a.
 \tag{48}
\]
Indeed \(a+td+t^2A^2\ge0\) for every real \(t\).

Writing \(s=|t|A\), one obtains
\[
 |\sqrt{u(t)}-\sqrt a|\le3s.
 \tag{49}
\]
For \(a>0\) one also has
\[
 \left|\sqrt{u(t)}-\sqrt a-\frac{td}{2\sqrt a}\right|
 \le\frac{5s^2}{\sqrt a}.
 \tag{50}
\]
For the latter, use the exact identity
\[
 \sqrt u-\sqrt a-\frac{u-a}{2\sqrt a}
 =-\frac{(\sqrt u-\sqrt a)^2}{2\sqrt a}.
\]

For (49), the upper bound follows from \(u\le(\sqrt a+s)^2\). For its lower bound use \(u\ge a-2s\sqrt a-s^2\) when \(\sqrt a\ge3s\), and the trivial \(\sqrt u\ge0\) otherwise.

### Case A of Section 4.2

Let \(\mu>0\) be any positive eigenvalue of the quadratic form \(q_2\). Set
\[
 C_4=\mathcal Q_4/24,\qquad
 a_*=\sqrt{2/\pi},\qquad t=|\sigma|\le1.
\]

Then the error in (34) satisfies
\[
 \boxed{
 \begin{aligned}
 |\mathcal R(\sigma)|
 \le t^3\bigg[
 &3\sqrt{C_4}\,a_*N\\
 &+\frac{5C_4N(N+2)}{\sqrt\mu}
       \left(1+a_*\log(1/t)\right)
 \bigg].
 \end{aligned}
 }
 \tag{51}
\]

At \(t=0\) use the continuous limiting value zero.

To prove this, apply (48)–(50) to
\[
 u(t)=q(tX)/t^2,\qquad a=q_2(X),\quad d=q_3(X),
 \quad A=\sqrt{C_4}\|X\|_2^2.
\]

After averaging \(X\) and \(-X\), the linear correction in (50) cancels. Choose a standard Gaussian coordinate \(g\) along the selected eigenvector, so \(a\ge\mu g^2\).

On \(|g|\le t\), use (49) and
\[
 \mathbb E[\|X\|_2^2\,1_{\{|g|\le t\}}]\le a_*Nt.
\]
On \(|g|>t\), use (50) and
\[
 \mathbb E\left[\frac{\|X\|_2^4}{|g|}
                  1_{\{|g|>t\}}\right]
 \le N(N+2)(1+a_*\log(1/t)).
\]
The last inequality follows by separating the independent remaining \(N-1\) coordinates and integrating over \(t<|g|<1\) and \(|g|\ge1\).

This proves (51).

If \(q_2\) has rank at least two, the logarithm can be removed. Let \(\mu_2\) be its second largest eigenvalue. One obtains
\[
 \boxed{
 |\mathcal R(\sigma)|
 \le
 \frac{5C_4(N^2-1)\sqrt{\pi/2}}{\sqrt{\mu_2}}
 |\sigma|^3.
 }
 \tag{52}
\]
Here the relevant inverse radius is \((g_1^2+g_2^2)^{-1/2}\), whose Gaussian expectation is finite. Direct chi-moment integration gives
\[
 \mathbb E\frac{\|X\|_2^4}{\sqrt{g_1^2+g_2^2}}
 =(N^2-1)\sqrt{\pi/2}.
\]

### Case B of Section 4.2

Now divide \(q(tX)\) by \(t^4\), and put
\[
 C_6=\mathcal Q_6/720.
\]

Apply (49) with \(a=q_4(X)\), \(d=q_5(X)\) and \(A=\sqrt{C_6}\|X\|_2^3\). This gives
\[
 \boxed{
 |\mathcal R(\sigma)|
 \le
 3\sqrt{C_6}\,2^{3/2}
 \frac{\Gamma((N+3)/2)}{\Gamma(N/2)}
 |\sigma|^3.
 }
 \tag{53}
\]

This finishes the remainder analysis, including all the real-valued exceptional cases.

---

# 6. Question 3 — The infinite-iteration map, PROVED

There is one further correction to the question's premise. The infinite-iteration output is doubly stochastic when \(\epsilon=0\). A fixed positive \(\epsilon\) changes the limit.

Let \(P(z)\) denote the ordinary doubly stochastic scaling of \(\exp(z)\).

Then
\[
 \boxed{
 B_\infty(z)=
 \begin{cases}
 (1-\epsilon)P(z),&0\le\epsilon<1,\\
 0,&\epsilon\ge1.
 \end{cases}
 }
 \tag{54}
\]

The Jacobians converge as well, and the moments under consideration converge to those of this limiting map.

## 6.1. Existence, uniqueness and exact derivative of \(P\)

Let \(\mathcal P^\circ\) be the strictly positive part of the Birkhoff polytope,
\[
 \mathcal P^\circ
 =\{p>0:p\mathbf1=\mathbf1,\quad p^T\mathbf1=\mathbf1\}.
\]

Minimize
\[
 \Phi_z(p)=\sum_{ij}p_{ij}\log p_{ij}-\langle z,p\rangle
\]
on the closed Birkhoff polytope.

Compactness gives existence, strict convexity gives uniqueness, and the minimizer has no zero entry. To see the last assertion, mix any boundary candidate with the uniform matrix. The newly positive entries contribute a negative term of order \(t|\log t|\), dominating the \(O(t)\) changes at positive entries.

The first-order condition on the tangent space \(\operatorname{ran}D\) is precisely
\[
 \boxed{D\log P(z)=Dz.}
 \tag{55}
\]
It is equivalent to diagonal scaling by positive row and column factors.

Take an \(N\times d\) matrix \(U\) with orthonormal columns spanning \(\operatorname{ran}D\), where
\[
 d=(n-1)^2,\qquad UU^T=D.
\]

Differentiating (55) in these coordinates gives
\[
 \boxed{
 J_P(z)=
 U\left(U^T\operatorname{diag}(1/P(z))U\right)^{-1}U^T.
 }
 \tag{56}
\]

The middle matrix is positive definite, so the implicit function theorem gives smoothness and real analyticity. Since \(P_{ij}\le1\), it also gives the useful global estimate
\[
 \boxed{0\preceq J_P(z)\preceq D,\qquad \|J_P(z)\|_{\rm op}\le1.}
 \tag{57}
\]

In particular \(P(z)\) and \(J_P(z)\) depend only on \(Dz\).

---

## 6.2. Convergence with fixed \(\epsilon\)

For \(0\le\epsilon<1\), set \(k=1-\epsilon\) and use \(kP\) as the reference scaling. Every iterate can be represented as
\[
 A_{ij}=kP_{ij}\exp(y_i-y_{n+j}).
\]

A row normalization replaces the first \(n\) potential coordinates by
\[
 y_i'=-\log\left(
 \epsilon e^{-y_i}+k\sum_jP_{ij}e^{-y_{n+j}}
 \right).
\]
A column normalization replaces the other coordinates by
\[
 y_{n+j}'=\log\left(
 \epsilon e^{y_{n+j}}+k\sum_iP_{ij}e^{y_i}
 \right).
\]

Each update lies between the current minimum and maximum of all the coordinates, since its weights sum to one.

In any fixed bounded potential box, the derivative of each update with respect to \(y\) is a stochastic averaging matrix with its relevant off-diagonal weights bounded below by a positive constant. Over one row-column cycle, every output coordinate has a common input coordinate with weight at least some \(a>0\). This also holds for \(\epsilon=0\), by using a common column coordinate.

Such a matrix contracts the oscillation
\[
 \operatorname{osc}(y)=\max_i y_i-\min_i y_i
\]
by at least the factor \(1-a\). The mean-value formula applies this conclusion to the nonlinear cycle, since constant vectors are fixed.

Thus the oscillation tends geometrically to zero, and \(A\to kP\).

For \(\epsilon\ge1\), if \(x\) is any entry of an iterate, its next value satisfies
\[
 x'\le\frac{x}{1+x}.
\]
After \(s\) normalizations following the initial softmax, every entry is therefore at most \(1/(s+1)\). This proves the remaining case of (54).

### Convergence of Jacobians and expectations

Here are details establishing that differentiation and moment limits are legitimate.

One elementary bound used below is
\[
 \boxed{\min_{ij}P_{ij}(z)\ge e^{-4\|z\|_\infty}/n.}
 \tag{58}
\]
Indeed, write \(P\) as the row softmax of \(z_{ij}+b_j\). The column equations imply \(|b_j-b_l|\le2\|z\|_\infty\) by taking ratios of their scaling equations. The logits within any adjusted row thus have range at most \(4\|z\|_\infty\).

For a direction of max norm one, we also have
\[
 \|D\log P(z)[h]\|_\infty\le 2n.
 \tag{59}
\]
Here and below \(D\log P(z)[h]\) in differential notation denotes the derivative of the log map.

To prove (59), differentiate the scaling representation. The resulting log differential is
\[
 h_{ij}+u_i-v_j,
\]
whose \(P\)-weighted row and column sums vanish. Sort the \(2n\) potentials \(u_i,v_j\). A consecutive gap greater than one is impossible. Across the corresponding cut all the residual flows would have the same strict sign when oriented from the higher side to the lower side, contradicting zero divergence. Positivity of \(P\) ensures at least one crossing edge. The total potential range is at most \(2n-1\), proving (59).

Now put \(M=\|z\|_\infty\) and \(H=6M+\log(n+\epsilon)+\log(n/k)\). The initial potential vector can be chosen with coordinates of absolute value at most \(2H\), using (58) and the explicit initial softmax. In this box each relevant off-diagonal averaging weight is at least
\[
 a_0=k e^{-4M-4H}/n.
\]
A full cycle contracts oscillations by at least \(1-a_0^2\).

Differentiate the potential iteration in \(z\). Its homogeneous part is this averaging operator. Its inhomogeneous part has uniformly bounded magnitude by (59), and tends to zero as the potentials approach a constant, because the cycle fixes constants for every \(z\). Thus the oscillation of the differentiated potentials tends to zero. Its supremum over iteration counts is bounded by a constant depending on \(n\) times \(1+a_0^{-2}\).

It follows that the Jacobians converge to \(kJ_P\), and are dominated uniformly in the iteration count by a function of the form
\[
 C_{n,\epsilon}\exp(C_{n,\epsilon}\|z\|_\infty).
\]
Every fixed power of this function has finite Gaussian expectation.

When \(\epsilon\ge1\), use the analogous potentials relative to \(\exp(z)\) itself. In a direction of max norm one, the inhomogeneous term at step \(s\) has size at most \(n/(s+1)\), using the entry bound above, and the homogeneous update has max norm at most one. Consequently the log derivatives are \(O_n(1+\log(s+1))\). Multiplication by the entry bound \(1/(s+1)\) shows that Jacobians converge to zero with a uniform bound.

Dominated convergence proves convergence of all the stated moments whenever real-valued. \(\square\)

---

## 6.3. Derivative bounds independent of the iteration count at the limit

The rapidly growing constants of (40) are unnecessary for the limiting map.

Initialize
\[
 l_1=2n.
\]
For \(r\ge2\), set
\[
 \boxed{
 l_r=(2n-1)
 \sum_{\substack{\pi\in\mathcal P_r\\|\pi|\ge2}}
             \prod_{A\in\pi}l_{|A|}.
 }
 \tag{60}
\]
Then use
\[
 \boxed{
 M_0=1,\qquad M_r=\sum_{\pi\in\mathcal P_r}
                         \prod_{A\in\pi}l_{|A|}.
 }
 \tag{61}
\]

These constants satisfy (42) for \(P\), and also for \(kP\) when \(0\le k\le1\).

For the proof, differentiate the exact marginal constraints \(r\) times. For \(r\ge2\), the order-\(r\) derivative of \(\log P\) consists only of a difference of row and column potentials. The lower-order exponential chain-rule terms have absolute value bounded by the sum in (60). The weighted zero-divergence argument used in (59) bounds the potential oscillation by \(2n-1\) times that sum. This proves (60), and exponentiation gives (61).

Thus all the remainder bounds of Section 5 apply at infinite iteration as well.

---

# 7. Exact integral reductions

## 7.1. The natural \((n-1)^2\)-dimensional integral — PROVED

This reduction removes all row and column gauge variables exactly.

Set \(d=(n-1)^2\), \(p_0=\mathbf1/n\) entrywise, and use the orthonormal basis \(U\) from (56).

For \(y\in\mathbb R^d\), let \(p(y)\) be the unique doubly stochastic matrix satisfying
\[
 U^T\log p(y)=y.
\]
Define
\[
 \mathcal J(p)=U\left(U^T\operatorname{diag}(1/p)U\right)^{-1}U^T.
\]

For any of the single-matrix observables in the question, denote its expression in terms of \(B,J\) by \(F(B,J)\). Then
\[
 \boxed{
 \mathbb E F(B_\infty,J_\infty)
 =
 (2\pi)^{-d/2}
 \int_{\mathbb R^d}
 F\bigl(kp(\sigma x),k\mathcal J(p(\sigma x))\bigr)
 e^{-\|x\|^2/2}\,dx
 }
 \tag{62}
\]
when \(0\le\epsilon<1\).

For a correlated pair replace \(x\) in the second factor by
\[
 cx+\sqrt{1-c^2}\,x',
\]
using the product standard Gaussian density. The dimension is \(2d\), or \(d\) for \(c=\pm1\).

The proof is that \(U^TX\) is standard Gaussian in \(\mathbb R^d\), and (55)–(56) show that all the integrands depend only on these coordinates.

### An alternative integral directly over the Birkhoff polytope

Changing variables from \(y\) to \(p=p_0+Uv\), with \(dp\) denoting Euclidean measure on the affine subspace, gives
\[
 \boxed{
 \begin{aligned}
 \mathbb EF
 ={}&(2\pi\sigma^2)^{-d/2}
 \int_{\mathcal P^\circ}
 F(kp,k\mathcal J(p))\\
 &\quad\cdot
 \exp\left(-\frac{\|D\log p\|_2^2}{2\sigma^2}\right)
 \det\left(U^T\operatorname{diag}(1/p)U\right)\,dp.
 \end{aligned}
 }
 \tag{63}
\]
This is for \(\sigma>0\); the zero-noise case is explicit.

The determinant is the exact Jacobian of \(v\mapsto U^T\log(p_0+Uv)\).

### Certification

Let \(M_F\) bound the absolute integrand \(F\) before the Gaussian density. For all individual observables in the question one can take
\[
 M_F=\max(1,\|S\|_{\rm op}^2).
\]
This follows from (57), \(0\le k\le1\), and bounded entries of \(P\).

Truncating (62) to a box \([-R,R]^d\) incurs error at most
\[
 2dM_F e^{-R^2/2}.
 \tag{64}
\]
Use \(2d\) in place of \(d\) for a pair.

The derivative bounds of Section 6.3 give explicit Lipschitz bounds on every polynomial integrand. For the square root use
\[
 |\sqrt a-\sqrt b|\le\sqrt{|a-b|}.
\]
Thus ordinary box subdivision with Gaussian cell probabilities gives certified quadrature. If \(F\) has modulus of continuity \(Lr^\alpha\), using cells with max-norm radius \(h\) costs at most \(Lh^\alpha\) after incorporating the factors \(\sigma,c\) in the argument.

Even the inner scaling equation can be solved with a posteriori error control. For a positive doubly stochastic trial point \(\tilde p\),
\[
 \boxed{
 \|\tilde p-p(y)\|_2
 \le\|U^T\log\tilde p-y\|_2.
 }
 \tag{65}
\]
Indeed, the derivative of \(v\mapsto U^T\log(p_0+Uv)\) is bounded below by \(I\). Integrating along the line segment proves strong monotonicity and (65).

A Lipschitz bound for \(\mathcal J(p)\) in the entries of \(p\), given below, completes the error propagation to the Jacobian integrands.

---

## 7.2. A further reduction to quadratures linear in \(n\) — PROVED

The dimension in (62) is quadratic in \(n\). It is possible to go further if one permits convergent series of lower-dimensional integrals.

I give a construction because it applies to the Jacobian and square-root observables as well as ordinary entry moments.

The maximum dimension of each quadrature in this construction is

\[
 \boxed{
 n-1\text{ for a single matrix},\qquad
 2(n-1)\text{ for a correlated pair}.
 }
 \tag{66}
\]

There is an important computational caveat. The number of polynomial terms and Fourier modes can grow very rapidly. This is a reduction in integration dimension, with certification, rather than a polynomial-time algorithm.

### Step 1. Uniform polynomial approximation of the observables

It is useful to define \(\mathcal J(p)\) even for non-doubly-stochastic arrays \(p\in[0,1]^N\). Define it by its quadratic form
\[
 h^T\mathcal J(p)h
 =
 \min_{u,v}\sum_{ij}p_{ij}(h_{ij}+u_i-v_j)^2.
 \tag{67}
\]
At a positive doubly stochastic \(p\), this is exactly (56), by the weighted normal equations.

For positive \(p\), the same cut argument as in (59) bounds every minimizing residual by \(2n\|h\|_\infty\). Evaluating each minimization at the optimizer for the other array therefore yields
\[
 \boxed{
 \|\mathcal J(p)-\mathcal J(p')\|_{\rm op}
 \le (2n)^2\|p-p'\|_1.
 }
 \tag{68}
\]
The inequality extends continuously to arrays with zero entries. Also, \(0\preceq\mathcal J(p)\preceq I\), by taking \(u=v=0\) in (67).

Extend the desired observable \(F\) to this cube using \(kp\) and \(k\mathcal J(p)\). For a square root, take the positive part of its argument before taking the root. This agrees with the intended function on the exact doubly stochastic support under (1).

Let \(s_0=1\) for one matrix or \(2\) for a pair, and let \(M_F\) be as above. Every polynomial observable in the question has the modulus of continuity
\[
 |F(p)-F(p')|\le L_F\|p-p'\|_1,
 \qquad L_F=4M_F(2n)^2.
 \tag{69}
\]
For square roots one can take exponent \(1/2\) and
\[
 L_F=\sqrt{2\|S\|_{\rm op}(2n)^2}.
\]

For a bounded function with modulus \(L_Fr^\alpha\), let \(F_m\) be its tensor-product Bernstein polynomial of degree \(m\) in each of the \(s_0N\) coordinates. Then
\[
 \boxed{
 \|F-F_m\|_\infty
 \le L_F\left(\frac{s_0N}{2\sqrt m}\right)^\alpha.
 }
 \tag{70}
\]

For the proof, \(F_m(p)=\mathbb EF(V/m)\), where the coordinates of \(V\) are independent binomials with parameters \(m,p_i\). Their expected total absolute error is at most \(s_0N/(2\sqrt m)\). Jensen's inequality proves (70).

Also \(\|F_m\|_\infty\le M_F\).

It remains to integrate a polynomial exactly by lower-dimensional quadratures.

### Step 2. Introduce column shifts

Write \(r=n-1\), and fix the gauge \(b_n=0\) for a vector \(b\in\mathbb R^r\). Form the row-stochastic matrix
\[
 p_{ij}(b,z)=
 \frac{\exp(z_{ij}+b_j)}
 {\sum_l\exp(z_{il}+b_l)}.
\]

Let
\[
 m_j(b,z)=\sum_i p_{ij}(b,z),\quad 1\le j\le r.
\]

For fixed \(z\), the map \(b\mapsto m\) is a diffeomorphism onto the open simplex
\[
 \{m_j>0,\ \sum_{j=1}^r m_j<n\}.
\]
Its derivative is
\[
 K_{jl}(p)=\sum_i
     (p_{ij}\delta_{jl}-p_{ij}p_{il}),
 \quad 1\le j,l\le r.
 \tag{71}
\]

Indeed, this is the Hessian of
\[
 \sum_i \log\sum_j e^{z_{ij}+b_j}.
\]
It is strictly positive definite in the chosen gauge, since each summand is a strictly positive categorical covariance on the \(r\)-dimensional coordinate space. For any interior target \(m\), subtracting \(b^Tm\) gives a coercive strictly convex function. Its unique minimizer realizes that target.

The desired balanced matrix is obtained at the unique \(b\) for which \(m=\mathbf1_r\).

### Step 3. Independent row densities

At any fixed \(b\), the rows are independent. Their first \(r\) coordinates \(u\) lie in the unit simplex, with \(u_n=1-\sum_{j=1}^r u_j\). Their density is
\[
 \boxed{
 f_b(u)=
 \frac{\phi_\Sigma(\log(u_{1:r}/u_n)-b)}
      {\prod_{j=1}^n u_j},
 \quad
 \Sigma=\sigma^2(I_r+\mathbf1\mathbf1^T).
 }
 \tag{72}
\]
Here \(\phi_\Sigma\) is the centered Gaussian density of covariance \(\Sigma\).

This follows from the Gaussian vector of differences \(z_{ij}-z_{in}\) and the logistic-coordinate Jacobian \(1/\prod_j u_j\).

For a pair with \(|c|<1\), concatenate the two row vectors and use instead
\[
 \Sigma_{\rm pair}=
 \begin{pmatrix}
 \Sigma&c\Sigma\\
 c\Sigma&\Sigma
 \end{pmatrix}.
 \tag{73}
\]
The denominator is the product of the two within-row denominators. Extend all these densities by zero outside their simplex or product of simplices.

Set \(a=s_0r\), the row integration dimension.

### Step 4. Exact row-convolution formula

Expand the polynomial
\[
 F_m(p)\prod_{t=1}^{s_0}\det K(p^{(t)})
 =
 \sum_\nu C_\nu\prod_{i=1}^n p_i^{\nu_i}.
 \tag{74}
\]
Here \(p_i\) denotes the full \(i\)-th row or concatenated pair of rows, and \(\nu_i\) denotes its monomial exponent vector.

Define the weighted row densities
\[
 g_{i,\nu,b}(u)=u^{\nu_i}f_b(u),
\]
including the last simplex coordinate in each monomial.

Then
\[
 \boxed{
 \mathbb E F_m(P)
 =
 \int_{\mathbb R^a}
 \sum_\nu C_\nu
 \bigl(g_{1,\nu,b}*\cdots*g_{n,\nu,b}\bigr)(\mathbf1_a)\,db.
 }
 \tag{75}
\]
For a pair, \(P\) in this formula abbreviates the correlated pair.

In (75), convolution is ordinary Euclidean convolution of functions of \(a\) real variables.

To prove it, at fixed \(z\) make the change of variables from \(b\) to the column marginals using (71). The determinant factors in (74) are exactly the change-of-variables factors. Evaluating the resulting density at the target marginals \(\mathbf1_a\) selects the balanced output. At fixed \(b\), independence of the rows turns the density of the sums into the convolution in (75).

More formally one can first integrate against a continuous test function of the target marginals, with a compactly supported cutoff in \(b\). The ordinary change-of-variables theorem and Fubini give equality. Both resulting densities are continuous at interior targets, giving the pointwise identity. Removing the cutoff follows from the tail bound below.

### Step 5. Evaluate each convolution by a Fourier sum

Set \(\ell=n+1\). Since the support of the sum of \(n\) simplex vectors is contained in \([0,n]^a\), periodization with period \(\ell\) causes no aliasing at \(\mathbf1_a\).

Define
\[
 \widehat g_{i,\nu,b}(k)=
 \int g_{i,\nu,b}(u)e^{-2\pi i k\cdot u/\ell}\,du,
 \qquad k\in\mathbb Z^a.
\]

Then exactly
\[
 \boxed{
 \bigl(g_1*\cdots*g_n\bigr)(\mathbf1_a)
 =
 \ell^{-a}\sum_{k\in\mathbb Z^a}
 e^{2\pi i k\cdot\mathbf1_a/\ell}
 \prod_{i=1}^n\widehat g_i(k).
 }
 \tag{76}
\]

Equations (74)–(76) use one outer integral of dimension \(a\), and row Fourier transforms each of dimension \(a\). The row integrals are independent factors for fixed \(b,k\).

### Step 6. Explicit certification of all approximations

The Bernstein error is already given by (70).

**Column-shift truncation.** The required shifts obey
\[
 \|b\|_\infty\le2\|z\|_\infty,
\]
as in the proof of (58). Truncating the outer integral in (75) to \([-B,B]^a\) therefore costs at most
\[
 \boxed{
 2s_0NM_F \exp(-B^2/(8\sigma^2)).
 }
 \tag{77}
\]

This bound applies to the entire polynomial sum, including its determinant, by the marginal change of variables. It need not be estimated term by term.

**Fourier truncation.** Every weighted density \(g_i\) is smooth with zero extension across the boundary. Moreover \(\|g_i\|_1\le1\). Parseval and Cauchy–Schwarz give
\[
 \boxed{
 \ell^{-a}
 \sum_{\|k\|_\infty>K}\prod_{i=1}^n|\widehat g_i(k)|
 \le\frac{\ell}{2\pi K}
       \|\nabla g_1\|_2\|g_2\|_2.
 }
 \tag{78}
\]
Use any two row factors here. To verify (78), discard the other factors using \(|\widehat g_i|\le1\), apply Cauchy–Schwarz to the remaining product, and use \(\|k\|_2>K\) in the derivative Parseval bound for the first factor.

The norms in (78) have elementary explicit upper bounds. Let \(\Sigma_*\) be the applicable covariance, let \(\Lambda=\|\Sigma_*\|_{\rm op}\), and write
\[
 W(t)=ne^{2(t+B)}.
\]
For a row monomial of total degree \(d_\nu\), set
\[
\begin{aligned}
 A_0&=\phi_{\Sigma_*}(0)
 \sup_{t\ge0} e^{-t^2/(2\Lambda)}W(t)^{s_0n},\\
 A_1&=\phi_{\Sigma_*}(0)
 \sup_{t\ge0} e^{-t^2/(2\Lambda)}W(t)^{s_0n+1}
 \bigl(d_\nu+2+2\sqrt a\,\|\Sigma_*^{-1}\|_{\rm op}t\bigr).
\end{aligned}
\tag{79}
\]

These one-variable suprema are finite and computable by maximizing a quadratic exponential times an affine function.

To see the bounds, let \(t\) be the Euclidean norm of the Gaussian argument in (72). On the shift box each simplex coordinate has reciprocal at most \(W(t)\). Differentiating (72) then gives the bounds \(A_0\) for the density and \(A_1\) for each first partial derivative. The simplex support volume is at most one. Consequently
\[
 \|g_i\|_2\le A_0,\qquad
 \|\nabla g_i\|_2\le\sqrt a A_1.
\]
It also follows from the Gaussian decay in log coordinates that the zero extensions are continuously differentiable, as used in (78).

Thus a fully explicit Fourier error bound is
\[
 (2B)^a\sum_\nu |C_\nu|
 \frac{\ell\sqrt a}{2\pi K}A_{1,\nu_1}A_{0,\nu_2}.
 \tag{80}
\]

**Remaining finite quadrature.** The bounds (79) control first derivatives in the row variables. Differentiation in a shift coordinate simply inserts a component of \(\Sigma_*^{-1}(\log(u_{1:r}/u_n)-b)\) in the Gaussian density, and is bounded by replacing the affine factor in (79) by \(\|\Sigma_*^{-1}\|_{\rm op}t\). Fourier exponentials add at most \(2\pi K/\ell\) per row derivative. Ordinary interval subdivision or a Lipschitz grid rule therefore bounds the remaining finite integrals to arbitrary prescribed error.

These arguments prove convergence of the construction with an explicit error budget. If an exact series representation is preferred, choose Bernstein degrees \(m_j\) with (70) at most \(2^{-j}\), and telescope the integrals of \(F_{m_j}-F_{m_{j-1}}\). This yields an absolutely convergent series of the lower-dimensional quadratures.

### Endpoint correlations

For \(c=1\) there is just one matrix. For \(c=-1\), use
\[
 P(-z)=P(-\log P(z)),
 \tag{81}
\]
which follows from (55). Hence the two outputs are functions of a single balanced matrix.

For an explicit certified reduction, approximate the second output by
\[
 P\bigl(-\log(\max(p,\delta))\bigr)
\]
entrywise inside the single-matrix polynomial approximation. Choose \(\delta=e^{-4A}/n\). Equation (58) implies that this changes the desired expectation by at most
\[
 4NM_F e^{-A^2/(2\sigma^2)}.
\]
The clipped transformation is Lipschitz in the entrywise \(1\)-norm with constant at most \(\sqrt N/\delta\), by (57). This gives the required modified Bernstein modulus in (70).

Thus the linear-dimensional certified construction includes both endpoint correlations.

---

## 7.3. The special case \(n=2\) has a one-dimensional integral

For \(n=2\), the infinite-iteration case becomes particularly transparent.

Let
\[
 f(t)=\frac1{1+e^{-t}},\qquad
 g=\frac{X_{11}-X_{12}-X_{21}+X_{22}}2\sim N(0,1).
\]

Then
\[
 \boxed{
 P(\sigma X)=
 \begin{pmatrix}
 f(\sigma g)&1-f(\sigma g)\\
 1-f(\sigma g)&f(\sigma g)
 \end{pmatrix},
 \qquad
 J_P(\sigma X)=2f'(\sigma g)D.
 }
 \tag{82}
\]

For example,
\[
 \mathbb E P_{11}^4
 =\frac1{\sqrt{2\pi}}\int_{\mathbb R}
 \frac{e^{-x^2/2}}{(1+e^{-\sigma x})^4}\,dx.
\]

For arbitrary symmetric \(S\),
\[
 \mathbb E[J_P^TSJ_P]
 =4\mathbb E[f'(\sigma g)^2]\,DSD.
\]

The other observables follow in the same fashion. Correlated pairs require just a bivariate normal integral, or a single normal integral for \(c=\pm1\).

This also illustrates why an elementary closed form should not generally be expected. Already the \(2\times2\) case contains logistic-normal moments. I make no claim of an impossibility theorem for elementary closed forms.

---

# 8. Exact checks that can falsify the formulas

These checks use elementary rational numbers or simple special constants. They test different parts of the derivation.

## Check 1. Zero-noise output for arbitrary \(\epsilon\)

For the specified initial exact softmax,
\[
 B(0)_{ij}=\frac1{n(1+\epsilon+\cdots+\epsilon^{2T-1})}.
\]

For \(n=2,T=1,\epsilon=1\), this is \(1/4\).

For \(n=3,T=2,\epsilon=1\), it is \(1/12\).

For \(n=2,T=2,\epsilon=1/2\), it is \(4/15\).

These detect indexing and denominator errors in the iteration convention.

## Check 2. A nonzero-\(\epsilon\) quadratic coefficient

Take \(n=2,T=1,\epsilon=1\), with an exact initial softmax.

The formulas give
\[
 b=\frac14,\qquad
 m_{11}=-\frac1{64},\qquad
 V_{11,11}=\frac5{256}.
\]

Hence
\[
 \boxed{
 \mathbb EB_{11}=\frac14-\frac{\sigma^2}{64}+O(\sigma^4),
 \qquad
 \mathbb EB_{11}^2=\frac1{16}+\frac{3\sigma^2}{256}
 +O(\sigma^4).
 }
\]

An independent calculation uses
\[
 B_{11}=\frac{p_1}{1+p_1+p_2},
 \qquad
 p_j=\tfrac12+\tfrac14(z_{1j}-z_{2j})+O(\|z\|^3).
\]

## Check 3. Exact \(n=2\) entry expansions at infinite iteration

Set \(\epsilon=0\). Equation (82) and
\[
 f(x)=\frac12+\frac x4-\frac{x^3}{48}+O(x^5)
\]
give
\[
 \boxed{
 \mathbb EP_{11}^2
 =\frac14+\frac{\sigma^2}{16}
 -\frac{\sigma^4}{32}+O(\sigma^6).
 }
\]

Also
\[
 \boxed{
 \mathbb EP_{11}^4
 =\frac1{16}+\frac{3\sigma^2}{32}
 -\frac{9\sigma^4}{256}+O(\sigma^6).
 }
\]

For a correlated pair,
\[
 \mathbb EP_{11}(\sigma X)P_{11}(\sigma Y)
 =\frac14+\frac{c\sigma^2}{16}
 -\frac{c\sigma^4}{32}+O(\sigma^6).
\]

The quadratic coefficients hold for every finite \(T\ge2\) as well.

## Check 4. Exact \(n=2\) Jacobian expansions

Take \(S=I,\epsilon=0,T\ge2\), and any coordinate \(\beta\).

Since \(D_{\beta\beta}=1/4\),
\[
 \boxed{
 \mathbb E[J^TJ]
 =\left(\frac14-\frac{\sigma^2}{8}\right)D+O(\sigma^4).
 }
\]

\[
 \boxed{
 \mathbb E\sqrt{(J^TJ)_{\beta\beta}}
 =\frac14-\frac{\sigma^2}{16}+O(\sigma^4).
 }
\]

\[
 \boxed{
 \mathbb E[(J^TJ)_{\beta\beta}^2]
 =\frac1{256}-\frac{\sigma^2}{256}+O(\sigma^4).
 }
\]

For every \(c\),
\[
 \boxed{
 \mathbb E[J(\sigma X)J(\sigma Y)^T]
 =\left(\frac14-\frac{\sigma^2}{8}\right)D+O(\sigma^4).
 }
\]
The absence of \(c\) at quadratic order is a consequence of \(\eta=0\) when \(n=2\).

## Check 5. A genuinely higher-dimensional Jacobian test

Take \(n=3,\epsilon=0,T\ge2,S=I\).

The constants are
\[
 \rho=\frac49,\qquad
 \eta=\frac19,\qquad
 \lambda=-\frac13.
\]

Therefore
\[
 \boxed{
 K=-\frac19D,\qquad
 \sum_iA_iA_i^T=\frac1{81}D.
 }
\]

\[
 \boxed{
 \mathbb E[J(\sigma X)J(\sigma Y)^T]
 =\left(\frac19+\frac{c-6}{81}\sigma^2\right)D
 +O(\sigma^4).
 }
\]

For each coordinate,
\[
 q_0=\frac4{81},\qquad
 h=-\frac{20}{729},\qquad
 v=\frac{16}{59049}.
\]
In particular
\[
 \boxed{
 \mathbb E\sqrt{(J^TJ)_{\beta\beta}}
 =\frac29-\frac7{108}\sigma^2+O(\sigma^4).
 }
\]

This checks the Hessian-variance correction in the square-root formula.

## Check 6. Four covariance classes for \(n=3\)

For \(\epsilon=0\), the coefficient of \(\sigma^2\) in \(\operatorname{Cov}(B_{ij},B_{kl})\) is

| Relative position | Coefficient |
|---|---:|
| Same entry | \(4/81\) |
| Same row, distinct columns | \(-2/81\) |
| Same column, distinct rows | \(-2/81\) |
| Distinct rows and columns | \(1/81\) |

The sum over either complete row or complete column is zero.

## Check 7. Degenerate square-root test

For the rank-one positive semidefinite example in (33),
\[
 \boxed{
 \lim_{\sigma\downarrow0}
 \frac{\mathbb E\sqrt{(J^TSJ)_{11,11}}}{\sigma}
 =\frac1{4\sqrt\pi}.
 }
\]

Any formula predicting a leading quadratic term in this example is false.

---

## Summary of the implementable result

For finite \(T\), compute (14)–(21), substitute into (3)–(13), and evaluate the certified remainder constants using (40)–(44) and (47).

For \(\epsilon=0,T\ge2\), the considerably shorter formulas (23)–(30) suffice.

At infinite iteration the fixed-\(\epsilon\) limit is (54). The exact Gaussian integral (62) is the simplest general-purpose reduction, while (70)–(80) provide a certified alternative using quadratures of dimension linear in \(n\).

The substantive exception to the proposed even Taylor expansion is the square-root observable. Its positivity and behavior at a vanishing zero-noise quadratic form must be handled separately, as in (33)–(35).
## Referee (2026-12-12, separate Opus referee, numerical checks against the executed `torch_ops.sinkhorn`)

Section 1's convention fixed to the executed map: kappa = 1 / (1 + n eps), b0 = 1/n + eps, and the transposition of
the column step. With that, coefficients (3)-(13), recurrences (14)-(21) and the eps = 0 closed forms confirmed to
machine precision. Section 5's remainder bounds are valid but vacuous: constants grow like 2^(r (2T + 1)); at n = 4,
T = 20 they are usable only for sigma ~ 1e-14 (E B) and ~ 1e-21 (Jacobian moments), and even T = 1 needs
sigma <= 0.0023 for E JSJ. Not implemented; the Sinkhorn first step stays refused (P474 asks for a uniform remainder).
