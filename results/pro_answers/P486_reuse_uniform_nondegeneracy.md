# P486 — Uniform nondegeneracy under arbitrary matrix reuse

**PROVED.** Corollary 2*(2) holds in the stated moment-free, no-zero-pivot setting. In fact, positivity of all the pivots at **one** width profile suffices.

The proof uses a common density minorant and a fixed, finite-dimensional Gram matrix. It requires neither compactness of the realizable profiles nor continuity of the gates.

There is one correction to the stated hat representation. Under reuse, the Gaussian hats can be correlated. Their **innovations** are independent Gaussians with variances \(q_j\). The distinction matters when bounding the conditional means.

## 1. Statement and exact structural hypothesis

Number the instructions \(0,\ldots,K-1\). Write \(e(j)\) for the matrix and orientation of instruction \(j\), corresponding to `cls` in the formalisation.

Define
\[
I_k=\{a<k:e(a)=e(k)\},
\qquad
J_k=I_k\cup\{k\}.
\]

For \(a\le k\), lift the gate of instruction \(a\) to a function on the row space \(E_k=\mathbb R^k\) by
\[
g_a^{[k]}(z)=g_a(z_{<a}).
\]

The declared coordinate restrictions are understood in this definition. All these functions are fixed independently of the width profile.

Let
\[
F_k(z)=\bigl(g_a^{[k]}(z)\bigr)_{a\in J_k},
\qquad
\eta_k=N(0,I_k^{\mathrm{mat}}),
\]
where \(I_k^{\mathrm{mat}}\) denotes the \(k\)-dimensional identity matrix. In dimension zero, \(\eta_0\) is the point mass on the unique empty row.

Define the reference Gram matrix
\[
H_k=\int_{E_k}F_k(z)F_k(z)^\top\,d\eta_k(z).
\]

All its entries are finite by polynomial growth.

### Structural hypothesis (LI)

For every \(k<K\),
\[
\boxed{H_k\text{ is positive definite}.}
\tag{LI}
\]

Equivalently, for every \(k<K\),
\[
g_k^{[k]}\notin
\operatorname{span}\{g_a^{[k]}:a\in I_k\}
\quad\text{modulo Lebesgue-a.e. equality}.
\tag{1}
\]

The equivalence here concerns the collection of conditions over the entire prefix.

This is a condition on the gates, their declared reads and the matrix reuse pattern alone. It can also be expressed as the finite collection of tests
\[
\det H_k>0,\qquad k<K.
\]

For arbitrary Borel gates this is a mathematical certificate, without any claim that evaluating these integrals is algorithmically decidable.

### Theorem 1

Suppose the program satisfies the moment-free reusable hypotheses of the question. Then the following are equivalent.

1. (LI) holds.
2. There exists a positive width profile at which every pivot before \(K\) is positive.
3. At every positive width profile, every pivot before \(K\) is positive.

Under these equivalent hypotheses, for every finite \(R\) there is an explicitly specified number
\[
\ell(U,K,R)>0
\]
such that
\[
\boxed{
q_k(n)\ge\ell(U,K,R)
\quad(n\in D_R,\ k<K).
}
\tag{2}
\]

Every nonempty retained population Gram block on the prefix also satisfies
\[
\boxed{
G(n)\succeq\ell(U,K,R)I.
}
\tag{3}
\]

In particular, if \(D_R\ne\varnothing\), positivity of every pivot at every profile in \(D_R\) is equivalent to (LI).

The explicit recursion for \(\ell\) is given in §6.

---

## 2. Regression and the variational characterization

Write \(\nu_{n,k}\) for `lawAt U n k`.

### Lemma 2.1 — Prefix consistency

For \(j\le k\),
\[
(\operatorname{pr}_{<j})_*\nu_{n,k}=\nu_{n,j}.
\tag{4}
\]

**Proof.**

Each population transition appends one coordinate while preserving the entire earlier row. Consequently projection of the transition output onto the old coordinates gives the input law.

Iterating this identity from \(k\) down to \(j\) proves (4). ∎

In particular, old gate inner products do not change when computed at a later prefix.

### Lemma 2.2 — Retained indices on a positive prefix

If \(q_j(n)>0\) for every \(j<k\), the retained earlier inputs for the regression at \(k\) are exactly \(I_k\).

**Proof.**

The retained inputs of an orientation are the earlier inputs of that orientation with nonzero chronological Gram–Schmidt pivot.

By (4), their chronological Gram entries agree with the entries at the stages at which their pivots were computed. Hence the squared diagonal Gram–Schmidt entry of \(j\) is \(q_j(n)\). All these entries are positive by hypothesis. ∎

This is also the content of `mem_keep_iff_positive` in the [frozen population formalisation](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/BorelFeedback/VarDim/FrozenMoments.lean#L134-L158).

### Lemma 2.3 — Variational pivot

Let \(\nu\) be a probability measure, \(X=(X_a)_{a\in I}\) a finite family in \(L^2(\nu)\), and \(Y\in L^2(\nu)\). Suppose
\[
G=\int XX^\top\,d\nu
\]
is positive definite.

Put
\[
b=\int XY\,d\nu,\qquad c=G^{-1}b,
\qquad
q=\int(Y-c^\top X)^2\,d\nu.
\]

Then for every \(v\in\mathbb R^I\),
\[
\int(Y-v^\top X)^2\,d\nu
=q+(v-c)^\top G(v-c).
\tag{5}
\]

Consequently
\[
\boxed{
q=\min_{v\in\mathbb R^I}\int(Y-v^\top X)^2\,d\nu.
}
\tag{6}
\]

Moreover,
\[
q=0
\iff
Y\in\operatorname{span}\{X_a:a\in I\}
\quad\nu\text{-a.e.}
\tag{7}
\]

**Proof.**

The normal equations give
\[
\int X(Y-c^\top X)\,d\nu=b-Gc=0.
\]

Writing
\[
Y-v^\top X=(Y-c^\top X)-(v-c)^\top X
\]
and expanding the square proves (5). Positive definiteness gives (6).

If \(q=0\), its nonnegative integrand vanishes almost everywhere. Conversely, an almost-everywhere representation gives a trial vector with objective zero in (6).

The empty family is covered by taking the regression sum to be zero. ∎

Apply this lemma with
\[
X=(g_a^{[k]})_{a\in I_k},\qquad Y=g_k^{[k]},
\qquad \nu=\nu_{n,k}.
\]

Thus the answer to Q2(a) is exactly
\[
\boxed{
q_k(n)=
\min_v
\int\left(g_k^{[k]}-\sum_{a\in I_k}v_ag_a^{[k]}\right)^2
d\nu_{n,k}.
}
\tag{8}
\]

The Yang shift affects the measure \(\nu_{n,k}\). It introduces no additional terms into this variational problem. This agrees with the definitions of `cStar`, `resStar` and `qStar` in the [population recursion](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/Programs/Measurable/Limit.lean#L45-L75).

For the quantitative lower bound, even the minimization identity is more than necessary. We will bound the objective simultaneously for **all** coefficient vectors.

---

## 3. The triangular row law

### 3.1. Correction concerning the hats

The formalised `hatLaw` is \(N(0,LL^\top)\). Its conditional recursion is
\[
\widehat Z_t
=\sum_{a<t}c_{t,a}(n)\widehat Z_a+\varepsilon_t,
\qquad
\varepsilon_t\sim N(0,q_t(n)),
\tag{9}
\]
where the \(\varepsilon_t\) are independent.

Here and below coefficients are extended by zero outside their corresponding retained blocks.

The row map is
\[
Z_t=\widehat Z_t+r_{t,n}(Z_{<t}),
\]
where
\[
r_{t,n}(z)=\sum_{s<t}L_{t,s}(n)g_s^{[t]}(z),
\qquad
L_{t,s}(n)=
\begin{cases}
\gamma_t(n)\kappa_{t,s}(n),&s\text{ opposite to }t,\\
0,&\text{otherwise}.
\end{cases}
\tag{10}
\]

These are precisely the representations in [`Hat.lean`](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/Hat.lean#L41-L66) and its [`hat_kernel` theorem](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/Hat.lean#L502-L531).

**Counterexample to independence of the hats.** First produce a standard Gaussian coordinate \(Z\) using a fresh matrix. Use another matrix \(A\) twice in the same orientation, with inputs \(1\) and \(1+Z\).

The population Gram matrix of the two inputs is
\[
\begin{pmatrix}1&1\\1&2\end{pmatrix}.
\]

Both chronological pivots are one, but the two hats have covariance one. The second hat is the first hat plus an independent standard Gaussian innovation.

### Lemma 3.1 — Elimination of the hats

Define
\[
m_{t,n}(z)
=
r_{t,n}(z)+
\sum_{a<t}c_{t,a}(n)
\bigl(z_a-r_{a,n}(z_{<a})\bigr).
\tag{11}
\]

Then the population row recursion is
\[
\boxed{
Z_t=m_{t,n}(Z_{<t})+\varepsilon_t.
}
\tag{12}
\]

Each \(m_{t,n}\) is Borel.

**Proof.**

The preceding hats can be recovered from the preceding rows by
\[
\widehat Z_a=Z_a-r_{a,n}(Z_{<a}).
\]

Substitute this identity into (9), then use (10). This proves (12).

Every summand in (11) is Borel by the assumptions on the gates. The coefficients are deterministic population quantities at a fixed profile. ∎

This formulation is useful because it expresses the conditional mean directly in terms of the observed row coordinates.

### Lemma 3.2 — Borel triangular translations preserve Lebesgue measure

Let \(m_t:\mathbb R^t\to\mathbb R\) be finite Borel functions. Define \(T:\mathbb R^k\to\mathbb R^k\) recursively by
\[
T(x)_t=x_t+m_t(T(x)_{<t}).
\]

Then \(T\) is a Borel bijection with Borel inverse
\[
S(z)_t=z_t-m_t(z_{<t}).
\tag{13}
\]

Furthermore,
\[
T_*\lambda_k=\lambda_k,
\tag{14}
\]
where \(\lambda_k\) is Lebesgue measure.

**Proof.**

Induction on the coordinates gives measurability of \(T\) and verifies both inverse identities.

For measure preservation, induct on \(k\). Dimension zero is immediate.

Write \(T_k\) for the map on the first \(k\) coordinates. For any nonnegative Borel \(f\) on \(\mathbb R^{k+1}\), Tonelli and one-dimensional translation invariance give
\[
\begin{aligned}
&\int f(T_{k+1}(x,u))\,dx\,du\\
&=\int_{\mathbb R^k}\int_{\mathbb R}
 f(T_k(x),u+m_k(T_k(x)))\,du\,dx\\
&=\int_{\mathbb R^k}\int_{\mathbb R}
 f(T_k(x),y)\,dy\,dx\\
&=\int_{\mathbb R^k}\int_{\mathbb R}
 f(z,y)\,dy\,dz.
\end{aligned}
\]

The final equality is the induction hypothesis applied to the nonnegative Borel function
\[
z\longmapsto\int f(z,y)\,dy.
\]

Taking indicators proves (14). ∎

No differentiability, continuity or Jacobian theorem is needed.

### Lemma 3.3 — Exact density and equivalence

Suppose \(q_t(n)>0\) for \(t<k\). Then \(\nu_{n,k}\) has the everywhere strictly positive Borel density
\[
\boxed{
p_{n,k}(z)=
\prod_{t<k}
\frac{1}{\sqrt{2\pi q_t(n)}}
\exp\left(
-\frac{(z_t-m_{t,n}(z_{<t}))^2}{2q_t(n)}
\right).
}
\tag{15}
\]

Consequently
\[
\nu_{n,k}\sim\lambda_k\sim\eta_k.
\tag{16}
\]

**Proof.**

The innovation vector in (12) has product Gaussian density
\[
p_\varepsilon(x)=
\prod_{t<k}(2\pi q_t(n))^{-1/2}
                  \exp(-x_t^2/(2q_t(n))).
\]

For every nonnegative Borel \(f\), Lemma 3.2 gives
\[
\begin{aligned}
\int f\,d\nu_{n,k}
&=\int f(T(x))p_\varepsilon(x)\,dx\\
&=\int f(z)p_\varepsilon(S(z))\,dz.
\end{aligned}
\]

Substitution of (13) proves (15).

All factors are finite and strictly positive. A measure with an everywhere positive density has exactly the same null sets as its reference measure. The standard Gaussian also has an everywhere positive Lebesgue density. ∎

Alternatively, the density formula follows by induction over the Gaussian kernels. This second proof is particularly convenient for Lean.

**Answer to Q2(b).** Borel triangular translations suffice. The same argument applies at any limiting effective parameter tuple for which the innovation variances are strictly positive. Establishing that strict positivity inductively is essential.

---

## 4. Ratio independence of the positivity condition

### Lemma 4.1 — Transfer of Gram kernels

Let \(\mu,\nu\) be equivalent measures, and let \(F\) be a finite vector of measurable functions square-integrable under both measures. Then
\[
\ker\left(\int FF^\top\,d\mu\right)
=
\ker\left(\int FF^\top\,d\nu\right).
\tag{17}
\]

**Proof.**

For every coefficient vector \(v\),
\[
v^\top\left(\int FF^\top\,d\mu\right)v
=\int(v^\top F)^2\,d\mu.
\]

The right-hand side is zero precisely when \(v^\top F=0\) almost everywhere under \(\mu\). Equivalence transfers that statement to \(\nu\).

For a positive semidefinite matrix \(G\), \(v^\top Gv=0\) is equivalent to \(Gv=0\). In the Gram case this also follows directly by integrating \(F(v^\top F)\). ∎

### Proposition 4.2 — Equivalence of the three hypotheses in Theorem 1

**Proof.**

Suppose (LI) holds. Fix an arbitrary positive profile \(n\).

Induct on \(k\), assuming every earlier pivot is positive.

By Lemma 3.3,
\[
\nu_{n,k}\sim\eta_k.
\]

By Lemma 4.1 and (LI),
\[
\int F_kF_k^\top\,d\nu_{n,k}
\]
is positive definite.

Lemma 2.2 identifies the retained set with \(I_k\). Applying the Gram quadratic form to the nonzero vector
\[
(-c_k(n),1)
\]
gives \(q_k(n)>0\).

This proves positivity at every profile.

Conversely, suppose every pivot is positive at one profile \(n_0\). Fix \(k<K\). If \(H_k\) were singular, there would exist a nonzero vector \(v\) with
\[
\sum_{a\in J_k}v_ag_a^{[k]}=0
\quad\eta_k\text{-a.e.}
\]

Let \(j\) be the largest index with \(v_j\ne0\). Every function in this relation depends only on the first \(j\) coordinates. Projecting the standard Gaussian onto those coordinates gives
\[
g_j^{[j]}
=-\sum_{\substack{a\in J_k\\a<j}}
 \frac{v_a}{v_j}g_a^{[j]}
\quad\eta_j\text{-a.e.}
\]

Earlier pivots at \(n_0\) are positive. Lemma 3.3 transfers this relation to \(\nu_{n_0,j}\). Every index on the right is an earlier retained input of the same orientation.

Lemma 2.3 now gives \(q_j(n_0)=0\), a contradiction.

Thus (LI) follows. The implication from positivity at every profile to positivity at one profile is immediate. ∎

The same largest-index argument proves the equivalence between (LI) and (1).

In particular, if (LI) first fails at instruction \(k\), then all earlier pivots are positive at every profile and \(q_k\) is zero at every profile.

This is the precise ratio-independence statement needed here.

---

## 5. A quantitative Gram minorant

There are two convenient versions. The first gives the shortest Lean proof. The second makes the dependence on the transition bounds explicit using gates and a fixed ball.

### Lemma 5.1 — Common measure below a family

Let \((\mu_i)_{i\in\mathcal I}\) be probability measures on a row space. Suppose
\[
\beta\le\mu_i\quad\text{for all }i,
\qquad
\beta\sim\eta,
\]
where \(\eta\) is a reference measure.

Let \(F\) be a finite nonempty vector of functions square-integrable under every \(\mu_i\) and under \(\beta\), and suppose its entries are linearly independent modulo \(\eta\)-almost-everywhere equality.

Then
\[
G_\beta=\int FF^\top\,d\beta
\]
is positive definite, and
\[
\boxed{
\int(v^\top F)^2\,d\mu_i
\ge
\frac{\|v\|_2^2}{\operatorname{tr}(G_\beta^{-1})}
}
\tag{18}
\]
for every \(i,v\).

**Proof.**

Independence and equivalence imply positive definiteness by Lemma 4.1.

For each coordinate \(a\), define the dual function
\[
D_a=\sum_b(G_\beta^{-1})_{ab}F_b.
\]

Matrix multiplication gives
\[
\int D_aF_b\,d\beta=\mathbf1_{\{a=b\}},
\qquad
\int D_a^2\,d\beta=(G_\beta^{-1})_{aa}.
\]

Consequently, by Cauchy–Schwarz,
\[
v_a^2
=\left(\int D_a(v^\top F)\,d\beta\right)^2
\le
(G_\beta^{-1})_{aa}
\int(v^\top F)^2\,d\beta.
\]

Sum over \(a\) and use \(\beta\le\mu_i\). This proves (18). ∎

In particular, taking \(v=(-c,1)\) gives a lower bound independent of the size of \(c\).

This removes the need for any compactness argument over the regression coefficients.

### Lemma 5.2 — A fixed ball captures a definite Gram floor

Let
\[
H=\int FF^\top\,d\eta
\]
be positive definite, with \(F\) polynomially bounded and \(\eta\) standard Gaussian.

Define the fixed gate constants
\[
\alpha=\frac1{\operatorname{tr}(H^{-1})},
\qquad
E=\int\|z\|_\infty^2\|F(z)\|_2^2\,d\eta(z),
\]
and
\[
T=\sqrt{1+\frac{2E}{\alpha}}.
\tag{19}
\]

Then \(0<\alpha<\infty\), \(T\ge1\), and
\[
\boxed{
\int_{\|z\|_\infty\le T}(v^\top F(z))^2\,d\eta(z)
\ge\frac{\alpha}{2}\|v\|_2^2.
}
\tag{20}
\]

**Proof.**

Lemma 5.1 with \(\beta=\mu=\eta\) gives the unrestricted lower bound \(\alpha\|v\|_2^2\).

On the complement of the ball,
\[
(v^\top F(z))^2
\le\|v\|_2^2\|F(z)\|_2^2,
\qquad
1\le\frac{\|z\|_\infty^2}{T^2}.
\]

Therefore
\[
\int_{\|z\|_\infty>T}
(v^\top F(z))^2\,d\eta
\le\frac{E}{T^2}\|v\|_2^2
\le\frac{\alpha}{2}\|v\|_2^2.
\]

Subtract this from the unrestricted lower bound. Polynomial growth ensures that \(E\) is finite. ∎

Importantly, the radius \(T\) uses only the gates. It is independent of every population quantity and every profile.

### Lemma 5.3 — Minorant for bounded triangular channels

Fix \(k\), and suppose a family of triangular Gaussian row laws satisfies
\[
0<\delta\le q_t(n)\le B,\qquad t<k,
\tag{21}
\]
and
\[
|m_{t,n}(u)|\le M(1+\|u\|_\infty)^d,
\qquad d\ge1.
\tag{22}
\]

Assume \(B\ge1\).

Then a common positive Lebesgue density minorant is
\[
h(z)=
\prod_{t<k}
\frac1{\sqrt{2\pi B}}
\exp\left(
-\frac{\bigl(|z_t|+M(1+\|z_{<t}\|_\infty)^d\bigr)^2}
{2\delta}
\right).
\tag{23}
\]

Moreover, with \(J=1+M\),
\[
\boxed{
d\nu_{n,k}(z)
\ge
B^{-k/2}
\exp\left(
-\frac{kJ^2(1+\|z\|_\infty)^{2d}}{2\delta}
\right)d\eta_k(z).
}
\tag{24}
\]

**Proof.**

For each Gaussian factor in (15),
\[
\frac1{\sqrt{2\pi q_t(n)}}\ge\frac1{\sqrt{2\pi B}},
\]
and
\[
\frac{(z_t-m_{t,n})^2}{q_t(n)}
\le
\frac{\bigl(|z_t|+M(1+\|z_{<t}\|_\infty)^d\bigr)^2}{\delta}.
\]

Multiplication proves domination by (23).

Since \(d\ge1\),
\[
|z_t|+M(1+\|z_{<t}\|_\infty)^d
\le J(1+\|z\|_\infty)^d.
\]

It follows that
\[
p_{n,k}(z)\ge
(2\pi B)^{-k/2}
\exp\left(-\frac{kJ^2(1+\|z\|_\infty)^{2d}}{2\delta}\right).
\]

The standard Gaussian density is at most \((2\pi)^{-k/2}\). Dividing by its strictly positive density proves (24). ∎

### Corollary 5.4 — Explicit residual and Gram floor

Under the hypotheses of Lemmas 5.2 and 5.3, with \(F=F_k\), define
\[
\boxed{
b_k=
\frac{\alpha_k}{2}B^{-k/2}
\exp\left(
-\frac{kJ^2(1+T_k)^{2d}}{2\delta}
\right).
}
\tag{25}
\]

Then
\[
\int F_kF_k^\top\,d\nu_{n,k}\succeq b_k I,
\qquad q_k(n)\ge b_k.
\tag{26}
\]

**Proof.**

Restrict the nonnegative integral of \((v^\top F_k)^2\) to the ball of radius \(T_k\). On that ball, (24) bounds the density ratio below by
\[
B^{-k/2}\exp\left(
-\frac{kJ^2(1+T_k)^{2d}}{2\delta}
\right).
\]

Apply (20) to the remaining Gaussian integral. This gives
\[
\int(v^\top F_k)^2\,d\nu_{n,k}
\ge b_k\|v\|_2^2.
\]

For \(v=(-c_k(n),1)\), its squared norm is at least one, and the integral equals \(q_k(n)\). ∎

---

## 6. Closing the induction on the Dyck region

This is the step that avoids circular use of Corollary 2*(1).

Choose common gate bounds \(A\ge1\) and integer \(d\ge1\) such that
\[
|g_a(u)|\le A(1+\|u\|_\infty)^d
\qquad(a<K).
\tag{27}
\]

For \(k\le K\), define
\[
N_k=\sum_{j<k}\sum_{t<j}
\#\{\text{refocusing trees from }t\text{ closing at }j\}.
\]

Use
\[
\Lambda_{k,R}=1+N_k\max(R,0).
\tag{28}
\]

The prefix refocusing mass satisfies
\[
\Lambda_k(n)\le\Lambda_{k,R}\qquad(n\in D_R).
\]

Indeed, expand every refocusing sum into its constituent monomials and bound each by \(\max(R,0)\).

### Lemma 6.1 — Prefix-local coefficient bounds

There is a polynomial \(P_k:[1,\infty)\to[1,\infty)\) with nonnegative coefficients, fixed by the program and the prefix, such that if
\[
q_j(n)>0\quad(j<k),
\qquad
\frac{\Lambda_k(n)}{\pi_k(n)}\le x,
\]
then for every \(t<k\),
\[
\begin{aligned}
q_t(n)&\le P_k(x),\\
\sum_{a<t}|c_{t,a}(n)|&\le P_k(x),\\
\sum_{s<t}|L_{t,s}(n)|&\le P_k(x).
\end{aligned}
\tag{29}
\]

Here
\[
\pi_k(n)=\min\bigl(\{1\}\cup\{q_j(n):j<k\}\bigr)
\]
on the positive prefix.

**Proof.**

Apply the given Corollary 2*(1) to the prefix of length \(k\), choosing the size of that prefix for \(\rho\).

Collect its finitely many bounds \(B_r x^{c_r}\) for the quantities in (29). One can take
\[
P_k(x)=1+\sum_r B_r x^{c_r}.
\tag{30}
\]

For \(k=0\), take \(P_0=1\). ∎

This use of the earlier result is justified by the actual [`reuse_population` theorem](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/Reuse.lean#L349-L362). Its size hypothesis is specifically `size U k`, and its positivity hypothesis concerns \(j<k\). Its `HatCtl` conclusion includes the pivot, regression coefficient sum and Yang-link sum separately.

**In particular, the bound in (29) involves no inverse of the current pivot \(q_k\).**

Also, an individual edge ratio \(\gamma_t\) need not be bounded on \(D_R\). The required bound is on the effective link \(L_{t,s}=\gamma_t\kappa_{t,s}\).

### Lemma 6.2 — Uniform conditional-mean envelope

Under (29), with \(B=P_k(x)\),
\[
|m_{t,n}(z)|\le
\bigl(AB+B(1+AB)\bigr)(1+\|z\|_\infty)^d
\qquad(t<k).
\tag{31}
\]

**Proof.**

Put \(W=1+\|z\|_\infty\).

By (10), (27) and (29),
\[
|r_{t,n}(z)|\le ABW^d.
\]

For an earlier coordinate \(a<t\),
\[
|z_a-r_{a,n}(z_{<a})|
\le W+ABW^d
\le(1+AB)W^d.
\]

Using (11),
\[
\begin{aligned}
|m_{t,n}(z)|
&\le ABW^d+
\sum_{a<t}|c_{t,a}(n)|(1+AB)W^d\\
&\le\bigl(AB+B(1+AB)\bigr)W^d.
\end{aligned}
\]

This proves (31). ∎

### The explicit recursion

Precompute, for every \(k<K\),
\[
\begin{aligned}
H_k&=\int F_kF_k^\top\,d\eta_k,\\
\alpha_k&=\frac1{\operatorname{tr}(H_k^{-1})},\\
E_k^{\mathrm{tail}}&=
\int\|z\|_\infty^2\|F_k(z)\|_2^2\,d\eta_k(z),\\
T_k&=\sqrt{1+2E_k^{\mathrm{tail}}/\alpha_k}.
\end{aligned}
\tag{32}
\]

These are finite program constants, with \(\alpha_k>0\) by (LI).

Start with
\[
\delta_0=1.
\]

For \(k=0,\ldots,K-1\), define successively
\[
\begin{aligned}
\rho_k&=\frac{\Lambda_{k,R}}{\delta_k},\\
B_k&=P_k(\rho_k),\\
J_k^{\mathrm{bd}}&=(1+B_k)(1+AB_k),\\
b_k&=
\frac{\alpha_k}{2}B_k^{-k/2}
\exp\left(
-\frac{k(J_k^{\mathrm{bd}})^2(1+T_k)^{2d}}{2\delta_k}
\right),\\
\delta_{k+1}&=\min(\delta_k,b_k).
\end{aligned}
\tag{33}
\]

The requested answer to Q3 is
\[
\boxed{\ell(U,K,R)=\delta_K.}
\tag{34}
\]

The polynomials \(P_k\) are exactly the coefficient-bound data supplied by Corollary 2*(1). Everything else in (32)–(34) is given by explicit arithmetic operations or fixed Gaussian integrals of the gates.

### Proposition 6.3 — Correctness of the recursion

For every \(k\le K\),
\[
0<\delta_k\le1
\tag{35}
\]
and, simultaneously for every \(n\in D_R\),
\[
q_j(n)\ge\delta_k\qquad(j<k).
\tag{36}
\]

Moreover, for every \(j<k\),
\[
\int F_jF_j^\top\,d\nu_{n,j}\succeq\delta_k I.
\tag{37}
\]

**Proof.**

Induct on \(k\).

At \(k=0\), (35) follows from \(\delta_0=1\), and the remaining assertions are vacuous.

Suppose the assertions hold at \(k<K\).

By the induction hypothesis,
\[
\pi_k(n)\ge\delta_k.
\]

Consequently,
\[
\frac{\Lambda_k(n)}{\pi_k(n)}
\le\frac{\Lambda_{k,R}}{\delta_k}
=\rho_k.
\]

Lemma 6.1 gives the bounds (29) with \(B=B_k\), and Lemma 6.2 gives (22) with
\[
M=AB_k+B_k(1+AB_k).
\]

In particular,
\[
1+M=(1+B_k)(1+AB_k)=J_k^{\mathrm{bd}}.
\]

The variance lower bounds in Lemma 5.3 hold with \(\delta=\delta_k\) by the induction hypothesis. The variance upper bounds hold by Lemma 6.1.

Corollary 5.4 therefore gives
\[
q_k(n)\ge b_k,\qquad
\int F_kF_k^\top\,d\nu_{n,k}\succeq b_kI.
\]

All the factors defining \(b_k\) are strictly positive. Hence
\[
0<\delta_{k+1}=\min(\delta_k,b_k)\le1.
\]

The earlier lower bounds persist because \(\delta_{k+1}\le\delta_k\), and the two new lower bounds persist because \(\delta_{k+1}\le b_k\).

This completes the induction. ∎

### Corollary 6.4 — All retained Gram blocks

Let \(S\) be any nonempty retained block of one orientation at any prefix, and put \(j=\max S\).

Then \(S\subseteq J_j\). By prefix consistency its Gram matrix is the corresponding principal submatrix of
\[
\int F_jF_j^\top\,d\nu_{n,j}.
\]

For \(v\in\mathbb R^S\), extend \(v\) by zero on \(J_j\setminus S\). Applying (37) to the extension gives
\[
v^\top G_S(n)v\ge\delta_K\|v\|_2^2.
\]

Thus
\[
\lambda_{\min}(G_S(n))\ge\delta_K,
\qquad
\|G_S(n)^{-1}\|_{\mathrm{op}}\le\delta_K^{-1}.
\]

This applies to retained same-orientation and opposite-orientation input blocks. Empty blocks require no inverse bound. ∎

This proves Theorem 1 and resolves Q1 and Q3.

---

## 7. Continuity at unrealized parameter limits

The preceding proof already establishes uniform nondegeneracy without continuity. The following result also validates the compactness argument once its missing steps are supplied.

Use the effective parameters
\[
\theta=\bigl((q_t)_{t<k},(c_{t,a})_{a<t<k},
                         (L_{t,s})_{s<t<k}\bigr).
\]

Define a row law \(\nu_\theta\) by (11)–(12), even when \(\theta\) does not arise from any profile.

### Lemma 7.1 — Continuity of polynomial-growth expectations

Fix \(0<\delta\le1\) and \(B\ge1\). Consider the parameter set satisfying
\[
\delta\le q_t\le B,\qquad
\sum_a|c_{t,a}|\le B,\qquad
\sum_s|L_{t,s}|\le B.
\tag{38}
\]

For every fixed polynomially bounded Borel \(f\), the map
\[
\theta\longmapsto\int f\,d\nu_\theta
\tag{39}
\]
is continuous, and indeed Lipschitz on this parameter set.

**Proof.**

For fixed row \(z\), every gate value occurring in (11) is a fixed real number. Hence \(m_{t,\theta}(z_{<t})\) is a polynomial in the coefficients \(c,L\). In particular, the density (15) is pointwise continuous in \(\theta\).

We give a quantitative argument to handle the unbounded test.

Let
\[
W(z)=1+\|z\|_\infty,\qquad
J=(1+B)(1+AB).
\]

The proof of Lemma 6.2 gives
\[
|z_t-m_{t,\theta}(z_{<t})|\le JW(z)^d.
\tag{40}
\]

For two parameter tuples define \(\Delta\) as the maximum over steps of the absolute variance difference and the two \(\ell^1\) coefficient differences.

The shift difference satisfies
\[
|r_{t,\theta}(z)-r_{t,\theta'}(z)|
\le A\Delta W(z)^d.
\]

Expanding the regression difference in (11) and applying the triangle inequality gives
\[
|m_{t,\theta}-m_{t,\theta'}|
\le D\Delta W(z)^d,
\qquad D=1+A+2AB.
\tag{41}
\]

For the logarithms of the Gaussian factors, use
\[
|\log q-\log q'|\le\frac{|q-q'|}{\delta},
\qquad
|q^{-1}-(q')^{-1}|\le\frac{|q-q'|}{\delta^2}.
\]

Together with (40)–(41), these yield
\[
|\log p_\theta(z)-\log p_{\theta'}(z)|
\le L\Delta W(z)^{2d},
\tag{42}
\]
where
\[
L=k\left(\frac1{2\delta}+
\frac{JD}{\delta}+\frac{J^2}{2\delta^2}\right).
\]

Since
\[
|e^u-e^v|\le(e^u+e^v)|u-v|,
\]
we obtain
\[
|p_\theta-p_{\theta'}|
\le L\Delta W^{2d}(p_\theta+p_{\theta'}).
\tag{43}
\]

It remains to bound moments uniformly over the entire parameter set, including unrealized tuples.

Define
\[
\mathcal M_0(p)=1,
\]
and recursively
\[
\mathcal M_{t+1}(p)
=(J+\sqrt B)^p
\mathbb E(1+|\xi|)^p\,\mathcal M_t(dp),
\qquad \xi\sim N(0,1).
\tag{44}
\]

From the Gaussian recursion and the mean envelope,
\[
1+\|(z,m_{t,\theta}(z)+\sqrt{q_t}\xi)\|_\infty
\le (J+\sqrt B)W(z)^d(1+|\xi|).
\]

Independence of the fresh innovation establishes
\[
\int W^p\,d\nu_\theta\le\mathcal M_k(p)
\]
by induction.

Finally, if \(|f|\le C W^p\), integrate (43) to obtain
\[
\boxed{
\left|\int f\,d\nu_\theta-\int f\,d\nu_{\theta'}\right|
\le
2CL\mathcal M_k(p+2d)\Delta.
}
\tag{45}
\]

This proves the assertion. ∎

The argument works for discontinuous gates because it evaluates each gate at a fixed observed row coordinate when comparing densities.

### Lemma 7.2 — Continuity and positivity of the limit pivot

Suppose (LI) holds and \(\theta\) varies over (38).

Define
\[
Q_k(\theta)=
\min_v\int
\left(g_k^{[k]}-\sum_{a\in I_k}v_ag_a^{[k]}\right)^2
d\nu_\theta.
\]

Then \(Q_k\) is continuous and uniformly strictly positive on (38).

**Proof.**

Every entry of the augmented Gram matrix
\[
G_k(\theta)=\int F_kF_k^\top\,d\nu_\theta
\]
is continuous by Lemma 7.1, applied to the products of gates.

Corollary 5.4 applies to every tuple in (38), with the same constants. It gives
\[
G_k(\theta)\succeq b_kI
\]
for a common \(b_k>0\).

Write the augmented Gram in blocks as
\[
G_k(\theta)=
\begin{pmatrix}
C(\theta)&b(\theta)\\
b(\theta)^\top&s(\theta)
\end{pmatrix}.
\]

When the earlier block is nonempty, Lemma 2.3 gives
\[
Q_k(\theta)
=s(\theta)-b(\theta)^\top C(\theta)^{-1}b(\theta).
\tag{46}
\]

The identity
\[
C^{-1}-(C')^{-1}=C^{-1}(C'-C)(C')^{-1}
\]
and the common inverse bound \(b_k^{-1}\) give continuity of the inverse on this family. Thus (46) is continuous.

For an empty earlier block, \(Q_k=s\) is continuous directly.

For positivity, apply the common Gram floor to \((-v,1)\) and take the infimum over \(v\). This gives \(Q_k(\theta)\ge b_k\). ∎

### Consequence for Q1

Suppose \(n_h\in D_R\) and its effective prefix parameters converge to \(\theta_*\).

The estimates of §6 place the entire sequence in a set (38), with fixed positive lower variance bounds. Since these inequalities are closed, \(\theta_*\) satisfies them too.

Hence
\[
\lim_{h\to\infty}q_k(n_h)
=Q_k(\theta_*)
\ge b_k>0.
\tag{47}
\]

There is no requirement that \(\theta_*\) be realized by a width profile.

If the full tuple \((q,c,\kappa,\gamma)\) has a finite limit, its effective tuple also converges because the links are products \(\gamma\kappa\). For general sequences it is preferable to retain the links directly, since raw edge ratios can be unbounded.

This supplies the missing justification for the original compactness sketch.

---

## 8. What fails under weaker hypotheses

### 8.1. Pointwise positivity and bounded parameters alone

**REFUTED as an abstract principle.**

Take
\[
Z_h=h^{-1}\xi,\qquad \xi\sim N(0,1),
\qquad g(z)=z.
\]

Every variance parameter lies in \((0,1]\), and
\[
\mathbb E g(Z_h)^2=h^{-2}>0
\]
at every \(h\), but the infimum is zero.

The limiting row law is singular.

This example lies outside the fixed moment-free program induction because it supplies a width-dependent first variance without generating it from fixed earlier gates. The induction in §6 rules out precisely this mechanism.

### 8.2. Nonzero individual gates

**REFUTED under matrix reuse.**

Use the same matrix twice in the same orientation, both times with constant input gate \(1\).

Both gates are everywhere nonzero, but
\[
q_0=1,\qquad q_1=\min_c(1-c)^2=0.
\]

The correct condition is independence modulo the earlier same-orientation span.

### 8.3. An inverse-polynomial floor in \(R\)

**REFUTED in general, even for simple usage.**

Consider the three instructions
\[
\begin{aligned}
z_0&=A\mathbf1_m/\sqrt m,\\
z_1&=A^\top z_0/\sqrt N,\\
z_2&=B\mathbf1_{\{z_1<0\}}/\sqrt m,
\end{aligned}
\]
where \(A\) is \(N\times m\) and \(B\) is a fresh matrix with fan-in \(m\).

Set \(N=t^2m\), with \(t\) a positive integer.

The first gate is constant, giving \(q_0=1\). The second gate is the identity applied to the first coordinate, giving \(q_1=1\). Its opposite-use coefficient is one before multiplication by the Convention II ratio
\[
\gamma_1=\sqrt{N/m}=t.
\]

Thus the population law of the second output coordinate is
\[
Z_1=t+\xi,\qquad \xi\sim N(0,1).
\]

The last matrix is fresh, so
\[
q_2=\mathbb P(\xi<-t)=\Phi(-t)>0.
\]

The only refocusing tree is the direct return from the first instruction to the second. Its monomial is \(t\). Hence the profile belongs to \(D_t\).

For \(t\ge1\), the Gaussian exponential-moment bound gives
\[
\Phi(-t)\le e^{-t^2/2}.
\]

Consequently no bound
\[
q_k(n)\ge C(1+R)^{-c}
\]
with fixed \(C>0,c<\infty\) can hold for all \(R\) for this program.

The indicator gate is Borel, bounded and satisfies the stated oscillation requirement. The example therefore belongs to the permitted gate class.

The exponential dependence in the minorant argument is natural.

---

## 9. Recommended Lean proof organization

The shortest implementation can omit both the ball truncation of Lemma 5.2 and the continuity arguments of §7.

The existing [`Nondegenerate.lean`](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/Nondegenerate.lean#L19-L38) already defines a `Minor` predicate expressing domination by a common strictly positive density. Its scalar `floor_of_minor` lemma needs a finite-family extension for reuse.

I recommend the following lemma order. The names below describe proposed additions.

| Lemma | Mathematical content |
|---|---|
| `keep_eq_same_of_positive` | Lemma 2.2 |
| `pivot_variational` | Lemma 2.3 |
| `rowMean_eq_hatRegression` | Formula (11) and the row transition (12) |
| `rowMean_uniform_growth` | Lemma 6.2 |
| `lawAt_equiv_volume_of_positive` | Lemma 3.3 |
| `gram_kernel_of_equiv` | Lemma 4.1 |
| `positive_iff_gate_independent` | Proposition 4.2 |
| `gram_floor_of_minor` | Lemma 5.1 |
| `reuse_region_size` | The simultaneous induction of Proposition 6.3 |
| `reuse_region_gram_floor` | Corollary 6.4 |

### 9.1. The central new finite-family lemma

A convenient abstract statement is
\[
\begin{gathered}
\beta\le\mu_i\quad(\forall i),\\
\left(\forall v,\quad
\sum_a v_aF_a=0\quad\beta\text{-a.e.}
\ \Longrightarrow\ v=0\right)
\\[2mm]
\Longrightarrow\\[2mm]
\exists b>0,\ \forall i,v,\quad
b\sum_a v_a^2
\le
\int\left(\sum_a v_aF_a\right)^2d\mu_i.
\end{gathered}
\]

Include the appropriate measurability and square-integrability hypotheses.

Lemma 5.1 supplies the explicit witness. Its proof uses finite sums, the inverse Gram identity and scalar integral Cauchy–Schwarz. Thus the implementation can avoid eigenvalue continuity and compactness of the unit sphere.

### 9.2. Propagating the minorant

Use the active set `Finset.univ`, since all earlier pivots are positive.

The existing [`map_extend_live`](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/ActLeb.lean#L105-L109) gives the density of one Gaussian extension from a measurable mean and a positive standard deviation.

The required argument is the live branch of `PTransition.minor`, with the mean supplied by Lemma 3.1 and its growth bound supplied by Lemma 6.2. The minorant itself requires only these growth and measurability properties.

With that construction, the induction invariant can be taken to be
\[
\boxed{
\begin{aligned}
&\exists r_k,\quad
  \forall n\in D_R,\quad \operatorname{size}_k(n)\le r_k,\\
&\exists w_k,\quad
  \operatorname{Minor}(\nu_{\bullet,k},\mathrm{univ},w_k).
\end{aligned}
}
\tag{48}
\]

Given the invariant at \(k\):

1. Apply the finite-family Gram lemma to \(F_k\) and the minorant \(w_k\).
2. Evaluate the resulting quadratic-form inequality at \((-c_k(n),1)\).
3. Obtain a common current pivot floor \(b_k>0\).
4. Use `pivotFloor_succ` and the bound on the earlier size to obtain a bound on `size U (k+1)`.
5. Invoke `reuse_population` at prefix \(k+1\).
6. Extract bounds on the new variance, `hatCoef` and `yangLink`.
7. Establish the new conditional-mean envelope from (11).
8. Append the positive Gaussian minorant to obtain \(w_{k+1}\).

This is the direct reuse analogue of the induction in [`Uniform.lean`](https://github.com/SwayStar123/Tensor-Engine/blob/c3b57366ad3b626708e3db4ad211f98f082ad24d/formal/TensorEngine/Proofs/DyckTracking/Uniform.lean#L64-L119).

### 9.3. Hardest formalisation steps

1. **Recovering the earlier hats from a row.** Prove the coordinate identity \(\widehat Z_a=Z_a-r_a(Z_{<a})\) compatibly with `Fin.init`, `Fin.snoc` and `restrRow`, then derive the kernel transition (12).

2. **Transferring linear independence between row measures.** Use equivalence of measures to transfer almost-everywhere equalities of arbitrary finite linear combinations. No topological support argument is sufficient for general Borel gates.

3. **The dual-function Gram inequality.** Prove (18) with finite sums and scalar Cauchy–Schwarz. This is the main additional analytic lemma needed beyond the existing simple-usage proof.

4. **Maintaining the prefix order of the size bounds.** The current residual floor must be obtained before using any estimate that contains its reciprocal. The existing prefix formulation of `reuse_population` permits exactly this order.

---

## 10. Final answers

| Question | Verdict |
|---|---|
| Q1 | **PROVED.** Every finite effective-parameter limit along \(D_R\) has positive pivots. Positivity at one profile suffices. |
| Q2(a) | **PROVED.** The pivot is the ordinary minimum squared regression residual under the population row law. |
| Q2(b) | **PROVED.** Unit-triangular Borel translations preserve Lebesgue measure. Positive innovation variances give equivalence to Gaussian and Lebesgue measure. |
| Q2(c) | **PROVED.** Polynomial-growth Borel expectations are Lipschitz on bounded effective-parameter sets with a positive variance floor. Continuity is unnecessary for the main proof. |
| Q3 | **PROVED.** Equations (32)–(34) give a quantitative recursive floor for pivots and retained Gram eigenvalues. An inverse-polynomial dependence on \(R\) is false in general. |
| Q4 | **PROVED.** The exact condition on a no-zero prefix is (LI), almost-everywhere linear independence within each matrix orientation on the fixed row-coordinate space. It implies positivity at every profile. |

The essential strengthening of P479's sketch is the **common Gram minorant**. Once the earlier pivots are bounded below, Corollary 2*(1) controls the triangular channels. Their common positive density minorant transfers fixed gate independence into a simultaneous lower bound for every regression residual, closing the induction without any assumption about realizability of boundary parameters.