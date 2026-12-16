**M1 is true. M2 is false.** In fact, the obstruction to M2 already occurs in a two-matrix linear network. The first matrix has an exactly repeated input, and the second has a repeated input only in the population limit.

There is a sharper answer to M3. For the stated bias-chain compiler, one can give a necessary and sufficient test for `pivots` at \(T=2\). It is weaker than requiring positivity of every forward pivot.

The positive-pivot argument also extends to every fixed \(T\) under the sign condition. The extra ingredient is a linear-independence lemma for the successive readout seeds.

## 1. Notation and the conditioning lemma

Write
\[
X_{a,t}=F_a(H_{a,t}),\qquad
G_{a,t}=\frac{\kappa_a}{\sqrt n}W_{a,t}X_{a,t}
\]
for the input and output of matrix \(a\) at training step \(t\). Write
\[
D_{a,t}=\frac{\partial\ell_t}{\partial G_{a,t}},
\qquad
B_{a,t}=\frac{\kappa_a}{\sqrt n}W_{a,t}^{\mathsf T}D_{a,t}
\]
for its transposed input and output, in the gradient normalization of the question.

Let \(R_t=\widetilde x_{L,t}\) be the readout input. Include the outer scale in the seed, so that
\[
S_t=\kappa_o\chi_t^{\mathsf T}U
-\eta_o\kappa_o^2\sum_{s<t}
       (\chi_t^{\mathsf T}\chi_s)R_s.
\tag{1}
\]

Below, *live* matrices and readers are those contributing to the backward pass. In particular, a matrix upstream of a live matrix on a differentiable compiler path is itself live.

All unmarked random variables in the proofs of population statements are limit-row random variables. All moment coefficients in those rows are deterministic.

For a matrix's forward class, put
\[
p_{a,t}^2
=\operatorname{dist}_{L^2}^2
  \left(X_{a,t},\operatorname{span}\{X_{a,s}:s<t\}\right).
\tag{2}
\]
Define \(b_{a,t}^2\) analogously using \(D_{a,t}\) for the transposed class. These are the squared pivots in the input-Gram convention. Absorbing nonzero matrix scales into the pivot convention leaves all conclusions unchanged.

### Lemma 1. The fresh coordinates

When the corresponding earlier pivots are positive, the conditioning representation has the form
\[
\begin{aligned}
G_{a,t}
&=\kappa_a p_{a,t}\xi_{a,t}
  +\sum_{s<t}c_{as}G_{a,s}
  +\sum_{s<t}e_{as}D_{a,s},\\
B_{a,t}
&=\kappa_a b_{a,t}\zeta_{a,t}
  +\sum_{s<t}f_{as}B_{a,s}
  +\sum_{s\le t}h_{as}X_{a,s}.
\end{aligned}
\tag{3}
\]
The coefficients are deterministic, and the fresh coordinates are independent standard Gaussians. With degenerate earlier uses the same representation uses a retained basis, with the corresponding redundant terms omitted.

Two consequences will be important.

* At initialization,
  \[
  B_{a,0}=\kappa_a b_{a,0}\zeta_{a,0}+h_{a0}X_{a,0}.
  \tag{4}
  \]
  Conditional on the initial forward rows, the transposed outputs have separate independent Gaussian innovations.
* At any step \(t\), the fresh coordinate of \(B_{a,t}\) does not occur in any other \(B_{j,t}\), in any current forward row, or in \(S_t\).

**Proof.** For the original Gaussian matrix, conditioning on previous products in the same orientation gives the regression terms. Conditioning on products in the opposite orientation gives a term in the span of the opposite inputs. The remaining matrix is Gaussian on the orthogonal complements of the two constrained subspaces. This gives the independent innovation with variance equal to the input's squared residual.

The SGD corrections have exactly the same span structure. For instance, the transposed correction is
\[
-\eta_a\kappa_a^2
\sum_{s<t}\langle D_{a,s},D_{a,t}\rangle X_{a,s}.
\]
The inner products are deterministic limit moments. Substituting the earlier trained products for the corresponding original-matrix products therefore gives (3).

In particular, the current transposed input can depend on other current transposed outputs, but this dependence enters the coefficients of (3) through moments. It does not insert those other outputs as additional row variables in (3). This proves both consequences. \(\square\)

We will also use the elementary fact that if
\[
H=A+C Z
\]
with \(Z\) an independent standard Gaussian and \(\Pr(C\ne0)>0\), then \(F(H)\) is conditionally nonconstant on a positive-probability event, for every allowed \(F\). Indeed, a nondegenerate Gaussian has full support and each allowed \(F\) is nonconstant.

Consequently, \(F(H)\) cannot lie in the linear span of random variables measurable before revealing \(Z\).

## 2. M1 — the fan-out lemma and positivity

The key is to stop each gradient path at its **first matrix reader**.

Consider a vector-only pre-activation
\[
H_{a,0}=\sum_{i\in I_a}\kappa_i v_i.
\]
For a vector leaf \(i\), denote its tensor cotangent by \(C_{i,0}=\mathrm{grad}_{i,0}\).

For each live matrix reader \(j\), let \(I_j\) include the vector leaves occurring in its pre-activation. There is also a possible direct contribution from the readout, through paths containing no intervening matrix.

### Lemma 2. Fan-out cannot cancel the reader's own innovation

For deterministic numbers \(w_i\),
\[
\sum_{i\in I_a}w_iC_{i,0}
=
\sum_j
\left(\sum_{i\in I_a\cap I_j}w_i\right)
F'_j(H_{j,0})B_{j,0}
+L_aS_0,
\tag{5}
\]
where \(L_a\) is a function of the initial forward rows. The sum is over live first matrix readers of the leaves in \(I_a\).

In particular, if
\[
\sum_{i\in I_a}w_i\ne0,
\tag{6}
\]
the left-hand side is nonconstant in \(\zeta_{a,0}\) on an event of positive probability, even conditional on the other initial coordinates.

**Proof.** Follow the reverse-mode computation from a vector leaf through the bias chain. Every bias passes its incoming gradient unchanged. A path whose first matrix reader is \(j\) contributes exactly
\[
F'_j(H_{j,0})B_{j,0}.
\]
The coefficient is one because the derivative of the sum of distinct leaves with respect to that leaf is one. Any downstream branching beyond this matrix is already included in \(D_{j,0}\).

Paths reaching the readout before any matrix contribute a forward-measurable derivative times \(S_0\). Summing the paths and interchanging the finite sums gives (5).

By (4), the coefficient of \(\zeta_{a,0}\) is precisely
\[
\kappa_a b_{a,0} F'_a(H_{a,0})
\sum_{i\in I_a}w_i.
\tag{7}
\]
No other summand contains that coordinate.

The initialization result gives \(b_{a,0}>0\). The pre-activation \(H_{a,0}\) is a nondegenerate centered Gaussian. All four allowed activation derivatives are strictly positive on \((0,\infty)\). Thus (7) is nonzero at least on \(\{H_{a,0}>0\}\), an event of probability \(1/2\). \(\square\)

This explicitly handles the \(e_i\) in the question. Their additional readers have their own innovations. Their conditioning shifts only involve initial forward rows.

### Theorem 1. A sufficient condition weaker than one-signed learning rates

Suppose every live matrix \(a\) with a vector-only pre-activation satisfies
\[
\boxed{\displaystyle
A_a=\sum_{i\in I_a}\eta_i\kappa_i^2\ne0.}
\tag{8}
\]
Then \(p_{a,1}>0\) for every live matrix \(a\).

In particular, M1 holds for all positive learning rates and for all negative learning rates.

**Proof.** Induct in forward program order.

**Vector-only case.** The update is
\[
H_{a,1}=H_{a,0}-
\sum_{i\in I_a}\eta_i\kappa_i^2 C_{i,0}.
\]
Apply Lemma 2 with \(w_i=\eta_i\kappa_i^2\). On an event of positive probability, \(H_{a,1}\) is a nondegenerate affine function of \(\zeta_{a,0}\). The old input \(X_{a,0}\) does not read that coordinate.

It follows that \(X_{a,1}\) cannot be proportional to \(X_{a,0}\) almost surely. Hence \(p_{a,1}>0\).

**G-var case.** Let \(G_{j,1}\) be the G-var leaf. The no-add restriction gives a bias chain on top of that leaf. By induction, \(p_{j,1}>0\). Therefore
\[
H_{a,1}=\kappa_j p_{j,1}\xi_{j,1}+K,
\]
where \(K\) does not read \(\xi_{j,1}\). Indeed, the bias updates use initialization gradients, and the trained-product correction uses an initialization gradient and a deterministic moment.

Again \(X_{a,0}\) does not read this fresh coordinate. The conditional nonconstancy argument proves \(p_{a,1}>0\).

This completes the induction. \(\square\)

The signs of the matrix and readout learning rates are irrelevant to this proof. Even for the vector learning rates, a common sign is stronger than (8).

## 3. M2 — a counterexample with an empirical pivot positive almost surely

Take all base constants equal to one. Use two matrices \(W,V\), two input vectors \(u,b\), and a bias \(c\). Use identity activations throughout:
\[
X=u+b,\qquad
H=\frac{WX}{\sqrt n}+c,\qquad
R=\frac{VH}{\sqrt n}.
\]
Use the usual readout and two-class cross-entropy.

Choose
\[
\eta_u=1,\quad \eta_b=-1,\quad
\eta_W=1,\quad \eta_c=-2,\quad
\eta_V=\eta_o=1.
\tag{9}
\]

This is a chain with no fan-out. Both `gaussFwd` and `bwdOk` hold, and there are no kinks.

Write \(D_0=V^{\mathsf T}S_0/\sqrt n\), the cotangent of \(H\). The gradients of \(u\) and \(b\) coincide, so
\[
X_1=X_0
\]
exactly at every width.

Consequently, with \(Q_n=\|X_0\|^2/n\),
\[
\begin{aligned}
H_1
&=\frac{WX_0}{\sqrt n}-Q_nD_0+c+2D_0\\
&=H_0-(Q_n-2)D_0.
\end{aligned}
\tag{10}
\]

### Population calculation

Since \(X_0\) has independent \(N(0,2)\) entries,
\[
Q_n\longrightarrow 2.
\]
The population row map therefore gives \(H_1=H_0\). Both forward step-1 pivots vanish.

### Finite-width calculation

For every \(n\ge2\),
\[
Q_n\sim \frac2n\chi_n^2,
\]
so \(Q_n\ne2\) almost surely.

For two-class cross-entropy with label one, write
\[
S_0=\alpha_0(U_2-U_1),\qquad \alpha_0>0.
\]
The scalar \(\alpha_0\) is allowed to depend on the empirical logits. Hence
\[
D_0=\frac{\alpha_0}{\sqrt n}V^{\mathsf T}(U_2-U_1).
\]
Conditional on \(V,H_0\), the vector \(V^{\mathsf T}(U_2-U_1)\) has a nondegenerate Gaussian density almost surely, since \(V\) is invertible almost surely. The positive scalar \(\alpha_0\) cannot change collinearity. Thus
\[
\Pr(D_0\in\operatorname{span}\{H_0\})=0.
\]

The empirical squared pivot of \(V\) is exactly
\[
\widehat p_{V,1}^2
=(Q_n-2)^2
\left(
\|D_0\|_n^2-
\frac{\langle H_0,D_0\rangle_n^2}{\|H_0\|_n^2}
\right).
\tag{11}
\]
Both factors are positive almost surely.

We have proved
\[
\boxed{\quad
p_{V,1}=0,\qquad
\Pr(\widehat p_{V,1}\ne0)=1
\quad(n\ge2).\quad}
\]

The matrix \(V\) is subsequently used transposed. Its step-1 forward use therefore violates the master's pivot premise.

This also explains precisely why the known proportionality and Ż-cancellation result cannot establish M2. The proportionality of the first matrix products is exact here. The problematic coefficient is the **empirical SGD moment multiplying the previous gradient**.

## 4. M3 — the exact two-step classification

There is a useful distinction between the following three properties.

1. All step-1 forward pivots are positive.
2. Every zero forward pivot is an exact finite-width degeneracy.
3. The learning rates avoid the exceptional set for positive pivots.

For this compiler, all three can be described explicitly.

### 4.1 A test on bias chains

For a live matrix \(a\), list its pre-activation leaves in bias-chain order,
\[
z_1,\ldots,z_m.
\]

The root \(z_1\) is either an input column or the output of a previous matrix \(p\). The remaining leaves are bias columns.

A live first reader of this chain can branch off after a prefix \(z_1,\ldots,z_k\). Record all such prefix lengths in a set \(J_a\). In particular, \(m\in J_a\), since \(a\) itself is a reader. Include a direct readout path when present.

Use the following effective weights:
\[
w_i=
\begin{cases}
\eta_i\kappa_i^2,&z_i\text{ is a vector column},\\[2mm]
\eta_p\kappa_p^2 q_p,&z_i=G_p,\quad
q_p=\mathbb E[X_{p,0}^2].
\end{cases}
\tag{12}
\]
The second case is used only when the parent's step-1 forward pivot vanishes.

Define the cancellation condition
\[
\mathcal C_a:\qquad
\sum_{i=1}^{k} w_i=0
\quad\text{for every }k\in J_a.
\tag{13}
\]

Equivalently, split the chain into blocks at all live branch points. Each block must have effective weight sum zero.

This formulation counts actual live gradient paths. A dead reader contributes nothing.

### Theorem 2. Exact population classification

Process the matrices in forward order.

* For a vector-only chain, \(p_{a,1}=0\) if and only if \(\mathcal C_a\).
* For a chain rooted at \(G_p\) with \(p_{p,1}>0\), one has \(p_{a,1}>0\).
* For a chain rooted at \(G_p\) with \(p_{p,1}=0\), one has \(p_{a,1}=0\) if and only if \(\mathcal C_a\), using the second line of (12).

In every zero-pivot case,
\[
H_{a,1}=H_{a,0},\qquad X_{a,1}=X_{a,0}
\quad\text{almost surely}.
\tag{14}
\]
In particular, the population proportionality constant is always \(1\).

**Proof.** For a vector-only chain, (5) says that each first reader's contribution to the pre-activation update is multiplied by the prefix sum through its branch point.

If a matrix reader's prefix sum is nonzero, its own transposed innovation has a nonzero coefficient on a positive-probability event. Thus the updated activation is conditionally nonconstant, proving positivity.

A direct readout contribution has the same property using a fresh linear combination of the \(U_r\). The seed coefficient vector is nonzero and deterministic at initialization. The direct-path derivative is nonzero on a positive-measure set. For the allowed activation paths this follows by choosing the initial scaled leaves in an open positive region. The initial forward law has full support there. Bias pullbacks are identities.

If every prefix sum vanishes, the entire update vanishes, path by path. This proves the first case and (14) for vector-only chains.

The second case is the fresh-forward-coordinate argument of Theorem 1.

For the third case, induction and the stated Ż-cancellation result give
\[
X_{p,1}=X_{p,0},\qquad Z_{p,1}=Z_{p,0}.
\]
Thus the trained parent output is
\[
G_{p,1}=G_{p,0}-\eta_p\kappa_p^2q_pD_{p,0}.
\tag{15}
\]
The root behaves exactly like another leaf with the effective weight in (12). Its cotangent is the cotangent of the root tensor. Applying the same first-reader decomposition proves both directions and (14). \(\square\)

### 4.2 Which zero pivots satisfy P2?

A vector-only cancellation in (13) is an algebraic cancellation of actual gradient paths, with deterministic coefficients. It holds at every width, regardless of the empirical values of the gradients and loss moments. Therefore every such zero pivot satisfies P2.

A cancellation involving a matrix root behaves differently.

### Theorem 3. Necessary and sufficient condition for `pivots` at \(T=2\)

For the stated compiler,
\[
\boxed{
\texttt{pivots}\ \Longleftrightarrow\
\text{every live G-var-rooted forward input has }p_{a,1}>0.
}
\tag{16}
\]

Zero pivots on vector-only chains are permitted.

**Proof of sufficiency.** Theorem 2 identifies every remaining zero pivot as a vector-only path cancellation. Its empirical input is repeated exactly. The initialization and moment stages are covered by the premises in the question.

**Proof of necessity.** Suppose a G-var-rooted live matrix \(a\) has zero pivot, and choose the first such matrix in forward order. Let \(p\) be its parent.

By Theorem 2 the parent's pivot vanishes. By minimality of \(a\), the parent's input is vector-only and its repetition is exact at finite width.

Put
\[
Q_{p,n}=\|X_{p,0}\|_n^2,\qquad
\delta_n=\eta_p\kappa_p^2(Q_{p,n}-q_p).
\]
All prefix cancellations for \(a\) hold with the population coefficient \(\eta_p\kappa_p^2q_p\). At finite width, the only change in that calculation is that \(q_p\) becomes \(Q_{p,n}\). Consequently,
\[
H_{a,1}=H_{a,0}-\delta_nD_{p,0}.
\tag{17}
\]

The entries of \(X_{p,0}\) are iid copies of \(F_p(Z)\) for a nondegenerate centered Gaussian \(Z\). The law of \(F_p(Z)^2\) is non-atomic away from zero. This is immediate for identity and ReLU, and follows from nonconstancy and analyticity for tanh and SiLU. Its mean \(q_p\) is positive. Hence
\[
\Pr(\delta_n=0)=0,\qquad \delta_n\longrightarrow0
\quad\text{in probability}.
\tag{18}
\]

We show that the residual in (17) breaks proportionality with probability tending to one.

Choose the earliest live matrix reader \(r\), in forward order, of the root tensor \(G_p\) through the bias chain. Such a reader exists because \(a\) is one. At initialization,
\[
D_{p,0}=F'_r(H_{r,0})B_{r,0}+K,
\tag{19}
\]
where \(K\) collects the other first readers.

Condition on the initial vectors, all matrices other than \(W_r\), and the forward product \(W_rX_{r,0}\). This fixes the entire forward pass. It also fixes \(D_{r,0}\) and \(K\), because the other matrix readers are later in forward order and their reverse computations do not use \(W_r^{\mathsf T}\).

The remaining random part of \(B_{r,0}\) is Gaussian with covariance
\[
\kappa_r^2\|D_{r,0}\|_n^2
\left(I-\frac{X_{r,0}X_{r,0}^{\mathsf T}}
                 {\|X_{r,0}\|^2}\right).
\tag{20}
\]

Here are the high-probability facts needed to use (20).

* \(\|D_{r,0}\|_n^2\) converges to a positive constant by initialization nondegeneracy.
* \(\|D_{p,0}\|_n=O_{\mathbb P}(1)\).
* A positive fraction of coordinates satisfy simultaneously
  \[
  H_{a,0}\in(1,2),\qquad H_{r,0}\in(1,2).
  \tag{21}
  \]
  The two pre-activations are sums of scaled initial forward leaves with a shared root. Their joint Gaussian law gives positive mass to this rectangle, including when they coincide.

These are all initialization statements, so the already discharged initialization theorem suffices. No trained-tape convergence theorem is being invoked.

By (17)–(18),
\[
\|H_{a,1}-H_{a,0}\|_n=o_{\mathbb P}(1).
\]
Consequently, with probability tending to one, at least three of the coordinates in (21) also have \(H_{a,1}>0\).

On any three such candidate coordinates, the covariance in (20), restricted to those coordinates, has rank at least two. Multiplication by \(F'_r(H_{r,0})\) preserves that rank because the three derivatives are positive. Since \(\delta_n\ne0\), some pair of the updated pre-activation coordinates has a joint density under the conditioning.

On their positive quadrant the equation
\[
F_a(H_{a,1,i})F_a(H_{a,0,j})
=
F_a(H_{a,1,j})F_a(H_{a,0,i})
\tag{22}
\]
has two-dimensional Lebesgue measure zero. This follows from strict monotonicity of every allowed activation on \((0,\infty)\), and positivity of the old activations there.

Taking the finite union over triples and eligible pairs shows that empirical proportionality has probability tending to zero. Thus
\[
\Pr(\widehat p_{a,1}\ne0)\longrightarrow1.
\]
In particular P2 fails. \(\square\)

The necessity proof explains why the phenomenon in Section 3 is systematic. The finite-width fluctuation of a nontrivial initial squared norm cannot generally be discarded in an exact rank argument.

### 4.3 Comparison of the proposed premises

| Premise | Sufficient for `pivots` at \(T=2\)? | Necessary? |
|---|---:|---:|
| All learning rates have one sign | Yes | No |
| Condition (8) on vector-only inputs | Yes | No |
| No two vector leaves in a chain share their tensor cotangent | Yes | No |
| Arbitrary nonzero learning rates | No | — |
| Condition (16), tested by (12)–(13) | Yes | Yes |

For the syntactic condition, adjacent leaves have the same tensor cotangent exactly when there is no intervening live gradient contribution. If all such cotangents are distinct, every block in a vector-only chain is a singleton. Its effective weight is nonzero, so cancellation of every block is impossible. The forward induction applies.

In fact, a single singleton block per vector-only chain suffices for positivity uniformly over nonzero learning rates.

The syntactic check is unnecessary even for positivity. Two leaves can share a gradient and have nonzero total effective weight. It is also unnecessary for `pivots`, since the exact cancellation in the question is harmless when it does not lead to a subsequent matrix-rooted cancellation.

### 4.4 The algebraic exceptional set

Fix the compiled architecture and all base constants.

The initialization quantities \(q_p\) in (12) do not depend on the learning rates. Every cancellation equation (13) is therefore homogeneous linear in \(\eta\).

By Theorem 2, the zero-pivot locus for a given matrix is obtained by imposing its cancellation equations and, when needed, the corresponding parent cancellation equations recursively.

Hence the exceptional set for positivity is a finite union of proper real linear subspaces. In particular it is contained in the zero set of a nonzero polynomial.

There is also a simpler, possibly larger, exceptional set:
\[
\left\{
\eta:
\prod_{\substack{a\text{ live}\\a\text{ vector-only}}}
  \left(\sum_{i\in I_a}\eta_i\kappa_i^2\right)=0
\right\}.
\tag{23}
\]
Theorem 1 suffices to prove this inclusion.

Thus generic nonzero learning rates give positive pivots. Genericity alone cannot establish `pivots` for every allowed learning-rate choice. Section 3 lies on the exceptional set and violates P2.

## 5. M4 — extension to every fixed number of steps

The positive-pivot argument extends under (8), assuming the corresponding `TrainNoKink` and growth hypotheses at all steps.

The new issue is to establish positive transposed pivots as well as positive forward pivots. The transposed pivots supply the innovations for the next vector update.

### Lemma 3. Independence of the readout seeds

Suppose
\[
U_1,\ldots,U_d,R_0,\ldots,R_{t-1}
\]
are linearly independent in \(L^2\), all \(\chi_s\ne0\), and \(\eta_o\kappa_o\ne0\).

Then \(S_0,\ldots,S_t\) are linearly independent.

**Proof.** Suppose
\[
\sum_{s=0}^t a_s S_s=0.
\]
Expanding (1) and equating coefficients of the independent rows gives
\[
\sum_{s=0}^t a_s\chi_s=0,
\tag{24}
\]
and, for every \(q<t\),
\[
\sum_{s>q}a_s\chi_s^{\mathsf T}\chi_q=0.
\tag{25}
\]
If a coefficient is nonzero, let \(q\) be its smallest index.

Take the inner product of (24) with \(\chi_q\). The earlier terms vanish by minimality, and the later terms vanish by (25), with an empty sum when \(q=t\). Therefore
\[
a_q\|\chi_q\|^2=0,
\]
a contradiction. \(\square\)

This lemma requires no sign condition on the components of \(\chi_s\), and no assumption that consecutive gradients have a nonzero inner product.

### Theorem 4. All live pivots are positive under (8)

For every fixed training horizon, every live forward and transposed class has positive pivots at every step.

**Proof.** Induct over training steps, with a forward induction and then a backward induction within each step.

The initialization case is given.

Suppose all required pivots through step \(t-1\) are positive.

#### Forward induction at step \(t\)

For a vector-only input,
\[
H_{a,t}=H_{a,t-1}
-\sum_{i\in I_a}\eta_i\kappa_i^2 C_{i,t-1}.
\tag{26}
\]
The first-reader decomposition holds at every step by the same chain rule.

By Lemma 1, the coefficient of \(\zeta_{a,t-1}\) in (26) is
\[
-A_a\kappa_a b_{a,t-1}F'_a(H_{a,t-1}).
\tag{27}
\]
All previous forward inputs of class \(a\) are measurable before this coordinate is revealed.

The coefficient is nonzero on an event of positive probability. For completeness, the property
\[
\Pr(H_{a,s}>0)>0
\tag{28}
\]
holds initially by Gaussianity and is preserved by the nondegenerate affine innovation on the previous positive event. In the matrix-rooted case it follows directly from the fresh forward innovation.

Therefore \(X_{a,t}\) is conditionally nonconstant relative to all its earlier inputs, proving \(p_{a,t}>0\).

For a matrix-rooted chain, the parent has already acquired its step-\(t\) innovation in forward order. Its fresh coordinate occurs with nonzero coefficient in \(H_{a,t}\). All earlier inputs of \(a\) omit it. This proves the same conclusion.

#### Readout input independence

At the terminal live matrix \(j\), the current output \(G_{j,t}\) has its own fresh coordinate. The direct path to the readout passes through biases and the allowed terminal activation. Under `bwdOk` its pullback is the identity or an allowed VJP.

It follows that \(R_t\) is nonconstant in this fresh forward coordinate. More explicitly, the terminal pre-activation is affine with nonzero fresh coefficient, and its terminal activation is nonconstant. Biases after such an activation pass the dependence through unchanged.

None of \(U_1,\ldots,U_d,R_0,\ldots,R_{t-1}\) reads this coordinate. Thus adjoining \(R_t\) preserves linear independence. The same argument at initialization starts the induction.

Lemma 3 therefore applies to the seeds through time \(t\).

#### Backward induction at step \(t\)

First consider a transposed input whose base is the seed.

If the pullback is the identity, the input is \(S_t\), and its independence from its previous inputs follows from Lemma 3.

If the pullback is an activation VJP, the input is
\[
D_{j,t}=S_t F'_L(H_{L,t}).
\]
The current terminal pre-activation has the fresh forward coordinate just used above. The seed \(S_t\) does not read it, by (1), because the \(\chi_t\) are deterministic population moments. Also \(S_t\) is nonzero in \(L^2\) by Lemma 3.

Each nonidentity allowed derivative is nonconstant under a full-support Gaussian. Hence \(D_{j,t}\) has nonzero conditional variance on a positive-probability event, relative to all its previous inputs.

For the remaining backward uses, `bwdOk` gives either
\[
D_{j,t}=B_{k,t}
\quad\text{or}\quad
D_{j,t}=F'(H_t)B_{k,t}
\]
for an already processed backward matrix \(k\).

By backward induction, \(b_{k,t}>0\). Lemma 1 supplies the fresh coordinate \(\zeta_{k,t}\). The multiplier is either one or nonzero on a positive-probability event by (28), and it omits this coordinate. All earlier inputs of class \(j\) omit it too.

Thus \(b_{j,t}>0\).

This closes both inductions. \(\square\)

The subtle point in M4 is that the old readout inputs in the seed update actually furnish the additional linear-independence equations (25). Treating all the seeds as functions of the same fixed readout rows would lose these equations.

### What happens with mixed signs at later steps?

M2 already fails at step 1. There is an additional obstruction at later steps, even in networks whose two-step pivot premise holds.

Take the single-matrix network
\[
X=u+b,\qquad H=WX/\sqrt n+c,\qquad R=\tanh H
\]
with the same rates for \(u,b,W,c\) as (9), two-class cross-entropy, and unit readout rate and scales.

The input \(X\) remains exactly fixed at every step. Write \(f=\tanh\), \(L_t=U_{2,t}-U_{1,t}\), and \(S_t=\alpha_t L_t\) with \(\alpha_t>0\). The exact recursions are
\[
\begin{aligned}
D_t&=\alpha_t L_t f'(H_t),\\
H_{t+1}&=H_t-\delta_nD_t,\qquad
\delta_n=\|X\|_n^2-2,\\
L_{t+1}&=L_t-2\alpha_t f(H_t).
\end{aligned}
\tag{29}
\]

In the population limit, \(\delta_n\) is replaced by zero. Thus \(H_t=H_0\) and every \(D_t\) belongs to
\[
\operatorname{span}\{L_0 f'(H_0),\, f(H_0)f'(H_0)\}.
\]
The first two transposed inputs are independent, while the step-2 transposed pivot vanishes.

At finite width the first three transposed inputs are linearly independent almost surely for \(n\ge3\). Here is a direct proof.

Their first-three-coordinate determinant is a real analytic function of the initial Gaussian variables. To see that it is not identically zero, choose a deterministic initialization with \(\delta_n>0\), set \(L_0=0\) on coordinates one and two, and choose \(L_0\ne0\) on coordinate three. Set the first two initial pre-activations to \(\varepsilon>0\) and \(1\).

On the first two coordinates, \(D_0=0\), \(D_1\ne0\), and (29) gives
\[
\frac{D_2}{D_1}
=
\frac{\alpha_2(\alpha_0+\alpha_1)}{\alpha_1\alpha_0}
\frac{f'(h+K f(h)f'(h))}{f'(h)},
\qquad K=2\delta_n\alpha_0\alpha_1>0.
\]
As \(\varepsilon\downarrow0\), the last factor tends to one on the first coordinate. On the second it is strictly less than one, because \(f'\) is strictly decreasing on \((0,\infty)\). The common scalar coefficients remain positive and continuous. The determinant is therefore nonzero for sufficiently small positive \(\varepsilon\).

A nonzero real analytic function has a Lebesgue-null zero set, and the initialization has a density. This proves the asserted empirical independence.

Thus even exact forward repetitions at every step do not guarantee rank stability of the transposed classes. For a tape with another use after the step-2 transpose, this violates `pivots`.

For unrestricted mixed signs, the extra statement required for a degenerate class is consequently a genuine empirical span-stability result:
\[
\Pr\!\left(
X_{a,t}^{(n)}
\notin\operatorname{span}
\{X_{a,s}^{(n)}:s\in\mathcal B_{a,t}\}
\right)=o(n^{-s'})
\quad\text{for every }s'>0,
\tag{30}
\]
and analogously for \(D\), where \(\mathcal B_{a,t}\) is the retained positive-pivot basis. Population span membership alone cannot supply (30).

## 6. Check against the numeric targets

The supplied ReLU network also admits a closed-form population calculation.

Put
\[
\sigma^2=\kappa_u^2+\kappa_b^2,\qquad
A=\eta_u\kappa_u^2+\eta_b\kappa_b^2.
\]
For three-class cross-entropy, the initialization logits vanish in the limit and
\[
\|\chi_0\|^2=\frac23.
\]
The backward input to \(W^{\mathsf T}\) is the product of the output ReLU gate and the independent centered seed. Its second moment is \(\kappa_o^2/3\). Its conditioning shift vanishes because the seed is centered and independent of the forward rows.

Consequently, for independent standard Gaussians \(Z,Y\),
\[
X_0=\sigma Z_+,\qquad
X_1=\mathbf 1_{\{Z>0\}}(\sigma Z+\tau Y)_+,
\qquad
\tau=\frac{|A\kappa_W\kappa_o|}{\sqrt3}.
\tag{31}
\]
Let \(\theta=\arctan(\tau/\sigma)\). Integrating in polar coordinates over the intersection of the two positive half-planes gives
\[
\begin{aligned}
q_{00}&=\frac{\sigma^2}{2},\\
q_{01}&=\frac{\sigma}{2\pi}
       \bigl(\tau+\sigma(\pi-\theta)\bigr),\\
q_{11}&=\frac{(\sigma^2+\tau^2)(\pi-\theta)+\sigma\tau}{2\pi}.
\end{aligned}
\]
Indeed, the angular interval is \((\theta-\pi/2,\pi/2)\), the radial second moment is \(2\), and the two angular integrands for the last two expressions are respectively
\(\sigma\cos\varphi(\sigma\cos\varphi+\tau\sin\varphi)\) and
\((\sigma\cos\varphi+\tau\sin\varphi)^2\).

The squared pivot is
\[
p_{W,1}^2=q_{11}-\frac{q_{01}^2}{q_{00}}.
\]

For the parameters in the question this gives the following population values.

| Parameters | Population \(p_{W,1}^2\) |
|---|---:|
| \(\kappa_u=\kappa_b=1,\ \eta_u=1,\eta_b=-1\) | \(0\) |
| \(\kappa_u=2,\kappa_b=1,\ \eta_u=0.25,\eta_b=-1\) | \(0\) |
| All rates \(1\) | \(0.47765923\) |
| All rates \(0.3\) | \(0.05390433\) |
| \(\eta_u=1,\eta_b=-0.5\) | \(0.03811478\) |

These agree with the scale of the supplied finite-width results. The first two zeros are exact in real arithmetic. The tiny negative empirical values are consistent with roundoff in the Gram subtraction.

## 7. Dependence of constants and conclusion

The proof uses no uniform positive lower bound over architectures or learning rates.

* The initialization moments \(q_p\) depend only on the architecture, activations, initial Gaussian laws and base scales upstream of \(p\).
* The conditioning coefficients and positive pivots at a fixed training horizon depend on the compiled program, base scales, learning rates, loss and example, and the horizon.
* The positive-probability events in the initialization proof depend only on the relevant initial Gaussian laws. The later-step positive-probability events may additionally depend on the trained population moments.
* All finite-width convergence statements are for a fixed program and fixed parameters as \(n\to\infty\). The exact cancellations require no asymptotic constants. The counterexample in Section 3 has failure probability exactly one for every \(n\ge2\).

**For the formalization, the simplest sufficient theorem is Theorem 1 with condition (8).** It covers both common-sign choices, accommodates fan-out, and extends to every fixed horizon by Theorem 4.

For the sharp two-step result, use Theorems 2 and 3. They identify precisely when a zero pivot is a harmless exact cancellation and when the empirical moment fluctuation invalidates the master theorem's premise.