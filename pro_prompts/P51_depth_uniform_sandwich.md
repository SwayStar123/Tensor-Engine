# Depth-uniform finite-width transpose sandwiches and radial-share bounds for residual programs

You are a strong research mathematician with **no repository access**. Everything needed from the existing results is stated below. Treat every statement marked **GIVEN** as established; do not spend the answer reproving it.

The end goal is a quantitative theorem covering an entire residual program, uniformly over depth and all relevant uses, together with a sharp structural characterization and an honest training-time extension.

Give complete proofs or explicit counterexamples. Label every requested conclusion **PROVED**, **REFUTED**, or **OPEN**. For an OPEN conclusion, state exactly what remains unproved and the strongest result established. State every hypothesis, every constant, all dependencies, and the order of limits. Distinguish hypotheses that are necessary from those that are merely sufficient or convenient. Do not conceal an exponential dependence on depth inside a “constant.”

## 1. Setting and conventions

All \(L^2\) inner products are **uncentered**:
\[
\langle U,V\rangle_2=\mathbb E[UV].
\]
Use \(0^{-1}=0\) and \(x/0=0\), including in degenerate quotients. These conventions do not justify continuity at singularities.

A map is pseudo-Lipschitz if, for some finite \(C,p\),
\[
|f(x)-f(y)|
\le C\|x-y\|(1+\|x\|^p+\|y\|^p).
\]

For a fixed finite program, take spaces \(a=1,\ldots,A\) with widths
\[
n_a=r_a n,\qquad r_a\in\mathbb N_{>0}.
\]
For each independent Gaussian source \(w\), let
\[
W_w\in\mathbb R^{n_{O(w)}\times n_{I(w)}},
\qquad (W_w)_{ij}\overset{\mathrm{iid}}{\sim}N(0,1),
\]
independently across \(w\), and write
\[
T_w=\frac{W_w}{\sqrt{n_{I(w)}}},
\qquad
\rho_w=\frac{n_{O(w)}}{n_{I(w)}}.
\]
A tied matrix, its transpose, and storage aliases of that matrix are the **same Gaussian source**, not independent copies.

A finite causal NETSOR\({}^{\top}\) program has matrix-use instructions \(j=0,\ldots,K-1\). Each uses \(T_w\) or \(T_w^\top\), with input
\[
\widetilde x^j_i
=
\sigma_j\phi_j\bigl((g^u_i)_{u<j,\ \mathrm{out}(u)=\mathrm{in}(j)}\bigr),
\]
and output
\[
g^j=T_w\widetilde x^j
\quad\text{or}\quad
g^j=T_w^\top\widetilde x^j.
\]
Initial constant vectors are allowed. Extensions admitting additional initial sources must state their laws, independence, and quantitative concentration assumptions explicitly.

Two uses are in the same class if they use the same source in the same orientation. Opposite uses share the source and have opposite orientations. Define
\[
q_j=\frac{n_{\mathrm{in}(j)}}{n_{I(w(j))}},
\qquad
h_j=\frac{n_{\mathrm{in}(j)}}{n_{\mathrm{out}(j)}},
\qquad
a_j=\sqrt{q_jh_j}.
\]
Thus
\[
\begin{array}{c|ccc}
& q_j&h_j&a_j\\ \hline
T_w&1&\rho_w^{-1}&\rho_w^{-1/2}\\
T_w^\top&\rho_w&\rho_w&\rho_w .
\end{array}
\]

“Per-matrix ordering” means that, for each actual Gaussian source \(w\), **every forward use precedes every transposed use**. Uses of different sources may interleave.

## 2. GIVEN: all established P39 conclusions

### GIVEN 1: corrected rectangular master theorem and row map

For each space there is an independent collection of standard Gaussian row seeds \(\xi_j\), indexed by instructions whose output lies in that space. Recursively define the limit inputs \(X_j\) by replacing earlier finite-width outputs with their limit rows.

Within each class, let
\[
\Gamma_{ju}=\mathbb E[X_jX_u],
\]
and let \(L\) be its Cholesky factor, using the zero-inverse convention. Define
\[
\lambda_j=L_{jj}^{-1},
\qquad
\operatorname{res}_j
=
X_j-\sum_{u<j,\ \mathrm{same}}L_{ju}\operatorname{dir}_u,
\qquad
\operatorname{dir}_j=\lambda_j\operatorname{res}_j.
\]
The nonzero directions in a class are orthonormal. A zero pivot gives a zero direction and a zero corresponding Cholesky column below that pivot.

For opposite predecessors \(t<j\), set
\[
c_{tj}=\mathbb E[\xi_t\operatorname{res}_j].
\]
The **correct** recursion is
\[
\gamma_s
=
\lambda_s\left(
L_{ss}\xi_s+
\sqrt{h_s}\sum_{t<s,\ \mathrm{opp}}c_{ts}\operatorname{dir}_t
\right),
\]
\[
Z_j
=
\sqrt{q_j}\left(
\sum_{s<j,\ \mathrm{same}}L_{js}\gamma_s+L_{jj}\xi_j
\right)
+
a_j\sum_{t<j,\ \mathrm{opp}}c_{tj}\operatorname{dir}_t.
\]
In particular, replacing \(\sqrt{h_s}\) by \(\sqrt{q_s}\), or replacing the direct multiplier \(a_j\) by \(q_j\), is generally wrong.

For every fixed finite program and every pseudo-Lipschitz test of its rows in a given space, the empirical average converges in probability to the expectation under this row map. Singular Gram matrices and zero pivots are allowed. The rectangular theorem follows from the square theorem by a finite block reduction.

This is a **qualitative, fixed-program theorem**. It supplies no rate uniform in \(K\), depth, or training horizon.

### GIVEN 2: normal forms, zero pivots, and component energies

Write
\[
Z_j=\widehat Z_j+\dot Z_j,
\qquad
\widehat Z_j
=
\sqrt{q_j}\sum_{s\le j,\ \mathrm{same}}L_{js}\xi_s.
\]
For every orientation chronology,
\[
\boxed{
\dot Z_j
=
a_j\sum_{t<j,\ \mathrm{opp}}
d_{tj}\operatorname{dir}_t,
\qquad
d_{tj}=\mathbb E[\xi_tX_j].
}
\]
More explicitly,
\[
d_{tj}
=
c_{tj}
+
\sum_{\substack{t<s<j\\s\ \mathrm{same\ as}\ j}}
L_{js}\lambda_s c_{ts}.
\]

On the opposite predecessors, put
\[
\Lambda=\operatorname{diag}(\lambda_t),
\qquad
D=(I+\Lambda L_<)^{-1}\Lambda,
\]
where \(L_<\) is the strictly lower-triangular Cholesky part for that opposite class. Then
\[
\operatorname{dir}_t=\sum_uD_{tu}X_u,
\qquad
\boxed{
\dot Z_j=\sum_u\beta_{uj}X_u,
\quad
\beta_{uj}=a_j\sum_t d_{tj}D_{tu}.
}
\]
The inverse is a finite triangular series, so this formula accommodates zero pivots.

If \(L_{tt}=0\), the seed \(\xi_t\) is unused by all later rows and inputs; hence every relevant \(d_{tj}=0\). Consequently,
\[
\mathbb E\widehat Z_j^2=q_j\mathbb EX_j^2,
\]
\[
\mathbb E\dot Z_j^2
=
a_j^2\sum_{t<j,\ \mathrm{opp}}d_{tj}^2,
\qquad
0\le\sum_{t<j,\ \mathrm{opp}}d_{tj}^2\le\mathbb EX_j^2.
\]
The cross term need not vanish without ordering.

Also,
\[
\boxed{
\dot Z_j=0
\iff
\mathbb E[\xi_tX_j]=0
\text{ for every opposite predecessor }t.
}
\]

The covariance identity \(c_{tj}=\mathbb E[\xi_t\operatorname{res}_j]\) is valid without ordering. Under hypotheses permitting Gaussian integration by parts, it also equals
\[
\mathbb E\!\left[\frac{\partial\operatorname{res}_j}{\partial\xi_t}\right],
\]
with a **total** derivative.

An innovation-only bound controls the correction generated by the current Gram–Schmidt residual by
\[
a_j^2\,
\bigl\|\operatorname{Proj}_{\operatorname{span}\{\xi_t:t<j,\mathrm{opp}\}}
\operatorname{res}_j\bigr\|_2^2
\le a_j^2\|\operatorname{res}_j\|_2^2.
\]
It does not by itself control the whole correction carried through earlier same-class uses, and supplies no lower bound.

### GIVEN 3: single-use specialization

If a source is used once forward at \(s\), then once transposed at \(t\), with no other uses of that source, then
\[
Z_t
=
\sqrt{\rho_w\mathbb EX_t^2}\,\xi_t
+
\rho_w
\frac{\mathbb E[Z_sX_t]}{\mathbb EX_s^2}\,X_s.
\]
For square matrices this is the usual
\[
Z_t=b_tX_s+a_t\xi_t,
\qquad
a_t^2=\mathbb EX_t^2,
\qquad
b_t=\frac{\mathbb E[Z_sX_t]}{\mathbb EX_s^2}.
\]
Vanishing correction coefficients recover the matrix gradient-independence prediction.

A nonzero correction does **not** necessarily make the joint row law non-Gaussian. For example,
\[
Z_s=\xi_s,\qquad Z_t=\rho_w+\sqrt{\rho_w}\,\xi_t
\]
is jointly Gaussian despite its nonzero correction.

### GIVEN 4: ordered transpose sandwich and exact identity

Under per-matrix ordering, for every transposed use \(j\) of source \(w\), \(\widehat Z_j\) is independent of all forward directions of \(w\), so
\[
\mathbb E[\widehat Z_j\dot Z_j]=0.
\]
Let
\[
Q_j=\mathbb EX_j^2,
\qquad
P_j=
\sum_{t\in F_w}\bigl(\mathbb E[\xi_tX_j]\bigr)^2,
\]
where \(F_w\) is the set of forward uses of \(w\). Then
\[
\boxed{
\mathbb EZ_j^2=\rho_wQ_j+\rho_w^2P_j,
\qquad
0\le P_j\le Q_j.
}
\]
Therefore
\[
\boxed{
\rho_wQ_j
\le\mathbb EZ_j^2
\le\rho_w(1+\rho_w)Q_j.
}
\]

Lower equality holds exactly when \(X_j\) is orthogonal to every forward seed \(\xi_t\). Upper equality holds exactly when \(X_j\) lies in their \(L^2\) span. These statements include zero inputs and zero pivots. Constant backward input attains the lower endpoint; backward input equal to a forward output attains the upper endpoint.

Thus the sharp factor relative to CLT mean square is \(1+\rho_w\). For \(\rho_w\le1\), it is at most \(2\). For \(\rho_w>1\), a universal assertion that the correction never exceeds CLT mean square is false.

At fixed program length,
\[
\operatorname{dist}\!\left(
\frac{\|g^j\|^2}{n_{\mathrm{out}(j)}},
[\rho_w,\rho_w(1+\rho_w)]
\frac{\|\widetilde x^j\|^2}{n_{\mathrm{in}(j)}}
\right)
\xrightarrow{\mathbb P}0.
\]
If \(Q_j>0\), the corresponding ratio converges to
\[
\rho_w+\rho_w^2P_j/Q_j.
\]
These are additive convergence and positive-denominator ratio conclusions, not quantitative concentration estimates.

### GIVEN 5: sharp bounds without ordering

For every use of every finite program,
\[
\boxed{
q_j(1-\sqrt{h_j})_+^2\,\mathbb EX_j^2
\le\mathbb EZ_j^2
\le
q_j(1+\sqrt{h_j})^2\,\mathbb EX_j^2.
}
\]
Equivalently,
\[
\begin{array}{c|cc}
&\text{lower coefficient}&\text{upper coefficient}\\ \hline
T_w&(1-\rho_w^{-1/2})_+^2&(1+\rho_w^{-1/2})^2\\
T_w^\top&\rho_w(1-\sqrt{\rho_w})_+^2&
\rho_w(1+\sqrt{\rho_w})^2 .
\end{array}
\]
Both constants are sharp as infimum and supremum over finite programs of unrestricted length; a particular finite length need not attain them. The square range relative to CLT size is \([0,4]\).

Explicitly, for square \(T=W/\sqrt n\) and \(e=\mathbf1_n\),
\[
g^0=Te,\qquad g^1=T^\top g^0,\qquad g^2=T(g^1-ce)
\]
has limit input and output
\[
X_2=1-c+\xi_1,
\qquad
Z_2=(2-c)\xi_0+\xi_2.
\]
At \(c=2\), input and output energies are \(2\) and \(1\), violating the ordered lower bound. At \(c=0\), they are \(2\) and \(5\), violating the ordered upper factor \(2\).

The sharp endpoints can be approached by realizable affine recurrences with energy ratio
\[
q\,
\frac{\sum_{j=0}^{N}(x_j+\sqrt h\,x_{j+1})^2}
{\sum_{j=0}^{N}x_j^2},
\qquad x_{N+1}=0.
\]

### GIVEN 6: sharp radial-share product bound

Let a local differentiation variable \(y\) feed only specified linear consumers \(T_wy\); auxiliary branches may exist, but are held fixed in this local differentiation. Suppose the complete cotangent at \(y\) is
\[
g=\sum_{w\in\mathcal C}T_w^\top\delta_w,
\]
where repeated uses of the same matrix have been aggregated into one \(\delta_w\). The backward inputs are later program inputs, and per-matrix ordering holds for the entire program.

For the limit rows \(Y,G\), define
\[
s=\frac{(\mathbb E[GY])^2}{\mathbb EG^2\,\mathbb EY^2}.
\]
Then
\[
\boxed{
s\le1-\Delta,
\qquad
\Delta=\prod_{w\in\mathcal C}(1+\rho_w)^{-1}.
}
\]
The product is over **distinct Gaussian sources**, not use occurrences. The bound is sharp.

One equality construction uses independent \(T_1,\ldots,T_J\), a common input-space vector \(e=\mathbf1\), and pilots
\[
S_0=0,\qquad
U_j=\frac{e-S_{j-1}}{1+\rho_j},
\qquad
S_j=S_{j-1}+T_j^\top T_jU_j.
\]
Hold the pilots fixed when differentiating, at \(v=e\), the loss
\[
\mathcal L(v)=\sum_{j=1}^J\langle T_jv,T_jU_j\rangle.
\]
The gradient is \(S_J\). Its limiting first and second moments both equal
\[
1-\prod_{j=1}^J(1+\rho_j)^{-1},
\]
so its radial share attains the product bound. The computation can be scheduled with all forward uses of each source before its transposed uses.

The stronger-looking bound
\[
s\le\frac{R}{1+R},
\qquad R=\sum_{w\in\mathcal C}\rho_w,
\]
is **false under per-matrix ordering alone**. For two square consumers, let
\[
U=A^\top Ae-e
\]
and hold \(U\) fixed while differentiating
\[
\mathcal L(v)
=
\frac12\|Av\|^2+\frac14\|Bv\|^2
-\frac12\langle Bv,BU\rangle
\]
at \(v=e\). A valid ordered schedule gives
\[
Y=1,\qquad
G=\frac32+\frac12\eta+\frac1{\sqrt2}\zeta,
\]
with independent standard Gaussians, and hence
\[
s=\frac34>\frac23.
\]

The sum bound is, however, sharp under the additional hypothesis that \(Y\) and all consumer forward directions are **jointly independent** of all consumer transpose seeds. A sufficient chronological condition is that every consumer forward use precedes every consumer transposed use globally, across consumers.

Whenever \(\mathbb EG^2\,\mathbb EY^2>0\),
\[
\frac{\langle g,y\rangle^2}{\|g\|^2\|y\|^2}
\xrightarrow{\mathbb P}s.
\]

A fixed finite consumer set and fixed positive aspect ratios give a positive radial gap. There is no depth- or width-uniform gap merely from finiteness at each scale. The exact product-gap criterion is
\[
\sup\sum_{w\in\mathcal C}\log(1+\rho_w)<\infty.
\]
A uniformly bounded consumer count and uniformly bounded aspect ratios are sufficient ways to ensure it.

### GIVEN 7: moments and normalization

The preceding fixed-program results extend to finite causal NETSOR\({}^{\top+}\) programs with empirical scalar moments
\[
\mu_b=\frac1{n_a}\sum_i\psi_b(\text{earlier rows in space }a),
\]
and jointly pseudo-Lipschitz row and moment maps. Their limits use the same row recursion with moments frozen at deterministic limits.

This general extension uses an additional NETSOR\({}^{\top+}\) master theorem; it does not follow solely from the moment-free theorem. It allows singular Gram matrices without rank stability. Elementary perturbation arguments also cover narrower locally stable classes, but global Lipschitz dependence on rows must not be silently substituted for joint pseudo-Lipschitz regularity.

RMS normalization is covered by this freezing argument when its limiting denominator is positive. For a nonnegative mean-square moment, fixed \(\varepsilon>0\) suffices; unregularized RMS requires positive limiting mean square.

Freezing at a zero denominator is false in general. If
\[
y_n=\mu_n\mathbf1,\qquad \mu_n\ne0,\qquad\mu_n\to0,
\]
where \(\mu_n\) is an empirical Gaussian mean, then
\[
\operatorname{ms}\!\left(
\frac{y_n}{\sqrt{\operatorname{ms}(y_n)}}
\right)=1,
\]
whereas freezing at zero predicts zero.

For RMS normalization
\[
N(x)=\frac{x}{\sqrt{m+\varepsilon}},
\qquad
m=\frac{\|x\|^2}{n},
\qquad
r=\frac{m}{m+\varepsilon},
\]
with upstream cotangent \(u\), its exact backward identity is
\[
\operatorname{ms}(dx)
=
\bigl(1-s\,r(2-r)\bigr)
\frac{\operatorname{ms}(u)}{m+\varepsilon},
\qquad
s=\cos^2(u,x).
\]
For \(m,\varepsilon\ge0\) and a positive denominator,
\[
1-s\,r(2-r)\ge1-s.
\]
Thus the radial product gap supplies a two-sided size factor when the relevant directions and denominator hypotheses hold. It does not remove an assumption concerning dominance by normalization epsilon. LayerNorm additionally requires accounting for centering; do not transfer this RMS identity without doing so.

### GIVEN 8: scope of the established discharges

The ordered sandwich establishes an asymptotic **size reading**, not literal stochastic independence and not exact CLT equality.

Vanishing matrix correction is a separate covariance condition. The sandwich does not, by itself, prove coefficient–gradient, contraction–gradient, or values–gradient factorization. In particular, nonzero radial correlations at initialization remain possible.

All established P39 results above concern fixed finite programs and fixed positive aspect ratios. None establishes a polynomial width threshold uniform over depth.

## 3. GIVEN: training and quantitative obstructions

### Training reuse can destroy the lower sandwich after one step

Let \(T_{ij}\overset{\mathrm{iid}}{\sim}N(0,1/n)\) be frozen. Train only a vector \(x\), initially \(e=\mathbf1_n\), using
\[
\mathcal L(x)=\frac12\|T^\top x\|^2
\]
and one SGD step of learning rate \(1/3\). With \(B=TT^\top\),
\[
x_1=(I-B/3)e,\qquad z=T^\top x_1.
\]
The source chronology is transpose–forward–transpose.

Writing
\[
\mu_j=\mathbb E\operatorname{tr}(B^j)/n,
\]
exact Gaussian pairing gives
\[
\mu_1=1,\qquad
\mu_2=2+\frac1n,\qquad
\mu_3=5+\frac6n+\frac4{n^2}.
\]
Consequently,
\[
\mathbb E\frac{\|x_1\|^2}{n}
=
\frac59+\frac1{9n},
\qquad
\mathbb E\frac{\|z\|^2}{n}
=
\frac29+\frac4{9n^2}.
\]
The limiting energy ratio is
\[
\boxed{\frac25<1.}
\]
The fixed-program master theorem also gives convergence in probability of the corresponding empirical energies. Thus unrestricted training reuse fails even with a **frozen Gaussian matrix** and only one trained-vector step.

### Quantitative conclusions require quantitative premises

Positive expected energy does not imply high-confidence realized noncancellation. For example, two equal nonzero contributions combined with one shared independent Rademacher sign cancel with probability \(1/2\) at every width.

Qualitative source convergence and bounded moments alone give no universal polynomial rate. For example,
\[
x_n=\sqrt{1+1/\log(n+2)}\,\mathbf1_n
\]
has bounded moments but energy bias \(1/\log(n+2)\). Bounded data can also postpone a limiting positive margin beyond any prescribed finite threshold.

Fixed-horizon explicit certificates can have constants exponential in the horizon. “Fixed training horizon” does not imply uniformity for a growing horizon.

Training does not destroy every useful statement. A valid surviving mechanism is a Gaussian complement genuinely unobserved by the training history. For example, with
\[
x=e,\quad P=xx^\top/n,\quad g=T_0x,
\]
one can decompose
\[
T_0=\frac{gx^\top}{n}+B(I-P),
\]
where \(B\) is an independent iid \(N(0,1/n)\) matrix. Under SGD on
\[
\mathcal L(T)=-\frac1{2n}\|Tx\|^2,
\]
the actual iterates satisfy
\[
T_t=T_0+\frac{(z_t-g)x^\top}{n},
\qquad z_t=T_tx.
\]
Training depends only on \(g\), leaving the displayed Gaussian complement independent. This is an example of a derivable conditional innovation, not permission to assume one for arbitrary training.

## 4. Residual-program family to be analyzed

Study \(L\)-block residual programs with residual multiplier \(L^{-\alpha}\), for every
\[
\alpha\in[1/2,1],
\]
including both
\[
\text{pre-norm:}\qquad
h_\ell=h_{\ell-1}
+L^{-\alpha}F_\ell(N_\ell(h_{\ell-1})),
\]
and
\[
\text{post-norm:}\qquad
h_\ell=N_\ell\!\left(
h_{\ell-1}+L^{-\alpha}F_\ell(h_{\ell-1})
\right).
\]
Bounded deterministic multipliers may be included, with their bounds explicit.

Each block has a uniformly bounded number of primitive instructions; the complete initialization computation includes the actual scalar loss, its seed, reverse differentiation, normalizations and moment operations, auxiliary branches, embeddings, and readouts. Allow arbitrary source reuse and depth-tied weights as candidate cases to classify. Do not replace tied weights by independent layer copies.

At minimum, address ordinary nonlinear residual blocks built from Gaussian linear maps, coordinatewise nonlinearities, and RMS normalization. State the precise activation and derivative regularity needed. If nonsmooth backward gates are included, prove the requisite boundary or stability estimates. State separately what is proved for LayerNorm.

Define the admissible architecture and data parameters precisely. Potential parameters include local graph size, source laws and their quantitative empirical convergence, activation growth and derivative bounds, aspect ratios, normalization denominator floors, loss/seed regularity, and energy margins.

The broad qualitative description above may be insufficient. Identify and justify any additional restrictions rather than assuming the desired concentration or polynomial stability as a premise. The theorem must cover a substantive nonlinear residual family, not only a specially chosen linear example.

## 5. Target A: simultaneous depth-uniform finite-width sandwich

Prove, refute, or delimit the following end-goal theorem.

For every certified admissible \(L\)-block program, **all relevant backward matrix uses in every block simultaneously** satisfy a quantitative version of the ordered sandwich once base width exceeds an explicit polynomial in \(L\).

For a transposed use \(j\) of \(w\), put
\[
Q_{j,n}=\frac{\|\widetilde x^j\|^2}{n_{\mathrm{in}(j)}},
\qquad
R_{j,n}=\frac{\|g^j\|^2}{n_{\mathrm{out}(j)}}.
\]
A desired relative formulation, where justified by explicit nondegeneracy conditions, is
\[
\Pr\!\left\{
\forall j\in\mathcal T_L:\quad
(1-\epsilon)\rho_wQ_{j,n}
\le R_{j,n}
\le(1+\rho_w+\epsilon)\rho_wQ_{j,n}
\right\}\ge1-\delta.
\]
Here \(\mathcal T_L\) must be explicitly identified from the **complete unrolled program**, not chosen after observing favorable outcomes.

Supply explicit numerical constants and exponents in a threshold such as
\[
n\ge
C L^p\epsilon^{-q}\delta^{-s}
\left[\log\!\frac{C'L}{\epsilon\delta}\right]^r,
\]
or a sharper fully explicit bound. State all dependencies of \(C,C',p,q,s,r\). A polynomial dependence on \(\delta^{-1}\) is acceptable; do not claim logarithmic dependence without proving it.

Required points:

1. Determine whether the literal, unrelaxed finite-width endpoint constants can hold with arbitrarily high probability. If not, give the obstruction and establish the correct tolerance formulation; do not stop after refuting an unnecessarily exact formulation.
2. Quantify approximation to the stronger identity
   \[
   \mathbb EZ_j^2=\rho_wQ_j+\rho_w^2P_j.
   \]
   Specify the finite-width observables being compared, their deterministic scales, and the errors. Distinguish expectation estimates from concentration.
3. Provide an additive formulation covering vanishing input energy, and a relative formulation with explicit energy-margin requirements. Track residual factors \(L^{-\alpha}\) rather than absorbing small cotangents into an unspecified constant.
4. Address zero Gram pivots. If quantitative Gram conditioning is imposed, explain whether it is mathematically necessary or merely an artifact of an inversion-based proof. P39 itself requires no positive pivots.
5. Cover pre-norm and post-norm separately, including \(\alpha=1/2\) and \(\alpha=1\). State whether constants are uniform over the entire closed interval.
6. Expose every dependence on total use count, tied-use count, local regularity, denominator floors, and seed/data margins.
7. Give an explicit admissible joint regime
   \[
   L=L(n)\to\infty,\qquad
   \epsilon=\epsilon_n\to0,\qquad
   \delta=\delta_n\to0.
   \]
   A theorem taking \(n\to\infty\) separately for each fixed \(L\) is insufficient.

If the proposed polynomial-width theorem is false for the stated class, give an explicit residual-program counterexample and the sharpest corrected theorem you can prove. Identify precisely which obstruction forces additional hypotheses or faster-than-polynomial width.

## 6. Target B: simultaneous finite-width radial-share bound

For every eligible normalization output \(y_v\), identify its complete local cotangent \(g_v\), its distinct Gaussian consumer set \(\mathcal C_v\), and
\[
\Delta_v=\prod_{w\in\mathcal C_v}(1+\rho_w)^{-1}.
\]
Prove a simultaneous high-probability estimate of the form
\[
\Pr\!\left\{
\forall v:\quad
\cos^2(g_v,y_v)
\le1-(1-\epsilon)\Delta_v
\right\}\ge1-\delta
\]
under an explicit width threshold polynomial in \(L\), with all additional dependencies displayed.

Required points:

1. State the denominator and energy-margin conditions needed for empirical ratios. Handle genuinely zero vectors explicitly.
2. Aggregate repeated uses of the same matrix correctly. Distinguish:
   - total occurrences of a source throughout the program;
   - distinct matrix consumers of one normalization output;
   - repeated local consumer occurrences.
   
   Explain which count enters each bound.
3. State when the radial gap is uniform in depth. Analyze fixed consumer count and bounded aspect ratios, and the weaker exact product-gap condition. Do not treat a sufficient count restriction as automatically necessary.
4. Show how the radial event gives a simultaneous positive factor in the RMS/L2 normalization backward rule. Treat centering separately if including LayerNorm.
5. Verify the “only linear consumers” hypothesis for actual pre-norm and post-norm sites. Account for skip paths, direct loss terms, deterministic consumers, and any other cotangent source. A site with an extra contribution cannot be silently placed under GIVEN 6.
6. State precisely when the stronger sum bound is available. Preserve the product bound under mere per-source ordering.
7. Give the joint depth/width regime for this result, including how a shrinking \(\Delta_v\) affects width.

## 7. Target C: necessary-and-sufficient structural criterion

Find a precise condition on the **complete unrolled initialization program** that is necessary and sufficient for the uniform guarantee in A, together with the conditions needed for B.

The proposed condition must explicitly resolve:

- source identity and initialization law, including storage aliases and copied parameters;
- per-source orientation chronology across the full forward and reverse computation;
- tied and transposed reuse;
- depth-tied weights;
- total uses per source versus local consumer count;
- aspect ratios and their depth dependence;
- normalization and moment feedback;
- loss/seed dependencies and any additional quantitative stability requirements.

Be precise about the meaning of “necessary and sufficient”:

- A condition ensuring the bound for **every allowed numerical realization of a structural program class** is different from a necessary condition for one particular program that happens to have zero correction.
- Per-matrix ordering is sufficient for the fixed-program P39 sandwich, but it is not automatically necessary for every individual program satisfying the sandwich.
- A purely syntactic chronology condition cannot be declared sufficient for a polynomial finite-width theorem without establishing the quantitative part.
- Do not give the tautology “the energy inequality holds” as a structural characterization.

If a structural-only iff theorem is impossible, prove that obstruction—for example by programs with the same proposed structural signature and different behavior—and provide the strongest exact characterization available, distinguishing structural checks from semantic moment or stability certificates.

For every component claimed necessary, give an explicit counterexample showing failure when it is removed while the remaining hypotheses hold. For a merely sufficient component, label it accordingly and, where possible, exhibit a safe violation.

**Mandatory tied embedding/unembedding test:** give a concrete square Gaussian matrix, a genuine tied embedding/unembedding computation, an actual scalar loss, and the complete use chronology including backward differentiation. Show exactly how a naive check can pass while a relevant backward-size conclusion fails. Compute the limiting energy ratio or constants explicitly. Rectangularity alone must not be the explanation.

Also determine whether depth tying and a fixed per-matrix use count are genuinely necessary, or whether they can be replaced by weaker quantitative conditions. Do not manufacture counterexamples to restrictions that are not necessary.

## 8. Target D: the strongest correct statement for the first \(k\) training steps

Determine exactly what survives at times \(t=0,\ldots,k\), simultaneously over all blocks and eligible normalization sites.

The unrestricted ordered sandwich is already refuted at \(k=1\) by the GIVEN \(2/5\) example. Incorporate this obstruction rather than proposing the unrestricted theorem again.

Required points:

1. State the optimizer, actual loss gradients, step-size scaling, trained and frozen parameters, data reuse, and initialization law for every positive theorem.
2. Unroll the actual training history back to the original Gaussian sources. Updated matrices are not fresh Gaussian sources. State when the resulting program is genuinely within an applicable master-theorem class.
3. Separate possible mechanisms:
   - chronology that remains valid in the full history;
   - a conditional Gaussian complement proved independent of the observed history;
   - quantitatively controlled perturbations with tested-input bounds;
   - explicit covariance, projection, Gram, or noncancellation certificates.
   
   Prove any mechanism used. Do not assume the independence or noncancellation being sought.
4. Explain why small matrix drift alone cannot repair arbitrary adaptive reuse: the \(2/5\) example has zero matrix drift.
5. For a compiled Gaussian-source use with
   \[
   Z=\widehat Z+\dot Z,
   \]
   give the exact role of
   \[
   2\mathbb E[\widehat Z\dot Z]
   \]
   in any surviving two-sided estimate. For learned-matrix update terms, account for their additional contributions explicitly.
6. Determine whether a nontrivial radial gap survives, and under what additional conditions. Do not infer a trained radial bound from initialization ordering alone.
7. Give explicit finite-width probability bounds and width thresholds for every positive training theorem. Display dependence on \(L,k\), step sizes, normalization floors, and margins. Separate fixed \(k\) from a growing \(k=k(n,L)\); identify exponential horizon dependence if present.
8. State exactly which trained conclusions are only upper bounds and which have a proved lower/noncancellation certificate. P39’s unordered Gaussian-source upper bound is not automatically an upper bound for an arbitrary learned matrix.
9. Give the strongest correct theorem you can establish in a precisely defined nontrivial training class, and explain the boundary of that theorem with counterexamples. Mark broader unresolved claims OPEN.

## 9. Engine interpretation and required final deliverable

The intended application has these recorded reaches:

| Engine assumption | Models | Parameter-use instances |
|---|---:|---:|
| `RANDOM_BACKWARD_INDEPENDENCE` | 195 | 1867 |
| bounded radial share | 150 | 491 |

These counts describe reach, not an assertion that every use satisfies your hypotheses.

Explain exactly what each proved part discharges:

- **A and C:** the initialization size reading behind `RANDOM_BACKWARD_INDEPENDENCE` and the linear random-backward rule. Distinguish a two-sided size estimate from literal independence, vanishing correction, and exact CLT equality.
- **B:** bounded radial share and the resulting lower factor in RMS/L2 normalization backward rules.
- **D:** only the explicitly certified training-time readings. If a trained reading remains upper-only, identify the separate noncancellation premise needed for an attained two-sided conclusion.

Do not claim wholesale discharge of coefficient–gradient, contraction–gradient, or values–gradient independence from the sandwich. Do not remove an entire model-level assumption merely because one use or the initialization phase has been covered: every relevant use and phase must be accounted for.

Your answer must contain:

1. A precise assembled theorem—or a precise refutation and corrected theorem—covering A–D.
2. Complete proofs of new claims and explicit computations for counterexamples.
3. Numerical constants, explicit polynomial exponents where achieved, and all parameter dependencies.
4. A hypothesis ledger identifying each condition as necessary, sufficient, convenient, or unresolved, with supporting evidence.
5. A clear joint-limit statement and a simultaneous probability event.
6. A final discharge table separating initialization from training and upper bounds from lower bounds.

The objective is the full depth-uniform, finite-width theorem and its exact domain of validity. Repeating the GIVEN fixed-depth expectation results, invoking an unspecified quantitative master theorem, or taking a union bound over unquantified \(o_{\mathbb P}(1)\) terms does not complete the task.