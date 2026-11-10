# Non-cancellation of co-leading tensor changes: graph certificates, optimizer dynamics, and quantitative width limits

Please give complete proofs or explicit counterexamples. Label each numbered part **PROVED**, **REFUTED** (with the counterexample), or **OPEN** (with a precise account of what you established). State every hypothesis, all quantifiers, and explicit constants and finite-width thresholds in terms of named parameters.

For every hypothesis, distinguish:

- logically necessary for the stated conclusion;
- one of several alternative sufficient conditions;
- a technical restriction of your proof whose necessity is unknown.

Do not call a hypothesis necessary merely because your proof uses it. Where you claim necessity, give a counterexample to the corresponding weakening.

You have no repository access. All relevant context and results available as givens are stated below. The requested output is mathematics: a complete theorem, proofs, counterexamples, and a finite certificate procedure.

## 1. Motivation and precise objective

A width-exponent calculus predicts the scale of a tensor change by taking the maximum of the exponents of several contributions. Some contributions have proved lower bounds; others have only upper bounds.

The difficult case is
\[
\Delta Y_N=A_N+R_N,
\]
where \(A_N\) is an **attained contribution**, \(R_N\) is the aggregate remainder, and both have the same predicted width exponent. Knowing that \(A_N\) is attained does not imply that \(\Delta Y_N\) is attained.

This obstruction occurs frequently in maximal-update parameterizations: removing assumptions used only for lower bounds changes little because the independently attained term usually **ties**, rather than strictly dominates, the term whose lower bound was removed. A lower bound still requires the two contributions not to cancel.

Find general, checkable sufficient conditions, derived from the computation graph, initialization law, data assumptions, and optimizer update map, that imply
\[
\mathbb E\|\Delta Y_N\|_N^2
\ge c_{\mathrm{nc}}\mathbb E\|A_N\|_N^2,
\qquad c_{\mathrm{nc}}>0,
\tag{NC}
\]
uniformly for all sufficiently large widths. Obtain an executed, high-probability counterpart where justified, with finite-width rates.

The main contribution must be conditions that **establish** non-cancellation. Merely assuming a correlation gap, assuming a positive limiting second moment of the sum, or restating (NC) in different notation does not solve the problem.

## 2. Mathematical setting

### 2.1 Graphs, randomness, and width

Begin with a finite typed computation graph. Its growing vector spaces are
\[
E_a(N)=\mathbb R^{n_a},\qquad n_a=r_aN,
\]
where \(r_a\) are fixed positive integers and \(N\to\infty\). Fixed position, sample, head, or stream indices may be carried as additional finite indices. Graph size, depth, batch size, and training horizon are initially fixed independently of \(N\).

Permit the following explicitly described operations:

1. deterministic linear combinations, residual additions, broadcasts, and coordinatewise products;
2. Gaussian matrix multiplication in either orientation, with arbitrary explicitly recorded matrix reuse and weight tying;
3. coordinatewise functions from a specified finite library;
4. finite contractions and normalized empirical moments;
5. scalar feedback through earlier empirical moments, including regularized RMS normalization;
6. reverse-mode differentiation of a specified scalar loss;
7. the optimizer operations specified below.

For each independent initialization matrix, write
\[
W_w^0=\frac{\sigma_{w,N}}{\sqrt{n_{I(w)}}}\,\mathcal W_w,
\qquad
(\mathcal W_w)_{ij}\overset{\mathrm{iid}}{\sim}N(0,1),
\]
where \(\sigma_{w,N}=\bar\sigma_wN^{s_w}\). Also allow explicitly declared deterministic or zero initializations. Independent random vector sources, data, labels, batches, and auxiliary randomness must have specified joint laws.

A tied parameter is one random source, however many times it occurs. Shared data or shared backward signals must not be treated as independent sources.

Define the pseudo-Lipschitz convention by
\[
|f(x)-f(y)|
\le L\|x-y\|\bigl(1+\|x\|^p+\|y\|^p\bigr)
\]
for specified \(L,p<\infty\).

You may formulate your principal quantitative theorem for a narrower, precisely specified library, such as polynomial maps or smooth maps with derivative and moment bounds. State separately how nonsmooth gates, sign maps, and singular spectral maps are handled.

**Compilation is an obligation.** Do not assume that every graph containing Adam or an exact matrix polar factor is automatically a standard Tensor Program. Prove the required Tensor Programs/NETSOR\({}^{\top+}\) representation, invoke an exactly stated additional theorem, or isolate the missing extension. Polynomial matrix iterations and exact spectral functional calculus must be distinguished.

Graph structure and the optimizer alone cannot exclude a zero loss or adversarial labels. Include the necessary, explicit local data/loss-law conditions. Explain which checks are structural and which require a certified property of a declared law.

### 2.2 Training maps

Fix \(T<\infty\). Let \(G_t=\nabla_\theta\mathcal L_t(\theta_t)\), with batches and their coupling specified, and unroll the entire training computation for \(0\le t<T\).

Cover the following update families. All learning rates, damping scales, and deterministic normalization factors may have declared power-law dependence on \(N\).

- **SGD:** \(U_t=G_t\), \(\theta_{t+1}=\theta_t-\eta_tU_t\).
- **Momentum SGD:** \(M_{t+1}=\beta M_t+G_t\), \(M_0=0\), \(U_t=M_{t+1}\).
- **Adam:** entrywise
  \[
  M_{t+1}=\beta_1M_t+(1-\beta_1)G_t,\qquad
  V_{t+1}=\beta_2V_t+(1-\beta_2)G_t^{\odot2},
  \]
  with zero initial states,
  \[
  \widehat M_{t+1}=\frac{M_{t+1}}{1-\beta_1^{t+1}},
  \qquad
  \widehat V_{t+1}=\frac{V_{t+1}}{1-\beta_2^{t+1}},
  \qquad
  U_t=\frac{\widehat M_{t+1}}
  {\sqrt{\widehat V_{t+1}}+\varepsilon_{t,N}}.
  \]
- **Sign-type maps:** \(U_t=\operatorname{sign}(H_t)\), where
  \[
  H_t=\sum_{s\le t}a_{ts}G_s
  \]
  has specified coefficients. This includes sign descent and specified filtered-gradient variants. Use \(\operatorname{sign}(0)=0\).
- **Orthogonalized maps:** for a matrix argument \(H_t\), distinguish:
  1. its exact polar factor \(Q_t\), defined by replacing each positive singular value by \(1\) and each zero singular value by \(0\);
  2. an explicitly specified finite polynomial iteration, for example
     \[
     X_0=\frac{H_t}{\|H_t\|_F+\varepsilon_{F,N}},
     \qquad
     X_{j+1}=\tfrac32X_j-\tfrac12X_jX_j^\top X_j,
     \quad 0\le j<J,
     \]
     followed by a specified deterministic scaling.

State the admissible ranges of all parameters. Any decay, extra normalization, rank truncation, or parameter constraint used in an example must be included in its actual update map.

### 2.3 Exact contributions, rather than formal exponent terms

For a tensor \(Z\) with \(d_N\) entries, define
\[
\langle Z,Z'\rangle_N=\frac1{d_N}\sum_i Z_iZ'_i,
\qquad
\|Z\|_N^2=\langle Z,Z\rangle_N.
\]
These are uncentered quantities.

Evaluate a tensor \(Y_t\) using \(\theta_t\), with its test input and evaluation randomness coupled identically between the two evaluations. Study both
\[
\Delta_tY_N=Y_{t+1}-Y_t
\quad\text{and}\quad
\Delta_{0,T}Y_N=Y_T-Y_0.
\]
“Initialization” includes the first update computed at \(\theta_0\). Forward tensors, reverse-mode tensors, parameter gradients, and optimizer states may all be observables of the augmented graph.

Every decomposition \(\Delta Y_N=A_N+R_N\) must be an exact identity. Specify a deterministic tagging rule, independent of the realized randomness. One permissible rule is to order parameter blocks, telescope the evaluations obtained by replacing those blocks successively, select a declared subset of the resulting increments for \(A_N\), and put the rest in \(R_N\).

Primitive algebraic decompositions are also allowed. For example, with \(W_t=W_0+H_t\),
\[
\Delta(Wx)
=(\Delta W)x_t+W_0\Delta x+H_t\Delta x+(\Delta W)\Delta x,
\tag{1}
\]
and
\[
\Delta(ab)=(\Delta a)b+a(\Delta b)+(\Delta a)(\Delta b).
\tag{2}
\]
Include activation and normalization changes exactly; do not discard them as “higher order” without a uniform estimate.

An **attained scale** \(s_N=N^e\) for \(A_N\) means a proved bound
\[
0<a_-\le s_N^{-2}\mathbb E\|A_N\|_N^2\le a_+<\infty.
\]
The remainder has the same upper exponent when
\[
s_N^{-2}\mathbb E\|R_N\|_N^2\le b_+<\infty.
\]
Require substantive results in the genuinely co-leading case where the remainder also has a positive limiting energy. A solution based only on making it lower order is insufficient.

When a joint row limit exists, denote its normalized contributions by \(\mathsf A,\mathsf R\), including their finite kept indices, and define
\[
a=\mathbb E\|\mathsf A\|^2,\qquad
b=\mathbb E\|\mathsf R\|^2,\qquad
c=\mathbb E\langle\mathsf A,\mathsf R\rangle.
\]
Specify the averaging over kept indices. Distinguish deterministic limits from limits conditional on a shared random environment. A positive random coefficient is not automatically bounded below by a deterministic constant.

Also consider a specified linear observation \(\mathcal O_N\), such as a readout or contraction. A lower bound for the full tensor norm does not automatically imply a lower bound after this observation. Apply the theorem to the observed contributions themselves when a downstream reader requires that conclusion.

## 3. Established results available as givens

Use the following results without reproving them. Their restrictions are part of their statements. The labels P39, P40, P41, and P44 are provenance labels, not documents you need to access.

### 3.1 Elementary non-cancellation results already available

For square-integrable scalar or vector-valued \(A,R\):

- If
  \[
  \mathbb E\langle A,R\rangle
  \ge-\rho\sqrt{\mathbb E\|A\|^2\,\mathbb E\|R\|^2},
  \qquad 0\le\rho<1,
  \]
  then
  \[
  \mathbb E\|A+R\|^2
  \ge(1-\rho)\bigl(\mathbb E\|A\|^2+\mathbb E\|R\|^2\bigr).
  \]
- Pairwise nonnegative uncentered cross moments imply that a sum’s second moment is at least the sum of its constituents’ second moments.
- If \(4\mathbb E\|R\|^2\le\mathbb E\|A\|^2\), then
  \[
  \mathbb E\|A+R\|^2\ge\tfrac14\mathbb E\|A\|^2.
  \]
  Thus strict exponent dominance already solves the unequal-exponent case.
- A genuinely fresh centered Gaussian linear term has zero cross moment with quantities measurable independently of its Gaussian source. This remains valid conditionally, provided all multipliers are measurable with respect to the conditioning field.

The requested advance is to derive useful hypotheses of this kind from graphs and training maps, especially after training has coupled their random sources.

### 3.2 P39: corrected Gaussian reuse theorem

Consider a finite moment-free program using standardized matrices
\(\mathcal W_w/\sqrt{n_{I(w)}}\). Instruction \(k\) multiplies an input \(X_k\) by a matrix in either orientation. Two instructions are in the same class when they use the same matrix in the same orientation; they are opposite when they use the same matrix in opposite orientations.

Set
\[
q_k=\frac{n_{\mathrm{in}(k)}}{n_{I(w(k))}},\qquad
h_k=\frac{n_{\mathrm{in}(k)}}{n_{\mathrm{out}(k)}},\qquad
a_k=\sqrt{q_kh_k}.
\]
The inputs \(X_k\) are functions of earlier limit rows in their input space.

Within each class, let
\[
\Gamma_{ku}=\mathbb E[X_kX_u]=\sum_s L_{ks}L_{us}
\]
be its Gram matrix and its ordered Cholesky factor. Zero pivots are permitted. Set \(\lambda_k=1/L_{kk}\) when \(L_{kk}>0\), and \(0\) otherwise, and define
\[
\mathrm{res}_k=X_k-\sum_{u<k,\ \mathrm{same}}L_{ku}\mathrm{dir}_u,
\qquad
\mathrm{dir}_k=\lambda_k\mathrm{res}_k,
\qquad
c_{tk}=\mathbb E[\xi_t\mathrm{res}_k].
\]
Here \(\xi_k\) are independent standard Gaussian seeds, assigned to the output space of instruction \(k\). The corrected limit recursion is
\[
\gamma_s=\lambda_s\left(
L_{ss}\xi_s+\sqrt{h_s}
\sum_{t<s,\ \mathrm{opp}}c_{ts}\mathrm{dir}_t
\right),
\]
\[
Z_k=\sqrt{q_k}\left(
\sum_{s<k,\ \mathrm{same}}L_{ks}\gamma_s+L_{kk}\xi_k
\right)
+a_k\sum_{t<k,\ \mathrm{opp}}c_{tk}\mathrm{dir}_t.
\]
Writing
\[
\widehat Z_k=\sqrt{q_k}\sum_{s\le k,\ \mathrm{same}}L_{ks}\xi_s,
\qquad
\dot Z_k=Z_k-\widehat Z_k,
\]
one has, for every orientation ordering,
\[
\dot Z_k
=a_k\sum_{t<k,\ \mathrm{opp}}
\mathbb E[\xi_tX_k]\mathrm{dir}_t,
\]
\[
\mathbb E\widehat Z_k^2=q_k\mathbb EX_k^2,\qquad
\mathbb E\dot Z_k^2
=a_k^2\sum_{t<k,\ \mathrm{opp}}\mathbb E[\xi_tX_k]^2.
\]
A zero-pivot seed is unused by later rows, so these formulas include singular Grams.

If, for each matrix separately, all forward uses precede all transpose uses, then for a transpose use of a matrix with aspect ratio
\(\rho=n_O/n_I\),
\[
\mathbb E[\widehat Z_k\dot Z_k]=0,\qquad
\mathbb EZ_k^2=\rho Q+\rho^2P,
\]
where
\[
Q=\mathbb EX_k^2,\qquad
P=\sum_{t\text{ forward use of this matrix}}
\mathbb E[\xi_tX_k]^2\in[0,Q].
\]
Consequently,
\[
\rho Q\le\mathbb EZ_k^2\le\rho(1+\rho)Q.
\tag{3}
\]
Without this ordering, the sharp universal bounds are only
\[
q_k(1-\sqrt{h_k})_+^2\mathbb EX_k^2
\le\mathbb EZ_k^2
\le q_k(1+\sqrt{h_k})^2\mathbb EX_k^2.
\tag{4}
\]
Sharpness is over finite programs of unrestricted length. For square matrices the universal lower coefficient is zero.

For a vector \(Y\) whose gradient \(G\) arrives only through a fixed finite set of such linear consumers, the same per-matrix ordering gives
\[
\frac{\mathbb E[GY]^2}{\mathbb EG^2\,\mathbb EY^2}
\le1-\prod_{\text{distinct consumer matrices }w}(1+\rho_w)^{-1}.
\tag{5}
\]
Repeated consumers of one matrix are aggregated. The sharper bound
\[
\frac{\sum_w\rho_w}{1+\sum_w\rho_w}
\]
requires additional joint independence of \(Y\) and the consumer forward directions from all consumer transpose Gaussian seeds; a sufficient chronological condition is that every consumer forward precedes every consumer transpose.

The master theorem gives empirical pseudo-Lipschitz convergence, including singular Grams. Its finite causal NETSOR\({}^{\top+}\) extension permits jointly pseudo-Lipschitz dependence on earlier empirical moments, frozen at their limits. RMS division requires a positive limiting denominator: positive regularization suffices, while unregularized RMS requires positive limiting mean square.

These are qualitative convergence results, not general finite-width rates. A zero limiting RMS denominator cannot be repaired merely by declaring \(0/0=0\). Training can destroy the orientation ordering in (3).

### 3.3 P40: first-step magnitude, weighted support, and spectral overlap

For a fixed number \(P\) of positions, let a gradient matrix have entries
\[
G_{ij}=U_i^\top V_j,\qquad U_i,V_j\in\mathbb R^P,
\]
and let \(x_j\) be a tested input. Assume convergence of the transformed empirical laws and all moments used below, with almost-everywhere continuity at the relevant gates and thresholds. Independence of the two finite-width arrays is not required.

For the limiting marginal laws define
\[
C_U=\mathbb E[UU^\top],\quad
C_V=\mathbb E[VV^\top],\quad
q=\mathbb EX^2>0,
\]
\[
S=\operatorname{tr}(C_UC_V),\quad
m=\mathbb E[VX],\quad
C_{V,X}=\mathbb E[X^2VV^\top],
\]
\[
\omega(E)=q^{-1}\mathbb E[X^2\mathbf1_{\{V\in E\}}],
\quad
H=C_U^{1/2}C_VC_U^{1/2},
\quad b=C_U^{1/2}m.
\]
The \(U\)-law and the weighted \((V,X)\)-law are combined by their product when evaluating the following population expressions.

When \(S>0\), the input-energy-weighted fraction of entries below \(z\,\mathrm{rms}(G)\) converges at positive continuity thresholds to
\[
F(z)=
\mathbb E_{\mathcal L(U)\otimes\omega}
\mathbf1_{\{|U^\top V|\le z\sqrt S\}}.
\]
Its zero-threshold limit satisfies
\[
1-F(0)>0
\iff \omega(V\notin\ker C_U)>0
\iff \operatorname{tr}(C_UC_{V,X})>0,
\tag{6}
\]
when the indicated moments are finite.

At positive spectral continuity thresholds, the fraction of tested-input energy in right singular directions whose singular value divided by \(\|G\|_F\) is at least \(\delta\) converges to
\[
\mathcal E(\delta)=
\frac1q\,b^\top H^\dagger
\mathbf1_{[\delta^2S,\infty)}(H)b.
\tag{7}
\]
Here \(H^\dagger\) is the Moore–Penrose pseudoinverse. In particular,
\[
\exists\delta>0:\mathcal E(\delta)>0
\iff m^\top C_Um>0.
\tag{8}
\]
If \(C_U^{1/2}\) is injective on \(\operatorname{range}C_V\), a training coordinate \(X=V_p\), \(q>0\), has total positive-spectrum overlap \(1\).

The strict hierarchy is
\[
m^\top C_Um>0
\Longrightarrow
\operatorname{tr}(C_UC_{V,X})>0
\Longrightarrow S>0,
\tag{9}
\]
and both converses fail. Nonzero gradient energy alone does not establish useful weighted entry magnitudes or tested-input spectral overlap.

For example,
\[
U=(1,-1),\quad V=(|Z|,(-Z)_+),\quad X=V_2,\quad Z\sim N(0,1),
\]
has \(S=q=1/2\), yet \(U^\top V=Z_+\), so the gradient vanishes wherever the tested input carries energy.

For entrywise damping
\[
D_{ij}=\frac{G_{ij}}{|G_{ij}|+\varepsilon},
\qquad \varepsilon\le d\,\mathrm{rms}(G),
\]
a tested-input-energy-weighted share \(\eta\) of entries above
\(z\,\mathrm{rms}(G)\) gives weighted squared step magnitude at least
\[
\eta\left(\frac z{z+d}\right)^2.
\tag{10}
\]

A Frobenius damping floor likewise requires a positive gradient scale measured relative to the damping scale. A fixed-rank or positive-Frobenius statement alone gives neither a useful spectral band nor overlap with the tested input.

Directional small-ball bounds alone do not supply a polynomial weighted threshold rate: extra weighted negative moments or comparable radial control are needed. ReLU has partial-inactivity atoms when \(P\ge2\). Covariance bounds alone do not supply uniform anti-concentration or growing-\(P\) convergence.

These results concern first-step magnitude and overlap. They do not prove later-step momentum non-cancellation or coherent action of the signed matrix.

### 3.4 P41: actual sign response and coordinate dependence

Let
\[
\mu=\mathbb E[x\operatorname{sign}(cx+R)],\qquad
\mathbb Ex^2=1,\quad \mathbb Ex^4\le\kappa.
\]
If, conditionally on \(x\), \(R\) is symmetric and log-concave with
\[
\operatorname{Var}(R\mid x)\in[v/C,Cv],
\qquad v>0,\ C\ge1,
\]
then
\[
\frac{2}{3\sqrt{3\kappa C}}
\frac{|c|}{\sqrt{c^2+v}}
\le|\mu|
\le
\sqrt{1+2C}\frac{|c|}{\sqrt{c^2+v}},
\qquad
\operatorname{sign}\mu=\operatorname{sign}c.
\tag{11}
\]
There are corresponding theorems under explicit symmetric conditional small-ball assumptions. Variance and symmetry alone are insufficient; median zero and radial small-ball control alone are also insufficient. The order \(\kappa^{-1/2}\) in a uniform lower constant is necessary.

For independent pairs \((x_j,R_j)\), not necessarily identically distributed, satisfying these hypotheses with common \(c,v,\kappa,C\), set
\[
y=\sum_{j=1}^n x_j\operatorname{sign}(cx_j+R_j),
\quad
\rho^2=\frac{c^2}{c^2+v},
\quad D=n+n^2\rho^2.
\]
Then
\[
\frac4{27\kappa C}D
\le\mathbb Ey^2\le(1+2C)D,
\tag{12}
\]
and
\[
\Pr\left\{y^2\ge\frac2{27\kappa C}D\right\}
\ge
\frac1{4(\kappa+6+2\sqrt{\kappa+3})}.
\tag{13}
\]
Arbitrary uniform high confidence is false. Writing
\(a=2/(3\sqrt{3\kappa C})\) and
\(P_{\mathrm{eff}}=\rho^{-2}\), a valid coherent-regime replacement is
\[
\frac n{P_{\mathrm{eff}}}\ge\frac4{a^2\delta}
\Longrightarrow
\Pr\{y^2\ge a^2D/8\}\ge1-\delta.
\tag{14}
\]

For centered jointly Gaussian position inputs of covariance \(\Sigma\), fixed backward coefficients \(g\), and tested coordinate \(1\), assume
\(\Sigma_{11}>0\), \(Q=g^\top\Sigma g>0\). Gaussian regression gives
\[
c=\frac{(\Sigma g)_1}{\sqrt{\Sigma_{11}}},
\quad v=Q-c^2,
\quad
P_{\mathrm{eff}}=\frac{Q\Sigma_{11}}{(\Sigma g)_1^2},
\]
with \(P_{\mathrm{eff}}=\infty\) at \(c=0\). Including \(v=0\),
\[
\mu=\sqrt{2/\pi}\,\frac c{\sqrt Q},
\qquad
\mathbb Ey^2=n+\frac2\pi n(n-1)\rho^2.
\tag{15}
\]
Exclude \(Q=0\) from positive action lower bounds.

Beyond Gaussian regression, the coherent term is governed by the **actual transform response** \(\mu\), not by covariance alone. With iid coordinate pairs and atomless nonzero gradients,
\[
\mathbb Ey^2=n+n(n-1)\mu^2.
\tag{16}
\]
For independent \(Z_1,Z_2\sim N(0,1)\), tested input
\[
x=\frac{\tanh(sZ_1)}{\sqrt{\mathbb E\tanh^2(sZ)}},
\qquad
G=\tanh(sZ_1)+2\tanh(sZ_2),
\]
the covariance-based \(P_{\mathrm{eff}}\) equals \(5\), but
\[
\mathbb E[x\operatorname{sign}(G)]
\sim
\sqrt{2/\pi}\,\frac{\operatorname{artanh}(1/2)}s\to0.
\tag{17}
\]
Other tanh families give an unbounded ratio or the wrong covariance-predicted sign, with input kurtosis at most \(3\).

Scalar marginal hypotheses do not establish the sum theorem under arbitrary coordinate dependence, even with iid tested inputs. Conditional-independence theorems and aggregate covariance/fourth-moment certificates are available, but their joint-law hypotheses must be proved rather than inferred from conditioning on backward coefficients.

### 3.5 P44: operator certificates and their limitations

For \(U\in\mathbb R^{m\times n}\), define
\[
\|U\|_{\mathrm R}=\sqrt{n/m}\,\|U\|_{\mathrm{op}}.
\]
If \(\|U\|_F^2=mn\), then
\[
\max\{\sqrt n,n/\sqrt m\}\le\|U\|_{\mathrm R}\le n.
\tag{18}
\]
The upper equality holds exactly for rank one. Equal positive singular values on rank \(r\) give exactly \(n/\sqrt r\).

For iid Rademacher matrices, or Gaussian matrices subsequently normalized to entry RMS one,
\[
\|U\|_{\mathrm R}
=\sqrt n(1+\sqrt{n/m})(1+o_{\mathbb P}(1)).
\tag{19}
\]
The globally normalized Gaussian entries are dependent. Arbitrary finite-variance iid draws followed by normalization need not satisfy this scale.

For the Gaussian sign model
\[
S_{ij}=\operatorname{sign}(g_i^\top\Lambda^{1/2}h_j),
\]
where \(g_i,h_j\) are independent standard Gaussian vectors and
\(0\ne\Lambda\succeq0\), define
\[
u=\frac{\Lambda^{1/2}g}{\|\Lambda^{1/2}g\|},
\quad Q_{\mathrm{ang}}=\mathbb E[uu^\top],
\quad \theta=\|Q_{\mathrm{ang}}\|_{\mathrm{op}},
\quad P_*=\theta^{-1},
\]
\[
F=\max\{\sqrt{mn\theta},\sqrt m+\sqrt n\},
\qquad k=\min(m,n).
\]
Uniformly in active dimension and covariance,
\[
\Pr\left\{
\frac F{64\pi^{3/2}}\le\|S\|_{\mathrm{op}}\le512F
\right\}
\ge1-6e^{-k/(128\pi^2)}.
\tag{20}
\]
Thus
\[
\|S\|_{\mathrm R}\asymp
\max\left\{\frac n{\sqrt{P_*}},
\sqrt n(1+\sqrt{n/m})\right\}.
\tag{21}
\]
For a standardized linear Gaussian tested direction \(v\), the consistently averaged regression convention is
\[
P_{\mathrm{eff}}(v)^{-1}=v^\top Q_{\mathrm{ang}}v,
\]
so \(P_*\le P_{\mathrm{eff}}(v)\). A nominal tested gain
\[
\gamma_{\mathrm{test}}=\frac n{\sqrt t},
\qquad t=\min(P_{\mathrm{eff}},n),
\]
controls the operator within a width-independent factor exactly at the scale level when
\[
t=O(P_*),\qquad t=O(m).
\tag{22}
\]
A sign matrix can be rank one with \(P_*=1\) while every coordinate-position test has \(P_{\mathrm{eff}}=P\). Tested-position gains alone therefore do not certify an operator norm.

For a branch \(b(x)=W_2\phi(W_1x)\), put
\[
D=\operatorname{diag}\phi'(W_1x),\quad
D_0=\operatorname{diag}\phi'(W_1^0x),
\quad \|\phi'\|_\infty\le\beta,
\]
and write \(\Delta W_i=\eta_iU_i\),
\(q_i=\|U_i\|_{\mathrm R}\),
\(g_i=\|W_i^0\|_{\mathrm R}\),
\(\zeta=\|D-D_0\|_{\mathrm{op}}\).
The full Jacobian change is
\[
J_{\mathrm{full}}
=\Delta W_2DW_1^0+W_2^0D\Delta W_1
+\Delta W_2D\Delta W_1
+W_2^0(D-D_0)W_1^0,
\]
and
\[
\|J_{\mathrm{full}}\|_{\mathrm R}
\le
\beta\left(
|\eta_2|q_2g_1+|\eta_1|g_2q_1+
|\eta_1\eta_2|q_1q_2
\right)+g_2g_1\zeta.
\tag{23}
\]
If \(\phi'\) is \(M_\phi\)-Lipschitz,
\[
\zeta\le
\min\{2\beta,M_\phi\|\Delta W_1x\|_\infty\}.
\tag{24}
\]
Gate changes can contribute at first order.

For square residual maps \(A_\ell=I+\kappa_\ell J_\ell\), a simultaneous certificate
\[
\|A_\ell-I\|_{\mathrm{op}}\le K/L,\qquad \ell<L,
\tag{25}
\]
gives depth-uniform upper control of propagated forcing. It does not itself prove that different forcing terms add coherently or even avoid cancellation. Initialization factors, gate changes, rectangular factors, and simultaneous probability control must all be retained.

## 4. Research questions

### 1. Identify the exact obstruction and useful certificates

Express (NC) through \(a,b,c\), and identify precisely how equal-exponent cancellation can occur. Separate exact cancellation, arbitrarily small nonzero limiting constants, and width-dependent approach to cancellation.

Develop complementary sufficient certificates, with explicit lower constants, that can be established from graph information. Investigate, without assuming they all work:

- conditional fresh innovations carrying a fixed share of the attained term’s energy;
- measure-preserving sign symmetries or parity decompositions;
- conditional variance and orthogonal-chaos projections inaccessible to the remainder;
- positive or quantitatively separated cones of optimizer responses;
- finite Gram-matrix certificates for all co-leading tagged contributions;
- algebraic or analytic nonvanishing certificates, including certified separation from exceptional parameter sets.

A generic assertion that a coefficient is nonzero is weaker than a uniform positive margin. State exactly when you obtain each. Do not require a full Gram matrix to be positive definite when the relevant coefficient vector can be controlled under a weaker condition.

### 2. Make the conditions genuinely graph-checkable

Give a finite certificate language and a terminating, sound procedure that either proves the required margin or reports an unresolved obligation.

Specify:

- what is read from graph syntax and random-source provenance;
- what is propagated through forward, reverse, and optimizer-state computations;
- which local moment, response, small-ball, or spectral-overlap facts must be supplied;
- how such local facts can themselves be certified for a meaningful finite library;
- how matrix reuse, shared data, multiple consumers, and data-dependent mixing coefficients are tracked.

A conservative sufficient-condition checker may reject valid graphs. Completeness is not required. Decidability for arbitrary black-box pseudo-Lipschitz functions must not be asserted without proof.

An inequality involving an unknown limiting covariance is an intermediate obligation, not a graph certificate, unless you show how the proposed finite procedure verifies it.

### 3. Prove persistence through actual training

Establish results at initialization and after an arbitrary prescribed fixed \(T\), using the actual optimizer recursions.

For each optimizer family:

1. derive or justify the joint limit needed for the tagged contributions;
2. establish at least one substantive non-cancellation criterion;
3. give a nontrivial graph class where the criterion is verified;
4. explain whether it survives overlapping random-source dependence created by training.

At least one main result must cover genuine trained reuse beyond the forward-before-transpose ordering of P39. Merely applying P39 to a fresh initialization calculation does not settle the training problem.

For Adam and sign maps, control the actual transform response and its joint coordinate law. For orthogonalized maps, control the relevant singular band and tested-input overlap; do not replace these by rank or Frobenius positivity. Treat finite polynomial iterations separately from exact polar updates.

Analyze what optimizer monotonicity, positive pairing with the gradient, or descent of the total loss can and cannot imply for a specified tensor change. First-step positive pairing alone supplies neither a width-uniform action constant nor later-step momentum non-cancellation.

### 4. Supply the missing magnitude and projection arguments

A theorem about \(A+R\) presupposes that \(A\) itself is attained. Prove the additional local results needed to make the proposed certificates useful.

In particular, address:

- **Products:** conditions for each of
  \[
  \mathbb E[(\Delta a)^2b^2],\quad
  \mathbb E[a^2(\Delta b)^2],\quad
  \mathbb E[(\Delta a)^2(\Delta b)^2]
  \]
  to be comparable to the product of the corresponding second moments, including averaging over shared kept indices.
- **Backward action:** conditions on the output-side overlap of a grown update with a backward signal. Input-side tested alignment does not establish this.
- **Readouts:** quantitative lower bounds for the relevant projected coherence coefficient, rather than only the ambient tensor norm.
- **Activation contractions:** conditions establishing the claimed coherent or incoherent sum scale, separately from preventing cancellation with another term.
- **Momentum histories:** conditions ensuring that the leading filtered numerator survives its history. For Adam, explain why the surviving numerator occupies coordinates carrying useful tested-input energy relative to the denominator.
- **Depth sums:** distinguish retention of one forcing term from attainment of a coherent sum over depth. Near-identity transport is an upper-bound certificate, not a coherent lower-bound theorem.

Give graph-derived sufficient conditions for these statements, or identify exactly which remain additional local hypotheses.

### 5. Obtain finite-width rates and correct probability quantifiers

Under a precise quantitative subclass, prove explicit bounds of the form
\[
\Pr\left\{
\|\Delta Y_N\|_N^2
\ge c_{\mathrm{emp}}\|A_N\|_N^2
\right\}\ge1-\delta
\quad\text{for }N\ge N_0(\delta),
\tag{26}
\]
and the expectation statement (NC).

Supply explicit dependence on graph size, \(T\), aspect ratios, moment and derivative bounds, damping floors, innovation margins, Gram gaps, and any small-ball or spectral parameters used. A polynomial rate
\(CN^{-\alpha}(\log N)^b\) is desirable; prove the rate you claim.

Explain:

- which empirical moments must concentrate jointly;
- how zero Gram pivots are handled and when quantitative separation of positive pivots is needed;
- how sign discontinuities, gate boundaries, and small singular values affect the rate;
- how expectation bounds follow from convergence, including uniform integrability;
- how failure probabilities combine over all certified uses and times.

Do not infer high probability from a second-moment lower bound alone. Distinguish fixed positive probability, one-row guarantees, empirical RMS over many rows, conditional guarantees, and simultaneous guarantees.

The qualitative master theorem is not a finite-width rate theorem. If no uniform rate follows for the full stated graph class, prove a counterexample or an explicit limitation and give a narrower quantitative theorem.

Initially keep depth, \(P\), and \(T\) fixed. Any growing-depth, growing-position, or growing-time extension must have additional uniform hypotheses and its own rate and order of limits.

### 6. Give counterexamples that locate the boundary

Construct explicit computation graphs, initialization/data laws, and allowed update maps—not merely abstract choices \(R=-A\)—showing which proposed hypotheses cannot be omitted.

Include counterexamples addressing:

- exact structural cancellation and cancellation at exceptional base constants;
- failure of a uniform margin despite non-cancellation at every individual parameter value;
- loss of P39’s ordering under training;
- nonzero gradient or attained entry magnitudes without tested-use attainment;
- covariance-based sign coherence without actual transform coherence;
- favorable scalar marginals without a suitable joint coordinate law;
- momentum histories with cancelling leading terms;
- spectral rank or operator upper control without tested-input overlap;
- magnitude conspiracy in products or concentration on inactive gates;
- near-identity transport with cancelling depth forcing;
- ambient norm attainment destroyed by a specified readout.

Reuse the established counterexamples where appropriate, but add graph-realizable counterexamples needed for your new conditions. Distinguish genuine obstructions from restrictions introduced only by your proof technique.

### 7. Verify representative graph classes

Work through explicit positive examples covering all four optimizer families and including residual addition, a product or gated branch, a readout, and tied or repeated matrix use.

For each example, display:

- the exact tagged \(A_N,R_N\);
- the common width exponent;
- the certificate and every local law condition;
- the resulting constants and width threshold;
- the particular assumption readings it resolves.

Do not obtain every example by deleting the remainder, making it lower order, or inserting fresh independent noise after every training step. Include genuinely co-leading, dependent contributions.

## 5. Required complete end-goal theorem

End with one theorem assembling the results into a usable statement, rather than leaving disconnected lemmas.

Specify an explicit, non-tautological class of graph/update certificates \(\mathscr C\). For an accepted graph, declared law, optimizer, fixed horizon \(T\), tagged observable, and prescribed parameter domain, the theorem should imply:

1. existence and a precise description of the relevant joint width limit;
2. a proved attained contribution at scale \(N^e\);
3. an explicit \(c_{\mathrm{nc}}>0\) and \(N_0\) giving (NC);
4. a finite-width executed guarantee such as (26), with its exact probability scope;
5. sound composition through the downstream observations for which lower bounds are claimed;
6. a finite method that produces the certificate or names the remaining obligation.

State whether constants hold at every base constant, only generically, on a specified compact set separated from an exceptional locus, or conditionally on a declared event. Any claimed uniformity must appear in the theorem’s quantifiers.

If the full requested scope is impossible, label that scope REFUTED or OPEN and still give the strongest complete theorem you can prove for a substantive checkable subclass.

## 6. Exact assumption families to discharge

Use the following names and meanings. Report discharge **per certified reading**, not globally by family name.

| Assumption family | Meaning and required distinction |
|---|---|
| **“attained part not cancelled”** and **“attained change not cancelled”** | A gradient or tensor-change reader uses an attained contribution as a lower bound for the whole when its remainder is not strictly smaller. The main theorem should replace this premise at each accepted tie. |
| **`BACKWARD_ALIGNMENT` — backward alignment** | A grown weight’s transpose acts on a backward signal with the declared update-structure gain, with fans exchanged. A tied attained alternative may make this lower-side premise unnecessary for the whole gradient; that does not prove the grown contribution’s own alignment. State which conclusion you obtain. |
| **Readout coherence; readout coherence, generic constants** | A coherent readout reading requires its normalized coefficient, of the form \(n^{-1}\sum_j Z_{W,j}\Delta x_j\), bounded away from zero. A tensor-norm theorem alone does not discharge this. Distinguish all-constant, generic, and uniformly separated results. |
| **`ACTIVATION_ALIGNMENT` — activation alignment** | A contraction over \(K\) entries has the declared coherent \(K\) gain or incoherent \(\sqrt K\) gain. Non-cancellation of two contributions alone does not establish either gain; identify when a separately attained alternative suffices for the consumer’s lower bound. |
| **`GROWN_MAP_ATTAINMENT` — grown-map attainment** | A propagated grown-map depth sum reaches its claimed coherent scale. State whether you prove only a fixed-depth lower bound, retention of one term, or the stronger coherent depth scaling. |
| **`PRODUCT_CHANGE_MOMENTS` — product change moments** | Each product-change term has second moment comparable to the product of its factors’ second moments, without concentration where the other factor is small or an uncontrolled magnitude conspiracy. The main sum theorem does not automatically prove this constituent premise. |
| **`TESTED_USE_NONCANCELLATION` — tested-use noncancellation** | A sign-like matrix update has RMS action at least a fixed fraction of \(\mathrm{rms}(U)\mathrm{rms}(x)\sqrt{n+n^2/P_{\mathrm{eff}}}\), including the fluctuation term, under its specified joint law. Separate actual-response coherence from covariance declarations and match the probability quantifiers to the claimed reading. |
| **`MOMENTUM_NONCANCELLATION` — momentum numerator noncancellation** | A filtered gradient numerator retains the largest history exponent because its leading contributions do not cancel. A norm lower bound must be strengthened to the useful weighted-coordinate or spectral statement where a normalized optimizer requires it. |

Also explain any narrower consequences for:

- **`ATTAINED_STEP_MAGNITUDE`**, requiring useful weighted entry or singular-direction magnitude;
- **`UPDATE_INPUT_ALIGNMENT`**, requiring overlap with the update’s input-side history;
- **`CONDITIONAL_GAUSSIAN_UPDATE_COHERENCE`**, which must be replaced by actual-response conditions outside the justified Gaussian class;
- **`RANDOM_BACKWARD_INDEPENDENCE`**, already supported by P39 under its ordering, without claiming training-time independence;
- **`GROWN_MAP_NEAR_IDENTITY`**, an operator upper-bound premise distinct from grown-map attainment.

Finally identify how your theorem strengthens the existing generic claims `noncancel_correlated`, `noncancel_sum`, `noncancel_strict_dominance`, and fresh-weight conditioning, and how it supplies lower-bound witnesses for gradient/change attainment and maximality.

An upper-only constituent may remain upper-only while the **whole sum** becomes attained through a surviving alternative. Preserve that distinction throughout.