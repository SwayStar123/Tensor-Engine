# P493 — A must-reach certificate for scalar programs

**Verdict.** There is a one-pass, one-sided **almost-sure** checker. It can certify a *particular matrix entry* of the slot Jacobian. Use exact evaluations of a value-and-tangent program, not a union of supports. For the square root in the question one can even check a **root-free analytic obstruction to a zero tangent**. A separate, simpler block rule uses injectivity of the differential of the normalizer.

Three qualifications matter:

* Densities of the individual entries are not enough for the general analytic argument. Use a **joint** density of the free coordinates, after accounting for sharing.
* The requested almost-sure ReLU verdict is false, even for independent standard Gaussians. For those Gaussians the scalar example has reach probability **1/2**. I give it a positive-probability verdict, not a must verdict.
* Local reach is not a theorem about an arbitrary loss. A genericity or nonannihilation condition on the **total** upstream gradient is necessary.

Below, `false` means **not certified**, not “dead.” No decision of general elementary-function identity is required.

## 1. Statement and its use

### Real executions

Fix finite, strictly positive axis sizes $n_a$. The entries on a list of distinct labels $L$ are indexed by $I_L=\prod_{a\in L}\{0,\ldots,n_a-1\}$; $I_\varnothing$ is a singleton. Write $0_L$ for the all-zero index. All occurrences of a slot read the same storage. A broadcast reads the coordinate obtained by restriction to the source labels, **not** a fresh random variable. In the fragment below each slot has one label layout. Distinct storage coordinates of the slots form a vector $z\in\mathbb R^d$, in any fixed order. The init law $\mu$ satisfies
$$
\mu\ll\lambda_d .
$$
Here $\lambda_d$ is product Lebesgue measure. Independence, a strictly positive density, and full support are **not** needed here. Use exact real arithmetic. Fixed external data, including the value of `epsilon`, are fixed when making this assertion. One may condition on external data if the hypotheses hold for almost every conditioning value and then integrate.

This is a contract on the scalar projection and its environment. In particular:

* Slot entries here are free real coordinates. An input bound need not be used by the checker. A zero initialization, a discrete input, or graph-generated inputs with deterministic relations need not meet the density contract. One can instead substitute their actual generating expressions in free coordinates and prove a certificate there, preserving the intended tangent seeds. For a trainable but deterministically initialized value, its *base value* and its *tangent seed* must be specified separately.
* A `fixed` flag about two executions is not a derivative rule. A queried parameter must really be differentiated, and for the SGD conclusion it must be trained. A fixed table is not a free parameter. If two differently named slots alias, either model the tying and its tangent explicitly or do not use the theorem.
* Marginal densities do not suffice: for $F=p(x-y)$, take $x=y=X$ and $p$ independent of $X$, both standard normal. All marginals have densities and the formal partial $x-y$ is nonzero at some real points, but it is zero almost surely. With independent $x,y,p$ it is nonzero almost surely. Thus even the correct yes/no answer for this term can depend on information missing from the marginals.

### Which derivative?

At base $z$, evaluate the values $V_i(z)$ in topological order, with `stop` the identity. For differentiation make a second function of a perturbation $h$ of slot $k$: read the perturbed slot everywhere, but replace each `stop(t)` by the **constant** $V_t(z)$ from the base run. External data stay fixed. Define $J_k(z)$ as the derivative at $h=0$ of the last tensor in this function, with outputs as rows. This is the real AD Jacobian; without detachments affecting the slot it is the ordinary partial Jacobian. For example `stop(p)` has ordinary value-function derivative 1 but AD derivative 0; `p - stop(p)` has identically zero value but AD derivative 1. A claim about the ordinary derivative alone cannot have the required stop verdicts.

Call an execution regular if all differentiated primitives are in their indicated smooth regions, including the intermediate operations of the literal tape. The checker below proves, for each compatible layout and external data,
$$
\boxed{\quad\texttt{mustReach}(p,k)=\texttt{true}
\quad\Longrightarrow\quad
\mu\{z:\text{regular and }(J_k(z))_{o_0,j_0}\ne0\}=1,\quad}
\tag{1}
$$
where $o_0=0_{L_{\rm out}}$ and $j_0=0_{L_k}$. Thus the seed is the **single entry** $e_{j_0}$. We do not test only the all-ones direction; for instance centring kills that direction even when the Jacobian is nonzero. A weaker block version below proves $J_k e_{j_0}\ne0$ a.s. without specifying a row. At exceptional points one may make any measurable totalization, for example use zero for an undefined derivative. The formulas and tests defining the regular set are Borel.

### The consumer lemma

Let $G$ be the total cotangent at this output, and suppose the whole loss gradient for this parameter is $J_k^T G$. This last hypothesis requires accounting for **all** uses of the parameter, including other paths, tying and any direct loss dependence. For plain, unconstrained, real SGD with nonzero step size $\eta$,
$$
\Delta\theta_k=-\eta J_k^T G.
$$
The transpose is forced by the chain rule on the frozen tape: the loss differential on a slot direction $h$ is $\langle G,J_kh\rangle=\langle J_k^T G,h\rangle$. At a fixed regular $z$, if $J_k\ne0$, some column $v$ is nonzero and $\ker J_k^T\subseteq\{g:v^Tg=0\}$. The latter is Lebesgue null: holding all but a coordinate with $v_i\ne0$ fixed leaves a singleton section; apply Tonelli. If $J_k=0$, every $g$ is killed. Consequently:

1. Under a conditional density of $G$ given $z$, or just conditional probability zero of the kernel whenever $J_k\ne0$ (a.e.), **the probabilities of movement and of $J_k\ne0$ are equal**. Indeed condition on $z$ and integrate the two cases. With (1) and a conditional density even entry $j_0$ moves a.s.
2. There is also a generic-*fixed*-cotangent interpretation. For Lebesgue-a.e. fixed $g$, the event $J_k\ne0,\ J_k^Tg=0$ has $\mu$-measure zero. Integrate its measurable indicator first in $g$, obtaining zero, then in $z$ in the reverse order. Such $g$ is the upstream gradient of a linear loss. The analogous argument works for a generic fixed input direction.
3. For an actual loss the exact a.s. requirement is $G\notin\ker J_k^T$ a.s. Equivalently one needs $J_k\ne0$ a.s. and no annihilation on that event up to null sets. For positive probability one needs a positive-measure set of bases with positive conditional probability of nonannihilation. Under the genericity in 1, **$J_k\ne0$ a.s. (respectively with positive probability) is the weakest local condition**, necessary and sufficient. No condition on the local Jacobian alone suffices for arbitrary losses.

For example, $F(p)=(p,p)$ with loss $F_1-F_2$ gives zero gradient. Even an unconditionally full-dimensional $G$ need not work: $F=(px,py)$, $G=(y,-x)$ with independent standard normal $x,y,p$ gives zero parameter gradient. A loss with an additional input can supply this $G$. A downstream stop also kills reach. For a finite list of parameters one may intersect probability-one conclusions; individual positive probabilities do not even guarantee simultaneous positive probability (use complementary gates).

A signed expectation is not the criterion: the derivative $x$ of $xp$ can be centred and nonzero a.s. Positive expectation of $\min(1,\|J_k\|_F^2)$ is equivalent only to positive probability of reach, by nonnegativity and the union of the level sets $\{\min(1,\|J_k\|_F^2)\ge 1/m\}$, $m\ge1$. Neither finite-width a.s. nonvanishing nor this moment bounds the update away from zero in a scaling limit (consider $p/n$). Nor does parameter movement alone assert a nonzero finite change of the op's output.

In this checkout, `Core/ScalarApi.lean` exports dead bits by negating membership in `j.live`; `Proofs/Core/ScalarJet.lean`'s `Sound.dead` has the implication in that direction only. `Core/Witness.lean`'s `live` and `EndToEnd.Scope.live` concern the certificate's **Boolean** `g.live`. A bridge to actual movement must check the program/slot and execution contracts and the upstream condition, not just re-prove that Boolean. This answer does not infer a quantitative end-to-end scaling theorem from (1).

## 2. Analytic lemma used by the checker

**Lemma 1 (witness to almost everywhere).** If $f:\mathbb R^d\to\mathbb R$ is continuous and analytic on every coordinate line, and $f(w)\ne0$ at one point, then $\lambda_d\{f=0\}=0$. In particular this holds for a globally real-analytic $f$.

**Proof.** In dimension one, zeros of a nonidentically-zero analytic function on an open interval are isolated. Indeed an accumulation at an interior point forces the function to vanish on the interval by the one-variable identity theorem. Equivalently, a first nonzero Taylor coefficient factors off a power times a locally nonvanishing function; if all coefficients vanish there is local vanishing, which continues on the interval. The isolated zeros are countable: assign each a rational-endpoint interval containing it and no other zero, choosing the first in an enumeration. Thus they are null.

Dimension zero is immediate. Write $w=(b,c)$, $f=f(x,t)$. The function $x\mapsto f(x,c)$ meets the induction hypotheses and is nonzero at $b$. Off a null set of $x$, the slice $t\mapsto f(x,t)$ is nonzero at $c$, so its zeros are null by the one-variable result. The zero set is closed, hence measurable; the product-null theorem gives the result. Absolute continuity transfers it to $\mu$. This proof also works on an open product box. For a jointly analytic function on a connected open domain, vanishing on any nonempty open box forces vanishing throughout by analytic continuation (the set of points of local vanishing is open and relatively closed by continuity of all derivatives and the Taylor expansion). Cover by countably many rational boxes inside the domain. This proves the usual connected-open version. $\square$

In particular a witness may be far outside the law's support **if the same analytic formula extends across the whole space**. On a disconnected smooth locus, testing one component need not work: $x+\sqrt{x^2}$ has derivative 2 on $x>0$ and 0 on $x<0$.

**Mathlib route** (names in the repository's Mathlib sources). Use `AnalyticOnNhd.eqOn_zero_of_preconnected_of_frequently_eq_zero` only in **one** variable, or `AnalyticOnNhd.eqOn_zero_or_eventually_ne_zero_of_preconnected` followed by `ae_restrict_le_codiscreteWithin` on `univ` (`Mathlib/MeasureTheory/Topology.lean`). Alternatively use `Set.Countable.measure_zero`. For the dimension induction represent coordinates by nested products, using `MeasureTheory.Measure.measure_prod_null_of_ae_null` in `MeasureTheory/Measure/Prod.lean`, then the defining null-set implication of `μ ≪ volume`. For joint continuation use `AnalyticOnNhd.eqOn_zero_of_preconnected_of_eventuallyEq_zero`. Accumulating zeros alone are **not** a multivariate identity theorem; $f(x,y)=x$ illustrates why the section argument is needed.

## 3. A literal `Program → Nat → Bool` checker

### 3.1 Layout check and why sizes matter

`Program.labels` gives axis **names**, not a vector of sizes. `Program.valid` by itself also does not specify the concrete indexing maps. For example, summing a broadcast $p$ over an axis and subtracting $2p$ has derivative $n-2$. One cannot just test at a convenient width. Even among nonsingletons the answer differs. Here is a **size-uniform** implementation; a size-specialized option is given in Section 6.

Check a nonempty topologically ordered tape, one label list per node with no duplicate label, legal slot numbers (`input` below arity and `param` at arity), the queried slot present, consistent slot layouts, and the argument counts and layout rules below. Impose `Program.valid` as well, taking the axis count to be one plus the maximum used name, or zero if none. Reject malformed or unsupported tapes. In particular:

* Sources take no arguments. Pointwise functions take the indicated one or two arguments; each argument's labels are a subset of the result's, with the restriction read described in Section 1. `stop` preserves the layout. Scalars/literals can be replicated. The result is the last node.
* `red sum/mean` has one source, distinct reduced axes contained in the source, result labels the remaining axes, `groups = 1`. Use the full Cartesian fibre, summing or dividing its sum by its cardinality. There are no masked, empty or grouped fibres. The contract of positive sizes ensures nonemptiness; the checker need not exploit `localOnly`, `singleton` or `nonempty`.
* `ein` has a nonempty list of factors, result labels contained in their union, and sums the product over the union minus the result labels. Reads use the same assignment of indices on shared labels. No hidden ties, diagonals, reindexings or extra coefficients. Empty lists of summed axes give a single term.

All these are finite syntactic checks with the stated semantic contract. Unknown layout information must not be interpreted as proof of that contract. For instance, an empty contracting axis invalidates the positive matmul example.

Write `check B p k` for the construction below, with the additional shape hypothesis $n_a\ge2$ for every $a$ in the finite set $B$. Define

```text
mustReach p k := check ∅ p k
```

Thus (1) requires no axis size lower bound beyond positivity. The same proof gives (1) for `check B` under its extra hypothesis. This distinction matters for centring. In particular, in `tensor_engine/defn/scalar.py` the singleton test uses known sizes; failure to prove a singleton is **not** a proof of width at least two.

### 3.2 Witnesses of unbounded tensor sizes by two colours

Here and below a probe is just an exactly specified base point for proving nonidentity, not a random test.

* Colour index 0 of each axis by 0, and all its other indices by 1. Put $m_a=n_a-1$. The colour multiplicities are $1,m_a$. For labels $L$ a colour is a bit vector on $L$. Include even unrealized colours in the computation; this can only cost precision, with the rules below.
* Use all assignments $w$ of one number in $\{-1,0,1\}$ to each **(slot, slot colour)**. Thus the concrete probe $z_w$ assigns that number to every entry of that colour. One may preallocate assignments on all subsets of the finite label universe for every possible slot, restricting them as each layout becomes known, or extend the table by Cartesian product on first seeing a slot, replicating prior rows. Use a common probe ID across **all** sources.
* Seed $D$ with 1 exactly on slot $k$ at its all-zero colour, 0 elsewhere. There is exactly one entry of that colour, even for an empty label list. Write $D_i(z)$ for the resulting AD tangent. The same seed is used for every probe.
* An ordinary node has a table indexed by $(w,\text{result colour})$ of optional exact pairs $(V,D)$. A missing required operand makes a probe calculation missing. Never combine operands from different probes. There are also global sign bits for the **value** and a tag specifying the admissible operations. The table does not assert that arbitrary random inputs are colour-constant.

For summing over axes $S$, enumerate their bit vectors $b$. The summand at the combined output and summed colour gets weight
$$
          M_S(b)=\prod_{a\in S:\ b_a=1}m_a,\qquad
          N_S=\prod_{a\in S}(1+m_a).
$$
For a mean divide by $N_S$ (its constant term is 1 and all coefficients are nonnegative). For `ein` multiply the pairs in each summand **before** weighted summation. The multiplicity weights apply to both components. A missing summand makes the whole calculation missing, even if its weight could be zero.

**Exact arithmetic.** Store quotients of sparse rational polynomials in the finitely many $m_a$ and one symbol $E$ for the common `epsilon`, an arbitrary fixed real $E>0$. Use coefficient maps indexed by exponent vectors, combine like terms and delete zeros. Use ordinary fraction operations, with division only by a certified nonzero quantity. The denominator invariant is nonvanishing for all allowed substitutions. No gcd simplification is needed. The following tests suffice:

1. `Zero`: empty numerator. For a polynomial $P$, `PosPoly`: all coefficients nonnegative and some positive coefficient on a monomial using only $E$ and $m_a$ with $a\in B$ (the constant monomial qualifies).
2. `NZ` of $P/Q$: `PosPoly` of $P$ or $-P$. `Pos` of $P/Q$: `PosPoly` of $PQ$. Missing values fail these tests. For exact evaluation of a division in a probe, require `NZ` of the divisor.
3. `hit(F,c)` means some probe has `NZ` for expression $F$ at colour $c$. Here $F$ is computed from stored components by the stated arithmetic at a **common** probe. `allHit(F)` means this for every colour of $F$, possibly with different probes for different colours. Write `hit₀` for `hit` at the all-zero colour.

**Lemma 2 (arithmetic).** All asserted tests are sound uniformly in the sizes and $E$. Indeed every monomial with nonnegative coefficient contributes a nonnegative number, and the required term contributes strictly positively. For `Pos` use $P/Q=PQ/Q^2$. Polynomial evaluation respects coefficient merging and convolution by distributivity and $x^{r+s}=x^rx^s$; cross multiplication implements addition, and products of nonzero denominators stay nonzero. Division replaces a denominator factor by a certified nonzero numerator. Induction on these operations proves the claim. In particular, “nonzero formal polynomial in the sizes” alone is **not** the test. The tests use only finite lists, natural numbers and rationals (`decide`, with rational identities checkable by `norm_num` and ring identities by `ring`).

### 3.3 Ordinary analytic tag `A`

For the mathematical semantics the following rules use real pairs $(x,d),(y,e)$ at a common base. For the checker use the identical pair rules in the probe arithmetic, subject to the restrictions after the table. Argument order and repetitions count.

| Node | Value | Tangent |
|---|---|---|
| `input s`, `param s` | corresponding entry | $\mathbf 1_{s=k,\ \text{entry}=j_0}$ |
| `const q`, `epsilon`, provably zero `leaf` | $q,E,0$ respectively | $0$ |
| `identity` | $x$ | $d$ |
| `stop` | $x$ | $0$ |
| `neg` | $-x$ | $-d$ |
| `add`, `sub` | $x\pm y$ | $d\pm e$ |
| `mul` | $xy$ | $dy+xe$ |
| `sq` | $x^2$ | $2xd$ |
| `div` with globally positive denominator | $x/y$ | $(dy-xe)/y^2$ |
| `exp` | $\exp x$ | $\exp(x)d$ |
| `tanh` | $\tanh x$ | $(1-\tanh^2 x)d$ |
| `gelu` (exact Gaussian) | $x\Phi(x)$ | $(\Phi(x)+x\phi(x))d$ |
| `red sum/mean` | sum/mean of values | same reduction of tangents |
| `ein` | sum of products | sum of product-rule tangents |

For `ein` fold `mul` from $(1,0)$ and `add` from $(0,0)$; do not divide by factors. Here $\phi(x)=(2\pi)^{-1/2}\exp(-x^2/2)$ and $\Phi(x)=1/2+\int_0^x\phi(t)\,dt$. A different GELU implementation needs its own rule. The listed unary activations are analytic on all of $\mathbb R$. To keep the checker elementary, for these three transcendental operations compute a probe pair **only** when the argument passes `Zero`; use respectively $(1,d),(0,d),(0,d/2)$. This does not restrict their actual runtime arguments. Probe computations for other operations follow the table and Section 3.2.

For clarity, these are sufficient exact rules for value bits `NN` (everywhere nonnegative) and `P` (everywhere positive); `P` always implies `NN`:

* Use the rational comparisons for literals, `P` for $E$ and `exp`, `NN` for the zero table and `sq` (also `mul` of the same node twice). `identity` and `stop` copy both bits.
* For addition infer `NN` from both `NN`, `P` in that case if either is `P`. For multiplication infer `NN` from both `NN` and `P` from both `P`. For `ein`, infer `NN` if every factor is `NN` and `P` if every factor is `P`. A nonempty sum or mean preserves both guarantees of its operand.
* For ordinary division require `P` of the denominator and copy the numerator bits. No other bits are inferred. In particular no extrapolation of a sign seen at a probe.

All ordinary operations require `A` arguments. Division is analytic on $y>0$; the global guard gives an analytic composite on **all base space**. No general square root is needed in `A`.

### 3.4 Other tags and terminal tests

Here is the remaining rule table. `Root` and `Shift` retain a pointer to the ordinary node $q$ and its table, **not** an assertion that the square root is globally analytic. The letter $q$ here denotes a radicand, not necessarily a literal.

| Node and guard | Transfer or final acceptance test |
|---|---|
| `sqrt(q)` with `A(q)`, `NN(q)` and `allHit(V_q)` | `Root(q)` |
| `add` of `Root(q)` and a scalar `epsilon` or strictly positive rational literal $c$, either order | `Shift(q,c)`, using $c=E$ for `epsilon` |
| final `div(a, Shift(q,c))` with `A(a)` | `hit₀(H)` for (2) below |
| final `abs(a)` with `A(a)` | `allHit(V_a)` and `hit₀(D_a)` |
| final `relu(a)` with `A(a)` | same as `abs` **and** `NN(a)` |
| `leaf` with strict positive or strict negative sign | `UnitTable`, meaning pointwise nonzero, tangent zero |
| final `mul` of `A(a)` and `UnitTable`, either order | `hit₀(D_a)` |
| last node itself `A` | `hit₀(D_last)` |
| anything else | reject |

For the special quotient at the chosen output, read all four ordinary components by the specified projections, and compute
$$
 a=V_a,\qquad d=D_a,\qquad q=V_q,\qquad e=D_q,\qquad
 H=(2qd-ae)^2-4c^2 q d^2 .                                      \tag{2}
$$
In this formula the letters on the left abbreviate scalar entries. All the right-hand arithmetic for $H$ is on `A` tables, with no numerical root. Both `Root` and `Shift` use the ordinary pointwise layout rule. A zero table in `A` requires both nonnegative and nonpositive signs. Assume truthful sign bits and table values held constant for the slot perturbation; otherwise reject. Weak signs alone need not exclude an all-zero table.

There are no implicit transfers out of special tags. For example one cannot subtract two `Shift` nodes as if the result were `A`. Special final tests are only used at the output. A `Root`, `Shift` or `UnitTable` alone as output is not accepted. Reject any failed structural or tag guard, even on an unused node. This specifies a deliberately small class, not an optimization of coverage.

```text
check B p k:
    tape := empty
    for i, node in topological list order:
        check local syntax, layout, slot consistency; read args from tape
        compute the indicated tag/bits and probe table or final test
        on failure of a required rule return false
        append the result
    return slot k was present and the nonempty tape passes its last test
```

The tables may be large, but are finite and bounded by the syntax, not the unknown widths. This is one forward pass over the DAG, with finite work per node; it is not a claim of linear time. Probe failure is local to a table cell unless the required existential/universal test fails. A smaller predetermined probe bank is also sound. For example, the constant zero and constant one probes, together with probes setting all nonqueried slots to 1 and the queried slot to the indicator that a chosen subset of its axes all have index zero, suffice for the positive examples below. There are at most $2+2^{|L_k|}$ such probes; a fixed subset of axes can be chosen by name before the slot is encountered. No unbounded witness search, floating-point comparison or oracle for real equality occurs.

## 4. Proof of the checker

**Lemma 3 (real unary rules).** The three transcendental value and tangent formulas in the ordinary table are real analytic in their arguments and give the stated derivatives.

**Proof.** Exponential has derivative exponential. Use $\tanh x=(\exp(2x)-1)/(\exp(2x)+1)$; the denominator is strictly positive and the quotient rule gives $1-\tanh^2 x$. By the fundamental theorem of calculus $\Phi'=\phi$, so the product rule gives the GELU tangent. For analyticity at any $x_0$, expand the analytic $\phi(x_0+t)=\sum_{j\ge0}b_j t^j$ locally and integrate on smaller closed intervals of convergence, where the power series converges uniformly. This gives
$\Phi(x_0+t)=\Phi(x_0)+\sum_{j\ge0} b_j t^{j+1}/(j+1)$.
Thus both $\Phi$ and the derivative formula are analytic. Substitution of zero gives the three probe rules. $\square$

For Lean, the relevant closure facts include `AnalyticAt.add`, `.sub`, `.mul`, `.div` with nonzero denominator, `.comp`, `analyticAt_rexp` and `Real.hasDerivAt_exp`. An alternative to formalizing termwise integration for $\Phi$ is to take a primitive of the entire complex Gaussian via `Differentiable.isExactOn_univ` in `Analysis/Complex/HasPrimitives.lean`. Its derivative everywhere makes it holomorphic, hence analytic by `Differentiable.analyticAt`. Restrict its real part to the real line by `AnalyticAt.re_ofReal`; `HasDerivAt.real_of_complex` gives derivative $\phi$. Add a constant to get value $1/2$ at zero; equality with $\Phi$ follows by the mean value theorem applied to the difference.

**Lemma 4 (colour summation).** At a probe, suppose each summand's value and tangent are given by its table on realized colours. The weighted rule in Section 3.2 then gives the concrete finite sum and mean, when the calculation is present.

**Proof.** For a fixed output entry, partition the tuples of summed indices by their colours. On each axis the relevant fibre has cardinality $1$ or $n_a-1$. Independent choices of indices in the Cartesian product give the product $M_S(b)$; equivalently induct on the summed axes, splitting each sum into index zero and the remaining indices. Every tuple in a class reads the same argument colours, including on shared labels. Hence it gives the same pair; repeated addition multiplies by $M_S(b)$. An unrealized class has weight zero and its formal entries do not matter. The total count is $N_S>0$. This proves both formulas. $\square$

**Lemma 5 (ordinary prefix invariant).** After processing a prefix, for every `A` record and every concrete entry:

1. Its value and AD tangent in the chosen seed are globally real analytic functions of $z$. Its ordinary subgraph is regular at every base and its tangent is the corresponding component of the derivative of the frozen-stop function.
2. All asserted sign bits hold at every base.
3. For each probe $w$, a present pair on the entry's colour evaluates, on substituting the actual $m_a,E$, to the value and tangent at $z_w$.

**Proof.** Use induction on the length of the processed prefix. The empty prefix has no records. Appending a record leaves all earlier assertions unchanged; each source read has smaller index. Nonordinary records are not needed to build an ordinary one. For the new ordinary record:

* A slot entry is a coordinate projection, with derivative on the given seed equal to the seed indicator. A literal or zero table is constant. These are analytic, and the colour and sign assertions follow by definition.
* At perturbation zero the frozen function has the original base values, by the same prefix induction. An identity copies its pair. At a stop, for each fixed base the perturbed function is constant, giving zero derivative; **as a function of the base** its value is the original analytic value. This proves both assertions without differentiating that base dependence in the AD tangent.
* For negation, addition and subtraction, linearity gives exactly the table. For multiplication, the derivative of $(x+td+o(t))(y+te+o(t))$ at zero is $dy+xe$, including when the arguments coincide; squaring specializes this to $2xd$. For division the denominator is positive at the base by the earlier sign assertion, hence nonzero in a neighbourhood of perturbation zero by continuity. Differentiating $y(x/y)=x$ gives $(dy-xe)/y^2$. The value and tangent formulas use analytic operations globally in $z$ because the sign guard holds at **every** base. The finite-dimensional sum, product and quotient differentiation rules give differentiability in the whole slot, not just existence of a directional limit.
* For the activations apply Lemma 3 and the chain rule. Their probe rules are used only when Lemma 2 proves the specialized argument is zero.
* A reduction is a finite linear combination with constant coefficients, and `ein` is a finite sum of finite products. Apply the previous steps inductively to those folds; in a product of $r$ arguments the derivative is $\sum_{\ell=1}^r d_\ell\prod_{j\ne\ell} x_j$, with **positions**, not distinct nodes, counted. The operations preserve analyticity. Lemma 4 gives their exact probe calculation.

In each pointwise case, restriction of indices commutes with taking colours. The earlier probe assertions and Lemma 2 therefore give the new probe assertion. The sign rules follow from nonnegativity of squares, positivity of the exponential and the order rules for sums, products and positive divisors; positivity of a nonempty sum of strictly positive numbers uses nonemptiness. This proves all parts. In particular there is no invocation of probabilistic independence of subterms. Multiple edges out of a node refer to the very same functions and the same specialized pair. $\square$

**Lemma 6 (hits).** For any globally analytic scalar expression built as indicated from ordinary components, a hit at a realized colour implies nonvanishing a.s. for each concrete entry of that colour. `allHit` gives simultaneous a.s. nonvanishing over the tensor.

**Proof.** For a fixed shape and $E$, Lemmas 2 and 5 give an actual point $z_w$ with nonzero expression at the chosen entry. Apply Lemma 1. Intersect the finitely many probability-one events for the tensor. Distinct witnesses are allowed for separate nonidentity statements, not to evaluate different parts of a single sum, product or (2). $\square$

**Lemma 7 (special tags).** All admitted intermediate tags are regular a.s., and each successful special final test gives the fixed nonzero entry in (1).

**Proof.**

* At `Root(q)`, `NN` and Lemma 6 imply $q>0$ simultaneously at all entries a.s. The positive square root is analytic there (e.g. $\exp(\log q/2)$) with derivative $1/(2\sqrt q)$, by differentiating its square; see also `Real.hasDerivAt_sqrt`. At `Shift` the added constant is positive and has zero tangent. This proves regularity and the exact descriptions of these tags, without continuation across $q=0$.
* For the final quotient, at an entry with $r=\sqrt q>0$ the AD derivative is
  $$
    \frac{(r+c)d-ae/(2r)}{(r+c)^2}
       =\frac{(2qd-ae)+2crd}{2r(r+c)^2}.
  $$
  Zero implies $(2qd-ae)^2=4c^2qd^2$, hence $H=0$. The converse is not required: squaring may cost certificates. Crucially $H$ is globally analytic even where the square root is singular. Lemma 6 applied to (2) excludes its zero set a.s. This handles *all* components of the regular locus, even in width one.
* At `abs` or `relu` the input is nonzero everywhere on the tape outside a null event by `allHit`. The derivative multipliers on the two open half-lines are respectively $\operatorname{sign}(a)$ and $\mathbf 1_{a>0}$. In the ReLU must rule `NN` removes the negative half-line. The multiplier is thus nonzero a.s. at the chosen entry, and the tangent hit gives the result.
* A strict-sign table is finite and nonzero pointwise and does not change under the perturbation. Thus the product tangent is that table times the certified tangent. No density or genericity of the table was used.

These cases exhaust the special rules. $\square$

**Theorem (1).** Apply Lemma 5 along the array fold and Lemma 7 at each admitted special tag, intersecting only finitely many regularity events. A last `A` passes by Lemma 6 on its tangent; the other accepted endings pass by Lemma 7. The seed definition identifies the entry. This proves (1), including its shape-qualified version. Only the finite witness **computation** needs to run in the executable core. The analytic functions, null-set arguments and conformance hypotheses belong in the soundness theorem.

## 5. Verdicts and failure modes

Here $p$ in a formula denotes the parameter and $x$ a free input unless specified otherwise. Query the parameter slot. Use the layouts of Section 3 and positive widths.

### Products, cancellation and reduction

| Shape | `mustReach` | Reason |
|---|---|---|
| `mul(input0,param)` | true | The selected tangent is $x_0$; probe all input entries 1. |
| `ein(input0,param)`, ordinary matmul row | true | For $y_j=\sum_i x_i p_{ij}$, $\partial y_0/\partial p_{00}=x_0$. With all $x_i=1$ the contracted term at $i=0$ contributes 1, all others 0. Extra free row indices are fixed at zero. |
| `mul(param,stop(x))` | true | The selected tangent is $x_0$; same probe. More generally one needs a nonzero stopped **value**, not just the syntax `stop`. |
| `stop(param)` | false | The tangent is identically zero. |
| `sub(param,param)` | false | Both reads have the same seed; the difference is zero. |
| `mul(param,const 0)` | false | Both terms of the product tangent vanish. |
| $xy-yx$ | false | $d_x\,y+x\,d_y-d_y\,x-y\,d_x=0$ by commutativity, even if the products are distinct DAG nodes. |
| $\operatorname{sum}_i(p_i-\operatorname{mean}_j p_j)$ | false | Value and tangent sums vanish. In the seeded block the latter is $1-n(1/n)=0$. |

The arithmetic computes these exact cancellations at the probes; a denominator such as $n$ stays strictly positive. The checker does **not** generally infer a zero function from zero probe results. A single syntactic path is not by itself sufficient either: $p(x-x)$ has only one path from $p$, but its edge multiplier is identically zero. If there really is a unique path in the expanded scalar graph and every local partial on it is nonzero a.s., the chain rule gives a product nonzero on the intersection of those finitely many probability-one events. But testing two nonzero tangent contributions separately cannot justify their sum. For example $a\,(1/a)$ with $a=\exp p$ has both product-rule terms nonzero and opposite. And a factor of identically zero **value** need not kill the AD tangent in the presence of `stop`: $(p-\operatorname{stop}(p))x$ has tangent $x$. A constant zero has both components zero.

### The outside-epsilon normalizer

Let $u\in\mathbb R^n$ be a fibre, $q=n^{-1}\sum_i u_i^2$, $r=\sqrt q$, $c=\varepsilon>0$, $R(u)=u/(r+c)$. The placement **outside** the root matters.

**Block lemma.** At $u\ne0$, for any incoming tangent $v$,
$$
  dR_u[v]=\frac{v}{r+c}-\frac{u\,\langle u,v\rangle}{nr(r+c)^2}.
  \tag{3}
$$
This follows by the product and quotient rules, since $dq=2\langle u,v\rangle/n$. On the span of $u$ the multiplier is $1/(r+c)-r/(r+c)^2=c/(r+c)^2$, and on its orthogonal complement it is $1/(r+c)$. Decomposing $v$ into these two components proves **invertibility**, including $n=1$. At zero the *fused mathematical function* is differentiable with derivative $I/c$ because
$$
 \|R(u)-u/c\|=\frac{\|u\|r}{c(r+c)}
 \le \frac{\|u\|^2}{\sqrt n\,c^2}.
$$
That fact is not a license to execute a singular intermediate `sqrt` derivative on an unfused tape.

Thus for a regular literal tape the **whole-output** slot Jacobian is nonzero exactly when that of $u$ is nonzero, fibre by fibre in the sense that the left block diagonal factor is invertible. This gives a useful alternative terminal rule, `mustReachBlock`: recognize the same numerator node $u$ in `mean(sq u)` by retaining the source IDs and axes on the records; require exactly the fibrewise normalization layout, the same `Root` guard, and `hit₀(D_u)` instead of (2). Lemma 6 and (3) give $J_k e_{j_0}\ne0$ a.s., which is enough for the consumer. This rule does not assert which output row is nonzero. Syntactic occurrence of the parameter inside $u$ is **not** the hypothesis: $u=1+p-p$ or $u=\operatorname{stop}(p)$ need not pass a tangent. For an ordinary non-stopped, globally analytic $u$ genuinely nonconstant in the slot, some partial is nonidentically zero (otherwise integrate along slot line segments), hence a.s. nonzero by Lemma 1. Regularity of every literal root still has to be justified. The finite probe test is sufficient, not complete, for such dependence.

For the stronger fixed-entry checker itself:

* **$u=p$ with separate coordinates: true at every $n\ge1$.** All ones certify `allHit(q)`. In the target fibre take $p=e_0$ by the all-zero-colour spike probe. Then $u=v=e_0$, $a=d=1$, $q=1/n$, $e=2q$ and $H=-4c^2/n$. This passes `NZ`. A scalar parameter replicated without centring also passes: use $u=v=\mathbf 1$ on the chosen fibre, giving $H=-4c^2$. More generally a common probe with $u=v$ on this fibre, $q>0$, $v_0\ne0$ gives $H=-4c^2qv_0^2$; the exact sign tests and all-root guard must still pass. For instance $u=x\odot p$ passes with $x$ all ones and the same two parameter probes. So does $u_j=\sum_i x_i p_{ij}$ normalized over $j$: take $x$ all ones and the parameter spike for (2), and all ones for both slots for the root guard (then $q$ is the square of the positive contraction length).
* **$u=x-\operatorname{mean}x$, $x=p$ with distinct coordinates, width $n\ge2$: true with the width fact.** For a single reduced axis $a$ use `check {a}`; for several reduced axes it suffices to know one of them has size at least two. Set $x$ to 1 at reduced tuple zero and 0 elsewhere in *every* fibre. Then $q=(n-1)/n^2>0$ everywhere. In the target fibre
  $$
   u=v=e_0-\mathbf 1/n,\qquad d=(n-1)/n,\qquad
   H=-4c^2(n-1)^3/n^4 .
  $$
  The tests pass: $n=\prod(1+m_a)$ over the reduced axes and $n-1$ has nonnegative coefficients with a strictly positive term under the width fact. Unsimplified fraction arithmetic here only introduces extra positive powers of $n$ in numerator and denominator. For width one the centred tangent is zero. With no width evidence the uniform `mustReach` returns **false** on this centred shape: it cannot exclude width one. Concrete sizes also settle the test.
* **$x$ a broadcast parameter constant across the centred fibre: false at every width.** For instance replicate by multiplying by a tensor of literal ones. The same storage entry is read $n$ times, and the same slot seed is read $n$ times. The probe mean divides $nx$ by $n$ and $nD_x$ by $n$. Thus $u=D_u=0$, $q=0$, the root guard fails, and (2) would be zero too. The output value is constant zero and its ordinary derivative and fused tangent are zero. On the literal tape the root is always singular; even a guarantee of finite AD execution would be unwarranted without an extra convention.

A further cancellation is $u_i=(x_i+p)-\operatorname{mean}_j(x_j+p)$ for a common scalar $p$ and distinct free $x_i$. For $n\ge2$ the root is regular a.s. (the $x_i$ are not all equal a.s.), but $D_pu_i=1-1=0$ throughout. Thus even a regular denominator and a raw path through every entry do not suffice.

If $c=0$, (3) kills the radial direction. In width one the map away from zero is just sign; in centred width two the centred space is one-dimensional and the composite derivative is zero off the diagonal. Even for higher width a scale-only parameter can give purely radial motion. Positive epsilon is a substantive hypothesis, not a way of declaring every intermediate analytic.

### Activations

* **`gelu(param)`, `exp(param)`, `tanh(param)`: true.** At the zero probe the selected tangents are $1/2,1,1$. Apply Lemmas 3 and 6. This does not rely on GELU being monotone or its derivative never vanishing. Exponential and tanh in fact have strictly positive derivatives everywhere.
* **`abs(param)`: true.** Ones witness every value nonidentically zero, and the selected parameter seed is 1. Its nondifferentiability at zero costs a null event.
* **`relu(mul(input0,param))`: false for must, true for the positive-probability test below.** In the scalar case, off the null set $xp=0$,
  $$
           D_p\operatorname{relu}(xp)=x\,\mathbf 1_{\{xp>0\}} .
  $$
  For symmetric continuous $x$ independent of a nonzero-a.s. $p$, condition on the sign of $p$ to obtain probability $1/2$ of nonzero derivative. This includes independent nondegenerate centred Gaussians. The obstruction is the open region $xp<0$, not the kink. For a finite vector of $N$ independent continuous symmetric inputs multiplying a shared independent nonzero-a.s. scalar parameter the whole column is zero with probability $2^{-N}$ by conditioning on the parameter. Marginal symmetry of $x$ without the independence or conditional sign balance is even weaker: mix the uniform laws on $(1,2)\times(-2,-1)$ and $(-2,-1)\times(1,2)$ equally for $(x,p)$. There is a joint density and symmetric marginals but the product is always negative.

**A separate `positiveReach` rule.** Under the additional assumption that every nonempty open subset of base space has positive probability, keep must successes and also allow a final ReLU on `A(a)` with `allHit(V_a)` and a **single** probe where the distinguished value passes `Pos` and its tangent passes `NZ`. Continuity gives a nonempty open neighbourhood with both strict properties. It has positive probability, and intersecting with the regular event loses none. On that neighbourhood the active branch passes the tangent. The all-ones input and parameter probe works for the product (e.g. under independent nondegenerate Gaussians). Without full support one could instead supply positive mass of that branch with nonzero tangent, as in the direct symmetry calculation. A positive-probability conclusion is insufficient for a first step claimed to move a.s.

### Remaining op policy

Reject all unlisted operations and unrecognized arities. In particular:

* Reject pointwise `max/min`, `red max/min`, `clamp` and `where` here. On strict comparison cells maxima and minima pass the winning tangent; a clamp passes zero on the constant branch; a fixed Boolean `where` passes only the selected branch. A branch with zero tangent may have positive mass: $\max(p,x)$ differentiates to zero in $p$ on $p<x$, and a reduction over live and constant candidates can do the same. A tie need not be null for expressions with shared entries. An all-false mask in `where(mask,p,0)` kills reach. Reject `mask` and `relation` as well; in particular a non-real sentinel is not a real coefficient.
* Reject `sel` and `partialSel`. A read at a known fixed index could be scalarized as a projection with the same projection on tangents; data-dependent or detached selectors need their actual semantics and coverage. A selected index need not read a live entry. Reject `copy`, `patch`, `cat`, `radix`, `alias`, `sharedMul`, `fold`, `state`, `loop` and `unsupported` rather than guessing missing indexing, sharing or recurrence information. Also reject `rsqrt`, unlisted activations and other uses of `sqrt`. For example, reciprocal square root is analytic on $(0,\infty)$, but positivity and a correct evaluation rule would have to be provided.
* Reject `draw` here; a multiplier drawn as zero with positive probability already defeats must. For finite random alternatives with known semantics one may condition and require a certificate for every positive-mass alternative for must, or for one positive-mass alternative for positive reach, with the appropriate conditional law assumptions. This is just the sum of conditional probabilities. For `leaf` use only the table rules above. For example two strictly positive but otherwise unknown tables can coincide, so their difference is not a certified nonzero multiplier.

More generally, on finitely many connected open analytic cells covering the base law up to a null set, **every** positive-mass cell would need some Jacobian entry nonidentically zero there for a.s. block reach; **one** such cell suffices for positive probability. These criteria are exact by the box/continuation version of Lemma 1 on each cell and the fact that an identically zero matrix on a positive-mass cell defeats must. One must prove the cover, the treatment of ties and the cell hypotheses; a single branch witness does not supply them. This is a semantic explanation, not a call to an unspecified cell solver in the decider.

## 6. Completeness boundaries and a small exact alternative

For a globally analytic AD matrix on the full base space, under the joint density assumption the following are equivalent:

1. Some entry is nonzero at some base.
2. Some fixed entry is nonzero a.s.
3. The matrix is nonzero with positive probability.

Indeed $1\Rightarrow2$ is Lemma 1, $2\Rightarrow3$ is immediate, and $3\Rightarrow1$ follows from nonemptiness. A rational witness for 1 exists by continuity and density of rational points. It need not be in a fixed probe bank, and existence of a rational point does not give a terminating exact test for arbitrary transcendental expressions. For instance the polynomial $p^4/4-p^2/2$ has derivative $p^3-p$ zero at every scalar probe in our bank but nonzero a.s. The tests decide the **syntactic certificate class**, not the converse of (1).

If concrete finite layouts are supplied, a useful stronger checker is **complete for the polynomial fragment**. Use only free slot coordinates, rational constants (including any fixed literals actually supplied as rationals), zero tables, identity, stop, negation, add/subtract, multiply, square, sums, means, `ein` and division by a nonzero rational constant. Expand actual finite index fibres instead of colours. At each entry store a sparse polynomial in all free coordinates and a vector of sparse polynomials, one per entry of the queried slot. A slot source stores its coordinate indeterminate and the appropriate basis row or zero. Constant sources store constant polynomials with zero vector; a stop retains its input polynomial and replaces the vector by zero. Apply the ordinary pair table componentwise for the rest. Accept if **any** output tangent component has a nonempty normalized coefficient map.

The prefix proof of Lemma 5 with polynomial evaluation instead of probes proves that these components are exactly the AD matrix, including all aliasing through repeated reads. If all maps are empty it is identically zero. Conversely, a nonzero rational polynomial has a rational nonzero evaluation: induct on the number of variables, specializing all but the last so that a chosen nonzero coefficient polynomial stays nonzero. The remaining nonzero univariate polynomial of degree $r$ cannot vanish at all $0,1,\ldots,r$, since each distinct root splits off a different linear factor by polynomial division. Nonzero constants start the induction. Lemma 1 now proves a.s. reach. This also supplies a fully finite grid test using individual degree bounds, if preferred to polynomial maps.

Thus, for this fragment at known sizes one can decide the weakest generic-upstream **block** condition exactly. For the size-uniform and analytic checker one gets a checkable sufficient proof. Keeping **dead**, **must**, and **unknown** distinct, and keeping any positive-probability credit separate, avoids promoting a failure to prove zero into a proof of movement.
