# P154 — d6 under a denominator floor: prove R2 at T=1 with two nonzero Gaussian matrices, then plain Adam

You are working on the theory behind a library that derives μP-style scaling rules along width and depth. Answer as
a mathematician. Label every claim **Proved**, **Heuristic** or **Conjecture**, with full proofs for Proved.

## Setting
Untied pre-norm residual MLP stack at α=1, width $n\to\infty$ (μP):
$$h_{\ell+1}=h_\ell+\frac aL W^{(2)}_\ell\phi(W^{(1)}_\ell N(h_\ell)),$$
with gain-free RMSNorm $N$, a final RMSNorm, and a linear μP head. The init is $W^{(1)}\sim N(0,1/n)$ and $W^{(2)}\sim N(0,\sigma_2^2/n)$,
both nonzero and i.i.d. across layers. The activation is $\phi=\tanh$, or smooth with bounded derivatives. Training is one step ($T=1$) of
**smoothed Adam** $x/\sqrt{x^2+\epsilon^2}$ on one training example, with squared loss, and evaluation is on one held-out example.
The CompleteP α=1 width and depth factors apply: hidden lr $\eta/n$, ε $\epsilon/(nL)$.

$R_L(a)$ is the held-out risk; $s^2,d^2$ are the terminal write statistics. The d6 law holds with relative error $O(1/L)$ when
(R2) $R_L\to R_\infty$ in $C^1$ near a nondegenerate minimum ($R_\infty''\ge\kappa>0$), and the values of $s^2,d^2$ converge, all at $O(1/L)$.

## Givens (refereed)
- **G1.** For Gaussian $W^{(1)}$ with zero-init $W^{(2)}$, at $T=1$ with plain Adam, R2 holds uniformly in width. The proof is
  a mean-map recursion.
- **G2.** The criterion is the weak-Euler, leave-one-layer-out estimate **(7)**. Against a deterministic comparison
  dynamics, each layer's trained increment has bias $O(h)$, $h=1/L$, in the suffix test function's linear action,
  with a bounded second moment.
- **G3.** Without a floor, (7) and R2 are **false** here.
  - A vanishing embedding gives terminal RMS $\sim L^{-1/2}$.
  - A held-out law with continuous amplitude along a direction the trained drift cancels gives terminal RMS
    $\sim L^{-1/2}$ on a positive-density strip.
  - Both give an $L^{-1/2}$ hypergradient error at a nondegenerate minimum.
- **G4.** The minimal hypothesis **(H)**: every RMSNorm input on the comparison streams (training and held-out, all layers
  and the final norm) has RMS $\ge r_0>0$, uniformly in $L$ and in $a$ near $a^*$, with tail control at finite width. A weaker
  form: $P(\rho\le r)\le Cr^k$, where $k>2$ gives $O(1/L)$ and $k=2$ gives $O(\log L/L)$.
- **G5.** Plain Adam needs the crossing term in its actual weighted form:
  $\mathbb E\sum_{ij}|T_{ij}|\,|\Delta x_{ij}|\,\mathbf 1\{|x_{ij}|\le|\Delta x_{ij}|\}\le Ch^2$, with $T_{ij}$ the suffix-test sensitivity of coordinate $ij$.
  The unweighted small-ball rate is $\Theta(r\log(1/r))$; the weighted one is linear.

## Targets, in order (the full goal is 3)
1. **Under (H), prove (7) and hence R2** at $T=1$ for smoothed Adam with $\phi=\tanh$ and two nonzero Gaussian matrices, uniformly
   in width, with constants explicit in $r_0,\sigma_2,\eta,\epsilon,\phi$. Keep the suffix weight inside the same conditional
   expectation as the increment.
2. **Plain Adam at $T=1$ under (H):** prove G5's weighted crossing bound with the crossing weight equal to suffix sensitivity
   × tangent jump, and conclude R2.
3. **Several examples and $T\ge2$:** extend 1 and 2 to a finite training set and to fixed $T$. Give exactly what (H) must
   assert at later steps, and whether it can be derived at step $t$ from step $t-1$ plus the dynamics.
4. **Is (H) checkable?** For a token-lookup LM (finitely many embedding vectors, generic weights), can (H) be *derived*,
   with high probability over init at the CompleteP scaling, at least at $T=1$? If not, give the weakest run statistic
   that certifies it.

If a target is false under (H), give the counterexample and the replacement. Also say what the most valuable next step is.
