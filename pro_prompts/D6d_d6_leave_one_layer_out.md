# P153 — d6 beyond the first case: a leave-one-layer-out estimate for two nonzero Gaussian matrices, then plain Adam, then several steps

You are working on the theory behind a library that derives μP-style scaling rules along width and depth. Answer as
a mathematician. Label every claim **Proved**, **Heuristic** or **Conjecture**, with full proofs for Proved.

## Setting
Untied pre-norm residual MLP stack, width $n\to\infty$ (μP), depth $L$ with $\alpha=1$:
$$h_{\ell+1}=h_\ell+\frac aL W^{(2)}_\ell\phi(W^{(1)}_\ell N(h_\ell)),$$
with $N$ the gain-free RMSNorm, a final RMSNorm, a linear head, and squared or cross-entropy loss. Layers are i.i.d. with
**Gaussian** entries, $W^{(1)}\sim N(0,1/n)$ and $W^{(2)}\sim N(0,\sigma_2^2/n)$. $\phi$ is smooth with polynomial growth.
Training uses the CompleteP $\alpha=1$ width and depth factors: hidden lr $\eta/n$, Adam ε $\epsilon/(nL)$ outside the root.
$R_L(a)$ is the terminal held-out risk; $s^2,d^2$ are the terminal write statistics. The d6 law holds with relative error
$O(1/L)$ at the target depth whenever (R2) $R_L\to R_\infty$ in $C^1$ near a nondegenerate minimum with
$R_\infty''\ge\kappa>0$, and the values of $s^2,d^2$ converge, all at rate $O(1/L)$.

## Givens (proved and refereed; use them, don't re-derive)
- **G1.** Plain Adam, Gaussian $W^{(1)}$, zero-init $W^{(2)}$, $T=1$, one example: R2 holds uniformly in width. The proof is a
  mean-map recursion; the mean map is independent of $n$. Replacing a whole trained write together with its squared
  norm costs $O(L^{-2})$ for the expected hypergradient and both write statistics.
- **G2.** A raw-init Taylor criterion ("condition 3") is the wrong criterion: counterexamples exist with non-concentrating
  rank-one layer marks. The right criterion is weak-Euler with a mean-map suffix. For multi-step training it needs
  **estimate (7)**: against a deterministic comparison dynamics (the forward streams and backward adjoints at every
  step), each layer's trained increment has bias $O(h)$ with $h=1/L$ in the suffix test function's linear action, and a
  bounded second moment. That is a leave-one-layer-out estimate. Independent init does not supply it once training
  couples the layers.
- **G3.** Plain Adam's kink at zero: the local bound has a crossing term $(4|h|/\epsilon^2)\,\mathbf 1\{|x|\le|h|\}$. It needs a
  weighted small-ball bound $\mathbb E[w\,\mathbf 1\{|x|\le r\}]\le A r$ at $r\sim1/L$ for the shifts induced by the other layers. Multi-step
  needs $\mathbb E[1/r]<\infty$ or $P(r\le u)\le Cu^{1+\nu}$. With $\beta_2=0<\beta_1$ the tangent itself jumps.
- **G4.** At $L_0=2$–$8$ the constants are vacuous. The leading $1/L$ correction is computable from the mean-field ODE (a
  modified equation).

## Targets, in order (the full end goal is target 4; go as far as you can)
1. **Prove (7) at $T=1$ with two nonzero Gaussian matrices**, first for smoothed Adam $x/\sqrt{x^2+\epsilon^2}$. Use a
   leave-one-layer-out argument against the deterministic comparison dynamics, with every constant's dependence on
   $\phi$, $\sigma_2$, $\eta$, $\epsilon$ explicit. Conclude R2, and hence d6 with $O(1/L)$ error, uniformly in width, for this class.
2. **Plain Adam at $T=1$:** prove the weighted small-ball bound of G3 for this Gaussian model. The gradient coordinates
   are Gaussian-mixture-like in the width limit, so anti-concentration should be available. Conclude R2 for plain Adam.
3. **$T=2$, then general fixed $T$:** extend (7) through the coupled multi-step trajectory, smoothed Adam first, then
   plain. Identify exactly where $\beta_1,\beta_2$ enter, and the $\beta_2=0<\beta_1$ jump.
4. **The end goal:** d6 with $O(1/L)$ error for an untied Gaussian-init pre-norm MLP stack trained by Adam for any fixed
   horizon $T$, uniform in width. Then add attention blocks: give the width-uniform control of logits and values that is
   needed, or identify the obstruction.
5. **Give the leading $1/L$ correction explicitly** from the mean-field ODE (G4), so a user can correct a shallow-base
   transfer without a tuning scan. Say which base-run statistics it needs.

If a target is false, give the counterexample with a *realistic* (Gaussian, concentrating) law and say what replaces it.
Also say what the most valuable next step is.
