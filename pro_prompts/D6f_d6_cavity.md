# P155 — The cavity estimate: one-layer removal moves the trained suffix by O(1/L)

You are working on the theory behind a library that derives μP-style scaling rules. Answer as a mathematician. Label
every claim **Proved**, **Heuristic** or **Conjecture**, with full proofs for Proved.

## Setting
- **Architecture.** An untied pre-norm residual MLP stack at α=1:
  $$h_{\ell+1}=h_\ell+\frac aL W^{(2)}_\ell\tanh(W^{(1)}_\ell N(h_\ell)),\qquad h=1/L.$$
  $N$ is the gain-free RMSNorm. There is a final RMSNorm, and a scalar readout $f=\langle w,N(h_{L+1})\rangle_n$.
- **Initialization.**
  - $W^{(1)}\sim N(0,1/n)$ and $W^{(2)}\sim N(0,\sigma_2^2/n)$, i.i.d. across layers.
  - The head $w$ has i.i.d. symmetric Gaussian coordinates, independent of every hidden matrix.
  - The embeddings are frozen, finitely many, each with RMS $\ge r_0$.
- **Training.** One step of **smoothed Adam** $x/\sqrt{x^2+\epsilon^2}$ on one training example (squared loss), at CompleteP width/depth
  factors (hidden lr $\eta/n$, ε $\epsilon/(nL)$). Evaluation is on one held-out example.
- **Limits.** Width first ($n\to\infty$, then $L\to\infty$), or $n\gg L$.

## Givens (refereed; use them)
- **Cavity lemma.** Let $S$ be the suffix test covector and $V$ a layer's executed increment. Then
  $|\mathbb E\langle S,V-b\rangle|\le(M_SK_V+K_SM_V)h$, where:
  - $K_S$ and $K_V$ are the conditional-$L^2$ sizes of the change in $S$ and in $V$ when one initial layer is removed (the
    cavity);
  - $M_S,M_V$ are their second moments;
  - $b$ is the cavity mean.
  If $K_S,K_V=O(h)$, then Taylor plus telescoping gives R2 (risk in $C^1$ at $O(h)$, hence d6 with $O(1/L)$ error), and
  $\kappa|a_L-a^*|\le Ch$.
- **Under the floor (H)** (every RMSNorm input has RMS $\ge r_0$): $\|DN\|\le r_0^{-1}$ and $\|D^2N\|\le3r_0^{-2}$.
- **A floor in this setting.** Each trained drift is an odd Lipschitz function of the head coordinates, hence asymptotically
  orthogonal to every embedding. So the mean comparison streams have $\rho\ge\rho(e_s)-o_P(1)$, uniformly in $L$. Tail control and
  the executed/cavity paths are open.
- **Counterexamples exist** for a head dependent on the stack, for heavy-tailed heads, and (plain Adam) for exact fits
  at $L\gg n$. All are excluded here.

## Targets
1. **Prove $K_S=O(h)$ and $K_V=O(h)$**, uniformly in $L$, in the width-first limit, with explicit constants in
   $r_0,\sigma_2,\eta,\epsilon$ and $\tanh$'s derivative bounds. Removing one layer changes:
   - the forward stream by $O(h)$;
   - the backward adjoint by $O(h)$, through the pre-norm Jacobians bounded by (H);
   - hence the smoothed-Adam increment, which is Lipschitz with constant $1/\epsilon$, and the trained suffix.

   Make the conditional $L^2$ precise. Also match the cavity mean $b$ to the deterministic drift of the mean-field comparison
   dynamics.
2. **Prove (H)'s tail form along the executed and cavity paths** in this setting, at least at small-to-moderate gain $a$,
   so that the floor is derived rather than assumed.
3. **Conclude the theorem.** d6 with $O(1/L)$ relative error for this two-matrix tanh stack with smoothed Adam at $T=1$,
   width-first. State every hypothesis.
4. If it goes through, say what changes for plain Adam (the condition $\mathbb E[|T|1\{|x|\le r\}\mid D]\le\kappa(D)r$ with
   $\mathbb E[\kappa(D)D^2]<\infty$) and for $T=2$.

If $K_S$ or $K_V$ is not $O(h)$, give the counterexample under exactly these hypotheses. Also say what the most valuable
next step is.
