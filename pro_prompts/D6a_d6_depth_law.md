# P150 — d6: make the coherence-indexed depth law a theorem, and derive its coherence

You are working on the theory behind a library that derives μP-style scaling rules (init, learning rates, Adam ε,
multipliers) for neural networks along width and depth. Answer as a mathematician. Label every claim **Proved**,
**Heuristic** or **Conjecture**, and give full proofs for what you label Proved.

## Setting and the law (our "d6")

Consider a residual stream $h_{\ell+1}=h_\ell+c\,f_\ell(\mathrm{read}_\ell(h_\ell))$, $\ell=1..L$, with embedding $E$ as the
stream start. Each block reads the stream through a normalizer (pre-norm: $\mathrm{read}_\ell=\mathrm{RMSNorm}$), and the
loss reads the final stream through a final normalizer and a readout. Width $n\to\infty$ (μP/maximal-update scaling
in width). Training uses Adam (or SGD) for a fixed horizon $T$ steps. $c$ is the total branch factor; the question
is how the loss-optimal $c^*$ scales with depth $L$.

Definitions, all at the horizon $T$, in one RMS inner product, in embedding units. $W_\ell$ is depth unit $\ell$'s whole
terminal write, including init. Then $U_\ell=W_\ell/(c\|E\|)$, $Q=\|\sum_\ell U_\ell\|^2$, $d^2=\frac1L\sum_\ell\|U_\ell\|^2$,
$s=\|\sum_\ell W_\ell\|/\|E\|$ (the branch : embedding makeup), and

$$\rho_T=\frac{\sum_{\ell\ne j}\langle U_\ell,U_j\rangle}{(L-1)\sum_\ell\|U_\ell\|^2},\qquad H(L)=L\,(1+(L-1)\rho_T).$$

Then $Q=d^2H$ and $s=c\sqrt Q$ exactly.

The library ships the law $c^*(L)\propto H(L)^{-1/2}$:
- $\rho_T=0$ gives $L^{-1/2}$ (Depth-μP);
- $\rho_T=1$ gives $L^{-1}$ (CompleteP);
- in between it is a finite-depth crossover.

$\rho_T$ is supplied by the user and observed to drift as $\rho_0(L/L_0)^{-g}$, $g\ge0$ (asymptotic exponent $\max(\tfrac12,1-g/2)$).

The law rests on the premise **"depth-free makeup"**: at the tuned factor, $s_*$ is the same at every depth (with $d_*$
depth-free in embedding units).

## Givens (proved earlier; use them, don't re-derive)

- **G1 (exact transfer).** For positive $Q_*$, $c^*=s_*\|E_T\|/(\tilde d\,Q_T^{1/2})$, where $\tilde d$ is the raw per-unit-factor
  write RMS. The weakest necessary and sufficient scalar premise for the law's *relative* factor across depths is
  that $s_*/d_*$ is constant across the compared depths.
- **G2 (the premise is false universally).** Counterexample: width-limit pre-norm stacks under Adam, even with a genuine
  normalized read in every block, a fixed horizon and identical Gram $Q_T=L$. Different held-out tasks that select
  the contribution surviving different intermediate normalized reads make the unique optimal factor $L^{-1/2}$ or $L^0$.
  It also fails with the same squared loss for training and evaluation when every prefix affects the optimum. Built
  from independent Rademacher width coordinates, one trainable scalar per block, $\epsilon=0$ bias-corrected Adam.
- **G3 (no single-trajectory test).** Without a global shape hypothesis, no exact test of optimality exists from one
  trajectory's local observations.
- **G4 (empirics).** On a pre-norm Adam byte-LM the measured $\rho_T$ fell from 0.072 at $L=4$ to 0.043 at $L=32$
  ($\rho_0=0.068$, $g=0.22$), and the law's slope −0.66 matched the measured −0.69 ± 0.18. The $\rho=0$ end failed
  for a pre-norm ReLU-MLP stack under Adam ($\times1.3$ at $4L_0$). $\rho_T$ rises with the horizon $T$.

## Targets, in priority order

1. **When is the law a theorem?** Find a structural condition C (on the architecture, the loss's reads and the
   optimizer) under which depth-free makeup, or $s_*/d_*$ constant, holds, so that $c^*\propto H^{-1/2}$ is exact or
   correct to an explicit $O(L^{-1})$.
   - The natural setting is the infinite-width, infinite-depth limit: layer time $\tau=\ell/L$, with the stream a
     limit ODE/SDE in $\tau$ under $\alpha=1$ (CompleteP) or $\alpha=\tfrac12$ (Depth-μP) scaling.
   - Does a well-defined joint limit at fixed horizon make $s_*$ depth-free in the limit?
   - Is the finite-$L$ correction exactly the $H(L)$ form, or does it have additional terms?
   - G2 shows C must exclude losses whose optimum depends on intermediate normalized reads. Is "the loss reads the
     stream only through the final read, and blocks are exchangeable in law" sufficient? Characterize precisely, and
     say whether C can be checked from the computation graph alone.
2. **Derive $\rho_T$ instead of asserting it.** In the limit of target 1, express the horizon coherence $\rho_T$ (and its
   depth drift exponent $g$) through the limit dynamics, for example through the layer-time correlation kernel of
   the writes. Use explicit inputs: the data law's covariance and the optimizer.
   - At minimum, give $\rho_1$ (one step) exactly.
   - Give $\rho_T$ under linearization, or a provable bracket.
   - Explain why $\rho_T$ rises with $T$ (G4), and prove or refute the floor $\rho_t\ge\rho_1$ for realistic branch
     strengths, not only infinitesimal ones.
3. **Generalize the law.** Extend it beyond the plain pre-norm residual:
   - several normalized reads per block (attention plus MLP);
   - depth-read / attention-residual stacks whose reads re-weight earlier writes;
   - hyper-connections (several streams with a learned mix);
   - a normalized stream (nGPT-style).

   For each, give the analogue of $H(L)$, or show none exists.
4. **Check.** Give a cheap, frozen-prediction CPU experiment that separates the law from its two ends on a pre-norm
   Adam transformer at $L\in\{4,8,16,32\}$ and moderate width, with power analysis. It must test condition C itself,
   not only the slope.

Go as far as you can on targets 1 and 2; they are the release-critical ones. If you find a better formulation of the
whole problem, or a stronger or more general result than asked, give it. Also say which part is the most valuable
next step.
