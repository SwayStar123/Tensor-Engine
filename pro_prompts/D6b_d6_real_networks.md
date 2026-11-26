# P151 — d6 for real networks: untied Adam transformers, shallow-base transfer, and the coherence drift

You are working on the theory behind a library that derives μP-style scaling rules along width and depth. Answer as
a mathematician. Label every claim **Proved**, **Heuristic** or **Conjecture**, with full proofs for Proved.

## The law (d6) and the notation

Residual stream: $h_{\ell+1}=h_\ell+c\,f_\ell(\mathrm{read}_\ell(h_\ell))$, $\ell=1..L$. The embedding $E$ is the stream start,
the blocks are pre-norm, and there is a final normalizer plus a readout. Width $n\to\infty$ in μP. Adam or SGD is run for
a fixed horizon $T$.

Horizon quantities, in embedding units, with $W_\ell$ the whole terminal write including init:
- $U_\ell=W_\ell/(c\|E\|)$
- $d^2=\frac1L\sum\|U_\ell\|^2$
- $s=\|\sum W_\ell\|/\|E\|$
- $\rho_T=\sum_{\ell\ne j}\langle U_\ell,U_j\rangle/((L-1)\sum\|U_\ell\|^2)$
- $H=L(1+(L-1)\rho_T)$

d6: $c^*(L)\propto H(L)^{-1/2}$. In practice the user supplies $\rho_T$, with drift $\rho_0(L/L_0)^{-g}$.

## Givens (proved and refereed; use them, don't re-derive)

- **R1.** $c\sqrt H=s/d=:m$ identically. So d6 is exact iff every depth's loss optimum selects the same $m$.
  - A sufficient condition is an *optimizer-compatible reduction across depths*: per-block lr ×L for SGD, or the same
    lr with ε/L for Adam, as the reduction requires.
  - A weaker testable form: the risk profiles collapse in the coordinate $m$, with $m$ monotone in $c$.
- **R2.** A *regular joint width–depth limit* gives d6 up to relative error $(D+MA/\lambda)/L$, with first-order
  expansion $m_\infty+L^{-1}[m_1-m_\infty'A_1'/R_\infty'']$. $H$ is exact; the extra term comes from the loss optimum and
  the makeup.
  - Proven only for classes with tied or layer-time-smooth parameters, or with uniform $C^1$ rates assumed abstractly.
  - The bound controls $c_L\sqrt{H_L}$, not the transfer *ratio* $c_L/c_{L_0}$ from a shallow base, which carries
    $O(1/L_0)$.
- **R3.** Final-only loss plus exchangeable blocks plus a joint limit is insufficient: there are explicit
  counterexamples, for example $c^*=L^{-1/2}$ vs $(L^2+3L)^{-1/2}$ under the same SGD training.
  - The graph alone cannot certify the premise.
  - The floor $\rho_t\ge\rho_1$ fails under finite-strength bias-corrected Adam.
- **R4.** In the regular $\alpha=1$ limit with a nonzero integrated write, $\rho_T\to$ const, so $g=0$.
  - A stationary lag kernel $K_{i,i+k}\sim Ck^{-g}$ ($0<g<1$) gives $\rho\sim 2CL^{-g}/[D(1-g)(2-g)]$.
  - A leading-order SDE alone cannot identify $g$.
- **R5.** Exact $H$ analogues along the realized trajectory:
  - the multi-write Gram;
  - the weighted Gram for depth-dependent reads;
  - the transported Gram for hyper-connections;
  - the chord Gram for normalized streams.
- **Empirics.** On a pre-norm Adam byte-LM, $\rho_T$ goes 0.072 → 0.043 from $L=4$ to $L=32$ (fit $g=0.22$), and the d6
  slope −0.66 matched the measured −0.69 ± 0.18. $\rho_T$ rises with $T$.

## Targets, in priority order

1. **The real case.** For untied, i.i.d.-initialized pre-norm transformers trained by Adam (bias-corrected,
   $\beta=(0.9,0.95$–$0.999)$, ε small), at finite horizon $T$, in μP width scaling and CompleteP-style $\alpha=1$ or
   Depth-μP $\alpha=\frac12$ depth scaling:
   - prove, or give the precise conditions for, the regular joint limit R2 needs: existence of the layer-time limit of
     the trained risk and write moments, with $O(1/L)$ rates, uniformly on a neighbourhood of the optimum;
   - or show it fails and what replaces it.

   The difficulty is that untied i.i.d. per-layer weights are not layer-time-smooth. The limit may hold in a
   distributional (mean-field, DMFT, or Tensor Programs depth-limit) sense instead. Make precise which statistics
   converge and at what rate.
2. **Shallow-base transfer.** Give an explicit error bound for the transfer ratio
   $\frac{c^*_L}{c^*_{L_0}}$ versus $\sqrt{H_{L_0}/H_L}$ when the base depth $L_0$ is small, for example 2–8, under the
   hypotheses of target 1. Practitioners tune at small $L_0$. If the honest answer is that $O(1/L_0)$ errors are
   unavoidable, give the leading correction term explicitly, and say whether it is computable from base-run statistics
   without a tuning scan.
3. **Intermediate $g$.** R4 shows the regular limit gives $g=0$, yet the data show $g\approx0.22$ over $L\in[4,32]$.
   Give a theory that produces an intermediate effective drift. Candidates:
   - a finite-$L$ crossover between regimes;
   - long-range layer correlations from a shared cotangent;
   - an $L$-dependent common write component;
   - something else.

   Derive the observable that tells the candidates apart on the same runs (for example the lag-resolved Gram), and
   predict how $\rho_T$ extrapolates beyond $L=32$.
4. **An engine-checkable sufficient condition.** Find the strongest *derivation-checkable* condition. It should use
   only the graph, the optimizer descriptor and the declared scalings. Together with stated run premises, it should
   imply R1's optimizer-compatible reduction, or the regular limit's hypotheses.

Go as far as you can on targets 1 and 2; they decide whether d6 can be shipped as more than a stated premise. If you
find a better formulation or a stronger result, give it, and say what the most valuable next step is.
