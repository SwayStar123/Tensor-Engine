# Tensor Engine research answers P501–P508

**Six proved on paper, two partial. All Lean is UNCHECKED.** Each author completed one self-review. “Proved” refers to the mathematical statement in the row under its stated hypotheses. No Lean, builds, tests or replica measurements ran. The files propose proofs and deciders. Engine code, emitted premises and certificate credit are unchanged.

| Problem | Status | Headline result | Most valuable next step |
|---|---|---|---|
| [P501 · Innovation](P501.md) | Proved | For a fresh Gaussian draw read through $u=kWX$, take $D=(n-Q)_+$ and $H=k^2\lVert g\rVert_F^2$. For $0<\varepsilon\le1$, $\Pr(\lVert S\rVert_F^2<\varepsilon D H)\le(\varepsilon e^{1-\varepsilon})^{D/2}$. Queries may share unseen noise. | Bound the lower tail of $H$ from the actual loss gradient. The relative bound alone cannot certify attainment. |
| [P502 · Erasure](P502.md) | Proved | For the ungated delta-rule write, the upper energy chain has ratio $1-c/d_k$ with $c=\min(\mathrm{lo},2-\mathrm{hi})>0$. With fresh isotropic directions, comparable positive write energies and $d_k\ge2$, memory is $\Theta(\min(T,d_k))$. The current write may depend on the key and state. | Certify freshness against past writes, directional isotropy and strict strength bounds. These suffice for the erasure part of `EFFECTIVE_MEMORY`. Repeated keys can have the right marginal law and still retain only one write. |
| [P503 · Top-k margin](P503.md) | Proved | For fresh iid Gaussian scores of standard deviation $S>0$ and $0<k<N$, the gap has exponent $\beta=1$ and scale $\tau\asymp S/[N\phi(\Phi^{-1}(k/N))]$. A change of oscillation at most $r$ gives any-flip probability $O(r/\tau)$ and expected replaced fraction $O(r/(k\tau))$. | Derive a crossing bound for the actual first optimizer step. An adaptive step's RMS alone need not give a linear law. Formalize the paper comparison of $\tau$ across growing $N,k$. |
| [P504 · Lineage](P504.md) | Partial | A finite mask checker gives exact second-moment additivity for separated reads and an upper bound $2nV+4n^2C/m$ for diluted reads under a local sensitivity premise. It accepts a Gaussian `Ops.contract` example and rejects a tied read that squares the same entry. | Prove that the term graph expands to the checked coordinates with aliases preserved. Then replay the 39 sites. The 18 backward copy cases need separate evidence. No closures are credited. |
| [P505 · Dobrushin](P505.md) | Proved | The sharp oscillation coefficient is one minus minimum pairwise row overlap. Rational lower tables and dyadic exponential enclosures certify a floor. The stochastic recursion enters `Chain.chain_bound` with $\rho_t=\delta(A_t)$ and supplies a memory bound. | Formalize the ratio-to-column-mass bound to remove stream-count dependence from the positive-$\varepsilon$ depth estimate. |
| [P506 · Depth products](P506.md) | Proved | $\sum_{\ell<L}\lVert A_\ell-I\rVert_{\rm op}\le c$ gives $e^c$ times the marginal response. The largest safe learning-rate exponent from this row is $-1-b-a-s$ for producer gain $b$, gauge $a$ and unit-rate step $s$. Direct depth-neutral mixing gives $-1$, sharp in the worst case. | Bound the producer's stream derivative alongside its value for dynamic mixing. Small realized mixer increments alone leave feedback uncontrolled. |
| [P507 · Sinkhorn](P507.md) | Partial | On a logit box, the forward derivative, adjoint and finite-change Frobenius gains are bounded by $C(H,\varepsilon)/n$ uniformly for $K\ge1$. P505 and CHAIN control the sweep. Full replacement of the three bespoke claims fails because oscillation ignores constant streams. Leakage needs a separate mass estimate. | Retain the one-step identity and the column-mass lemma. Bound changes of the forced tangent between sweeps to sharpen the column rate and register the composed sensitivity downstream. |
| [P508 · Constancy cuts](P508.md) | Proved | The core walk reports a parameter occurrence exactly when every loss path meets a marked tensor, including stream cycles and unreachable uses. A conditional theorem gives zero for the corresponding term VJP entry when the perturbed trace fits the scalar model. | Prove `Fits` for the serializer with stop-gradient values held fixed and one occurrence varied. Bind the resulting use IDs to the onset and certificate readers. |

## Verification order and source revisions

Start with P505's generic Dobrushin module before P507's sweep changes. That module reuses the existing oscillation lemma. The hyper-update application can follow separately. P502 and P506 use the same CHAIN branch independently.

| Local source | Revision | Answers |
|---|---|---|
| origin/cl-innovation-proof | 5fcbc9e30b | P501 |
| origin/cl-chain-stage1 | b4eb42e441 | P502, P505, P506, P507 |
| origin/cl-design-four-calculi | 868166a34a | P503 and design context for P505–P507 |
| origin/cl-core-coherence-2 | 691e1620bf | P504 |
| origin/master | bbf02df8f5 | P507 with the CHAIN and P505 modules |
| origin/cl-core-constancy | be9df3ba3f | P508 |
