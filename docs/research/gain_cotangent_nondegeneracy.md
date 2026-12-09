# Gain-cotangent nondegeneracy

Setting: $h\in\mathbb R^n$ the gain-free normalised input ($\|h\|_2^2=n$, $\|h\|_1\ge\kappa n$), gain $\gamma$,
$W_{ij}\sim N(0,c_W/n)$, readout $R\in\mathbb R^{K\times n}$ ($K$ fixed), $R_{ij}\sim N(0,s_n^2/n)$ ($s_n=n^{-1/2}$: the
engine's $n^{-1}$ readout; $s_n=\Theta(1)$: $R_{ij}=\Theta(n^{-1/2})$), cross-entropy cotangent
$a=\operatorname{softmax}(\ell)-e_y$, $\ell=RW(\gamma\odot h)$. Gain-output cotangent $q=W^TR^Ta$, gradient $g=q\odot h$,
Adam direction $u=\hat m/(\sqrt{\hat v}+\epsilon)$, step $\Delta\gamma=-\eta u$; optimizer steps $\tau\le t\le T$.
$q_0=W_0^TR_0^Ta_0$, $e=W_T^TR_T^Ta_T-q_0$. Premises considered: (a) $\|e\|_\infty=o(\|q_0\|_2/\sqrt n)$ plus
a small-ball bound for $q_0$; (b) $\sum_j|g_j|\ge c\|q\|_2\|h\|_2$.

## 0. What the constant gain lr rests on

`derive_for(norm→square→readout, ADAM)`: gain lr $1$, $\epsilon=n^{-1}$, gradient $n^{-1}$,
`attained_delta["gain"] = 1`. The lr is pinned by the gain's own change $\Delta\gamma\odot h$:

- *Upper bound* (no extra assumption; operator bounds hold w.p. $\to1$): $|u_j|\le S_t$ (claim `adam_step_bound`), so
  $\|R_TW_T(\Delta\gamma\odot h)\|\le\|R_T\|_{op}\|W_T\|_{op}\eta S_t\|h\|=O(\eta)$.
- *Lower bound* (A1): $\|u\odot h\|\ge c\|h\|$, a step-magnitude condition; no sign alignment.

No coefficient reads (a) or (b); (b) matters only for "the gain moves the loss linearisation by $\Theta(\eta)$"
(findings 2026-10-07), which the engine does not output. Before this note the engine read the damped step bound as
attained without stating it: `ADAM_STEP_BOUND` is an upper bound with empty `unattained`, and
`solve.unattained_gradients` / `_attained_change` mark an update attained whenever its gradient is. The stated
`non-lazy tensors` desideratum constrains exponents only; it is not (A1). (A1) is now stated (§5).

## 1. Premise (a) fails whenever the trained cross-entropy gap is Θ(1) (proved)

$e=\Delta W^TR_T^Ta_T+W_0^T\Delta R^Ta_T+W_0^TR_0^T(a_T-a_0)$; under $t$-step Adam sizes
($|\Delta W_{ij}|,|\Delta R_{ij}|\le\eta tS_t/n$) each term is $O_p(n^{-1/2})$, the order of $\|q_0\|$. Their sum is not small:

**Proposition 1.** $\langle e,h\rangle=a_T^T\tilde\ell_T-a_0^T\ell_0$, $\tilde\ell_T=R_TW_Th$ (transposition:
$\langle W^TR^Ta,h\rangle=a^TRWh$). At $s_n=n^{-1/2}$, $|a_0^T\ell_0|,\|q_0\|=O_p(n^{-1/2})$ (proof of Thm 2), so for the
reference $q_0=W_0^TR_0^Ta_0$, $\|e\|/\|q_0\|\ge c|a_T^T\tilde\ell_T|-o_p(1)$, while (a) gives $\|e\|\le o(\|q_0\|)$. So (a)
fails whenever the gap $a_T^T\tilde\ell_T=\mathbb E_{p_T}\tilde\ell_T-\tilde\ell_{T,y}$ stays bounded away from 0: expected in
$\Theta(1)$ μP training; not proved. The new $h$-component is feature learning itself, so no perturbation argument
around $q_0$ works. A numpy reimplementation (not the shipped path) saw $\|e\|/\|q_0\|$ of order 1 and flat in width,
with (b) persisting.

## 2. Initialisation, any readout scale: (b) and step-1 (A1) proved on paper (reviewed; Lean: Lemma S)

**Theorem 2.** $h$ deterministic, $a=A(\ell)$ any function of the logits, $\gamma=1$. For every $\delta>0$,
$P(\sum_j|g_j|\ge(\sqrt{2/\pi}\,\kappa-\delta)\|q\|\|h\|)\to1$, uniformly in $s_n$ ($2/\pi$ for Gaussian $h$).

*Proof.* (1) $z=Wh$, $P_h=hh^T/n$: $W=zh^T/n+W(I-P_h)$, and $(z,R,W(I-P_h))\overset d=(z,R,W'(I-P_h))$, $W'$ an
independent copy. With $r=R^Ta$: $q=\xi+\alpha h$, $\xi=W'^Tr\mid(z,R)\sim N(0,\sigma^2I_n)$, $\sigma^2=c_W\|r\|^2/n$,
$\alpha=(\ell^Ta-h^T\xi)/n$ ($z^Tr=\ell^Ta$).
(2) Given $(z,R)$, for $x\ge1$, w.p. $\ge1-3/x^2$ (Chebyshev): $Y=\sum_j|h_j\xi_j|\ge\sigma(\sqrt{2/\pi}\kappa n-x\sqrt n)$,
$|h^T\xi|\le x\sigma\sqrt n$, $\|\xi\|\le\sigma\sqrt{n+x\sqrt{2n}}$.
(3) $\sum|g_j|\ge Y-|\alpha|n\ge\sigma\sqrt{2/\pi}\kappa n-2x\sigma\sqrt n-|\ell^Ta|$;
$\|q\|\|h\|\le\sigma n\sqrt{1+x\sqrt{2/n}}+x\sigma\sqrt n+|\ell^Ta|$.
(4) Given $z\ne0$, $R=\ell z^T/\|z\|^2+R(I-P_z)$ with $R(I-P_z)$ independent of $\ell$, so
$\|r\|^2\ge\|(I-P_z)R^Ta\|^2\overset d=(s_n^2\|a\|^2/n)\chi^2_{n-1}$ and $\sigma n\ge\frac12\sqrt{c_Wn}\,s_n\|a\|$ w.p. $\to1$;
$|\ell^Ta|\le s_n\sqrt{2c_WK}\,x\|a\|$ w.p. $\ge1-1/x^2-o(1)$. So $|\ell^Ta|/(\sigma n)\le2\sqrt{2K}x/\sqrt n$; $s_n$ and $\|a\|$
cancel ($a=0$ is trivial).
(5) The ratio is $\ge\sqrt{2/\pi}\kappa-O(x/\sqrt n)$ w.p. $\ge1-4/x^2-o(1)$; $n\to\infty$, then $x\to\infty$. ∎

**Corollary 3 (step-1 (A1)).** Add $\sum_jh_j^4\le Mn$, $s_n=O(1)$, and $\epsilon=\tilde\epsilon s_n/\sqrt n$ (the engine's
$\tilde\epsilon/n$ at $s_n=n^{-1/2}$). With $w_j=h_j^2/n$, for every $\lambda\in(0,1)$:
$\sum_jw_j\min(|g_j|/\epsilon,1)\ge(1-\lambda^2)\,\mathbb E\min(\beta\lambda|Z|,1)-o_p(1)$, $\beta=\sqrt{c_W}a_{\min}/(2\tilde\epsilon)$,
$a_{\min}$ a lower bound in probability on $\|a\|$ (cross-entropy: $\|a\|\ge1-p_y$, bounded below as $\ell$ is tight).
*Proof.* $\sigma/\epsilon\ge\beta$ by (4). The summands are independent given $(z,R)$ with $\sum w_j^2\le M/n$, so the sum
concentrates. The rank-one part costs $\le|\alpha|\sum_jh_j^4/(n\epsilon)=O_p(n^{-1/2})$, using $\|a\|=O(1)$
(cross-entropy: $\|a\|\le\sqrt2$). Coordinates with $|h_j|<\lambda$ carry energy $\le\lambda^2$. ∎ With Lemma B,
$\|u\odot h\|^2/\|h\|^2$ is bounded below.

This supersedes the sign-flip/small-ball argument (findings 2026-10-15): no reference cotangent, $O_p(n^{-1/2})$ errors.
*Batch* ($B,K$ fixed; $g_j=\sum_bq_{b,j}h_{b,j}$, $q_b=W^TR^Ta_b$, $a_b$ any function of the logits and labels, $A$ the
$K\times B$ matrix of the $a_b$; $v_j=(h_{b,j})_b$; $V=\operatorname{span}\{h_b\}$, $d=\dim V$, $E$ an orthonormal basis,
$\ell_j=\|E^Te_j\|^2$; $\psi_V=\min_{0\ne x\in V}\|x\|_1/(\sqrt n\|x\|_2)$, so $B=1$: $\psi_V\ge\kappa$). Checked by an
independent review; the batch scale is $\|\sum_bq_bh_b^T\|_F$ ($=\|q\|\|h\|$ at $B=1$).

**Lemma S.** $\sum_j\|Me_j\|\ge\psi_{\mathrm{row}(M)}\sqrt n\|M\|_F$ (eigendecompose $M^TM$, Cauchy–Schwarz per $j$);
equality for rank-one $M$. Lean: `col_norm_sum_ge_spread` (`AdamStep.lean`).

**Theorem 2B.** $P(\sum_j|g_j|\ge(\sqrt{2/\pi}\psi_V-\delta)\|\sum_bq_bh_b^T\|_F)\to1$ for every $\delta>0$, uniformly in
$s_n$ and the inputs. *Proof.* $h_b=Ec_b$, $\tilde a_k=\sum_bc_{bk}a_b$. Condition on $(WE,R)$ as in (1) (the logits
are $RWEc_b$, so $A$ is $(WE,R)$-measurable): $g=\Xi+\rho$ with $\Xi_j=\langle W'_{:,j},R^TAv_j\rangle$ independent
$N(0,\sigma_j^2)$, $\sigma_j^2=(c_W/n)\|R^TAv_j\|^2$, and $|\rho_j|\le\|\beta\|_{op}\ell_j$,
$\beta_k=(RWE)^T\tilde a_k-E^TW'^TR^T\tilde a_k$. $\lambda_{\min}(RR^T)\ge s_n^2/2$ gives $\|\beta\|_F=O_p(\sqrt{Kd}\,Q)$,
$Q^2=\sum_j\sigma_j^2$, and $\|\sum_bq_bh_b^T\|_F^2=nQ^2(1+O_p(n^{-1/2}))$. Lemma S for $M=R^TAH$
($\mathrm{row}(M)\subset V$, so $\psi_{\mathrm{row}(M)}\ge\psi_V$) and Chebyshev give the ratio
$\ge\sqrt{2/\pi}\psi_V-O_p(d^{3/2}\sqrt K/\sqrt n)$. ∎ Two-sided: the ratio is
$\sqrt{2/\pi}\rho(A,H)+O_p(\sqrt{Kd^3/n})$, $\rho(A,H)=\sum_j\|Av_j\|/(\sqrt n\|AH\|_F)$, with the realised $A$; at
$s_n=n^{-1/2}$ it may be replaced by $A_0=(1/K-e_{y_b})_b$ only when $\|A_0H\|_F\to\infty$ (error
$O_p(B/\|A_0H\|_F)$). Disjoint supports give $\psi_V\ge\min_b\kappa_b$, $\kappa_b=\|h_b\|_1/(\sqrt n\|h_b\|)$. Per-input
$\kappa$ is not enough: $h_2=h_1$ with $m$ coordinates flipped ($m\to\infty$, $m=o(n)$), $K=2$, opposite labels, gives
the ratio $\sqrt{2/\pi}(\sqrt{m/n}+O_p(m^{-1/2}))\to0$.

**Corollary 3B (step-1 (A1)).** Energy weights $w_j=\|v_j\|^2/\|H\|_F^2$ (the change's energy is
$\sum_j\Delta\gamma_j^2\|v_j\|^2$); assume $\sum_j\ell_j^2\le M/n$, $\|h_b\|^2=n$, $\|A\|_F=O(1)$,
$\epsilon=\tilde\epsilon s_n/\sqrt n$. With $f=\sum_jw_j1\{\|Av_j\|\ge\tau\}$:
$f\,\mathbb E\min(\sqrt{c_W/2}\,\tau|Z|/\tilde\epsilon,1)-o_p(1)\le\sum_jw_j\min(|g_j|/\epsilon,1)
\le\sum_jw_j\min(\sqrt{4c_W/\pi}\|Av_j\|/\tilde\epsilon,1)+o_p(1)$. So step-1 (A1) holds iff the aggregated cotangent
$\sum_bh_{b,j}a_b$ is $\Theta(1)$ on coordinates carrying a fixed share of the energy; at $s_n\to0$ that is a label
condition (the per-class sums of $h_{b,j}$, absent classes 0, are not all equal). It fails in the example above.
Errors $O_p(n^{-1/2})$ for fixed $B$; growing $B$ is open (with a mean loss, $\|Av_j\|\sim B^{-1/2}$ for independent
inputs, so a fixed $\tilde\epsilon$ loses (A1) unless $\epsilon$ shrinks like $B^{-1/2}$).

## 3. Trained weights: one limit nondegeneracy (conditional)

Write $T$ Adam steps as an NE⊗OR⊤ program, the gain a vector parameter (TP4b Remark 2.9.9), $\epsilon\propto n^{-1}$
(Remark 2.2.6), the width-dimensional input modelled as an initial vector (TP4b Setup 2.6.3/2.6.4). If the Master
Theorem (Thm 2.6.10) applies, a.s. $\sum|g_j|/(\|q\|\|h\|)\to\mathbb E|Z^g|/(\mathbb E(Z^{nq})^2\mathbb E(Z^h)^2)^{1/2}$,
$Z^g=Z^{nq}Z^h$, and $\sum_jw_j\min(n|g_j|/\tilde\epsilon,1)\to\mathbb E[(Z^h)^2\min(|Z^g|/\tilde\epsilon,1)]$. So (b) and the
gradient-above-$\epsilon$ half of (A1) at step $T$ hold iff $P(Z^{g_T}\ne0)>0$ (the gradient's derived scale $n^{-1}$ is
attained); (A1) at step $T$ holds iff $P(Z^{n\hat m_T}Z^h\ne0)>0$ (Lemma E; momentum noncancellation).

*Sufficient (fresh direction).* $\hat Z^{W_0^Tv_T}=\sum_\tau c_\tau\hat Z^{W_0^Tv_\tau}+G_\perp$, $v=nR^Ta$, the sum over the
other vectors $W_0^T$ multiplies. $G_\perp\sim N(0,\sigma_\perp^2)$ is independent of $Z^h$, the Ż-terms and the
$\Delta W^Tv_T$ terms; $\mathbb E|G+f|\ge\mathbb E|G|$ (convex, even) gives $\mathbb E|Z^g|\ge\sigma_\perp\sqrt{2/\pi}\,\mathbb E|Z^h|$,
$\sigma_\perp^2=c_W\,\mathrm{dist}^2_{L^2}(Z^{v_T},\operatorname{span}\{Z^{v_\tau}\})$.

*Caveats.* TP4b covers $\sqrt{v+\epsilon^2}$; its footnote (tex:480) says the executed $\sqrt v+\epsilon$ fails
Assumption 2.3.2, yet $m/(N+\epsilon)$ on the cone $|m|\le CN$ is globally Lipschitz with constant $(1+C/4)/\epsilon$,
which meets the inequality form as quoted. Unresolved. The input normaliser $1/\sqrt{\langle x^2\rangle}$ needs the
standard local modification near 0.

**Open.** $P(Z^{g_T}\ne0)>0$ from structure. M1: for $\sqrt{v+\epsilon^2}$ and analytic nonlinearities,
$\mathbb E(Z^{g_T})^2$ is real-analytic in the base lr $\eta$ and positive at $\eta=0$ (Thm 2), so it vanishes only on a
discrete set. M2: $\sigma_\perp>0$. Neither is proved; both can fail at special points. M2 reduces to the newest readout
update: $\sigma_\perp^2\ge c_W\,\mathbb E\operatorname{Var}(Z^{v_T}\mid\mathcal F)$ for any $\mathcal F$ making the other
$W_0^T$-vectors measurable (distance to a span $\ge$ distance to $L^2(\mathcal F)$). Missing lemma for fixed inputs,
$T\ge2$: $Z^{n\Delta R_{T-1}}$ is not in the $L^2$ span of the earlier readout updates (sign updates with frozen feature
signs are collinear, so it needs the features' sign flips).

## 4. Adam conditions (finite-dimensional, Lean)

Lean: `formal/TensorEngine/Proofs/Programs/Training/AdamStep.lean` (B and E on the shipped step `adamDir` /
`adamUpd`, the rest on abstract sequences). For D, E ($t\ge2$): $D_j=\sqrt{\hat v_{t,j}}+\epsilon$,
$G_j=\max_{\tau\le t}|g_{\tau,j}|$.

- **A (upper):** $|u_j|\le S_t$ (claim `adam_step_bound`).
- **B (step-1 magnitude):** $\frac{|g|}{|g|+\epsilon}\ge\frac12\min(|g|/\epsilon,1)$ (`adam_ratio_ge_half_min`); for $w\ge0$,
  $\sum w=1$: $\sum_jw_ju_j^2\ge\frac14(\sum_jw_j\min(|g_j|/\epsilon,1))^2$ (`adam_first_step_magnitude`).
- **C (step-1 pairing):** $\sum g_ju_j\ge\sum|g_j|-n\epsilon$ (claim `adam_first_step_pairing`).
- **D (later pairing):** $\hat m_t=\omega_tg_t+(1-\omega_t)\hat m_{t-1}$, $\omega_t=\frac{1-\beta_1}{1-\beta_1^t}\ge1-\beta_1$
  (`adam_momentum_hat_step`, `adam_momentum_hat_weights_sum`, `adam_momentum_hat_weight_ge`). Under the cone condition
  $(1-\omega_t)\sum g_t\hat m_{t-1}/D\ge-(1-s)\omega_t\sum g_t^2/D$ (slack $s$) and persistence
  $\sum_{j:|g_{t,j}|\ge\kappa(G_j+\epsilon)}|g_{t,j}|\ge\rho\sum|g_{t,j}|$: $\sum g_tu_t\ge s\kappa\rho\,\omega_t\sum|g_t|$
  (`adam_late_pairing`). Some condition is necessary (claim `momentum_late_step_no_pairing`).
- **E (later magnitude):** $\sqrt{\hat v_t}\le G$ (`adam_second_moment_le`), so $|u_{t,j}|\ge|\hat m_{t,j}|/(G_j+\epsilon)$ and
  (A1) at step $t$ follows from $\sum_jw_j\min(|\hat m_{t,j}|/(G_j+\epsilon),1)\ge c$.

## 5. Engine statement

(A1) is not specific to gains: `tested-use noncancellation` is relative to the observed $\operatorname{rms}(U)$
(`probes.tested_use_noncancellation`), so $\operatorname{rms}(U)$ attaining the lr was unstated for matrices too.
`assumptions.ATTAINED_STEP_MAGNITUDE` ("attained step magnitude") states it: writing the update over its normalisation
basis $B_k$, on elements carrying a fixed share of the input energy $\mathbb E\|B_kx\|^2$ they act on, the damped
quantity is not below its damping and the numerator keeps a fixed share; otherwise the derived change is an upper
bound only. `Optimizer.assumptions_for` states it when the selected transform `needs_attained_step`: it is damped
(`damping`) or gradient-free; a graft needs it if either part does, a wrapper if its inner or its own damping does
(NorMuon's and AdaMuon's post-moment eps). Muon's capture does not entail it (capture is scale-free); a Stated entails
another only through a claim declaring the pair (`Claim.entails`, `calculus.deduplicated`). A
normalised step (`UnitRMS`, sphere) attains its total size by construction but still needs the energy share.
`ADAM_STEP_BOUND.unattained` stays empty (it would make `non_lazy` unsatisfiable).

**Spectral cases.** Basis and condition per transform (Muon's derived, the rest stated) ($w$ the input-energy weight):
- Muon, DUAL spectral: $u_jv_j^T$ with executed values $p^K(s_j/(\|M\|_F+\epsilon))$; attainment is
  $\sum_jw_jp^K(\cdot)^2\ge c$, $w_j=v_j^TC_{in}v_j/\operatorname{tr}C_{in}$, i.e. the right singular vectors above the
  Newton-Schulz crossover carry an energy share and $\epsilon\le C\|M\|_F$. That is $\kappa_{in}=\Theta(1)$ for the
  executed update, so `orthogonal input-covariance capture` entails it and Muon does not state it again; its
  per-parameter capture certificates carry the damping part as `damped normalisation floor`. The saturated branch,
  read at the damped values, carries it for the flat path; `flat singular spectrum` alone is $\epsilon$-free.
- Shampoo: pairs $q_ip_j^T$; eigenvalues $\ge c\epsilon$ and $|q_i^T\hat mp_j|\ge c\lambda_i^{1/2}$ on pairs carrying a
  share of $p_j^TC_{in}p_j$. At step 1 of the full-rank variant the damping part follows from `flat gradient spectrum`;
  the momentum part does not, so it stays stated. SOAP: Adam's (A1) in the rotated basis; `damping_above_roundoff`
  bounds $\epsilon/\|G\|_F$ from below, this from above. DUAL columns / rows: per-vector $\|m\|/(\|m\|+\epsilon)$ on
  columns / rows carrying an input-energy share (token frequency for a lookup).
