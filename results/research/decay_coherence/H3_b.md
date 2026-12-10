# H3_b: deriving rho_T and its depth drift g

Read-only worker. Nothing was run; every number marked "(arith)" is hand arithmetic on repo or paper text. Paper
claims are quoted from `docs/papers/*.md` (anchors there). Labels: PROVED / DERIVED UNDER APPROXIMATION (named) /
CONJECTURE. Notation: U_l = I_l + V_l, I_l the write of block l at its init weights (stream drift included, i.e. a
zero-mean-in-W(0) part), V_l the write change from block l's own updates. e_I, e_V are mean ||I_l||^2, ||V_l||^2;
rho_II, rho_VV are the pairwise-mean Gram ratios (mean over l != l' of <.,.> over the geometric mean of norms).

## 0. Result in six lines

1. Exact algebra (PROVED): rho_T = (rho_II e_I + 2 rho_IV sqrt(e_I e_V) + rho_VV e_V) / (e_I + e_V + 2 <I_l,V_l>).
2. Init writes are Gram-independent across blocks (rho_II = 0, DERIVED UNDER APPROXIMATION: width-limit DMFT), so
   rho_T ~ rho_VV * s, s = e_V / (e_I + e_V), the learned share of a block's write energy.
3. Learned writes of one-matrix blocks are driven by one shared backward stream gradient, so rho_VV = rho_V is
   Theta(1) uniformly in L, at alpha = 1/2 and 1, SGD and Adam alike (Mehler). It converges to a continuum kernel
   ratio rho_V = (double integral of k) / (integral of k's diagonal).
4. Hence all of the depth drift of rho_T is the share s: with maximal update (|sum V| = Theta(1)) e_V ~ L^-2, and
   e_I ~ L^-2alpha for multiplier L^-alpha, so **g = 2(1 - alpha)** for alpha in [1/2, 1]: g = 1 at alpha = 1/2, g = 0
   at alpha = 1 (rho_T -> rho_infty > 0), the same for SGD and Adam. The engine's max(1/2, 1 - g/2) is algebraically
   right and equals alpha: the law is self-consistent at every g, it does not select alpha.
5. g is graph-derivable given the multiplier exponent (it is minus twice the engine's own `step_share` exponent);
   rho_0 = rho_V(T) s(T) is a run property. It rises with T (executed: it does) and is not a per-weight decay
   coherence; the two meet only through e_V / e_I (section 5).
6. A real inconsistency to check: if the law's lr/eps factors follow Q^-1/2 per block at g > 0, they give per-block
   learned writes L^-alpha, not L^-1; with rho_V = Theta(1) that explodes (this is the executed failure of the rho = 0
   end). The learned-change coefficients should sit at the coherent end at every alpha (section 3.3).

## 1. Setting and hypotheses

- H1 (limit order, physics-level). Width N -> infinity first at fixed L (single-site DMFT / Tensor-Program closure,
  independent Gaussian zero-mean init draws), then L -> infinity. Source status: depthwise.md "derived at the level
  of rigor of physics, rather than formal proof" [L:784]; infinite_depth_dynamics.md proves init-time statements and
  states the training-time width limit "through Tensor Programs, with only the one-update case worked out"
  [tex: proofs:2395-2399, 2696-2714].
- H2 (additive stream). h_L = h_0 + sum_l U_l in the stream metric (pre-norm / plain residual). Fails for post-norm,
  normalised streams, mixed hyper-streams (section 6).
- H3 (independent last maps). Each block's last map is Gaussian, zero-mean, independent of every other block's and of
  its own input at init, non-zero variance. Then given the trajectory E<I_l, I_l'> = 0 for l != l'.
- H4 (single driver). The block's learned write is a function of the backward stream gradient g^{l+1} at its write
  point times scalar feature kernels: SGD, one-matrix block (depthwise.md eq for dW/dt, [L:995-1010]); or an
  elementwise odd nondecreasing map F of g (sign/Adam), g jointly Gaussian across layers.
- H5 (stable init). sum_l L^-2alpha ||J_l||^2 = O(1) (the engine's init stability), so the stream gradient moves
  O(1) in total through the stack.
- H6 (maximal update). ||sum_l V_l|| = Theta(1) at the tuned lr (the engine's desideratum).
- H7 (cross I-V terms). sum_{l,l'} E<I_l, V_l'> is o(|sum V|^2) or sign-definite. Not proved (section 7).

## 2. The decomposition and the kernels

### 2.1 Algebra (PROVED, no hypothesis)
Q_T = sum_{l,l'} <U_l,U_l'> = sum_l ||U_l||^2 (1 + (L-1) rho_T) is the definition of rho_T. Expanding U = I + V,
sum_{l != l'} <U_l,U_l'> = sum_{l != l'} <I,I'> + 2 sum_{l != l'} <I_l,V_l'> + sum_{l != l'} <V,V'>.
Under H3 the first sum is 0 in expectation, and at N = infinity its fluctuation vanishes (each <I_l,I_l'> is a
neuron average of independent-increment products). So

  rho_T (L-1) = [ sum_{l != l'} (<V_l,V_l'> + 2<I_l,V_l'>) ] / [ sum_l ||U_l||^2 / L ].        (2.1)

### 2.2 Init writes (DERIVED UNDER APPROXIMATION: DMFT, H1+H3)
The DMFT states the init-weight innovation as Brownian: "<du(tau,x,t) du(tau',x',s)> = Phi(tau,...) delta(tau - tau')
d tau" (depthwise.md Prop. full_DMFT_limit, [L:1403-1436]; also lazy case [L:673-688]); infinite_depth_dynamics.md
gives the same at init: independent standard Gaussians z_l "independent across layers" (Prop. layerwise-gaussian-
representation, [tex: init:75-109]), and Prop. GIA: the reused-transpose correlation is "<= C n^-1 uniformly in L"
([tex: init:116-128], proved, init only). So rho_II = 0 and e_I = L^-2alpha Phi(T) with Phi the diagonal feature
kernel (mean squared preactivation write). The init write's energy also moves with training through the stream
drift inside Phi(T), which is why I_l "includes its change from stream drift".

### 2.3 Learned writes: the shared backward signal (derivation)
SGD, gradient flow, one matrix per block: depthwise.md [L:995-1010] gives
dW^l/dt = (eta0 gamma0 / sqrt(LN)) E_x Delta g^{l+1} phi(h^l)^T and
h^{l+1} = h^l + L^-1/2 W^l(0) phi(h^l)/sqrt(N) + (eta0 gamma0 / L) int ds E_x' Delta(x',s) g^{l+1}(x',s) Phi^l(x,x';t,s).
Hence the learned write is V_l(t) = (1/L) eta0 gamma0 int ds C_h^l(t,s) g^{l+1}(s) with scalar kernel C_h (= Phi Delta p
+ A, the DMFT's, including the response term A), and for blocks l, l' (continuum tau = l/L):

  <V_l,V_l'> = L^-2 k(tau,tau'),   k(tau,tau') = (eta0 gamma0)^2 int ds ds' C_h(tau;t,s) C_h(tau';t,s') G(tau,tau';s,s'),   (2.2)

G(tau,tau';s,s') = <g(tau,s) g(tau',s')> the neuron-averaged cross-layer, cross-time gradient kernel. The cross-block
coherence of learned writes is the cross-layer coherence of the *same* stream gradient. For l < l' at init:

  g^l = g^{l'} + L^-alpha sum_{k=l}^{l'-1} phi'(h^k) (.) (W^k)^T g^{k+1}/sqrt(N).

The increments are conditionally mean-zero given g^{l'} (GIA: the transposed use of W^k is independent of g^{k+1} up
to C/n, proved at init), so E<g^l,g^l'> = E||g^l'||^2 (a backward martingale; DERIVED UNDER APPROXIMATION: H1, GIA).
The correlation coefficient is r(l,l') = sqrt(G(l')/G(l)) with, from the paper's lazy ODE d_tau G = -G <phi' phi'>
(Prop. lazy_limit), G(tau)/G(tau') = exp(int <phi'^2>) <= exp(sup phi'^2). Linear case: G = e^{1-tau} (the paper prints
G_0 = e^-tau + 1 - e^-1, which contradicts its own ODE; see depthwise.md note 9a-2, VERIFIED), so r = e^{-|tau-tau'|/2}
>= e^-1/2 = 0.61; ReLU: <phi'^2> = 1/2, r >= e^-1/4 = 0.78. For alpha > 1/2 the stream gradient moves
O(L^{1-2alpha}) -> 0 and r -> 1. So under H5 **G(tau,tau') is a positive kernel bounded below uniformly in L**: the
paper's own phrase for why (depthwise.md section 6 item 3, [L:1274-1280]): "the gradients g^l are correlated across
layers (long-range correlations)"; CompleteP likewise: "the v^l are strongly correlated across layers ... the sum
over layers is Theta(L)" (completep.md, claim D2, [app:53, 80]).

**Theorem B (DERIVED UNDER APPROXIMATION; H1-H5).** rho_VV -> rho_V := (int int k dtau dtau') / (int k(tau,tau) dtau)
in (0, 1], independent of L (a Cauchy-Schwarz ratio, <= 1; >0 because k > 0 pointwise at small T, and the kernel is
continuous in T). Not claimed: positivity of k for all T (a sign change of C_h across the layer coordinate is not
excluded).

Worked case (first-order in eta0, linear phi, alpha = 1/2; (arith), using the corrected G = e^{1-tau}, Phi = H_0 =
e^tau [depthwise.md L:1591, with 9a-2]): k = (eta0 gamma0 Delta)^2 e^{tau+tau'} e^{1-max(tau,tau')} = (...)^2 e e^{min}.
Then int int k = e (2e-4), int k_diag = e (e-1), rho_V = (2e-4)/(e-1) = 0.836. Same with a sign (Adam) first step:
k_A = e^{(tau+tau')/2} (2/pi) arcsin(e^{-|tau-tau'|/2}), Simpson on 5 nodes gives rho_V ~ 0.67 (arith, +-0.01).
Executed ReLU pre-norm stack under Adam (not an input): rho_V ~ 0.40-0.50, section 4. Same order, not equal.

### 2.4 Adam (PROVED for the Gaussian transform; DERIVED UNDER APPROXIMATION for the rest)
Adam's step on entry (i,j) is not proportional to g_i phi_j; at ~sign-regime it is F(history of g_i phi_j) with F
odd, nondecreasing. For jointly standard Gaussian (X,Y) of correlation r in [0,1] and odd nondecreasing nonconstant F
(Hermite expansion, Mehler): E F(X)F(Y) = sum_k a_k^2 r^k >= 0. This is nondecreasing and convex in r, equals EF^2
at r = 1 and 0 at r = 0, so (a_1^2 / EF^2) r <= E F(X)F(Y)/EF^2 <= r, a_1 = E F'(Z) > 0. For sign: (2/pi) arcsin r, with
(2/pi) r <= (2/pi) arcsin r <= r. So the cross-block coherence of Adam's learned writes is a monotone map of the
gradient correlation r, at least (2/pi) r: **Theta(1) whenever r is** (PROVED for the transform; the Gaussianity of the
per-entry gradient pairs and the time structure of m / sqrt(v) are H4 assumptions). What Adam changes:
(a) amplitude: V_l's amplitude is c*lr per entry, independent of |g| (the SGD kernel's G(tau) weighting disappears);
(b) coherence is contracted by the map above (0.67 vs 0.84 in the worked case); (c) common random numbers: all blocks
see the same batch, so a gradient-noise component is shared too (section 5), so the sign of a noisy entry is
still shared across blocks at the same step.
Adam does **not** change which g arises (section 3), only rho_V and the constant in rho_0.

## 3. Exponents

### 3.1 rho_0(T) and the share
From (2.1) with rho_II = 0 and H7: rho_T = rho_V s_T (1 + o(1)), s_T = e_V/(e_I+e_V), up to a cross term bounded by
2 sqrt(s(1-s)) (cosine) on the diagonal. Parts: rho_V (L-flat, section 2.3, depends on T through C_h and on the
optimizer), s_T (a ratio of write energies per block).
- Small T: V ~ T (SGD, linear in steps), e_V ~ T^2 (eta0 gamma0 ... ), so rho_0 ~ rho_V (eta0 T)^2 kappa^2 / Phi: the
  dimensionless (lr x horizon) squared over the init write energy.
- Late T without decay: e_V saturates with the loss (gradients vanish), s_T rises toward 1: rho_T -> rho_V.
- With decoupled decay of the weight, the init part is forgotten at (1 - lr wd)^{T}: e_I(T) = q^2 e_I(0); past the
  decay horizon s_T -> 1 (see section 5).

### 3.2 Depth drift g (DERIVED UNDER APPROXIMATION: H1-H6)
Multiplier L^-alpha, lr chosen so ||sum V|| = Theta(1). With rho_V = Theta(1) (Theorem B) H6 gives
||V_l|| = Theta(L^-1), e_V = Theta(L^-2). Init writes: e_I = L^-2alpha Phi. Therefore

  rho_T ~ rho_V e_V / e_I ~ L^{-2(1-alpha)}  (1/2 <= alpha < 1),   rho_T -> rho_infty (alpha = 1),

  rho_infty = (int int k) / (int Phi dtau + int k(tau,tau) dtau)                           (3.1)

(exact continuum form: sum_{l != l'}<U,U'> -> int int k, sum_l ||U_l||^2 -> (1/L)(int Phi + int k_diag) at alpha = 1.)
At alpha = 1/2: sum ||U||^2 -> int Phi, so rho_T (L-1) -> kappa := int int k / int Phi, i.e. rho_T ~ kappa / L: g = 1.
Summary: **g(alpha) = 2(1 - alpha) on [1/2, 1]**: g(1/2) = 1 (Depth-muP, SDE scaling), g(1) = 0 (CompleteP, ODE scaling).
Forms identical for SGD and Adam; only rho_V and the constants differ. In engine terms this is exactly the amplitude
`step_share` exponent: the audit notes "block groups share L^(alpha - 1)" (`tests/test_decay_reading.py:43-49`),
so g = -2 x (that exponent) (energy = amplitude squared): the engine already derives the quantity g needs.

Check of the engine's stated form (depth_law.py `RUN_DEPTH_COHERENCE`): with S = 1 + (L-1) rho_0 (L/L0)^-g,
S ~ L^{1-g} (g < 1), ~ const (g >= 1), so (Q/ sum||U||^2)^{1/2} ~ L^{(1-g)/2} and the sum Q^{1/2} ~ L^{1/2} L^{(1-g)/2} =
L^{1-g/2} (g < 1), L^{1/2} (g >= 1): the quoted max(1/2, 1 - g/2) is right (g < 0 grows past the ends; the ends'
bracket is then invalid, as the code states). The law's multiplier is c* = Q^{-1/2}: exponent -(1 - g/2) =: -alpha_out.
Plugging g = 2 - 2 alpha gives alpha_out = alpha **for every alpha**: the law is a fixed-point identity, not a
selector. Quantitatively at alpha = 1/2 the law's transfer is L^-1/2 (1 + rho_0 L0)^... a depth-free constant,
exactly Depth-muP; at alpha = 1 it is L^-1 (rho_0 > 0).
Also (CONJECTURE-free corollary): DEPTH_FREE_MAKEUP holds at every alpha in [1/2, 1] in this model (makeup^2 = e_I-part
(depth-free at 1/2, vanishing above) + the O(1) learned part), so makeup + rho_T do not pick alpha either. What picks
alpha is a desideratum: Complete(d)P's D3 (complete feature learning in every block, `completep.md` claim D3, "Only
CompleteP (alpha = 1)...") or Depth-muP's maximal feature diversity (`tp6.md` Claim 7.5, kappa = 1/2). Neither is
a statement about rho_T.

### 3.3 Where the law and Theorem B disagree (needs a code check, not run)
The law puts each block's *change* at Q^-1/2 with Q built from the *whole-write* ratio rho_T, and its lr / eps
factors interpolate the two ends (`depth_factors`, affine in the sum exponent, tests at betas 1/4, 1/2, 3/4). At g > 0
the per-block learned amplitude is then Q^-1/2 ~ L^-alpha_out, but Theorem B needs L^-1 (H6 with rho_V = Theta(1)):
sum V ~ L^{1-alpha_out} diverges. The relevant Gram ratio for the *change* is rho_VV (depth-flat), not rho_T; rho_T
(through e_I) only governs the init writes, i.e. the multiplier. This is the same statement as TP VI Claim 7.2
(stable iff alpha + gamma >= 1, `tp6.md:147`) and as CompleteP's lr L^{alpha-1}: lr = L^{alpha-1}, eps = L^-alpha at
every alpha (completep.md Table 1 general-alpha column, [main:85-92]). The findings log (2026-11-21) records that the
engine's rho = 0 end is the "(alpha, gamma) = (1/2, 0)" of TP VI and "fails"; that is this. The interior-beta
solutions mix c and lr on one line; I did **not** read the interior lr exponents out of `parameterize`, so whether the
affine family has c.lr = L^-1 at interior beta is unchecked (if it has, the law needs no repair there).
Proposed repair (CONJECTURE: depends on the check): multiplier factor from rho_T as now (init + learned, Q_T^-1/2);
every learned-change coefficient (lr, eps, decay along the update) at the coherent end e_coh, or at the ratio computed
with rho_V instead of rho_T.

## 4. Consistency with the engine's own executed data (not an input)
Table in `docs/findings_log.md` 2026-11-21 (pre-norm ReLU-MLP stack, Adam, independent-end coefficients (1/2, 0),
batch 1, frozen embedding/readout, width 512, 10 seeds). With D_I = D(T=0) = 1.61 (init part, depth-free) and
D_V = D - D_I, the implied rho_V = rho_T D / D_V (arith; assumes <I_l,V_l> = 0 on the diagonal, rough):

| T | L=4 | L=16 | L=64 |
|---|---|---|---|
| 1 | 0.40 | 0.43 | 0.47 |
| 5 | 0.47 | 0.43 | 0.40 |
| 20 | 0.48 | 0.50 | 0.50 |

rho_V is flat in L (0.40-0.50) and in T, while rho_T moves 0.43 -> 0.39 (T = 20), 0.32 -> 0.18 (T = 5), and D_V falls
(T = 5: 3.4, 2.0, 1.3). So the observed rho_T drift is the learned share, not coherence: matches section 3. Not
explained: why D_V falls like L^-0.4 here ((1/2, 0) predicts an L-independent per-block amplitude); a negative
<I_l,V_l> (updates cancelling the init write) would do it, unchecked (that is H7). The same table has the coherent
end (branch L^-1): "falls from L = 4 to 16 and grows by less than 5 % from 16 to 64", i.e. g ~ 0 as section 3.2 (alpha = 1).
The pre-norm transformer fit in the 2026-11-19 entry (rho_0 = 0.068, g = 0.22, L = 4..32, PR #351) is not g = 0:
O(1/L) Riemann corrections explain roughly 1.2x of the measured 1.7x drop (arith); the rest is unexplained (candid).

## 5. Link to the per-weight decay coherence (todo 1222-1225): precise answer
Question: if a block's weight is diffusive over its decay memory 1/(lr wd), are learned writes less coherent across
blocks?
- **No effect on rho_V (DERIVED UNDER APPROXIMATION).** Split each step into mean m and batch noise xi. Per-block
  accumulation over the window: Delta W^l = sum_s a^{T-s}(m_s^l + xi_s^l). Cross-block inner products:
  <xi_s^l, xi_s'^l'> = 0 for s != s' (independent batches) but = r(l,l') sigma^2 at s = s': **all blocks see the same
  batch**, so the noise is common across blocks within a step. Diffusion therefore sums same-time cross-block terms
  (coherence r each) exactly as the mean does; the normalised cross-block coherence of Delta W's write is a convex
  combination of r-type numbers, Theta(1) whether the weight is coherent or diffusive. (Noise-dominated training, the
  engine's `noise_dominated` default, does not reduce rho_V; I derived this at the level of Gaussian blocks, H4.)
- **Effect on s (the real link).** Coherent accumulation gives e_V ~ (window)^2, diffusive ~ window; the ratio is the
  K_a factor in `step_correlation`. And decay forgets the init: e_I(T) = (1 - lr wd)^{2T} e_I(0). So rho_T
  = rho_V e_V/(e_V + e_I) moves with decay through e_V/e_I only. This is the same ratio as `Rule.step_share`
  (one copy's change over its own init at its use). If the engine's fixed-point decay reading keeps decay "the size of
  the update" (wd ~ share), the init part is forgotten at depth, s -> 1, rho_T -> rho_V and g -> 0 at every alpha
  (CONJECTURE for the combined statement: needs c = lr wd T growing along depth).
- So the two "coherences" are distinct objects: rho_V is cross-*block*, same time (set by the stream gradient);
  `DecayRun.coherent` is per-*weight*, cross-*time* (set by the SNR of one block's own gradient history). Their only
  common ingredient is e_V/e_I. Nothing in rho_T can supply `DecayRun.coherent` (agrees with the todo's note).

## 6. Counterexamples and where the hypotheses fail
(a) **Default g = 0 wrong:** every alpha < 1 run (Depth-muP, alpha = 1/2: g = 1; alpha = 3/4: g = 1/2). Asserting
g = 0 with alpha_run = 1/2 is a mismatch the law cannot detect (section 3.2), and a g = 0 assertion with
rho_0 tiny (T small, e_V/e_I ~ T^2) puts L* = (1 - rho_0)/rho_0 far beyond the tested depths: the law then behaves
as the independent end in range, which the executed table shows fails.
(b) **Form g = 2 - 2 alpha wrong, g = 0 right:** zero-initialised output maps (e_I = 0; the repo's step share is ONE
there, `decay_reading.py:116-118`; depthwise.md's alpha experiment uses "zero-initialised branch readouts"): s = 1,
rho_T = rho_V at every alpha (so also at alpha = 1/2). Weight-tied / looped blocks: I_l = I_l', rho_II = 1, H3
fails; rho_T = Theta(1) from init (`roles` already treats tied blocks coherently).
(c) **Pre-norm attention + MLP unit:** the two maps of one depth unit read the same stream gradient, so the unit's V
is coherent within the unit; H4 plausible for two-matrix sub-blocks (the write through the transposed second map
is ~ W_b W_b^T g = c g + fluctuation, the Yao-Wu-Gao coupling, which is O(L^-2) per layer after training,
[tex: train:217-221]): g follows the unit's alpha. Softmax attention at init averages values over positions: the init
write is still zero-mean in W_o, so H3 holds; a *position-mean* of V_l (shared direction across tokens) raises rho_V in
the stream metric summed over tokens (a data effect, not L).
(d) **Post-norm:** h_{l+1} = Norm(h_l + c F_l): H2 fails, writes reach the output through attenuating Jacobians
J_{l->L}; effective writes have Gram ratio below rho_V and a depth-dependent weight. CONJECTURE: rho_T falls faster
than L^-(2 - 2 alpha) at alpha = 1/2 (attenuation) and is unchanged at alpha = 1.
(e) **nGPT / normalised stream:** the lerp write alpha_l (Norm F - h_l) has a shared radial component -alpha_l h_l
with E<I_l,I_l'> = alpha_l alpha_l' <h_l,h_l'> != 0, so H3 fails; the tangent-space learned writes live in different
tangent spaces (projector I - h h^T moves O(1) over depth), so r is the coherence of *projected* gradients, still
bounded below if h moves O(1). Raw-write Gram is dominated by the radial term; use the tangent writes. CONJECTURE.
(f) **mHC / hyper-connections:** identity H_res at init is the multi-stream residual (H3 holds); trained H_res^l mix
streams, and block l's write reaches the read through P_l = prod_{k > l} H_res^k: the effective writes' Gram is
< rho_V when the products differ per l. g could become > 0 with training time; CONJECTURE (no derivation).
(g) **MoE:** V_l(t) sums the backward signals of the tokens routed to the same expert in block l, and expert
partitions are independent across blocks. The *same-token* cross term is shared (weight of one token out of the expert's
exposure B a / N), the cross-token cross terms are shared only through the mean gradient component: rho_V is reduced
by the shared-token fraction, ~ 1/(tokens per expert) in the noise-dominated regime. CONJECTURE (routing and data
dependent); it enters rho_0, and if the expert load changes with L, g.
(h) **Early vs late T:** early rho_0 ~ T^2 s_0 (section 3.1) and the law's "assumed equal on the base run" breaks
if base and target horizons differ; never reuse along duration (as the premise says). Late T with decay or vanishing
gradients: rho_V can leave the L-flat regime when gradients vanish unequally across depth (the audit's radius
anomaly: teacher learned to ~1e-3, gradients falling L^-1.32; `findings_log.md:1812-1830`).
(i) **Adam outside the sign regime:** eps >~ sqrt(v): V ~ g, SGD-like kernel (G-weighted); no change to g.

## 7. Gaps (candid)
- Theorem B rests on a physics-level DMFT, one-matrix blocks, gradient flow / one-step SGD (the paper states "Time and
  sample size are O(1)", [L:784]); Yao-Wu-Gao prove only the one-update width limit. Multi-step, multi-matrix and
  Adam are H4-conditional. Convergence of rho_VV to the kernel ratio (rate) is the Riemann sum's O(L^-1).
- H7 (cross I-V terms) is open: E<I_l,V_l'> arises through the response functions A, B (the part of V correlated
  with W(0)); I argued it vanishes at leading order in linear networks (the backward innovations are independent of the
  forward fluctuations), not for nonlinear ones. A negative diagonal <I_l,V_l> is a candidate for the D_V fall in section 4.
- "k > 0 for all T" and the continuum value of rho_V at finite T are not derived (only first order in eta0, linear phi).
- The premise's "each unit's write norm per unit factor depth-free" is consistent here (init dominates the write at
  alpha < 1, at alpha = 1 lr is depth-free) but I have not checked it against the interior-beta lr (3.3).
- The law's treatment of changes at rho_T rather than rho_V (3.3) is the one place I think the shipped structure is
  wrong, not just under-derived; it needs the coefficient check before anything is changed.

## 8. What is derived vs what stays stated: draft premise text

**Derived, replaces the drift clause of `RUN_DEPTH_COHERENCE`** (a `Decided`/derived label, conditional on its
hypotheses): `depth write share`. "On a residual stream whose blocks' last maps are independent, zero-mean at init
(init writes then have Gram ratio 0), with a multiplier L^-alpha and the maximal update (the blocks' learned writes
sum to Theta(1) at the tuned lr), the whole-write Gram ratio at the horizon is rho_T = rho_V s_T: rho_V the learned
writes' Gram ratio, s_T = e_V/(e_I + e_V) the learned share of a block's write energy. With rho_V bounded below
uniformly in L, e_V ~ L^-2 and e_I ~ L^-2alpha, so rho_T ~ L^-2(1-alpha) (alpha < 1) and rho_T -> rho_infty at
alpha = 1: the drift g = 2(1 - alpha) = -2 x the block weights' step-share exponent. Holds for SGD and for Adam in
the sign regime (monotone gradient transform); not for zero-init, tied, normed-stream, mixed-stream or routed blocks."

**Stated (the run property that stays asserted, replaces `RUN_DEPTH_COHERENCE`'s rho_0):** `learned write coherence`.
"At the tuning horizon T the blocks' learned writes (the writes' change from their own updates, in the stream metric
before the final norm) have a Gram ratio rho_V(T) in (0, 1] bounded below uniformly in L: they are driven by one
stream gradient. Its value, and the learned share s_T of a block's write energy, are properties of the run (horizon,
lr, data, optimizer) and of the base constants; asserted at the base run, equal at the target run; never reused along
the duration axis."

**Not derivable from graph + optimizer descriptor + stated assumptions:** rho_V(T) (needs the trained kernel C_h, G;
only the first step is closed-form, e.g. `tests/relu_sign_recursion.py` for the sign step on a ReLU stack),
s_T (needs lr, T, loss), alpha itself (a desideratum: D3 or feature diversity, not a Gram statistic).

## 9. Outputs requested, checklist
1 (decomposition, kernels): sections 2.1-2.4, Theorem B, eq. (2.2), (3.1). 2 (exponents, check of max(1/2, 1 - g/2),
which g per alpha and optimizer): 3.2. 3 (graph-derivable?): g yes (given alpha), rho_0 no; premise texts: section 8.
4 (decay link): section 5. 5 (counterexamples): section 6. Engine-facing finding to test first: 3.3.
