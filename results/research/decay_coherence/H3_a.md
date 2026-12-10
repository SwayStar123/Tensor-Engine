# H3_a: deriving rho_T and its depth drift g

Read-only worker, origin/master. Nothing was run. Labels: PROVED (algebra or a fully hypothesised argument),
DERIVED-APPROX (physics-level scaling argument under the named approximation), CONJECTURE.
Papers quoted from `docs/papers/*.md` (anchors `[L:n]` = depthwise.md's TeX lines, `[app:n]`/`[main:n]` = completep.md).

## 0. Setting and notation

Stream h_L = h_0 + sum_l c U_l, U_l = whole write of depth unit l at the unit multiplier (c = the tuned factor).
Q = sum_{l,l'} <U_l,U_l'> = |sum U|^2, so with kappa := Q / sum|U_l|^2:

  (0.1) kappa = 1 + (L-1) rho_T   (identity, PROVED; definition of rho_T). Hence rho_T >= -1/(L-1), and
        "rho_T(L) = rho_0 (L/L0)^-g with g = 1" is exactly "kappa(L) converges to a depth-free constant".

Split U_l = a_l + b_l: a_l = write at the init weights of block l (stream drift included in the readout only through the
read of h_l); b_l = change of the write from block l's *own* weight updates, W_l(T) - W_l(0). (The stream-drift change
of a_l is O(1/L) per block and is carried inside b_l's cross terms in 2.3; it is not a separate Gram.)
Per-block power A = |a|^2, B = |b|^2, beta := B/A (the learned/init write power ratio). Learned pair cosine
k_ll' := <b_l,b_l'> / sqrt(B_l B_l'), kbar its mean over pairs.

## 1. Init writes are martingale differences (rho = 0 at T = 0)

Hypotheses. H1: block l's write is linear in an output matrix W_l^out, a_l = W_l^out z_l with z_l a function of h_l and of
the block's other (input-side) weights; H2: W_l^out are independent across l, zero-mean, and independent of (h_0, the
input-side weights, all z); H3: h_l is a function of {W_k, k < l} (feed-forward stream; a pre-norm read of h_l is fine).
Theorem 1 (PROVED). For l < l': E[<a_l,a_l'>] = 0 exactly, and Var(sum_{l<l'} <a_l,a_l'>) <= sum_l' E|sum_{l<l'} a_l|^2 E|a_l'|^2 / n
(n = width, isotropic W^out entries variance 1/n per row). Proof: a_l and z_l' are F_{l'-1}-measurable (H3), so
E[<a_l, W^out_l' z_l'> | F_{l'-1}] = <a_l, E[W^out_l'] z_l'> = 0 (H2); the variance is the martingale-difference sum
with conditional second moment |a_l|^2 |z_l'|^2 / n. Hence kappa_init = 1 + O(L n^-1/2) relative, i.e. rho_init = 0 in expectation
and O(n^-1/2 L^-1) fluctuation: Gaussian width limit, "independent writes" is a theorem, not an assertion.
Fails (so the premise is needed): tied or shared output weights (rho = 1), shared biases (nonzero-mean writes), a
post-norm after every add (writes no longer additive, 5.2), data-dependent W^out (hypernetwork).
The repo has this at depth_law's rho = 0 end and in `DEPTH_COHERENCE` (HORTH); this is the clean statement behind it.

## 2. Learned writes are coherent through the shared backward signal

### 2.1 Structure of b_l (SGD, any batch)
Depthwise `[L:995-1010]`: d W^l/dt = (eta_0 gamma_0 / sqrt(LN)) E_x Delta(x,t) g^{l+1}(x,t) phi(h^l(x,t))^T, hence the block's
write change at input x' (one gradient step, one sample x, Phi^l the feature kernel):

  (2.1) b_l(x') ~ -eta Phi^l(x,x') Delta(x) g^{l+1}(x)   (multi-step/sample: sum over (x,s) with weights Delta(x,s) Phi^l(x,x';t,s)).

So <b_l,b_l'> = sum Delta Delta' Phi^l Phi^l' <g^{l+1}(x,s), g^{l'+1}(x',s')>: the learned Gram is the **two-layer
gradient kernel G(tau,tau')** of the backward process, weighted by feature kernels. The paper says exactly why it is
Theta(1): "<g^k g^k'> ~ O(1) for all k, k'. This fact arises from the skip connections, which generate long-range
correlations across layers" `[L:1280]`; CompleteP: "backward variables are strongly correlated across layers ... a sum
over L layers of v^l is Theta(L)" (completep.md, 4.x, [app:51-59, app:80]).
Continuum kernel: k(tau,tau') = G(tau,tau') Phi(tau)Phi(tau') / sqrt(norms), tau = l/L.

### 2.2 The kernel in the lazy-at-init limit (closed form)
H4 (width-first DMFT at the first step: kernels at their init values, response functions A, B dropped, phi linear or
the Gaussian/ReLU kernel). Backward increments at init are independent of the later gradient (`[L:1143-1171]`:
g^l = g^{l+1} + L^-1/2 phidot z^l, z^l ~ GP(0,G^{l+1}) fresh), so for tau < tau': <g(tau) g(tau')> = G(tau') (a martingale in
backward depth). Linear phi, `prop:lazy_limit` `[L:673-688]`: dG/dtau = -G, G(1)=1 => G(tau)=e^{1-tau} (the paper's printed
G_0 = e^-tau + 1 - e^-1 contradicts its own ODE, depthwise.md 9a-2; I use the ODE), Phi = H = e^tau. Then

  (2.2) cos(g(tau),g(tau')) = exp(-|tau - tau'|/2),  <b(tau),b(tau')> = eta^2 y^2 e^{1+min(tau,tau')},
        kbar = [int int e^{min}] / [int e^tau] = 2(e-2)/(e-1) ~ 0.836   (DERIVED-APPROX: H4, linear phi, 1 sample, 1 SGD step).

At alpha = 1 (ODE scaling) the random backward increments are 1/L each and vanish in the sum, g(tau) is deterministic
and smooth: k -> 1 up to feature-learning curvature (DERIVED-APPROX, same H4; Yao-Wu-Gao: "alpha=1 mean-field", their per-layer
coupling O(L^-2) against O(L^-1) drift, infinite_depth_dynamics.md Cor. nfd-depth-rate, is the same smoothness).
So kbar is O(1) and L-independent for every alpha in [1/2, 1]; it is positive whenever the gradient kernel is
(positive correlation of g across macroscopic separation), no assumption on sign of the loss.

### 2.3 The three cross-Gram pieces (alpha general, c = L^-alpha, SGD/Adam with the max-update lr)
Max update (recipe step 3): per-block learned stream change |c b_l| = Theta(1/L) (SGD: eta ~ L^{2alpha-1}
`[L:1950]`; Adam: Delta W = Theta(N^-1 L^{alpha-1}), completep.md [app:101-106], Table 1 hidden LR eta m_L^{alpha-1}).
Per unit factor |a|^2 = 1, so beta = |c b|^2 / |c a|^2 = L^-2 / L^{-2alpha} = L^{2alpha-2}.
Gram pieces (kappa - 1 = [Sum_{l != l'} <U_l,U_l'>] / sum|U|^2):
 (i) init-init: 0 (Thm 1).
 (ii) learned-learned: L(L-1) kbar B / (L (A+B)) = (L-1) kbar beta/(1+beta).
 (iii) init-learned: <a_l, b_l'> is first order in eta; a_l shifts h_l' by c a_l = L^-alpha, perturbing b_l' (size L^{alpha-1}) by a
   relative L^-alpha, a *systematic* Ito-type mean (Gaussian integration by parts: E[du F] = E[D F] Phi dtau): per pair L^-1,
   L^2 pairs => contribution O(1) to kappa - 1 for every alpha, sign-indefinite.
Therefore

  (2.4) rho_T(L) = kbar beta_T(L)/(1+beta_T(L)) + c_T/(L-1) + o(1/L),   beta_T(L) = L^{2alpha-2} b_T,
        b_T = O(1) (the base-constant learned/init power at the horizon), c_T = O(1) the Ito-type term.
  (DERIVED-APPROX: width-first limit then L -> infinity at fixed T, as the Depth-muP DMFT; commutation of limits is
  argued at physics level only, `[L:1441]`.)
Check at alpha = 1/2: Q = int Phi + 2<int du, int dr> + |int dr|^2, all O(1) in Depthwise Prop. full_DMFT_limit `[L:1403-1436]`
(du = init Brownian, dr = learned drift): matches (2.4): kappa -> 1 + O(1), rho = O(1/L), g = 1. The init power
sum|a_l c|^2 -> int Phi, the learned diagonal L^-1 vanishes.

## 3. g as a theorem

Theorem 2 (DERIVED-APPROX, hypotheses H1-H4 + H5: max-update per-block change Theta(1/L), kbar_T > 0 uniformly in L,
T fixed, T independent of L). For alpha in [1/2, 1] and either SGD or a coordinatewise optimiser (4 below):

   g = 2(1 - alpha),   rho_0 = kbar b_T L0^{2 alpha - 2} / (1 + L0^{2alpha-2} b_T) (+ c_T/(L0-1)).

  - alpha = 1 (CompleteP): g = 0, rho_T -> kbar beta/(1+beta) = Theta(1) (equals beta/(1+beta) when kbar -> 1, 2.2).
  - alpha = 1/2 (Depth-muP): g = 1, rho_T = (kappa_inf(T) - 1)/(L - 1) + O(L^-2): kappa depth-free. Then Q^{1/2} = L^{1/2} const,
    so DEPTH_FREE_MAKEUP holds in the limit and is a *consequence*, not an extra premise (at this alpha, under H1-H5).
  - 1/2 < alpha < 1: the sum's exponent is alpha = max(1/2, 1 - g/2) with g = 2 - 2 alpha. ✓.
Check of the engine's stated form: Q = L(1 + (L-1) rho_0 (L/L0)^-g) has exponent 2 - g for g < 1 (Q^{1/2} = L^{1-g/2})
and L^1 for g >= 1 (Q^{1/2} = L^{1/2}): the engine's "max(1/2, 1 - g/2)" is correct for rho_0 > 0, g >= 0. At g = 1 the constant is 1 + rho_0 L0, not 1:
the independent end is reached only up to that depth-free factor (the law's interpolation handles it).
Also: Assumptions.depth_coherence = Beta(beta) ("Gram ratio ~ L^-beta, sum L^{1-beta/2}") is g = beta, i.e. alpha = 1 - beta/2:
Beta(1) = alpha 1/2, Beta(0) = alpha 1. The pair (alpha, g) are NOT independent assertions: given the multiplier exponent, g is fixed.

Crossover (exact scaling form from 2.4): rho_T(L) = kbar F(beta), F = beta/(1+beta), local drift
g_eff(L) = -dln rho/dln L = (2 - 2alpha)/(1 + beta_T(L)). So rho_0 (L/L0)^-g is the beta << 1 branch; at large T (b_T ~ T^2 coherent, 6)
or small L beta >~ 1 and rho saturates at kbar (g -> 0). One (rho_0, g) pair is a local fit of this curve, only valid
while beta_T(L)/beta_T(L0) stays on one branch.

### 3.1 Link to the engine's step share (graph-derived)
`decay_reading.step_shares`: "one copy's change at a use's output over its own init's contribution there", block share
L^{alpha-1} (tests/test_decay_reading.py:43-49). beta_T = (share)^2 x (time accumulation constant): so
**the depth exponent of the derived step share e_s <= 0 gives g = -2 e_s** (g = 0 where the share is ONE, as in zero-init output
matrices, where the "init" part is zero and rho = kbar). The graph/optimiser descriptor fixes g; kbar and b_T are the
undetermined constants. This is the precise sense in which g is graph-derivable.

## 4. SGD versus Adam (and sign / Lion / Muon)
The exponent g needs only (a) per-block learned size Theta(1/L) (set by max update for *any* optimiser: SGD eta L^{2alpha-1},
Adam eta L^{alpha-1}, both give |c b_l| = 1/L) and (b) kbar > 0. Adam changes (b) only in its constant:
Theorem 3 (PROVED under H6: (g^l, g^l') jointly standard Gaussian with correlation r >= 0 in each coordinate, update
coordinate b_i = Psi(g_i) for a measurable Psi with E Psi^2 = 1; e.g. first Adam/sign step Psi = sign, exact at the
first step for linear phi at init). By Mehler, E[Psi(X) Psi(Y)] = sum_k w_k r^k, w_k = c_k^2 k! >= 0, sum w_k = 1, c_k Hermite
coefficients. Hence w_0 + w_1 r <= cos <= w_0 + (1 - w_0) r (convex nondecreasing in r). For odd Psi (sign): w_0 = 0, cos = (2/pi) arcsin r <= r,
with equality only at r = 0, 1 (a sqrt cusp at r -> 1: 1 - cos ~ (2/pi) sqrt(2(1-r))). So the Adam (sign) learned cross cosine is a **contraction of
the SGD one** (kbar_Adam = int int (2/pi) arcsin(k) < kbar_SGD) but still Theta(1), g unchanged. With the (2.2) kernel,
r = e^{-|tau-tau'|/2}: kbar_Adam(first step) = int int (2/pi) arcsin e^{-|tau - tau'|/2} (a number the engine could quadrature, not derived here).
Nonzero-mean Psi (w_0 > 0: e.g. a bias-like gradient with persistent sign) gives cos >= w_0 even at r = 0 (coherence with no shared signal).
Later Adam steps: m/sqrt(v) is a coordinatewise nonlinear function of the gradient *history* (g^l(s))_s; same Hermite argument on
the vector of histories, so the cross-block cosine stays >= (the history-averaged) w_1 r and nonzero; not proved for non-Gaussian marginals (CONJECTURE for ReLU, masked g).
Fixed-eps Adam (eps >> |g|) is SGD-like (Psi linear): kbar_SGD.
Exact rho_1 for a pre-norm ReLU-MLP stack is already in the repo (Theorem A recursion, tests/relu_sign_recursion.py `rho_1`): that is
the T = 1, sign-step instance of rho_0.

## 5. rho_0: what stays a run property; the T dependence
Tuned-point identity: with total stream power S = |sum cU|^2 and init power S_0 = sum |c a|^2: kappa = S_T/(S_0 (1+beta)) ~ S_T / S_0 at alpha = 1/2,
so **rho_0 (L0 - 1) = (S_T - S_0)/S_0 - O(beta)** : rho_0 is the growth of the writes' stream power over its init value (a measurable
of the trained stream, equal to the engine's "makeup" ratio squared), with sign: S_T < S_0 (kappa < 1, rho < 0) when the learned change
is anti-aligned to the init write, e.g. weight decay shrinking the stream or a loss that wants a smaller norm.
=> The engine's domain rho_0 in [0,1] excludes real cases (kappa >= 0 only needs rho >= -1/(L-1)). Negative drift contributions: 6.
T dependence: beta_T = B(T)/(A e^{-2 eta lambda T}) (decoupled decay shrinks the init write): B_coh(T) = |sum_s w_s u_s-bar|^2 (mean update, grows
(eta T)^2 until the decay window 1/(eta lambda), then saturates), B_diff = sum_s w_s^2 |xi_s|^2 (zero-mean minibatch noise, linear in T). Both parts enter
rho only through beta; the first-order Ito term c_T(1/(L-1)) vanishes at T = 0 (martingale, Thm 1) and is O(eta) at first order.
Executed "rho_T rose with T in every cell" (findings 2026-11-23, log) is the beta(T) growth; the claimed floor rho_t >= rho_1 is not implied by (2.4):
(iii) can be negative and a cancelling Adam pair returns rho to init (existing test), consistent.
Not derivable by the engine without data: kbar_T (needs the full non-Gaussian DMFT; closed form only in the lazy linear case 2.2), b_T (task fit of
the stream), c_T, the sign of (iii). They are run properties of the data/loss/horizon, so rho_0 stays stated; for T = 1 it is derivable (Theorem A route).

## 6. Link to the per-weight decay coherence (todo item 4)
Question: if a block's weight update is diffusive over the decay window, are learned writes less coherent across blocks?
Result (DERIVED-APPROX; **the answer is: no at leading order, but the magnitude changes**).
b_l(T) = sum_s w_s u_l(s), w_s = (1 - eta lambda)^{T-s}. Split u_l = mean + xi. Temporal coherence (the K_a of `step_correlation`) decides B(T): coherent
B ~ (sum w)^2 vs diffusive B ~ sum w^2 (ratio ~ the window length 1/(eta lambda) when diffusive). The *cross-block* cosine at fixed step is
kbar for both parts: the minibatch noise xi_l(s) = (1/|B|) sum_x Delta(x) g^{l+1}(x) phi(h^l(x)) uses the **same samples** for every block, so its cross-block cosine
is the same backward-kernel cos (2.1), only temporally uncorrelated. Hence
  rho_T ~ (kbar_c B_coh + kbar_n B_diff) / (A + B) + ..., kbar_n = kbar for shared-sample noise, **= 0 for per-block independent noise** (dropout masks, independent
  per-layer data subsampling): then diffusive writes are cross-block incoherent and rho falls with the diffusive fraction.
So the link is through beta: decay coherence sets how big the learned part is relative to the (decayed) init part, hence rho_0; it does not change g.
It is also the same ratio as the engine's step share, so the two stated knobs (`DecayRun.coherent` per group, rho_0 per run) both enter through
beta/share; they are not the same quantity (per-weight: temporal autocorrelation K_a; per-run: cross-block cosine kbar). Adam's K_a
~ 19x at beta1 = 0.9 (audit/findings) rescales B_coh/B_diff, hence beta, hence rho_0 at fixed lr; not g.
Caveat: the two-moment dominance regime (noise vs mean) is "not derived along width and depth" in sde.py, so kbar_n B_diff is not engine-computable.

## 7. A deeper issue: one lumped rho for two different sums (CONJECTURE, to verify against solve.py)
`Assumptions.depth_coherence` is documented as how "the blocks' update-built per-step changes add over the L blocks", the engine's "per-step sum
standing for the horizon writes' Gram sum"; `RUN_DEPTH_COHERENCE`'s rho_T is the **total** Gram (init included). Section 2.3 shows these are different
quantities: at alpha = 1/2 the total rho_T ~ 1/L (g = 1, init-dominated diagonal) while the **learned-learned** Gram ratio is kbar = Theta(1), g_learn = 0 at every alpha.
Depth-muP/CompleteP's own lr rules (SGD eta L^{2alpha-1}, Adam eta L^{alpha-1} at alpha = 1/2: L^-1/2) are exactly "learned writes add coherently (L), init writes
independently (L^1/2)": one multiplier L^-1/2 (stream stability from the init sum) and one lr factor from the coherent learned sum.
The law's per-coefficient affinity in a single sum exponent (`depth_factors`, INTERIOR betas) with the lumped rho at g = 1 would give the independent-end
lr exponent (Adam L^0 at alpha = 1/2 if the multiplier is L^-1/2 and the per-block learned change is Q^-1/2 = L^-1/2),
a factor L^{1/2} above Depth-muP's (completep.md Table 1: eta m_L^{alpha-1}). That matches the repo's observed failure of the rho = 0 end
(findings 2026-11-21: makeup x1.3 at 4 L0 for a pre-norm ReLU-MLP stack under Adam): at the independent end beta = Theta(1), so by (2.4) rho -> kbar, and the over-sized
learned writes then add coherently (g_eff = 0, an over-update). I did not run it; the engine owner should check (a) which exponent solve.py assigns to lr at
Coherence.INDEPENDENT and alpha = 1/2, and (b) whether it equals -1/2. If not, the fix is two Gram ratios: Q_total (rho_T, drift g = -2 e_s) for the stream
makeup/multiplier/init, and the learned Gram (kbar_T, g = 0, stated constant) for lr/eps/wd. Section 8 drafts the premises.

## 8. Premise text (what stays stated)
Derived (no premise beyond the hypotheses of Theorems 1-3, stated as `Derivation.stated` where they enter): init writes uncorrelated (H1-H3, Thm 1);
g = -2 e_s from the derived step share (Thm 2, needs H4/H5 reported); alpha-g link; Adam contracts kbar (Thm 3).
Draft replacement for `RUN_DEPTH_COHERENCE` (CONJECTURE-level text, to be reviewed):
  "At the tuning horizon T (fixed along depth) the blocks' learned writes b_l (the change of each depth unit's write from its own weights' updates, in
   the stream metric before the final norm) have a mean pair cosine kbar_T > 0 independent of L (the blocks share the loss gradient's backward signal
   and the same samples per step), and the learned/init power ratio is beta_T(L) = beta_0 (L/L0)^(2 e_s) with e_s the derived depth exponent of the step share.
   Init writes are uncorrelated across blocks (independent zero-mean output weights). The asserted constants are (kbar_T, beta_0) and the Ito cross term
   c_T = O(1); they depend on T, data, lr and decay and are never reused along the duration axis. Then rho_T(L) = kbar_T beta/(1+beta) + c_T/(L-1)."
Plus an explicit statement of non-membership: not applicable when the blocks' updates carry independent per-block noise (dropout) or tied/hyper-mixed writes (5.x).

## 9. Counterexamples to a default (rho_0, g = 0), by architecture
 - **Depth-muP at alpha = 1/2** (any pre-norm transformer built that way): g = 1, not 0. A g = 0 assertion with rho_0 fitted at L0 = 8 over-predicts the
   sum by L^{1/2}. (Theorem 2.)
 - **Pre-norm transformer, attention + MLP per unit:** both blocks write into one unit; init writes independent (Thm 1; the pre-norm read of h_l is past-measurable).
   Attention with near-uniform softmax at init writes the token mean: still independent across blocks. Learned coherence via g: fine, kbar > 0. Late training:
   "massive activations / attention sinks" - many blocks write a common fixed direction (feature reuse): kbar -> 1, S_T/S_0 large, rho large and nearly L-free
   once T grows (beta >~ 1): g -> 0 even at alpha = 1/2. So g = 2(1-alpha) is a fixed-T statement; T-growth with L (beta ~ L^{2alpha-2} T^2 ~ 1 when T ~ L^{1-alpha}) breaks it.
 - **Post-norm:** h_{l+1} = norm(h_l + cF). Writes are not additive, so (0.1) does not define rho; with effective writes U_l^eff = (prod_{k>l} J_k) U_l, J_k the norm Jacobians,
   the same analysis holds iff the product of J is depth-uniform (c^2 L = O(1), alpha = 1/2: J_k = 1 - O(1/L)); at alpha = 1 the J -> identity. A gain with a non-small branch
   (not residual-scaled) gives geometric damping and no depth-free limit: out of scope.
 - **nGPT (normalised stream):** h on the unit sphere, writes are tangent steps; total displacement is bounded (|sum U| <= 2). A fully coherent geodesic of arc length ell has
   kappa = L (2 sin(ell/2) / ell)^2 < L: rho = sinc^2(ell/2) < 1, a curvature loss at g = 0; for a diffusive curve the sphere's contraction adds negative curvature
   terms (c_T-type, sign negative): rho_T can be negative, outside [0, 1].
 - **Hyper-connections / mHC** (several streams mixed by learned H_res, doubly stochastic in mHC): the effective write of block l is (prod_{k>l} H_k) U_l. Doubly stochastic products
   contract the non-mean stream components and conserve the mean, so the effective write coherence is depth- and training-dependent, and the effective writes' kbar rises as the
   products converge (ergodic mean): rho increasing with depth (g < 0) is plausible. CONJECTURE only; no derivation, the engine's law needs the *effective* writes.
 - **MoE blocks:** the same sample set drives every block (kbar from shared g), but each expert sees B a/N tokens and routes differ per block: b_l(x') carries the same-expert token overlap
   in Phi^l(x,x'); kbar and b_T scale with the expert exposure and routing agreement across blocks, g unchanged. Sparse per-expert updates make the diffusive (independent-noise) part
   bigger: kbar_n < kbar for noise that is expert-private (per-block routing noise). The step-share miss for W_down along granularity (known_misses) enters beta directly.
 - **Early training (T small):** rho_T = 0 at T = 0 (Thm 1); at small T beta ~ T^2 (SGD, coherent) or beta_1 = full sign step (Adam), so g = 0 (alpha = 1) already at the first
   step. At alpha = 1/2 the first-order Ito term c_T T/(L-1) can dominate k bar beta ~ L^-1: g = 1 either way, rho_0 changes sign possibly. A constant-g assertion transported along T is wrong
   (the engine already says so: never reused along the duration axis).
 - **Tied blocks (depth_tied):** a_l = a, b_l = b identical: rho = 1, g = 0 (existing `Assumptions.depth_tied`).
 - **Dropout / per-layer independent noise:** kbar_n = 0 (6): drift g_eff larger than 2(1-alpha) once noise dominates the learned magnitude.

## 10. Gaps (candid)
 1. Theorem 2 is a scaling argument at physics rigor: it inherits "limits commute" `[L:1441]`, Gaussian single-site closure, and Yao-Wu-Gao's only worked-out training step
    (one update) with "same mechanism" claims for horizon K (infinite_depth_dynamics.md 1). A rigorous version needs the NFD kernel (their Def. nfd) for G(tau,tau'); their
    Assumption assmp:eigenvalue (uniform nondegeneracy) is stated, not proved.
 2. kbar_T > 0 is derived only where the gradient kernel is positive and non-degenerate (linear, lazy). Anti-correlated backward signals across depth are not excluded by anything
    here (deep nonlinear stacks with gating/sign changes).
 3. The Ito cross term (iii) is order-estimated (O(1) in kappa - 1), not computed; its sign decides whether rho_0 can be negative.
 4. Adam beyond step 1 and non-Gaussian marginals: Theorem 3 does not cover them.
 5. The tuned-point fixed point (the factor c is set from Q, Q depends on beta, beta on c via lr) is solved here only by the max-update identification |c b_l| = Theta(1/L); the
    exact coefficient split is the LP's job. beta_T's constant is a stated base constant.
 6. Section 7 (two Gram ratios) rests on my reading of `assumptions.py:2435-2437` and `depth_law.py`; I did not read solve.py's coefficient assignment in full.
 7. rho_T inside [0,1] is an engine restriction that excludes physical cases (5).
