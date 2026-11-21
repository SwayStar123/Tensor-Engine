# LOOP: can the horizon write coherence rho_T be derived by closing the loop?

Status: analysis only. Nothing in the repo was edited or run (no pytest, lake, lean, derive). The numeric checks are
`th2/check.py` (numpy, all pass). Labels: **PROVED** (proof given, inside the stated model), **HEURISTIC**, **FALSE**
(counterexample + replacement). Sources read: CLAUDE.md, framework.md, `origin/cl-train-v42` `depth_law.py`,
`test_depth_law.py`, `assumptions.py:905-927`, `rules.py:255-330`, `tests/golden/derivation/deep.txt` (branch),
`tests/derivation_grid.py`, `test_desiderata.py:1409`, findings / findings_log 2026-11-19, complete_d_p.md, and the four
prior answers (P301 astra/sol, P162 astra/sol; unrefereed here, built on, not redone).

## 0. Verdict in ten lines

1. **The reading under test is wrong for the engine.** The engine's ends for Adam are: branch multiplier
   (e_ind, e_coh) = (-1/2, -1); hidden **lr (0, 0)**; eps (-1/2, -1). SGD: lr (+1/2, +1), wd (-1/2, -1). The split
   "eta ~ L^-1/2 (1+(L-1)rho)^1/2" is Depth-muP's / Complete(d)P's (lr L^(alpha-1)), which the engine produces only
   when alpha is *imposed* (`deep_alpha_half`), not at the law's independent end. Evidence in 1.1.
2. So under the engine's own law the relative step theta is depth-free (that is the non-laziness desideratum), and the
   closed loop is **degenerate**: rho_T(L) = kappa_T(L) f_0, i.e. rho(L)/rho_0 = kappa(L)/kappa(L0). The drift g of rho
   *is* the drift of the trained-write coherence kappa. No fixed-point problem, no phases from theta.
3. The orchestrator's C5 phases are correct algebra for the Complete(d)P split, but (a) not the engine's law, and
   (b) not robust even there: with the per-unit write norm treated exactly (item i) the supercritical phase disappears.
4. "g in {0, 1/2, 1}" is **FALSE** as a robust statement. g = 1 - nu where the trained writes' depth-correlation length
   is ~L^nu blocks: any g in [0, 1] (engine law); lattice-scale kernel g = 1 (not a power law), depth-scale kernel g = 0.
5. What is robust: the Gram identity; rho = kappa f under the orthogonality premises; the trilemma (makeup, init share
   of the stream and per-block travel cannot all be depth-free once the trained Gram gain grows); "non-lazy and
   kappa bounded below => alpha -> 1; lazy or kappa ~ 1/L => alpha = 1/2" (the repo's T8, re-derived).
6. "Which alpha" is **not decidable from a base run at one depth** (proved, two independent reasons), and two depths
   only test a declared class. It is a stated desideratum (non-laziness) plus a stated kernel class plus the makeup.
7. With the init parts' own O(1/L) pair correlations kept (digest: trained HORTH false at O(1/L)), the engine-law
   profile is **J(L) = 1 + a + b (L-1)**, a = (1-f)(J_x-1) the init parts' off-diagonal share, b = f kappa: rho(L) =
   a/(L-1) + b. alpha = 1/2 is a fixed point only if b = O(1/L) (lattice-scale trained kernel); with a depth-scale
   kernel rho -> f kappa > 0, g = 0. A falling measured rho (0.072 -> 0.043) is what a > 0 gives pre-asymptotically;
   two points cannot confirm it (3.1b).
8. The loop is a *producer of H = J_1/J_0* in P301's sense. It replaces the asserted power drift of
   `RUN_DEPTH_COHERENCE` by three separately falsifiable premises. It does **not** remove: the makeup ratio m, batch
   history randomness, or exact constants (it reads those off the base run as an assertion).

## 1. Setting, notation, what the engine's law actually is

Stream h_{l+1} = h_l + c F_l(norm(h_l); W_l), read through a final norm. Whole terminal write of depth unit l at
horizon T, per unit factor: u_l = xi_l + a_l, U_l = c u_l, with xi_l := F_l(norm(h_l(T)); W_l(0)-part) (the init map on
the trained input) and a_l := u_l - xi_l. Stream metric before the final norm, realized run unless said otherwise.

    D = sum_l ||U_l||^2   Q = ||sum_l U_l||^2   J = Q/D   rho = (J-1)/(L-1)  (L > 1)
    D_x, Q_x, D_a, Q_a: the same for the xi_l and the a_l alone.   K := Q_a/D_a (trained Gram gain), kappa := (K-1)/(L-1)
    f := D_a/D (trained share of write energy)   omega := (Q_x/D_x - 1)/(L-1)
    P301/P162: d^2 = D/(L c^2 ||E_T||^2), s = ||sum U_l||/||E_T||, R = L_1/L_0, H = J_1/J_0, m = (s_1/d_1)/(s_0/d_0),
    c*_1/c*_0 = m (R H)^-1/2,   F_k = R^e_ind H^Delta_k m^(-2 Delta_k),  Delta_k = e_coh - e_ind.

Simple Gram model ("model G"): ||xi_l||^2 = sigma^2, ||a_l||^2 = sigma^2 theta^2, omega = 0, all init-trained inner
products zero. Then (2.2) rho = kappa f, f = theta^2/(1+theta^2), d~^2 = sigma^2 (1+theta^2).
Stream bookkeeping in model G (in units of ||E_T||^2): init share i^2 = c^2 sigma^2 L, trained movement
m_tr^2 = c^2 sigma^2 L theta^2 K, makeup s^2 = i^2 + m_tr^2 = c^2 d~^2 L J.

### 1.1 The engine's depth exponents (correction of the reading)  — PROVED by source inspection, not by a run

`origin/cl-train-v42:tests/golden/derivation/deep.txt`, `deep / adam / default` (beta = 0, aligned) and
`deep / adam / depth_half` (beta = 1/2), mup table rows:

    default:    factors res_attn = res_mlp = L^-1      W_o: mult 1, init n^-1/2, lr n^-1, eps L^-1 n^-1
    depth_half: factors res_attn = res_mlp = L^-3/4    W_o: mult 1, init n^-1/2, lr n^-1, eps L^-3/4 n^-1
    sgd default / depth_half: lr L / L^3/4, wd L^-1 / L^-3/4

Every block parameter (W_q, W_k, W_v, W_o, W_up, W_down, norms) has **no depth factor on the Adam lr** at beta = 0 and
beta = 1/2; `depth_law` refuses unless exponents are affine in beta, and `test_desiderata.py:1409` gives the multiplier
L^-1/2 at the independent end. Hence, for the derived-multiplier pre-norm transformer:

| coefficient | e_ind | e_coh | factor |
|---|---|---|---|
| branch multiplier (op factor) | -1/2 | -1 | [L J]^-1/2 |
| Adam lr of block parameters | 0 | 0 | 1 |
| Adam eps of block parameters | -1/2 | -1 | [L J]^-1/2 |
| SGD lr | +1/2 | +1 | [L J]^+1/2 |
| SGD wd | -1/2 | -1 | [L J]^-1/2 |

(J = 1+(L-1)rho. With no multiplier op, `branch_scale=Mono()`, the init and the Adam lr of the write weight both carry
[L J]^-1/2: findings_log 2026-11-19 "the branch outputs' init and lr are L^-(1-beta/2)"; the *relative* step is again
depth-free.) The beta = 1 end itself is not in a golden; it is inferred from affinity plus the two goldens. One derive
call would confirm it; I did not run one (forbidden here).

- **Reading "c ~ [L(1+(L-1)rho)]^-1/2": CONFIRMED.**
- **Reading "eta ~ L^-1/2 (1+(L-1)rho)^1/2 (hidden Adam lr e_ind = -1/2, e_coh = 0)": FALSE.** Correct: e_ind = e_coh
  = 0. The -1/2 appears only in `deep_alpha_half` (alpha = 1/2 imposed while own updates are read aligned: P301 cites
  W_o.lr L^-1/2 there). findings_log 2026-11-19 says the same: "Depth-muP's alpha = 1/2 is not the beta = 1 end ... it
  splits the branch's init and inner lr differently".
- Meaning: the engine's family holds each block's own relative change depth-free (golden: `own W_o: 1`,
  `delta W_o: 1` at every beta). That is its non-laziness desideratum, and it is exactly the premise "each unit's write
  norm per unit factor depth-free" of `RUN_DEPTH_COHERENCE`.

Two laws are therefore analysed: **E** (engine: c ∝ (d~^2 L J)^-1/2, relative step flat) and **CdP** (Complete(d)P
split: c ∝ (L J)^-1/2, lr ∝ (J/L)^1/2, the orchestrator's C5).

## 2. Exact algebra (model-free)

**2.1 Gram identity — PROVED.** Q - D = sum_{l != l'} <U_l, U_l'>; so rho (L-1) D = sum of off-diagonals (L > 1).
Proof: expand ||sum U_l||^2. Bounds 0 <= Q <= L D give -1/(L-1) <= rho <= 1, both ends attained (P162 §5).

**2.2 Split identity — PROVED.** With pooled cosines
chi_d := sum_l <xi_l,a_l> / sqrt(D_x D_a), chi_o := sum_{l != l'} <xi_l,a_l'> / ((L-1) sqrt(D_x D_a)), t^2 := D_a/D_x:

    D/D_x = 1 + 2 chi_d t + t^2
    Q/D_x = 1 + (L-1) omega + 2 t (chi_d + (L-1) chi_o) + t^2 (1 + (L-1) kappa)
    rho   = (omega + 2 t chi_o + t^2 kappa) / (1 + 2 chi_d t + t^2).

Proof: bilinearity. Corollary: if omega = 0, chi_o = 0 **and chi_d = 0**, rho = kappa f with f = t^2/(1+t^2) = D_a/D.
Only the three *pooled sums* must vanish, not each pair. The diagonal cross chi_d is needed too (it enters D): C1's
wording "init parts mutually orthogonal and orthogonal to trained parts" covers it; "cross terms dropped" must include
the diagonal. Under these premises |rho| <= |kappa| and (for kappa >= 0) 0 <= rho <= kappa <= 1; also Q - D = Q_a - D_a
and J - 1 = f (K - 1).

**2.3 Cross-term bound — PROVED.** If omega = 0 then ||sum xi_l||^2 = D_x, so by Cauchy–Schwarz
|chi_d + (L-1) chi_o| <= sqrt(K), and

    (t sqrt(K) - 1)^2 <= Q/D_x <= (t sqrt(K) + 1)^2.

So the init-trained cross terms change Q by a relative amount at most 2/(t sqrt K) + 1/(t^2 K): negligible iff the
trained part dominates the stream (t^2 K >> 1), O(1) and of either sign when t^2 K = O(1). They cannot be "dropped" in a
regime that keeps the init share of the stream (alpha = 1/2 with lazy blocks); they are a vanishing correction in the
engine's L >> L* regime. This answers C2 at the level of what can be proved without dynamics: off-diagonal cross is
automatically O(sqrt(kappa/L)) per pair, which is the same order as the trained-trained term exactly when t^2 ~ 1/L.

**2.4 Trilemma — PROVED (model G).** s^2 = i^2 (1 + theta^2 K). If K -> infinity along depth, no law keeps all of
(s, i, theta) bounded above and below. Holding (s, theta): i^2 = s^2/(1+theta^2 K) -> 0 (init share of the stream
dies; blocks keep learning). Holding (s, i): theta^2 = (s^2/i^2 - 1)/K -> 0 (stream keeps its init noise; every block
linearises). Every law below is one of these two choices up to O(1) drifts.

## 3. The closed loop in model G

Per depth the unknowns are (c, theta); the kernel K_L (equivalently kappa_L) is a given of the trained directions. A law
is two conditions. All laws coincide at L0 by construction.

### 3.1 Law E (the engine's): makeup s and relative step theta depth-free — PROVED (model G)

theta = theta_0 => f = f_0, d~ = d~_0 (item (i) holds automatically), and c = s ||E|| / (d~ sqrt(L J)) exactly. Then

    rho(L) = kappa_L f_0,     J(L) - 1 = (J_0 - 1) (K_L - 1)/(K_{L0} - 1),     rho(L)/rho_0 = kappa_L/kappa_{L0}.

- Existence/uniqueness: trivial, no fixed point; f_0 drops out of the transfer. Base scalar needed: **rho_0 only**, plus
  the *profile* kappa_L/kappa_{L0} (a property of the trained kernel, not of the base run: 3.4).
- kappa flat (equicorrelated trained writes): rho(L) = rho_0 exactly, g = 0, H = (1+(L_1-1)rho_0)/(1+(L_0-1)rho_0):
  the engine's current formula at g = 0, now resting on named premises.
- kappa_L ~ L^-gamma: g = gamma. Any gamma in [0, 1] is attainable (3.4).
- If kappa depends on the regime (item iii), i.e. kappa = kappa(L, c) and c = c(L, rho): the loop is
  rho = f_0 kappa(L, rho). Existence: if kappa is continuous in rho, x -> f_0 kappa(L, x) maps [-f_0/(L-1), f_0] into
  itself, so a fixed point exists (IVT) — PROVED. Uniqueness and stability hold if x -> f_0 kappa(L, x) is a
  contraction (|d kappa/d rho| < 1/f_0), e.g. kappa nonincreasing in rho gives uniqueness — PROVED. Otherwise several
  self-consistent rho can coexist: with kappa(x) = 3 (x/f_0)^2 - 2 (x/f_0)^3 the fixed points are x/f_0 in
  {0, 1/2, 1}, the outer two stable (illustration only, no physical claim). Whether real kernels are regime-dependent
  is open (3.4).
- What it means for the function: stream init share i^2 = s^2 (1-f_0)/(1-f_0+f_0 K_L) -> 0 when K_L -> infinity; the
  trained network is the CompleteP-type (deterministic, ODE-like stream, every block non-lazy).

### 3.1b The engine's real loop rho = F_L(c; theta), with the O(1/L) init corrections

**Weighted-mean lift — PROVED.** If only the init-trained pooled cross terms vanish (chi_d = chi_o = 0; omega free):

    J - 1 = (1 - f)(J_x - 1) + f (K - 1),      rho = (1 - f) omega + f kappa,     J_x := Q_x/D_x.

(2.2 with omega kept; it is P301's channel lift with two channels.) The loop under law E is
rho = F_L(c; theta_0) := (1-f_0) omega_L(c) + f_0 kappa_L(c) + cross_L(c), c = c_0 [d~^2 L (1+(L-1)rho)]^-1/2:
c enters only through the two kernels and the cross terms; theta_0, f_0 are depth-free.

**Init part on the trained stream.** Digest (research note `hdepth_one_step.md`, unverified; Lean `PNHDepthAdd` has the
additive bound only): the init-map parts on the trained stream have pair correlations O(1/L), Gram gain
J_x <= 1 + c_0^2/(q_0+eps) uniformly in L (1.14–1.23 checked there), and trained HORTH fails at O(1/L) of the stream
energy. Consequences (PROVED from the lift, given those bounds as premises):
- omega_L = (J_x - 1)/(L-1) = Theta(1/L): the init parts are *not* exactly orthogonal; they add a = (1-f)(J_x-1)
  = O(1) to J and Theta(1/L) to rho. At the independent end (kappa = 0) J = 1 + a instead of 1: a depth-uniform
  O(1) factor on Q, hence a relative O(1/L) correction to rho-driven quantities and **no change of exponent**; the
  transfer H between two depths changes only by the drift of a (zero if J_x is depth-free, bounded otherwise).
- HORTH failing at O(1/L) of the stream energy is a cross term chi of the same order: by 2.3 it is within
  2 t sqrt(K) of Q/D_x in any case; at the independent end (K = O(1)) it is again an O(1) constant in J.
- With J_x and kappa depth-free (law E, cross dropped): **J(L) = 1 + a + b (L-1)**, b = f_0 kappa, i.e.
  rho(L) = a/(L-1) + b. Not a power law; local drift g_loc = a/(a + b(L-1)) falls from ~1 to 0 around
  L ~ 1 + a/b; asymptotically g = 0, exponent 1, crossover L* = (1+a-b)/b.

**Fixed points — PROVED conditional on the kernel class.** Let theta_0 > 0, nonzero init, J_x bounded.
- alpha = 1/2 (c ~ L^-1/2, J bounded) is self-consistent iff F_L(c_0 L^-1/2; theta_0) = O(1/L), i.e. iff
  kappa_L(c ~ L^-1/2) = O(1/L) (lattice-scale decorrelation of the trained parts) up to cross terms of that order.
  Proof: J - 1 = a + f_0 (K-1) + cross; a is bounded; |cross| <= 2 t sqrt(K) + ... (2.3) is bounded when K is.
- If the trained kernel at the diffusive scale is depth-scale (kappa_L(c ~ L^-1/2) -> kappa_1/2 > 0), then at
  c ~ L^-1/2: rho >= f_0 kappa_1/2 - O(L^-1/2) > 0, so J ~ L and c ~ L^-1/2 contradicts c = c_0 (L J)^-1/2:
  **alpha = 1/2 is not a fixed point.** If the kernel at the ODE scale also has kappa_1 > 0, rho -> f_0 kappa_1,
  g = 0, exponent 1 is a fixed point; it is the unique one if kappa_L(c) > 0 uniformly for every c between the two
  scales (then rho is bounded below along any self-consistent sequence, forcing c ~ 1/L). Without that uniformity,
  intermediate or multiple fixed points are not excluded (3.1, item iii).
- So the coordinator's revised conjecture is **correct as a conditional statement**; the unconditional content is
  "non-lazy + depth-scale trained kernel => alpha -> 1".

**What the measured drift allows.** rho_T 0.072 (L = 4) -> 0.043 (L = 32), fitted g = 0.22, L* ~ 6–18:
- The form a/(L-1) + b reproduces a falling rho with g = 0 asymptotically, and the two points are compatible with
  a of the order the init-part note computes (J_x - 1 ~ 0.2 times 1 - f) and b ~ 0.04. **This cannot be claimed**: two
  points fit every two-parameter family (the power law included), f_0 and J_x were not measured in that scan, and it
  is unknown here whether the scan held the relative step flat. It is a prediction to test (measure a_0 at the base;
  then rho(L) is fixed with no free parameter), not a finding.
- Digest numbers that bear on the kernel (experiments, validation only, not inputs): own-change coherence
  sqrt(K) = 1.27 / 2.35 / 4.98 at 4 / 16 / 64 blocks (alpha = 1, 5 Adam steps), i.e. K/L ~ 0.40 / 0.35 / 0.39;
  direct-piece K = 6.9 / 25.8 / 102 / 400 at L = 16 / 64 / 256 / 1024 at alpha = 1/2 (one step), K/L ~ 0.4. Both read
  as K ∝ L (depth-scale, kbar ~ 0.4) in *both* regimes, which is the kernel class under which alpha = 1/2 is not a
  fixed point. They are per-step / few-step own changes, not horizon trained parts, so they do not settle kappa_T.
- rho_T falling with T (AttnRes ~0.3 at 100 steps, ~0.1 at 400): at fixed lr f_T rises with T, so in this model a
  fall must come from kappa_T (accumulated writes of different training phases decorrelating over depth) or from the
  cross terms. The theory here makes no claim about the T-dependence of kappa_T; hence "never reused along duration".

**eps and the non-sign regime.** eps carries (-1/2, -1) = the block gradients' scale (they are ∝ c). Consequences:
- With the law's eps, eps/|grad| is depth-free, so the step's regime (sign-like vs eps-dominated) is the same at
  every depth and the relative step stays depth-free at the scale level in every regime. In the eps-dominated limit
  Adam is SGD with lr/eps, and e(lr) - e(eps) = (+1/2, +1) is exactly the SGD lr pair: the two laws agree (PROVED
  from the table in 1.1).
- eps depends on the loop variable (J). An eps set with a wrong rho is off by (J_true/J_assumed)^1/2; in the
  sign-like regime (eps << |grad|) this does not move theta at all, in the eps-dominated regime it moves theta by
  that factor: the loop then has a second channel, theta = theta_0 k(eps/(c |delta|)), k decreasing, bounded by the
  sign-like travel. With eps held depth-free instead of scaled, eps/|grad| grows like (L J)^1/2, the step drifts to
  SGD-like, theta ∝ c falls, f falls like 1/(L J): an artificial lazy drift (g >= 1) not present under the law.
- In the eps-dominated / SGD regime the travel is linear in the gradient history (loss-derivative magnitudes), which
  no premise holds depth-free: `depth-free trained share` is then supported only at the scale level. The rule states
  it in both regimes and does not special-case the optimizer.

### 3.2 Imposed-alpha column — law CdP (orchestrator's C5): c ∝ (L J)^-1/2, lr ∝ (J/L)^1/2 — PROVED algebra, not the engine's law

Assume additionally theta ∝ lr (C3; see 5.3 for its status). theta^2 = u J/L, u := theta_0^2 := theta(L0)^2 L0/J_0.
With x = rho: x = Phi(x) := kappa u S/(L + u S), S = 1+(L-1)x, equivalently

    p(x) := u (L-1) x^2 + (L + u - kappa u (L-1)) x - kappa u = 0.

- **Existence and uniqueness — PROVED.** For L >= 1, u >= 0, 0 <= kappa <= 1 there is exactly one root in [0, infinity)
  and it lies in [0, kappa] (in (0, kappa) if kappa u > 0). Proof: p is convex (leading coefficient >= 0), p(0) = -kappa u
  <= 0, p(kappa) = L kappa >= 0; if kappa u > 0 the roots have product -kappa/(L-1) < 0 (L > 1), or p is linear with
  positive slope 1 + u (L = 1); if kappa u = 0, p(x) = x (u(L-1)x + L + u) vanishes on [0, infinity) only at 0.
- **Closed form.** x = 2C/(B + sqrt(B^2 + 4AC)), A = u(L-1), B = L + u - kappa u (L-1), C = kappa u (stable for B < 0;
  L = 1 gives kappa u/(1+u)). In J: u J^2 + (L - u - (L-1) kappa u) J - L = 0, positive root.
- **Limits — PROVED** (checked numerically). kappa u < 1: L rho -> r = kappa u/(1 - kappa u), J -> 1/(1 - kappa u),
  g = 1, c ~ L^-1/2 (Depth-muP). kappa u > 1: rho -> kappa - 1/u, g = 0, c ~ 1/L. kappa u = 1: sqrt(L) rho -> u^-1/2,
  g = 1/2, c ~ L^-3/4. C5's statement is correct. In the subcritical phase theta^2 -> 0 like 1/L (lazy blocks).
- **Stability of rho_{n+1} = Phi(rho_n) — PROVED.** Phi is an increasing, concave Möbius map with Phi(0) >= 0;
  Phi'(x*) <= (x* - Phi(0))/x* < 1 (kappa u > 0), and x < Phi(x) < x* below, x* < Phi(x) < x above: monotone global
  convergence on [0, infinity). Rate Phi'(x*) -> kappa u (subcritical), 1/(kappa u) (supercritical), 1 (critical:
  critical slowing down).
- **Reading (u, kappa) off the base run.** Needs **two** scalars: rho_0 and f_0 (trained share D_a/D), with L0:
  kappa = rho_0/f_0, u = f_0 L0 / ((1 - f_0) J_0). rho_0 alone is insufficient (PROVED: (kappa, f) = (1, rho_0) and
  (rho_0, 1) share rho_0 and give different rho(L)). The lr and T are not needed as numbers; T must be the same on both
  runs. Criterion: supercritical iff rho_0 > (1 - f_0)/(1 + (L0 - 1) f_0).

### 3.3 The six variations

(i) **d~ not assumed depth-free.** Law E: d~ is flat because theta is; nothing changes. Law CdP with the exact
P301 factor (c gets m, lr gets m^-1 with m = d_0/d_1, i.e. s exactly flat and c theta L flat): f = phi_0 J/L with
phi_0 := f_0 L0/J_0, so the loop is **linear**:

    J = L/(L - kappa phi_0 (L-1)),   rho = kappa phi_0/(L - kappa phi_0 (L-1)),   L rho -> kappa phi_0/(1 - kappa phi_0).

kappa phi_0 = L0 rho_0/J_0 < 1 whenever rho_0 < 1, so this law is **always subcritical** (g = 1, alpha = 1/2, lazy
blocks) — PROVED. Hence C5's supercritical and critical phases are an artefact of letting the makeup drift by the O(1)
factor (1+theta^2)^1/2. The phase diagram of the CdP loop is not robust to an O(1) change of what is held fixed.

(ii) **Cross terms chi theta.** Exact formula 2.2; bound 2.3. Law E: rho = (2 theta_0 chi_o + theta_0^2 kappa_L) /
(1 + 2 chi_d theta_0 + theta_0^2); with chi's depth-free the transfer is no longer f-free and needs (rho_0, f_0,
chi_d, chi_o): two more scalars, or the bound |chi_o| <= (sqrt(K) + 1)/(L-1). Asymptotically (K -> infinity) the
exponent is unchanged; at finite L the correction is relative O(1/(theta_0 sqrt(K_L))). Laws that keep the init share
(CdP exact, C6) get an O(1), sign-indefinite correction to J at every depth: their constant r is not determined
without the cross terms (HEURISTIC that width-first Gaussian blocks have chi_o of order c for T >= 2: the readout
gradient contains -c xi_l; consistent with 2.3; not derived).

(iii) **kappa depends on regime / theta.** Law E: fixed point rho = f_0 kappa(L, rho), 3.1. Law CdP: kappa(theta)
makes p non-quadratic; existence by IVT still holds for continuous kappa, uniqueness needs monotonicity. With
kappa_1/2 (diffusive stream) != kappa_1 (ODE stream), both alpha = 1/2 and alpha = 1 can be self-consistent
(bistability): the loop then does not select alpha.

(iv) **C6 invariants (s and m_tr exactly depth-free).** Then i is flat, so c = c_0 (L/L0)^-1/2 exactly and
theta^2 = X/K_L with X := m_tr^2/i^2:

    rho(L) = kappa_L X/(K_L + X).

**C6's formula rho = phi/(L(1-phi)+phi) is FALSE for kappa < 1** (check.py: kappa = 0.4, X = 3, L = 10: 0.158 vs
0.231); it is the kappa = 1 case (phi = X/(1+X)). Replacement above. For kappa flat and positive: L rho -> X, g = 1
whatever kappa, J -> 1 + X, alpha = 1/2 exactly, theta ~ (X/(kappa L))^1/2 (lazy). X from the base run needs
(rho_0, f_0): X = f_0 K_0/(1 - f_0), K_0 = 1 + (L0-1) rho_0/f_0; "phi = L0 rho_0/J_0" is again the kappa = 1 case.
This is Depth-muP's regime; "CompleteP = phi -> 1" is the zero-init limit, where i = 0 and the invariants no longer
fix c and theta separately.

(v) **Zero-init branch output.** xi_l = 0: rho = kappa, J = K exactly, f = 1; no init or cross premise is needed
(PROVED, C7 correct). If moreover the mean trained Gram entry K_L/L is depth-free, H = R exactly and every sensitive
coefficient gets R^e_coh with **no user scalar**.

(vi) **SGD.** The step is c-dependent: theta ∝ lr × (gradient scale) ∝ lr c g(L, loss history). Law E's SGD lr is
[L J]^+1/2 ∝ 1/c, so lr c, and with it the relative step, is again depth-free at the scale level: the loop is as in
3.1. What changes is the *status* of "f depth-free": under a sign-like step |Delta W| <= C eta T entrywise whatever c,
so f is bounded by a depth-free function of (eta, T); under SGD f also carries the loss-gradient history, which no
premise bounds. Under a CdP-type split with SGD, theta^2 ∝ (lr c)^2 couples the loop through c as well; the algebra
is 3.2 with u replaced by the corresponding product, same conclusions.

### 3.4 The kernel: depth-scale vs lattice-scale (the AR(1) point folded in)

Let the trained parts have pair cosine k_L(l, l') and equal norms; K_L = (1/L) sum_{l,l'} k_L(l,l').

- Lattice-scale kernel k = t^|l-l'| (P162 AR(1)): kappa_L = 2 sum_{h<L} (L-h) t^h/(L(L-1)) ~ 2t/((1-t)L): **PROVED**
  Theta(1/L), not a power law (kappa_2 = t, kappa_3 = (2t+t^2)/3). K_L -> (1+t)/(1-t): bounded.
- Depth-scale kernel k = k(|l-l'|/L), k continuous, integral positive: kappa_L -> kbar := ∫∫ k > 0: Theta(1)
  (PROVED, Riemann sum). K_L ~ kbar L.
- Correlation length ~L^nu blocks, 0 <= nu <= 1: kappa_L ~ L^(nu-1): **g = 1 - nu, any value in [0, 1]** (PROVED for
  k = exp(-|l-l'|/(xi L^nu))). Mixtures w t^|d| + (1-w) k(d/L) give an apparent drift in (0, 1) over any finite range
  and g = 0 asymptotically.

| law \ kernel | depth-scale (kappa -> kbar) | lattice-scale (kappa ~ k1/L) | length L^nu |
|---|---|---|---|
| E | rho -> f_0 kbar, g = 0, alpha -> 1, L* = (1-rho)/rho | L rho -> f_0 k1, g = 1, alpha = 1/2 | g = 1-nu, alpha = (1+nu)/2 |
| CdP simple (3.2; imposed-alpha column) | phases by kbar u: g in {1, 1/2, 0} | kappa_L u < 1 eventually: L^2 rho -> k1 u, g = 2, J -> 1 | subcritical, g = 2-nu |
| CdP exact (i), C6 (iv) | g = 1, alpha = 1/2 | g = 2 | g = 2-nu |

(alpha = max(1/2, 1 - g/2) under flat makeup.)

**One depth cannot tell the kernels apart — PROVED.** At L0 the lattice kernel t^|d| *is* the depth-scale kernel
exp(-|d|/(xi L0)) with xi = -1/(L0 ln t): identical Grams at L0, kappa(4 L0) differs (check.py: t = 0.6, L0 = 10:
both 0.2505 at L = 10; at L = 100: 0.0295 vs 0.3085). This is P162's "no power profile from a base value".

**HEURISTIC (not derived):** for dense Gaussian blocks, width first, the trained write direction of block l is a
coordinatewise function of the stream gradient delta_l times a feature kernel of h_l. Under a depth-free makeup the
stream and its gradient decorrelate over a fixed *fraction* of the depth in both the diffusive (c ~ L^-1/2, c^2 L =
Theta(1)) and the ODE (c ~ 1/L) regime, which would make the kernel depth-scale, kbar > 0, hence under law E: g = 0 and
alpha -> 1. The digest's few-step measurements (K/L ~ 0.4 in both regimes, 3.1b) agree; the digest also records that
the shared part is the positive mean of features (GELU), not aligned output gradients (pair cosine 0.01–0.05), so
kbar is a property of the activation's mean, and a superseded reading with pair cosines ~1/L for total block changes.
A depth-scale kernel alone predicts kappa_L weakly *increasing* in L; the measured fall of rho_T is then the
a/(L-1) term of 3.1b, a lattice-scale component, or cross terms. Not fitted; C8 would settle it.

### 3.5 Robust vs artefact

Robust across (i)–(vi) (PROVED in the stated generality):
- 2.1, 2.2, 2.3, the trilemma 2.4.
- rho depends on the hyperparameters the law sets (through f); rho is not a function of (graph, data law, optimizer
  family, T) alone (also P162's lambda example: rho = lambda^2/(1+lambda^2) at one scaling descriptor).
- A law that keeps the per-block relative step (f) bounded below gives g = drift of kappa; with kappa bounded below,
  alpha -> 1. A law that keeps the stream's init share gives f ~ 1/K_L: g >= 1, alpha = 1/2, lazy blocks. This is the
  repo's T8 ("non-laziness + coherent own updates => alpha = 1; incoherent => alpha = 1/2") re-derived in Gram terms.
- rho_0 alone never suffices outside law E; under law E it suffices given the kappa profile.

Artefacts of the simple model / of the misread split:
- The closed loop being a nontrivial fixed point (it is trivial under the engine's law).
- The three phases and the threshold kappa theta_0^2 = 1 (gone under (i)); the critical g = 1/2.
- "g in {0, 1/2, 1}, generically {0, 1}" — FALSE; replacement: g = 1 - nu (law E), set by the trained kernel's
  correlation-length exponent; {0, 1} are the two natural kernel classes, not a theorem.
- C6's closed form (kappa = 1 only).
- Power-law drift itself: exact only for equicorrelated (g = 0) kernels.

### 3.6 Which invariants? Is "which alpha" decidable?

- Law E = (makeup, per-block travel) flat: every block keeps learning features; the init noise share of the stream
  vanishes past L*. CdP-exact / C6 = (makeup, init share[, total movement]) flat: the stream stays a noisy diffusion,
  each block's weights move by a vanishing fraction of their init (CompleteP's "lazy" for alpha < 1).
- A third, task-derived choice (P162 Model I, inside model G with kappa = r, f = tau^2/(a_0^2+tau^2), no cross): the
  Gram is law E's (rho constant), but the tuned factor is c* ∝ 1/(d^2 J), i.e. m = sqrt(R/H), because only the coherent
  trained part is useful (s* = tan(phi) sqrt(L rho/J)). m -> 1 only for L_0, L_1 >> L*. So even with rho derived, the
  factor is not: the makeup premise is independent (P162/P301, kept).
- **Decidability — PROVED negative.** (a) All laws agree at L0, so no statistic of one base run distinguishes them;
  which is right is a property of the tuned optimum at another depth (m), i.e. of the task. (b) The kernel class is
  invisible at one depth (3.4). Base runs at two depths can *refute* a declared class or law, but using them to set g
  or m is a fitted drift (inadmissible, P301 (d)); with two points every g fits.
- So: alpha is (stated desideratum: non-laziness, which the engine already imposes) + (stated kernel class) + (stated
  makeup). Under the engine's desideratum the only open scaling input is the kernel class; there is a principled
  reason to prefer law E inside this repo — it is the derivation's own maximal-update + non-laziness solution at every
  beta, so it needs no new desideratum — but no theorem that the tuned optimum follows it.

## 4. Attacking the conjectures

| | verdict | counterexample / replacement |
|---|---|---|
| C1 | PROVED (2.2) with the diagonal cross included | Without chi_d = 0: U_l = xi_l + a_l, a_l = -xi_l/2 + b: f, kappa unchanged in form but D shrinks. Replacement: three pooled sums vanish. Channel orthogonality does not lift without *all* cross terms (P301). |
| C2 | open; bound PROVED (2.3) | chi_o is O(sqrt(kappa/L)) at most when omega = 0; same order as the trained term iff theta^2 ~ 1/L. |
| C3 | **FALSE** as stated | One block, h = e + c a u, target (e+u)/sqrt 2, sign descent lr 1, a_0 = 0, T = 2: d(align)/da ∝ c(1 - c a); c = 1/2 gives a_T = 2, c = 2 gives a_T = 0. The travel depends on c. Replacement: under a sign-like step |Delta W| <= C eta T entrywise for every c (a bound), with theta = k eta T only while gradient signs persist; exact invariance is the abc gauge (c a, sigma/a, eta/a), not c alone. So "f depth-free at a depth-free relative step" is a premise, not a consequence. |
| C4 | algebra PROVED for kappa flat under the CdP split; conclusion "rho depends on the base constants / lr rule" PROVED | But "every alpha is self-consistent" is a property of that split. Under the engine's split alpha's family needs kappa_L ~ L^-(2-2 alpha). And with exact constants and a deterministic (population) protocol rho_T *is* determined (P162): the non-determination is of rho by scaling descriptors, and of the realized run by the law. |
| C5 | algebra PROVED; premise FALSE for the engine (1.1); phases not robust (3.3 i) | Replacement: 3.1. |
| C6 | **FALSE** for kappa < 1 | rho = kappa X/(1+(L-1)kappa+X). g = 1 survives for flat kappa > 0. |
| C7 | PROVED | — |
| C8 | HEURISTIC; "kappa in (0,1) computable" not established | kappa = 0: P162 token B (writes v_i mutually orthogonal, rho = 0, c* ∝ L^-1/2). kappa = 1: token A (all writes u, c* ∝ 1/L). Both from **one** graph, law and constants; the batch draw selects. |
| C9 | not addressed here | 2.3 shows why the order matters only through omega and the cross terms. |

**Same-marginal pair, rho = 1 against 1/2 (reconstruction of the P162 pair cited in P301 §6) — PROVED.** Graph of
P162 §2: orthonormal e, u, v_1..v_L, v = L^-1/2 sum v_i, h = e + c sum_i (a_i u + b_i v_i), z = h/||h||, zero init.
Token X uniform on {A, B}, target Y uniform on {1, 2}. Train one full-batch (population) sign step, lr 1, on
-<e + w(X,Y), z> with w(A,1) = w(B,2) = u + v, w(A,2) = w(B,1) = u - v. Arm *dependent* (Y = 1 iff X = A): the mean
target is e + u + v, gradients wrt (a_i, b_i) are -(c, c/sqrt L): U_i = u + v_i, rho = 1/2 at every L. Arm
*independent* (Y independent of X, the only arm `DataLaw` admits): mean target e + u, b_i gets gradient 0 and
sign(0) = 0: U_i = u, rho = 1. Token and target marginals are identical. Tuning both on the radial held-out loss
(<e,z> - 1/sqrt 2)^2 gives s* = 1 (flat makeup), d flat, so c*(16)/c*(4) = (R H)^-1/2 = 1/4 and sqrt(5/68): the
transfers P301 quotes. In model G terms: f = 1, kappa = 1 vs 1/2. No structural input short of the conditional law
separates them.

**More solvable instances.**
- Deep linear, scalar tied blocks (P301): writes a(1+a)^(i-1) h_0; L = 2, a = 1: J = 9/5; a = -2: Q = 0. Tied
  weights do not give kappa = 1; rho < 0 occurs.
- Simplex: U_i = sqrt(p) u + sqrt(1-p) z_i, z_i regular-simplex vertices: rho sweeps [-1/(L-1), 1] (P162).
- Model I: inside model G; law E's Gram, different tuned factor (3.6).
- Batch randomness: P162 one-token step gives rho in {0, 1} with probability 1/2 each while the pooled ratio is 1/2.
  Three statistics (realized, pooled, population-optimum) — the loop is about the realized Gram of the target run.

**Class restrictions that exclude the counterexamples** (each is a premise, none derived here):
R1 self-averaging: batch large enough (population / large-batch limit) that the realized Grams of base and target
equal their pooled values — excludes the one-token selector.
R2 dense blocks with independent mean-zero last maps, width first: omega = 0 (the existing HORTH/HDEPTH reading) and
write directions not selectable by a token or a coordinate layout — excludes disjoint-support and tied constructions.
R3 a declared kernel class for the trained writes — excludes AR(1)-vs-equicorrelated ambiguity.
R4 a makeup law (flat s/d, or a task theorem) — excludes same-Gram/different-makeup (P142, Model I).
R5 a declared conditional target law or independence — excludes the same-marginal pair.

## 5. Reconciliation with P301 / P162

- The loop is a **producer of H = J_1/J_0** under declared invariants, of P301's admissible third kind (a prospective
  Stated law), anchored by a base-run scalar the user asserts. In law E: H = (1 + (L_1-1) rho_0 q)/(1 + (L_0-1) rho_0),
  q := kappa_{L1}/kappa_{L0} declared (q = 1 equicorrelated; q = R^-g power; any closed form of a declared kernel).
- It **replaces** exactly one clause of `RUN_DEPTH_COHERENCE`: "rho_T(L) = rho_0 (L/L0)^-g with (rho_0, g) asserted".
  rho_0 stays an assertion about the base run. g stops being a free number about rho and becomes the drift of the
  trained-write coherence under three named premises (init orthogonality, depth-free trained share, kernel class).
  P301's Stated text (J law with [coupling or profile]) is the frame; this fills the bracket.
- It does **not** remove: (1) m — the factor is still m (R H)^-1/2 and F_k = R^e_ind H^Delta m^(-2 Delta); in law E
  d is flat so m = s_1/s_0, the makeup alone; Model I shows m != 1 at the law-E Gram. (2) batch-history randomness:
  kappa and f are realized quantities (R1 is stated). (3) exact constants: f_0, kappa_0, rho_0 depend on the base
  constants; the loop reads rho_0 from the base run instead of deriving it, and no rule here computes kappa.
  (4) the conditional-law obstruction (R5).
- Non-circularity (P301 (d)): rho_0 (and f_0) are base-run properties, measured before the target exists: assertions,
  not fits. q or g fitted to two depths, or a target Gram, are inadmissible; a declared kernel class is admissible.
- P162's Model I formula rho_T = tau^2 r/(a_0^2 + tau^2) is rho = kappa f with kappa = r, f = tau^2/(a_0^2+tau^2).
- P301's interval statements stay: with only nonnegativity at each depth H in [1/J_0, L_1/J_0] (rho_0 known) — wider
  than the current constant-rho bracket [1, R]; the current `bounds` are the common-constant-rho scenario pair and
  should be labelled so.

## 6. The engine rule

**Reads from the graph / derivation (no names, no architecture cases):**
1. Depth units and stream (existing `_depth_units`); normed reads (existing).
2. `zero_write`: every depth unit's write vanishes identically at init (a zero-init linear map last on every write
   path, no additive term). Then xi = 0, f = 1, premises (a), (b) below are vacuous.
3. `step_flat`: for every parameter inside the units, the derivation's own relative change (`own`/`delta` of the
   unit's tensors) has depth exponent 0 at both ends and the interior betas. True for the derived law (1.1); false for
   an imposed alpha with aligned updates (`deep_alpha_half`). This is what makes the loop trivial.
4. The step's scale-invariance (optimizer calculus) — only to word premise (b).

**Reads from the user (assertions about the tuned base run at depth L0, horizon T; exact rationals):**
- rho_0 := (Q/D - 1)/(L0 - 1) of the whole terminal writes, as now. An assertion measured on the base run, not a fit.
- kernel declaration: `drift` g >= 0 of the *trained-write* coherence (g = 0: equicorrelated / depth-scale kernel at
  leading order; g = 1: lattice-scale at leading order). A prospective Stated law; never a fit to the target.
- optional a_0 := (Q_x - D_x)/D, the init parts' off-diagonal share of the write energy, and f_0 := D_a/D, the
  trained share (both need one extra forward of the trained inputs through the init weights). a_0 enters the profile
  (3.1b); f_0 only a consistency refusal and tighter bounds.

**Output.** With a_0: J(L) = 1 + a_0 + (J_0 - 1 - a_0) ((L-1)/(L0-1)) (L/L0)^-g (init share depth-free, trained
coherence drifting as declared); a_0 = 0 gives today's rho_T(L) = rho_0 (L/L0)^-g. F_k = R^e_ind H^Delta_k (m = 1
stated); asymptotic sum exponent max(1/2, 1 - g/2). Without a_0 but with g = 0 declared: a_0 in [0, J_0 - 1] gives
J(L_1) in [J_0, 1 + (L_1-1) rho_0], i.e. H in [1, (1+(L_1-1)rho_0)/J_0] — an interval, its upper end today's value
(reported as an interval, not as the upper end). What changes against today is the profile's form, what it rests on
and when it refuses. With `zero_write` and a declared depth-free K_L/L: H = R, no scalar.
- No rho_0: scenario pair (R^e_ind, R^e_coh), labelled "common constant rho in [0, 1]".
- rho_0 but no kernel declaration: `ratio = None`; bounds from kappa_L in [0, 1]: J_1 in [1, 1 + (L_1-1) f_0] (f_0
  given) or [1, L_1] (not given), i.e. H in [1/J_0, (1+(L_1-1) f_0)/J_0].

**Refuse (ratio None, bounds only, reason stated) when:**
- `step_flat` fails for a sensitive coefficient (the loop is then 3.2/3.3-type: needs f_0, a travel law and the cross
  terms; not shipped).
- f_0 is given and rho_0 > f_0 (kappa > 1: the orthogonality premises are false on the base run), or `zero_write` and
  f_0 != 1, or rho_0 < 0 (domain of the coefficient class, P301).
- the target horizon, read metric, pooling or batch protocol differs from the base's: rho_T, f_T, kappa_T are at T;
  never reused along the duration axis (model G gives no T-law: f rises with T at fixed lr while PR #351 saw rho fall).
- the makeup premise is not accepted: every factor undetermined (as now).
- several streams with different sensitivities (P301): per-stream declarations needed.
No optimizer special case: SGD and Adam differ only in how strongly premise (b) is supported, which the text says.

**Minimal X.** The factor is *not determined without* (X1) the profile kappa_T(L_1)/kappa_T(L_0) of the trained-write
coherence, and (X2) the makeup ratio m. Given both and `step_flat` + premises (a), (b): one base scalar rho_0. Neither
X1 nor X2 is obtainable from one base depth (3.6); both are stated.

**Stated texts (repo style).**

```python
RUN_DEPTH_COHERENCE = Stated(
    "run depth coherence",
    "On the base and the target run, at the tuning horizon T and the tuned factor, in the stream metric before the "
    "final norm, each depth unit's whole write is U_l = c (xi_l + a_l): xi_l the init weights' map of the trained "
    "input, a_l the rest. D = sum_l ||U_l||^2, Q = ||sum_l U_l||^2, J = Q / D, rho_T = (J - 1) / (L - 1): a Gram "
    "ratio of the realized run, not a mean pair cosine, not a per-step coherence, not a pooled or population value. "
    "rho_T = kappa_T f_T under `init writes orthogonal`, f_T = sum ||a_l||^2 / sum ||xi_l + a_l||^2 the trained "
    "share and kappa_T the a_l's own Gram ratio; f_T is depth-free under `depth-free trained share`; so "
    "rho_T(L) / rho_0 = kappa_T(L) / kappa_T(L0), read as (L / L0)^-g under `trained write coherence` (after "
    "removing the init parts' share a_0 / (L - 1) where asserted). rho_0 is "
    "asserted from the base run (L0 its depth), never derived: it depends on the base constants, the lr, T and the "
    "batch history. The sum's asymptotic exponent is max(1/2, 1 - g/2). Never reused along the duration axis. It "
    "replaces `trained depth coherence` (the L >> L* limit at g = 0) in the law's report.")

INIT_WRITES_ORTHOGONAL = Stated(
    "init writes orthogonal",
    "At the horizon, summed over the depth units, the init-trained inner products (of different units, and of the "
    "same unit) vanish against sum_l ||xi_l + a_l||^2, and the init parts' off-diagonal Gram sum is the asserted "
    "share a_0 of it at both depths (0 when not asserted). Then rho_T = a_0 / (L - 1) + kappa_T f_T. Exact "
    "orthogonality holds at init only (a sign-flip symmetric last map); on the trained stream the init parts' pair "
    "correlations are O(1/L) (a_0 = O(1), bounded uniformly in L) and the cross terms O(1/L) of the stream energy, "
    "neither derived as a value (a trained readout's gradient carries -c xi_l). With a_0 = 0 alone, "
    "(t K^1/2 - 1)^2 <= Q / sum ||xi_l||^2 <= (t K^1/2 + 1)^2, t^2 the trained-to-init energy ratio and K the "
    "trained parts' Q / D: the cross terms vanish relatively only where t^2 K >> 1. They move J by a depth-uniform "
    "constant at the independent end, never the exponent. Vacuous for a write that is zero at init.")

DEPTH_FREE_TRAINED_SHARE = Stated(
    "depth-free trained share",
    "f_T is the same at the base and the target depth. The law holds each block parameter's relative step "
    "depth-free (its own-change exponent is 0 at every coherence, checked); that the travel per unit relative step "
    "is depth-free too is assumed: a sign-like step bounds it by the lr and T whatever the factor, a linear step "
    "does not, and neither fixes it (gradient signs need not persist alike at every depth). Refused where the "
    "relative step carries a depth factor (an imposed branch exponent).")

TRAINED_WRITE_COHERENCE = Stated(
    "trained write coherence",
    "kappa_T(L) = kappa_T(L0) (L / L0)^-g, g declared: 0 where the trained parts stay correlated over a fixed "
    "fraction of the depth (exact for equicorrelated parts, leading order otherwise), 1 where over a fixed number of "
    "blocks (leading order: an AR(1) kernel gives 2t / ((1 - t) L), no power law), 1 - nu for a length L^nu. A "
    "property of the trained directions' depth kernel, of the realized batch history and of the conditional target "
    "law: one data law can give 0 or 1, and one base depth cannot tell the cases apart. Declared for the target, "
    "never fitted to it; g = 0 is an assertion, not a default.")

DEPTH_FREE_MAKEUP = Stated(
    "depth-free stream makeup",
    "At the tuned branch factor and the tuning horizon, s / d is the same at the compared depths: s the norm of the "
    "branch part of the stream (init and accumulated writes) over the trained embedding part the final norm reads, "
    "d the per-unit-factor write RMS in embedding units (depth-free under `depth-free trained share`, so this is a "
    "depth-free makeup s). Exactly c1* / c0* = m (R J1 / J0)^-1/2 with m the ratio of s / d, R = L1 / L0, and a "
    "coefficient's factor R^e_ind (J1 / J0)^Delta m^(-2 Delta); the law takes m = 1. Not implied by any Gram of the "
    "writes: where only the coherent trained part serves the task the optimum is s ~ (L rho_T / J)^1/2 and the "
    "factor J0 / J1 (L^0 at rho_T = 0), and at one Gram the task sets it. A property of the tuned optimum: "
    "supplied, never derived.")
```

`TRAINED_DEPTH_COHERENCE` / `ASSERTED_DEPTH_COHERENCE`: keep (P162's recommendation); the former is premises
(a)+(b)+(g = 0, kappa > 0) in the limit L >> L*.

Which is which: rho_0 (and f_0) — measured on the user's base run and *asserted*; g, the orthogonality, the trained
share and the makeup — *stated premises* about the target; nothing is fitted; nothing here is *derived* by the engine
except the exponents (e_ind, e_coh), `zero_write` and `step_flat`.

## 7. Lean statements (statement level; nothing built)

```lean
variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {L : ℕ}
open Finset Filter Topology

def D (U : Fin L → E) : ℝ := ∑ l, ‖U l‖ ^ 2
def Q (U : Fin L → E) : ℝ := ‖∑ l, U l‖ ^ 2
noncomputable def rho (U : Fin L → E) : ℝ := (Q U / D U - 1) / ((L : ℝ) - 1)

/-- T1 Gram identity (division-free; L = 0, 1 give 0 = 0). -/
theorem Q_sub_D (U : Fin L → E) :
    Q U - D U = ∑ i, ∑ j ∈ univ.erase i, ⟪U i, U j⟫_ℝ

/-- T2 bounds; needs 1 < L and 0 < D (at D = 0 Lean's rho is -1/(L-1), at L = 1 it is 0: junk values). -/
theorem rho_bounds (U : Fin L → E) (hL : 1 < L) (hD : 0 < D U) :
    -(1 / ((L : ℝ) - 1)) ≤ rho U ∧ rho U ≤ 1

/-- T3 split under the three pooled orthogonalities (diagonal cross included). -/
theorem split (ξ a : Fin L → E)
    (hω : ∑ i, ∑ j ∈ univ.erase i, ⟪ξ i, ξ j⟫_ℝ = 0)
    (hχo : ∑ i, ∑ j ∈ univ.erase i, ⟪ξ i, a j⟫_ℝ = 0)
    (hχd : ∑ i, ⟪ξ i, a i⟫_ℝ = 0) :
    D (ξ + a) = D ξ + D a ∧ Q (ξ + a) - D (ξ + a) = Q a - D a

/-- T3'' weighted-mean lift: only the init-trained cross terms vanish (division-free; gives
J - 1 = (1-f)(J_x - 1) + f (K - 1) after dividing by D (ξ + a) > 0). -/
theorem lift (ξ a : Fin L → E) (hχo) (hχd) :
    D (ξ + a) = D ξ + D a ∧ Q (ξ + a) - D (ξ + a) = (Q ξ - D ξ) + (Q a - D a)

/-- T3' rho = kappa f. Only 0 < D (ξ + a) is needed: at D a = 0 both sides are 0, at L = 1 both are x / 0 = 0. -/
theorem rho_eq_kappa_mul_share (ξ a : Fin L → E) (hω) (hχo) (hχd) (hD : 0 < D (ξ + a)) :
    rho (ξ + a) = rho a * (D a / D (ξ + a))

/-- T4 cross-term bound with orthogonal init parts only. -/
theorem Q_cross_bounds (ξ a : Fin L → E) (hω : ∑ i, ∑ j ∈ univ.erase i, ⟪ξ i, ξ j⟫_ℝ = 0) :
    (Real.sqrt (Q a) - Real.sqrt (D ξ)) ^ 2 ≤ Q (ξ + a) ∧ Q (ξ + a) ≤ (Real.sqrt (Q a) + Real.sqrt (D ξ)) ^ 2

/-- T5 the CdP loop: fixed points of Φ are the roots of p; exactly one in [0, κ]. Covers L = 1, u = 0, κ = 0. -/
def p (L u κ x : ℝ) : ℝ := u * (L - 1) * x ^ 2 + (L + u - κ * u * (L - 1)) * x - κ * u
theorem loop_fixed_iff (hL : 1 ≤ L) (hu : 0 ≤ u) (hx : 0 ≤ x) :
    x = κ * u * (1 + (L - 1) * x) / (L + u * (1 + (L - 1) * x)) ↔ p L u κ x = 0
theorem loop_unique (hL : 1 ≤ L) (hu : 0 ≤ u) (hκ : 0 ≤ κ) :
    ∃! x, 0 ≤ x ∧ p L u κ x = 0            -- and that x satisfies x ≤ κ:
theorem loop_root_le (hL : 1 ≤ L) (hu : 0 ≤ u) (hκ : 0 ≤ κ) (hx : 0 ≤ x) (h : p L u κ x = 0) : x ≤ κ

/-- T6 limits; `root L u κ := 2 κ u / (B + √(B² + 4 A κ u))`, A = u (L-1), B = L + u - κ u (L-1) (denominator > 0
for L ≥ 1, u > 0, κ > 0; at κ u = 0 define the value 0). -/
theorem root_tendsto (hu : 0 < u) (hκ : 0 ≤ κ) :
    Tendsto (fun L : ℝ => root L u κ) atTop (𝓝 (max 0 (κ - 1 / u)))
theorem root_subcritical (hu : 0 < u) (hκ : 0 ≤ κ) (h : κ * u < 1) :
    Tendsto (fun L : ℝ => L * root L u κ) atTop (𝓝 (κ * u / (1 - κ * u)))
theorem root_critical (hu : 0 < u) (h : κ * u = 1) :
    Tendsto (fun L : ℝ => Real.sqrt L * root L u κ) atTop (𝓝 (1 / Real.sqrt u))

/-- T7 the (s, m)-invariant law; K = 1 + (L-1) κ > 0 from 1 ≤ L, 0 ≤ κ; X = 0 gives 0 = 0. -/
theorem sm_law (hL : 1 ≤ L) (hκ : 0 ≤ κ) (hX : 0 ≤ X) :
    let K := 1 + (L - 1) * κ
    κ * (X / K) / (1 + X / K) = κ * X / (K + X)
theorem sm_law_kappa_one (hL : 1 ≤ L) (hφ0 : 0 ≤ φ) (hφ1 : φ < 1) :
    (φ / (1 - φ)) / (L + φ / (1 - φ)) = φ / (L * (1 - φ) + φ)

/-- T8 the engine-law transfer: equal trained share, no cross terms (division-free). -/
theorem engine_transfer {J₀ J₁ K₀ K₁ f : ℝ} (h₀ : J₀ - 1 = f * (K₀ - 1)) (h₁ : J₁ - 1 = f * (K₁ - 1)) :
    (J₁ - 1) * (K₀ - 1) = (J₀ - 1) * (K₁ - 1)

/-- T9 AR(1) Gram sum (lattice kernel), t any real; L = 0, 1 fine. -/
theorem ar1_offdiag (t : ℝ) (L : ℕ) :
    ∑ i : Fin L, ∑ j ∈ univ.erase i, t ^ (Int.natAbs ((i : ℤ) - j)) = 2 * ∑ h ∈ Ico 1 L, ((L : ℝ) - h) * t ^ h
```

Hand checks. T1: L = 0 both sides 0. T2: D = 0 excluded; L = 1 excluded (rho is junk 0). T3: needs all three
hypotheses; dropping hχd breaks D. T3': a = 0 gives rho a = -1/(L-1) (junk) times 0 = 0 = rho ξ, true since hω makes
Q ξ = D ξ; θ = 0 fine. T4: uses ‖Σξ‖² = D ξ; trivially true at ξ = 0 or a = 0. T5: κ = 0 → unique root 0 (the other
is negative since L + u > 0); u = 0 → p = L x, root 0; L = 1 → linear, root κu/(1+u) ≤ κ; `loop_fixed_iff` needs the
denominator L + u(1 + (L-1)x) > 0, true for L ≥ 1, u ≥ 0, x ≥ 0. A root in [0, ∞) is unique but κ may exceed 1 in
the statement (no harm). T6: at κ = 0 root ≡ 0 and all three limits hold (critical needs κ u = 1 so κ > 0). T7:
K + X > 0. T8 is `ring`-level; its content is T3. T9: t = 0 with 0^0 = 1 never occurs (|i - j| ≥ 1 off the diagonal).
Tie to the shipped engine: T1–T4 are about the observable `RUN_DEPTH_COHERENCE` names and justify the proposed texts;
T8 is the reason the ratio needs rho_0 only; T5–T7 are about laws the engine does **not** ship and would be recorded
only to refute the phase claim — by CLAUDE.md ("Lean work must be tied to the shipped engine") T5–T7 are optional.

## 8. What I did not establish

- The O(1/L) init-part correlations and the failure of trained HORTH are taken from the digest's research note
  (unverified by its own header); only their consequences are proved here.
- That the profile a/(L-1) + b describes any run: it is a parameter-free prediction once (rho_0, a_0) are measured
  at the base and g = 0 is declared; untested.
- Any derivation of kappa_T (C8) or of the cross terms (C2) from a width-first limit; the depth-scale-kernel claim
  is heuristic and the one executed profile does not obviously support it.
- The beta = 1 end exponents by an actual `derive` call (inferred from goldens + affinity + `test_desiderata`).
- That the tuned optimum follows law E (the makeup premise); Model I is a proved instance where it does not at finite L.
- The prior answers' own claims (used as given, unrefereed here).
