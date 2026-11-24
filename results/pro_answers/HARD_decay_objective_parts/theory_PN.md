# Objectives P (per-step size match) and N (fixed point): theory

Worker report, theory only. Nothing was run. Items I could not check are marked UNVERIFIED.

## 0. Verdict

1. **P is not one objective: its answer depends on where the two displacements are compared.** Compared per entry
   (P_par) it moves width cells; compared at one copy's output (P_fn-copy) it moves depth cells of lazy groups;
   compared on the stream or the network output (P_net) it is **T** for every class in the table. The width move and
   the depth move are the same artefact: a held init is an incoherent sum (CLT: sqrt(n) over fan-in, sqrt(L) over
   blocks) and an update a coherent one (LLN: n, L), and P read before the sum compares the two per term.
2. **N with a saturated mean update is P_copy, exactly** (the fixed point is where decay and mean update displace
   equally). N with the SDE family's own mean response is T along batch/duration. For non-lazy groups N = P = T.
3. **Fixed horizon (the engine's regime, t = Theta(1) steps or d*K = Theta(1)):** under P_copy / N the decay of a lazy
   group vanishes from the limit; under T it has a Theta(1), size-invariant effect. T is the only one of the three
   whose base constant can carry an optimum across depth there.
4. **Long run (t*d >> rho*log X):** T cannot hold a lazy group at its stored scale (hard box), and multiplicative
   chains of lazy factors collapse with depth. N / P_copy holds them. That regime needs runs of at least X^rho
   function-times and is outside the fixed-step theory.
5. **Along batch/duration P fails outright**: d ~ K^-1/2 gives d*K ~ K^1/2 and the trained displacement shrinks like
   K^-1/2 (section 4d).
6. The claim that a per-group d "breaks the trained-substack theorem's hypotheses" is wrong as stated: the Lean
   hypotheses are per layer (0 <= lr*wd <= 2). What needs a shared d is listed in section 4c.

## 1. Statements

Step: `W <- (1-d) W - eta u`, d = eta*wd, t steps, W_t = (1-d)^t W_0 - eta * sum_j (1-d)^(t-1-j) u_j.

Per group g, per axis X, in exponents:
- s: stored entry scale (init). h: scale of what the weight holds at a chosen locus. Delta: one update's scale there.
- **Laziness** rho_g >= 0: at one copy's output, Delta / h = X^-rho. rho = 1 - alpha for block matrices and pre-norm
  gains of an alpha block; rho = 1 for PR #421's in-stream gain; rho = 0 otherwise.
- tau_f = Theta(1) steps: time for the updates to move the function by Theta(1). tau_w = h / Delta = X^rho steps: time
  for the updates to move the weight by its own size.

**P_par.** d * s = eta * U entrywise (Adam U = 1; SGD U = gradient entry): d = eta U / s.
**P_fn-copy.** d * h_copy = Delta_copy at the output of one copy's use: d = X^-rho.
**P_net.** The same match on the stream after the depth sum: d * |sum_l h_l| = |sum_l Delta_l|.
**N.** Stationary point d W* = -eta ubar(W*), ubar the long-run mean of u at W*, i.e. ubar = -wd W*.
- Adam-like (|u_ij| <= C, C = 1 for a sign step): invariant box |W_ij(t)| <= (1-d)^t |W_ij(0)| + C eta/d, so every
  limit point has |W_ij| <= C / wd. Proof: the closed form above and the geometric sum. Holding W* needs the mean
  bias |ubar_ij| = wd |W*_ij| <= C.
- SGD (u = grad): W* is a stationary point of loss + (wd/2)|W|^2, wd W* = -grad(W*).
- W* lies in the closed span of mean updates. For a hidden matrix that span is coherent (low rank, aligned with the
  use's inputs), so "the size of W*" is a spectral size: entries 1/wd, operator norm n/wd under Adam. The random
  init bulk (entries n^-1/2, full rank) is not in that span; no fixed point holds it (only E's random-walk balance
  can). So N has no entrywise reading for hidden matrices: N_par is not a fixed-point statement.

**Exponent condition for N.** "Fixed point at the functional scale h with a size-invariant bias fraction
kappa = |ubar| / U": d = eta U kappa / h, i.e. **d = kappa * X^-rho** per copy. Hence
- N = P_fn-copy iff kappa = Theta(1) (mean-saturated update: fixed-step, signal-dominated).
- N = P_par iff also h is the entry scale (vectors: embeddings, gains, biases, readout rows; not hidden matrices).
- N = T iff kappa X^-rho = Theta(1): non-lazy groups on width/depth; and on batch/duration where the engine's own
  family has kappa ~ K^-1/2 (`sde_horizon_response`, `claims/schedules.py:149-151`: lr + K + m = Delta with lr = h/2
  gives m = h/2) and eta ~ K^-1/2, so d = K^-1.
- The box reading (kappa := 1 always) is P, not N; along batch/duration it contradicts the family's response.

**P_net = T (the main point).** Premises: (i) per-copy held contribution c_l with |c_l| = L^-a, summing to
L^(kappa_h) L^-a; (ii) per-copy update L^-b summing coherently to L^(1-b) = Theta(1) (the premise behind lr L^(alpha-1),
CompleteP D2, `docs/papers/completep.md:152`); (iii) decay acts along the weight itself, so its stream displacement
is exactly -d * sum_l (Euler part of c_l). Then P_net: d = L^(1-b) / L^(kappa_h - a) = L^(1 - kappa_h) * P_fn-copy.
- alpha = 1/2: a = 1/2, kappa_h = 1/2 (init stability: the L independent init branches sum to Theta(1)), b = 1:
  P_fn-copy = L^-1/2, P_net = L^0.
- 1/2 < alpha <= 1: the init sum L^(1/2 - alpha) vanishes; the held content on the stream is the trained, coherent
  part (kappa_h = 1, a = b): P_net = L^0.
- Width is the same statement with fan-in for depth: entry update n^-1 against entry init n^-1/2 is P_par's n^-1/2;
  after the fan-in sum both are Theta(1).

## 2. Exponents

d = lr*wd and wd = d / lr. Adam, muP gauge. "copy" = P_fn-copy; N = fixed point with saturated mean at the copy's
functional scale. Sphere / manifold groups: no wd under every objective (claim `weight_decay_equilibrium` (c)).

| class | lr | T: d ; wd | P_par: d ; wd | P_fn-copy: d ; wd | P_net: d | N: d ; wd |
|---|---|---|---|---|---|---|
| embedding | 1 | 1 ; 1 | 1 ; 1 | 1 ; 1 | 1 | 1 ; 1 |
| hidden, alpha=1 | n^-1 | 1 ; n | n^-1/2 ; n^1/2 | 1 ; n | 1 | 1 ; n |
| hidden, alpha=1/2 | L^-1/2 n^-1 | 1 ; L^1/2 n | L^-1/2 n^-1/2 ; n^1/2 | L^-1/2 ; n | 1 | L^-1/2 ; n |
| readout | n^-1 | 1 ; n | 1 ; n | 1 ; n (held = trained logits) | 1 | 1 ; n |
| bias, zero init, non-lazy use | 1 | 1 ; 1 | 1 ; 1 | 1 ; 1 | 1 | 1 ; 1 |
| pre-norm gain, alpha=1 | 1 | 1 ; 1 | 1 ; 1 | 1 ; 1 | 1 | 1 ; 1 |
| pre-norm gain, alpha=1/2 | L^-1/2 | 1 ; L^1/2 | L^-1/2 ; 1 | L^-1/2 ; 1 | 1 | L^-1/2 ; 1 |
| q/k gain, alpha=1/2 (init L^-1/4) | L^-1/4 | 1 ; L^1/4 | 1 ; L^1/4 | 1 ; L^1/4 | 1 | 1 ; L^1/4 |
| final gain | 1 | 1 ; 1 | 1 ; 1 | 1 ; 1 | 1 | 1 ; 1 |
| post-norm in-stream gain | L^-1 | 1 ; L | L^-1 ; 1 | naive L^-1 ; 1. Gauge-fixed: see below | 1 or undetermined | L^-1 ; 1 if a radial bias exists |
| post-norm in-stream bias, zero init | L^-1 | 1 ; L | own size: 1 ; L. use output: L^-1 ; 1 | same two readings | 1 | L^-1 ; 1 |

Notes.
- **Zero init: "the weight's size" is ambiguous and the two readings differ by X^rho.** (i) Own grown size
  |b_t| <= t eta: decay/update per step = d*t, so d = X^0 (the shipped fallback; P = T). (ii) The scale of the
  output it adds to (Theta(1)): d = eta, wd = 1. N takes (ii) (a bias matters functionally at its preactivation's
  scale). Under (i) the bias stays at eta/d = X^-rho per copy forever; its coherent depth sum is still Theta(1) at
  rho = 1. In a non-lazy use the readings agree.
- **In-stream gain.** g -> (1-d) g scales that norm's output by exactly 1-d at any g (not only the uniform init). In
  x' = LN(x + f(x)) the next norm sees (1-d)x + f((1-d)x); the change of direction is d * (f - Df.x) + O(d^2), of
  size d * L^-1 * c_nh with c_nh = 0 for a degree-1 homogeneous branch and Theta(1) otherwise (softmax scores, GELU,
  grown biases, the norm's own bias). The gain's update moves the stream by L^-1 per copy, non-radially. So the
  per-copy function-space match is d * c_nh = Theta(1): **d = L^0 (T) when c_nh != 0, and undetermined (decay is a
  gauge motion at any d) when c_nh = 0.** The naive "L^-1" counts the radial displacement d*|g x| as functional. The
  last copy feeds the readout: its decay scales the logits by 1-d (functional, Theta(d)), its update is L^-1, so
  that one copy alone has per-copy match d = L^-1. c_nh is not structural: OPEN.
- Pre-norm gains are not gauge: their radial direction scales the branch. With QK-norm the q/k path removes it
  (UNVERIFIED for the shipped graphs).
- q/k matrices at alpha = 1/2: the brief gives no lr; d_copy = X^-rho with rho read off lr / init. UNVERIFIED.

**SGD (MLP, width).** W_in (init 1, lr n): every objective d = 1, wd = n^-1. Hidden (init n^-1/2, lr 1; update entry
n^-1): T, P_fn, P_net, N: d = 1, wd = 1; P_par: d = n^-1/2, wd = n^-1/2 (E: n^-1). Readout: d = 1, wd = n everywhere.
N for SGD hidden: W* = -grad/wd is coherent with entries n^-1/wd and operator norm 1/wd, so wd = 1; the penalty at W*
is wd |W*|_F^2 = Theta(1), commensurate with the loss. SGD depth cells: d_copy = L^-rho; the brief has no SGD depth
lr table, UNVERIFIED.

**Batch / duration** (Adam, lr ~ (B/D)^1/2 = K^-1/2, every group, s and Delta of order 1):

| objective | d | wd | d*K |
|---|---|---|---|
| T (shipped `sde_decay_displacement`) | B/D = K^-1 | K^-1/2 | 1 |
| P (any locus; U = 1 per step) = N-box | (B/D)^1/2 = K^-1/2 | 1 | K^1/2 |
| N with the family's response m ~ K^-1/2 | K^-1 | K^-1/2 | 1 |

SGD along batch/duration: the brief does not give the engine's lr; not derived here.

**The lead's two observations, checked.**
- P_fn-copy moves only depth cells of lazy groups (the alpha = 1/2 models) and gives the block matrices
  lr*lambda ~ L^-1/2. CompleteP, `docs/papers/completep.md:66-68`: "Hidden LR (AdamW) [200] | ... |
  eta_base * m_N^-1 * m_L^(alpha-1)" and "Hidden WD (AdamW) [206] | lambda_base | lambda_base * m_N | lambda_base *
  m_N"; line 109: "lambda = Theta_{N,L}(N)" and "no additional depth correction to the weight decay parameter lambda
  is required" [app:184]; line 154: lambda chosen so "the decay term eta lambda h^{l+1} is on the same scale as the
  gradient term" [app:180-184]. Product: eta*lambda ~ m_L^(alpha-1) = L^-1/2 at alpha = 1/2. Confirmed.
  Caveats: (1) CompleteP has "no weight-decay row for any non-hidden parameter" (line 79): the gain's L^0 is not a
  CompleteP rule. (2) Their depth-transfer experiment ran at lambda_base = 0 (line 177): the alpha = 1/2 decay rule
  is untested there, and they report alpha = 1/2 does not transfer anyway. (3) Their tau_EMA uses eta_base (line 24),
  so in executed steps their memory is L^(1-alpha) / (eta_base lambda_base).
- P_par moves width cells: hidden matrices under Adam have step/weight = n^-1 / n^-1/2 = n^-1/2 (wd n^1/2). Confirmed.

**Consequences of d*K ~ K^1/2 under P:** the init is forgotten (factor exp(-c K^1/2)); the weight is an average of
the last K^1/2 steps; its mean part is eta*m/d ~ K^-1/2 and its noise part eta*d^-1/2 ~ K^-1/4. A trained
displacement of order 1 cannot be held unless the mean response rises to order 1, which is off the matched family.

## 3. Does the base constant transfer?

"Transfers" = the limit dynamics, as a function of the base constant c, do not depend on size, and depend on c.

### (a) Fixed steps, size -> infinity

Premises: (i)-(iii) of section 1; the limit without decay exists; t = Theta(1).

Function-space size of one step's decay, per copy and summed (direction: the weight's own):

| lazy class | per copy | summed over depth | under P_copy (d = c X^-rho) | under T (d = c) |
|---|---|---|---|---|
| alpha=1/2 block matrix | d L^-1/2 (its init branch) | d * Theta(1), incoherent | c L^-1/2 -> 0 | c |
| pre-norm gain, alpha=1/2 | d * deg * L^-1/2 (scales the branch input) | d * Theta(1) | c L^-1/2 -> 0 | c |
| in-stream gain, interior | d * c_nh * L^-1 | d * c_nh * Theta(1) (trained, coherent part) | c c_nh L^-1 -> 0 | c c_nh |
| in-stream gain, last copy | d (logit scale) | d | c L^-1 -> 0 | c |
| lazy zero-init bias | d * t * eta | d * t * L^(1-rho) | reading (ii): -> 0 | c t (rho = 1) |

**Proposition A.** Under P_copy (and N) every lazy group's decay vanishes from the fixed-step limit at rate X^-rho:
the limit is independent of c. The constant transfers vacuously; an optimum cannot (a finite-size optimum d* > 0 sits
at c*(X) = d* X^rho). Under T the decay enters the limit as the exact factor (1-c)^t on the held content (init
variance of the lazy features, effective branch weight for gains): a Theta(1) deformation with a size-free form, so
the constant transfers whenever the undecayed limit exists.
Exact instance: section 4d, model 1.
Caveats: for a degree-1 homogeneous post-norm branch (c_nh = 0) interior gain decay is vacuous under every objective;
whether the alpha = 1/2 limit exists at all is the engine's stated premise, not shown here.

### (b) Long run

**Proposition B (box).** For |u_ij| <= C, limsup |W_ij| <= C/wd = C eta/d. Under T (d = c) a lazy group's stored
weight ends at most at C eta / c = X^-rho times its functional scale: holding it at stored scale needs
|ubar| = c X^rho > C, impossible once X^rho > C/c. Gains cannot stay Theta(1); a hidden alpha = 1/2 matrix ends with
operator norm at most L^-1/2 / c. For non-lazy groups eta U ~ h, so the needed bias is c: **T = N**. Under N / P_copy
the needed bias is c for every group at every size: the fixed-point condition is exactly size-invariant.

Consequences under T, t*d >> rho log X: each lazy factor sits at its update scale; a branch that is a product of m
lazy factors is L^(-m rho) below its init size, e.g. gain * W_v * W_o at alpha = 1/2 gives branch L^-1/2 * L^-3/2 and
a depth sum L^-1: the branches die with depth. The stationary function depends on L: no transfer.
The crossover time is rho*log(X)/c steps, so t -> infinity and X -> infinity do not commute. With the engine's
batch/duration rule d*K = c fixed, the run ends at factor exp(-c) and never reaches the box: Proposition A's regime.

**Is P's ratio ever the invariant?** r_t = d |W_t| / (eta U) per copy is size-free under P_copy while |W_t| ~ h, and
in the time unit theta = t / X^rho the radial dynamics d(W/h)/d theta = -c (W/h) - u/U are size-free, provided u has a
size-free law in that unit. The function moves by Theta(1) every tau_f = X^-rho of such units, so this holds only
where u is stationary over X^rho function-times (a plateau or rotational-equilibrium phase), with the run growing
jointly, K >~ L^rho. On the engine's rays (one axis at a time, K fixed while L grows) it is vacuous. Different
groups have different rho, so no single time unit serves all of them. OPEN whether such a joint ray is wanted.

### (c) What needs one shared lr*wd

| statement | evidence | needs | d_g = c L^-rho_g K^-1 |
|---|---|---|---|
| batch/duration decay | `tensor_engine/sde.py:1285-1288`; joined per group at `parameterization.py:231-236` | nothing shared: one group's horizon, displacement, zero-init | satisfied (a depth factor multiplies a batch/tokens monomial) |
| seeded escape rate | `tensor_engine/seeded.py:397-399` ("different 1 - beta1 or lr wd exponents"), reason `:386-387`, `:45-49` | equal d exponents for the **two factors of one pair** | holds iff rho_left = rho_right; a cross-class pair becomes undetermined |
| same | `seeded.py:344-352` | d not growing; (1-beta1) d <= coupling | satisfied (d only shrinks) |
| alpha=1 trained theorem | `formal/.../TrainedStack/AdamW.lean:34-35` (`Sched`: 0 <= eta wd <= 2), `:185-191` (per layer: exists eta wd), `AttnNet.lean:247-251` | per-layer bound only | satisfied; at alpha = 1 pre-norm every rho = 0, nothing changes |
| witnesses | `TfWitness.lean:171` (eta = c N^a, wd = w N^-a), `claims/trained_stack.py:748-749`, `:930` | the witness text uses one product c w | restate with the extra factor; L^-rho <= 1 keeps 0 <= eta wd <= 2 |
| alpha=1/2 reduction | `claims/trained_stack.py:799-804` | one scalar gamma for all sublayers: W_o, W_v share d across sublayers | satisfied (one class). The text says the reduction **fails under the shipped depth-independent d** ("the other decays are O(1)") and needs steps O(L^-1/2), which P_copy supplies. UNVERIFIED that R = O(1/L) then follows |
| attention-coherence experiment | `experiments/attention_coherence.py:188` (gamma = (1-decay)^(2 steps)) | W_o, W_v's d | satisfied with that group's d |
| its test | `tests/test_attention_coherence.py:99-104`, arm B = alpha 1/2 (`experiments/depth_coherence.py:49`) | every group's product equal | **fails as written** (rho = 0 embedding/readout against rho = 1/2 blocks) |
| `DECAY_STEP_STATIONARITY` | `tensor_engine/assumptions.py:1316-1321` | constant lr and stationary U over the memory 1/d | memory grows like L^rho: a stronger premise |

So "breaks the hypotheses the trained-substack theorem rests on" is not supported: the theorem's hypotheses are
indifferent, one claim's text favours the per-copy rule, and what breaks is one test assert, the witness wording
and cross-class seeded pairs. `test_seeded.py:556-562` says no zoo model has a pair.

### (d) Counterexamples

**Model 1 (P_copy and N fail at fixed steps; exact).** f = L^-1/2 sum_l w_l phi_l, phi_l fixed independent unit
features, w_l(0) = 1, sign step with lr eta0 L^-1/2. Each step moves f by Theta(1) (coherent), each copy by L^-1
against its held L^-1/2: rho = 1/2. Decay maps f's held part to (1-d) times itself, exactly, so the trajectory
depends on size only through d. T (d = c): size-free, c acts. P_copy / N (d = c L^-1/2): the loss as a function of c
is J(c L^-1/2); its optimum drifts like L^1/2 and the limit is flat.

**Model 2 (T fails in the long run).** Same model, t -> infinity at fixed c: |w_l| <= eta0 L^-1/2 / c, so
|f| <= eta0/c * L^-1 * sum|phi_l| stays Theta(1) here, but with two lazy factors per copy, f = L^-1/2 sum_l a_l b_l
phi_l, the box gives |f| <= (eta0/c)^2 L^-1/2 -> 0: the stationary function vanishes with depth.

**Model 3 (P and N-box fail along batch/duration).** Scalar zero-init w, mean step -m with the family's
m = m0 K^-1/2, eta = eta0 K^-1/2. w_K = eta m (1 - (1-d)^K) / d. T (d = c/K): eta0 m0 (1 - e^-c)/c, K-free.
P (d = c K^-1/2): (eta0 m0 / c) K^-1/2 -> 0.

**Model 4 (N has no content).** A weight the loss is exactly scale-invariant in: raw gradients are tangent
(`decay_tangent_momentum` (a)), so under SGD the fixed-point equation d W* = -eta E[u] has only W* = 0; the radius
is set by the random-walk balance (objective E), not by N. The in-stream gain's radial direction is close to this
case when c_nh is small. Under Adam a frozen radial component can exist (`decay_adam_tangent_orbit`), so the
statement is for SGD.

**Model 5 (P_par is not a fixed point).** Hidden matrix, Adam: wd = n^1/2 gives the box entry n^-1/2, but every fixed
point is coherent, of operator norm up to n * n^-1/2 = n^1/2; the bias that holds a coherent Theta(1) weight is
n^-1/2 per entry, not size-invariant.

## 4. Open

- c_nh for post-norm branches (whether interior in-stream gain decay is functional at all); the last copy differs
  from the interior ones by position, which a per-group rule cannot express.
- Whether a finite nonzero optimum in d*K exists for lazy groups (Proposition A's "optimum cannot transfer" needs it).
- Existence of the alpha = 1/2 fixed-step limit; the coherent-update premise (ii) is the engine's stated depth premise.
- The long-run regime needs a joint ray K >~ L^rho and a stationarity premise on u; neither is in the engine.
- Whether a radial mean update of size c exists for gains under Adam (needed for N to hold them at Theta(1)).
- The PR's validation (800 steps, gains alone) measures the radius, which is (near) gauge for in-stream gains, and
  does not say whether 800*d is above rho*log L; it cannot separate the objectives. UNVERIFIED which regime it is in.
- SGD batch/duration and SGD depth cells; q/k matrices' rho at alpha = 1/2.
- trained_stack.py:802-804's remainder under a per-copy decay.
