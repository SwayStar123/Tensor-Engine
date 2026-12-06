# Open questions (not tasks yet)

Each names the note or findings entry it relates to.

## Nonlinear learning-rate transfer
Relates to: `docs/research/lr_transfer_instance.md` (instances, rates, two-step certificate) and findings.md's
learning-rate-transfer belief; Lean area LrTransfer. Proved results are in done.md ("LR transfer: order-one transfer
at every horizon", "argmin sets, crossings, non-collapse", "order-one instance", "SP tanh smallest-argmin rate",
"lr53-t2x"); the open text:

Every fixed-T Gaussian tanh uniform loss/conditional argmin transfer, one-step zero-readout rates (loss exactly
(ηqₙ − 1)²/2: LLN rates for one feature moment, not the T-step network), and arbitrary-T stability at a
sample-dependent η_n → deterministic η₀ are proved in Lean. Linear SP witness, all groups trained: the smallest compact
argmin →P 0, the largest does not →P 0 (n ≥ 10⁶ eventually). SP tanh, all groups trained, any fixed T: nη̂_min = 1/K +
O_P(n^-½).
- Open: a selector bounded away from 0 with probability ≥ p > 0 (then no selector transfers, p6 (1.2)), and p6's law
  a* = √(2/π)(1 + e^{2q}). First missing piece: a uniform-in-n lower bound on P(r₁ changes sign on [c, η̄]). At
  order-one η, tanh(h'_i) saturates to −sign(η r₀ g_i) off O(n^-½) transition coordinates, so r₁/√n ≈ −m sign r₀ +
  η|r₀|Ŝ, Ŝ = Σ z_i sign(g_i)/√n; needs the deterministic saturation error (p6 Lemmas 5.1–5.3, 6.1) and P(Ŝ > s, |r₀| ∈
  [ρ₁, ρ₂]) ≥ p (Ŝ is not Gaussian given (u, A)).
- D_T grows like T²·4^T (C_T ~ T·2^T from residual growth and kernel drift against Θ₀; D ∝ C²); a T-free one is open.
- First missing lemmas: root-n centered η-sensitivity/increment bound with uniform pivot control for the original
  Gaussian fourth-root rate; limiting response after slowing one group.
- One-step transfer is unconditional at y = 1/512 (`tanh_one_step_lr_transfer`) and at y = 1 on [1/4, 5] with an
  O_P(n^(−1/3)) argmin rate (`tanh_one_step_lr_transfer_order_one`). Open (`docs/research/lr_transfer_instance.md`): the
  n^(−1/2) rate (a width-independent second η-derivative bound on `initialGood`); p4b §7's y ∈ [1/2, 1] family.
- Argmin-set transfer without uniqueness (every T, t ≤ T) and sign-change zero stability are proved
  for every activation with the regularity they read (`lr_argmin_set_transfer`, `lr_limit_transfer`,
  `lr_transfer_activations`); the sign hypothesis is witnessed only for tanh at T = t = 1 (`tanh_one_step_sign_change`).
  Slope tyK at η = 0 holds at every horizon (`tanh_horizon_noncollapse`); its explicit non-collapse radius (~1e-25) is
  vacuous in practice. Only T = t = 1 localises the optimum (1/K). At target 1 on [1/4, 5], S_1 = {η*} and η* ∈ S_T ≠
  {1/K} at every T (`tanh_lr_transfer_order_one_every_horizon`).
- At T = 2, `tanh_two_step_order_one_displacement` holds unconditionally (certificate checked in Lean, TwoStepCert
  library). Open: f₂ < 1 on [1/4, 7/5] would give S₂ ⊆ [7/5, 5], i.e. the whole optimal set 3/25 from 1/K (more slabs of
  the same certificate).
- At a zero readout the hidden gradients vanish at step 1, so the first-step loss cannot detect the hidden lrs (a
  step-1 fact; its engine bridge is tested). Task 53's engine tie (a changed exponent sends η_n to 0/∞) is not done.
  Adam needs optimizer-state continuity/tail bounds; growing T needs uniform-in-T control of the recursion bounds.

## HDiT merge / split (findings 2026-10-31)
Relates to: findings_log 2026-10-31 "HDiT merge / split: the inits couple the two widths ...", 2026-11-02 "HDiT's
grown-start crossover: w* ≈ 135 ..."; done.md "Task 48: HDiT with independent stage widths and depths". Derived:
crossed fans' inits solved on joint rays; zero-init writes into a stream whose start vanishes at init bounded at the
start's change. Both fire outside HDiT (`transformer(ff_axis=True)`, `two_stage_stack`; executed conformance, Adam and
Muon, in tests/test_piecewise.py). Every rule held at a per-axis product is stated with its parameters (`crossed-fan
inits held`, `inits held on joint rays`, `per-axis product kept`). Open:
- SGD keeps the init reading: its step is sized by the run's largest gradient, which needs the init-time gradient with
  the zero-init writes at zero; the engine reads them at their grown size (claims.LINEAR_ZERO_INIT_GROWN).
- crossed inits are held where the joint init is not returned: no certified atlas (two_stage_stack's merge, over budget
  even at 2048 units), the desiderata off the atlas (a weight read both ways holds a^-1 b^-1 where the derivation along
  a = b gives n^-1/2), shares oscillating as envelopes (moe_block), a failed evaluation (deepseek_v4's router),
  init_independent_of rays.
- cost, head vs master (one process each, interleaved): moe_block SGD 3.0 / 1.1 s, Adam 11.8 / 6.0 s, Muon 25.8 / 8.4
  s; deepseek_v4 Adam 169 / 110 s; rules equal. The rest is the floated attempt's coupled passes, which show that its
  coupling fails (moe_block Muon: 1.0 + 7.3 + 1.2 + 6.1 s until the envelope shares oscillate; deepseek_v4: one 43 s
  pass ending in the failed evaluation); the held attempt reuses the coupling-free passes and every per-axis solve. Not
  cut: an earlier refusal would have to guess that the shares will not settle.
- the trained reading's crossover is w* = 32 (init / aligned change)^2 at ratio 1 (`experiments/crossover.py`): 135 at
  the check's lr 2^-8 / 10 steps, but the aligned change shrinks with width below it, so it is reached at 512. At lr
  2^-6 / 40 steps (w* ≈ 4) merge / split fit +0.07 / +0.18 (pass), per doubling up to +0.65, and three zero-init
  writers grow with width (+0.34..+0.51): open (findings 2026-11-02). No Muon conformance test yet.

## HDiT four-axis CPU transfer (findings 2026-11-01)
Relates to: findings_log 2026-11-01 "HDiT on CPU along four axes ..."; done.md Task 48 (the JUPITER bundle). No sweep
passes its gate on a noisy proxy. Open: the engine's optimum drifts like SP's along width_mid (-0.60 above the proxy)
where its init and lr equal μP's (candidate: ≥2-D decay, lr·wd fixed vs μP's falling; untested); wo_lm drifts up
(+0.40). The JUPITER bundle (`experiments/hdit_jupiter/`, larger widths and depths, more steps) is ready for the user
to submit; never run, its smoke gates are untested on GPU.

## CNN lr grid not bracketed
Relates to: findings_log 2026-09-30 "CNN and HDiT LR sweeps: small widths are not decisive; coordinate checks are".

## Proposition 4 formalization
Relates to: `docs/research/cross_arch_constants.md` (Proposition 4, gauge invariance on the shipped entrywise path).
Formalize Proposition 4's scoped entrywise degree-0 gauge invariance (`docs/research/cross_arch_constants.md`).

## Moonshot follow-ups not yet briefed

Task 60's leftovers, triaged by task 85 (2026-11-06): all closed.
- p5b (η₁* in the T = 2 argmin set on [1, 5]): closed; refines one tanh instance's argmin set, no coefficient depends
  on it (the T = 2 displacement is certified, `tanh_two_step_order_one_displacement`).
- p7b's polynomial-moment theorem: closed; superseded by p7c's uniform moments for the whole pseudo-Lipschitz class
  (rounds A–D, done).
- p7c round E (NETSOR⊤+ by freezing): closed; done as `netsor_plus_master_vardim_real_feedback_pl` (every degree,
  P71). Freezing with non-concentrating readouts is the random-readout composition (next section).

## Random-readout composition (p20)
Relates to: area Readouts (`tensor_engine/claims/readouts.py`); answer p20 (unverified). Proved, as
supporting lemmas (`EXTRA_THEOREMS`, no claim until a rule or `Stated` cites them): Theorem 3.1's (3.3) in law for
fields in separable seminormed groups (deterministic drift limit only), Lemma 4.1's qualitative part, steps of Lemma
4.2, (7.5), (7.6) and the scalar causal-stage error sum. The headline `aligned_readout_exponent` is a consequence of
`UPDATE_INPUT_ALIGNMENT`, the `Stated` every aligned update reading reports. Open:
- Theorem 3.1: (3.5), (3.6), and drift fields on a non-compact frozen-input domain (locally uniform topology).
- Lemma 4.2: the interpolation operators, the chaining edge count and the limiting Gaussian field; Corollary 4.3.
- Theorem 7.1: (7.1), (7.2), (7.4).
