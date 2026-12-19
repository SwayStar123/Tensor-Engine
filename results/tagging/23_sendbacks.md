# Hypothesis send-backs: 23 (DepthRay), 24 (BatchLimit)

Theorem column omits the common suffix `_identity_holds`. Counts include repeated
occurrences. These are not shipped-read claims. Prose alone is not a mapped
premise. Some ledger entries come from unfolding other definitions: naming those
binders would require edits outside the claim strings.

## 23 — DepthRay (114)

Theorem | Hypothesis | Why
---|---|---
prenorm_sgd_t_steps_alpha_one | 0 < ε; 0 ≤ c0; 0 ≤ η0 | Norm.norm permits zero; no premise or verified sign check for the residual or learning-rate coefficient.
prenorm_sgd_t_steps_alpha_one_rho | 0 ≤ c0; 0 ≤ η0; η0 ≤ ηbar | User coefficients and a learning-rate restriction, not an engine guarantee.
prenorm_one_step_lower_alpha_one | 0 ≤ η0; 0 ≤ θ; 0 ≤ ζ; backward inner product ≥ θ times squared final norm; ipBlk ≥ ζ throughout | No sign or alignment premise for this claim; the small-step claim's declaration does not transfer.
prenorm_one_step_lower_alpha_one_small | ResNet.Bounds; 0 ≤ c0; 0 ≤ η0; block OpNormLe; sum R ≤ Rbar L; initial rr ≥ ρ; c0 Rbar Bd (abs γ / ρ) < log 2 | Only ζ, μ, ν are declared. Global activation/loss bounds, coefficient signs, matrix and stream estimates and the resulting smallness condition are additional assumptions.
depth_coherence_slack | own-channel energy ≤ c2; PrefixSlack (3); scaled remainder ≤ c3 | Depth-uniform energy, coherence and remainder bounds are not declared.
prefix_l2 | ξ, b | EuclideanSpace-valued data used in the body.
prefix_l2 | pairwise L² orthogonality; V/L innovation and B/L² cumulative drift budgets | Neither the law nor these second-moment rates follow from square integrability.
prefix_max_slack | ℱ, ξ, b | Filtration and EuclideanSpace-valued data used in the body.
prefix_max_slack | pairwise L² orthogonality; Submartingale of squared partial sums | Neither stochastic condition is declared.
stream_min_ms | y ignores unseen blocks; ms(y) ≤ Y; act 0 = 0; act A-Lipschitz | Adaptedness, uniform size and activation properties do not follow from measurability.
stream_min_ms | α ≥ 1/2; n ≥ 2; t < ms u | No check for this exponent range, exclusion of width one or positive embedding margin.
init_backward_alpha_half | ResNet.Bounds; 0 < c0 | No guarantee of bounded derivatives, a zero-preserving Lipschitz activation or a strictly positive residual coefficient.
init_stream_ms_joint_ray | 2 ≤ n; δ < ms u − m | Width one and small or zero embeddings are not excluded.
prenorm_mlp_trained_alpha_one | A, r (bundle@-), Mt | Data used in the body. PNTf has no direct Prop fields; inherited PNAttn.e is a width-to-heads equivalence carrying inverse laws.
prenorm_mlp_trained_alpha_one | ∀ a, 0 ≤ r a; PMStack; PMLaw | Nonnegative ray, size/optimizer/activation conditions and independent Gaussian entries are not declared. PMIsGauss only names the scaled draws.
ngpt_mlp_transport | two step bounds A/L; step difference ≤ λ S/L; OpG on Wa, Wa′, Wb′ and both scaled differences | Uniform bounds on initial/trained histories and update scales, not definitions of the updates.
ngpt_mlp_transport | 32 A ≤ L; d0 ≤ 1/8; SInv x0; 0 ≤ λ; branch norm ≥ 2β; final λ-smallness inequality | Requires depth, initial stream and branch floors and a restricted training scale.
ngpt_transport_local | 0 < epsB; 32 A ≤ L; d0 + 4 A/L ≤ 1/8; SInv x0; SInv y0; step bound A/L; branch K-Lipschitz | Branch norm permits zero epsilon; no guarantee of depth, starting streams, step size or global branch regularity.
ngpt_mlp_transport_init | 32 A ≤ L; d0 ≤ 1/8; SInv x0; step bound A/L (each twice); 0 ≤ λ | Gaussian block law does not ensure the depth, initial-state, step or learning-rate restrictions.
init_stream_limit_alpha_one | act 0 = 0; act A-Lipschitz | Both exclude generic activations.
backward_leave_one_out | ResNet.Bounds; dact and dl Lipschitz; 0 < ε; 0 ≤ c0 | Generic derivatives need not be bounded or Lipschitz; strict epsilon and residual sign not guaranteed.
trained_limit_one_step_alpha_one | ResNet.Bounds; dact and dl Lipschitz; 0 < ε; 0 ≤ c0 (each twice) | Same smoothness, strict epsilon and residual-sign restrictions in both comparisons.
zero_branch_ode_alpha_one | 0 < ε; ResNet.Bounds (each twice) | Zero epsilon is permitted; global bounds not declared.
trained_limit_joint_ray_alpha_one | ResNet.Bounds; dact and dl Lipschitz; 0 < ε; 0 ≤ c0 | No mapped smoothness, strict epsilon or residual-sign premise.
trained_limit_joint_ray_nondegenerate | ResNet.Bounds for id; dl Lipschitz; 0 < ε; γ ≠ 0; 0 < c0; ω < 1; η0 ≠ 0; dl 0 ≠ 0 | The loss derivative need not be bounded, Lipschitz or nonzero. No mapped nondegeneracy or range assumptions for gain, epsilon, residual coefficient, decay or learning rate.

`ResNet.Bounds` fields: hA, hBd, hBl (nonnegative constants), act0, lipA,
bdd and bddl (zero preservation, Lipschitz activation, bounded activation and
loss derivatives). `PMStack`: mlp, pos, hL, kres, heps, act. Its `PMAdamW`
field requires pos, hd0, hn, hm, blk, kE, ku, kd, sE, su, sd and adam (sizes,
shared block scales, multiplier/init bounds and AdamW histories with beta,
step and rate restrictions).

## 24 — BatchLimit (125)

Every quantified `c : BatchLimit.Cfg` below is data used in the body. Its only
proof field is `hB : 0 < B` (nonempty training batch, a regularity rather than
a data-law premise). Indexing another binder's type through this configuration
causes the dump to flag that data binder (U, Ws or f) as bundle@-.

`FwdFresh` asks for a fresh forward direction at later substeps. `BwdFresh`
asks, when η ≠ 0, for a nonzero backward component for each eligible sign set
with nonzero overlap. As *conclusions*, these unfold to seven ledger entries
per pair: the two substep bounds P ≤ s and s < nb in each definition, plus
η ≠ 0, membership of the set in the previous training block and existence of a
nonorthogonal member in BwdFresh. These binders live in
`Proofs/BatchLimit/ReluFresh.lean`, not the claims.

Theorem | Hypothesis | Why
---|---|---
batch_mlp_gradient | c, U | Configuration and input matrix indexed by c.d.
batch_mlp_t_steps_executed | c, Ws | Configuration and arrays indexed by c.K.
batch_mlp_t_steps_free | c, f | Configuration and test on c.K coordinates.
batch_mlp_t_steps_executed_free | c | Configuration used in the body.
batch_mlp_trained_averages | c | Configuration used in the body.
batch_relu_mlp_t_steps | c, f (twice) | Configuration and both tests on c.K coordinates.
batch_relu_trained_averages | c | Configuration used in the body.
batch_relu_kinks_ok | c (three times) | Each implication uses the configuration.
batch_relu_mlp_t_steps_fresh | c, f | Configuration and test on c.K coordinates.
batch_relu_trained_averages_fresh | c | Configuration used in the body.
batch_relu_kinks_ok_one_step | c | Configuration used in the body.
batch_relu_mlp_t_steps_one_step | c, f | Configuration and test on c.K coordinates.
batch_relu_trained_averages_one_step | c | Configuration used in the body.
batch_mlp_tanh_weighted | c, Ws | Configuration and arrays indexed by the expanded configuration.
batch_mlp_gradient | HasDerivAt for act and per-example losses | Everywhere differentiability is not automatic, e.g. ReLU at zero.
batch_mlp_t_steps_executed | b < c.P twice in tInv | Index binders internal to Cfg.tInv.
batch_mlp_t_steps_free | Lip act, dact and all dl; bounded dact; PseudoLipschitz f | Global regularity of the activation, derivatives and test function is not declared.
batch_mlp_t_steps_executed_free | Lip act, dact and all dl; bounded dact | Not guaranteed for generic activations or losses.
batch_mlp_trained_averages | Lip act, dact and all dl; bounded dact; Lip φ | Generic functions and test need not have this regularity.
batch_relu_mlp_t_steps | Lip all dl; PseudoLipschitz f (degrees 1 and p); NonDegenerateG | The no-atom premise covers neither function regularity nor nonvanishing pivots.
batch_relu_trained_averages | Lip all dl; KinksOK; Lip φ | No declared loss/test regularity or no-atom condition on this claim.
batch_relu_kinks_ok | KinksOK indices a < K and b ≤ K; FwdFresh/BwdFresh internals (7) | In the shared NonSmooth.KinksOK and freshness definitions, not claim-string binders.
batch_relu_kinks_ok | Lip all dl; nonzero inputs if T > 0; FwdFresh; BwdFresh; 0 < T; zero input b; NonDegenerateG; last forward pivot ≠ 0 | Loss regularity and the data, horizon and pivot cases in the three implications have no mapped premises.
batch_relu_mlp_t_steps_fresh | Lip all dl; nonzero inputs if T > 0; FwdFresh; BwdFresh; PseudoLipschitz f | Loss/test regularity, nonzero inputs and fresh limit directions are not guaranteed.
batch_relu_trained_averages_fresh | Lip all dl; nonzero inputs if T > 0; FwdFresh; BwdFresh; Lip φ | No declared regularity, nonzero inputs or forward/backward freshness.
batch_relu_kinks_ok_one_step | Lip all dl | Not true for arbitrary losses.
batch_relu_mlp_t_steps_one_step | Lip all dl; nonzero inputs; PseudoLipschitz f | No loss/test regularity or exclusion of zero examples.
batch_relu_trained_averages_one_step | Lip all dl; nonzero inputs; Lip φ | Same, for the scalar test.
batch_relu_fresh_witness | FwdFresh/BwdFresh internals (7 × 4: cfg1, its two-step case, witCfg, wit2Cfg) | These occur inside the unfolded definitions.
batch_relu_fresh_witness | Lip dl; ∀ f, dl f ≠ 0; η ≠ 0; 0 < (cfg1 dl η T).T; 0 < wit2Cfg.T | No declaration for the loss, rate or generic horizon. The last guard is concrete (T = 2), not a user premise; no matching tag.
batch_mlp_tanh_weighted | activation equivariance and derivative invariance under s; Lip act, dact and dl; bounded dact | Generic activations and losses need not obey these identities and global regularity conditions.
batch_mlp_tanh_weighted | s ∈ {1,−1,0}; signed labels agree on nonzero fibers; mult u > 0 | Data restrictions: neither the fiber map nor the definition of multiplicity guarantees them.
