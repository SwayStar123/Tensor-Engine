# Findings

Results the engine and its validation produced beyond reproducing published rules: what is believed now, and an
index of the dated entries. **The full entries are in [`findings_log.md`](findings_log.md)**, newest first. When code,
docs or todo items cite "findings <date> '<title>'", that title is listed in the index below.

## Current beliefs (summary; updated 2026-12-24)

The engine's fan_in (LLN) update exponent is the fan_in ≫ P_sign branch of the sign step. Identifying Kosson et al.'s
toy with the sign law (μ² = 1/B + φ/(1+φ)), P_sign ≈ min(B, 1 + 1/φ), not the critical batch alone; the CLT branch
(hidden Adam lr n^-1/2, wd n^1/2, the engine's own independent reading) needs B ≫ fan_in and a gradient SNR φ ≪
1/fan_in. Kosson et al.'s tested (η/m, mλ) is the engine default (through the shared lr·wd invariant); their measured
alignment ratio ≈ 1 fits the CLT branch but also aligned updates once decay forgets the init. Hyperball's AdamH drift
(f ≲ 0.02) fits the independent reading (n^0). A stated premise, not an engine bug; the engine does not yet report both
branches. Ten optimizer / batch papers found no engine bug; three carry rule-level paper errors
([log](findings_log.md#2026-12-24--ten-optimizer-decay-and-batch-papers-against-the-engine-no-engine-bug-late-alignment-may-sit-on-the-clt-branch)).

non_lazy gap (open, proposed todo): when init may depend on depth, non_lazy is met by a depth-shrunk upstream init
because it compares own change with the init scale; with depth-independent init the engine reports it, on its own part
([log](findings_log.md#2026-12-24--non_lazy-reads-a-tensors-own-change-against-its-init-scale-so-a-shrunk-init-satisfies-it)).
Looped depth, MoE expert size, Scion depth and the vocab-invariant embedding ratio agree with the engine; the published
multipath K^-3/2 is a paper error; MoE-DMFT's ε column is underived and not its gradient's scale (suspected error) ([log](findings_log.md#2026-12-24--ten-depth--architecture-papers-against-the-engine-one-published-rule-is-a-paper-error-no-coefficient-changed)).

Shared-source products, previously refused by `Graph.define` on master, derive under normalised moment and joint small-ball premises, not marginal independence.
Oddness does not sign a trained matrix's own-update product: tanh(x) tanh(−x) < 0 for x ≠ 0.
Without a joint input law the readout coherence assumption there is for generic constants only.

A model-level loss-rate κ does not predict optimal-lr shifts: a pre-registered replication passes 3/9 (one global lr 5/9, shuffle p = 0.92); the first test's 11/12 most likely reflected the headline-definition choice and a pair set of common-Jacobian rescalings, argued, not tested ([log](findings_log.md#2026-11-18--a-model-level-loss-rate-κ-does-not-predict-optimal-lr-shifts)).
Of AutoP's rules compared with the engine, four differ: its CompleteP hidden lr L^-1 (an AutoP error), SGD lr 1/T over steps (a fixed-horizon criterion; the engine's γ_D stays open), and LAMB lr B and LARS √B (engine gaps); Lion and Muon lr B agree only with slow momentum. Its ε B^-1/2 is stated along B only and takes no side on Complete(d)P's √(D/B) ([log](findings_log.md#2026-12-24--autops-overlapping-rules-what-agrees-four-mismatches-and-its-ε-takes-no-side-over-duration)).
Adam's √B batch lr holds while B < B_simple at both ends (P135: η* = B^(1−a) g(D)). The duration power γ_D is not graph-determined: measured runs leave the matched horizon (γ_D = −½; optimum D^-0.37 → D^-0.11), so the engine takes γ_D as an assertion and leaves it undetermined without one; depth transfers. O19 ([premise](findings_log.md#2026-11-19--the-duration-lrs-token-power-is-an-asserted-exponent-γ_d-the-batch-power-needs-only-noise-dominance); [log](findings_log.md#2026-11-18--the-duration-lr-rests-on-a-run-premise-matched-d--b_simple-that-measured-runs-violate-b-holds-inside-its-regime); [first miss](findings_log.md#2026-11-18--adams-batch-and-duration-lr-optima-miss-the-engines-rule-at-the-tiny-model-operating-point-the-cause-is-open)).
SOAP's and Shampoo's flat U Vᵀ reading holds only while the gradient stays diagonal in the statistics' eigenbases and
(SOAP) the eps sits above eigh's roundoff, which grows with the rank (an undetermined width crossover); the noisy
regime is not derived. Sign(M) of a fixed term count has Θ(1) stable rank, so AdaMuon reads the gradient's rank (a
fixed count at the rank-one cap, unlike Muon's flat fixed rank), its flat window's width undetermined ([log](findings_log.md#2026-11-19--soaps-flat-reading-needs-a-diagonal-gradient-above-eighs-roundoff-signm-of-fixed-terms-is-rank-θ1)).
A depth stack's zero-query read is its state over n: zero-query Block AttnRes and pre-norm share the L ≫ L* rule. The push's
per-step summed change has no executed check yet (todo O7b)
([log](findings_log.md#2026-11-19--a-depth-stack-is-a-residual-stream-read-over-n-block-attnres-takes-its-pre-norm-twins-depth-rule)).

Copies are not independent uses: a weight applied along a copy axis, a broadcast bias and an expand's backward sum
coherently where the engine reads them CLT, and the sign step's fan-in dilution fails on copies; a softmax
without a key axis is read and executed differently. Five live under-statements, found by the fuzzer; since #641 a weight's own gradient along a copy axis is read as its prefix's copy sum (its change along the copies stays live) ([log](findings_log.md#2026-11-16--copies-gradients-and-updates-are-read-as-independent-and-softmax-without-keys-five-live-under-statements)).

TP selector errors need joint moments, coordinate covariance, and an error law. The tape tracks only Exact or
Unknown: LLN contractions without a covariance certificate introduce Unknown, preserved by later operations.
Numeric error bounds, including unconditional activation Lipschitz multipliers, are not certified
([log](findings_log.md#2026-11-12--tp-update-cancellation-and-uncertainty-states)).

Two particle counts cannot bound the particle-noise diagnostic's remainder or establish its seed law. Its flags
remain unresolved at every count; 128 particles per unit is no supported boundary
([log](findings_log.md#2026-11-12--particle-noise-flags-have-no-established-calibration-boundary)).
In the width limit of a moment-free program (Lean `transpose_sandwich_limit`; no engine graph meets it), a transposed
use of W0 is within [1, 1 + ρ] of its CLT size when its matrix's forward uses come first; measured, its Z-dot term
exceeds the CLT term for ρ > 1 and out of order cancels it; a norm's output gradient at init can have a Θ(1) radial
share (measured), up to 1 − Π(1 + ρ_w)⁻¹ (P39, unformalised; [log](findings_log.md#2026-11-10--a-transposed-uses-z-dot-term-can-exceed-its-clt-term-and-out-of-order-cancel-it), [log](findings_log.md#2026-11-10--a-norms-output-gradient-at-init-can-have-a-theta1-radial-share-not-1-over-n)).
At finite width, with probability ≥ 1 − δ, the ordered band holds per transposed vector, simultaneously, on GenX
programs (Lean, P51 1A), only while every forward use of W0 precedes its transposed ones (never across steps; not with
a tied embedding or checkpointing) and only at d_w ≥ 64 ln 9 (1 + ρ) cap / ε² or more (1.4·10¹⁰ (1 + ρ) at 10⁶
uses, ε = 0.1);
it bounds norms only: sums of those vectors, and readings along W's input, need more ([log](findings_log.md#2026-11-11--theorem-1a-bounds-per-vector-norms-not-sums)).
Every stored parameter gradient sums those vectors, so RBI stays stated everywhere until the sum lemma ([log](findings_log.md#2026-11-12--stored-gradient-sums-keep-rbi-everywhere-theorem-1a-discharges-nothing)).
P60b/P60c certify a Gaussian source's backward scale (whole vector, not its coefficient): at a tall use always, else within d* ≥ 4Q − 2; past it, refuted in general, though natural training stays in [0.58, 3.6] ([log](findings_log.md#2026-11-19--p60b-and-p60c-certify-product-scales-by-shape-or-within-a-query-budget-which-realistic-runs-exceed)).

No lr exponent along a growing key count holds for every token Gram and loss (`KEY_COUNT_SCORE_RATE`); Gaussian scores
spread with a largest weight keys^(-1+o(1)); converged scores need not spread: at the critical rate trained attention concentrates after three updates ([P49](findings_log.md#2026-11-10--trained-attention-at-the-critical-keys-rate-concentrates-after-three-updates-score-convergence-for-every-fixed-t), [log](findings_log.md#2026-11-10--no-lr-exponent-along-the-keys-holds-for-every-token-gram-and-loss-gaussian-scores-spread-without-c--keys), [noncancellation](findings_log.md#2026-11-10--spread-attentions-derivative-needs-an-exact-noncancellation-condition-uniformly-over-realizable-grams-one-step-convergence-over-keys--widthgamma-holds-iff-gamma--12-beta)).

Gate 2.1's compared seeds run in weighted-Bonferroni looks (8 / 16 / 24 / 40): fewer seeds where noise is low at the same
level; shape-reading estimators and a 3-seed blinded pilot fail the double-well or divergence laws ([log](findings_log.md#2026-11-13--gate-21s-seeds-weighted-bonferroni-looks-beat-a-blinded-pilot-shape-reading-estimators-fail-the-double-well)).

A norm's first-step backward averages 1/(m + eps) over chi² where its rows are derived i.i.d. Gaussian (n/(n − 2)
more energy, which flipped QK-norm's κ ratio at head_dim 8), reads a normalised row's fixed m exactly, and
reads m at its mean only over a growing group free of per-use factors and low atoms, else refuses (attention weights are
such factors where their noise or the values' Gram stays random); per-use gate factors that cannot cancel are read
conditioned on the gates' latent (shared and per-use parts), RQMC with its standard error; a normalised read of several
streams loses a direction no share carries, so a directed read after it refuses (mHC stacks) ([streams](findings_log.md#2026-11-16--a-normalised-read-of-several-streams-loses-a-direction-no-share-carries); [attend](findings_log.md#2026-11-15--attend-gates-where-its-weights-noise-or-the-values-gram-stays-random); [latent](findings_log.md#2026-11-15--mhcs-gated-norms-derive-conditioned-on-the-gates-latent); [mHC](findings_log.md#2026-11-15--mhcs-gated-norms-need-a-joint-law-not-the-gate-law); [rule](findings_log.md#2026-11-14--one-rule-for-a-norms-statistic-per-use-factors-and-atoms-at-0-are-refused); [older](findings_log.md#2026-11-12--qk-norms-κ-sign-flip-a-norms-backward-read-1e-m-for-e-1m)).

Formalisation credit counts only claims shown to cover the engine's reads: declared exact, or found total by Lean
from the statement (counts: `formalization_map.md`); deriving totality raised the credited count, and most
undeclared read claims do assume something of their inputs ([log](findings_log.md#2026-11-15--totality-is-derived-from-the-lean-statement-most-undeclared-read-claims-are-not-total), [drop](findings_log.md#2026-11-12--engine-credit-counts-only-claims-shown-to-cover-the-engines-reads-undeclared-bounds-no-longer-count)).

LayerNorm's backward was read as attained through an RMS claim that does not cover centring; it now reads its own,
and every norm backward's attainment is conditional on its stated share ([log](findings_log.md#2026-11-11--layernorms-backward-was-read-as-attained-through-an-rms-claim-that-does-not-cover-centring)).

Over growing heads the exponents read head averages, which converge; maxima over heads grow polylogarithmically
(`head-averaged scores`, [log](findings_log.md#2026-11-10--uniform-head-scores-are-refuted-as-stated-head-averages-converge-maxima-over-heads-grow-polylogarithmically)).

The norm backward is conditional on its stated share at init everywhere (basis: `{kind}_norm_backward`, not the 1/n
init constant): init parities are no exact flip symmetry through contractions, and three per-graph certificates built on them were broken ([log](findings_log.md#2026-11-11--the-norm-backward-is-conditional-at-init-parity-certificates-are-unsound-through-contractions)).

Optimizer state and step sizing are separate: normalising Q / RMS(Q) keeps v at the gradient-square scale (a statistic
over a fan: its sum or mean, eps inside it where damped there; no event rates for a block or an eps floor, and a lookup's batch law open), and rank-one bounds compare total update gain over one executed use, refused across a damping-regime change ([log](findings_log.md#2026-11-09--executed-optimizer-state-survives-step-normalisation-rank-bounds-read-gain-rules)).
A residual block's grown map near identity needs one K/L bound on the full Jacobian change (init factors, update
operators, the sandwiched gate change) over all depths; a 1/L update-gain budget does not give it (tanh counterexample),
a first-layer budget 1/(L√h) is sufficient, not necessary. A tested gain bounds the operator always for aligned and
flat updates (given their counted rank, a premise); for sign ones iff
criterion (E) (t = O(P_*), t = O(fan_out)), for independent ones (in probability) iff fan_in = O(fan_out)
([log](findings_log.md#2026-11-10--the-grown-map-near-identity-is-not-given-by-tested-update-gains)).
Entry-based rank discharge is removed: fresh entry exponents do not certify cached preconditioners on later gradients
([review finding](findings_log.md#2026-11-12--cached-gram-roots-refute-entry-based-rank-discharge)); flat steps retain rank and spectrum premises.
The square exact-polar operator bound survives every rank and history; only its explicit primitive/composition
certificates omit rank from the operator reading, leaving coefficient/attainment conditions stated
([log](findings_log.md#2026-11-12--exact-polar-has-a-rank-independent-operator-bound)).

Measured slopes at small sizes sit off the engine's exponents by more than their seed-set band, gated at offsets recorded on held-out seed sets or as strict expected misses ([findings log](findings_log.md#2026-11-06--measured-slopes-sit-off-their-exponents-at-small-sizes-beyond-the-seed-set-band)). SGD W_r's 0.47 against the engine's 1.0 is not finite-size: a worst-case bound W_r does not attain (embed does).

An EMA of gap (B/D)^a (a ≤ 1) sets lr ∝ (B/D)^((1+a)/2) for sign-like readouts (measured −0.785 vs −3/4 at a = 1/2; the finite-K excess is attributed to finite memory, [log](findings_log.md#2026-11-06--signs-k0--512-excess-is-attributed-to-finite-memory-fixed-lion)), (B/D)^1/2 for a normalised linear one (Adam), B^1/2 (B/D)^(1/2+a) for heavy ball; Lion's class follows its readout ([log](findings_log.md#2026-11-06--an-ema-clock-between-fixed-and-slow-sets-the-lr-through-its-accumulated-covariance-lions-β1-decides-its-class)).

SCG (arXiv 2603.21191) agrees with the engine's slow class on lr·wd ∝ 1/steps and fixed wd (at its fixed-memory point Lion now derives (B/D)^1/2 under stated certificates, as A10 measured); its momentum clock B·D^-2/3 is a worst-case-bound choice for a fixed problem, the engine's slow B/D a trajectory-matching one; on frozen quadratics the engine's clock is consistent with the measured optimum in its weak-force family (B = 1) and neither is in a fixed problem (≈ B^1/2 K^-1/2 at B = 1, T^0.18 on the paper's BS ∝ T^2/3 ray), with Lion's estimator bias measured ([findings log](findings_log.md#2026-11-05--scgs-batch-rules-against-the-engine-decay-and-lr-powers-agree-the-momentum-clock-does-not)).

The theory fuzzer's engine findings (2026-11-04) are fixed or stated (task 77;
[log](findings_log.md#2026-11-07--fuzzer-c1--c2-a-loss-over-a-scaled-dim-is-not-θ1-per-coordinate-a-traces-example-sets-the-rank));
of the fixed-memory batch rules only quintic Muon's remains open (Lion, sign, `Dual`, exact-polar Muon derive under
stated certificates) ([findings
log](findings_log.md#2026-11-04--the-theory-fuzzer-finds-two-coefficient-bugs-an-unchecked-batch-rule-and-a-validator-artefact)).

One exponent per fused parameter is maximal for every slice only where an exchange reconciles them (fused qkv with
an output projection); otherwise a slice below its maximum is reported, and Muon / Shampoo over unequal slices are
bracketed, not derived. A fused parameter's one Adam eps is its smallest slice reading, so a slice the exchange moves
above it (fused qkv's v, above q / k) is damped less, relative to its gradient, than as its own tensor. Fused qkv's
rules are the separate ones moved along the v / out gauge: exactly under SGD and Lion, under Adam but for that eps,
under Muon / Shampoo only given `parts.ROW_BLOCK_SPECTRA`. The delta rule's v is a q↔v gauge point; its erasure is
derived Θ(1); its memory is min(sequence, decay horizon, erasure horizon ~ dk); an erasing scan whose memory grows is refused (its change rules
fail conformance). One-step changes along a sequence tied to width fall ~0.4 below the engine even at fixed memory, not
by Adam's ε (open); at fixed sequence it does not reach the GDN / KDA width demo beyond KDA's decay chain, whose
fixed-rank gate agrees with the limit once ε sits at its run's smallest gradient (`solve.size_eps`). Fixed-rank keys'
erasure horizon is r/h, not dk/h, but that explains neither miss (the control does not erase; KDA's dk is fixed).
Trained delta-rule memory is read aligned only as a stated upper bound over a growing memory (P53). A tied head's n^-1
in the final norm gain is a placement lint reports; derivations follow a structural op order, and a tie only the
operand walk ranks is split at its exchange's midpoint, or stated where no rescaling relates the orders. A
value-mapped parameter keeps its traced constant. BatchNorm's batch rules hold at leading order in B (stated).
(findings log 2026-11-15 'Fixed-rank keys' erasure horizon...'; 2026-11-06 'A scan's memory is min(sequence, ...', 'One-step changes along a sequence tied to width...'; 2026-11-04 'A fused projection's one exponent...', 'The delta rule's readout-like v...', 'A tied head's n^-1...', 'A parameter read through a value map...', 'BatchNorm's batch rules...'; 2026-11-05 'An exchange tie is split at its midpoint...').

Seed noise in the gates' cross-width contrasts is cut mostly by the data stream the registered design already shares;
nested init gives no gate-level gain ([findings log](findings_log.md#2026-11-07--coupled-widths-the-shared-data-stream-gives-most-of-the-seed-noise-cut-nesting-gives-no-gate-level-gain)). Gate 1a.1's exact two-cone null and an exactly covering count need, as registered, Llama 46 + 66 seeds and DeepSeek 55920 + 6758 (one near-boundary row, Engine keymask_1, sets DeepSeek's pilot). Gate 2.1 is valid under any
divergence; its local estimand keeps power where runs diverge (0.95 at 31–58 seeds) ([findings log](findings_log.md#2026-11-09--exact-gate-nulls-the-two-cone-lack-of-fit-halves-deepseeks-gate-1a1-seeds-llamas-count-is-set-by-its-pilot-the-divergence-valid-drift-gate-is-valid-but-powerless-under-divergence-at-16-seeds)).

Slow-memory SGD (heavy ball) needs lr B^2 D^-3/2: its undamped sum carries a 1/(1 - beta1) = D/B gain. Precision
effects are exponent crossings of format constants; their sizes need the caller's base values ([findings log](findings_log.md#2026-10-27--low-precision-update-stagnation-follows-the-stall-law)).

A matrix whose fan-out grows faster than its fan-in along one axis and slower along another has the coupled init
min(fan_in^-1/2, fan_out^1/2 / fan_in), derived as an envelope. Zero-init writes into a stream whose start vanishes at
init are bounded at the start's trained scale for steps not growing with the gradient (ray-checked for Adam and Muon;
SGD keeps the init), stated to hold above a crossover width: w_base (init / aligned change)^2 from base constants, 135
at HDiT's check settings, reached only at 512 because the aligned change shrinks below it; above it merge / split fit
flat but three outer and middle writers grow with width (findings 2026-11-02). HDiT's four-axis CPU transfer passes no gate on a noisy proxy; above
it the optimum holds along width_outer and drifts like SP's along width_mid (findings 2026-11-01; judged by the withdrawn range rule, task 84, not re-judged: the runs are not in the repo).

At a frozen parameter with iid Gaussian innovations, weak force f/s = φ/√K and eps co-scaled with the noise, Adam's
batch / duration exponents in all three memory classes equal `sde.schedule`'s (Lean, Θ only; explicit bounds for K ≥ φ²:
drift positive from K ≈ 2.4·10⁴ at φ = 1 (1.4·10⁵ at φ = 0.1), diffusion from 1.4·10⁷ (1.7·10⁵); β-clock exponents and the
moving-parameter limit not derived); the offset is zero for independent sign-symmetric laws. Var M_K = K + (π²/6 +
o(1))/(1−β1) with bias correction (paper; D3 open in Lean). The executed Muon susceptibility is indefinite near a
bad-spectrum matrix ray (2x2 sign change at condition number ≈ 1e4), so fixed-memory Muon's rule stays underived
([findings_log](findings_log.md#2026-10-31--adams-batch--duration-exponents-under-gaussian-innovations-fixed-memory-muons-susceptibility-changes-sign)).
The sign change is the quintic's: it is not monotone, the exact polar factor (an `Orthogonal` option) is
([monotone](findings_log.md#2026-11-06--the-shipped-quintic-newton-schulz-is-not-monotone-the-exact-polar-factor-is)).

The Lean master theorems hold almost surely (O(n⁻²)) and at an n^-1/2 rate ([a.s.](findings_log.md#2026-10-31--the-master-theorem-holds-almost-surely-in-probability-rank-stability-is-strictly-weaker-than-yangs), [rates](findings_log.md#2026-10-31--proved-finite-width-rates-certify-the-n-12-exponent-not-a-usable-width-beyond-the-first-layers)), but
proved usable widths exist only for init chains and residual MLPs (`min_width`; [usable](findings_log.md#2026-11-01--usable-proved-widths-come-from-coupling-the-executed-program-to-its-limit-not-from-the-general-master-theorem)), and relu training has no
n^-1/2 rate from `KinksOK` alone ([relu](findings_log.md#2026-11-01--kinksok-alone-gives-no-n-12-rate-for-relu-programs-a-margin-condition-does)). Hidden-matrix limits are init-law universal, vector-like parameters are not
([universality](findings_log.md#2026-10-31--hidden-matrices-are-universal-vector-like-parameters-are-not)). x* is the lexicographic maximum of the executed stable set at every depth, not the shipped lr
([lexicographic](findings_log.md#2026-11-01--the-lexicographic-maximum-does-not-transfer-to-the-shipped-lr)); at α = 1 one trained step forgets the hidden init weights ([forgets](findings_log.md#2026-11-01--at-α--1-one-trained-step-forgets-the-hidden-init-weights-on-joint-widthdepth-rays)).

Broadcast parameter gradients use a per-use exact-zero mean when an axis-compatible loss invariance makes that use
invisible and otherwise a stated, user-overridable Theta(1) loss/data mean; deriving generic nonzero means from loss
contracts remains open.
At fixed LoRA rank, under the displayed fixed-gradient update formulas, the first zero-init adapter-output change is proportional to a squared-norm pushforward of independent Gaussian row projections ([findings log](findings_log.md#2026-10-22--correction-the-lora-law-is-only-identified-as-a-squared-norm-pushforward)).
For decoupled MLA, paired contracted feature concatenations derive sqrt(eta) for the per-head NoPE query and key, eta
for the per-head RoPE query, and no action for the shared RoPE key ([finding](findings_log.md#2026-10-22--qk-clip-decomposes-paired-contracted-concatenations)).


The coherent (LLN) reading of an average over a growing count (attention, MLA's fixed-size kv latent along seq,
pool, delta rule, a zero-query depth read) rests on cross-position moments. For the delta rule with independent
random maps, E[(q·k_s)v_s] = 0; coherence comes from the across-position fourth moment ~ n C_sr². Where that
contribution does not vanish with the count, a normalised average is Θ(1) in it and an unnormalised sum gains it
(the Cauchy–Schwarz upper bound, as
executed; its constant refuses). Over a growing d, or a fixed-size input behind a growing map, lineage sees no meeting:
missed, off along seq once T ≫ d ([findings_log](findings_log.md#2026-11-03--an-average-over-a-growing-count-whose-operands-meet-is-a-coherent-sum)).
For the delta rule, keys and values reading one graph input meet across positions through its Gram
(w^T (C∘C) w ≥ (Σw)²/rank), read coherent where lineage records the meeting; detecting it through only growing inputs
remains open. A self-query's own score
is aligned in the backward too ([findings_log](findings_log.md#2026-11-07--a-delta-rules-keys-and-values-of-one-input-meet-across-positions-a-self-querys-own-score-is-aligned)).
Softmax pooling's values and Θ(1) logits of one input are read coherent. Attention over one normed input of fresh
Gaussian maps reads its score-value covariance (P36), conditional on lambda <= s_0 and head_dim > 32 s_0 eventually
(`Gaussian score moment regime`, stated, not checked from exponents): E o²/E v² ≍ m + λP; a lookup gives o ~ max(T^-β/2, sqrt(π),
sd(z)·P^½) v, exponents only; β is a stated data law, P^½ derived over a fixed dense input or a normed lookup
(max(vocab^-½, d^-½): Θ(1) over a fixed vocabulary), the 2026-11-08 issues vanish there
and stay where P is not derived. P is over the coordinates the maps contract, q, k, v at corresponding positions,
certified only where every op from the input declares an exact carry (`Primitive.overlap_carry`): only toy graphs
(`attention_block`, test builders) certify; every zoo transformer, frontier replica and corpus model refuses.
Asymptotic along a ray: below the crossover along seq measurement falls under the read; joint-ray paired differences
to the control are uncalibrated (finite-window null and operating-point rejection rates not derived); these
measurements refuse both agreement and separation gates; an exact executed check (weight designs, designed lookups,
linearised about zero scores) gates the vocab ~ d and ~ d² reads instead
([findings_log](findings_log.md#2026-11-10--attention-reads-its-score-value-covariance-m--lambda-p-exponents-only),
[review](findings_log.md#2026-11-11--the-p36-overlap-per-contracted-gram-at-corresponding-positions-one-joint-read-unresolved),
[vocab](findings_log.md#2026-11-11--a-lookups-overlap-is-maxvocab-12-d-12-a-fixed-vocabulary-keeps-the-values-scale)).

A tied head's init logits carry a derived own-row term, d / V of their mean square; its coherent exponent at a fixed V
holds only past d ~ V, below which the logits follow the CLT exponent ([findings_log](findings_log.md#2026-11-03--a-tied-heads-own-row-term-is-derived-its-coherent-exponent-holds-only-once-d--v)).
The own row is read at its derived fraction of the head's input (Gemma: n^-1/2, init logits r^-1/2 as the limit and
finite width); Gemma's embedding init n^-1 is set by `non_lazy`, not by the logits ([findings_log](findings_log.md#2026-11-08--a-tied-heads-own-fraction-fixes-gemmas-init-logits-its-embedding-init-is-set-by-non_lazy)).

Capture follows executed key masking and bounded-logit Sinkhorn. Delta-rule reads, routing, learned pooling and
products preserve a capture law only under the explicit joint-independence premise; otherwise they remain unknown.

For executed SiLU and exact GELU, the reflected Gaussian derivative bracket theorem is at least 1/16 for every real
shift coefficient. The shipped SiLU/SGD certificate covers eta in [1e-4, 10]; it does not certify every base learning
rate. The exact-GELU Adam certificate remains conditional on eta at most 1/4.
Base constants transfer across architectures only when each transferred value minimises the role-matched group's risk
functional, one global scalar repairs them only under a common rescale of every role's functional, the gauge cannot
change them on the entrywise degree-0 path, and an extra group on a role's output mode or an expert's exposure k/N
shifts that role's optimum by a predicted amount
([findings_log](findings_log.md#2026-10-22--base-constants-do-not-transfer-across-architectures-by-gauge-gates-and-exposure-break-even-the-one-scalar-form)).

Direct operand reads are classified from attained forward and change alternatives; mHC's Sinkhorn reads stay `unknown`
(neither vanishing nor attained; the defect's eps law holds only past a crossover the logits' law sets, findings
2026-11-19): the copied-stream gradient is a contracting defect eps C rho^(K-1) (proved in ℓ1 over
the logits, C n-free: claims.SINKHORN_COLUMN_SENSITIVITY), exactly zero only at `eps = 0`. At fixed matrix size and iteration count it is bounded by eps times the cotangent (no contraction needed), so
a depth-transferred eps ~ L^-1 reads as `eps = 0`; a width-constant eps keeps the gradient scale unless the iteration
growth is declared
([findings_log](findings_log.md#2026-11-06--mhc-depth-rules-match-p21-mixing-only-gradients-are-upper-bounds-sinkhorn-ε-reads-at-depth-scale); [findings_log](findings_log.md#2026-10-23--sinkhorns-copied-stream-cotangent-is-a-contracting-defect-exact-zero-only-at-epsilon-zero); [findings_log](findings_log.md#2026-10-16--mhc-sinkhorn-reads-are-unknown-under-the-copy-deviation-rules)).

mHC's depth rules agree with gpt-6-pro p21. Parameters whose every path to the loss enters the Sinkhorn mixing act on
the output only through its sums' defects (measured ~L^-0.93): their gradient is an upper bound, so their SGD lr and ε
are bounds, stated on their rules. The Sinkhorn leak is ~ε per block near double stochasticity (loss ≤ 4e^(8H)·L·ε)
([findings_log](findings_log.md#2026-11-06--mhc-depth-rules-match-p21-mixing-only-gradients-are-upper-bounds-sinkhorn-ε-reads-at-depth-scale)).

A fixed sliding-window attention mask scales by the number of unmasked keys per query, not the stored key extent; fixed
masks without a derivable visibility law reject (todo P0.7.6 item 5). First-step constants read the visible-key matrix
of a single-part fixed mask and zero key / value / query positions as constant keys and zero rows, on the stated score-row
law (`softmax.SCORE_ROWS`: exact given its fixed-seed 20000-draw moment tables; key-centring exact for equicorrelated keys
only; rows seeing constant and correlated keys reject). Plain forward `predict` reads zero positions as Gaussian keys.
Executed, the query and key gradients' position covariances are the rows' second moments, not the query-axis loss kernel.
A pool's first step reads its blocks as softmax rows (gains within 0.95–1.09 of execution on independent value and
logit inputs).
Every auxiliary first-step statistic inherits its tensor's position extent; the loss/query length is not a default for
source-axis offset, interpolation, normalization, or exact-zero paths. Open (todo P0.10.3; numbers and pins in the log):
the query side on correlated operands at random scores; W_q's RMS is low, W_v's falls with T and W_k's is high (1.21);
T = 16's W_v and W_q within-sequence kernels are 15% and 20% off the 10% budget; W_q's, W_k's and W_v's between-sequence
parts at a skewed law or i.i.d. targets, predicted zero, are 0.46-1.46% of the kernel where pinned as not consistent with zero; the
key slot's gradient (midway between the shipped 0.81 and the Gaussian-key 1.15 (z -0.9): the zero-slot rule is not
confirmed at T = 4; its effects on W_k's RMS and on W_k's and W_v's step coherence unresolved, W_v's nearer the
Gaussian-key reading); the mask's effect on W_v's step coherence and on W_q's RMS over eight windowed keys, and the
query gradient's cross-row correlation on unmasked keys at i.i.d. targets, are unresolved (each rule states so where
it fires). W_q's step coherence on fully visible rows reads none of the rows' equicorrelation: no mutant of it
differs. The 10% / 20% budgets lack a derived error bound (earlier attention-mask entries in the log).

Feature means and sums are fixed linear maps with fan-in equal to the product of reduced feature extents. Under the
coordinate-independence reading, a mean's forward scale is fan-in^-1/2 and its per-coordinate VJP is fan-in^-1; a
sum's are fan-in^1/2 and one. `keepdim` changes only the physical size-one axes.

Under Muon or HyperP, the per-axis product on experts = width gave a vanishing all-row logit RMS because it lacked
the selected-row factor sqrt(N / k) (`SELECTED_RMS`, findings 2026-11-19).
At the joint-ray init a finite-width shipped-path measurement leaves both Adam and Muon consistent
with their shuffled-alignment nulls (the init reading of the score-gradient sum), resolved from the aligned training
reading ([log](findings_log.md#2026-11-04--the-router-score-sum-is-consistent-with-its-null-under-muon-at-the-joint-ray-init)).

Padding and nearest interpolation change coordinate provenance: they are spatial transforms, not value-preserving
reshapes. Their fixed coordinate maps have exact Tensor Programs semantics; moment, first-step and TP fluctuation
rules remain open and reject explicitly.

The TP limit computes smooth-map coefficients with exact Taylor jets through degree 12, at a cost exponential
in the degree; denser general maps reject explicitly. For fixed-output norms, it expands every radial-VJP combination retained in `WINDOW` and retains every
epsilon radial term exactly at the order given by its series exponents. The crossover of the leading radial and ordinary
monomials is a diagnostic (the minimum over slices), not a deletion rule. Growing-dimension L2 and other zero means
parity cannot prove remain on the executed or null-tested paths.

TP fluctuation after step 0 (trained reader) is unproved: [log](findings_log.md#2026-11-07--p24-triage-engine-readouts-are-p24s-k--0-case-the-tp-limits-trained-step-fluctuation-is-now-stated).
p29–p35 triage: the TP limit's loss seed and per-matrix parity are silently wrong (open, fix in #173); further
statement fixes are pending in #160/#162/#163 ([log](findings_log.md#2026-11-11--p29p35-triage-two-silent-tp-bugs-the-rest-stated-assumption-fixes)).

Expert granularity changes routed input initialization by g^-1/2 and routed output
initialization by g^1/2, where g is expert granularity; RoPE changes no exponent. Corrected replicas' derived rows are
recorded, while preregistered rows remain unchanged.

The α = ½ trained-transformer theorem is conditional on prefix and own-channel bounds that remain unproved for
gradient histories. Measurements through depth 128 are consistent with both bounds below but are finite-range evidence, not a depth-uniform
result; the formal
witness establishes only a conditional bound and nonzero parameter steps, not positive transformer-stream displacement. For
the pre-norm MLP stack the init-map prefix constant stays ≤ 1.2 (seed means) through depth 512, also finite-range
evidence (findings 2026-10-31).

Post-filter transfer is conditional on user-stated stationary mean-response and integrated-covariance scalings;
centring alone supplies neither, and missing or incompatible matching data are undetermined. Scalar sign with Gaussian
innovations proves the response exponents for $0\leq\kappa<1$; RMS and matrix maps remain unresolved, so this instance
does not establish a rule from degree-zero homogeneity. For a normaliser after a filter with
$1-\mu\asymp h^\kappa$, conditional algebra gives lr $h^{(1+\kappa)/2}$ and coupled decay
$h^{(1-\kappa)/2}$ when those response exponents hold. The product limit
needed to select a decoupled-decay exponent over $D=B/h$ updates is open. The general nonlinear
response scaling, functional limit, and corrector remain unproved. When fixed damping dominates, its response and
covariance scalings are distinct inputs to the same
matching equations; co-scaled response data do not determine them.

Two-moment dominance follows from the mean-gradient and token-noise monomials only after their positive relative
constant is stated at the base point. Different exponents without that statement are undetermined; stated axis ranges
then decide dominance or expose a crossover.

Normalised updates are diagnosed by their actual-transform response, with all uses summed before the transform and
an explicit conditional-state average that retains intercepts. Covariance overlap is only a conditionally Gaussian
special case (with factor `2/pi` for a sign step at zero epsilon); for activated coordinates it errs in both
directions and in sign. Tested-use noncancellation holds in root second moment and with fixed probability, not per
draw (2026-11-10).

Every component whose state a composite advances with shared betas must use the same memory class; incompatible
compositions are errors rather than a clock inferred from only one component.

Envelope algebra and comparisons are exact over nonnegative scaling rays. A polynomial bound for a fixed number of
axes is argued, not proved. Coupled rules use verified regional atlases for encoded fixed-support components when
exploration completes; exact and sampled components compose per variable. Budget exhaustion, support changes, and
unrepresentable maps retain distinct sampled diagnostics. A residual stream's least fixed point, change and gradient
alike, is solved exactly where `fixpoint`'s rule decides it; it can jump inside the cone (a block gain crossing 1 at
n = L), which is refused for a derivation's own streams and read at a checked pre-fixed point for a built share (an
upper bound, `built shares bounded`; the per-axis product shipped before under-read it). A jump has no least scale
above it: its exact form is a value per cell of the ray cone, which no consumer carries yet.

Stacked optimizer transforms use each independent matrix block's geometry. Score clipping is per score coordinate
when those coordinates retain independent parameter slices through reshapes, but not when an expand copies one slice.

Scale-aware damping makes zero-init adapter steps eps-dominated rather than sign-like. Sphere dynamics remain
explicitly unsupported by the TP limit.

Four-step attention and MLP residual changes of the pre-norm transformer (Adam) have depth order zero, as the engine
predicts. The earlier negative slopes were a TP particle artifact (`Trace.fill`) plus the layer average's position
factor ([log](findings_log.md#2026-10-13--four-step-tp-depth-slopes-were-a-particle-artifact-and-a-layer-average-transient)).
The 2026-10-05 frontier-replica table is stale. The trace fix of 2026-10-08 and engine-scale Adam ε add K3 TP-smaller
rows: a fixed norm ε the limit resolves and the engine assumed away (now a per-row crossover, held at its derived scale by the reference limit), plus 14 first-step Adam-ε
rows ([log](findings_log.md#2026-10-14--k3s-step-0-tp-rows-are-a-fixed-norm-eps-the-limits-eps-handling-hinges-on-a-tolerance)).
Step-0 forward rows are judged against the init-time forward (`onset.init_forward`: zero-init parameters, untrained ones included, at zero); "bound" rows remain only where its zeta limit refuses ([log](findings_log.md#2026-11-06--step-0-forward-rows-are-judged-against-the-init-time-forward)).
A scalar gate's training-built common part is nonzero but below the limit's 32-particle floor (0.04 sd at width 16; resolved at 1024): stated per parameter, such rows are open "nondegeneracy" rows; the q/k-norm gains' mean is attained under SGD and not shown either way under Adam up to r = 64 (a candidate eps fault); the stated training-built means are now upper bounds ([log](findings_log.md#2026-11-07--the-qk-norm-gains-common-part-is-attained-under-sgd-not-shown-under-adam)).
A fixed offset (ALiBi) or scalar scale between the scores and the softmax passes a key bias's key-constant shift (completep's b_k frozen, as the TP limit shows; CompleteP's lr for it is a recorded disagreement); a scale by a position-varying table no longer passes a position shift ([log](findings_log.md#2026-11-10--a-fixed-offset-or-scalar-scale-on-the-scores-kept-the-key-bias-live)). GQA's key repetition (`expand`) passes it too ([log](findings_log.md#2026-11-29--gqas-repeated-keys-kept-the-key-bias-live-a-later-first-step-lost-its-grown-part-the-fuzz-referee-judged-unnulled-rows)).
The TP limit's series window is per coordinate, so a coordinate zero at the top order keeps its leading terms; no verdict changed ([log](findings_log.md#2026-11-10--the-series-window-is-per-coordinate-a-coordinate-zero-at-the-top-order-keeps-its-own-leading-terms)).
The TP limit reads dims per index space (`spaces.split`), not per name: spaces come from each primitive's positional axis links (`Primitive.axis_links`) ([log](findings_log.md#2026-11-07--the-tp-limit-reads-dims-per-index-space-not-per-name)).
A sharp feature softmax's change factor under its logits' own step agrees along the width and on the (width, experts) ray with a conditional model whose cotangent premise a cross-entropy readout breaks (an empirical comparison, no gate); the whole step's gap is unexplained ([log](findings_log.md#2026-12-01--a-sharp-softmaxs-own-step-change-factor-agrees-with-a-conditional-model-along-the-width)).
Onset's upper reading is the interval recurrence: each rule read at the corners of its falling inputs' [init order, upper order] box (the two-bracket reading under-read by n^1/2, Model C) ([log](findings_log.md#2026-12-09--the-two-bracket-upper-reading-was-unsound-now-the-interval-recurrence)). A box read states its premises (init attainment, no cancellation, corner peak); a box no stream solve gets through is dropped under `NORMALISER_ATTAINED`; a falling step's cap is an upper reading; no release coefficient changed ([log](findings_log.md#2026-12-10--the-interval-reads-premise-splits-corners-reach-forward-changes-and-earliest-layers)). A one-source depth read's query takes no step and is held at init ([log](findings_log.md#2026-11-07--a-one-source-depth-reads-query-takes-no-step-the-engine-reads-it-nonzero)). In the staircase class the box's peak reaches no coefficient; the box stays for the run's upper readers, which need it (Model C under Adam, n^1/2), and its lower edge's premises stay on eps ([log](findings_log.md#2026-12-12--in-the-staircase-class-the-boxs-peak-is-read-by-the-runs-upper-readers-not-by-its-coefficients)).
A degree-0 step (a gradient filter over the root of a running second moment) is refused exactly where the core proves its Cauchy-Schwarz constant infinite, for every transform: Adam at b1^2 >= b2, AdEMAMix at beta3^2 >= beta2 (the paper's defaults included) ([log](findings_log.md#2026-12-13--one-step-bound-decides-every-degree-0-optimizer-step)); Shampoo at total exponent e != 1/2 at b1 >= b2^min(e, 1/2) ([log](findings_log.md#2026-12-13--shampoos-and-ademamixs-beta-domains)).
A box's lower corner rises to the input's attained change behind a structural filter (no dense input or growing ids upstream) and the stated update-input alignment: a readout norm's input moved to Θ(1) no longer reads its Jacobian at the init order; a fresh dense input keeps the init corner (Model C) ([log](findings_log.md#2026-12-12--the-interval-boxs-lower-corner-rises-to-the-attained-change-where-the-rows-recur)).
F11's hyper-connection deficit is an init copy deviation (r^-1/2) the transient orders read as trained, open ([log](findings_log.md#2026-11-06--hyper-connections-under-muon-f11-an-init-copy-deviation-the-transient-orders-read-as-trained)).
The engine reads a feature reduction's coherence for all summed dims at once: a copied centred sum is LLN (n^0, truth n^-1/2) ([log](findings_log.md#2026-11-06--a-feature-reductions-coherence-is-per-summed-dim-the-engine-reads-it-for-all-of-them)).
Normalised top-1 routing (k fixed at 1) gives the router an exactly zero gradient for any expert count: it is now held at its init like a frozen parameter (as is any parameter no gradient reaches, e.g. gpt's key biases); a reference k = 1 is an issue, refused where k is fixed on some axis; the zoo's `topk_moe` had this dead router and now uses unnormalised gates ([log](findings_log.md#2026-11-06--normalised-top-1-routing-gives-the-router-no-gradient-the-zoos-top-k-moe-had-a-dead-router)).
Onset reads step k at theta_(k-1)'s forward (a zero-init parameter zero at step 1 as its limit), not the grown one ([log](findings_log.md#2026-11-06--onset-read-every-step-at-the-grown-forward-a-zero-init-parameter-is-zero-at-step-1)).
Onset over-predicts layer 0's step-1 attention-score change (r^0 vs TP n^-1/2) but not layer 1's; no derived condition isolates it, so the aligned upper reading stays ([log](findings_log.md#2026-11-06--onsets-step-1-attention-score-change-a-layer-0-deficit-no-derived-condition-isolates)).
Validation reads a first-step change downstream of an activation sum whose gradient is below its steady order as an upper bound floored at the independent reading, and each own change at its step-1 update ([log](findings_log.md#2026-11-25--the-fuzzers-attention-score-misses-were-the-first-step-compared-with-trained-readings)).
Replica runs report `Trace.fill`, but no bound yet connects it to verdict error
([log](findings_log.md#2026-10-22--norm-epsilon-is-exact-frontier-fill-remains-diagnostic)).
Axis-dependent op multipliers marked as imposed constrain the maximum over the marked input's forward alternatives.
Subdominant initialization exponents remain free, while an alternative that raises the maximum rejects. A norm's
change is min(relative, saturated), solved exactly. A normalised residual with imposed α = ½ derives a
depth-independent step (lr L^−½), resting on a stated pathwise tangent operator-norm hypothesis
(`NORMALIZED_STREAM_TRANSPORT`, one clause along the interpolation, init included; its inverse branch RMS is that of the
floored normaliser ending each branch). Init transport is proved at fixed
width with numerical constants (width-uniformity up to n^o(1) is asymptotic and numerically useless); the trained case
is refuted as stated (findings 2026-11-18, P55) and open under separated inputs, its decoupling lemma refuted; the
first-step movement's fall in L is a finite-depth correction on a heuristic
width-first calculation (findings log 2026-10-29: init transport, trained transport, alpha-half drift).

The six-input batch construction has exact population first-step orthogonality; every-step cancellation remains a
conjecture, and the nonzero finite-width residual has no established rate ([log](findings_log.md#2026-10-12--batch-adam-cancellation-is-a-width-limit-prediction-not-a-finite-width-property)).
For `B = 1`, any `d` and one repeated input, the width-limit row moves at step t+1 on a positive-measure set iff
θ_t ≠ 0 ∨ (β₁ > 0 ∧ an earlier θ ≠ 0) (for β₂ > 0 or β₁ = 0; it fails for ReLU at β₂ = 0 < β₁) for linear-tail
(ReLU, SiLU, GELU) and bounded (tanh, sigmoid, any β₂) activations, and cumulatively (φ(Z_t) ≠ φ(Z_0)) iff some
θ_q ≠ 0, q < t (Lean; positivity only, from far-tail events; linear tails need β₂ > 0, ReLU, tanh/sigmoid (bounded
with an exponential tail) and clamped activations any β₂); the executed run's movements have positive limits exactly
under these conditions on θ* (SiLU/GELU, tanh/sigmoid; ReLU under bounded ℓ' and η/ε below a t-dependent threshold
(`lipSeq`), e.g. at t = 0 η < ε√d/(2M‖x‖₁): the ε-dominated regime, not typical η ≫ ε). The large-|v₀| route to
cumulative movement fails (Σ tailA can vanish); the proof uses the kink of the limit at v₀ = 0. For clamped
activations (relu6, hardsigmoid) cumulative movement holds for every hyperparameter, but on the limit row the per-step
iff can fail at large η for a prescribed θ (relu6 in Lean, hardsigmoid numerically; not shown realisable as θ* of a
loss) ([log](findings_log.md#2026-10-29--per-step-adam-feature-movement-is-not-guaranteed-for-clamped-activations)).
A generic batch criterion remains open.

The constant Adam gain lr rests on the gain step's attained magnitude, not cotangent alignment: proved at init for any
readout scale and for a fixed batch whose input span is spread, stated (`attained step magnitude`) for every damped
update its transform's own assumptions do not entail. Muon's capture does not entail it (capture is scale-free); its
rules A and B need the executed step to keep the Newton-Schulz row space, its flat branch (fan_in <= fan_out) does not.
Grafts onto a non-Newton-Schulz direction and manifold parameters state the uncertified capture and rest on attainment;
NorMuon and AdaMuon rest on it for their own post-moment eps. Attainment carries the damping floor
(`attained_damping_floor`). A step falling with the gradient (Shampoo2) is capped by its damping only under matched
memory (root refreshed every step, β₁ = 0 or β₂ > 0; onset Thm O10.1), at a constant large where eps is a guard
(`step falling with the gradient`); otherwise by its window's largest gradient over eps, which over-steps behind a
normaliser: default Shampoo2 (`every` = 10) is unsettled there.
Step-one entry attainment is tr(A B_x) > 0, not a nonzero gradient ([log](findings_log.md#2026-11-10--step-one-attainment-is-tra-b_x--0-not-a-nonzero-gradient-the-rank-window-is-non-strict)). Trained attainment reduces to a nonvanishing width limit, open. A CPU gain-only sweep's optimum settles from width 256 on
([log](findings_log.md#2026-10-29--gain-only-lr-transfer-across-width-cpu-short-horizon)). The reference-cotangent
premise fails for trained weights
([log](findings_log.md#2026-10-28--gain-lr-rests-on-attained-step-magnitude-not-cotangent-alignment)).

First-step coefficients reject reshape selections until sparse gradient moments are supported.
Injective fixed-entry feature selection has backward moment exponent equal to its output/input logical-size ratio;
duplicates, reconvergence and growing-position selection remain unsupported.

Frontend constant folding checks all positional and keyword dependencies; runtime-ID comparisons remain explicitly rejected.

PR #4 review corrections: TP depth ties share parameters and summed gradients; first-step constants explicitly reject depth ties pending joint gradient laws. The TP training limit supports constant dropout rates and fixed-batch per-example fading masks only for `-1/2 <= e < 0`, retaining their corrections through reverse mode; more-negative exponents and fading coordinate masks are unsupported. Probe-conditioned constants are validation diagnostics, and group constants use unprobed theory. Dense input moments default to a stated Gaussian law. Desiderata enforcement is all-or-nothing, with unmet requirements and coupled-ray fallbacks reported.

The dated log (`findings_log.md`) is the record; this section is what is currently believed, and how firmly.
Where a log entry disagrees with this summary, the newer of the two wins. **Scale note:** experiments before commit dc7c72e
(2026-10-01) ran with embeddings at RMS 1/sqrt(V), an executor bug since fixed. Results marked *pre-fix* need a rerun
before they are relied on.

**Established** (Lean proof, conformance tests, or 3 seeds):
- Under a normalised top-k route at fixed k, i.i.d. Gaussian logits and the score maps analysed (sqrt-softplus, exp,
  sigmoid), a router's gradient along the experts is its support factor times the selection's order-statistic factor
  (the selected logits climb the tail: phi' / phi, the normaliser, the weights' spread), checked over N = 4 .. 16 (below
  any power of N is the law's form, not checked asymptotically); its slope correction vanishes at low logit RMS (the
  factor itself need not). Quadrature on the shipped route against 128 seeds in four normalised cases, three score maps
  (the fourth is sqrt-softplus at a tenth of its logits); not yet an engine rule.
- A routed parameter's sign-update P_eff is its harmonic routed count 1/E[1/M] = Theta(1 + P k/N), router-dependent
  weights included (Lean E[1/M] and bounds; stated balance, independent selections and spread weights; executed-route
  slopes); along experts its lr's local exponent tends to −1/2 between the sign gain's onset and P k/N = 1, the
  coefficient keeping its limit ([log](findings_log.md#2026-12-22--a-routed-members-lr-along-experts-keeps-its-limit-the-moe-cases-027-is-a-located-crossover)),
  capped by the rank of a fixed span its inputs lie in ([log](findings_log.md#2026-12-08--a-routed-use-whose-inputs-lie-in-a-fixed-rank-span-takes-that-rank-as-its-p_eff-not-m)).
- A top-k step's re-selection part is √p times the swapped members' contrast, p ~ (step / margin)^β at the logits
  (Lean on the executed route; β stated, 1 for Gaussian margins; calibrated 6-seed checks). It sets the routed change
  along tokens (D^-1/4, not D^-1/2). Along width the engine's router (margin n^-1/2, step Θ(1)) re-selects a rising
  fraction, so the old "vanishing fraction" was false; whether the routed exponent 0 holds is not resolved at CPU widths
  32-256 (+0.085, preasymptotic). Boundary avoidance stays stated on every route: on a vanishing-margin ray with
  N - k >= 2 the tie was measured on the engine's own router (task 86's addendum, task 95), on p25's model.
  Structure alone certifies no refutation: after one step an uncontested cutoff survives with fixed values and
  sigmoid scores, a shared softmax denominator, a bias after raw scores with an auxiliary loss on those scores,
  or raw scores with that auxiliary loss (2026-11-06, 2026-11-10).
- A routed matrix use's members' own changes add as √k (member-private input), not aligned; at init the weights' change
  splits along the output gradient (aligned, D^-1/2) and off it (√k), a crossover near k ~ D (2026-10-31); its
  centred moments are proved, and the centering lowers the off part by (k − 1)/k in mean square (2026-11-04).
- Along MoE granularity on normalised routes the routed sum's coherence (sqrt(k) or aligned) moves no coefficient; on
  unnormalised ones it moved W_down's lr (34 of 784 derivations). The members' own changes times the weights' changes
  correlate across members by ρ, derived in three regimes (P106, P107, P117; the wide-μP and trained limits at P = 1):
  gain k attained with a trained stream as members grow and under μP rates at fixed k as D, F → ∞ with F/D fixed
  (ρ → K/(K+J)·T_V > 0);
  √k with a frozen stream as members grow (count → 1 + C) and with equal steps at fixed F (ρ = c(F)/D); neither under
  normalised scores (ρ < 0 possible); c₁ has either sign. Derived for one sign step, η → 0. The fitted
  1/16 is retracted; aligned ρ = 1 stays the upper bound (2026-11-12, 2026-11-15, 2026-11-16).
- The training-reading routed change along g (−0.46, recorded −0.32) is the members' √k term below a base-constant
  crossover with the weights' term, which itself is below its aligned reading (alignment unattained on random labels);
  no exponent bug, neither cause recorded (2026-11-15).
- A derivation drops finite-width terms its claims contain (`Derivation.crossovers`, 2026-11-03); a dropped term lowers
  or raises a row by the sign with which its rule reads the claim, derived per row by probing (2026-11-04). Nearly
  every reached row is a tie of a claim-free and a claim-reading path, so its RMS² is a polynomial in the paths' claim
  factor with a Gram matrix the initialization does not determine (gpt-6-pro P18, unverified): the engine derives no
  weights, and gate 1a.1 fits RMS² to the order its widths identify, at least the second (2026-11-06).
  Proved for two executed `Ops.hyperUpdate` stacks: their difference's RMS is at most Σ_k RMS(V_k) over its
  feedback-pass parts, equal on a common ray (the z = 1 point of an expansion in a pass marker z, not identified
  with the paths' claim factor) (2026-11-06).
- Growing position sums and means without trainable parameters use their stated CLT initialisation scales; graphs with reachable
  trainable parameters on either side still reject: the position lineage (`counts.position_counts`) does not derive a
  growing reduction's count (a pairwise input's keys or its positions) nor a downstream weight's P_eff.
- Open: a pool's logit weights at init read 0 along compression, measure +0.24 / +0.29 (centred per block: init noise,
  +1/2 asymptotically, as its biases); pooled-KV attention's W_z reads -1, measures -0.21 (pre-existing on master).
- Growing position indexing rejects pending sparse backward rules; one coordinate of a growing feature axis (unbind,
  `x[..., k]`) is refused: its parameter row is a readout the per-tensor rules cannot single out (2026-11-06).
- Base-build graph equality does not validate width-dependent selectors; tuple slicing checks arguments across builds.
  Batch-position RMS/LayerNorm execution preserves multidimensional feature axes and gains, with explicit channel
  placement for BatchNorm. L2 over a batch or position axis reads that axis's count at the run's shape.
- **Damped first steps** (2026-10-12, `damping`): for the measured attention and qk-norm parameters/configurations, a
  retained lower-order gradient shrinks the first step according to the transform's below-damping degree. Since
  2026-11-15 ε sits at the run's smallest gradient (`solve.size_eps`), so this holds only for steps growing with the
  gradient (SGD-like) and where `eps-damped onset` is stated. The 12--36-step
  attention crossover is measured, not predicted from exponents. The base-eps-1 `unit_scores` results recorded on 2026-10-09 and
  2026-10-10 are eps-dominated linear-regime evidence for those checked rows, not validations of normalized Adam or a
  claim about every Adam parameter. Momentum non-cancellation is explicit. Built-gradient exponents are conditional on
  the reported `BUILT_DERIVATIVE_ORDER` generic-operating-point assumption; a structurally vanishing primitive makes the
  result undetermined. Not explained: PR #5's damped mHC recovery. The tied-head qk-norm gains are not damped
  asymptotically: a Stein term through ln_f gives an r^0 init gradient the INIT reading misses (2026-10-25).
- **Engine exponents match the real computation.**
  - Contraction premises describe the shipped numeric path: an ideal strict bound is unresolved when float execution
    can attain one, and value-preserving primitive rules carry established bounds without changing them.
  - Conformance holds for the MLP (within 0.15 over 16x width; Adam / SGD / Muon), the modern transformer along width
    and depth, and attention's sequence-length gradients.
  - Every frontier primitive has a conformance case. A depth stack is read as its state (start + entries, a residual
    stream with factor 1; a zero-query read is that over n): Block AttnRes takes its pre-norm twin's coefficients, and
    its depth case passes with only the executor's entries-for-state deviation; its push's summed change is unseen
    there (the embedding's change hides it). A norm after each read cancels the read's 1/l, so every entry, the earliest
    included, gets the representative's gradient (L^0 at init, measured flat). Each block is also evaluated at its
    earliest layer (`solve.earliest_layer`): there only the queries read differently (one block's writes over O(1)
    sources), and their eps is sized there; without a norm block 1's maps leave O(1) (reported). Random queries are
    stated (`RANDOM_QUERY`).
    A query's gradient is its read's adjoint (weight × g × the sources' sum, no count over the sources): the state
    where the loss sees the read's scale, the writes' depth sum behind a norm, which projects out the start
    (`STATE_DIRECTION`); at init the keys act on their own transpose's product, CLT below a width's worth of
    sources and the keys' mean term past it (`ORTHOGONAL_KEYS`, a "param" crossover). Findings log 2026-11-19,
    2026-11-23.
  - Conformance gates each slope at a named allowance plus k standard errors (Student-t at 99.7%, every detector
    asserting power ≥ 0.99; three SEs from four seed sets was a 94% band), and most named opt-outs were seed noise. Under held
    selections the MoE cases' re-selection switching is absent, so far-seed trimming and the full-mean tier are removed (a
    step past the first is gated untrimmed). A copy deviation not converging in 200 sweeps unsettles the derivation. The
    fuzzer's calibration band is 0.18 (master's calibration, Linux and Windows alike); on train v43 the bands re-select at 0.49 and over 0.54, open (findings log 2026-11-22)
    (findings log 2026-11-04 'Most named conformance opt-outs were seed noise'; 2026-11-05 'Three standard errors...'; 2026-11-06 the three entries on held selections, copy deviations and the fuzzer band).
- **Formal verification** (`docs/formalization.md`). About 15,700 Lean theorems and lemmas, using only propext /
  Classical.choice / Quot.sound; the scan enforces it.
  - **Rules from claims:** the rules compute from single-source claims.
  - **What the Lean verifies:** [the generated map](formalization_map.md) gives current claim categories and line shares.
    Engine credit requires exact bounds (declared, or a statement Lean finds total) and discharged premises;
    `undeclared`, `one-sided` and `conditional` claims receive no engine credit. Noncoherent linear init still
    assumes weight-input independence and vanishing Z-dot.
    No engine `Stated` is proved yet, so every regime-read claim is conditional.
  - **Noise scale (SGD):** McCandlish's quadratic-model result is a claim;
    `sde.regime` derives the noise / signal
    regime from it. Per-parameter moment clocks use graph-derived exposure (dense 1, balanced routed $k/N$), including
    its exact reference constant in numeric certificates. With fixed displacement and token noise an expert on its
    matched family gets the dense schedule in the static gradient's units. Coherent sums along the exposure leave
    gradient-dependent coefficients undetermined. Open evidence: late sqrt(v) in the MoE toy falls faster than
    N^-1/2 (findings_log 2026-11-30).
    A metric-weighted B_noise for Adam is an unproved extension.
  - **Weight decay:** the default reading holds one horizon c = lr·wd·steps for every group; along batch /
    duration it agrees with the equilibrium radius, and a sphere's radius replaces decay. Where one copy's step is a
    share X^-ρ < 1 of what it stores (`Rule.step_share`: α < 1 block matrices and pre-norm gains) the horizon, the box
    and the radius part: a declared run's c chooses the horizon reading below its edge; past it the fixed-point reading
    needs a run declared coherent, else wd is undetermined in c (`DecayRun`, 2026-11-24; at c = 10 on a label-noise
    task the horizon reading's optimal base wd was flat over depth, descriptively). The GPU wd-transfer test (open)
    validates a prediction, not a constant. With momentum the equilibrium radius² is
    K_a = 1 + 2 Σ a^d ρ_d times the per-step reading (≈19× for Adam β1 = 0.9, ≈23× for Muon 0.95; proved, measured
    within 0.5%); the exponents are unchanged at fixed β (findings 2026-10-06). At α = ½ this gives an extra L^½
    hidden-decay factor relative to CompleteP, whose lr·λ decays as L^-½; the two agree at α = 1.
  - **CompleteP attention:** imposing the paper's literal $1/N$ score factor with fixed head dimension makes the
    engine's query/key rows differ from its shared hidden-weight row. Adding ALiBi as a fixed-table offset does not
    change those exponents; its numerical slopes and the paper's constant dimensions remain unverified.
  - **Duration-dependent decay:** the SDE coefficients fix a trajectory-matching decay horizon. An external,
    unverified power-law quadratic argument says it is final-loss optimal only at spectral matching
    $\alpha=\beta=\min(\beta_0,2)$ and that joint optimisation cannot yield Power Lines' polynomial horizon, although
    a fixed-$\eta$ fit can. The global asymptotics still need proof; arm-D / arm-N validation needs a JUPITER Slurm
    bundle.
  - **The rule model:** a Lean model of the rules is tied to `rules.py` by a differential test. That test covers all 42
    op kinds and every activation, and the rules are generated from the engine's rule sets. The pretrained-weight drift from cloud
    task T5 was closed in T14.
  - **Trained networks without the gradient-independence assumption:** the derived exponents bound
    - the 2-layer relu MLP (Adam, Muon);
    - the pre-norm residual stack at α = 1, for any Adam history;
    - an attention block with growing head_dim.

    Each bound is on the engine's channel decomposition, on a high-probability event; see each entry's witness
    caveats.
  - **Infinite-width limits** are proved for MLP, batch, Adam / Muon, relu (any β1), norm, residual, pre-norm, several
    heads and a trained embedding. In the μP limit, attention learns one step late (proved for steps 0 and 1). Adam
    (ε > 0) and Muon limits (ε0 > 0, or τ*_w > 0, which at ε0 = 0 is proved only under the `*_pivots` hypotheses) need
    no pivot, rank or input hypothesis (comparison with the moment-free frozen ideal program; 2026-10-29); open: Adam
    ε → 0 for T ≥ 2 (T = 1 holds when ℓ'(0) ≠ 0; degenerate-gradient witnesses have no limit at ε = 0 for Adam and
    Muon), Muon at ε0 = 0 without τ*_w > 0, Adam h2_t degree ≥ 2 tests without pivots, training under non-Gaussian init.
- **Depth α.**
  - The tested own/local sums were coherent and init-Jacobian propagation independent, but the preregistered P1/P2
    block-sign null failed and the coherent grown PROP component made P3 fail 3/24 and P4 fail 11/24 cells.
  - Propagation routing is split by acting map (P0.7.4); the external Theorem 1 stays unverified. Evidence and
    limitations: findings log 2026-10-15 'Zero-init propagation exposed two engine errors'. Coherence for momentum,
    decoupled decay, and stale state remains assumed.

- **The derived parameterization:** the two implicit desiderata are now constraints (T8); the 12 certified derivations
  have engine-order maxima and one-sided gauge cones and are order independent up to a certified gauge. The
  all-orders claim and the full quotient claim remain open.
  - α = 1 upper-bound exponents hold for any SGD / AdamW history on the joint ray; lower bounds at step 1 only, given
    alignment.
  - α = ½ (depth-independent init; otherwise the derivation is α = 1, 2026-10-13) needs different blocks'
    propagated changes to add incoherently: a prefix bound on the executed prop channel (weaker than κ = O(1), λ_max(B)
    ≤ K/L or per-block cross bounds, which all fluctuate at fixed width), with O(1) own-change depth sums (Lean, AdamW
    transformer). For gradient histories neither is proved. The shipped
    α = ½ rules keep κ near one (n = 128, L = 16…256, two steps: slopes −0.008±0.029 pre, 0.008±0.029 post); an
    order-one gain lr instead reproduces an external one-step Θ(L) instance (findings 2026-10-12, 2026-10-13).
  - With the stated non-laziness desideratum, coherent own updates imply α = 1 and incoherent own updates imply
    α = ½ (T8). CompleteP vs Complete(d)P comes down to the stated coherence and the desideratum.
  - A conditionally orthogonal depth-decaying branch contributes to a uniform upper bound but not to the lower
    coefficient unless represented at finite depth (2026-10-22).
  - **Attention:** nondegeneracy is asked of the trained scale: at init it conflicts with non-laziness for growing
    head_dim (unit init logits make the stream into attention lazy). Under the aligned-change assumption, muP's 1/d
    attention has a zero trained-change exponent; for a fixed head count its head-specific initialization part is an
    unenforced `attend` read and vanishes relative to the trained part as head dimension grows. The aligned-change
    regime remains stated: theory does not fix the O(1) base learning-rate constant, and uncalibrated SGD measurements
    depend on it; calibrated finite-step classification remains open (findings 2026-10-22). Measured slopes are near 0
    for SGD and Muon and below 0 for Adam, without a calibrated acceptance test (unresolved for every optimizer).
    Growing-head collapse is outside the desideratum (2026-10-12).

- **The optimizer calculus.**
  - Batch and duration exponents follow from each transform.
  - Every `rank="auto"` reads r = min(R, b_in, b_out) in the limit: the terms' min on every ray, a fixed count even
    where a growing fan is below it at the trace sizes (rank one only for one term per step that no momentum lag
    lifts; a fixed r > 1 is a flat step of fixed rank,
    [log](findings_log.md#2026-11-19--a-fixed-rank-above-one-is-flat-not-rank-one)), R the summed hard use count (the product
    of the input extents a parameter is broadcast over, not Adam's P_eff) capped by a fixed vocab feeding it
    position-wise; where different terms are the smallest along different axes r is their envelope. Below the
    reported crossover the finite-size regime holds, sharply at step one
    ([log](findings_log.md#2026-11-20--a-fixed-count-is-the-ranks-limit-even-where-a-growing-fan-is-below-it-at-the-trace-sizes),
    [log](findings_log.md#2026-11-04--the-rank-regimes-crossover-is-sharp-at-step-one-shampoo-soap-and-muon-leave-it-after)). Parameter dimensions match input dimensions from the right, consuming one occurrence.
  - Under Muon with R below the fans the lag lift (≈ 140 at R = 16) puts the lifted R above them at the base, so past
    step one the derived regime starts only where the fans pass the lifted R (reported, `LAG_LIFT`; 2026-11-05).
  - A parameter shared across depth has one update from the summed layer gradients; its per-layer descent and depth
    capture remain undetermined rather than inheriting the independent-block common-cone certificate.
  - A co-leading unknown or second mean-carrying summand makes the propagated capture law unknown unless a
    non-cancellation premise is stated; dominated summands do not affect the leading law.
  - A diffuse obstruction is an undetermined conditional alternative under the diffuse-law premise. It neither changes
    the parameter's lr nor removes the stated capture contract. Normalised residuals join the learned-step-scaled
    branch-minus-stream write before renormalisation. Under the diffuse premise's joint sign symmetry and
    width-uniform lower sample-energy bound, RMS renormalisation preserves `DIFFUSE`; it maps `MEAN` to `UNKNOWN`.
  - Fixed-K Newton–Schulz has no universal rank cutoff (the spectrum decides; polar is asymptotically exact only
    with K >~ log r / (2 log a)); linear needs every value below a^-K (`branch="linear"`: lr x r^1/2, only on a
    derived diffuse input law) ([log](findings_log.md#2026-12-07--capture-does-not-entail-attainment)); momentum
    lifts a counted rank by L = Σ a_k² / a_0² (`LAG_LIFT`; 187 at R = 1, μ = 0.95), derived and matched to execution
    (2026-11-04).
  - Executed Muon satisfies proved rule-A and descent bounds. Measurements support row-space capture, while rule B is
    architecture/input dependent and correlated routing, products and several KDA operations remain unknown. The
    dense-linear identity does not cover convolutional or shared-use gradients.

  - The sign-coherence law fan_in / √P_eff holds exactly, constant included, in the Gaussian model (cloud task T3).
  - In the ε-dominant linear response, 1/P_eff describes only the relative coherent term: the action second moment
    additionally scales as w/ε². This factor has zero exponent when the engine-prescribed ε tracks the gradient.
  - Update-RMS-matched Muon with one shared lr does not transfer across width: the engine wants hidden matrices
    ∝ n^-½. On the DeepSeek-V4 replica (3 seeds, widths 64-256) one shared lr drifts about -0.8 to -1 octave per
    doubling; the engine's rules drift less than 0.5 (0 at 300 steps, -0.31 at 600: not resolved from 0). V4.1 and K3
    agree qualitatively (coarse grids). Along the experts axis the lr does not move (2026-10-06).
- **LR transfer** (3 seeds):
  - HF Llama and timm ViT on CPU, public API, 400 steps, far below TP5's minimum scale (2026-10-31): the optimum
    was called transferring along width and depth (four gates pass, three noise-limited, close to the limits; withdrawn
    range rule, task 84, not re-judged: the runs are not in the repo). Engine − tuned SP at width 512, paired: Llama
    +0.016 (1.3% of tuned SP's loss), one-sided 95% bound +0.034 to +0.038 (2.8-3.1%; from the logged rounded per-seed
    min / mean / max); ViT +0.089 (5.5%), 3/3 seeds, bound not recorded. Δ (curvature-derived) is not computable, so
    neither are units of Δ nor a verdict: the earlier "within tolerance" (+0.016 < 0.022) used the removed range rule
    (2026-11-24).
  - That ViT gap is per-role base constants carried by the engine's exponents (task 42, 2026-11-01; post hoc, not
    fully), no calibrated exponent; SP's single lr is no ceiling either: Llama C_P − tuned SP −0.074 (−6.1%), bound
    −0.052 (−4.3%; post hoc constants). Lead: Llama's norm-gain lr.
  - μP and HyperP transfer along width on ViT (μP drift +0.01 octaves per doubling);
  - along depth, HyperP drifts least (≤ 0.04 regret, blocks 2-16);
  - SP drifts as theory predicts.
- **Geometry** (3 seeds): tuned HyperP beats tuned SP / μP AdamW by ~0.2-0.3 on ViT and ResNet; LoRA is the exception
  (tuned SP 1.498 vs HyperP 1.593 at width 256).
- **Disagreements with papers.**
  - Complete(d)P's final-norm Adam ε should be ∝ 1/n, by the paper's own ε rule (reading "norms" in its output row
    as the final norm).
  - Complete(d)P's batch/token ε √(D/B) is underived and is Malladi's batch rule at κ = m_B/m_D: a differing
    assumption, not a paper error, in tension with its own ε-matches-gradient principle, and equal to the engine's
    along B. Along D the engine's B^-½ D^0 is the weak limit's ε on its iso-horizon family and keeps ε/√v
    on a fixed loss whose path-averaged second moment has no D power (measured: √v̂ within 0.06 per doubling with
    label noise); the paper's raises ε/√v by √m_D and tends to a D-independent loss as D grows (sketch). At one
    state the steps differ by at most (ε/√v)(√m_D − 1). No loss optimum of ε along D is derived; where the loss
    interpolates √v̂ falls with D and neither keeps ε/√v (2026-11-23; audit 2026-11-24).
  - Normalised top-k routing shrinks the MoE output by k^-½ at init. DeepSeek's route_scale and K3's norm compensate
    for it.
  - A Muon bug that grew stream gradients with the number of experts was found and fixed.
  - Moonlight's RMS-matched Muon (0.2·√max(A,B) at a shared lr) gives hidden steps n^½ above the engine's; nGPT's
    s_scale = 1/√d_model makes its scaling vectors' lr n^½ (not n) times the matrices'. Both are equal-RMS / equal-rate
    heuristics tuned per size, not width rules (2026-10-25).
- **LoRA.**
  - The engine's A init n^-1 is maximal in the limit (cloud task T5). Whether SGD onset grows with width is not
    established (findings 2026-10-12 'SGD adapter onset and fixed-beta transfer: descriptive measurements').
  - The structural-zero onset is exact; `onset.orders` predicts the remaining transient orders under its stated
    steady-state propagation-share approximation. With a normalised step every order is the derivation's from step 2
    (step-1 output changes n^-1/2); with SGD, or damping above the deficient gradient, never at a fixed step
    (~½ ln n / ln λ steps). It matches the limit for every parameter and non-stream tensor row; the recorded stream is the
    frozen layer-0 embedding, so its pinned zero changes are not the predicted typical-layer stream. At finite width
    steps 2-4 carry an n^-1/2 transient (pre-registered slopes failed there; post hoc two-term fits place the onset at
    step 2). A caller-supplied constant Jacobian conditionally gives a verified scalar product saddle's crossing
    coefficient `d / ln(λ)`; the graph prerequisite and Jacobian remain underived (findings 2026-10-12 'Fixed-rank
    zero-init onset'; 2026-10-22 'Product-onset coefficient is conditional').
  - On the sphere, A's radius is a gauge for B's lr, and at width 256 the shortfall against μP is the O(1) radius / B-lr
    constant (radius x8 recovers μP; width 1024 untuned, the factor's width dependence open; 2026-10-06 'GPU validation: frontier replicas,
    larger GPT width transfer, LoRA sphere gauge').
- **Dropout:** a constant rate is maximal, and its effect fades in μP logits and in α = 1 streams.

- **The propagation reading is derived, and the two implicit desiderata are stated (2026-10-05; T8, T9).**
  - Which part of a change reaches a contraction through its own weight's transpose is derived from the graph (a fixed
    point with one solution on the 19 + 4 models checked; `Assumptions.delta_propagation` is gone). Readouts, tied heads,
    shared QK and GQA's K / V keep their exponents; with fixed KV heads and r ∝ n (a regime GQA-muP
    does not target), its K / V init n^-1/2 breaks at width ~ 1/b (K ~ 400, V ~ 130) while the engine's n^-1 is stable;
    at fixed r they agree. The shares' constants are not predicted (b ~ 1e-3 .. 1e-2).
  - "Hidden tensors are Theta(1) in training where a saturating op reads them" (at init until 2026-10-12) and
    "blocks are not lazy" are constraints (`Assumptions.desiderata`), not an order. For the 12 certified derivations
    every solve has a certified engine-order maximum and one-sided gauge cone. alpha = 1 follows from non-laziness given that blocks' own updates add coherently (the default,
    measured); stated incoherent it gives alpha = 1/2. The desideratum alone does not decide between them.
  - The master theorem covers rectangular weights, per-head blocks (fixed head_dim, H ~ n), GQA / MQA, MoE experts and
    top-k at init, and trained limits for one attention layer (T steps, frozen stream) and one all-parameter step (T10).
- **mHC first steps** (task 134): κ derives on Sinkhorn-mixed streams from second moments along the stream axis and a
  quadrature of the executed Sinkhorn (SGD 0.62–1.50, Adam 0.77–1.25 at three and four blocks); a norm of gated reads
  or writes is refused since 2026-11-14 (`Stat.gated`), which refuses `multi_stream` and `hyper_residual` blocks
  ([log](findings_log.md#2026-11-12--mhc-first-steps-copied-streams-as-second-moments-along-fixed-axes-sinkhorn-by-quadrature)).
- **mHC copy flow:** copy axes are positions; executed Sinkhorn keeps row copies, makes column-constant logits a
  constant matrix at any eps and row-constant ones only at eps = 0 ([log](findings_log.md#2026-11-08--copy-axes-are-positions-a-row-constant-sinkhorn-is-constant-only-at-eps--0)). Under bounded logits and small positive epsilon, Lean proves
  iteration-uniform entries and a Theta(epsilon) column-defect band. Its defect sensitivity gives an epsilon-scaled
  source-constant rule only at fixed matrix size; growing size uses the whole bound. The full logit-Jacobian and Lean
  `mix` / `copy_backward` combination semantics remain open. At zero epsilon the two-step TP fixture agrees on the
  reported copy deviations (only `xh` differs at step 1), but the residual gate's first two transient gradient orders
  are smaller in TP than in `onset.orders` (findings 2026-10-23 "mHC first-step copy deviations and residual-gate
  transient orders"; finite width supports TP at step 0). Copy-invariant Jacobians pass centered cotangents;
  Jacobians varying along the copy axis, including RoPE on its rotary dimension, retain the whole-gradient bound.

**Infrastructure:**
- **A sound per-derive manifest cache does not pay in this suite** (2026-12-09): derives are ~630 of 3,564
  worker-seconds; a store costs 1.3–2 s and a hit 0.9 s against a 1.5 s median derive; at the history's 53% hit rate
  the suite nets −9%, and −27% even with free stores. Lessons: memo-skipped callees, non-engine modules and
  process-history ledgers each break warm-process manifests (reproduced), so soundness needs whole-file records of
  every loaded non-installed module ([log](findings_log.md#2026-12-09--a-sound-per-derive-manifest-cache-does-not-pay-in-this-suite)).

**Likely, not established** (single seed and/or pre-fix):
- **Post-filter-normalised fixed-β transfer remains unsettled in the tested width-16 pure-noise fixture.** Three
  12-pair blocks: batch 4→16 within 1% of the approximate finite-horizon recursion; duration through 16x tokens falls
  0.4-7.2% short, neither explained nor excluded by the map-error band. No valid null for cross-condition residuals yet (findings 2026-10-22).
- the nGPT-preset results;
- first-step constants (`step_constants`, T11): the function-space step per class is predicted to 0.89-1.18 of measured
  for Adam at widths 64-512 (Muon / HyperP hidden 0.70-0.91 at d 64-256);
- HyperP is the best geometry preset, and the nGPT stream hurts at this scale;
- calculus-derived lr transfer (Adam / Muon / Shampoo / Lion);
- depth-coherence magnitudes (blocks' own updates coherent, propagated changes incoherent);
- "a near-zero embedding init is an lr schedule in disguise", which is likely tied to the pre-fix embedding scale.

**Tested on GPU, mixed** (2026-10-06):
- **mHC under DeepSeek's gate init** (learned α, 0.01 at every model size; the engine's init is Θ(1), maximality not
  verified; `docs/papers/mhc.md`): the
  engine's `hyper_stream_deviation` reading is an upper bound
  (`upper_only`), not shown attained for a near-identity mixing (inconclusive run); the predictions it feeds changed
  with the executed-Sinkhorn copy rules (findings 2026-10-16 "DeepSeek V4 / V4.1 predictions ...").
- **HyperP's lr optimum** drifts slightly negative on every vision task (-0.18 to -0.28 octaves per doubling) for an
  unknown reason.

**Retracted or superseded:**
- depth dilution K.

**Open** (with the work addressing each):
- **Depth transfer without depth scaling:** hybrid Transformer-SSMs share one LR optimum across depths 4-32, but only
  on a coarse grid over 2k steps (`docs/papers/hybrid_ssm_transfer.md` 9b).
- **Alignment beyond the structural tied/untied selector:** own-update depth alignment and untied propagated depth
  coherence are a stated policy. The external one-step width-first result does not cover multistep or joint rays (T9).
- **Trained limits beyond one step with a trained stream / readout:** the rectangular and per-head init theorem
  and one-layer trained limits are proved (T10); T ≥ 2 with a trained stream / readout is done under Adam (ε > 0) for
  the square regime (task 44). Open: the block regime, SGD, GQA / MQA training.
- **Adafactor's β₂ clock** (1 − β₂_t = t^-0.8): its last-step exponent is the declarable hybrid pair (1, H^4/5); no
  statement covers its within-run profile (nor log-time's δ/s, 2026-12-24). The factored moment, update clipping and
  relative step are executed (2026-10-29; todo 13).
- **Uniqueness modulo gauge:** the full quotient theorem remains open; the two-sided form is false (T8).
- **Primitive coverage:** every primitive has a TP limit (T12); Lean rule-model coverage for frontier primitives
  remains open (todo P0.8).
- **Strengthen wave 1's weak results:** HDEPTH for gradient-based training (proved for the gain-free pre-norm ReLU MLP
  at α = ½ with jointly iid Gaussian init, HORTH derived too, 2026-11-21), the attention witnesses, the coefficient
  certificates (T13, T14).
- **The LoRA radius / B-lr constant, the mHC bound's attainment, and the GPU follow-ups** (todo P2.17a-b).
- **Muon's routed weights' factor:** at fixed k, the router-only slope conforms to the selected-row reading. Flat
  router outputs with dense gradient consumers are refused. The high-position law and the grown router's backward
  reading on reused rows remain open (2026-11-19).
- **Positions and batch:** the noise count per token along width and depth, and positions grown with the batch on a
  ray, which `PER_TOKEN_POSITIONS` states (2026-10-29; todo P2.13).
- **Duration exponent:** mup Adam (weak-force rule B^½ D^-½, a convention the engine asserts) gives γ ≈ 0.33 (cosine,
  CPU) without excluding ½; neither p23's cap nor its spectrum law is excluded (batch-256 q 0.55 [0.28, 0.82]);
  the SDE rules state the optimum-transfer assumption (todo P1.7, findings 2026-11-07).
- **Rerun the key pre-fix results** with 3 seeds.
- **Paper conflicts (2026-10-07):** embedding lr (u-μP 1/√fan_out vs μS constant); whether
  HyperP's unembedding multiplier lets logits grow as √width; HyperP's batch / duration exponents are empirical, not
  derived; SOAP's spread input a (`Rotated(decay=a)`) is not yet predicted.
- **A use's change row led by its input's change** (2026-12-02): the replica routers' rows are their own step plus
  W0 dx, an n^-1/2 term whose base amplitude (the input's relative change) is not derived, so where the row meets its
  exponent is roughly extrapolated (~12x the base width), not predicted; nor is the router's P_eff (a lookup's
  token-collision count fits post hoc; the declared count misses the own step by 2.6-8.9 SE).
- **The routed gradients' order statistic** (2026-12-02): a candidate cause of #519's router eps rows, reproduced
  only at the replica's measured logit RMS (the engine predicts none there); the unnormalised softmax's members (3 SE)
  and granularity (router 3 SE, members' W_down 5 SE).

## Index of entries (newest first; full text in `findings_log.md`)

**Adding a finding:**
1. Put the dated entry at the top of `findings_log.md`.
2. Add one line to the index here.
3. Update "Current beliefs" if the finding changes what is believed.

- [A parameter gradient merged into a shrinking count is a lower bound reaching its noise](findings_log.md#2026-12-24--a-parameter-gradient-merged-into-a-shrinking-count-is-a-lower-bound-reaching-its-noise)
- [AutoP differential defects fixed; a one-matrix branch's α is the non-lazy desideratum's](findings_log.md#2026-12-24--autop-differential-defects-fixed-a-one-matrix-branchs-α-is-the-non-lazy-desideratums)
- [The product scale premise is the certified order, not a coefficient 1](findings_log.md#2026-12-24--the-product-scale-premise-is-the-certified-order-not-a-coefficient-1)
- [Correction: Compagnoni's β conversion, Kosson's toy, the HDiT drift, Marek's lr bound](findings_log.md#2026-12-24--correction-compagnonis-β-conversion-kossons-toy-the-hdit-drift-mareks-lr-bound)
- [Ten optimizer, decay and batch papers against the engine: no engine bug; late alignment may sit on the CLT branch](findings_log.md#2026-12-24--ten-optimizer-decay-and-batch-papers-against-the-engine-no-engine-bug-late-alignment-may-sit-on-the-clt-branch)
- [Correction: AutoP's duration sweeps do not measure T^-a/(1+a)](findings_log.md#2026-12-24--correction-autops-duration-sweeps-do-not-measure-t-a1a)
- [LAMB's and LARS's batch rules are underived: the trust ratio imposes fixed memory (open)](findings_log.md#2026-12-24--lambs-and-larss-batch-rules-are-underived-the-trust-ratio-imposes-fixed-memory-open)
- [Lion's and Muon's lr ~ B needs slow momentum; the engine's default memory is fixed](findings_log.md#2026-12-24--lions-and-muons-lr--b-needs-slow-momentum-the-engines-default-memory-is-fixed)
- [AutoP's overlapping rules: what agrees, four mismatches, and its ε takes no side over duration](findings_log.md#2026-12-24--autops-overlapping-rules-what-agrees-four-mismatches-and-its-ε-takes-no-side-over-duration)
- [Referee: the onset-sized Q/K Adam ε is a stated convention, not a defect](findings_log.md#2026-12-24--referee-the-onset-sized-qk-adam-ε-is-a-stated-convention-not-a-defect)
- [AutoP differential: three gauge-dependent or loose engine readings](findings_log.md#2026-12-24--autop-differential-three-gauge-dependent-or-loose-engine-readings)
- [non_lazy reads a tensor's own change against its init scale, so a shrunk init satisfies it](findings_log.md#2026-12-24--non_lazy-reads-a-tensors-own-change-against-its-init-scale-so-a-shrunk-init-satisfies-it)
- [Ten depth / architecture papers against the engine: one published rule is a paper error, no coefficient changed](findings_log.md#2026-12-24--ten-depth--architecture-papers-against-the-engine-one-published-rule-is-a-paper-error-no-coefficient-changed)
- [The d6 finite-depth law is cut from the engine](findings_log.md#2026-12-22--the-d6-finite-depth-law-is-cut-from-the-engine)
- [Referee: the onset-sized router ε is not a soundness bug on master](findings_log.md#2026-12-22--referee-the-onset-sized-router-ε-is-not-a-soundness-bug-on-master)
- [A routed member's lr along experts keeps its limit; the MoE case's +0.27 is a located crossover](findings_log.md#2026-12-22--a-routed-members-lr-along-experts-keeps-its-limit-the-moe-cases-027-is-a-located-crossover)
- [A floored norm keeps shared input scale](findings_log.md#2026-12-18--a-floored-norm-keeps-shared-input-scale)
- [Which propagation fallbacks real graphs reach](findings_log.md#2026-12-18--which-propagation-fallbacks-real-graphs-reach)
- [No coefficient moved with the propagation iteration's path on the goldens (observed, not proved)](findings_log.md#2026-12-17--no-coefficient-moved-with-the-propagation-iterations-path-on-the-goldens-observed-not-proved)
- [A sum's CLT term needs its terms not anticorrelated (fixed)](findings_log.md#2026-12-16--a-sums-clt-term-needs-its-terms-not-anticorrelated-fixed)
- [An exactly cancelling sum was read under a noncancellation premise](findings_log.md#2026-12-16--an-exactly-cancelling-sum-was-read-under-a-noncancellation-premise)
- [Non-lazy premises on readout_stack hold only past a width-growing horizon (open); step-1 gradient rows two-sided](findings_log.md#2026-12-16--non-lazy-premises-on-readout_stack-hold-only-past-a-width-growing-horizon-open-step-1-gradient-rows-two-sided)
- (its conformance fix replaced by the entry above) [readout_stack/SGD joint ray: the stream-gradient miss was a step-1 row read at the steady scale](findings_log.md#2026-12-16--readout_stacksgd-joint-ray-the-stream-gradient-miss-was-a-step-1-row-read-at-the-steady-scale)
- [Four Lean hypotheses no declared premise covers at a shipped read (open)](findings_log.md#2026-12-16--four-lean-hypotheses-no-declared-premise-covers-at-a-shipped-read-open)
- (re-attributed by the entry above: the miss is the steady reading of a step-1 row; the laziness stands) [Zero-init writes add as L over depth; joint-ray rules lazy by the stream gradient's miss](findings_log.md#2026-12-14--zero-init-writes-add-as-l-over-depth-joint-ray-rules-lazy-by-the-stream-gradients-miss)
- [The attained re-run's dropped roles move non-lazy members to stated (open)](findings_log.md#2026-12-14--the-attained-re-runs-dropped-roles-move-non-lazy-members-to-stated-open)
- (answered on the measured side by the 2026-12-16 entry: capped at every fixed step) [A stream's start change capped by its init where outer outgrows inner (open)](findings_log.md#2026-12-14--a-streams-start-change-capped-by-its-init-where-outer-outgrows-inner-open)
- (refined by the zero-init entry above: both arms are one network, lazy by the stream gradient) [readout_stack/SGD: the per-axis product of a zero-init writer's step is n_o^1/2 below the ray's](findings_log.md#2026-12-14--readout_stacksgd-the-per-axis-product-of-a-zero-init-writers-step-is-n_o12-below-the-rays)
- [One step bound decides every degree-0 optimizer step](findings_log.md#2026-12-13--one-step-bound-decides-every-degree-0-optimizer-step)
- [A row-count reading of the readout's sign gain waits on Linear's population part](findings_log.md#2026-12-13--a-row-count-reading-of-the-readouts-sign-gain-waits-on-linears-population-part)
- [The readout's sign gain misreads a one-hot cotangent summed over few uses](findings_log.md#2026-12-13--the-readouts-sign-gain-misreads-a-one-hot-cotangent-summed-over-few-uses)
- [At random logits the loss gradient's target mean sums coherently over the uses](findings_log.md#2026-12-13--at-random-logits-the-loss-gradients-target-mean-sums-coherently-over-the-uses)
- [Shampoo's and AdEMAMix's beta domains](findings_log.md#2026-12-13--shampoos-and-ademamixs-beta-domains)
- [mlp's sigma[W_out] certifies: the gate change premise was charged on every activation](findings_log.md#2026-12-12--mlps-sigmaw_out-certifies-the-gate-change-premise-was-charged-on-every-activation)
- [The interval box's lower corner rises to the attained change where the rows recur](findings_log.md#2026-12-12--the-interval-boxs-lower-corner-rises-to-the-attained-change-where-the-rows-recur)
- [Eight smaller Adam eps in V4.1](findings_log.md#2026-12-12--eight-smaller-adam-eps-in-v41)
- [An asserted duration exponent speaks of the gain the step transmits](findings_log.md#2026-12-12--an-asserted-duration-exponent-speaks-of-the-gain-the-step-transmits)
- [The fixed-grid attention test's moved eps reading matches execution](findings_log.md#2026-12-12--the-fixed-grid-attention-tests-moved-eps-reading-matches-execution)
- [Channels-first index maps fixed at the root: positions are the layout's grid, row-major](findings_log.md#2026-12-12--channels-first-index-maps-fixed-at-the-root-positions-are-the-layouts-grid-row-major)
- [Floor bound and norm's saturate are the core's; the next blocker is init coherence at attention scores](findings_log.md#2026-12-12--floor-bound-and-norms-saturate-are-the-cores-the-next-blocker-is-init-coherence-at-attention-scores)
- [Channels-first index maps read the channel axis as positions; probed over the grid, pool, crop and roll are refuted](findings_log.md#2026-12-11--channels-first-index-maps-read-the-channel-axis-as-positions-probed-over-the-grid-pool-crop-and-roll-are-refuted)
- [First strict certifications: 9 of 355 (mlp's six mu, lookup_mlp's three)](findings_log.md#2026-12-11--first-strict-certifications-9-of-355-mlps-six-mu-lookup_mlps-three)
- [Unit scaling divided the delta rule's gates off their facts; rope and contract carry rho; attend misses two dependences](findings_log.md#2026-12-11--unit-scaling-divided-the-delta-rules-gates-off-their-facts-rope-and-contract-carry-rho-attend-misses-two-dependences)
- [Certificate premises: helper claims and op-scoped premises were unchecked; the over-statement is in broad export](findings_log.md#2026-12-11--certificate-premises-helper-claims-and-op-scoped-premises-were-unchecked-the-over-statement-is-in-broad-export)
- [A sum's mean is read given the other sources: W^T W h's Z-dot part and two maps over a fixed side along c](findings_log.md#2026-12-10--a-sums-mean-is-read-given-the-other-sources-wt-w-hs-z-dot-part-and-two-maps-over-a-fixed-side-along-c)
- [Init coherence: a sum no decision covers is read coherent, never CLT by default](findings_log.md#2026-12-11--init-coherence-a-sum-no-decision-covers-is-read-coherent-never-clt-by-default)
- [A shared position mean reaches attend's init moment only through an input law's rho](findings_log.md#2026-12-11--a-shared-position-mean-reaches-attends-init-moment-only-through-an-input-laws-rho)
- [Audit E14/E15: a key restriction's empty rows were claimed shown through an earlier mask, a queries join or a zeroing op; probes now check them](findings_log.md#2026-12-10--audit-e14e15-a-key-restrictions-empty-rows-were-claimed-shown-through-an-earlier-mask-a-queries-join-or-a-zeroing-op-probes-now-check-them)
- [`EPS_DAMPED_ONSET` is an allowlist: a regression's vanishing seed damps an eps sized at its reading](findings_log.md#2026-12-10--eps_damped_onset-is-an-allowlist-a-regressions-vanishing-seed-damps-an-eps-sized-at-its-reading)
- [The interval read's premise splits; corners reach forward changes and earliest layers](findings_log.md#2026-12-10--the-interval-reads-premise-splits-corners-reach-forward-changes-and-earliest-layers)
- [constants.act_moment misses exp's high moments: E exp(3Z)^4 reads 4.2e29, not e^72](findings_log.md#2026-12-10--constantsact_moment-misses-exps-high-moments-e-exp3z4-reads-42e29-not-e72)
- [Audit E1/E3: a sum read CLT keeps its terms' parity; an average over an undecided position mean is read coherent](findings_log.md#2026-12-10--audit-e1e3-a-sum-read-clt-keeps-its-terms-parity-an-average-over-an-undecided-position-mean-is-read-coherent)
- [F1: at a graph-fixed branch multiplier the depth law's one whole-write ratio misreads the learned change](findings_log.md#2026-12-10--f1-at-a-graph-fixed-branch-multiplier-the-depth-laws-one-whole-write-ratio-misreads-the-learned-change)
- [A skewed token law moves no exponent at a fixed vocabulary; uniform ids were never needed there](findings_log.md#2026-12-10--a-skewed-token-law-moves-no-exponent-at-a-fixed-vocabulary-uniform-ids-were-never-needed-there)
- [A bare relu write into the stream needs L^-1: its mean compounds as cosh(sqrt(L/2pi)) at L^-1/2](findings_log.md#2026-12-10--a-bare-relu-write-into-the-stream-needs-l-1-its-mean-compounds-as-coshsqrtl2pi-at-l-12)
- [A copy sum's dropped Stein terms stay CLT-sized at any count; #641's reader control was slack](findings_log.md#2026-12-10--a-copy-sums-dropped-stein-terms-stay-clt-sized-at-any-count-641s-reader-control-was-slack)
- [Per-family what-if: coherence, desideratum coverage and four update/propagation reads gate every coefficient; 8 families reach 53](findings_log.md#2026-12-10--per-family-what-if-coherence-desideratum-coverage-and-four-updatepropagation-reads-gate-every-coefficient-8-families-reach-53)
- [Adam's step bound holds for b2 > 0 unless b1 = 0; SOAP's holds before its first basis refresh and, at b1 = 0, across refreshes](findings_log.md#2026-12-10--adams-step-bound-holds-for-b2--0-unless-b1--0-soaps-holds-before-its-first-basis-refresh-and-at-b1--0-across-refreshes)
- [C2 certifies a sum flip-odd at every size; the limit step stays P450's](findings_log.md#2026-12-10--c2-certifies-a-sum-flip-odd-at-every-size-the-limit-step-stays-p450s)
- [P450 refines P448 §8: K_S is a set, k_S = ∞ needs a certificate](findings_log.md#2026-12-09--p450-refines-p448-8-k_s-is-a-set-k_s--needs-a-certificate)
- [The two-bracket upper reading was unsound, now the interval recurrence](findings_log.md#2026-12-09--the-two-bracket-upper-reading-was-unsound-now-the-interval-recurrence)
- [Beyond Tier 1 a non-PL kernel refutes bounded moments; a norm then relu puts sign-type steps in law](findings_log.md#2026-12-09--beyond-tier-1-a-non-pl-kernel-refutes-bounded-moments-a-norm-then-relu-puts-sign-type-steps-in-law)
- [Op lines bind the operands past the inputs; norm's saturated change now blocks every attention what-if](findings_log.md#2026-12-09--op-lines-bind-the-operands-past-the-inputs-norms-saturated-change-now-blocks-every-attention-what-if)
- [The core decides lookup input; init coherence absent from `ic` is still a decision](findings_log.md#2026-12-09--the-core-decides-lookup-input-init-coherence-absent-from-ic-is-still-a-decision)
- [Duals over the rows the strict check accepts check 18 LPs; the recipe gate keeps 0 of 355](findings_log.md#2026-12-09--duals-over-the-rows-the-strict-check-accepts-check-18-lps-the-recipe-gate-keeps-0-of-355)
- [A batch sum's global B was read at an expert's exposed batch](findings_log.md#2026-12-02--a-batch-sums-global-b-was-read-at-an-experts-exposed-batch)
- [DeepSeek-V4.1's router eps slopes sit below the experts' -1/2 (open)](findings_log.md#2026-12-02--deepseek-v41s-router-eps-slopes-sit-below-the-experts--12-open)
- [A sharp softmax's own-step change factor agrees with its conditional model on the mixed ray too](findings_log.md#2026-12-09--a-sharp-softmaxs-own-step-change-factor-agrees-with-its-conditional-model-on-the-mixed-ray-too)
- [The checker rebuilds the recipe's rows; what-ifs drop to mlp and lookup_mlp](findings_log.md#2026-12-09--the-checker-rebuilds-the-recipes-rows-what-ifs-drop-to-mlp-and-lookup_mlp)
- [Strict derivation certificates certify 0 of 355 coefficients; the row set is unchecked](findings_log.md#2026-12-09--strict-derivation-certificates-certify-0-of-355-coefficients-the-row-set-is-unchecked)
- [Strict derivation certificates certify 0 of 326 coefficients; decided reads block most](findings_log.md#2026-12-09--strict-derivation-certificates-certify-0-of-326-coefficients-decided-reads-block-most)
- [A sound per-derive manifest cache does not pay in this suite](findings_log.md#2026-12-09--a-sound-per-derive-manifest-cache-does-not-pay-in-this-suite)
- [A routed use whose inputs lie in a fixed-rank span takes that rank as its P_eff, not M](findings_log.md#2026-12-08--a-routed-use-whose-inputs-lie-in-a-fixed-rank-span-takes-that-rank-as-its-p_eff-not-m)
- [Capture does not entail attainment](findings_log.md#2026-12-07--capture-does-not-entail-attainment)
- [Init coherence read sums over width only; shared means and rolled copies went unstated](findings_log.md#2026-12-07--init-coherence-read-sums-over-width-only-shared-means-and-rolled-copies-went-unstated)
- [The init decay radius read a radius below the step](findings_log.md#2026-12-07--the-init-decay-radius-read-a-radius-below-the-step)
- [A read is certain over a closed count class from a derived length L0, possible at every length](findings_log.md#2026-12-05--a-read-is-certain-over-a-closed-count-class-from-a-derived-length-l0-possible-at-every-length)
- [Noncancellation gives a change row led by its input's change no finite-window floor](findings_log.md#2026-12-03--noncancellation-gives-a-change-row-led-by-its-inputs-change-no-finite-window-floor)
- [The replica router's width slope is its own step plus its input's change through the init weight](findings_log.md#2026-12-02--the-replica-routers-width-slope-is-its-own-step-plus-its-inputs-change-through-the-init-weight)
- [A routed router's gradient carries the selection's order statistic (proposed below any power of N; checked at N = 4 .. 16)](findings_log.md#2026-12-02--a-routed-routers-gradient-carries-the-selections-order-statistic-proposed-below-any-power-of-n-checked-at-n--4--16)
- [Own rows: the per-row budget's basis](findings_log.md#2026-12-02--own-rows-the-per-row-budgets-basis)
- [A Sinkhorn premise is checked on the stream values it places, not its logits alone](findings_log.md#2026-12-02--a-sinkhorn-premise-is-checked-on-the-stream-values-it-places-not-its-logits-alone)
- [A pool's premise is checked on its executed output, not its inputs' RMS](findings_log.md#2026-12-02--a-pools-premise-is-checked-on-its-executed-output-not-its-inputs-rms)
- [DeepSeek-V4.1's mHC-read norms are located: the compressor pool's lower base, a stream started from another's output](findings_log.md#2026-12-02--deepseek-v41s-mhc-read-norms-are-located-the-compressor-pools-lower-base-a-stream-started-from-anothers-output)
- [A sharp softmax's own-step change factor agrees with a conditional model along the width](findings_log.md#2026-12-01--a-sharp-softmaxs-own-step-change-factor-agrees-with-a-conditional-model-along-the-width)
- [An executed-Sinkhorn mHC stream keeps half its start's mean square under a checked logit bound](findings_log.md#2026-12-01--an-executed-sinkhorn-mhc-stream-keeps-half-its-starts-mean-square-under-a-checked-logit-bound)
- [A gate whose row slice the loss ignores at a block's copies changes by propagation alone there](findings_log.md#2026-12-01--a-gate-whose-row-slice-the-loss-ignores-at-a-blocks-copies-changes-by-propagation-alone-there)
- [A scalar gate on a width readout steps at n^0: the first step reads the readout at init, not trained](findings_log.md#2026-12-01--a-scalar-gate-on-a-width-readout-steps-at-n0-the-first-step-reads-the-readout-at-init-not-trained)
- [PR #501's base_res and enc_collapse rows: doubly centred mixing cotangents, and float32 rounding](findings_log.md#2026-12-01--pr-501s-base_res-and-enc_collapse-rows-doubly-centred-mixing-cotangents-and-float32-rounding)
- [An mHC stream keeps its mean's moment only under an exactly doubly stochastic mixing; gated reads get base values](findings_log.md#2026-12-01--an-mhc-stream-keeps-its-means-moment-only-under-an-exactly-doubly-stochastic-mixing-gated-reads-get-base-values)
- [The replica's mHC gate misses split: alpha0 sets alpha_post's crossover, alpha's own lr is open](findings_log.md#2026-12-01--the-replicas-mhc-gate-misses-split-alpha0-sets-alpha_posts-crossover-alphas-own-lr-is-open)
- [A depth read's P_eff lies between 1 and uses x (sources - 1), behind its normaliser](findings_log.md#2026-12-01--a-depth-reads-p_eff-lies-between-1-and-uses-x-sources---1-behind-its-normaliser)
- [A depth read's pseudo-query has no derived P_eff: its sign meeting stays undeclared](findings_log.md#2026-12-01--a-depth-reads-pseudo-query-has-no-derived-p_eff-its-sign-meeting-stays-undeclared)
- [A width target applies where its own build shows each divisor on its branch](findings_log.md#2026-12-01--a-width-target-applies-where-its-own-build-shows-each-divisor-on-its-branch)
- [A routed parameter's schedule double-counted its exposure in gradient units](findings_log.md#2026-11-30--a-routed-parameters-schedule-double-counted-its-exposure-in-gradient-units)
- [The n-gram gate derives: its copy deviation is the init CLT scale, as #509 reads it](findings_log.md#2026-11-29--the-n-gram-gate-derives-its-copy-deviation-is-the-init-clt-scale-as-509-reads-it)
- [vitmoe along depth: patch and moe.up rows contradict the derivation](findings_log.md#2026-11-29--vitmoe-along-depth-patch-and-moeup-rows-contradict-the-derivation)
- [GQA's repeated keys kept the key bias live; a later first step lost its grown part; the fuzz referee judged unnulled rows](findings_log.md#2026-11-29--gqas-repeated-keys-kept-the-key-bias-live-a-later-first-step-lost-its-grown-part-the-fuzz-referee-judged-unnulled-rows)
- [Slow-tier rot: metamorphic gaps (c), (e) closed, `sum([a, b])` lost its stream, replica routers' margins vanish](findings_log.md#2026-11-29--slow-tier-rot-metamorphic-gaps-c-e-closed-sumab-lost-its-stream-replica-routers-margins-vanish)
- [Every sign read's P_eff declared: the replica's dense meetings sit inside its widths](findings_log.md#2026-11-28--every-sign-reads-p_eff-declared-the-replicas-dense-meetings-sit-inside-its-widths)
- [A routed member's eps transfers inside its limiting member's tail bound; a tied use's base value is its draw's](findings_log.md#2026-11-28--a-routed-members-eps-transfers-inside-its-limiting-members-tail-bound-a-tied-uses-base-value-is-its-draws)
- [A sharp softmax base moves its weights' change along an axis that shrinks its logits](findings_log.md#2026-11-28--a-sharp-softmax-base-moves-its-weights-change-along-an-axis-that-shrinks-its-logits)
- [Setup-path review: a cached check, stock optimizers and numeric constants the setup let through](findings_log.md#2026-11-28--setup-path-review-a-cached-check-stock-optimizers-and-numeric-constants-the-setup-let-through)
- [Coefficients execute only under their recorded optimizer contract](findings_log.md#2026-11-28--coefficients-execute-only-under-their-recorded-optimizer-contract)
- [A feature softmax's joint growth is a growing sum computing its logits, not a present dim](findings_log.md#2026-11-27--a-feature-softmaxs-joint-growth-is-a-growing-sum-computing-its-logits-not-a-present-dim)
- [Read-set overclaims after the index-map default: one-slot pools, feature scans, RoPE, causal keys](findings_log.md#2026-11-27--read-set-overclaims-after-the-index-map-default-one-slot-pools-feature-scans-rope-causal-keys)
- [Primitive defaults, review of #505: hidden tables, a default derivative order, attribute defaults](findings_log.md#2026-11-27--primitive-defaults-review-of-505-hidden-tables-a-default-derivative-order-attribute-defaults)
- [The replica's routed W_down lr is open along width until P_eff is declared](findings_log.md#2026-11-26--the-replicas-routed-w_down-lr-is-open-along-width-until-p_eff-is-declared)
- [Quickstart trip-ups: groups and rules carry their optimizer; two limits stay](findings_log.md#2026-11-26--quickstart-trip-ups-groups-and-rules-carry-their-optimizer-two-limits-stay)
- [Primitive constant defaults classified; sinkhorn's undeclared epsilon refuted by execution](findings_log.md#2026-11-26--primitive-constant-defaults-classified-sinkhorns-undeclared-epsilon-refuted-by-execution)
- [The earliest layer is evaluated, not shifted: the queries' eps on joint rays and under partial depth coherence](findings_log.md#2026-11-26--the-earliest-layer-is-evaluated-not-shifted-the-queries-eps-on-joint-rays-and-under-partial-depth-coherence)
- [GPT's residual-branch biases start at their own step, L^-1, in both written forms](findings_log.md#2026-11-26--gpts-residual-branch-biases-start-at-their-own-step-l-1-in-both-written-forms)
- [The solver read upper-bound claims as attained](findings_log.md#2026-11-25--the-solver-read-upper-bound-claims-as-attained)
- [One index-map hook; attention's values read at the keys a row shows](findings_log.md#2026-11-25--one-index-map-hook-attentions-values-read-at-the-keys-a-row-shows)
- [Read sets as a dataflow domain: a dropped feature part sends none; `zero` reads no input](findings_log.md#2026-11-25--read-sets-as-a-dataflow-domain-a-dropped-feature-part-sends-none-zero-reads-no-input)
- [Qwen3.8-Flash-Next's released forms: QSA derives; GDN's decay horizon is not structural](findings_log.md#2026-11-26--qwen38-flash-nexts-released-forms-qsa-derives-gdns-decay-horizon-is-not-structural)
- [Qwen3.8-Flash-Next: the dense replica derives cleanly; the source's AdamW group is not structural; QSA refuses](findings_log.md#2026-11-26--qwen38-flash-next-the-dense-replica-derives-cleanly-the-sources-adamw-group-is-not-structural-qsa-refuses)
- [Archfuzz's depth and stream buckets: post-norm gains and a gainless pre-norm's embedding init were engine misses](findings_log.md#2026-11-25--archfuzzs-depth-and-stream-buckets-post-norm-gains-and-a-gainless-pre-norms-embedding-init-were-engine-misses)
- [Conformance sees a planted ±½ lr on every optimizer family; the release Llama proxy's own rows miss at step 1](findings_log.md#2026-11-25--conformance-sees-a-planted--lr-on-every-optimizer-family-the-release-llama-proxys-own-rows-miss-at-step-1)
- [Fuzzer buckets: two coefficient bugs from one stale non-lazy row; the forward misses were the grown reading](findings_log.md#2026-11-25--fuzzer-buckets-two-coefficient-bugs-from-one-stale-non-lazy-row-the-forward-misses-were-the-grown-reading)
- [Derived Monte Carlo bands: many hand tolerances were over-confident, some hid engine approximations](findings_log.md#2026-11-25--derived-monte-carlo-bands-many-hand-tolerances-were-over-confident-some-hid-engine-approximations)
- [eps is checked against the statistic it is added to](findings_log.md#2026-11-24--eps-is-checked-against-the-statistic-it-is-added-to)
- [Packed `nn.MultiheadAttention` takes timm's fused-qkv eps (correction)](findings_log.md#2026-11-24--packed-nnmultiheadattention-takes-timms-fused-qkv-eps-correction)
- [Inits float on joint rays where a dim crosses the axes; the heads coordinates agree](findings_log.md#2026-11-24--inits-float-on-joint-rays-where-a-dim-crosses-the-axes-the-heads-coordinates-agree)
- [Attention's rules depend on the coordinates of the heads axis](findings_log.md#2026-11-24--attentions-rules-depend-on-the-coordinates-of-the-heads-axis) (resolved above)
- [#464's ReLU fixture: conformance read zero-init biases at their grown size at init](findings_log.md#2026-11-25--464s-relu-fixture-conformance-read-zero-init-biases-at-their-grown-size-at-init)
- [#464's fixed-hidden GLU / fixed-rank bottleneck misses are crossovers and step-one readings](findings_log.md#2026-11-25--464s-fixed-hidden-glu--fixed-rank-bottleneck-misses-are-crossovers-and-step-one-readings)
- [The fuzzer's attention-score misses were the first step compared with trained readings](findings_log.md#2026-11-25--the-fuzzers-attention-score-misses-were-the-first-step-compared-with-trained-readings)
- [archfuzz's "unexpected zero RMS" crashes were the module loss's constant cotangent, not structural zeros](findings_log.md#2026-11-25--archfuzzs-unexpected-zero-rms-crashes-were-the-module-losss-constant-cotangent-not-structural-zeros)
- [A concrete oracle and review refute primitive declarations and asserting defaults](findings_log.md#2026-11-24--a-concrete-oracle-and-review-refute-primitive-declarations-and-asserting-defaults)
- [Random-architecture fuzzing on master: 14 minimal repros; counts are coverage, not a defect rate](findings_log.md#2026-11-25--random-architecture-fuzzing-on-master-14-minimal-repros-counts-are-coverage-not-a-defect-rate)
- [Float edge cases decided coefficients, crossovers and LP verdicts on master](findings_log.md#2026-11-24--float-edge-cases-decided-coefficients-crossovers-and-lp-verdicts-on-master)
- [κ's rounding is an estimated component; replica locality is proved from the graph](findings_log.md#2026-11-24--κs-rounding-is-an-estimated-component-replica-locality-is-proved-from-the-graph)
- [The three-width particle bias is refuted as a bound; embedding replicas off the shared-id event are exact zeros](findings_log.md#2026-11-24--the-three-width-particle-bias-is-refuted-as-a-bound-embedding-replicas-off-the-shared-id-event-are-exact-zeros)
- [Probe (one seed): GDN's R3 refusal came from the pilot step; the piloted step is now shrunk into the smooth region](findings_log.md#2026-11-24--probe-one-seed-gdns-r3-refusal-came-from-the-pilot-step-the-piloted-step-is-now-shrunk-into-the-smooth-region)
- [Blind wave 7's eps classes: cancelling paths, SOAP's fused share, pre-stack depth](findings_log.md#2026-11-24--blind-wave-7s-eps-classes-cancelling-paths-soaps-fused-share-pre-stack-depth)
- [A static checker for the recurring review classes: calibrated precision and the real bugs it found](findings_log.md#2026-11-24--a-static-checker-for-the-recurring-review-classes-calibrated-precision-and-the-real-bugs-it-found)
- [The floored divisor's limit row moved its own branch; coefficients past the crossover are undetermined](findings_log.md#2026-11-24--the-floored-divisors-limit-row-moved-its-own-branch-coefficients-past-the-crossover-are-undetermined)
- [#426's zoo Llama rope-path and BERT attention-gradient misses were the training reading](findings_log.md#2026-11-24--426s-zoo-llama-rope-path-and-bert-attention-gradient-misses-were-the-training-reading)
- [On train v44 the understate band re-selects 0.09, not #432's 0.08](findings_log.md#2026-11-24--on-train-v44-the-understate-band-re-selects-009-not-432s-008)
- [A shared target mean sets the collision P_eff at real batch sizes](findings_log.md#2026-11-24--a-shared-target-mean-sets-the-collision-p_eff-at-real-batch-sizes)
- [A stream map's transport is stated, not proved](findings_log.md#2026-11-24--a-stream-maps-transport-is-stated-not-proved)
- [A stream map's transport is a telescoping product, for one normaliser per sublayer](findings_log.md#2026-11-24--a-stream-maps-transport-is-a-telescoping-product-for-one-normaliser-per-sublayer)
- [A clamp's branch on untracked particle noise is stated, not refused; GDN arm (d) at B = 1 now reaches R3](findings_log.md#2026-11-24--a-clamps-branch-on-untracked-particle-noise-is-stated-not-refused-gdn-arm-d-at-b--1-now-reaches-r3)
- [Paper-error audit corrections: several recorded "paper errors" were ours](findings_log.md#2026-11-24--paper-error-audit-corrections-several-recorded-paper-errors-were-ours)
- [Metamorphic gap (d) is closed on master: a conv bias before BatchNorm stays unstepped through a double transpose](findings_log.md#2026-11-24--metamorphic-gap-d-is-closed-on-master-a-conv-bias-before-batchnorm-stays-unstepped-through-a-double-transpose)
- [At c = 10 the horizon reading's loss-optimal decay is flat over depth, the fixed-point one's drifts (descriptive)](findings_log.md#2026-11-24--at-c--10-the-horizon-readings-loss-optimal-decay-is-flat-over-depth-the-fixed-point-ones-drifts-descriptive)
- [A decayed group's radius fell twice as fast as its box; a learnable teacher is the plausible cause](findings_log.md#2026-11-24--a-decayed-groups-radius-fell-twice-as-fast-as-its-box-a-learnable-teacher-is-the-plausible-cause)
- [A multi-stream mixing's own gradient is a bound on every stream, not only from exact copies](findings_log.md#2026-11-24--a-multi-stream-mixings-own-gradient-is-a-bound-on-every-stream-not-only-from-exact-copies)
- [Pooled parameter rows averaged blocks the derivation calls null](findings_log.md#2026-11-24--pooled-parameter-rows-averaged-blocks-the-derivation-calls-null)
- [The conformance slope moved with the entries a seed averages over](findings_log.md#2026-11-24--the-conformance-slope-moved-with-the-entries-a-seed-averages-over)
- [HF Llama / ViT engine vs tuned SP restated as paired differences; the "within tolerance" verdict used the removed range rule](findings_log.md#2026-11-24--hf-llama--vit-engine-vs-tuned-sp-restated-as-paired-differences-the-within-tolerance-verdict-used-the-removed-range-rule)
- [Arm (d)'s GDN κ: ShortConv and kept pass values were the cost; at V/2 GDN refuses at every batch](findings_log.md#2026-11-24--arm-ds-gdn-κ-shortconv-and-kept-pass-values-were-the-cost-at-v2-gdn-refuses-at-every-batch)
- [`norm eps dominance` was false on release GDN and unnecessary there; a floored divisor reads its base branch](findings_log.md#2026-11-23--norm-eps-dominance-was-false-on-release-gdn-and-unnecessary-there-a-floored-divisor-reads-its-base-branch)
- [The sign crossover reads the token-collision P_eff, not the hard use count](findings_log.md#2026-11-23--the-sign-crossover-reads-the-token-collision-p_eff-not-the-hard-use-count)
- [A post-norm block's stream ended at its first norm](findings_log.md#2026-11-23--a-post-norm-blocks-stream-ended-at-its-first-norm)
- [A bias before BatchNorm behind a position merge is loss-invariant](findings_log.md#2026-11-23--a-bias-before-batchnorm-behind-a-position-merge-is-loss-invariant)
- [Coverage failures diagnosed: a gradient compared at the wrong reading; the replica's width misses open](findings_log.md#2026-11-23--coverage-failures-diagnosed-a-gradient-compared-at-the-wrong-reading-the-replicas-width-misses-open)
- [Post-norm stacks along depth: the norm after a block's last add is read once; its gain needs lr L^-1](findings_log.md#2026-11-23--post-norm-stacks-along-depth-the-norm-after-a-blocks-last-add-is-read-once-its-gain-needs-lr-l-1)
- [Conformance coverage map: identifying checks catch post-norm depth; a loss-invariant class is caught](findings_log.md#2026-11-23--conformance-coverage-map-identifying-checks-catch-post-norm-depth-a-loss-invariant-class-is-caught)
- [One-step conformance is blind to a misread residual; a class's own step sees it](findings_log.md#2026-11-23--one-step-conformance-is-blind-to-a-misread-residual-a-classs-own-step-sees-it)
- [A depth read's query gradient counted its sources twice](findings_log.md#2026-11-23--a-depth-reads-query-gradient-counted-its-sources-twice)
- [Metamorphic rewrites: seven structure-reading gaps, fused slices equal up to exact rescalings](findings_log.md#2026-11-23--metamorphic-rewrites-seven-structure-reading-gaps-fused-slices-equal-up-to-exact-rescalings)
- [Adam eps along duration: Complete(d)P's sqrt(D) is Malladi's batch rule, a differing assumption](findings_log.md#2026-11-23--adam-eps-along-duration-completedps-sqrtd-is-malladis-batch-rule-a-differing-assumption)
- [The fuzzer's two-sided band re-pinned to the calibrated 0.18; on train v43 both bands re-select far wider](findings_log.md#2026-11-22--the-fuzzers-two-sided-band-re-pinned-to-the-calibrated-018-on-train-v43-both-bands-re-select-far-wider)
- [At a fixed eps a normaliser's sub-eps heads are draws of the eps-regularised law](findings_log.md#2026-11-20--at-a-fixed-eps-a-normalisers-sub-eps-heads-are-draws-of-the-eps-regularised-law)
- [HORTH holds at Gaussian init for the pre-norm ReLU MLP](findings_log.md#2026-11-21--horth-holds-at-gaussian-init-for-the-pre-norm-relu-mlp)
- [A bias before training-mode BatchNorm got coefficients (blind test P157, cnn)](findings_log.md#2026-11-21--a-bias-before-training-mode-batchnorm-got-coefficients-blind-test-p157-cnn)
- [The Sinkhorn-balanced step is a position sum, not a flat spectrum](findings_log.md#2026-11-20--the-sinkhorn-balanced-step-is-a-position-sum-not-a-flat-spectrum)
- [HDEPTH holds for any Adam history at Gaussian init for the pre-norm ReLU MLP](findings_log.md#2026-11-20--hdepth-holds-for-any-adam-history-at-gaussian-init-for-the-pre-norm-relu-mlp)
- [HDEPTH reduces to an init-only Hölder bound; HS1 is false for ReLU](findings_log.md#2026-11-20--hdepth-reduces-to-an-init-only-hölder-bound-hs1-is-false-for-relu)
- [The unit gauge ran muP on the traced path; it now executes unit scaling there](findings_log.md#2026-11-20--the-unit-gauge-ran-mup-on-the-traced-path-it-now-executes-unit-scaling-there)
- [Adam eps read gates zero at init as random (blind test P155)](findings_log.md#2026-11-20--adam-eps-read-gates-zero-at-init-as-random-blind-test-p155)
- [The depth factor is the finite-depth law Q(L)^-1/2 at a run-stated rho](findings_log.md#2026-11-19--the-depth-factor-is-the-finite-depth-law-ql-12-at-a-run-stated-rho)
- [The depth exponent is selected by the blocks' common share: a stated family, a finite-depth crossover](findings_log.md#2026-11-19--the-depth-exponent-is-selected-by-the-blocks-common-share-a-stated-family-a-finite-depth-crossover)
- [A depth stack is a residual stream read over n: Block AttnRes takes its pre-norm twin's depth rule](findings_log.md#2026-11-19--a-depth-stack-is-a-residual-stream-read-over-n-block-attnres-takes-its-pre-norm-twins-depth-rule)
- [The finite-K readout term b_⊥: zero behind the final norm, the gain's κ; the in-span share is missing](findings_log.md#2026-11-19--the-finite-k-readout-term-b_-zero-behind-the-final-norm-the-gains-κ-the-in-span-share-is-missing)
- [A broadcast stack's change rule over-read its built term by G^1/2](findings_log.md#2026-11-19--a-broadcast-stacks-change-rule-over-read-its-built-term-by-g12)
- [SOAP's flat reading needs a diagonal gradient above eigh's roundoff; Sign(M) of fixed terms is rank Θ(1)](findings_log.md#2026-11-19--soaps-flat-reading-needs-a-diagonal-gradient-above-eighs-roundoff-signm-of-fixed-terms-is-rank-θ1)
- [The duration lr's token power is an asserted exponent γ_D; the batch power needs only noise dominance](findings_log.md#2026-11-19--the-duration-lrs-token-power-is-an-asserted-exponent-γ_d-the-batch-power-needs-only-noise-dominance)
- [Stream gradients' least fixed point is solved exactly; V4.1's coupled router rules diverge; its mHC jump is real](findings_log.md#2026-11-19--stream-gradients-least-fixed-point-is-solved-exactly-v41s-coupled-router-rules-diverge-its-mhc-jump-is-real)
- [Top-k attention's selected-set boundary and auxiliary loss](findings_log.md#2026-11-19--top-k-attentions-selected-set-boundary-and-auxiliary-loss)
- [Pool's shared input at random logits](findings_log.md#2026-11-19--pools-shared-input-at-random-logits)
- [Attention's realised query Gram](findings_log.md#2026-11-19--attentions-realised-query-gram)
- [V4.1's own step on mHC's projection is UnitRMS, which declares no row-block share](findings_log.md#2026-11-19--v41s-own-step-on-mhcs-projection-is-unitrms-which-declares-no-row-block-share)
- [DeepSeek-V4.1's own optimizer by structure: head-wise queries, Muon on every non-table matrix](findings_log.md#2026-11-19--deepseek-v41s-own-optimizer-by-structure-head-wise-queries-muon-on-every-non-table-matrix)
- [A fixed rank above one is flat, not rank one](findings_log.md#2026-11-19--a-fixed-rank-above-one-is-flat-not-rank-one)
- [The understate gate's held-out over fires were derived crossover biases read as exponent errors](findings_log.md#2026-11-24--the-understate-gates-held-out-over-fires-were-derived-crossover-biases-read-as-exponent-errors)
- [Top-k swaps at init: beta = 1 uniformly in N and k for Gaussian scores](findings_log.md#2026-11-19--top-k-swaps-at-init-beta--1-uniformly-in-n-and-k-for-gaussian-scores)
- [A polar router step concentrates on its selected rows](findings_log.md#2026-11-19--a-polar-router-step-concentrates-on-its-selected-rows-the-unsplit-router-refusal-was-a-missing-nk12)
- [Sinkhorn's backward is two-sided off the gauge; its defects cross over per mode; row-coupled slice shares are derived](findings_log.md#2026-11-19--sinkhorns-backward-is-two-sided-off-the-gauge-its-defects-cross-over-per-mode-row-coupled-slice-shares-are-derived)
- [P60b and P60c certify product scales by shape or within a query budget, which realistic runs exceed](findings_log.md#2026-11-19--p60b-and-p60c-certify-product-scales-by-shape-or-within-a-query-budget-which-realistic-runs-exceed)
- [Trained normalised-stream transport is refuted as stated (P55)](findings_log.md#2026-11-18--trained-normalised-stream-transport-is-refuted-as-stated-p55)
- [The duration lr rests on a run premise (matched D / B_simple) that measured runs violate; √B holds inside its regime](findings_log.md#2026-11-18--the-duration-lr-rests-on-a-run-premise-matched-d--b_simple-that-measured-runs-violate-b-holds-inside-its-regime)
- [Adam's batch and duration lr optima miss the engine's rule at the tiny-model operating point; the cause is open](findings_log.md#2026-11-18--adams-batch-and-duration-lr-optima-miss-the-engines-rule-at-the-tiny-model-operating-point-the-cause-is-open)
- [A model-level loss-rate κ does not predict optimal-lr shifts](findings_log.md#2026-11-18--a-model-level-loss-rate-κ-does-not-predict-optimal-lr-shifts)
- [SGD's normaliser-tail threshold refuses gradients read only once](findings_log.md#2026-11-18--sgds-normaliser-tail-threshold-refuses-gradients-read-only-once)
- [A product of two copied streams misses the executed Adam step](findings_log.md#2026-11-18--a-product-of-two-copied-streams-misses-the-executed-adam-step)
- [Kimi K3's frozen rows hid three issue kinds; a case split's memory was its memo](findings_log.md#2026-11-17--kimi-k3s-frozen-rows-hid-three-issue-kinds-a-case-splits-memory-was-its-memo)
- [A pool's logit maps carry its bias's init-noise deviation: not a finite-size bend](findings_log.md#2026-11-17--a-pools-logit-maps-carry-its-biass-init-noise-deviation-not-a-finite-size-bend)
- [The routed product's ρ is derived in three regimes (P = 1); the fitted 1/16 is retracted](findings_log.md#2026-11-16--the-routed-products-ρ-is-derived-in-three-regimes-p--1-the-fitted-116-is-retracted)
- [Copies' gradients and updates are read as independent, and softmax without keys: five live under-statements](findings_log.md#2026-11-16--copies-gradients-and-updates-are-read-as-independent-and-softmax-without-keys-five-live-under-statements)
- [ε's init reading is the shipped network's; Shampoo's spike and Muon's momentum coherence are not ε](findings_log.md#2026-11-16--εs-init-reading-is-the-shipped-networks-shampoos-spike-and-muons-momentum-coherence-are-not-ε)
- [mHC's first-step copy deficit was Adam's eps damping](findings_log.md#2026-11-16--mhcs-first-step-copy-deficit-was-adams-eps-damping)
- [A gradient order resting on the training-built alignment is read beyond the rules](findings_log.md#2026-11-16--a-gradient-order-resting-on-the-training-built-alignment-is-read-beyond-the-rules)
- [SGD's lr sized at the onset recurrence's peak: the "at init" gaps are onsets, measured short](findings_log.md#2026-11-16--sgds-lr-sized-at-the-onset-recurrences-peak-the-at-init-gaps-are-onsets-measured-short)
- [Channel-law review: a stream start passed its input's law, and few nodes missed many fan-ins](findings_log.md#2026-11-16--channel-law-review-a-stream-start-passed-its-inputs-law-and-few-nodes-missed-many-fan-ins)
- [A norm on a gate's chain passes its channel law as a sphere projection](findings_log.md#2026-11-15--a-norm-on-a-gates-chain-passes-its-channel-law-as-a-sphere-projection)
- [Fixed-rank keys' erasure horizon is r/h; it explains neither delta-rule shortfall](findings_log.md#2026-11-15--fixed-rank-keys-erasure-horizon-is-rh-it-explains-neither-delta-rule-shortfall)
- [ε sized at its run's smallest gradient: KDA's decay path agrees with the TP limit](findings_log.md#2026-11-15--ε-sized-at-its-runs-smallest-gradient-kdas-decay-path-agrees-with-the-tp-limit)
- [A gate's channel law moves the delta rule's init energy, also for a per-head decay](findings_log.md#2026-11-15--a-gates-channel-law-moves-the-delta-rules-init-energy-also-for-a-per-head-decay)
- [A mean over positions reads the data's parity](findings_log.md#2026-11-16--a-mean-over-positions-reads-the-datas-parity)
- [A fused qkv bias's key slice has no gradient: dense gradient support is refuted there](findings_log.md#2026-11-16--a-fused-qkv-biass-key-slice-has-no-gradient-dense-gradient-support-is-refuted-there)
- [Any sum into no growing dim dilutes its reads, not only a contract](findings_log.md#2026-11-16--any-sum-into-no-growing-dim-dilutes-its-reads-not-only-a-contract)
- [A hand demand rule placed OLMoE's dead padding row on the wrong entries](findings_log.md#2026-11-15--a-hand-demand-rule-placed-olmoes-dead-padding-row-on-the-wrong-entries)
- [A read through a fixed number of width sums does not make a product coherent](findings_log.md#2026-11-15--a-read-through-a-fixed-number-of-width-sums-does-not-make-a-product-coherent)
- [A product's per-dim CLT needs a source no two terms differing along the dim share](findings_log.md#2026-11-15--a-products-per-dim-clt-needs-a-source-no-two-terms-differing-along-the-dim-share)
- [Rope reads each entry and its pair, not its whole input](findings_log.md#2026-11-15--rope-reads-each-entry-and-its-pair-not-its-whole-input)
- [A sum's init coherence is per summed dim: C√B sums derive, a copied weight's contract no longer under-states](findings_log.md#2026-11-15--a-sums-init-coherence-is-per-summed-dim-cb-sums-derive-a-copied-weights-contract-no-longer-under-states)
- [Coarsened built sweeps need a work bound](findings_log.md#2026-11-16--coarsened-built-sweeps-need-a-work-bound)
- [Held inits under-read joint built shares](findings_log.md#2026-11-15--held-inits-under-read-joint-built-shares)
- [The training-reading routed change along MoE granularity: a base-constant mix and unattained alignment](findings_log.md#2026-11-15--the-training-reading-routed-change-along-moe-granularity-a-base-constant-mix-and-unattained-alignment)
- [A per-copy weight the loss reads through does not separate copies; a readout does](findings_log.md#2026-11-15--a-per-copy-weight-the-loss-reads-through-does-not-separate-copies-a-readout-does)
- [A cancellation onto pruned orders read as a decided zero](findings_log.md#2026-11-15--a-cancellation-onto-pruned-orders-read-as-a-decided-zero)
- [A depth stack's gradients: every entry was read at the typical entry's](findings_log.md#2026-11-15--a-depth-stacks-gradients-every-entry-was-read-at-the-typical-entrys)
- [A parameter's gradient is its uses' mean times their positions over the loss's](findings_log.md#2026-11-15--a-parameters-gradient-is-its-uses-mean-times-their-positions-over-the-losss)
- [Totality is derived from the Lean statement: most undeclared read claims are not total](findings_log.md#2026-11-15--totality-is-derived-from-the-lean-statement-most-undeclared-read-claims-are-not-total)
- [A normalised read of several streams loses a direction no share carries](findings_log.md#2026-11-16--a-normalised-read-of-several-streams-loses-a-direction-no-share-carries)
- [mHC's gated norms derive conditioned on the gates' latent](findings_log.md#2026-11-15--mhcs-gated-norms-derive-conditioned-on-the-gates-latent)
- [mHC's gated norms need a joint law, not the gate law](findings_log.md#2026-11-15--mhcs-gated-norms-need-a-joint-law-not-the-gate-law)
- [attend gates where its weights' noise or the values' Gram stays random](findings_log.md#2026-11-15--attend-gates-where-its-weights-noise-or-the-values-gram-stays-random)
- [κ's particle bias is a series in K/N; paired ratios across architectures](findings_log.md#2026-11-16--κs-particle-bias-is-a-series-in-kn-paired-ratios-across-architectures)
- [κ's bound covers the limit, not a finite width whose logits are saturated; refusals per dependency](findings_log.md#2026-11-15--κs-bound-covers-the-limit-not-a-finite-width-whose-logits-are-saturated-refusals-per-dependency)
- [κ's stencil must stay analytic; the particle bias is 1/V from V = 4](findings_log.md#2026-11-15--κs-stencil-must-stay-analytic-the-particle-bias-is-1v-from-v--4)
- [κ from the TP limit: held-out, bounded; the delta rule's output norm refuses the gradient through it](findings_log.md#2026-11-14--κ-from-the-tp-limit-held-out-bounded-the-delta-rules-output-norm-refuses-the-gradient-through-it)
- [κ is b / a of the loss's quadratic model; ratios only under a Jacobian-only rescale](findings_log.md#2026-11-14--κ-is-b--a-of-the-losss-quadratic-model-ratios-only-under-a-jacobian-only-rescale)
- [One rule for a norm's statistic: per-use factors and atoms at 0 are refused](findings_log.md#2026-11-14--one-rule-for-a-norms-statistic-per-use-factors-and-atoms-at-0-are-refused)
- [A norm statistic scaled by gates reaching 0 is refused, not read at its mean](findings_log.md#2026-11-14--a-norm-statistic-scaled-by-gates-reaching-0-is-refused-not-read-at-its-mean)
- [Pool's shared input derived: the logit map's energy is a + b · paired / energy](findings_log.md#2026-11-14--pools-shared-input-derived-the-logit-maps-energy-is-a--b--paired--energy)
- [The demo qk pair's κ ratios match the measured first step; the final norm gain's κ is 0.41 of it](findings_log.md#2026-11-12--the-demo-qk-pairs-κ-ratios-match-the-measured-first-step-the-final-norm-gains-κ-is-041-of-it)
- [mHC first steps: copied streams as second moments along fixed axes; Sinkhorn by quadrature](findings_log.md#2026-11-12--mhc-first-steps-copied-streams-as-second-moments-along-fixed-axes-sinkhorn-by-quadrature)
- [QK-norm's κ sign flip: a norm's backward read 1/E m for E 1/m](findings_log.md#2026-11-12--qk-norms-κ-sign-flip-a-norms-backward-read-1e-m-for-e-1m)
- [A sink's first-step gradient is mostly its population part; feature and sink softmaxes get κ](findings_log.md#2026-11-12--a-sinks-first-step-gradient-is-mostly-its-population-part-feature-and-sink-softmaxes-get-κ)
- [Pool's first step: block rows hold; one input's values and logits break gradient independence by (r − 1)/D_eff](findings_log.md#2026-11-12--pools-first-step-block-rows-hold-one-inputs-values-and-logits-break-gradient-independence-by-r--1d_eff)
- [A feature slice's zero padding is a per-row law: the diluted mean square alone doubles Adam's gain](findings_log.md#2026-11-12--a-feature-slices-zero-padding-is-a-per-row-law-the-diluted-mean-square-alone-doubles-adams-gain)
- [A sum over a non-odd map of dense data is coherent](findings_log.md#2026-11-15--a-sum-over-a-non-odd-map-of-dense-data-is-coherent)
- [A refused limit decided rows; refusals are now scoped to the rows reading them](findings_log.md#2026-11-14--a-refused-limit-decided-rows-refusals-are-now-scoped-to-the-rows-reading-them)
- [The share certificate rests on a nested-share premise; the descent can return the largest fixed point](findings_log.md#2026-11-13--the-share-certificate-rests-on-a-nested-share-premise-the-descent-can-return-the-largest-fixed-point)
- [A built share is certified by T(s) <= s, not by the side the iteration starts from](findings_log.md#2026-11-12--a-built-share-is-certified-by-ts--s-not-by-the-side-the-iteration-starts-from)
- [A jumping built share has no envelope; the per-axis product under-read it, a pre-fixed point bounds it](findings_log.md#2026-11-12--a-jumping-built-share-has-no-envelope-the-per-axis-product-under-read-it-a-pre-fixed-point-bounds-it)
- [Engine credit counts only claims shown to cover the engine's reads; undeclared bounds no longer count](findings_log.md#2026-11-12--engine-credit-counts-only-claims-shown-to-cover-the-engines-reads-undeclared-bounds-no-longer-count)
- [A feature sum over a shared source reads coherent and states it; lineage follows the executed axes](findings_log.md#2026-11-12--a-feature-sum-over-a-shared-source-reads-coherent-and-states-it-lineage-follows-the-executed-axes)
- [TP update cancellation and uncertainty states](findings_log.md#2026-11-12--tp-update-cancellation-and-uncertainty-states)
- [TP selector uncertainty needs more than first-order errors](findings_log.md#2026-11-12--tp-selector-uncertainty-needs-more-than-first-order-errors)
- [Particle-noise flags have no established calibration boundary](findings_log.md#2026-11-12--particle-noise-flags-have-no-established-calibration-boundary)
- [Llama's stream reaches are non-additive at width 128; the width trend is open](findings_log.md#2026-11-11--llamas-stream-reaches-are-non-additive-at-width-128-the-width-trend-is-open)
- [The norm backward is conditional at init: parity certificates are unsound through contractions](findings_log.md#2026-11-11--the-norm-backward-is-conditional-at-init-parity-certificates-are-unsound-through-contractions)
- [The particle-noise test is anti-conservative at 64 per unit: its O(1/N^2) term](findings_log.md#2026-11-11--the-particle-noise-test-is-anti-conservative-at-64-per-unit-its-o1n2-term)
- [Copy-axis under-states removed: a broadcast bias, a fixed-head norm of copies, a contract of copies](findings_log.md#2026-11-13--copy-axis-under-states-removed-a-broadcast-bias-a-fixed-head-norm-of-copies-a-contract-of-copies)
- [Stored gradient sums keep RBI everywhere: Theorem 1A discharges nothing](findings_log.md#2026-11-12--stored-gradient-sums-keep-rbi-everywhere-theorem-1a-discharges-nothing)
- [One weight along a prefix axis is a copy where its input correlates; the binary coherence verdict leaves open cases](findings_log.md#2026-11-12--one-weight-along-a-prefix-axis-is-a-copy-where-its-input-correlates-the-binary-coherence-verdict-leaves-open-cases)
- [KDA's decay bottleneck takes μP's rules; Adam's ε leaves it lazy in the limit (open)](findings_log.md#2026-11-12--kdas-decay-bottleneck-takes-μps-rules-adams-ε-leaves-it-lazy-in-the-limit-open)
- [Along MoE granularity the routed sum's coherence moves no coefficient; dw·dv is not uncorrelated](findings_log.md#2026-11-12--along-moe-granularity-the-routed-sums-coherence-moves-no-coefficient-dwdv-is-not-uncorrelated)
- [Gaussian attention moments need a head bound; finite-window gates remain uncalibrated](findings_log.md#2026-11-12--gaussian-attention-moments-need-a-head-bound-finite-window-gates-remain-uncalibrated)
- [Exact polar has a rank-independent operator bound](findings_log.md#2026-11-12--exact-polar-has-a-rank-independent-operator-bound)
- [Cached Gram roots refute entry-based rank discharge](findings_log.md#2026-11-12--cached-gram-roots-refute-entry-based-rank-discharge)
- [Rank probes must reduce the counted rank](findings_log.md#2026-11-12--rank-probes-must-reduce-the-counted-rank)
- [The desiderata are never derived: four break-it rounds refuted the absorbed-change reading](findings_log.md#2026-11-12--the-desiderata-are-never-derived-four-break-it-rounds-refuted-the-absorbed-change-reading)
- [Three readings were unstated: copy sums, fixed-fan-out readouts, Gaussian gradient laws](findings_log.md#2026-11-11--three-readings-were-unstated-copy-sums-fixed-fan-out-readouts-gaussian-gradient-laws)
- [Theorem 1A bounds per-vector norms, not sums](findings_log.md#2026-11-11--theorem-1a-bounds-per-vector-norms-not-sums)
- [The P36 overlap: per contracted Gram, at corresponding positions; one joint read unresolved](findings_log.md#2026-11-11--the-p36-overlap-per-contracted-gram-at-corresponding-positions-one-joint-read-unresolved)
- [A nonzero Z-dot coefficient does not make the limit non-Gaussian](findings_log.md#2026-11-10--a-nonzero-z-dot-coefficient-does-not-make-the-limit-non-gaussian)
- [A norm's output gradient at init can have a Theta(1) radial share, not 1 over n](findings_log.md#2026-11-10--a-norms-output-gradient-at-init-can-have-a-theta1-radial-share-not-1-over-n)
- [The Lean ordered sandwich reaches no engine graph](findings_log.md#2026-11-10--the-lean-ordered-sandwich-reaches-no-engine-graph)
- [A transposed use's Z-dot term can exceed its CLT term and, out of order, cancel it](findings_log.md#2026-11-10--a-transposed-uses-z-dot-term-can-exceed-its-clt-term-and-out-of-order-cancel-it)
- [Two unsound discharges: a fixed member count under a biased selection, and slices without spread energy](findings_log.md#2026-11-10--two-unsound-discharges-a-fixed-member-count-under-a-biased-selection-and-slices-without-spread-energy)
- [A dependence analysis discharges 0.56 assumptions per model, not the estimated 1.1–1.25](findings_log.md#2026-11-09--a-dependence-analysis-discharges-056-assumptions-per-model-not-the-estimated-11125)
- [A Muon router is refused at every reading; a mean-zero write through a per-layer buffer is stated](findings_log.md#2026-11-11--a-muon-router-is-refused-at-every-reading-a-mean-zero-write-through-a-per-layer-buffer-is-stated)
- [A refused desideratum reading a held divisor is met from a lower start](findings_log.md#2026-11-11--a-refused-desideratum-reading-a-held-divisor-is-met-from-a-lower-start)
- [p29–p35 triage: two silent tp bugs, the rest stated-assumption fixes](findings_log.md#2026-11-11--p29p35-triage-two-silent-tp-bugs-the-rest-stated-assumption-fixes)
- [Attention reads its score-value covariance, m + lambda P, exponents only](findings_log.md#2026-11-10--attention-reads-its-score-value-covariance-m--lambda-p-exponents-only)
- [The held reads' fixed point is exact only on the axes after coupled rules](findings_log.md#2026-11-10--the-held-reads-fixed-point-is-exact-only-on-the-axes-after-coupled-rules)
- [Independent gradients hold the decay radius only when centred](findings_log.md#2026-11-10--independent-gradients-hold-the-decay-radius-only-when-centred)
- [Centring does not make Adam's susceptibility positive: a centred three-point law makes it negative](findings_log.md#2026-11-10--centring-does-not-make-adams-susceptibility-positive-a-centred-three-point-law-makes-it-negative)
- [Sign's susceptibility exists iff the filtered state's law has a positive density at zero](findings_log.md#2026-11-10--signs-susceptibility-exists-iff-the-filtered-states-law-has-a-positive-density-at-zero)
- [A readout's homogeneity does not fix its response degree](findings_log.md#2026-11-10--a-readouts-homogeneity-does-not-fix-its-response-degree)
- [Fixed-memory and fast-state limits carry a nonzero Poisson-corrector drift](findings_log.md#2026-11-10--fixed-memory-and-fast-state-limits-carry-a-nonzero-poisson-corrector-drift)
- [A run-clock tail carrying the filter's DC gain blocks a parameter-only diffusion](findings_log.md#2026-11-10--a-run-clock-tail-carrying-the-filters-dc-gain-blocks-a-parameter-only-diffusion)
- [A converging Adam run can have a divergent terminal eighth moment](findings_log.md#2026-11-10--a-converging-adam-run-can-have-a-divergent-terminal-eighth-moment)
- [Slow and hybrid limits read the second moment over its bias correction](findings_log.md#2026-11-10--slow-and-hybrid-limits-read-the-second-moment-over-its-bias-correction)
- [Step RMS, step diffusion and the beta clock are readings, not identities](findings_log.md#2026-11-10--step-rms-step-diffusion-and-the-beta-clock-are-readings-not-identities)
- [Decay equilibrium's K_a = Theta(1) holds for tangent linear momentum, not for unbiased noise or sign steps](findings_log.md#2026-11-10--decay-equilibriums-k_a--theta1-holds-for-tangent-linear-momentum-not-for-unbiased-noise-or-sign-steps)
- [Adam's worst-case step is clock-uniform only on stable beta pairs; AdEMAMix's defaults are unbounded](findings_log.md#2026-11-10--adams-worst-case-step-is-clock-uniform-only-on-stable-beta-pairs-ademamixs-defaults-are-unbounded)
- [A fixed offset or scalar scale on the scores kept the key bias live](findings_log.md#2026-11-10--a-fixed-offset-or-scalar-scale-on-the-scores-kept-the-key-bias-live)
- [The series window is per coordinate: a coordinate zero at the top order keeps its own leading terms](findings_log.md#2026-11-10--the-series-window-is-per-coordinate-a-coordinate-zero-at-the-top-order-keeps-its-own-leading-terms)
- [Trained attention at the critical keys rate concentrates after three updates; score convergence for every fixed T](findings_log.md#2026-11-10--trained-attention-at-the-critical-keys-rate-concentrates-after-three-updates-score-convergence-for-every-fixed-t)
- [Spread attention's derivative needs an exact noncancellation condition; uniformly over realizable Grams, one-step convergence over keys <= width^gamma holds iff gamma < 1/(2 beta)](findings_log.md#2026-11-10--spread-attentions-derivative-needs-an-exact-noncancellation-condition-uniformly-over-realizable-grams-one-step-convergence-over-keys--widthgamma-holds-iff-gamma--12-beta)
- [No lr exponent along the keys holds for every token Gram and loss; Gaussian scores spread without C / keys](findings_log.md#2026-11-10--no-lr-exponent-along-the-keys-holds-for-every-token-gram-and-loss-gaussian-scores-spread-without-c--keys)
- [Fully trained head-score maxima are polylogarithmic at every fixed step; stable queries are not automatic](findings_log.md#2026-11-10--fully-trained-head-score-maxima-are-polylogarithmic-at-every-fixed-step-stable-queries-are-not-automatic)
- [Uniform head scores are refuted as stated: head averages converge, maxima over heads grow polylogarithmically](findings_log.md#2026-11-10--uniform-head-scores-are-refuted-as-stated-head-averages-converge-maxima-over-heads-grow-polylogarithmically)
- [Step-one attainment is tr(A B_x) > 0, not a nonzero gradient; the rank window is non-strict](findings_log.md#2026-11-10--step-one-attainment-is-tra-b_x--0-not-a-nonzero-gradient-the-rank-window-is-non-strict)
- [Structure alone certifies no refutation of boundary avoidance](findings_log.md#2026-11-10--structure-alone-certifies-no-refutation-of-boundary-avoidance)
- [Gate 2.1's cost: a joint t across widths and a local estimand cut the seeds for 0.95 power 2–4×, at the double well's expense](findings_log.md#2026-11-10--gate-21s-cost-a-joint-t-across-widths-and-a-local-estimand-cut-the-seeds-for-095-power-24-at-the-double-wells-expense)
- [Executed optimizer state survives step normalisation; rank bounds read gain rules](findings_log.md#2026-11-09--executed-optimizer-state-survives-step-normalisation-rank-bounds-read-gain-rules)
- [The grown-map near-identity is not given by tested update gains](findings_log.md#2026-11-10--the-grown-map-near-identity-is-not-given-by-tested-update-gains)
- [The sign update's coherence is its actual response; tested-use noncancellation held on no draw-by-draw reading](findings_log.md#2026-11-10--the-sign-updates-coherence-is-its-actual-response-tested-use-noncancellation-held-on-no-draw-by-draw-reading)
- [A router under an unsplit (Muon) update is not derived, no longer stated](findings_log.md#2026-11-09--a-router-under-an-unsplit-muon-update-is-not-derived-no-longer-stated)
- [A parameter zero only by a cancellation in one use and cut in another was stepped](findings_log.md#2026-11-09--a-parameter-zero-only-by-a-cancellation-in-one-use-and-cut-in-another-was-stepped)
- [The multi-stream residual now checks its grown response near identity; a depth stack's push states it](findings_log.md#2026-11-09--the-multi-stream-residual-now-checks-its-grown-response-near-identity-a-depth-stacks-push-states-it)
- [Per-layer buffers were read as a CLT sum over depth, an under-estimate where their values coincide](findings_log.md#2026-11-09--per-layer-buffers-were-read-as-a-clt-sum-over-depth-an-under-estimate-where-their-values-coincide)
- [Gemma 3's sandwich norms run eps-dominated at a width-constant moment: base constants, not exponents](findings_log.md#2026-11-09--gemma-3s-sandwich-norms-run-eps-dominated-at-a-width-constant-moment-base-constants-not-exponents)
- [Three bounds the assumption triage tightened: eps above the noise, route crossings, the peak convention](findings_log.md#2026-11-09--three-bounds-the-assumption-triage-tightened-eps-above-the-noise-route-crossings-the-peak-convention)
- [Vanishing Z-dot was over-stated; spread routing is decided only over fixed members with positive, unbiased-selected scores](findings_log.md#2026-11-09--vanishing-z-dot-was-over-stated-spread-routing-is-decided-only-over-fixed-members-with-positive-unbiased-selected-scores)
- [Step damping and SGD's lr sizing read a state at no one time; a true-init step-1 gradient alone does not fix damping](findings_log.md#2026-11-09--step-damping-and-sgds-lr-sizing-read-a-state-at-no-one-time-a-true-init-step-1-gradient-alone-does-not-fix-damping)
- [A built gradient stops at a fixed-size tensor; a DeepSeek use whose built share outgrows the cap is pinned](findings_log.md#2026-11-09--a-built-gradient-stops-at-a-fixed-size-tensor-a-deepseek-use-whose-built-share-outgrows-the-cap-is-pinned)
- [Exact gate nulls: the two-cone lack of fit halves DeepSeek's gate-1a.1 seeds; Llama's count is set by its pilot; the divergence-valid drift gate is valid but powerless under divergence at 16 seeds](findings_log.md#2026-11-09--exact-gate-nulls-the-two-cone-lack-of-fit-halves-deepseeks-gate-1a1-seeds-llamas-count-is-set-by-its-pilot-the-divergence-valid-drift-gate-is-valid-but-powerless-under-divergence-at-16-seeds)
- [Attention's across meeting is in its init moment's rho term; refusing it dropped unit-gauge attention](findings_log.md#2026-11-09--attentions-across-meeting-is-in-its-init-moments-rho-term-refusing-it-dropped-unit-gauge-attention)
- [Stream transport is stated along the executed streams, not the whole sphere](findings_log.md#2026-11-09--stream-transport-is-stated-along-the-executed-streams-not-the-whole-sphere)
- [Conformance's cross-entropy does not execute the engine's loss seed](findings_log.md#2026-11-08--conformances-cross-entropy-does-not-execute-the-engines-loss-seed)
- [A coherent attention read is an upper bound where its logits shrink](findings_log.md#2026-11-08--a-coherent-attention-read-is-an-upper-bound-where-its-logits-shrink)
- [Attention over one input's maps reads its values' scale; an issue through ids](findings_log.md#2026-11-08--attention-over-one-inputs-maps-reads-its-values-scale-an-issue-through-ids)
- [A write repeated in every block adds coherently; its mean-zero rest does not](findings_log.md#2026-11-08--a-write-repeated-in-every-block-adds-coherently-its-mean-zero-rest-does-not)
- [A tied head's own fraction fixes Gemma's init logits; its embedding init is set by non_lazy](findings_log.md#2026-11-08--a-tied-heads-own-fraction-fixes-gemmas-init-logits-its-embedding-init-is-set-by-non_lazy)
- [The stream sweep's least fixed point is solved exactly where the threshold rule decides it; DeepSeek-V4.1's unsettled sweeps are jumps](findings_log.md#2026-11-08--the-stream-sweeps-least-fixed-point-is-solved-exactly-where-the-threshold-rule-decides-it-deepseek-v41s-unsettled-sweeps-are-jumps)
- [A random linear map of a sub-Gaussian input is not sub-Gaussian at every size](findings_log.md#2026-11-08--a-random-linear-map-of-a-sub-gaussian-input-is-not-sub-gaussian-at-every-size)
- (superseded 2026-11-09: the two-cone test does not depend on the normaliser) [Gate 1a.1's lack of fit is exact only with a normaliser independent of its seeds; its plug-in count moves up to 15×](findings_log.md#2026-11-07--gate-1a1s-lack-of-fit-is-exact-only-with-a-normaliser-independent-of-its-seeds-its-plug-in-count-moves-up-to-15)
- [A grid-read optimum's shape bias makes per-seed drift tests over-pass more as seeds grow; a score t on spline optima can test the wrong well](findings_log.md#2026-11-07--a-grid-read-optimums-shape-bias-makes-per-seed-drift-tests-over-pass-more-as-seeds-grow-a-score-t-on-spline-optima-can-test-the-wrong-well)
- [Gate 1a.1's confidence-bounded seed count covers the shipped gate's count but needs a pilot of about 48 seeds](findings_log.md#2026-11-07--gate-1a1s-confidence-bounded-seed-count-covers-the-shipped-gates-count-but-needs-a-pilot-of-about-48-seeds)
- [The toy's engine optimum drift shrinks with width and decays above 128 at 800 steps; weight decay explains it only partly](findings_log.md#2026-11-07--the-toys-engine-optimum-drift-shrinks-with-width-and-decays-above-128-at-800-steps-weight-decay-explains-it-only-partly)
- [The transport clause's raw branch RMS fails at fixed width; the floored normaliser carries it](findings_log.md#2026-11-07--the-transport-clauses-raw-branch-rms-fails-at-fixed-width-the-floored-normaliser-carries-it)
- [Attention's read of one input keeps a score-scale floor; pool's is coherent](findings_log.md#2026-11-07--attentions-read-of-one-input-keeps-a-score-scale-floor-pools-is-coherent)
- [A delta rule's keys and values of one input meet across positions; a self-query's own score is aligned](findings_log.md#2026-11-07--a-delta-rules-keys-and-values-of-one-input-meet-across-positions-a-self-querys-own-score-is-aligned)
- [Fuzzer C1 / C2: a loss over a scaled dim is not Θ(1) per coordinate; a trace's example sets the rank](findings_log.md#2026-11-07--fuzzer-c1--c2-a-loss-over-a-scaled-dim-is-not-θ1-per-coordinate-a-traces-example-sets-the-rank)
- [The TP limit reads dims per index space, not per name](findings_log.md#2026-11-07--the-tp-limit-reads-dims-per-index-space-not-per-name)
- [A one-source depth read's query takes no step; the engine reads it nonzero](findings_log.md#2026-11-07--a-one-source-depth-reads-query-takes-no-step-the-engine-reads-it-nonzero)
- [The q/k-norm gains' common part is attained under SGD, not shown under Adam](findings_log.md#2026-11-07--the-qk-norm-gains-common-part-is-attained-under-sgd-not-shown-under-adam)
- [Coupled widths: the shared data stream gives most of the seed-noise cut; nesting gives no gate-level gain](findings_log.md#2026-11-07--coupled-widths-the-shared-data-stream-gives-most-of-the-seed-noise-cut-nesting-gives-no-gate-level-gain)
- [The first test of the engine's weak-force duration rule: 0.33 against one half, unresolved between p23's cap and spectrum law](findings_log.md#2026-11-07--the-first-test-of-the-engines-weak-force-duration-rule-033-against-one-half-unresolved-between-p23s-cap-and-spectrum-law)
- [Task-80 probe reruns contradict the engine on GCN's readout, CLIP's logit_scale, GAT and Swin's score path (open)](findings_log.md#2026-11-07--task-80-probe-reruns-contradict-the-engine-on-gcns-readout-clips-logit_scale-gat-and-swins-score-path-open)
- [Step-0 forward rows are judged against the init-time forward](findings_log.md#2026-11-06--step-0-forward-rows-are-judged-against-the-init-time-forward)
- [A norm's eps crossover is carried per row; a change built through a fixed-size update is not built](findings_log.md#2026-11-06--a-norms-eps-crossover-is-carried-per-row-a-change-built-through-a-fixed-size-update-is-not-built)
- [Onset read every step at the grown forward; a zero-init parameter is zero at step 1](findings_log.md#2026-11-06--onset-read-every-step-at-the-grown-forward-a-zero-init-parameter-is-zero-at-step-1)
- [The engine's init forward is an upper bound downstream of an exact zero or a grown size](findings_log.md#2026-11-06--the-engines-init-forward-is-an-upper-bound-downstream-of-an-exact-zero-or-a-grown-size)
- [A sum over a growing dim conditions on fixed-size sources: W (Wᵀ c) is coherent](findings_log.md#2026-11-06--a-sum-over-a-growing-dim-conditions-on-fixed-size-sources-w-wᵀ-c-is-coherent)
- [Hyper-connections under Muon (F11): an init copy deviation the transient orders read as trained](findings_log.md#2026-11-06--hyper-connections-under-muon-f11-an-init-copy-deviation-the-transient-orders-read-as-trained)
- [A gate's training-built common part is real but below the limit's particle floor (F3)](findings_log.md#2026-11-06--a-gates-training-built-common-part-is-real-but-below-the-limits-particle-floor-f3)
- [Normalised top-1 routing gives the router no gradient; the zoo's top-k MoE had a dead router](findings_log.md#2026-11-06--normalised-top-1-routing-gives-the-router-no-gradient-the-zoos-top-k-moe-had-a-dead-router)
- [A feature reduction's coherence is per summed dim; the engine reads it for all of them](findings_log.md#2026-11-06--a-feature-reductions-coherence-is-per-summed-dim-the-engine-reads-it-for-all-of-them)
- [Onset's step-1 attention-score change: a layer-0 deficit no derived condition isolates](findings_log.md#2026-11-06--onsets-step-1-attention-score-change-a-layer-0-deficit-no-derived-condition-isolates)
- [Measured slopes sit off their exponents at small sizes beyond the seed-set band](findings_log.md#2026-11-06--measured-slopes-sit-off-their-exponents-at-small-sizes-beyond-the-seed-set-band)
- [A wrong rule of a primitive's own fails its case except in seven directions, one of which is an engine error](findings_log.md#2026-11-06--a-wrong-rule-of-a-primitives-own-fails-its-case-except-in-seven-directions-one-of-which-is-an-engine-error)
- [Attention-mask nulls: 213 of 240 powered, 17 unresolved and stated by their rules, none contradicted](findings_log.md#2026-11-06--attention-mask-nulls-213-of-240-powered-17-unresolved-and-stated-by-their-rules-none-contradicted)
- [The release "write" role was gauge-dependent: under unit scaling the lr-sign rule called residual writes "hidden"](findings_log.md#2026-11-06--the-release-write-role-was-gauge-dependent-under-unit-scaling-the-lr-sign-rule-called-residual-writes-hidden)
- [The positions-incoherent SGD step's P^-1/2 is not derived](findings_log.md#2026-11-06--the-positions-incoherent-sgd-steps-p-12-is-not-derived)
- [A readout after a prefix sum over a growing width moves n^-1/2 below the aligned reading (exact under sign updates)](findings_log.md#2026-11-06--a-readout-after-a-prefix-sum-over-a-growing-width-moves-n-12-below-the-aligned-reading-exact-under-sign-updates)
- [exp of an unbounded input is Theta(1) in expectation, its typical value only past width ~e^(2v)](findings_log.md#2026-11-06--exp-of-an-unbounded-input-is-theta1-in-expectation-its-typical-value-only-past-width-e2v)
- [One coordinate of a width-scaling axis is a readout, not a hidden coordinate: refused](findings_log.md#2026-11-06--one-coordinate-of-a-width-scaling-axis-is-a-readout-not-a-hidden-coordinate-refused)
- [Top-k flips set the routed change where the score step vanishes over a fixed margin](findings_log.md#2026-11-06--top-k-flips-set-the-routed-change-where-the-score-step-vanishes-over-a-fixed-margin)
- [Witness rows cite by dataflow; shortconv's change through random taps was wrongly "exact"](findings_log.md#2026-11-06--witness-rows-cite-by-dataflow-shortconvs-change-through-random-taps-was-wrongly-exact)
- [Executed softplus is not Lipschitz: a 2e-9 jump at torch's threshold; [dx] rests on rare straddles](findings_log.md#2026-11-06--executed-softplus-is-not-lipschitz-a-2e-9-jump-at-torchs-threshold-dx-rests-on-rare-straddles)
- [Attainment no longer borrows other roles' rows: relu6 / hardswish / hardsigmoid networks derive](findings_log.md#2026-11-06--attainment-no-longer-borrows-other-roles-rows-relu6--hardswish--hardsigmoid-networks-derive)
- [The gain-1 cycle's mixture bounds a feedback expansion's RMS](findings_log.md#2026-11-06--the-gain-1-cycles-mixture-bounds-a-feedback-expansions-rms)
- [Executed Sinkhorn's column sums converge to 1 − ε, with proved n-free sensitivity ε C ρ^(K−1)](findings_log.md#2026-11-06--executed-sinkhorns-column-sums-converge-to-1--ε-with-proved-n-free-sensitivity-ε-c-ρk1)
- [Ties are nearly everywhere: almost every row a crossover reaches mixes a claim-free path with a claim-reading one](findings_log.md#2026-11-06--ties-are-nearly-everywhere-almost-every-row-a-crossover-reaches-mixes-a-claim-free-path-with-a-claim-reading-one)
- [Gate 1a.1's mixed-row null must carry its law's remainder: Llama needs a sixth width, DeepSeek's decoder stream cannot be shown free of slow decay](findings_log.md#2026-11-06--gate-1a1s-mixed-row-null-must-carry-its-laws-remainder-llama-needs-a-sixth-width-deepseeks-decoder-stream-cannot-be-shown-free-of-slow-decay)
- [mHC depth rules match p21; mixing-only gradients are upper bounds; Sinkhorn ε reads at depth scale](findings_log.md#2026-11-06--mhc-depth-rules-match-p21-mixing-only-gradients-are-upper-bounds-sinkhorn-ε-reads-at-depth-scale)
- [One-step changes along a sequence tied to width fall below the engine, even at fixed memory (open)](findings_log.md#2026-11-06--one-step-changes-along-a-sequence-tied-to-width-fall-below-the-engine-even-at-fixed-memory-open)
- [A scan's memory is min(sequence, decay horizon, erasure horizon); an erasing scan's growing memory is refused](findings_log.md#2026-11-06--a-scans-memory-is-minsequence-decay-horizon-erasure-horizon-an-erasing-scans-growing-memory-is-refused)
- [Sign's K0 = 512 excess is attributed to finite memory; fixed Lion and Muon are consistent on heavy ball's fixed-class null](findings_log.md#2026-11-06--signs-k0--512-excess-is-attributed-to-finite-memory-fixed-lion-and-muon-are-consistent-on-heavy-balls-fixed-class-null)
- [The shipped quintic Newton-Schulz is not monotone; the exact polar factor is](findings_log.md#2026-11-06--the-shipped-quintic-newton-schulz-is-not-monotone-the-exact-polar-factor-is)
- [Grade records: a dominant eps read Shampoo, Adafactor and grafts wrong; one shared-damping rule for NorMuon and grafts](findings_log.md#2026-11-06--grade-records-a-dominant-eps-read-shampoo-adafactor-and-grafts-wrong-one-shared-damping-rule-for-normuon-and-grafts)
- [An EMA clock between fixed and slow sets the lr through its accumulated covariance; Lion's β1 decides its class](findings_log.md#2026-11-06--an-ema-clock-between-fixed-and-slow-sets-the-lr-through-its-accumulated-covariance-lions-β1-decides-its-class)
- [Keeping a beta's clock exactly would drop heavy ball's gain; the linear rendering stays a convention](findings_log.md#2026-11-06--keeping-a-betas-clock-exactly-would-drop-heavy-balls-gain-the-linear-rendering-stays-a-convention)
- [Witness rows cite by dataflow; shortconv's change through random taps was wrongly "exact"](findings_log.md#2026-11-06--witness-rows-cite-by-dataflow-shortconvs-change-through-random-taps-was-wrongly-exact)
- [Executed softplus is not Lipschitz: a 2e-9 jump at torch's threshold; [dx] rests on rare straddles](findings_log.md#2026-11-06--executed-softplus-is-not-lipschitz-a-2e-9-jump-at-torchs-threshold-dx-rests-on-rare-straddles)
- [Attainment no longer borrows other roles' rows: relu6 / hardswish / hardsigmoid networks derive](findings_log.md#2026-11-06--attainment-no-longer-borrows-other-roles-rows-relu6--hardswish--hardsigmoid-networks-derive)
- [A gain-1 cycle leaves a row's law undetermined: DeepSeek's stream rows have no 1a.1 verdict](findings_log.md#2026-11-06--a-gain-1-cycle-leaves-a-rows-law-undetermined-deepseeks-stream-rows-have-no-1a1-verdict)
- [Copy deviations capped silently at 200 sweeps, and the probe read the cap as a coefficient](findings_log.md#2026-11-06--copy-deviations-capped-silently-at-200-sweeps-and-the-probe-read-the-cap-as-a-coefficient)
- [Under held selections far-seed trimming cuts nothing; it and the full-mean tier are removed](findings_log.md#2026-11-06--under-held-selections-far-seed-trimming-cuts-nothing-it-and-the-full-mean-tier-are-removed)
- [The fuzzer's band moved to 0.23 with the AttnRes case's narrowed deviations, not with any measurement](findings_log.md#2026-11-06--the-fuzzers-band-moved-to-023-with-the-attnres-cases-narrowed-deviations-not-with-any-measurement)
- [Task 72: the local AbsInt obligations, five corrected and one framework gap](findings_log.md#2026-11-05--task-72-the-local-absint-obligations-five-corrected-and-one-framework-gap)
- [Under held selections the MoE cases' switching is gone; the routed change is the routed-positions term](findings_log.md#2026-11-05--under-held-selections-the-moe-cases-switching-is-gone-the-routed-change-is-the-routed-positions-term)
- [An exchange tie is split at its midpoint, not by operand spelling](findings_log.md#2026-11-05--an-exchange-tie-is-split-at-its-midpoint-not-by-operand-spelling)
- [Three standard errors from four seed sets is a 94% band](findings_log.md#2026-11-05--three-standard-errors-from-four-seed-sets-is-a-94-band)
- [The final gain's gradient mean bends its width slope at B T >= 32, n 32](findings_log.md#2026-11-05--the-final-gains-gradient-mean-bends-its-width-slope-at-b-t--32-n-32)
- [SCG's batch rules against the engine: decay and lr powers agree, the momentum clock does not](findings_log.md#2026-11-05--scgs-batch-rules-against-the-engine-decay-and-lr-powers-agree-the-momentum-clock-does-not)
- [The AbsInt law and sources components: entry fourth moments, false convexity bounds, and lineage is not dependence](findings_log.md#2026-11-05--the-absint-law-and-sources-components-entry-fourth-moments-false-convexity-bounds-and-lineage-is-not-dependence)
- (superseded 2026-11-06) [The slow tier gates routed changes' full mean by a bootstrap-t interval](findings_log.md#2026-11-05--the-slow-tier-gates-routed-changes-full-mean-by-a-bootstrap-t-interval)
- (superseded 2026-11-06) [Far seeds trimmed where re-selection is stated](findings_log.md#2026-11-05--far-seeds-trimmed-where-re-selection-is-stated)
- [The lag lift moves a crossover as derived; drifting inputs lift the input-set cap; Muon's L_2 can fall below 1](findings_log.md#2026-11-05--the-lag-lift-moves-a-crossover-as-derived-drifting-inputs-lift-the-input-set-cap-muons-l_2-can-fall-below-1)
- [A fused projection's one exponent is maximal only where an exchange reconciles its slices](findings_log.md#2026-11-04--a-fused-projections-one-exponent-is-maximal-only-where-an-exchange-reconciles-its-slices)
- [The delta rule's readout-like v is a q↔v gauge point, and its erasure is derived](findings_log.md#2026-11-04--the-delta-rules-readout-like-v-is-a-qv-gauge-point-and-its-erasure-is-derived)
- [A tied head's n^-1 in the final norm gain is an exact placement](findings_log.md#2026-11-04--a-tied-heads-n-1-in-the-final-norm-gain-is-an-exact-placement)
- [A parameter read through a value map keeps its traced constant](findings_log.md#2026-11-04--a-parameter-read-through-a-value-map-keeps-its-traced-constant)
- [BatchNorm's batch rules hold at leading order in B](findings_log.md#2026-11-04--batchnorms-batch-rules-hold-at-leading-order-in-b)
- [Adam-mini's one-use block step has a closed form; Adafactor's 8-use gap is the draw's too-uniform rows](findings_log.md#2026-11-04--adam-minis-one-use-block-step-has-a-closed-form-adafactors-8-use-gap-is-the-draws-too-uniform-rows)
- [Most named conformance opt-outs were seed noise](findings_log.md#2026-11-04--most-named-conformance-opt-outs-were-seed-noise)
- [Sign after a slow EMA needs lr ∝ K^-1: measured −1.00](findings_log.md#2026-11-04--sign-after-a-slow-ema-needs-lr--k-1-measured-100)
- [One-step lr scales as B^((d+1)/2); the engine's slow-memory rule gets it wrong](findings_log.md#2026-11-04--one-step-lr-scales-as-bd12-the-engines-slow-memory-rule-gets-it-wrong)
- [The theory fuzzer finds two coefficient bugs, an unchecked batch rule and a validator artefact](findings_log.md#2026-11-04--the-theory-fuzzer-finds-two-coefficient-bugs-an-unchecked-batch-rule-and-a-validator-artefact)
- [The momentum lift of a counted rank is one formula; Muon's grows with the horizon, Shampoo's does not](findings_log.md#2026-11-04--the-momentum-lift-of-a-counted-rank-is-one-formula-muons-grows-with-the-horizon-shampoos-does-not)
- [Muon's rank crossover meets at 55–57, not 64: a readout spike in the gradient, not Marchenko–Pastur](findings_log.md#2026-11-04--muons-rank-crossover-meets-at-5557-not-64-a-readout-spike-in-the-gradient-not-marchenkopastur)
- [NorMuon's hidden lr is the full-rank n^-1/2 under the default rank, not Adam's n^-1](findings_log.md#2026-11-04--normuons-hidden-lr-is-the-full-rank-n-12-under-the-default-rank-not-adams-n-1)
- [The rank regime's crossover is sharp at step one; Shampoo, SOAP and Muon leave it after](findings_log.md#2026-11-04--the-rank-regimes-crossover-is-sharp-at-step-one-shampoo-soap-and-muon-leave-it-after)
- [Square attention signal checks on hashed seeds: W_k's RMS is high on correlated operands](findings_log.md#2026-11-04--square-attention-signal-checks-on-hashed-seeds-w_ks-rms-is-high-on-correlated-operands)
- [The composition theorem's per-tensor reading: depth_stack's and depth_push's change rules certify the read share](findings_log.md#2026-11-04--the-composition-theorems-per-tensor-reading-depth_stacks-and-depth_pushs-change-rules-certify-the-read-share)
- [A crossover's direction is derived: P_eff's raises the rows reading it, and the gate's premise was wrong](findings_log.md#2026-11-04--a-crossovers-direction-is-derived-p_effs-raises-the-rows-reading-it-and-the-gates-premise-was-wrong)
- [The selected-mean centering's rise was overstated: one factor per part, not one per degree](findings_log.md#2026-11-04--the-selected-mean-centerings-rise-was-overstated-one-factor-per-part-not-one-per-degree)
- [The MoE block's routed change along experts sits above the engine under Adam, below P_eff's crossover](findings_log.md#2026-11-04--the-moe-blocks-routed-change-along-experts-sits-above-the-engine-under-adam-below-p_effs-crossover)
- [A raw softmax top-k's routed change along experts is not selection switching](findings_log.md#2026-11-04--a-raw-softmax-top-ks-routed-change-along-experts-is-not-selection-switching)
- [A Welch test on the mismatch family calls the dropout residue in 56 of 60](findings_log.md#2026-11-04--a-welch-test-on-the-mismatch-family-calls-the-dropout-residue-in-56-of-60)
- [The router score sum is consistent with its null under Muon at the joint-ray init](findings_log.md#2026-11-04--the-router-score-sum-is-consistent-with-its-null-under-muon-at-the-joint-ray-init)
- [The particle-noise test's power on the dropout residue is 10 of 60 under the hashed replica seeds](findings_log.md#2026-11-04--the-particle-noise-tests-power-on-the-dropout-residue-is-10-of-60-under-the-hashed-replica-seeds)
- [Adam's finite-width terms explain gate 1a.1's logit-change slope](findings_log.md#2026-11-03--adams-finite-width-terms-explain-gate-1a1s-logit-change-slope)
- [Attention-mask zero parts not consistent with zero: W_v's between-sequence part at i.i.d. targets](findings_log.md#2026-11-03--attention-mask-zero-parts-not-consistent-with-zero-w_vs-between-sequence-part-at-iid-targets)
- [A tied head's own-row term is derived; its coherent exponent holds only once d ≳ V](findings_log.md#2026-11-03--a-tied-heads-own-row-term-is-derived-its-coherent-exponent-holds-only-once-d--v)
- [An average over a growing count whose operands meet is a coherent sum](findings_log.md#2026-11-03--an-average-over-a-growing-count-whose-operands-meet-is-a-coherent-sum)
- [At every horizon the order-one one-step optimum stays a zero-loss optimum, and the kernel benchmark is 1/K, not 1/(TK)](findings_log.md#2026-11-02--at-every-horizon-the-order-one-one-step-optimum-stays-a-zero-loss-optimum-and-the-kernel-benchmark-is-1k-not-1tk)
- [At an order-one target the one-step loss-minimising lr on [1/4, 5] ∋ 1/K is more than twice the frozen-kernel optimum](findings_log.md#2026-11-02--at-an-order-one-target-the-one-step-loss-minimising-lr-on-14-5--1k-is-more-than-twice-the-frozen-kernel-optimum)
- [Attention-mask signals at 10,000 seeds: open T16 kernels the 3-SE term hid, and correlated consecutive seeds](findings_log.md#2026-11-02--attention-mask-signals-at-10000-seeds-open-t16-kernels-the-3-se-term-hid-and-correlated-consecutive-seeds)
- [Depth-tied hyper-residual writes are one vector: their depth sum is L](findings_log.md#2026-11-02--depth-tied-hyper-residual-writes-are-one-vector-their-depth-sum-is-l)
- [Weighted reads of one input's maps over a growing count do not average down](findings_log.md#2026-11-02--weighted-reads-of-one-inputs-maps-over-a-growing-count-do-not-average-down)
- [A softmax router's gradient is dense under unnormalised top-k weights](findings_log.md#2026-11-02--a-softmax-routers-gradient-is-dense-under-unnormalised-top-k-weights)
- [SP's one-step argmin collapse depends on the selection](findings_log.md#2026-11-02--sps-one-step-argmin-collapse-depends-on-the-selection)
- [HDiT's grown-start crossover: w* ≈ 135 at the coordinate check's lr, reached only at 512; above it merge / split fit flat](findings_log.md#2026-11-02--hdits-grown-start-crossover-w--135-at-the-coordinate-checks-lr-reached-only-at-512-above-it-merge--split-fit-flat)
- [A mean over the width of entries sharing a mean is Θ(1), not n^-½; fixed fan-ins share their input's norm](findings_log.md#2026-11-01--a-mean-over-the-width-of-entries-sharing-a-mean-is-θ1-not-n-½-fixed-fan-ins-share-their-inputs-norm)
- [HDiT on CPU along four axes: no sweep passes its gate; above the proxy the engine's optimum holds along width_outer, drifts like SP's along width_mid](findings_log.md#2026-11-01--hdit-on-cpu-along-four-axes-no-sweep-passes-its-gate-above-the-proxy-the-engines-optimum-holds-along-width_outer-drifts-like-sps-along-width_mid)
- [Per-role lr on ViT and Llama: per-role base constants, no calibrated exponent; SP's single lr is no ceiling either](findings_log.md#2026-11-01--per-role-lr-on-vit-and-llama-per-role-base-constants-no-calibrated-exponent-sps-single-lr-is-no-ceiling-either)
- [KinksOK alone gives no n^-1/2 rate for relu programs; a margin condition does](findings_log.md#2026-11-01--kinksok-alone-gives-no-n-12-rate-for-relu-programs-a-margin-condition-does)
- [Usable proved widths come from coupling the executed program to its limit, not from the general master theorem](findings_log.md#2026-11-01--usable-proved-widths-come-from-coupling-the-executed-program-to-its-limit-not-from-the-general-master-theorem)
- [At α = 1 one trained step forgets the hidden init weights on joint width–depth rays](findings_log.md#2026-11-01--at-α--1-one-trained-step-forgets-the-hidden-init-weights-on-joint-widthdepth-rays)
- [The lexicographic maximum does not transfer to the shipped lr](findings_log.md#2026-11-01--the-lexicographic-maximum-does-not-transfer-to-the-shipped-lr)
- [Lean audit: unstated attainment premises, and HDEPTH assumed incoherent grown maps](findings_log.md#2026-11-01--lean-audit-unstated-attainment-premises-and-hdepth-assumed-incoherent-grown-maps)
- [The width limit holds for all time on a basin, not at a duration-scaled lr](findings_log.md#2026-11-01--the-width-limit-holds-for-all-time-on-a-basin-not-at-a-duration-scaled-lr)
- [Writes identical in every block add coherently](findings_log.md#2026-10-31--writes-identical-in-every-block-add-coherently)
- [HDiT merge / split: the inits couple the two widths; zero-init writes into a stream after a readout were capped by its init](findings_log.md#2026-10-31--hdit-merge--split-the-inits-couple-the-two-widths-zero-init-writes-into-a-stream-after-a-readout-were-capped-by-its-init)
- [Proved finite-width rates certify the n^-1/2 exponent, not a usable width beyond the first layers](findings_log.md#2026-10-31--proved-finite-width-rates-certify-the-n-12-exponent-not-a-usable-width-beyond-the-first-layers)
- [In the width limit at fixed ε₀, W_Q and W_K get no first Adam update; every other group does (small lr)](findings_log.md#2026-10-31--in-the-width-limit-at-fixed-ε₀-w_q-and-w_k-get-no-first-adam-update-every-other-group-does-small-lr)
- [Without rank stability the NETSOR⊤+ gap is bounded moments; TP3's NoRS proof does not close it](findings_log.md#2026-10-31--without-rank-stability-the-netsor-gap-is-bounded-moments-tp3s-nors-proof-does-not-close-it)
- [Adam's batch / duration exponents under Gaussian innovations; fixed-memory Muon's susceptibility changes sign](findings_log.md#2026-10-31--adams-batch--duration-exponents-under-gaussian-innovations-fixed-memory-muons-susceptibility-changes-sign)
- [The score-row law is exact under its tables, key-centred, and covers zero positions](findings_log.md#2026-10-31--the-score-row-law-is-exact-under-its-tables-key-centred-and-covers-zero-positions)
- [Routed members' own changes add as sqrt k on a member-private input; the weights' change is D^-1/2 coherent at init](findings_log.md#2026-10-31--routed-members-own-changes-add-as-sqrt-k-on-a-member-private-input-the-weights-change-is-d-12-coherent-at-init)
- [Falling steps state their damping cap; unit rows under a strict order; declared one-use first steps](findings_log.md#2026-10-31--falling-steps-state-their-damping-cap-unit-rows-under-a-strict-order-declared-one-use-first-steps)
- [Capture: rules A and B need the row space, the flat branch does not; manifolds are uncertified](findings_log.md#2026-10-31--capture-rules-a-and-b-need-the-row-space-the-flat-branch-does-not-manifolds-are-uncertified)
- [HF Llama and timm ViT on CPU: the lr optimum transfers; at width 512 the engine trails tuned SP on ViT even with matched policies](findings_log.md#2026-10-31--hf-llama-and-timm-vit-on-cpu-the-lr-optimum-transfers-at-width-512-the-engine-trails-tuned-sp-on-vit-even-with-matched-policies)
- [The Master Theorem holds almost surely; in-probability rank stability is strictly weaker than Yang's](findings_log.md#2026-10-31--the-master-theorem-holds-almost-surely-in-probability-rank-stability-is-strictly-weaker-than-yangs)
- [Hidden matrices are universal; vector-like parameters are not](findings_log.md#2026-10-31--hidden-matrices-are-universal-vector-like-parameters-are-not)
- [Depth coherence on the joint ray: α = 1 upper-bound exponents hold for every history; α = ½ coherence stays bounded (κ ≤ 1.6) but untheorised](findings_log.md#2026-10-31--depth-coherence-on-the-joint-ray-α--1-upper-bound-exponents-hold-for-every-history-α--½-coherence-stays-bounded-κ--16-but-untheorised)
- [The readout's coherent term can vanish for a monotone non-odd activation](findings_log.md#2026-10-31--the-readouts-coherent-term-can-vanish-for-a-monotone-non-odd-activation)
- [Release-model conformance: Llama conforms, DeepSeek's misses are the step-0 reading and open mHC items](findings_log.md#2026-10-30--release-model-conformance-llama-conforms-deepseeks-misses-are-the-step-0-reading-and-open-mhc-items)
- [A renormalised stream forgets its writes at rate c^2, not c](findings_log.md#2026-10-30--a-renormalised-stream-forgets-its-writes-at-rate-c2-not-c)
- [lint's precision findings hold on executed low-precision training; the zero-init readout bias does not](findings_log.md#2026-10-30--lints-precision-findings-hold-on-executed-low-precision-training-the-zero-init-readout-bias-does-not)
- [At a nonzero limit gradient the first Adam step has a limit even at ε = 0](findings_log.md#2026-10-30--at-a-nonzero-limit-gradient-the-first-adam-step-has-a-limit-even-at-ε--0)
- [Act-generic Adam limits need no bounded act; relu Adam needs a no-atom device, disjoint supports give it for batches](findings_log.md#2026-10-30--act-generic-adam-limits-need-no-bounded-act-relu-adam-needs-a-no-atom-device-disjoint-supports-give-it-for-batches)
- [A zero input breaks batch ReLU's syntactic KinksOK; at one step it is the only obstruction](findings_log.md#2026-10-30--a-zero-input-breaks-batch-relus-syntactic-kinksok-at-one-step-it-is-the-only-obstruction)
- [Limits at zero ε can fail at a degenerate limit gradient: a Muon and an Adam witness](findings_log.md#2026-10-30--limits-at-zero-ε-can-fail-at-a-degenerate-limit-gradient-a-muon-and-an-adam-witness)
- [Adam degree-p tests: only h2_t needs structure; δh2_t is dominated](findings_log.md#2026-10-30--adam-degree-p-tests-only-h2_t-needs-structure-δh2_t-is-dominated)
- [The backward reading rests on independence wherever W0^T g is read; the trained theorems bound the evaluation](findings_log.md#2026-10-30--the-backward-reading-rests-on-independence-wherever-w0t-g-is-read-the-trained-theorems-bound-the-evaluation)
- [The rectangular Z-dot fixes the coherent gain's constant at fixed ratio, for the innovation only](findings_log.md#2026-10-30--the-rectangular-z-dot-fixes-the-coherent-gains-constant-at-fixed-ratio-for-the-innovation-only)
- [Post-moment Muons rest on attained step magnitude; AdaMuon's capture is not certified](findings_log.md#2026-10-30--post-moment-muons-rest-on-attained-step-magnitude-adamuons-capture-is-not-certified)
- [A tied matrix under DUAL steps in its head's norm, with lr n](findings_log.md#2026-10-30--a-tied-matrix-under-dual-steps-in-its-heads-norm-with-lr-n)
- [Certificate growth: which constants stay Theta(1), derived](findings_log.md#2026-10-30--certificate-growth-which-constants-stay-theta1-derived)
- [Selection switching dominates the routed change at small logit scale](findings_log.md#2026-10-30--selection-switching-dominates-the-routed-change-at-small-logit-scale)
- [A raw top-k of softmax router weights carries an order-statistic factor](findings_log.md#2026-10-30--a-raw-top-k-of-softmax-router-weights-carries-an-order-statistic-factor)
- [CompleteP's squared ReLU and Kimi's SiTU-GLU are correlated products: exponents right, constants were wrong](findings_log.md#2026-10-30--completeps-squared-relu-and-kimis-situ-glu-are-correlated-products-exponents-right-constants-were-wrong)
- [Averaged value changes keep the values' common part (typical reading)](findings_log.md#2026-10-30--averaged-value-changes-keep-the-values-common-part-typical-reading)
- [The SGD W_v update needs no softmax joint law for its mean square](findings_log.md#2026-10-30--the-sgd-w_v-update-needs-no-softmax-joint-law-for-its-mean-square)
- [The W_q backward bound is only as good as the softmax floor](findings_log.md#2026-10-30--the-w_q-backward-bound-is-only-as-good-as-the-softmax-floor)
- [The seeded escape extends to block Jacobians; a positive curvature block lets decay hold the saddle](findings_log.md#2026-10-30--the-seeded-escape-extends-to-block-jacobians-a-positive-curvature-block-lets-decay-hold-the-saddle)
- [Quantisation bias leaves a residual deviation, not an instability](findings_log.md#2026-10-30--quantisation-bias-leaves-a-residual-deviation-not-an-instability)
- [Round-to-nearest biases structured steps by round(r)/r; noise dithers the accumulation stall](findings_log.md#2026-10-30--round-to-nearest-biases-structured-steps-by-roundrr-noise-dithers-the-accumulation-stall)
- [Attention's first-step statistics hold for single-part fixed masks](findings_log.md#2026-10-29--attentions-first-step-statistics-hold-for-single-part-fixed-masks)
- [The release protocol's seed power: 3 seeds fail gate 2.1 by noise once r ≳ 0.75](findings_log.md#2026-10-29--the-release-protocols-seed-power-3-seeds-fail-gate-21-by-noise-once-r--075)
- [Width tames bf16 rounding divergence at the seed-null scale; reordered fp32 escapes by rare events](findings_log.md#2026-10-29--width-tames-bf16-rounding-divergence-at-the-seed-null-scale-reordered-fp32-escapes-by-rare-events)
- [Low-precision Adam v is biased high, not low, in bf16 minibatch training](findings_log.md#2026-10-29--low-precision-adam-v-is-biased-high-not-low-in-bf16-minibatch-training)
- [Rounding-seeded escape matches ln(c/s)/λ within about one step on the shipped path](findings_log.md#2026-10-29--rounding-seeded-escape-matches-lncsλ-within-about-one-step-on-the-shipped-path)
- [Exact zeros survive floats; cancellation zeros and copies do not](findings_log.md#2026-10-29--exact-zeros-survive-floats-cancellation-zeros-and-copies-do-not)
- [Open rule findings settled: four narrowed conditions, one double count, one table misreading](findings_log.md#2026-10-29--open-rule-findings-settled-four-narrowed-conditions-one-double-count-one-table-misreading)
- [Optimizer calculus additions: what the derivations say about the papers' rules](findings_log.md#2026-10-29--optimizer-calculus-additions-what-the-derivations-say-about-the-papers-rules)
- [Gain-only lr transfer across width (CPU, short horizon)](findings_log.md#2026-10-29--gain-only-lr-transfer-across-width-cpu-short-horizon)
- [Per-step Adam feature movement is not guaranteed for clamped activations](findings_log.md#2026-10-29--per-step-adam-feature-movement-is-not-guaranteed-for-clamped-activations)
- [Muon limits need no pivot condition when ε0 > 0; with a vanishing gradient Gram, ε0 concentrates the output only slowly](findings_log.md#2026-10-29--muon-limits-need-no-pivot-condition-when-ε0--0-with-a-vanishing-gradient-gram-ε0-concentrates-the-output-only-slowly)
- [Adam limits need no rank stability: compare with the frozen ideal program](findings_log.md#2026-10-29--adam-limits-need-no-rank-stability-compare-with-the-frozen-ideal-program)
- [Init transport is proved at fixed width with numerical constants; width-uniform up to n^o(1) only asymptotically](findings_log.md#2026-10-29--init-transport-is-proved-at-fixed-width-with-numerical-constants-width-uniform-up-to-no1-only-asymptotically)
- [Trained transport is open: decoupling fails, and ReLU flip sets leave a square-root coupling](findings_log.md#2026-10-29--trained-transport-is-open-decoupling-fails-and-relu-flip-sets-leave-a-square-root-coupling)
- [Alpha-half drift is a finite-depth correction; its lr non-linearity is a |lr| kink and a chord (heuristic)](findings_log.md#2026-10-29--alpha-half-drift-is-a-finite-depth-correction-its-lr-non-linearity-is-a-lr-kink-and-a-chord-heuristic)
- [Normalised-stream attention: the score read is a forced corner; transport is flat in depth](findings_log.md#2026-10-29--normalised-stream-attention-the-score-read-is-a-forced-corner-transport-is-flat-in-depth)
- [Muon's FLAT premise fails wherever the counted rank grows at fixed B P](findings_log.md#2026-10-29--muons-flat-premise-fails-wherever-the-counted-rank-grows-at-fixed-b-p)
- [Gain lr rests on attained step magnitude, not cotangent alignment](findings_log.md#2026-10-28--gain-lr-rests-on-attained-step-magnitude-not-cotangent-alignment)
- [Desiderata split change bounds at their terms; infeasible solves name a canonical minimal conflict](findings_log.md#2026-10-28--desiderata-split-change-bounds-at-their-terms-infeasible-solves-name-a-canonical-minimal-conflict)
- [SGD's batch and duration lr ignored heavy ball's gain](findings_log.md#2026-10-27--sgds-batch-and-duration-lr-ignored-heavy-balls-gain)
- [A bias-corrected EMA's step RMS scales with max(1 - beta, B/D)](findings_log.md#2026-10-27--a-bias-corrected-emas-step-rms-scales-with-max1---beta-bd)
- [Low-precision update stagnation follows the stall law](findings_log.md#2026-10-27--low-precision-update-stagnation-follows-the-stall-law)
- [Stochastic rounding competes with batch noise where round-to-nearest stalls](findings_log.md#2026-10-27--stochastic-rounding-competes-with-batch-noise-where-round-to-nearest-stalls)
- [Accumulation error relative to the result does not need the condition number](findings_log.md#2026-10-27--accumulation-error-relative-to-the-result-does-not-need-the-condition-number)
- [Range: unit scaling fixes stored weights but not gradients or updates](findings_log.md#2026-10-27--range-unit-scaling-fixes-stored-weights-but-not-gradients-or-updates)
- [The tied head's qk-norm init gradient has an r^0 Stein term through the final norm](findings_log.md#2026-10-25--the-tied-heads-qk-norm-init-gradient-has-an-r0-stein-term-through-the-final-norm)
- [The 1.4x noise cutoff called real seed-random terms noise](findings_log.md#2026-10-25--the-14x-noise-cutoff-called-real-seed-random-terms-noise)
- [Muon's Newton–Schulz crossover is an absolute rank; momentum lifts a bounded number of lags](findings_log.md#2026-10-25--muons-newtonschulz-crossover-is-an-absolute-rank-momentum-lifts-a-bounded-number-of-lags)
- [Growing-output CLT terms need per-source output axes, and their base correlation](findings_log.md#2026-10-25--growing-output-clt-terms-need-per-source-output-axes-and-their-base-correlation)
- [Every recorded paper claim is TeX-sourced; Moonlight's Muon, nGPT's scaling vectors and Adafactor disagree](findings_log.md#2026-10-25--every-recorded-paper-claim-is-tex-sourced-moonlights-muon-ngpts-scaling-vectors-and-adafactor-disagree)
- [Routed sign coherence follows from per-position selection, balance and spread weights](findings_log.md#2026-10-24--routed-sign-coherence-follows-from-per-position-selection-balance-and-spread-weights)
- [Lipschitz certificates under the derived rules](findings_log.md#2026-10-24--lipschitz-certificates-under-the-derived-rules)
- [Liveness on the frontier replicas: K3's first depth-read query is dead](findings_log.md#2026-10-24--liveness-on-the-frontier-replicas-k3s-first-depth-read-query-is-dead)
- [2026-10-24 — The score rows carry the values' position covariance; the query side's correlated operands are open](findings_log.md#2026-10-24--the-score-rows-carry-the-values-position-covariance-the-query-sides-correlated-operands-are-open)
- [Steepest descent in the derived norm leaves no width or depth in the lr](findings_log.md#2026-10-23--steepest-descent-in-the-derived-norm-leaves-no-width-or-depth-in-the-lr)
- [A normalised-update default buys maximality, not safety](findings_log.md#2026-10-23--a-normalised-update-default-buys-maximality-not-safety)
- [Orthogonal init changes constants, not exponents](findings_log.md#2026-10-23--orthogonal-init-changes-constants-not-exponents)
- (superseded by the entry above it) [2026-10-23 — The query projection's first-step signal covariance misses causal attention's first row](findings_log.md#2026-10-23--the-query-projections-first-step-signal-covariance-misses-causal-attentions-first-row)
- [2026-10-23 — The query gradient's position covariance is the score rows' second moments](findings_log.md#2026-10-23--the-query-gradients-position-covariance-is-the-score-rows-second-moments)
- [2026-10-23 — The key gradient's source-axis covariance is the softmax rows' sum-zero blocks](findings_log.md#2026-10-23--the-key-gradients-source-axis-covariance-is-the-softmax-rows-sum-zero-blocks)
- [Sinkhorn's copied-stream cotangent is a contracting defect, exact zero only at epsilon zero](findings_log.md#2026-10-23--sinkhorns-copied-stream-cotangent-is-a-contracting-defect-exact-zero-only-at-epsilon-zero)
- [mHC first-step copy deviations and residual-gate transient orders](findings_log.md#2026-10-23--mhc-first-step-copy-deviations-and-residual-gate-transient-orders)
- [Normalised-stream transport remains conditional](findings_log.md#2026-10-23--normalised-stream-transport-remains-conditional) (refined by findings_log 2026-10-29 init transport and trained transport)
- [Routed sign coherence is a conditional-count law whose premises the shipped MoE does not meet](findings_log.md#2026-10-22--routed-sign-coherence-is-a-conditional-count-law-whose-premises-the-shipped-moe-does-not-meet)
- [Routed exposure changes each parameter's SDE moment clock](findings_log.md#2026-10-22--routed-exposure-changes-each-parameters-sde-moment-clock) (refined by findings_log 2026-11-30)
- [Memory clocks do not determine response laws](findings_log.md#2026-10-22--memory-clocks-do-not-determine-response-laws)
- [Growing position reductions require parameter-gradient count lineage](findings_log.md#2026-10-22--growing-position-reductions-require-parameter-gradient-count-lineage)
- [Growing position sums and means have distinct CLT and LLN scales](findings_log.md#2026-10-22--growing-position-sums-and-means-have-distinct-clt-and-lln-scales)
- [2026-10-22 — Auxiliary first-step statistics require tensor-local extents](findings_log.md#2026-10-22--auxiliary-first-step-statistics-require-tensor-local-extents)
- [Post-filter transfer residuals remain descriptive](findings_log.md#2026-10-22--post-filter-transfer-residuals-remain-descriptive)
- [Power-law decay asymptotics remain unverified](findings_log.md#2026-10-22--power-law-decay-asymptotics-remain-unverified)
- [Repeated singular values require the continuous divergence weight](findings_log.md#2026-10-22--repeated-singular-values-require-the-continuous-divergence-weight)
- [Broadcast parameter sums use per-use stated means](findings_log.md#2026-10-22--broadcast-parameter-sums-use-per-use-stated-means)
- [Feedback reachability does not yet imply rule-B failure](findings_log.md#2026-10-22--feedback-reachability-does-not-yet-imply-rule-b-failure)
- [Step-4 trained-logit slope depends on the base learning rate](findings_log.md#2026-10-22--step-4-trained-logit-slope-depends-on-the-base-learning-rate)
- [Growing head dimension collapses the attend score distinction](findings_log.md#2026-10-22--growing-head-dimension-collapses-the-attend-score-distinction)
- [Structural Gaussian independence removes exact Z-dot terms](findings_log.md#2026-10-22--structural-gaussian-independence-removes-exact-z-dot-terms)
- [Half-depth normalised attention trades linearised scores for laziness](findings_log.md#2026-10-22--half-depth-normalised-attention-trades-linearised-scores-for-laziness) (refined by findings_log 2026-10-29 normalised-stream attention and 2026-10-28 desiderata term splits)
- [Alpha-half drift is not a width effect; the bootstrap is inconclusive](findings_log.md#2026-10-22--alpha-half-drift-is-not-a-width-effect-the-bootstrap-is-inconclusive) (superseded by findings_log 2026-10-29 alpha-half drift)
- [Non-uniform RMS gains invalidate the proposed unweighted attention spread bound](findings_log.md#2026-10-22--non-uniform-rms-gains-invalidate-the-proposed-unweighted-attention-spread-bound)
- [Product-onset coefficient is conditional](findings_log.md#2026-10-22--product-onset-coefficient-is-conditional)
- [Smooth-map series use exact jets within an explicit budget](findings_log.md#2026-10-22--smooth-map-series-use-exact-jets-within-an-explicit-budget)
- [Executed bounded decay has a float32 contraction gap](findings_log.md#2026-10-22--executed-bounded-decay-has-a-float32-contraction-gap)
- [Injective feature selection dilutes backward moments by its support fraction](findings_log.md#2026-10-22--injective-feature-selection-dilutes-backward-moments-by-its-support-fraction)
- [A depth supremum is not a uniform lower coefficient](findings_log.md#2026-10-22--a-depth-supremum-is-not-a-uniform-lower-coefficient)
- [Norm epsilon is exact; frontier fill remains diagnostic](findings_log.md#2026-10-22--norm-epsilon-is-exact-frontier-fill-remains-diagnostic)
- [Correction: the LoRA law is only identified as a squared-norm pushforward](findings_log.md#2026-10-22--correction-the-lora-law-is-only-identified-as-a-squared-norm-pushforward)
- [Fixed-rank LoRA's first fixed-gradient change has squared-norm form](findings_log.md#2026-10-22--fixed-rank-loras-first-fixed-gradient-change-has-squared-norm-form)
- [Smooth-map VJPs explicitly reject windows requiring degree above eight](findings_log.md#2026-10-22--smooth-map-vjps-explicitly-reject-windows-requiring-degree-above-eight)
- [QK-Clip decomposes paired contracted concatenations](findings_log.md#2026-10-22--qk-clip-decomposes-paired-contracted-concatenations)
- [Base constants do not transfer across architectures by gauge; gates and exposure break even the one-scalar form](findings_log.md#2026-10-22--base-constants-do-not-transfer-across-architectures-by-gauge-gates-and-exposure-break-even-the-one-scalar-form)
- [Executed Sinkhorn's logit response is projectively iteration-invariant](findings_log.md#2026-10-22--executed-sinkhorns-logit-response-is-projectively-iteration-invariant)
- [Fading fixed-batch dropout has a typical correction at twice the noise exponent](findings_log.md#2026-10-22--fading-fixed-batch-dropout-has-a-typical-correction-at-twice-the-noise-exponent)
- [Gaussian sign post-filter exponents follow its EMA clock](findings_log.md#2026-10-22--gaussian-sign-post-filter-exponents-follow-its-ema-clock)
- [Same-estimator calibration leaves the Muon router contrast unresolved](findings_log.md#2026-10-22--same-estimator-calibration-leaves-the-muon-router-contrast-unresolved)
- [Per-block UnitRMS reads the transform domain's fans](findings_log.md#2026-10-22--per-block-unitrms-reads-the-transform-domains-fans)
- [Delta-rule capture law requires joint score/value independence](findings_log.md#2026-10-22--delta-rule-capture-law-requires-joint-scorevalue-independence)
- [Capture laws distinguish executed identities from joint data dependence](findings_log.md#2026-10-22--capture-laws-distinguish-executed-identities-from-joint-data-dependence)
- [Copy-invariant Jacobians preserve centered-gradient scaling](findings_log.md#2026-10-22--copy-invariant-jacobians-preserve-centered-gradient-scaling)
- [Coherent grown-map propagation tightens pretrained blocks](findings_log.md#2026-10-16--coherent-grown-map-propagation-tightens-pretrained-blocks)
- [mHC Sinkhorn reads are unknown under the copy-deviation rules](findings_log.md#2026-10-16--mhc-sinkhorn-reads-are-unknown-under-the-copy-deviation-rules)
- [DeepSeek V4 / V4.1 predictions under the executed-Sinkhorn copy rules](findings_log.md#2026-10-16--deepseek-v4--v41-predictions-under-the-executed-sinkhorn-copy-rules)
- [A symmetric Adam shift does not by itself give the readout coefficient](findings_log.md#2026-10-15--a-symmetric-adam-shift-does-not-by-itself-give-the-readout-coefficient)
- [The smooth SGD readout bracket is uniform in the shift](findings_log.md#2026-10-15--the-smooth-sgd-readout-bracket-is-uniform-in-the-shift)
- [Zero-init propagation exposed two engine errors](findings_log.md#2026-10-15--zero-init-propagation-exposed-two-engine-errors)
- [Executed positive-epsilon Sinkhorn has bounded entries and fixed-size defect
  sensitivity](findings_log.md#2026-10-15--executed-positive-epsilon-sinkhorn-has-bounded-entries-and-fixed-size-defect-sensitivity)
- [Executed Sinkhorn copy semantics distinguish exact and regularised
  columns](findings_log.md#2026-10-14--executed-sinkhorn-copy-semantics-distinguish-exact-and-regularised-columns)
- [Width-constant positive epsilon retains Sinkhorn's source-constant cotangent](findings_log.md#2026-10-15--width-constant-positive-epsilon-retains-sinkhorns-source-constant-cotangent)
- [Read bounds distinguish vanishing, nondegenerate and unknown](findings_log.md#2026-10-15--read-bounds-distinguish-vanishing-nondegenerate-and-unknown)
- [Post-filter joint clock is conditional algebra](findings_log.md#2026-10-15--post-filter-joint-clock-is-conditional-algebra)
- [Moment-candidate boundaries and transform-declared laws remain undetermined](findings_log.md#2026-10-15--moment-candidate-boundaries-and-transform-declared-laws-remain-undetermined)
- [Constant decay horizon is conditionally final-loss optimal only at spectral matching](findings_log.md#2026-10-15--constant-decay-horizon-is-conditionally-final-loss-optimal-only-at-spectral-matching)
- [Fixed-filter response remains a stated law](findings_log.md#2026-10-15--fixed-filter-response-remains-a-stated-law)
- [Moment dominance requires a relative base scale](findings_log.md#2026-10-15--moment-dominance-requires-a-relative-base-scale)
- [Two-moment schedules derive their regimes](findings_log.md#2026-10-15--two-moment-schedules-derive-their-regimes)
- [Fixed-window attention scales with visible keys, not stored keys](findings_log.md#2026-10-15--fixed-window-attention-scales-with-visible-keys-not-stored-keys)
- [Mixed coupling certificates compose](findings_log.md#2026-10-15--mixed-coupling-certificates-compose)
- [Regional coupling certificates are conditional on the encoded family](findings_log.md#2026-10-15--regional-coupling-certificates-are-conditional-on-the-encoded-family)
- [The exact norm minimum works with piecewise scales](findings_log.md#2026-10-15--the-exact-norm-minimum-works-with-piecewise-scales)
- [Joint symmetry preserves diffuse capture under RMS renormalisation](findings_log.md#2026-10-15--joint-symmetry-preserves-diffuse-capture-under-rms-renormalisation)
- [Sample-wise RMS renormalisation does not preserve diffuse capture](findings_log.md#2026-10-15--sample-wise-rms-renormalisation-does-not-preserve-diffuse-capture)
- [Normalised residual capture depends on alpha and subtraction](findings_log.md#2026-10-15--normalised-residual-capture-depends-on-alpha-and-subtraction)
- [Feature reductions inherit fixed-linear-map scaling](findings_log.md#2026-10-15--feature-reductions-inherit-fixed-linear-map-scaling)
- [Cross-entropy gain-lr correction leaves trained weights open](findings_log.md#2026-10-15--cross-entropy-gain-lr-correction-leaves-trained-weights-open)
- [Depth-tied capture needs a shared-update cone](findings_log.md#2026-10-15--depth-tied-capture-needs-a-shared-update-cone)
- [Router nondegeneracy is not coordinatewise](findings_log.md#2026-10-14--router-nondegeneracy-is-not-coordinatewise)
- [Built shares can jump inside the cone](findings_log.md#2026-10-14--built-shares-can-jump-inside-the-cone)
- [Normal form without a Cartesian search](findings_log.md#2026-10-14--normal-form-without-a-cartesian-search)
- [Coupled rules are sampled, not exact](findings_log.md#2026-10-14--coupled-rules-are-sampled-not-exact)
- [Conditional capture alternatives do not change coefficients](findings_log.md#2026-10-14--conditional-capture-alternatives-do-not-change-coefficients)
- [Obstructed capture does not determine an lr](findings_log.md#2026-10-14--obstructed-capture-does-not-determine-an-lr)
- [Capture-law sums require a non-cancellation premise](findings_log.md#2026-10-14--capture-law-sums-require-a-non-cancellation-premise)
- [Shared depth parameters do not inherit per-layer Muon descent](findings_log.md#2026-10-14--shared-depth-parameters-do-not-inherit-per-layer-muon-descent)
- [Muon capture is proved for rule A; rule B is input dependent](findings_log.md#2026-10-14--muon-capture-is-proved-for-rule-a-rule-b-is-input-dependent)
- [α = ½ depth-coherence measurements are finite-range evidence](findings_log.md#2026-10-14--α--½-depth-coherence-measurements-are-finite-range-evidence)
- [Fixed spatial maps have exact TP execution](findings_log.md#2026-10-14--fixed-spatial-maps-have-exact-tp-execution)
- [Spatial extent changes are not reshapes](findings_log.md#2026-10-14--spatial-extent-changes-are-not-reshapes)
- [A normalised residual's α = ½ step was infeasible through a stale norm scale](findings_log.md#2026-10-14--a-normalised-residuals-α--½-step-was-infeasible-through-a-stale-norm-scale)
- [Full-order radial VJPs retain epsilon past diagnostic crossovers](findings_log.md#2026-10-14--full-order-radial-vjps-retain-epsilon-past-diagnostic-crossovers)
- [A normaliser's radial identity makes weighted reads of its input exact](findings_log.md#2026-10-14--a-normalisers-radial-identity-makes-weighted-reads-of-its-input-exact)
- [K3's step-0 TP rows are a fixed norm eps; the limit's eps handling hinges on a tolerance](findings_log.md#2026-10-14--k3s-step-0-tp-rows-are-a-fixed-norm-eps-the-limits-eps-handling-hinges-on-a-tolerance)
- [Frontier TP runs saturate the fill; replica table stale](findings_log.md#2026-10-14--frontier-tp-runs-saturate-the-fill-replica-table-stale)
- [Hard use counts cap Muon rank](findings_log.md#2026-10-14--hard-use-counts-cap-muon-rank)
- [CompleteP literal score scaling changes the query/key rules](findings_log.md#2026-10-14--completep-literal-score-scaling-changes-the-querykey-rules)
- [CompleteP and engine differ on α = ½ hidden decay](findings_log.md#2026-10-14--completep-and-engine-differ-on-α--½-hidden-decay)
- [Executed AdamW witnesses require positive epsilon](findings_log.md#2026-10-14--executed-adamw-witnesses-require-positive-epsilon)
- [Four-step TP depth slopes were a particle artifact and a layer-average transient](findings_log.md#2026-10-13--four-step-tp-depth-slopes-were-a-particle-artifact-and-a-layer-average-transient)
- [Expert granularity moves routed-expert initialization](findings_log.md#2026-10-13--expert-granularity-moves-routed-expert-initialization)
- [Imposed scales respect additive forward maxima](findings_log.md#2026-10-13--imposed-scales-respect-additive-forward-maxima)
- [Fixed-dominant damping needs distinct response data](findings_log.md#2026-10-13--fixed-dominant-damping-needs-distinct-response-data)
- [Fixed-filter transfer requires two response scalings](findings_log.md#2026-10-13--fixed-filter-transfer-requires-two-response-scalings)
- [The public bisection reproduces both engine depth-rule arms](findings_log.md#2026-10-13--the-public-bisection-reproduces-both-engine-depth-rule-arms)
- [An imposed α = ½ residual scale derives an α = 1 network unless init is depth-independent](findings_log.md#2026-10-13--an-imposed-α--½-residual-scale-derives-an-α--1-network-unless-init-is-depth-independent)
- [Activation correlation quadrature must scale with the feature RMS](findings_log.md#2026-10-12--activation-correlation-quadrature-must-scale-with-the-feature-rms)
- [Optimizer response, not covariance, controls normalised updates](findings_log.md#2026-10-12--optimizer-response-not-covariance-controls-normalised-updates)
- [Conditional squared coherence, not unconditional covariance, controls first-step Adam](findings_log.md#2026-10-12--conditional-squared-coherence-not-unconditional-covariance-controls-first-step-adam)
- [Composite transforms require one memory clock](findings_log.md#2026-10-12--composite-transforms-require-one-memory-clock)
- [Optimizer memory is transform configuration](findings_log.md#2026-10-12--optimizer-memory-is-transform-configuration)
- [Batch / duration transfer depends on transform memory and response](findings_log.md#2026-10-12--batch--duration-transfer-depends-on-transform-memory-and-response)
- [Learned-gain coherence across measured depths](findings_log.md#2026-10-12--learned-gain-coherence-across-measured-depths)
- [Damped first steps: review correction](findings_log.md#2026-10-12--damped-first-steps-review-correction)
- [External one-step support for the full untied PROP channel](findings_log.md#2026-10-12--external-one-step-support-for-the-full-untied-prop-channel)
- [Depth coherence validation rejects the unsplit channel model](findings_log.md#2026-10-12--depth-coherence-validation-rejects-the-unsplit-channel-model)
- [Scales are piecewise monomials](findings_log.md#2026-10-12--scales-are-piecewise-monomials)
- [Batch / duration rules depend on the optimizer's memory class; fixed-β transforms need a response law](findings_log.md#2026-10-12--batch--duration-rules-depend-on-the-optimizers-memory-class-fixed-β-transforms-need-a-response-law)
- [Adam's batch / duration rule is a two-moment normalisation with three regimes](findings_log.md#2026-10-12--adams-batch--duration-rule-is-a-two-moment-normalisation-with-three-regimes)
- [SDE factors fix noise and memory clocks, not the mean force](findings_log.md#2026-10-12--sde-factors-fix-noise-and-memory-clocks-not-the-mean-force)
- [SGD adapter onset and fixed-beta transfer: descriptive measurements](findings_log.md#2026-10-12--sgd-adapter-onset-and-fixed-beta-transfer-descriptive-measurements)
- [The AttnRes later-step detector lacks a power control](findings_log.md#2026-10-12--the-attnres-later-step-detector-lacks-a-power-control)
- [Four-step TP residuals scale with depth](findings_log.md#2026-10-12--four-step-tp-residuals-scale-with-depth)
- [Attention logits: nondegeneracy belongs to the trained scale; at init it really conflicts with non-laziness](findings_log.md#2026-10-12--attention-logits-nondegeneracy-belongs-to-the-trained-scale-at-init-it-really-conflicts-with-non-laziness) (the unit-gain point is attainable on the α = ½ transformers after findings_log 2026-10-28 desiderata)
- [Fixed-rank zero-init onset](findings_log.md#2026-10-12--fixed-rank-zero-init-onset)
- [Batch Adam cancellation is a width-limit prediction, not a finite-width property](findings_log.md#2026-10-12--batch-adam-cancellation-is-a-width-limit-prediction-not-a-finite-width-property)
- [Stacked transforms use block geometry; clipping follows retained score coordinates](findings_log.md#2026-10-11--stacked-transforms-use-block-geometry-clipping-follows-retained-score-coordinates)
- [The AttnRes later-step counts are uncalibrated](findings_log.md#2026-10-11--the-attnres-later-step-counts-are-uncalibrated)
- [AttnRes depth drift is optimizer-dependent, not solely an init transient](findings_log.md#2026-10-11--attnres-depth-drift-is-optimizer-dependent-not-solely-an-init-transient)
- [TP adapter steps and unsupported dynamics](findings_log.md#2026-10-11--tp-adapter-steps-and-unsupported-dynamics)
- [Adam's linear response has a scale absent from the sign regime](findings_log.md#2026-10-11--adams-linear-response-has-a-scale-absent-from-the-sign-regime)
- [Fixed-count reductions require verified physical axis roles](findings_log.md#2026-10-11--fixed-count-reductions-require-verified-physical-axis-roles)
- [Post-filter normalisation requires fixed momentum for SDE transfer](findings_log.md#2026-10-10--post-filter-normalisation-requires-fixed-momentum-for-sde-transfer)
- [Fixed-axis selections also require sparse first-step statistics](findings_log.md#2026-10-10--fixed-axis-selections-also-require-sparse-first-step-statistics)
- [Growing-axis selection requires sparse backward rules](findings_log.md#2026-10-10--growing-axis-selection-requires-sparse-backward-rules)
- [Constant folding must inspect keyword dependencies](findings_log.md#2026-10-10--constant-folding-must-inspect-keyword-dependencies)
- [Batch-position L2 requires reduction-size rules](findings_log.md#2026-10-10--batch-position-l2-requires-reduction-size-rules) (superseded: norms carry batch / position counts, `docs/done.md` 2026-10-24)
- [Cross-build selectors and batch-position feature axes](findings_log.md#2026-10-10--cross-build-selectors-and-batch-position-feature-axes)
- [Aggregate Adam pairing does not imply a tested-use action](findings_log.md#2026-10-10--aggregate-adam-pairing-does-not-imply-a-tested-use-action)
- [The engine fixes decay horizon; equivalence to final-loss-optimal decay is unproved](findings_log.md#2026-10-10--the-engine-fixes-decay-horizon-equivalence-to-final-loss-optimal-decay-is-unproved)
- [HDEPTH shared-control correction](findings_log.md#2026-10-10--hdepth-shared-control-correction)
- [Finite and limit TP runs share engine-scale damping](findings_log.md#2026-10-10--finite-and-limit-tp-runs-share-engine-scale-damping)
- [Delta-rule contradiction requires a certified executed gap](findings_log.md#2026-10-10--delta-rule-contradiction-requires-a-certified-executed-gap)
- [The reflected smooth-readout bracket is SGD-specific](findings_log.md#2026-10-10--the-reflected-smooth-readout-bracket-is-sgd-specific)
- [Paired-null small-width search audit](findings_log.md#2026-10-09--paired-null-small-width-search-audit)
- [A positions-derived update-rank cap is per parameter use](findings_log.md#2026-10-09--a-positions-derived-update-rank-cap-is-per-parameter-use)
- [TP Adam checks now exercise engine-scaled damping](findings_log.md#2026-10-09--tp-adam-checks-now-exercise-engine-scaled-damping)
- [Float saturation defeats bounded decay's ideal contraction](findings_log.md#2026-10-09--float-saturation-defeats-bounded-decays-ideal-contraction)
- [Contracting decay conflicts with growing delta-rule memory](findings_log.md#2026-10-09--contracting-decay-conflicts-with-growing-delta-rule-memory)
- [MSSP Regime III's router rules require its growing active count](findings_log.md#2026-10-09--mssp-regime-iiis-router-rules-require-its-growing-active-count)
- [DeepSeek-V4's finite mHC projection ends with row normalization](findings_log.md#2026-10-09--deepseek-v4s-finite-mhc-projection-ends-with-row-normalization)
- [StreamingLLM's learned sink is a token, not a denominator logit](findings_log.md#2026-10-09--streamingllms-learned-sink-is-a-token-not-a-denominator-logit)
- [McCandlish averages a varying noise scale over training](findings_log.md#2026-10-09--mccandlish-averages-a-varying-noise-scale-over-training)
- [Adam coherence laws remain declared; covariance probes are diagnostics](findings_log.md#2026-10-09--adam-coherence-laws-remain-declared-covariance-probes-are-diagnostics)
- [Degenerate activation constants follow executed autograd](findings_log.md#2026-10-08--degenerate-activation-constants-follow-executed-autograd)
- [Init coherence reaches unit-gauge forward rules structurally](findings_log.md#2026-10-08--init-coherence-reaches-unit-gauge-forward-rules-structurally)
- [Constant prediction follows rendered values and dtype](findings_log.md#2026-10-07--constant-prediction-follows-rendered-values-and-dtype)
- [LayerNorm constant prediction assumes centred iid coordinates](findings_log.md#2026-10-07--layernorm-constant-prediction-assumes-centred-iid-coordinates)
- [Recorded maps and norm epsilon are part of constant prediction](findings_log.md#2026-10-07--recorded-maps-and-norm-epsilon-are-part-of-constant-prediction)
- [Constant RMSNorm gains scale predicted moments](findings_log.md#2026-10-07--constant-rmsnorm-gains-scale-predicted-moments)
- [Scalar fusion now respects shared engine tensors through transparent FX views](findings_log.md#2026-10-07--a-scalar-on-one-use-of-a-shared-tensor-must-not-be-fused-into-its-producer)
- [A norm gain's first Adam step has stable logits, not only stable hidden RMS](findings_log.md#2026-10-07--a-norm-gains-first-adam-step-has-stable-logits-not-only-stable-hidden-rms)
- [Depthwise convolution is vector-like along channel width](findings_log.md#2026-10-07--depthwise-convolution-is-vector-like-along-channel-width)
- [Router scaling is a fan geometry question; fixed and growing expert counts select different rules](findings_log.md#2026-10-07--router-scaling-is-a-fan-geometry-question-fixed-and-growing-expert-counts-select-different-rules)
- [Weight-decay equilibrium with momentum: the per-step reading undercounts the radius by the steps' correlation sum](findings_log.md#2026-10-06--weight-decay-equilibrium-with-momentum-the-per-step-reading-undercounts-the-radius-by-the-steps-correlation-sum)
- [Open conflict: Power Lines' AdamW timescale shrinks with tokens per parameter; the engine holds it fixed](findings_log.md#2026-10-06--open-conflict-power-lines-adamw-timescale-shrinks-with-tokens-per-parameter-the-engine-holds-it-fixed)
- [PR #4 review corrections: shared parameters, explicit laws and theory-only constants](findings_log.md#2026-10-06--pr-4-review-corrections-shared-parameters-explicit-laws-and-theory-only-constants)
- [GPU validation: frontier replicas, larger GPT width transfer, LoRA sphere gauge](findings_log.md#2026-10-06--gpu-validation-frontier-replicas-larger-gpt-width-transfer-lora-sphere-gauge)
- [The master theorem for real transformers: rectangular weights, per-head blocks, trained limits, top-k MoE (cloud task T10)](findings_log.md#2026-10-05--the-master-theorem-for-real-transformers-rectangular-weights-per-head-blocks-trained-limits-top-k-moe-cloud-task-t10)
- [First-step constants from the limit: the first step's coefficients are a proved claim family and predict each group's step (cloud task T11)](findings_log.md#2026-10-05--first-step-constants-from-the-limit-the-first-steps-coefficients-are-a-proved-claim-family-and-predict-each-groups-step-cloud-task-t11)
- [Tensor Programs limits for every primitive, the frontier replicas against the limit, attention-probability dropout (cloud task T12)](findings_log.md#2026-10-05--tensor-programs-limits-for-every-primitive-the-frontier-replicas-against-the-limit-attention-probability-dropout-cloud-task-t12)
- [Repository review: execution-layer bugs fixed](findings_log.md#2026-10-05--repository-review-execution-layer-bugs-fixed)
- [Uniqueness, part 2: why the certificates said what they said, the two desiderata as constraints, order independence up to a certified gauge (cloud task T8)](findings_log.md#2026-10-04--uniqueness-part-2-why-the-certificates-said-what-they-said-the-two-desiderata-as-constraints-order-independence-up-to-a-certified-gauge-cloud-task-t8)
- [The propagation reading is derived: which part of a change is built through a weight's transpose (cloud task T9)](findings_log.md#2026-10-04--the-propagation-reading-is-derived-which-part-of-a-change-is-built-through-a-weights-transpose-cloud-task-t9)
- [Noise-scale claim, weight-decay principle, codegen, formalization map (PR #3)](findings_log.md#2026-10-04--noise-scale-claim-weight-decay-principle-codegen-formalization-map-pr-3)
- [Attention, coefficients and the rule model, strengthened (cloud task T14, five parts)](findings_log.md#2026-10-04--attention-coefficients-and-the-rule-model-strengthened-cloud-task-t14-five-parts)
- [Depth α on both sides: pre-norm limits for α ∈ [½, 1) and the trained stack (cloud task T1)](findings_log.md#2026-10-03--depth-α-on-both-sides-pre-norm-limits-for-α--½-1-and-the-trained-stack-cloud-task-t1)
- [Attention theory: a real witness, step 2, Adam, and the `unit_scores` puzzle (cloud task T2)](findings_log.md#2026-10-03--attention-theory-a-real-witness-step-2-adam-and-the-unit_scores-puzzle-cloud-task-t2)
- [Optimizer limits: reuse coherence, singular batches, rank-capped Muon and its regime (cloud task T3)](findings_log.md#2026-10-03--optimizer-limits-reuse-coherence-singular-batches-rank-capped-muon-and-its-regime-cloud-task-t3)
- [Gaussian constants: the remaining coefficients and accurate quadrature (cloud task T4)](findings_log.md#2026-10-03--gaussian-constants-the-remaining-coefficients-and-accurate-quadrature-cloud-task-t4)
- [LoRA and pretrained graphs: the limit, A's init, and the frozen-parameter leftovers (cloud task T5)](findings_log.md#2026-10-03--lora-and-pretrained-graphs-the-limit-as-init-and-the-frozen-parameter-leftovers-cloud-task-t5)
- [Random-matrix statistics of optimizer updates: SOAP's spread (cloud task T7)](findings_log.md#2026-10-03--random-matrix-statistics-of-optimizer-updates-soaps-spread-cloud-task-t7)
- [Frontier architectures (DeepSeek-V4, DeepSeek-V4.1-Flash, Kimi K3): general primitives, derived rules vs published, coordinate checks](findings_log.md#2026-10-03--frontier-architectures-deepseek-v4-deepseek-v41-flash-kimi-k3-general-primitives-derived-rules-vs-published-coordinate-checks)
- [Is the derived parameterization unique? The priority order decides two things: hidden-tensor scale and α](findings_log.md#2026-10-03--is-the-derived-parameterization-unique-the-priority-order-decides-two-things-hidden-tensor-scale-and-α)
- [Cross-architecture queue 2: LoRA under a frozen base; ViT d12; depth transfer](findings_log.md#2026-10-03--cross-architecture-queue-2-lora-under-a-frozen-base-vit-d12-depth-transfer)
- [Formalization round 5: trained residual / pre-norm / attention theorems, and what they found](findings_log.md#2026-10-03--formalization-round-5-trained-residual--pre-norm--attention-theorems-and-what-they-found)
- [Formalization round 4: trained-network rule soundness, and what it found about the engine](findings_log.md#2026-10-03--formalization-round-4-trained-network-rule-soundness-and-what-it-found-about-the-engine)
- [Dropout scaling derived: a constant rate is maximal; its effect fades in muP logits and alpha=1 streams](findings_log.md#2026-10-03--dropout-scaling-derived-a-constant-rate-is-maximal-its-effect-fades-in-mup-logits-and-alpha1-streams)
- [Correction: the rule-level theorems with growing sizes were vacuous (size convention)](findings_log.md#2026-10-03--correction-the-rule-level-theorems-with-growing-sizes-were-vacuous-size-convention)
- [Generality refactor: fixes (registry)](findings_log.md#2026-10-02--generality-refactor-fixes-registry)
- [SOAP's rank-one conformance failure is floating-point noise above a too-small damping](findings_log.md#2026-10-02--soaps-rank-one-conformance-failure-is-floating-point-noise-above-a-too-small-damping)
- [Generality refactor: transforms own their semantics; roles from structure](findings_log.md#2026-10-02--generality-refactor-transforms-own-their-semantics-roles-from-structure)
- [Unrolled maximality order: a stream's change before the block that reads it](findings_log.md#2026-10-02--unrolled-maximality-order-a-streams-change-before-the-block-that-reads-it)
- [Pretrained frozen parameters; upstream-first order inside a representative block](findings_log.md#2026-10-02--pretrained-frozen-parameters-upstream-first-order-inside-a-representative-block)
- [Frozen parameters](findings_log.md#2026-10-02--frozen-parameters)
- [Two unstated assumptions found by formalization: spread attention and a flat update spectrum](findings_log.md#2026-10-02--two-unstated-assumptions-found-by-formalization-spread-attention-and-a-flat-update-spectrum)
- [Cross-architecture validation (first results): tuned arms, lr transfer along width, and the measured duration exponent gamma](findings_log.md#2026-10-02--cross-architecture-validation-first-results-tuned-arms-lr-transfer-along-width-and-the-measured-duration-exponent-gamma)
- [Tensor Programs limit: the engine's exponents hold; weight reuse breaks init independence](findings_log.md#2026-10-01--tensor-programs-limit-the-engines-exponents-hold-weight-reuse-breaks-init-independence)
- [Generality refactor: fixes (executors)](findings_log.md#2026-10-01--generality-refactor-fixes-executors)
- [Formal verification round 2: rule fixes, rule findings, L3 / L4 results](findings_log.md#2026-10-01--formal-verification-round-2-rule-fixes-rule-findings-l3--l4-results)
- [Hardening: conformance tests, fixes they found, Lean proofs](findings_log.md#2026-10-01--hardening-conformance-tests-fixes-they-found-lean-proofs)
- [Audit: mistakes in the theory and confounds in recent findings](findings_log.md#2026-10-01--audit-mistakes-in-the-theory-and-confounds-in-recent-findings)
- [SOAP's drift explained by a measured spread; the derived rule transfers](findings_log.md#2026-10-01--soaps-drift-explained-by-a-measured-spread-the-derived-rule-transfers)
- [Calculus-derived rules transfer in training: Adam, Muon, Shampoo, Lion; SOAP drifts](findings_log.md#2026-10-01--calculus-derived-rules-transfer-in-training-adam-muon-shampoo-lion-soap-drifts)
- [Optimizer calculus: any preconditioner's rules from its gradient transform](findings_log.md#2026-10-01--optimizer-calculus-any-preconditioners-rules-from-its-gradient-transform)
- [Geometry presets on a modern transformer: all transfer; HyperP best; nGPT stream hurts here](findings_log.md#2026-09-30--geometry-presets-on-a-modern-transformer-all-transfer-hyperp-best-ngpt-stream-hurts-here)
- [Unit-scaling constants derived: init statistics predicted layer by layer](findings_log.md#2026-09-30--unit-scaling-constants-derived-init-statistics-predicted-layer-by-layer)
- [A near-zero embedding init is an lr schedule in disguise (all of ArchScale's gain)](findings_log.md#2026-09-30--a-near-zero-embedding-init-is-an-lr-schedule-in-disguise-all-of-archscales-gain)
- [Correction: blocks' own updates DO add coherently over depth; no dilution K](findings_log.md#2026-09-30--correction-blocks-own-updates-do-add-coherently-over-depth-no-dilution-k)
- [HDiT's P_eff saturates with width: muP's 1/n is asymptotically right for Adam](findings_log.md#2026-09-30--hdits-p_eff-saturates-with-width-mups-1n-is-asymptotically-right-for-adam)
- [(Superseded above) Depth coherence has its own dilution K ~ 20-50; alpha = min(L^-1/2, sqrt(K)/L)](findings_log.md#2026-09-30--superseded-above-depth-coherence-has-its-own-dilution-k--20-50-alpha--minl-12-sqrtkl) *(superseded)*
- [The engine derives Adam's coherence law itself](findings_log.md#2026-09-30--the-engine-derives-adams-coherence-law-itself)
- [Theory of Adam's update coherence; it accounts for HDiT's lr drift](findings_log.md#2026-09-30--theory-of-adams-update-coherence-it-accounts-for-hdits-lr-drift)
- [HDiT: engine rules cut lr drift ~3x but over-correct; independent level widths](findings_log.md#2026-09-30--hdit-engine-rules-cut-lr-drift-3x-but-over-correct-independent-level-widths)
- [HDiT LR transfer at widths 64-512 (weaker than first stated)](findings_log.md#2026-09-30--hdit-lr-transfer-at-widths-64-512-weaker-than-first-stated)
- [CNN and HDiT LR sweeps: small widths are not decisive; coordinate checks are](findings_log.md#2026-09-30--cnn-and-hdit-lr-sweeps-small-widths-are-not-decisive-coordinate-checks-are)
- [HDiT: per-stack depth axes, and shared conditioning couples them](findings_log.md#2026-09-30--hdit-per-stack-depth-axes-and-shared-conditioning-couples-them)
- [LR transfer on a real model, rules traced by the frontend](findings_log.md#2026-09-30--lr-transfer-on-a-real-model-rules-traced-by-the-frontend)
- [Correction: single-seed loss comparisons at this scale are within noise](findings_log.md#2026-09-30--correction-single-seed-loss-comparisons-at-this-scale-are-within-noise)
- [Batch-size validation: the sweep sat at the noise/signal crossover](findings_log.md#2026-09-30--batch-size-validation-the-sweep-sat-at-the-noisesignal-crossover)
- [Hypersphere optimizers: update spectrum decides the rule; HyperP's LM head](findings_log.md#2026-09-30--hypersphere-optimizers-update-spectrum-decides-the-rule-hyperps-lm-head)
- [Why unit-scaled attention needs a norm (muS), derived](findings_log.md#2026-09-30--why-unit-scaled-attention-needs-a-norm-mus-derived)
- [Batch and duration rules from one principle; epsilon disagrees with Complete(d)P](findings_log.md#2026-09-30--batch-and-duration-rules-from-one-principle-epsilon-disagrees-with-completedp)
- [Gradient correlation across positions is unlearned structure, mostly Zipf early](findings_log.md#2026-09-30--gradient-correlation-across-positions-is-unlearned-structure-mostly-zipf-early)
- [What is shared across layers: direct updates yes, rotated changes mostly not](findings_log.md#2026-09-30--what-is-shared-across-layers-direct-updates-yes-rotated-changes-mostly-not)
- [Block updates add up far less coherently over depth than assumed](findings_log.md#2026-09-30--block-updates-add-up-far-less-coherently-over-depth-than-assumed)
- [alpha = 1/2 vs alpha = 1 is a choice between two desiderata](findings_log.md#2026-09-30--alpha--12-vs-alpha--1-is-a-choice-between-two-desiderata)
- [Final-norm Adam epsilon should scale as 1/n (Complete(d)P table)](findings_log.md#2026-09-30--final-norm-adam-epsilon-should-scale-as-1n-completedp-table)
