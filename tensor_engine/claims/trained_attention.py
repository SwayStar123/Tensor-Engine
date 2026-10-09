"""Rule-level soundness for TRAINED attention networks (causal head, several heads, trained one-hot embedding), no gradient independence.

Lean: statements generated into `formal/TensorEngine/Generated/TrainedAttention.lean`; proofs in
`formal/TensorEngine/Proofs/TrainedAttention.lean` (lemmas under `formal/TensorEngine/Proofs/TrainedAttention/`, namespace
`TensorEngine.Rules.TrainedAttn`). Formalization round 5.

Round 4 proved the engine's exponents bound a TRAINED two-layer MLP (`trained_rules.py`): an init matrix acts on ANY vector
(however it depends on the matrix) with its operator norm, so no gradient independence is needed. Here the same device is
applied to the pre-norm attention block of the behaviour dump (`attn_plain`: `Rules.Attn.ops`; and its variant with a
fixed number of heads and a growing head_dim, `Rules.AttnHd.ops`, `tests/models.py::attention_block(grow="head_dim")`):
on the operator-norm event every base-point quantity of the block is deterministically bounded, so the products of the
attention ops (scores, softmax, attention) are bounded by Cauchy-Schwarz / Jensen / the softmax's Lipschitz bound with no
independence, and the expectations E[1_E ms(.)] of the downstream quantities follow by integrating the pointwise bounds.
The consistency with engine finding 9 (attention learns one step late in the muP limit: `heads_first_step_attention`):
these theorems are UPPER bounds and assert no attainment; none of their hypotheses implies that the scores are nonzero
after one step.

Round 6 (T2 part A) adds a GAUSSIAN witness (`trained_attention_gaussian_witness`: independent Gaussian init arrays with
nonzero attention weights, nonzero Adam history on every matrix) and the probability of the norm-input lower-bound event
(`trained_attention_lower_event`): the embedding's chi-square lower tail and the residual sum's non-cancellation.
Round 7 (T14 part B) states both for ANY number T >= 2 of distinct tokens and H >= 2 heads (the shape `Gw.Cfg`): the
value-independence claim is then proved at its true size 1/T (the T embedding columns are near-orthogonal and the attention
weights at most e^2 / T on the score event), with constants independent of T, and the probability of the event is bounded
with exact second moments (no operator-norm constants): it is at least 1/2 from N = 270 for T = H = 2 instead of N ~ 2^24.
Lemmas under `formal/TensorEngine/Proofs/TrainedAttention/Gauss*.lean` (namespace `Rules.TrainedAttn.Gw`).
"""
from __future__ import annotations

from .core import Claim  # noqa: F401

AREA = "TrainedAttention"
LEAN_IMPORTS: tuple[str, ...] = ("TensorEngine.Proofs.TrainedAttention.Natural",
                                 "TensorEngine.Proofs.TrainedAttention.Witness",
                                 "TensorEngine.Proofs.TrainedAttention.GaussFinal",
                                 "TensorEngine.Proofs.TrainedAttention.GaussHalf",
                                 "TensorEngine.Proofs.TrainedAttention.Concentration")
EXTRA_THEOREMS: tuple[str, ...] = (
    "Rules.TrainedAttn.attnHd_trained_core", "Rules.TrainedAttn.attn_plain_trained_core",
    "Rules.TrainedAttn.head_energy_concentration", "Rules.TrainedAttn.headSq_concentration",
    "Rules.TrainedAttn.realised_of", "Rules.TrainedAttn.baseFwd_of", "Rules.TrainedAttn.cond_of_natural",
    "Rules.TrainedAttn.adamMat_entries", "Rules.TrainedAttn.adamVec_entries",
    "Rules.TrainedAttn.headSup_of_heads_le", "Rules.TrainedAttn.prefix_chain", "Rules.TrainedAttn.attn_chain",
    "Rules.TrainedAttn.softmax_change_sq", "Rules.TrainedAttn.contract_change_sq", "Rules.TrainedAttn.ms_linear_entry",
    "Rules.TrainedAttn.norm_change_le", "Rules.TrainedAttn.attend_local", "Rules.TrainedAttn.softmax_local",
    "Rules.TrainedAttn.prefix_claims", "Rules.TrainedAttn.contract_claims", "Rules.TrainedAttn.softmax_claims",
    "Rules.TrainedAttn.attend_claims", "Rules.TrainedAttn.wo_claims", "Rules.TrainedAttn.res_claims",
    "Rules.TrainedAttn.lnf_claims", "Rules.TrainedAttn.unembed_claims", "Rules.TrainedAttn.prefix_uppers",
    "Rules.attnHd_adam_bounds", "Rules.attn_prefix_bounds", "Rules.TrainedAttn.Witness.cond",
    "Rules.TrainedAttn.Witness.randBase", "Rules.TrainedAttn.Witness.adamNet", "Rules.TrainedAttn.Witness.struct",
    "Rules.TrainedAttn.Witness.scales", "Rules.TrainedAttn.Witness.witness_conclusion",
    "Rules.TrainedAttn.Chi.chi_lower", "Rules.TrainedAttn.Gw.glin", "Rules.TrainedAttn.Gw.q_sq",
    "Rules.TrainedAttn.Gw.S_sq", "Rules.TrainedAttn.Gw.lg_sq", "Rules.TrainedAttn.Gw.fS_ok",
    "Rules.TrainedAttn.Gw.fZ_ok", "Rules.TrainedAttn.Gw.fU_ok", "Rules.TrainedAttn.Gw.baseOnly",
    "Rules.TrainedAttn.Gw.scales", "Rules.TrainedAttn.Gw.struct", "Rules.TrainedAttn.Gw.adamNet",
    "Rules.TrainedAttn.Gw.gaussInit", "Rules.TrainedAttn.Gw.witness_natural", "Rules.TrainedAttn.Gw.chi_event",
    "Rules.TrainedAttn.Gw.res_event", "Rules.TrainedAttn.Gw.ev_compl_le", "Rules.TrainedAttn.Gw.probBound_tendsto",
    "Rules.TrainedAttn.Gw.ev_prob_pos", "Rules.TrainedAttn.Gw.P_le_exp2", "Rules.TrainedAttn.Gw.W_sq_le",
    "Rules.TrainedAttn.Gw.Z_sumsq_le_T", "Rules.TrainedAttn.Gw.Z_ms_le_T", "Rules.TrainedAttn.Gw.hv_sq",
    "Rules.TrainedAttn.Gw.ho_sq", "Rules.TrainedAttn.Gw.score_tail", "Rules.TrainedAttn.Gw.score_compl",
    "Rules.TrainedAttn.Gw.gaussAll_compl_real", "Rules.TrainedAttn.Gw.q_ge_n", "Rules.TrainedAttn.Gw.probBound_le_half",
    "Rules.TrainedAttn.Gw.ev_prob_half",
)

_SEMANTICS = (
    "Semantics: for each width N >= 1 a probability space Omega_N carries the randomness; a realisation "
    "`Rules.TrainedAttn.Inst V H D T` is the pre-norm attention block of `Rules.Attn.ops` / `Rules.AttnHd.ops` (tokens, "
    "embed = a TRAINED linear layer on a one-hot input (a column lookup), RMS norm with a gain, W_q, W_k, W_v, per-head "
    "scores with multiplier kappa, the causal softmax row of the query row, attention, W_o, residual add, final RMS norm "
    "with a gain, unembed) with H heads of D coordinates (d_model = H D), T positions, a vocabulary of V tokens, at the "
    "hybrid base point of round 4: every matrix at its init W0, every norm gain at its base value, each trained matrix "
    "carrying its grown part G (the sum of its earlier steps) and its last step dW. The changes are the MODEL's channel "
    "decomposition (shared 0, local 1, prop 2), not the executed activations: a linear op's change is `lchg` (shared "
    "k dW x + k dW dx_S + k G dx_S, local k W0 dx_L + k G dx_L + k W0 dx_S, prop k W0 dx_P + k G dx_P: it drops "
    "dW dx_L, dW dx_P and G x), every other op's change in channel c is the op executed at its inputs moved by their "
    "channel-c changes minus the op at the base point, a norm's gain moves by its step in the shared channel only. One "
    "REPRESENTATIVE query row (the causal row of the last position, which attends all T keys). `Upper` means q(N) <= C "
    "N^(2 val e) for all N >= 1 along a ray of the axes (rates r >= 0).")

_QUANTITIES = (
    "The quantities `qAll` (indexed by the graph's tensors: tokens, embed, ln, W_q, W_k, W_v, scores, probs, attn, merge, "
    "W_o, res, ln_f, unembed): for the prefix (embed, ln, W_q, W_k, W_v), the scores, the probabilities and the "
    "attention output they are EXPLICIT constants times the parameters' scales that bound the realisation's mean squares "
    "POINTWISE on E (`Realised`: for every draw in E, for every position / head / key); for W_o, the residual, ln_f and "
    "the unembedding they are the truncated expectations E[1_E ms(.)] of the realisation's own changes (so the "
    "statement `ChangeR` about them is about the real quantities), and the forward values of the scores, the attention "
    "output and the logits are bounded by the base point's forward hypotheses (`BaseFwd`). Conclusion `ChangeR`: the "
    "forward quantity and each channel's change of every tensor is at most a constant times N^(2 e) for the exponent e "
    "the engine derives (`AttnHd.vals` / `Attn.vals`, kernel-computed, equal to `solve`'s evaluation by the differential "
    "test: `sweep_builtin attn_head_dim_adam` / `attn_plain_adam`).")

_HYPS = (
    "Hypotheses. (1) `Scales`: the sizes V (Theta(1)), D, d_model = H D, T are `SizeTheta` along the ray; the "
    "multipliers, init scales sd^2, entry bounds a, g of each matrix's step and grown part, the gains' bounds and the "
    "score multiplier kappa have the engine's scales (as UPPER bounds); the lower bounds xl, xlf of the two norms' "
    "inputs and the embedding's init scale are lower scales; (2) an event E_N (measurable) on which every draw satisfies "
    "`Cond`: the six init matrices have the operator-norm bound |W0 v|^2 <= 64 sd^2 (m + n) |v|^2 for ALL v, every step "
    "and grown part has entries bounded by a, g (Adam: a = eta_max adamBound, g = t eta_max adamBound, "
    "`abs_adamDir_le`; any gradient sequence), the gains are bounded, eps >= 0, the base point's norm inputs have mean "
    "square at least xl (embed, every position) and xlf (the residual sum), the query row attends all keys; NOTHING "
    "about how the steps depend on the init weights (this is what makes it the trained network); (3) the base point's "
    "FORWARD claims, which hold at initialisation (the engine's value-independence assumption is one of them, `fZ`): "
    "E[1_E ms(scores)] <= K_S kappa^2 D q_q q_k, E[1_E ms(attn)] <= K_Z q_v / T, E[1_E ms(logits)] <= K_U ku^2 sU^2 "
    "d_model gamma_f^2; (4) the truncated mean squares of the attention output and of the changes of W_o, the residual sum and ln_f integrable (`iZ`, `iO`, `iR`, `iY`). ")

_NOT_COVERED = (
    "NOT covered: attainment (these are upper bounds; see `heads_first_step_attention` for steps 0 and 1: the "
    "attention weights are exactly uniform after one step in the width limit, so W_q / W_k reach the engine's envelope "
    "one step late, and no hypothesis here implies otherwise); the probability of E in general (the operator-norm part: "
    "`trained_attention_gaussian_event`; the lower-bound events of the norm inputs are hypotheses of the general theorem; "
    "for the Gaussian witness network they are bounded, `trained_attention_lower_event`); the executed activations "
    "(the model's channel decomposition only); several query rows; weight decay, retraction, per-group rescaling of the "
    "learning rate beyond eta_s; the forward claims at a GROWN base point (the readout's forward is an init value, "
    "round-4 finding 7); the value-independence claim with a repeated-token vocabulary of size o(T) (then the "
    "attention output's init scale is Theta(ms v), not ms v / T: `tests/test_claims_trained_attention.py`).")

TRAINED_ATTENTION_ADAM_ENTRIES = Claim(
    name="trained_attention_adam_entries",
    used_by=("`Cond`'s entry bounds (`eE` ... `eU`, the gains' step bounds) from the executed Adam of the shipped "
             "optimizer: `AdamNet`, `cond_of_natural`"),
    statement=("Deterministic. If a matrix's step at count t >= 1 is dW = -eta_t adamDir(g_ij, t) and its grown part "
               "G = -sum_(1 <= s < t) eta_s adamDir(g_ij, s) for ARBITRARY gradient sequences g_ij of each entry "
               "(`AdamMat`; 0 <= beta1, beta1^2 < beta2 < 1, eps >= 0), with |eta_s| <= eta_max for 1 <= s <= t, then "
               "every entry satisfies |dW_ij| <= eta_max adamBound(beta1, beta2) and |G_ij| <= t eta_max adamBound "
               "(`abs_adamDir_le`: the sup of Adam's direction is a constant of the betas whatever the gradients); a "
               "gain's step likewise. These are the entry bounds a, g that `Cond` asks of a trained network; with "
               "them a trained matrix acts on any input with the aligned gain n^2 (`ms_linear_entry`). Not covered: "
               "weight decay, retraction, duration-scaled betas."),
    terms=(),
    lean_identity="""∀ (m nn : ℕ) (dW G : Fin m → Fin nn → ℝ) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ),
  Rules.TrainedAttn.AdamMat dW G b1 b2 ε t η → 0 ≤ b1 → b1 ^ 2 < b2 → b2 < 1 → 0 ≤ ε → 1 ≤ t →
  ∀ ηm : ℝ, (∀ s, 1 ≤ s → s ≤ t → |η s| ≤ ηm) →
    (∀ i j, |dW i j| ≤ ηm * Rules.Actions.adamBound b1 b2) ∧
    (∀ i j, |G i j| ≤ t * ηm * Rules.Actions.adamBound b1 b2)""",
)

TRAINED_ATTENTION_SCORE_CONSTS = Claim(
    name="trained_attention_score_consts",
    used_by=("`attnHd_adam_trained`: with a bounded number of heads the per-head conditions and the uniform bounds on "
             "the base scores and their changes follow from the operator-norm event (the softmax's Lipschitz bound "
             "needs |S|, |dS| bounded)"),
    statement=("Deterministic, one realisation. A vector of H D coordinates read as H heads of D coordinates; for a "
               "realisation satisfying `Cond` whose per-head squared norms of q, k and of their changes are at most "
               "beta D times the corresponding quantity of `qAll` (`HeadSup`; for a BOUNDED number of heads H <= beta "
               "it follows from the mean-square bounds, `headSup_of_heads_le`: one head's squared norm is at most "
               "H D ms), the base scores and the score changes are bounded by constants M0, M1 independent of N: "
               "|kappa| (beta D q) <= beta C K with |kappa| D <= K (the scores' multiplier has exponent at most -val(D) "
               "so kappa D is bounded) and q, k bounded by the prefix's own evaluation (`prefix_uppers`, from "
               "`attn_prefix_bounds`). These constants enter the softmax's e^(4 M) factors of the change of the "
               "attention weights (`softmax_change_sq`)."),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ) (ed hk : Rules.Exp),
  Rules.TrainedAttn.Scales A r p V H D T ed hk → ∀ β : ℝ, 0 ≤ β →
    ∃ M0 M1 : ℝ, 0 ≤ M0 ∧ 0 ≤ M1 ∧ ∀ N : ℝ, 1 ≤ N → ∀ (I : Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N)),
      Rules.TrainedAttn.Cond p N I →
      Rules.TrainedAttn.HeadSup β (Rules.TrainedAttn.q3 A r p V H D) (Rules.TrainedAttn.q4 A r p V H D)
        (Rules.TrainedAttn.q5 A r p V H D) N I →
      (∀ hd s, |I.S hd s| ≤ M0) ∧ ∀ c hd s, |I.dS c hd s| ≤ M1""",
)

TRAINED_ATTENTION_HEAD_CONCENTRATION = Claim(
    name="trained_attention_head_concentration",
    used_by=("a probabilistic route toward the pointwise `HeadSup` hypothesis when heads grow: it controls the exact "
             "head energies of q, k, v or a channel change once their fourth moments are supplied"),
    statement=("Let a finite type alpha index any family of nonnegative head energies f_a on one probability space. "
               "If every squared energy is integrable and E[f_a^2] <= B^2, with B > 0, then for every beta > 0, "
               "P(exists a, f_a > beta B) <= |alpha| / beta^2. This is the fourth-moment Markov bound followed by "
               "a union bound; heads need not be independent. Taking alpha to contain all heads, tokens and the six "
               "base/change families gives a growing-head event with sublinear maximum whenever beta grows faster "
               "than sqrt(|alpha|). What it does NOT prove: the width-independent beta used by the current `Upper` "
               "theorem, or the fourth-moment premise for arbitrary trained Adam changes. Those can fail because an "
               "executed update may concentrate in one head (`trained_attention_heads_finding`). At Gaussian init "
               "the premise is the standard finite fourth moment; after training it requires a separate tail theorem."),
    terms=(),
    lean_identity="""(∀ {Ω α : Type} [MeasurableSpace Ω] [Fintype α] (μ : Measure Ω)
  (f : α → Ω → ℝ) (B β : ℝ), 0 < B → 0 < β → (∀ a ω, 0 ≤ f a ω) →
  (∀ a, Integrable (fun ω => (f a ω) ^ 2) μ) → (∀ a, ∫ ω, (f a ω) ^ 2 ∂μ ≤ B ^ 2) →
    μ.real {ω | ∃ a, β * B < f a ω} ≤ Fintype.card α / β ^ 2) ∧
  (∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) (H D : ℕ)
    (x : Ω → Fin (H * D) → ℝ) (B β : ℝ), 0 < B → 0 < β →
    (∀ hd, Integrable (fun ω => (Rules.TrainedAttn.headSq (x ω) hd) ^ 2) μ) →
    (∀ hd, ∫ ω, (Rules.TrainedAttn.headSq (x ω) hd) ^ 2 ∂μ ≤ B ^ 2) →
      μ.real {ω | ∃ hd, β * B < Rules.TrainedAttn.headSq (x ω) hd} ≤ H / β ^ 2)""",
)

TRAINED_ATTENTION_HEADS_FINDING = Claim(
    name="trained_attention_heads_finding",
    used_by=("why `attn_plain_adam_trained` (heads growing at fixed head_dim) takes the per-head conditions and the "
             "score constants as hypotheses while `attnHd_adam_trained` (bounded heads, head_dim growing) derives them"),
    statement=("Deterministic engine finding of round 5 (a limit of the proof technique, not an engine bug). For ANY H, "
               "D >= 1 and any scale s there is an H D x H D matrix W = `oneRow` (one row, (head 0, coordinate 0), equal "
               "to s (1, ..., 1)) with the engine's operator-norm bound |W v|^2 <= 64 s^2 (m + n) |v|^2 for all v, and a "
               "BOUNDED input change dx = (1, ..., 1) (an Adam-direction-shaped vector: entries of modulus <= 1) such "
               "that the whole of W dx sits in head 0: headSq(W dx, head 0) = H (D ms(W dx)), H times the average "
               "share, and ms(W dx) > 0. So the per-head condition `HeadSup` (no head carries more than beta times the "
               "average share of q, k, v and of their changes) is NOT implied by the operator-norm event when the "
               "number of heads H grows. Consequences: (a) with a bounded number of heads (head_dim growing) the "
               "share is at most H <= beta times the average, the condition is derived (`headSup_of_heads_le`); (b) "
               "with H -> infinity heads of fixed head_dim the theorem takes `HeadSup` and the uniform bounds on |S|, "
               "|dS| as hypotheses; at Gaussian init they hold with probability -> 0 for any N-independent constants "
               "(the maximum over H T i.i.d. heads' scores grows like sqrt(2 ln(H T)); the exponents of the engine "
               "are scalings up to such logarithmic factors, which the Upper-bound form cannot absorb); "
               "(c) numerically (tests/test_claims_trained_attention.py) an Adam-trained block does NOT show "
               "polynomial concentration: the max/mean head share of dq, dk, dv grows like a logarithm (about 3 to 15 "
               "from 8 to 512 heads) and max |dS|, |S| over heads and keys saturate. So the engine's rules are not "
               "contradicted for heads-growing blocks; their trained-network soundness is proved here only on events "
               "with the per-head conditions. Whether the softmax change rule ms(dP) <= ms(dS) / T^2 survives an "
               "adversarial one-head concentration is not decided here: a concentrated head saturates its own row, "
               "but its contribution to the head-averaged ms(dP) is diluted by 1/H."),
    terms=(),
    lean_identity="""∀ (H D : ℕ) (hH : 0 < H) (hD : 0 < D) (s : ℝ), s ≠ 0 →
  Rules.TrainedAttn.OpB (H * D) (H * D) (64 * s ^ 2) (Rules.TrainedAttn.oneRow hH hD s) ∧
  Rules.TrainedAttn.headSq (Ops.linear 1 (Rules.TrainedAttn.oneRow hH hD s) (fun _ => (1 : ℝ))) (⟨0, hH⟩ : Fin H)
    = (H : ℝ) * ((D : ℝ) * Ops.meanSquare (H * D) (Ops.linear 1 (Rules.TrainedAttn.oneRow hH hD s) (fun _ => (1 : ℝ)))) ∧
  0 < Ops.meanSquare (H * D) (Ops.linear 1 (Rules.TrainedAttn.oneRow hH hD s) (fun _ => (1 : ℝ)))""",
)

_ATTN_STATEMENT = (
    _SEMANTICS + " " + _QUANTITIES + " " + _HYPS)

RULE_MODEL_ATTN_HD_ADAM_TRAINED = Claim(
    name="rule_model_attn_hd_adam_trained",
    used_by=("solve.evaluate on the derived attention block with a FIXED number of heads and a growing head_dim "
             "(`tests/models.py::attention_block(grow=\"head_dim\")`, `AttnHd.ops`) + Adam: no gradient independence, no "
             "assumed actions, no assumed per-head conditions"),
    statement=(_ATTN_STATEMENT + "Head structure: the number of heads is bounded, (H N : R) <= beta (beta is also the "
               "constant of the per-head conditions), head_dim D ~ N^(width 1), scores' multiplier kappa ~ width^-1 "
               "(`derive_for`: factor n^-1), contraction aligned gain D; the per-head conditions `HeadSup` and the "
               "uniform score constants M0, M1 are DERIVED (`headSup_of_heads_le`, `score_consts`), so the event E "
               "carries only the operator-norm / step / lower-bound conditions of `Cond`. Conclusion: there are "
               "constants M0, M1 with `Realised` (the pointwise bounds on E of the prefix and attention part), "
               "`BaseFwd` and `ChangeR` for every tensor of `AttnHd.vals`. " + _NOT_COVERED),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ),
  Rules.TrainedAttn.Scales A r p V H D T (Rules.Attn.width 1) (Rules.Attn.width (-1)) →
  Rules.TrainedAttn.RandBase A r p V H D T net E β KS KZ KU → (∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) →
    ∃ M0 M1 : ℝ, Rules.TrainedAttn.Realised A r p V H D T net E β KS M0 M1 ∧
      Rules.TrainedAttn.BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Rules.AttnHd.vals.length),
        Rules.ChangeR A r (Rules.TrainedAttn.qAll A r p V H D T net E β KS KU M0 M1 i) Rules.AttnHd.vals[i]""",
)

RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL = Claim(
    name="rule_model_attn_hd_adam_trained_natural",
    used_by=("the natural form of `rule_model_attn_hd_adam_trained`: Adam and Gaussian init, the operator-norm and "
             "entry-bound hypotheses derived"),
    statement=(_SEMANTICS + " " + _QUANTITIES + " As `rule_model_attn_hd_adam_trained`, with `Cond` DERIVED: (a) "
               "`AdamNet`: every matrix's step and grown part are the executed Adam directions of ARBITRARY gradient "
               "sequences (`AdamMat`) with learning-rate schedules bounded by eta_max whose entry bounds "
               "a = eta_max adamBound, g = t eta_max adamBound are the model's `Par` entries, and the gains' steps "
               "likewise (`AdamVec`); (b) `GaussInit`: each init matrix is sd Z with Z the matrix's Gaussian array; E "
               "is ANY measurable event inside the operator-norm event of the six matrices (`GaussAll`) and the base "
               "point's lower-bound event (`LowEv`: ms(embed) >= xl at every position, ms(res) >= xlf); "
               "(c) `Struct`: sizes positive, multipliers, eps >= 0, the gains' base bounds, the query row (all "
               "deterministic); (d) `BaseOnly`: the base point's forward claims and integrability. The probability of "
               "the operator-norm part is `trained_attention_gaussian_event`; the lower-bound event's probability is "
               "not proved in general (for the embedding it is a chi-square lower tail; for the residual sum, a "
               "non-cancellation of the base-point sum); for the Gaussian witness network of "
               "`trained_attention_gaussian_witness` both are bounded (`trained_attention_lower_event`). " + _NOT_COVERED),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N))
    (Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ)
    (Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ)
    (Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ) (β KS KZ KU : ℝ),
  Rules.TrainedAttn.Scales A r p V H D T (Rules.Attn.width 1) (Rules.Attn.width (-1)) →
  Rules.TrainedAttn.Struct net p → Rules.TrainedAttn.AdamNet net p →
  Rules.TrainedAttn.GaussInit net p Ze Zq Zk Zv Zo Zu →
  ∀ (E : ∀ N, Set (Ω N)), (∀ N, MeasurableSet (E N)) →
  (∀ N, E N ⊆ Rules.TrainedAttn.GaussAll Ze Zq Zk Zv Zo Zu N ∩ Rules.TrainedAttn.LowEv net p N) →
  Rules.TrainedAttn.BaseOnly A r p V H D T net E β KS KZ KU → (∀ N : ℝ, 1 ≤ N → (H N : ℝ) ≤ β) →
    ∃ M0 M1 : ℝ, Rules.TrainedAttn.Realised A r p V H D T net E β KS M0 M1 ∧
      Rules.TrainedAttn.BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Rules.AttnHd.vals.length),
        Rules.ChangeR A r (Rules.TrainedAttn.qAll A r p V H D T net E β KS KU M0 M1 i) Rules.AttnHd.vals[i]""",
)

TRAINED_ATTENTION_GAUSSIAN_EVENT = Claim(
    name="trained_attention_gaussian_event",
    used_by="the probability of the operator-norm part of the event of `rule_model_attn_hd_adam_trained_natural`",
    statement=("Let each of the six init matrices of the block (embed d_model x V, W_q, W_k, W_v, W_o d_model x d_model, "
               "unembed V x d_model) be sd times an array of independent N(0, 1) entries (independence within a matrix; "
               "different matrices may be dependent). Then the event `GaussAll` on which all six have the operator-norm "
               "bound |Z v|^2 <= 64 (m + n) |v|^2 has complement probability at most the sum over the six matrices "
               "of (9 e^-8)^(m + n) (`Trained.measure_gaussEv_compl`, the rectangular Gaussian operator-norm theorem; "
               "9 e^-8 < 1), so 1 - O((9 e^-8)^(d_model)) for d_model -> infinity at fixed V. Gaussian entries are "
               "assumed (the tail bound uses the Gaussian law). Measurability of the event is not claimed here "
               "(`rule_model_attn_hd_adam_trained_natural` takes a measurable E inside it)."),
    terms=(),
    lean_identity="""∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (V H D : ℝ → ℕ) (Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ)
    (Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ)
    (Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ),
  (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (V N) => Ze N q.1 q.2)) →
  (∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zq N q.1 q.2)) →
  (∀ N i j, HasLaw (Zq N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zk N q.1 q.2)) →
  (∀ N i j, HasLaw (Zk N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zv N q.1 q.2)) →
  (∀ N i j, HasLaw (Zv N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (H N * D N) × Fin (H N * D N) => Zo N q.1 q.2)) →
  (∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) →
  (∀ N, iIndepFun (fun q : Fin (V N) × Fin (H N * D N) => Zu N q.1 q.2)) →
  (∀ N i j, HasLaw (Zu N i j) (gaussianReal 0 1)) → ∀ N : ℝ,
    volume (Rules.TrainedAttn.GaussAll Ze Zq Zk Zv Zo Zu N)ᶜ ≤
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (V N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + H N * D N)) +
      ENNReal.ofReal ((9 * Real.exp (-8)) ^ (H N * D N + V N))""",
)

RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED = Claim(
    name="rule_model_attn_plain_adam_trained",
    used_by=("solve.evaluate on the behaviour dump's `attn_plain` (heads growing at a fixed head_dim, `Attn.ops`) + Adam: "
             "no gradient independence, no assumed actions; the per-head conditions are hypotheses"),
    statement=(_ATTN_STATEMENT + "Head structure: heads H ~ N^(width 1) at fixed head_dim (D ~ N^0), kappa ~ N^0 "
               "(`derive_for`: factor 1), contraction aligned gain 1. For a growing number of heads the per-head "
               "conditions `HeadSup` (no head carries more than beta times the average share of q, k, v and of their "
               "changes) and the uniform bounds M0, M1 on |S|, |dS| are HYPOTHESES (`RandHyps.head`, `hM0`, `hM1`): "
               "they are not implied by the operator-norm event (`trained_attention_heads_finding`) and at "
               "Gaussian init they hold with probability -> 0 for N-independent constants, so on this variant the "
               "theorem is a statement on an event whose probability is not controlled; numerically the engine's "
               "exponents hold up to logarithmic factors (tests/test_claims_trained_attention.py). Conclusion: "
               "`Realised`, `BaseFwd` and `ChangeR` for every tensor of `Attn.vals`. " + _NOT_COVERED),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N)) (E : ∀ N, Set (Ω N)) (β KS KZ KU : ℝ),
  Rules.TrainedAttn.Scales A r p V H D T Rules.Exp.one Rules.Exp.one →
  Rules.TrainedAttn.RandHyps A r p V H D T net E β KS KZ KU → ∀ M0 M1 : ℝ,
  (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0) →
  (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) →
    Rules.TrainedAttn.Realised A r p V H D T net E β KS M0 M1 ∧
      Rules.TrainedAttn.BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Rules.Attn.vals.length),
        Rules.ChangeR A r (Rules.TrainedAttn.qAll A r p V H D T net E β KS KU M0 M1 i) Rules.Attn.vals[i]""",
)

RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL = Claim(
    name="rule_model_attn_plain_adam_trained_natural",
    used_by=("the natural form of `rule_model_attn_plain_adam_trained` (heads growing, Adam and Gaussian init): `Cond` "
             "derived, the per-head conditions still hypotheses"),
    statement=(_SEMANTICS + " " + _QUANTITIES + " As `rule_model_attn_plain_adam_trained` with `Cond` DERIVED as in "
               "`rule_model_attn_hd_adam_trained_natural` (`AdamNet`, `GaussInit`, `Struct`, E a measurable event inside "
               "the operator-norm event of the six init matrices and the lower-bound event): the operator-norm, "
               "entry-bound and gain hypotheses follow; what remains for the heads-growing block beyond the "
               "base-point claims is the per-head conditions `HeadSup` on E and the uniform bounds M0, M1 on |S|, "
               "|dS| (`trained_attention_heads_finding`: not implied by the operator-norm event; at Gaussian init "
               "they hold with probability -> 0 for N-independent constants as H -> infinity). " + _NOT_COVERED),
    terms=(),
    lean_identity="""∀ (A : Finset String) (r : String → ℝ), (∀ a, 0 ≤ r a) →
  ∀ (Ω : ℝ → Type) [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (p : Rules.TrainedAttn.Par) (V H D T : ℝ → ℕ)
    (net : ∀ N, Ω N → Rules.TrainedAttn.Inst (V N) (H N) (D N) (T N))
    (Ze : ∀ N, Fin (H N * D N) → Fin (V N) → Ω N → ℝ)
    (Zq Zk Zv Zo : ∀ N, Fin (H N * D N) → Fin (H N * D N) → Ω N → ℝ)
    (Zu : ∀ N, Fin (V N) → Fin (H N * D N) → Ω N → ℝ) (β KS KZ KU : ℝ),
  Rules.TrainedAttn.Scales A r p V H D T Rules.Exp.one Rules.Exp.one →
  Rules.TrainedAttn.Struct net p → Rules.TrainedAttn.AdamNet net p →
  Rules.TrainedAttn.GaussInit net p Ze Zq Zk Zv Zo Zu →
  ∀ (E : ∀ N, Set (Ω N)), (∀ N, MeasurableSet (E N)) →
  (∀ N, E N ⊆ Rules.TrainedAttn.GaussAll Ze Zq Zk Zv Zo Zu N ∩ Rules.TrainedAttn.LowEv net p N) →
  Rules.TrainedAttn.BaseOnly A r p V H D T net E β KS KZ KU →
  (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, Rules.TrainedAttn.HeadSup β (Rules.TrainedAttn.q3 A r p V H D)
    (Rules.TrainedAttn.q4 A r p V H D) (Rules.TrainedAttn.q5 A r p V H D) N (net N ω)) → ∀ M0 M1 : ℝ,
  (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0) →
  (∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) →
    Rules.TrainedAttn.Realised A r p V H D T net E β KS M0 M1 ∧
      Rules.TrainedAttn.BaseFwd A r p V H D T net E β KS KU M0 M1 ∧
      ∀ i (hi : i < Rules.Attn.vals.length),
        Rules.ChangeR A r (Rules.TrainedAttn.qAll A r p V H D T net E β KS KU M0 M1 i) Rules.Attn.vals[i]""",
)

TRAINED_ATTENTION_NONVACUOUS = Claim(
    name="trained_attention_nonvacuous",
    used_by=("the satisfiability of `rule_model_attn_hd_adam_trained`'s hypotheses on a GROWING ray (an integer-valued size "
             "cannot equal c N^v on every real N >= 1, so hypotheses stated that way would be vacuous; sizes here are "
             "Theta bounds)"),
    statement=("A concrete instance of `rule_model_attn_hd_adam_trained`. Ray: one axis `width` with rate 1 (the axis `seq` "
               "has rate 0, see below). Sizes: vocabulary V = 1, H = 1 head, head dimension D = ceil(N) (d_model = "
               "Theta(N), `SizeTheta` with exponent width^1 and positive value 1), T = 2 positions with the query row the "
               "last; probability space: ONE point (`Measure.dirac`), E everything; the realisation: the embedding is "
               "the all-ones column (init scale 1, ms(embed) = 1), RMS norms with gain 1 and eps = 1, the score "
               "multiplier kappa = 1/D (the engine's width^-1), the attention, output and unembedding matrices ZERO. "
               "The training history is NONZERO for the embedding and the two norm gains: two Adam steps (beta1 = 0, "
               "beta2 = 3/4, eps = 1, learning rate 1) of the constant gradient 1 (`AdamNet`: step -1/2 and grown part "
               "-1/2 on every entry, entry bounds eta_max adamBound = 2 and t eta_max adamBound = 4), learning rate 0 "
               "(zero matrices stay zero) for the other matrices. All hypotheses hold: `Scales` (sizes, the engine's "
               "scales as upper bounds, xl = xlf = 1/2 from below), `Cond` on E (the embedding's operator norm^2 "
               "n <= 64 (n + 1), entry bounds, gains, ms(embed) = ms(res) = 1 >= 1/2, the query row), the base point's "
               "forward claims, integrability, `Struct`, `AdamNet`, H <= 1. Hence `rule_model_attn_hd_adam_trained`'s "
               "conclusion holds for it. This is WEAK by design (cf. `atWitness`): it shows the hypotheses are jointly "
               "satisfiable on a growing ray with non-degenerate sizes, embedding, norms and a nonzero embedding / gain "
               "history; it does not show that Gaussian attention weights meet the base-point forward claims (those are "
               "the init claims of rounds 3-4: `contract_init_forward` (stated conditionally on the block's input, so it "
               "covers the self score), `linear_init_forward`, `attend_*`; "
               "numerically checked in tests/test_claims_trained_attention.py), nor that nonzero histories of the "
               "attention matrices meet the hypotheses (the attention part's quantities are 0 here), and the "
               "probability space has no Gaussian law (the Gaussian operator-norm event is "
               "`trained_attention_gaussian_event`). The axis `seq` is not grown because the value-independence claim "
               "needs T distinct tokens while the engine's vocabulary has size Theta(1) (`Scales.sV`): with "
               "T -> infinity the tokens repeat and the attention output's init scale is Theta(ms v), not ms v / T "
               "(tests/test_claims_trained_attention.py::test_repeated_tokens_break_value_independence). Rounds 6 and 7 add "
               "the Gaussian witness `trained_attention_gaussian_witness`, which removes the zero attention weights and "
               "the one-point probability space and has any number T >= 2 of distinct tokens (V = T, fixed along the ray "
               "for the reason above)."),
    terms=(),
    lean_identity="""Rules.TrainedAttn.Scales Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r
    Rules.TrainedAttn.Witness.p Rules.TrainedAttn.Witness.V Rules.TrainedAttn.Witness.H Rules.TrainedAttn.Witness.D
    Rules.TrainedAttn.Witness.T (Rules.Attn.width 1) (Rules.Attn.width (-1)) ∧
  Rules.TrainedAttn.RandBase Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r Rules.TrainedAttn.Witness.p
    Rules.TrainedAttn.Witness.V Rules.TrainedAttn.Witness.H Rules.TrainedAttn.Witness.D Rules.TrainedAttn.Witness.T
    Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.E 1 1 1 1 ∧
  Rules.TrainedAttn.Struct Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.p ∧
  Rules.TrainedAttn.AdamNet Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.p ∧
  (∀ N : ℝ, 1 ≤ N → (Rules.TrainedAttn.Witness.H N : ℝ) ≤ 1) ∧
  Rules.SizeTheta Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r Rules.TrainedAttn.Witness.D
    (Rules.Attn.width 1) ∧
  0 < Rules.Exp.val Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r (Rules.Attn.width 1) ∧
  ∃ M0 M1 : ℝ, Rules.TrainedAttn.Realised Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r
      Rules.TrainedAttn.Witness.p Rules.TrainedAttn.Witness.V Rules.TrainedAttn.Witness.H Rules.TrainedAttn.Witness.D
      Rules.TrainedAttn.Witness.T Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.E 1 1 M0 M1 ∧
    Rules.TrainedAttn.BaseFwd Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r Rules.TrainedAttn.Witness.p
      Rules.TrainedAttn.Witness.V Rules.TrainedAttn.Witness.H Rules.TrainedAttn.Witness.D Rules.TrainedAttn.Witness.T
      Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.E 1 1 1 M0 M1 ∧
    ∀ i (hi : i < Rules.AttnHd.vals.length),
      Rules.ChangeR Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r
        (Rules.TrainedAttn.qAll Rules.TrainedAttn.Witness.A Rules.TrainedAttn.Witness.r Rules.TrainedAttn.Witness.p
          Rules.TrainedAttn.Witness.V Rules.TrainedAttn.Witness.H Rules.TrainedAttn.Witness.D Rules.TrainedAttn.Witness.T
          Rules.TrainedAttn.Witness.net Rules.TrainedAttn.Witness.E 1 1 1 M0 M1 i) Rules.AttnHd.vals[i]""",
)

TRAINED_ATTENTION_CHI_LOWER = Claim(
    name="trained_attention_chi_lower",
    used_by=("the probability of the first norm's lower-bound event (`LowEv`: ms(embed at position s) >= xl) for Gaussian "
             "init: `trained_attention_lower_event`"),
    statement=("Let Z_1, ..., Z_n be independent standard Gaussians (measurable, `iIndepFun`, law `gaussianReal 0 1`) on a "
               "probability space. Then P(sum_i Z_i^2 <= n/2) <= (e^(1/4)/sqrt 2)^n, and e^(1/4)/sqrt 2 < 1 (about "
               "0.908). Proof: the Chernoff bound for the lower tail (`measure_le_le_exp_mul_mgf` at t = -1/2) with the "
               "moment generating function of Z^2 at -1/2, E exp(-Z^2/2) = 1/sqrt 2 (Gaussian integral), multiplied over the "
               "independent coordinates (`iIndepFun.mgf_sum`). For the embedding output at one position (a column of the "
               "Gaussian embedding, entries sE Z_i with sE = ke = 1) this is the event ms(embed) < 1/2. Exact "
               "constants; nothing about the value of the tail beyond this bound."),
    terms=(),
    lean_identity="""∀ {Ω : Type} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ] (n : ℕ) (Z : Fin n → Ω → ℝ),
  iIndepFun Z μ → (∀ i, Measurable (Z i)) → (∀ i, HasLaw (Z i) (gaussianReal 0 1) μ) →
    μ.real {ω | ∑ i, Z i ω ^ 2 ≤ (n : ℝ) / 2} ≤ (Real.exp (1 / 4) / Real.sqrt 2) ^ n""",
)

TRAINED_ATTENTION_GLIN = Claim(
    name="trained_attention_glin",
    used_by=("the base point's forward claims (scores, logits) and the residual sum's non-cancellation for the Gaussian "
             "witness network: `trained_attention_gaussian_witness`, `trained_attention_lower_event`"),
    statement=("A linear form in independent standard Gaussians whose coefficients do not depend on them: for a finite "
               "index type iota carrying `gaussPi iota` (independent N(0, 1) coordinates), an injective map idx from a "
               "finite type alpha into the coordinates, and coefficients c_a (measurable, in L^2) that depend only on "
               "the coordinates OUTSIDE the range of idx, E[(sum_a c_a Z_(idx a))^2] = sum_a E[c_a^2] and the square is "
               "integrable. Proof: expand the square; the cross terms c_a c_b Z_(idx a) Z_(idx b) factor "
               "(`IndepFun.integral_mul_eq_mul_integral`) into E[c_a c_b] E[Z_(idx a) Z_(idx b)] = delta_ab E[c_a^2]. No "
               "independence between different coefficients and no Gaussian fourth moment is needed: this is the "
               "CLT step of E[S^2] = kappa^2 d sa^2 sb^2 for scores whose query and key share the embedding (the claim "
               "`contract_init_forward` is stated conditionally on the block's input, with independent W_q, W_k given x, so "
               "it covers the self score; `contract_init_forward_gaussian` states the same CLT size for Gaussian W_q, W_k "
               "and an arbitrary random input: E[S^2] = factor^2 d kq^2 kk^2 E[|x_i|^2 |x_j|^2], which glin reproduces "
               "without separating the input's law)."),
    terms=(),
    lean_identity="""∀ {ι : Type} [Fintype ι] [DecidableEq ι] {α : Type} [Fintype α] [DecidableEq α] (idx : α → ι),
  Function.Injective idx → ∀ (c : α → (ι → ℝ) → ℝ), (∀ a, Measurable (c a)) →
  (∀ a, MemLp (c a) 2 (Rules.Trained.Witness.gaussPi ι)) →
  (∀ a (x y : ι → ℝ), (∀ s, s ∉ Set.range idx → x s = y s) → c a x = c a y) →
    Integrable (fun x => (∑ a, c a x * x (idx a)) ^ 2) (Rules.Trained.Witness.gaussPi ι) ∧
      ∫ x, (∑ a, c a x * x (idx a)) ^ 2 ∂(Rules.Trained.Witness.gaussPi ι) = ∑ a, ∫ x, c a x ^ 2 ∂(Rules.Trained.Witness.gaussPi ι)""",
)

_GW = "Rules.TrainedAttn.Gw."

TRAINED_ATTENTION_GAUSSIAN_WITNESS = Claim(
    name="trained_attention_gaussian_witness",
    used_by=("the satisfiability of `rule_model_attn_hd_adam_trained_natural` with a real Gaussian init, NONZERO attention "
             "weights, ANY number T >= 2 of distinct tokens and H >= 2 heads, with constants K_S, K_U independent of T and H "
             "and K_Z independent of T and H (round 5's `trained_attention_nonvacuous` has a one-point space and zero attention "
             "weights; round 6's witness had T = V = H = 2, where the 1/T claim is a Jensen bound)"),
    statement=("For EVERY shape `Rules.TrainedAttn.Gw.Cfg` (T = Tn >= 2 positions holding T DISTINCT tokens, H = Hn >= 2 heads, "
               "both fixed along the ray), a concrete instance of `rule_model_attn_hd_adam_trained_natural` "
               "(`Rules.TrainedAttn.Gw`). Ray: one axis `width`, rate 1. Sizes: vocabulary V = T (token s at position s), H "
               "heads, head dimension D = ceil(N) + 1 (d_model = H D = Theta(N)), the query row the last position. "
               "Probability space: the six init arrays (embedding d_model x V, W_q, W_k, W_v, W_o d_model x d_model, "
               "unembedding V x d_model) are INDEPENDENT STANDARD GAUSSIAN arrays (the draw is `gaussPi` of the sum type of "
               "their coordinates: all coordinates independent N(0, 1), stated below), scaled by the engine's init scales: "
               "embedding 1, hidden N^(-1/2), readout N^(-1); the multipliers are 1 except the score multiplier kappa = 1/D "
               "(the engine's width^-1); both RMS norms have gain 1 and eps = 1. History: every matrix and gain is nonzero "
               "after two Adam steps (beta1 = 0, beta2 = 3/4, eps = 1) of the constant gradient 1, learning rate 1 for the "
               "embedding and the gains and 1/N for the six hidden / readout matrices (the engine's Adam lr), so step and "
               "grown part are -lr/2 on every entry. The event E_N is EMPTY for N < T and for N >= T the intersection of the "
               "operator-norm event of the six arrays (`GaussAll`), the norm-input lower-bound event (`LowEv`, xl = 1/2 for "
               "the embedding at every position, xlf = 1/16 for the residual sum) and the score event (`ScEv`: every score "
               "|S_(h,s)| <= 1). All hypotheses of the natural theorem are PROVED, not assumed: `Scales`; `Struct`; "
               "`AdamNet`; `GaussInit`; E measurable; and `BaseOnly` with beta = H, K_S = 1, K_Z = 8, K_U = 1: "
               "(i) the scores' CLT bound E[1_E ms S] <= kappa^2 D q_q q_k (exact second moments by "
               "`trained_attention_glin`, applied to W_k's array then W_q's; the engine's q_q q_k >= (128 d_model / N)^2 "
               "absorbs the constant), (ii) the logits' CLT bound E[1_E ms logits] <= ku^2 sU^2 d_model gamma_f^2, (iii) the "
               "VALUE-INDEPENDENCE bound at its true size: E[1_E ms attn] <= 8 q_v / T. On the score "
               "event every attention weight is at most e^2 / T; the attention output is Z = sV Zv W with W = sum_s P_s xh_s "
               "and xh_s = g_s h_s (g_s <= 1) the normalised embedding column of token s; the T tokens are DISTINCT, so W "
               "is the embedding applied to the vector (P_s g_s)_s and the embedding's operator-norm bound gives |W|^2 <= 64 "
               "(V + d_model) sum_s P_s^2 <= 64 (V + d_model) e^2 / T (near-orthogonal columns: this is the 1/T averaging; "
               "Jensen would only give a factor T, i.e. K_Z of order T^2). Applying the exact Gaussian linear-form identity "
               "row by row to W_v, independently of the embedding/query/key event, gives the H-free bound "
               "E[1_E ms(Z)] <= 8 q_v / T for N >= T. The constants K_S, K_Z, K_U, and the factor 1/T do not "
               "depend on T or H; beta = H is forced by the "
               "hypothesis H <= beta. Also proved: the integrability of the downstream mean squares. Hence the natural "
               "theorem's conclusion holds for this network, for every T, H >= 2. Probability of the event: "
               "`trained_attention_lower_event` (at least 1/2 from N = (5/2) T H (22 + (5/4) H^2): 270 for T = H = 2). What it shows "
               "beyond round 5's witness: Gaussian init with nonzero q, k, v, o and unembedding weights, a genuine "
               "probability space, nonzero history for every parameter, T distinct tokens and H heads with T, H arbitrary "
               "(but fixed along the ray), and a nonnull event of proved mass at widths <= 4096 (H = 2 and T <= 16, or T = H = 4). What it does "
               "not show: T or H growing with N (the vocabulary V = T would then grow, while the engine's vocabulary is "
               "Theta(1): repeated tokens break value independence, "
               "tests/test_claims_trained_attention.py::test_repeated_tokens_break_value_independence), attainment (upper "
               "bounds only), the engine's exponents at steps beyond the Adam history chosen (two steps), that the history "
               "is generic (constant gradients), and that the attention weights are non-uniform (a Monte Carlo fact, not "
               "proved). The hypotheses on the scales are UPPER bounds: the actual init scales equal the engine's."),
    terms=(),
    lean_identity="""
∀ [Rules.TrainedAttn.Gw.Cfg],
Rules.TrainedAttn.Scales Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r Rules.TrainedAttn.Gw.p Rules.TrainedAttn.Gw.V
    Rules.TrainedAttn.Gw.H Rules.TrainedAttn.Gw.D Rules.TrainedAttn.Gw.T (Rules.Attn.width 1) (Rules.Attn.width (-1)) ∧
  Rules.TrainedAttn.Struct Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.p ∧
  Rules.TrainedAttn.AdamNet Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.p ∧
  Rules.TrainedAttn.GaussInit Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.p Rules.TrainedAttn.Gw.Ze
    Rules.TrainedAttn.Gw.Zq Rules.TrainedAttn.Gw.Zk Rules.TrainedAttn.Gw.Zv Rules.TrainedAttn.Gw.Zo
    Rules.TrainedAttn.Gw.Zu ∧
  (∀ N : ℝ, iIndepFun (fun (a : Rules.TrainedAttn.Gw.Idx N) (ω : Rules.TrainedAttn.Gw.Om N) => ω a) volume) ∧
  (∀ (N : ℝ) (a : Rules.TrainedAttn.Gw.Idx N),
    HasLaw (fun ω : Rules.TrainedAttn.Gw.Om N => ω a) (gaussianReal 0 1) volume) ∧
  (∀ N, MeasurableSet (Rules.TrainedAttn.Gw.Ev N)) ∧
  (∀ N : ℝ, (Rules.TrainedAttn.Gw.Ev N).Nonempty → (Rules.TrainedAttn.Gw.Cfg.Tn : ℝ) ≤ N) ∧
  Rules.TrainedAttn.BaseOnly Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r Rules.TrainedAttn.Gw.p
    Rules.TrainedAttn.Gw.V Rules.TrainedAttn.Gw.H Rules.TrainedAttn.Gw.D Rules.TrainedAttn.Gw.T Rules.TrainedAttn.Gw.net
    Rules.TrainedAttn.Gw.Ev (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ) 1 8 1 ∧
  (∀ N : ℝ, 1 ≤ N → (Rules.TrainedAttn.Gw.H N : ℝ) ≤ (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ)) ∧
  ∃ M0 M1 : ℝ, Rules.TrainedAttn.Realised Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r Rules.TrainedAttn.Gw.p
      Rules.TrainedAttn.Gw.V Rules.TrainedAttn.Gw.H Rules.TrainedAttn.Gw.D Rules.TrainedAttn.Gw.T
      Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.Ev (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ) 1 M0 M1 ∧
    Rules.TrainedAttn.BaseFwd Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r Rules.TrainedAttn.Gw.p
      Rules.TrainedAttn.Gw.V Rules.TrainedAttn.Gw.H Rules.TrainedAttn.Gw.D Rules.TrainedAttn.Gw.T
      Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.Ev (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ) 1 1 M0 M1 ∧
    ∀ i (hi : i < Rules.AttnHd.vals.length),
      Rules.ChangeR Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r
        (Rules.TrainedAttn.qAll Rules.TrainedAttn.Gw.A Rules.TrainedAttn.Gw.r Rules.TrainedAttn.Gw.p
          Rules.TrainedAttn.Gw.V Rules.TrainedAttn.Gw.H Rules.TrainedAttn.Gw.D Rules.TrainedAttn.Gw.T
          Rules.TrainedAttn.Gw.net Rules.TrainedAttn.Gw.Ev (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ) 1 1 M0 M1 i)
        Rules.AttnHd.vals[i]
""",
)

TRAINED_ATTENTION_LOWER_EVENT = Claim(
    name="trained_attention_lower_event",
    used_by=("the probability of the event of `trained_attention_gaussian_witness` (round 5 left the norm-input lower bound "
             "as a hypothesis): the witness event is not null, with proved mass at realistic widths"),
    statement=("For the Gaussian witness network (`trained_attention_gaussian_witness`, any T >= 2 distinct tokens and H >= 2 "
               "heads) and every width N >= T (the event is empty below): P(E_N^c) <= 6 (9 e^-8)^d + T (e^(1/4)/sqrt 2)^d + "
               "1024 T d / (49 N^2) + H T kappa^2 D d^2 / N^2, d = d_model = H D, D = ceil N + 1, kappa = 1/D. The four terms: "
               "(1) the six operator-norm events (`trained_attention_gaussian_event`); (2) T chi-square lower tails "
               "(`trained_attention_chi_lower`): ms(embed at a position) < 1/2; (3) the residual sum's NON-CANCELLATION: "
               "res = h + o, |res|^2 >= |h|^2 + 2 <h, o>, so ms(res) < 1/16 although ms(h) >= 1/2 forces <h, o> < -7 d / 32, "
               "and <h, o> is a Gaussian linear form in W_o's array with coefficients N^(-1/2) h_i Z_j that do not depend on "
               "it: E <h, o>^2 = N^-1 E[|h|^2 |Z|^2] <= T d^3 / N^2 EXACTLY (`trained_attention_glin`, used twice: W_o's "
               "array, and W_v's array for E[(h_i v_(s,j))^2] <= d/N, with Z_j^2 <= sum_s v_(s,j)^2 by Jensen); Markov; "
               "(4) the score event's complement: P(|S| > 1) <= E S^2 <= kappa^2 D d^2 / N^2 per head and key (Markov on "
               "the CLT second moment), union over the H T pairs. No operator-norm bound enters (3) or (4), so the constants "
               "are the true ones up to small factors (round 6's bound had 2^20 and crossed 1/2 only at N ~ 2^24). The "
               "bound tends to 0, and it is at most 1/2 for all N >= (5/2) T H (22 + (5/4) H^2) (a Lean theorem): P(E_N) >= 1/2 "
               "from N = 270 for T = H = 2, 540 for T = 4, H = 2, 1080 for T = 8, H = 2, 2160 for T = 16, H = 2, 1680 for "
               "T = H = 4. The formula itself crosses 1/2 earlier, at N = 201, 400, 798, 1595 and 1182 for the same shapes "
               "(evaluated in tests/test_claims_trained_attention.py, not a Lean statement). Rates: (3), (4) are polynomial "
               "(1/N), (1), (2) exponential: the Markov terms dominate, and the true failure probability is far smaller "
               "(tests/test_claims_trained_attention.py compares the bound with Monte Carlo). The statement is about the "
               "probability of the EVENT on which the natural theorem's hypotheses hold, not about the network's outputs."),
    terms=(),
    lean_identity="""
∀ [Rules.TrainedAttn.Gw.Cfg],
(∀ N : ℝ, Rules.TrainedAttn.Gw.probBound N =
    6 * (9 * Real.exp (-8)) ^ (Rules.TrainedAttn.Gw.H N * Rules.TrainedAttn.Gw.D N)
      + (Rules.TrainedAttn.Gw.T N : ℝ) * (Real.exp (1 / 4) / Real.sqrt 2) ^ (Rules.TrainedAttn.Gw.H N * Rules.TrainedAttn.Gw.D N)
      + 1024 * (Rules.TrainedAttn.Gw.T N : ℝ) * ((Rules.TrainedAttn.Gw.H N * Rules.TrainedAttn.Gw.D N : ℕ) : ℝ) / (49 * N ^ 2)
      + (Rules.TrainedAttn.Gw.H N : ℝ) * (Rules.TrainedAttn.Gw.T N : ℝ) *
        ((1 / (Rules.TrainedAttn.Gw.D N : ℝ)) ^ 2 * (Rules.TrainedAttn.Gw.D N : ℝ) *
          (((Rules.TrainedAttn.Gw.H N * Rules.TrainedAttn.Gw.D N : ℕ) : ℝ) ^ 2 / N ^ 2))) ∧
  (∀ N : ℝ, (Rules.TrainedAttn.Gw.Cfg.Tn : ℝ) ≤ N →
    volume (Rules.TrainedAttn.Gw.Ev N)ᶜ ≤ ENNReal.ofReal (Rules.TrainedAttn.Gw.probBound N)) ∧
  Filter.Tendsto Rules.TrainedAttn.Gw.probBound Filter.atTop (nhds 0) ∧
  (∀ N : ℝ, 5 / 2 * (Rules.TrainedAttn.Gw.Cfg.Tn : ℝ) * (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ)
      * (22 + 5 / 4 * (Rules.TrainedAttn.Gw.Cfg.Hn : ℝ) ^ 2) ≤ N →
    Rules.TrainedAttn.Gw.probBound N ≤ 1 / 2 ∧ (Rules.TrainedAttn.Gw.Cfg.Tn : ℝ) ≤ N ∧
      (1 : ENNReal) / 2 ≤ volume (Rules.TrainedAttn.Gw.Ev N))
""",
)


CLAIMS: tuple[Claim, ...] = (
    TRAINED_ATTENTION_ADAM_ENTRIES, TRAINED_ATTENTION_SCORE_CONSTS, TRAINED_ATTENTION_HEAD_CONCENTRATION,
    TRAINED_ATTENTION_HEADS_FINDING,
    RULE_MODEL_ATTN_HD_ADAM_TRAINED, RULE_MODEL_ATTN_HD_ADAM_TRAINED_NATURAL, TRAINED_ATTENTION_GAUSSIAN_EVENT,
    RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED, RULE_MODEL_ATTN_PLAIN_ADAM_TRAINED_NATURAL, TRAINED_ATTENTION_NONVACUOUS,
    TRAINED_ATTENTION_CHI_LOWER, TRAINED_ATTENTION_GLIN, TRAINED_ATTENTION_GAUSSIAN_WITNESS,
    TRAINED_ATTENTION_LOWER_EVENT,
)

__all__ = [name for name, value in list(globals().items()) if isinstance(value, Claim)]
