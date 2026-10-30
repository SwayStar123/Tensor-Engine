"""Published parameterization claims, recorded separately from the engine.

Each entry is what a paper *states*. Tests compare the engine's derivation with these.
A mismatch is a finding, not a failing engine: known ones are listed in
`KNOWN_DISAGREEMENTS` with the explanation of which side we believe and why.

Exponents are in width n (as Mono). Keys: (param_role, quantity).
"""
from fractions import Fraction
from typing import NamedTuple

from tensor_engine import Mono, Undetermined

n = lambda p: Mono.of(width=p)  # noqa: E731
ONE = Mono()

# Tensor Programs V (muTransfer), Table 3: muP with all multipliers 1
# (`docs/papers/tp5.md`, §4.1, [tex: TP5.tex:427-458]).
# Roles: input weights/all biases, hidden weights, output weights.
TP5_TABLE3 = {
    ("input", "init_std"): ONE, ("hidden", "init_std"): n("-1/2"), ("output", "init_std"): n(-1),
    ("bias", "init_std"): ONE,
    ("input", "sgd_lr"): n(1), ("bias", "sgd_lr"): n(1), ("hidden", "sgd_lr"): ONE, ("output", "sgd_lr"): n(-1),
    ("input", "adam_lr"): ONE, ("bias", "adam_lr"): ONE, ("hidden", "adam_lr"): n(-1), ("output", "adam_lr"): n(-1),
}

# Complete(d)P (Mlodozeniec et al. 2025), Table 1, width part of Adam epsilon
# (`docs/papers/complete_d_p.md`, §4.1, [tab:46-50]).
# (It notes CompleteP's table had the input-embedding epsilon constant; it should be 1/n.)
COMPLETE_D_P_EPS = {
    ("input", "adam_eps"): n(-1), ("hidden", "adam_eps"): n(-1), ("bias", "adam_eps"): n(-1),
    ("output", "adam_eps"): ONE,
}

# CompleteP v4, Table 1 alpha column (`docs/papers/completep.md`, §4.1, [main:168-243]). These are the
# paper's native output-multiplier-gauge claims, not an engine derivation. The table has no
# QK-norm rows, no epsilon claim for norms/biases, and no weight-decay claim outside hidden
# linear weights, so those cells are deliberately absent.
_COMPLETEP_HIDDEN = ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down")
_COMPLETEP_HIDDEN_BIASES = ("b_q", "b_k", "b_v", "b_o", "b_up", "b_down")
_COMPLETEP_PRE_LN = ("ln_attn", "b_ln_attn", "ln_mlp", "b_ln_mlp")


def _completep(alpha):
    L = lambda p: Mono.of(depth=p)  # noqa: E731
    claims = {
        ("embed", "init_std"): ONE,
        ("embed", "lr"): ONE,
        ("embed", "eps"): n(-1),
        ("ln_f", "init_std"): ONE,
        ("ln_f", "lr"): ONE,
        ("b_ln_f", "init_std"): ONE,
        ("b_ln_f", "lr"): ONE,
        ("unembed", "init_std"): ONE,
        ("unembed", "multiplier"): n(-1),
        ("unembed", "lr"): ONE,
        ("unembed", "eps"): n(-1),
    }
    for name in _COMPLETEP_PRE_LN:
        claims[(name, "init_std")] = ONE
        claims[(name, "lr")] = L(alpha - 1)
    for name in _COMPLETEP_HIDDEN:
        claims[(name, "init_std")] = n("-1/2")
        claims[(name, "lr")] = n(-1) + L(alpha - 1)
        claims[(name, "eps")] = n(-1) + L(-alpha)
        claims[(name, "weight_decay")] = n(1)
    for name in _COMPLETEP_HIDDEN_BIASES:
        claims[(name, "lr")] = L(alpha - 1)
    return claims


COMPLETEP_ALPHA_HALF = _completep(Fraction(1, 2))
COMPLETEP_ALPHA_ONE = _completep(Fraction(1))
COMPLETEP_BRANCH_SCALE = {
    Fraction(1, 2): Mono.of(depth="-1/2"),
    Fraction(1): Mono.of(depth=-1),
}

# u-muP (Blake et al. 2024): unit-scale init, width in multipliers; Adam LR per role
# (`docs/papers/u_mup.md`, §4, [s4:45-56]).
U_MUP = {
    ("input", "multiplier"): ONE, ("hidden", "multiplier"): n("-1/2"), ("output", "multiplier"): n(-1),
    ("hidden", "unit_adam_lr"): n("-1/2"), ("output", "unit_adam_lr"): ONE,
    ("input", "unit_adam_lr"): n("-1/2"),  # empirical choice: 1/sqrt(fan_out)
}

# All-Spectral Scion LMO scale ~ sqrt(fan_out / fan_in), interpreted here as the
# orthogonal-step coefficient (`docs/papers/scion.md`, §4, [Method:121-127]), not a paper LR table.
MUON_SPECTRAL = {
    ("input", "muon_lr"): n("1/2"), ("hidden", "muon_lr"): ONE, ("output", "muon_lr"): n("-1/2"),
}

# Kimi K3 dimensions and Per-Head Muon rule (`docs/papers/kimi_k3.md:36-43`): the report gives 96 heads and width
# 7,168; the pinned released configuration gives KDA head dimension 128. Neither states which fans the RMS multiplier reads.
KIMI_K3_PER_HEAD_MUON = {"heads": 96, "head_dim": 128, "model_dim": 7168}

# Kimi K2, QK-Clip's MLA assignments (`docs/papers/kimi_k2.md:22-32`). Values are shares of
# log(gamma_h); zero means the shared parameter is deliberately unchanged.
KIMI_K2_MLA_QK_CLIP = {
    "q_nope": Fraction(1, 2), "k_nope": Fraction(1, 2), "q_rope": Fraction(1), "k_rope": Fraction(0),
}

# Modula (references/modula @ 3a0b776; the modular norm, `docs/papers/modular_norm.md` [02-descent:37-46],
# [03-modules:48-80]): `dualize` gives each atom a step of norm target in its own norm (Linear: sqrt(fan_out / fan_in)
# times the polar factor; Embed: unit-RMS token vectors), target = lr * mass_k / M / (the downstream sensitivities). Its
# targets, measured by running that recursion on `compound.GPT` (widths 64, 256; blocks 2, 8: embed and head 1/7, block
# atoms 5/21 and 5/7) and `compound.MLP` (1/L per atom), are the per-atom step sizes the engine's DUAL lr gives (its
# step has unit norm, `dual.Dual`). Exponents in width n and depth: the GPT's block count, the MLP's layer count (its
# input layer is a dense Linear, spectral; the engine's `mlp` reads a one-hot input, so its W_in is columns). At a fixed architecture the masses are O(1) constants, the engine's base constants.
MODULA_GPT = {("embed", "dual_step"): ONE, ("hidden", "dual_step"): ONE, ("output", "dual_step"): ONE,
              ("branch", "multiplier"): Mono.of(depth=-1)}       # (1 - 1/2L) x + (1/2L) block
MODULA_MLP = {(role, "dual_step"): Mono.of(depth=-1) for role in ("input", "hidden", "output")}

KNOWN_DISAGREEMENTS = {
    ("U_MUP", "input", "unit_adam_lr"): (
        "u-muP scales the embedding LR by 1/sqrt(fan_out) based on sweeps, not theory. The "
        "engine derives a constant (the embedding update feeds straight into the residual "
        "stream, which should move by O(1)); muS also uses a constant. Settle empirically."
    ),
    **{("MODULA_MLP", role, "dual_step"): (
        "a differing assumption: Modula keeps the network's total output change O(1) by splitting a fixed mass over the "
        "atoms (each layer of a plain MLP moves the output by 1/L); the engine has no depth axis for a non-residual "
        "stack and asks each layer for its own maximal update. On residual stacks they agree: Modula's 1/(2L) branch "
        "and the engine's L^-1 multiplier (MODULA_GPT).") for role in ("input", "hidden", "output")},
}

_COMPLETEP_OUTPUT_GAUGE = (
    "CompleteP stores a width-independent unembedding and applies an n^-1 forward multiplier. "
    "The engine uses the multiplier-free gauge: init, Adam LR, and epsilon transform with that "
    "parameter coordinate. The represented function and Adam update are equivalent."
)
for _quantity in ("init_std", "multiplier", "lr", "eps"):
    KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_HALF", "unembed", _quantity)] = _COMPLETEP_OUTPUT_GAUGE
    KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_ONE", "unembed", _quantity)] = _COMPLETEP_OUTPUT_GAUGE

for _name in _COMPLETEP_HIDDEN:
    KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_HALF", _name, "weight_decay")] = (
        "CompleteP explicitly gives AdamW lambda no depth correction, so lr*lambda scales as L^-1/2. "
        "The engine's update-radius decay rule keeps lr*weight_decay constant and therefore gives "
        "weight_decay L^1/2*n. This is a differing decay desideratum, not an engine bug."
    )

_COMPLETEP_LITERAL_SCORE = (
    "CompleteP divides fixed-head-dimension attention scores by model width N. With that imposed factor, the engine's "
    "query/key path differs from Table 1. The fixture's ALiBi is an exponent-only fixed-table offset that does not "
    "encode the concrete per-head table, so this classification is conditional on that table."
)
for _name in ("W_q", "W_k"):
    for _quantity in ("lr", "eps", "weight_decay"):
        KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_HALF", _name, _quantity)] = _COMPLETEP_LITERAL_SCORE
    KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_ONE", _name, "eps")] = _COMPLETEP_LITERAL_SCORE
for _name in ("b_q", "b_k"):
    KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_HALF", _name, "lr")] = _COMPLETEP_LITERAL_SCORE

# Complete(d)P Table 1 (width part) for a pre-norm transformer with QK-norm, width grown by
# adding heads at fixed head_dim. Keys: (param, quantity) using tensor_engine.model_zoo.models.transformer names.
COMPLETE_D_P_TRANSFORMER = {
    ("embed", "adam_lr"): ONE, ("embed", "adam_eps"): n(-1), ("embed", "init_std"): ONE,
    ("W_q0", "adam_lr"): n(-1), ("W_q0", "adam_eps"): n(-1), ("W_q0", "init_std"): n("-1/2"),
    ("W_o0", "adam_lr"): n(-1), ("W_o0", "adam_eps"): n(-1),
    ("W_down0", "adam_lr"): n(-1), ("W_down0", "adam_eps"): n(-1),
    ("ln_attn0", "adam_lr"): ONE, ("ln_attn0", "adam_eps"): n(-1),
    ("q_norm0", "adam_lr"): ONE, ("q_norm0", "adam_eps"): ONE,
    ("ln_f", "adam_lr"): ONE, ("ln_f", "adam_eps"): ONE,
    ("unembed", "adam_lr"): n(-1), ("unembed", "adam_eps"): ONE, ("unembed", "init_std"): n(-1),
}

KNOWN_DISAGREEMENTS[("COMPLETE_D_P_TRANSFORMER", "ln_f", "adam_eps")] = (
    "Complete(d)P lists 'output weights/biases/norms' with width-independent epsilon. The final "
    "norm gain's gradient is the hidden-state gradient (W_out^T dlogits ~ 1/n) times the "
    "normalised input, so its entries are Theta(1/n); measured at init: grad*width = 0.044 "
    "constant for widths 128-8192. A constant epsilon then dominates the gradient by a factor "
    "~n and freezes the gain at large width. CompleteP's reference code (nanoGPT-mup@completep; "
    "external code, not checked in docs/papers) "
    "after its Jan 2026 epsilon fix) gives ln_f eps/m_N, agreeing with the engine; Complete(d)P's "
    "code is not public. Likely a table error in Complete(d)P."
)

# Complete(d)P Table 1 (`docs/papers/complete_d_p.md`, §4.1, [tab:39-44]), batch-size (m_B) and token (m_D)
# factors applied to every AdamW group. SGD's linear rule is prior work (Krizhevsky 2014;
# Goyal et al. 2017; Jastrzebski et al. 2017; no reference files, not checked). Malladi et al.
# give Adam's square-root rule at fixed data (`docs/papers/adaptive_sde.md`, §4, [sqrt_scaling:9]);
# Complete(d)P gives AdamLH weight decay m_lambda = m_eta^2 (`docs/papers/complete_d_p.md`, §4.3, [cdp:109]).
COMPLETE_D_P_SCHEDULE = {
    "lr": Mono.of(batch="1/2", tokens="-1/2"),
    "weight_decay": Mono.of(batch="1/2", tokens="-1/2"),
    "one_minus_beta1": Mono.of(batch=1, tokens=-1),
    "one_minus_beta2": Mono.of(batch=1, tokens=-1),
    "eps": Mono.of(batch="-1/2", tokens="1/2"),
    "steps": Mono.of(batch=-1, tokens=1),
}

# Power Lines (`docs/papers/power_lines.md:23-25,55-56`; `eq:tepoch`, `eq:tepoch_scaling`) defines
# tau = B / (eta lambda D) and fits tau_opt ~ (D / N)^-0.527. In its protocol eta is transferred
# from a muP proxy; lambda is swept at selected cells, while remaining runs use the fitted law.
POWER_LINES_ADAMW = {
    "timescale_tpp": Mono.of(tokens="-0.527", parameters="0.527"),
    "weight_decay_at_fixed_n_b_eta": Mono.of(tokens="-0.473"),
}


def engine_iso_horizon_adamw(schedule):
    """Comparable quantities of an engine schedule, read under the fixed-eta counterfactual.

    The engine's weight_decay_decoupled is H, the exponent of eta*lambda; it equals lambda's exponent only if eta is
    held fixed, which the engine's own lr exponent does not do.
    """
    per_step_decay = schedule.weight_decay_decoupled
    if isinstance(per_step_decay, Undetermined):
        raise ValueError(f"engine schedule has no decoupled decay to compare: {per_step_decay}")
    return {
        "timescale_tpp": -(per_step_decay + schedule.steps),
        "weight_decay_at_fixed_n_b_eta": per_step_decay,
    }

KNOWN_DISAGREEMENTS[("POWER_LINES_ADAMW", "timescale_tpp")] = (
    "Power Lines minimizes final validation loss while TPP changes, so the loss trajectory and endpoint change. "
    "An external, unverified power-law quadratic argument says joint eta/lambda optimisation never gives a "
    "polynomial decay horizon and that a constant horizon is final-loss optimal only at alpha=beta. The argument "
    "does not establish either its global optimum or the LLM optimum; the engine uses constant horizon for "
    "trajectory matching."
)
KNOWN_DISAGREEMENTS[("POWER_LINES_ADAMW", "weight_decay_at_fixed_n_b_eta")] = (
    "Power Lines' fitted timescale gives lambda ~ D^-0.473 at fixed N, B and eta. The unverified quadratic argument "
    "says fixed-eta fits can have a polynomial exposure, including D^-0.527, whereas joint optimisation cannot. "
    "The engine's iso-horizon assumption instead gives eta lambda ~ B/D and hence lambda ~ D^-1."
)

KNOWN_DISAGREEMENTS[("COMPLETE_D_P_SCHEDULE", "eps")] = (
    "Engine: eps tracks sqrt(v), set by per-step gradient noise ~ B^-1/2, independent of the "
    "token budget, so eps ~ B^-1/2. Complete(d)P's sqrt(D/B) follows from their empirical claim "
    "that no hyperparameter needs to change when B and D grow together at fixed steps; the SDE "
    "model says the noise, hence sqrt(v), still halves when B doubles. Both agree at fixed D."
)

KNOWN_DISAGREEMENTS[("GQA_MUP", "kv_projection", "growing_repetition")] = (
    "GQA-muP (Table 1) gives K/V init 1/sqrt(n) and lr (1+sqrt r)/(2n). With r fixed this matches the "
    "engine's exponents (the (1+sqrt r)/2 factor is a constant). If kv heads stay fixed while query "
    "heads grow (r ~ n), the K/V projections map width to a fixed size; the engine treats them like "
    "readouts (init and lr 1/n), because the residual input's change is aligned with W_K^T through "
    "backprop (summed over r copies), whereas GQA-muP's formula would give n^-1/2 for both. Measured "
    "(experiments/init_gain.py gqa, tests/test_propagation_measured.py): the squared gain of W_k0 / W_v0 on the "
    "change of their input, relative to the CLT gain, is a + b n with b > 0 (b_K = 0.0024, b_V = 0.008, Adam and "
    "SGD, widths 64 .. 2048; W_q, whose fan_out grows, has b ~ 0), so a part of that change IS built through "
    "W^T and W acts on it coherently: the engine's n^-1 is the largest init stable at every width and GQA-muP's "
    "n^-1/2 is not (it looks stable up to widths ~ 1/b = 100 .. 400, and the one-step slopes over 64 .. 512 even "
    "show W_k flat, the constants being small). In GQA-muP's regime of fixed r the contraction is absent. The "
    "gradient of the shared K sums over the r copies: at init the copies add incoherently (measured gradient "
    "slope -0.59 against the engine's training-scale 0, the init-scale -1/2), an exponent that the engine's "
    "TRAINING-scale reading overstates by r^1/2; the derived init does not depend on it (n^-1 under both)."
)

# Router rules are deliberately separate: these papers make different scaling assumptions.
# μP-for-MoE fixes the expert count and uses the output-weight gauge
# (`docs/papers/mup_moe.md`, §4, [L:192-211]): init variance 1, multiplier 1/n, Adam LR 1.
MUP_MOE_ROUTER_FIXED = {
    "init_std": ONE, "multiplier": n(-1), "adam_lr": ONE,
}

# Complete-μE Table 2 calls the router ordinary backbone μP
# (`docs/papers/complete_mue.md`, §4, [L:1018-1024]): hidden-style std and Adam LR.
COMPLETE_MUE_ROUTER = {
    "init_std": n("-1/2"), "multiplier": ONE, "adam_lr": n(-1),
}

# MSSP Table 1, weight-multiplier-free μP columns (`docs/papers/moe_mss.md`, §4.1, [main:692-701]), as width
# exponents: Regime I has fixed M and K; Regime III grows M, K, N and N_e together (M ~ N), so its
# epsilon M^-1 L^-1 is n(-1) and Regime I's L^-1 has no width part (depth is not a recorded axis).
MSSP_ROUTER_REGIME_I = {
    "init_std": n(-1), "multiplier": ONE, "sgd_lr": n(-1), "adam_lr": n(-1), "adam_eps": ONE,
}
MSSP_ROUTER_REGIME_III = {
    "init_std": n("-1/2"), "multiplier": ONE, "sgd_lr": ONE, "adam_lr": n(-1), "adam_eps": n(-1),
}

# Depth: how residual blocks' per-step contributions add over the L blocks ("aligned": L, "independent": sqrt L) and the
# branch multiplier each paper picks (depth exponent of L^-alpha). Keys: (paper, quantity); "own" = a block's own
# update, "prop" = a stream change propagated through a block's init weights. None: the paper does not address it.
DEPTH_COHERENCE_CLAIMS = {
    # backward variables correlated across layers by the chain rule, so the update sum over L layers is Theta(L)
    # (`docs/papers/completep.md:40,135`); alpha = 1 from complete feature learning, D3 (`completep.md:136-140`)
    ("COMPLETEP", "own"): "aligned", ("COMPLETEP", "prop"): None,
    ("COMPLETEP", "multiplier"): Mono.of(depth=-1),
    # update contributions "highly correlated" (`docs/papers/tp6.md:98`), the hat W_0 x terms independent across layers
    # (`tp6.md:160`); alpha = 1/2
    # from maximal feature diversity (Claim 7.5, `tp6.md:150`), with layerwise linearisation for alpha in [1/2, 1)
    # (Claim 7.6, `tp6.md:151`)
    ("DEPTH_MUP", "own"): "aligned", ("DEPTH_MUP", "prop"): "independent",
    ("DEPTH_MUP", "multiplier"): Mono.of(depth="-1/2"),
    # feature-learning drift coherent across layers (g correlated), init term a Brownian motion
    # (`docs/papers/depthwise.md:96,135`); 1/sqrt(L) branches (`depthwise.md:10`)
    ("BORDELON", "own"): "aligned", ("BORDELON", "prop"): "independent",
    ("BORDELON", "multiplier"): Mono.of(depth="-1/2"),
    # own drift coherent, the propagated innovation through W^(0) independent across layers, the W^T coupling O(L^-2)
    # per layer (`docs/papers/infinite_depth_dynamics.md:153`); alpha = 1/2 (`infinite_depth_dynamics.md:10`)
    ("YAO_NFD", "own"): "aligned", ("YAO_NFD", "prop"): "independent",
    ("YAO_NFD", "multiplier"): Mono.of(depth="-1/2"),
    # no depth derivation: CompleteP's general-alpha table (LR m_L^(alpha - 1), which presupposes the coherent own sum),
    # alpha in {1/2, 1} both transfer empirically (`docs/papers/complete_d_p.md:67,112`)
    ("COMPLETE_D_P", "own"): None, ("COMPLETE_D_P", "prop"): None,
    ("COMPLETE_D_P", "multiplier"): None,
}

_DEPTH_DESIDERATUM = (
    "Not a coherence disagreement: every paper that analyses it has own updates coherent and propagated changes "
    "independent, matching the engine's current whole-channel reading (`rules.depth_coherence`). The multiplier follows "
    "from the desideratum under the engine's stated coherence assumptions: the "
    "engine's non-laziness (CompleteP's D3) forces L^-1 given coherent own updates; Depth-muP / Bordelon / Yao et al. "
    "do not ask the blocks to be non-lazy (Depth-muP's alpha = 1/2 is layerwise linearised, Claim 7.6) and pick "
    "L^-1/2 for feature diversity. Without the desideratum the engine's multiplier is undetermined in [L^-1, L^-1/2]."
)
for _paper in ("DEPTH_MUP", "BORDELON", "YAO_NFD"):
    KNOWN_DISAGREEMENTS[("DEPTH_COHERENCE_CLAIMS", _paper, "multiplier")] = _DEPTH_DESIDERATUM
# Attention-logit multiplier on q.k when head_dim grows with width (heads fixed). TP5 Def 4.1 (`docs/papers/tp5.md:46`);
# u-muP's attention op (`docs/papers/u_mup.md:94,101`); Bordelon et al., Result 1: a stable feature-learning N -> infinity
# limit requires alpha_A = 1 (`docs/papers/multihead_limits.md:13,96-107`). Unit Scaling (`docs/papers/unit_scaling.md:82`)
# and muS (`docs/papers/munit.md:24`) use 1/sqrt(d) but state no growing head_dim, so they claim nothing here; with head_dim
# growing, 1/sqrt(d) at muP rates blows the logits up (findings 2026-10-12).
ATTENTION_LOGIT_SCALE = {"TP5": n(-1), "U_MUP": n(-1), "MULTIHEAD_LIMITS": n(-1)}
# With head_dim fixed and heads growing the multiplier is constant: TP5 (`docs/papers/tp5.md:129`), DiT-muP
# (`docs/papers/dit_mup.md:32`).
ATTENTION_LOGIT_SCALE_HEADS = {"TP5": ONE, "DIT_MUP": ONE}

# Optimizers of the calculus (`tests/test_optimizer_references.py`). Width records are exponents over the zoo's roles;
# "over AdamW" records are differences of exponents (the optimizer's rule minus AdamW's).
# Adam-mini (`docs/papers/adam_mini.md`, §4.3, [M:1013], [E:13]): the same lr, betas and eps as AdamW.
ADAM_MINI_OVER_ADAMW = {quantity: ONE for quantity in ("lr", "eps", "one_minus_beta1", "one_minus_beta2")}
# AdaMuon (`docs/papers/adamuon.md`, §4): its step is RMS-aligned to Adam's so that Adam's lr is reused [0:5, 3:78],
# and one lr is shared with the Adam that steps the remaining parameters [4:10]: the hidden lr over AdamW's hidden lr
# and over the vectors' Adam lr.
ADAMUON_LR = {"hidden_over_adamw_hidden": ONE, "hidden_over_adam_vectors": ONE}
# NorMuon (`docs/papers/normuon.md`, §4, [L:379, L:383]): Depth-muP's lr ~ 1/sqrt(depth) on models of width 128 depth,
# with no width factor: the depth and width parts of the hidden lr.
NORMUON_LR = {"hidden_depth": Mono.of(depth="-1/2"), "hidden_width": ONE}
# LAMB (`docs/papers/lamb.md`, §4.4-4.5): untuned across batch at fixed epochs: square-root lr scaling [exp:7,
# exp:195], betas (0.9, 0.999) in all experiments [exp:6]. Batch exponents at fixed tokens.
LAMB_BATCH = {"lr": Mono.of(batch="1/2"), "one_minus_beta1": ONE, "one_minus_beta2": ONE}
# LARS (`docs/papers/lars.md`, §4.3): momentum 0.9 at every batch, 512 to 32K, fixed epochs [L:296, L:378].
LARS_BATCH = {"one_minus_beta1": ONE}
# AdEMAMix (`docs/papers/ademamix.md`, §4.2-4.4): beta3 = 0.9999 in all language-model runs [L:365], whatever their
# batch and duration, and the alpha / beta3 warmup T_{alpha,beta3} = T, the run's steps [L:312].
ADEMAMIX_CLOCKS = {"one_minus_beta3": ONE, "warmup_over_steps": ONE}
# MARS (`docs/papers/mars.md`, §4.6; main.tex:2105-2106): batch 240 / 480 / 960 at 80,000 steps with the main runs'
# other hyperparameters, gamma = 0.025 and (beta1, beta2) = (0.95, 0.99) [L:2175, L:2190]. Batch exponents at fixed
# steps.
MARS_FIXED_STEPS = {quantity: ONE for quantity in ("lr", "weight_decay", "one_minus_beta1", "one_minus_beta2", "gamma")}
# Adafactor's proposed hyperparameters (`docs/papers/adafactor.md`, §4.5, [main:484-487]): eps1 = 1e-30, eps2 = 1e-3
# and the relative step's cap 1e-2, one value for every parameter.
ADAFACTOR_HP = {(role, quantity): ONE for role in ("input", "hidden", "output")
                for quantity in ("eps1", "eps2", "relative_step")}
# Adafactor's box against the shipped one (`update_norms.ADAFACTOR`): no momentum, 1 - beta1 = 1 [main:223]; the decay
# 1 - beta2_t = t^-0.8 [main:488], at a run's last step (D / B)^-4/5; the clip threshold d = 1 [main:486] on U_t.
ADAFACTOR_BOX = {"one_minus_beta1": ONE, "one_minus_beta2_last_step": Mono.of(batch="4/5", tokens="-4/5"),
                 "clip_threshold": ONE}

KNOWN_DISAGREEMENTS.update({
    ("ADAMUON_LR", "hidden_over_adamw_hidden"): (
        "The engine's AdaMuon direction, Newton-Schulz of Sign(M) divided by its entrywise second moment, is flat and "
        "full rank with O(1) entries once M holds several terms (`SIGN_FULL_RANK`, `ENTRY_MOMENTS_SPREAD`): it acts on "
        "a fan_in input as sqrt(fan_in), so its hidden lr is n^-1/2, where AdamW's aligned step acts as fan_in (n^-1). "
        "The 0.2 RMS alignment matches the entries' size, not their action. Not settled: for one rank-one term per step "
        "the lifted modes saturate at ~424 near n ~ 1e3 (`SIGN_FULL_RANK`), so asymptotically the step is rank-capped "
        "and the flat rule holds only below that width; relu inputs deviate from it too (`SIGN_SHARED_INPUT`)."),
    ("ADAMUON_LR", "hidden_over_adam_vectors"): (
        "Same cause: the engine's vector (Adam) lr is width-free and its hidden AdaMuon lr is n^-1/2; one shared lr "
        "fixes their ratio, which holds at one width only."),
    ("NORMUON_LR", "hidden_width"): (
        "The depth part agrees under Depth-muP's imposed L^-1/2 branches (the engine's own desideratum picks L^-1, "
        "`_DEPTH_DESIDERATUM`). The paper grows width as 128 depth [L:379] and gives the lr no width factor; NorMuon's "
        "step is pinned to Adam's RMS (0.2), and on the zoo's rank-one update it acts on its input like Adam's, so the "
        "engine's hidden lr is n^-1 (L^-3/2 along the paper's ladder, not L^-1/2). Checked by the paper at two sizes "
        "(depth 16, 28), not derived; we believe the engine."),
    ("LAMB_BATCH", "lr"): (
        "Engine undetermined, not a contradiction: LAMB normalises after its fixed-beta filter, whose stationary "
        "response and integrated covariance are underived, so the engine reports no batch rule rather than borrowing "
        "Adam's (whose B^1/2 at fixed D is this paper's square-root rule). The paper's rule is a heuristic used "
        "untuned [exp:7]; open until the post-filter response is derived."),
    ("ADEMAMIX_CLOCKS", "one_minus_beta3"): (
        "A differing assumption: the engine runs beta3 on the slow first-moment clock, 1 - beta3 = (1 - beta1) / "
        "memory ~ B/D (`ADEMAMIX_CLOCK`); the paper holds beta3 = 0.9999 while B/D varies. Its own fewer-iterations "
        "study (main.tex:1077-1118: 17B tokens, batch 64 to 512, 256k to 32k steps) finds beta3 = 0.999 better at 32k "
        "and 64k steps and 0.9999 at 128k and 256k: B/D 8x larger moves 1 - beta3 from 1e-4 toward 8e-4, the engine's "
        "direction and size. We believe the engine; the constant holds at fixed B/D."),
    **{("ADAFACTOR_HP", role, "eps1"): (
        "eps1 is added to g^2, so the engine scales it as g^2 (`claims` adam_damping, degree 2); the paper's 1e-30 is "
        "a division-by-zero guard (its TeX comment, [main:484]) far below any g^2, so both give the same step until "
        "g^2 entries near 1e-30, past any practical scale. We believe the engine: it keeps eps1's relative role fixed.")
       for role in ("input", "hidden")},
    ("ADAFACTOR_BOX", "one_minus_beta1"): (
        "A differing choice: the box turns momentum off to save its accumulator [main:223]; the shipped Adafactor runs "
        "the group's beta1 momentum before the normalisation, on the slow first-moment clock (1 - beta1 ~ B / D). The "
        "paper's own momentum row (P) [main:425] is on par with (O) at one scale; neither changes a width exponent."),
    ("ADAFACTOR_BOX", "one_minus_beta2_last_step"): (
        "A differing assumption: the box lengthens V's memory as t^0.8 within the run [main:488], so a run's last step "
        "averages ~(D / B)^0.8 steps, a shrinking fraction of the run; the engine holds 1 - beta2 per run on the slow "
        "clock (memory ~ D / B) with Adam's bias correction, which is the box's form with a fixed beta2 [main:329-333]. "
        "The paper compares t^-0.5, t^-0.8, t^-1 at one scale [main:419-421]; neither duration rule is derived there."),
    ("ADAFACTOR_HP", "hidden", "relative_step"): (
        "The engine's relative lr is the step's size over the weight's (`RELATIVE_WEIGHT_SCALE`): an aligned hidden "
        "update n^-1 over a weight n^-1/2 is n^-1/2, while embedding and head steps are width-free. The box's one rho "
        "for every parameter is a constant choice at the paper's one width, which states no width rule."),
})

# Record fields the engine computes no coefficient for, each with why: compared with nothing, never with a stand-in.
NOT_ENGINE_COEFFICIENTS = {
    ("ADEMAMIX_CLOCKS", "warmup_over_steps"): (
        "the engine's warmup is an absolute step count (`AdEMAMix.warmup`); that it spans a fixed fraction of the steps "
        "is stated (`ADEMAMIX_CLOCK`), not derived"),
    ("MARS_FIXED_STEPS", "gamma"): (
        "the engine executes the gain gamma beta1 / (1 - beta1) as an O(1) constant (`Corrected.gain`), so gamma ~ "
        "1 - beta1 is stated (`MARS_APPROXIMATE`), not an emitted coefficient"),
    ("ADAFACTOR_BOX", "clip_threshold"): (
        "the engine executes d as the constant `Clipped.d` (1.0) and emits no coefficient for it; it clips "
        "m_hat / sqrt(V) after the group's momentum, where the box clips the unfiltered U_t = G_t / sqrt(V_t) [main:457]"),
    **{("ADAFACTOR_HP", role, "eps2"): (
        "the engine's clamp on RMS(W) is executed in units of RMS(W_1) (`Relative.floor`) and emits no absolute floor; "
        "an absolute 1e-3 binds once RMS(W) falls below it as the model grows (hidden n^-1/2, head n^-1)")
       for role in ("input", "hidden", "output")},
}


PAPER_CLAIM_RECORDS = {
    name: globals()[name] for name in (
        "TP5_TABLE3", "COMPLETE_D_P_EPS", "COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE",
        "COMPLETEP_BRANCH_SCALE", "U_MUP", "MUON_SPECTRAL", "COMPLETE_D_P_TRANSFORMER",
        "COMPLETE_D_P_SCHEDULE", "POWER_LINES_ADAMW", "MUP_MOE_ROUTER_FIXED",
        "COMPLETE_MUE_ROUTER", "MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III",
        "DEPTH_COHERENCE_CLAIMS", "ATTENTION_LOGIT_SCALE", "ATTENTION_LOGIT_SCALE_HEADS", "MODULA_GPT", "MODULA_MLP",
        "ADAM_MINI_OVER_ADAMW", "ADAMUON_LR", "NORMUON_LR", "LAMB_BATCH", "LARS_BATCH", "ADEMAMIX_CLOCKS",
        "MARS_FIXED_STEPS", "ADAFACTOR_HP", "ADAFACTOR_BOX",
    )
}


class Source(NamedTuple):
    file: str  # the docs/papers file holding the excerpt
    lines: str  # `prefix:N` or `prefix:first-last`, the `% [prefix:N]` anchors of its TeX lines
    cell: int | None = None  # the `&`-separated column of the joined lines
    variance: bool = False  # the excerpt states a variance, the record a standard deviation
    term: str | None = None  # the value-bearing expression inside the cell
    bind: tuple[tuple[str, str | Fraction | None], ...] = ()  # symbol -> axis, None (constant) or number


_CP = "docs/papers/completep.md"
_CDP = "docs/papers/complete_d_p.md"
_TP5 = "docs/papers/tp5.md"
_UMUP = "docs/papers/u_mup.md"
_MOE = "docs/papers/mup_moe.md"
_MUE = "docs/papers/complete_mue.md"
_MSSP = "docs/papers/moe_mss.md"
_TP6 = "docs/papers/tp6.md"

# CompleteP Table 1 rows (three TeX lines each, first line given); cell 3 is the alpha column.
_CP_ROWS = {
    "emb_init": 183, "emb_lr": 186, "preln_init": 190, "preln_lr": 193, "hidden_init": 197, "hidden_lr": 200,
    "bias_lr": 203, "hidden_wd": 206, "branch": 210, "final_init": 217, "final_lr": 220, "unemb_init": 224,
    "unemb_lr": 227, "unemb_fwd": 230, "block_eps": 234, "emb_unemb_eps": 237,
}
# Complete(d)P table lines; cell 2 is mu-P, 3 Complete(d)P, 4 the batch/token factor.
_CDP_ROWS = {
    "emb_init": 33, "hidden_init": 34, "unemb_init": 37, "emb_lr": 40, "hidden_lr": 41, "norm_lr": 42,
    "unemb_ln_lr": 43, "unemb_lr": 44, "hidden_eps": 47, "emb_eps": 49, "out_eps": 50, "wd": 53, "beta1": 58,
    "beta2": 59, "steps": 61,
}
# TP5 Table 3 rows and the column of each role in them.
_TP5_ROWS = {"init": "tex:449-450", "sgd": "tex:451-452", "adam": "tex:453-454"}
_TP5_COLUMNS = {
    "init": {"output": 3, "hidden": 6},
    "sgd": {"input": 1, "bias": 1, "output": 4, "hidden": 7},
    "adam": {"input": 1, "bias": 1, "output": 3, "hidden": 6},
}
_UMUP_ROWS = {"mult": "s4:52-53", "lr": "s4:56-57"}
_MSSP_ROWS = {"init": "main:692-693", "sgd": "main:695-696", "adam": "main:698-699", "eps": "main:701-702"}
_ETA = ((r"\eta", None),)  # the global learning rate of u-muP's and Depth-muP's tables


def _completep_sources(alpha):
    bind = ((r"\alpha", alpha),)

    def cell(row, variance=False, term=None):
        return Source(_CP, f"main:{_CP_ROWS[row]}-{_CP_ROWS[row] + 2}", 3, variance, term, bind)

    sources = {}
    for name in ("ln_f", "b_ln_f"):
        sources[(name, "init_std")] = cell("final_init", True)
        sources[(name, "lr")] = cell("final_lr")
    sources.update({
        ("embed", "init_std"): cell("emb_init", True), ("embed", "lr"): cell("emb_lr"),
        ("embed", "eps"): cell("emb_unemb_eps"),
        ("unembed", "init_std"): cell("unemb_init", True),
        ("unembed", "multiplier"): cell("unemb_fwd", term="m_N^{-1}"),
        ("unembed", "lr"): cell("unemb_lr"), ("unembed", "eps"): cell("emb_unemb_eps"),
    })
    for name in _COMPLETEP_PRE_LN:
        sources[(name, "init_std")] = cell("preln_init", True)
        sources[(name, "lr")] = cell("preln_lr")
    for name in _COMPLETEP_HIDDEN:
        sources[(name, "init_std")] = cell("hidden_init", True)
        sources[(name, "lr")] = cell("hidden_lr")
        sources[(name, "eps")] = cell("block_eps")
        sources[(name, "weight_decay")] = cell("hidden_wd")
    for name in _COMPLETEP_HIDDEN_BIASES:
        sources[(name, "lr")] = cell("bias_lr")
    return sources


def _cdp(row, cell, variance=False, term=None):
    return Source(_CDP, f"tab:{_CDP_ROWS[row]}", cell, variance, term)


def _complete_d_p_transformer_sources():
    # Parse width factors from the mu-P column; Complete(d)P adds only depth factors.
    sources = {
        ("embed", "adam_lr"): _cdp("emb_lr", 2), ("embed", "adam_eps"): _cdp("emb_eps", 2),
        ("embed", "init_std"): _cdp("emb_init", 2, True),
        ("W_q0", "init_std"): _cdp("hidden_init", 2, True),
        ("ln_attn0", "adam_lr"): _cdp("norm_lr", 2), ("ln_attn0", "adam_eps"): _cdp("hidden_eps", 2),
        ("ln_f", "adam_lr"): _cdp("unemb_ln_lr", 2), ("ln_f", "adam_eps"): _cdp("out_eps", 2),
        ("unembed", "adam_lr"): _cdp("unemb_lr", 2), ("unembed", "adam_eps"): _cdp("out_eps", 2),
        ("unembed", "init_std"): _cdp("unemb_init", 2, True),
    }
    for name in ("W_q0", "W_o0", "W_down0"):
        sources[(name, "adam_lr")] = _cdp("hidden_lr", 2)
        sources[(name, "adam_eps")] = _cdp("hidden_eps", 2)
    return sources


def _mssp_sources(column, bind, init_term=None):
    # bind maps M and L onto recorded axes.
    return {
        quantity: Source(_MSSP, _MSSP_ROWS[row], column, term=term, bind=bind)
        for quantity, row, term in (
            ("init_std", "init", init_term), ("sgd_lr", "sgd", None), ("adam_lr", "adam", None), ("adam_eps", "eps", None))
    }


# Every record field is in exactly one of PAPER_CLAIM_EVIDENCE (a Source that states it) and UNSOURCED_PAPER_CLAIMS
# (the reason it has none); tests/test_paper_references.py checks both against its pinned list of unsourced fields.
PAPER_CLAIM_EVIDENCE = {
    "TP5_TABLE3": {
        (role, quantity): Source(_TP5, _TP5_ROWS[row], column, variance=row == "init")
        for row, quantity in (("init", "init_std"), ("sgd", "sgd_lr"), ("adam", "adam_lr"))
        for role, column in _TP5_COLUMNS[row].items()
    },
    "COMPLETE_D_P_EPS": {
        ("input", "adam_eps"): _cdp("emb_eps", 2),
        ("hidden", "adam_eps"): _cdp("hidden_eps", 2),
        ("bias", "adam_eps"): _cdp("hidden_eps", 2),
        ("output", "adam_eps"): _cdp("out_eps", 2),
    },
    "COMPLETEP_ALPHA_HALF": _completep_sources(Fraction(1, 2)),
    "COMPLETEP_ALPHA_ONE": _completep_sources(Fraction(1)),
    "COMPLETEP_BRANCH_SCALE": {
        alpha: Source(_CP, f"main:{_CP_ROWS['branch']}-{_CP_ROWS['branch'] + 2}", 3, term=r"{m_L}^{-\alpha}",
                      bind=((r"\alpha", alpha),))
        for alpha in (Fraction(1, 2), Fraction(1))
    },
    "U_MUP": {
        (role, quantity): Source(_UMUP, _UMUP_ROWS[row], column, bind=_ETA)
        for role, column in (("input", 2), ("hidden", 3), ("output", 4))
        for quantity, row in (("multiplier", "mult"), ("unit_adam_lr", "lr"))
    },
    "COMPLETE_D_P_TRANSFORMER": _complete_d_p_transformer_sources(),
    "COMPLETE_D_P_SCHEDULE": {
        "lr": _cdp("emb_lr", 4),
        "weight_decay": _cdp("wd", 4),
        "one_minus_beta1": _cdp("beta1", 3),
        "one_minus_beta2": _cdp("beta2", 3),
        "eps": _cdp("hidden_eps", 4),
        "steps": _cdp("steps", None, term=r"\frac{\mDD}{\mBB}"),
    },
    "MUP_MOE_ROUTER_FIXED": {
        "init_std": Source(_MOE, "L:204", 1, True, r"\textcolor{darkgreen}{$1.0$}"),
        "multiplier": Source(_MOE, "L:204", 2, term=r"\textcolor{darkgreen}{$1/d_\text{input}$}"),
        "adam_lr": Source(_MOE, "L:204", 3, term=r"\textcolor{gray}{$1.0$}"),
    },
    "COMPLETE_MUE_ROUTER": {
        "init_std": Source(_MUE, "L:383-388", 4), "multiplier": Source(_MUE, "L:383-388", 2),
        "adam_lr": Source(_MUE, "L:383-388", 5),
    },
    "MSSP_ROUTER_REGIME_I": _mssp_sources(1, (("M", None), ("L", None)), init_term="$N^{-1}$"),
    "MSSP_ROUTER_REGIME_III": _mssp_sources(3, (("M", "width"), ("L", None))),
    "DEPTH_COHERENCE_CLAIMS": {
        ("COMPLETEP", "multiplier"): Source(
            _CP, f"main:{_CP_ROWS['branch']}-{_CP_ROWS['branch'] + 2}", 3, term=r"{m_L}^{-\alpha}",
            bind=((r"\alpha", Fraction(1)),)),
        ("DEPTH_MUP", "multiplier"): Source(_TP6, "main:131", 1, bind=(("a", None),)),
        ("BORDELON", "multiplier"): Source("docs/papers/depthwise.md", "L:453", term=r"1/\sqrt{L}"),
        ("YAO_NFD", "multiplier"): Source("docs/papers/infinite_depth_dynamics.md", "prelim:19", term=r"1/\sqrt{L}"),
    },
    "ATTENTION_LOGIT_SCALE": {
        "TP5": Source(_TP5, "tex:520", term="1/d"),
        "U_MUP": Source(
            _UMUP, "sB:25", term=r"\alpha_{\mathrm{attn}} \,d_{\mathrm{head}}^{-1}",
            bind=((r"\alpha_{\mathrm{attn}}", None),)),
    },
}

PAPER_CLAIM_EVIDENCE["ADAFACTOR_HP"] = {
    (role, quantity): Source("docs/papers/adafactor.md", line, term=term)
    for role in ("input", "hidden", "output")
    for quantity, line, term in (("eps1", "main:484", "10^{-30}"), ("eps2", "main:485", "10^{-3}"),
                                 ("relative_step", "main:487", "10^{-2}"))
}
PAPER_CLAIM_EVIDENCE["ADAFACTOR_BOX"] = {"clip_threshold": Source("docs/papers/adafactor.md", "main:486", term="1"),
                                         "one_minus_beta1": Source("docs/papers/adafactor.md", "main:223", term="0$")}
# A beta held at one value: the sentence or caption fixing it, its value read as a constant (1 - beta likewise).
PAPER_CLAIM_EVIDENCE.update({
    "LAMB_BATCH": {"one_minus_beta1": Source("docs/papers/lamb.md", "exp:6", term="$0.9$"),
                   "one_minus_beta2": Source("docs/papers/lamb.md", "exp:6", term="$0.999$")},
    "LARS_BATCH": {"one_minus_beta1": Source("docs/papers/lars.md", "L:296", term="0.9")},
    "ADEMAMIX_CLOCKS": {"one_minus_beta3": Source("docs/papers/ademamix.md", "L:365", term="0.9999$")},
    # the main runs' values, which the batch study keeps (main.tex:2106)
    "MARS_FIXED_STEPS": {"gamma": Source("docs/papers/mars.md", "L:2175", term="0.025"),
                         "one_minus_beta1": Source("docs/papers/mars.md", "L:2190", 4, term="0.95"),
                         "one_minus_beta2": Source("docs/papers/mars.md", "L:2190", 4, term="0.99")},
})

_COHERENCE_PROSE = "per-layer update coherence is argued in prose, not stated as an exponent in a cell"
_MODULA_CODE = "measured from Modula's code (the dualize recursion over masses and sensitivities), not a paper table cell"
UNSOURCED_PAPER_CLAIMS = {
    "MODULA_GPT": {field: _MODULA_CODE for field in MODULA_GPT},
    "MODULA_MLP": {field: _MODULA_CODE for field in MODULA_MLP},
    "TP5_TABLE3": {
        (role, "init_std"): "Table 3 prints 1/fan_in; that an input weight's or bias's fan_in does not grow with width is "
        "the caption's fan definition, not a cell value"
        for role in ("input", "bias")
    },
    "MUON_SPECTRAL": {
        (role, "muon_lr"): "an engine reading of Scion's LMO scale sqrt(fan_out / fan_in), not a paper learning-rate table"
        for role in ("input", "hidden", "output")
    },
    "COMPLETE_D_P_TRANSFORMER": {
        ("q_norm0", quantity): "the table has no QK-norm learning-rate row, and its QK-norm epsilon row has no mu-P cell (NA) "
        "and a depth-only Complete(d)P cell"
        for quantity in ("adam_lr", "adam_eps")
    },
    "POWER_LINES_ADAMW": {
        "timescale_tpp": "the fitted exponent -0.527 is stated in tokens per parameter, which needs the tokens and "
        "parameters axes",
        "weight_decay_at_fixed_n_b_eta": "derived from the timescale law lambda = B / (eta D tau), not stated",
    },
    **{
        regime: {"multiplier": "the table is multiplier-free; no router multiplier is stated and ONE is the gauge"}
        for regime in ("MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III")
    },
    "DEPTH_COHERENCE_CLAIMS": {
        **{(paper, kind): _COHERENCE_PROSE
           for paper in ("COMPLETEP", "DEPTH_MUP", "BORDELON", "YAO_NFD") for kind in ("own", "prop")},
        ("COMPLETE_D_P", "own"): "records that the paper makes no depth-coherence claim",
        ("COMPLETE_D_P", "prop"): "records that the paper makes no depth-coherence claim",
        ("COMPLETE_D_P", "multiplier"): "records that the paper derives no multiplier, only the CompleteP family m_L^-alpha",
    },
    "ATTENTION_LOGIT_SCALE": {
        "MULTIHEAD_LIMITS": "Result 1 states alpha_A = 1 in the paper's attention-exponent convention, not a width exponent"
    },
    "ATTENTION_LOGIT_SCALE_HEADS": {
        paper: "a constant multiplier stated in prose (the rules 'already work', the 1/sqrt(d) logit kept), not a cell"
        for paper in ("TP5", "DIT_MUP")
    },
    "ADAM_MINI_OVER_ADAMW": {quantity: "'the same hyperparameters as AdamW' is prose"
                             for quantity in ADAM_MINI_OVER_ADAMW},
    "ADAMUON_LR": {field: "lr reuse and the lr shared with Adam are prose" for field in ADAMUON_LR},
    "NORMUON_LR": {field: "'inversely proportional to sqrt(d)' is prose; the width ladder is the architecture paragraph"
                   for field in NORMUON_LR},
    "LAMB_BATCH": {
        "lr": "'square root of LR scaling' is prose; the hyperparameter tables state values, not an exponent",
    },
    "ADEMAMIX_CLOCKS": {
        "warmup_over_steps": "T_{alpha,beta3} = T relates two step counts in prose, not an exponent along an axis",
    },
    "MARS_FIXED_STEPS": {
        "lr": "the batch study keeps the main runs' values in prose (main.tex:2106); the lr cells are per model size, in "
        "e-notation the parser does not read",
        "weight_decay": "the batch study keeps the main runs' values in prose (main.tex:2106); weight decay's value is "
        "a grid search [L:2119], not a stated cell",
    },
    "ADAFACTOR_BOX": {
        "one_minus_beta2_last_step": "1 - t^-0.8 [main:488] is a schedule in the step t; its last-step value along "
        "(batch, tokens) needs steps = D / B, not an axis the parser binds",
    },
}
