"""Published parameterization claims, recorded separately from the engine.

Each entry is what a paper *states*. Tests compare the engine's derivation with these.
A mismatch is a finding, not a failing engine: known ones are listed in
`KNOWN_DISAGREEMENTS` with the explanation of which side we believe and why.

Exponents are in width n (as Mono). Keys: (param_role, quantity).
"""
from fractions import Fraction

from tensor_engine import Mono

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

KNOWN_DISAGREEMENTS = {
    ("U_MUP", "input", "unit_adam_lr"): (
        "u-muP scales the embedding LR by 1/sqrt(fan_out) based on sweeps, not theory. The "
        "engine derives a constant (the embedding update feeds straight into the residual "
        "stream, which should move by O(1)); muS also uses a constant. Settle empirically."
    ),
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

ENGINE_ISO_HORIZON_ADAMW = {
    "timescale_tpp": ONE,
    "weight_decay_at_fixed_n_b_eta": Mono.of(tokens=-1),
}

KNOWN_DISAGREEMENTS[("POWER_LINES_ADAMW", "timescale_tpp")] = (
    "Power Lines minimizes final validation loss while TPP changes, so the loss trajectory and endpoint change. "
    "An external, unverified quadratic result says joint eta/lambda optimisation never gives a polynomial decay "
    "horizon, and makes a constant horizon final-loss optimal only at alpha=min(beta0, 2). It therefore does not "
    "settle this conflict, but identifies the engine's constant horizon as a trajectory-matching assumption."
)
KNOWN_DISAGREEMENTS[("POWER_LINES_ADAMW", "weight_decay_at_fixed_n_b_eta")] = (
    "Power Lines' fitted timescale gives lambda ~ D^-0.473 at fixed N, B and eta. The external, unverified result "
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

# MSSP Table 1, weight-multiplier-free μP columns (`docs/papers/moe_mss.md`, §4.1, [main:636-638]):
# Regime I has fixed M and K; Regime III jointly grows M, K, N and N_e. The router
# entries are sourced at `docs/papers/moe_mss.md`, §4, [main:636-638], including epsilon M^-1.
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

# Independent snapshots make provenance checks sensitive to changes in any recorded value.
def _completep_source(alpha):
    L = lambda p: Mono.of(depth=p)  # noqa: E731
    expected = {
        ("embed", "init_std"): ONE, ("embed", "lr"): ONE, ("embed", "eps"): n(-1),
        ("ln_f", "init_std"): ONE, ("ln_f", "lr"): ONE,
        ("b_ln_f", "init_std"): ONE, ("b_ln_f", "lr"): ONE,
        ("unembed", "init_std"): ONE, ("unembed", "multiplier"): n(-1),
        ("unembed", "lr"): ONE, ("unembed", "eps"): n(-1),
    }
    for name in ("ln_attn", "b_ln_attn", "ln_mlp", "b_ln_mlp"):
        expected[(name, "init_std")] = ONE
        expected[(name, "lr")] = L(alpha - 1)
    for name in ("W_q", "W_k", "W_v", "W_o", "W_up", "W_down"):
        expected[(name, "init_std")] = n("-1/2")
        expected[(name, "lr")] = n(-1) + L(alpha - 1)
        expected[(name, "eps")] = n(-1) + L(-alpha)
        expected[(name, "weight_decay")] = n(1)
    for name in ("b_q", "b_k", "b_v", "b_o", "b_up", "b_down"):
        expected[(name, "lr")] = L(alpha - 1)
    return expected


REFERENCE_EXPECTED = {
    "TP5_TABLE3": {
        ("input", "init_std"): ONE, ("hidden", "init_std"): n("-1/2"),
        ("output", "init_std"): n(-1), ("bias", "init_std"): ONE,
        ("input", "sgd_lr"): n(1), ("bias", "sgd_lr"): n(1),
        ("hidden", "sgd_lr"): ONE, ("output", "sgd_lr"): n(-1),
        ("input", "adam_lr"): ONE, ("bias", "adam_lr"): ONE,
        ("hidden", "adam_lr"): n(-1), ("output", "adam_lr"): n(-1),
    },
    "COMPLETE_D_P_EPS": {
        ("input", "adam_eps"): n(-1), ("hidden", "adam_eps"): n(-1),
        ("bias", "adam_eps"): n(-1), ("output", "adam_eps"): ONE,
    },
    "COMPLETEP_ALPHA_HALF": _completep_source(Fraction(1, 2)),
    "COMPLETEP_ALPHA_ONE": _completep_source(Fraction(1)),
    "COMPLETEP_BRANCH_SCALE": {
        Fraction(1, 2): Mono.of(depth="-1/2"), Fraction(1): Mono.of(depth=-1),
    },
    "U_MUP": {
        ("input", "multiplier"): ONE, ("hidden", "multiplier"): n("-1/2"),
        ("output", "multiplier"): n(-1), ("hidden", "unit_adam_lr"): n("-1/2"),
        ("output", "unit_adam_lr"): ONE, ("input", "unit_adam_lr"): n("-1/2"),
    },
    "MUON_SPECTRAL": {
        ("input", "muon_lr"): n("1/2"), ("hidden", "muon_lr"): ONE,
        ("output", "muon_lr"): n("-1/2"),
    },
    "COMPLETE_D_P_TRANSFORMER": {
        ("embed", "adam_lr"): ONE, ("embed", "adam_eps"): n(-1), ("embed", "init_std"): ONE,
        ("W_q0", "adam_lr"): n(-1), ("W_q0", "adam_eps"): n(-1), ("W_q0", "init_std"): n("-1/2"),
        ("W_o0", "adam_lr"): n(-1), ("W_o0", "adam_eps"): n(-1),
        ("W_down0", "adam_lr"): n(-1), ("W_down0", "adam_eps"): n(-1),
        ("ln_attn0", "adam_lr"): ONE, ("ln_attn0", "adam_eps"): n(-1),
        ("q_norm0", "adam_lr"): ONE, ("q_norm0", "adam_eps"): ONE,
        ("ln_f", "adam_lr"): ONE, ("ln_f", "adam_eps"): ONE,
        ("unembed", "adam_lr"): n(-1), ("unembed", "adam_eps"): ONE,
        ("unembed", "init_std"): n(-1),
    },
    "COMPLETE_D_P_SCHEDULE": {
        "lr": Mono.of(batch="1/2", tokens="-1/2"),
        "weight_decay": Mono.of(batch="1/2", tokens="-1/2"),
        "one_minus_beta1": Mono.of(batch=1, tokens=-1),
        "one_minus_beta2": Mono.of(batch=1, tokens=-1),
        "eps": Mono.of(batch="-1/2", tokens="1/2"),
        "steps": Mono.of(batch=-1, tokens=1),
    },
    "POWER_LINES_ADAMW": {
        "timescale_tpp": Mono.of(tokens="-0.527", parameters="0.527"),
        "weight_decay_at_fixed_n_b_eta": Mono.of(tokens="-0.473"),
    },
    "MUP_MOE_ROUTER_FIXED": {"init_std": ONE, "multiplier": n(-1), "adam_lr": ONE},
    "COMPLETE_MUE_ROUTER": {"init_std": n("-1/2"), "multiplier": ONE, "adam_lr": n(-1)},
    "MSSP_ROUTER_REGIME_I": {
        "init_std": n(-1), "multiplier": ONE, "sgd_lr": n(-1),
        "adam_lr": n(-1), "adam_eps": ONE,
    },
    "MSSP_ROUTER_REGIME_III": {
        "init_std": n("-1/2"), "multiplier": ONE, "sgd_lr": ONE,
        "adam_lr": n(-1), "adam_eps": n(-1),
    },
    "DEPTH_COHERENCE_CLAIMS": {
        ("COMPLETEP", "own"): "aligned", ("COMPLETEP", "prop"): None,
        ("COMPLETEP", "multiplier"): Mono.of(depth=-1),
        ("DEPTH_MUP", "own"): "aligned", ("DEPTH_MUP", "prop"): "independent",
        ("DEPTH_MUP", "multiplier"): Mono.of(depth="-1/2"),
        ("BORDELON", "own"): "aligned", ("BORDELON", "prop"): "independent",
        ("BORDELON", "multiplier"): Mono.of(depth="-1/2"),
        ("YAO_NFD", "own"): "aligned", ("YAO_NFD", "prop"): "independent",
        ("YAO_NFD", "multiplier"): Mono.of(depth="-1/2"),
        ("COMPLETE_D_P", "own"): None, ("COMPLETE_D_P", "prop"): None,
        ("COMPLETE_D_P", "multiplier"): None,
    },
    "ATTENTION_LOGIT_SCALE": {"TP5": n(-1), "U_MUP": n(-1), "MULTIHEAD_LIMITS": n(-1)},
    "ATTENTION_LOGIT_SCALE_HEADS": {"TP5": ONE, "DIT_MUP": ONE},
}

# Evidence entries identify the fields supported by content-bearing paper text.
REFERENCE_SOURCES = {
    "TP5_TABLE3": {"TP5": ("docs/papers/tp5.md", "[tex: TP5.tex:427-458]", "Table 3")},
    "COMPLETE_D_P_EPS": {"COMPLETE_D_P": (
        "docs/papers/complete_d_p.md", "[tab:46-50]", "AdamW $\\epsilon$",
    )},
    "COMPLETEP_ALPHA_HALF": {"COMPLETEP": (
        "docs/papers/completep.md", "[main:168-243]", "Table 1",
    )},
    "COMPLETEP_ALPHA_ONE": {"COMPLETEP": (
        "docs/papers/completep.md", "[main:168-243]", "Table 1",
    )},
    "COMPLETEP_BRANCH_SCALE": {"COMPLETEP": (
        "docs/papers/completep.md", "[main:168-243]", "Table 1",
    )},
    "U_MUP": {"U_MUP": ("docs/papers/u_mup.md", "[s4:45-56]", "every cell matches")},
    "MUON_SPECTRAL": {"SCION": (
        "docs/papers/scion.md", "[Method:121-127]", "sqrt{d_{out}/d_{in}}",
    )},
    "COMPLETE_D_P_TRANSFORMER": {"COMPLETE_D_P": (
        "docs/papers/complete_d_p.md", "[tab:32-37]", "Init. variances",
    )},
    "COMPLETE_D_P_SCHEDULE": {"COMPLETE_D_P": (
        "docs/papers/complete_d_p.md", "[tab:39-44]", "sqrt{m_B/m_D}",
    )},
    "POWER_LINES_ADAMW": {"POWER_LINES": (
        "docs/papers/power_lines.md", "[lam:103-117]", "normalize by the total step count",
    )},
    "MUP_MOE_ROUTER_FIXED": {"MUP_MOE": (
        "docs/papers/mup_moe.md", "[L:192-211]", "Table 1",
    )},
    "COMPLETE_MUE_ROUTER": {"COMPLETE_MUE": (
        "docs/papers/complete_mue.md", "[L:1018-1024]", "Router readout",
    )},
    "MSSP_ROUTER_REGIME_I": {"MSSP": (
        "docs/papers/moe_mss.md", "[main:636-638]", "Regime I",
    )},
    "MSSP_ROUTER_REGIME_III": {"MSSP": (
        "docs/papers/moe_mss.md", "[main:636-638]", "Regime III",
    )},
    "DEPTH_COHERENCE_CLAIMS": {
        "COMPLETEP": ("docs/papers/completep.md", "[app:51-59, app:80]", "strongly correlated"),
        "DEPTH_MUP": ("docs/papers/tp6.md", "during training the contribution", "highly correlated"),
        "BORDELON": ("docs/papers/depthwise.md", "[L:1274-1280, L:1923]", "add coherently"),
        "YAO_NFD": ("docs/papers/infinite_depth_dynamics.md", "[tex: train:90, proofs:2952]", "add coherently"),
        "COMPLETE_D_P": ("docs/papers/complete_d_p.md", "[cdp:54-56]", "across depth"),
    },
    "ATTENTION_LOGIT_SCALE": {
        "TP5": ("docs/papers/tp5.md", "attention logit is calculated", "$q^\\top k/d$"),
        "U_MUP": ("docs/papers/u_mup.md", "[sB:84-91]", "uses $1/d_\\mathrm{head}$"),
        "MULTIHEAD_LIMITS": ("docs/papers/multihead_limits.md", "[N:169-173]", "$\\alpha_{\\mathcal A}=1$"),
    },
    "ATTENTION_LOGIT_SCALE_HEADS": {
        "TP5": ("docs/papers/tp5.md", "attention logit is calculated", "$q^\\top k/d$"),
        "DIT_MUP": ("docs/papers/dit_mup.md", "[L:269-271 incl.", "Head dimension fixed"),
    },
}
