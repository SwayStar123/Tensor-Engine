"""Published parameterization claims, recorded separately from the engine.

Each entry is what a paper *states*. Tests compare the engine's derivation with these.
A mismatch is a finding, not a failing engine: known ones are listed in
`KNOWN_DISAGREEMENTS` with the explanation of which side we believe and why.

Exponents are in width n (as Mono). Keys: (param_role, quantity).
"""
from fractions import Fraction
from typing import NamedTuple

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

# Kimi K2, QK-Clip's MLA assignments (`docs/papers/kimi_k2.md:22-32`). Values are shares of
# log(gamma_h); zero means the shared parameter is deliberately unchanged.
KIMI_K2_MLA_QK_CLIP = {
    "q_nope": Fraction(1, 2), "k_nope": Fraction(1, 2), "q_rope": Fraction(1), "k_rope": Fraction(0),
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


PAPER_CLAIM_RECORDS = {
    name: globals()[name] for name in (
        "TP5_TABLE3", "COMPLETE_D_P_EPS", "COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE",
        "COMPLETEP_BRANCH_SCALE", "U_MUP", "MUON_SPECTRAL", "COMPLETE_D_P_TRANSFORMER",
        "COMPLETE_D_P_SCHEDULE", "POWER_LINES_ADAMW", "MUP_MOE_ROUTER_FIXED",
        "COMPLETE_MUE_ROUTER", "MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III",
        "DEPTH_COHERENCE_CLAIMS", "ATTENTION_LOGIT_SCALE", "ATTENTION_LOGIT_SCALE_HEADS",
    )
}


class Source(NamedTuple):
    """A verbatim `quote` in `file` that states a record value.

    `cell` picks one column of a table-row quote and `term` the value-bearing expression inside it.
    `bind` maps the symbols the quote uses beyond the parser's defaults to an axis name, None (a
    scale-free constant) or the number the symbol takes (the alpha of a table column).
    """

    file: str
    quote: str
    cell: int | None = None
    variance: bool = False  # the quote states a variance, the record a standard deviation
    term: str | None = None
    bind: tuple[tuple[str, str | Fraction | None], ...] = ()


_CP = "docs/papers/completep.md"
_CDP = "docs/papers/complete_d_p.md"
_TP5 = "docs/papers/tp5.md"
_UMUP = "docs/papers/u_mup.md"
_MOE = "docs/papers/mup_moe.md"
_MUE = "docs/papers/complete_mue.md"
_MSSP = "docs/papers/moe_mss.md"
_TP6 = "docs/papers/tp6.md"

# CompleteP Table 1 rows; cell 1 is mu-P and cell 3 the alpha column.
_CP_ROWS = {
    "emb_init": r"| Emb. Init. Var. [183] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |",
    "emb_lr": r"| Emb. LR (AdamW) [186] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |",
    "preln_init": r"| Pre-LN Init. Var. [190] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |",
    "preln_lr": r"| Pre-LN LR (AdamW) [193] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}\,m_L^{\alpha-1}$ |",
    "hidden_init": r"| Hidden Init. Var. [197] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2\cdot m_N^{-1}$ | $\sigma_\text{base}^2\cdot m_N^{-1}$ |",
    "hidden_lr": r"| Hidden LR (AdamW) [200] | $\eta_\text{base}$ | $\eta_\text{base}\cdot m_N^{-1}$ | $\eta_\text{base}\cdot m_N^{-1}\cdot m_L^{\alpha-1}$ |",
    "bias_lr": r"| Hidden Bias LR (AdamW) [203] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}\,m_L^{\alpha-1}$ |",
    "hidden_wd": r"| Hidden WD (AdamW) [206] | $\lambda_\text{base}$ | $\lambda_\text{base}\cdot m_N$ | $\lambda_\text{base}\cdot m_N$ |",
    "branch": r"| MHA Residual [210] | $\mathbf X^l+\text{MHA}(\text{LN}(\mathbf X^l))$ | $\mathbf X^l+\text{MHA}(\text{LN}(\mathbf X^l))$ | $\mathbf X^l+m_L^{-\alpha}\cdot\text{MHA}(\text{LN}(\mathbf X^l))$ |",
    "final_init": r"| Final-LN Init. Var. [217] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |",
    "final_lr": r"| Final-LN LR (AdamW) [220] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |",
    "unemb_init": r"| Unemb. Init. Var. [224] | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ | $\sigma_\text{base}^2$ |",
    "unemb_lr": r"| Unemb. LR (AdamW) [227] | $\eta_\text{base}$ | $\eta_\text{base}$ | $\eta_\text{base}$ |",
    "unemb_fwd": r"| Unemb. Fwd. [230] | $\mathbf X^L\mathbf W_\text{unemb}^\top$ | $\mathbf X^L\mathbf W_\text{unemb}^\top\cdot m_N^{-1}$ | $\mathbf X^L\mathbf W_\text{unemb}^\top\cdot m_N^{-1}$ |",
    "block_eps": r"| AdamW $\epsilon$ (Residual blocks) [234] | $\epsilon_\text{base}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ | $\epsilon_\text{base}\cdot m_N^{-1}\cdot m_L^{-\alpha}$ |",
    "emb_unemb_eps": r"| AdamW $\epsilon$ (Emb. & Unemb.) [237] | $\epsilon_\text{base}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ | $\epsilon_\text{base}\cdot m_N^{-1}$ |",
}
# Complete(d)P table lines (`docs/papers/complete_d_p.md` 4.1a); cell 2 is mu-P, 3 Complete(d)P, 4 batch/token factor.
_CDP_ROWS = {
    "emb_init": r"& Input Emb. & \multirow{5}{*}{$\sigma^2_\t{b}$} & & \\ % [tab:33]",
    "hidden_init": r"& Hidden weights & & $ \times \mNmone$ & $ \times \mNmone$ \\ % [tab:34]",
    "unemb_init": r"& Unemb. Weights & & $ \times \mNmtwo$ & $ \times \mNmtwo$ \completepprevious{$\times 1$}\\ % [tab:37]",
    "emb_lr": r"& Input Emb. & \multirow{5}{*}{$\eta_\t{b}$} & & & \multirow{5}{*}{$\times \sqrt{\frac{\mBB}{\mDD}}$} \\ % [tab:40]",
    "hidden_lr": r"& Hidden weights & & $ \times \mNmone$ & $ \times \mNmone \times \mLalphamone$ \\ % [tab:41]",
    "norm_lr": r"& Hidden biases/norm & & & $ \times \mLalphamone$ \\ % [tab:42]",
    "unemb_ln_lr": r"& Unemb. LN & & & \\ % [tab:43]",
    "unemb_lr": r"& Unemb. weights & & $ \times \mNmone$ & $ \times \mNmone$ \completepprevious{$\times 1$}\\ % [tab:44]",
    "hidden_eps": r"& Hidden weights/biases/norms &\multirow{4}{*}{$\epsilon_\t{b}$} & $ \times \mNmone$ & $ \times \mNmone \times \mLmalpha$ & \multirow{4}{*}{$\times \sqrt{\frac{\mDD}{\mBB}}$} \\ % [tab:47]",
    "emb_eps": r"& Input Emb. & & $ \times \mNmone$ & $ \times \mNmone$ \completepprevious{$\times 1$} & \\ % [tab:49]",
    "out_eps": r"& Output weights/biases/norms & & & & \\ % [tab:50]",
    "wd": r"& Hidden weights & \multirow{3}{*}{$\lambda_\t{b}$} & $\times \mNN$ & $\times \mNN$ & \multirow{3}{*}{$\times \sqrt{\frac{\mBB}{\mDD}}$} \\ % [tab:53]",
    "beta1": r"\multicolumn{2}{l}{\textit{AdamW $(1-\beta_1)$}} & \multicolumn{2}{l}{$(1-\beta_{1,\t{b}})$} & & $\times \frac{\mBB}{\mDD}$ \\ % [tab:58]",
    "beta2": r"\multicolumn{2}{l}{\textit{AdamW $(1-\beta_2)$}} & \multicolumn{2}{l}{$(1-\beta_{2,\t{b}})$} & & $\times \frac{\mBB}{\mDD}$ \\ % [tab:59]",
    "steps": r"\multicolumn{6}{c}{\textit{Training iterations} $\propto\frac{\mDD}{\mBB}$} \\ % [tab:61]",
}
_TP5_ROWS = {
    "init": r"| Init. Var. | $\nicefrac1{\fanin}$ (same as SP) | **$\nicefrac1{\fanin^2}$** (SP: $\nicefrac1{\fanin}$) | $\nicefrac1{\fanin}$ (same as SP) |",
    "sgd": r"| SGD LR | **$\fanout$** (SP: $1$) | **$\nicefrac1{\fanin}$** (SP: $1$) | $1$ (same as SP) |",
    "adam": r"| Adam LR | $1$ (same as SP) | **$\nicefrac1{\fanin}$** (SP: $1$) | **$\nicefrac1{\fanin}$** (SP: $1$) |",
}
_UMUP_ROWS = {
    "mult": r"| u-µP [s4:52] | parameter ($A_W$) (footnote †) | $1$ | $\frac1{\sqrt{\fanin}}$ | $\frac1{\fanin}$ (footnote ‡) | $\frac1{\sqrt{\depth}}$ (footnote *) |",
    "lr": r"| u-µP [s4:56] | Adam LR ($C_W$) | $\eta\,\frac1{\sqrt{\fanout}}$ | $\eta\,\frac1{\sqrt{\fanin}}$ | $\eta$ | $\frac1{\sqrt{\depth}}$ |",
}
_MOE_ROUTER_ROW = (
    r"| Router (MoE) [204] | simpleP: $1/d_\text{input}$ (gray) $\mid$ $\mu$P: $1.0$ (green) | "
    r"simpleP: $1.0$ (gray) $\mid$ $\mu$P: $1/d_\text{input}$ (green) | $1.0$ (gray), same for simpleP and $\mu$P |"
)
_MUE_ROW = r"| Backbone width [383] | Router readout $W_\text{gate}$, $\rho_d=d/d_\star$ | -- | -- | $\rho_d^{-1/2}$ | $\rho_d^{-1}$ |"
_MSSP_ROWS = {
    "init": r"| Router (gating) Init. Std. | $N^{-1}$ \| **$0$** | $N^{-1/2}$ | $N^{-1/2}$ | main:692 |",
    "sgd": r"| Router (gating) SGD LR | $N^{-1}$ | $MN^{-1}$ | $1$ | main:695 |",
    "adam": r"| Router (gating) Adam LR | $N^{-1}$ | $N^{-1}$ | $N^{-1}$ | main:698 |",
    "eps": r"| Router Adam $\epsilon$ | $L^{-1}$ | $M^{-1}L^{-1}$ | $M^{-1}L^{-1}$ | main:701 |",
}
_TP6_ROW = r"| Depth-μP (SGD) | $a/\sqrt{\mathrm{depth}}$ | $\eta$ |"
_ETA = ((r"\eta", None),)  # the global learning rate of u-muP's and Depth-muP's tables


def _completep_sources(alpha):
    """CompleteP Table 1's alpha column, read at this alpha."""
    bind = ((r"\alpha", alpha),)

    def cell(row, variance=False, term=None):
        return Source(_CP, _CP_ROWS[row], 3, variance, term, bind)

    sources = {}
    for name in ("ln_f", "b_ln_f"):
        sources[(name, "init_std")] = cell("final_init", True)
        sources[(name, "lr")] = cell("final_lr")
    sources.update({
        ("embed", "init_std"): cell("emb_init", True), ("embed", "lr"): cell("emb_lr"),
        ("embed", "eps"): cell("emb_unemb_eps"),
        ("unembed", "init_std"): cell("unemb_init", True),
        ("unembed", "multiplier"): cell("unemb_fwd", term=r"m_N^{-1}"),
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


def _complete_d_p_transformer_sources():
    """Complete(d)P Table 1's mu-P column: its width factors, which the Complete(d)P column only extends by depth."""
    def cell(row, variance=False):
        return Source(_CDP, _CDP_ROWS[row], 2, variance)

    sources = {
        ("embed", "adam_lr"): cell("emb_lr"), ("embed", "adam_eps"): cell("emb_eps"),
        ("embed", "init_std"): cell("emb_init", True),
        ("W_q0", "init_std"): cell("hidden_init", True),
        ("ln_attn0", "adam_lr"): cell("norm_lr"), ("ln_attn0", "adam_eps"): cell("hidden_eps"),
        ("ln_f", "adam_lr"): cell("unemb_ln_lr"), ("ln_f", "adam_eps"): cell("out_eps"),
        ("unembed", "adam_lr"): cell("unemb_lr"), ("unembed", "adam_eps"): cell("out_eps"),
        ("unembed", "init_std"): cell("unemb_init", True),
    }
    for name in ("W_q0", "W_o0", "W_down0"):
        sources[(name, "adam_lr")] = cell("hidden_lr")
        sources[(name, "adam_eps")] = cell("hidden_eps")
    return sources


def _mssp_sources(column, bind, init_term=None):
    """One regime column of the router rows; `bind` fixes how M and L enter the recorded width exponents."""
    return {
        quantity: Source(_MSSP, _MSSP_ROWS[row], column, term=term, bind=bind)
        for quantity, row, term in (
            ("init_std", "init", init_term), ("sgd_lr", "sgd", None), ("adam_lr", "adam", None), ("adam_eps", "eps", None))
    }


# Every record field is in exactly one of PAPER_CLAIM_EVIDENCE (a Source that states it) and UNSOURCED_PAPER_CLAIMS
# (the reason it has none); tests/test_paper_references.py checks both.
PAPER_CLAIM_EVIDENCE = {
    "TP5_TABLE3": {
        **{(role, "init_std"): Source(_TP5, _TP5_ROWS["init"], column, True) for role, column in (("output", 2), ("hidden", 3))},
        **{(role, quantity): Source(_TP5, _TP5_ROWS[row], column)
           for role, column in (("input", 1), ("bias", 1), ("output", 2), ("hidden", 3))
           for quantity, row in (("sgd_lr", "sgd"), ("adam_lr", "adam"))},
    },
    "COMPLETE_D_P_EPS": {
        ("input", "adam_eps"): Source(_CDP, _CDP_ROWS["emb_eps"], 2),
        ("hidden", "adam_eps"): Source(_CDP, _CDP_ROWS["hidden_eps"], 2),
        ("bias", "adam_eps"): Source(_CDP, _CDP_ROWS["hidden_eps"], 2),
        ("output", "adam_eps"): Source(_CDP, _CDP_ROWS["out_eps"], 2),
    },
    "COMPLETEP_ALPHA_HALF": _completep_sources(Fraction(1, 2)),
    "COMPLETEP_ALPHA_ONE": _completep_sources(Fraction(1)),
    "COMPLETEP_BRANCH_SCALE": {
        alpha: Source(_CP, _CP_ROWS["branch"], 3, term=r"m_L^{-\alpha}", bind=((r"\alpha", alpha),))
        for alpha in (Fraction(1, 2), Fraction(1))
    },
    "U_MUP": {
        (role, quantity): Source(_UMUP, _UMUP_ROWS[row], column, bind=_ETA)
        for role, column in (("input", 2), ("hidden", 3), ("output", 4))
        for quantity, row in (("multiplier", "mult"), ("unit_adam_lr", "lr"))
    },
    "COMPLETE_D_P_TRANSFORMER": _complete_d_p_transformer_sources(),
    "COMPLETE_D_P_SCHEDULE": {
        "lr": Source(_CDP, _CDP_ROWS["emb_lr"], 4),
        "weight_decay": Source(_CDP, _CDP_ROWS["wd"], 4),
        "one_minus_beta1": Source(_CDP, _CDP_ROWS["beta1"], 3),
        "one_minus_beta2": Source(_CDP, _CDP_ROWS["beta2"], 3),
        "eps": Source(_CDP, _CDP_ROWS["hidden_eps"], 4),
        "steps": Source(_CDP, _CDP_ROWS["steps"], term=r"\frac{\mDD}{\mBB}"),
    },
    "MUP_MOE_ROUTER_FIXED": {
        "init_std": Source(_MOE, _MOE_ROUTER_ROW, 1, True, r"$1.0$ (green)"),
        "multiplier": Source(_MOE, _MOE_ROUTER_ROW, 2, term=r"$1/d_\text{input}$ (green)"),
        "adam_lr": Source(_MOE, _MOE_ROUTER_ROW, 3, term=r"$1.0$ (gray)"),
    },
    "COMPLETE_MUE_ROUTER": {
        "init_std": Source(_MUE, _MUE_ROW, 4), "multiplier": Source(_MUE, _MUE_ROW, 2), "adam_lr": Source(_MUE, _MUE_ROW, 5),
    },
    "MSSP_ROUTER_REGIME_I": _mssp_sources(1, (("M", None), ("L", None)), init_term=r"$N^{-1}$"),
    "MSSP_ROUTER_REGIME_III": _mssp_sources(3, (("M", "width"), ("L", None))),
    "DEPTH_COHERENCE_CLAIMS": {
        ("COMPLETEP", "multiplier"): Source(
            _CP, _CP_ROWS["branch"], 3, term=r"m_L^{-\alpha}", bind=((r"\alpha", Fraction(1)),)),
        ("DEPTH_MUP", "multiplier"): Source(_TP6, _TP6_ROW, 1, bind=(("a", None),)),
        ("BORDELON", "multiplier"): Source(
            "docs/papers/depthwise.md", r"our $\mu$P$+ 1/\sqrt{L}$-residual branch scaling", term=r"1/\sqrt{L}"),
        ("YAO_NFD", "multiplier"): Source(
            "docs/papers/infinite_depth_dynamics.md",
            r"$1/\sqrt{L}$ depth scaling on the residual branches", term=r"1/\sqrt{L}"),
    },
    "ATTENTION_LOGIT_SCALE": {
        "TP5": Source(_TP5, r"given by Table 3 and $1/d$ attention", term="1/d"),
        "U_MUP": Source(_UMUP, r"\alpha_\mathrm{attn}\,d_\mathrm{head}^{-1}", bind=((r"\alpha_\mathrm{attn}", None),)),
    },
}

_COHERENCE_PROSE = "per-layer update coherence is argued in prose, not stated as an exponent in a cell"
UNSOURCED_PAPER_CLAIMS = {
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
}
