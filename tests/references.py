"""Published parameterization claims, recorded separately from the engine.

Each entry is what a paper *states*. Tests compare the engine's derivation with these.
A mismatch is a finding, not a failing engine: known ones are listed in
`KNOWN_DISAGREEMENTS` with the explanation of which side we believe and why.

Exponents are in width n (as Mono). Keys: (param_role, quantity).
"""
from dataclasses import replace
from fractions import Fraction
from typing import NamedTuple

from tensor_engine import Mono, Undetermined
from tensor_engine.exponents import mono_min
from tensor_engine.sde import matched_horizon, schedule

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
# (It notes CompleteP's table had the input-embedding epsilon constant: a table typo in CompleteP v2-v3, whose appendix
# always had 1/n; v1 had no such row and v4 fixed it [main:166, 237-239]; audit completep-cdp-emb_eps.)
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
# CompleteP's appendix bias model at alpha = 1 (`docs/papers/completep.md`, §4.3, [app:109-115]): a block's bias inside
# its L^-alpha branch, unit-variance init, step Delta b = Theta(L^(alpha-1)). Native gauge: the multiplier-free values
# are these times the branch multiplier.
COMPLETEP_BRANCH_BIAS = {
    ("branch", "multiplier"): Mono.of(depth=-1), ("bias", "init_std"): ONE, ("bias", "update"): ONE,
}

# u-muP (Blake et al. 2024): unit-scale init, width in multipliers; Adam LR per role
# (`docs/papers/u_mup.md`, §4, [s4:45-56]).
U_MUP = {
    ("input", "multiplier"): ONE, ("hidden", "multiplier"): n("-1/2"), ("output", "multiplier"): n(-1),
    ("hidden", "unit_adam_lr"): n("-1/2"), ("output", "unit_adam_lr"): ONE,
    ("input", "unit_adam_lr"): n("-1/2"),  # empirical choice: 1/sqrt(fan_out)
}

# All-Spectral Scion LMO scale ~ sqrt(fan_out / fan_in) (`docs/papers/scion.md`, §4, [Method:121-127]): at a
# width-independent gamma it is the coefficient of the orthogonal step U V^T, i.e. a Muon learning rate.
MUON_SPECTRAL = {
    ("input", "muon_lr"): n("1/2"), ("hidden", "muon_lr"): ONE, ("output", "muon_lr"): n("-1/2"),
}

# Moonlight's RMS-matched Muon (`docs/papers/muon_scalable.md`, §4, [2:80]): the step is
# eta * 0.2 * sqrt(max(A, B)) * O_t with eta shared with AdamW; recorded is that coefficient at fixed eta. Moonlight applies
# Muon to hidden matrices only (embedding and head run AdamW, [2:73]).
MOONLIGHT_MUON = {("hidden", "muon_lr"): n("1/2")}
# Jordan's original Muon scales each matrix's step by sqrt(max(1, A/B)) for shape [A, B], as Moonlight reports it
# ([2:68]); only hidden matrices (A, B both ~ width) are recorded, the matrices Muon is used for in practice ([2:73]).
JORDAN_MUON = {("hidden", "muon_lr"): ONE}

# Spectral parametrization (Yang, Simon, Bernstein; `docs/papers/spectral.md`, §4.1, [impl:13-25]): SGD init std and lr
# from fan-out n_l and fan-in n_{l-1}; a bias is a weight from a width-1 auxiliary layer ([bias:6-7]).
SPECTRAL_PZN = {
    ("input", "init_std"): ONE, ("hidden", "init_std"): n("-1/2"), ("output", "init_std"): n(-1),
    ("bias", "init_std"): ONE,
    ("input", "sgd_lr"): n(1), ("hidden", "sgd_lr"): ONE, ("output", "sgd_lr"): n(-1), ("bias", "sgd_lr"): n(1),
}

# Modula's Linear atom (`docs/papers/modular_norm.md`, §4.1, [atomics:7]): forward multiplier sqrt(d_out / d_in) on a
# weight whose step is normalised to unit spectral norm, so sqrt(d_out / d_in) is the spectral size of the effective
# step (Modula normalises by the spectral norm where Muon orthogonalises; both directions have unit spectral norm).
# Modula's input layer is Embed, a different (column-norm) atom, so it is not recorded here.
MODULA_LINEAR = {("hidden", "muon_lr"): ONE, ("output", "muon_lr"): n("-1/2")}

# nGPT's scaling vectors with an engine counterpart (`docs/papers/ngpt.md`, §4, [tex:285, 294-297]): stored at s_scale,
# multiplied by s_init / s_scale in the forward pass, under one global Adam lr. Keys: (vector, "init" | "scale"). The MLP's
# s_u, s_nu (init and scale 1, [tex:296]) are left out: `deep_transformer` has no such gains.
NGPT_SCALARS = {
    ("alpha", "init"): Mono.of(depth=-1), ("alpha", "scale"): n("-1/2"),
    ("s_qk", "init"): ONE, ("s_qk", "scale"): n("-1/2"),
    ("s_z", "init"): ONE, ("s_z", "scale"): n("-1/2"),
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
# input layer is a dense Linear, spectral; the engine's `mlp` reads a one-hot input, so its W_in is columns). At a fixed
# architecture the masses are O(1) constants, the engine's base constants. Measured from code, not stated in the TeX, so
# they are not `PAPER_CLAIM_RECORDS`; the paper's 1/L residual block is (`DEPTH_COHERENCE_CLAIMS`).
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
        "Modula's code, not a paper: it splits a fixed mass over the atoms so each layer of a plain MLP moves the "
        "output by 1/L; the engine has no depth axis there and gives each layer its own maximal update. Residual "
        "stacks agree (MODULA_GPT).") for role in ("input", "hidden", "output")},
}

KNOWN_DISAGREEMENTS[("MOONLIGHT_MUON", "hidden", "muon_lr")] = (
    "A differing desideratum, not a width rule: Moonlight matches Muon's update RMS to AdamW's (~0.2) so both share one "
    "eta, and tunes eta per model; it claims no transfer across width. At fixed eta the factor sqrt(max(A, B)) gives "
    "hidden steps of spectral norm ~ n^1/2, above the n^0 that keeps feature updates Theta(1). Qiu et al. report this "
    "rule fails to transfer the lr across width (`docs/papers/precond_transfer.md:209`)."
)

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
        "CompleteP explicitly gives AdamW lambda no depth correction, so lr*lambda scales as L^-1/2. It matches decay "
        "and update on 'the same scale' (`docs/papers/completep.md:154`); the per-copy match is our reading of that "
        "sentence, which names no block. The engine's update-radius decay rule keeps lr*weight_decay constant and "
        "therefore gives weight_decay L^1/2*n; its default holds the horizon. Its fixed-point reading, which a run "
        "declared coherent past the horizon reading's edge takes (`decay_reading`), is the paper's n. A differing decay "
        "desideratum, not an engine bug."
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
KNOWN_DISAGREEMENTS[("COMPLETEP_ALPHA_HALF", "b_q", "lr")] = _COMPLETEP_LITERAL_SCORE
for _reference in ("COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE"):
    KNOWN_DISAGREEMENTS[(_reference, "b_k", "lr")] = (
        "The key bias adds q_i . b_k to every key score of query i, which the key softmax cancels (also through the "
        "fixed ALiBi table added before it), so b_k has an exactly zero gradient: the engine holds it at its init (no "
        "learning rate) and the TP limit's update is exactly zero; Table 1's learning rate never acts."
    )

# Complete(d)P Table 1 (width part) for a pre-norm transformer with QK-norm, width grown by
# adding heads at fixed head_dim; it has no QK-norm learning-rate row, so no q_norm0 lr is recorded. Keys: (param,
# quantity) using tensor_engine.model_zoo.models.transformer names.
COMPLETE_D_P_TRANSFORMER = {
    ("embed", "adam_lr"): ONE, ("embed", "adam_eps"): n(-1), ("embed", "init_std"): ONE,
    ("W_q0", "adam_lr"): n(-1), ("W_q0", "adam_eps"): n(-1), ("W_q0", "init_std"): n("-1/2"),
    ("W_o0", "adam_lr"): n(-1), ("W_o0", "adam_eps"): n(-1),
    ("W_down0", "adam_lr"): n(-1), ("W_down0", "adam_eps"): n(-1),
    ("ln_attn0", "adam_lr"): ONE, ("ln_attn0", "adam_eps"): n(-1),
    ("q_norm0", "adam_eps"): ONE,
    ("ln_f", "adam_lr"): ONE, ("ln_f", "adam_eps"): ONE,
    ("unembed", "adam_lr"): n(-1), ("unembed", "adam_eps"): ONE, ("unembed", "init_std"): n(-1),
    ("ln_attn0", "weight_decay"): ONE, ("unembed", "weight_decay"): n(1),
}

# Complete(d)P's "Rest" weight-decay row (`docs/papers/complete_d_p.md`, [tab:55]) has no depth factor while the hidden
# norm's lr carries m_L^(alpha-1): the engine's lr * weight_decay constant agrees at alpha = 1 and not at alpha = 1/2.
# The row is a table entry [tab:55] with no derivation beside it.
COMPLETE_D_P_REST_WD_ALPHA_HALF = {("ln_attn", "weight_decay"): ONE}
COMPLETE_D_P_REST_WD_ALPHA_ONE = {("ln_attn", "weight_decay"): ONE}
KNOWN_DISAGREEMENTS[("COMPLETE_D_P_REST_WD_ALPHA_HALF", "ln_attn", "weight_decay")] = (
    "Complete(d)P's 'Rest' row gives the hidden norm gain no depth factor of weight decay, next to an lr of "
    "m_L^(alpha-1), so at alpha = 1/2 lr*lambda shrinks with depth. The engine keeps lr*weight_decay constant "
    "(weight_decay L^1/2) by default; its fixed-point reading (a coherent run past the horizon edge) is the row's 1. "
    "The row is a table entry with no derivation beside it [tab:55]: a differing decay desideratum.")

KNOWN_DISAGREEMENTS[("COMPLETE_D_P_TRANSFORMER", "ln_f", "adam_eps")] = (
    "Complete(d)P lists 'output weights/biases/norms' with width-independent epsilon. The final "
    "norm gain's gradient is the hidden-state gradient (W_out^T dlogits ~ 1/n) times the "
    "normalised input, so its entries are Theta(1/n); measured at init: grad*width = 0.044 "
    "constant for widths 128-8192. A constant epsilon then dominates the gradient by a factor "
    "~n and freezes the gain at large width. Inconsistent with the paper's own rules (eps matches the gradient "
    "[app:169]; hidden-activation gradients are Theta(1/N) [app:161]), reading 'norms' in that row as the final "
    "norm (audit cdp-ref-ln_f_eps, arXiv 2512.22382v1)."
)


# Complete(d)P Table 1 (`docs/papers/complete_d_p.md`, [tab:47-50]), eps of the hidden biases and norms (width and
# depth), the QK norms (depth only) and the final norm ("output weights/biases/norms", width-free), on the transformer
# zoo's names.
_HIDDEN_VECTORS = ("b_q", "b_k", "b_v", "b_o", "b_up", "b_down", "ln_attn", "ln_mlp")


def _complete_d_p_vector_eps(alpha):
    claims = {(name, "eps"): n(-1) + Mono.of(depth=-alpha) for name in _HIDDEN_VECTORS}
    claims.update({(name, "eps"): Mono.of(depth=-alpha) for name in ("q_norm", "k_norm")})
    claims[("ln_f", "eps")] = ONE
    return claims


COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF = _complete_d_p_vector_eps(Fraction(1, 2))
COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE = _complete_d_p_vector_eps(Fraction(1))
_QK_NORM_EPS = (
    "Complete(d)P gives the QK-norm gains a width-independent eps, their trained gradient (it sums over heads "
    "coherently). The engine sizes eps at the smallest gradient of the run (`solve.size_eps`): at init the sum over "
    "heads is a CLT sum, n^-1/2 below, so its eps is n^-1/2 lower and damps no first step, where the table's eps-damps "
    "them. A differing desideratum, as MSSP's router eps.")
KNOWN_DISAGREEMENTS.update({("COMPLETE_D_P_TRANSFORMER", "q_norm0", "adam_eps"): _QK_NORM_EPS})
for _reference in ("COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF", "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE"):
    KNOWN_DISAGREEMENTS[(_reference, "ln_f", "eps")] = KNOWN_DISAGREEMENTS[
        ("COMPLETE_D_P_TRANSFORMER", "ln_f", "adam_eps")]
    KNOWN_DISAGREEMENTS.update({(_reference, name, "eps"): _QK_NORM_EPS for name in ("q_norm", "k_norm")})

# The engine's value at each CompleteP disagreement that is not a gauge fold (an unembedding cell agrees once the
# multiplier is folded in) or lr * wd constant (a weight decay): pinned with the reason, so a disagreement pins both
# sides.
DISAGREEMENT_ENGINE_VALUES = {
    **{(reference, "unembed", "multiplier"): ONE for reference in ("COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE")},
    **{(reference, name, "eps"): Mono.of(depth=depth, width=-2)
       for reference, depth in (("COMPLETEP_ALPHA_HALF", "-1/2"), ("COMPLETEP_ALPHA_ONE", -1))
       for name in ("W_q", "W_k")},
    **{("COMPLETEP_ALPHA_HALF", name, "lr"): mono_min((Mono.of(depth="-1/2"), n(-1))) for name in ("W_q", "W_k")},
    ("COMPLETEP_ALPHA_HALF", "b_q", "lr"): mono_min((Mono.of(depth="-1/2", width=1), ONE)),
    **{(reference, "b_k", "lr"): None for reference in ("COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE")},
    **{(reference, "ln_f", "eps"): n(-1)
       for reference in ("COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF", "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE")},
    **{(reference, name, "eps"): Mono.of(depth=-alpha, width="-1/2")
       for reference, alpha in (("COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF", Fraction(1, 2)),
                                ("COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE", Fraction(1)))
       for name in ("q_norm", "k_norm")},
}

# CompleteP states the unembedding in an output-multiplier gauge, the engine's is multiplier-free: a cell agrees once
# the multiplier is folded in (init and lr scale with it, eps against it).
GAUGE_SIGN = {"init_std": 1, "lr": 1, "eps": -1}


def in_claim_gauge(rule, claims, name, quantity):
    """The engine's value of `quantity` moved into the gauge of `name`'s multiplier cell in `claims`."""
    return getattr(rule, quantity) + GAUGE_SIGN[quantity] * (rule.multiplier - claims[(name, "multiplier")])

# Complete(d)P Table 1 (`docs/papers/complete_d_p.md`, §4.1, [tab:39-44]), batch-size (m_B) and token (m_D)
# factors applied to every AdamW group. SGD's linear rule is prior work (Krizhevsky 2014;
# Goyal et al. 2017; Jastrzebski et al. 2017; no reference files, not checked). It holds at a fixed momentum beta1;
# the engine's default SGD memory is slow (1 - beta1 ~ B/D), whose executed heavy-ball gain 1/(1 - beta1) ~ D/B the lr
# absorbs, so its weak-force lr is B^2 D^-3/2: a differing assumption (memory class), not a mismatch. Malladi et al.
# give Adam's square-root rule at fixed data (`docs/papers/adaptive_sde.md`, §4, [sqrt_scaling:9]); the table's lr,
# eps, beta and step cells are that rule with kappa = m_B/m_D [tab:40,47,58,59,61].
# Complete(d)P gives AdamLH weight decay m_lambda = m_eta^2 (`docs/papers/complete_d_p.md`, §4.3, [cdp:109]).
COMPLETE_D_P_SCHEDULE = {
    "lr": Mono.of(batch="1/2", tokens="-1/2"),
    "weight_decay": Mono.of(batch="1/2", tokens="-1/2"),
    "one_minus_beta1": Mono.of(batch=1, tokens=-1),
    "one_minus_beta2": Mono.of(batch=1, tokens=-1),
    "eps": Mono.of(batch="-1/2", tokens="1/2"),
    "steps": Mono.of(batch=-1, tokens=1),
}

# SCG, the Scion-style LMO with decoupled decay (Islamov et al., arXiv 2603.21191v2; `docs/papers/scg_batch.md`, §4.2-4.4,
# [main:351-365, 1301]). Exponents over batch (B, S fixed) and tokens (T); K = T / (B S) steps. beta is the Frank-Wolfe
# step x <- (1 - beta) x + ..., a per-step decay: lr * wd in our reading (`docs/research/scg_batch.md` §0); the paper
# writes no lr or wd (no "lr" field) and has no manifold variant (§9b.1). beta = 1/K holds for general K (anchored at
# main:351). alpha is the Theorem's mu^2 BS (eps / (rho sigma_*))^2 at the Corollary's eps [main:357], an upper-bound
# choice that ignores the cap alpha <= 1 (9a.2); constant at the BST crossover BS ~ T^2/3.
SCG_BATCH = {
    "fw_stepsize": Mono.of(batch=1, tokens=-1),
    "one_minus_beta1": Mono.of(batch=1, tokens="-2/3"),
    "bst_batch": Mono.of(tokens="2/3"),
    "sqrt_batch": Mono.of(tokens="1/2"),
}

# Power Lines (`docs/papers/power_lines.md:23-25,55-56`; `eq:tepoch`, `eq:tepoch_scaling`) defines
# tau = B / (eta lambda D) and fits tau_opt ~ (D / N)^-0.527. In its protocol eta is transferred
# from a muP proxy; lambda is swept at selected cells, while remaining runs use the fitted law.
POWER_LINES_ADAMW = {
    "timescale_tpp": Mono.of(tokens="-0.527", parameters="0.527"),
    "weight_decay_at_fixed_n_b_eta": Mono.of(tokens="-0.473"),
}


def at_matched_horizon(transform, scale, **kwargs):
    """``transform``'s schedule on ``scale``'s family at its own matched horizon (`sde.matched_horizon`), as the
    papers' trajectory-matching rules read it; a schedule refused for another reason, or not reading gamma_D, as it
    is."""
    unasserted = schedule(transform, replace(scale, duration_exponent=None), **kwargs)
    if (gamma := matched_horizon(unasserted.lr)) is None:
        return unasserted
    return schedule(transform, replace(scale, duration_exponent=gamma), **kwargs)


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

_NGPT_EQUAL_RATE = (
    "nGPT's example: s_scale = 1/sqrt(d_model) moves a vector at 'the same effective learning rate as other normalized "
    "parameters' ([tex:285]), entry for entry at a normalised row's entry size; it applies it to alpha, s_qk and s_z "
    "and not to s_u, s_nu (scale 1, [tex:296]). "
    "A matrix entry's step acts on its output through a sum over fan_in aligned inputs (LLN), a vector entry's step "
    "through one input, so Theta(1) feature change needs the vector's lr n times the matrix lr (the engine's ratio), "
    "not n^1/2. nGPT tunes the lr at each size and claims no width transfer; the depth part (alpha ~ 1/L) agrees."
)
for _name in ("alpha", "s_qk", "s_z"):
    KNOWN_DISAGREEMENTS[("NGPT_SCALARS", _name, "lr_over_matrix_lr")] = _NGPT_EQUAL_RATE

COMPLETE_D_P_EPS_OVER_ENGINE = Mono.of(tokens="1/2")   # paper eps / engine eps on the noise-dominated family
KNOWN_DISAGREEMENTS[("COMPLETE_D_P_SCHEDULE", "eps")] = (
    "Differing assumption, not a paper error, in tension with the paper's own eps-matches-gradient principle "
    "[app:169,179,185] (audit cdp-ref-schedule_eps, arXiv 2512.22382v1; docs/research/adam_eps_duration.md). "
    "The paper's sqrt(m_D/m_B) [tab:47] "
    "is Malladi's batch rule at kappa = m_B/m_D ('B and D grown together need no change' [cdp:151-154] with the batch "
    "rule [cdp:173-174]); it claims no kept eps / sqrt(v) along D. Both agree along B. Along D the engine's D^0 is "
    "the weak limit's eps on its iso-horizon family (mean gradient ~ D^-1/2 at fixed one-sample noise) and keeps "
    "eps / sqrt(v) on a fixed noise-dominated loss whose path-averaged v carries no D power (assumed); the paper's "
    "D^1/2 is the limit's eps when one-sample noise grows as D^1/2, and on a fixed loss raises eps / sqrt(v) by "
    "sqrt(m_D). Neither is a proved final-loss optimum on a fixed loss. Measured: findings 2026-11-23."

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

for _regime in ("MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III"):
    KNOWN_DISAGREEMENTS[(_regime, "gate", "adam_eps")] = (
        "MSSP's faithfulness desideratum sizes Adam's eps at the layerwise gradient RMS at some t > 0 "
        "(`docs/papers/moe_mss.md:38`, [main:817-821]), the trained gradient. The engine sizes it at the smallest "
        "gradient of the run (`solve.size_eps`): the router's init-scale gradient is n^-1/2 below its trained one, so "
        "its eps is n^-1/2 lower and damps no step, where the paper's eps-damps the router's first steps. A differing "
        "desideratum, not an engine bug.")

# Depth: how residual blocks' per-step contributions add over the L blocks ("aligned": L, "independent": sqrt L) and the
# branch multiplier each paper picks (depth exponent of L^-alpha). Keys: (paper, quantity); "own" = a block's own
# update, "prop" = a stream change propagated through a block's init weights. A paper with no statement has no entry.
DEPTH_COHERENCE_CLAIMS = {
    # backward variables correlated across layers by the chain rule, so the update sum over L layers is Theta(L)
    # (`docs/papers/completep.md:40,135`); alpha = 1 from complete feature learning, D3 (`docs/papers/completep.md:136-140`)
    ("COMPLETEP", "own"): "aligned",
    ("COMPLETEP", "multiplier"): Mono.of(depth=-1),
    # update contributions "highly correlated" (`docs/papers/tp6.md:98`), the hat W_0 x terms independent across layers
    # (`docs/papers/tp6.md:160`); alpha = 1/2
    # from maximal feature diversity (Claim 7.5, `docs/papers/tp6.md:150`), with layerwise linearisation for alpha in [1/2, 1)
    # (Claim 7.6, `docs/papers/tp6.md:151`)
    ("DEPTH_MUP", "own"): "aligned", ("DEPTH_MUP", "prop"): "independent",
    ("DEPTH_MUP", "multiplier"): Mono.of(depth="-1/2"),
    # feature-learning drift coherent across layers (g correlated), init term a Brownian motion
    # (`docs/papers/depthwise.md:96,135`); 1/sqrt(L) branches (`docs/papers/depthwise.md:10`)
    ("BORDELON", "own"): "aligned", ("BORDELON", "prop"): "independent",
    ("BORDELON", "multiplier"): Mono.of(depth="-1/2"),
    # the propagated innovation through W^(0) independent across layers; alpha = 1/2 (`docs/papers/infinite_depth_dynamics.md:10`).
    # The own drift's coherence is only implicit in the limit's drift term (`docs/papers/infinite_depth_dynamics.md` 9b item 4).
    ("YAO_NFD", "prop"): "independent",
    ("YAO_NFD", "multiplier"): Mono.of(depth="-1/2"),
    # Modula's residual block (L-1)/L * identity + 1/L * M (`docs/papers/modular_norm.md`, [appB:209]); no coherence argument
    ("MODULA", "multiplier"): Mono.of(depth=-1),
    # multipliers only, no coherence argument: beta / K (`docs/papers/depth_lsmooth.md`, [m:154]); L^-alpha at alpha = 1
    # (`docs/papers/complete_scion.md`, [a:169, a:561]); the MoE block's 1/L (`docs/papers/moe_dmft.md`, [M:285])
    ("DEPTH_LSMOOTH", "multiplier"): Mono.of(depth=-1),
    ("COMPLETE_SCION", "multiplier"): Mono.of(depth=-1),
    ("MOE_DMFT", "multiplier"): Mono.of(depth=-1),
}
# Complete(d)P derives no depth rule (CompleteP's general-alpha table; alpha in {1/2, 1} both transfer empirically,
# `docs/papers/complete_d_p.md:67,112`), so it has no entry.

_DEPTH_DESIDERATUM = (
    "Not a coherence disagreement: every paper that analyses it has own updates coherent and init-map propagated "
    "changes independent, matching the engine's stated init-map reading (`rules.depth_coherence`). The multiplier follows "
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
# growing, 1/sqrt(d) at muP rates blows the logits up (findings 2026-10-12). Modula: q k^T / d_Q with 8 fixed heads, so
# d_Q = d / 8 grows (`docs/papers/modular_norm.md`, [appB:290], [appD:24]).
ATTENTION_LOGIT_SCALE = {"TP5": n(-1), "U_MUP": n(-1), "MULTIHEAD_LIMITS": n(-1), "MODULA": n(-1)}
# With head_dim fixed and heads growing the multiplier is constant: TP5 (`docs/papers/tp5.md:129`), DiT-muP
# (`docs/papers/dit_mup.md:32`).
ATTENTION_LOGIT_SCALE_HEADS = {"TP5": ONE, "DIT_MUP": ONE}

# Optimizers of the calculus (`tests/test_optimizer_references.py`). Width records are exponents over the zoo's roles;
# "same" records a value the paper sets equal to its reference's (AdamW's, or its main runs').
# Adam-mini (`docs/papers/adam_mini.md`, §4.3, [M:1013], [E:13]): the same lr, betas and eps as AdamW.
ADAM_MINI_OVER_ADAMW = {quantity: "same" for quantity in ("lr", "eps", "one_minus_beta1", "one_minus_beta2")}
# AdaMuon (`docs/papers/adamuon.md`, §4.1 [4:10]): one lr for the matrices' optimizer and the Adam that steps the
# remaining parameters: the hidden lr against the vectors' Adam lr. The TeX does not state AdamW's lr against its own
# (`docs/papers/adamuon.md` 9b), so that is not a record.
ADAMUON_LR = {"hidden_over_adam_vectors": "same"}
# NorMuon (`docs/papers/normuon.md`, §4, [L:383]): the lr scaled inversely proportional to sqrt(depth) (Depth-muP): the
# depth part of the hidden lr. The paper's width is 128 depth [L:379], so it states no width rule on its own.
NORMUON_LR = {"hidden_depth": Mono.of(depth="-1/2")}
# LAMB (`docs/papers/lamb.md`, §4.4-4.5): betas (0.9, 0.999) in all experiments [exp:6], untuned across batch at fixed
# epochs. Batch exponents at fixed tokens. Its square-root lr rule is prose only (`docs/papers/lamb.md` 9b), so not a record.
LAMB_BATCH = {"one_minus_beta1": ONE, "one_minus_beta2": ONE}
# LARS (`docs/papers/lars.md`, §4.3): momentum 0.9 at every batch, 512 to 32K, fixed epochs [L:296, L:378].
LARS_BATCH = {"one_minus_beta1": ONE}
# AdEMAMix (`docs/papers/ademamix.md`, §4.2-4.4): beta3 = 0.9999 in all language-model runs [L:365], whatever their
# batch and duration, and the alpha / beta3 warmup T_{alpha,beta3} = T, the run's steps D / B [L:312].
ADEMAMIX_CLOCKS = {"one_minus_beta3": ONE, "warmup": Mono.of(tokens=1, batch=-1)}
# MARS (`docs/papers/mars.md`, §4.6): batch 240 / 480 / 960 at 80,000 steps with the main runs' other hyperparameters
# [L:2106] (gamma = 0.025, (beta1, beta2) = (0.95, 0.99) [L:2175, L:2190]): the same at every batch at fixed steps.
MARS_FIXED_STEPS = {quantity: "same" for quantity in ("lr", "weight_decay", "one_minus_beta1", "one_minus_beta2",
                                                      "gamma")}
# Adafactor's proposed hyperparameters (`docs/papers/adafactor.md`, §4.5, [main:484-487]): eps1 = 1e-30, eps2 = 1e-3
# and the relative step's cap 1e-2, one value for every parameter.
ADAFACTOR_HP = {(role, quantity): ONE for role in ("input", "hidden", "output")
                for quantity in ("eps1", "eps2", "relative_step")}
# Adafactor's box against the shipped one (`update_norms.ADAFACTOR`): no momentum, 1 - beta1 = 1 [main:223]; the decay
# 1 - beta2_t = t^-0.8 [main:488], at a run's last step (D / B)^-4/5; the clip threshold d = 1 [main:486] on U_t.
ADAFACTOR_BOX = {"one_minus_beta1": ONE, "one_minus_beta2_last_step": Mono.of(batch="4/5", tokens="-4/5"),
                 "clip_threshold": ONE}
# Qiu et al.'s grafting (`docs/papers/precond_transfer.md`, Table `tab:mup` [L:301, L:307]; [L:428, L:1127-1131]):
# Q1#Q2 takes Q1's lr, given both parts' stable ranks Theta(1) [L:1127] (ratio Theta(1) [L:428]). Recorded: the hidden
# lr over Q1's at rank one, inside that premise; at full rank it is outside it.
GRAFTING_LR = {"hidden_over_q1_rank_one": ONE}
# Fan et al.'s proper weight decay (`docs/papers/proper_wd.md`, the width table [main:268-269]; AdamW, PyTorch-coupled
# decay, width d): hidden matrices lr d^-1 and weight_decay d^1/2, vectors lr Theta(1). The vectors' lambda = 0 is a
# constant, not an exponent, so it is not a record.
PROPER_WD = {("hidden", "lr"): n(-1), ("hidden", "weight_decay"): n("1/2"), ("vector", "lr"): ONE}
# Kosson et al. (`docs/papers/wd_vs_mup.md`, coupled decay, width m): the paper's "independent scaling" (eta / m,
# m lambda) [tex:268], and its untested suggestion (eta / sqrt(m), sqrt(m) lambda) [tex:406].
KOSSON_INDEPENDENT = {("hidden", "lr"): n(-1), ("hidden", "weight_decay"): n(1)}
KOSSON_SUGGESTED = {("hidden", "lr"): n("-1/2"), ("hidden", "weight_decay"): n("1/2")}
# Marek et al. (`docs/papers/small_batch.md`), batch exponents at fixed tokens: beta1 = 0.9 at every batch [P:303], and
# beta2 -> beta2^(B'/B), a half-life fixed in tokens [P:287], recorded to first order (1 - beta2 ~ B). Its lr (about 3x
# from B = 1 to 1024, no exponent) is not a record.
SMALL_BATCH = {"one_minus_beta1": ONE, "one_minus_beta2": Mono.of(batch=1)}
# Compagnoni et al. (`docs/papers/adaptive_sdes.md`), AdamW's batch factor delta: lr kappa = sqrt(delta) [main:485],
# decoupled decay sqrt(delta) [main:2498], 1 - beta_i scaled by kappa [main:486]. No token axis.
ADAPTIVE_SDES = {quantity: Mono.of(batch="1/2")
                 for quantity in ("lr", "weight_decay", "one_minus_beta1", "one_minus_beta2")}


# Spectral conditions across optimizers (`docs/papers/spectral_optimizers.md`, the width table [P:360-366] and its
# derivations): an MLP's input, hidden and output weights. `muon_lr` is the paper's whole coefficient on O, eta
# sqrt(n_l / n_{l-1}) [P:1201] at eta Theta(1) [P:416]; `shampoo_eps` is its width-free damping delta [P:721].
SPECTRAL_OPTIMIZERS = {
    (role, quantity): value
    for quantity, values in (
        ("adam_lr", (ONE, n(-1), n(-1))), ("adam_eps", (n(-1), n(-1), ONE)), ("weight_decay", (ONE, n(1), n(1))),
        ("shampoo_lr", (n("1/2"), ONE, n("-1/2"))), ("shampoo_eps", (ONE, ONE, ONE)),
        ("muon_lr", (n("1/2"), ONE, n("-1/2"))), ("lamb_lr", (ONE, ONE, ONE)))
    for role, value in zip(("input", "hidden", "output"), values)
}
# The best optimizer depends on batch size (`docs/papers/batch_optimizer.md`), Muon's batch exponents at fixed tokens:
# the SDE rule [tex:450] (1 - mu^kappa ~ kappa to first order) and the Frank-Wolfe bound's rule [tex:476].
BATCH_OPTIMIZER_SDE = {"lr": Mono.of(batch=1), "one_minus_beta1": Mono.of(batch=1), "weight_decay": ONE}
BATCH_OPTIMIZER_FW = {"lr": Mono.of(batch="1/2"), "one_minus_beta1": ONE, "weight_decay": ONE}
# Optimization-theory scaling laws (`docs/papers/optim_scaling_laws.md`): Theorem 1 (fixed momentum and batch)
# [arxiv:240] and the cited SGD law [arxiv:1320]. The tuned-momentum Theorems 2 and 3 are not records: their clock is
# outside the engine's clock language, and the batch is an input axis.
OPTIM_SCALING_LAWS = {"lr": Mono.of(batch="1/2", tokens="-1/2")}
OPTIM_SCALING_LAWS_SGD = {"lr": Mono.of(batch=1, tokens="-1/2")}
# Logarithmic-time schedules (`docs/papers/logtime_schedules.md`) read at t ~ T: 1 - beta_i = delta / (delta + t)
# [intro:49], and independent per-step decay omega / T [base:50]. The fitted lr exponents and alpha are not records.
LOGTIME_SCHEDULES = {quantity: Mono.of(batch=1, tokens=-1)
                     for quantity in ("one_minus_beta1", "one_minus_beta2", "weight_decay_decoupled")}
# EMA scaling (`docs/papers/ema_scaling.md`), batch exponents at fixed tokens: its Adam rules [tool:60-65], the decay it
# derives [tool:101-102], the step count [tool:33], the model EMA's momentum [rule:150] and its SGD lr [rule:42].
EMA_SCALING = {"lr": Mono.of(batch="1/2"), "one_minus_beta1": Mono.of(batch=1), "one_minus_beta2": Mono.of(batch=1),
               "eps": Mono.of(batch="-1/2"), "weight_decay": Mono.of(batch="1/2"), "steps": Mono.of(batch=-1),
               "model_ema_one_minus_rho": Mono.of(batch=1)}
EMA_SCALING_SGD = {"lr": Mono.of(batch=1)}
# Hyperball (`docs/papers/hyperball.md`): hidden relative lr of MuonH and AdamH at width^0, stated as "approximately
# scale invariant" [exp:54-55] (measured drift 1.4x, one sqrt2 grid step [exp:82]). Depth is not recorded (its
# residual multiplier is unstated).
HYPERBALL = {("hidden", "muon_lr"): ONE, ("hidden", "adam_lr"): ONE}


def _cells(lr, eps=None):
    """Exponents over the zoo's (input, hidden, output) roles per quantity."""
    roles = ("input", "hidden", "output")
    return {(role, quantity): value for quantity, values in (("lr", lr), ("eps", eps)) if values
            for role, value in zip(roles, values)}


# Qiu et al. (`docs/papers/precond_transfer.md`, `tab:mup-eps` [L:760-771], SGD [L:830]): lr and eps per layer, width
# only. Adam is the SOAP column at e_L = e_R = 0 (the caption's 0-1 indicators). Unblocked: b = d, n_blk = 1; blocked:
# b = 1, n_blk = d_in d_out. Input d_in = 1, output d_out = 1.
QIU_WIDTH = {
    "SGD": _cells((n(1), ONE, n(-1))),
    "ADAM": _cells((ONE, n(-1), n(-1)), (n(-1), n(-1), ONE)),
    "MUON": _cells((n("1/2"), ONE, n("-1/2")), (n("-1/2"), ONE, n("1/2"))),
    "SHAMPOO_QUARTER": _cells((n("1/2"), ONE, n("-1/2")), (n(-1), ONE, n(1))),
    "SHAMPOO_HALF": _cells((ONE, ONE, ONE), (n(-1), ONE, n(1))),
    "SOAP_BOTH": _cells((n("1/2"), ONE, n("-1/2")), (n("-1/2"), ONE, n("1/2"))),
    "SOAP_LEFT": _cells((n("1/2"), n("-1/2"), n(-1)), (n("-1/2"), n("-1/2"), ONE)),
    "SHAMPOO_QUARTER_BLOCKED": _cells((ONE, n(-1), n(-1)), (n(-2), n(-2), ONE)),
    "SHAMPOO_HALF_BLOCKED": _cells((n(-1), n(-2), n(-1)), (n(-2), n(-2), ONE)),
    "SOAP_BOTH_BLOCKED": _cells((ONE, n(-1), n(-1)), (n(-1), n(-1), ONE)),
}
# The depth part of the same cells, L the block count (`tab:mup-eps` [L:760-771]; Appendix C [L:1586-1671]).
QIU_DEPTH = {
    (optimizer, quantity): Mono.of(depth=exponent)
    for optimizer, lr, eps in (("ADAM", 0, -1), ("MUON", 0, -1), ("SOAP_BOTH", 0, -1), ("SHAMPOO_QUARTER", 0, -2),
                               ("SHAMPOO_HALF", -1, -2))
    for quantity, exponent in (("lr", lr), ("eps", eps))
}

KNOWN_DISAGREEMENTS.update({
    ("ADAMUON_LR", "hidden_over_adam_vectors"): (
        "The engine's AdaMuon direction, Newton-Schulz of Sign(M) divided by its entrywise second moment, reads flat "
        "and full rank only under a term count growing like the fans (`FULL_RANK_GRADIENT`, stated where the counts are "
        "undeclared): it acts on a fan_in input as sqrt(fan_in), so its hidden lr is n^-1/2 against the width-free lr of "
        "the Adam on the vectors; one shared lr fixes their ratio, which holds at one width only. The 0.2 RMS alignment "
        "matches the entries' size, not their action. At a fixed term count Sign(M) keeps a Theta(1) stable rank "
        "(`SIGN_TERM_COUNT`): declared counts read rank one, flat only below an undetermined width; relu inputs deviate "
        "from the flat rule too (`SIGN_SHARED_INPUT`)."),
    ("NORMUON_LR", "hidden_depth"): (
        "A differing assumption: the paper adopts Depth-muP (L^-1/2 branches), whose lr is L^-1/2; the engine's own "
        "depth desideratum picks L^-1 branches (`_DEPTH_DESIDERATUM`), where the hidden lr has no depth factor. Given "
        "the imposed L^-1/2 branches the engine's lr is the paper's (`test_normuon_lr_given_depth_mup_branches`). The "
        "paper's width is 128 depth [L:379], so its rule is not separable by axis; it states no width rule."),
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

_STEPS = Mono.of(tokens=1, batch=-1)  # a run's steps D / B


# AutoP (Qiu et al., NeurIPS 2026; `docs/papers/autop.md`, the repository's docs at 20c99344): exponents its solver
# returns, in its gauge (multipliers at one, the query at muP [R:53, R:57]). Batch records: exponents in B at a fixed
# number of examples [RM:125], optax's decays passed as rates [R:294, R:312]; r1, r2 are Adam's 1 - beta [RM:133-134].
_B = Mono.of(batch=1)
AUTOP_BATCH_ADAM = {"lr": _B / 2, "one_minus_beta1": _B, "one_minus_beta2": _B, "eps": _B / -2, "weight_decay": _B / 2}
# Lion's 1 - b1 is a bound: B^1/2 "or anything smaller" [R:264]; its momentum is "averaged over the run" [R:263].
AUTOP_BATCH_LION = {"lr": _B, "one_minus_beta1": _B / 2}
AUTOP_BATCH_MUON = {"lr": _B}
AUTOP_BATCH_LAMB = {"lr": _B}
AUTOP_BATCH_LARS = {"lr": _B / 2}
AUTOP_BATCH_SGDM = {"lr": _B * 2}   # optax's undamped momentum t = g + b t [R:262]
# The quick start's two-ReLU MLP under Adam [RM:83-91]: W0 reads 8 fixed inputs, w is the readout.
AUTOP_MLP_ADAM = {(role, quantity): n(exponent) for role, exponents in (
    ("input", (0, 0, -1)), ("hidden", ("-1/2", -1, -1)), ("output", (-1, -1, 0)))
    for quantity, exponent in zip(("init_std", "adam_lr", "adam_eps"), exponents)}
# Its optax-optimizer transformer [R:144-145, R:374-375]; the Adagrad accumulator is v's initial value.
AUTOP_TRANSFORMER = {
    ("hidden", "adam_eps"): n(-1), ("hidden", "rmsprop_eps"): n(-2), ("hidden", "adagrad_accumulator"): n(-2),
    ("hidden", "lion_weight_decay"): n(1), ("hidden", "muon_lr"): ONE,
    **{(role, "adamw_weight_decay"): value for role, value in (
        ("hidden", n(1)), ("output", n(1)), ("input", ONE), ("gain", ONE))},
}
# AutoP's words for a value set equal to the base size's.
AUTOP_UNCHANGED = "logits unchanged"
AUTOP_FIXED = "keeps every learning rate and initialization fixed"
# Heads at a fixed head dimension: the logits' factor stays the base size's [RM:182].
AUTOP_HEADS = {"logit_factor": AUTOP_UNCHANGED}
# The attention of HuggingFace's Flax models over width [R:57-62], in AutoP's gauge (the query at muP); keys
# (logits, projection, quantity): logits over sqrt(head_dim) with separate or "fused" Q, K, V, or unscaled.
AUTOP_ATTENTION = {
    ("sqrt", "W_k", "init_std"): n(-1), ("sqrt", "W_k", "lr"): n("-3/2"),
    ("unscaled", "W_k", "init_std"): n("-3/2"), ("unscaled", "W_k", "lr"): n(-2),
    ("fused", "W_qkv", "init_std"): n("-3/4"), ("fused", "W_qkv", "lr"): n("-5/4"),
    ("fused", "W_o", "over_mup"): n("1/4"),
}
# Soft routing over E experts at a fixed width [R:339-341]: Adam's rates and inits kept, its eps E^-1; SGD with
# momentum.
AUTOP_MOE_SOFT = {
    **{(part, quantity): AUTOP_FIXED for part in ("router", "experts") for quantity in ("adam_lr", "init_std")},
    **{(part, "adam_eps"): Mono.of(experts=-1) for part in ("router", "experts")},
    **{(part, "sgdm_lr"): Mono.of(experts=1) for part in ("router", "experts")},
}
# Depth, as F:204 states it for CompleteP's blocks.
AUTOP_DEPTH = {("branch", "multiplier"): Mono.of(depth=-1), ("hidden", "adam_eps"): Mono.of(depth=-1),
               ("hidden", "adam_lr"): Mono.of(depth=-1)}
# Over the number of steps T (T ~ D / B): SGD's lr and Adam's 1 - beta [G:207-209], independent decay wd and the
# per-step rate lr * lambda of coupled L2 [F:210-212].
AUTOP_STEPS = {"sgd_lr": -_STEPS, "one_minus_beta1": -_STEPS, "one_minus_beta2": -_STEPS,
               "weight_decay_independent": -_STEPS, "coupled_l2_step_rate": -_STEPS}

KNOWN_DISAGREEMENTS.update({
    ("AUTOP_BATCH_LAMB", "lr"): (
        "Engine gap, AutoP right. LAMB's trust ratio over Adam's slow moments (1 - beta1 ~ B) gives lr ~ B "
        "(independent derivation, findings 2026-12-24); the engine refuses: the trust ratio forces fixed memory, "
        "whose stationary response is underived (`sde.py:862-865`), and a slow inner memory is refused at "
        "construction (`relative.py:84-85`, `calculus.py:438`); findings 2026-12-24."),
    ("AUTOP_BATCH_LARS", "lr"): (
        "Engine gap, AutoP right. LARS's trust ratio over a noise-dominated gradient grows as B^1/2, so with damped "
        "momentum at fixed beta lr ~ B^1/2 (independent derivation, findings 2026-12-24); the engine leaves the "
        "fixed-beta trust-ratio response underived (`sde.py:862-865`); findings 2026-12-24."),
    ("AUTOP_DEPTH", "hidden", "adam_lr"): (
        "AutoP error (`docs/papers/autop.md` 9a.5). Under an explicit 1/L multiplier a hidden matrix's Adam lr is L^0 "
        "(each block's coherent learned term 1/L, CompleteP's m_L^(alpha-1)), as AutoP's own code expects "
        "(`cases/resmlp.py:158`); L^-1 holds only for the branch outputs with the multiplier absorbed, whose eps is "
        "then L^0. F:204's eps L^-1 is right in the multiplier gauge."),
    ("AUTOP_STEPS", "sgd_lr"): (
        "Differing criterion (findings 2026-12-24). AutoP's 1/T reads each step's gradient at its initial scale "
        "[G:207-208]: a fixed continuous-time horizon, extra steps only cooling the noise. The engine leaves gamma_D "
        "open; at its asserted matched horizon on the noise-dominated family (mean gradient ~ D^-1/2) it gives "
        "B D^-1/2, T^-1/2 at fixed B; a loss-optimal rate on a loss falling as time^-a is T^-a/(1+a), between the "
        "two; AutoP's own sweeps (T^-0.24, T^-0.5 [G:212]) are consistent with that (they measure neither a nor the "
        "formula)."),
})

KNOWN_DISAGREEMENTS[("PROPER_WD", "hidden", "weight_decay")] = (
    "A differing assumption: which width scale the steady-state weight holds. The engine's default decay radius "
    "`update` holds it at the update scale (lr * wd width-free, lambda ~ d), `init` at the init scale (lambda ~ d^0); "
    "the paper's d^1/2 rests on a spectral-alignment exponent rho ~ d^3/4 read off its plots [main:250-259], not "
    "derived. See findings 2026-12-24.")
KNOWN_DISAGREEMENTS[("SMALL_BATCH", "one_minus_beta1")] = (
    "A differing declared memory class: the paper's fixed beta1 with a moving beta2 is the hybrid class; default Adam "
    "is slow. With memory_class='hybrid' both agree.")
for _quantity in ("one_minus_beta1", "one_minus_beta2"):
    KNOWN_DISAGREEMENTS[("ADAPTIVE_SDES", _quantity)] = (
        "Paper error: its 'match the speed of X' argument drops the sqrt(delta) the preconditioner P^-1 carries; "
        "under its own Adam(W) SDE the trajectory in rescaled time is invariant only for 1 - beta ~ delta (Malladi's "
        "rule and the slow clock), and its loss bound has no beta [main:493]. See `docs/papers/adaptive_sdes.md` 9a "
        "and findings 2026-12-24.")

KNOWN_DISAGREEMENTS.update({
    ("SPECTRAL_OPTIMIZERS", "hidden", "lamb_lr"): (
        "Regime-split: with weak decay the paper's Theta(1) is a paper error (it takes ||W||_F for ||W||_* [P:556]; "
        "the hidden step's spectral norm grows as sqrt(n)); with the paper's own lambda ~ n_{l-1} inside the trust "
        "ratio, decay dominates the hidden direction and Theta(1) is right, but that is not the engine's executed rule "
        "(decoupled decay, `RELATIVE_WEIGHT_SCALE`). See findings 2026-12-24."),
    ("SPECTRAL_OPTIMIZERS", "input", "shampoo_eps"): (
        "Paper error for input weights: a width-free delta dominates the input Gram eigenvalue ||G||_F^2 = "
        "n_{l-1}/n_l = 1/n [P:434] and cuts the update by sqrt(n)."),
    ("SPECTRAL_OPTIMIZERS", "output", "shampoo_eps"): (
        "Harmless: the engine records the largest delta that keeps the update, the output Gram eigenvalue n; the "
        "paper's width-free delta is below it."),
    ("BATCH_OPTIMIZER_FW", "weight_decay"): (
        "Differing assumption: the paper holds lambda fixed by choice [tex:462] and its bound cannot rank lambda (its "
        "set C has radius a/lambda [tex:1167]); the engine holds eta/lambda fixed, which keeps the noise-driven "
        "equilibrium norm. The paper's own branching run applies the engine's decay per token [tex:7688]."),
    ("HYPERBALL", "hidden", "adam_lr"): (
        "Differing assumption: the output change is eta sqrt(1 + f^2 n) for a coherent share f of the unit Adam "
        "update; the engine reads f = Theta(1) (attained alignment, muP's Adam premise), the paper's isotropic ansatz "
        "[th:118-124] f <~ n^-1/2; a 1.4x drift allows f <~ 0.02. "
        "`Assumptions(update_alignment=\"independent\")` states the paper's side and gives n^0. See findings "
        "2026-12-24."),
})

# Unverified external claims: external derivations (P-numbered) and a reader's derivation (not
# papers: no transcribed source, so outside `PAPER_CLAIM_RECORDS` and its source check).


def P16_LR(gamma: Fraction) -> Mono:
    """p16 section 10 (unverified): sign or the exact polar factor after an EMA of memory h = 1 - beta on a noisy
    quadratic with mean gradient ~ D^-1/2 has nondegenerate path laws iff lr / sqrt(h / K) stays bounded above and away
    from 0: lr = Theta(sqrt(h B / D)), B cancelling exactly besides; h ~ (B/D)^gamma gives (B/D)^((1 + gamma)/2)."""
    half = (1 + Fraction(gamma)) / 2
    return Mono.of(batch=half, tokens=-half)


PRO_ANSWER_CLAIMS = {
    # p9 Thm 14: sign of a slow EMA (beta = 1 - 1/K) of zero-force Gaussian noise has a nontrivial limit only at
    # lr ~ K^-1 (fixed B; K^-1/2 is not tight). Engine agrees. A related check, not the theorem: the fuzzer's
    # loss-optimal lr of the undamped sign step with slow memory, beta1 = beta2, on a frozen quadratic with force,
    # measures K^-1.002.
    "P9_SIGN_SLOW_EMA": {"lr_along_steps": Mono.of(tokens=-1)},
    # p11 Thm 5.1, one-step optimal lr for B <= B_max(delta): B^((d+1)/2) for Gaussian noise, an odd update
    # homogeneous of degree d in the gradient, finite second moments and a nonzero first response. d = 1 for SGD,
    # 0 for Adam / Lion (sign) and Muon (polar).
    "P11_ONE_STEP_LR": {update: Mono.of(batch=Fraction(d + 1, 2))
                        for update, d in (("sgd", 1), ("adam", 0), ("lion", 0), ("muon", 0))},
    # p16 section 10 (`P16_LR`), the reference for the accumulated-covariance exponent r = (1 + alpha)/2 at the readout's
    # alpha = gamma: K^-1/2 on a fixed clock (gamma = 0), K^-1 on the slow one (measured K^-1.00, findings
    # 2026-11-04), keyed (readout, gamma).
    "P16_NORMALISED_EMA_LR": {(readout, gamma): P16_LR(gamma) for readout in ("sign", "polar")
                              for gamma in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1))},
    # Reader's derivation, unverified. B ~ T^b with 0 <= b <= 2/3 (alpha is capped at 1 for
    # b > 2/3), so steps ~ T^(1-b), alpha ~ T^(b-2/3), lr ~ 1/steps ~ T^(b-1), wd ~ T^-w; recorded
    # per axis, B and T as separate exponents. w = 0 is the reader's claim. The full theorem (main:1454-1473) admits
    # every w >= 0 only under the literal global A3, which leaves only constant f (papers 9a.1); w = 0 is forced
    # under ball-A3, by an unreviewed argument (§8) that also leaves only vanishing-Delta problems in the class
    # (docs/research/scg_batch.md §5). lr is recorded with the clock it holds at: (1 - beta1, lr).
    "READER_SCG_BATCH_FAMILY": {
        "one_minus_beta1": Mono.of(batch=1, tokens="-2/3"),
        "lr": (Mono.of(batch=1, tokens="-2/3"), Mono.of(batch=1, tokens=-1)),
        "weight_decay": Mono(),
    },
}
KNOWN_DISAGREEMENTS[("P11_ONE_STEP_LR", "batch")] = (
    "Unverified p11 Thm 5.1, measured B^1.008 (SGD), 0.507 (Adam, Lion), 0.518 (Muon) by the fuzzer. The engine "
    "refuses all four: a fixed A has no iso-horizon family (A3), and Lion / Muon's fixed memory is underived."
)

FIXED_MEMORY_ALPHA = (
    "A differing assumption: fixed memory holds 1 - beta1 at O(1), which is the paper's alpha at its BST point B ~ "
    "T^2/3 (constant, asserted in the test) and nowhere else. The paper's constant is an upper-bound choice that is 1 "
    "at the crossover (9a.2), the engine's a fixed clock; neither is derived against the other.")
KNOWN_DISAGREEMENTS.update({
    ("SCG_BATCH", "one_minus_beta1"): (
        "A differing assumption. The engine's slow class puts 1 - beta1 on the run's step clock, B / D; the paper's "
        "alpha is the Theorem's sufficient choice at the Corollary's eps ~ T^-1/3, an upper-bound parameter at fixed "
        "T, not a trajectory match: B T^-2/3 = (B / D) T^1/3 for every batch exponent, so along B ~ T^2/3 the paper's "
        "alpha is constant and the engine's T^-1/3. With the full constants the BST alpha is exactly 1, the "
        "no-momentum cap (`docs/papers/scg_batch.md` 9a.2). Measured (findings 2026-11-05) for EMA-then-sign at B = 1, "
        "with Lion's own bias band: on frozen quadratics the engine's B / D is consistent in its weak-force family "
        "(K^-1.02), and neither clock holds in a fixed problem (~ B^1/2 K^-1/2 at B = 1; T^0.18 on the BST ray, "
        "rejecting the paper's T^0 and T^-2/9 forms and the engine's T^-1/3). The slow sign step reads "
        "a tail on beta2 with a head on beta1, both on the same clock here. Slow Muon and slow `Dual` "
        "execute beta1. p17 "
        "(unverified): the lower-bound question is ill-posed (a minimiser outside the ball gives e(a) = 0 for every a), "
        "so the paper's alpha has no lower-bound support."),
    ("READER_SCG_BATCH_FAMILY", "one_minus_beta1"): (
        "The reader's derivation, not the paper's corollary, with the paper's alpha: a "
        "differing assumption. The engine's slow class puts 1 - beta1 on the run's step clock, B / D; the reader's B "
        "T^-2/3 is the Theorem's sufficient choice at the Corollary's eps ~ T^-1/3, an upper-bound parameter at fixed "
        "T, not a trajectory match: B T^-2/3 = (B / D) T^1/3 for every batch exponent, so along B ~ T^2/3 it is "
        "constant and the engine's T^-1/3. With the full constants the BST alpha is exactly 1, the no-momentum cap "
        "(`docs/papers/scg_batch.md` 9a.2). Measured (findings 2026-11-05) for EMA-then-sign at B = 1, with Lion's own "
        "bias band: on frozen quadratics the engine's B / D is consistent in its weak-force family (K^-1.02), and "
        "neither clock holds in a fixed problem (~ B^1/2 K^-1/2 at B = 1)."),
    ("READER_SCG_BATCH_FAMILY", "lr"): (
        "A differing clock. The reader's lr ~ 1/steps holds at its clock B T^-2/3; the engine's lr has the same power "
        "only at its slow clock B / D, and the engine has no memory class at the reader's clock. There the heuristic "
        "of `docs/research/scg_batch.md` §7 (unreviewed) gives lr ~ (h1 B / D)^1/2 = B D^-5/6 under weak force, not "
        "1/steps; the paper's 1/steps at its clock rests on a fixed force saturating the normalised step (research "
        "M2)."),
    ("SCG_BATCH_QUINTIC_MUON", "fw_stepsize"): (
        "An engine gap (fuzzer finding A10, `docs/research/fuzz_report.md`): default Muon's executed Newton-Schulz quintic is "
        "not monotone, so its fixed-beta stationary response is underived and its decoupled decay Undetermined. Lion's "
        "monotone sign readout derives it and meets the paper's beta ~ 1/K = lr * wd."),
    ("SCG_BATCH_LION", "one_minus_beta1"): FIXED_MEMORY_ALPHA,
    ("SCG_BATCH_QUINTIC_MUON", "one_minus_beta1"): FIXED_MEMORY_ALPHA,
})

# Record fields the engine computes no coefficient for, each with why: compared with nothing, never with a stand-in.
NOT_ENGINE_COEFFICIENTS = {
    ("EMA_SCALING", "model_ema_one_minus_rho"): (
        "the engine has no model-EMA state; a teacher's EMA is parameter-driven, outside the optimizer "
        "calculus"),
    ("AUTOP_BATCH_LION", "one_minus_beta1"): (
        "Lion's momentum clock is an input the user declares (`MemoryClocks`), not an exponent the engine derives"),
    ("AUTOP_TRANSFORMER", "hidden", "adagrad_accumulator"): (
        "the engine has no Adagrad (an undecayed sum of g^2) and so no initial accumulator; eps added to g^2 "
        "(`power=2`) is RMSprop's, recorded separately"),
    ("ADEMAMIX_CLOCKS", "warmup"): (
        "the engine's warmup is an absolute step count (`AdEMAMix.warmup`); that it spans a fixed fraction of the steps "
        "is stated (`ADEMAMIX_CLOCK`), not derived"),
    ("MARS_FIXED_STEPS", "gamma"): (
        "the engine executes the gain gamma beta1 / (1 - beta1) as an O(1) constant (`Corrected.gain`), so gamma ~ "
        "1 - beta1 is stated (`MARS_APPROXIMATE`), not an emitted coefficient"),
    ("SCG_BATCH", "bst_batch"): (
        "the batch is an input axis of the engine's schedule, never an output: it derives the other coefficients at a "
        "stated batch exponent and emits no crossover batch (the paper's BST point BS ~ T^2/3)"),
    ("SCG_BATCH", "sqrt_batch"): (
        "the same: an input axis, and a heuristic baseline of the paper's (matching the optimisation error to a "
        "1/sqrt(T) excess risk [main:1295-1302]) that the engine does not derive"),
    ("ADAFACTOR_BOX", "clip_threshold"): (
        "the engine executes d as the constant `Clipped.d` (1.0) and emits no coefficient for it; it clips "
        "m_hat / sqrt(V) after the group's momentum, where the box clips the unfiltered U_t = G_t / sqrt(V_t) [main:457]"),
    **{("ADAFACTOR_HP", role, "eps2"): (
        "the engine's clamp on RMS(W) is executed in units of RMS(W_1) (`Relative.floor`) and emits no absolute floor; "
        "an absolute 1e-3 binds once RMS(W) falls below it as the model grows (hidden n^-1/2, head n^-1)")
       for role in ("input", "hidden", "output")},
}

# Loop-muP, one tied block looped N times (`docs/papers/loop_mup.md`, §4.2, [s:882-894, s:912]); depth = N, the paper's
# distinct-layer count L fixed. Apart from the branch multiplier no cell carries N ([s:967]).
LOOP_MUP_ONE_BLOCK = {
    **{(name, "multiplier"): Mono.of(depth=-1) for name in ("res_attn", "res_mlp")},
    **{(name, "init_std"): n("-1/2") for name in _COMPLETEP_HIDDEN},
    **{(name, "lr"): n(-1) for name in _COMPLETEP_HIDDEN},
    **{(name, "eps"): n(-1) for name in _COMPLETEP_HIDDEN},
    **{(name, "weight_decay"): n(1) for name in _COMPLETEP_HIDDEN},
    **{(name, "lr"): ONE for name in ("ln_attn", "ln_mlp", *_COMPLETEP_HIDDEN_BIASES)},
}

# Chizat's 2LP block h + (1/(LM)) sum_M v rho(<u, h>_RMS) under GD (`docs/papers/hidden_width.md`, §4.2), in the paper's
# own parameters u, v; width = D, ffn = M.
HIDDEN_WIDTH = {
    ("v", "branch_factor"): Mono.of(depth=-1, ffn=-1),
    ("u", "sgd_lr"): Mono.of(depth=1, ffn=1, width=1),
    ("v", "sgd_lr"): Mono.of(depth=1, ffn=1, width=1),
    ("u", "init_std"): Mono.of(width="1/2"),
    ("v", "init_std"): Mono.of(width="1/2"),     # the critical scale
}
# The inits with M on its own axis (with M ~ D the engine agrees).
for _name in ("u", "v"):
    KNOWN_DISAGREEMENTS[("HIDDEN_WIDTH_FFN", _name, "init_std")] = (
        "Engine looseness, stated: on a separate ffn axis the engine holds W_a, W_b at the per-axis product (n^-1, "
        "ffn^-1) and reports the joint maximum unchecked (`per-axis product kept`, solve._crossed_fans); sigma_u, "
        "sigma_v = Theta(1), sqrt(D) below the paper's critical scale, inside its MLU band. On the tested ray M = D^2 "
        "the engine derives the critical scale (tests/test_depth.py::test_hidden_width_critical_init_on_a_ray)."
    )
    DISAGREEMENT_ENGINE_VALUES[("HIDDEN_WIDTH_FFN", _name, "init_std")] = ONE

# Complete Scion's LMO step sizes (`docs/papers/complete_scion.md`, §4, [a:144]) and its learned stream matrix Z's
# ([a:249]).
def _complete_scion(alpha):
    lr = {"embed": ONE, "hidden": Mono.of(depth=alpha - 1), "unembed": ONE}
    # decay_step is lr * wd: Scion's step contracts each weight by gamma (W -> (1 - gamma) W + gamma lmo)
    return {**{(role, q): value for role, value in lr.items() for q in ("lr", "decay_step")},
            ("Z", "lr"): Mono.of(depth=-1)}


COMPLETE_SCION_ALPHA_HALF = _complete_scion(Fraction(1, 2))
COMPLETE_SCION_ALPHA_ONE = _complete_scion(Fraction(1))
KNOWN_DISAGREEMENTS[("COMPLETE_SCION_ALPHA_HALF", "hidden", "decay_step")] = (
    "The CompleteP decay disagreement: the engine keeps decay the size of the update (lr * wd depth-free), Scion's "
    "contraction follows the lr."
)
DISAGREEMENT_ENGINE_VALUES[("COMPLETE_SCION_ALPHA_HALF", "hidden", "decay_step")] = ONE
# Its LMO factors in width (vocabulary fixed): sign 1 / d_in, spectral sqrt(d_l / d_{l-1}), sign 1 / d_L [a:142].
COMPLETE_SCION_WIDTH = {("embed", "lr"): ONE, ("hidden", "lr"): ONE, ("unembed", "lr"): n(-1)}
# Depth transfer by L-smoothness: no depth correction to AdamW's, Muon's or sign descent's lr
# (`docs/papers/depth_lsmooth.md`).
DEPTH_LSMOOTH_LR = {("hidden", "lr"): Mono()}
# Attention-MLP interaction: hidden lr of SGD and signSGD at alpha = 1/2, 1
# (`docs/papers/attn_mlp_interaction.md`, §4); signSGD's width factor is apart.
ATTN_MLP_INTERACTION_LR = {
    ("alpha_half", "sgd_lr"): ONE, ("alpha_one", "sgd_lr"): Mono.of(depth=1),
    ("alpha_half", "sign_lr"): Mono.of(depth="-1/2"), ("alpha_one", "sign_lr"): ONE,
    ("hidden", "sign_lr_width"): n(-1),
}
# Its proposal: the attention-to-MLP coefficient c_L = Theta(1), decoupled from the residual scale [M:709].
ATTN_MLP_INTERACTION = {("c", "multiplier"): ONE}

# The MoE rows of `table: moe scaling complete` (`docs/papers/moe_dmft.md`, §4.1, [M:711-718]) at the router's
# gamma = 1 ([M:410]): width = n_embd, alpha = alpha_ffn, depth = L. The table has no factor in the expert count.
MOE_DMFT = {
    ("W_router", "init_std"): n(-1), ("W_router", "lr"): n(-1), ("W_router", "eps"): Mono.of(width=-1, depth=-1),
    ("W_up", "init_std"): n("-1/2"), ("W_up", "lr"): n(-1), ("W_up", "eps"): Mono.of(width=-1, depth=-1, alpha=-1),
    ("W_down", "init_std"): Mono.of(width="-1/2", alpha=-1), ("W_down", "lr"): Mono.of(width=-1, alpha=-1),
    ("W_down", "eps"): Mono.of(width=-1, depth=-1, alpha=-2),
    ("routed", "multiplier"): Mono.of(experts=-1),      # 1 / n_act at fixed sparsity [M:290]
}
_MOE_DMFT_EXPERT_EPS = (
    "Unsupported column, suspected paper error: no eps derivation is given (the derivation replaces Adam by SignGD, the "
    "experiments use eps = 1e-12). The gradient of the paper's model falls as 1/n_exp (its 1/n_act at fixed "
    "sparsity), and the down weight's has no factor in alpha (`docs/papers/moe_dmft.md` 9a item 5)."
)
for _name in ("W_up", "W_down"):
    KNOWN_DISAGREEMENTS[("MOE_DMFT", _name, "eps")] = _MOE_DMFT_EXPERT_EPS
KNOWN_DISAGREEMENTS[("MOE_DMFT", "W_router", "eps")] = (
    "The same unsupported column (no n_exp^-1), and a differing convention: the engine sizes the router's eps at its "
    "init gradient; the trained one would give n^0 alpha^0 n_exp^-1 L^-1 (findings 2026-12-22)."
)
DISAGREEMENT_ENGINE_VALUES.update({
    ("MOE_DMFT", "W_router", "eps"): Mono.of(width="-1/2", depth=-1, alpha="-1/2", experts=-1),
    ("MOE_DMFT", "W_up", "eps"): Mono.of(width=-1, depth=-1, alpha=-1, experts=-1),
    ("MOE_DMFT", "W_down", "eps"): Mono.of(width=-1, depth=-1, experts=-1),
})

# Hayou and Liu (`docs/papers/embedding_lr.md`, §4): their Large Vocabulary Parametrization under Adam, `tab:params`
# ([e:16, e:18]), and, for m >> d, the gauge-invariant form of their sqrt(d) rule ([t:131]): each layer's lr over its
# init std, embedding over output. Their fixed-m check misstates sigma_W ([t:91], 9a item 3) and is not recorded.
EMBEDDING_LVP = {
    ("embed", "init_std"): n("-1/2"), ("embed", "adam_lr"): n("-1/2"),
    ("output", "init_std"): n("-1/2"), ("output", "adam_lr"): n(-1),
    ("hidden", "init_std"): n("-1/2"), ("hidden", "adam_lr"): n(-1),
    ("embed_over_output", "relative_adam_lr"): n("1/2"),
}
for _quantity in ("init_std", "adam_lr"):
    KNOWN_DISAGREEMENTS[("EMBEDDING_LVP", "embed", _quantity)] = (
        "A differing assumption: LVP is the engine's rule times a d^-1/2 embedding multiplier (embedding activations "
        "and logits Theta(d^-1/2)), not an Adam abc partner; the two compute the same function only where a norm "
        "reads the embedding alone (stated as a d^-1/2 logit scale and folded into the embedding by hand, "
        "the engine's rules are LVP: tests/test_mlp_width.py::test_lvp_is_the_engine_rule_at_a_stated_logit_scale). Their lr over init std agrees."
    )
    DISAGREEMENT_ENGINE_VALUES[("EMBEDDING_LVP", "embed", _quantity)] = ONE

# Wu et al., ResNet corollary (`docs/papers/multipath_transfer.md`, §5, [m:2207]): the one SGD lr for multiplier-free
# branch weights of variance 1 / (K n) ([m:2011]), K residual blocks.
MULTIPATH_RESNET = {("branch", "sgd_lr"): Mono.of(depth="-3/2")}
KNOWN_DISAGREEMENTS[("MULTIPATH_RESNET", "branch", "sgd_lr")] = (
    "Paper error: the proof carries the sequential overlap count over to residual blocks by a corollary that bounds "
    "only the mean propagation. Under the paper's own model the law is K^-1, as the engine and Depth-muP have it "
    "(`docs/papers/multipath_transfer.md` 9a item 1)."
)
DISAGREEMENT_ENGINE_VALUES[("MULTIPATH_RESNET", "branch", "sgd_lr")] = Mono.of(depth=-1)


# Gated DeltaNet, width d at fixed heads (`docs/papers/gdn_feature.md`, §4, `tab:gdn_formulation` [p:618-620],
# `tab:gdn_sgd_formulation` [p:461-462]); n = d. The AdamW table puts W_alpha, W_beta among the hidden weights.
_GDN_HIDDEN = ("W_q", "W_k", "W_v", "W_alpha", "W_beta")
GDN_FEATURE_ADAM = {
    **{(name, "multiplier"): ONE for name in (*_GDN_HIDDEN, "a_log", "b")},
    **{(name, "init_std"): n("-1/2") for name in _GDN_HIDDEN},
    **{(name, "lr"): n(-1) for name in _GDN_HIDDEN},
    **{(name, "lr"): ONE for name in ("a_log", "b")},
}
GDN_FEATURE_SGD = {
    **{(name, "multiplier"): ONE for name in (*_GDN_HIDDEN, "a_log", "b")},
    **{(name, "lr"): ONE for name in ("W_q", "W_k", "W_v")},
    **{(name, "lr"): n("-1/2") for name in ("W_alpha", "W_beta")},
    **{(name, "lr"): n("1/2") for name in ("a_log", "b")},
}
for _name in ("W_alpha", "W_beta"):
    KNOWN_DISAGREEMENTS[("GDN_FEATURE_ADAM", _name, "init_std")] = (
        "Differing assumption: the paper sizes the gate gradient at init (CLT, [p:376]); once trained-aligned it is "
        "Theta(1) and a hidden-class n^-1/2 init makes W_alpha^T dL/dz_alpha sqrt(n) too large. The engine's "
        "readout-like n^-1 follows (two derivations, `docs/papers/gdn_feature.md` 9b)."
    )
    DISAGREEMENT_ENGINE_VALUES[("GDN_FEATURE_ADAM", _name, "init_std")] = n(-1)
for _name, _engine in (("W_alpha", n(-1)), ("W_beta", n(-1)), ("a_log", ONE), ("b", ONE)):
    KNOWN_DISAGREEMENTS[("GDN_FEATURE_SGD", _name, "lr")] = (
        "Differing assumption: the same init-gradient against trained-aligned-gradient reading as the gate init "
        "(`docs/papers/gdn_feature.md` 9b)."
    )
    DISAGREEMENT_ENGINE_VALUES[("GDN_FEATURE_SGD", _name, "lr")] = _engine


PAPER_CLAIM_RECORDS = {
    name: globals()[name] for name in (
        "TP5_TABLE3", "COMPLETE_D_P_EPS", "COMPLETEP_ALPHA_HALF", "COMPLETEP_ALPHA_ONE",
        "COMPLETEP_BRANCH_SCALE", "COMPLETEP_BRANCH_BIAS", "U_MUP", "MUON_SPECTRAL", "COMPLETE_D_P_TRANSFORMER",
        "COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF", "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE", "COMPLETE_D_P_REST_WD_ALPHA_HALF",
        "COMPLETE_D_P_REST_WD_ALPHA_ONE", "COMPLETE_D_P_SCHEDULE", "SCG_BATCH",
        "POWER_LINES_ADAMW", "MUP_MOE_ROUTER_FIXED",
        "COMPLETE_MUE_ROUTER", "MSSP_ROUTER_REGIME_I", "MSSP_ROUTER_REGIME_III",
        "DEPTH_COHERENCE_CLAIMS", "ATTENTION_LOGIT_SCALE", "ATTENTION_LOGIT_SCALE_HEADS",
        "MOONLIGHT_MUON", "JORDAN_MUON", "SPECTRAL_PZN", "MODULA_LINEAR", "NGPT_SCALARS",
        "ADAM_MINI_OVER_ADAMW", "ADAMUON_LR", "NORMUON_LR", "LAMB_BATCH", "LARS_BATCH", "ADEMAMIX_CLOCKS",
        "MARS_FIXED_STEPS", "ADAFACTOR_HP", "ADAFACTOR_BOX", "GRAFTING_LR", "QIU_DEPTH", "PROPER_WD",
        "KOSSON_INDEPENDENT", "KOSSON_SUGGESTED", "SMALL_BATCH", "ADAPTIVE_SDES", "SPECTRAL_OPTIMIZERS",
        "BATCH_OPTIMIZER_SDE", "BATCH_OPTIMIZER_FW", "OPTIM_SCALING_LAWS", "OPTIM_SCALING_LAWS_SGD",
        "LOGTIME_SCHEDULES", "EMA_SCALING", "EMA_SCALING_SGD", "HYPERBALL",
        "AUTOP_BATCH_ADAM", "AUTOP_BATCH_LION", "AUTOP_BATCH_MUON", "AUTOP_BATCH_LAMB", "AUTOP_BATCH_LARS",
        "AUTOP_BATCH_SGDM", "AUTOP_MLP_ADAM",
        "AUTOP_TRANSFORMER", "AUTOP_HEADS", "AUTOP_ATTENTION", "AUTOP_MOE_SOFT", "AUTOP_DEPTH", "AUTOP_STEPS",
        "LOOP_MUP_ONE_BLOCK", "HIDDEN_WIDTH", "COMPLETE_SCION_ALPHA_HALF", "COMPLETE_SCION_ALPHA_ONE", "MOE_DMFT",
        "EMBEDDING_LVP", "MULTIPATH_RESNET",
        "COMPLETE_SCION_WIDTH", "DEPTH_LSMOOTH_LR", "ATTN_MLP_INTERACTION_LR", "ATTN_MLP_INTERACTION",
        "GDN_FEATURE_ADAM", "GDN_FEATURE_SGD",
    )
}
PAPER_CLAIM_RECORDS.update({f"QIU_{name}": claims for name, claims in QIU_WIDTH.items()})


class Number(NamedTuple):
    """A bind value the paper states: the right-hand side of the unique `term` `lhs=rhs` in the anchored excerpt, or the
    last field of a printed `name value` row."""
    file: str
    lines: str
    term: str


class Source(NamedTuple):
    file: str  # the paper transcription holding the excerpt
    lines: str  # `prefix:N` or `prefix:first-last`, the `% [prefix:N]` anchors of its TeX lines
    cell: int | None = None  # the `&`-separated column of the joined lines
    variance: bool = False  # the excerpt states a variance, the record a standard deviation
    term: str | None = None  # the value-bearing expression inside the cell
    bind: tuple[tuple[str, str | Fraction | Number | Mono | None], ...] = ()  # symbol -> axis, None, number or Mono


class Quote(NamedTuple):
    """A categorical claim argued in prose: `text` occurs in the anchored excerpt and names the category."""
    file: str
    lines: str
    text: str


_CP = "docs/papers/completep.md"
_CDP = "docs/papers/complete_d_p.md"
_TP5 = "docs/papers/tp5.md"
_UMUP = "docs/papers/u_mup.md"
_MOE = "docs/papers/mup_moe.md"
_MUE = "docs/papers/complete_mue.md"
_MSSP = "docs/papers/moe_mss.md"
_TP6 = "docs/papers/tp6.md"
_SCION = "docs/papers/scion.md"
_MS = "docs/papers/muon_scalable.md"
_SPEC = "docs/papers/spectral.md"
_MODULA = "docs/papers/modular_norm.md"
_NGPT = "docs/papers/ngpt.md"
_PL = "docs/papers/power_lines.md"
_DEPTHWISE = "docs/papers/depthwise.md"
_YAO = "docs/papers/infinite_depth_dynamics.md"
_MHL = "docs/papers/multihead_limits.md"
_DIT = "docs/papers/dit_mup.md"
_ADAM_MINI = "docs/papers/adam_mini.md"
_ADAMUON = "docs/papers/adamuon.md"
_NORMUON = "docs/papers/normuon.md"
_LAMB = "docs/papers/lamb.md"
_LARS = "docs/papers/lars.md"
_ADEMAMIX = "docs/papers/ademamix.md"
_MARS = "docs/papers/mars.md"
_ADAFACTOR = "docs/papers/adafactor.md"
_SCG = "docs/papers/scg_batch.md"
_PRECOND = "docs/papers/precond_transfer.md"
_PROPER_WD = "docs/papers/proper_wd.md"
_KOSSON = "docs/papers/wd_vs_mup.md"
_SMALL_BATCH = "docs/papers/small_batch.md"
_SDES = "docs/papers/adaptive_sdes.md"
_SPECTRAL_OPT = "docs/papers/spectral_optimizers.md"
_BATCH_OPT = "docs/papers/batch_optimizer.md"
_SCALING_LAWS = "docs/papers/optim_scaling_laws.md"
_LOGTIME = "docs/papers/logtime_schedules.md"
_EMA = "docs/papers/ema_scaling.md"
_HYPERBALL = "docs/papers/hyperball.md"
_AUTOP = "docs/papers/autop.md"
_LOOP = "docs/papers/loop_mup.md"
_HIDDEN = "docs/papers/hidden_width.md"
_LSMOOTH = "docs/papers/depth_lsmooth.md"
_CSCION = "docs/papers/complete_scion.md"
_MOE_DMFT = "docs/papers/moe_dmft.md"
_EMBEDDING = "docs/papers/embedding_lr.md"
_MULTIPATH = "docs/papers/multipath_transfer.md"
_GDN = "docs/papers/gdn_feature.md"

# CompleteP Table 1 rows (three TeX lines each, first line given); cell 3 is the alpha column.
_CP_ROWS = {
    "emb_init": 183, "emb_lr": 186, "preln_init": 190, "preln_lr": 193, "hidden_init": 197, "hidden_lr": 200,
    "bias_lr": 203, "hidden_wd": 206, "branch": 210, "final_init": 217, "final_lr": 220, "unemb_init": 224,
    "unemb_lr": 227, "unemb_fwd": 230, "block_eps": 234, "emb_unemb_eps": 237,
}
# Complete(d)P table lines; cell 2 is mu-P, 3 Complete(d)P, 4 the batch/token factor.
_CDP_ROWS = {
    "emb_init": 33, "hidden_init": 34, "unemb_init": 37, "emb_lr": 40, "hidden_lr": 41, "norm_lr": 42,
    "unemb_ln_lr": 43, "unemb_lr": 44, "hidden_eps": 47, "qk_eps": 48, "emb_eps": 49, "out_eps": 50, "wd": 53,
    "wd_unemb": 54, "wd_rest": 55,
    "beta1": 58, "beta2": 59, "steps": 61,
}
# TP5 Table 3 rows and the column of each role in them.
_TP5_ROWS = {"init": "tex:449-450", "sgd": "tex:451-452", "adam": "tex:453-454"}
_TP5_COLUMNS = {
    "init": {"input": 1, "bias": 1, "output": 3, "hidden": 6},
    "sgd": {"input": 1, "bias": 1, "output": 4, "hidden": 7},
    "adam": {"input": 1, "bias": 1, "output": 3, "hidden": 6},
}
_UMUP_ROWS = {"mult": "s4:52-53", "lr": "s4:56-57"}
_MSSP_ROWS = {"init": "main:692-693", "sgd": "main:695-696", "adam": "main:698-699", "eps": "main:701-702"}
_ETA = ((r"\eta", None),)  # the global learning rate of u-muP's and Depth-muP's tables
_KOSSON_SYMBOLS = _ETA + ((r"\lambda", None), ("m", "width"))
# Each spectral-optimizer field: its excerpt line and the value on it, in n_l and n_{l-1}.
_SPECTRAL_OPT_TERMS = {
    "adam_lr": ("P:411", r"\frac{1}{n_{l-1}}"),
    "adam_eps": ("P:531", r"\frac{1}{n_l}"),
    "weight_decay": ("P:534", "$n_{l-1}$"),
    "shampoo_lr": ("P:421", r"\sqrt{ \frac{n_l}{n_{l-1}} }"),
    "shampoo_eps": ("P:721", r"\Theta(1)"),
    "muon_lr": ("P:1201", r"\sqrt{\frac{n_l}{n_{l-1}}}"),
    "lamb_lr": ("P:416", r"\Theta \left( 1 \right)"),
}
_SPECTRAL_OPT_SYMBOLS = ((r"\Theta(1)", None), (r"\Theta", None))


def _muon_batch_sources(line, lr, beta1):
    """Muon's (lr, momentum, lambda) rule line of the batch-optimizer paper, `lr` and `beta1` its value-bearing
    terms."""
    bind = ((r"\eta_{\rm M}", None), (r"\lambda_{\rm M}", None), (r"\kappa", "batch"))
    return {"lr": Source(_BATCH_OPT, line, term=lr, bind=bind),
            "one_minus_beta1": beta1,
            "weight_decay": Source(_BATCH_OPT, line, term=r"\lambda_{\rm M}^{(\kappa)}=\lambda_{\rm M}", bind=bind)}


def _loop_mup_sources():
    bind = (("m_n", "width"), ("m_L", None), (r"\alpha_L", Fraction(1, 2)), ("N", "depth"),
            *((symbol, None) for symbol in ("a", r"\eta", r"\sigma", r"\omega", r"\epsilon_{\mathrm{opt}}")))

    def cell(line, variance=False):
        return Source(_LOOP, f"s:{line}", 2, variance, bind=bind)  # column 2: the looped recipe

    sources = {(name, "multiplier"): Source(_LOOP, "s:912", term="a/N", bind=bind) for name in ("res_attn", "res_mlp")}
    for name in _COMPLETEP_HIDDEN:
        sources.update({(name, "init_std"): cell(883, True), (name, "lr"): cell(884), (name, "eps"): cell(894),
                        (name, "weight_decay"): cell(886)})
    sources.update({(name, "lr"): cell(882) for name in ("ln_attn", "ln_mlp")})
    sources.update({(name, "lr"): cell(885) for name in _COMPLETEP_HIDDEN_BIASES})
    return sources


def _hidden_width_sources():
    bind = (("L", "depth"), ("M", "ffn"), ("D", "width"), (r"\eta_{u}", None), (r"\eta_{v}", None))

    def term(line, text):
        return Source(_HIDDEN, f"m:{line}", term=text, bind=bind)

    return {
        ("v", "branch_factor"): term(488, r"\frac{1}{LM}"),
        ("u", "sgd_lr"): term(505, r"\eta_{u} LMD"),
        ("v", "sgd_lr"): term(505, r"\eta_{v} LMD"),
        ("u", "init_std"): term(539, r"\sqrt{D}"),
        ("v", "init_std"): term(603, r"\sqrt{D}"),
    }


def _complete_scion_sources(alpha):
    bind = ((r"\alpha", alpha), (r"\gamma_{\text{base}}", None))
    sources = {(role, "lr"): Source(_CSCION, "a:144", cell, bind=bind)
               for role, cell in (("embed", 1), ("hidden", 3), ("unembed", 5))}
    sources.update({(role, "decay_step"): source for (role, _), source in sources.items()})
    sources[("Z", "lr")] = Source(_CSCION, "a:249", term="L^{-1}", bind=bind)
    return sources


def _complete_scion_width_sources():
    def lmo(cell, term, *bind):
        return Source(_CSCION, "a:142", cell, term=term, bind=bind)

    return {
        ("embed", "lr"): lmo(1, r"\frac{1}{d_{\text{in}}}", (r"d_{\text{in}}", None)),
        ("hidden", "lr"): lmo(3, r"\sqrt{\frac{d_\ell}{d_{\ell -1}}}", (r"d_\ell", "width"),
                              (r"d_{\ell -1}", "width")),
        ("unembed", "lr"): lmo(5, r"\frac{1}{d_L}", (r"d_L", "width")),
    }


def _attn_sources():
    doc = "docs/papers/attn_mlp_interaction.md"

    def rate(lines, term, *bind):
        return Source(doc, lines, term=term, bind=((r"\eta_c", None), ("L", "depth"), *bind))

    return {
        ("alpha_half", "sgd_lr"): rate("M:485", r"\eta_L=\eta_c"),
        ("alpha_one", "sgd_lr"): rate("M:486", r"\eta_L=\eta_cL"),
        **{(name, "sign_lr"): rate("A:134", r"\eta_L=\eta_cL^{\alpha-1}", (r"\alpha", alpha))
           for name, alpha in (("alpha_half", Fraction(1, 2)), ("alpha_one", Fraction(1)))},
        ("hidden", "sign_lr_width"): rate("A:144", "1/n", ("n", "width")),
    }


def _moe_dmft_sources():
    bind = ((r"n_{\operatorname{embd}}", "width"), (r"\alpha_{\operatorname{ffn}}", "alpha"),
            (r"\gamma", Number(_MOE_DMFT, "M:410", r"with $\gamma=1")))
    sources = {}
    for name, lines in (("W_router", "M:711"), ("W_up", "M:715-716"), ("W_down", "M:718")):
        sources.update({(name, quantity): Source(_MOE_DMFT, lines, column, bind=bind)
                        for quantity, column in (("init_std", 2), ("lr", 3), ("eps", 4))})
    # the router's init cell also states the range of gamma
    sources[("W_router", "init_std")] = Source(
        _MOE_DMFT, "M:711", 2, term=r"n_{\operatorname{embd}}^{-\gamma}", bind=bind)
    sources[("routed", "multiplier")] = Source(
        _MOE_DMFT, "M:290", term=r"\frac{1}{n_{\operatorname{act}}}", bind=((r"n_{\operatorname{act}}", "experts"),))
    return sources


def _embedding_lvp_sources():
    bind = ((r"\eta", None), (r"\sigma_E", None), (r"\sigma_W", None))
    sources = {}
    for quantity, line, columns in (("init_std", "e:16", (2, 3, 4)), ("adam_lr", "e:18", (1, 2, 3))):
        sources.update({(role, quantity): Source(_EMBEDDING, line, column, quantity == "init_std", bind=bind)
                        for role, column in zip(("embed", "output", "hidden"), columns)})
    sources[("embed_over_output", "relative_adam_lr")] = Source(
        _EMBEDDING, "t:131", term=r"\frac{\sigma_E}{\sigma_W} \sqrt{d}", bind=bind)
    return sources


def _gdn_sources(record):
    bind = ((r"n_{\ell-1}", "width"),)
    adam = record == "GDN_FEATURE_ADAM"
    lines = {"multiplier": "p:619" if adam else "p:461", "init_std": "p:618", "lr": "p:620" if adam else "p:462"}
    sources = {}
    for name, quantity in globals()[record]:
        scalar = name in ("a_log", "b")
        if adam:
            column, term = (4 if scalar else 3), None
        else:
            gate = name in ("W_alpha", "W_beta")
            column, term = (5 if scalar else 4 if gate else 3), None
            if quantity == "lr" and (scalar or gate):  # the cell also prints muP's original factor
                term = r"\sqrt{n_{\ell-1}}" if scalar else r"\frac{1}{\sqrt{n_{\ell-1}}}"
        sources[(name, quantity)] = Source(_GDN, lines[quantity], column, quantity == "init_std", term, bind)
    return sources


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
        ("ln_attn0", "weight_decay"): _cdp("wd_rest", 2), ("unembed", "weight_decay"): _cdp("wd_unemb", 2),
    }
    for name in ("W_q0", "W_o0", "W_down0"):
        sources[(name, "adam_lr")] = _cdp("hidden_lr", 2)
        sources[(name, "adam_eps")] = _cdp("hidden_eps", 2)
    return sources


def _complete_d_p_vector_eps_sources(alpha):
    bind = ((r"\alpha", alpha),)
    rows = {name: "hidden_eps" for name in _HIDDEN_VECTORS}
    rows.update({"q_norm": "qk_eps", "k_norm": "qk_eps", "ln_f": "out_eps"})
    return {(name, "eps"): Source(_CDP, f"tab:{_CDP_ROWS[row]}", 3, bind=bind) for name, row in rows.items()}


def _mssp_sources(column, bind, init_term=None):
    # bind maps M and L onto recorded axes.
    return {
        quantity: Source(_MSSP, _MSSP_ROWS[row], column, term=term, bind=bind)
        for quantity, row, term in (
            ("init_std", "init", init_term), ("sgd_lr", "sgd", None), ("adam_lr", "adam", None), ("adam_eps", "eps", None))
    }


_TAU_FIT = ((r"\ctepoch", None), (r"\mtepoch", Number(_PL, "app:204", r"\mtepoch=-0.527")))  # Power Lines' fit
# Fans per role: (fan-out, fan-in) as axis or constant. A bias is a weight from a width-1 input (TP5 [tex:434], spectral
# [bias:6]); an input weight reads a finite input dimension (TP5 [tex:438]).
_FANS = {"input": ("width", None), "hidden": ("width", "width"), "output": (None, "width"), "bias": ("width", None)}


def _fans(role, out, inn):
    return tuple(zip((out, inn), _FANS[role]))


_NGPT_SCALE = (("d_{model}", "width"),)
_NGPT_TERMS = {
    ("alpha", "init"): Source(_NGPT, "tex:294", term="1/n_{layers}", bind=(("n_{layers}", "depth"),)),
    ("alpha", "scale"): Source(_NGPT, "tex:294", term=r"\bm{\alpha}_{\text{A},scale}=1/\sqrt{d_{model}}", bind=_NGPT_SCALE),
    ("s_qk", "init"): Source(_NGPT, "tex:295", term=r"\vs_{qk,init}=1"),
    ("s_qk", "scale"): Source(_NGPT, "tex:295", term=r"\vs_{qk,scale}=1/\sqrt{d_{model}}", bind=_NGPT_SCALE),
    ("s_z", "init"): Source(_NGPT, "tex:297", term=r"\vs_{z,init}=1"),
    ("s_z", "scale"): Source(_NGPT, "tex:297", term=r"\vs_{z,scale}=1/\sqrt{d_{model}}", bind=_NGPT_SCALE),
}


# `tab:mup-eps` cell of each record (1 Shampoo, 2 SOAP, 3 Muon; column 2 at e = 0 is Adam) and its (e_L, e_R).
_QIU_COLUMNS = {
    "ADAM": (2, 0, 0), "MUON": (3, 0, 0), "SHAMPOO_QUARTER": (1, "1/4", "1/4"), "SHAMPOO_HALF": (1, "1/2", "1/2"),
    "SOAP_BOTH": (2, 1, 1), "SOAP_LEFT": (2, 1, 0), "SHAMPOO_QUARTER_BLOCKED": (1, "1/4", "1/4"),
    "SHAMPOO_HALF_BLOCKED": (1, "1/2", "1/2"), "SOAP_BOTH_BLOCKED": (2, 1, 1),
}
_QIU_ROWS = {"lr": "L:760-765", "eps": "L:766-771"}
_B_OUT, _B_IN, _N_BLK = r"b_\mathrm{out}", r"b_\mathrm{in}", r"n_{\mathrm{blk}}"


def _qiu_source(name, quantity, symbols):
    column, e_left, e_right = _QIU_COLUMNS[name]
    return Source(_PRECOND, _QIU_ROWS[quantity], column,
                  bind=symbols + (("e_L", Fraction(e_left)), ("e_R", Fraction(e_right))))


def _qiu_width_symbols(role, blocked):
    """The table's symbols at `role`'s fans; blocks equal the fans unless `blocked` (size 1, n_blk = d_in d_out)."""
    fans = _fans(role, r"\dout", r"\din")
    out, inn = (axis for _, axis in fans)
    blocks = ((_B_OUT, None), (_B_IN, None), (_N_BLK, Mono.of(width=[out, inn].count("width")))) if blocked else (
        (_B_OUT, out), (_B_IN, inn), (_N_BLK, None))
    return fans + blocks + (("L", None),)


_QIU_DEPTH_SYMBOLS = tuple((symbol, None) for symbol in (r"\dout", r"\din", _B_OUT, _B_IN, _N_BLK)) + (("L", "depth"),)

# AutoP's symbols: B the batch, n the width, E the experts, L the depth, T the steps.
_AUTOP_B, _AUTOP_N, _AUTOP_E, _AUTOP_L = ((("B", "batch"),), (("n", "width"),), (("E", "experts"),), (("L", "depth"),))
_AUTOP_T = (("T", _STEPS),)
# The quick start's printed rows [RM:83-91], (role, quantity) -> (anchor, row).
_AUTOP_ROWS = {
    ("input", "init_std"): ("RM:83", "init:W0    +0"), ("hidden", "init_std"): ("RM:84", "init:W1    -0.5"),
    ("output", "init_std"): ("RM:85", "init:w     -1"), ("input", "adam_eps"): ("RM:86", "hp:eps/W0  -1"),
    ("hidden", "adam_eps"): ("RM:87", "hp:eps/W1  -1"), ("output", "adam_eps"): ("RM:88", "hp:eps/w   +0"),
    ("input", "adam_lr"): ("RM:89", "hp:lr/W0   +0"), ("hidden", "adam_lr"): ("RM:90", "hp:lr/W1   -1"),
    ("output", "adam_lr"): ("RM:91", "hp:lr/w    -1"),
}

# Every record field has evidence: a Source whose excerpt states its exponents, or, for a categorical claim argued in
# prose, a Quote; the paper-reference test checks both.
PAPER_CLAIM_EVIDENCE = {
    "LOOP_MUP_ONE_BLOCK": _loop_mup_sources(),
    "HIDDEN_WIDTH": _hidden_width_sources(),
    "COMPLETE_SCION_ALPHA_HALF": _complete_scion_sources(Fraction(1, 2)),
    "COMPLETE_SCION_ALPHA_ONE": _complete_scion_sources(Fraction(1)),
    "MOE_DMFT": _moe_dmft_sources(),
    "COMPLETE_SCION_WIDTH": _complete_scion_width_sources(),
    # lr = |grad|_* / L [m:312] with a depth-free smoothness constant L, if the dual gradient norm is depth-free too
    "DEPTH_LSMOOTH_LR": {("hidden", "lr"): Source(
        _LSMOOTH, "m:96-100", term="without an additional", bind=(("without an additional", None),))},
    "ATTN_MLP_INTERACTION_LR": _attn_sources(),
    "ATTN_MLP_INTERACTION": {("c", "multiplier"): Source(
        "docs/papers/attn_mlp_interaction.md", "M:709", term=r"c_L=\Theta(1)", bind=((r"\Theta(1)", None),))},
    "EMBEDDING_LVP": _embedding_lvp_sources(),
    "GDN_FEATURE_ADAM": _gdn_sources("GDN_FEATURE_ADAM"),
    "GDN_FEATURE_SGD": _gdn_sources("GDN_FEATURE_SGD"),
    "MULTIPATH_RESNET": {("branch", "sgd_lr"): Source(_MULTIPATH, "m:2207", term="K^{-3/2}", bind=(("K", "depth"),))},
    **{f"QIU_{name}": {
        field: _qiu_source(name, field[1], _qiu_width_symbols(field[0], name.endswith("_BLOCKED")))
        for field in claims} for name, claims in QIU_WIDTH.items() if name != "SGD"},
    "QIU_SGD": {(role, "lr"): Source(_PRECOND, "L:830", term=r"\tfrac{\dout}{\din}",
                                     bind=_fans(role, r"\dout", r"\din"))
                for role, _ in QIU_WIDTH["SGD"]},
    "QIU_DEPTH": {field: _qiu_source(field[0], field[1], _QIU_DEPTH_SYMBOLS) for field in QIU_DEPTH},
    "TP5_TABLE3": {
        (role, quantity): Source(_TP5, _TP5_ROWS[row], column, variance=row == "init",
                                 bind=((r"\fanin", None),) if row == "init" and role in ("input", "bias") else ())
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
    "COMPLETEP_BRANCH_BIAS": {
        ("branch", "multiplier"): Source(_CP, "app:110", term=r"\frac{1}{L^{\alpha}}",
                                         bind=((r"\alpha", Fraction(1)),)),
        ("bias", "init_std"): Source(_CP, "app:112", variance=True, term=r"\mathbf I", bind=((r"\mathbf I", None),)),
        ("bias", "update"): Source(_CP, "app:114", term=r"L^{\alpha - 1}", bind=((r"\alpha", Fraction(1)),)),
    },
    "U_MUP": {
        (role, quantity): Source(_UMUP, _UMUP_ROWS[row], column, bind=_ETA)
        for role, column in (("input", 2), ("hidden", 3), ("output", 4))
        for quantity, row in (("multiplier", "mult"), ("unit_adam_lr", "lr"))
    },
    # Scion's LMO row: cell 1 the image-domain first layer, 2 hidden, 3 the spectral last layer.
    "MUON_SPECTRAL": {
        (role, "muon_lr"): Source(_SCION, "Method:121-127", cell, term=term,
                                  bind=_fans(role, r"d_\mathrm{out}", r"d_\mathrm{in}"))
        for role, cell, term in (
            ("input", 1, r"\max(1,\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}})"),
            ("hidden", 2, r"\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}}"),
            ("output", 3, r"\sqrt{\nicefrac{d_\mathrm{out}}{d_\mathrm{in}}}"))
    },
    "MOONLIGHT_MUON": {
        ("hidden", "muon_lr"): Source(_MS, "2:80", term=r"\sqrt{\max(A,B)}", bind=(("A", "width"), ("B", "width"))),
    },
    "JORDAN_MUON": {
        ("hidden", "muon_lr"): Source(_MS, "2:68", term=r"\sqrt{\max(1, A/B)}", bind=(("A", "width"), ("B", "width"))),
    },
    "SPECTRAL_PZN": {
        (role, quantity): Source(_SPEC, lines, term=term,
                                 bind=_fans(role, r"\width_\ell", r"\width_{\ell-1}") + ((r"\width_{\ell}", _FANS[role][0]),))
        for role in _FANS
        for quantity, lines, term in (("init_std", "impl:16-21", None),
                                      ("sgd_lr", "impl:25", r"\frac{\width_{\ell}}{\width_{\ell-1}}"))
    },
    "MODULA_LINEAR": {
        (role, "muon_lr"): Source(_MODULA, "atomics:7", 1, term=r"\sqrt{\frac{d_\out}{d_\inn}}",
                                  bind=_fans(role, r"d_\out", r"d_\inn"))
        for role in ("hidden", "output")
    },
    "NGPT_SCALARS": _NGPT_TERMS,
    "COMPLETE_D_P_TRANSFORMER": {
        **_complete_d_p_transformer_sources(),
        # QK norms: no mu-P cell (NA); the depth-only Complete(d)P cell, read at fixed m_L (alpha then does not matter)
        ("q_norm0", "adam_eps"): Source(_CDP, "tab:48", 3, bind=(("m_L", None), (r"\alpha", Fraction(1)))),
    },
    "COMPLETE_D_P_VECTOR_EPS_ALPHA_HALF": _complete_d_p_vector_eps_sources(Fraction(1, 2)),
    "COMPLETE_D_P_VECTOR_EPS_ALPHA_ONE": _complete_d_p_vector_eps_sources(Fraction(1)),
    **{f"COMPLETE_D_P_REST_WD_ALPHA_{label}": {
        ("ln_attn", "weight_decay"): Source(_CDP, f"tab:{_CDP_ROWS['wd_rest']}", 3, bind=((r"\alpha", alpha),))}
       for label, alpha in (("HALF", Fraction(1, 2)), ("ONE", Fraction(1)))},
    "COMPLETE_D_P_SCHEDULE": {
        "lr": _cdp("emb_lr", 4),
        "weight_decay": _cdp("wd", 4),
        "one_minus_beta1": _cdp("beta1", 3),
        "one_minus_beta2": _cdp("beta2", 3),
        "eps": _cdp("hidden_eps", 4),
        "steps": _cdp("steps", None, term=r"\frac{\mDD}{\mBB}"),
    },
    "SCG_BATCH": {
        "fw_stepsize": Source(_SCG, "main:351", term=r"\frac{1}{K}", bind=(("K", _STEPS),)),
        # mu, rho, sigma_*, L are measured constants; S is fixed
        "one_minus_beta1": Source(
            _SCG, "main:357", term=r"\frac{\mu^2BS}{\rho^2\sigma_\star^2}\cdot \left(\frac{L\rho^2\sigma_\star^2}{\mu^4T}\right)^{2/3}",
            bind=((r"\mu", None), (r"\rho", None), (r"\sigma_\star", None), ("L", None), ("S", None), ("B", "batch"),
                  ("T", "tokens"))),
        "bst_batch": Source(_SCG, "main:365", term="T^{2/3}", bind=(("T", "tokens"),)),
        "sqrt_batch": Source(_SCG, "main:1301", term=r"\frac{\sqrt{T_1}}{\sqrt{T_0}}",
                             bind=(("T_1", "tokens"), ("T_0", None))),
    },
    # tau_opt = c_tau TPP^m_tau with TPP = D / N; lambda_opt = B TPP^-m_tau / (c_tau eta D), read at fixed N, B and eta.
    "POWER_LINES_ADAMW": {
        "timescale_tpp": Source(_PL, "lam:130", term=r"\ctepoch \cdot \tpp^{\mtepoch}",
                                bind=_TAU_FIT + ((r"\tpp", Mono.of(tokens=1, parameters=-1)),)),
        "weight_decay_at_fixed_n_b_eta": Source(
            _PL, "lam:145", term=r"\frac{B \cdot \tpp^{-\mtepoch}}{\ctepoch \cdot \eta \cdot D}",
            bind=_TAU_FIT + ((r"\tpp", Mono.of(tokens=1)), ("B", None), (r"\eta", None), ("D", "tokens"))),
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
    # The table is multiplier-free: "weight multipliers n^-a" with "a=0 for all trainable weights" ([app:403]).
    **{regime: {**_mssp_sources(column, bind, init_term),
                "multiplier": Source(_MSSP, "app:403", term="n^{-a}",
                                     bind=(("n", "width"), ("a", Number(_MSSP, "app:403", "a=0"))))}
       for regime, column, bind, init_term in (
           ("MSSP_ROUTER_REGIME_I", 1, (("M", None), ("L", None)), "$N^{-1}$"),
           ("MSSP_ROUTER_REGIME_III", 3, (("M", "width"), ("L", None)), None))},
    "DEPTH_COHERENCE_CLAIMS": {
        ("COMPLETEP", "own"): Quote(_CP, "app:80", r"The $\mathbf v^\ell$ variables are strongly correlated across "
                                    r"layers, so a sum over all $L$ layers will give a result of order $\Theta(L)$."),
        ("COMPLETEP", "multiplier"): Source(
            _CP, f"main:{_CP_ROWS['branch']}-{_CP_ROWS['branch'] + 2}", 3, term=r"{m_L}^{-\alpha}",
            bind=((r"\alpha", Fraction(1)),)),
        ("DEPTH_MUP", "own"): Quote(_TP6, "main:157", r"The contributions of the updates are highly correlated, so they "
                                    r"sum up to $\Theta(1)$."),
        # hat terms of different initial matrices W_0^l (one per layer) are independent
        ("DEPTH_MUP", "prop"): Quote(_TP6, "main:365", r"$\hatket{Wy}$ and $\hatket{W'z}$ are independent if $W\neq W'$."),
        ("DEPTH_MUP", "multiplier"): Source(_TP6, "main:131", 1, bind=(("a", None),)),
        ("BORDELON", "own"): Quote(_DEPTHWISE, "L:1280", r"This fact arises from the skip connections, which generate "
                                   r"\textit{long-range correlations} across layers."),
        ("BORDELON", "prop"): Quote(_DEPTHWISE, "L:1274", "this term will behave as integrated Brownian motion since each "
                                    "layer's contribution is independent"),
        ("BORDELON", "multiplier"): Source(_DEPTHWISE, "L:453", term=r"1/\sqrt{L}"),
        ("YAO_NFD", "prop"): Quote(_YAO, "train:195-196", r"$\{(A_\ell^{(0)},A_\ell^{(1)})\}_{\ell=1}^{L}$ are "
                                   "independent across layers."),
        ("YAO_NFD", "multiplier"): Source(_YAO, "prelim:19", term=r"1/\sqrt{L}"),
        ("MODULA", "multiplier"): Source(_MODULA, "appB:209", term=r"\tfrac{1}{L} * \module", bind=((r"\module", None),)),
        ("DEPTH_LSMOOTH", "multiplier"): Source(
            _LSMOOTH, "m:154", term=r"\alpha = \frac{\beta}{K}", bind=((r"\beta", None), ("K", "depth"))),
        ("COMPLETE_SCION", "multiplier"): Source(
            _CSCION, "a:169", term=r"L^{-\alpha}", bind=((r"\alpha", Number(_CSCION, "a:561", r"\alpha=1")),)),
        ("MOE_DMFT", "multiplier"): Source(_MOE_DMFT, "M:285", term=r"\frac{1}{L}"),
    },
    "ATTENTION_LOGIT_SCALE": {
        "TP5": Source(_TP5, "tex:520", term="1/d"),
        "U_MUP": Source(
            _UMUP, "sB:25", term=r"\alpha_{\mathrm{attn}} \,d_{\mathrm{head}}^{-1}",
            bind=((r"\alpha_{\mathrm{attn}}", None),)),
        # Result 1 requires alpha_A = 1
        "MULTIHEAD_LIMITS": Source(
            _MHL, "N:213", term=r"\frac{1}{N^{\alpha_{\mA}}}",
            bind=((r"\alpha_{\mA}", Number(_MHL, "N:290", r"\alpha_{\mA} = 1")),)),
        "MODULA": Source(_MODULA, "appB:290", term=r"\frac{\vq \vk^\top}{d_Q}",
                         bind=((r"\vq", None), (r"\vk", None), ("d_Q", "width"))),
    },
    # Heads grow at a fixed head dimension: TP5 [tex:2523] keeps its rule, DiT-muP fixes the head dimension ([L:690]).
    "ATTENTION_LOGIT_SCALE_HEADS": {
        "TP5": Source(_TP5, "tex:520", term="1/d", bind=(("d", None),)),
        "DIT_MUP": Source(_DIT, "L:271", term=r"/\sqrt{d}", bind=(("d", None),)),
    },
    "ADAM_MINI_OVER_ADAMW": {
        quantity: Quote(_ADAM_MINI, "M:1013", r"the same hyperparameters as AdamW} (including learning rate, $\beta_1, "
                        r"\beta_2, \epsilon$, etc.)")
        for quantity in ADAM_MINI_OVER_ADAMW
    },
    "ADAMUON_LR": {
        "hidden_over_adam_vectors": Quote(_ADAMUON, "4:10", "we set the learning rates of both optimizers to be the same"),
    },
    # d is the depth ("based on model depth")
    "NORMUON_LR": {
        "hidden_depth": Source(_NORMUON, "L:383", term=r"inversely proportional to $\sqrt{d}$", bind=(("d", "depth"),)),
    },
    # A beta held at one value: the sentence fixing it, its value read as a constant (1 - beta likewise).
    "LAMB_BATCH": {"one_minus_beta1": Source(_LAMB, "exp:6", term="$0.9$"),
                   "one_minus_beta2": Source(_LAMB, "exp:6", term="$0.999$")},
    "LARS_BATCH": {"one_minus_beta1": Source(_LARS, "L:296", term="momentum=0.9")},
    "ADEMAMIX_CLOCKS": {
        "one_minus_beta3": Source(_ADEMAMIX, "L:365", term=r"\beta_3=0.9999"),
        "warmup": Source(_ADEMAMIX, "L:312", term=r"T_{\alpha,\beta_3}=T", bind=(("T", _STEPS),)),
    },
    "MARS_FIXED_STEPS": {
        quantity: Quote(_MARS, "L:2106", "We fix other hyper-parameters the same as the main experiments")
        for quantity in MARS_FIXED_STEPS
    },
    "ADAFACTOR_HP": {
        (role, quantity): Source(_ADAFACTOR, line, term=term)
        for role in ("input", "hidden", "output")
        for quantity, line, term in (("eps1", "main:484", "10^{-30}"), ("eps2", "main:485", "10^{-3}"),
                                     ("relative_step", "main:487", "10^{-2}"))
    },
    "ADAFACTOR_BOX": {
        "one_minus_beta1": Source(_ADAFACTOR, "main:223", term=r"\beta_1=0"),
        "one_minus_beta2_last_step": Source(_ADAFACTOR, "main:488", term="t^{-0.8}", bind=(("t", _STEPS),)),
        "clip_threshold": Source(_ADAFACTOR, "main:486", term="d = 1"),
    },
    # The table's grafting cell: the lr is eta_{Q_1}, read as a constant times it
    "GRAFTING_LR": {
        field: Source(_PRECOND, "L:303-307", cell=4, bind=((r"\eta_{Q_1}", None),)) for field in GRAFTING_LR
    },
    "PROPER_WD": {
        ("hidden", "lr"): Source(_PROPER_WD, "main:269", cell=2, term="d^{-1}"),
        ("hidden", "weight_decay"): Source(_PROPER_WD, "main:269", cell=3, term=r"\sqrt{d}"),
        ("vector", "lr"): Source(_PROPER_WD, "main:268", cell=2, term=r"\Theta_d(1)", bind=((r"\Theta_d(1)", None),)),
    },
    "KOSSON_INDEPENDENT": {
        ("hidden", "lr"): Source(_KOSSON, "tex:268", term=r"\eta/m", bind=_KOSSON_SYMBOLS),
        ("hidden", "weight_decay"): Source(_KOSSON, "tex:268", term=r"m\lambda", bind=_KOSSON_SYMBOLS),
    },
    "KOSSON_SUGGESTED": {
        ("hidden", "lr"): Source(_KOSSON, "tex:406", term=r"\eta/\sqrt{m}", bind=_KOSSON_SYMBOLS),
        ("hidden", "weight_decay"): Source(_KOSSON, "tex:406", term=r"\sqrt{m} \cdot \lambda", bind=_KOSSON_SYMBOLS),
    },
    # beta2's exponent is B*/B, so to first order 1 - beta2 ~ B*
    "SMALL_BATCH": {
        "one_minus_beta1": Source(_SMALL_BATCH, "P:303", term=r"\beta_1=0.9"),
        "one_minus_beta2": Source(_SMALL_BATCH, "P:287", term="B^*/B", bind=(("B^*", "batch"), ("B", None))),
    },
    # kappa = sqrt(delta) [main:485]
    "ADAPTIVE_SDES": {
        "lr": Source(_SDES, "main:485", term=r"\kappa = \sqrt{\delta}", bind=((r"\delta", "batch"),)),
        "weight_decay": Source(_SDES, "main:2498", term=r"\sqrt{\delta}", bind=((r"\delta", "batch"),)),
        **{beta: Source(_SDES, "main:486", term=r"\kappa", bind=((r"\kappa", Mono.of(batch="1/2")),))
           for beta in ("one_minus_beta1", "one_minus_beta2")},
    },
    "SPECTRAL_OPTIMIZERS": {
        (role, quantity): Source(_SPECTRAL_OPT, line, term=term,
                                 bind=_fans(role, "n_l", "n_{l-1}") + _SPECTRAL_OPT_SYMBOLS)
        for role in ("input", "hidden", "output")
        for quantity, (line, term) in _SPECTRAL_OPT_TERMS.items()
    },
    # 1 - mu^kappa ~ kappa (1 - mu)
    "BATCH_OPTIMIZER_SDE": _muon_batch_sources(
        "tex:450", r"\eta_{\rm M}^{(\kappa)}=\kappa\eta_{\rm M}",
        Source(_BATCH_OPT, "tex:450", term=r"\mu^\kappa", bind=((r"\mu^\kappa", Mono.of(batch=1)),))),
    "BATCH_OPTIMIZER_FW": _muon_batch_sources(
        "tex:476", r"\eta_{\rm M}^{(\kappa)}=\sqrt{\kappa}\,\eta_{\rm M}",
        Source(_BATCH_OPT, "tex:476", term=r"\mu^{(\kappa)}=\mu", bind=((r"\mu", None),))),
    "OPTIM_SCALING_LAWS": {
        "lr": Source(_SCALING_LAWS, "arxiv:240", term="b^{1/2} T^{-1/2}", bind=(("b", "batch"), ("T", "tokens"))),
    },
    "OPTIM_SCALING_LAWS_SGD": {
        "lr": Source(_SCALING_LAWS, "arxiv:1320", term="b T^{-1/2}", bind=(("b", "batch"), ("T", "tokens"))),
    },
    "LOGTIME_SCHEDULES": {
        **{beta: Source(_LOGTIME, "intro:49", term=r"\nicefrac{\delta}{(\delta + t)}",
                        bind=((r"\delta", None), (r"(\delta + t)", _STEPS)))
           for beta in ("one_minus_beta1", "one_minus_beta2")},
        "weight_decay_decoupled": Source(_LOGTIME, "base:50", term=r"\omega / T $",
                                         bind=((r"\omega", None), ("T", _STEPS))),
    },
    "EMA_SCALING": {
        "lr": Source(_EMA, "tool:61", term=r"\sqrt\kappa", bind=((r"\kappa", "batch"),)),
        "one_minus_beta1": Source(_EMA, "tool:63", term=r"\kappa", bind=((r"\kappa", "batch"),)),
        "one_minus_beta2": Source(_EMA, "tool:64", term=r"\kappa", bind=((r"\kappa", "batch"),)),
        "eps": Source(_EMA, "tool:65", term=r"\frac\epsilon{\sqrt\kappa}",
                      bind=((r"\epsilon", None), (r"\kappa", "batch"))),
        # eta_hat is the Adam rule's sqrt(kappa) eta [tool:61]
        "weight_decay": Source(_EMA, "tool:101-102", bind=((r"\hat \eta", Mono.of(batch="1/2")), (r"\eta", None),
                                                           (r"\lambda", None), (r"\kappa", "batch"))),
        "steps": Source(_EMA, "tool:33", term=r"{N}_{\text{iter}}/\kappa",
                        bind=((r"{N}_{\text{iter}}", None), (r"\kappa", "batch"))),
        "model_ema_one_minus_rho": Source(_EMA, "rule:150", term=r"\kappa", bind=((r"\kappa", "batch"),)),
    },
    "EMA_SCALING_SGD": {
        "lr": Source(_EMA, "rule:42", term=r"\hat\eta=\kappa\eta", bind=((r"\eta", None), (r"\kappa", "batch"))),
    },
    # the paper's stated rule, no exponent: width^0
    "HYPERBALL": {field: Source(_HYPERBALL, "exp:54-55", term="approximately scale invariant",
                                bind=(("approximately scale invariant", None),)) for field in HYPERBALL},
    "AUTOP_BATCH_ADAM": {
        **{field: Source(_AUTOP, f"RM:{line}", term=term, bind=_AUTOP_B) for field, line, term in (
            ("lr", 132, "B^+0.50"), ("one_minus_beta1", 133, "B^+1.00"), ("one_minus_beta2", 134, "B^+1.00"),
            ("eps", 135, "B^-0.50"))},
        "weight_decay": Source(_AUTOP, "R:313", term="B^(1/2)", bind=_AUTOP_B),
    },
    "AUTOP_BATCH_LION": {"lr": Source(_AUTOP, "R:263", term="B", bind=_AUTOP_B),
                         "one_minus_beta1": Source(_AUTOP, "R:264", term="B^(1/2)", bind=_AUTOP_B)},
    "AUTOP_BATCH_MUON": {"lr": Source(_AUTOP, "R:295", term="Muon's B", bind=(("Muon's", None),) + _AUTOP_B)},
    "AUTOP_BATCH_LAMB": {"lr": Source(_AUTOP, "F:226", term="learning rate ~ B", bind=_AUTOP_B)},
    "AUTOP_BATCH_LARS": {"lr": Source(_AUTOP, "F:227", term="sqrt B", bind=_AUTOP_B)},
    "AUTOP_BATCH_SGDM": {"lr": Source(_AUTOP, "R:262", term="B^2", bind=_AUTOP_B)},
    # an exponent s means width^s [RM:94]; each row prints one
    "AUTOP_MLP_ADAM": {field: Source(_AUTOP, "RM:94", term="width^s", bind=(("width", "width"),
                                                                       ("s", Number(_AUTOP, line, row))))
                       for field, (line, row) in _AUTOP_ROWS.items()},
    "AUTOP_TRANSFORMER": {
        ("hidden", "adam_eps"): Source(_AUTOP, "R:144", term="n^-1", bind=_AUTOP_N),
        ("hidden", "rmsprop_eps"): Source(_AUTOP, "R:144", term="n^-2", bind=_AUTOP_N),
        ("hidden", "adagrad_accumulator"): Source(_AUTOP, "R:145", term="n^-2", bind=_AUTOP_N),
        ("hidden", "lion_weight_decay"): Source(_AUTOP, "R:145", term="Lion's weight decay n",
                                                bind=(("Lion's weight decay", None),) + _AUTOP_N),
        ("hidden", "muon_lr"): Source(_AUTOP, "R:145", term="Muon's hidden matrices n^0",
                                      bind=(("Muon's hidden matrices", None),) + _AUTOP_N),
        **{(role, "adamw_weight_decay"): Source(
            _AUTOP, "R:374", term="n for the hidden matrices and the readout",
            bind=(("for the hidden matrices and the readout", None),) + _AUTOP_N) for role in ("hidden", "output")},
        **{(role, "adamw_weight_decay"): Source(_AUTOP, "R:375", term="order one") for role in ("input", "gain")},
    },
    "AUTOP_HEADS": {"logit_factor": Quote(_AUTOP, "RM:182", "µP, with the attention logits unchanged")},
    "AUTOP_ATTENTION": {
        ("sqrt", "W_k", "init_std"): Source(_AUTOP, "R:57", term="n^(-1)", bind=_AUTOP_N),
        ("sqrt", "W_k", "lr"): Source(_AUTOP, "R:57", term="n^(-3/2)", bind=_AUTOP_N),
        ("unscaled", "W_k", "init_std"): Source(_AUTOP, "R:59", term="n^(-3/2)", bind=_AUTOP_N),
        ("unscaled", "W_k", "lr"): Source(_AUTOP, "R:59", term="n^(-2)", bind=_AUTOP_N),
        ("fused", "W_qkv", "init_std"): Source(_AUTOP, "R:61", term="n^(-3/4)", bind=_AUTOP_N),
        ("fused", "W_qkv", "lr"): Source(_AUTOP, "R:61", term="n^(-5/4)", bind=_AUTOP_N),
        ("fused", "W_o", "over_mup"): Source(_AUTOP, "R:62", term="n^(1/4)", bind=_AUTOP_N),
    },
    "AUTOP_MOE_SOFT": {
        **{(part, quantity): Quote(_AUTOP, "R:339-340", "AutoP keeps every learning rate and initialization fixed")
           for part in ("router", "experts") for quantity in ("adam_lr", "init_std")},
        **{(part, "adam_eps"): Source(_AUTOP, "R:340", term="E^-1", bind=_AUTOP_E) for part in ("router", "experts")},
        **{(part, "sgdm_lr"): Source(_AUTOP, "R:341", term="E", bind=_AUTOP_E) for part in ("router", "experts")},
    },
    "AUTOP_DEPTH": {
        ("branch", "multiplier"): Source(_AUTOP, "F:204", term="1/L", bind=_AUTOP_L),
        **{("hidden", quantity): Source(_AUTOP, "F:204", term="L^-1", bind=_AUTOP_L)
           for quantity in ("adam_eps", "adam_lr")},
    },
    "AUTOP_STEPS": {
        **{field: Source(_AUTOP, "G:209", term="1/T", bind=_AUTOP_T)
           for field in ("sgd_lr", "one_minus_beta1", "one_minus_beta2")},
        "weight_decay_independent": Source(_AUTOP, "F:211", term="wd ~ 1/T", bind=_AUTOP_T),
        # lambda ~ 1/(lr T): the per-step rate lr * lambda ~ 1/T
        "coupled_l2_step_rate": Source(_AUTOP, "F:212", term="lambda ~ 1/(lr T)", bind=(("lr", None),) + _AUTOP_T),
    },
}
