"""Area Limits: the infinite-width (Gaussian-process) limit of an MLP at init, tensor_engine/claims/limits.py.

The claims validate the composition of the per-layer forward rule (`linear_init_forward`) through depth; no rule
computes from them. Tests:
  * the GP claim's exponent reading IS linear_init_forward's (same coefficients, shared object), and the engine's
    derived init scales for tensor_engine/model_zoo/models.py mlp graphs are the composed reading: GP init (sigma + factor =
    -fan_in/2) on every hidden layer, activations Θ(1) at every depth;
  * the claim's coefficients drive the engine's linear forward rule (monkeypatch of LINEAR_INIT_FORWARD).
"""
from dataclasses import replace
from fractions import Fraction

from tensor_engine import Mono, derive, rules
from tensor_engine.claims import LINEAR_INIT_FORWARD, MLP_GAUSSIAN_PROCESS_LIMIT, MLP_LAYER_CONCENTRATION
from tensor_engine.model_zoo.models import mlp
from tensor_engine.primitives.linear import read_fans
from tests.patching import patch_claim

F = Fraction


def _with_terms(claim, terms):
    return replace(claim, terms=terms)


# ----- exponent reading ------------------------------------------------------------------------------------

def test_gp_claim_reads_linear_init_forward():
    """One term, the per-layer coefficients of linear_init_forward (shared, not copied)."""
    assert MLP_GAUSSIAN_PROCESS_LIMIT.terms is LINEAR_INIT_FORWARD.terms
    assert MLP_LAYER_CONCENTRATION.terms == ()
    for name in ("sigma", "x", "factor"):
        assert MLP_GAUSSIAN_PROCESS_LIMIT.coef(0, name) == 1
    assert MLP_GAUSSIAN_PROCESS_LIMIT.coef(0, "fan_in") == F(1, 2)


def _composed(claim, sigma, fan_in, factor, x, depth):
    """The claim's exponent reading iterated over `depth` layers (what the Lean scaling statement iterates)."""
    for _ in range(depth):
        (x,) = claim.exponent(sigma=sigma, fan_in=fan_in, x=x, factor=factor)
    return x


def test_composed_reading_keeps_the_exponent_under_gp_init():
    """sigma + factor = -fan_in/2 (the 1/sqrt(fan_in) init of the limit theorem): the exponent is unchanged at
    every depth; any other init drifts linearly in depth."""
    n = Mono.of(width=1)
    x0 = Mono.of(width=F(1, 3))
    for sigma, factor in [(-(n / 2), Mono()), (Mono(), -(n / 2)), (-(n / 4), -(n / 4))]:
        for depth in range(6):
            assert _composed(MLP_GAUSSIAN_PROCESS_LIMIT, sigma, n, factor, x0, depth) == x0
    assert _composed(MLP_GAUSSIAN_PROCESS_LIMIT, -(n / 4), n, Mono(), x0, 3) == x0 + n * F(3, 4)


def _hidden_linears(g):
    return [op for op in g.ops if op.kind == "linear" and op.output.name != "W_out"]


def test_engine_init_scales_of_mlps_match_the_limit():
    """The engine's derived init (sigma, factor) of every non-readout linear of tensor_engine/model_zoo/models.py mlp graphs is the
    GP init of the theorem, the forward exponents are linear_init_forward's reading, and the activations are
    Θ(1) (width-independent) at every depth, as the limit q_l (an n-independent constant) says."""
    for depth in (1, 2, 3, 5, 8):
        for act in ("relu", "tanh", "silu"):
            for biases in (False, True):
                g = mlp(depth=depth, act=act, biases=biases)
                d = derive(g)
                assert d.issues == []
                for op in _hidden_linears(g):
                    fan_in, _ = read_fans(op)
                    sigma = d.params[op.param.name].sigma
                    factor = d.factors.get(op.output.name, Mono())
                    x = d.forward[op.inputs[0].name]
                    assert sigma + factor == -(fan_in / 2), (depth, act, op.output.name)
                    (reading,) = MLP_GAUSSIAN_PROCESS_LIMIT.exponent(sigma=sigma, fan_in=fan_in, x=x, factor=factor)
                    assert reading == d.forward[op.output.name] == x == Mono()
                for i in range(depth):
                    assert d.forward[f"h{i}"] == Mono()


class _Ctx:
    """Minimal evaluation context for calling the forward rule directly (as in tests/test_claims.py)."""
    assumptions = rules.Assumptions()
    channel = "shared"

    def factor(self, op):
        return Mono()

    def saturate(self, op, x, cap):
        return x.min(cap)

    def require_le(self, *args):
        pass

    def regime(self, *args):
        pass

    def emit(self, *args):
        pass


def test_claim_coefficients_drive_the_linear_forward_rule(monkeypatch):
    """The composed reading is the engine's: changing linear_init_forward's fan_in coefficient changes the
    rule's output for a hidden layer (the GP claim shares that object, so its Lean reading changes with it)."""
    op = _hidden_linears(mlp(depth=2))[1]
    n = Mono.of(width=1)
    p = rules.ParamScales(-(n / 2), None)
    assert rules.forward(op, [Mono()], p, _Ctx()) == [Mono()]
    patch_claim(monkeypatch, rules, "LINEAR_INIT_FORWARD",
                             _with_terms(LINEAR_INIT_FORWARD, ((("sigma", F(1)), ("fan_in", F(1)), ("x", F(1)),
                                                                ("factor", F(1))),)))
    assert rules.forward(op, [Mono()], p, _Ctx()) == [n / 2]
