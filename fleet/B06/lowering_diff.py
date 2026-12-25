"""Each lowered call executed by the engine's term interpreter against the torch op it replaces."""
import sys
import torch
import torch.nn.functional as F
from tests.test_aten_lowering import _evaluate

torch.manual_seed(0)
x = torch.randn(3, 5, 6, dtype=torch.float64)
y = torch.randn(3, 5, 6, dtype=torch.float64)
xi = (x * 2).round()      # ties, zeros, integers
yi = (y * 2).round()
CASES = {
    "softplus_beta": (lambda x, y: F.softplus(x, beta=3.0), x, y),
    "softplus_threshold": (lambda x, y: F.softplus(x * 10, threshold=2.0), x, y),
    "leaky_slope": (lambda x, y: F.leaky_relu(x, 0.3), x, y),
    "leaky_neg_slope": (lambda x, y: F.leaky_relu(x, -0.5), x, y),
    "leaky_slope_2": (lambda x, y: F.leaky_relu(x, 2.0), x, y),
    "hardtanh_default": (lambda x, y: F.hardtanh(x), x, y),
    "clamp_min_gt_max": (lambda x, y: x.clamp(1.0, -1.0), x, y),
    "clamp_tensor_min_gt_max": (lambda x, y: x.clamp(y + 1, y - 1), x, y),
    "clamp_only_max": (lambda x, y: x.clamp(max=0.2), x, y),
    "pow0": (lambda x, y: x ** 0, x, y),
    "pow_neg": (lambda x, y: (x * x + 1) ** -1.5, x, y),
    "pow_half_neg_base_int": (lambda x, y: xi_safe(x) ** 2, x, y),
    "pow_base_1": (lambda x, y: 1 ** x, x, y),
    "pow_base_frac": (lambda x, y: 0.5 ** x, x, y),
    "rsub": (lambda x, y: 2 - x, x, y),
    "rdiv": (lambda x, y: 2 / (x * x + 1), x, y),
    "div_floor": (lambda x, y: torch.div(x, y, rounding_mode="floor"), x, y),
    "div_trunc": (lambda x, y: torch.div(x, y, rounding_mode="trunc"), x, y),
    "floor_divide_scalar": (lambda x, y: x // 0.3, x, y),
    "fmod_neg": (lambda x, y: torch.fmod(x, -0.7), x, y),
    "remainder_neg": (lambda x, y: torch.remainder(x, -0.7), x, y),
    "remainder_scalar_self": (lambda x, y: torch.remainder(2.5, y), x, y),
    "fmod_ints": (lambda x, y: torch.fmod(x, 2.0), xi, yi),
    "remainder_ints": (lambda x, y: torch.remainder(x, 2.0), xi, yi),
    "round_ties": (lambda x, y: (x / 2).round(), xi, yi),
    "sign_zero": (lambda x, y: x.sign(), xi, yi),
    "sgn": (lambda x, y: x.sgn(), xi, yi),
    "heaviside": (lambda x, y: torch.heaviside(x, y), xi, yi),
    "eq_ints": (lambda x, y: (x == y).to(x.dtype), xi, yi),
    "ne_scalar": (lambda x, y: (x != 1.0).to(x.dtype), xi, yi),
    "ge_ties": (lambda x, y: (x >= y).to(x.dtype), xi, yi),
    "logical_and_float": (lambda x, y: torch.logical_and(x, y).to(x.dtype), xi, yi),
    "logical_or_float": (lambda x, y: torch.logical_or(x, y).to(x.dtype), xi, yi),
    "logical_xor_float": (lambda x, y: torch.logical_xor(x, y).to(x.dtype), xi, yi),
    "logical_not_float": (lambda x, y: torch.logical_not(x).to(x.dtype), xi, yi),
    "bool_ops": (lambda x, y: (((x > 0) & (y > 0)) | ~(x > y)).to(x.dtype), xi, yi),
    "bool_xor": (lambda x, y: ((x > 0) ^ (y > 0)).to(x.dtype), xi, yi),
    "bool_mul": (lambda x, y: ((x > 0) * (y > 0)).to(x.dtype), xi, yi),
    "bool_add": (lambda x, y: ((x > 0) + (y > 0)).to(x.dtype), xi, yi),
    "bool_sub_float": (lambda x, y: 1.0 - (x > 0).to(x.dtype), xi, yi),
    "bool_sum": (lambda x, y: (x > 0).sum(-1, keepdim=True) * y, xi, yi),
    "bool_mean": (lambda x, y: (x > 0).to(x.dtype).mean(-1), xi, yi),
    "any": (lambda x, y: (x > 1).any(-1).to(x.dtype), xi, yi),
    "all": (lambda x, y: (x > -2).all(-1).to(x.dtype), xi, yi),
    "any_float": (lambda x, y: x.any(-1).to(x.dtype), xi, yi),
    "all_float": (lambda x, y: x.all(-1).to(x.dtype), xi, yi),
    "where_scalar_both": (lambda x, y: torch.where(x > 0, 2.0, -3.0) * y, x, y),
    "where_one_zero": (lambda x, y: torch.where(x > 0, 1.0, 0.0) * y, x, y),
    "where_zero_one": (lambda x, y: torch.where(x > 0, 0.0, 1.0) * y, x, y),
    "masked_fill": (lambda x, y: x.masked_fill(y > 0, 0.25), x, y),
    "var_default": (lambda x, y: x.var(-1), x, y),
    "var_two_axes": (lambda x, y: x.var((1, 2)), x, y),
    "var_corr2": (lambda x, y: x.var(-1, correction=2), x, y),
    "var_unbiased_false": (lambda x, y: torch.var(x, -1, False), x, y),
    "std": (lambda x, y: x.std(-1), x, y),
    "sum_neg_dim": (lambda x, y: x.sum(-1) , x, y),
    "sum_empty_dim": (lambda x, y: x - x.sum((), keepdim=True), x, y),
    "mean_keep_two": (lambda x, y: x - x.mean((1, 2), keepdim=True), x, y),
    "amax_two": (lambda x, y: x.amax((1, 2)), x, y),
    "amin_keep": (lambda x, y: x - x.amin(-1, keepdim=True), x, y),
    "max_dim": (lambda x, y: x.max(-1).values, x, y),
    "sum_dtype": (lambda x, y: x.sum(-1, dtype=torch.float32).to(x.dtype), x, y),
    "add_alpha_scalar": (lambda x, y: torch.add(x, 2.0, alpha=3), x, y),
    "sub_alpha_tensor": (lambda x, y: torch.sub(x, y, alpha=-2), x, y),
    "addcmul": (lambda x, y: torch.addcmul(x, x, y, value=0.5), x, y),
    "addcdiv": (lambda x, y: torch.addcdiv(x, x, y * y + 1, value=0.5), x, y),
    "lerp": (lambda x, y: torch.lerp(x, y, 0.3), x, y),
    "celu": (lambda x, y: F.celu(x, 0.4), x, y),
    "elu_scale0": (lambda x, y: F.elu(x, 0.0), x, y),
    "threshold": (lambda x, y: F.threshold(x, 0.1, 5.0), x, y),
    "hardshrink": (lambda x, y: F.hardshrink(x, 0.3), x, y),
    "softshrink": (lambda x, y: F.softshrink(x, 0.3), x, y),
    "relu6": (lambda x, y: F.relu6(x * 4), x, y),
    "hardtanh_06int": (lambda x, y: F.hardtanh(x * 4, 0, 6), x, y),
    "hardtanh_0_6float": (lambda x, y: F.hardtanh(x * 4, 0.0, 6.0), x, y),
    "hardtanh_true_6": (lambda x, y: F.hardtanh(x * 4, False, 6), x, y),
    "logsigmoid": (lambda x, y: F.logsigmoid(x), x, y),
    "mish": (lambda x, y: F.mish(x), x, y),
    "square": (lambda x, y: x.square(), x, y),
    "abs_sub": (lambda x, y: (x - y).abs(), x, y),
    "exp2": (lambda x, y: torch.exp2(x), x, y),
    "log1p": (lambda x, y: torch.log1p(x * x), x, y),
    "xlogy": (lambda x, y: torch.xlogy(x, y * y + 1), x, y),
    "sigmoid_tensor_to": (lambda x, y: x.to(torch.float32).to(torch.float64) * y, x, y),
    "frac": (lambda x, y: x.frac(), x, y),
    "trunc_div_int": (lambda x, y: torch.div(x, 2.0, rounding_mode="trunc"), xi, yi),
    "clamp_min_scalar": (lambda x, y: x.clamp_min(0.5), x, y),
    "nan_to_num": (lambda x, y: torch.nan_to_num(x), x, y),
    "detach_only": (lambda x, y: x.detach() * y, x, y),
    "mean_all_feature": (lambda x, y: x * x.mean(), x, y),
    "sum_bool_count_scale": (lambda x, y: x / (x > 0).sum(-1, keepdim=True).clamp(min=1), x, y),
    "amax_bool": (lambda x, y: (x > 0).amax(-1).to(x.dtype), xi, yi),
    "eq_self_broadcast": (lambda x, y: (x == x.amax(-1, keepdim=True)).to(x.dtype), xi, yi),
}


def xi_safe(x):
    return x


only = sys.argv[1:]
for name, (fn, a, b) in CASES.items():
    if only and name not in only:
        continue
    want = fn(a, b)
    try:
        got = _evaluate(fn, a, b)
    except Exception as refusal:      # a refusal is the sound outcome
        print(f"refused {name}: {type(refusal).__name__}: {str(refusal)[:110]}")
        continue
    got = torch.as_tensor(got, dtype=want.dtype)
    if got.shape != want.shape:
        print(f"SHAPE   {name}: got {tuple(got.shape)} want {tuple(want.shape)}")
    else:
        err = (got - want).abs().max().item()
        print(f"{'WRONG  ' if not err < 1e-9 else 'ok     '} {name}: max|got - torch| = {err:.3g}")
