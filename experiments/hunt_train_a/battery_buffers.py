"""Buffers and module state the forward mutates or reads: step counters gating a branch, running statistics, caches."""
import torch
import torch.nn.functional as F
from torch import nn

from battery_state import net


def _steps(m, width):
    m.register_buffer("steps", torch.zeros((), dtype=torch.long))
    m.register_buffer("fsteps", torch.zeros(()))
    m.register_buffer("scale", torch.ones(()))
    m.register_buffer("mask", torch.ones(width))
    m.count = 0


def _gate_after_100(self, x):
    self.steps += 1
    gate = (self.steps > 100).to(x.dtype)
    return self.out(torch.relu(self.a(x)) * (1 + gate * (self.out.in_features - 1)))


def _gate_where(self, x):
    self.steps.add_(1)
    h = torch.relu(self.a(x))
    return self.out(torch.where(self.steps > 100, h * self.out.in_features, h))


def _gate_no_mutation(self, x):
    h = torch.relu(self.a(x))
    return self.out(torch.where(self.steps > 100, h * self.out.in_features, h))


def _gate_float_clamp(self, x):
    self.fsteps += 1
    warm = torch.clamp(self.fsteps - 100, 0, 1)
    return self.out(torch.relu(self.a(x)) * (1 + warm * (self.out.in_features - 1)))


def _python_counter(self, x):
    self.count += 1
    h = torch.relu(self.a(x))
    return self.out(h * self.out.in_features if self.count > 100 else h)


def _scale_buffer_set(self, x):
    h = torch.relu(self.a(x))
    out = self.out(h * self.scale)
    self.scale.fill_(float(self.out.in_features))
    return out


def _scale_buffer_decay(self, x):
    h = torch.relu(self.a(x))
    with torch.no_grad():
        self.scale.mul_(1.0)
    return self.out(h * self.scale)


def _mask_buffer_prune(self, x):
    h = torch.relu(self.a(x)) * self.mask
    with torch.no_grad():
        self.mask[4:] = 0.0
    return self.out(h)


def _mask_buffer_read(self, x):
    return self.out(torch.relu(self.a(x)) * self.mask)


def _bn_init(m, width):
    m.bn = nn.BatchNorm1d(width)
    m.bn_cum = nn.BatchNorm1d(width, momentum=None)
    m.bn_nostats = nn.BatchNorm1d(width, track_running_stats=False)
    m.ln = nn.LayerNorm(width)


def _bn(name, mode):
    def forward(self, x):
        bn = getattr(self, name)
        bn.train(mode)
        return self.out(bn(self.a(x).transpose(1, 2)).transpose(1, 2))
    return forward


def _spectral_init(m, width):
    m.a = nn.utils.parametrizations.spectral_norm(m.a)


def _weight_norm_init(m, width):
    m.a = nn.utils.parametrizations.weight_norm(m.a)


def _old_weight_norm_init(m, width):
    m.a = nn.utils.weight_norm(m.a)


def _orthogonal_init(m, width):
    m.mid = nn.utils.parametrizations.orthogonal(nn.Linear(width, width, bias=False))


def _lazy_init(m, width):
    m.mid = nn.LazyLinear(width)


def _dropout_init(m, width):
    m.drop = nn.Dropout(0.5)
    m.adrop = nn.AlphaDropout(0.5)
    m.fdrop = nn.Dropout1d(0.5)


def _rnn_init(m, width):
    m.rnn = nn.GRU(width, width, batch_first=True)
    m.lstm = nn.LSTM(width, width, batch_first=True)
    m.cell = nn.RNNCell(width, width)


def _rnn_cell_loop(self, x):
    h = self.a(x)
    state = torch.zeros_like(h[:, 0])
    outs = []
    for t in range(h.shape[1]):
        state = self.cell(h[:, t], state)
        outs.append(state)
    return self.out(torch.stack(outs, 1))


CASES = {
    "gate_after_100": net(_gate_after_100, _steps),
    "gate_where": net(_gate_where, _steps),
    "gate_no_mutation": net(_gate_no_mutation, _steps),
    "gate_float_clamp": net(_gate_float_clamp, _steps),
    "python_counter": net(_python_counter, _steps),
    "scale_buffer_set": net(_scale_buffer_set, _steps),
    "scale_buffer_decay": net(_scale_buffer_decay, _steps),
    "mask_buffer_prune": net(_mask_buffer_prune, _steps),
    "mask_buffer_read": net(_mask_buffer_read, _steps),
    "bn_train": net(_bn("bn", True), _bn_init),
    "bn_eval": net(_bn("bn", False), _bn_init),
    "bn_cumulative_train": net(_bn("bn_cum", True), _bn_init),
    "bn_nostats_eval": net(_bn("bn_nostats", False), _bn_init),
    "spectral_norm": net(lambda self, x: self.out(torch.relu(self.a(x))), _spectral_init),
    "weight_norm": net(lambda self, x: self.out(torch.relu(self.a(x))), _weight_norm_init),
    "old_weight_norm": net(lambda self, x: self.out(torch.relu(self.a(x))), _old_weight_norm_init),
    "orthogonal_param": net(lambda self, x: self.out(self.mid(torch.relu(self.a(x)))), _orthogonal_init),
    "lazy_linear": net(lambda self, x: self.out(self.mid(torch.relu(self.a(x)))), _lazy_init),
    "dropout_module": net(lambda self, x: self.out(self.drop(torch.relu(self.a(x)))), _dropout_init),
    "alpha_dropout": net(lambda self, x: self.out(self.adrop(torch.relu(self.a(x)))), _dropout_init),
    "dropout1d": net(lambda self, x: self.out(self.fdrop(torch.relu(self.a(x)))), _dropout_init),
    "dropout_eval_scale": net(lambda self, x: self.out(F.dropout(torch.relu(self.a(x)), 0.5, training=False))),
    "dropout_p_width": net(lambda self, x: self.out(F.dropout(torch.relu(self.a(x)), 1 - 4 / self.out.in_features, training=True))),
    "dropout_then_sum": net(lambda self, x: self.out(torch.relu(self.a(x)) + F.dropout(self.a(x), 0.5, training=True).sum(-1, keepdim=True) / self.out.in_features)),
    "gru": net(lambda self, x: self.out(self.rnn(self.a(x))[0]), _rnn_init),
    "lstm": net(lambda self, x: self.out(self.lstm(self.a(x))[0]), _rnn_init),
    "rnn_cell_loop": net(_rnn_cell_loop, _rnn_init),
}
