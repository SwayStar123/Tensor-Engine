"""The conformance retirement check rejects branches, tensor calls, private helpers and uncovered ops."""
from tensor_engine.primitives.shortconv import short_conv
from tensor_engine.torch_ops import dropout
from tests import primchecked


def branched(self, op, xs, w, ctx):
    return short_conv(xs[0], w) if op.attrs["flip"] else short_conv(xs[0], -w)


def tensor_call(self, op, xs, w, ctx):
    return short_conv(xs[0].flip(-1), w)


def _helper(x):
    return x


def private_call(self, op, xs, w, ctx):
    return short_conv(_helper(xs[0]), w)


def unrun(self, op, xs, w, ctx):
    return dropout(short_conv(xs[0], w))


def test_a_branch_a_tensor_call_a_private_helper_or_an_unrun_op_leaves_a_run_unchecked():
    assert short_conv in primchecked.differential_runs()
    assert dropout not in primchecked.differential_runs()
    assert primchecked.ops(unrun) == {short_conv, dropout}
    assert [primchecked.checked(run) for run in (branched, tensor_call, private_call, unrun)] == [()] * 4
