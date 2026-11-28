"""RoPE tables in HDiT and Llama are rounded once from float64, independent of CPU kernels and prior torch state."""
import hashlib
import math

import numpy as np
import torch

from tensor_engine.frontend import trace
from tensor_engine.model_zoo.hdit import HDiT, SelfAttentionBlock
from tensor_engine.model_zoo.torch_models import Llama, LlamaBlock
from tools import behaviour_dump


def _hdit_tables(d_head: int, grid: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 reference for `SelfAttentionBlock`'s cos / sin tables, rounded once to float32."""
    rot = d_head // 2
    freqs = [math.pi * (1.0 + 9.0 * i / (rot // 2 - 1)) for i in range(rot // 4)]
    pos = [-1.0 + 2.0 * i / (grid - 1) for i in range(grid)]
    angles = [([y * f for f in freqs] + [x * f for f in freqs]) * 2 for y in pos for x in pos]
    return (np.array([[math.cos(a) for a in row] for row in angles], dtype=np.float32),
            np.array([[math.sin(a) for a in row] for row in angles], dtype=np.float32))


def _llama_tables(head_dim: int, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Independent float64 reference for `LlamaBlock`'s cos / sin tables, rounded once to float32."""
    inv = [1.0 / (10000.0 ** (i / head_dim)) for i in range(0, head_dim, 2)]
    angles = [[t * f for f in inv] * 2 for t in range(block_size)]
    return (np.array([[math.cos(a) for a in row] for row in angles], dtype=np.float32),
            np.array([[math.sin(a) for a in row] for row in angles], dtype=np.float32))


def _digest(table: np.ndarray) -> str:
    return hashlib.sha256(table.tobytes()).hexdigest()[:16]


def _table_lines(graph) -> list[str]:
    return [line for line in behaviour_dump.graph_lines(graph) if "table_contents=" in line]


def _digests(lines: list[str]) -> set[str]:
    return {part.rsplit(":", 1)[-1] for line in lines for part in line.split() if part.startswith("table_contents=")}


def test_rope_tables_match_float64_reference_bit_for_bit():
    for grid in (16, 8, 2):
        block = SelfAttentionBlock(32, 16, 32, grid)
        cos_ref, sin_ref = _hdit_tables(16, grid)
        assert block.cos.dtype == torch.float32 and block.sin.dtype == torch.float32
        assert block.cos.numpy().tobytes() == cos_ref.tobytes(), ("hdit cos", grid)
        assert block.sin.numpy().tobytes() == sin_ref.tobytes(), ("hdit sin", grid)

    for head_dim, block_size in ((16, 32), (8, 16)):
        block = LlamaBlock(32, head_dim, 2, block_size)
        cos_ref, sin_ref = _llama_tables(head_dim, block_size)
        assert block.cos.dtype == torch.float32 and block.sin.dtype == torch.float32
        assert block.cos.numpy().tobytes() == cos_ref.tobytes(), ("llama cos", head_dim, block_size)
        assert block.sin.numpy().tobytes() == sin_ref.tobytes(), ("llama sin", head_dim, block_size)


def test_rope_tables_are_independent_of_torch_global_state():
    """Default dtype, thread count, grad mode and RNG state must not alter HDiT or Llama rope tables."""
    hdit_ref = SelfAttentionBlock(32, 16, 32, 16)
    llama_ref = LlamaBlock(32, 16, 2, 32)
    expected = (hdit_ref.cos.numpy().tobytes(), hdit_ref.sin.numpy().tobytes(),
                llama_ref.cos.numpy().tobytes(), llama_ref.sin.numpy().tobytes())

    previous_dtype = torch.get_default_dtype()
    previous_threads = torch.get_num_threads()
    try:
        for dtype in (torch.float32, torch.float64):
            for threads in (1, 2):
                torch.set_default_dtype(dtype)
                torch.set_num_threads(threads)
                with torch.random.fork_rng():
                    torch.manual_seed(999)
                    with torch.no_grad():
                        hdit = SelfAttentionBlock(32, 16, 32, 16)
                        llama = LlamaBlock(32, 16, 2, 32)
                assert hdit.cos.dtype == torch.float32 and hdit.sin.dtype == torch.float32
                assert llama.cos.dtype == torch.float32 and llama.sin.dtype == torch.float32
                got = (hdit.cos.numpy().tobytes(), hdit.sin.numpy().tobytes(),
                       llama.cos.numpy().tobytes(), llama.sin.numpy().tobytes())
                assert got == expected, (dtype, threads)
    finally:
        torch.set_default_dtype(previous_dtype)
        torch.set_num_threads(previous_threads)


def test_traced_rope_table_hashes_are_independent_of_order_and_threads():
    """Tracing Llama and HDiT in either order or under different thread counts yields identical table hashes."""
    def trace_llama():
        return trace(Llama, lambda _: (torch.randint(0, 64, (2, 32)),), (32, 64), {"idx": "BT"}, check=False).graph

    def trace_hdit():
        return trace(HDiT, lambda _: (torch.randn(2, 3, 32, 32), torch.randn(2, 1)), (32, 64),
                     {"x": "BCHW", "c_noise": "BF"}, check=False).graph

    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        llama_first = _table_lines(trace_llama())
        hdit_second = _table_lines(trace_hdit())

        torch.set_num_threads(2)
        hdit_first = _table_lines(trace_hdit())
        llama_second = _table_lines(trace_llama())
    finally:
        torch.set_num_threads(previous_threads)

    assert llama_first == llama_second and llama_first
    assert hdit_first == hdit_second and hdit_first

    llama_cos, llama_sin = _llama_tables(16, 32)
    hdit_outer_cos, hdit_outer_sin = _hdit_tables(16, 16)
    hdit_mid_cos, hdit_mid_sin = _hdit_tables(16, 8)
    assert _digests(llama_first) == {_digest(llama_cos), _digest(llama_sin)}
    assert _digests(hdit_first) == {_digest(hdit_outer_cos), _digest(hdit_outer_sin),
                                    _digest(hdit_mid_cos), _digest(hdit_mid_sin)}
