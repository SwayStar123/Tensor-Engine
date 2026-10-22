"""JUPITER environment gate checks."""

import os
import torch
import torch.distributed as dist


def main():
    print(
        {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "nccl": torch.cuda.nccl.version(),
        }
    )
    if torch.cuda.device_count() != 4:
        raise RuntimeError(f"expected 4 GPUs, found {torch.cuda.device_count()}")
    x = torch.ones(1, device="cuda", dtype=torch.bfloat16)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 unsupported")
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl")
        dist.all_reduce(x)
        if x.item() != dist.get_world_size():
            raise RuntimeError("NCCL all_reduce mismatch")
    q = torch.randn(2, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
    print("environment checks passed")


if __name__ == "__main__":
    main()
