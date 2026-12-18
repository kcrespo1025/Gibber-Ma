"""Measure real dtype and step throughput on this machine.

  python benchmark.py --preset medium --batch-size 6 --block-size 1024

Useful to pick --dtype / batch size.  On some AMD cards bf16 is emulated and
several times slower than fp16, which is why train.py defaults to fp16.
"""

from __future__ import annotations

import argparse
import sys
import time

import torch

from model import GPT, GPTConfig
from train import PRESETS, configure_optimizer


def bench_matmul(dtype, size: int = 4096, iters: int = 20) -> float:
    a = torch.randn(size, size, device="cuda", dtype=torch.float32)
    b = torch.randn(size, size, device="cuda", dtype=torch.float32)
    a, b = a.to(dtype), b.to(dtype)
    for _ in range(3):
        _ = a @ b
    torch.cuda.synchronize()
    started = time.time()
    for _ in range(iters):
        _ = a @ b
    torch.cuda.synchronize()
    seconds = (time.time() - started) / iters
    tflops = 2 * size ** 3 / seconds / 1e12
    print(f"  matmul {str(dtype):16s}: {seconds * 1000:7.2f} ms | {tflops:6.2f} TFLOPS")
    return tflops


def bench_step(preset: str, batch: int, block: int, amp_dtype, steps: int = 4) -> None:
    config = GPTConfig(block_size=block, vocab_size=4096, **PRESETS[preset])
    model = GPT(config).to("cuda")
    optimizer = configure_optimizer(model, 3e-4, 0.1, fused=True)
    scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
    x = torch.randint(0, config.vocab_size, (batch, block), device="cuda")
    y = torch.randint(0, config.vocab_size, (batch, block), device="cuda")

    def one():
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss, _ = model(x, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

    for _ in range(2):
        one()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    for _ in range(steps):
        one()
    torch.cuda.synchronize()
    seconds = (time.time() - started) / steps
    tokens = batch * block
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print(
        f"  {preset:7s} bs{batch:<3d} block{block}: {model.num_params() / 1e6:5.1f}M params | "
        f"{seconds * 1000:7.0f} ms/step | {tokens / seconds:7,.0f} tok/s | peak {peak:.2f} GiB"
    )
    del model, optimizer, x, y
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="medium")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("No GPU available.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    print(f"{torch.__version__} | {torch.cuda.get_device_name(0)}")
    props = torch.cuda.get_device_properties(0)
    print(f"{props.multi_processor_count} SMs | {props.total_memory / 2 ** 30:.1f} GiB")

    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        bench_matmul(dtype)
    for label, dtype in (("fp32", None), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        print(f"{label} autocast:")
        bench_step(args.preset, args.batch_size, args.block_size, dtype, args.steps)


if __name__ == "__main__":
    main()
