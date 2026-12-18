"""Supervised instruction tuning for Gibber Ma.

Starts from a pretrained checkpoint and trains only on response tokens.  The
tokenizer and codec are frozen and hash-checked; instruction data comes from
local Alpaca, Dolly, GSM8K and a small built-in identity set.

  python sft.py --ckpt runs/pretrain/best.pt --out runs/sft --epochs 2
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

import alien
import conversation
import corpus
from data import _sha256_file
from model import GPT, GPTConfig, configure_optimizer
from text_tokenizer import load_tokenizer
from train import atomic_torch_save, resolve_amp, resolve_device


class SFTDataset(Dataset):
    def __init__(self, tokenizer, examples, max_len: int, pad_id: int):
        self.max_len = max_len
        self.pad_id = pad_id
        self.items: list[tuple[np.ndarray, int]] = []
        started = time.time()
        for index, example in enumerate(examples):
            ids, prompt_len = conversation.encode_example(
                tokenizer, example.instruction, example.response, max_len
            )
            self.items.append((np.asarray(ids, dtype=np.uint16), prompt_len))
            if (index + 1) % 10_000 == 0:
                print(f"  tokenized {index + 1:,}/{len(examples):,} examples")
        print(f"  tokenized {len(examples):,} examples in {time.time() - started:.1f}s")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        return self.items[index]


def collate(batch, pad_id: int, max_len: int):
    x = torch.full((len(batch), max_len - 1), pad_id, dtype=torch.long)
    y = torch.full((len(batch), max_len - 1), -100, dtype=torch.long)
    for row, (ids, prompt_len) in enumerate(batch):
        length = len(ids)
        if length < 2:
            continue
        x[row, : length - 1] = torch.from_numpy(ids[:-1].astype(np.int64))
        targets = torch.from_numpy(ids[1:].astype(np.int64))
        y[row, : length - 1] = targets
        # Train only on response tokens and the final end marker.
        start = max(0, prompt_len - 1)
        y[row, :start] = -100
    return x, y


def evaluate(model, loader, device, amp_dtype) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                logits, _, _ = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
            )
            supervised = int((y != -100).sum().item())
            total_loss += float(loss.item()) * supervised
            total_tokens += supervised
    model.train()
    return total_loss / max(1, total_tokens)


def make_loader(dataset, batch_size, shuffle, seed, pad_id, max_len) -> DataLoader:
    from functools import partial

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        drop_last=False,
        collate_fn=partial(collate, pad_id=pad_id, max_len=max_len),
        generator=generator if shuffle else None,
    )


@torch.no_grad()
def sample_chats(model, tokenizer, max_len, device, max_new_tokens: int) -> list[str]:
    prompts = [
        "hello!",
        "who are you?",
        "what is the alien alphabet?",
        "tell me a short story about a robot.",
        "why is the sky blue?",
    ]
    model.eval()
    outputs = []
    for prompt in prompts:
        ids = conversation.build_chat_ids(tokenizer, [{"role": "user", "content": prompt}], max_len)
        tensor = torch.tensor([ids], device=device)
        generated = model.generate(
            tensor,
            max_new_tokens,
            temperature=0.7,
            top_k=40,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            stop_ids=[tokenizer.id("<|end|>")],
        )
        new_ids = generated[0, len(ids):].tolist()
        _, english = conversation.decode_response(tokenizer, new_ids)
        outputs.append(f"> {prompt}\n{english.strip()}")
    model.train()
    return outputs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=os.path.join("runs", "pretrain", "best.pt"))
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--out", default=os.path.join("runs", "sft"))
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--min-lr-frac", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=250, help="steps")
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--sample-tokens", type=int, default=120)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                        help="auto uses fp16 on GPU where bf16 is emulated")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    amp_dtype, scaler = resolve_amp(args.dtype, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"GPU: {torch.cuda.get_device_name(0)} | autocast: {amp_dtype}")

    tokenizer = load_tokenizer(args.tokenizer)
    checkpoint = torch.load(args.ckpt, map_location=device, weights_only=False)
    if checkpoint.get("tokenizer_sha256") != tokenizer.hash:
        raise SystemExit("Checkpoint was trained with a different tokenizer.")
    if checkpoint.get("codec_hash") != alien.CODEC_HASH:
        raise SystemExit("Checkpoint codec mismatch.")
    config = GPTConfig(**checkpoint["config"])
    if config.vocab_size != tokenizer.vocab_size:
        raise SystemExit("Checkpoint vocab does not match tokenizer.")

    model = GPT(config).to(device)
    model.load_state_dict(checkpoint["model"])
    print(f"Loaded {args.ckpt} | {model.num_params() / 1e6:.2f}M params | step {checkpoint.get('step')}")

    train_examples, val_examples = corpus.load_sft_examples()
    if args.dry_run:
        args.epochs = 1
        args.batch_size = min(args.batch_size, 4)
        args.max_len = min(args.max_len, 128)
        train_examples = train_examples[:128]
        val_examples = val_examples[:16]
        args.eval_interval = 10
        args.sample_tokens = 40
    print(f"SFT examples: {len(train_examples):,} train / {len(val_examples):,} val")
    train_dataset = SFTDataset(tokenizer, train_examples, args.max_len, tokenizer.id("<pad>"))
    val_dataset = SFTDataset(tokenizer, val_examples, args.max_len, tokenizer.id("<pad>"))
    train_loader = make_loader(train_dataset, args.batch_size, True, args.seed,
                               tokenizer.id("<pad>"), args.max_len)
    val_loader = make_loader(val_dataset, max(1, args.batch_size // 2), False, args.seed,
                             tokenizer.id("<pad>"), args.max_len)

    steps_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    total_steps = max(1, int(steps_per_epoch * args.epochs))
    optimizer = configure_optimizer(
        model, args.lr, args.weight_decay, betas=(0.9, 0.95), fused=device.type == "cuda"
    )
    min_lr = args.lr * args.min_lr_frac
    os.makedirs(args.out, exist_ok=True)
    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": "sft",
        "source_checkpoint": os.path.abspath(args.ckpt),
        "source_checkpoint_sha256": _sha256_file(args.ckpt),
        "model_config": dataclasses.asdict(config),
        "args": vars(args),
        "total_steps": total_steps,
        "train_examples": len(train_dataset),
        "val_examples": len(val_dataset),
        "tokenizer_sha256": tokenizer.hash,
        "codec_hash": alien.CODEC_HASH,
        "torch_version": torch.__version__,
    }
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    log_path = os.path.join(args.out, "log.csv")
    log_exists = os.path.exists(log_path)
    log_file = open(log_path, "a", newline="", encoding="utf-8")
    logger = csv.writer(log_file)
    if not log_exists:
        logger.writerow(["step", "epoch", "lr", "train_loss", "val_loss", "elapsed_s"])
        log_file.flush()

    best_val = float("inf")
    step = 0
    started = time.time()
    model.train()
    try:
        for epoch in range(math.ceil(args.epochs)):
            for x, y in train_loader:
                if step >= total_steps:
                    break
                if step < args.warmup_steps:
                    lr = args.lr * (step + 1) / args.warmup_steps
                else:
                    progress = (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps)
                    progress = min(1.0, max(0.0, progress))
                    lr = min_lr + (args.lr - min_lr) * 0.5 * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = lr

                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits, _, _ = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100
                )
                if not torch.isfinite(loss):
                    raise SystemExit(f"Non-finite SFT loss at step {step}.")
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                step += 1

                if step % args.log_interval == 0:
                    print(
                        f"step {step:,}/{total_steps:,} | epoch {epoch + 1} | "
                        f"loss {float(loss.item()):.4f} | lr {lr:.2e} | "
                        f"{(time.time() - started) / 60:.1f} min"
                    )
                    logger.writerow([step, epoch + 1, f"{lr:.6g}", f"{float(loss.item()):.6f}", "", ""])
                    log_file.flush()

                if step % args.eval_interval == 0 or step == total_steps:
                    val_loss = evaluate(model, val_loader, device, amp_dtype)
                    improving = val_loss < best_val
                    best_val = min(best_val, val_loss)
                    print(f"  eval step {step:,}: val loss {val_loss:.4f}" + (" | new best" if improving else ""))
                    logger.writerow([step, epoch + 1, "", "", f"{val_loss:.6f}", f"{time.time() - started:.1f}"])
                    log_file.flush()
                    payload = {
                        "format": "gibber-checkpoint-v1",
                        "stage": "sft",
                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "step": step,
                        "best_val": best_val,
                        "config": dataclasses.asdict(config),
                        "train_args": vars(args),
                        "tokenizer_sha256": tokenizer.hash,
                        "codec_hash": alien.CODEC_HASH,
                        "model": model.state_dict(),
                    }
                    atomic_torch_save(payload, os.path.join(args.out, "sft_last.pt"))
                    if improving:
                        atomic_torch_save(payload, os.path.join(args.out, "sft_best.pt"))
                    samples = sample_chats(model, tokenizer, args.max_len, device, args.sample_tokens)
                    with open(os.path.join(args.out, "samples.txt"), "a", encoding="utf-8") as handle:
                        handle.write(f"\n=== step {step} | val {val_loss:.4f} ===\n")
                        handle.write("\n\n".join(samples) + "\n")
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("\nGPU OUT OF MEMORY during SFT. Try --batch-size 8 --max-len 384.")
        raise
    finally:
        log_file.close()

    print(f"SFT done: {step:,} steps | best val {best_val:.4f} | {args.out}")


if __name__ == "__main__":
    main()
