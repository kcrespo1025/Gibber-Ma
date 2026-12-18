"""Train Gibber Ma from scratch on the alien-glyph shards.

Design choices that fix the old project's failures:
  * the tokenizer is chosen once and its hash is checked against data/model;
  * the run config is written before the first step and stored in every
    checkpoint;
  * validation windows are fixed, so val loss is comparable across runs;
  * checkpoints are written atomically; best and last are separate;
  * data shards are hash-checked at startup and the manifest records max ids.

Example (ROCm environment):
  python train.py --preset medium --max-tokens 200000000 --batch-size 8 --grad-accum 4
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

import alien
import data as data_mod
from model import GPT, GPTConfig, configure_optimizer
from text_tokenizer import load_tokenizer

PRESETS = {
    "tiny": dict(n_layer=2, n_head=4, n_kv_head=2, n_embd=128),
    "small": dict(n_layer=8, n_head=8, n_kv_head=2, n_embd=512),
    "medium": dict(n_layer=12, n_head=8, n_kv_head=2, n_embd=512),
    "large": dict(n_layer=16, n_head=8, n_kv_head=2, n_embd=640),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=os.path.join("data", "manifest.json"))
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--out", default=os.path.join("runs", "pretrain"))
    parser.add_argument("--preset", choices=sorted(PRESETS), default="medium")
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4, help="sequences per micro-batch")
    parser.add_argument("--grad-accum", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=200_000_000)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--min-lr-frac", type=float, default=0.1)
    parser.add_argument("--warmup-frac", type=float, default=0.02)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.95)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--eval-interval", type=int, default=500, help="steps between evaluations")
    parser.add_argument("--eval-batches", type=int, default=40)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=1000)
    parser.add_argument("--sample-tokens", type=int, default=80)
    parser.add_argument("--resume", default="", help="checkpoint path, or 'auto' for <out>/last.pt")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                        help="auto uses fp16 on GPU: bf16 is emulated on many AMD cards")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--time-limit-minutes", type=float, default=0.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA/ROCm requested but not available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp(requested: str, device: torch.device):
    """Return (autocast dtype, grad scaler).

    fp16 + GradScaler is the default on GPU because bf16 is emulated and
    very slow on some AMD cards (including RDNA2).  Pass --dtype bf16 to
    override on hardware with native bf16.
    """
    if device.type != "cuda" or requested == "fp32":
        return None, None
    if requested == "bf16":
        return torch.bfloat16, None
    return torch.float16, torch.amp.GradScaler("cuda")


def lr_at(step: int, total_steps: int, base_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return min_lr + (base_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def atomic_torch_save(obj, path: str) -> None:
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(
    path: str,
    model: GPT,
    optimizer,
    config: GPTConfig,
    args: argparse.Namespace,
    step: int,
    tokens_seen: int,
    best_val: float,
    generator: torch.Generator,
    tokenizer,
    include_optimizer: bool = True,
    scaler=None,
) -> None:
    payload = {
        "format": "gibber-checkpoint-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val": best_val,
        "config": dataclasses.asdict(config),
        "train_args": vars(args),
        "tokenizer_sha256": tokenizer.hash,
        "codec_hash": alien.CODEC_HASH,
        "torch_rng_state": torch.get_rng_state(),
        "data_rng_state": generator.get_state(),
        "model": model.state_dict(),
    }
    if include_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    atomic_torch_save(payload, path)


@torch.no_grad()
def evaluate(model: GPT, shards, args, device, amp_dtype) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    batches = shards.iter_val_batches(
        args.eval_batch_size, args.block_size, args.eval_batches
    )
    for x, y in batches:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss, _ = model(x, y)
        total_loss += float(loss.item()) * x.numel()
        total_tokens += x.numel()
    model.train()
    return total_loss / max(1, total_tokens)


@torch.no_grad()
def sample_texts(model: GPT, tokenizer, block_size: int, device, max_new_tokens: int) -> list[str]:
    prompts = [
        "once upon a time,",
        "the little robot",
        "in the garden,",
        "why is the sky blue?",
        "hello!",
    ]
    model.eval()
    outputs = []
    for prompt in prompts:
        pua = alien.text_to_pua(prompt)
        ids = torch.tensor([[tokenizer.bos_id] + tokenizer.encode(pua)], device=device)
        generated = model.generate(
            ids,
            max_new_tokens,
            temperature=0.8,
            top_k=40,
            repetition_penalty=1.1,
            stop_ids=[tokenizer.id("<|end|>"), tokenizer.eos_id],
        )
        new_ids = generated[0, ids.size(1):].tolist()
        text = alien.pua_to_text(tokenizer.decode(new_ids)).replace("\n", " ")
        outputs.append(f"> {prompt}\n{text}")
    model.train()
    return outputs


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    args = parse_args()
    if args.dry_run:
        args.max_tokens = args.batch_size * args.block_size * args.grad_accum * 20
        args.eval_interval = 5
        args.eval_batches = 4
        args.save_interval = 10
    os.makedirs(args.out, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    amp_dtype, scaler = resolve_amp(args.dtype, device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"GPU: {torch.cuda.get_device_name(0)} | autocast: {amp_dtype} | scaler: {scaler is not None}")
    else:
        print("WARNING: training on CPU. This will be very slow.")

    tokenizer = load_tokenizer(args.tokenizer)
    manifest = data_mod.load_manifest(args.data)
    data_mod.validate_manifest(manifest, tokenizer, tokenizer.vocab_size)
    train_shards = data_mod.open_shards(args.data, "train", tokenizer, tokenizer.vocab_size)
    val_shards = data_mod.open_shards(args.data, "val", tokenizer, tokenizer.vocab_size)
    print(f"Data: {train_shards.total_tokens:,} train tokens / {val_shards.total_tokens:,} val tokens")
    print(f"Tokenizer: vocab {tokenizer.vocab_size:,} | sha {tokenizer.hash[:12]} | {alien.describe()}")

    preset = PRESETS[args.preset]
    config = GPTConfig(
        block_size=args.block_size,
        vocab_size=tokenizer.vocab_size,
        n_layer=preset["n_layer"],
        n_head=preset["n_head"],
        n_kv_head=preset["n_kv_head"],
        n_embd=preset["n_embd"],
        dropout=args.dropout,
    )

    tokens_per_step = args.batch_size * args.block_size * args.grad_accum
    total_steps = max(1, args.max_tokens // tokens_per_step)

    resume_path = args.resume
    if resume_path == "auto":
        candidate = os.path.join(args.out, "last.pt")
        resume_path = candidate if os.path.exists(candidate) else ""
    start_step = 0
    tokens_seen = 0
    best_val = float("inf")
    generator = torch.Generator().manual_seed(args.seed)
    optimizer = None
    model = None

    if resume_path:
        print(f"Resuming from {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        if checkpoint.get("tokenizer_sha256") != tokenizer.hash:
            raise SystemExit("Checkpoint tokenizer hash does not match the current tokenizer.")
        if checkpoint.get("codec_hash") != alien.CODEC_HASH:
            raise SystemExit("Checkpoint codec hash does not match the current codec.")
        saved_config = GPTConfig(**checkpoint["config"])
        if saved_config != config:
            raise SystemExit(
                "Checkpoint model config differs from the requested config:\n"
                f"saved={saved_config}\nrequested={config}"
            )
        model = GPT(config).to(device)
        model.load_state_dict(checkpoint["model"])
        optimizer = configure_optimizer(
            model,
            args.lr,
            args.weight_decay,
            betas=(args.beta1, args.beta2),
            fused=device.type == "cuda",
        )
        if checkpoint.get("optimizer") is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and checkpoint.get("scaler") is not None:
            scaler.load_state_dict(checkpoint["scaler"])
        start_step = int(checkpoint.get("step", 0))
        tokens_seen = int(checkpoint.get("tokens_seen", start_step * tokens_per_step))
        best_val = float(checkpoint.get("best_val", float("inf")))
        if checkpoint.get("torch_rng_state") is not None:
            torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if checkpoint.get("data_rng_state") is not None:
            generator.set_state(checkpoint["data_rng_state"].cpu())
        print(f"Resumed at step {start_step:,} ({tokens_seen:,} tokens)")
    else:
        model = GPT(config).to(device)

    if optimizer is None:
        optimizer = configure_optimizer(
            model,
            args.lr,
            args.weight_decay,
            betas=(args.beta1, args.beta2),
            fused=device.type == "cuda",
        )

    print(f"Model: {model.num_params() / 1e6:.2f}M params | preset {args.preset}")
    print(
        f"Schedule: {total_steps:,} steps | {tokens_per_step:,} tokens/step | "
        f"{args.max_tokens:,} tokens | lr {args.lr:g} -> {args.lr * args.min_lr_frac:g}"
    )

    run_config = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_config": dataclasses.asdict(config),
        "model_params": model.num_params(),
        "args": vars(args),
        "tokens_per_step": tokens_per_step,
        "total_steps": total_steps,
        "tokenizer_sha256": tokenizer.hash,
        "codec_hash": alien.CODEC_HASH,
        "data_manifest": os.path.abspath(args.data),
        "data_train_tokens": train_shards.total_tokens,
        "data_val_tokens": val_shards.total_tokens,
        "device": str(device),
        "torch_version": torch.__version__,
    }
    if start_step > 0:
        # Keep a frozen copy of the settings used for each resumed leg, so
        # resuming never silently erases how the run was configured before.
        snapshot = os.path.join(args.out, f"config.at-step-{start_step}.json")
        if not os.path.exists(snapshot):
            with open(snapshot, "w", encoding="utf-8") as handle:
                json.dump(run_config, handle, indent=2)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)
    print(f"Run config saved to {os.path.join(args.out, 'config.json')}")

    if args.compile:
        try:
            model = torch.compile(model)
            print("torch.compile enabled")
        except Exception as exc:  # pragma: no cover - platform dependent
            print(f"torch.compile unavailable, continuing eager: {exc}")

    log_path = os.path.join(args.out, "log.csv")
    log_exists = os.path.exists(log_path)
    log_file = open(log_path, "a", newline="", encoding="utf-8")
    logger = csv.writer(log_file)
    if not log_exists:
        logger.writerow(
            ["step", "tokens", "lr", "train_loss", "val_loss", "perplexity", "tok_per_s", "elapsed_s"]
        )
        log_file.flush()

    samples_path = os.path.join(args.out, "samples.txt")
    warmup = max(1, int(total_steps * args.warmup_frac))
    min_lr = args.lr * args.min_lr_frac
    started = time.time()
    model.train()

    # Initial sanity value: random model should be near ln(vocab).
    x0, y0 = train_shards.sample_batch(
        min(args.batch_size, 4), args.block_size, generator
    )
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, initial_loss, _ = model(x0.to(device), y0.to(device))
    print(f"Initial loss {float(initial_loss.item()):.4f} (ln(vocab)={math.log(config.vocab_size):.4f})")

    last_log_time = time.time()
    last_log_tokens = tokens_seen
    train_loss_accum = 0.0
    step = start_step
    stopped_by_time = False

    # Pre-build enough batches (grad_accum per step, 3 steps ahead) so the
    # background thread keeps the GPU fed without stalling on memmap reads.
    prefetch_ahead = args.grad_accum * 3
    loader = train_shards.start_prefetch(args.batch_size, args.block_size, generator, ahead=prefetch_ahead)

    try:
        while step < total_steps:
            lr = lr_at(step, total_steps, args.lr, min_lr, warmup)
            for group in optimizer.param_groups:
                group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(args.grad_accum):
                xb, yb = loader.next()
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    _, loss, _ = model(xb, yb)
                if not torch.isfinite(loss):
                    raise SystemExit(f"Non-finite training loss at step {step}. Stop to protect the run.")
                if scaler is not None:
                    scaler.scale(loss / args.grad_accum).backward()
                else:
                    (loss / args.grad_accum).backward()
                step_loss += float(loss.item())
                tokens_seen += xb.numel()

            if scaler is not None:
                scaler.unscale_(optimizer)
            if args.grad_clip and args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            step += 1
            train_loss_accum += step_loss / args.grad_accum

            now = time.time()
            if step % args.log_interval == 0 or step == total_steps:
                elapsed = now - started
                window = now - last_log_time
                window_tokens = tokens_seen - last_log_tokens
                tok_per_s = window_tokens / window if window > 0 else 0.0
                mean_loss = train_loss_accum / max(1, step - start_step)
                print(
                    f"step {step:,}/{total_steps:,} | loss {step_loss / args.grad_accum:.4f} "
                    f"(avg {mean_loss:.4f}) | lr {lr:.2e} | {tok_per_s:,.0f} tok/s | "
                    f"{elapsed / 60:.1f} min"
                )
                logger.writerow(
                    [step, tokens_seen, f"{lr:.6g}", f"{step_loss / args.grad_accum:.6f}",
                     "", "", f"{tok_per_s:.0f}", f"{elapsed:.1f}"]
                )
                log_file.flush()
                last_log_time = now
                last_log_tokens = tokens_seen

            if step % args.eval_interval == 0 or step == total_steps:
                val_loss = evaluate(model, val_shards, args, device, amp_dtype)
                val_ppl = math.exp(min(40.0, val_loss))
                improving = val_loss < best_val
                best_val = min(best_val, val_loss)
                print(f"  eval step {step:,}: val loss {val_loss:.4f} | ppl {val_ppl:.2f}"
                      + (" | new best" if improving else ""))
                logger.writerow(
                    [step, tokens_seen, "", "", f"{val_loss:.6f}", f"{val_ppl:.3f}", "", ""]
                )
                log_file.flush()
                save_checkpoint(
                    os.path.join(args.out, "last.pt"),
                    model, optimizer, config, args, step, tokens_seen, best_val,
                    generator, tokenizer, include_optimizer=True, scaler=scaler,
                )
                if improving:
                    save_checkpoint(
                        os.path.join(args.out, "best.pt"),
                        model, optimizer, config, args, step, tokens_seen, best_val,
                        generator, tokenizer, include_optimizer=False,
                    )
                samples = sample_texts(
                    model, tokenizer, args.block_size, device, args.sample_tokens
                )
                with open(samples_path, "a", encoding="utf-8") as handle:
                    handle.write(f"\n=== step {step} | val {val_loss:.4f} ===\n")
                    handle.write("\n\n".join(samples) + "\n")
                print("  sample:", samples[0].splitlines()[-1][:200])

            if step % args.save_interval == 0 and step % args.eval_interval != 0:
                save_checkpoint(
                    os.path.join(args.out, "last.pt"),
                    model, optimizer, config, args, step, tokens_seen, best_val,
                    generator, tokenizer, include_optimizer=True, scaler=scaler,
                )

            if args.time_limit_minutes > 0 and (time.time() - started) / 60 >= args.time_limit_minutes:
                print("Time limit reached; saving and stopping.")
                stopped_by_time = True
                break
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            print("\nGPU OUT OF MEMORY.")
            print("Try --batch-size 4, --block-size 512, --grad-accum 8, or --preset small.")
        loader.stop()
        raise

    loader.stop()
    save_checkpoint(
        os.path.join(args.out, "last.pt"),
        model, optimizer, config, args, step, tokens_seen, best_val,
        generator, tokenizer, include_optimizer=True, scaler=scaler,
    )
    if stopped_by_time:
        print(f"Stopped early at step {step:,}; resume with --resume auto.")
    print(
        f"Done: {tokens_seen:,} tokens in {(time.time() - started) / 60:.1f} min | "
        f"best val {best_val:.4f} | checkpoints in {args.out}"
    )
    log_file.close()


if __name__ == "__main__":
    main()
