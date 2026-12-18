"""Evaluate a checkpoint on the held-out alien-glyph shards.

  python evaluate.py --ckpt runs/pretrain/best.pt --data data/manifest.json

Prints validation loss / perplexity and a few generations (alien + english).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from types import SimpleNamespace

import torch

import alien
import data as data_mod
from chat import load_model
from text_tokenizer import load_tokenizer
from train import evaluate, resolve_amp, resolve_device


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", default=os.path.join("runs", "pretrain", "best.pt"))
    parser.add_argument("--tokenizer", default=os.path.join("artifacts", "tokenizer.json"))
    parser.add_argument("--data", default=os.path.join("data", "manifest.json"))
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples", type=int, default=3)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    args = parser.parse_args()

    device = resolve_device(args.device)
    tokenizer = load_tokenizer(args.tokenizer)
    model, config, checkpoint = load_model(args.ckpt, tokenizer, device)
    ok, failures = tokenizer.roundtrip_ok()
    if not ok:
        raise SystemExit(f"Tokenizer roundtrip failed: {failures}")

    result = {
        "checkpoint": os.path.abspath(args.ckpt),
        "step": checkpoint.get("step"),
        "params": model.num_params(),
        "tokenizer_sha256": tokenizer.hash[:16],
        "codec_hash": alien.CODEC_HASH[:16],
        "codec": alien.describe(),
    }

    if os.path.exists(args.data):
        shards = data_mod.open_shards(args.data, "val", tokenizer, config.vocab_size)
        eval_args = SimpleNamespace(
            eval_batch_size=args.batch_size,
            eval_batches=args.batches,
            block_size=config.block_size,
        )
        amp_dtype, _ = resolve_amp(args.dtype, device)
        loss = evaluate(model, shards, eval_args, device, amp_dtype)
        result["val_loss"] = loss
        result["val_perplexity"] = math.exp(min(40.0, loss))
        result["val_batches"] = args.batches

    print(json.dumps(result, indent=2))

    if args.samples > 0:
        prompts = ["once upon a time,", "the little robot", "hello!"][: args.samples]
        model.eval()
        for prompt in prompts:
            ids = [tokenizer.bos_id] + tokenizer.encode(alien.text_to_pua(prompt))
            tensor = torch.tensor([ids], device=device)
            generated = model.generate(
                tensor,
                120,
                temperature=0.8,
                top_k=40,
                repetition_penalty=1.1,
                no_repeat_ngram_size=3,
                stop_ids=[tokenizer.id("<|end|>"), tokenizer.eos_id],
            )
            text = alien.pua_to_text(tokenizer.decode(generated[0, len(ids):].tolist()))
            print(f"\n> {prompt}\n{text}")


if __name__ == "__main__":
    main()
